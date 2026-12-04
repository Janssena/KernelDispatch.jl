# Every Reactant internal the two-stage compile (`KD.compile_autodiff`, `KD.@compile`) touches, and nothing else, so
# that a Reactant upgrade that changes one breaks this file only. `test/ext/reactant/traced_vjp.test.jl` runs each of
# them on Reactant's CPU client (in CI), which names the one that broke.
#
# Kept to what Reactant itself has used unchanged from 0.2.279 to 0.2.309: `make_mlir_fn`'s keywords, the traced-array
# constructor, `WITHIN_AUTODIFF`, `call_with_native`, `code_hlo`, `optimization_passes`, `enzyme_pass`,
# `__get_compile_options_and_kwargs`, `Compiler.compile`, `Ops.hlo_call`, `make_tracer` with `OrderedIdDict`,
# `TracedUtils.get_paths` / `set_paths!` / `set_mlir_data!`, and the basic `MLIR.IR` API.

const MLIR = Reactant.MLIR

# --- tracing -------------------------------------------------------------------------------------------------------

"""
    trace_fn(f, args, name) -> (func op, traced result)

Trace `f(args...)` into a new function `name` of the module being traced (its results are `f`'s, the arguments are not
returned), without the dimension reversal of an entry point.
"""
function trace_fn(f, args, name)
    fn = Reactant.TracedUtils.make_mlir_fn(f, args, (), name, false; 
        do_transpose=false, args_in_result=:result, argprefix=gensym("kdarg"), resprefix=gensym("kdres"), 
        resargprefix=gensym("kdresarg")
    )
    return fn.f, fn.traced_result
end

traced_array(::Type{T}, value, dims::Tuple) where {T} = Reactant.TracedRArray{T,length(dims)}((), value, dims)
traced_number(::Type{T}, value) where {T} = TracedRNumber{T}((), value)
traced_eltype(x) = Reactant.unwrapped_eltype(x)
mlir_value(x::Union{Reactant.TracedRArray,TracedRNumber}) = x.mlir_data

is_traced(_) = false
is_traced(::Union{AnyTracedRArray, TracedRNumber}) = true

# Rebind a traced array or number to `value`. `forget_paths`: for an object of an earlier trace, whose paths mean
# nothing in this one.
function set_value!(x, value; forget_paths::Bool=false)
    Reactant.TracedUtils.set_mlir_data!(x, value)
    forget_paths && Reactant.TracedUtils.set_paths!(x, ())
    return x
end

"""
    reactant_paths(x; traced::Bool) -> Vector{Tuple}

Where Reactant's own traversal of `x` (the one that decides a program's parameters) finds device arrays and numbers,
or, with `traced`, traced ones (inside a trace): for each, the field names, indices and keys leading to it.
"""
function reactant_paths(x; traced::Bool)
    seen = Reactant.OrderedIdDict()
    Reactant.make_tracer(seen, x, (:x,), traced ? Reactant.TracedTrack : Reactant.ConcreteToTraced)
    return Tuple[Base.tail(last(Reactant.TracedUtils.get_paths(v))) for v in values(seen) if v isa Reactant.TracedType]
end

"""
    traced_leaves(x) -> (leaves::Vector, paths::Vector{Vector{Tuple}})

Inside a trace: the traced arrays and numbers Reactant's traversal finds in `x`, in its order, each object once, with
every path that leads to it.
"""
function traced_leaves(x)
    root = gensym(:kdleaf)
    seen = Reactant.OrderedIdDict()
    Reactant.make_tracer(seen, x, (root,), Reactant.TracedTrack)
    leaves = Any[v for v in values(seen) if v isa Reactant.TracedType]
    paths = [
        Tuple[Base.tail(p) for p in Reactant.TracedUtils.get_paths(v) if !isempty(p) && first(p) === root] for v in leaves
    ]
    return leaves, paths
end

# The object at a path of Reactant's traversal of `x`: field and element indices, and `Dict` keys.
function at_path(x, path)
    for k in path
        x = x isa Union{Array,AbstractDict} ? x[k] : getfield(x, k)
    end
    return x
end

"""
    outside_autodiff(f)

`f()` traced as code outside autodiff: its kernel op calls embed kernels instead of becoming stand-ins.
"""
function outside_autodiff(f)
    prev = Reactant.WITHIN_AUTODIFF[]
    Reactant.WITHIN_AUTODIFF[] = false
    try
        return f()
    finally
        Reactant.WITHIN_AUTODIFF[] = prev
    end
end

"""
    native(f, args...)

`f(args...)` run as ordinary Julia during a trace: code that builds functions and calls through MLIR, which Reactant's
tracing rewrite must not interpret.
"""
native(f, args...) = Reactant.call_with_native(f, args...)

unpack_scalar(v) = Reactant.@allowscalar v[1]

# --- programs ------------------------------------------------------------------------------------------------------

"""
    with_context(f) -> f(ctx)

`f(ctx)` with a fresh Reactant MLIR context, active while `f` runs.
"""
function with_context(f)
    MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
        MLIR.IR.activate(ctx)
        try
            return f(ctx)
        finally
            MLIR.IR.deactivate(ctx)
        end
    end
end

"""
    trace_module(ctx, f, args; fn_kwargs=(;)) -> module

`f(args...; fn_kwargs...)` traced as Reactant traces an entry point, before any pass.
"""
trace_module(ctx, f, args; fn_kwargs=(;)) = Reactant.Compiler.code_hlo(ctx, f, args; fn_kwargs, optimize=false)

"""
    compile_options(kwargs) -> Reactant.CompileOptions

The options Reactant's compile would use for these keywords.
"""
compile_options(kwargs) = first(Reactant.Compiler.__get_compile_options_and_kwargs(; kwargs...))

"""
    pre_enzyme_pipeline(opts) -> String

The passes Reactant's default pipeline runs up to and including Enzyme (the start of its `optimize=:all`): its own
optimizations first, which among others give loops the static trip counts Enzyme's reverse of a loop needs.
"""
function pre_enzyme_pipeline(opts)
    C = Reactant.Compiler
    return join(
        [
            "mark-func-memory-effects", C.optimization_passes(opts; sroa=true), "enzyme-batch",
            C.optimization_passes(opts), C.enzyme_pass, "canonicalize", "remove-unnecessary-enzyme-ops",
            "enzyme-simplify-math"
        ], ","
    )
end

function run_pipeline!(mod, pipeline::AbstractString, key::AbstractString)
    pm = MLIR.IR.PassManager()
    try
        MLIR.IR.add_pipeline!(MLIR.IR.OpPassManager(pm), pipeline)
        MLIR.IR.run!(pm, MLIR.IR.Operation(mod), key)
    finally
        MLIR.IR.dispose(pm)
    end
    return mod
end

module_text(mod) = sprint(show, mod)

"""
    compile_program(f, args; kwargs...) -> thunk

`Reactant.@compile f(args...)`, with the macro's options as keywords, and `f`'s own as `fn_kwargs`.
"""
compile_program(f, args; kwargs...) = Reactant.Compiler.compile(f, args; kwargs...)

"""
    call_text(text, args...) -> Tuple

Inside a trace: call the `main` of the MLIR module `text` on `args`, returning all of its results.
"""
call_text(text, args...) = Reactant.Ops.hlo_call(text, args...)

func_ops(mod) = [o for o in MLIR.IR.body(mod) if MLIR.IR.name(o) == "func.func"]
func_name(op) = String(MLIR.IR.getattr(op, "sym_name"))
func_type_text(op) = string(MLIR.IR.getattr(op, "function_type"))

# The input and result types of a function, each as text.
function func_signature(op)
    ft = MLIR.IR.Type(MLIR.IR.getattr(op, "function_type"))
    return String[string(MLIR.IR.input(ft, i)) for i in 1:MLIR.IR.ninputs(ft)],
           String[string(MLIR.IR.result(ft, i)) for i in 1:MLIR.IR.nresults(ft)]
end
set_public!(op) = (MLIR.IR.rmattr!(op, "sym_visibility"); op)
set_private!(op) = MLIR.IR.setattr!(op, "sym_visibility", MLIR.IR.Attribute("private"))
set_no_inline!(op) = MLIR.IR.setattr!(op, "no_inline", MLIR.IR.UnitAttribute())

function each_op(f, op::MLIR.IR.Operation)
    f(op)
    for r in op, b in r, o in b
        each_op(f, o)
    end
end

function each_call(f, mod)
    each_op(o -> MLIR.IR.name(o) == "func.call" && f(o), MLIR.IR.Operation(mod))
    return nothing
end

callee(call) = MLIR.IR.flatsymbol(MLIR.IR.getattr(call, "callee"))
set_callee!(call, name) = MLIR.IR.setattr!(call, "callee", MLIR.IR.FlatSymbolRefAttribute(name))

"""
    emit_call(callee, operands, result_types) -> results

A `func.call` of `callee` in the block being traced.
"""
function emit_call(callee, operands, result_types)
    call = MLIR.Dialects.func.call(MLIR.IR.Value[operands...]; result_0=MLIR.IR.Type[result_types...],
        callee=MLIR.IR.FlatSymbolRefAttribute(callee)
    )
    return ntuple(i -> MLIR.IR.result(call, i), length(result_types))
end
mlir_type(x) = MLIR.IR.type(mlir_value(x))

"""
    main_signature(mod) -> (inputs, results)

The dimensions of each input and result of the module's entry point, `main`.
"""
function main_signature(mod)
    main = only(o for o in func_ops(mod) if func_name(o) == "main")
    ft = MLIR.IR.Type(MLIR.IR.getattr(main, "function_type"))
    return [size(MLIR.IR.input(ft, i)) for i in 1:MLIR.IR.ninputs(ft)],
           [size(MLIR.IR.result(ft, i)) for i in 1:MLIR.IR.nresults(ft)]
end

"""
    passthrough_results(mod) -> Dict{Int,Int}

The results of `main` that return one of its inputs unchanged (result index => input index), also through calls to
functions that return an argument unchanged (as Enzyme's derivative functions do with the primal arguments). Missing
one only costs a copy.
"""
function passthrough_results(mod)
    funcs = Dict(func_name(f) => f for f in func_ops(mod))
    ret(f) = first(MLIR.IR.terminator(b) for r in f for b in r)
    # The argument of the enclosing function `v` is, or `nothing`. A value a `return` or a top-level call sees is an
    # argument of its function's (single) block or the result of an op in it.
    function source(v, depth)
        MLIR.IR.is_block_arg(v) && return MLIR.IR.block_arg_num(v) + 1
        (depth > 16 || !MLIR.IR.is_op_res(v)) && return nothing
        call = MLIR.IR.op_owner(v)
        MLIR.IR.name(call) == "func.call" || return nothing
        f = get(funcs, callee(call), nothing)
        isnothing(f) && return nothing
        k = source(MLIR.IR.operand(ret(f), MLIR.IR.op_res_num(v) + 1), depth + 1)
        return isnothing(k) ? nothing : source(MLIR.IR.operand(call, k), depth + 1)
    end
    r = ret(funcs["main"])
    d = Dict{Int,Int}()
    for i in 1:MLIR.IR.noperands(r)
        k = source(MLIR.IR.operand(r, i), 0)
        isnothing(k) || (d[i] = k)
    end
    return d
end

"""
    entry_reverses_dims() -> Bool

Whether Reactant's entry point takes and returns N-d arrays with their dimensions reversed (row-major), as it has so
far. Asked of Reactant once per session, on a non-square array, rather than assumed.
"""
function entry_reverses_dims()
    r = ENTRY_REVERSES[]
    isnothing(r) || return r
    probe = Reactant.to_rarray(zeros(Float32, 2, 3))
    ins = with_context(ctx -> first(main_signature(trace_module(ctx, x -> x .+ 1.0f0, (probe,)))))
    r = only(ins) == (3, 2) ? true : only(ins) == (2, 3) ? false :
        error("KernelDispatch: Reactant's entry point takes a 2×3 array as $(only(ins)); expected (2, 3) or (3, 2)")
    ENTRY_REVERSES[] = r
    return r
end

const ENTRY_REVERSES = Ref{Union{Nothing,Bool}}(nothing)
