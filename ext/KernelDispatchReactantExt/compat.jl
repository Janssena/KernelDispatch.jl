# Reactant names the extension uses that Reactant does not document or export, so that a Reactant release that changes
# one breaks this file only. Each group says what it is for and, where there is one, the documented alternative that
# cannot do it yet. `test/ext/reactant/traced_vjp.test.jl` exercises them, and CI runs it on many Reactant versions.

const MLIR = Reactant.MLIR

# `TESTED_MAX` is the newest Reactant the CI sweep has passed on; a newer one gets a notice at the first two-stage compile (`with_untested_notice`).
const TESTED_MAX = v"0.2.312"

reactant_untested(version=pkgversion(Reactant)) = version !== nothing && version > TESTED_MAX

# Runs a two-stage compile (`f()`), the one place that depends on Reactant's private pass order. On a Reactant newer
# than `TESTED_MAX` it warns once per session, and again, with the likely cause, if the compile throws.
function with_untested_notice(f; version=pkgversion(Reactant))
    reactant_untested(version) || return f()
    @warn "KernelDispatch's two-stage compile (`KernelDispatch.Experimental.@compile`, `compile_autodiff`) was last tested with " *
          "Reactant $TESTED_MAX; this is $version. It copies part of Reactant's private pass order, which changes " *
          "between releases." maxlog = 1
    try
        return f()
    catch
        @warn "The two-stage compile failed on Reactant $version, newer than the last tested $TESTED_MAX: a change " *
              "in Reactant's internals (see ext/KernelDispatchReactantExt/compat.jl) may be the cause."
        rethrow()
    end
end

# --- backend and trace detection -----------------------------------------------------------------------------------

# Whether the code being traced is inside an `autodiff`. Documented: `EnzymeCore.within_autodiff`, which Reactant
# overlays to read this flag, and which is what this calls. The flag itself is only needed to *clear* it
# (`outside_autodiff`).
within_autodiff() = Reactant.EnzymeCore.within_autodiff()

# A device array (as opposed to a traced one). Documented in the partial-evaluation tutorial.
const ConcreteArray = Reactant.AbstractConcreteArray

# The name of the platform of the default client. `Reactant.XLA.platform_name` / `default_backend` are shown in the
# julia-cpu tutorial but are not in the API reference.
default_platform() = Reactant.XLA.platform_name(Reactant.XLA.default_backend())

# `x` as a plain traced array. Documented as `ReactantCore.materialize_traced_array` under "Internal utils".
materialize_array(x) = Reactant.ReactantCore.materialize_traced_array(x)

# `f(args...)` as ordinary Julia during a trace, which Reactant's tracing rewrite must not interpret. No documented
# equivalent; `Reactant.@skip_rewrite_func` marks a function for the whole session instead, which would also stop
# its callees from being traced when KernelDispatch is used from user code.
native(f, args...) = Reactant.call_with_native(f, args...)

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
