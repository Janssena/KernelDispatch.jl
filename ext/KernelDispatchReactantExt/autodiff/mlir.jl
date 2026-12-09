# Reading and rewriting the MLIR module of the two-stage compile (`autodiff/`), and what is derived from it. These are
# plain `MLIR.IR` calls, which Reactant documents only as generated bindings with no stability promise, so a Reactant
# upgrade can still break this file; it is kept apart from `compat.jl` because it is our own logic over those bindings,
# not a shim over a Reactant name.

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
