# The two stages of `KD.Experimental.compile_autodiff`, and `KD.Experimental.compile_traced` (what `KD.Experimental.@compile` calls).
#
# Stage 1 traces `f` on its arguments as Reactant's own compile does (`FlatProgram`), with its kernel calls as stand-ins,
# runs Reactant's passes up to and including Enzyme, redirects the stand-ins (rewrite.jl) and prints the module. Its
# `main` takes the device arrays of the arguments and returns those of the result, followed by those `f` updated. Stage 2
# compiles a function of the SAME arguments that calls that text (`Ops.hlo_call`) with Reactant's full pipeline, puts the
# results into the first stage's result and writes the updates into the arguments. So Reactant itself takes the arguments
# apart, builds the result and writes back in place, and nothing here rebuilds a user's types.

using ScopedValues: ScopedValue, with

# Stage 1's entry point: `f(args...)`, returning the device arrays of its result, then the new value of every one of the
# arguments' that `f` updated. `FIRST_STAGE` takes what stage 2 needs: not a field, as Reactant walks those.
struct FlatProgram{F}
    f::F
end

const FIRST_STAGE = ScopedValue{Union{Nothing,Base.RefValue{Any}}}(nothing)

function (p::FlatProgram)(args...; kwargs...)
    entry = native(_entry, args)
    out = p.f(args...; kwargs...)
    return native(_flat_results, args, entry, out)
end

# The arguments' traced arrays before `f` runs: each once, the paths to it, and its value.
function _entry(args)
    leaves, paths = traced_leaves(args)
    return leaves, paths, map(mlir_value, leaves)
end

_dims(x) = x isa Number ? () : size(x)

function _flat_results(args, (leaves, paths, entry), out)
    # An array `f` put where there was none has nowhere to be written back to: refuse it rather than drop it.
    for ps in last(traced_leaves(args)), path in ps
        any(k -> any(p -> length(p) <= length(path) && path[1:length(p)] == p, k), paths) || throw(ArgumentError(
            "compile_autodiff: `f` stored a new device array in its arguments, at path $path; only arrays that were " *
            "there when `f` was called can be updated"
        ))
    end
    # Updated: bound to a new value (Reactant's traced autodiff rebinds its arguments even when it leaves them as they
    # are, so `_first_stage` keeps only those the optimized program does not return unchanged), or replaced by another
    # array where it was held (a mutable struct's field, a `Dict` entry).
    updated, values = Int[], Any[]
    for (k, leaf) in enumerate(leaves)
        now = _held(args, paths[k], leaf)
        now === leaf && mlir_value(leaf) === entry[k] && continue
        push!(updated, k)
        push!(values, _replacement(now, leaf, first(paths[k])))
    end
    outleaves = first(traced_leaves(out))
    # Fresh wrappers: Reactant returns each result object once, and treats an argument object specially.
    res = (map(_template, outleaves)..., map(_template, values)...)
    FIRST_STAGE[][] = (; out, outleaves, paths, updated, indims=map(_dims, leaves), resdims=map(_dims, res))
    return res
end

# What the arguments hold now where they held `leaf`.
function _held(args, paths, leaf)
    for path in paths
        v = try
            at_path(args, path)
        catch
            nothing
        end
        v === leaf || return v
    end
    return leaf
end

function _replacement(now, leaf, path)
    is_traced(now) && KD.realtype(eltype(now)) === KD.realtype(eltype(leaf)) && _dims(now) == _dims(leaf) &&
        return materialize_leaf(now)
    throw(ArgumentError("compile_autodiff: `f` replaced the device array at argument path $path, a " *
        "$(KD.realtype(eltype(leaf))) array of size $(_dims(leaf)), with $(is_traced(now) ?
        "a $(KD.realtype(eltype(now))) array of size $(_dims(now))" : "a $(typeof(now))"); it can only be updated by one of " *
        "the same element type and size"
    ))
end

# The text's `main` takes and returns N-d arrays reversed when Reactant's entry points do (`entry_reverses_dims`);
# `_entry_perm` checks each against its Julia size and says whether to reverse it.
function _entry_perm(julia::Tuple, entry::Tuple, rev::Bool, what)
    want = (rev && length(julia) > 1) ? reverse(julia) : julia
    entry == want || error(
        "KernelDispatch: the compiled program's $what has dimensions $entry for an array of size " *
        "$julia (expected $want)"
    )
    return rev && length(julia) > 1
end
_revd(a, r::Bool) = r ? permutedims(a, ntuple(i -> ndims(a) + 1 - i, ndims(a))) : a

# What stage 2 needs besides the text. `params[p]` is where in the arguments `main`'s parameter `p` comes from, `out` is
# stage 1's result, `outleaves` its traced arrays (the first results of `main`), and `writeback` the (result, path) of
# each argument array `f` updates. Read from `SECOND_STAGE`, not passed in: Reactant would trace it as an argument.
struct SecondStage
    params::Vector{Any}
    inrev::Vector{Bool}
    outrev::Vector{Bool}
    out::Any
    outleaves::Vector{Any}
    writeback::Vector{Any}
end
const SECOND_STAGE = ScopedValue{Union{Nothing,SecondStage}}(nothing)

# Stage 2's traced function.
_second(text, args...) = native(_run_second, text, args)

function _run_second(text, args)
    p = SECOND_STAGE[]
    leaves, paths = traced_leaves(args)
    at(path) = leaves[findfirst(ps -> path in ps, paths)]
    res = call_text(text, [_revd(at(path), r) for (path, r) in zip(p.params, p.inrev)]...)
    vals = [materialize_leaf(_revd(res[i], p.outrev[i])) for i in eachindex(p.outrev)]
    for (k, leaf) in enumerate(p.outleaves)
        set_value!(leaf, mlir_value(vals[k]); forget_paths=true)       # stage 1's object, now holding this trace's value
    end
    for (j, path) in p.writeback
        set_value!(at(path), mlir_value(vals[j]))                      # an argument updated in place: Reactant writes it
    end

    return p.out
end

# Stage 1: -> (text, SecondStage, number of parameters, shared), `shared` listing the paths of each array that is at
# several places in the arguments. `masks` says which packs of which call site Enzyme's derivative
# keeps (see `trimmed_sites`); when the first trace finds trimmed ones, a second trace shapes the backwards to them.
function _first_stage(f, args, fn_kwargs, kwargs, masks=Dict{Int,Any}())
    # Keywords are fixed when compiling, as in Reactant: a device array there would not be an argument of the program.
    isempty(reactant_paths(fn_kwargs; traced=false)) || throw(ArgumentError(
        "compile_autodiff: a keyword argument holds a device array; pass device arrays as positional arguments"))
    params = reactant_paths(args; traced=false)      # `main`'s parameters, in order
    prog, record = FlatProgram(f), Ref{Any}(nothing)
    rev = entry_reverses_dims()
    opts = compile_options(kwargs)
    stage = with_two_stage(:standin, masks) do session
        with_context() do ctx
            mod = with(() -> trace_module(ctx, prog, args; fn_kwargs), FIRST_STAGE => record)
            run_pipeline!(mod, pre_enzyme_pipeline(opts), "kd_enzyme")
            if isempty(masks)
                trimmed = trimmed_sites(mod, session.sites)
                isempty(trimmed) || return trimmed
            end
            redirect!(mod, session.sites)
            run_pipeline!(mod, "symbol-dce", "kd_symbol_dce")
            (module_text(mod), main_signature(mod)..., passthrough_results(mod))
        end
    end
    stage isa Dict && return _first_stage(f, args, fn_kwargs, kwargs, stage)
    text, ins, outs, passthrough = stage
    rec = record[]
    length(ins) == length(params) == length(rec.paths) || throw(ArgumentError(
        "compile_autodiff: the traced program has $(length(ins)) parameters for the $(length(params)) device arrays in " *
        "the arguments: `f` captures device arrays; pass them as arguments"
    ))

    # The parameter each of the arguments' arrays is.
    param_of = map(ps -> findfirst(in(ps), params)::Int, rec.paths)
    leaf_of = invperm(param_of)
    inrev = Bool[_entry_perm(rec.indims[leaf_of[i]], ins[i], rev, "input $i") for i in eachindex(params)]
    nres = length(rec.resdims)
    length(outs) >= nres || error("KernelDispatch: the compiled program has $(length(outs)) results; expected at least $nres")
    outrev = Bool[_entry_perm(rec.resdims[i], outs[i], rev, "result $i") for i in 1:nres]
    nout = length(rec.outleaves)
    writeback = Any[(nout + j, params[param_of[k]]) for (j, k) in enumerate(rec.updated)
        if get(passthrough, nout + j, 0) != param_of[k]]
    plan = SecondStage(Any[params...], inrev, outrev, rec.out, Any[rec.outleaves...], writeback)

    return text, plan, length(params), Any[ps for ps in rec.paths if length(ps) > 1]
end

struct CompiledAutodiff{T}
    thunk::T
    text::String
    nin::Int
    nout::Int
    nupdated::Int
    shared::Vector{Any}
end
function (c::CompiledAutodiff)(args...)
    # One array in several places when compiling is one parameter of the program (as in Reactant): different arrays there
    # now would all but one be ignored. The reverse (one array passed for two parameters) is fine.
    for ps in c.shared
        a = at_path(args, first(ps))
        all(p -> at_path(args, p) === a, ps) || throw(ArgumentError(
            "this compile_autodiff program was compiled with one array at the argument paths $(join(ps, " and ")); " *
            "it takes one array there, not different ones"
        ))
    end
    return c.thunk(c.text, args...)
end
Base.show(io::IO, c::CompiledAutodiff) = print(io, "KernelDispatch.Experimental.compile_autodiff program ($(c.nin) arrays in, ",
    "$(c.nout) out", c.nupdated == 0 ? "" : ", $(c.nupdated) updated", ")")

function KD.Experimental.compile_autodiff(f, args...; fn_kwargs=(;), kwargs...)
    return with_untested_notice() do
        text, plan, nin, shared = _first_stage(f, args, fn_kwargs, kwargs)
        thunk = with(SECOND_STAGE => plan) do
            compile_program(_second, (text, args...); kwargs...)
        end
        CompiledAutodiff(thunk, text, nin, length(plan.outleaves), length(plan.writeback), shared)
    end
end

KD.Experimental.code_autodiff(f, args...; fn_kwargs=(;), kwargs...) =
    with_untested_notice(() -> first(_first_stage(f, args, fn_kwargs, kwargs)))

function KD.Experimental.compile_traced(f, args...; fn_kwargs=(;), kwargs...)
    # The flag decides, not the exception: Reactant's tracer may wrap what the kernel call threw, and user code may catch it
    # (a `try` around a kernel call), which must not leave its fallback compiled.
    thunk, two_stage = with_two_stage(:detect) do session
        try
            t = compile_program(f, args; fn_kwargs, kwargs...)
            (t, session.detected[])
        catch
            session.detected[] || rethrow()
            (nothing, true)
        end
    end
    return two_stage ? KD.Experimental.compile_autodiff(f, args...; fn_kwargs, kwargs...) : thunk
end
