# Enzyme-JAX cannot differentiate a kernel's custom call (EnzymeAD/Enzyme#2516). Until it can, a program whose
# differentiated code calls a kernel op is compiled in two stages (the Reactant extension does the MLIR work):
#
#   1. Trace it, with every kernel call inside autodiff replaced by a call to a differentiable stand-in
#      (`traced_vjp_call`, which records a `VJPSite`). Run Enzyme. Point each stand-in's calls at a function that runs
#      the op's `forward`, and each of Enzyme's derivatives of a stand-in at one that runs its `backward`
#      (`plan_redirects` decides and checks; the extension rewrites).
#   2. Compile the result with Reactant's full pipeline.

using Base.ScopedValues: ScopedValue, with

# One kernel call traced inside autodiff by the first stage of `compile_autodiff`: the names of its stand-in
# function and of the functions that replace the stand-in (`fwd`) and Enzyme's derivative of it (`bwd`), and the number
# of operands the stand-in takes. `label` names the call in errors.
struct VJPSite
    label::String
    standin::String
    fwd::String
    bwd::String
    nprimal::Int
end
VJPSite(label, standin, fwd, bwd) = VJPSite(label, standin, fwd, bwd, 0)

# `:detect`: a kernel call inside autodiff aborts the trace with an error, so `compile_traced` can switch to the two
# stages; `detected` records that it did, whatever the traced code does with the error. `:standin`: the call becomes
# a stand-in, recorded in `sites`; `masks[i]` says which packs of call site `i` its backward keeps (all, when absent).
struct TwoStageTrace
    mode::Symbol
    sites::Vector{VJPSite}
    detected::Base.RefValue{Bool}
    masks::Dict{Int,Any}
end

const TWO_STAGE = ScopedValue{Union{Nothing,TwoStageTrace}}(nothing)

needs_two_stage(s::TwoStageTrace, label) = (s.detected[] = true; error("$label is called inside autodiff " *
    "(KernelDispatch.compile_traced catches this and compiles in two stages)"))

# Run `f(session)` with a fresh `TwoStageTrace` in `mode` (`:detect` or `:standin`) as the current session. Sessions do
# not nest.
function with_two_stage(f, mode::Symbol, masks=Dict{Int,Any}())
    isnothing(TWO_STAGE[]) || error("KernelDispatch: a traced-autodiff compile is already running in this task " *
        "(compile_autodiff / KernelDispatch.@compile do not nest)"
    )
    s = TwoStageTrace(mode, VJPSite[], Ref(false), masks)
    return with(() -> f(s), TWO_STAGE => s)
end

throw_traced_autodiff(what::AbstractString) = throw(ArgumentError(
    "$what cannot be differentiated under Reactant's own `@compile`/`@jit`: Enzyme-JAX cannot differentiate the " *
    "kernel's custom call (no custom reverse rules yet; see EnzymeAD/Enzyme#2516). Compile the program with " *
    "`KernelDispatch.@compile f(args...)` (or `KernelDispatch.compile_autodiff(f, args...)`) instead, which runs the " *
    "op's `backward` for the call, or switch the kernel off for programs that are differentiated. " *
    "`KernelDispatch.KERNEL_IN_TRACED_AUTODIFF[] = true` disables this check once Enzyme-JAX supports it."
))

struct OpForward{O,K}
    op::O
    kernel::K
end
(f::OpForward)(args...) = forward(f.op, f.kernel, args...)

struct OpBackward{O,K}
    op::O
    kernel::K
end
(b::OpBackward)(args, outs, cotangents) = backward(b.op, b.kernel, args, outs, cotangents)

"""
    traced_autodiff_call(op, a, args::Tuple)

What an op call `op(args...)` traced inside Reactant autodiff does (`a` is its first array argument). Under Reactant's
own `@compile`/`@jit` it throws an `ArgumentError` saying the kernel cannot be differentiated there. While
[`KernelDispatch.@compile`](@ref KernelDispatch.@compile) or [`compile_autodiff`](@ref) traces, it calls
[`traced_vjp_call`](@ref) with the op's [`forward`](@ref) and [`backward`](@ref) for the selected kernel.
"""
function traced_autodiff_call(op, a, args::Tuple)
    s = TWO_STAGE[]
    isnothing(s) && throw_traced_autodiff("op `:$(opname(op))`")
    s.mode === :detect && needs_two_stage(s, "op `:$(opname(op))`")
    # The kernel selected NOW. This can run in a world that predates the latest `use_kernel!`, where
    # `selected_kernel` would (rightly, for compiled callers) refuse as stale.
    k = Base.invokelatest(selected_kernel, op)
    return traced_vjp_call(
        OpForward(op, k), 
        OpBackward(op, k), 
        args, 
        "op `:$(opname(op))`, kernel `:$(kernelname(k))`"
    )
end

"""
    traced_vjp_call(fwd, bwd, args::Tuple, label) -> fwd(args...)

Inside a function traced by [`compile_autodiff`](@ref) / [`KernelDispatch.@compile`](@ref KernelDispatch.@compile):
`fwd(args...)`, differentiated by `bwd(args, outs, cotangents)` instead of by Enzyme. `fwd` returns an array or a tuple
of floating-point arrays; `bwd` gets `args`, the outputs of a recomputed `fwd` and their cotangents (shaped like the
outputs), and returns one gradient per argument (`nothing` for none). Traced arrays may sit at any depth of `Tuple` /
`NamedTuple` arguments; gradients follow the same structure, and a `nothing` or a field left out of a `NamedTuple`
gradient means zeros (a field the argument does not have is an error). Complex arguments are not supported. `label`
names the call in errors.

This is what a kernel op call does there ([`traced_autodiff_call`](@ref)); the Reactant extension implements it. Outside
such a trace it throws.
"""
function traced_vjp_call end

"""
    compile_autodiff(f, args...; fn_kwargs=(;), kwargs...) -> compiled

Compile `f(args...)`, a function whose body takes Enzyme derivatives (`Enzyme.gradient`, `Enzyme.autodiff`) through
kernel ops, into a callable `compiled(args...)`, as `Reactant.@compile f(args...)` would. Unlike Reactant's `@compile`,
a kernel op called inside the differentiated code is allowed: its derivative is the op's own [`backward`](@ref), run
with the kernel selected when compiling. [`KernelDispatch.@compile`](@ref KernelDispatch.@compile) calls this when it
is needed; call it directly to always compile in two stages.

Needs Reactant (it lives in its extension) and Enzyme, which `f` uses. `args` are whatever `Reactant.@compile` takes:
Reactant arrays and numbers (`Reactant.to_rarray`) in any structure, Lux parameters and a `ReactantRNG` included;
`compiled` must be called with arguments of the same structure, types and sizes, with one array wherever one array was
at several places when compiling. Arrays `f` updates (in place, an RNG's seed, a mutable struct's field) are written
back, as Reactant does; an update that changes an array's size or element type, or stores a device array where there was
none, is refused. So are device arrays `f` captures instead of taking as arguments (pass them as arguments). `fn_kwargs`
are keyword arguments of `f`, fixed when compiling (`compiled` takes none); they cannot hold device arrays. `kwargs`
(`sync`, `compile_options`, ...) go to Reactant's compile of the second stage.

How it works: while tracing, each kernel op call inside autodiff becomes a call to a differentiable stand-in function
([`traced_vjp_call`](@ref)). Reactant's passes and Enzyme run; Enzyme generates a derivative function for each
stand-in. The stand-in's calls are then pointed at the op's `forward` and its derivative's calls at the op's `backward`,
after CHECKING each signature (a mismatch is an error, never a wrong gradient). The result is compiled with Reactant's
full pipeline. A call's floating-point array arguments are packed into one buffer per element type, so which outputs
are used or which arguments are constant at that call can change the derivative's signature only by leaving out a whole
buffer; then the first stage traces `f` a second time, with a backward shaped to match. A kernel's `backward` gets the
recomputed outputs of its `forward`; XLA merges that recomputation with the original call.

Forward-mode derivatives (`Enzyme.Forward`) through a kernel are not supported (an op has no forward-mode rule) and are
refused when compiling.

See also [`code_autodiff`](@ref).
"""
function compile_autodiff end

"""
    code_autodiff(f, args...; fn_kwargs=(;)) -> String

The MLIR [`compile_autodiff`](@ref) compiles for `f(args...)`: after Enzyme, with every kernel stand-in replaced by its
op's `forward` and `backward`, before the rest of Reactant's optimization pipeline. For inspection.
"""
function code_autodiff end

"""
    compile_traced(f, args...; fn_kwargs=(;), kwargs...) -> compiled

What [`KernelDispatch.@compile`](@ref KernelDispatch.@compile) calls: `Reactant.Compiler.compile(f, args; fn_kwargs,
kwargs...)`, unless tracing `f` reaches a kernel op inside autodiff, in which case the trace stops there and
[`compile_autodiff`](@ref)`(f, args...; fn_kwargs, kwargs...)` compiles it instead. Needs Reactant.
"""
function compile_traced end

"""
    KernelDispatch.@compile [key=value ...] f(args...)

`Reactant.@compile`, but a program whose differentiated code calls kernel ops compiles too (through
[`compile_autodiff`](@ref)), each kernel call differentiated by its op's [`backward`](@ref). A program without such
calls is compiled by Reactant exactly as `Reactant.@compile` would, traced once. Options go to Reactant
(`sync=true`, `compile_options=...`); give them as keywords before the call, as for `Reactant.@compile`.

The call is read as `Reactant.@compile` reads it. Broadcast calls (`f.(x)`, `x .+ y`) work, and so do keyword arguments
(`f(x; k=2)`): their values are fixed when compiling, and the compiled program is called with the positional arguments
only. Pass device arrays positionally: Reactant does not support them as keywords.

Not exported (it would clash with `Reactant.@compile`): write `KernelDispatch.@compile`.

Code that calls `Reactant.@compile` itself (a training loop in another package) is not reached by this macro: such a
compile still throws the error that names it.
"""
macro compile(exs...)
    isempty(exs) && throw(ArgumentError("`KernelDispatch.@compile` expects a call: `@compile [key=value ...] f(args...)`"))
    call, opts = exs[end], exs[1:end-1]
    f, args, fnkws = _split_call(call, __module__)
    _kws = map(opts) do o
        Meta.isexpr(o, :(=)) && o.args[1] isa Symbol ||
            throw(ArgumentError("`KernelDispatch.@compile`: options are `key=value`, got `$o`"))
        Expr(:kw, o.args[1], esc(o.args[2]))
    end

    kws = [_kws...]
    # The compiled function's keywords, apart from the options for Reactant.
    isempty(fnkws) || push!(kws, Expr(:kw, :fn_kwargs, Expr(:tuple, Expr(:parameters, fnkws...))))
    return :($compile_traced($f, $(args...); $(kws...)))
end

# `call` as `@compile` takes it, read as `Reactant.@compile` reads it: -> (the function, the positional arguments, the
# keyword arguments), escaped. A broadcast call `f.(x)` or `x .+ y` is a call of `BroadcastFunction`.
function _split_call(call, mod::Module)
    broadcasted(f) = :($(Base.Broadcast.BroadcastFunction)($(esc(f))))
    if Meta.isexpr(call, :call)
        name, rest = call.args[1], call.args[2:end]
        dotted = name isa Symbol && length(string(name)) > 1 && startswith(string(name), '.') && !isdefined(mod, name)
        f = dotted ? broadcasted(Symbol(string(name)[2:end])) : esc(name)
    elseif Meta.isexpr(call, :., 2) && Meta.isexpr(call.args[2], :tuple)
        f, rest = broadcasted(call.args[1]), call.args[2].args
    else
        throw(ArgumentError("`KernelDispatch.@compile` expects a call `f(args...)` last, got `$call`"))
    end
    keywords = Any[e for a in rest if Meta.isexpr(a, :parameters) for e in a.args] # after `;`
    append!(keywords, filter(Base.Fix2(Meta.isexpr, :kw), rest)) # `k=v` among the arguments
    positional = filter(rest) do a
        !Meta.isexpr(a, :parameters) && !Meta.isexpr(a, :kw)
    end

    return f, [esc(a) for a in positional], [esc(k) for k in keywords]
end

# Everything below may run inside traced code, where Reactant turns a `Vector{Any}` into a traced array: it builds
# tuples. Flattening itself runs natively (in the extension's stand-in emission), so it may use vectors.

struct Leaf
    i::Int
end

#     flatten_args(x, isleaf) -> (leaves::Tuple, tree, paths::Tuple)
#
# The values `isleaf` picks out of `x`, looking through `Tuple`s and `NamedTuple`s only; `tree` is `x` with each one
# replaced by a `Leaf` (see `rebuild`), and `paths[i]` the keys that lead from `x` to leaf `i`.
function flatten_args(x, isleaf)
    leaves, paths = Any[], Any[]
    tree = _flatten(x, isleaf, leaves, paths, ())
    return Tuple(leaves), tree, Tuple(paths)
end

function _flatten(x, isleaf, leaves, paths, path)
    if isleaf(x)
        push!(leaves, x)
        push!(paths, path)
        return Leaf(length(leaves))
    elseif x isa Tuple
        return ntuple(i -> _flatten(x[i], isleaf, leaves, paths, (path..., i)), length(x))
    elseif x isa NamedTuple
        return NamedTuple{keys(x)}(ntuple(i -> _flatten(x[i], isleaf, leaves, paths, (path..., keys(x)[i])), length(x)))
    end
    return x
end

# The inverse of `flatten_args`: `tree` with each `Leaf(i)` replaced by `leaves[i]`.
rebuild(t::Leaf, leaves) = leaves[t.i]
rebuild(t::Tuple, leaves) = map(x -> rebuild(x, leaves), t)
rebuild(t::NamedTuple, leaves) = map(x -> rebuild(x, leaves), t)
rebuild(t, leaves) = t

# The part of gradient `g` at `path` (keys as in `flatten_args`), or `nothing` when `g` has none there: a `nothing` on the
# way, or a `NamedTuple` that leaves the field out (as `backward` may, for fields without a gradient).
gradient_at(g, ::Tuple{}) = g

function gradient_at(g, path::Tuple)
    isnothing(g) && return nothing
    k = first(path)

    if k isa Symbol
        g isa NamedTuple || throw(ArgumentError("a gradient for a NamedTuple argument is a $(typeof(g))"))
        haskey(g, k) || return nothing
    end

    return gradient_at(g[k], Base.tail(path))
end

# Throw unless gradient `g` has the shape of `tree` (an argument as `flatten_args` returns it) wherever `tree` holds a
# leaf: a `Tuple` of the same length for a `Tuple`, a `NamedTuple` naming only the argument's fields for a `NamedTuple`.
# A `nothing` anywhere means zeros. A misspelled field would otherwise pass for one left out, and give zeros.
function check_gradient(g, tree, label, path)
    (isnothing(g) || !(tree isa Union{Tuple,NamedTuple}) || !has_leaf(tree)) && return nothing
    
    if tree isa NamedTuple
        g isa NamedTuple || throw(ArgumentError("the backward of $label returned a $(typeof(g)) as the gradient of " *
            "the NamedTuple argument at $path"))
        extra = filter(Base.Fix1(!haskey, tree), keys(g))
        isempty(extra) || throw(ArgumentError("the backward of $label returned a gradient with field(s) " *
            "$(join(extra, ", ")) for the argument at $path, whose fields are $(join(keys(tree), ", "))"
        ))
        foreach(k -> check_gradient(g[k], tree[k], label, (path..., k)), keys(g))
    else
        g isa Tuple && length(g) == length(tree) || throw(ArgumentError("the backward of $label returned " *
            "$(g isa Tuple ? "$(length(g)) gradients" : "a $(typeof(g))") as the gradient of the argument at $path, " *
            "a Tuple of $(length(tree))"
        ))
        foreach(i -> check_gradient(g[i], tree[i], label, (path..., i)), ntuple(identity, length(tree)))
    end

    return nothing
end

has_leaf(::Leaf) = true
has_leaf(t::Union{Tuple,NamedTuple}) = any(has_leaf, values(t))
has_leaf(t) = false

# A layout is `((T, ((leaf, dims, scalar), ...)), ...)`: per element type, which leaves (by index), their sizes, and
# whether the leaf is a scalar (a traced number, rebuilt as one) rather than an array.

# A plain array for `x`. Hook for array types whose `vec` / `reshape` / slices are lazy wrappers that a traced function
# cannot return (the Reactant extension adds a method for traced arrays).
materialize(x) = x

# The layout of the leaves `specs` describes: `specs[i]` is `(T, dims, scalar)` for a leaf to pack, `nothing` for one that
# is not packed.
function pack_layout(specs)
    Ts = unique(s[1] for s in specs if !isnothing(s))
    return Tuple(map(Ts) do T
        inds = filter(i -> !isnothing(specs[i]) && specs[i][1] === T, eachindex(specs))
        (T, Tuple((i, specs[i][2], specs[i][3]) for i in inds))
    end)
end

packlen(ents) = sum(e -> prod(e[2]; init=1), ents; init=0)

#     find_slot(layout, i) -> (pack, offset, dims, scalar, whole) or nothing
#
# Where leaf `i` lives in `layout`; `whole` when it is the pack's only entry.
function find_slot(layout, i)
    for (p, (_, ents)) in enumerate(layout)
        off = 0
        for (j, dims, scalar) in ents
            j == i && return (p, off, dims, scalar, length(ents) == 1)
            off += prod(dims; init=1)
        end
    end
    return nothing
end

pack_vec(x::AbstractArray) = materialize(vec(materialize(x)))
pack_vec(x::Number) = fill(x, 1)

# One vector per element type of `layout`: its leaves flattened and concatenated, in order.
pack(leaves, layout) = map(layout) do (T, ents)
    length(ents) == 1 && return pack_vec(leaves[ents[1][1]])
    return materialize(vcat(map(e -> pack_vec(leaves[e[1]]), ents)...))
end

unpack_scalar(v) = v[1]
function unpack_slot(packs, (p, off, dims, scalar, whole))
    v = whole ? packs[p] : materialize(packs[p][off+1:off+prod(dims; init=1)])
    scalar && return unpack_scalar(v)
    return materialize(reshape(v, dims))
end

# The `n` leaves `layout` describes, cut out of `packs`, as an `n`-tuple (`nothing` for a leaf not in the layout).
unpack(packs, layout, n) = ntuple(n) do i
    slot = find_slot(layout, i)
    isnothing(slot) ? nothing : unpack_slot(packs, slot)
end

# The name Enzyme gives its reverse-mode derivative of function `standin`.
reverse_name(standin::AbstractString) = "diffe" * standin

#     trim_masks(derivative, backward, nprimal) -> (inmask, outmask) or nothing
#
# Enzyme drops a whole pack from its derivative of a stand-in when every argument of the pack is constant at that call
# (its gradient result), or no output of the pack is used (its cotangent operand). `derivative` and `backward` are
# `(inputs, results)` type texts: of Enzyme's derivative, and of the backward that keeps every pack. The `masks` say which
# gradient results and which cotangent operands the derivative keeps; packs differ in element type, so their types tell
# them apart. `nothing` when the derivative is not the backward with some of them left out.
function trim_masks(derivative, backward, nprimal::Integer)
    inputs, results = derivative
    allinputs, allresults = backward
    length(inputs) >= nprimal && inputs[1:nprimal] == allinputs[1:nprimal] || return nothing
    inmask = _kept(results, allresults)
    outmask = _kept(inputs[nprimal+1:end], allinputs[nprimal+1:end])
    return (isnothing(inmask) || isnothing(outmask)) ? nothing : (inmask, outmask)
end

# Which entries of `full` (all different) make up `sub`, in order.
function _kept(sub, full)
    mask = Tuple(Bool[x in sub for x in full])
    return [x for (x, keep) in zip(full, mask) if keep] == sub ? mask : nothing
end

#     plan_redirects(sites, functypes) -> (targets::Dict{String,String}, errors::Vector{String})
#
# Given the `VJPSite`s of a trace and the functions of the module after Enzyme (`functypes`: name => function type, as
# text), which callee to replace by which: each stand-in by its site's `fwd`, each of Enzyme's derivatives of a stand-in
# by its `bwd`. A replacement is planned only where the two functions have the same type; everything that cannot be
# replaced is an error: a type mismatch, a missing function, or a function Enzyme generated from a stand-in other than
# its reverse derivative (a forward-mode derivative, say).
function plan_redirects(sites, functypes::AbstractDict{<:AbstractString,<:AbstractString})
    targets, errors = Dict{String,String}(), String[]
    for s in sites
        rev = reverse_name(s.standin)
        for n in keys(functypes)
            (n == s.standin || n == rev || !occursin(s.standin, n)) && continue
            push!(errors, "$(s.label): Enzyme generated `$n` from the stand-in, which has no replacement" *
                (startswith(n, "fwddiffe") ? " (a forward-mode derivative: kernel ops support reverse mode only)" : "")
            )
        end
        if haskey(functypes, s.standin)
            if !haskey(functypes, s.fwd)
                push!(errors, "$(s.label): the forward function `$(s.fwd)` is missing")
            elseif functypes[s.standin] == functypes[s.fwd]
                targets[s.standin] = s.fwd
            else
                push!(errors, "$(s.label): the stand-in has type\n    $(functypes[s.standin])\n  the forward has\n" *
                    "    $(functypes[s.fwd])"
                )
            end
        end
        haskey(functypes, rev) || continue                    # not differentiated (no active argument): forward only
        if !haskey(functypes, s.bwd)
            push!(errors, "$(s.label): the backward function `$(s.bwd)` is missing")
        elseif functypes[rev] == functypes[s.bwd]
            targets[rev] = s.bwd
        else
            push!(errors, "$(s.label): Enzyme's derivative has type\n    $(functypes[rev])\n  the backward has\n" *
                "    $(functypes[s.bwd])"
            )
        end
    end

    return targets, errors
end
