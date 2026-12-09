# Which kernel an op runs: its default, the session override (`use_kernel!`) and their introspection.

# --- selection -------------------------------------------------------------------------------------
#
# Which kernel an op runs is a METHOD, not a table entry, so it is a compile-time constant and an op
# call infers. Two layers: the op's default (`default_kernel`, defined by `@default_kernel` in the op's
# own package from a compile-time preference, so it is baked into precompile caches) and a session
# override (`_override`, redefined by `use_kernel!`, which invalidates and recompiles the callers).
# A redefinition is visible from the next top-level expression on: see `throw_stale_switch`.

"""
    default_kernel(op) -> kernel or nothing

The kernel `op` runs unless [`use_kernel!`](@ref) overrides it. Defined by [`@default_kernel`](@ref)
in the op's package; `nothing` (no default) otherwise.
"""
default_kernel(::AbstractKernelOp) = nothing

# The session override per op type, redefined by `use_kernel!`. Owned by KernelDispatch, so a switch
# never overwrites a method of the op's package.
_override(::AbstractKernelOp) = nothing

# Bumped on every switch; `_switch_epoch()` is redefined to match. They disagree exactly when the code
# running was compiled in a world from before the latest switch.
const SWITCH_EPOCH = Ref(0)
_switch_epoch() = 0

_generating_output() = ccall(:jl_generating_output, Cint, ()) == 1

function _set_override!(o::AbstractKernelOp, k::Union{Nothing,AbstractKernel})
    Base.invokelatest(_override, o) === k && return nothing      # unchanged: invalidate nothing
    _generating_output() && throw(ArgumentError(
        "kernels cannot be switched while precompiling; set the default of op `:$(opname(o))` with " *
        "`KernelDispatch.@default_kernel` (and its preference with `set_default_kernel!`) instead"))
    n = SWITCH_EPOCH[] + 1
    @eval begin
        _override(::$(typeof(o))) = $k
        _switch_epoch() = $n
    end
    SWITCH_EPOCH[] = n
    return nothing
end

"""
    use_kernel!(op, kernel_name) -> Symbol
    use_kernel!(op, kernel) -> Symbol

Select which kernel `op` runs for the rest of the session, overriding its [`default_kernel`](@ref).
`op` is the op (`Axpy()`), its type (`Axpy`) or its name (`:axpy`); the kernel is the kernel itself
(`AxpyPlain()`), registered on the way if it is new to the op, or its name (`:plain`), for a kernel
already registered or listed in the op's `@default_kernel`. Not persisted: see
[`set_default_kernel!`](@ref).

Selection is the application's decision: global per op, it affects every caller in the session, so a
library never switches. A library that needs one particular kernel calls `forward(op, kernel, args...)`.

The selection is a method, so op calls stay inferred; code calling the op recompiles on its next call.
It takes effect from the NEXT top-level expression (REPL input, script statement): later in the same
function or `begin`/`let` block the op call throws, rather than run the previous kernel. (A
`@testset` body sees it at once.) To run one call with a particular kernel, call
`forward(op, kernel, args...)` instead: no switch, no recompilation.
"""
function use_kernel!(op, k::AbstractKernel)
    o = _op(op)
    _set_override!(o, _registered(o, k))
    return kernelname(k)
end

function use_kernel!(op, kname::Symbol)
    o = _op(op)
    return use_kernel!(o, _kernel(o, kname))
end

# `k` as known to `o`, registering it if its name is free. A kernel that merely shares a known
# kernel's name must not select it.
function _registered(o::AbstractKernelOp, k::AbstractKernel)
    reg = _find_kernel(o, kernelname(k))
    isnothing(reg) && return register_kernel!(o, k)
    typeof(reg) === typeof(k) || throw(ArgumentError(
        "$(typeof(k)) can't be selected for op `:$(opname(o))`: its name `:$(kernelname(k))` belongs " *
        "to $(typeof(reg)). Give it another `kernelname`."))
    return reg
end

# The kernel named `kname`: a registered one, else one of the op's `@default_kernel` candidates
# (registered on the way); `nothing` if neither.
function _find_kernel(o::AbstractKernelOp, kname::Symbol)
    ks = get(KERNELS, opname(o), nothing)
    (isnothing(ks) || !haskey(ks, kname)) || return ks[kname]
    i = findfirst(k -> kernelname(k) === kname, default_candidates(o))
    return isnothing(i) ? nothing : register_kernel!(o, default_candidates(o)[i])
end

function _kernel(o::AbstractKernelOp, kname::Symbol)
    k = _find_kernel(o, kname)
    isnothing(k) || return k
    known = union(keys(get(KERNELS, opname(o), Dict{Symbol,AbstractKernel}())),
        map(kernelname, default_candidates(o)))
    throw(ArgumentError("op `:$(opname(o))` has no kernel `:$kname`. Kernels: " * _names(known)))
end

"""`reset_kernel!(op)`: drop the [`use_kernel!`](@ref) override; `op` runs its default again."""
reset_kernel!(op) = (_set_override!(_op(op), nothing); nothing)

"""`current_kernel(op) -> Symbol or nothing`: the kernel `op` runs (as of the newest world)."""
function current_kernel(op)
    k = Base.invokelatest(_selected, _op(op))
    return isnothing(k) ? nothing : kernelname(k)
end

"""`list_kernels(op)`: every kernel of `op` (registered, or one of its `@default_kernel` candidates), its variant count, and which is selected."""
function list_kernels(op)
    o = _op(op)
    foreach(k -> _find_kernel(o, kernelname(k)), default_candidates(o))
    sel = current_kernel(o)
    return [(; name=kn, nvariants=length(variants(o, k)), selected=(kn === sel))
            for (kn, k) in sort(collect(get(KERNELS, opname(o), Dict{Symbol,AbstractKernel}())); by=first)]
end

_selected(op::AbstractKernelOp) = (k = _override(op); isnothing(k) ? default_kernel(op) : k)

"""
    selected_kernel(op) -> kernel

The kernel `op` runs now: the [`use_kernel!`](@ref) override, else its [`default_kernel`](@ref). Unlike
[`current_kernel`](@ref), which returns the NAME as of the newest world, this returns the kernel itself and
is inferred, so it is what to call (and dispatch on) from code that runs the op. Throws when none is
selected, and on a call from code compiled before the latest switch (see [`use_kernel!`](@ref)).
"""
function selected_kernel(op::AbstractKernelOp)
    _switch_epoch() == SWITCH_EPOCH[] || throw_stale_switch(op)
    k = _selected(op)
    isnothing(k) && throw_no_kernel(op)
    return k
end

@noinline throw_no_kernel(op) = throw(ArgumentError(
    "no kernel selected for op `:$(opname(op))`; call `use_kernel!(:$(opname(op)), name)`, or give " *
    "the op a default with `KernelDispatch.@default_kernel`. Kernels: " *
    _names(keys(get(KERNELS, opname(op), Dict())))))

@noinline throw_stale_switch(op) = throw(ArgumentError(
    "op `:$(opname(op))` was called from code compiled before the latest kernel switch: `use_kernel!` " *
    "(or `reset_kernel!`) takes effect from the next top-level expression, not later in the same " *
    "function or block. Switch at top level, or call `forward(op, kernel, args...)` to run one call " *
    "with a particular kernel."))
