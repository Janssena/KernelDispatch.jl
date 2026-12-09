# The functions an op or kernel overloads (`host`, `forward`, `backward`, `variant_key`, ...), with their defaults.

"""
`opname(op) -> Symbol`: the op's name, its identifier outside the running code: the REPL shorthand
(`use_kernel!(:Axpy, …)`), its preference key (`"kernel.<opname>"`) and its registry directory.
Default: the op type's name. Define it to keep those stable when the type is renamed.
"""
opname(op::AbstractKernelOp) = nameof(typeof(op))

"""
`kernelname(kernel) -> Symbol`: the kernel's name within its op, its identifier outside the running
code: the REPL shorthand, the value a default-kernel preference holds, its registry directory.
Default: the kernel type's name. Define it to keep those stable when the type is renamed.
"""
kernelname(k::AbstractKernel) = nameof(typeof(k))

# Appended to the errors for a missing `host`, `forward` or `backward`: a plain `f(...) = ...` in the user's module
# creates a different function, so the method they wrote is never reached.
_extend_hint(f::Symbol) = "Extend it with `import KernelDispatch: $f` (or define `KernelDispatch.$f(...)`); a plain " *
    "`$f(...) = ...` in your own module defines a different function."

"""
    host(op, args...)

The op on host arrays. Runs whatever kernel is selected: the selection applies on a device.
"""
host(op::AbstractKernelOp, args...) =
    throw(ArgumentError("op `:$(opname(op))` has no host implementation: define `host(op, args...)`, or move the " *
        "arguments to a device. " * _extend_hint(:host)))

"""
    forward(op, args...)
    forward(op, kernel, args...)

The op on device arrays. The first form runs the selected kernel. The second is defined per op and
kernel, and is required: it builds the binary's arguments from the op's (outputs as
[`OutArray`](@ref), sizes and scalars in the binary's types), launches it with
[`call_binary`](@ref) (`extent=` the problem size), and returns what the op's callers should get.

There is no working default: a binary's calling convention can't be guessed, and passing the op's
arguments through unchanged would bind them wrongly, silently. A kernel without a `forward` throws.
"""
forward(op::AbstractKernelOp, args...) = forward(op, selected_kernel(op), args...)
forward(op::AbstractKernelOp, k::AbstractKernel, args...) = throw(ArgumentError(
    "kernel `:$(kernelname(k))` of op `:$(opname(op))` has no `forward`: define " *
    "`KernelDispatch.forward(op, kernel, args...)` to build its binary's arguments (outputs as `OutArray`, " *
    "sizes and scalars in the binary's types) and launch it with `call_binary(...; extent=...)`. " * _extend_hint(:forward)
))

"""
    backward(op, kernel, args, outs, cotangents) -> Tuple

Gradients of `forward(op, kernel, args...)`, one per argument (`nothing` for one with none), given
its outputs `outs` and their `cotangents`. No default: overload it to make an op differentiable.
"""
function backward(op::AbstractKernelOp, k::AbstractKernel, args, outs, cots)
    msg = "op `:$(opname(op))` kernel `:$(kernelname(k))` has no `backward`; overload " *
        "`KernelDispatch.backward(op, kernel, args, outs, cotangents)` to differentiate it"
    names = _launch_names(op, k, args)
    length(names) > 1 && (msg *= ". The variant for these arguments has the launches " *
        join((":$n" for n in names), ", ") * ": call the backward one there with " *
        "`call_binary(op, kernel, name, ...)` and return one gradient per argument (`nothing` for one " *
        "with none)")
    throw(ArgumentError(msg * ". " * _extend_hint(:backward)))
end

# The launch names of the variant serving `args`, for the error above. Looks only at the registered
# variants: it never builds one (`build!`) just to word an error.
function _launch_names(op, k, args)
    v = try
        _lookup(op, k, variants(op, k), variant_key(op, k, args...))
    catch
        nothing
    end
    return isnothing(v) ? Symbol[] : sort(collect(keys(v)))
end

"""`variant_key(op, kernel, args...) -> Tuple`: which tuned variant serves these arguments. Default `()`."""
variant_key(::AbstractKernelOp, ::AbstractKernel, args...) = ()

"""`extras(op, kernel, binary) -> Tuple`: arguments appended to the caller's (tuning values). Default `()`."""
extras(::AbstractKernelOp, ::AbstractKernel, ::KernelBinary) = ()

"""`nearest(op, kernel, keys, key)`: a registered key to use when `key` has no exact variant, or `nothing`."""
nearest(::AbstractKernelOp, ::AbstractKernel, keys, key) = nothing

"""
`build!(op, kernel, key)`: create the variant for `key` (a lazy tune) via [`add_variant!`](@ref). 
Default: nothing. When a trace asks for a variant that does not exist yet, it runs outside the tracer 
([`untraced`](@ref)).
"""
build!(::AbstractKernelOp, ::AbstractKernel, key) = nothing

"""`source_tag(kernel) -> String`: a manifest recorded with another tag is ignored. Default `""`."""
source_tag(::AbstractKernel) = ""

"""
`cache_dir(op) -> String`: where the op's kernels keep their manifests and binaries. Default:
`ops/<Package>.<opname>` under [`cache_root`](@ref), so equally named ops from different packages
(or a script, `Main`) never share a registry.
"""
cache_dir(op::AbstractKernelOp) = joinpath(cache_root(), "ops",
    "$(nameof(Base.moduleroot(parentmodule(typeof(op))))).$(opname(op))")
