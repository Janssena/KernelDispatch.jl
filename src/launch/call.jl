# Calling an op and its binaries: `op(args...)`, `call_binary` and `run_binary`.

"""
    (op::AbstractKernelOp)(args...)

Run `op`: [`host`](@ref) on host arrays (and, with a warning, on a device no kernel exists for);
[`forward`](@ref) with the selected kernel on device arrays. On a device there is no silent fallback:
a missing kernel is an error, not a 10–100× slowdown behind a correct answer.
"""
function (op::AbstractKernelOp)(args...)
    a = _first_array(args)
    isnothing(a) && throw(ArgumentError("op `:$(opname(op))` was called without any array argument"))
    be = backend_of(a)
    be isa CPUBackend && return host(op, args...)
    if be isa UnknownBackend
        @warn "Unrecognised device backend for op `:$(opname(op))`; falling back to its host path." maxlog = 1
        return host(op, args...)
    end

    (traced_autodiff(a) && !KERNEL_IN_TRACED_AUTODIFF[]) && return traced_autodiff_call(op, a, args)

    return forward(op, args...)
end

"""
    call_binary(op, kernel, name, args...; key=variant_key(op, kernel, args...), extent, check_types=true) -> Tuple

Launch binary `name` of the variant for `key`, binding `(args..., extras(op, kernel, binary)...)`
IN THE ORDER GIVEN: an [`OutArray`](@ref) is allocated (or a traced result), an array is bound in place,
an [`InOutArray`](@ref) is an array the kernel updates (returned too), a number by value, a `Val` not at all. Returns the
outputs, in the order of the `OutArray`s and `InOutArray`s. Getting the order
right is the caller's job.

It launches `cld.(extent, tile)` threadgroups: the problem size `extent` (an integer or a tuple of up to
three axes, required) divided by what one threadgroup of the binary covers, its `tile`.

The arguments are checked against the binary's `signature` (see [`KernelBinary`](@ref)): a launch whose types are not
the ones it was compiled for throws, naming the argument. `check_types=false` skips that check.

The op-level layer: it finds the binary and its [`extras`](@ref), then [`run_binary`](@ref) does the
rest. The outputs are picked from `args` alone: `extras` (which may read `KernelBinary.params`, typed
only at run time) are only bound, so whatever they return never reaches the result's type. They must
therefore not contain `OutArray`s.
"""
function call_binary(
    op::AbstractKernelOp, k::AbstractKernel, name::Symbol, args...;
    key::Tuple=variant_key(op, k, args...), extent=nothing, check_types::Bool=true
)
    _check_extent(op, k, extent)
    b = _binary(op, k, name, key)
    
    return run_binary(
        b, args...; extent, extras=extras(op, k, b), label=name, check_types
    )
end

# `extent` is required: a call without one throws rather than guess.
_check_extent(op, k, extent) = isnothing(extent) && throw(ArgumentError(
    "no launch size for kernel `:$(kernelname(k))` of op `:$(opname(op))`: pass `extent=` (the " *
    "problem size, divided by the binary's `tile`) to `call_binary`"))

# The binary `name` of the variant for `key`.
function _binary(op::AbstractKernelOp, k::AbstractKernel, name::Symbol, key::Tuple)
    v = variant(op, k, key)
    return get(v, name) do
        throw(
            ArgumentError(
                "variant $key of kernel `:$(kernelname(k))` has no binary `:$name`; " *
                "it has $(sort(collect(keys(v))))"
            )
        )
    end
end

"""
    run_binary(b::KernelBinary, args...; extent, extras=(), label=Symbol(b.entry), check_types=true) -> Tuple

Launch `b` on `args` and return the outputs: `execute(prepare_launch(b, args...; …))`. The
binary-level layer under [`call_binary`](@ref), which adds the registry lookup; call it directly to run
a binary that is not registered (a tuner's candidate). Eager or traced, like `call_binary`.
"""
run_binary(b::KernelBinary, args...; kwargs...) = execute(prepare_launch(b, args...; kwargs...))
