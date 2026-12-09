# Timing launches on the device (`time_binary`).

"""
    device_time(backend, items; reps) -> Float64
    device_time(backend, binary::KernelBinary, slots, grid::NTuple{3,Int}; reps) -> Float64

Seconds per repetition of `reps` repetitions of a sequence of dispatches, all back to back in ONE
command buffer (or stream segment), from the device's own timestamps. `items` are
`(binary, slots, grid)` triples in launch order, `slots` the bound arguments in slot order as
[`encode_launch`](@ref) takes them; the second form times one dispatch. No warm-up. Implemented by the
backend extension (the sequence form); most callers want [`time_binary`](@ref), which binds the slots.
"""
device_time(be::KernelBackend, items::AbstractVector; reps) = throw(ArgumentError(
    "no `device_time` for backend $(typeof(be)); load the package for that backend"
))
device_time(be::KernelBackend, b::KernelBinary, slots, grid; reps) =
    device_time(be, [(b, slots, grid)]; reps)

"""
    time_binary(l::Launch; reps=3, warmup=1) -> Float64
    time_binary(ls::AbstractVector{<:Launch}; reps=3, warmup=1) -> Float64
    time_binary(b::KernelBinary, args...; extent, extras=(), reps=3, warmup=1)
    time_binary(op, kernel, name, args...; key=variant_key(op, kernel, args...), extent, reps=3, warmup=1)

Seconds per dispatch of a binary on the device: `warmup` untimed launches, then ONE
[`device_time`](@ref) of `reps` dispatches back to back, from the device's own timestamps. Host-side
launch latency is excluded. Repeating the call and taking a minimum is the caller's policy.

The core form times a prepared [`Launch`](@ref). A vector of launches is timed as a sequence: each
repetition dispatches all of them in order, in the same command buffer, and the result is seconds
per repetition — a whole forward or backward of several binaries (`record_bindings` hands over the
launches an op call makes). The third form prepares a launch for a binary that need not be
registered (a tuner's candidate); the fourth resolves the registered variant and its
[`extras`](@ref) as [`call_binary`](@ref) does. All bind with [`bind_slots`](@ref), exactly as an
eager [`execute`](@ref).

`OutArray`s are allocated once and reused by every dispatch (a `zero=true` one is zeroed once only),
so their contents afterwards are meaningless and are not returned. The `reps` dispatches share cache
state, which flatters a bandwidth-bound kernel slightly against a cold call.

Throws if a binary's threadgroup exceeds [`max_threads`](@ref), on host arrays, for launches on
different backends, and while tracing (timing is eager device work, which the tracer would capture).
"""
time_binary(l::Launch; reps::Integer=3, warmup::Integer=1) = time_binary([l]; reps, warmup)

function time_binary(ls::AbstractVector{<:Launch}; reps::Integer=3, warmup::Integer=1)
    isempty(ls) && throw(ArgumentError("no launches to time"))
    be = _timing_backend(first(ls).args)
    reps >= 1 || throw(ArgumentError("`reps` must be at least 1, got $reps"))
    items = map(ls) do l
        _timing_backend(l.args) == be || throw(ArgumentError(
            "launches on different backends cannot be timed as one sequence"))
        b = l.binary
        lim = max_threads(be, b)
        b.threadgroup <= lim || throw(ArgumentError(
            "threadgroup $(b.threadgroup) of `$(b.entry)` exceeds this pipeline's limit of $lim; " *
            "dispatching over it returns garbage AND a fast time"
        ))
        _, slots = bind_slots(_first_array(l.args), l.prelude, l.args, l.extras)
        (b, slots, l.grid)
    end
    for _ in 1:warmup, (b, slots, grid) in items
        encode_launch(be, b, slots, grid)
    end

    return Float64(device_time(be, items; reps=Int(reps)))
end

function time_binary(b::KernelBinary, args...; 
    extent=nothing, extras::Tuple=(), reps::Integer=3, warmup::Integer=1, check_types::Bool=true
)
    _timing_backend(args)
    return time_binary(prepare_launch(b, args...; extent, extras, check_types); reps, warmup)
end

function time_binary(op::AbstractKernelOp, k::AbstractKernel, name::Symbol, args...; 
    key::Tuple=variant_key(op, k, args...), extent=nothing, reps::Integer=3, warmup::Integer=1,
    check_types::Bool=true
)
    _check_extent(op, k, extent)
    b = _binary(op, k, name, key)
    return time_binary(b, args...; extent, extras=extras(op, k, b), reps, warmup, check_types)
end

# The device backend timing runs on: refuses tracing and host arrays.
function _timing_backend(args)
    tracing() && throw(ArgumentError("`time_binary` cannot run inside a trace: time the compiled program"))
    proto = _first_array(args)
    be = isnothing(proto) ? UnknownBackend() : backend_of(proto)
    be isa GPUBackend || throw(ArgumentError(
        "`time_binary` needs device arrays; got a $(typeof(be)) argument"
    ))
    return be
end
