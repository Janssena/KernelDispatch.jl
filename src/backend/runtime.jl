# Which backends are loaded, where kernels are cached, and what a launch goes through (`device_backend`, `encode_launch`, `custom_call`).

"""
    cache_root() -> String

Root of KernelDispatch' on-disk cache, overridable with `KERNELDISPATCH_CACHE`. An op's own registry lives
under [`cache_root(op)`](@ref), which an op may point elsewhere.
"""
cache_root() = get(ENV, "KERNELDISPATCH_CACHE", joinpath(homedir(), ".cache", "KernelDispatch"))

"""
    LOADED_BACKENDS

Backends whose extension has loaded AND whose device is usable, as `:metal`/`:cuda`/`:rocm`. Each
backend extension adds itself in `__init__`. [`use_kernel!`](@ref) consults it so selecting a CUDA
kernel on a Metal machine fails at the point of selection rather than at the first launch.
"""
const LOADED_BACKENDS = Set{Symbol}()

backend_loaded(backend::Symbol) = backend in LOADED_BACKENDS

"""
    device_available() -> Bool

Whether a backend extension is loaded AND its device is usable.
"""
device_available() = !isempty(LOADED_BACKENDS)

"""
    ka_backend_object(backend) -> KernelAbstractions.Backend

The KernelAbstractions backend object for `backend` (`MetalBackend()` for the Metal tag). Implemented
by the backend extension for its own tag. Dispatching on the tag, rather than a hook the extension
installs, lets any extension reach it: the Reactant extension hands the tag of the compiling client.
"""
ka_backend_object(be::KernelBackend) = throw(ArgumentError(
    "no KernelAbstractions backend for $(typeof(be)); load the package for that backend"))

"""
    ASYNC_LAUNCHES

`Ref{Bool}`, default `false`: an eager launch ([`encode_launch`](@ref)) waits for the device to finish before it returns, so
its result is correct whichever task reads it and a device-side error surfaces at the launch that caused it. Set it to
`true` to opt in to **asynchronous launches**, which return once the dispatch is enqueued and remove the host round trip
(about ten times less time per launch for a small kernel on Metal); read [`encode_launch`](@ref) for what that asks of the
caller first. Initialised from the environment variable `KERNELDISPATCH_ASYNC_LAUNCHES` (`1`, `true` or `yes`) when
the package loads; assign to it to change it at runtime. Timing ([`device_time`](@ref), [`time_binary`](@ref)) always
waits, whatever this says.
"""
const ASYNC_LAUNCHES = Ref(false)

_env_flag(name) = lowercase(get(ENV, name, "")) in ("1", "true", "yes")

"""
    encode_launch(backend, b::KernelBinary, slots, grid::NTuple{3,Int})

The lowest layer: bind `slots` (device arrays and bits scalars, in slot order, prelude included) to
`b`'s entry point and dispatch it on a 3-D `grid` of `b.threadgroup`-thread groups. Refuses a threadgroup over
[`max_threads`](@ref). Implemented by the backend extension; callers want [`run_binary`](@ref), which builds the slots
and grid.

By default the launch **waits for completion**. With [`ASYNC_LAUNCHES`](@ref) set (or the environment variable
`KERNELDISPATCH_ASYNC_LAUNCHES=1`) it is **asynchronous**: it returns once the dispatch is enqueued, not when the device has
finished. It is then ordered like the backend's own work (Metal.jl's and CUDA.jl's kernels, copies, `fill!`, GEMMs) *on the
calling task*: whatever that task enqueued earlier runs first, whatever it enqueues later runs after, and a host read on the
task (`Array(x)`, `copyto!`, `Metal.synchronize()` / `CUDA.synchronize()`) sees the kernel's writes. An array freed right
after the launch (`unsafe_free!`, or by the GC) stays valid until the kernel is done.

What an asynchronous launch does not give: ordering **across tasks**. Work launched on one task and consumed on another needs
a synchronize on the launching task first, or the reader may see stale data (on Metal it usually does). A device-side error
surfaces at the next synchronization point, not at the launch; turn [`ASYNC_LAUNCHES`](@ref) off to find the launch
that caused it. [`device_time`](@ref) and [`time_binary`](@ref) wait either way.
"""
function encode_launch end

"""
    device_backend() -> KernelBackend

The tag of the one usable device backend (see [`LOADED_BACKENDS`](@ref)). Throws when there is none,
or several, since then the choice is the caller's.
"""
function device_backend()
    tags = (metal=MetalBackendTag(), cuda=CUDABackendTag(), rocm=ROCmBackendTag())
    length(LOADED_BACKENDS) == 1 || throw(ArgumentError(
        "no single device backend: loaded are $(sort(collect(LOADED_BACKENDS))); pass `backend=`"
    ))
    return tags[only(LOADED_BACKENDS)]
end

"""
    custom_call(backend, entry, path, operands, result_shapes, layout; grid, threadgroup, result_eltypes)
        -> results

Embed the kernel `entry` of the compiled binary at `path` in a traced program as a
`stablehlo.custom_call`, in the form `backend`'s XLA client understands. `layout` is the kernel's
argument table in order, as `(:in, i)`, `(:out, i)`, `(:out_zero, i)` or `(:bytes, payload)`.

Which binaries a backend's custom call can carry is handled by [`traced_support`](@ref).

A generic, so each backend extension adds a method for its own tag (the Reactant extension provides Metal's, for
jax-mps, and CUDA's, for XLA's `triton_kernel_call` handler, which launches binaries that take only pointers and scalars). The traced
`execute` calls it with the tag of the compiling client.
"""
custom_call(be::KernelBackend, args...; kw...) = throw(ArgumentError(
    "no stablehlo.custom_call embedding for backend $(typeof(be)); load an extension that provides one"
))
