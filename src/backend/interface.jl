"""
    KernelBackend

Where a kernel call will execute. Not the array type: a `TracedRArray` is the same Julia type
whether it will run on CPU or GPU, and the distinction only exists in the XLA client.
"""
abstract type KernelBackend end

"""Host execution: plain Julia arrays, or tracing against a CPU client."""
struct CPUBackend <: KernelBackend end

"""Apple GPUs, via `MtlArray` or an `mps` client."""
struct MetalBackendTag <: KernelBackend end

"""NVIDIA GPUs, via `CuArray` or a CUDA client."""
struct CUDABackendTag <: KernelBackend end

"""AMD GPUs, via `ROCArray` or a ROCm client."""
struct ROCmBackendTag <: KernelBackend end

"""A device no kernel exists for. Always falls back to the host path rather than failing."""
struct UnknownBackend <: KernelBackend end

"""The union of the device backend tags: [`MetalBackendTag`](@ref), [`CUDABackendTag`](@ref), [`ROCmBackendTag`](@ref)."""
const GPUBackend = Union{MetalBackendTag,CUDABackendTag,ROCmBackendTag}

"""
    backend_of(x) -> KernelBackend

The backend an array will execute on.

Plain `AbstractArray`s are host memory. Backend extensions add methods for their own array types
(`MtlArray`, and views of one), and the Reactant extension adds one for traced arrays that inspects
the compiling client — the only way to tell a CPU trace from a GPU trace, since the Julia type is
identical.
"""
backend_of(::AbstractArray) = CPUBackend()
backend_of(x, xs...) = backend_of(x)

"""
    device_dense(backend, x) -> x′

`x` as an array the backend's launcher can bind directly: a plain, contiguous device array.

A device launcher binds raw buffers, but callers hand it wrappers — a `view` of a fused projection's
output, a `reshape`. The default is the identity (host arrays, traced arrays, `nothing`). A backend
extension whose launcher needs plain arrays copies a wrapper here, once, on the device.
"""
device_dense(::KernelBackend, x) = x

"""
    to_device(backend, x::AbstractArray) -> device array

`x` copied to the backend's device, whatever wrapper it comes in. Implemented by the backend extension for its own
tag; throws `ArgumentError` for a backend with none (a host-only setup). For building problems on the host and moving
them over, as a tuner's probe and verification problems are.
"""
to_device(be::KernelBackend, x) = throw(ArgumentError(
    "no device arrays for $(typeof(be)); load the package for that backend"))

"""
    release!(backend, x)

Free the device array `x` now rather than when the GC collects it. Eagerly, a call's peak device memory is the sum of
everything it allocates (the GC does not run inside a call), so a kernel that owns workspaces releases each after its
last use. The default does nothing, which is correct and only costs memory; a backend extension frees.
`KernelAbstractions.unsafe_free!` is not used: Metal.jl has no method for it, so it would silently free nothing.

A view or reshape of a device array shares its buffer's reference count: the buffer is freed once every one of
them is released (or collected). Do not use `x` afterwards.
"""
release!(::KernelBackend, x) = nothing

"""
    DeviceCaps

What a backend reports about its device, for choosing the configurations to build. Deliberately small: anything that
can be measured is measured rather than declared.

# Fields
- `warp`: threads per warp / wavefront / SIMD group. Group sizes are multiples of this.
- `max_threads`: the device's ceiling on threads per group. A NECESSARY but not sufficient bound: a compiled
  binary's own limit ([`max_threads`](@ref)`(binary)`) is lower when it uses many registers, and is what a launch is
  checked against.
- `max_shmem`: bytes of local memory available to one group.
- `name`: device identifier, specific enough to key a calibration on (on CUDA it includes the compute capability).
"""
struct DeviceCaps
    warp::Int
    max_threads::Int
    max_shmem::Int
    name::String
end

"""
    device_caps(backend) -> DeviceCaps

The device's limits. Implemented by the backend extension for its own tag; throws `ArgumentError` for a backend
with none.
"""
device_caps(be::KernelBackend) = throw(ArgumentError(
    "no device capabilities for $(typeof(be)); load the package for that backend"))

"""
    realtype(T) -> Type

The element type behind a possibly-wrapped number type: e.g. Reactant's `TracedRNumber{Float32}` → 
`Float32`. Extended by the Reactant extension.
"""
realtype(::Type{T}) where T = T
