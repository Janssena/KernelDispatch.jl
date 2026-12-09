"""
    KernelDispatch

Run operations as compiled kernels: eagerly on device arrays, embedded as custom calls in a
Reactant-compiled program, or as plain Julia on cpu. Kernels are switchable per op and tuned
variants picked from the inputs. See the documentation for tutorials and the API reference.
"""
module KernelDispatch

import JSON
import Preferences

using TOML
using KernelAbstractions

include("backend/interface.jl")
include("backend/tracing.jl")
include("backend/runtime.jl")
include("kernel/types.jl")
include("kernel/interface.jl")
include("kernel/registry.jl")
include("kernel/selection.jl")
include("kernel/manifest.jl")
include("kernel/preferences.jl")
include("backend/formats.jl")
include("launch/arrays.jl")
include("launch/call.jl")
include("launch/prepare.jl")
include("launch/timing.jl")
include("launch/recording.jl")
include("launch/signature.jl")
include("binaries/ka.jl")
include("binaries/triton.jl")
include("experimental.jl")

export AbstractKernelOp, AbstractKernel, KernelBinary, OutArray, InOutArray, @default_kernel
export add_variant!, use_kernel!, current_kernel, list_kernels
export reset_kernel!, set_default_kernel!, clear_default_kernel!
export call_binary, ka_compile, triton_binary

# `public` is syntax from Julia 1.11, so the file that uses it is only parsed there.
@static if VERSION >= v"1.11.0-DEV.469"
    include("public.jl")
end

"""
    device_zeros(proto, T, dims...) -> array

A zero-filled array of `T` on the same device (or in the same trace) as `proto`: for `forward`
overloads that need a placeholder. The Reactant extension specialises it for traced arrays.
"""
device_zeros(proto, ::Type{T}, dims::Integer...) where {T} =
    fill!(similar(proto, T, Int.(dims)), zero(T))

function __init__()
    ASYNC_LAUNCHES[] = _env_flag("KERNELDISPATCH_ASYNC_LAUNCHES")
    return nothing
end

end
