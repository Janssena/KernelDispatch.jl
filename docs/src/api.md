# API reference

```@meta
CurrentModule = KernelDispatch
```

This page is the API: what a user calls and what a kernel author defines. What a *backend* implements (a new
GPU vendor, a new binary ABI) is on the [backend interface](backend.md) page and may change.

`using KernelDispatch` brings in the everyday names: the types, `@default_kernel`, `add_variant!`, `use_kernel!` and its
companions, `call_binary`, `ka_compile` and `triton_binary`. The rest are public and used qualified or imported
(`KernelDispatch.run_binary`, `using KernelDispatch: run_binary`): the names for a kernel author to define (`host`,
`forward`, `backward`, ...) and the lower-level ones for a tuner or a backend (`run_binary`, `prepare_launch`,
`time_binary`, `backend_of`, `selected_kernel`, `register_kernel!`).

```@docs
KernelDispatch
```

## Ops and kernels

```@docs
AbstractKernelOp
AbstractKernel
KernelBinary
OutArray
InOutArray
```

The methods a kernel or op defines:

```@docs
opname
kernelname
host
forward
backward
variant_key
extras
nearest
build!
source_tag
cache_dir
```

## Selecting a kernel

```@docs
@default_kernel
default_kernel
default_candidates
use_kernel!
reset_kernel!
current_kernel
selected_kernel
list_kernels
set_default_kernel!
clear_default_kernel!
```

## Registering variants

```@docs
register_kernel!
add_variant!
variants
variant
```

## Launching binaries

```@docs
call_binary
run_binary
prepare_launch
Launch
execute
time_binary
record_bindings
max_threads
```

## KernelAbstractions kernels

```@docs
ka_compile
ka_binary_cache_dir
ka_signature_tag
```

## Triton kernels

```@docs
triton_binary
```

## Backends and devices

```@docs
KernelBackend
CPUBackend
MetalBackendTag
CUDABackendTag
ROCmBackendTag
UnknownBackend
GPUBackend
backend_of
device_backend
device_available
current_target
device_zeros
cache_root
realtype
```

### Device utilities

Small backend-generic tools for code that builds problems on the host, sizes tiles to the device and manages its own
workspaces (a tuner, a kernel that owns scratch buffers): each dispatches on a backend tag and has a backend extension
behind it.

```@docs
to_device
device_caps
DeviceCaps
release!
```

## Autodiff and tracing

```@docs
tracing
untraced
traced_autodiff
traced_autodiff_call
KERNEL_IN_TRACED_AUTODIFF
```

The features that may change in any release are on the [Experimental](experimental.md) page.
