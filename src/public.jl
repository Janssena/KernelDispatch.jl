# Public but not exported API (`Base.ispublic`). Included only on Julia 1.11 and newer, where `public` is syntax.

public register_kernel!, selected_kernel, run_binary, prepare_launch, time_binary, backend_of,
    opname, default_kernel, default_candidates, kernelname, host, forward, backward,
    variant_key, extras, nearest, build!, source_tag, cache_dir, variants, variant, record_bindings, execute,
    Launch, KernelBackend, CPUBackend, MetalBackendTag, CUDABackendTag, ROCmBackendTag, UnknownBackend,
    GPUBackend, realtype, traced_autodiff, KERNEL_IN_TRACED_AUTODIFF, traced_autodiff_call, Experimental,
    tracing, untraced, cache_root, ka_binary_cache_dir,
    current_target, device_available, device_zeros, max_threads, device_backend,
    to_device, release!, DeviceCaps, device_caps, ASYNC_LAUNCHES
