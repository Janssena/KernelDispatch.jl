# Changelog

## 0.3.2 - 2026-12-24

### Fixed

- **Traced launches compile with GPUCompiler 2.** A custom call with operands of mixed types and ranks, such as a
  `Float16` attention gradient, failed with "Relocation ... refers to conflicting values". The text of the call is now
  built outside Reactant's rewrite. GPUCompiler fixes the cause in 2.24, which Reactant's compat does not allow yet.

## 0.3.0 - 2026-12-09

### Changed

- **Breaking: fewer exports.** `run_binary`, `prepare_launch`, `time_binary`, `backend_of`, `selected_kernel` and
  `register_kernel!` are public but no longer exported (use `KernelDispatch.run_binary` or
  `using KernelDispatch: run_binary`), and `@default_kernel` is now exported.
- **Breaking, Metal, traced:** a zero-filled output is requested with `"bytes_to_zero": n` instead of `"zero_init": true`.
  The jax-mps plugin has to know the new key: one that does not ignores it silently, and accumulating kernels give wrong
  results once a buffer is reused.
- **Julia 1.10 (the LTS) is supported** (`julia = "1.10"`). `public` is only declared on 1.11 and newer, and
  `ScopedValues` now comes from the `ScopedValues` package (what Reactant uses; on 1.11 and newer it is Base's). The
  CPU group runs on 1.10 and 1.12 in CI. Julia 1.10's Pkg ignores `[sources]`, so the test environment there needs
  `Pkg.develop(path=".")` and `Pkg.develop(path="examples/SDPAOps")` first.
- **The Reactant extension uses less of Reactant's internals.** A custom call is emitted as StableHLO text through
  the documented `Reactant.Ops.hlo_call` instead of building the op from `TracedRArray` internals and a raw MLIR C
  binding, so it no longer touches `Ops.mlir_type`, the `TracedRArray` constructor, `.mlir_data` or
  `MLIR.API.stablehloOutputOperandAliasGet`. `Reactant.WITHIN_AUTODIFF` (read), `AnyConcreteRArray`, `unwrapped_eltype`
  and `TracedUtils.materialize_traced_array` give way to `EnzymeCore.within_autodiff`, `AbstractConcreteArray`,
  `realtype(eltype(x))` and `ReactantCore.materialize_traced_array`. What remains undocumented is in
  `ext/KernelDispatchReactantExt/compat.jl`. Behaviour change: a custom-call result must have at least one dimension.
- **Triton metadata is read with JSON.jl** (a new dependency, `JSON = "0.21, 1"`) instead of a hand-written parser.
- **A missing `host`, `forward` or `backward` says how to extend it.** A plain `host(...) = ...` in the user's module
  defines a different function, so the op reported "no host implementation" although one was written; the errors now
  name `import KernelDispatch: host` (or `KernelDispatch.host(...)`).
- The error for a kernel op differentiated under Reactant's own `@compile`/`@jit` now points to
  `KernelDispatch.Experimental.@compile`.
- **`src/` is organised in folders** (`kernel/`, `backend/`, `launch/`, `binaries/`), and the large files are split by
  concern: `kernel.jl` (`types`, `interface`, `registry`, `selection`, `manifest`), `call.jl` (`arrays`, `call`,
  `prepare`, `timing`, `recording`) and `backend.jl` (`interface`, `tracing`, `runtime`). No API change.

### Added

- **Experimental: traced gradients through kernels, `KernelDispatch.Experimental.@compile f(args...)`.** It is
  `Reactant.@compile` (same syntax and options, keyword arguments and broadcast calls included), but a program whose
  differentiated code (`Enzyme.gradient`, `Enzyme.autodiff`) calls kernel ops compiles too, each kernel call
  differentiated by its op's own `backward` with the kernel selected when compiling. A program without such calls is
  compiled by Reactant itself, traced once. Not exported, so it does not clash with `Reactant.@compile`.
  `Experimental.compile_autodiff(f, args...; kwargs...)` is the explicit form, `Experimental.code_autodiff(f, args...)`
  returns the rewritten MLIR, and `Experimental.compile_traced` and `Experimental.traced_vjp_call` are the pieces they
  are built from. `KernelDispatch.Experimental` is outside the package's versioning promise: the two-stage compile
  depends on how Reactant orders its passes.
  - How it works: while tracing, each kernel call inside autodiff becomes a call to a differentiable stand-in function
    (`Experimental.traced_vjp_call(fwd, bwd, args, label)`, the one seam: any forward/backward pair works). Reactant's
    passes and Enzyme run, then the stand-ins' calls are pointed at the op's `forward` and their derivatives' calls at
    its `backward`, after checking every signature (a mismatch is a compile error, never a wrong gradient). The result
    is compiled as a second program with Reactant's full pipeline.
  - A call's floating-point arguments are packed into one buffer per element type, and its outputs likewise, so Enzyme
    can only trim a whole buffer from a derivative (all of one element type constant, or unused); `f` is then traced a
    second time with a backward shaped to match. The `backward` gets a recomputed `forward`'s outputs; XLA merges the
    recomputation with the original call.
  - Supported: whatever arguments and results `Reactant.@compile` takes (Lux parameters, a `ReactantRNG`, views, custom
    structs), which Reactant itself takes apart and rebuilds; op arguments that are arrays or traced numbers, positional
    or inside `Tuple`s and `NamedTuple`s; kernel calls inside `@trace` loops; updated arguments (written back);
    Reactant's compile options. Refused with an error: forward mode, complex op arguments, device arrays the function
    captures instead of taking as arguments, an update that changes an array's size or stores a new one, a `backward`
    whose gradients do not fit the arguments.
  - The core keeps the macro, the entry-point stubs (`src/experimental.jl`) and the one hook the op call uses
    (`traced_autodiff_call`); the implementation is in the Reactant extension (`ext/KernelDispatchReactantExt/autodiff/`).
    The packing, the session state and the redirect decision do not call into Reactant on plain values, so they are
    tested on the host. Every Reactant name the extension uses that Reactant does not document sits in one file
    (`ext/KernelDispatchReactantExt/compat.jl`), and what is assumed about Reactant's conventions is checked at run time
    rather than assumed.
  - Tests: `test/cpu/traced_vjp.test.jl` (section `traced_vjp`); `test/ext/reactant/traced_vjp.test.jl` (section
    `traced_vjp_cpu`, on Reactant's CPU client, so in CI), with backwards that are deliberately not the forward's
    derivative, so a gradient shows whose rule ran; `test/gpu/traced_autodiff.test.jl` (section `traced_autodiff`) on
    the device with real kernels. CI runs them on a spread of Reactant releases on every push (the compat lower bound, the releases where an internal changed, and the newest) and on every release since the lower bound weekly; a Reactant newer than the last release that passed (`TESTED_MAX` in `compat.jl`) gets a notice at its first two-stage compile, and again with the likely cause if that compile fails.
  - Tested on Metal (jax-mps 0.11.2 with a plugin that takes `bytes_to_zero`, M1 Pro): the full suite passes with Reactant 0.2.295, and the host sections
    with Reactant 0.2.279 (the compat lower bound), 0.2.295 and 0.2.309. Also checked outside the suite with
    Reactant 0.2.309, through `KernelDispatch.Experimental.@compile`, on LuxTriangleAttention's SDPA kernels inside a
    LuxAlphaFold2 model (two `MSARowAttentionPairBias` layers and an `MSAColumnAttention`): all 31 parameter gradients
    matched the `use_kernel=false` model to about 2e-6, on each of three successive runs. Not run on CUDA yet.
- `KernelDispatch.traced_autodiff_call(op, a, args)`: what an op call traced inside autodiff does. It throws, as
  before, unless `Experimental.@compile` / `Experimental.compile_autodiff` is tracing.

### Removed

- The unused reverse-rule seam of the custom call (`_attach_reverse_rule!` and the `reverse`, `active_operands` and
  `label` keywords of `_embed_custom_call`, `_metal_kernel_lib` and the CUDA `custom_call`). Gradients through kernels go through
  `KernelDispatch.Experimental.@compile`.

## 0.2.2 - 2026-11-05

### Added

- **Device utilities, `public`:** `to_device(backend, x)` (any `AbstractArray` to a device array), `device_caps(backend)`
  with its `DeviceCaps(warp, max_threads, max_shmem, name)` (the device's limits; `DeviceCaps.max_threads` is the device
  ceiling, `max_threads(binary)` a compiled binary's own), and `release!(backend, x)` (free a device array now; a no-op
  where the backend has nothing to free). Moved here from LuxTriangleAttention, where they were methods on these same
  backend tags. Without an extension behind the tag `to_device` and `device_caps` throw `ArgumentError`. On CUDA
  `DeviceCaps.max_shmem` is the static shared memory a block may use (48 KiB, which is what KernelAbstractions'
  `@localmem` can get), not the device's opt-in maximum, and `name` includes the compute capability (`"... sm_86"`).
  Documented under "Device utilities" in the API reference and in the backend page's table. Tests:
  `test/cpu/device_utils.test.jl`, `test/gpu/device_utils.test.jl`, `test/ext/cuda/device_caps.test.jl`.
- **Opt-in asynchronous eager launches.** With `KERNELDISPATCH_ASYNC_LAUNCHES=1` in the environment (read when the package
  loads), or `KernelDispatch.ASYNC_LAUNCHES[] = true`, `encode_launch` (and so `call_binary`, `run_binary` and `execute`)
  returns once the dispatch is enqueued instead of waiting for the device. **Off by default: launches still wait, as before.**
  - Metal: the dispatch is encoded into a command buffer derived from Metal.jl's task-local queue (`Metal.global_queue`)
    and committed. Committing flushes Metal.jl's open batch first, so the kernel is ordered after everything the task
    enqueued before it. 1000 launches of a small kernel took 225 ms waiting and 26 ms asynchronous on an M1 Pro.
  - CUDA: the per-launch `CUDACore.synchronize()` is skipped; the launch is ordered on the task's stream. Tested on an
    NVIDIA A40 (sm_86).
  - Ordering is task-local, as in Metal.jl and CUDA.jl: work launched on one task and consumed on another needs a
    `Metal.synchronize()` / `CUDA.synchronize()` first (on Metal a reader that skips it mostly sees stale data). A device-side
    error surfaces at the next synchronization point, not at the launch.
  - `device_time`, `time_binary` and `max_threads` always wait. Traced launches are unchanged.
- `test/gpu/async_launch.test.jl` (section `async`): launches interleaved with the backend's own work, no
  synchronization in between; an input freed straight after the launch that reads it; a temporary collected by the GC.
  `test/probes/async_hazards.jl` measures the cross-task read race (not part of the suite).

### Changed

- The default eager Metal launch is encoded on Metal.jl's queue instead of a queue of KernelDispatch's own, and still
  waits. Results are unchanged.

### Fixed

- **Enzyme: gradients for ops whose arguments or results are `NamedTuple`s or `Tuple`s.** An op that takes a layer's
  parameters as a `NamedTuple` failed in the reverse rule, which added the gradient with `a.dval .+= g`, and an op that
  returns a layer's updated state had no shadow of the right type. The gradient is now accumulated field by field
  (arrays in place, a `nothing` gradient skipped, `g` may name fewer fields than the shadow), and the shadow of a returned
  `NamedTuple` / `Tuple` is built field by field: arrays zeroed, anything else (an `Int`, a `Symbol`) kept as is.


## 0.2.1 - 2026-10-27

### Fixed

- **Traced kernel calls declare their layouts.** Every operand and result of the `stablehlo.custom_call` now carries
  `operand_layouts` / `result_layouts` set to Julia's column-major memory order. Without them XLA could pick another layout
  for an operand it computes itself (its GPU compiler does), and the kernel then read the data in a different order with no
  error: a silent wrong result on CUDA. Documented in the backend pages, with a traced test.

## 0.2.0 - 2026-10-20

### Added

- **Float16 and BFloat16.** Supported on Metal and CUDA, eager and traced. `SDPAOps` (the example op) works in any
  precision, and traced custom calls take `result_eltypes`, so an output keeps its element type through the trace instead of
  being given the operands'. New generic tests cover the precisions, and `test/ext/cuda/half_smoke.jl` is a staged check on
  CUDA hardware.
- **Signatures: a binary says which argument types it was compiled for.** `KernelBinary` has a `signature` (one token per bound
  argument, such as `("f16", "f16", "s:f32", "s:i32")`; `Val`s take no slot), declared as the types you pass
  (`signature=(Vector{Float16}, Vector{Float16}, Float32, Int32)`). `call_binary`, `run_binary`, `prepare_launch` and
  `time_binary` check the arguments against it and throw, naming the argument, instead of running a kernel on data of the
  wrong type (which computes something else without an error). `check_types=false` skips the check for one launch;
  `signature=false` declares a binary unchecked; a binary with no signature warns once on its first launch and is not
  checked. `ka_compile` records the signature itself, and `ka_signature_tag(argtypes)` names the tag that goes into its file
  names. A new `docs/src/signatures.md` page describes it.
- `untraced(f)` (public): runs `f()` outside the Reactant tracer. Building a variant (`build!`) and checking a binary against
  the device's architecture no longer run inside a trace, where compiling a GPU kernel could crash the process.
- `KernelBinary(b; ...)`, a copy of a binary with some fields changed, which cannot forget a field such as `signature`.
- Docs on precision and signatures (README, `backends.md`) and new generic tests: type mismatches
  (`test/gpu/mismatch.test.jl`), the earlier Metal and CUDA traced and gradient tests re-organised into backend-neutral
  Reactant and Enzyme extension tests.

### Changed

- `ka_compile` file names and registry entries include the signature tag, so a binary built for one set of types is never
  picked up for another. Binaries built by 0.1.0 are named differently and are rebuilt.
- The Triton test fixtures moved out of the repository into a versioned Artifact (`kernel_dispatch_fixtures`, Triton 3.8.0,
  with a folder per version and element type), which keeps the repository small. The README was simplified and the docs got a
  stable link.

## 0.1.0 - 2026-10-19

First release.

### Added

- **Ops, kernels and variants.** An op (`AbstractKernelOp`) has several kernels (`AbstractKernel`) you switch between at
  runtime with `use_kernel!`, each with tuned variants (`add_variant!`) picked from the inputs. `@default_kernel` gives an op
  its default, and `set_default_kernel!` persists the choice as a package preference. Calling the op picks the CPU
  (`host`) or the device path from its arguments.
- **Launching compiled binaries.** `KernelBinary` and `call_binary`, `run_binary`, `prepare_launch` and `time_binary`, with
  `OutArray` for allocated outputs and `InOutArray` for an array updated in place. `time_binary` reports the device's own
  timestamps, and a threadgroup over the pipeline's limit is refused.
- **Backends.** Metal runs `.metallib` binaries (prebuilt, or compiled from a KernelAbstractions kernel); CUDA runs `.cubin`
  and `.ptx` files, KernelAbstractions kernels and kernels compiled by Triton (`triton_binary`). A binary carries a `target`
  (the architecture it was built for), which is checked against the device.
- **KernelAbstractions kernels as a source of binaries** (`ka_compile`). On CUDA they are built flat, without CUDA.jl's kernel
  state, so one file launches eagerly and from a trace; the price is that such a kernel must not be able to throw.
- **Reactant.** A binary embeds in a compiled program as a `stablehlo.custom_call`: on Metal through jax-mps
  (`mps.metal_kernel_lib`), on CUDA through XLA's `triton_kernel_call_ffi` handler. A kernel's buffers may come in any order.
- **Enzyme.** Custom `forward` and `backward` for an op, with gradients through Enzyme.
- **Docs and CI.** Documentation with four tutorials (switching kernels, registering kernels, forward and backward with
  Enzyme, Triton kernels), a backend-author guide, a "building without a GPU" section, an API reference, and the CPU tests
  in GitHub Actions. Metal was tested on Apple silicon and CUDA on an NVIDIA A40 (sm_86).
