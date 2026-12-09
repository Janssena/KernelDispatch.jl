<p align="left">
  <a href="https://github.com/Janssena/KernelDispatch.jl/actions/workflows/test.yml"><img src="https://github.com/Janssena/KernelDispatch.jl/actions/workflows/test.yml/badge.svg?branch=main" alt="CPU tests"></a>
  <a href="https://janssena.github.io/KernelDispatch.jl/stable/"><img src="https://img.shields.io/badge/docs-stable-blue.svg" alt="Documentation (stable)"></a>
  <a href="https://janssena.github.io/KernelDispatch.jl/dev/"><img src="https://img.shields.io/badge/docs-dev-blue.svg" alt="Documentation (dev)"></a>
  <a href="https://julialang.org"><img src="https://img.shields.io/badge/Julia-1.12%20(%E2%89%A5%201.10)-9558B2?logo=julia&logoColor=white" alt="Julia 1.12, requires 1.10 or newer"></a>
</p>

# KernelDispatch.jl

<p align="center">
  <img src="assets/logo.svg" alt="KernelDispatch.jl logo" width="200">
</p>

Simplify working with compiled kernel binaries built anywhere, directly in Julia!

- Define an op
- Register kernels for it
- Select a default kernel and run the op on CPU and device arrays through multiple dispatch
- Run kernels embedded in a Reactant-compiled program as a `stablehlo.custom_call`

An op can have several **kernels** (implementations) you switch between at runtime, each with **tuned
variants** picked from the inputs. Binaries come from files (`.metallib`, `.cubin`, `.ptx`), from
[KernelAbstractions](https://github.com/JuliaGPU/KernelAbstractions.jl) kernels (`ka_compile`) or from Triton
(`triton_binary`), and are launched the same way.

## Example

Register one kernel for a scaled dot-product attention op (`q: d×n`, `k: d×m`, `v: dv×m` → `o: dv×n`).

```julia
using KernelDispatch
import KernelDispatch: host, forward

# The op, with its CPU implementation
struct SDPA <: AbstractKernelOp end

softmax(s) = (p = exp.(s .- maximum(s; dims=1)); p ./ sum(p; dims=1))
host(::SDPA, q, k, v) = v * softmax((k' * q) ./ sqrt(Float32(size(q, 1))))

# A kernel for it, and its default
struct FlashAttn <: AbstractKernel end
@default_kernel SDPA FlashAttn()

# Register the compiled binary under the name `:fwd`
add_variant!(SDPA(), FlashAttn(); fwd = KernelBinary("flash.metallib"; threadgroup=64))

# `forward` builds the binary's arguments from the op's and launches it
function forward(op::SDPA, kernel::FlashAttn, q, k, v)
    (d, n), m, dv = Int32.(size(q)), Int32(size(k, 2)), Int32(size(v, 1))
    o = OutArray(Float32, dv, n)               # an output: state its type and shape
    scale = inv(sqrt(Float32(d)))
    result = call_binary(op, kernel, :fwd, q, k, v, o, n, m, d, dv, scale; extent=n)
    return only(result)                        # the outputs, here just `o`
end
```

Calling the op picks the path from its arguments, and switching kernels is one line:

```julia
o = SDPA()(q, k, v)                  # MtlArray or CuArray: the default kernel, FlashAttn
SDPA()(Array(q), Array(k), Array(v)) # Array: `host`. Under Reactant: a custom call
use_kernel!(SDPA(), SDPAKA())        # another kernel, for this session
forward(SDPA(), FlashAttn(), q, k, v) # one call with a given kernel, no global switch
```

On CUDA only the binary changes: `KernelBinary("flash.cubin"; entry="sdpa_fwd", target="sm_86")`.

## Documentation

| | |
|:--|:--|
| [Switching kernels](https://janssena.github.io/KernelDispatch.jl/dev/tutorials/1-switching-kernels/) | list, select and persist default kernels |
| [Registering kernels](https://janssena.github.io/KernelDispatch.jl/dev/tutorials/2-registering-kernels/) | prebuilt binaries, KernelAbstractions kernels, `build!` |
| [Forward, backward, Enzyme](https://janssena.github.io/KernelDispatch.jl/dev/tutorials/3-forward-backward-enzyme/) | custom `forward`/`backward` and gradients |
| [Triton kernels](https://janssena.github.io/KernelDispatch.jl/dev/tutorials/4-triton-kernels/) | Triton to `.metallib`, or a Triton `.cubin` on NVIDIA |
| [Signatures](https://janssena.github.io/KernelDispatch.jl/dev/signatures/) | the argument types of a binary: what to declare, in which order, and the check |
| [Backends](https://janssena.github.io/KernelDispatch.jl/dev/backends/) | what runs where, how a launch goes, what is verified and the limits |
| [API reference](https://janssena.github.io/KernelDispatch.jl/dev/api/) | |

## Backends

- **Metal** runs `.metallib` binaries and KernelAbstractions kernels.
- **CUDA** runs `.cubin` / `.ptx` files, KernelAbstractions kernels and Triton kernels.
- **Reactant:** a binary is embedded as a `stablehlo.custom_call`, through jax-mps on Metal and XLA's
  `triton_kernel_call_ffi` on CUDA.

A prebuilt binary is backend-specific, so an op that ships one also offers a KernelAbstractions kernel to run
anywhere. ROCm is not implemented. The [Backends](https://janssena.github.io/KernelDispatch.jl/dev/backends/)
page has the verification matrix and the limits.

## Tests

```
julia --project=test test/runtests.jl          # everything the machine can run
julia --project=test test/runtests.jl cpu      # skip any test that requires a GPU to run.
julia --project=test test/runtests.jl gpu      # Metal on Apple, CUDA on NVIDIA; skipped without a device
julia --project=test test/runtests.jl gpu ext  # runs both the gpu tests and the extension tests (enzyme, reactant, etc.)
```

`KD_TEST_GPU=none|metal|cuda` overrides the GPU backend choice. The Triton tests run from recorded fixtures kept
in an artifact (`test/Artifacts.toml`) that is downloaded the first time a test needs it, so no Python is required.
`KD_FIXTURES=/dir` points the tests at a different local directory holding `triton/` and `trifast/`;
`test/fixtures/make_triton_fixture.py float32` regenerates the fixtures on a NVIDIA machine using float32 precision 
so you can test local triton versions (alternatives are float16 and bfloat16). 
