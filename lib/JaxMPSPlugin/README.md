# JaxMPSPlugin.jl

Runs [Reactant](https://github.com/EnzymeAD/Reactant.jl) on Apple GPUs through the
[jax-mps](https://github.com/tillahoffmann/jax-mps) PJRT plugin.

```julia
using JaxMPSPlugin, Metal, Reactant
Reactant.set_default_backend("mps")
```

The plugin is an **unofficial, modified build** of jax-mps, from [this fork](https://github.com/Janssena/jax-mps): it
adds the `mps.metal_kernel_lib` custom call that [KernelDispatch](https://github.com/Janssena/KernelDispatch.jl) emits.
It is downloaded on Reactant's first use, on Apple silicon with macOS 14 or later only. Elsewhere the package does
nothing.

- Reactant's default stays the CPU until you call `set_default_backend("mps")`.
- Reactant creates the client of every registered backend on its first use, so the Metal client exists (and logs its
  start-up lines) even in a program that stays on the CPU.
- The name is `"mps"`: `set_default_backend("gpu")` does not find it.
- A process can load a jax-mps plugin only once. Do not also call `MakeClientUsingPluginAPI`; take this client,
  `Reactant.XLA.client("mps")`. Packages that need the plugin should depend on this one.
- `JAX_MPS_PLUGIN=/path/to/libpjrt_plugin_mps.dylib` (with `mlx.metallib` next to it) replaces the downloaded build.
  Set it before loading.

## Releasing a new build

1. Tag the fork, e.g. `kd-v0.11.2.2`. Never a `v*` tag: the fork's CI publishes those to PyPI.
2. In an empty directory, run
   `julia <this package>/scripts/jax_mps_artifact.jl <wheel or lib directory> <jax-mps checkout> <tag> <licence folder>`.
   It writes the tarball there and the entry in this package's `Artifacts.toml`.
3. Upload the tarball to that tag's release and publish it. A published asset is never replaced.
4. Bump this package's version, as a breaking one if the plugin's call format changed, and register it.

The Julia code is MIT licensed. The build carries its own licences: jax-mps' (Apache 2.0) in `LICENSE`, and those of
the code linked into it in `third_party_licenses/`.
