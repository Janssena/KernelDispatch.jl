"""
    JaxMPSPlugin

The jax-mps PJRT plugin (Reactant on Apple GPUs), as Reactant's `"mps"` backend. Load it with `Metal` and `Reactant`,
then `Reactant.set_default_backend("mps")`.

The plugin is the build of github.com/Janssena/jax-mps that this package's `Artifacts.toml` pins, or the library
`JAX_MPS_PLUGIN` names. A process can load a jax-mps plugin only once, which is why one package owns it: packages
that need it depend on this one instead of loading it themselves.
"""
module JaxMPSPlugin

# Only `Artifacts` here, so that depending on this package costs nothing on other platforms: `LazyArtifacts` (which
# loads Pkg) is imported by the extension, where Reactant has loaded it already.
using Artifacts: artifact_meta

const ARTIFACT = "jax_mps_plugin"
const LIBRARY = "libpjrt_plugin_mps.dylib"     # `mlx.metallib` has to sit next to it

artifacts_toml() = joinpath(pkgdir(@__MODULE__), "Artifacts.toml")

"The library `JAX_MPS_PLUGIN` names, or `\"\"`."
override() = get(ENV, "JAX_MPS_PLUGIN", "")

"Whether there is a plugin to load on this platform, without downloading it."
available(toml=artifacts_toml()) = !isempty(override()) || artifact_meta(ARTIFACT, toml) !== nothing

end
