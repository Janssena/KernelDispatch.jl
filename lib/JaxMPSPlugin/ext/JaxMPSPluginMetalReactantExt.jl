module JaxMPSPluginMetalReactantExt

# Registers the plugin with Reactant as its "mps" backend.

using JaxMPSPlugin: JaxMPSPlugin, ARTIFACT, LIBRARY
using LazyArtifacts: LazyArtifacts
using Metal: Metal
using Reactant: Reactant

"The plugin's library: `JAX_MPS_PLUGIN` if set, else the artifact's, downloaded on first use."
function plugin_library(toml=JaxMPSPlugin.artifacts_toml())
    path = JaxMPSPlugin.override()
    isempty(path) || return path
    return joinpath(LazyArtifacts.ensure_artifact_installed(ARTIFACT, toml), LIBRARY)
end

make_client(; kwargs...) = Reactant.XLA.PJRT.MakeClientUsingPluginAPI(plugin_library(), "mps", "MPS")

function register_backend()
    registration = Reactant.Accelerators.Registration
    # Someone else's "mps" (a future Reactant's own, say) stays: registering a name twice is an error.
    any(b -> b.platform_name == "mps", registration.RegisteredBackends) && return nothing
    # Reactant makes the client of EVERY registered backend on first use and defaults to the highest priority. This one
    # is below the CPU's (100), so loading Metal does not move anyone's Reactant code to the GPU.
    registration.register_backend("mps"; priority=10, pjrt_initialize_function=make_client)
    return nothing
end

# The plugin is built for Apple silicon, macOS 14 and later.
supported() = Sys.isapple() && Sys.ARCH === :aarch64 && Metal.macos_version() >= v"14" && Metal.functional()

function __init__()
    Reactant.XLA.REACTANT_XLA_RUNTIME == "PJRT" || return nothing
    supported() && JaxMPSPlugin.available() && register_backend()
    return nothing
end

end
