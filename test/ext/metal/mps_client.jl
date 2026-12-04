# Locating the jax-mps Metal PJRT plugin, for the tests and benchmarks that need a Reactant client
# that actually traces to a GPU.
#
# Reactant's default client is CPU, and `backend_of` answers `CPUBackend()` for a traced array under
# it, so an op call takes the host path and the device-kernel route is untested unless a Metal client
# is made the default. Anything exercising that path has to ask for this client explicitly.
#
# The client is the "mps" backend JaxMPSPlugin (lib/) registers with Reactant, from its plugin artifact or from
# `JAX_MPS_PLUGIN`; without a plugin that loads, the traced tests skip.
#
# No side effects on include: `mps_client()` is a function, and returns `nothing` rather than
# throwing when there is no plugin, so callers skip cleanly on a machine without it.

# MLX (the engine behind the plugin) reserves ~1.5x the working set and does not release freed
# buffers between unrelated compiles. Must be set before the plugin creates its client.
get!(ENV, "JAX_MPS_CACHE_LIMIT_BYTES", string(4 * 1024^3))

"""
    mps_client() -> Reactant PJRT client or `nothing`

Reactant's "mps" client, or `nothing` if no plugin is registered or it fails to load. Reactant's
default backend is left as it was.
"""
function mps_client()
    backends = Reactant.Accelerators.Registration.RegisteredBackends
    any(b -> b.platform_name == "mps", backends) || return nothing
    default = Reactant.XLA.default_backend()
    return try
        Reactant.XLA.client("mps")
    catch
        nothing
    finally
        Reactant.set_default_backend(default)
    end
end
