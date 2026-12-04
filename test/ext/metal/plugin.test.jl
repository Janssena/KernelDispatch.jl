# The jax-mps plugin with Reactant loaded: what JaxMPSPlugin's extension loads and what registering it does. The lookup
# without a device is tested in lib/JaxMPSPlugin/test.

using Test, KernelDispatch, Reactant

@testset "which library" begin
    ext = Base.get_extension(KernelDispatch.JaxMPSPlugin, :JaxMPSPluginMetalReactantExt)
    @test ext !== nothing
    withenv("JAX_MPS_PLUGIN" => "/somewhere/plugin.dylib") do     # the override wins, and nothing is downloaded
        @test ext.plugin_library() == "/somewhere/plugin.dylib"
    end
end

# In a process of its own: the other tests change Reactant's default backend.
if traced_client() === nothing
    @info "no jax-mps plugin: skipping the registration test"
else
    @testset "loading registers \"mps\" and leaves the default on the CPU" begin
        code = """
            using KernelDispatch, Metal, Reactant
            name(client) = lowercase(Reactant.XLA.platform_name(client))
            print(name(Reactant.XLA.default_backend()), " ")
            Reactant.set_default_backend("mps")
            print(name(Reactant.XLA.default_backend()))
            """
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
        @test readchomp(pipeline(cmd; stderr=devnull)) == "cpu mps"
    end
end
