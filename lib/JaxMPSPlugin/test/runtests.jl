# Runs anywhere: no GPU, no download. What registering does to Reactant is tested in KernelDispatch's
# test/ext/metal/plugin.test.jl, which has Metal and Reactant.
#
#     julia --project=lib/JaxMPSPlugin/test -e 'using Pkg; Pkg.instantiate()'
#     julia --project=lib/JaxMPSPlugin/test lib/JaxMPSPlugin/test/runtests.jl

using Test, TOML
using JaxMPSPlugin

@testset "JaxMPSPlugin" begin
    @testset "which plugin" begin
        mktempdir() do dir
            empty_toml = joinpath(dir, "Empty.toml")
            write(empty_toml, "")
            withenv("JAX_MPS_PLUGIN" => nothing) do
                @test !JaxMPSPlugin.available(empty_toml)
                @test !JaxMPSPlugin.available(joinpath(dir, "no_such_file.toml"))
                # the shipped entry is for Apple silicon only
                @test JaxMPSPlugin.available() == (Sys.isapple() && Sys.ARCH === :aarch64)
            end
            withenv("JAX_MPS_PLUGIN" => "/somewhere/plugin.dylib") do
                @test JaxMPSPlugin.available(empty_toml)
                @test JaxMPSPlugin.override() == "/somewhere/plugin.dylib"
            end
        end
    end

    @testset "the artifact entry" begin
        entry = only(TOML.parsefile(JaxMPSPlugin.artifacts_toml())[JaxMPSPlugin.ARTIFACT])
        @test (entry["os"], entry["arch"], entry["lazy"]) == ("macos", "aarch64", true)
        download = only(entry["download"])
        @test startswith(download["url"], "https://github.com/Janssena/jax-mps/releases/download/")
        @test !occursin("/download/v", download["url"])      # a `v*` tag would publish the fork to PyPI
    end
end
