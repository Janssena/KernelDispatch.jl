# Instantiates the test environment (`test/Project.toml`) for CI, optionally with one Reactant version pinned.
#
#     julia .github/scripts/install_test_env.jl [reactant_version]
#
# Julia 1.10's Pkg ignores `[sources]` in test/Project.toml, so there the two local packages are developed by hand.

using Pkg

Pkg.activate("test")
if VERSION < v"1.11"
    Pkg.develop([Pkg.PackageSpec(path="."), Pkg.PackageSpec(path="examples/SDPAOps")])
end
if !isempty(ARGS)
    Pkg.add(Pkg.PackageSpec(name="Reactant", version=VersionNumber(ARGS[1])))
    Pkg.pin("Reactant")
end
Pkg.instantiate()
Pkg.status("Reactant")
