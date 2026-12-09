# Prints the CI jobs of the Reactant version sweep as a JSON array of `{"reactant": ..., "julia": ...}`, to stdout; with
# GITHUB_OUTPUT set also as `jobs=[...]` there.
#
#     julia .github/scripts/reactant_matrix.jl spread     # a handful of releases, for every push and pull request
#     julia .github/scripts/reactant_matrix.jl all        # every release the compat bound allows, for the weekly sweep
#
# Each release runs on the newest Julia. One more job runs the lowest Reactant on the lowest Julia (the oldest
# combination Project.toml allows). "all" is read from the General registry when it runs, so a release published after
# this file was written is tested without an edit. Yanked releases are skipped. The compat bounds come from Project.toml.
#
# `SPREAD` straddles the releases where something the extension uses changed (see
# `ext/KernelDispatchReactantExt/compat.jl`): the compat lower bound, 0.2.291 (`enzyme_pass` changed), 0.2.309 (the
# `kernelad` passes around Enzyme), and the newest release.

using Downloads, TOML, Pkg

const SPREAD = ["0.2.279", "0.2.284", "0.2.291", "0.2.295", "0.2.302", "0.2.309"]
const LATEST_JULIA = "1"      # `julia-actions/setup-julia` takes this as the newest 1.x release
const REGISTRY_URL = "https://raw.githubusercontent.com/JuliaRegistries/General/master/R/Reactant/Versions.toml"

function releases(; versions_toml::AbstractString=Downloads.download(REGISTRY_URL))
    entries = TOML.parsefile(versions_toml)
    return sort!([VersionNumber(v) for (v, info) in entries if !get(info, "yanked", false)])
end

function select(mode::AbstractString, all::Vector{VersionNumber}, compat::AbstractString)
    allowed = filter(in(Pkg.Types.semver_spec(compat)), all)
    isempty(allowed) && error("no Reactant release satisfies compat \"$compat\"")
    mode == "all" && return allowed
    mode == "spread" || error("unknown mode `$mode`: expected `spread` or `all`")
    # The newest release too, even when it is not in the list; a listed release a registry no longer offers is dropped.
    return sort!(unique([filter(in(allowed), VersionNumber.(SPREAD)); last(allowed)]))
end

function main(mode; project=joinpath(@__DIR__, "..", "..", "Project.toml"), versions_toml=nothing)
    compat = TOML.parsefile(project)["compat"]
    available = isnothing(versions_toml) ? releases() : releases(; versions_toml)
    chosen = select(mode, available, compat["Reactant"])
    jobs = [(reactant=string(v), julia=LATEST_JULIA) for v in chosen]
    push!(jobs, (reactant=string(first(chosen)), julia=compat["julia"]))      # the lowest Reactant on the lowest Julia
    json = string("[", join(("{\"reactant\":\"$(j.reactant)\",\"julia\":\"$(j.julia)\"}" for j in jobs), ","), "]")
    println(json)
    out = get(ENV, "GITHUB_OUTPUT", "")
    isempty(out) || open(io -> println(io, "jobs=", json), out, "a")
    return jobs
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(isempty(ARGS) ? "spread" : ARGS[1])
