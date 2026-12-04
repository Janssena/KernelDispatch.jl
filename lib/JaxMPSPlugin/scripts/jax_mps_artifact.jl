# Packages a jax-mps build as the `jax_mps_plugin` artifact and writes its entry in JaxMPSPlugin's Artifacts.toml.
#
#     julia scripts/jax_mps_artifact.jl <wheel or lib directory> <jax-mps checkout> <tag> <licence folder>
#
# `<tag>` is the tag on github.com/Janssena/jax-mps that the build was made from, e.g. `kd-v0.11.2.1`. Not a `v*` tag:
# the fork's CI treats those as upstream releases and publishes to PyPI. `<licence folder>` holds the licences of the
# code linked into the build; it is packaged as `third_party_licenses/`.
#
# Writes the tarball into the current directory; upload it to the release of that tag. A published asset is never
# replaced: a new build gets a new tag, so each JaxMPSPlugin version names exactly one build.

using Base.BinaryPlatforms: Platform
using Pkg.Artifacts: archive_artifact, bind_artifact!, create_artifact

const FILES = ("libpjrt_plugin_mps.dylib", "mlx.metallib")

length(ARGS) == 4 || error("usage: julia scripts/jax_mps_artifact.jl <wheel or lib directory> <jax-mps checkout> <tag> " *
    "<licence folder>")
const SOURCE, CHECKOUT = abspath(ARGS[1]), abspath(ARGS[2])
const TAG = ARGS[3]
const LICENCES = abspath(ARGS[4])
isdir(LICENCES) || error("no licence folder $LICENCES")
startswith(TAG, "v") && error("a `v*` tag makes the fork's CI publish to PyPI; use e.g. `kd-$TAG`")

git(args...) = readchomp(`git -C $CHECKOUT $args`)
at_tag(path) = git("show", "$TAG:$path")

# The directory holding the two files: `SOURCE` itself, or what a wheel has in jax_plugins/mps/lib/.
function lib_directory(source)
    isdir(source) && return source
    dir = mktempdir()
    run(`unzip -q -j $source "jax_plugins/mps/lib/*" -d $dir`)
    return dir
end

const COMMIT = git("rev-parse", "$TAG^{commit}")       # errors if the tag does not exist
const LIBDIR = lib_directory(SOURCE)
foreach(f -> isfile(joinpath(LIBDIR, f)) || error("no $f in $SOURCE"), FILES)

const HASH = create_artifact() do dir
    foreach(f -> cp(joinpath(LIBDIR, f), joinpath(dir, f)), FILES)
    cp(LICENCES, joinpath(dir, "third_party_licenses"))
    write(joinpath(dir, "LICENSE"), at_tag("LICENSE") * "\n")
    write(joinpath(dir, "BUILDINFO"), """
        source = https://github.com/Janssena/jax-mps (a modified build of tillahoffmann/jax-mps)
        tag = $TAG
        commit = $COMMIT
        mlx = $(strip(at_tag("third_party/mlx/version.txt")))
        macos_deployment_target = $(strip(at_tag("macos-deployment-target")))
        """)
end

const ASSET = "jax-mps-$TAG-aarch64-apple-darwin.tar.gz"
const SHA256 = archive_artifact(HASH, abspath(ASSET))
const URL = "https://github.com/Janssena/jax-mps/releases/download/$TAG/$ASSET"
const TOML = joinpath(dirname(@__DIR__), "Artifacts.toml")

bind_artifact!(TOML, "jax_mps_plugin", HASH; platform=Platform("aarch64", "macos"),
    download_info=[(URL, SHA256)], lazy=true, force=true)

println("""
    wrote $(abspath(ASSET))
    bound `jax_mps_plugin` in $TOML to $URL
    commit $COMMIT

    Next: upload the tarball to that release. This machine now has the artifact installed, so test the download itself
    with an empty first depot: JULIA_DEPOT_PATH=<new directory>: julia ...""")
