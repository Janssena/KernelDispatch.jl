# A kernel's variants on disk: one TOML manifest per (op, kernel), next to the binaries.

# `<cache_dir(op)>/[<target>/]<kernel>`: a device architecture's binaries have a directory of their own, so
# machines with different GPUs can share a cache; no target (the host, Metal, portable) keeps the plain path.
kernel_dir(op::AbstractKernelOp, k::AbstractKernel; target::AbstractString=current_target()) =
    isempty(target) ? joinpath(cache_dir(op), String(kernelname(k))) :
    joinpath(cache_dir(op), String(target), String(kernelname(k)))
manifest_path(op, k; target::AbstractString=current_target()) = joinpath(kernel_dir(op, k; target), "manifest.toml")

# Key elements are Symbols, integers or Bools; `repr` round-trips them through `Meta.parse`.
_key_str(key::Tuple) = [repr(x) for x in key]
_key_parse(strs) = Tuple(begin
    x = Meta.parse(s)
    x isa QuoteNode ? x.value : x
end for s in strs)

# 2: `abi` and `target` per binary replace `is_ka` (a version-1 manifest, with `is_ka`, still loads).
# 3: a binary may carry its `signature` (a list of tokens, or `false`); a binary without one loads as unknown.
const MANIFEST_VERSION = 3

function save_manifest(op, k; target::AbstractString=current_target())
    vs = variants(op, k; target)
    tbl = Dict{String,Any}("format_version" => MANIFEST_VERSION, "source_tag" => source_tag(k), "variant" => [
        Dict{String,Any}("key" => _key_str(key), "binary" => [
            Dict{String,Any}("name" => String(n), "file" => basename(b.file), "entry" => b.entry,
                "threadgroup" => b.threadgroup, "tile" => collect(b.tile), "abi" => String(b.abi),
                "target" => b.target, "shared_mem" => b.shared_mem, "params" => Dict(String(p) => x for (p, x) in pairs(b.params)),
                (isnothing(b.signature) ? () : ("signature" => (b.signature isa Bool ? b.signature : collect(b.signature)),))...)
            for (n, b) in sort(collect(v); by=first)])
        for (key, v) in sort(collect(vs); by=string ∘ first)])
    open(io -> TOML.print(io, tbl), manifest_path(op, k; target), "w")
    # Binaries no variant names any more (a re-registered variant's predecessor) are removed. Only
    # regular files: a package may keep its own data beside a kernel's binaries in a subdirectory
    # (a tuning calibration, say).
    keep = Set(basename(b.file) for v in values(vs) for b in values(v))
    kdir = kernel_dir(op, k; target)
    for f in readdir(kdir)
        path = joinpath(kdir, f)
        (f == "manifest.toml" || f in keep || !isfile(path)) || rm(path; force=true)
    end
end

# Never throws: a missing, corrupt or stale manifest is simply no variants — a kernel that can build
# its own (`build!`) rebuilds, any other is registered again.
function load_manifest(op, k; target::AbstractString=current_target())
    out = Dict{Tuple,Variant}()
    path = manifest_path(op, k; target)
    isfile(path) || return out
    try
        raw = TOML.parsefile(path)
        get(raw, "source_tag", "") == source_tag(k) || return out
        dir = dirname(path)
        for vd in get(raw, "variant", Any[])
            v = Variant()
            for bd in vd["binary"]
                file = joinpath(dir, bd["file"])
                isfile(file) || (v = nothing; break)
                abi = haskey(bd, "abi") ? Symbol(bd["abi"]) : (get(bd, "is_ka", false) ? :ka : :explicit)
                v[Symbol(bd["name"])] = KernelBinary(file, bd["entry"], bd["threadgroup"],
                    NamedTuple(Symbol(p) => x for (p, x) in bd["params"]), abi,
                    get(bd, "tile", (bd["threadgroup"], 1, 1)), get(bd, "target", ""), get(bd, "shared_mem", 0),
                    _loaded_signature(get(bd, "signature", nothing)))
            end
            isnothing(v) || (out[_key_parse(vd["key"])] = v)
        end
    catch
    end
    return out
end
