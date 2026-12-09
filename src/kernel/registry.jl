# Which ops, kernels and variants exist: the tables, registration, variant lookup and `add_variant!`.

# Registration is lazy: nothing here defines methods, so it can all happen at first use. Variants are
# keyed by the op and kernel TYPES, so they never mix across equally named ops; the name tables (`OPS`,
# `KERNELS`) only resolve names, and refuse a second type under a taken name.
const Variant = Dict{Symbol,KernelBinary}
const OPS = Dict{Symbol,AbstractKernelOp}()
const KERNELS = Dict{Symbol,Dict{Symbol,AbstractKernel}}()
const VARIANTS = Dict{Tuple{DataType,DataType,String},Dict{Tuple,Variant}}()

"""
`variants(op, kernel; target=current_target()) -> Dict{Tuple,Variant}`: the kernel's variants, by key, for
the device architecture `target` (see [`current_target`](@ref)): binaries built for one architecture are kept
apart from another's. The first access in a session loads them from the kernel's manifest, so persisted
variants need no registration.
"""
variants(op::AbstractKernelOp, k::AbstractKernel; target::AbstractString=current_target()) =
    get!(() -> load_manifest(op, k; target), VARIANTS, (typeof(op), typeof(k), String(target)))

"""
    register_kernel!(op, kernel) -> kernel

Make `kernel` known to `op` by name, and `op` by its name: for [`use_kernel!`](@ref)`(op, name)` and
[`list_kernels`](@ref). (Re)loads the kernel's persisted variants.

Rarely needed: an op's [`@default_kernel`](@ref) candidates are registered on first use, and
`use_kernel!(op, kernel)` registers the kernel it selects. Call it to have another kernel (say, one
from another package) selectable by name and listed before its first use. Registering the same kernel
again only reloads its manifest; a DIFFERENT kernel under a name the op already has throws, as does a
different op under a name already taken: they would share one entry, directory and manifest.
"""
function register_kernel!(op::AbstractKernelOp, k::AbstractKernel)
    on, kn = _register_op!(op), kernelname(k)
    ks = get!(() -> Dict{Symbol,AbstractKernel}(), KERNELS, on)
    prev = get(ks, kn, nothing)
    (isnothing(prev) || typeof(prev) === typeof(k)) || throw(ArgumentError(
        "op `:$on` already has a kernel named `:$kn` ($(typeof(prev)), from " *
        "$(parentmodule(typeof(prev)))); give $(typeof(k)) another `kernelname`"))
    ks[kn] = k
    merge!(variants(op, k), load_manifest(op, k))
    return k
end

# Make `op` known by its name, refusing a name another op type has; returns the name.
function _register_op!(op::AbstractKernelOp)
    on = opname(op)
    prev = get(OPS, on, nothing)
    (isnothing(prev) || typeof(prev) === typeof(op)) || throw(ArgumentError(
        "an op named `:$on` is already registered ($(typeof(prev)), from $(parentmodule(typeof(prev)))); " *
        "give $(typeof(op)) another `opname`"))
    OPS[on] = op
    return on
end

_op(op::AbstractKernelOp) = op
_op(::Type{O}) where {O<:AbstractKernelOp} = O()
function _op(name::Symbol)
    haskey(OPS, name) && return OPS[name]
    found = filter(o -> opname(o) === name, _declared_ops())
    length(found) == 1 && (_register_op!(only(found)); return only(found))
    isempty(found) || throw(ArgumentError(
        "several ops are named `:$name` ($(join(map(typeof, found), ", "))); pass the op itself"))
    throw(ArgumentError("no op named `:$name`. Ops: " *
        _names(union(keys(OPS), map(opname, _declared_ops())))))
end

# The ops with a `@default_kernel` in the loaded code: the singleton op types of
# `default_candidates`' methods. How a name finds an op that nothing has registered yet.
function _declared_ops()
    ops = AbstractKernelOp[]
    for m in methods(default_candidates)
        sig = Base.unwrap_unionall(m.sig)
        length(sig.parameters) == 2 || continue
        T = sig.parameters[2]
        (T isa DataType && T <: AbstractKernelOp && Base.issingletontype(T)) && push!(ops, T.instance)
    end
    return ops
end

_names(xs) = isempty(xs) ? "(none)" : join(sort([":$x" for x in xs]), ", ")

"""
    variant(op, kernel, key; target=current_target()) -> Variant

The variant serving `key`: an exact match, else the kernel's [`nearest`](@ref) choice, else what
its [`build!`](@ref) creates. Throws when none exists. `target` selects the architecture's variants;
`build!` always builds for the current device, so a lookup for another target only finds what is registered.
"""
function variant(op::AbstractKernelOp, k::AbstractKernel, key::Tuple; target::AbstractString=current_target())
    vs = variants(op, k; target)
    v = _lookup(op, k, vs, key)
    isnothing(v) || return v
    untraced(() -> build!(op, k, key))          # a build compiles a kernel: not something to run inside a trace
    v = _lookup(op, k, vs, key)
    isnothing(v) || return v
    throw(ArgumentError("kernel `:$(kernelname(k))` of op `:$(opname(op))` has no variant for key " *
        "$key. Registered: $(sort(collect(keys(vs)); by=string))"))
end

function _lookup(op, k, vs, key)
    haskey(vs, key) && return vs[key]
    isempty(vs) && return nothing
    nk = nearest(op, k, keys(vs), key)
    return isnothing(nk) ? nothing : vs[nk]
end

"""
    add_variant!(op, kernel, key; binaries...) -> Variant

Register the variant for `key`: one [`KernelBinary`](@ref) per launch name (`fwd=…, dq=…`). Each binary is
COPIED into the kernel's cache directory (so it survives its original moving) and the manifest is
rewritten. The copy is named `<launch name>_<id>.<ext>`, `id` being the first 8 hex digits of a hash
of the file's contents, `key` and the launch name: a different binary never takes a registered one's
file. Binaries no variant names any more are removed.
"""
function add_variant!(op::AbstractKernelOp, k::AbstractKernel, key::Tuple; binaries...)
    isempty(binaries) && throw(ArgumentError("a variant needs at least one binary"))
    return _add_variant!(op, k, key, binaries, current_target())
end

function _add_variant!(op::AbstractKernelOp, k::AbstractKernel, key::Tuple, binaries, target::AbstractString)
    dir = kernel_dir(op, k; target)
    mkpath(dir)
    v = Variant()
    for (name, b) in pairs(binaries)
        isfile(b.file) || throw(ArgumentError("binary `$(b.file)` does not exist"))
        id = first(string(hash(read(b.file), hash((key, name))); base=16, pad=16), 8)
        dst = joinpath(dir, "$(name)_$(id)$(lowercase(splitext(b.file)[2]))")
        abspath(b.file) == abspath(dst) || cp(b.file, dst; force=true)
        v[name] = KernelBinary(dst, b.entry, b.threadgroup, b.params, b.abi, b.tile, b.target, b.shared_mem, b.signature)
    end
    variants(op, k; target)[key] = v
    save_manifest(op, k; target)
    return v
end

# No key means empty Tuple:
add_variant!(op::AbstractKernelOp, k::AbstractKernel; kwargs...) = 
    add_variant!(op, k, (); kwargs...)
