# The op, kernel and binary types.

"""
    AbstractKernelOp

An operation that runs as compiled kernels. Subtype it with a singleton:

    struct Axpy <: AbstractKernelOp end

Its name ([`opname`](@ref)) defaults to the type's; define it for an identifier that survives renaming.

Calling it (`Axpy()(args...)`) runs [`host`](@ref) on host arrays and [`forward`](@ref) on device
arrays, with its [`default_kernel`](@ref) or the one selected by [`use_kernel!`](@ref).
"""
abstract type AbstractKernelOp end

"""
    AbstractKernel

One implementation of an op, switchable with [`use_kernel!`](@ref):

    struct AxpyKA <: AbstractKernel end

Its name ([`kernelname`](@ref)) defaults to the type's; define it for an identifier that survives
renaming. Nothing needs registering: an op's [`@default_kernel`](@ref) candidates and any kernel
passed to `use_kernel!` are registered on first use.

It needs a [`forward`](@ref) method (and a [`backward`](@ref) one to differentiate), which build its
binary's arguments and launch it with [`call_binary`](@ref). Its other methods ([`variant_key`](@ref),
[`extras`](@ref), [`nearest`](@ref), [`build!`](@ref), [`source_tag`](@ref)) say how its binaries are
chosen and launched.
"""
abstract type AbstractKernel end

"""
    KernelBinary(file; entry=basename without extension, threadgroup, tile=(threadgroup, 1, 1),
        params=(;), abi=:explicit, target="")

One compiled launch, everything about it persisted with it in the manifest.

- `file` is the compiled binary: a `.metallib` on Metal; a `.cubin` or `.ptx` on CUDA (a cubin is machine
  code for one architecture, PTX is text the driver or XLA compiles at load). Any other extension is refused
  on CUDA.

- `entry` is the name of the kernel function inside `file`, the one the runtime launches. It defaults
  to the file name without its extension, which is right whenever the file is named after its
  function (trifast's `_fwd.metallib`, everything from [`ka_compile`](@ref)). Set it only when the
  function is named otherwise, or the file holds several functions. It is fixed here, from the
  original path, because [`add_variant!`](@ref) copies the file into the registry under a new name.
  It is unrelated to the launch name a variant files the binary under (`fwd=` in `add_variant!`, the
  name `call_binary` takes): that is your label for its role, this is the toolchain's name for it.
- `threadgroup` is the number of threads per threadgroup the binary is dispatched with.
- `tile` is how much of the problem one threadgroup covers along each axis: [`call_binary`](@ref)
  launches `cld.(extent, tile)` threadgroups for the `extent` a call passes it. The default,
  `(threadgroup, 1, 1)`, is one item per thread; a Triton kernel running one program per item has
  `tile=(1, 1, 1)`, a kernel tiling a matrix in 32×32 blocks `(32, 32, 1)`. An integer or a shorter
  tuple is padded with 1s. It is a property of the build, so it changes with the binary when retuned.
  Any grid can be launched this way: with `tile=1`, the extent IS the grid.
- `params` are the tuning numbers it was built with, for [`extras`](@ref) to read.
- `abi` says what the binary takes besides the arguments `call_binary` binds, so the launcher can supply
  it. `:explicit` (the default) takes nothing: exactly the buffers and scalars you bind, in the order given, with
  nothing added or implied (`:plain`, its earlier name, is still accepted). `:ka` marks a binary
  compiled from a KernelAbstractions kernel ([`ka_compile`](@ref) sets it): it takes the backend's
  [`ka_state_words`](@ref) and KA's launch context ahead of its arguments (in the form the backend's
  [`ka_prelude`](@ref) gives; CUDA passes the context as six integers), and is dispatched flat. An
  extension can define another ABI (see `abi_prelude_and_grid`). It is a property of the binary, not of
  the kernel type that holds it: one kernel can register a KA-compiled binary for one launch and a Triton
  one for another. (`is_ka=true` and `b.is_ka` remain as deprecated aliases for `abi=:ka`.)
- `target` names the device architecture the binary was built for (`"sm_86"` for a CUDA cubin), `""` when it
  is portable (a `.metallib`, PTX). [`ka_compile`](@ref) sets it; a prebuilt file can say it, so a launch on
  a device it cannot run on is refused with an explanation instead of failing in the driver.
- `shared_mem` is the dynamic shared memory, in bytes, each threadgroup is launched with (a Triton kernel's
  `shared`; see [`triton_binary`](@ref)). `0` for a kernel that declares its threadgroup memory itself, as
  every Metal and KernelAbstractions kernel does. Metal ignores it.
- `signature` says which argument types the binary was compiled for, so a launch with other types is refused
  instead of computing something else (a `Float16` array read as `Float32`, an `Int64` where the kernel takes a
  4-byte scalar). It lists the arguments [`call_binary`](@ref) binds, in order, `Val`s left out (they take no slot),
  as the types you pass: `signature=(Vector{Float16}, Vector{Float16}, Float32, Int32)`, the vocabulary of
  [`ka_compile`](@ref)'s `argtypes`. [`ka_compile`](@ref) records it itself. `nothing` (the default) means unknown: the
  first launch warns once, naming the `signature=` that fits it, and nothing is checked. `signature=false` declares
  the binary unchecked, silently. `check_types=false` at a launch skips the check for that launch.
"""
struct KernelBinary
    file::String
    entry::String
    threadgroup::Int
    params::NamedTuple
    abi::Symbol
    tile::NTuple{3,Int}
    target::String
    shared_mem::Int
    # `nothing` unknown, `false` declared unchecked, else one token per bound argument (see `bound_tokens`). A Tuple, not
    # a Vector: binaries compare by field identity, and equal tuples of strings are identical.
    signature::Union{Nothing,Bool,Tuple{Vararg{String}}}
    # Fields of `params` kept sorted, so a binary compares equal to itself after a manifest round-trip.
    function KernelBinary(file, entry, threadgroup, params::NamedTuple, abi::Symbol, tile,
            target::AbstractString="", shared_mem::Integer=0, signature=nothing)
        abi === :plain && (abi = :explicit)          # the earlier name of the default ABI
        t = _pad3(tile)
        all(>=(1), t) || throw(ArgumentError("`tile` must be positive along every axis, got $t"))
        shared_mem >= 0 || throw(ArgumentError("`shared_mem` must be non-negative, got $shared_mem"))
        return new(String(file), String(entry), Int(threadgroup), _sorted(params), abi, t, String(target),
            Int(shared_mem), _as_signature(signature))
    end
end

function KernelBinary(file::AbstractString;
    entry::AbstractString=splitext(basename(file))[1],
    threadgroup::Integer,
    tile=(threadgroup, 1, 1),
    params::NamedTuple=NamedTuple(),
    abi::Symbol=:explicit,
    target::AbstractString="",
    shared_mem::Integer=0,
    signature=nothing,
    is_ka::Union{Nothing,Bool}=nothing)       # deprecated alias for `abi=:ka`
    is_ka === true && (abi = :ka)
    return KernelBinary(file, entry, threadgroup, params, abi, tile, target, shared_mem, signature)
end

"""
    KernelBinary(b::KernelBinary; file=b.file, entry=b.entry, threadgroup=b.threadgroup, params=b.params, abi=b.abi,
        tile=b.tile, target=b.target, shared_mem=b.shared_mem, signature=b.signature)

`b` with some fields changed. Unlike rebuilding a binary field by field, it cannot forget one (the `signature`, say).
"""
KernelBinary(b::KernelBinary; file=b.file, entry=b.entry, threadgroup=b.threadgroup, params=b.params, abi=b.abi,
    tile=b.tile, target=b.target, shared_mem=b.shared_mem, signature=b.signature) =
    KernelBinary(file, entry, threadgroup, params, abi, tile, target, shared_mem, signature)

# `b.is_ka`, the pre-`abi` spelling: derived, so there is one source of truth.
function Base.getproperty(b::KernelBinary, s::Symbol)
    s === :is_ka && return getfield(b, :abi) === :ka
    return getfield(b, s)
end
Base.propertynames(::KernelBinary, private::Bool=false) = (fieldnames(KernelBinary)..., :is_ka)

# An extent or tile as three axes: an integer or a tuple of up to three, padded with 1s.
_pad3(x::Integer) = (Int(x), 1, 1)
function _pad3(x::Tuple)
    length(x) <= 3 || throw(ArgumentError("at most three axes, got $(length(x)): $x"))
    return ntuple(i -> i <= length(x) ? Int(x[i]) : 1, 3)
end
_pad3(x::AbstractVector) = _pad3(Tuple(x))

_sorted(nt::NamedTuple) = NamedTuple{Tuple(sort(collect(keys(nt))))}(nt)
