# Preparing a launch (`prepare_launch`: its grid and argument slots) and running it (`execute`).

"""
    Launch

One concrete launch of a [`KernelBinary`](@ref), made by [`prepare_launch`](@ref) and run by
[`execute`](@ref) or timed by [`time_binary`](@ref):

- `binary`: what is launched;
- `args`, `extras`: the arguments as they will be bound (device wrappers already densified),
  `OutArray`s still unallocated. `args` is a typed tuple, so the outputs' types infer;
- `prelude`: what the binary takes ahead of its arguments (for an `abi = :ka` binary the backend's state
  words and KA's context, else nothing);
- `groups`: the threadgroups the problem needs, `cld.(extent, tile)`;
- `grid`: the grid actually dispatched (`groups`, flattened by [`ka_grid`](@ref) for an `abi = :ka` binary);
- `label`: its name in [`record_bindings`](@ref).
"""
struct Launch{A<:Tuple,E<:Tuple,P<:AbstractVector}
    binary::KernelBinary
    args::A
    extras::E
    prelude::P
    groups::NTuple{3,Int}
    grid::NTuple{3,Int}
    label::Symbol
end

"""
    prepare_launch(b::KernelBinary, args...; extent, extras=(), label=Symbol(b.entry), check_types=true) -> Launch

Turn a problem size into a concrete [`Launch`](@ref) of `b`, without running it, after checking the arguments against the
binary's `signature` (`check_types=false` skips that check): `cld.(extent, b.tile)`
threadgroups, the prelude and grid of the binary's ABI (KA's context and flat grid for `:ka`), device wrappers densified
([`device_dense`](@ref)). The binary need not be registered. Binding follows [`call_binary`](@ref):
`(args..., extras...)` in the order given.
"""
function prepare_launch(b::KernelBinary, args...; 
    extent=nothing, extras::Tuple=(), label::Symbol=Symbol(b.entry), check_types::Bool=true
)
    isnothing(extent) && throw(ArgumentError(
        "no launch size for binary `$(b.entry)`: pass `extent=` (the problem size, divided by the " *
        "binary's `tile`)"
    ))

    proto = _first_array(args)
    isnothing(proto) && throw(ArgumentError("binary `$(b.entry)` was launched without any array argument"))
    
    be = backend_of(proto)
    be isa GPUBackend && untraced(() -> check_binary(be, b))      # asks the device (its architecture): outside a trace
    check_types && check_signature(be, b, args, extras)
    groups = cld.(_pad3(extent), b.tile)
    prelude, grid = _prelude_and_grid(be, b, groups)
    _make_dense = Base.Fix1(_dense_arg, be)

    return Launch(
        b, 
        map(_make_dense, args), 
        map(_make_dense, extras), 
        prelude, groups, grid, label
    )
end

# An argument as it will be bound: device wrappers densified. An `InOutArray` is written by the kernel, so its array must
# BE the dense one: a copy would take the update and lose it.
_dense_arg(be, x) = device_dense(be, x)
function _dense_arg(be, x::InOutArray)
    y = device_dense(be, x.array)
    y === x.array || throw(ArgumentError(
        "an `InOutArray` argument must be a dense array the kernel can write in place, not a $(typeof(x.array)) " *
        "(which would be copied first, losing the update): pass `parent(x)` or `collect` it into an array"))
    return x
end

# What `b` takes ahead of its arguments, and the grid it is dispatched on, for `groups` threadgroups, by its
# ABI. The two built-in ABIs are branched on, not dispatched, so the result infers; any other ABI is an
# extension's (`abi_prelude_and_grid`), asserted to the same type.
function _prelude_and_grid(be::KernelBackend, b::KernelBinary, groups::NTuple{3,Int})
    abi = getfield(b, :abi)
    abi === :explicit && return (Any[], groups)
    if abi === :ka     # KA's context (built by KA from this grid) ahead of the arguments, the backend's own grid
        ctx, ghost = ka_context(be, groups, b.threadgroup)
        return (ka_prelude(be, ctx, ghost), ka_grid(be, groups))
    end
    return abi_prelude_and_grid(Val(abi), be, b, groups)::Tuple{Vector{Any},NTuple{3,Int}}
end

"""
    abi_prelude_and_grid(::Val{abi}, backend, b::KernelBinary, groups) -> (prelude::Vector{Any}, grid::NTuple{3,Int})

What a binary of a non-built-in ABI (`b.abi`, neither `:explicit` nor `:ka`) takes ahead of its arguments, and the
grid it is dispatched on. An extension that supports such a binary (a Triton one, say) defines a method for its
`Val{:name}`. No default: a binary whose ABI nothing implements is refused here, not launched with a shifted
argument list.
"""
abi_prelude_and_grid(::Val{A}, be::KernelBackend, b::KernelBinary, groups) where {A} = throw(ArgumentError(
    "binary `$(b.entry)` declares ABI `:$A`, which no loaded extension implements for $(typeof(be))"))

"""
    execute(l::Launch) -> Tuple

Run a prepared [`Launch`](@ref) and return its outputs, in `OutArray` order. What running means is
the arrays' business: eager device arrays are launched (the backend extension's `execute(proto, l)`
method), traced arrays become a custom call, and inside [`record_bindings`](@ref) nothing runs.
"""
execute(l::Launch) = execute(_first_array(l.args), l)

execute(proto, ::Launch) = throw(ArgumentError(
    "no backend can execute a launch on a $(typeof(proto)); load the package for that backend"
))

"""
    bind_slots(proto, prelude, args, extras) -> (bound, slots)

The one binding rule, shared by every eager launch ([`execute`](@ref), [`time_binary`](@ref)):
each [`OutArray`](@ref) of `args` is allocated like `proto` (zero-filled if it asks) and each [`InOutArray`](@ref) is
its array, giving `bound`; `slots` are `(prelude..., bound..., extras...)` in order, a `Val` taking no slot.
"""
function bind_slots(proto, prelude, args::Tuple, extras::Tuple)
    bound = map(args) do a
        return a isa OutArray ? _alloc_out(proto, a) : a isa InOutArray ? a.array : a
    end
    
    slots = Any[prelude...]
    for a in (bound..., extras...)
        a isa Val || push!(slots, a)
    end
    return (bound, slots)
end

function _alloc_out(proto, o::OutArray{T}) where {T}
    a = similar(proto, T, o.dims)
    o.zero && fill!(a, zero(T))
    return a
end

"""
    max_threads(binary::KernelBinary; backend=device_backend()) -> Int
    max_threads(backend, binary::KernelBinary) -> Int

The compiled binary's own threads-per-threadgroup ceiling: what its register use leaves of the
device's. Dispatching over it does not raise but returns garbage AND an impossibly fast time, so
eager launches and [`time_binary`](@ref) refuse it; a tuner asks this first to skip the
candidate. The two-argument form is implemented by the backend extension.
"""
max_threads(b::KernelBinary; backend::KernelBackend=device_backend()) = max_threads(backend, b)

max_threads(be::KernelBackend, ::KernelBinary) = throw(ArgumentError(
    "no `max_threads` for backend $(typeof(be)); load the package for that backend"
))
