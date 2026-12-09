# The arguments of a differentiated call as leaves: flattening, where a gradient goes, and packing by element type.

# Everything below may run inside traced code, where Reactant turns a `Vector{Any}` into a traced array: it builds
# tuples. Flattening itself runs natively (in the stand-in emission), so it may use vectors.

struct Leaf
    i::Int
end

#     flatten_args(x, isleaf) -> (leaves::Tuple, tree, paths::Tuple)
#
# The values `isleaf` picks out of `x`, looking through `Tuple`s and `NamedTuple`s only; `tree` is `x` with each one
# replaced by a `Leaf` (see `rebuild`), and `paths[i]` the keys that lead from `x` to leaf `i`.
function flatten_args(x, isleaf)
    leaves, paths = Any[], Any[]
    tree = _flatten(x, isleaf, leaves, paths, ())
    return Tuple(leaves), tree, Tuple(paths)
end

function _flatten(x, isleaf, leaves, paths, path)
    if isleaf(x)
        push!(leaves, x)
        push!(paths, path)
        return Leaf(length(leaves))
    elseif x isa Tuple
        return ntuple(i -> _flatten(x[i], isleaf, leaves, paths, (path..., i)), length(x))
    elseif x isa NamedTuple
        return NamedTuple{keys(x)}(ntuple(i -> _flatten(x[i], isleaf, leaves, paths, (path..., keys(x)[i])), length(x)))
    end
    return x
end

# The inverse of `flatten_args`: `tree` with each `Leaf(i)` replaced by `leaves[i]`.
rebuild(t::Leaf, leaves) = leaves[t.i]
rebuild(t::Tuple, leaves) = map(x -> rebuild(x, leaves), t)
rebuild(t::NamedTuple, leaves) = map(x -> rebuild(x, leaves), t)
rebuild(t, leaves) = t

# The part of gradient `g` at `path` (keys as in `flatten_args`), or `nothing` when `g` has none there: a `nothing` on the
# way, or a `NamedTuple` that leaves the field out (as `backward` may, for fields without a gradient).
gradient_at(g, ::Tuple{}) = g

function gradient_at(g, path::Tuple)
    isnothing(g) && return nothing
    k = first(path)

    if k isa Symbol
        g isa NamedTuple || throw(ArgumentError("a gradient for a NamedTuple argument is a $(typeof(g))"))
        haskey(g, k) || return nothing
    end

    return gradient_at(g[k], Base.tail(path))
end

# Throw unless gradient `g` has the shape of `tree` (an argument as `flatten_args` returns it) wherever `tree` holds a
# leaf: a `Tuple` of the same length for a `Tuple`, a `NamedTuple` naming only the argument's fields for a `NamedTuple`.
# A `nothing` anywhere means zeros. A misspelled field would otherwise pass for one left out, and give zeros.
function check_gradient(g, tree, label, path)
    (isnothing(g) || !(tree isa Union{Tuple,NamedTuple}) || !has_leaf(tree)) && return nothing
    
    if tree isa NamedTuple
        g isa NamedTuple || throw(ArgumentError("the backward of $label returned a $(typeof(g)) as the gradient of " *
            "the NamedTuple argument at $path"))
        extra = filter(Base.Fix1(!haskey, tree), keys(g))
        isempty(extra) || throw(ArgumentError("the backward of $label returned a gradient with field(s) " *
            "$(join(extra, ", ")) for the argument at $path, whose fields are $(join(keys(tree), ", "))"
        ))
        foreach(k -> check_gradient(g[k], tree[k], label, (path..., k)), keys(g))
    else
        g isa Tuple && length(g) == length(tree) || throw(ArgumentError("the backward of $label returned " *
            "$(g isa Tuple ? "$(length(g)) gradients" : "a $(typeof(g))") as the gradient of the argument at $path, " *
            "a Tuple of $(length(tree))"
        ))
        foreach(i -> check_gradient(g[i], tree[i], label, (path..., i)), ntuple(identity, length(tree)))
    end

    return nothing
end

has_leaf(::Leaf) = true
has_leaf(t::Union{Tuple,NamedTuple}) = any(has_leaf, values(t))
has_leaf(t) = false

# A layout is `((T, ((leaf, dims, scalar), ...)), ...)`: per element type, which leaves (by index), their sizes, and
# whether the leaf is a scalar (a traced number, rebuilt as one) rather than an array.

# A plain array for `x`: a traced array that is a lazy wrapper (`vec`, `reshape`, a slice) cannot be returned from a traced
# function until it is materialized.
materialize_leaf(x) = x
materialize_leaf(x::AnyTracedRArray) = materialize_array(x)

# A call's floating-point leaves travel as one "pack" per element type (every leaf of type T, flattened and concatenated;
# the outputs likewise). Enzyme trims each derivative to the results used and the operands active at that call, so with
# one pack per element type the only trimming left is of a whole pack. The backward is traced keeping every pack; where
# Enzyme left one out, the first stage traces again with the backward shaped to match (`TwoStageTrace.masks`).
#
# The layout of the leaves `specs` describes: `specs[i]` is `(T, dims, scalar)` for a leaf to pack, `nothing` for one that
# is not packed.
function pack_layout(specs)
    Ts = unique(s[1] for s in specs if !isnothing(s))
    return Tuple(map(Ts) do T
        inds = filter(i -> !isnothing(specs[i]) && specs[i][1] === T, eachindex(specs))
        (T, Tuple((i, specs[i][2], specs[i][3]) for i in inds))
    end)
end

packlen(ents) = sum(e -> prod(e[2]; init=1), ents; init=0)

#     find_slot(layout, i) -> (pack, offset, dims, scalar, whole) or nothing
#
# Where leaf `i` lives in `layout`; `whole` when it is the pack's only entry.
function find_slot(layout, i)
    for (p, (_, ents)) in enumerate(layout)
        off = 0
        for (j, dims, scalar) in ents
            j == i && return (p, off, dims, scalar, length(ents) == 1)
            off += prod(dims; init=1)
        end
    end
    return nothing
end

pack_vec(x::AbstractArray) = materialize_leaf(vec(materialize_leaf(x)))
pack_vec(x::Number) = fill(x, 1)

# One vector per element type of `layout`: its leaves flattened and concatenated, in order.
pack(leaves, layout) = map(layout) do (T, ents)
    length(ents) == 1 && return pack_vec(leaves[ents[1][1]])
    return materialize_leaf(vcat(map(e -> pack_vec(leaves[e[1]]), ents)...))
end

function unpack_slot(packs, (p, off, dims, scalar, whole))
    v = whole ? packs[p] : materialize_leaf(packs[p][off+1:off+prod(dims; init=1)])
    scalar && return unpack_scalar(v)
    return materialize_leaf(reshape(v, dims))
end

# The `n` leaves `layout` describes, cut out of `packs`, as an `n`-tuple (`nothing` for a leaf not in the layout).
unpack(packs, layout, n) = ntuple(n) do i
    slot = find_slot(layout, i)
    isnothing(slot) ? nothing : unpack_slot(packs, slot)
end
