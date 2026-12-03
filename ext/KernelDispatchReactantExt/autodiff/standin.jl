# `KD.traced_vjp_call`: a call differentiated by a given backward, as a call to a stand-in (see src/traced_vjp.jl).
#
# While the first stage traces, every such call becomes ONE call to a stand-in function
#
#     @KDStandIn_<id>_(pack_T1, ..., nonfloat leaves...) -> (outpack_U1, ...)
#
# where `pack_T` is every floating-point leaf of the arguments of element type T, flattened and concatenated (outputs
# likewise). Enzyme trims each derivative it generates to the results that are used and the operands that are active at
# that call; with one pack per element type the only trimming left is of a whole pack:
#
#     @diffeKDStandIn_<id>_(packs..., nonfloats..., outpack cotangents...) -> (pack gradients...)
#
# The backward is traced keeping every pack. Where Enzyme left one out (every argument of an element type constant at that
# call, or every output of one unused), the first stage traces again with that backward shaped to match.
#
# Next to the stand-in, two functions with those two signatures are traced: `@KDForward_<id>_` (unpack, `fwd`, pack) and
# `@KDBackward_<id>_` (unpack, recompute `fwd`, `bwd`, pack). `redirect!` (rewrite.jl) later points the calls at them.
# The three stay public until then, so that Reactant's passes neither drop the two uncalled ones nor change a signature,
# and the stand-in is `no_inline`, so that its body never replaces the call.

# What one call site holds, for the functions traced for it. Everything is a tuple: a `Vector` field of a traced callable
# would be traced as a device array.
struct VJPCall{F,B,T,L,NF,P}
    fwd::F
    bwd::B
    tree::T         # the arguments, each leaf (a traced array or number) replaced by a `KD.Leaf`
    inlayout::L     # the floating-point leaves, packed
    nonfloat::NF    # the other leaves (integers, bools), by index: passed as they are
    paths::P        # where each leaf sits in the arguments (`KD.gradient_at`)
end
nleaves(c::VJPCall) = length(c.paths)
npacks(c::VJPCall) = length(c.inlayout)

# The leaves from a stand-in's operands (`packs..., nonfloats...`), and the arguments built from them.
_leaves(c::VJPCall, xs) = ntuple(nleaves(c)) do i
    slot = KD.find_slot(c.inlayout, i)
    isnothing(slot) ? xs[npacks(c)+findfirst(==(i), c.nonfloat)] : KD.unpack_slot(xs, slot)
end
_args(c::VJPCall, xs) = KD.rebuild(c.tree, _leaves(c, xs))

_tuple(x) = x isa Tuple ? x : (x,)

# The forward's outputs as plain traced arrays, in the forward's own structure (an array or a tuple).
struct ForwardOutputs{C}
    c::C
end

function (f::ForwardOutputs)(xs...)
    out = f.c.fwd(_args(f.c, xs)...)
    return out isa Tuple ? map(KD.materialize, out) : KD.materialize(out)
end

# The placeholder Enzyme differentiates: each out-pack is the sum of every pack, broadcast, so every pack is active.
# The type parameter makes each call site its own function.
struct StandIn{ID,L}
    outlayout::L
    npacks::Int
end

function (s::StandIn)(xs...)
    acc = s.npacks == 0 ? Reactant.Ops.fill(0.0f0, ()) : sum(sum(Float32.(xs[i])) for i in 1:s.npacks)
    return map(((T, ents),) -> T.(acc .* Reactant.Ops.fill(1.0f0, (KD.packlen(ents),))), s.outlayout)
end

struct PackedForward{C,OL}
    c::C
    outlayout::OL
end

(f::PackedForward)(xs...) = KD.pack(_tuple(f.c.fwd(_args(f.c, xs)...)), f.outlayout)

# `inmask` / `outmask`: which gradient packs this returns and which cotangent packs it takes, all of them unless Enzyme's
# derivative at this call site leaves some out (`trimmed_sites`).
struct PackedBackward{C,OL,L,IM,OM}
    c::C
    outlayout::OL
    single::Bool
    nout::Int
    label::L
    inmask::IM
    outmask::OM
end

_keep(::Tuple{}, ::Tuple{}) = ()
_keep(xs::Tuple, mask::Tuple) = first(mask) ? (first(xs), _keep(Base.tail(xs), Base.tail(mask))...) :
    _keep(Base.tail(xs), Base.tail(mask))

# Every cotangent pack from those given, zeros for the others (their outputs are unused).
_cotangents(::Tuple{}, ::Tuple{}, given) = ()
function _cotangents(layout::Tuple, mask::Tuple, given)
    T, ents = first(layout)
    first(mask) && return (first(given), _cotangents(Base.tail(layout), Base.tail(mask), Base.tail(given))...)
    return (Reactant.Ops.fill(zero(T), (KD.packlen(ents),)), _cotangents(Base.tail(layout), Base.tail(mask), given)...)
end

function (b::PackedBackward)(xs...)
    c, nin = b.c, npacks(b.c) + length(b.c.nonfloat)
    args = _args(c, xs[1:nin])
    out = c.fwd(args...)                           # the outputs `bwd` takes; XLA merges this recomputation
    cots = KD.unpack(_cotangents(b.outlayout, b.outmask, xs[nin+1:end]), b.outlayout, b.nout)
    grads = c.bwd(args, out, b.single ? only(cots) : cots)
    grads isa Tuple && length(grads) == length(args) || throw(ArgumentError(
        "the backward of $(b.label) returned $(grads isa Tuple ? "$(length(grads)) gradients" : "a $(typeof(grads))") " *
        "for $(length(args)) arguments; it returns a tuple with one gradient (or `nothing`) per argument"
    ))
    native(_check_gradients, grads, c.tree, b.label)
    full = ntuple(nleaves(c)) do i
        slot = KD.find_slot(c.inlayout, i)
        isnothing(slot) && return nothing
        _leaf_gradient(KD.gradient_at(grads, c.paths[i]), c.inlayout[slot[1]][1], slot[3], b.label, c.paths[i])
    end
    return _keep(KD.pack(full, c.inlayout), b.inmask)
end

_check_gradients(grads, tree, label) = foreach(i -> KD.check_gradient(grads[i], tree[i], label, (i,)), eachindex(tree))

# A float leaf's gradient as a plain array of the leaf's type and size: zeros for none, checked otherwise.
function _leaf_gradient(g, ::Type{T}, dims, label, path) where {T}
    isnothing(g) && return Reactant.Ops.fill(zero(T), dims)
    sz = g isa Number ? () : size(g)
    sz == dims || throw(ArgumentError(
        "the backward of $label returned a gradient of size $sz for the argument at $path, of size $dims"
    ))
    g isa TracedRNumber && return traced_eltype(g) === T ? g : T(g)
    g isa Number && return Reactant.Ops.fill(T(g), dims)        # a constant
    # A host array (`ones`, say): a constant of the program.
    g isa AnyTracedRArray || eltype(g) <: TracedRNumber || return native(Reactant.Ops.constant, Array{T}(g))
    return traced_eltype(g) === T ? KD.materialize(g) : KD.materialize(T.(g))
end

# Whether a traced value is left in the arguments' tree, anywhere Reactant looks.
_hides_traced(x) = !isempty(reactant_paths(x; traced=true))

_template(x::Reactant.TracedRArray) = traced_array(traced_eltype(x), mlir_value(x), size(x))
_template(x::TracedRNumber) = traced_number(traced_eltype(x), mlir_value(x))

KD.materialize(x::AnyTracedRArray) = _mat(x)
KD.unpack_scalar(v::AnyTracedRArray) = unpack_scalar(v)

function KD.traced_vjp_call(fwd, bwd, args::Tuple, label::AbstractString)
    s = KD.TWO_STAGE[]
    isnothing(s) && throw(ArgumentError(
        "$label: `traced_vjp_call` is only valid inside a function traced by `KernelDispatch.@compile`" *
        " or `KernelDispatch.compile_autodiff`"
    ))
    s.mode === :detect && KD.needs_two_stage(s, label)

    return native(_standin_call, s, fwd, bwd, args, label)
end
KD.traced_vjp_call(fwd, bwd, args::Tuple) = KD.traced_vjp_call(fwd, bwd, args, "a traced_vjp_call")

_isfloat(x) = is_traced(x) && traced_eltype(x) <: AbstractFloat

function _standin_call(s, fwd, bwd, args, label)
    leaves, tree, paths = KD.flatten_args(args, is_traced)
    _hides_traced(tree) && throw(ArgumentError(
        "$label takes a traced value inside an argument that is not a Tuple or NamedTuple; " *
        "compile_autodiff finds traced arrays and numbers in positional, Tuple and NamedTuple arguments"
    ))
    any(l -> traced_eltype(l) <: Complex, leaves) && throw(ArgumentError(
        "$label takes a complex array or number, which a call differentiated by its own backward does not support"
    ))
    
    leaves = map(l -> l isa AnyTracedRArray ? _mat(l) : l, leaves)
    specs = map(l -> _isfloat(l) ? (traced_eltype(l), l isa Number ? () : size(l), l isa Number) : nothing, leaves)
    
    c = VJPCall(fwd, bwd, tree, KD.pack_layout(specs), Tuple(i for i in eachindex(leaves) if isnothing(specs[i])), paths)

    shapes = join([l isa Number ? "scalar" : join(size(l), "×") for l in leaves], ", ")
    label = "$label ($shapes)"
    id = string(gensym("kd"))[3:end] * "_"           # the terminator keeps one id from being a prefix of another

    callargs = (KD.pack(leaves, c.inlayout)..., map(Base.Fix1(getindex, leaves), c.nonfloat)...)
    templates() = map(_template, callargs)

    # The forward's output types, from a throwaway function (private: Reactant's passes drop it). Its outputs live in
    # that function: nothing here may emit an op on them.
    _, probe = outside_autodiff(() -> trace_fn(ForwardOutputs(c), templates(), "KDProbe_$id"))
    outs = _tuple(probe)
    all(o -> o isa Reactant.TracedRArray && _isfloat(o), outs) || throw(ArgumentError(
        "the forward of $label returns $(typeof(probe)); a call differentiated by its own backward must return an " *
        "array or a tuple of floating-point arrays"
    ))
    outlayout = KD.pack_layout(map(o -> (traced_eltype(o), size(o), false), outs))
    outpacks = map(((T, ents),) -> Reactant.Ops.fill(zero(T), (KD.packlen(ents),)), outlayout)   # type templates

    fwdfn, _ = outside_autodiff(() -> trace_fn(PackedForward(c, outlayout), templates(), "KDForward_$id"))
    inmask, outmask = get(s.masks, length(s.sites) + 1) do
        (ntuple(Returns(true), length(c.inlayout)), ntuple(Returns(true), length(outlayout)))
    end
    backward = PackedBackward(c, outlayout, !(probe isa Tuple), length(outs), label, inmask, outmask)
    bwdfn, _ = outside_autodiff(() -> trace_fn(backward,
        (templates()..., map(_template, _keep(outpacks, outmask))...), "KDBackward_$id"
    ))
    sfn, _ = trace_fn(StandIn{Symbol(id),typeof(outlayout)}(outlayout, npacks(c)), templates(), "KDStandIn_$id")
    foreach(set_public!, (fwdfn, bwdfn, sfn))
    set_no_inline!(sfn)

    # ONE call, with no pass-through results (unlike `Ops.call`, whose would add operands Enzyme may or may not use).
    res = emit_call(func_name(sfn), map(mlir_value, callargs), map(mlir_type, outpacks))
    push!(s.sites, KD.VJPSite(label, func_name(sfn), func_name(fwdfn), func_name(bwdfn), length(callargs)))
    packs = ntuple(i -> traced_array(traced_eltype(outpacks[i]), res[i], size(outpacks[i])), length(res))
    vals = KD.unpack(packs, outlayout, length(outs))
    
    return probe isa Tuple ? vals : only(vals)
end
