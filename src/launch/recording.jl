# Inspecting what a launch would bind, without running it (`record_bindings`).

const _RECORD = Ref{Union{Nothing,Vector{Any}}}(nothing)

"""
    record_bindings(f) -> Vector{(; label, slots, groups, launch)}

Run `f()` with every eager launch replaced by a record of what it would bind: the launch's `label`
(the name `call_binary` was given), its `slots` in order, each `kind => value` with `kind` one of
`:bytes` (the KA prelude), `:out` (an allocated output), `:inout` (an array updated in place), `:in` (an array), `:scalar`, and the
threadgroups it would launch, `groups` (`cld.(extent, tile)`, before any flattening by
[`ka_grid`](@ref)), and the [`Launch`](@ref) itself, which can be run or timed later
([`execute`](@ref), [`time_binary`](@ref)) to replay what `f` launches. Nothing is dispatched. A record
destructures as `label, slots, groups = rec`.
"""
function record_bindings(f)
    prev = _RECORD[]
    rec = Any[]
    _RECORD[] = rec
    try
        f()
        return rec
    finally
        _RECORD[] = prev
    end
end

# Called by an eager executor in place of launching while recording.
recording() = _RECORD[] !== nothing
record!(l::Launch, slots) = 
    push!(_RECORD[], (; label=l.label, slots=Tuple(slots), groups=l.groups, launch=l))

# The allocated outputs (and updated `InOutArray`s), picked out of the bound arguments in argument order. Recursive over the
# tuple, so the result type is inferred.
_pick_outs(::Tuple{}, ::Tuple{}) = ()
_pick_outs(a::Tuple, b::Tuple) = first(a) isa Union{OutArray,InOutArray} ?
    (first(b), _pick_outs(Base.tail(a), Base.tail(b))...) : _pick_outs(Base.tail(a), Base.tail(b))
