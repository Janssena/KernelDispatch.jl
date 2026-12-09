# The arguments of a launch that are not plain inputs: outputs (`OutArray`) and arrays updated in place (`InOutArray`).

"""
    OutArray(T, dims...; zero=false)

An output argument: a fresh `T` array of size `dims`, allocated eagerly or declared as a result in a
trace, in the argument's place. `zero = true` zero-fills it first, for a kernel that accumulates.
"""
struct OutArray{T,N}
    dims::NTuple{N,Int}
    zero::Bool
end

OutArray(::Type{T}, dims::Integer...; zero::Bool=false) where {T} =
    OutArray{realtype(T),length(dims)}(Int.(dims), zero)

OutArray(::Type{T}, dims::Tuple; zero::Bool=false) where {T} = OutArray(T, dims...; zero)

Base.eltype(::OutArray{T}) where {T} = T

"""
    InOutArray(x::AbstractArray)

An argument the kernel both reads and updates in place (`y += a * x`, a read-modify-write output), bound where the
array would be. It is returned among the outputs, in [`OutArray`](@ref) order, as the UPDATED array:

- **eagerly** it is `x` itself, written by the kernel (so `x` must be a dense device array, not a view or wrapper that
  would have to be copied: that is refused);
- **in a trace** the array is the call's operand and its result is aliased to it (`output_operand_aliases`), so the kernel
  sees `x`'s values, and the returned array is the updated one. XLA copies `x` first if it is still used afterwards, so
  the program stays functional: `x` itself is not changed.

An [`OutArray`](@ref) starts as a fresh (zero) buffer, an `InOutArray` starts as `x`. Not supported on Metal under a trace
(jax-mps cannot alias a result to an operand).
"""
struct InOutArray{A<:AbstractArray}
    array::A
end

# The first argument that is an array (an `InOutArray` counts as its array): it decides the backend. Recursive over the
# argument tuple, so the result type infers (a loop over a heterogeneous tuple would not).
_first_array(xs::Tuple) = _first_array_(xs...)
_first_array_() = nothing
_first_array_(x::AbstractArray, rest...) = x
_first_array_(x::InOutArray, rest...) = x.array
_first_array_(x, rest...) = _first_array_(rest...)
