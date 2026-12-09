# Traced CUDA launches: a `call_binary` under Reactant becomes a `stablehlo.custom_call` to XLA's kernel-call handler,
# which launches any kernel image. This file encodes the handler's protobuf message and builds the call; what the
# handler can and cannot carry is in docs/src/backends.md ("Traced launches").

function _pb_varint(io::IO, x::Integer)
    u = x % UInt64
    while u >= 0x80
        write(io, UInt8((u & 0x7f) | 0x80))
        u >>= 7
    end
    write(io, UInt8(u))
    return nothing
end

_pb_tag(io::IO, field::Integer, wire::Integer) = _pb_varint(io, (field << 3) | wire)

# Proto3 omits fields at their default; so do we.
function _pb_uint(io::IO, field::Integer, x::Integer)
    iszero(x) || (_pb_tag(io, field, 0); _pb_varint(io, x))
    return nothing
end

function _pb_bytes(io::IO, field::Integer, data::AbstractVector{UInt8}; always::Bool=false)
    (isempty(data) && !always) && return nothing
    _pb_tag(io, field, 2)
    _pb_varint(io, length(data))
    write(io, data)
    return nothing
end

_pb_message(f, io::IO, field::Integer) = (b = IOBuffer(); f(b); _pb_bytes(io, field, take!(b); always=true))

# A zlib stream (RFC 1950) of "stored" deflate blocks: valid input for any inflater, with no compression
# and no dependency on a zlib binding.
function _zlib_stored(data::AbstractVector{UInt8})
    out = IOBuffer()
    write(out, 0x78, 0x01)
    n = length(data)
    pos = 1
    while true
        len = min(n - pos + 1, 0xffff)
        final = pos + len > n
        write(out, UInt8(final))
        write(out, htol(UInt16(len)))              # little-endian LEN, then NLEN
        write(out, htol(~UInt16(len)))
        write(out, view(data, pos:(pos+len-1)))
        pos += len
        final && break
    end
    a, b = UInt32(1), UInt32(0)
    for x in data
        a = (a + x) % UInt32(65521)
        b = (b + a) % UInt32(65521)
    end
    write(out, hton((b << 16) | a))               # Adler-32, big-endian
    return take!(out)
end

# XLA's kernel-call handler keeps ONE loaded module per (kernel name, dynamic shared memory) for the life of the process,
# whatever image the next call sends: a second, different image launched under the same name and the same shared memory
# runs the FIRST one's code. Seen with Triton kernels compiled for Float32, Float16 and BFloat16, which are all called
# `scale_kernel` with `shared = 0` (wrong values, no error), while the same kernels in separate processes were right.
# The name is the image's own symbol and cannot change, so the later image asks for a few more bytes of dynamic shared memory
# (4 per image already using the name): a distinct key, a kernel that never touches the extra bytes, and the first image
# unchanged. Keyed by the image's contents, so a binary always gets the same size and a re-registered one reuses it.
const _MODULE_KEYS = Dict{Tuple{String,Int},UInt64}()      # (name, shared memory asked for) -> the image's hash
const _MODULE_KEYS_LOCK = ReentrantLock()

function _distinct_shared_mem(entry::AbstractString, shared_mem::Integer, image)
    h = hash(image)
    lock(_MODULE_KEYS_LOCK) do
        s = Int(shared_mem)
        while true
            claimed = get!(_MODULE_KEYS, (String(entry), s), h)
            claimed == h && return s
            s += 4
        end
    end
end

"""
    _kernel_call_proto(; entry, image, is_ptx, num_warps, shared_mem, grid, params, name) -> Vector{UInt8}

jaxlib's `TritonAnyKernelCall` for one kernel launch. `params` is a vector of `(:array, bytes_to_zero)` and
`(:scalar, bytes)` in the kernel's parameter order; a scalar's `bytes` are its little-endian bytes, passed
to the kernel by address, so only their size (1, 4 or 8) matters, not their type.
"""
function _kernel_call_proto(; entry, image, is_ptx, num_warps, shared_mem, grid, params, name)
    kernel = IOBuffer()
    _pb_bytes(kernel, 1, codeunits(String(entry)))                       # kernel_name
    _pb_uint(kernel, 2, num_warps)
    _pb_uint(kernel, 3, shared_mem)
    if is_ptx
        _pb_bytes(kernel, 4, image)                                      # ptx
    else
        _pb_message(kernel, 11) do mi                                    # module_image
            _pb_bytes(mi, 1, image)                                      # object_file
            _pb_bytes(mi, 2, codeunits(String(entry)))
            _pb_uint(mi, 3, shared_mem)
        end
    end

    call = IOBuffer()
    _pb_message(io -> write(io, take!(kernel)), call, 1)                 # kernel
    for (i, g) in enumerate(grid)
        _pb_uint(call, 1 + i, g)                                         # grid_0..2
    end
    for (kind, v) in params
        _pb_message(call, 5) do p                                        # parameters
            if kind === :array
                _pb_message(p, 1) do a
                    _pb_uint(a, 1, v)                                    # bytes_to_zero
                    _pb_uint(a, 2, 1)                                    # ptr_divisibility: no constraint
                end
            elseif length(v) == 1
                _pb_tag(p, 2, 0); _pb_varint(p, v[1])                    # bool_
            elseif length(v) == 4
                _pb_tag(p, 4, 0); _pb_varint(p, reinterpret(UInt32, v)[1])   # u32: same bits as an i32/f32
            elseif length(v) == 8
                _pb_tag(p, 6, 0); _pb_varint(p, reinterpret(UInt64, v)[1])   # u64
            else
                throw(ArgumentError(
                    "a $(length(v))-byte scalar argument cannot be passed to XLA's kernel-call handler " *
                    "(it takes 1-, 4- and 8-byte scalars); widen it in `forward`"))
            end
        end
    end

    any_call = IOBuffer()
    _pb_message(io -> write(io, take!(call)), any_call, 1)               # kernel_call
    _pb_bytes(any_call, 4, codeunits(String(name)))                      # name
    return take!(any_call)
end

# --- the custom call ------------------------------------------------------------------------------------

# "triton_kernel_call_ffi@4" -> ("triton_kernel_call_ffi", 4). Reactant's `raise_triton_custom_call` pass rewrites a call
# named exactly `triton_kernel_call` into a Triton-dialect op (and fails for a payload without Triton IR); the `_ffi` name
# is not matched, which is why it is the default. For the legacy name, compile with `raise_triton_custom_call=false`.
function _cuda_call_convention()
    spec = get(ENV, "KERNELDISPATCH_CUDA_CUSTOM_CALL", "triton_kernel_call_ffi@4")
    i = findfirst('@', spec)
    isnothing(i) && return (String(spec), 4)
    return (String(spec[1:i-1]), parse(Int, spec[i+1:end]))
end

# The bytes of a `(:bytes, payload)` layout entry: `payload` is the "[1,2,3]" string `_le_bytes` made.
_payload_bytes(payload::AbstractString) =
    UInt8[parse(UInt8, strip(x)) for x in split(strip(payload, ['[', ']']), ',') if !isempty(strip(x))]

# The kernel's parameters in order, the operands the handler is given (inputs as they are, each output as a
# zero-filled array in its own position) and which result aliases which operand (0-based, as `_embed_custom_call`
# takes them). The handler binds buffers operands first, then results, so passing every output as an aliased operand
# is what makes them arrive in the kernel's own order; without it an output-first kernel is bound wrongly and silently
# (confirmed in every order on an A40: test/gpu/traced.test.jl, test/ext/cuda/triton.test.jl). An output (`OutArray`) is always a fresh buffer of zeros before the kernel runs, `zero=true` or not; an
# `InOutArray` is its operand itself, with the result aliased to it, so the kernel starts from the array's values.
function _cuda_launch_operands(layout, operands, result_shapes, result_eltypes)
    params = Tuple{Symbol,Any}[]
    buffers = Any[]
    aliases = Tuple{Int,Int}[]
    for (kind, val) in layout
        if kind === :bytes
            push!(params, (:scalar, _payload_bytes(val)))
        elseif kind === :in
            push!(params, (:array, 0))
            push!(buffers, operands[val+1])
        elseif kind === :inout                     # val = (operand index, result index): the operand itself, updated
            op, res = val
            push!(params, (:array, 0))
            push!(aliases, (res, length(buffers)))
            push!(buffers, operands[op+1])
        else                                       # :out or :out_zero
            push!(params, (:array, 0))
            push!(aliases, (val, length(buffers)))
            push!(buffers, Reactant.Ops.fill(zero(result_eltypes[val+1]), Tuple(result_shapes[val+1])))
        end
    end
    return params, Tuple(buffers), aliases
end

"""
    KernelDispatch.custom_call(::CUDABackendTag, entry, path, operands, result_shapes, layout; grid,
        threadgroup, result_eltypes, shared_mem=0)

The CUDA embedding: a `stablehlo.custom_call` to a `triton_kernel_call` handler launching the cubin (or
`.ptx`) at `path`; see this file's header for what it can and cannot launch. Each output is an aliased, zero-filled
operand in the kernel's own parameter position, so the kernel's buffer order is unrestricted.
"""
function KD.custom_call(::KD.CUDABackendTag, entry, path, operands, result_shapes, layout;
        grid, threadgroup, result_eltypes, shared_mem::Integer=0
)
    (threadgroup % 32 == 0 && 0 < threadgroup <= 1024) || throw(ArgumentError(
        "threadgroup $threadgroup: XLA's kernel-call handler launches `num_warps * 32` threads per block, " *
        "so it must be a multiple of 32 and at most 1024"))
        
    isfile(path) || throw(ArgumentError("kernel image `$path` not found"))

    params, buffers, aliases = _cuda_launch_operands(layout, operands, result_shapes, result_eltypes)

    image = read(path)
    proto = _kernel_call_proto(; 
        entry, image, is_ptx=lowercase(splitext(path)[2]) == ".ptx",
        num_warps=threadgroup ÷ 32, shared_mem=_distinct_shared_mem(entry, shared_mem, image), grid, params, name=entry
    )

    opaque = String(_zlib_stored(proto))
    target, api = _cuda_call_convention()
    config = api >= 4 ? Dict("opaque" => opaque) : opaque
    
    return _embed_custom_call(target, buffers, result_shapes; 
        backend_config=config, api_version=api,
        result_eltypes, output_operand_aliases=aliases
    )
end
