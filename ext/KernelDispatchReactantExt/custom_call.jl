# A custom call is emitted as MLIR text handed to the documented `Reactant.Ops.hlo_call`, which type-checks the operands
# against the function signature, so a wrong shape or element type is an error at trace time. The op is written in
# MLIR's generic form, `"stablehlo.custom_call"(%a) {attrs} : (types) -> types`, so the text depends on the StableHLO
# attribute names and on `#stablehlo.output_operand_alias`, not on the dialect's pretty-printing format.

# `tensor<4x3xf32>`; `dims` as Julia reports them for a traced array. Reactant prints the element type, so there is no
# dtype table to keep. Needs the MLIR context that is active during a trace.
_tensor_type(T::Type, dims) = string("tensor<", join(dims, "x"), isempty(dims) ? "" : "x", string(Reactant.MLIR.IR.Type(T)), ">")

# An MLIR string literal. Anything outside printable ASCII, and `"` and `\`, becomes a `\HH` hex escape, so the bytes of
# a zlib-compressed protobuf (the CUDA `opaque` config) survive.
function _mlir_string(bytes)
    io = IOBuffer()
    for b in bytes
        if 0x20 <= b <= 0x7e && b != UInt8('"') && b != UInt8('\\')
            write(io, b)
        else
            write(io, '\\', uppercase(string(b; base=16, pad=2)))
        end
    end
    return string('"', String(take!(io)), '"')
end
_mlir_string(s::AbstractString) = _mlir_string(codeunits(s))

# A string is a StringAttr (the legacy calling conventions); a dictionary of strings is the DictionaryAttr that the
# typed-FFI convention (`api_version = 4`) takes.
_config_text(s::AbstractString) = _mlir_string(s)
function _config_text(d::AbstractDict)
    entries = map(collect(d)) do (k, v)
        v isa AbstractString || throw(ArgumentError(
            "backend_config dictionary values must be strings, got $(typeof(v)) for key `$k`"))
        string(k, " = ", _mlir_string(v))
    end
    return string("{", join(entries, ", "), "}")
end

# `(result, operand)` pairs, 0-based: the result shares the operand's buffer. Empty when there are none.
function _aliases_text(aliases, nresults::Integer)
    isempty(aliases) && return ""
    entries = map(aliases) do (result, operand)
        tuple_index = nresults == 1 ? "[]" : "[$result]"
        "#stablehlo.output_operand_alias<output_tuple_indices = $tuple_index, operand_index = $operand, operand_tuple_indices = []>"
    end
    return string("output_operand_aliases = [", join(entries, ", "), "]")
end

# Every operand and result is declared column-major (Reactant reverses a Julia array's dimensions, so that is the
# reversed order here), the layout a kernel is written against. Without it XLA may pick another for an operand it computes.
_layout_text(rank::Integer) = rank == 0 ? "dense<> : tensor<0xindex>" :
    string("dense<[", join((rank-1):-1:0, ", "), "]> : tensor<", rank, "xindex>")

# The module handed to `hlo_call`: one function, `main`, whose body is the custom call. `operand_types` holds
# `(eltype, size)` pairs. Runs inside a trace (see `_tensor_type`).
function _custom_call_text(call_target_name::AbstractString, operand_types, result_shapes;
        backend_config, result_eltypes, api_version::Integer=1, output_operand_aliases=Tuple{Int,Int}[])
    optypes = [_tensor_type(T, dims) for (T, dims) in operand_types]
    restypes = [_tensor_type(T, dims) for (T, dims) in zip(result_eltypes, result_shapes)]
    nresults = length(restypes)

    attrs = filter(!isempty, [
        "call_target_name = $(_mlir_string(call_target_name))",
        "api_version = $api_version : i32",
        "backend_config = $(_config_text(backend_config))",
        _aliases_text(output_operand_aliases, nresults),
        "operand_layouts = [$(join((_layout_text(length(dims)) for (_, dims) in operand_types), ", "))]",
        "result_layouts = [$(join((_layout_text(length(dims)) for dims in result_shapes), ", "))]",
    ])

    params = join(("%arg$(i - 1): $t" for (i, t) in enumerate(optypes)), ", ")
    args = join(("%arg$(i - 1)" for i in 1:length(optypes)), ", ")
    result_type = nresults == 1 ? only(restypes) : "($(join(restypes, ", ")))"
    defined = nresults == 1 ? "%0" : "%0:$nresults"
    returned = nresults == 1 ? "%0" : join(("%0#$(i - 1)" for i in 1:nresults), ", ")
    return """
        module {
          func.func @main($params) -> $result_type {
            $defined = "stablehlo.custom_call"($args) {$(join(attrs, ", "))} : ($(join(optypes, ", "))) -> $result_type
            return $returned : $(join(restypes, ", "))
          }
        }
        """
end

"""
    _embed_custom_call(call_target_name, operands, result_shapes; backend_config, result_eltypes,
        api_version=1, output_operand_aliases=[]) -> results

Emit a `stablehlo.custom_call` to `call_target_name`. The seam every backend's `custom_call` builds on: the op carries
no backend convention of its own (`"mps.metal_kernel_lib"` is Metal's, a CUDA or user target passes its own name).

  - `backend_config`: a string (jax-mps' JSON, say, which the target defines) or, for the typed-FFI convention
    (`api_version = 4`), a dictionary of string values.
  - `result_eltypes`: one element type per result, with no default. The declared type is the buffer the runtime
    allocates, so a `Float16` kernel output declared `Float32` would be read back as garbage, silently.
  - `output_operand_aliases`: `(result, operand)` pairs, 0-based, whose buffers are shared.

Results must have at least one dimension: `hlo_call` hands a rank-0 result back as a number.
"""
function _embed_custom_call(call_target_name::AbstractString, operands, result_shapes;
        backend_config, api_version::Integer=1, result_eltypes, output_operand_aliases=Tuple{Int,Int}[])
    length(result_eltypes) == length(result_shapes) || throw(ArgumentError(
        "$(length(result_eltypes)) result eltypes for $(length(result_shapes)) result shapes"))
    any(isempty, result_shapes) && throw(ArgumentError(
        "a custom call result must have at least one dimension, got shapes $(collect(result_shapes))"))

    # `native`: rewritten by Reactant, building the text fails to compile with GPUCompiler 2 ("conflicting values").
    text = native(_describe_call, call_target_name, operands, result_shapes, backend_config, result_eltypes,
        api_version, output_operand_aliases)
    return Reactant.Ops.hlo_call(text, operands...)   # a tuple, one traced array per result
end

function _describe_call(target, operands, result_shapes, backend_config, result_eltypes, api_version, aliases)
    operand_types = [(KD.realtype(eltype(x)), size(x)) for x in operands]
    return _custom_call_text(target, operand_types, result_shapes;
        backend_config, result_eltypes, api_version, output_operand_aliases=aliases)
end
