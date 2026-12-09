# The Reactant extension's custom-call seam, backend-agnostic, on the GPU backend's own Reactant client
# (`traced_client()`: jax-mps on Metal, XLA's CUDA client on CUDA). Embedding a binary in a trace is a GPU operation, so
# these run in the GPU suite; the adapter (test/gpu_backend.jl) says which client, which element types and which
# binary the loaded backend has.
#
# Nothing here runs a kernel: the tests trace and assert on the emitted MLIR. That is deliberate, the part that can go
# silently wrong is the SHAPE of what is emitted, and it is checkable without launching anything. Real traced launches, and
# their numbers, are in gpu/traced.test.jl and gpu/conformance.test.jl.
#
# The tests use `_embed_custom_call` with a made-up target, the seam every backend's `custom_call` builds on, so no vendor
# convention is assumed. What a vendor's own embedding looks like is in test/ext/metal and test/ext/cuda.

using Test, KernelDispatch, Reactant, BFloat16s

const RX = Base.get_extension(KernelDispatch, :KernelDispatchReactantExt)

isdefined(@__MODULE__, :ALL_ELTYPES) || include(joinpath(@__DIR__, "..", "..", "precision.jl"))

emit(f, args...) = repr(Reactant.@code_hlo optimize = false donated_args = :none f(args...))

const SEAM_TARGET = "kd.test_target"
embed(operands, shapes; kw...) = RX._embed_custom_call(SEAM_TARGET, operands, shapes; backend_config="{}", kw...)

seam_client = traced_client()
if seam_client === nothing
    @info "no traced client for $GPU: skipping the Reactant custom-call seam tests"
else
    seam_prev = Reactant.XLA.default_backend()
    Reactant.set_default_backend(seam_client)
    try
        @testset "the custom-call seam on $GPU's client" begin
            @testset "a multi-result call is one call" begin
                B, H, Nj, Nq, hd = 1, 1, 2, 2, 2
                S4, S3 = (B, H, Nj, Nq, hd), (B, H, Nj, Nq)
                function fwd(q, k, v, b)
                    mask = Reactant.Ops.fill(false, S3)
                    o, lse = embed((q, k, v, b, mask), [S4, S3]; result_eltypes=(Float32, Float32))
                    return o
                end
                ir = emit(fwd, (Reactant.to_rarray(rand(Float32, s...)) for s in (S4, S4, S4, S3))...)
                # Both results really are results of one call, not two separate calls, and the mask crosses as an `i1` tensor.
                @test occursin(Regex("custom_call @" * replace(SEAM_TARGET, "." => "\\.") * "\\([^)]*\\).*-> \\(tensor"), ir)
                @test occursin("tensor<1x1x2x2xi1>", ir)
            end

            @testset "operand and result layouts are declared, and no reverse rule is attached" begin
                ir = emit(x -> only(embed((x,), [(4, 3)]; result_eltypes=(Float32,))), Reactant.to_rarray(rand(Float32, 4, 3)))
                @test occursin("operand_layouts = [dense<[1, 0]> : tensor<2xindex>]", ir)
                @test occursin("result_layouts = [dense<[1, 0]> : tensor<2xindex>]", ir)
                @test !occursin("enzyme.reverse", ir)
            end

            @testset "the pieces of the module text" begin
                # Bytes outside printable ASCII, `"` and `\` are hex-escaped.
                @test RX._mlir_string("a\" b") == "\"a\\22 b\""
                @test RX._mlir_string("{\"a\":1}") == "\"{\\22a\\22:1}\""
                @test RX._config_text(Dict("opaque" => "ab\x01\xff\"\\")) == "{opaque = \"ab\\01\\FF\\22\\5C\"}"
                @test_throws ArgumentError RX._config_text(Dict("n" => 1))
                @test RX._layout_text(0) == "dense<> : tensor<0xindex>"
                @test RX._layout_text(3) == "dense<[2, 1, 0]> : tensor<3xindex>"
                @test RX._aliases_text([(0, 1)], 1) ==
                    "output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]"
                @test occursin("output_tuple_indices = [1]", RX._aliases_text([(1, 0)], 2))
                @test RX._aliases_text([], 1) == ""
            end

            @testset "the emitted call: target, config, convention" begin
                x = Reactant.to_rarray(rand(Float32, 4))
                ir(; kw...) = emit(x -> only(RX._embed_custom_call("a\" b", (x,), [(4,)]; result_eltypes=(Float32,), kw...)), x)
                @test occursin("custom_call @\"a\\22 b\"(", ir(; backend_config="{\"a\":1}"))
                @test occursin("backend_config = \"{\\22a\\22:1}\"", ir(; backend_config="{\"a\":1}"))
                typed = ir(; backend_config=Dict("opaque" => "ab\x01\xff"), api_version=4)
                @test occursin("api_version = 4", typed) && occursin("backend_config = {opaque = ", typed)
                # A rank-0 result would come back from `hlo_call` as a number.
                @test_throws ArgumentError embed((x,), [()]; result_eltypes=(Float32,))
            end

            @testset "output_operand_aliases" begin
                f(x) = begin
                    y0 = Reactant.Ops.fill(0.0f0, Int64[4])
                    only(embed((y0, x), [(4,)]; result_eltypes=(Float32,), output_operand_aliases=[(0, 0)]))
                end
                x = Reactant.to_rarray(rand(Float32, 4))
                ir = emit(f, x)
                @test occursin("output_operand_alias", ir) && occursin("operand_index = 0", ir)
                g(x) = only(embed((x,), [(4,)]; result_eltypes=(Float32,)))
                @test !occursin("output_operand_alias", emit(g, x))
            end

            @testset "result_eltypes has no default" begin
                # Omitting it used to declare Float32 results silently: a Float16 kernel's output was read back as garbage.
                @test_throws UndefKeywordError embed((Reactant.to_rarray(rand(Float32, 4)),), [(4,)])
                @test_throws ArgumentError embed((Reactant.to_rarray(rand(Float32, 4)),), [(4,)]; result_eltypes=(Float32, Float32))
            end

            @testset "a result is declared in its own type: $T" for T in ALL_ELTYPES
                mlir = T === Float32 ? "f32" : T === Float16 ? "f16" : "bf16"
                x = Reactant.to_rarray(rand(Float32, 4))                       # the operand is f32, so a `T` tensor is the result
                ir = emit(x -> only(embed((x,), [(4,)]; result_eltypes=(T,))), x)
                @test occursin("-> tensor<4x$mlir>", ir)
            end

            @testset "any dtype Reactant can print is accepted" begin
                x = Reactant.to_rarray(rand(Float32, 4))
                @test occursin("-> tensor<4xcomplex<f32>>", emit(x -> only(embed((x,), [(4,)]; result_eltypes=(ComplexF32,))), x))
                @test occursin("-> tensor<4xui8>", emit(x -> only(embed((x,), [(4,)]; result_eltypes=(UInt8,))), x))
            end

            @testset "scalars cross as little-endian bytes" begin
                @test RX._le_bytes(2 * 64) == "[128,0,0,0,0,0,0,0]"
                @test RX._le_bytes(2.0f0) == "[0,0,0,64]"
                @test RX._le_bytes(Int32(7)) == "[7,0,0,0]"
            end

            @testset "KernelDispatch.custom_call dispatches on the backend" begin
                # A backend without a method says so (ROCm has no extension).
                @test_throws ArgumentError KD.custom_call(KD.ROCmBackendTag(), "_fwd", "/none", (), [(4,)], Any[]; grid=(1, 1, 1))

                # The loaded one embeds a real binary of its own as ITS custom call (its adapter names it).
                b = last(first(explicit_binaries(mktempdir())))
                file, entry, tg = b.file, b.entry, b.threadgroup           # a captured `KernelBinary` is not traceable
                layout = Any[(:in, 0), (:out, 0)]
                call(x; kw...) = KD.custom_call(GPU_TAG, entry, file, (x,), [(4,)], layout;
                    grid=(1, 1, 1), threadgroup=tg, kw...)[1]
                x = Reactant.to_rarray(rand(Float32, 4))
                @test occursin(TRACED_CALL_TARGET, emit(x -> call(x; result_eltypes=(Float32,)), x))
                @test_throws UndefKeywordError call(x)                         # no result type, no call
                for T in (Float16, BFloat16)
                    mlir = T === Float16 ? "f16" : "bf16"
                    @test occursin("tensor<4x$mlir>", emit(x -> call(x; result_eltypes=(T,)), x))
                end
            end
        end
    finally
        Reactant.set_default_backend(seam_prev)
    end
end
