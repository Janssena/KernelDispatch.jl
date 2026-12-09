# `KernelDispatch.Experimental.compile_autodiff`: Enzyme gradients through kernel ops in a Reactant-compiled program, on the backend's
# own Reactant client (`traced_client()`: jax-mps on Metal, Reactant's CUDA client on CUDA). The reference is the same
# program on Reactant's CPU client, where every op call takes its `host` path (plain XLA, differentiated by Enzyme).
#
# The program chains different ops, so one compile holds several call sites of different shapes: `Residual` (a forward
# AND a backward binary) feeds SDPAOps' `SDPA` (a binary forward, a plain-Julia backward that is ordinary traced code), whose
# output feeds `Residual` again with another scalar. A constant argument (`Const(k)`) trims Enzyme's derivative at that
# call site, which the stand-ins' packed signature must absorb.
#
# A NamedTuple op argument (`ResidualP`) and kernels inside a `@trace` loop are covered too, as is `KernelDispatch.Experimental.@compile`.


using Test, Random, KernelDispatch, SDPAOps, Enzyme, Reactant
isdefined(@__MODULE__, :Residual) || include(joinpath(@__DIR__, "..", "fixtures.jl"))
isdefined(@__MODULE__, :sdpa_reference) || include(joinpath(@__DIR__, "..", "sdpa_helpers.jl"))

const AD_CLIENT = traced_client()

# q: d×n (from the first Residual), k: d×m, v: dv×m, y: dv·n.
const AD_D, AD_N, AD_M, AD_DV = 16, 64, 48, 8

function ad_prog(x, w, k, v, y)
    q = reshape(Residual()(x, w, 3.0f0), AD_D, AD_N)
    o = SDPA()(q, k, v)
    r = Residual()(vec(o), y, 0.25f0)
    return sum(abs2, r)
end
ad_grad_all(x, w, k, v, y) = Enzyme.gradient(Reverse, ad_prog, x, w, k, v, y)
ad_grad_constk(x, w, k, v, y) = Enzyme.gradient(Reverse, ad_prog, x, w, Const(k), v, y)
# The same program with its arguments in a NamedTuple, as Lux parameters arrive.
ad_grad_nt(p, k) = Enzyme.gradient(Reverse, (p, k) -> ad_prog(p.x, p.w, k, p.v, p.y), p, k)

# Residual through a NamedTuple argument, as Lux-style ops take parameters: z = a·x + p.y, on Residual's own binaries.
struct ResidualP <: AbstractKernelOp end
KernelDispatch.opname(::ResidualP) = :residual_p
KernelDispatch.host(::ResidualP, x, p, a) = a .* x .+ p.y
KernelDispatch.@default_kernel ResidualP ResidualKA()
KernelDispatch.forward(::ResidualP, k::ResidualKA, x, p, a) = KernelDispatch.forward(Residual(), k, x, p.y, a)
function KernelDispatch.backward(::ResidualP, k::ResidualKA, (x, p, a), z, dz)
    dx, dy, _ = KernelDispatch.backward(Residual(), k, (x, p.y, a), z, dz)
    return (dx, (; y=dy), nothing)
end

# A NamedTuple op argument, and kernels inside a `@trace` loop.
function ad_prog_more(x, w, k, v, y)
    q = reshape(ResidualP()(x, (; y=w), 3.0f0), AD_D, AD_N)
    o = Residual()(vec(SDPA()(q, k, v)), y, 1.0f0)     # a plain array: a `@trace` loop cannot carry `vec`'s wrapper
    @trace for i in 1:2
        o = Residual()(o, y, 0.5f0)
    end
    return sum(abs2, o)
end
ad_grad_more(x, w, k, v, y) = Enzyme.gradient(Reverse, ad_prog_more, x, w, k, v, y)

# A `ReactantRNG` in the arguments, drawn from inside the differentiated code: its seed is written back.
ad_draw(rng) = rand(rng, Float32, AD_D * AD_N)
ad_grad_rng(x, w, k, v, y, st) =
    Enzyme.gradient(Reverse, (x, st) -> ad_prog(x .* ad_draw(st.rng), w, k, v, y), x, Const(st))[1]

ad_relerr(a, b) = maximum(abs, vec(Array(a)) .- vec(Array(b))) / maximum(abs, vec(Array(b)))

if AD_CLIENT === nothing
    @info "no traced client for $GPU (Metal needs the jax-mps plugin: JAX_MPS_PLUGIN): skipping compile_autodiff tests"
else
    prev = Reactant.XLA.default_backend()
    rng = Xoshiro(11)
    x, w = randn(rng, Float32, AD_D * AD_N), randn(rng, Float32, AD_D * AD_N) .* 0.1f0
    k, v = randn(rng, Float32, AD_D, AD_M) .* 0.5f0, randn(rng, Float32, AD_DV, AD_M)
    y = randn(rng, Float32, AD_DV * AD_N)
    ad_host = (x, w, k, v, y)

    # The reference: plain XLA on the CPU client (`backend_of` says CPU there, so every op runs its `host`).
    function ad_reference(g, args...)
        Reactant.set_default_backend(Reactant.XLA.client("cpu"))
        try
            return map(a -> a === nothing ? nothing : Array(a), @jit g(map(Reactant.to_rarray, args)...))
        finally
            Reactant.set_default_backend(AD_CLIENT)
        end
    end

    isempty(KernelDispatch.variants(Residual(), ResidualKA())) && register_residual!()
    @assert current_kernel(:residual) === :ka

    Reactant.set_default_backend(AD_CLIENT)
    try
        @testset "compile_autodiff, SDPA kernel $kern" for kern in (prebuilt_sdpa_kernels()..., SDPAKA())
            # Build the variant eagerly: a kernel build must not run inside a trace.
            KernelDispatch.forward(SDPA(), kern, DeviceArray(randn(Float32, AD_D, AD_N)), DeviceArray(k), DeviceArray(v))
            use_kernel!(SDPA(), kern)
            try
                args = map(Reactant.to_rarray, ad_host)

                @testset "every argument active" begin
                    c = KernelDispatch.Experimental.compile_autodiff(ad_grad_all, args...)
                    ref = ad_reference(ad_grad_all, ad_host...)
                    for run in 1:2                                   # the compiled program, called again
                        g = c(args...)
                        @test length(g) == 5
                        @testset "gradient $i" for i in 1:5
                            @test size(g[i]) == size(ad_host[i])
                            @test ad_relerr(g[i], ref[i]) < 1.0f-4
                        end
                    end
                end

                @testset "a constant argument (Const(k))" begin
                    c = KernelDispatch.Experimental.compile_autodiff(ad_grad_constk, args...)
                    ref = ad_reference(ad_grad_constk, ad_host...)
                    g = c(args...)
                    @test g[3] === nothing && ref[3] === nothing
                    @test all(i -> ad_relerr(g[i], ref[i]) < 1.0f-4, (1, 2, 4, 5))
                end

                @testset "arguments in a NamedTuple" begin
                    p = (; x=args[1], w=args[2], v=args[4], y=args[5])
                    c = KernelDispatch.Experimental.compile_autodiff(ad_grad_nt, p, args[3])
                    gp, gk = c(p, args[3])
                    ref = ad_reference(ad_grad_all, ad_host...)
                    @test keys(gp) == (:x, :w, :v, :y)
                    @test ad_relerr(gp.x, ref[1]) < 1.0f-4 && ad_relerr(gp.w, ref[2]) < 1.0f-4
                    @test ad_relerr(gk, ref[3]) < 1.0f-4 && ad_relerr(gp.v, ref[4]) < 1.0f-4
                    @test ad_relerr(gp.y, ref[5]) < 1.0f-4
                end

                @testset "KernelDispatch.Experimental.@compile" begin
                    c = KernelDispatch.Experimental.@compile ad_grad_all(args...)
                    ref = ad_reference(ad_grad_all, ad_host...)
                    g = c(args...)
                    @test all(i -> ad_relerr(g[i], ref[i]) < 1.0f-4, 1:5)
                end

                @testset "the rewritten program" begin
                    text = KernelDispatch.Experimental.code_autodiff(ad_grad_all, args...)
                    @test !occursin("KDStandIn_", text)              # every stand-in call was replaced
                    @test occursin(TRACED_CALL_TARGET, text)         # by the kernels
                    @test occursin("KDBackward_", text)              # and the backward functions are reached
                end
            finally
                reset_kernel!(SDPA())
            end
        end

        @testset "a NamedTuple op argument, kernels in a @trace loop" begin
            args = map(Reactant.to_rarray, ad_host)
            c = KernelDispatch.Experimental.@compile ad_grad_more(args...)
            ref = ad_reference(ad_grad_more, ad_host...)
            g = c(args...)
            @testset "gradient $i" for i in 1:5
                @test ad_relerr(g[i], ref[i]) < 1.0f-4
            end
        end

        @testset "a ReactantRNG drawn from" begin
            args = map(Reactant.to_rarray, ad_host)
            mkst() = (; rng=Reactant.ReactantRNG(Reactant.to_rarray(UInt64[1, 3])))
            s1, s2 = mkst(), mkst()
            draw = Reactant.@compile ad_draw(s1.rng)            # the same draws, by Reactant's own compile
            c = KernelDispatch.Experimental.compile_autodiff(ad_grad_rng, args..., s2)
            for run in 1:2
                noise = Array(draw(s1.rng))
                ref = ad_reference(ad_grad_all, x .* noise, w, k, v, y)[1] .* noise     # the chain rule through x .* noise
                @test ad_relerr(c(args..., s2), ref) < 1.0f-4
                @test Array(s2.rng.seed) == Array(s1.rng.seed) != UInt64[1, 3]
            end
        end

        @testset "refusals" begin
            args = map(Reactant.to_rarray, ad_host)
            # Reactant's own compile still refuses a gradient through a kernel, and says where to go.
            err = try
                Reactant.@compile ad_grad_all(args...)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError && occursin("compile_autodiff", sprint(showerror, err))
            # A device array the function captures cannot be mapped to a parameter of the compiled program.
            xr = args[1]
            captured(w, k, v, y) = Enzyme.gradient(Reverse, (w, k, v, y) -> ad_prog(xr, w, k, v, y), w, k, v, y)
            @test_throws ArgumentError KernelDispatch.Experimental.compile_autodiff(captured, args[2:end]...)
        end
    finally
        Reactant.set_default_backend(prev)
    end
end
