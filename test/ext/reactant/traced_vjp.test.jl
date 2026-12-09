# The two-stage compile behind `KernelDispatch.Experimental.@compile` / `compile_autodiff`, on Reactant's CPU client: no device, so
# it runs in CI, on every Reactant version the test environment resolves. It is also the first place a Reactant upgrade
# that changes an internal the extension uses (compat.jl) shows up. CI runs this file on many Reactant versions
# (`.github/workflows/test.yml`), so the first line it prints is the Reactant version.
#
# It calls the seam, `KD.Experimental.traced_vjp_call(fwd, bwd, args, label)`, directly (on the CPU client an op call takes its
# `host` path). Each `bwd` here is deliberately NOT the derivative of its `fwd`, so a gradient shows whose rule ran: the
# given `bwd`, not Enzyme differentiating something else.
#
# Runnable on its own:
#     julia --project=test test/ext/reactant/traced_vjp.test.jl

using Test, KernelDispatch, Reactant, Enzyme

println("Reactant ", pkgversion(Reactant))
isdefined(@__MODULE__, :KD) || (const KD = KernelDispatch)

const RXV = Base.get_extension(KernelDispatch, :KernelDispatchReactantExt)

# sq: x.^2, "differentiated" as 3dy.
vsq(x) = KD.Experimental.traced_vjp_call(x -> x .^ 2, (args, y, dy) -> (3 .* dy,), (x,), "sq")
# mulv: a.*b, as (10 dy b, 10 dy a).
vmul(a, b) = KD.Experimental.traced_vjp_call((a, b) -> a .* b, ((a, b), y, dy) -> (10 .* dy .* b, 10 .* dy .* a), (a, b), "mulv")
# nt: a NamedTuple argument (one Float32 matrix, one Float64 vector) and a traced scalar. Its gradient leaves `b` out
# (zeros) and gives the scalar 5·sum(dy).
vnt(p, s) = KD.Experimental.traced_vjp_call((p, s) -> p.a .* s, ((p, s), y, dy) -> ((; a=7 .* dy), 5 * sum(dy)), (p, s), "nt")
# two outputs.
vtwo(x) = KD.Experimental.traced_vjp_call(x -> (x .+ 1, x .* 2), (args, ys, dys) -> (dys[1] .+ 100 .* dys[2],), (x,), "two")

p1(x) = sum(vsq(x))
p2(x, w, c) = sum(vsq(x) .* w) + sum(vmul(w, c))
p3(p, s) = sum(vnt(p, s)) + sum(p.b)
function p4(x)
    y, z = vtwo(x)
    return sum(y) + sum(z)
end
# The canary for `RXV.pre_enzyme_pipeline`: it copies the start of Reactant's own pass list, which there is no public
# way to read, and the copy is what turns this loop into one with a static trip count that Enzyme can reverse. If
# Reactant reorders its passes, this gradient is the test that fails.
function ploop(x)
    @trace for i in 1:3
        x = vsq(x) .* 0.5f0
    end
    return sum(x)
end

g1(x) = Enzyme.gradient(Reverse, p1, x)
g2(x, w, c) = Enzyme.gradient(Reverse, p2, x, w, c)
g2c(x, w, c) = Enzyme.gradient(Reverse, p2, x, w, Const(c))
g3(p, s) = Enzyme.gradient(Reverse, p3, p, s)
g4(x) = Enzyme.gradient(Reverse, p4, x)
gloop(x) = Enzyme.gradient(Reverse, ploop, x)
gacc!(x, dx) = (Enzyme.autodiff(Reverse, p1, Active, Duplicated(x, dx)); nothing)   # accumulates into dx, in place

# A `ReactantRNG` among the arguments, as a Lux state holds one under `reactant_device()`: its seed is a device array the
# program updates. Compared with `Reactant.@compile`, so no seam here.
mkrng() = (; rng=Reactant.ReactantRNG(Reactant.to_rarray(UInt64[1, 3])))
draw(rng) = rand(rng, Float32, 3, 4)
grng_unused(x, st) = Enzyme.gradient(Reverse, (x, st) -> sum(abs2, x), x, Const(st))[1]
grng_used(x, st) = Enzyme.gradient(Reverse, (x, st) -> sum(x .* draw(st.rng)), x, Const(st))[1]
# As a Lux layer does it: draw from a copy, and return that copy in the new state.
function replica(x, st)
    rng = copy(st.rng)
    return sum(x .* draw(rng)), (; rng)
end
grng_returned(x, st) = (Enzyme.gradient(Reverse, (x, st) -> first(replica(x, st)), x, Const(st))[1],
    last(replica(x, st)))
# With a kernel call as well: the rule's 3dy, so the reference is 3x differentiated by Enzyme.
grng_kernel(x, st) = Enzyme.gradient(Reverse, (x, st) -> sum(vsq(x) .* draw(st.rng)), x, Const(st))[1]
grng_kernel_ref(x, st) = Enzyme.gradient(Reverse, (x, st) -> sum(3 .* x .* draw(st.rng)), x, Const(st))[1]

# A type that neither Functors nor a constructor call can rebuild from other values: Reactant's tracer takes it apart.
struct Opaque{A}
    cache::A
    n::Int
    Opaque(cache) = new{typeof(cache)}(cache, length(cache))
end
Reactant.Functors.@leaf Opaque
gopaque(x, o) = (Enzyme.gradient(Reverse, (x, o) -> sum(vsq(x) .* o.cache), x, Const(o)), o, Opaque(x .+ 1))
gopaque_op(x) = Enzyme.gradient(Reverse,
    x -> sum(KD.Experimental.traced_vjp_call((x, o) -> x, (a, y, dy) -> (dy, nothing), (x, Opaque(x)), "opaque")), x)

# Arrays updated by replacing them where they are held.
mutable struct Cache
    h::Any
end
bumpfield!(x, c) = (g = only(g1(x)); c.h = c.h .+ 1; g)
bumpentry!(x, d) = (g = only(g1(x)); d[:h] = d[:h] .+ 1; g)
resize!!(x, c) = (g = only(g1(x)); c.h = vcat(c.h, c.h); g)
store!!(x, c) = (g = only(g1(x)); c.h = x .+ 1; g)
function countup!(x, n)
    @trace track_numbers = true for i in 1:2
        n = n + 1.0f0
    end
    return only(g1(x))
end

# Two element types, so two packs on each side: z = (2a, 3b), "differentiated" as (5dz₁, 7dz₂).
vmixed(a, b) = KD.Experimental.traced_vjp_call((a, b) -> (a .* 2, b .* 3), ((a, b), y, dy) -> (5 .* dy[1], 7 .* dy[2]), (a, b), "mixed")
mixed(a, b) = ((y, z) = vmixed(a, b); sum(y) + sum(z))
gmixed_a(a, b) = Enzyme.gradient(Reverse, mixed, a, Const(b))
gmixed_b(a, b) = Enzyme.gradient(Reverse, mixed, Const(a), b)
gmixed_first(a, b) = Enzyme.gradient(Reverse, (a, b) -> sum(vmixed(a, b)[1]), a, b)
vscaled(x, s) = KD.Experimental.traced_vjp_call((x, s) -> x .* 2.0f0, ((x, s), y, dy) -> (2 .* dy, nothing), (x, s), "scaled")
gscaled(x, s) = Enzyme.gradient(Reverse, (x, s) -> sum(vscaled(x, s)), x, Const(s))

# Backwards that return a host array, or a gradient that does not fit.
vhost(x) = KD.Experimental.traced_vjp_call(x -> x .* 2, (a, y, dy) -> (Float32[1 2; 3 4],), (x,), "host")
ghost(x) = Enzyme.gradient(Reverse, x -> sum(vhost(x)), x)
vtypo(p) = KD.Experimental.traced_vjp_call(p -> p.a .* 2, ((p,), y, dy) -> ((; aa=dy),), (p,), "typo")
gtypo(p) = Enzyme.gradient(Reverse, p -> sum(vtypo(p)), p)
vtup(t) = KD.Experimental.traced_vjp_call(t -> t[1] .+ t[2], ((t,), y, dy) -> (dy,), (t,), "tup")
gtup(u, v) = Enzyme.gradient(Reverse, (u, v) -> sum(vtup((u, v))), u, v)
vcplx(a, z) = KD.Experimental.traced_vjp_call((a, z) -> a .* real.(z), ((a, z), y, dy) -> (dy, dy), (a, z), "cplx")
gcplx(a, z) = Enzyme.gradient(Reverse, (a, z) -> sum(vcplx(a, z)), a, z)

# Keyword arguments of the compiled function.
kwgrad(x; scale, shift=0.0f0) = Enzyme.gradient(Reverse, x -> sum(vsq(x) .* scale .+ shift), x)
kwplain(x; scale=1.0f0) = x .* scale

# User code that catches what `@compile`'s detection throws.
guarded(x) = try
    vsq(x)
catch
    x .* 0
end
gguarded(x) = Enzyme.gradient(Reverse, x -> sum(guarded(x)), x)

hostall(r) = r isa Union{Tuple,NamedTuple} ? map(hostall, r) : r isa Reactant.ReactantRNG ? Array(r.seed) : Array(r)
approx(a, b) = a isa Union{Tuple,NamedTuple} ? all(map(approx, a, b)) : a ≈ b
errmsg(f) = try
    f()
    ""
catch e
    sprint(showerror, e)
end

host(a) = a isa Number ? a : Array(a)

prev_backend = Reactant.XLA.default_backend()
Reactant.set_default_backend(Reactant.XLA.client("cpu"))
try
    x, w, c = rand(Float32, 3, 4), rand(Float32, 3, 4), rand(Float32, 3, 4)
    xr, wr, cr = map(Reactant.to_rarray, (x, w, c))

    @testset "the Reactant internals in use (compat.jl)" begin
        @test RXV.entry_reverses_dims() isa Bool
        @test RXV.pre_enzyme_pipeline(RXV.compile_options((;))) isa String
        @test occursin("enzyme", RXV.pre_enzyme_pipeline(RXV.compile_options((; no_nan=true))))
    end

    @testset "a Reactant newer than the last tested one gets a notice" begin
        t = RXV.TESTED_MAX
        newer = VersionNumber(t.major, t.minor, t.patch + 1)
        @test !RXV.reactant_untested(t) && RXV.reactant_untested(newer)
        @test_logs RXV.with_untested_notice(() -> 42; version=t) == 42                       # tested: silent
        @test_logs (:warn, r"last tested with Reactant") RXV.with_untested_notice(() -> 42; version=newer) == 42
        # A failure on an untested version adds the likely cause and rethrows. (The test logger shows the `maxlog = 1` warning
        # every time; a console logger shows it once per session.)
        @test_logs (:warn, r"last tested with Reactant") (:warn, r"failed on Reactant") @test_throws ErrorException RXV.with_untested_notice(
            () -> error("boom"); version=newer)
    end

    @testset "one call: the given backward runs" begin
        cg = KD.Experimental.compile_autodiff(g1, xr)
        @test host(only(cg(xr))) ≈ fill(3.0f0, 3, 4)            # Enzyme's own derivative would be 2x
        @test host(only(cg(xr))) ≈ fill(3.0f0, 3, 4)            # called again
        @test sprint(show, cg) == "KernelDispatch.Experimental.compile_autodiff program (1 arrays in, 1 out)"
    end

    @testset "several calls, and a constant argument" begin
        gx, gw, gc = map(host, KD.Experimental.compile_autodiff(g2, xr, wr, cr)(xr, wr, cr))
        @test gx ≈ 3 .* w && gw ≈ x .^ 2 .+ 10 .* c && gc ≈ 10 .* w
        g = KD.Experimental.compile_autodiff(g2c, xr, wr, cr)(xr, wr, cr)
        @test g[3] === nothing && host(g[1]) ≈ 3 .* w && host(g[2]) ≈ x .^ 2 .+ 10 .* c
    end

    @testset "NamedTuple arguments, mixed element types, a traced scalar" begin
        p = (; a=Reactant.to_rarray(rand(Float32, 2, 3)), b=Reactant.to_rarray(rand(Float64, 5)))
        s = Reactant.ConcreteRNumber(2.0f0)
        gp, gs = KD.Experimental.compile_autodiff(g3, p, s)(p, s)
        @test host(gp.a) ≈ fill(7.0f0, 2, 3)                    # the rule's
        @test host(gp.b) ≈ ones(5)                              # left out of the rule (zeros) + the plain sum
        @test Float32(host(gs)) ≈ 30.0f0                        # 5·sum(ones(2, 3))
    end

    @testset "two outputs" begin
        @test host(only(KD.Experimental.compile_autodiff(g4, xr)(xr))) ≈ fill(101.0f0, 3, 4)
    end

    @testset "inside a @trace loop" begin
        v = Reactant.to_rarray(Float32[1, 2, 3])
        @test host(only(KD.Experimental.compile_autodiff(gloop, v)(v))) ≈ fill(3.375f0, 3)   # (3·0.5)^3
    end

    @testset "arguments updated in place are written back" begin
        dx = Reactant.to_rarray(ones(Float32, 3, 4))
        cg = KD.Experimental.compile_autodiff(gacc!, xr, dx)
        @test occursin("1 updated", sprint(show, cg))
        @test cg(xr, dx) === nothing
        @test host(dx) ≈ fill(4.0f0, 3, 4)                      # 1 + 3
        cg(xr, dx)
        @test host(dx) ≈ fill(7.0f0, 3, 4)
    end

    @testset "a ReactantRNG in the arguments: $name" for (name, g, ref, advances, updated) in (
        ("unused", grng_unused, grng_unused, false, false),
        ("drawn from", grng_used, grng_used, true, true),
        ("copied, and the copy returned", grng_returned, grng_returned, false, false),
        ("drawn from, with a kernel call", grng_kernel, grng_kernel_ref, true, true),
    )
        s1, s2 = mkrng(), mkrng()
        plain = Reactant.@compile ref(xr, s1)
        cg = KD.Experimental.compile_autodiff(g, xr, s2)
        @test occursin("2 arrays in", sprint(show, cg))
        @test occursin("1 updated", sprint(show, cg)) == updated
        @test Array(s2.rng.seed) == UInt64[1, 3]                # compiling draws nothing
        for run in 1:2
            @test approx(hostall(cg(xr, s2)), hostall(plain(xr, s1)))
            @test Array(s2.rng.seed) == Array(s1.rng.seed)      # written back, as `Reactant.@compile` does
        end
        @test (Array(s2.rng.seed) != UInt64[1, 3]) == advances
    end

    @testset "custom structs in the arguments and the result" begin
        o = Opaque(Reactant.to_rarray(copy(w)))
        (g,), same, new = KD.Experimental.compile_autodiff(gopaque, xr, o)(xr, o)
        @test host(g) ≈ 3 .* w
        @test host(same.cache) == w && same.n == 12 && host(new.cache) ≈ x .+ 1
        msg = errmsg(() -> KD.Experimental.compile_autodiff(gopaque_op, xr))
        @test occursin("not a Tuple or NamedTuple", msg)
        @test RXV.TWO_STAGE[] === nothing
    end

    @testset "views, and one array in several places" begin
        v = view(Reactant.to_rarray(Float32[1, 2, 3, 4]), 1:3)
        @test host(only(KD.Experimental.compile_autodiff(g1, v)(v))) ≈ fill(3.0f0, 3)
        c = KD.Experimental.compile_autodiff(g2, xr, wr, cr)
        @test host(c(xr, xr, cr)[1]) ≈ 3 .* x                   # distinct when compiling, one array at the call
        c = KD.Experimental.compile_autodiff(g2, xr, xr, cr)                 # one array when compiling: one parameter
        @test length(c(xr, xr, cr)) == 3
        @test occursin("one array at the argument paths", errmsg(() -> c(xr, wr, cr)))
    end

    @testset "arrays replaced where they are held" begin
        cache = Cache(Reactant.to_rarray(Float32[0]))
        h = cache.h
        cg = KD.Experimental.compile_autodiff(bumpfield!, xr, cache)
        cg(xr, cache)
        cg(xr, cache)
        @test host(cache.h) == [2] && cache.h === h             # written into the array that was there
        d = Dict(:h => Reactant.to_rarray(Float32[0]))
        KD.Experimental.compile_autodiff(bumpentry!, xr, d)(xr, d)
        @test host(d[:h]) == [1]
        n = Reactant.ConcreteRNumber(1.0f0)
        cg = KD.Experimental.compile_autodiff(countup!, xr, n)
        cg(xr, n)
        cg(xr, n)
        @test Float32(n) == 5.0f0
        @test occursin("of the same element type and size",
            errmsg(() -> KD.Experimental.compile_autodiff(resize!!, xr, Cache(Reactant.to_rarray(Float32[0])))))
        @test occursin("stored a new device array", errmsg(() -> KD.Experimental.compile_autodiff(store!!, xr, Cache(nothing))))
    end

    @testset "a whole pack left out of Enzyme's derivative" begin
        a, b = Reactant.to_rarray(Float32[1, 2, 3]), Reactant.to_rarray(Float64[4, 5, 6])
        g = KD.Experimental.compile_autodiff(gmixed_a, a, b)(a, b)
        @test host(g[1]) == fill(5.0f0, 3) && g[2] === nothing
        g = KD.Experimental.compile_autodiff(gmixed_b, a, b)(a, b)
        @test g[1] === nothing && host(g[2]) == fill(7.0, 3)
        g = KD.Experimental.compile_autodiff(gmixed_first, a, b)(a, b)          # an output pack unused: zero cotangents for it
        @test host(g[1]) == fill(5.0f0, 3) && host(g[2]) == zeros(3)
        s = Reactant.ConcreteRNumber(2.0)
        @test host(KD.Experimental.compile_autodiff(gscaled, a, s)(a, s)[1]) == fill(2.0f0, 3)
    end

    @testset "what a backward returns" begin
        m = Reactant.to_rarray(ones(Float32, 2, 2))
        @test host(only(KD.Experimental.compile_autodiff(ghost, m)(m))) == Float32[1 2; 3 4]
        a = Reactant.to_rarray(Float32[1, 2, 3])
        @test occursin("field(s) aa", errmsg(() -> KD.Experimental.compile_autodiff(gtypo, (; a))))
        @test occursin("a Tuple of 2", errmsg(() -> KD.Experimental.compile_autodiff(gtup, a, a .+ 1)))
        z = Reactant.to_rarray(ComplexF32[1, 2, 3])
        @test occursin("complex", errmsg(() -> KD.Experimental.compile_autodiff(gcplx, a, z)))
    end

    @testset "@compile with keyword arguments" begin
        c = KD.Experimental.@compile kwgrad(xr; scale=2.0f0)                 # two stages; the rule's 3, scaled
        @test c isa RXV.CompiledAutodiff && host(only(c(xr))) ≈ fill(6.0f0, 3, 4)
        scale, rest = 4.0f0, (; shift=1.0f0)
        c = KD.Experimental.@compile sync = true kwgrad(xr; scale, rest...)  # shorthand, splat, and an option beside them
        @test host(only(c(xr))) ≈ fill(12.0f0, 3, 4)
        c = KD.Experimental.@compile kwplain(xr, scale=5.0f0)                # no kernel: Reactant's own compile
        @test !(c isa RXV.CompiledAutodiff) && host(c(xr)) ≈ 5 .* x
        @test host(only(KD.Experimental.compile_autodiff(kwgrad, xr; fn_kwargs=(; scale=2.0f0))(xr))) ≈ fill(6.0f0, 3, 4)
        # A device array as a keyword: Reactant does not take one either.
        msg = errmsg(() -> KD.Experimental.compile_autodiff(kwgrad, xr; fn_kwargs=(; scale=wr)))
        @test occursin("keyword argument holds a device array", msg)
    end

    @testset "@compile with broadcast calls" begin
        @test host((KD.Experimental.@compile sin.(xr))(xr)) ≈ sin.(x)
        @test host((KD.Experimental.@compile xr .+ wr)(xr, wr)) ≈ x .+ w
        @test host((KD.Experimental.@compile kwplain.(xr; scale=2.0f0))(xr)) ≈ 2 .* x
        @test RXV.TWO_STAGE[] === nothing
    end

    @testset "@compile when user code catches the detection" begin
        c = KD.Experimental.@compile gguarded(xr)
        @test c isa RXV.CompiledAutodiff
        @test host(only(c(xr))) ≈ fill(3.0f0, 3, 4)
    end

    @testset "compile options reach Reactant" begin
        cg = KD.Experimental.compile_autodiff(g1, xr; sync=true, compile_options=Reactant.CompileOptions(; no_nan=true))
        @test host(only(cg(xr))) ≈ fill(3.0f0, 3, 4)
    end

    @testset "KernelDispatch.Experimental.@compile" begin
        cg = KD.Experimental.@compile g2(xr, wr, cr)                         # a stand-in inside autodiff: two stages
        @test cg isa RXV.CompiledAutodiff
        @test host(cg(xr, wr, cr)[1]) ≈ 3 .* w
        plain(x) = Enzyme.gradient(Reverse, x -> sum(x .^ 2), x)
        cp = KD.Experimental.@compile sync = true plain(xr)                  # nothing to replace: Reactant's own compile
        @test !(cp isa RXV.CompiledAutodiff)
        @test host(only(cp(xr))) ≈ 2 .* x
        @test RXV.TWO_STAGE[] === nothing
    end

    @testset "the rewritten program" begin
        text = KD.Experimental.code_autodiff(g2, xr, wr, cr)
        @test !occursin("KDStandIn_", text)
        @test occursin("KDBackward_", text) && occursin("KDForward_", text)
    end

    @testset "refusals" begin
        # The seam outside a two-stage compile.
        @test_throws ArgumentError Reactant.@compile g1(xr)
        # A device array captured instead of passed.
        captured(w) = Enzyme.gradient(Reverse, w -> sum(vsq(xr) .* w), w)
        @test_throws ArgumentError KD.Experimental.compile_autodiff(captured, wr)
        @test occursin("captures device arrays", errmsg(() -> KD.Experimental.compile_autodiff(captured, wr)))
        # A backward with the wrong number of gradients, or a gradient of the wrong size.
        bad1(x) = Enzyme.gradient(Reverse, x -> sum(KD.Experimental.traced_vjp_call(x -> x .* 2, (a, y, dy) -> (dy, dy), (x,), "bad1")), x)
        err = try KD.Experimental.compile_autodiff(bad1, xr); nothing catch e; e end
        @test err !== nothing && occursin("2 gradients for 1 arguments", sprint(showerror, err))
        bad2(x) = Enzyme.gradient(Reverse, x -> sum(KD.Experimental.traced_vjp_call(x -> x .* 2, (a, y, dy) -> (vec(dy),), (x,), "bad2")), x)
        err = try KD.Experimental.compile_autodiff(bad2, xr); nothing catch e; e end
        @test err !== nothing && occursin("size", sprint(showerror, err))
        # Forward mode: no rule for it.
        fwd(x) = Enzyme.autodiff(Forward, p1, Duplicated(x, x))
        err = try KD.Experimental.compile_autodiff(fwd, xr); nothing catch e; e end
        @test err !== nothing && occursin("forward-mode", sprint(showerror, err))
        @test RXV.TWO_STAGE[] === nothing                        # every failed compile left the session
    end
finally
    Reactant.set_default_backend(prev_backend)
end
