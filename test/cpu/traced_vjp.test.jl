# The backend-neutral half of traced gradients through kernels (src/traced_vjp.jl), on plain host values: how op
# arguments are flattened and packed, how gradients are read back, and how the redirects after Enzyme are decided.
# The MLIR half is tested on Reactant's CPU client (test/ext/reactant/traced_vjp.test.jl).

using Test, KernelDispatch

@testset "flatten_args / rebuild / gradient_at" begin
    isarr(x) = x isa AbstractArray
    a, b, c = rand(Float32, 2, 3), rand(Float64, 4), rand(Float32, 5)
    args = (a, (; w=b, s=:sym, n=nothing), 3, (c, 1.5f0))
    leaves, tree, paths = KD.flatten_args(args, isarr)
    @test leaves === (a, b, c)
    @test paths == ((1,), (2, :w), (4, 1))
    @test KD.rebuild(tree, leaves) === args
    @test KD.rebuild(tree, (1, 2, 3)) == (1, (; w=2, s=:sym, n=nothing), 3, (3, 1.5f0))

    g = (ones(2, 3), (; w=fill(2.0, 4)), nothing, (fill(3.0f0, 5), nothing))
    @test map(p -> KD.gradient_at(g, p), paths) == (ones(2, 3), fill(2.0, 4), fill(3.0f0, 5))
    @test KD.gradient_at((nothing, nothing, nothing, nothing), (2, :w)) === nothing      # nothing on the way
    @test KD.gradient_at((1, (; other=1), 3, 4), (2, :w)) === nothing                    # field left out
    @test KD.gradient_at((1, nothing), (2, :w)) === nothing
    @test_throws ArgumentError KD.gradient_at((1, [1.0]), (2, :w))                         # not a NamedTuple
end

@testset "pack_layout / pack / unpack" begin
    x, y, z, s = rand(Float32, 2, 3), rand(Float64, 4), rand(Float32, 5), 2.5f0
    leaves = (x, y, "not packed", z, s)
    specs = (( Float32, (2, 3), false), (Float64, (4,), false), nothing, (Float32, (5,), false), (Float32, (), true))
    layout = KD.pack_layout(specs)
    @test layout == ((Float32, ((1, (2, 3), false), (4, (5,), false), (5, (), true))), (Float64, ((2, (4,), false),)))
    @test KD.packlen(layout[1][2]) == 12 && KD.packlen(layout[2][2]) == 4 && KD.packlen(()) == 0
    @test KD.find_slot(layout, 4) == (1, 6, (5,), false, false)
    @test KD.find_slot(layout, 2) == (2, 0, (4,), false, true)
    @test KD.find_slot(layout, 3) === nothing

    packs = KD.pack(leaves, layout)
    @test packs[1] == vcat(vec(x), z, s) && eltype(packs[1]) === Float32
    @test packs[2] == y
    back = KD.unpack(packs, layout, 5)
    @test back[1] == x && back[2] == y && back[3] === nothing && back[4] == z
    @test back[5] === s                                     # a scalar comes back a scalar
    @test KD.pack((), ()) === ()
end

@testset "plan_redirects" begin
    site(id) = KD.VJPSite("site $id", "KDStandIn_$(id)_", "KDForward_$(id)_", "KDBackward_$(id)_")
    s1, s2 = site("a#1"), site("a#12")       # one name a prefix of the other's id
    ft = Dict("main" => "() -> ()",
        "KDStandIn_a#1_" => "S1", "KDForward_a#1_" => "S1", "diffeKDStandIn_a#1_" => "D1", "KDBackward_a#1_" => "D1",
        "KDStandIn_a#12_" => "S2", "KDForward_a#12_" => "S2", "KDBackward_a#12_" => "D2")
    t, e = KD.plan_redirects([s1, s2], ft)
    @test isempty(e)
    @test t == Dict("KDStandIn_a#1_" => "KDForward_a#1_", "diffeKDStandIn_a#1_" => "KDBackward_a#1_",
        "KDStandIn_a#12_" => "KDForward_a#12_")                 # s2 is not differentiated: forward only

    t, e = KD.plan_redirects([s1], merge(ft, Dict("diffeKDStandIn_a#1_" => "D1'")))
    @test haskey(t, "KDStandIn_a#1_") && !haskey(t, "diffeKDStandIn_a#1_")
    @test only(e) |> s -> occursin("site a#1", s) && occursin("derivative", s) && occursin("D1'", s)

    _, e = KD.plan_redirects([s1], merge(ft, Dict("KDForward_a#1_" => "S1'")))
    @test only(e) |> s -> occursin("stand-in", s)

    _, e = KD.plan_redirects([s1], merge(ft, Dict("fwddiffeKDStandIn_a#1_" => "F")))
    @test only(e) |> s -> occursin("fwddiffeKDStandIn_a#1_", s) && occursin("forward-mode", s)

    _, e = KD.plan_redirects([s1], delete!(copy(ft), "KDBackward_a#1_"))
    @test only(e) |> s -> occursin("missing", s)

    t, e = KD.plan_redirects([site("gone")], ft)              # a stand-in the passes removed (unused): nothing to do
    @test isempty(t) && isempty(e)
end

@testset "check_gradient" begin
    leaf = KD.Leaf(1)
    tree = (; a=leaf, b=(leaf, 3), c=(; heads=4))
    check(g) = KD.check_gradient(g, tree, "op", (1,))
    @test check(nothing) === nothing
    @test check((; a=1, b=(1, nothing))) === nothing                    # `c` left out
    @test check((; a=nothing, c=:anything)) === nothing                 # no traced array under `c`
    @test_throws ArgumentError check((; aa=1))                          # a misspelled field
    @test_throws ArgumentError check([1.0])
    @test_throws ArgumentError check((; b=[1.0]))
    @test_throws ArgumentError check((; b=(1,)))
end

@testset "trim_masks" begin
    backward = (["a32", "a64", "int", "o32", "o64"], ["a32", "a64"])
    masks(inputs, results) = KD.trim_masks((inputs, results), backward, 3)
    @test masks(backward...) == ((true, true), (true, true))
    @test masks(["a32", "a64", "int", "o32", "o64"], ["a32"]) == ((true, false), (true, true))
    @test masks(["a32", "a64", "int", "o64"], ["a32", "a64"]) == ((true, true), (false, true))
    @test masks(["a32", "int", "o32"], ["a32"]) === nothing             # an operand of the stand-in is missing
    @test masks(["a32", "a64", "int", "other"], ["a32"]) === nothing
    @test masks(["a32", "a64", "int"], ["a64", "a32"]) === nothing      # reordered
end

@testset "traced_autodiff_call and the @compile macro, without Reactant" begin
    # No session: the call throws the error that names the way out.
    err = try
        KD.traced_autodiff_call(Residual(), nothing, ())
    catch e
        e
    end
    @test err isa ArgumentError && occursin("KernelDispatch.@compile", sprint(showerror, err))
    # A `:detect` session aborts the call.
    @test_throws "is called inside autodiff" KD.with_two_stage(_ -> KD.traced_autodiff_call(Residual(), nothing, ()), :detect)
    # The detection is on record even when the exception is caught.
    @test KD.with_two_stage(:detect) do s
        try
            KD.traced_autodiff_call(Residual(), nothing, ())
        catch
        end
        s.detected[]
    end
    # Sessions do not nest, and end with their scope.
    @test_throws ErrorException KD.with_two_stage(_ -> KD.with_two_stage(identity, :standin), :standin)
    @test KD.TWO_STAGE[] === nothing

    ex = @macroexpand KD.@compile sync = true f(x, y...)
    @test Meta.isexpr(ex, :call) && ex.args[1] === KD.compile_traced
    # Keywords go to `fn_kwargs`, apart from the options; a broadcast call becomes a `BroadcastFunction`.
    pieces(ex) = (ex.args[1], filter(a -> !Meta.isexpr(a, :parameters), ex.args[2:end]),
        Dict(kw.args[1] => kw.args[2] for a in ex.args if Meta.isexpr(a, :parameters) for kw in a.args))
    _, positional, options = pieces(@macroexpand KD.@compile sync = true f(x, j=2; k=1))
    @test positional[2:end] == [:x] && sort(collect(keys(options))) == [:fn_kwargs, :sync]
    @test !haskey(pieces(@macroexpand KD.@compile f(x))[3], :fn_kwargs)
    for ex in (@macroexpand(KD.@compile f.(x)), @macroexpand(KD.@compile x .+ y), @macroexpand(KD.@compile Base.sin.(x)))
        @test Meta.isexpr(pieces(ex)[2][1], :call) && pieces(ex)[2][1].args[1] === Base.Broadcast.BroadcastFunction
    end
    @test_throws ArgumentError @macroexpand KD.@compile x.field
    @test_throws ArgumentError @macroexpand KD.@compile sync f(x)
    @test_throws ArgumentError @macroexpand KD.@compile x
end
