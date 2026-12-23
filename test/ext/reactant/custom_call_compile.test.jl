# That a custom call compiles for the arguments a traced launch really has. On the CPU client, so CI runs it: nothing is
# launched. GPUCompiler 2 (before 2.24) failed here when Reactant rewrote the code building the call's text.

using Test, KernelDispatch, Reactant

const RX = Base.get_extension(KernelDispatch, :KernelDispatchReactantExt)

@testset "operands of mixed types and ranks" begin
    xs = map(Reactant.to_rarray, (ones(Float16, 2), ones(Float16, 2, 2), ones(Float32, 2, 2, 2),
        ones(Bool, 2, 2, 2, 2), ones(Float32, 2, 2, 2, 2, 1)))
    shapes = Any[(2, 2), (2,)]                                          # `Any[]`, as `execute` collects them
    call(xs...) = first(RX._embed_custom_call("kd.test_target", xs, shapes; backend_config="{}",
        result_eltypes=(Float16, Float32)))
    ir = repr(Reactant.@code_hlo optimize = false donated_args = :none call(xs...))
    @test occursin("kd.test_target", ir)
end
