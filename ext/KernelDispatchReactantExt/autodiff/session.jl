# The scheme of the two-stage compile, and the state it shares between the stages. Enzyme-JAX cannot differentiate a
# kernel's custom call (EnzymeAD/Enzyme#2516). Until it can, a program whose differentiated code calls a kernel op is
# compiled in two stages:
#
#   1. Trace it, with every kernel call inside autodiff replaced by a call to a differentiable stand-in
#      (`KD.Experimental.traced_vjp_call`, which records a `VJPSite`). Run Enzyme. Point each stand-in's calls at a
#      function that runs the op's `forward`, and each of Enzyme's derivatives of a stand-in at one that runs its
#      `backward` (`plan_redirects` decides and checks; rewrite.jl applies it).
#   2. Compile the result with Reactant's full pipeline.

using ScopedValues: ScopedValue, with

# One kernel call traced inside autodiff by the first stage of `compile_autodiff`: the names of its stand-in
# function and of the functions that replace the stand-in (`fwd`) and Enzyme's derivative of it (`bwd`), and the number
# of operands the stand-in takes. `label` names the call in errors.
struct VJPSite
    label::String
    standin::String
    fwd::String
    bwd::String
    nprimal::Int
end
VJPSite(label, standin, fwd, bwd) = VJPSite(label, standin, fwd, bwd, 0)

# `:detect`: a kernel call inside autodiff aborts the trace with an error, so `compile_traced` can switch to the two
# stages; `detected` records that it did, whatever the traced code does with the error. `:standin`: the call becomes
# a stand-in, recorded in `sites`; `masks[i]` says which packs of call site `i` its backward keeps (all, when absent).
struct TwoStageTrace
    mode::Symbol
    sites::Vector{VJPSite}
    detected::Base.RefValue{Bool}
    masks::Dict{Int,Any}
end

const TWO_STAGE = ScopedValue{Union{Nothing,TwoStageTrace}}(nothing)

needs_two_stage(s::TwoStageTrace, label) = (s.detected[] = true; error("$label is called inside autodiff " *
    "(KernelDispatch.Experimental.compile_traced catches this and compiles in two stages)"))

# Run `f(session)` with a fresh `TwoStageTrace` in `mode` (`:detect` or `:standin`) as the current session. Sessions do
# not nest.
function with_two_stage(f, mode::Symbol, masks=Dict{Int,Any}())
    isnothing(TWO_STAGE[]) || error("KernelDispatch: a traced-autodiff compile is already running in this task " *
        "(compile_autodiff / KernelDispatch.Experimental.@compile do not nest)"
    )
    s = TwoStageTrace(mode, VJPSite[], Ref(false), masks)
    return with(() -> f(s), TWO_STAGE => s)
end

throw_traced_autodiff(what::AbstractString) = throw(ArgumentError(
    "$what cannot be differentiated under Reactant's own `@compile`/`@jit`: Enzyme-JAX cannot differentiate the " *
    "kernel's custom call (no custom reverse rules yet; see EnzymeAD/Enzyme#2516). Compile the program with " *
    "`KernelDispatch.Experimental.@compile f(args...)` (or `KernelDispatch.Experimental.compile_autodiff(f, args...)`) instead, which runs the " *
    "op's `backward` for the call, or switch the kernel off for programs that are differentiated."
))

struct OpForward{O,K}
    op::O
    kernel::K
end
(f::OpForward)(args...) = KD.forward(f.op, f.kernel, args...)

struct OpBackward{O,K}
    op::O
    kernel::K
end
(b::OpBackward)(args, outs, cotangents) = KD.backward(b.op, b.kernel, args, outs, cotangents)

function KD.traced_autodiff_call(op, a, args::Tuple)
    s = TWO_STAGE[]
    isnothing(s) && throw_traced_autodiff("op `:$(KD.opname(op))`")
    s.mode === :detect && needs_two_stage(s, "op `:$(KD.opname(op))`")
    # The kernel selected NOW. This can run in a world that predates the latest `use_kernel!`, where
    # `selected_kernel` would (rightly, for compiled callers) refuse as stale.
    k = Base.invokelatest(KD.selected_kernel, op)
    return KD.Experimental.traced_vjp_call(
        OpForward(op, k), 
        OpBackward(op, k), 
        args, 
        "op `:$(KD.opname(op))`, kernel `:$(KD.kernelname(k))`"
    )
end
