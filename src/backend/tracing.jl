# Hooks the Reactant extension sets: whether code is being traced, and whether a kernel call sits in traced autodiff.

"""
    traced_autodiff(x) -> Bool

Whether `x` is being traced inside an `Enzyme.autodiff`/`gradient` call under Reactant. `false` by
default; the Reactant extension answers for traced arrays (`EnzymeCore.within_autodiff`).

Enzyme-JAX cannot yet differentiate a `stablehlo.custom_call` through an attached reverse rule
(EnzymeAD/Enzyme#2516), so a kernel call traced inside autodiff THROWS rather than quietly running
something else in both directions, except in a program compiled with
[`Experimental.@compile`](@ref KernelDispatch.Experimental.@compile) or [`Experimental.compile_autodiff`](@ref KernelDispatch.Experimental.compile_autodiff), which gives each kernel call
the op's [`backward`](@ref). See [`KERNEL_IN_TRACED_AUTODIFF`](@ref).
"""
traced_autodiff(x) = false

"""
    KERNEL_IN_TRACED_AUTODIFF

`Ref{Bool}`, default `false`, for developing KernelDispatch. With `false`, a kernel op called inside Reactant autodiff
is handled as [`traced_autodiff`](@ref) describes. `true` skips that check, so the op runs `forward` as it does outside
autodiff, in [`Experimental.@compile`](@ref KernelDispatch.Experimental.@compile) too. No reverse rule is attached to the custom
call, so this does not make the call differentiable.
"""
const KERNEL_IN_TRACED_AUTODIFF = Ref(false)

"""
    traced_autodiff_call(op, a, args::Tuple)

What an op call `op(args...)` traced inside Reactant autodiff does (`a` is its first array argument). Under Reactant's
own `@compile`/`@jit` it throws an `ArgumentError` saying the kernel cannot be differentiated there. While
[`Experimental.@compile`](@ref KernelDispatch.Experimental.@compile) or [`Experimental.compile_autodiff`](@ref KernelDispatch.Experimental.compile_autodiff) traces, it calls
[`Experimental.traced_vjp_call`](@ref KernelDispatch.Experimental.traced_vjp_call) with the op's [`forward`](@ref) and [`backward`](@ref) for the selected kernel.
"""
function traced_autodiff_call end

"""
    tracing() -> Bool

Whether we are inside a Reactant trace. `false` without the Reactant extension.

Building a kernel on demand (a lazy tune, say) runs eager device work, which the tracer would
capture into the graph; owners check this and refuse instead.
"""
tracing() = _TRACING[]()
const _TRACING = Ref{Function}(() -> false)

"""
    untraced(f)

Call `f()` outside the tracer's reach: inside a Reactant trace its calls run natively, not rewritten for tracing; anywhere
else it is just `f()`. For work that is plain compilation and file output, which a trace must not interpret: building a
variant on demand ([`build!`](@ref)) compiles a GPU kernel, and CUDA.jl's compiler crashed the process when asked to do
that from inside a trace. (Device work that the graph should contain does not belong here.)
"""
untraced(f) = tracing() ? _UNTRACED[](f) : f()
const _UNTRACED = Ref{Function}(f -> f())
