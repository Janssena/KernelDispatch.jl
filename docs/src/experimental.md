# Experimental features

```@meta
CurrentModule = KernelDispatch.Experimental
```

!!! warning "Experimental"
    Everything on this page is in `KernelDispatch.Experimental`, which means:

    1. **No versioning promise.** It can change or be removed in any release.
    2. It depends on something outside this package. Here, on how Reactant orders its optimization passes, so a Reactant
       release can break it. CI runs these against many Reactant releases, and a Reactant newer than the last one tested
       warns at the first such compile.

    Use it knowing that, and report what breaks.

## Gradients through kernels under Reactant

Enzyme-JAX cannot differentiate a kernel's custom call yet (EnzymeAD/Enzyme#2516), so under Reactant's own `@compile` and
`@jit` a gradient traced through a kernel throws. [`@compile`](@ref) compiles such a program in two stages, and each kernel
call is differentiated by its op's [`backward`](@ref KernelDispatch.backward). The
[tutorial](tutorials/3-forward-backward-enzyme.md#Under-Reactant) shows it in use. When Enzyme-JAX can differentiate custom
calls, `Reactant.@compile` should do this by itself and these entry points will go.

```@docs
Experimental
@compile
compile_autodiff
code_autodiff
compile_traced
traced_vjp_call
```
