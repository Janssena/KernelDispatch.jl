"""
    KernelDispatch.Experimental

Features that may change or disappear in any release, outside the package's versioning promise.

Gradients through kernels under Reactant are here: Enzyme-JAX cannot differentiate a kernel's custom call yet
(EnzymeAD/Enzyme#2516), so [`@compile`](@ref) compiles in two stages, which depends on how Reactant orders its
optimization passes. Needs the Reactant extension. When Enzyme-JAX can differentiate custom calls, `Reactant.@compile`
should do this by itself and these entry points will go.
"""
module Experimental

"""
    compile_autodiff(f, args...; fn_kwargs=(;), kwargs...) -> compiled

Compile `f(args...)`, a function whose body takes Enzyme derivatives (`Enzyme.gradient`, `Enzyme.autodiff`) through
kernel ops, into a callable `compiled(args...)`, as `Reactant.@compile f(args...)` would. Unlike Reactant's `@compile`,
a kernel op called inside the differentiated code is allowed: its derivative is the op's own [`backward`](@ref KernelDispatch.backward), run
with the kernel selected when compiling. [`@compile`](@ref) calls this when it
is needed; call it directly to always compile in two stages.

Needs Reactant (it lives in its extension) and Enzyme, which `f` uses. `args` are whatever `Reactant.@compile` takes:
Reactant arrays and numbers (`Reactant.to_rarray`) in any structure, Lux parameters and a `ReactantRNG` included;
`compiled` must be called with arguments of the same structure, types and sizes, with one array wherever one array was
at several places when compiling. Arrays `f` updates (in place, an RNG's seed, a mutable struct's field) are written
back, as Reactant does; an update that changes an array's size or element type, or stores a device array where there was
none, is refused. So are device arrays `f` captures instead of taking as arguments (pass them as arguments). `fn_kwargs`
are keyword arguments of `f`, fixed when compiling (`compiled` takes none); they cannot hold device arrays. `kwargs`
(`sync`, `compile_options`, ...) go to Reactant's compile of the second stage.

How it works: while tracing, each kernel op call inside autodiff becomes a call to a differentiable stand-in function
([`traced_vjp_call`](@ref)). Reactant's passes and Enzyme run; Enzyme generates a derivative function for each
stand-in. The stand-in's calls are then pointed at the op's `forward` and its derivative's calls at the op's `backward`,
after CHECKING each signature (a mismatch is an error, never a wrong gradient). The result is compiled with Reactant's
full pipeline. A call's floating-point array arguments are packed into one buffer per element type, so which outputs
are used or which arguments are constant at that call can change the derivative's signature only by leaving out a whole
buffer; then the first stage traces `f` a second time, with a backward shaped to match. A kernel's `backward` gets the
recomputed outputs of its `forward`; XLA merges that recomputation with the original call.

Forward-mode derivatives (`Enzyme.Forward`) through a kernel are not supported (an op has no forward-mode rule) and are
refused when compiling.

See also [`code_autodiff`](@ref).
"""
function compile_autodiff end

"""
    code_autodiff(f, args...; fn_kwargs=(;)) -> String

The MLIR [`compile_autodiff`](@ref) compiles for `f(args...)`: after Enzyme, with every kernel stand-in replaced by its
op's `forward` and `backward`, before the rest of Reactant's optimization pipeline. For inspection.
"""
function code_autodiff end

"""
    compile_traced(f, args...; fn_kwargs=(;), kwargs...) -> compiled

What [`@compile`](@ref) calls: `Reactant.Compiler.compile(f, args; fn_kwargs,
kwargs...)`, unless tracing `f` reaches a kernel op inside autodiff, in which case the trace stops there and
[`compile_autodiff`](@ref)`(f, args...; fn_kwargs, kwargs...)` compiles it instead. Needs Reactant.
"""
function compile_traced end

"""
    KernelDispatch.Experimental.@compile [key=value ...] f(args...)

`Reactant.@compile`, but a program whose differentiated code calls kernel ops compiles too (through
[`compile_autodiff`](@ref)), each kernel call differentiated by its op's [`backward`](@ref KernelDispatch.backward). A program without such
calls is compiled by Reactant exactly as `Reactant.@compile` would, traced once. Options go to Reactant
(`sync=true`, `compile_options=...`); give them as keywords before the call, as for `Reactant.@compile`.

The call is read as `Reactant.@compile` reads it. Broadcast calls (`f.(x)`, `x .+ y`) work, and so do keyword arguments
(`f(x; k=2)`): their values are fixed when compiling, and the compiled program is called with the positional arguments
only. Pass device arrays positionally: Reactant does not support them as keywords.

Write it qualified, `KernelDispatch.Experimental.@compile` (it would clash with `Reactant.@compile`).

Code that calls `Reactant.@compile` itself (a training loop in another package) is not reached by this macro: such a
compile still throws the error that names it.
"""
macro compile(exs...)
    isempty(exs) && throw(ArgumentError("`KernelDispatch.Experimental.@compile` expects a call: `@compile [key=value ...] f(args...)`"))
    call, opts = exs[end], exs[1:end-1]
    f, args, fnkws = _split_call(call, __module__)
    _kws = map(opts) do o
        Meta.isexpr(o, :(=)) && o.args[1] isa Symbol ||
            throw(ArgumentError("`KernelDispatch.Experimental.@compile`: options are `key=value`, got `$o`"))
        Expr(:kw, o.args[1], esc(o.args[2]))
    end

    kws = [_kws...]
    # The compiled function's keywords, apart from the options for Reactant.
    isempty(fnkws) || push!(kws, Expr(:kw, :fn_kwargs, Expr(:tuple, Expr(:parameters, fnkws...))))
    return :($compile_traced($f, $(args...); $(kws...)))
end

# `call` as `@compile` takes it, read as `Reactant.@compile` reads it: -> (the function, the positional arguments, the
# keyword arguments), escaped. A broadcast call `f.(x)` or `x .+ y` is a call of `BroadcastFunction`.
function _split_call(call, mod::Module)
    broadcasted(f) = :($(Base.Broadcast.BroadcastFunction)($(esc(f))))
    if Meta.isexpr(call, :call)
        name, rest = call.args[1], call.args[2:end]
        dotted = name isa Symbol && length(string(name)) > 1 && startswith(string(name), '.') && !isdefined(mod, name)
        f = dotted ? broadcasted(Symbol(string(name)[2:end])) : esc(name)
    elseif Meta.isexpr(call, :., 2) && Meta.isexpr(call.args[2], :tuple)
        f, rest = broadcasted(call.args[1]), call.args[2].args
    else
        throw(ArgumentError("`KernelDispatch.Experimental.@compile` expects a call `f(args...)` last, got `$call`"))
    end
    keywords = Any[e for a in rest if Meta.isexpr(a, :parameters) for e in a.args] # after `;`
    append!(keywords, filter(Base.Fix2(Meta.isexpr, :kw), rest)) # `k=v` among the arguments
    positional = filter(rest) do a
        !Meta.isexpr(a, :parameters) && !Meta.isexpr(a, :kw)
    end

    return f, [esc(a) for a in positional], [esc(k) for k in keywords]
end

"""
    traced_vjp_call(fwd, bwd, args::Tuple, label) -> fwd(args...)

Inside a function traced by [`compile_autodiff`](@ref) / [`@compile`](@ref):
`fwd(args...)`, differentiated by `bwd(args, outs, cotangents)` instead of by Enzyme. `fwd` returns an array or a tuple
of floating-point arrays; `bwd` gets `args`, the outputs of a recomputed `fwd` and their cotangents (shaped like the
outputs), and returns one gradient per argument (`nothing` for none). Traced arrays may sit at any depth of `Tuple` /
`NamedTuple` arguments; gradients follow the same structure, and a `nothing` or a field left out of a `NamedTuple`
gradient means zeros (a field the argument does not have is an error). Complex arguments are not supported. `label`
names the call in errors.

This is what a kernel op call does there ([`traced_autodiff_call`](@ref KernelDispatch.traced_autodiff_call)); the Reactant extension implements it. Outside
such a trace it throws.
"""
function traced_vjp_call end

end # module Experimental
