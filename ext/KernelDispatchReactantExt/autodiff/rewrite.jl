# After Enzyme: point each stand-in's calls at its forward and each of Enzyme's derivatives of a stand-in at its
# backward. `KD.plan_redirects` decides (and checks every signature); this applies it to the module. A plain function on
# the module between two pass-pipeline runs rather than an MLIR pass: Reactant's `@compile` cannot run a Julia pass in
# its pipeline anyway, and as a function it needs no external-pass API, no state that survives MLIR's cloning of a
# pass, and its errors are ordinary exceptions.

"""
    trimmed_sites(mod, sites) -> Dict{Int,Any}

The call sites (by index in `sites`) whose derivative Enzyme generated without some pack, with the `(inmask, outmask)`
their backwards have to be traced with (`KD.trim_masks`). Empty when every derivative keeps every pack.
"""
function trimmed_sites(mod, sites)
    funcs = Dict(func_name(f) => f for f in func_ops(mod))
    masks = Dict{Int,Any}()
    for (i, s) in enumerate(sites)
        rev = KD.reverse_name(s.standin)
        haskey(funcs, rev) && haskey(funcs, s.bwd) || continue
        derivative, backward = func_signature(funcs[rev]), func_signature(funcs[s.bwd])
        derivative == backward && continue
        m = KD.trim_masks(derivative, backward, s.nprimal)
        isnothing(m) || (masks[i] = m)
    end
    return masks
end

"""
    redirect!(mod, sites)

Replace the callees of `mod`'s calls as `KD.plan_redirects` plans for `sites`, then make every function of the sites
private again (so that `symbol-dce` drops the stand-ins and Reactant inlines the rest). Throws, listing every problem,
when a stand-in cannot be replaced.
"""
function redirect!(mod, sites)
    funcs = func_ops(mod)
    types = Dict(func_name(f) => func_type_text(f) for f in funcs)
    targets, errors = KD.plan_redirects(sites, types)
    isempty(errors) || error(
        "KernelDispatch: the stand-ins of kernel calls could not be replaced after Enzyme:\n  " *
        join(errors, "\n  ")
    )
    each_call(mod) do call
        t = get(targets, callee(call), nothing)
        isnothing(t) || set_callee!(call, t)
    end
    replaced = Set(s for site in sites for s in (site.standin, KD.reverse_name(site.standin)))
    left = String[]
    each_call(call -> callee(call) in replaced && push!(left, callee(call)), mod)
    isempty(left) || error("KernelDispatch: calls to kernel stand-ins are left after the rewrite: $(unique(left))")
    ours = union(replaced, (s.fwd for s in sites), (s.bwd for s in sites))
    foreach(f -> func_name(f) in ours && set_private!(f), funcs)
    return mod
end
