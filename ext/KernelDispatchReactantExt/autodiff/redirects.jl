# Deciding which functions replace each stand-in and its derivatives (`plan_redirects`); rewrite.jl rewrites the module.

# The name Enzyme gives its reverse-mode derivative of function `standin`.
reverse_name(standin::AbstractString) = "diffe" * standin

#     trim_masks(derivative, backward, nprimal) -> (inmask, outmask) or nothing
#
# Enzyme drops a whole pack from its derivative of a stand-in when every argument of the pack is constant at that call
# (its gradient result), or no output of the pack is used (its cotangent operand). `derivative` and `backward` are
# `(inputs, results)` type texts: of Enzyme's derivative, and of the backward that keeps every pack. The `masks` say which
# gradient results and which cotangent operands the derivative keeps; packs differ in element type, so their types tell
# them apart. `nothing` when the derivative is not the backward with some of them left out.
function trim_masks(derivative, backward, nprimal::Integer)
    inputs, results = derivative
    allinputs, allresults = backward
    length(inputs) >= nprimal && inputs[1:nprimal] == allinputs[1:nprimal] || return nothing
    inmask = _kept(results, allresults)
    outmask = _kept(inputs[nprimal+1:end], allinputs[nprimal+1:end])
    return (isnothing(inmask) || isnothing(outmask)) ? nothing : (inmask, outmask)
end

# Which entries of `full` (all different) make up `sub`, in order.
function _kept(sub, full)
    mask = Tuple(Bool[x in sub for x in full])
    return [x for (x, keep) in zip(full, mask) if keep] == sub ? mask : nothing
end

#     plan_redirects(sites, functypes) -> (targets::Dict{String,String}, errors::Vector{String})
#
# Given the `VJPSite`s of a trace and the functions of the module after Enzyme (`functypes`: name => function type, as
# text), which callee to replace by which: each stand-in by its site's `fwd`, each of Enzyme's derivatives of a stand-in
# by its `bwd`. A replacement is planned only where the two functions have the same type; everything that cannot be
# replaced is an error: a type mismatch, a missing function, or a function Enzyme generated from a stand-in other than
# its reverse derivative (a forward-mode derivative, say).
function plan_redirects(sites, functypes::AbstractDict{<:AbstractString,<:AbstractString})
    targets, errors = Dict{String,String}(), String[]
    for s in sites
        rev = reverse_name(s.standin)
        for n in keys(functypes)
            (n == s.standin || n == rev || !occursin(s.standin, n)) && continue
            push!(errors, "$(s.label): Enzyme generated `$n` from the stand-in, which has no replacement" *
                (startswith(n, "fwddiffe") ? " (a forward-mode derivative: kernel ops support reverse mode only)" : "")
            )
        end
        if haskey(functypes, s.standin)
            if !haskey(functypes, s.fwd)
                push!(errors, "$(s.label): the forward function `$(s.fwd)` is missing")
            elseif functypes[s.standin] == functypes[s.fwd]
                targets[s.standin] = s.fwd
            else
                push!(errors, "$(s.label): the stand-in has type\n    $(functypes[s.standin])\n  the forward has\n" *
                    "    $(functypes[s.fwd])"
                )
            end
        end
        haskey(functypes, rev) || continue                    # not differentiated (no active argument): forward only
        if !haskey(functypes, s.bwd)
            push!(errors, "$(s.label): the backward function `$(s.bwd)` is missing")
        elseif functypes[rev] == functypes[s.bwd]
            targets[rev] = s.bwd
        else
            push!(errors, "$(s.label): Enzyme's derivative has type\n    $(functypes[rev])\n  the backward has\n" *
                "    $(functypes[s.bwd])"
            )
        end
    end

    return targets, errors
end
