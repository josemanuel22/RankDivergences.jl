"""directions(rng, d, L; T=Float64) samples L unit directions as columns."""
function directions(rng::AbstractRNG,d::Integer,L::Integer; T=Float64)
    min(d,L)>0 || throw(ArgumentError("positive dimension and slice count required"))
    A = randn(rng,T,d,L)
    return A ./ sqrt.(sum(abs2,A; dims=1))
end

"""
    sliced_rankdivergence(X, Y, A; K=16, f=:pearson, tau=nothing)

Average divergences for d×n and d×m samples along columns of A.
Supply positive tau for differentiable projections. Directions are normalized internally.
"""
function sliced_rankdivergence(X::AbstractMatrix{<:Real},Y::AbstractMatrix{<:Real},
                               A::AbstractMatrix{<:Real}; K::Integer=16,f=:pearson,tau=nothing)
    size(X,1)==size(Y,1)==size(A,1) || throw(DimensionMismatch("feature dimensions differ"))
    size(A,2)>0 || throw(ArgumentError("no projections"))
    vals = map(axes(A,2)) do j
        a = A[:,j]
        s = norm(a)
        isfinite(s) && s>0 || throw(ArgumentError("invalid direction"))
        θ = a ./ s
        x,y = X' * θ, Y' * θ
        isnothing(tau) ? rankdivergence(x,y; K,f) : soft_rankdivergence(x,y; K,f,tau)
    end
    return mean(vals)
end
