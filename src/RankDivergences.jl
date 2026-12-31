module RankDivergences

using Random, LinearAlgebra, Statistics
using StatsBase: Histogram
import ChainRulesCore as CRC

export comparison_ranks, rankhistogram, rankpmf, rankdivergence, uniform_divergence,
       bernstein_histogram, soft_rankdivergence, sliced_rankdivergence, directions

function checkdata(x, y)
    isempty(x) && throw(ArgumentError("empty target"))
    isempty(y) && throw(ArgumentError("empty reference"))
    all(isfinite, x) && all(isfinite, y) || throw(ArgumentError("samples must be finite"))
end

"""comparison_ranks(x, Y) counts strict comparisons Y[j,i] < x[i] for each column."""
function comparison_ranks(x::AbstractVector{<:Real}, Y::AbstractMatrix{<:Real})
    checkdata(x, Y)
    size(Y,2) == length(x) || throw(DimensionMismatch("one reference column per target"))
    return [count(t -> t < x[i], view(Y,:,i)) for i in eachindex(x)]
end

"""rankhistogram(x, Y) returns a StatsBase.Histogram with K+1 integer bins for K rows of Y."""
function rankhistogram(x, Y)
    r = comparison_ranks(x,Y)
    return fit_counts(r, size(Y,1))
end

function fit_counts(r, K)
    counts = zeros(Int,K+1)
    for k in r
        counts[k+1] += 1
    end
    return Histogram((0:K+1,), counts, :left, false)
end

"""rankpmf(x, Y) returns empirical probabilities from individual comparison batches."""
rankpmf(x, Y::AbstractMatrix) = rankhistogram(x,Y).weights ./ length(x)

"""rankpmf(x, y; K) uses a shared empirical CDF and K comparisons with replacement, integrated exactly."""
function rankpmf(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}; K::Integer)
    checkdata(x,y)
    ys = sort(y; lt=(<))
    u = [(searchsortedfirst(ys,t; lt=(<))-1)/length(y) for t in x]
    return bernstein_histogram(u,K)
end

xlogx(t) = iszero(t) ? zero(t) : t*log(t)
function generator(f)
    f === :pearson && return t -> abs2(t-1)
    f === :kl && return xlogx
    f === :hellinger && return t -> abs2(sqrt(t)-1)/2
    f === :tv && return t -> abs(t-1)/2
    f === :js && return t -> xlogx(t)/2 - xlogx((1+t)/2)
    f isa Symbol && throw(ArgumentError("unknown divergence $f"))
    return f
end

"""uniform_divergence(q; f=:pearson) evaluates D_f(q || uniform). A callable f must be convex with f(1)=0."""
function uniform_divergence(q::AbstractVector{<:Real}; f=:pearson)
    all(t -> isfinite(t) && primal(t) >= 0, q) && isapprox(sum(q),one(eltype(q))) ||
        throw(ArgumentError("expected a probability vector"))
    return mean(generator(f).(length(q) .* q))
end

"""rankdivergence(x, Y; f) for fresh batches, or rankdivergence(x, y; K, f) for a shared reference."""
rankdivergence(x,y; f=:pearson, kwargs...) = uniform_divergence(rankpmf(x,y; kwargs...); f)

include("bernstein.jl")
include("sliced.jl")
end
