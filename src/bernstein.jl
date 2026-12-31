primal(x) = x

# Start at the binomial mode and recur outwards. All relative masses stay
# bounded by one, including for large K and probabilities close to 0 or 1.
function basis!(b, u, K)
    m = clamp(floor(Int,(K+1)*primal(u)),0,K)
    b[m+1] = one(u)
    for k in m:-1:1
        b[k] = b[k+1] * (k*(1-u)) / ((K-k+1)*u)
    end
    for k in m:K-1
        b[k+2] = b[k+1] * ((K-k)*u) / ((k+1)*(1-u))
    end
    b ./= sum(b)
    return b
end

"""bernstein_histogram(u, K) averages Binomial(K,u[i]) probabilities in O(K) workspace."""
function bernstein_histogram(u::AbstractVector{<:Real}, K::Integer)
    K > 0 || throw(ArgumentError("K must be positive"))
    !isempty(u) && all(t -> 0 <= primal(t) <= 1, u) || throw(ArgumentError("expected values in [0,1]"))
    q = zeros(float(eltype(u)),K+1)
    b = similar(q)
    for t in u
        q .+= basis!(b,float(t),K)
    end
    q ./= length(u)
    return q
end

# d/du b[k,K] = K (b[k-1,K-1] - b[k,K-1]). Valid at both boundaries.
function CRC.rrule(::typeof(bernstein_histogram), u::AbstractVector{<:AbstractFloat}, K::Integer)
    q = bernstein_histogram(u,K)
    project = CRC.ProjectTo(u)
    function pullback(delta)
        d = CRC.unthunk(delta)
        d isa CRC.AbstractZero && return (CRC.NoTangent(), CRC.ZeroTangent(), CRC.NoTangent())
        b = similar(q,K)
        differences = diff(d)
        du = map(u) do t
            K * dot(basis!(b,t,K-1), differences) / length(u)
        end
        return CRC.NoTangent(), project(du), CRC.NoTangent()
    end
    return q, pullback
end

function softcdf(x, y, tau)
    z = (reshape(x,:,1) .- reshape(y,1,:)) ./ tau
    return vec(mean((1 .+ tanh.(z ./ 2)) ./ 2; dims=2))
end

"""
    soft_rankdivergence(x, y; K=16, tau=0.1, f=:pearson, blocksize=length(x))

Smooth empirical CDF followed by a Bernstein histogram. Positive tau is in data units.
Use smaller blocks to bound the size of each pairwise comparison matrix.
"""
function soft_rankdivergence(x::AbstractVector{<:Real}, y::AbstractVector{<:Real};
                             K::Integer=16, tau::Real=0.1, f=:pearson, blocksize::Integer=length(x))
    checkdata(x,y)
    isfinite(tau) && tau > 0 || throw(ArgumentError("tau must be finite and positive"))
    blocksize > 0 || throw(ArgumentError("blocksize must be positive"))
    if blocksize >= length(x)
        u = softcdf(x,y,tau)
    else
        blocks = map(1:blocksize:length(x)) do i
            softcdf(x[i:min(i+blocksize-1,end)], y, tau)
        end
        u = reduce(vcat, blocks)
    end
    return uniform_divergence(bernstein_histogram(u,K); f)
end
