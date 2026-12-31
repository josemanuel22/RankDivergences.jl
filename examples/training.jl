using RankDivergences, Random
import Flux, Lux, Zygote

function demo()
    rng = Xoshiro(42)
    z = randn(rng,Float32,1,128)
    data = vec(1.3f0 .+ 0.8f0 .* randn(rng,Float32,1,157))
    loss(y) = soft_rankdivergence(data,vec(y); K=8, tau=0.15f0)
    model = Flux.Dense(ones(Float32,1,1),zeros(Float32,1))
    opt = Flux.setup(Flux.Adam(0.04f0),model)
    lf(m) = loss(m(z))
    before = lf(model)
    for _ in 1:60
        g = only(Flux.gradient(lf,model))
        Flux.update!(opt,model,g)
    end
    after = lf(model)
    println("Flux: $before -> $after")

    layer = Lux.Dense(1 => 1)
    ps, st = Lux.setup(rng,layer)
    ll(p) = loss(first(layer(z,p,st)))
    initial = ll(ps)
    state = Flux.setup(Flux.Adam(0.04f0),ps)
    for _ in 1:60
        g = only(Zygote.gradient(ll,ps))
        Flux.update!(state,ps,g)
    end
    final = ll(ps)
    println("Lux: $initial -> $final")
    return before,after,initial,final
end
abspath(PROGRAM_FILE) == (@__FILE__) && demo()
