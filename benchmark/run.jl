using RankDivergences, Statistics, Random
function bench(label, f)
    value = f()
    times = [@elapsed f() for _ in 1:9]
    bytes = @allocated f()
    println(label, " | ", round(1e3*median(times);digits=3), " ms | ",bytes," bytes | ",value)
end
function run()
    rng = Xoshiro(1234)
    x,y = randn(rng,512),randn(rng,768)
    Y = randn(rng,32,512)
    bench("fresh",()->rankdivergence(x,Y))
    bench("shared",()->rankdivergence(x,y;K=32))
    bench("soft",()->soft_rankdivergence(x,y;K=32,blocksize=128))
end
run()
