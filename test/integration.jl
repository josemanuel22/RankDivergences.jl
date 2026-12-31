using Test, RankDivergences, Random, LinearAlgebra
import Zygote, ForwardDiff
include("../examples/training.jl")

@testset "Automatic differentiation and training" begin
    u = [0.,0.22,0.5,0.91,1.]
    for K in (1,8,64)
        w = cos.(0:K)
        g(v) = dot(w,bernstein_histogram(v,K))
        a = only(Zygote.gradient(g,u))
        @test a ≈ ForwardDiff.gradient(g,u) atol=1e-10
        h = 1e-8
        @test a[1] ≈ (g(u+[h,0,0,0,0])-g(u))/h atol=1e-5
        @test a[end] ≈ (g(u)-g(u-[0,0,0,0,h]))/h atol=1e-5
    end
    x = [-0.5,0.2,0.6,1.]
    y = [-1.,0.1,0.9]
    l(a,b) = soft_rankdivergence(a,b; tau=0.25,K=6)
    gx,gy = Zygote.gradient(l,x,y)
    @test gx ≈ ForwardDiff.gradient(t->l(t,y),x)
    @test gy ≈ ForwardDiff.gradient(t->l(x,t),y)
    @test abs(sum(gx)+sum(gy)) < 1e-10
    @test gx ≈ only(Zygote.gradient(t->soft_rankdivergence(t,y; tau=0.25,K=6,blocksize=2),x))
    A = directions(Xoshiro(2),2,3)
    s(t) = sliced_rankdivergence(reshape(t,2,:),[1. 2; 3 0],A;K=4,tau=0.5)
    @test only(Zygote.gradient(s,x)) ≈ ForwardDiff.gradient(s,x)
    b,a,i,f = demo()
    @test a < b
    @test f < i
end
