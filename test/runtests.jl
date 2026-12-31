using Test, RankDivergences, Random, LinearAlgebra, Statistics, StatsBase

@testset "RankDivergences" begin
    @testset "fresh K by n batches" begin
        x = [0.,1.,2.,3.]
        Y = [0. 0 0 1; 0 1 1 1]
        @test comparison_ranks(x,Y) == [0,1,2,2]
        h = rankhistogram(x,Y)
        @test h isa Histogram
        @test h.weights == [1,1,2]
        @test rankpmf(x,Y) == [0.25,0.25,0.5]
        @test rankdivergence(x,Y) ≈ 1/8
        @test rankpmf(exp.(x),exp.(Y)) == rankpmf(x,Y)
        rng = Xoshiro(21)
        n = 50000
        q = rankpmf(rand(rng,n),rand(rng,5,n))
        @test maximum(abs.(q .- 1/6)) < 0.01
    end
    @testset "uniform divergence conventions" begin
        for f in (:pearson,:kl,:tv,:hellinger,:js)
            @test uniform_divergence(fill(0.25,4);f) ≈ 0
        end
        q = [0.,1.]
        @test uniform_divergence(q; f=:kl) ≈ log(2)
        @test uniform_divergence(q; f=:tv) == 0.5
        @test uniform_divergence(q; f=:hellinger) ≈ 1-1/sqrt(2)
        @test uniform_divergence(q; f=:js) ≈ 0.75*log(4/3)
        @test uniform_divergence(q; f=t->(t-1)^4) == 1
    end
    @testset "binomial mixture" begin
        for K in (1,2,7,32), t in (0.,0.01,0.3,0.5,0.95,1.)
            expected = [binomial(K,j)*t^j*(1-t)^(K-j) for j in 0:K]
            @test bernstein_histogram([t],K) ≈ expected
        end
        for T in (Float32,Float64), K in (64,512,2048)
            u = T[0,0.001,0.4,0.99,1]
            q = bernstein_histogram(u,K)
            @test eltype(q) == T
            @test all(>=(0), q)
            @test sum(q) ≈ one(T)
            @test dot(0:K,q)/K ≈ mean(u)
        end
        x,y = [0.,1.,2.],[0.,1.]
        @test rankpmf(x,y; K=2) ≈ [5,2,5]/12
        @test rankpmf(x,y; K=3) ≈ rankpmf(exp.(x),exp.(y); K=3)
        @test rankpmf([0.],[-0.]; K=1) == [1,0]
        @test soft_rankdivergence(x,y; tau=0.1) ≈ soft_rankdivergence(x,y; tau=0.1,blocksize=2)
        @test soft_rankdivergence(x.+0.2,y; tau=1e-4) ≈ rankdivergence(x.+0.2,y; K=16)
    end
    @testset "slicing" begin
        X = [1. 2 3; 4 5 6]
        Y = [1. 3; 0 2]
        A = directions(Xoshiro(1),2,8)
        @test A == directions(Xoshiro(1),2,8)
        @test all(t->norm(t)≈1,eachcol(A))
        @test sliced_rankdivergence(X,Y,[1. 0;0 2];K=4) ≈
            mean(rankdivergence(X[i,:],Y[i,:];K=4) for i in 1:2)
        @test sliced_rankdivergence(X,Y,A;tau=0.2) ≈ sliced_rankdivergence(X,Y,3A;tau=0.2)
    end
    @testset "invalid inputs" begin
        @test_throws DimensionMismatch comparison_ranks([1],ones(2,2))
        @test_throws ArgumentError rankpmf([1],Float64[];K=1)
        @test_throws ArgumentError rankpmf([NaN],[1];K=1)
        @test_throws ArgumentError bernstein_histogram([0.1],0)
        @test_throws ArgumentError bernstein_histogram([-0.1],2)
        @test_throws ArgumentError uniform_divergence([1.,1.])
        @test_throws ArgumentError uniform_divergence([1.];f=:unknown)
        @test_throws ArgumentError soft_rankdivergence([1],[1];tau=0)
        @test_throws ArgumentError sliced_rankdivergence(ones(2,2),ones(2,2),zeros(2,1))
    end
end
