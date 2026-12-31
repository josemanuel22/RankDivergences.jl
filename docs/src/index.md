# RankDivergences.jl

Estimate rank-based discrepancies between samples and train implicit generators with a smooth rank loss. Julia 1.10+, CPU. The core depends on StatsBase, ChainRulesCore and standard libraries. Flux and Lux are optional.

## Start here

From the unpacked package directory, run

```sh
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project
```

In another Julia environment, use `import Pkg; Pkg.develop(path="/absolute/path/to/RankDivergences.jl")`. For installation directly from GitHub, use:

```julia
import Pkg
Pkg.add(url="https://github.com/josemanuel22/RankDivergences.jl")
```

Registration in Julia General has been requested.

```julia
using RankDivergences, Random

rng = Xoshiro(42)
x = randn(rng, 2000) .+ 0.6   # target sample from μ
Y = randn(rng, 16, 2000)     # fresh K=16 references from ν per observation
q = rankpmf(x, Y)             # q[1] is rank 0
h = rankhistogram(x, Y)       # StatsBase.Histogram, raw counts in h.weights
rankdivergence(x, Y; f=:kl)

y = randn(rng, 1500)          # one shared reference sample
rankdivergence(x, y; K=16, f=:pearson)
soft_rankdivergence(x, y; K=16, tau=0.1, blocksize=128)
```

## Which estimator?

For target X and independent references Y₁,…,Yₖ, count how many Yⱼ are strictly less than X. Under an identical continuous law the population rank is uniform on 0:K by exchangeability. The package computes the plug-in discrepancy of rank probabilities q **relative to uniform**.

```math
D_f(q\Vert U_K)=\frac{1}{K+1}\sum_{r=0}^K f((K+1)q_r).
```

| Input | Meaning | Time for n targets |
| --- | --- | --- |
| `rankpmf(x, Y)` | Raw ranks with K × n reference matrix | O(nK) |
| `rankpmf(x, y; K)` | Binomial mixture conditional on m shared references | O((m+n) log m + nK) |
| `soft_rankdivergence(x,y; K,tau)` | Logistic empirical CDF and Bernstein histogram | O(nm+nK) |

For a shared sample, compute uᵢ as the fraction of references strictly below xᵢ. Then `bernstein_histogram(u,K)` averages Binomial(K,uᵢ) probability vectors. This integrates out independent resampling **with replacement** from the empirical reference law. It differs from counting fresh ranks, and from binning the shared empirical CDF directly. The shared estimator has finite-reference bias. Both plug-in losses can be positive under the null. Neither is a calibrated test or a guaranteed sample-wise lower bound.

Ties contribute zero to strict comparisons. For discrete observations, equality of laws need not give uniform ranks. The soft version replaces the indicator with sigmoid((xᵢ−yⱼ)/tau), assigning ties 1/2. Its limit at ties therefore differs. Exact ranks are invariant under jointly applied strictly increasing transforms. A fixed temperature generally breaks that invariance.

## Divergence choices

`uniform_divergence(q; f=...)` accepts a scalar convex callable with f(1)=0 or one of the following symbols. Logs are natural.

| Symbol | Convention |
| --- | --- |
| `:pearson` (default) | Pearson χ² |
| `:kl` | KL(q ‖ U), with 0 log 0 = 0 |
| `:hellinger` | Squared Hellinger, half the squared distance between square roots |
| `:tv` | Total variation, half the L¹ distance |
| `:js` | Equally weighted Jensen–Shannon divergence |

For example, `uniform_divergence(q; f=t -> abs2(t-1))` reproduces Pearson. The caller is responsible for convexity and boundary values. Prefer Pearson for gradient-based training. Hellinger, JS and KL can have singular derivatives at zero and TV has a kink.

## Multivariate samples

Samples are columns. Each direction is normalized, and each projected discrepancy is computed separately before taking the mean. Reuse A across calls for deterministic comparisons.

```julia
using Random, RankDivergences
rng = Xoshiro(42)
X, Y = randn(rng, 5, 400), randn(rng, 5, 320)
A = directions(rng, 5, 32)
sliced_rankdivergence(X, Y, A; K=16, f=:js)
sliced_rankdivergence(X, Y, A; K=8, tau=0.15)
```

## Training and verification

Run the following from the package root. The first command adds the unpacked package to the optional example environment.

```sh
julia --project=examples -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=examples examples/training.jl
julia --project=examples test/integration.jl
julia --project benchmark/run.jl
```

The example trains two scalar affine generators with Adam on fixed samples. It uses Flux and Lux with Zygote. The integration suite compares reverse-mode gradients against ForwardDiff and checks endpoint derivatives with one-sided differences. The analytical pullback uses the degree K−1 Bernstein basis. The forward recurrence starts at the binomial mode to avoid explicit binomial coefficients.

Use `tau=0.1f0` and `directions(rng,d,L; T=Float32)` for Float32 data. Tune the temperature to the data scale. Small temperatures can saturate gradients. Blocking bounds individual comparison matrices, but reverse-mode AD may retain intermediate values from all blocks. Only first-order CPU differentiation was targeted.

## Scientific reference

[Approximating f-Divergences with Rank Statistics](https://arxiv.org/abs/2601.22784), Definition 2.2 and equations (7)–(8). This package implements the rank discrepancy and smooth histogram. The proximal refinement algorithm and full paper experiments are outside this release.

## Citation and license

If you use this software, see [CITATION.cff](https://github.com/josemanuel22/RankDivergences.jl/blob/main/CITATION.cff) for citation metadata and cite the scientific reference above when using its methods. The software is distributed under the [MIT license](https://github.com/josemanuel22/RankDivergences.jl/blob/main/LICENSE).
