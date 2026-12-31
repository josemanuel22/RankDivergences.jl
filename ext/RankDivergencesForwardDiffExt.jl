module RankDivergencesForwardDiffExt
import RankDivergences: primal
import ForwardDiff: Dual, value
# Dual comparisons can use partials to break ties at the domain boundary.
primal(x::Dual) = primal(value(x))
end
