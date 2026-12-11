from antecedent import joint_law_propagation as jl
from antecedent.outcomes import require_success

# Two estimates drawn from the same rows are not independent. Say so with a covariance.
shared = [
    jl.MomentInput("study_a", "rows-1-500", 0.10),  # id, evidence identity, mean
    jl.MomentInput("study_c", "rows-1-500", 0.20),
]
claim = require_success(
    jl.linear_moments(
        "weighted_sum",
        shared,
        [0.5, 0.5],
        [[0.004, 0.001], [0.001, 0.006]],
        dependence="covariance",
        covariance_id="shared-rows",
    )
)
print(claim.value("mean"), claim.value("variance"))
assert abs(claim.value("mean") - 0.15) < 1e-12
assert claim.label == "point_only"  # no interval is claimed
