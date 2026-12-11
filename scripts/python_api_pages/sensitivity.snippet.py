from antecedent import msm_sensitivity
from antecedent.msm_sensitivity import MsmStratum, OutcomeLaw

# Two strata of a binary treatment: mass, P(T=1), and the treated and control outcome laws.
strata = [
    MsmStratum(0.5, 0.50, OutcomeLaw.binary(0.8), OutcomeLaw.binary(0.4)),
    MsmStratum(0.5, 0.25, OutcomeLaw.binary(0.5), OutcomeLaw.binary(0.3)),
]

# How far can the effect move if unmeasured confounding shifts the odds of treatment
# by at most a factor of 3?
result = msm_sensitivity.msm_ate_sensitivity(strata, 3.0, decision_threshold=0.0)
print(result.explain())

assert abs(result.identified - 0.3) < 1e-12  # the value with no unmeasured confounding
low, high = result.assumption_range(2.0)
assert low < result.identified < high
