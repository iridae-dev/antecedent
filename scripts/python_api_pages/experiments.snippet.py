import antecedent as ant
import numpy as np
from antecedent.experiment import ExperimentDesign, RandomizedEffect
from antecedent.interference import BernoulliAssignment

rng = np.random.default_rng(0)
n = 200
assigned = rng.random(n) < 0.5
data = {
    "revenue": 2.0 * assigned.astype(float) + rng.normal(size=n),
    "assigned": assigned,
    "account_id": np.array([f"account-{i}" for i in range(n)]),
}

# The design says how assignment happened and which columns hold it. Randomization,
# not a graph, identifies the effect.
design = ExperimentDesign(
    BernoulliAssignment(0.5),
    realized_assignment="assigned",
    assignment_units="account_id",
    outcome_units="account_id",
)
result = ant.analyze(data, query=RandomizedEffect("revenue", design))
fit = result.value.randomized_effect
print(fit.effect, fit.interval_95)
assert abs(fit.effect - 2.0) < 1.0
