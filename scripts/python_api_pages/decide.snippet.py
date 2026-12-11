import antecedent as ant
import numpy as np
from antecedent import decision
from antecedent.joint_distribution import ScientificQuantity

rng = np.random.default_rng(23)
a = rng.normal(size=300)
data = {"a": a, "y": 2.0 * a + rng.normal(scale=0.2, size=300)}

result = ant.analyze(
    data,
    graph=[("a", "y")],
    query=ant.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5]),
    execution=ant.Execution(seed=3),
)

# Each action reads one quantity from the result; the contract scores them.
low = ScientificQuantity.from_response_dose(result, -0.5, outcome_units="mmHg")
high = ScientificQuantity.from_response_dose(result, 0.5, outcome_units="mmHg")
contract = decision.Contract(
    actions=(
        decision.Action("low", inputs=(low,), utility=decision.x(0)),
        decision.Action("high", inputs=(high,), utility=decision.x(0)),
    ),
    utility_units="mmHg",
    criterion=decision.Criterion.expected_utility(),
    target_population="target",
)

decided = contract.evaluate(result)
print(decided.value.selected)
assert decided.value.selected == ("high",)  # E[Y | do(a=0.5)] is about +1
