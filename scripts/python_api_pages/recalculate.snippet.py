import antecedent as ant
import numpy as np


def sample(seed, shift=0.0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=300) + shift
    t = (rng.random(300) < 1 / (1 + np.exp(-0.5 * z))).astype(float)
    return {"t": t, "y": 1 + 2 * t + z + rng.normal(size=300), "z": z}


study = ant.prepare(
    sample(1),
    graph=[("z", "t"), ("z", "y"), ("t", "y")],
    query=ant.AverageEffect("t", "y"),
    execution=ant.Execution(seed=1),
    inference=ant.Frequentist(bootstrap=0),
    refute=False,
)

# Before refitting, ask whether new data still fit the plan. This changes nothing.
outcome = ant.staleness(study, sample(2, shift=0.35))
report = outcome.value
print(report.recommendation, report.next_attempt)
assert report.recommendation in {"reuse", "refresh", "reidentify", "refuse"}

# Act on the recommendation yourself. rebind keeps the plan and swaps in the new data.
if report.recommendation == "refresh":
    refreshed = ant.estimate(ant.rebind(study, data=sample(2, shift=0.35)))
    print(refreshed.answer.value)

# Selective recalculation reports what each session family keeps current.
from antecedent import recalc

standing = recalc.session_standing("static")
print(standing.calibration.status)
