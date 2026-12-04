"""Estimate an average effect, rerun the same study on new data, and save the result.

The simulated randomized treatment raises the outcome by 2. A second table adds 1 to every
treated outcome, so its effect is 3. The script asserts that the rebound branch moves by
exactly that 1 while the original result stays fixed, and that a saved result loads intact.
Loading recomputes nothing, and the effect is a fixture truth of the simulated mechanism, not
a claim about real data.

Run: ``python examples/python/analysis_workflow.py``. See docs/start/first-analysis.md for
installation and a step-by-step explanation."""

from __future__ import annotations

import json

import antecedent as ant
import numpy as np

rng = np.random.default_rng(17)
z = rng.normal(size=160)
treatment = rng.binomial(1, 0.5, size=160).astype(float)
data = {
    "treatment": treatment,
    "outcome": 2 * treatment + z + rng.normal(size=160),
    "z": z,
}
graph = [("treatment", "outcome"), ("z", "outcome")]
query = ant.AverageEffect("treatment", "outcome")

new_data = {**data, "outcome": data["outcome"] + treatment}

# Estimate the effect, then keep the study: it holds the identified program, so a rebind
# reruns the same question on new rows without identifying again.
result = ant.analyze(
    data,
    graph=graph,
    query=query,
    execution=ant.Execution(seed=19),
    inference=ant.Frequentist(bootstrap=25),
)
study = result.study
branch = ant.rebind(study, data=new_data)
updated = ant.estimate(branch)
report = result.inspect().to_dict()
artifact = result.export()
loaded = ant.load(artifact, expected=artifact.expectation)

print(result)
calibration = result.inspect().calibration
print("Calibration:", calibration.status, calibration.reason)
json.dumps(report, allow_nan=False)

# The default analysis carries refutation reports. Loading checks the artifact is intact and
# keeps the recorded answer. Replay cannot recompute the refutation reports, so it lists them
# as not replayable instead of reporting the result as replayed.
assert loaded.acceptance.status == "loaded"
assert loaded.answer.kind == result.answer.kind
audited = loaded.replay()
assert not audited.acceptance.replayed
assert "dependencies.refutation_replay" in audited.acceptance.not_replayable
assert loaded.value.program_id == result.value.program_id
assert bytes(loaded.export()) == bytes(artifact)

# Without refutation reports the load also keeps the recorded answer. Loading replays nothing;
# loaded.replay() recomputes the published numbers.
plain = ant.analyze(
    data,
    graph=graph,
    query=query,
    execution=ant.Execution(seed=19),
    inference=ant.Frequentist(bootstrap=25),
    refute="none",
)
plain_artifact = plain.export()
plain_loaded = ant.load(plain_artifact, expected=plain_artifact.expectation)
assert plain_loaded.acceptance.recognized
assert plain_loaded.answer.kind == plain.answer.kind
assert plain_loaded.answer.value == plain.answer.value
assert bytes(plain_loaded.export()) == bytes(plain_artifact)

# The branch re-executed the same program on new data; the original result stays fixed.
assert np.isclose(updated.answer.value, result.answer.value + 1)
assert np.isclose(ant.estimate(study).answer.value, result.answer.value)
print("After rebinding:", updated)

# To inspect identification before estimating, prepare the study explicitly.
prepared = ant.prepare(
    data,
    graph=graph,
    query=query,
    execution=ant.Execution(seed=19),
    inference=ant.Frequentist(bootstrap=25),
)
assert prepared.inspect().identification.available
assert np.isclose(ant.estimate(prepared).answer.value, result.answer.value)
