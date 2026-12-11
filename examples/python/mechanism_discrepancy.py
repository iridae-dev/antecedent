"""Has the mechanism of a node changed between a source study and a target population?

``diagnose_mechanism_discrepancy`` is a Wald test that ``E[V | parents]`` is one linear mechanism
in both populations, given comparable measurements. A rejection says the mechanism of the node
is not invariant (so a selection node on it cannot be excluded). A non-rejection never certifies
invariance: the result states the smallest differences it could have detected.

Data: four hand-made rows with one parent ``x``, no simulation. The source fits ``[1.3, 0.8]``; a
target equal to the source plus ``0.5 + 0.5 x`` gives ``W = 25 / 6`` on 2 degrees of freedom and
``p = exp(-25 / 12)``, which the script asserts along with the non-rejection at 0.05. A target
shifted by ``5 x`` is rejected, and an exported result is recomputed only under its own identity.

Run: ``python examples/python/mechanism_discrepancy.py``."""

from __future__ import annotations

import math

from antecedent import mechanism_discrepancy as md

X = [0.0, 1.0, 2.0, 3.0]
SOURCE_Y = [1.0, 3.0, 2.0, 4.0]
SHIFTED_Y = [1.5, 4.0, 3.5, 6.0]  # SOURCE_Y + 0.5 + 0.5 x
LARGE_SHIFT_Y = [1.0, 8.0, 12.0, 19.0]  # SOURCE_Y + 5 x

# Both populations declare the same node, units, parents and protocol: comparability is stated,
# never inferred.
protocol = md.MeasurementProtocol("V", "mg", parents=[("x", "cm")], protocol_id="protocol-1")


def sample(label: str, y: list[float]) -> md.Sample:
    return md.Sample.from_rows(label, [(yi, {"x": xi}) for yi, xi in zip(y, X, strict=True)])


source = sample("source", SOURCE_Y)

small = md.diagnose_mechanism_discrepancy(
    source=source, target=sample("target", SHIFTED_Y), protocol=protocol
)
print(small.explain())
assert math.isclose(small.statistic, 25.0 / 6.0, abs_tol=1e-9)
assert small.degrees_of_freedom == 2
assert math.isclose(small.p_value, math.exp(-25.0 / 12.0), abs_tol=1e-9)
# p = exp(-25/12) is about 0.12: not rejected at 0.05. With four rows the test has little power,
# so the result reports the smallest differences it could have detected instead of certifying
# invariance.
assert small.conclusion == "not_rejected"
assert small.non_rejection_certifies_invariance is False
assert set(small.minimal_detectable_differences) == {"(intercept)", "x"}
# The result keeps the declared protocol; `measurement` is what the measurement records say about
# the diagnostic itself.
assert small.protocol == protocol
assert small.measurement.unit == "capability:propagation_chain.mechanism_discrepancy_diagnostic"

# A rejection bears on transport: the node's mechanism differs, so a selection node on it cannot
# be excluded.
large = md.diagnose_mechanism_discrepancy(
    source=source, target=sample("target", LARGE_SHIFT_Y), protocol=protocol
)
print(large.explain())
assert large.rejected
assert large.informs_selection_on == ("V",)

# The result is a durable artifact; a consumer that retained its identity recomputes it and
# refuses a different one.
again = md.MechanismDiscrepancyResult.consume(small.export(), expected_identity=small.identity)
assert again.statistic == small.statistic
try:
    md.MechanismDiscrepancyResult.consume(large.export(), expected_identity=small.identity)
except md.MechanismDiscrepancyRefusal as refusal:
    assert refusal.detail == "mechanism_discrepancy.wrong_contract"
else:
    raise AssertionError("a different result must not consume under the retained identity")
