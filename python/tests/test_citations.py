"""Result-level method provenance through the Python surface.

A backdoor AIPW outcome names the records of the route it executed (``identify.backdoor``,
``estimate.aipw``) with their documented deviations, and a study's bibliography lists each
source once. A loaded artifact gives the provenance its producer exported. The record table and
the de-duplication are the Rust implementation's; the Rust route test is
``crates/antecedent/tests/aipw_ate_route_evidence.rs``.
"""

from __future__ import annotations

import antecedent as ant
import numpy as np
from antecedent import decision
from antecedent.citations import bibliography, capability_provenance, method_provenance
from antecedent.estimators import Aipw
from antecedent.joint_distribution import ScientificQuantity
from antecedent.outcomes import require_success

QUERY = ant.AverageEffect("t", "y")
GRAPH = [("z", "t"), ("z", "y"), ("t", "y")]


def confounded(seed: int = 5, n: int = 300) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(float)
    return {"z": z, "t": t, "y": 2.0 * t + z + rng.normal(size=n)}


def test_aipw_outcome_cites_the_executed_route() -> None:
    outcome = ant.analyze(confounded(), graph=GRAPH, query=QUERY, estimator=Aipw(bootstrap=0))
    provenance = outcome.method_provenance
    assert provenance.unlinked == ()
    assert [record.id for record in provenance.records] == ["identify.backdoor", "estimate.aipw"]
    aipw = provenance.record("estimate.aipw")
    assert aipw is not None
    assert aipw.cited_for == (("estimator", "aipw"),)
    assert len(aipw.digest) == 64
    assert any(text.startswith("no cross-fitting on the ATT/ATC") for text in aipw.deviations)
    assert outcome.value.method_provenance == provenance

    citations = outcome.citations()
    dml = next(c for c in citations if c.source.doi == "10.1111/ectj.12097")
    assert dml.source.doi_verified
    assert dml.source.year == 2018
    assert ("estimate.aipw", aipw.digest) in dml.records
    assert any(c.kind == "deviation" and "not inherited" in c.text for c in dml.caveats)
    assert dml.reference.endswith("https://doi.org/10.1111/ectj.12097")


def test_a_loaded_result_carries_the_producers_citations() -> None:
    outcome = ant.analyze(confounded(), graph=GRAPH, query=QUERY, estimator=Aipw(bootstrap=0))
    artifact = outcome.export()
    for loaded in (
        ant.load(artifact, expected=artifact.expectation),
        ant.load(bytes(artifact)),
    ):
        carried = loaded.method_provenance
        assert carried.records == outcome.method_provenance.records
        assert carried.unlinked == ()
        assert loaded.value.method_provenance.records == carried.records
        assert loaded.citations() == outcome.citations()
        assert bibliography(loaded, outcome) == outcome.citations()


def test_bibliography_lists_a_shared_source_once() -> None:
    aipw = method_provenance("backdoor.adjustment", "aipw")
    linear = method_provenance("backdoor.adjustment", "linear.adjustment.ate")
    merged = bibliography([aipw, linear])
    keys = [c.source.doi or c.source.title for c in merged]
    assert len(keys) == len(set(keys))
    assert len(merged) < len(aipw.citations()) + len(linear.citations())


def test_unknown_ids_are_unlinked_and_capabilities_resolve() -> None:
    unknown = method_provenance(estimator="no.such.estimator")
    assert unknown.records == ()
    assert unknown.unlinked == (("estimator", "no.such.estimator"),)
    capability = capability_provenance("propagation_chain.adaptive_live_group_sequential")
    assert capability.unlinked == ()
    assert capability.records[0].id == "propagation_chain.adaptive_live_group_sequential"
    assert capability.records[0].cited_for[0] == (
        "capability",
        "propagation_chain.adaptive_live_group_sequential",
    )


def test_aipw_method_records_follow_the_evidence_into_an_affine_decision() -> None:
    study = ant.analyze(confounded(), graph=GRAPH, query=QUERY, estimator=Aipw(bootstrap=0))
    effect = ScientificQuantity.from_effect(study, outcome_units="units")
    contract = decision.Contract(
        actions=(
            decision.Action("act", (effect,), decision.x(0)),
            decision.Action("wait", (effect,), decision.x(0) * 0.0),
        ),
        utility_units="units",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
    )
    evaluated = contract.evaluate(study)
    result = require_success(evaluated)
    assert result.selected == ("act",)
    assert evaluated.method_provenance == result.method_provenance
    for record in study.method_provenance.records:
        assert result.method_provenance.record(record.id) == record
    assert result.method_provenance.record("propagation_chain.contract_attached_decision") is not None
    assert len(bibliography(study, evaluated)) == len(evaluated.citations())
