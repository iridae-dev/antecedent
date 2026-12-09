"""The lifecycle of a composition's mechanisms through the Python facade.

Hand-computed oracles, none read from native code:

* ``X ~ N(0, 1)`` and ``Y = s X + N(0, 1)`` so the contrast ``E[Y | do(X=1)] - E[Y | do(X=0)]``
  is the slope ``s`` of the live ``Y`` mechanism.
* A stack of the slopes ``+1`` and ``-1`` on three held-out units at ``X = 1`` with ``y = (1, -1,
  1)``: the density of ``y`` under the positive slope is ``u = phi(0)`` for two units and
  ``v = phi(2)`` for one, and the other way round under the negative slope. Maximizing the mean
  log score ``2 ln(w u + (1-w) v) + ln(w v + (1-w) u)`` gives ``w = (2u - v) / (3 (u - v))``.
* Partial pooling of the slope estimates ``0.5`` (variance ``0.01``) and ``0.9`` (variance
  ``0.04``) with a stated between-context variance ``tau^2 = 0.04``: each context keeps the
  weight ``tau^2 / (tau^2 + variance)`` on its own estimate (``0.8`` and ``0.5``) and the rest on
  the precision-weighted common mean ``(20 * 0.5 + 12.5 * 0.9) / 32.5``; the intercepts
  (``0.2`` and ``0.6``, same variances) pool the same way.
* Ledger overlap is a count of shared rows: ranges ``[0, 100)`` and ``[100, 200)`` share nothing,
  ``[200, 300)`` is the held-out set, and ``[250, 350)`` shares ``50`` rows with it.

Tolerances are the floating-point round-off of the closed forms (``1e-9``) except the stacking
weight, which is the optimum of an iterative fit and is checked to ``1e-5``.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import decision
from antecedent import evidence_ledger as el
from antecedent import mechanism_composition as mc
from antecedent import mechanism_revision as mr
from antecedent.errors import (
    CausalSerializationError,
    CausalTypeError,
    CausalUnsupportedError,
    CausalValueError,
)
from antecedent.execution import Execution
from antecedent.joint_distribution import (
    DistributionIdentity,
    JointDistributionArtifact,
    ScientificQuantity,
)
from antecedent.outcomes import require_success

from _refusal import assert_registered_refusal

DETAIL = reason_details.mechanism_revision
TOL = 1e-9


# --------------------------------------------------------------------------- fixtures


def quantity(variable: str, population: str = "pop") -> mc.Quantity:
    return mc.Quantity(
        variable,
        units="u",
        population_id=population,
        role="treatment" if variable == "X" else "outcome",
    )


def diagonal(variance: float) -> mc.MechanismUncertainty:
    return mc.MechanismUncertainty(
        parameters=(mc.ParameterTerm.intercept(), mc.ParameterTerm.coefficient("X")),
        covariance=(variance, 0.0, 0.0, variance),
    )


def mechanism(
    variable: str,
    evidence: str,
    *,
    intercept: float = 0.0,
    slope: float | None = None,
    artifact: str | None = None,
    population: str = "pop",
    variance: float | None = None,
) -> mc.Mechanism:
    parents = () if slope is None else ("X",)
    return mc.Mechanism.declared_linear(
        mc.MechanismDeclaration(
            output=quantity(variable, population),
            parents=tuple(quantity(p, population) for p in parents),
            artifact_id=artifact or f"fit:{variable}",
            evidence_id=evidence,
        ),
        intercept=intercept,
        sigma=1.0,
        coefficients={} if slope is None else {"X": slope},
        uncertainty=None if variance is None else diagonal(variance),
    )


def refit_of(slope: float, evidence: str, artifact: str, intercept: float = 0.0):
    return mc.MechanismRefit.declared_linear(
        "Y",
        intercept=intercept,
        sigma=1.0,
        coefficients={"X": slope},
        artifact_id=artifact,
        evidence_id=evidence,
    )


class Evidence:
    """A ledger with the sources the tests use, and their identities."""

    def __init__(self) -> None:
        self.ledger = el.EvidenceLedger()
        self.fit0 = self.add("fit rows", 0, 100)
        self.fit1 = self.add("second population rows", 100, 200)
        self.valid = self.add("held-out rows", 200, 300)
        self.fit_x = self.add("rows the root mechanism was fitted on", 400, 500)
        self.overlap_valid = self.add("rows overlapping the held-out rows", 250, 350)
        self.overlap_fit = self.add("rows overlapping both fits", 50, 150)

    def add(self, label: str, start: int, stop: int) -> str:
        return self.ledger.add_source(
            el.SourceDeclaration(
                label, "observation_set", observations=el.rows("unit", range(start, stop))
            )
        )


def compose(mechanisms) -> mc.PreparedMechanismComposition:
    return mc.compose_mechanisms(
        mechanisms,
        target_population_id="pop",
        dependence=mc.Dependence.independent_by_design("estimated from disjoint evidence"),
        admit_declared_mechanisms=True,
    )


def start(
    evidence: Evidence, slope: float = 1.0, y_variance: float | None = None
) -> mr.MechanismRevisionSession:
    return mr.introduce(
        compose(
            [
                mechanism("X", evidence.fit_x),
                mechanism("Y", evidence.fit0, slope=slope, variance=y_variance),
            ]
        )
    )


def refusal_of(call) -> mr.MechanismRevisionRefusal:
    with pytest.raises(mr.MechanismRevisionRefusal) as caught:
        require_success(call())
    error = caught.value
    assert isinstance(error, CausalUnsupportedError)
    assert_registered_refusal(error)
    return error


SLOPE = mc.MeanContrast.ate("Y", "X", 1.0, 0.0)
AT_ONE = mc.MeanContrast.mean_at("Y", {"X": 1.0})


def slope(composition: mc.PreparedMechanismComposition) -> float:
    return require_success(composition.mean_contrast(SLOPE))


def slope_of(session: mr.MechanismRevisionSession) -> float:
    return slope(session.composition())


def phi(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------- revision


def test_a_refit_keeps_the_derivation_and_matches_the_existing_refresh():
    evidence = Evidence()
    composition = compose(
        [mechanism("X", evidence.fit_x), mechanism("Y", evidence.fit0, slope=1.0)]
    )
    refit = refit_of(1.5, evidence.fit1, "fit:Y:2", intercept=0.2)
    direct = slope(composition.refresh_mechanisms([refit]))

    session = mr.introduce(composition)
    assert len(session.lineage) == 2
    before = session.lineage.identity
    report = session.refit([refit], ledger=evidence.ledger)

    outcome = report.outcomes[0]
    assert outcome.statistical_realization_only
    assert outcome.classes == ("statistical_realization",)
    assert not outcome.requires_reidentification
    assert report.derivation_reusable and report.settled and not report.refusals
    # The numbers are those of the existing refresh path, and the slope is the refit one.
    assert slope_of(session) == pytest.approx(direct, abs=TOL)
    assert slope_of(session) == pytest.approx(1.5, abs=TOL)
    assert len(session.lineage) == 3
    assert session.lineage.identity != before
    new = session.lineage.version(report.versions[0])
    assert (new.operation, new.status, new.variable) == ("refit", "live", "Y")
    assert session.version_of("Y") == report.versions[0]


def test_a_specialization_for_another_population_asks_for_the_derivation_again():
    evidence = Evidence()
    session = start(evidence)
    context = mr.RevisionContext("pop_b")
    specialized = mechanism(
        "Y", evidence.fit1, slope=0.5, artifact="fit:Y:pop_b", population="pop_b"
    )
    before = session.lineage.identity

    # Asking to reuse the derivation across populations is refused with the obligation named,
    # and the refusal leaves the session as it was.
    error = refusal_of(
        lambda: _raise_through(
            session.specialize, "Y", context, specialized, require_derivation_reuse=True
        )
    )
    assert DETAIL.REUSE_MECHANISM_CONTEXT_CHANGED in error.details
    assert session.lineage.identity == before

    report = session.specialize("Y", context, specialized)
    outcome = report.outcomes[0]
    assert "population" in outcome.classes
    assert outcome.requires_reidentification and not outcome.reusable
    assert any(issue["kind"] == "open_identification" for issue in outcome.unresolved)
    assert not report.derivation_reusable and not report.settled and report.refusals
    # The specialization is recorded, and the target composition is unchanged.
    specialization = session.lineage.version(report.versions[0])
    assert (specialization.operation, specialization.population_id) == ("specialize", "pop_b")
    assert slope_of(session) == pytest.approx(1.0, abs=TOL)


def _raise_through(method, *args, **kwargs):
    """A call that raises as an outcome, so ``refusal_of`` reads both styles."""
    from antecedent.outcomes import capture_outcome

    return capture_outcome(method, *args, **kwargs)


def test_the_mechanism_of_a_version_is_the_mechanism_it_was_made_from():
    evidence = Evidence()
    session = start(evidence, slope=2.0)
    version = session.version_of("Y")
    recovered = session.mechanism(version)
    assert recovered.variable == "Y"
    assert dict(recovered.source["coefficients"]) == {"X": 2.0}
    assert recovered.declaration.evidence_id == evidence.fit0
    with pytest.raises(CausalValueError):
        session.mechanism("0" * 64)
    # The recovered mechanism composes to the same slope.
    again = compose([mechanism("X", evidence.fit_x), recovered])
    assert slope(again) == pytest.approx(2.0, abs=TOL)


def test_an_alternative_supersedes_the_current_version():
    evidence = Evidence()
    session = start(evidence)
    first = session.version_of("Y")
    added = session.add_alternative(
        "Y", mechanism("Y", evidence.fit1, slope=-1.0, artifact="fit:Y:negative")
    )
    second = added.versions[0]
    assert len(session.lineage.live("Y")) == 2
    # An alternative is kept beside the current version; it does not enter the composition.
    assert session.version_of("Y") == first
    assert slope_of(session) == pytest.approx(1.0, abs=TOL)

    session.supersede(first, second)
    assert session.version_of("Y") == second
    assert slope_of(session) == pytest.approx(-1.0, abs=TOL)
    assert session.lineage.version(first).status == "superseded"

    session.retire(second)
    assert session.lineage.version(second).status == "retired"
    with pytest.raises(mr.MechanismRevisionRefusal):
        session.composition()


def test_two_live_versions_merge_into_one():
    evidence = Evidence()
    session = start(evidence)
    first = session.version_of("Y")
    second = session.add_alternative(
        "Y", mechanism("Y", evidence.fit1, slope=-1.0, artifact="fit:Y:negative")
    ).versions[0]
    merged = session.merge(
        [first, second], mechanism("Y", evidence.fit0, slope=0.25, artifact="fit:Y:merged")
    )
    assert slope_of(session) == pytest.approx(0.25, abs=TOL)
    assert session.lineage.live("Y") == (session.lineage.version(merged.versions[0]),)
    assert session.lineage.version(merged.versions[0]).parents == tuple(sorted((first, second)))
    with pytest.raises(CausalTypeError):
        session.revalidate(object(), [], ledger=evidence.ledger)  # type: ignore[arg-type]


def test_a_refused_revision_changes_nothing():
    evidence = Evidence()
    session = start(evidence)
    before = (session.lineage.identity, slope_of(session))
    unknown = "f" * 64
    with pytest.raises(mr.MechanismRevisionRefusal) as caught:
        session.retire(unknown)
    assert caught.value.details
    assert (session.lineage.identity, slope_of(session)) == before
    with pytest.raises(CausalValueError):
        mr.EvidenceMembership("holdout", ())
    with pytest.raises(CausalTypeError):
        mr.introduce(object())  # type: ignore[arg-type]


# --------------------------------------------------------------------------- stacking


def stack_fixture(evidence: Evidence):
    session = start(evidence, y_variance=0.01)
    current = session.version_of("Y")
    added = session.add_alternative(
        "Y",
        mechanism("Y", evidence.fit1, slope=-1.0, artifact="fit:Y:negative", variance=0.01),
    )
    alternative = added.versions[0]
    candidates = [
        mr.StackCandidate("positive", session.composition(), current),
        mr.StackCandidate("negative", session.composition_with([alternative]), alternative),
    ]
    return session, candidates, (current, alternative)


ROWS = mr.StackValidation.gaussian({"X": [1.0, 1.0, 1.0], "Y": [1.0, -1.0, 1.0]})


def memberships(evidence: Evidence, validation=None, fit=None):
    return [
        mr.EvidenceMembership("fit", fit or [evidence.fit0, evidence.fit1]),
        mr.EvidenceMembership("validation", validation or [evidence.valid]),
    ]


def test_a_stack_on_held_out_rows_weights_the_alternatives():
    evidence = Evidence()
    session, candidates, _ = stack_fixture(evidence)
    stacked = session.stack(
        candidates,
        ROWS,
        memberships=memberships(evidence),
        ledger=evidence.ledger,
        replicates=200,
    )
    u, v = phi(0.0), phi(2.0)
    expected = (2 * u - v) / (3 * (u - v))
    weights = stacked.weights
    assert stacked.labels == ("positive", "negative")
    assert weights.weights[0] == pytest.approx(expected, abs=1e-5)
    assert sum(weights.weights) == pytest.approx(1.0, abs=TOL)
    assert weights.of("negative") == pytest.approx(1.0 - expected, abs=1e-5)
    assert weights.converged
    assert weights.bootstrap is not None and weights.bootstrap["replicates"] == 200
    assert not stacked.memberships.unresolved

    mixture = require_success(stacked.mixture_mean_contrast(AT_ONE))
    assert mixture == pytest.approx(weights.weights[0] - weights.weights[1], abs=TOL)
    components = require_success(stacked.outcome_mixture("Y", {"X": 1.0}))
    assert components.mean == pytest.approx(mixture, abs=TOL)
    assert sorted(c["mean"] for c in components.components) == [-1.0, 1.0]
    lower, upper = require_success(stacked.outcome_interval("Y", {"X": 1.0}, level=0.9))
    assert lower < mixture < upper
    uncertainty = require_success(stacked.mean_contrast_uncertainty(AT_ONE))
    assert uncertainty.point == pytest.approx(mixture, abs=TOL)
    assert uncertainty.variance == pytest.approx(
        uncertainty.within_variance + uncertainty.weight_variance, abs=TOL
    )
    assert uncertainty.weight_variance > 0.0
    table = require_success(stacked.sample({"X": 1.0}, n_rows=50))
    assert set(table) == {"X", "Y"} and len(table["Y"]) == 50
    assert np.all(table["X"] == 1.0)


def test_stacking_validation_evidence_must_be_independent_of_the_fit():
    evidence = Evidence()
    session, candidates, _ = stack_fixture(evidence)

    def stack(**kwargs):
        return session.stack(candidates, ROWS, ledger=evidence.ledger, replicates=0, **kwargs)

    error = refusal_of(
        lambda: _raise_through(
            stack, memberships=memberships(evidence, fit=[evidence.overlap_valid])
        )
    )
    assert DETAIL.MEMBERSHIP_VALIDATION_OVERLAPS_FIT in error.details
    error = refusal_of(
        lambda: _raise_through(stack, memberships=[mr.EvidenceMembership("fit", [evidence.fit0])])
    )
    assert DETAIL.MEMBERSHIP_VALIDATION_MISSING in error.details
    # Validation is never allowed to overlap another role, even when reuse is declared.
    error = refusal_of(
        lambda: _raise_through(
            stack,
            memberships=[
                mr.EvidenceMembership("fit", [evidence.overlap_valid], declared_reuse=True),
                mr.EvidenceMembership("validation", [evidence.valid], declared_reuse=True),
            ],
        )
    )
    assert DETAIL.MEMBERSHIP_VALIDATION_OVERLAPS_FIT in error.details
    with pytest.raises(CausalTypeError):
        session.stack(
            [object()],
            ROWS,
            memberships=[],
            ledger=evidence.ledger,  # type: ignore[list-item]
        )


def _quantity(variable: str, regime: str) -> ScientificQuantity:
    return ScientificQuantity(
        variable_id=variable,
        variable_name=variable,
        role="outcome",
        units="u",
        population_id="target",
        regime_id=regime,
        horizon=0,
        functional_id="outcome",
    )


COLUMNS = (_quantity("a", "do(a=1)"), _quantity("b", "do(a=0)"))


def _law(a: float, b: float) -> JointDistributionArtifact:
    identity = DistributionIdentity(
        semantic="interventional_predictive",
        quantities=COLUMNS,
        alignment="joint",
        source_id="structure",
        provider_id="exact-law",
        rng_id="deterministic_exact",
        snapshot_id="enumeration",
        causal_contract_id="checked",
    )
    return JointDistributionArtifact(
        identity, np.array([[a, b], [a, b]], dtype=np.float64), calibration="exact"
    )


def _contract() -> decision.Contract:
    return decision.Contract(
        actions=(
            decision.Action("A", inputs=(COLUMNS[0],), utility=decision.x(0)),
            decision.Action("B", inputs=(COLUMNS[1],), utility=decision.x(0)),
        ),
        utility_units="u",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
        structural_policy="bayes_over_structures",
    )


def test_the_stacking_weights_are_the_probabilities_of_a_decision_over_the_structures():
    evidence = Evidence()
    session, candidates, _ = stack_fixture(evidence)
    stacked = session.stack(
        candidates, ROWS, memberships=memberships(evidence), ledger=evidence.ledger, replicates=0
    )
    w = stacked.weights.weights[0]
    result = require_success(stacked.decide(_contract(), [_law(5.0, 3.0), _law(1.0, 4.0)]))
    by_action = {a["id"]: a for a in result.actions}
    assert by_action["A"]["weighted_value"] == pytest.approx(5.0 * w + 1.0 * (1.0 - w), abs=TOL)
    assert by_action["B"]["weighted_value"] == pytest.approx(3.0 * w + 4.0 * (1.0 - w), abs=TOL)
    assert [a["probability"] for a in result.atoms] == pytest.approx([w, 1.0 - w], abs=TOL)
    assert result.verdict["kind"] == "bayes_choice" and result.verdict["action"] == "A"

    with pytest.raises(CausalValueError):
        require_success(stacked.decide(_contract(), [_law(5.0, 3.0)]))  # one entry per candidate


def test_a_stack_seals_into_an_artifact_that_replays_to_the_same_weights():
    evidence = Evidence()
    session, candidates, _ = stack_fixture(evidence)
    stacked = session.stack(
        candidates, ROWS, memberships=memberships(evidence), ledger=evidence.ledger, replicates=64
    )
    exported = stacked.export(mr.StackedQuery.mixture_mean_contrast(AT_ONE))
    digest = exported.metadata["premises_digest"]
    consumed = require_success(
        mr.consume_mechanism_revision_artifact(bytes(exported), digest, ledger=evidence.ledger)
    )
    assert consumed.premises_digest == digest
    assert consumed.payload["kind"] == "stacked"
    assert tuple(consumed.payload["weights"]) == stacked.weights.weights
    assert _leaf(consumed.payload["result"], "point") == require_success(
        stacked.mixture_mean_contrast(AT_ONE)
    )
    assert consumed.lineage.identity == session.lineage.identity
    assert {m["role"] for m in consumed.memberships} == {"fit", "validation"}

    # A digest the consumer holds independently refuses a different premise.
    error = refusal_of(
        lambda: mr.consume_mechanism_revision_artifact(
            bytes(exported), "0" * 64, ledger=evidence.ledger
        )
    )
    assert DETAIL.ARTIFACT_PREMISES_MISMATCH in error.details
    # Corrupt bytes are refused, not read.
    corrupt = bytearray(bytes(exported))
    corrupt[len(corrupt) // 2] ^= 0xFF
    with pytest.raises((mr.MechanismRevisionRefusal, CausalSerializationError)):
        require_success(mr.consume_mechanism_revision_artifact(bytes(corrupt)))


def _leaf(value, key):
    """The entry named ``key`` of a stored result, wherever the result nests it."""
    if isinstance(value, dict) or hasattr(value, "items"):
        for name, item in value.items():
            if name == key:
                return item
            found = _leaf(item, key)
            if found is not None:
                return found
    return None


def test_every_stacked_query_has_a_sealed_form():
    wire = mr.StackedQuery.mean_contrast_uncertainty(AT_ONE, "declared_independent").to_wire()
    assert wire["mean_contrast_uncertainty"]["dependence"] == "declared_independent_candidates"
    assert set(mr.StackedQuery.contrast_interval(SLOPE, 0.9).to_wire()) == {"contrast_interval"}
    assert set(mr.StackedQuery.outcome_interval({"X": 1.0}, "Y").to_wire()) == {"outcome_interval"}
    with pytest.raises(CausalValueError):
        mr.StackedQuery.mean_contrast_uncertainty(AT_ONE, "independent")


# --------------------------------------------------------------------------- pooling


def pooling_fixture(evidence: Evidence):
    composition = compose(
        [
            mechanism("X", evidence.fit_x),
            mechanism("Y", evidence.fit0, intercept=0.2, slope=0.5, variance=0.01),
        ]
    )
    session = mr.introduce(composition)
    parent = session.version_of("Y")
    child = session.specialize(
        "Y",
        mr.RevisionContext("pop_b"),
        mechanism(
            "Y",
            evidence.fit1,
            intercept=0.6,
            slope=0.9,
            variance=0.04,
            artifact="fit:Y:pop_b",
            population="pop_b",
        ),
    ).versions[0]
    return session, parent, child


def pooling_request(parent, child, evidence, child_evidence, assumption="regions_are_exchangeable"):
    return mr.PoolingRequest(
        parent=mr.PoolingMember(parent, (evidence.fit0,)),
        children=(mr.PoolingMember(child, (child_evidence,)),),
        exchangeability="parent_and_children",
        tau=mr.TauTreatment.fixed(0.04),
        assumption_id=assumption,
    )


def test_partial_pooling_shrinks_a_specialization_and_composes_again():
    evidence = Evidence()
    session, parent, child = pooling_fixture(evidence)
    pooled = session.pool(
        pooling_request(parent, child, evidence, evidence.fit1), ledger=evidence.ledger
    )
    mu = (20 * 0.5 + 12.5 * 0.9) / 32.5
    mu0 = (20 * 0.2 + 12.5 * 0.6) / 32.5
    expected_parent = 0.8 * 0.5 + 0.2 * mu
    expected_child = 0.5 * 0.9 + 0.5 * mu

    coefficient = next(t for t in pooled.terms if t.target["kind"] == "coefficient")
    assert coefficient.tau_squared == pytest.approx(0.04, abs=TOL)
    assert coefficient.common_mean == pytest.approx(mu, abs=TOL)
    assert coefficient.own_weights == pytest.approx((0.8, 0.5), abs=TOL)

    parent_mechanism = pooled.parent_mechanism()
    assert dict(parent_mechanism.source["coefficients"])["X"] == pytest.approx(
        expected_parent, abs=TOL
    )
    assert parent_mechanism.source["intercept"] == pytest.approx(0.8 * 0.2 + 0.2 * mu0, abs=TOL)
    child_mechanism = pooled.child_mechanism(0)
    assert dict(child_mechanism.source["coefficients"])["X"] == pytest.approx(
        expected_child, abs=TOL
    )
    with pytest.raises(CausalValueError):
        pooled.child_mechanism(1)

    # The pooled parent is the numbers of a mechanism of a new composition.
    recomposed = compose([mechanism("X", evidence.fit_x), parent_mechanism])
    assert slope(recomposed) == pytest.approx(expected_parent, abs=TOL)

    exported = pooled.export()
    consumed = require_success(
        mr.consume_mechanism_revision_artifact(
            bytes(exported), exported.metadata["premises_digest"], ledger=evidence.ledger
        )
    )
    assert consumed.payload["kind"] == "pooling"


def test_pooling_needs_declared_exchangeability_and_disjoint_evidence():
    evidence = Evidence()
    session, parent, child = pooling_fixture(evidence)

    def pool(**kwargs):
        return session.pool(
            pooling_request(parent, child, evidence, **kwargs), ledger=evidence.ledger
        )

    error = refusal_of(lambda: _raise_through(pool, child_evidence=evidence.fit1, assumption=None))
    assert DETAIL.POOLING_EXCHANGEABILITY_UNDECLARED in error.details
    error = refusal_of(lambda: _raise_through(pool, child_evidence=evidence.overlap_fit))
    # Evidence the version was not fitted on is no evidence of its pooling.
    assert DETAIL.POOLING_EVIDENCE_UNBOUND in error.details
    with pytest.raises(CausalValueError):
        mr.PoolingRequest(
            mr.PoolingMember(parent, ()),
            (),
            exchangeability="exchangeable",
            tau=mr.TauTreatment.reml(),
        )


# --------------------------------------------------------------------------- claims


DIGEST = ("1" * 64, "2" * 64, "3" * 64, "4" * 64)


def claims_of(version: str) -> list[mr.Claim]:
    return [
        mr.Claim.model_conditional(
            "effect", identity=DIGEST[0], quantity=DIGEST[1], versions=[version]
        ),
        mr.Claim.graph_identified("graph_effect", identity=DIGEST[2], quantity=DIGEST[3]),
    ]


def test_a_withdrawn_source_withdraws_dependent_claims_and_a_refit_asks_for_recomputation():
    evidence = Evidence()
    session = start(evidence)
    version = session.version_of("Y")
    previous = session.scene(claims_of(version))
    assert previous.keys == ("effect", "graph_effect")

    # Nothing changed: both claims stand.
    same = session.revalidate(previous, claims_of(version), ledger=evidence.ledger)
    assert [c.standing for c in same.claims] == ["still_valid", "still_valid"]
    same.require_valid("effect")

    # The evidence the mechanism was fitted on is withdrawn from the ledger.
    withdrawn = Evidence()
    withdrawn.ledger.revise_source(el.SourceRevision.withdraw(withdrawn.fit0, "retracted"))
    after = session.revalidate(previous, claims_of(version), ledger=withdrawn.ledger)
    assert after.standing("effect").standing == "withdrawn"
    assert any(reason["withdrawal"] for reason in after.standing("effect").reasons)
    assert after.standing("graph_effect").valid
    after.require_valid("graph_effect")
    with pytest.raises(mr.MechanismRevisionRefusal) as caught:
        after.require_valid("effect")
    assert DETAIL.CLAIM_NOT_VALID in caught.value.details

    # A refit supersedes the version the claim rests on: it must be recomputed.
    session.refit([refit_of(2.0, evidence.fit1, "fit:Y:2")])
    refit = session.revalidate(previous, claims_of(version), ledger=evidence.ledger)
    assert refit.standing("effect").standing == "recompute"
    assert refit.standing("graph_effect").valid
    with pytest.raises(CausalValueError):
        refit.standing("missing")


def test_a_stack_names_the_versions_its_claim_rests_on():
    evidence = Evidence()
    session, candidates, (current, alternative) = stack_fixture(evidence)
    stacked = session.stack(
        candidates, ROWS, memberships=memberships(evidence), ledger=evidence.ledger, replicates=0
    )
    claim = stacked.claim("stacked effect", quantity=DIGEST[1])
    assert claim.route == "model_conditional"
    assert set(claim.versions) == {current, alternative}
    # The claim is accepted by a scene like any other.
    assert session.scene([claim]).keys == ("stacked effect",)


def test_the_lineage_is_data():
    evidence = Evidence()
    session = start(evidence)
    lineage = session.lineage
    assert len(lineage) == 2
    assert {v.variable for v in lineage.versions} == {"X", "Y"}
    assert all(v.operation == "introduce" and v.status == "live" for v in lineage.versions)
    assert len(lineage.live("Y")) == 1
    assert lineage.identity == session._handle.lineage_identity()
    with pytest.raises(CausalValueError):
        lineage.version("0" * 64)


# --------------------------------------------------------------------------- value of information

from antecedent import design as dr  # noqa: E402


def _state_quantity(name: str) -> ScientificQuantity:
    return ScientificQuantity(
        variable_id=f"schema:{name}",
        variable_name=name,
        role="outcome",
        units="dimensionless",
        population_id="target",
        regime_id="observational",
        horizon=0,
        functional_id="state",
    )


def _study(prior_id: str, sample_size: int = 1000) -> dr.Candidate:
    return dr.Candidate(
        "survey",
        sample_size,
        dr.GaussianMeanSignal(1.0),
        signal=dr.SignalSpec(
            prior_id=prior_id,
            state=_state_quantity("theta"),
            observation=_state_quantity("signal"),
            evidence_lineage=("snapshot:a",),
            rng_seed=3,
        ),
    )


# Treat (utility = the state) or stay (utility 0).
ACTIONS = (dr.ActionUtility("stay", 0.0, 0.0), dr.ActionUtility("treat", 0.0, 1.0))


def two_structure_stack(first: float, second: float, variance: float | None = None):
    evidence = Evidence()
    session = mr.introduce(
        compose(
            [
                mechanism("X", evidence.fit_x),
                mechanism("Y", evidence.fit0, slope=first, variance=variance),
            ]
        )
    )
    current = session.version_of("Y")
    alternative = session.add_alternative(
        "Y",
        mechanism(
            "Y", evidence.fit1, slope=second, artifact="fit:Y:alternative", variance=variance
        ),
    ).versions[0]
    candidates = [
        mr.StackCandidate("first", session.composition(), current),
        mr.StackCandidate("second", session.composition_with([alternative]), alternative),
    ]
    stacked = session.stack(
        candidates, ROWS, memberships=memberships(evidence), ledger=evidence.ledger, replicates=64
    )
    return stacked


def belief(stacked, state=None, **kwargs):
    state = state or mr.DecisionState.mean_contrast(AT_ONE)
    return require_success(stacked.decision_prior(state, **kwargs))


def voi(prior, sample_size: int = 1000):
    """The design engine's value of one study over the stack's belief."""
    decision_ = dr.DesignDecision(
        contract="contract-treat",
        actions=ACTIONS,
        prior=dr.StatePrior.from_stack(prior),
        utility_units="utility",
        state=_state_quantity("theta"),
    )
    return dr.evsi(decision_, _study(prior.identity, sample_size))


def test_structures_that_agree_on_the_action_have_no_value_of_information():
    stacked = two_structure_stack(1.0, 2.0)
    prior = belief(stacked)
    value = voi(prior)
    assert prior.labels == ("first", "second")
    assert prior.weights == pytest.approx(stacked.weights.weights, abs=TOL)
    assert prior.states == ((1.0,), (2.0,))
    assert value.evpi == pytest.approx(0.0, abs=TOL)
    assert value.evsi == pytest.approx(0.0, abs=TOL)


def test_structures_that_disagree_have_the_closed_form_perfect_information_value():
    stacked = two_structure_stack(1.0, -1.0)
    w = stacked.weights.weights[0]
    prior = belief(stacked)
    value = voi(prior)
    # theta = +1 with probability w and -1 otherwise; treat when theta > 0. With perfect
    # information E max(theta, 0) = w and EU(treat) = 2w - 1, so EVPI = w - max(2w - 1, 0).
    assert value.evpi == pytest.approx(w - max(2 * w - 1, 0.0), abs=TOL)
    # A study of 1000 units separates theta = +-1 (standard error 0.03), so it is worth the
    # whole of the perfect-information value and never more.
    assert value.evsi <= value.evpi + 1e-9
    assert value.evsi == pytest.approx(value.evpi, abs=1e-6)
    assert value.integration.method in ("exact", "monte_carlo")
    # A study of one unit tells less.
    assert 0.0 < voi(prior, sample_size=1).evsi < value.evsi


def test_a_study_must_name_the_belief_it_was_declared_for():
    prior = belief(two_structure_stack(1.0, -1.0))
    decision_ = dr.DesignDecision(
        contract="contract-treat",
        actions=ACTIONS,
        prior=dr.StatePrior.from_stack(prior),
        utility_units="utility",
        state=_state_quantity("theta"),
    )
    with pytest.raises(dr.DesignRankingRefusal):
        dr.evsi(decision_, _study("another belief"))


def test_the_value_of_information_is_deterministic_under_the_seed():
    stacked = two_structure_stack(1.0, -1.0, variance=0.04)
    state = mr.DecisionState.mean_contrast(AT_ONE, uncertainty="declared_parameter_law")
    first = belief(stacked, state, draws_per_structure=8, execution=Execution(seed=5))
    again = belief(stacked, state, draws_per_structure=8, execution=Execution(seed=5))
    other = belief(stacked, state, draws_per_structure=8, execution=Execution(seed=6))
    assert first == again and first.identity == again.identity
    assert first.states != other.states
    assert first.draws_per_structure == 8 and all(len(row) == 8 for row in first.states)
    spread = np.std(first.states[0])
    assert 0.0 < spread < 1.0
    assert voi(first, 50) == voi(again, 50)


def test_the_belief_can_use_the_replicate_mean_or_one_replicate_of_the_weights():
    stacked = two_structure_stack(1.0, -1.0)
    bootstrap = stacked.weights.bootstrap
    state = mr.DecisionState.mean_contrast(AT_ONE)
    mean = require_success(stacked.decision_prior(state, weights="replicate_mean"))
    assert mean.weights == pytest.approx(tuple(bootstrap["mean"]), abs=TOL)
    one = require_success(stacked.decision_prior(state, weights=3))
    assert one.weights == pytest.approx(tuple(bootstrap["weights"][3]), abs=TOL)
    with pytest.raises(CausalUnsupportedError):
        require_success(stacked.decision_prior(state, weights=10_000))
    with pytest.raises(CausalValueError):
        stacked.decision_prior(state, weights="posterior")  # type: ignore[arg-type]
    # The other family of state is refused, not read as zero.
    with pytest.raises(mr.MechanismRevisionRefusal):
        require_success(
            stacked.decision_prior(mr.DecisionState.event_probability({"Y": "1"}, {"X": "1"}))
        )


def test_a_weighted_belief_is_the_prior_of_the_ordinary_design_decision():
    # Two structures at theta = +1 and -1 with masses 3/4 and 1/4: EVPI = E max(theta, 0) -
    # max(E theta, 0) = 3/4 - 1/2. The same belief as an explicit weighted prior gives the same
    # value as the stack's own, and a weight vector that is not a mass refuses.
    weighted = dr.StatePrior.weighted_draws([1.0, -1.0], [0.75, 0.25], identity="belief")
    decision_ = dr.DesignDecision(
        contract="contract-treat",
        actions=ACTIONS,
        prior=weighted,
        utility_units="utility",
        state=_state_quantity("theta"),
    )
    value = dr.evsi(decision_, _study("belief"))
    assert value.evpi == pytest.approx(0.25, abs=TOL)
    assert value.evsi == pytest.approx(0.25, abs=1e-6)
    bad = dr.DesignDecision(
        contract="contract-treat",
        actions=ACTIONS,
        prior=dr.StatePrior.weighted_draws([1.0, -1.0], [0.75, -0.25], identity="belief"),
        utility_units="utility",
        state=_state_quantity("theta"),
    )
    with pytest.raises(dr.DesignRankingRefusal):
        dr.evsi(bad, _study("belief"))


# --------------------------------------------------------------------------- decisions over arms

from antecedent import ClassPrior  # noqa: E402
from antecedent.results.response import StructuralWeightBasis  # noqa: E402


def _outcome() -> ScientificQuantity:
    return ScientificQuantity(
        variable_id="Y",
        variable_name="Y",
        role="outcome",
        units="u",
        population_id="pop",
        regime_id="observational",
        horizon=0,
        functional_id="realization",
    )


ARMS = (
    mr.DecisionArm("do(X=1)", {"X": 1.0}),
    mr.DecisionArm("do(X=0)", {"X": 0.0}),
)


def _arm_contract() -> decision.Contract:
    def column(regime: str) -> ScientificQuantity:
        return dataclasses.replace(_outcome(), regime_id=regime)

    return decision.Contract(
        actions=(
            decision.Action("A", inputs=(column("do(X=1)"),), utility=decision.x(0)),
            decision.Action("B", inputs=(column("do(X=0)"),), utility=decision.x(0)),
        ),
        utility_units="u",
        criterion=decision.Criterion.expected_utility(),
        target_population="pop",
        structural_policy="bayes_over_structures",
    )


def _slope_stack(evidence: Evidence, rows: mr.StackValidation):
    session, candidates, _ = stack_fixture(evidence)
    return session.stack(
        candidates, rows, memberships=memberships(evidence), ledger=evidence.ledger, replicates=0
    )


def test_a_decision_over_arms_draws_each_structures_evidence_from_its_own_composition():
    # Y = slope X + N(0, 1) with slope +1 or -1: the action `A` (do X = 1) has mean +1 or -1 and
    # `B` (do X = 0) has mean 0 under either structure, so the weighted values are 2w - 1 and 0.
    evidence = Evidence()
    stacked = _slope_stack(evidence, ROWS)
    w = stacked.weights.weights[0]
    identities = stacked.candidate_identities
    assert len(identities) == 2 and identities[0] != identities[1]

    laws = require_success(stacked.arm_evidence(_outcome(), ARMS, draws=20_000))
    assert len(laws) == 2
    assert [law.identity.snapshot_id for law in laws] == list(identities)
    assert all(law.shape == (20_000, 2) for law in laws)

    result = require_success(
        stacked.decide_over_arms(_arm_contract(), _outcome(), ARMS, draws=20_000)
    )
    by_action = {a["id"]: a for a in result.actions}
    assert by_action["A"]["weighted_value"] == pytest.approx(2.0 * w - 1.0, abs=0.05)
    assert by_action["B"]["weighted_value"] == pytest.approx(0.0, abs=0.05)
    assert result.weight_basis == "predictive_stacking"
    assert result.class_measure_assumption is None
    assert result.verdict["kind"] == "bayes_choice" and result.verdict["action"] == "A"

    # Evidence read from the stack decides the same, and evidence drawn from another
    # structure's composition is refused rather than read under this one.
    same = require_success(stacked.decide(_arm_contract(), laws))
    assert {a["id"]: a["weighted_value"] for a in same.actions} == pytest.approx(
        {a["id"]: a["weighted_value"] for a in result.actions}, abs=TOL
    )
    error = refusal_of(lambda: stacked.decide(_arm_contract(), [laws[1], laws[0]]))
    assert DETAIL.ATOM_EVIDENCE_UNBOUND in error.details
    with pytest.raises(CausalTypeError):
        require_success(
            stacked.arm_evidence(_outcome(), [("do(X=1)", {"X": 1.0})], draws=10)  # type: ignore[list-item]
        )


def test_structural_scenarios_carry_the_structures_without_a_weight():
    evidence = Evidence()
    stacked = _slope_stack(evidence, ROWS)
    laws = require_success(stacked.arm_evidence(_outcome(), ARMS, draws=64))
    scenarios = require_success(stacked.structural_scenarios([laws[0], "not evaluated"]))
    assert len(scenarios) == 2
    assert [s.state for s in scenarios] == ["evaluated", "unevaluated"]
    assert all(s.probability is None for s in scenarios)
    assert scenarios[0].id != scenarios[1].id
    assert scenarios[1].reason == "not evaluated"
    with pytest.raises(CausalValueError):
        require_success(stacked.structural_scenarios([laws[0]]))


def test_a_declared_class_measure_splits_the_weight_of_indistinguishable_candidates():
    # The stack scores each candidate by its predictive density of Y at the held-out rows. At
    # X = 0 both candidates predict Y ~ N(0, 1) (the slope multiplies X, so neither its value nor
    # its variance enters), so their log densities agree on every scored unit: the stacking fit
    # lists them as one indistinguishable group and returns the symmetric limit from the uniform
    # start, 1/2 each.
    # Held-out rows at X = 0 cannot tell the slopes +1 and -1 apart, yet the action `A` (do X =
    # 1) is worth +1 under one and -1 under the other: the split of weight is an undeclared
    # measure and the decision is refused. A measure declared under a named assumption supplies
    # it: uniform gives `A` the value 0, and keyed masses 3/4 and 1/4 give 1/2.
    evidence = Evidence()
    rows = mr.StackValidation.gaussian({"X": [0.0, 0.0, 0.0], "Y": [0.5, -0.5, 0.2]})
    stacked = _slope_stack(evidence, rows)
    assert stacked.weights.weights == pytest.approx((0.5, 0.5), abs=1e-6)

    def decide(**kwargs):
        return stacked.decide_over_arms(_arm_contract(), _outcome(), ARMS, draws=20_000, **kwargs)

    error = refusal_of(decide)
    assert DETAIL.STACKING_CANDIDATES_INVALID in error.details

    uniform = require_success(decide(class_prior=ClassPrior.uniform("slopes are equally likely")))
    assert uniform.class_measure_assumption == "slopes are equally likely"
    assert {a["id"]: a["weighted_value"] for a in uniform.actions}["A"] == pytest.approx(
        0.0, abs=0.05
    )

    keys = stacked.class_keys
    assert set(keys) == {"positive", "negative"}
    keyed = ClassPrior.from_pairs(((keys["positive"], 3.0), (keys["negative"], 1.0)))
    declared = require_success(decide(class_prior=keyed.with_assumption("positive slope favoured")))
    assert {a["id"]: a["weighted_value"] for a in declared.actions}["A"] == pytest.approx(
        0.5, abs=0.05
    )
    assert [a["probability"] for a in declared.atoms] == pytest.approx([0.75, 0.25], abs=TOL)

    # The measure must name its assumption, and decide() takes the same declaration.
    unnamed = refusal_of(lambda: decide(class_prior=keyed))
    assert unnamed.details
    laws = require_success(stacked.arm_evidence(_outcome(), ARMS, draws=20_000))
    via_evidence = require_success(
        stacked.decide(
            _arm_contract(), laws, class_prior=keyed.with_assumption("positive slope favoured")
        )
    )
    assert [a["probability"] for a in via_evidence.atoms] == pytest.approx([0.75, 0.25], abs=TOL)
    with pytest.raises(CausalTypeError):
        require_success(
            stacked.decide(_arm_contract(), laws, class_prior=(0.5, 0.5))  # type: ignore[arg-type]
        )

    # The belief over a decision state takes the declaration too, and its identity covers it.
    state = mr.DecisionState.mean_contrast(AT_ONE)
    belief = require_success(
        stacked.decision_prior(
            state, class_prior=keyed.with_assumption("positive slope favoured")
        )
    )
    assert belief.weights == pytest.approx((0.75, 0.25), abs=TOL)


def test_a_stack_is_the_declared_structure_of_its_candidates():
    evidence = Evidence()
    stacked = _slope_stack(evidence, ROWS)
    declared = stacked.declared_structure
    assert declared.labels == stacked.labels
    assert declared.weights == stacked.weights.weights
    assert len(declared.identity) == 64
    # Its identity commits to the graphs and the weights, never to the labels.
    other = _slope_stack(Evidence(), mr.StackValidation.gaussian({"X": [1.0] * 3, "Y": [1.0] * 3}))
    assert other.declared_structure.identity != declared.identity


def test_every_structural_weight_basis_the_library_names_is_typed():
    import typing

    from antecedent import _native

    assert set(typing.get_args(StructuralWeightBasis)) == set(_native.structural_weight_bases())
    assert "predictive_stacking" in typing.get_args(StructuralWeightBasis)


def test_a_stacks_declared_structure_is_read_by_an_events_question():
    from test_events import _question

    from antecedent import events

    evidence = Evidence()

    def linear(slope: float, source: str, artifact: str) -> mc.Mechanism:
        def q(name: str, role: str) -> mc.Quantity:
            return mc.Quantity(name, units="u", population_id="pop", role=role)

        return mc.Mechanism.declared_linear(
            mc.MechanismDeclaration(
                output=q("activity", "outcome"),
                parents=(q("release", "treatment"),),
                artifact_id=artifact,
                evidence_id=source,
            ),
            intercept=0.0,
            sigma=1.0,
            coefficients={"release": slope},
        )

    root = mc.Mechanism.declared_linear(
        mc.MechanismDeclaration(
            output=mc.Quantity("release", units="u", population_id="pop", role="treatment"),
            parents=(),
            artifact_id="fit:release",
            evidence_id=evidence.fit_x,
        ),
        intercept=0.0,
        sigma=1.0,
        coefficients={},
    )
    session = mr.introduce(compose([root, linear(1.0, evidence.fit0, "fit:activity")]))
    current = session.version_of("activity")
    alternative = session.add_alternative(
        "activity", linear(-1.0, evidence.fit1, "fit:activity:negative")
    ).versions[0]
    stacked = session.stack(
        [
            mr.StackCandidate("positive", session.composition(), current),
            mr.StackCandidate("negative", session.composition_with([alternative]), alternative),
        ],
        mr.StackValidation.gaussian(
            {"release": [1.0, 1.0, 1.0], "activity": [1.0, -1.0, 1.0]}
        ),
        memberships=memberships(evidence),
        ledger=evidence.ledger,
        replicates=0,
    )

    plan = events.prepare(_question(), graph=stacked.declared_structure)
    inspected = plan.inspect()
    structure = inspected["structure"]
    # One member per candidate, each carrying its stacking weight.
    assert structure["form"] == "candidates" and structure["weighted"] is True
    assert [m["weight"] for m in structure["members"]] == pytest.approx(
        stacked.weights.weights, abs=TOL
    )
    assert inspected["evidence"] == structure["identity"]
    # The stack's own weights are the structure's: another set of weights is refused.
    with pytest.raises(ValueError, match="weights"):
        events.prepare(_question(), graph=stacked.declared_structure, weights=[1.0, 1.0])


# --------------------------------------------------------------------------- derivation claims


def test_a_derivation_exposes_its_premises_and_founds_a_claim_on_its_identification():
    evidence = Evidence()
    session = start(evidence)
    derivation = session.identify("X", "Y")
    assert derivation.identified
    assert derivation.premises_digest == derivation.to_wire()["premises"]
    assert len(derivation.premises_digest) == 64

    # The route is read from the identification. The declared graph X -> Y has no confounder, so
    # the effect is nonparametrically identified from the graph alone and the retained product's
    # class is an identified claim, not model-conditional: the claim is graph-identified and
    # rests on no version. Naming a version for it is refused as an unfounded route.
    claim = session.claim_from_derivation(
        "effect", derivation, identity=DIGEST[0], quantity=DIGEST[1]
    )
    assert claim.route == "graph_identified" and claim.versions == ()
    with pytest.raises(mr.MechanismRevisionRefusal) as caught:
        session.claim_from_derivation(
            "effect",
            derivation,
            identity=DIGEST[0],
            quantity=DIGEST[1],
            versions=[session.version_of("Y")],
        )
    assert DETAIL.CLAIM_ROUTE_UNFOUNDED in caught.value.details
    assert claim.derivation is not None and len(claim.derivation) == 64
    assert claim.to_wire()["derivation"] == claim.derivation

    # The derivation identity travels with the claim through a scene and its revalidation.
    previous = session.scene([claim])
    assert previous.keys == ("effect",)
    same = session.revalidate(previous, [claim], ledger=evidence.ledger)
    assert same.standing("effect").valid
    with pytest.raises(CausalTypeError):
        session.claim_from_derivation(
            "effect",
            {"target": {}},  # type: ignore[arg-type]
            identity=DIGEST[0],
            quantity=DIGEST[1],
        )


def test_a_pooling_declares_the_fit_evidence_of_every_member():
    evidence = Evidence()
    session, parent, child = pooling_fixture(evidence)
    pooled = session.pool(
        pooling_request(parent, child, evidence, evidence.fit1), ledger=evidence.ledger
    )
    membership = pooled.fit_evidence()
    assert membership.role == "fit" and not membership.declared_reuse
    assert set(membership.sources) == {evidence.fit0, evidence.fit1}
    assert set(membership.sources) == set(pooled.admission["evidence"])


# --------------------------------------------------------------------------- the study

from antecedent import model as gcm  # noqa: E402


def test_a_model_study_rests_on_the_lineage_of_its_mechanisms_and_a_revision_moves_it():
    rng = np.random.default_rng(11)
    x = rng.normal(size=200)
    y = x + rng.normal(size=200)
    names, columns, edges = ["X", "Y"], [x, y], [("X", "Y")]
    evidence = Evidence()
    session = start(evidence)
    first_identity = session.lineage.identity

    def contract(lineage):
        fitted = gcm.fit_gcm(names, columns, edges, lineage=lineage)
        return fitted.sample_do({"X": 1.0}, 50, execution=Execution(seed=1)).contract

    # A study identified from fitted mechanisms rests on the lineage of those mechanisms, so the
    # route states the identity the session binds it to; one without a lineage states none.
    assert "mechanism_lineage" not in contract(None)
    bound = contract(session)
    assert bound["mechanism_lineage"] == session.lineage.identity
    assert bound["query_kind"] == "Simulate"

    # A revision moves the lineage, so it moves what the study rests on.
    session.refit([refit_of(1.5, evidence.fit1, "fit:Y:2", intercept=0.2)], ledger=evidence.ledger)
    assert session.lineage.identity != first_identity
    revised = contract(session)
    assert revised["mechanism_lineage"] != bound["mechanism_lineage"]
    assert revised["mechanism_lineage"] == session.lineage.identity
    # The same lineage binds the same study, and the program the study runs is unchanged.
    assert contract(session)["mechanism_lineage"] == revised["mechanism_lineage"]
    assert revised["lowered_program"] == bound["lowered_program"]

    with pytest.raises(CausalTypeError):
        gcm.fit_gcm(names, columns, edges, lineage=object())
