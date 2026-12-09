"""Joint partial pooling of related mechanisms through the Python facade.

Hand-computed oracles, none read from native code. Two contexts report the parameter vector
``(intercept, slope)`` of ``Y`` with the within-context covariance ``[[2, s], [s, 2]]`` and are
pooled at the between-context covariance ``2 I`` with the parent exchangeable with the child. The
pooled context has mean equal to the shared estimate when both contexts agree, covariance
``[[22/15, s 19/30], [s 19/30, 22/15]]`` and, for estimates ``(1, 0)`` and ``(0, 1)`` with
``s = 1``, the means ``(5/6, 1/6)`` and ``(1/6, 5/6)``. A decision ``act: x_0 x_1`` (against
``hold: 0``) over the pooled belief has expected utility ``m_0 m_1 + Cov(x_0, x_1)``: for the
estimates ``(1, -1/10)`` that is ``8/15`` at ``s = 1`` (act) and ``-11/15`` at ``s = -1`` (hold).
For the chain ``X -> M -> Y`` with slope estimates ``(1, 0)`` and ``(0, 1)`` the composed contrast
is ``a b = 5/36`` with first-order variance ``667/540`` using the retained cross covariance and
``572/540`` if it were dropped.
"""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import decision, design
from antecedent import evidence_ledger as el
from antecedent import mechanism_composition as mc
from antecedent import mechanism_revision as mr
from antecedent.artifacts import artifact_identity
from antecedent.mechanism_revision import MechanismRevisionRefusal
from antecedent.outcomes import require_success

from test_mechanism_revision import DETAIL, Evidence, refusal_of

TOL = 1e-9


def quantity(variable: str, population: str = "pop") -> mc.Quantity:
    return mc.Quantity(
        variable,
        units="u",
        population_id=population,
        role="treatment" if variable == "X" else "outcome",
    )


def declared(
    variable: str,
    evidence: str,
    *,
    parents: dict[str, float] | None = None,
    intercept: float = 0.0,
    population: str = "pop",
    covariance: tuple[float, ...] | None = None,
    artifact: str | None = None,
) -> mc.Mechanism:
    parents = parents or {}
    terms = (mc.ParameterTerm.intercept(), *(mc.ParameterTerm.coefficient(p) for p in parents))
    return mc.Mechanism.declared_linear(
        mc.MechanismDeclaration(
            output=quantity(variable, population),
            parents=tuple(quantity(p, population) for p in parents),
            artifact_id=artifact or f"fit:{variable}:{population}",
            evidence_id=evidence,
        ),
        intercept=intercept,
        sigma=1.0,
        coefficients=parents,
        uncertainty=None
        if covariance is None
        else mc.MechanismUncertainty(parameters=terms, covariance=covariance),
    )


def compose(mechanisms, dependence=None) -> mc.PreparedMechanismComposition:
    return mc.compose_mechanisms(
        mechanisms,
        target_population_id="pop",
        dependence=dependence or mc.Dependence.independent_by_design("disjoint evidence"),
        admit_declared_mechanisms=True,
    )


def pooled_pair(estimates, sign: float, evidence: Evidence, **kwargs):
    covariance = (2.0, sign, sign, 2.0)
    session = mr.introduce(
        compose(
            [
                declared("X", evidence.fit_x),
                declared(
                    "Y",
                    evidence.fit0,
                    parents={"X": estimates[0][1]},
                    intercept=estimates[0][0],
                    covariance=covariance,
                ),
            ]
        )
    )
    parent = session.version_of("Y")
    child = session.specialize(
        "Y",
        mr.RevisionContext("pop_b"),
        declared(
            "Y",
            kwargs.get("child_evidence", evidence.fit1),
            parents={"X": estimates[1][1]},
            intercept=estimates[1][0],
            population="pop_b",
            covariance=covariance,
        ),
    ).versions[0]
    request = mr.PoolingRequest(
        parent=mr.PoolingMember(parent, (evidence.fit0,)),
        children=(mr.PoolingMember(child, (kwargs.get("child_evidence", evidence.fit1),)),),
        exchangeability="parent_and_children",
        assumption_id="regions_are_exchangeable",
        joint=mr.JointPooling(
            between=mr.JointBetween.fixed((2.0, 0.0, 0.0, 2.0)),
            covariance_id="between_context_covariance",
            members=(
                mr.JointMember(mr.JointWithin.supplied(covariance)),
                mr.JointMember(mr.JointWithin.supplied(covariance)),
            ),
        ),
    )
    return session, session.pool(request, ledger=evidence.ledger)


def test_the_pooled_posterior_keeps_the_covariance_between_parameters():
    evidence = Evidence()
    _, pooled = pooled_pair([(1.0, 0.0), (0.0, 1.0)], 1.0, evidence)
    assert pooled.joint is not None
    first, second = pooled.joint.contexts
    assert first["mean"] == pytest.approx((5 / 6, 1 / 6), abs=TOL)
    assert second["mean"] == pytest.approx((1 / 6, 5 / 6), abs=TOL)
    assert first["covariance"] == pytest.approx((22 / 15, 19 / 30, 19 / 30, 22 / 15), abs=TOL)
    assert pooled.cross_covariance(0, 1) == pytest.approx(
        (8 / 15, 11 / 30, 11 / 30, 8 / 15), abs=TOL
    )
    assert pooled.joint.common_mean == pytest.approx((0.5, 0.5), abs=TOL)
    # The pooled mechanism is the pooled mean as a mechanism of a new composition.
    mechanism = pooled.parent_mechanism()
    assert mechanism.source["intercept"] == pytest.approx(5 / 6, abs=TOL)
    assert dict(mechanism.source["coefficients"])["X"] == pytest.approx(1 / 6, abs=TOL)


def test_a_decision_over_the_joint_belief_depends_on_the_retained_covariance():
    expected = {1.0: (8 / 15, "act"), -1.0: (-11 / 15, "hold")}
    for sign, (value, action) in expected.items():
        _, pooled = pooled_pair([(1.0, -0.1), (1.0, -0.1)], sign, Evidence())
        law = pooled.joint_law([0], draws=4000)
        quantities = law.identity.quantities
        contract = decision.Contract(
            actions=(
                decision.Action("hold", (quantities[0],), decision.x(0) * 0),
                decision.Action(
                    "act", (quantities[0], quantities[1]), decision.x(0) * decision.x(1)
                ),
            ),
            target_population=quantities[0].population_id,
            utility_units=quantities[0].units,
            criterion=decision.Criterion.expected_utility(),
        )
        result = require_success(contract.evaluate(law))
        assert result.selected == (action,)
        draws = np.asarray(law)
        assert float(np.mean(draws[:, 0] * draws[:, 1])) == pytest.approx(value, abs=1e-6)


def test_the_joint_belief_ranks_a_study_of_one_parameter_by_the_value_of_its_signal():
    _, pooled = pooled_pair([(1.0, -0.1), (1.0, -0.1)], 1.0, Evidence())
    law = pooled.joint_law([0], draws=4000)
    quantities = law.identity.quantities
    terminal = decision.Contract(
        actions=(
            decision.Action("hold", (quantities[0],), decision.x(0) * 0),
            decision.Action("act", (quantities[0], quantities[1]), decision.x(0) * decision.x(1)),
        ),
        target_population=quantities[0].population_id,
        utility_units=quantities[0].units,
        criterion=decision.Criterion.expected_utility(),
    )
    prospective = design.DesignDecision.from_contract(terminal, prior=law, state=quantities[1])
    retained = prospective.retained_prior_identity
    assert retained is not None
    signal = design.SignalSpec(retained, quantities[1], quantities[1], ("slope-study",))
    candidate = design.Candidate(
        "study", 100, design.GaussianMeanSignal(noise_variance=1.0), cost=0, cost_unit="u"
    )
    ranking = design.rank_designs([candidate], decision=prospective, signal=signal)
    row = ranking.candidates[0]
    # A study of the slope can only help: the value of the signal is not above perfect
    # information about it, and both are nonnegative.
    assert 0.0 <= row.evsi <= row.evpi + TOL
    data = bytes(ranking.export())
    replay = require_success(
        design.consume(
            data,
            expected_identity=ranking.expectation(),
            retained_identity=artifact_identity(data),
        )
    )
    assert replay.entries[0].evsi == pytest.approx(row.evsi)


def test_the_cross_covariance_survives_a_composed_contrast_and_is_never_dropped():
    evidence = Evidence()
    within = (1.0, 0.0, 0.0, 2.0)
    root = declared("X", evidence.fit_x)
    cross = mc.CrossCovarianceBlock(
        "M",
        "Y",
        (mc.ParameterTerm.intercept(), mc.ParameterTerm.coefficient("X")),
        (mc.ParameterTerm.intercept(), mc.ParameterTerm.coefficient("M")),
        (0.0, 0.0, 0.0, 1.0),
    )
    # M and Y are estimated on the same rows, so their dependence is declared, never independent.
    session = mr.introduce(
        compose(
            [
                root,
                declared("M", evidence.fit0, parents={"X": 1.0}, covariance=within),
                declared("Y", evidence.fit0, parents={"M": 0.0}, covariance=within),
            ],
            mc.Dependence.cross_covariance([cross]),
        )
    )
    parent_m, parent_y = session.version_of("M"), session.version_of("Y")
    context = mr.RevisionContext("pop_b")
    child_m = session.specialize(
        "M",
        context,
        declared("M", evidence.fit1, parents={"X": 0.0}, population="pop_b", covariance=within),
    ).versions[0]
    child_y = session.specialize(
        "Y",
        context,
        declared("Y", evidence.fit1, parents={"M": 1.0}, population="pop_b", covariance=within),
    ).versions[0]
    derived = mr.JointWithin.derived([cross])
    between = [0.0] * 16
    between[5] = between[15] = 2.0
    pooled = session.pool(
        mr.PoolingRequest(
            parent=mr.PoolingMember(parent_m, (evidence.fit0,)),
            children=(mr.PoolingMember(child_m, (evidence.fit1,)),),
            exchangeability="parent_and_children",
            assumption_id="regions_are_exchangeable",
            joint=mr.JointPooling(
                between=mr.JointBetween.fixed(between),
                covariance_id="between_context_covariance",
                members=(
                    mr.JointMember(derived, more_versions=(parent_y,)),
                    mr.JointMember(derived, more_versions=(child_y,)),
                ),
            ),
        ),
        ledger=evidence.ledger,
    )
    mechanisms = [declared("X", evidence.fit_x), *pooled.member_mechanisms(0)]
    contrast = mc.MeanContrast.ate("Y", "X", 1.0, 0.0)
    # X is fitted on separate rows, so its independence of the pooled M and Y is declared.
    dependence = pooled.dependence(
        0, ["X", "M", "Y"], independent_of={"X": [mc.ParameterTerm.intercept()]}
    )
    kept = compose(mechanisms, dependence)
    assert require_success(kept.mean_contrast(contrast)) == pytest.approx(5 / 36, abs=TOL)
    assert require_success(kept.mean_contrast_uncertainty(contrast)).variance == pytest.approx(
        667 / 540, abs=TOL
    )
    # A variable the pooling does not cover is refused unless it is declared independent.
    with pytest.raises(MechanismRevisionRefusal) as refused:
        pooled.dependence(0, ["M", "Z"])
    assert refused.value.details == (DETAIL.JOINT_POOLING_REPRESENTATION_UNSUPPORTED,)


def test_a_joint_pooling_is_refused_for_each_unrepresentable_input():
    evidence = Evidence()
    error = refusal_of(
        lambda: pooled_pair(
            [(1.0, 0.0), (0.0, 1.0)], 1.0, evidence, child_evidence=evidence.overlap_fit
        )[1]
    )
    assert DETAIL.POOLING_EVIDENCE_DOUBLE_COUNTED in error.details
    error = refusal_of(
        lambda: _pool_with_between(mr.JointBetween.fixed((2.0, 0.1, 0.0, 2.0)), Evidence())
    )
    assert DETAIL.JOINT_POOLING_COVARIANCE_NOT_SYMMETRIC in error.details


def _pool_with_between(between: mr.JointBetween, evidence: Evidence):
    covariance = (2.0, 1.0, 1.0, 2.0)
    session = mr.introduce(
        compose(
            [
                declared("X", evidence.fit_x),
                declared(
                    "Y", evidence.fit0, parents={"X": 0.0}, intercept=1.0, covariance=covariance
                ),
            ]
        )
    )
    parent = session.version_of("Y")
    child = session.specialize(
        "Y",
        mr.RevisionContext("pop_b"),
        declared(
            "Y",
            evidence.fit1,
            parents={"X": 1.0},
            population="pop_b",
            covariance=covariance,
        ),
    ).versions[0]
    return session.pool(
        mr.PoolingRequest(
            parent=mr.PoolingMember(parent, (evidence.fit0,)),
            children=(mr.PoolingMember(child, (evidence.fit1,)),),
            exchangeability="parent_and_children",
            assumption_id="regions_are_exchangeable",
            joint=mr.JointPooling(
                between=between,
                covariance_id="between_context_covariance",
                members=(
                    mr.JointMember(mr.JointWithin.supplied(covariance)),
                    mr.JointMember(mr.JointWithin.supplied(covariance)),
                ),
            ),
        ),
        ledger=evidence.ledger,
    )


def test_a_sealed_joint_pooling_replays_and_its_claims_are_revalidated():
    evidence = Evidence()
    session, pooled = pooled_pair([(1.0, 0.0), (0.0, 1.0)], 1.0, evidence)
    exported = pooled.export()
    consumed = require_success(
        mr.consume_mechanism_revision_artifact(
            bytes(exported), exported.metadata["premises_digest"], ledger=evidence.ledger
        )
    )
    assert consumed.payload["kind"] == "joint_pooling"
    assert len(consumed.payload["result"]["mean"]) == 4

    digest = "1" * 64
    claims = [pooled.claim("pooled", quantity=digest)]
    previous = session.scene(claims)
    same = session.revalidate(previous, claims, ledger=evidence.ledger)
    assert same.standing("pooled").standing == "still_valid"
    withdrawn = Evidence()
    withdrawn.ledger.revise_source(el.SourceRevision.withdraw(withdrawn.fit1, "retracted"))
    after = session.revalidate(previous, claims, ledger=withdrawn.ledger)
    assert after.standing("pooled").standing == "withdrawn"
