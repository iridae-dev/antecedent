"""Value-of-information requests compiled against, and evaluated for, a study.

The study is a binary average effect of ``t`` on ``y`` with conjugate Bayesian inference, so it
publishes a parameter posterior and can be the state belief of the decision. Truth: the program
quotes a Monte Carlo store of ``candidates x draws`` scores and ``draws`` seeds (8 bytes each);
declaration order does not change the program; a study with a sampling realization carries no
posterior and is refused; and the evaluation equals the ranking the same request gives without a
study, bound to the program's identity.
"""

from __future__ import annotations

import pytest
from antecedent import Execution, ResourceLimits
from antecedent import design as dr
from antecedent.design import study_ranking as sr
from antecedent.errors import CausalError, CausalTypeError, CausalValueError
from antecedent.joint_distribution import ScientificQuantity

TREATMENT = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
OUTCOME = [1.1, 3.0, 0.9, 3.1, 1.0, 2.9, 1.0, 3.0]


def _quantity(name: str) -> ScientificQuantity:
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


def _signal() -> dr.SignalSpec:
    return dr.SignalSpec(
        prior_id="prior-1",
        state=_quantity("state"),
        observation=_quantity("signal"),
        evidence_lineage=("snapshot:a",),
        rng_seed=3,
    )


def _bet() -> dr.DesignDecision:
    return dr.DesignDecision(
        contract="contract-bet",
        actions=(dr.ActionUtility("abstain", 0.0, 0.0), dr.ActionUtility("bet", -0.5, 1.0)),
        prior=dr.StatePrior.draws([0.25, 0.75]),
        utility_units="utility",
    )


def _study(candidate_id: str) -> dr.Candidate:
    return dr.Candidate(candidate_id, 2, dr.BinomialSignal(), cost=0.0, cost_unit="utility")


def _study_of(posterior: bool = True) -> sr.RankingStudy:
    return sr.RankingStudy(
        data={"t": TREATMENT, "y": OUTCOME},
        edges=(("t", "y"),),
        treatment="t",
        outcome="y",
        posterior=posterior,
    )


def test_compiling_fills_the_value_of_information_program_and_quotes_its_store():
    program = sr.compile_for_study(
        _study_of(),
        _bet(),
        [_study("study-b"), _study("study-a")],
        signal=_signal(),
        rng_seed=3,
    )
    assert program.carrier == "parameter_posterior"
    assert program.contract_identity == "contract-bet"
    assert program.utility_unit == "utility"
    assert program.candidates == ("study-a", "study-b")
    assert program.rng_seed == 3
    assert program.mc_error_tolerance > 0.0
    draws = program.schedule["draws_per_candidate"]
    assert program.store["candidates"] == 2
    assert program.store["draws"] == draws
    assert program.store["tasks"] == 2 * draws
    assert program.store["total_bytes"] == 2 * draws * 8 + draws * 8
    assert len(program.program_identity) == 64


def test_declaration_order_does_not_change_the_program_and_the_candidate_set_does():
    study = _study_of()
    first = sr.compile_for_study(
        study, _bet(), [_study("study-b"), _study("study-a")], signal=_signal()
    )
    reordered = sr.compile_for_study(
        study, _bet(), [_study("study-a"), _study("study-b")], signal=_signal()
    )
    fewer = sr.compile_for_study(study, _bet(), [_study("study-a")], signal=_signal())
    assert first.program_identity == reordered.program_identity
    assert first.program_identity != fewer.program_identity


def test_the_evaluation_is_the_ranking_of_the_same_request_bound_to_the_program():
    studies = [_study("study-a"), _study("study-b")]
    ranking = sr.evaluate_for_study(_study_of(), _bet(), studies, signal=_signal())
    program = sr.compile_for_study(_study_of(), _bet(), studies, signal=_signal())
    plain = dr.rank_designs(studies, decision=_bet(), signal=_signal())
    assert ranking.lowered_program_identity == program.program_identity
    assert [c.id for c in ranking.result.candidates] == [c.id for c in plain.candidates]
    for bound, free in zip(ranking.result.candidates, plain.candidates, strict=True):
        assert bound.evsi == pytest.approx(free.evsi, abs=1e-12)
    assert ranking.result.basis == plain.basis
    assert bytes(
        ranking.result.export()
    )  # the sealed artifact was recomputed before it was returned


def test_a_study_with_a_sampling_realization_publishes_no_posterior_and_is_refused():
    studies = [_study("study-a")]
    for call in (sr.compile_for_study, sr.evaluate_for_study, sr.prepare):
        with pytest.raises(dr.DesignRankingRefusal) as info:
            call(_study_of(posterior=False), _bet(), studies, signal=_signal())
        assert info.value.reason_code == "distribution_meaning_mismatch"


def test_a_declaration_the_execution_cannot_hold_is_refused_before_anything_is_scored():
    # The declared size is admitted against the memory limit before the store is quoted, so the
    # refusal is the resource error of the declaration.
    with pytest.raises(CausalError, match="too large"):
        sr.compile_for_study(
            _study_of(),
            _bet(),
            [_study("study-a")],
            signal=_signal(),
            execution=Execution(limits=ResourceLimits(memory_bytes=1_000)),
        )
    with pytest.raises(CausalError, match="too large"):
        sr.evaluate_for_study(
            _study_of(),
            _bet(),
            [_study("study-a")],
            signal=_signal(),
            execution=Execution(limits=ResourceLimits(memory_bytes=1_000)),
        )


def test_a_store_the_admission_pool_cannot_hold_is_refused_before_anything_is_scored():
    # One candidate on the schedule (4, 1024, 8) draws 1024 * 8 = 8_192 scores, each with a
    # seed: 8_192 * 8 + 8_192 * 8 = 131_072 bytes. The request declaration is a few kilobytes
    # (admitted at about eight times its length, so a limit of 100_000 bytes holds it), but the
    # 131_072-byte store exceeds the 100_000 bytes the pool holds, so the compile refuses with
    # the resource error naming the store, before anything is fitted or scored.
    monte_carlo = dr.MonteCarlo(4, 1024, 8, 0.05)
    limits = Execution(limits=ResourceLimits(memory_bytes=100_000))
    for call in (sr.compile_for_study, sr.evaluate_for_study, sr.prepare):
        with pytest.raises(CausalError, match="Monte Carlo store"):
            call(
                _study_of(),
                _bet(),
                [_study("study-a")],
                signal=_signal(),
                monte_carlo=monte_carlo,
                execution=limits,
            )


# ------------------------------------------------------------------------------ the decision


def test_a_study_compiles_for_a_terminal_decision_and_the_decision_is_part_of_the_program():
    study = _study_of()
    program = sr.compile_decision_for_study(study, _bet(), "parameter_posterior")
    # layer four carries the decision: the carrier, the two actions, the utility's affine form
    # (abstain 0, bet -0.5 + state), the unit and the contract identity
    assert program.carrier == "parameter_posterior"
    assert program.actions == 2 and program.constraints == 0
    assert program.chance_threshold == 1.0
    assert program.utility_unit == "utility" and program.contract_identity == "contract-bet"
    assert program.utility_coefficients == ((0.0, 0.0), (-0.5, 1.0))
    assert len(program.program_identity) == 64
    # the decision is part of the lowered program, so the estimate-only program differs
    assert program.estimate_program_identity != program.program_identity
    # the same decision keeps its identity; a new utility, a new carrier and a new threshold change it
    assert sr.compile_decision_for_study(study, _bet()).program_identity == program.program_identity
    steeper = dr.DesignDecision(
        contract="contract-bet",
        actions=(dr.ActionUtility("abstain", 0.0, 0.0), dr.ActionUtility("bet", -0.5, 2.0)),
        prior=dr.StatePrior.draws([0.25, 0.75]),
        utility_units="utility",
    )
    moved = sr.compile_decision_for_study(study, steeper)
    assert moved.program_identity != program.program_identity
    assert moved.utility_coefficients == ((0.0, 0.0), (-0.5, 2.0))
    assert moved.estimate_program_identity == program.estimate_program_identity
    mean = sr.compile_decision_for_study(study, _bet(), "mean")
    assert mean.carrier == "mean" and mean.program_identity != program.program_identity
    assert (
        sr.compile_decision_for_study(study, _bet(), chance_threshold=0.5).program_identity
        != program.program_identity
    )


def test_a_carrier_the_realization_cannot_publish_is_refused_and_names_the_next_attempt():
    frequentist = _study_of(posterior=False)
    with pytest.raises(dr.DesignRankingRefusal) as posterior:
        sr.compile_decision_for_study(frequentist, _bet(), "parameter_posterior")
    refusal = posterior.value
    assert refusal.reason_code == "distribution_meaning_mismatch"
    assert refusal.detail == "decision_compile.carrier"
    # a confidence interval is not a parameter posterior
    assert refusal.offending == "frequentist"
    assert refusal.fields["demanded"] == "parameter_posterior"
    assert refusal.fields["missing_carrier"] == "parameter_posterior"
    assert refusal.fields["next_attempt"] == "bayesian_realization"
    assert "Bayesian" in (refusal.remedy or "")
    # the weaker carrier an affine utility needs is supplied by the same study
    assert sr.compile_decision_for_study(frequentist, _bet(), "mean").carrier == "mean"
    # an outcome law is refused on both realizations of an average-effect route
    for study in (frequentist, _study_of()):
        with pytest.raises(dr.DesignRankingRefusal) as law:
            sr.compile_decision_for_study(study, _bet(), "outcome_law")
        assert law.value.fields["missing_carrier"] == "outcome_law"
        assert law.value.fields["next_attempt"] == "interventional_law"


def test_malformed_decisions_and_carriers_raise_before_any_compile():
    study = _study_of()
    with pytest.raises(CausalValueError):
        sr.compile_decision_for_study(study, _bet(), "posterior")
    with pytest.raises(CausalTypeError):
        sr.compile_decision_for_study(study, "bet")  # type: ignore[arg-type]
    with pytest.raises(CausalError):
        sr.compile_decision_for_study(study, _bet(), chance_threshold=1.5)
    empty = dr.DesignDecision(
        contract="contract-empty",
        actions=(),
        prior=dr.StatePrior.draws([0.25, 0.75]),
        utility_units="utility",
    )
    with pytest.raises(CausalError):
        sr.compile_decision_for_study(study, empty)


def test_retained_study_rechecks_pool_and_preserves_artifact_after_refusal():
    studies = [_study("a"), _study("b")]
    args = (_study_of(), _bet(), studies)
    opts = dict(signal=_signal(), rng_seed=77, monte_carlo=dr.MonteCarlo(4, 1024, 8, 0.05))
    fresh = sr.evaluate_for_study(*args, **opts)
    plan = sr.prepare(*args, **opts)
    for size, message in [(1000, "too large"), (100_000, "Monte Carlo store")]:
        policy = Execution(limits=ResourceLimits(memory_bytes=size))
        with pytest.raises(CausalError, match=message) as original:
            sr.evaluate_for_study(*args, **opts, execution=policy)
        with pytest.raises(type(original.value), match=message) as refused:
            plan.run(execution=policy)
        assert str(refused.value) == str(original.value)
    studies.clear()
    for policy in (None, Execution(seed=999, limits=ResourceLimits(memory_bytes=16 << 20))):
        replay = plan.run(execution=policy)
        assert replay.lowered_program_identity == fresh.lowered_program_identity
        assert bytes(replay.result.export()) == bytes(fresh.result.export())
        assert replay.result.to_dict() == fresh.result.to_dict()


def test_pre_cancelled_study_keeps_the_compile_refusal_and_can_retry():
    from antecedent.errors import CausalCancelledError
    from antecedent.state import CancellationToken

    args = (_study_of(), _bet(), [_study("a")])
    plan = sr.prepare(*args, signal=_signal())
    token = CancellationToken()
    token.cancel()
    policy = Execution(cancel=token)
    with pytest.raises(CausalCancelledError, match="cancelled during compile") as original:
        sr.evaluate_for_study(*args, signal=_signal(), execution=policy)
    with pytest.raises(CausalCancelledError) as replay:
        plan.run(execution=policy)
    assert str(replay.value) == str(original.value)
    fresh = sr.evaluate_for_study(*args, signal=_signal())
    assert bytes(plan.run().result.export()) == bytes(fresh.result.export())
