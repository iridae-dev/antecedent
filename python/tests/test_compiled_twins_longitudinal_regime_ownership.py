"""The compiled regime result carries what the deprecated evaluators returned, and a rule replaces the callback."""

from __future__ import annotations

import antecedent as ant
import numpy as np
import pytest
from antecedent import regimes
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.errors import CausalValueError
from antecedent.outcomes import require_success

N = 60
PERIODS = 2


def _fixture():
    rng = np.random.default_rng(7)
    scores = rng.normal(size=(N, PERIODS))
    treatment = rng.random((N, PERIODS)) < 0.5
    probability = 0.3 + 0.4 * rng.random((N, PERIODS))
    censoring = 1.0 - 0.1 * rng.random((N, PERIODS))
    rewards = 0.5 + rng.random((N, PERIODS))
    q = 0.3 + rng.random((N, PERIODS))
    outcome = rewards.sum(axis=1) + treatment.sum(axis=1)
    return {
        "scores": scores,
        "treatment": treatment,
        "probability": probability,
        "censoring": censoring,
        "rewards": rewards,
        "q": q,
        "outcome": outcome,
        "ids": [f"s{i}" for i in range(N)],
        "folds": [i % 2 for i in range(N)],
    }


def _analyze(query, fx):
    return require_success(
        ant.analyze({"y": fx["outcome"].tolist()}, query=query, refute="none")
    ).longitudinal_regime


def _query(fx, **fields):
    return regimes.LongitudinalRegime(
        outcome="y",
        treatment_history=fx["treatment"].tolist(),
        actions=[True] * PERIODS,
        treatment_probabilities=fx["probability"].tolist(),
        censoring_probabilities=fx["censoring"].tolist(),
        subject_ids=fx["ids"],
        fold_ids=fx["folds"],
        **fields,
    )


def _dr_fields(fx):
    return dict(
        method="sequential_dr",
        q_predictions=fx["q"].tolist(),
        observation_history=np.ones((N, PERIODS), bool).tolist(),
        prediction_fold_ids=fx["folds"],
        excluded_fold_predictions=True,
    )


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_g_formula_result_matches_the_deprecated_subject_count_and_fold_fields():
    fx = _fixture()
    with pytest.warns(AntecedentDeprecationWarning, match="from_dynamic_rule"):
        direct = regimes.evaluate_sequential_gformula(
            fx["rewards"],
            fx["treatment"],
            [True] * PERIODS,
            fx["probability"],
            subject_ids=fx["ids"],
            fold_ids=fx["folds"],
            censoring_survival=fx["censoring"],
        )
    compiled = _analyze(
        _query(fx, method="g_formula", period_outcome_predictions=fx["rewards"].tolist()), fx
    )
    assert compiled.subject_count == direct.subject_count == N
    assert compiled.fold_ownership == direct.fold_ownership
    assert compiled.crossfit_status == direct.crossfit_status


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_sequential_dr_result_matches_the_deprecated_subject_count_and_fold_fields():
    fx = _fixture()
    observed = np.ones((N, PERIODS), dtype=bool)
    with pytest.warns(AntecedentDeprecationWarning, match="excluded_fold_predictions=True"):
        direct = regimes.evaluate_sequential_doubly_robust(
            fx["outcome"],
            observed[:, -1],
            observed,
            fx["treatment"],
            [True] * PERIODS,
            fx["q"],
            fx["probability"],
            subject_ids=fx["ids"],
            fold_ids=fx["folds"],
            prediction_fold_ids=fx["folds"],
            censoring_probabilities=fx["censoring"],
        )
    compiled = _analyze(_query(fx, **_dr_fields(fx)), fx)
    assert compiled.subject_count == direct.subject_count == N
    assert compiled.fold_ownership == direct.fold_ownership
    assert compiled.crossfit_status == direct.crossfit_status


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_ipw_result_reports_subject_count_and_no_fold_status():
    fx = _fixture()
    compiled = _analyze(_query(fx, method="ipw"), fx)
    assert compiled.subject_count == N
    assert compiled.crossfit_status is None


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_dynamic_rule_replaces_the_regime_callback_including_a_rule_without_covariates():
    fx = _fixture()

    def rule(period, past_actions, covariates):
        return period == 0 or bool(past_actions[0])

    with pytest.warns(AntecedentDeprecationWarning, match="from_dynamic_rule"):
        direct = regimes.evaluate_regime_value(
            fx["outcome"],
            fx["treatment"],
            rule,
            fx["probability"],
            censoring_survival=fx["censoring"],
        )
    query = regimes.LongitudinalRegime.from_dynamic_rule(
        outcome="y",
        treatment_history=fx["treatment"].tolist(),
        rule=rule,
        rule_id="first_then_continue",
        rule_version="1",
        rule_provenance="engineering test",
        treatment_probabilities=fx["probability"].tolist(),
        subject_ids=fx["ids"],
    )
    assert query.actions == tuple((True, bool(row[0])) for row in fx["treatment"])
    # The same query with the censoring probabilities the deprecated call received.
    compiled = _analyze(
        regimes.LongitudinalRegime.from_dynamic_rule(
            outcome="y",
            treatment_history=fx["treatment"].tolist(),
            rule=rule,
            rule_id="first_then_continue",
            rule_version="1",
            rule_provenance="engineering test",
            treatment_probabilities=fx["probability"].tolist(),
            censoring_probabilities=fx["censoring"].tolist(),
            subject_ids=fx["ids"],
        ),
        fx,
    )
    assert compiled.value == direct.value
    assert compiled.subject_count == N
    assert compiled.rule_id == "first_then_continue"


def test_sequential_dr_refusal_says_what_the_declaration_attests():
    fx = _fixture()
    fields = {**_dr_fields(fx), "excluded_fold_predictions": False}
    with pytest.raises(
        CausalValueError, match=r"excluded_fold_predictions=True.*without that subject's fold"
    ):
        _query(fx, **fields)
