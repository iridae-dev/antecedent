"""Tests for `antecedent.estimators` — the typed dataclass front-end over `estimator_config=`.

Covers: every dataclass's all-defaults `_wire()` is empty and its estimator id
itself raises, since there is no meaningful all-defaults RD config); `estimator_id` matches
the Rust wire id from `antecedent.ids.Estimator`; `_wire()` round-trips through the real
`antecedent.analyze(...)` / the native prepared handle and matches a hand-written dict
exactly; and every `__post_init__` validation rule raises with a message naming the offending
field.
"""

from __future__ import annotations

import antecedent
import pytest
from antecedent.errors import CausalUnsupportedError
from antecedent.estimators import (
    DML,
    UNSET,
    Aipw,
    CausalForest,
    DistanceMatching,
    DRLearner,
    FrontdoorLinearTwoStage,
    GlmAdjustment,
    GlmOptions,
    Iv2Sls,
    IvWald,
    LinearAdjustment,
    PropensityMatching,
    PropensityStratification,
    PropensityWeighting,
)
from antecedent.ids import Estimator
from antecedent.outcomes import require_success

from _scm import public_scm as _public_scm

# --- fixtures -----------------------------------------------------------------------------


# --- all-defaults _wire() is a strict no-op ------------------------------------------------

_DEFAULT_INSTANCE_CASES = [
    (LinearAdjustment(), Estimator.LINEAR_ADJUSTMENT_ATE),
    (PropensityWeighting(), Estimator.PROPENSITY_WEIGHTING),
    (PropensityMatching(), Estimator.PROPENSITY_MATCHING),
    (PropensityStratification(), Estimator.PROPENSITY_STRATIFICATION),
    (DistanceMatching(), Estimator.DISTANCE_MATCHING),
    (Aipw(), Estimator.AIPW),
    (DML(), Estimator.DML),
    (DRLearner(), Estimator.DR_LEARNER),
    (CausalForest(), Estimator.CAUSAL_FOREST),
    (GlmAdjustment(), Estimator.GLM_ADJUSTMENT),
    (FrontdoorLinearTwoStage(), Estimator.FRONTDOOR_LINEAR_TWO_STAGE),
    (IvWald(), Estimator.IV_WALD),
    (Iv2Sls(), Estimator.IV_2SLS),
]


@pytest.mark.parametrize(
    ("instance", "expected_id"),
    _DEFAULT_INSTANCE_CASES,
    ids=[type(inst).__name__ for inst, _ in _DEFAULT_INSTANCE_CASES],
)
def test_default_wire_is_empty_and_estimator_id_matches_rust(instance, expected_id):
    assert instance._wire() == {}
    assert instance.estimator_id == str(expected_id)


# --- real round-trips through analyze() and the native handle -------------------------------


def test_linear_adjustment_wire_round_trips_through_public_analyze():
    data, graph = _public_scm()
    query = antecedent.AverageEffect(treatment="t", outcome="y")
    cluster_ids = [i % 20 for i in range(len(data["z"]))]

    cfg = LinearAdjustment(bootstrap=64, se="cluster", cluster_ids=cluster_ids)
    via_dataclass = require_success(
        antecedent.analyze(
            data,
            graph=graph,
            query=query,
            execution=antecedent.Execution(seed=1),
            estimator=cfg.estimator_id,
            estimator_config=cfg._wire(),
        )
    )
    # Hand-written equivalent: `bootstrap_replicates` omitted from the dict on purpose —
    # Rust falls back to the ambient `bootstrap=` kwarg whenever it's absent, so passing
    # bootstrap=64 at the top level is exactly equivalent to cfg.bootstrap=64.
    hand_dict = {"se_kind": "cluster", "cluster_ids": cluster_ids}
    via_hand_dict = require_success(
        antecedent.analyze(
            data,
            graph=graph,
            query=query,
            execution=antecedent.Execution(seed=1),
            inference=antecedent.Frequentist(bootstrap=64),
            estimator="linear.adjustment.ate",
            estimator_config=hand_dict,
        )
    )

    assert via_dataclass.estimate.ate == pytest.approx(via_hand_dict.estimate.ate)
    assert via_dataclass.estimate.se_analytic == pytest.approx(via_hand_dict.estimate.se_analytic)


# --- se_kind / cluster_ids / multiway_ids / se_lag validation ------------------------------


# (constructor kwargs, field the error must name, text the message must carry)
_SE_FIELD_REFUSALS = {
    "cluster_without_cluster_ids": ({"se": "cluster"}, "cluster_ids", "cluster_ids"),
    # The "reject the inverse" rule: Rust's `build_configured_spec` sets cluster_ids on
    # the estimator unconditionally, regardless of se_kind, so this combination would be
    # silently accepted and then ignored by the SE formula if we didn't catch it here.
    "cluster_ids_without_cluster": ({"cluster_ids": [0, 1, 2]}, "cluster_ids", "se='cluster'"),
    "multiway_without_multiway_ids": ({"se": "multiway"}, "multiway_ids", "multiway_ids"),
    "multiway_ids_without_multiway": (
        {"multiway_ids": [[0, 1], [2, 3]]},
        "multiway_ids",
        "se='multiway'",
    ),
    "newey_west_without_se_lag": ({"se": "newey_west"}, "se_lag", "se_lag"),
    "panel_cluster_hac_without_se_lag": ({"se": "panel_cluster_hac"}, "se_lag", "se_lag"),
    "se_lag_without_lag_requiring_se": (
        {"se": "cluster", "cluster_ids": [0, 1], "se_lag": 2},
        "se_lag",
        "se_lag",
    ),
}


@pytest.mark.parametrize("case", list(_SE_FIELD_REFUSALS), ids=list(_SE_FIELD_REFUSALS))
def test_se_kind_and_its_required_field_must_be_paired(case):
    kwargs, field, needle = _SE_FIELD_REFUSALS[case]
    with pytest.raises(ValueError, match=field) as exc:
        LinearAdjustment(**kwargs)
    assert needle in str(exc.value)


@pytest.mark.parametrize(
    "kwargs, wire",
    [
        (
            {"se": "cluster", "cluster_ids": [0, 1, 2]},
            {"se_kind": "cluster", "cluster_ids": [0, 1, 2]},
        ),
        ({"se": "newey_west", "se_lag": 3}, {"se_kind": "newey_west", "se_lag": 3}),
    ],
    ids=["cluster", "newey_west"],
)
def test_valid_se_configuration_does_not_raise_and_wires_correctly(kwargs, wire):
    assert LinearAdjustment(**kwargs)._wire() == wire


@pytest.mark.parametrize(
    "cls",
    [PropensityMatching, DistanceMatching, Aipw, GlmAdjustment, IvWald, Iv2Sls],
    ids=lambda c: c.__name__,
)
def test_se_validation_shared_by_every_se_bearing_estimator(cls):
    with pytest.raises(ValueError, match="cluster_ids"):
        cls(se="cluster")
    with pytest.raises(ValueError, match="se='cluster'"):
        cls(cluster_ids=[0, 1])


def test_frontdoor_two_stage_has_no_multiway_or_panel_fields():
    # frontdoor.linear_two_stage's Rust struct only carries cluster_ids (no multiway/panel_times
    # SE machinery); passing those as kwargs must be a plain TypeError (unknown field),
    # not a silently-accepted-then-ignored value.
    with pytest.raises(TypeError, match="unexpected keyword argument .multiway_ids."):
        FrontdoorLinearTwoStage(multiway_ids=[[0, 1]])  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="unexpected keyword argument .panel_times."):
        FrontdoorLinearTwoStage(panel_times=[0, 1])  # type: ignore[call-arg]
    cfg = FrontdoorLinearTwoStage(se="cluster", cluster_ids=[0, 1, 2])
    assert cfg._wire() == {"se_kind": "cluster", "cluster_ids": [0, 1, 2]}


# --- LinearAdjustment fit_kind validation, including the lasso trap ------------------------


_FIT_FIELD_REFUSALS = {
    "ridge_without_fit_lambda": ({"fit": "ridge"}, "fit_lambda"),
    "lasso_without_fit_lambda": ({"fit": "lasso"}, "fit_lambda"),
    "huber_without_fit_c": ({"fit": "huber"}, "fit_c"),
    "fit_lambda_without_ridge_or_lasso": ({"fit": "ols", "fit_lambda": 0.5}, "fit_lambda"),
    "fit_c_without_huber": ({"fit": "ridge", "fit_lambda": 0.5, "fit_c": 1.345}, "fit_c"),
}


@pytest.mark.parametrize("case", list(_FIT_FIELD_REFUSALS), ids=list(_FIT_FIELD_REFUSALS))
def test_fit_kind_and_its_required_parameter_must_be_paired(case):
    kwargs, field = _FIT_FIELD_REFUSALS[case]
    with pytest.raises(ValueError, match=field) as exc:
        LinearAdjustment(**kwargs)
    assert field in str(exc.value)


def test_ridge_and_huber_do_not_carry_the_lasso_se_restriction():
    # Only Lasso permanently omits the analytic SE; Ridge and Huber do not.
    ridge = LinearAdjustment(fit="ridge", fit_lambda=0.5, se="cluster", cluster_ids=[0, 1])
    assert ridge._wire()["fit_kind"] == "ridge"
    huber = LinearAdjustment(fit="huber", fit_c=1.345, se="hc0")
    assert huber._wire()["fit_kind"] == "huber"


def test_lasso_with_se_raises_naming_the_conflicting_fields():
    # The error is a plain ValueError (no typed subclass or field attribute exists), so pin the
    # offending fit and se values it names rather than its explanatory prose.
    with pytest.raises(ValueError, match=r"fit='lasso', se='hc0'"):
        LinearAdjustment(fit="lasso", fit_lambda=0.1, se="hc0")


def test_lasso_without_se_does_not_raise():
    # The recommended pattern: bootstrap-only, no se= requested.
    cfg = LinearAdjustment(fit="lasso", fit_lambda=0.1, bootstrap=500)
    assert cfg._wire() == {"bootstrap_replicates": 500, "fit_kind": "lasso", "fit_lambda": 0.1}


# --- bootstrap / n_strata / caliper positivity ----------------------------------------------


# (constructor, kwargs, field, expected wire; None when the value must be refused)
_NUMERIC_BOUNDS = {
    "bootstrap_negative": (LinearAdjustment, {"bootstrap": -1}, "bootstrap", None),
    # Deliberately non-negative, not strictly positive: bootstrap=0 is the standard way
    # to disable bootstrap replicate computation (matches Rust's own `get_u32`).
    "bootstrap_zero": (
        LinearAdjustment,
        {"bootstrap": 0},
        "bootstrap",
        {"bootstrap_replicates": 0},
    ),
    "n_strata_zero": (PropensityStratification, {"n_strata": 0}, "n_strata", None),
    "n_strata_negative": (PropensityStratification, {"n_strata": -2}, "n_strata", None),
    "propensity_caliper_zero": (PropensityMatching, {"caliper": 0.0}, "caliper", None),
    "distance_caliper_negative": (DistanceMatching, {"caliper": -0.1}, "caliper", None),
}


@pytest.mark.parametrize("case", list(_NUMERIC_BOUNDS), ids=list(_NUMERIC_BOUNDS))
def test_numeric_fields_enforce_their_bounds(case):
    cls, kwargs, field, wire = _NUMERIC_BOUNDS[case]
    if wire is not None:
        assert cls(**kwargs)._wire() == wire
        return
    with pytest.raises(ValueError, match=field) as exc:
        cls(**kwargs)
    assert field in str(exc.value)


# --- GlmOptions: UNSET vs explicit None for ridge_on_separation -----------------------------


def test_glm_options_default_leaves_ridge_on_separation_unset_and_off_the_wire():
    assert GlmOptions()._wire() == {}
    assert GlmOptions().ridge_on_separation is UNSET


@pytest.mark.parametrize(
    "ridge, wire",
    [(None, {"ridge_on_separation": None}), (1e-3, {"ridge_on_separation": 1e-3})],
    ids=["explicit_none", "explicit_float"],
)
def test_glm_options_ridge_on_separation_set_values_are_wired(ridge, wire):
    # Explicit None must be distinguished from "not set": Rust treats an *absent* key as
    # "keep GlmOptions::default()'s Some(1e-4)" but a *present* key with value None as
    # "explicitly clear it to None", so the wire dict must carry the key with value None.
    assert GlmOptions(ridge_on_separation=ridge)._wire() == wire


def test_glm_options_full_wire_and_nesting_in_glm_adjustment():
    opts = GlmOptions(max_iter=25, tol=1e-6, ridge_on_separation=None)
    cfg = GlmAdjustment(family="poisson_log", glm_options=opts)
    assert cfg._wire() == {
        "family": "poisson_log",
        "glm_options": {"max_iter": 25, "tol": 1e-6, "ridge_on_separation": None},
    }


def test_propensity_weighting_only_exposes_bootstrap_and_glm_options():
    cfg = PropensityWeighting(bootstrap=10, glm_options=GlmOptions(max_iter=5))
    assert cfg._wire() == {"bootstrap_replicates": 10, "glm_options": {"max_iter": 5}}
    with pytest.raises(TypeError, match="unexpected keyword argument .se."):
        PropensityWeighting(se="cluster")  # type: ignore[call-arg]


# --- caliper scale (Rust ↔ Python parity) ----------------------------------------------------


@pytest.mark.parametrize(
    "scale, wired",
    [(None, False), ("logit", True), ("raw", True), ("probit", None)],
    ids=["default_logit", "logit", "raw", "unknown_probit"],
)
def test_propensity_matching_caliper_scale_default_wire_and_validation(scale, wired):
    # Unset leaves the wire clean (Rust's own default is `CaliperScale::Logit`); a known scale
    # reaches the wire; an unknown scale is refused.
    kwargs = {} if scale is None else {"caliper_scale": scale}
    if wired is None:
        with pytest.raises(ValueError, match="caliper_scale"):
            PropensityMatching(caliper=0.2, **kwargs)  # type: ignore[arg-type]
        return
    est = PropensityMatching(caliper=0.2, **kwargs)
    assert est.caliper_scale == scale
    wire = est._wire()
    if wired:
        assert wire["caliper_scale"] == scale
    else:
        assert "caliper_scale" not in wire


# --- matching refuses clustered, multiway and HAC standard errors ----------------------------


@pytest.mark.parametrize("cls", [PropensityMatching, DistanceMatching])
@pytest.mark.parametrize("se", ["cluster", "multiway", "newey_west", "panel_cluster_hac"])
def test_matching_refuses_clustered_multiway_and_hac_se(cls, se):
    """No clustered influence function exists for fixed-M nearest-neighbour matching, so
    every dependence-robust ``se`` is refused by Rust (``estimator_inference_mismatch``);
    only the homoskedastic Abadie–Imbens SE is published. See ``docs/capabilities.md``."""
    data, graph = _public_scm()
    n = len(data["z"])
    clusters = [i % 20 for i in range(n)]
    kwargs: dict = {"se": se}
    if se == "cluster":
        kwargs["cluster_ids"] = clusters
    elif se == "multiway":
        kwargs["multiway_ids"] = [clusters, [i % 15 for i in range(n)]]
    else:
        kwargs["se_lag"] = 2
        kwargs["panel_times"] = [i // 20 for i in range(n)]
    cfg = cls(**kwargs)
    with pytest.raises(CausalUnsupportedError) as refused:
        require_success(
            antecedent.analyze(
                data,
                graph=graph,
                query=antecedent.AverageEffect(treatment="t", outcome="y"),
                execution=antecedent.Execution(seed=1),
                refute=False,
                estimator=cfg.estimator_id,
                estimator_config=cfg._wire(),
            )
        )
    assert refused.value.reason_code == "estimator_inference_mismatch"
    assert "matching has no valid cluster, multiway or HAC standard error" in str(refused.value)


def test_a_set_separation_ridge_is_refused_because_no_estimate_keeps_it():
    data, graph = _public_scm()
    with pytest.raises(ValueError, match="ridge_on_separation has no effect on an estimate"):
        antecedent.analyze(
            data,
            graph=graph,
            query=antecedent.AverageEffect("t", "y"),
            estimator=PropensityWeighting(glm_options=GlmOptions(ridge_on_separation=1e-3)),
        )
    # The setting estimation always uses is accepted.
    outcome = antecedent.analyze(
        data,
        graph=graph,
        query=antecedent.AverageEffect("t", "y"),
        estimator=PropensityWeighting(glm_options=GlmOptions(ridge_on_separation=None)),
    )
    assert outcome.refusal is None
