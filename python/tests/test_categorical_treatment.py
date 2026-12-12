"""Categorical treatments through the Python facade.

Frozen dataset A (rows interleaved on purpose): ``a = [1,3]`` (mean 2), ``b = [4,6,5]`` (mean 5),
``c = [9,7,11,9]`` (mean 9); ``RSS = 12``, ``sigma^2 = 2``. With reference ``a``: ``b_b = 3``,
``b_c = 7`` and ``V = [[5/3, 1], [1, 3/2]]``. Frozen dataset M (ordered ``lo < mid < hi``, three
rows each): ``lo = [3,2,1]``, ``mid = [2,1,0]``, ``hi = [1,0,-1]``, so ``sigma^2 = 1``, every
adjacent step is ``-1`` with variance ``2/3``. Calibration (Type I error, coverage, power) is
deliberately NOT measured here, and the result says so.
"""

from __future__ import annotations

import math

import antecedent
import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.categorical_treatment import (
    CategoricalTreatmentRefusal,
    Direction,
    categorical_effects,
    consume_categorical_effects,
)
from antecedent.errors import (
    CausalCancelledError,
    CausalSerializationError,
    CausalTypeError,
    CausalUnsupportedError,
    CausalValueError,
)
from antecedent.state import CancellationToken

from _refusal import assert_registered_refusal

ROWS = [
    ("c", 9.0),
    ("a", 1.0),
    ("b", 4.0),
    ("c", 7.0),
    ("b", 6.0),
    ("a", 3.0),
    ("c", 11.0),
    ("b", 5.0),
    ("c", 9.0),
]
LEVELS = [r[0] for r in ROWS]
OUTCOME = [r[1] for r in ROWS]
MONO_LEVELS = ["lo"] * 3 + ["mid"] * 3 + ["hi"] * 3
MONO_OUTCOME = [3.0, 2.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0, -1.0]
ORDER = ["lo", "mid", "hi"]


def normal_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def abc(**kwargs):
    kwargs.setdefault("categories", ["a", "b", "c"])
    kwargs.setdefault("reference", "a")
    return categorical_effects(OUTCOME, LEVELS, **kwargs)


def monotone(**kwargs):
    kwargs.setdefault("categories", ORDER)
    kwargs.setdefault("ordered", True)
    kwargs.setdefault("reference", "lo")
    kwargs.setdefault("monotonicity", "non_decreasing")
    return categorical_effects(MONO_OUTCOME, MONO_LEVELS, **kwargs)


def test_categorical_fit_runs_under_the_callers_execution() -> None:
    token = CancellationToken()
    token.cancel()
    with pytest.raises((CategoricalTreatmentRefusal, CausalCancelledError)):
        abc(execution=antecedent.Execution(cancel=token))


def test_categorical_dummy_regression_matches_group_mean_algebra() -> None:
    result = abc()
    assert result.reference == "a"
    assert result.ordered is False
    assert result.level_order == ("a", "b", "c")
    assert dict(result.counts) == {"a": 2, "b": 3, "c": 4}
    assert result.coefficient_names == ("level:b", "level:c")
    assert result.effect("b").estimate == pytest.approx(3.0, abs=1e-9)
    assert result.effect("c").estimate == pytest.approx(7.0, abs=1e-9)
    assert result.effect("b").reference == "a"
    assert result.covariance == pytest.approx(np.array([[5 / 3, 1.0], [1.0, 1.5]]), abs=1e-9)
    assert not result.covariance.flags.writeable
    assert result.effect("c").standard_error == pytest.approx(math.sqrt(1.5), abs=1e-9)
    assert result.effect("c").se == result.effect("c").standard_error
    assert result.effect("c").z == pytest.approx(7.0 / math.sqrt(1.5), abs=1e-9)
    assert result.effect("c").p_value == pytest.approx(normal_p(7.0 / math.sqrt(1.5)), abs=1e-9)
    assert result.monotonicity is None
    assert result.replay == "summary"
    with pytest.raises(KeyError):
        result.effect("a")  # the reference's effect is zero by definition


def test_categorical_omnibus_and_holm_family_match_closed_forms() -> None:
    result = abc(pairs=[("b", "c")])
    statistic = 319.0 / 9.0
    assert result.omnibus.statistic == pytest.approx(statistic, abs=1e-9)
    assert result.omnibus.degrees_of_freedom == 2
    assert result.omnibus.p_value == pytest.approx(math.exp(-statistic / 2.0), abs=1e-9)
    assert result.omnibus.null == "every level has the reference level's effect"
    assert result.family_size == 3
    pair = result.pair("b", "c")
    assert pair.estimate == pytest.approx(4.0, abs=1e-9)
    # The pair variance needs the off-diagonal: 5/3 + 3/2 - 2 = 7/6 (the naive sum is 19/6).
    assert pair.standard_error**2 == pytest.approx(7.0 / 6.0, abs=1e-9)
    p_b = normal_p(3.0 / math.sqrt(5.0 / 3.0))
    p_c = normal_p(7.0 / math.sqrt(1.5))
    p_pair = normal_p(4.0 / math.sqrt(7.0 / 6.0))
    holm_c = min(1.0, 3.0 * p_c)
    holm_pair = max(holm_c, min(1.0, 2.0 * p_pair))
    holm_b = max(holm_pair, p_b)
    assert result.effect("c").p_holm == pytest.approx(holm_c, abs=1e-9)
    assert pair.p_holm == pytest.approx(holm_pair, abs=1e-9)
    assert result.effect("b").p_holm == pytest.approx(holm_b, abs=1e-9)


def test_categorical_unordered_level_permutation_is_invariant() -> None:
    forward = abc()
    permuted = abc(categories=["c", "a", "b"])
    assert permuted.level_order == ("a", "b", "c")
    assert permuted.identity == forward.identity
    assert np.array_equal(permuted.covariance, forward.covariance)
    assert permuted.effects == forward.effects


def test_categorical_ordered_scale_is_part_of_the_estimand() -> None:
    unordered = abc()
    ordered = abc(ordered=True)
    reversed_scale = abc(ordered=True, categories=["c", "b", "a"])
    assert ordered.level_order == ("a", "b", "c")
    assert reversed_scale.level_order == ("c", "b", "a")
    assert ordered.identity.level_scale_id != unordered.identity.level_scale_id
    assert reversed_scale.identity.level_scale_id != ordered.identity.level_scale_id
    with pytest.raises(CausalValueError):
        categorical_effects(OUTCOME, LEVELS, ordered=True)  # the order is the scale


def test_categorical_monotonicity_test_and_its_null() -> None:
    result = monotone()
    mono = result.monotonicity
    assert mono is not None
    assert mono.direction is Direction.NON_DECREASING
    assert mono.null == (
        "every adjacent step of the adjusted level effects is non-negative (non-decreasing)"
    )
    assert [(s.from_level, s.to_level) for s in mono.steps] == [("lo", "mid"), ("mid", "hi")]
    for step in mono.steps:
        assert step.difference == pytest.approx(-1.0, abs=1e-9)
        assert step.standard_error**2 == pytest.approx(2.0 / 3.0, abs=1e-9)
    assert mono.statistic == pytest.approx(-math.sqrt(1.5), abs=1e-9)
    # p = min(1, 2 Phi(-sqrt(3/2))) = erfc(sqrt(3/4)): conservative union-intersection bound.
    assert mono.p_value == pytest.approx(math.erfc(math.sqrt(0.75)), abs=1e-9)
    assert mono.conservative is True
    assert mono.measurement.unit == "capability:design_based.categorical_treatment_declared"
    assert any("failing to reject does not prove" in c for c in result.caveats)
    flipped = monotone(monotonicity=Direction.NON_INCREASING).monotonicity
    assert flipped is not None
    assert flipped.direction is Direction.NON_INCREASING
    assert flipped.null != mono.null
    assert flipped.statistic == pytest.approx(math.sqrt(1.5), abs=1e-9)
    assert flipped.p_value == pytest.approx(1.0, abs=1e-9)


def test_categorical_calibration_is_not_measured_and_says_so() -> None:
    result = abc()
    assert result.measurement.unit == "capability:design_based.categorical_treatment_declared"
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert result.calibration == "not_measured"
    assert result.inference_claim == "asymptotic_wald_calibration_not_measured"
    summary = result.to_dict()
    assert summary["calibration"] == "not_measured"
    assert summary["table"][0]["level"] == "a"
    assert summary["table"][0]["estimate"] == 0.0
    assert [row["rows"] for row in summary["table"]] == [2, 3, 4]


def test_categorical_sparse_absent_and_undeclared_levels_refuse() -> None:
    with pytest.raises(CategoricalTreatmentRefusal) as absent:
        abc(categories=["a", "b", "c", "d"])
    assert isinstance(absent.value, CausalUnsupportedError)
    assert absent.value.reason_code == "arm_not_populated"
    assert absent.value.detail == reason_details.categorical_treatment.ABSENT_LEVEL
    assert "`d`" in str(absent.value)
    assert_registered_refusal(absent.value)

    with pytest.raises(CategoricalTreatmentRefusal) as sparse:
        abc(min_level_rows=3)
    assert sparse.value.detail == reason_details.categorical_treatment.SPARSE_LEVEL
    assert "`a`" in str(sparse.value)

    with pytest.raises(CategoricalTreatmentRefusal) as undeclared:
        abc(categories=["a", "b"], reference="a")
    assert undeclared.value.reason_code == "invalid_argument"
    assert undeclared.value.detail == reason_details.categorical_treatment.UNDECLARED_LEVEL

    with pytest.raises(CategoricalTreatmentRefusal) as reference:
        abc(reference="q")
    assert reference.value.detail == reason_details.categorical_treatment.UNKNOWN_REFERENCE

    with pytest.raises(CategoricalTreatmentRefusal) as unordered:
        abc(monotonicity="non_decreasing")
    assert unordered.value.reason_code == "route_not_supported"
    assert (
        unordered.value.detail == reason_details.categorical_treatment.MONOTONICITY_REQUIRES_ORDERED
    )

    with pytest.raises(CategoricalTreatmentRefusal) as pair:
        abc(pairs=[("a", "zzz")])
    assert pair.value.detail == reason_details.categorical_treatment.UNKNOWN_LEVEL


def test_categorical_input_validation_is_typed() -> None:
    with pytest.raises(CausalTypeError):
        categorical_effects(OUTCOME, "abc")  # type: ignore[arg-type]
    with pytest.raises(CausalValueError):
        abc(covariance="cluster")
    with pytest.raises(CausalValueError):
        abc(monotonicity="sideways")
    with pytest.raises(CausalTypeError):
        abc(min_level_rows=2.5)  # type: ignore[arg-type]
    with pytest.raises(CausalTypeError):
        consume_categorical_effects("not bytes")  # type: ignore[arg-type]


def test_categorical_artifact_round_trip_recomputes_everything() -> None:
    result = monotone(pairs=[("lo", "hi")])
    again = consume_categorical_effects(bytes(result.export()), expected_identity=result.identity)
    assert again.effects == result.effects
    assert again.pairs == result.pairs
    assert again.omnibus == result.omnibus
    assert again.monotonicity == result.monotonicity
    assert again.counts == result.counts
    assert np.array_equal(again.covariance, result.covariance)
    assert again.identity == result.identity
    mapped = consume_categorical_effects(
        bytes(result.export()), expected_identity=result.to_dict()["identity"]
    )
    assert mapped.identity == result.identity


def test_categorical_robust_covariance_embeds_a_summary_and_replays() -> None:
    model = abc()
    robust = abc(covariance="hc1")
    assert robust.replay == "robust_summary"
    assert not np.allclose(robust.covariance, model.covariance)
    # HC1 against the independent sandwich on the frozen design (intercept, b, c).
    design = np.array([[1.0, lv == "b", lv == "c"] for lv in LEVELS], dtype=float)
    expected = sandwich(design, np.asarray(OUTCOME), "hc1")[1:, 1:]
    assert robust.covariance == pytest.approx(expected, rel=1e-9, abs=1e-12)
    wrong = sandwich(design, np.asarray(OUTCOME), "hc0")[1:, 1:]
    assert not np.allclose(robust.covariance, wrong, rtol=1e-6)
    assert robust.effect("c").estimate == pytest.approx(7.0, abs=1e-9)
    again = consume_categorical_effects(bytes(robust.export()), expected_identity=robust.identity)
    assert np.array_equal(again.covariance, robust.covariance)


def sandwich(x: np.ndarray, y: np.ndarray, kind: str) -> np.ndarray:
    """Independent HC0-HC3 covariance of the full coefficient vector."""
    n, p = x.shape
    ginv = np.linalg.inv(x.T @ x)
    e = y - x @ (ginv @ (x.T @ y))
    h = np.einsum("ij,jk,ik->i", x, ginv, x)
    weight = {
        "hc0": np.ones(n),
        "hc1": np.full(n, n / (n - p)),
        "hc2": 1.0 / (1.0 - h),
        "hc3": 1.0 / (1.0 - h) ** 2,
    }[kind]
    return ginv @ (x.T * (weight * e * e)) @ x @ ginv


def _robust_fixture():
    n = 30_000
    rng = np.random.default_rng(7)
    labels = np.array(["a", "b", "c"])[np.arange(n) % 3]
    shift = {"a": 0.0, "b": 1.0, "c": -2.0}
    outcome = np.array([shift[label] for label in labels]) + (0.5 + rng.random(n)) * rng.normal(
        size=n
    )
    return n, labels, outcome


@pytest.mark.parametrize("kind", ["hc0", "hc1", "hc2", "hc3"])
def test_categorical_robust_covariance_matches_an_independent_sandwich(kind) -> None:
    n, labels, outcome = _robust_fixture()
    result = categorical_effects(outcome, labels, reference="a", covariance=kind)
    design = np.column_stack([np.ones(n), labels == "b", labels == "c"]).astype(float)
    expected = sandwich(design, outcome, kind)[1:, 1:]
    assert result.covariance == pytest.approx(expected, rel=1e-8, abs=1e-14)


@pytest.mark.parametrize("kind", ["hc0", "hc1", "hc2", "hc3"])
def test_categorical_robust_fit_has_no_row_ceiling_and_a_fixed_size_replayable_artifact(
    kind,
) -> None:
    _, labels, outcome = _robust_fixture()
    result = categorical_effects(outcome, labels, reference="a", covariance=kind)
    assert result.replay == "robust_summary"
    # The artifact is a summary of fixed size, and a fresh consumer replays it bit for bit.
    assert len(bytes(result.export())) < 64 * 1024
    again = consume_categorical_effects(bytes(result.export()), expected_identity=result.identity)
    assert np.array_equal(again.covariance, result.covariance)


def test_categorical_consume_respects_the_memory_limit() -> None:
    result = abc(covariance="hc1")
    assert consume_categorical_effects(
        bytes(result.export()),
        execution=antecedent.Execution(limits=antecedent.ResourceLimits(memory_bytes=10_000_000)),
    ).identity == (result.identity)
    with pytest.raises(CategoricalTreatmentRefusal) as refused:
        consume_categorical_effects(
            bytes(result.export()),
            execution=antecedent.Execution(limits=antecedent.ResourceLimits(memory_bytes=1)),
        )
    assert refused.value.detail == reason_details.categorical_treatment.MEMORY_BUDGET_EXCEEDED


def test_categorical_resealed_change_is_refused_against_the_retained_identity() -> None:
    original = monotone()
    cases = {
        "level_scale": monotone(reference="mid"),
        "family": monotone(pairs=[("lo", "hi")]),
        "design": monotone(covariance="hc0"),
    }
    for offending, changed in cases.items():
        assert consume_categorical_effects(bytes(changed.export())).identity == changed.identity
        with pytest.raises(CategoricalTreatmentRefusal) as refused:
            consume_categorical_effects(
                bytes(changed.export()), expected_identity=original.identity
            )
        assert refused.value.reason_code == "route_not_supported"
        assert refused.value.detail == reason_details.categorical_treatment.WRONG_CONTRACT
        assert refused.value.offending == offending
        assert_registered_refusal(refused.value)


def test_categorical_corrupt_artifact_raises_a_serialization_error() -> None:
    data = bytearray(bytes(abc().export()))
    data[len(data) // 2] ^= 0xFF
    with pytest.raises(CausalSerializationError):
        consume_categorical_effects(bytes(data))
    with pytest.raises(CausalSerializationError):
        consume_categorical_effects(b"")


# ------------------------------------------------------------------------ posterior section
#
# The Bayesian counterpart under a declared prior, against a pure-numpy normal-equations
# reference computed here: Lambda_n = Lambda_0 + X'X, m_n = Lambda_n^-1 X'y, a_n = a_0 + n/2,
# b_n = b_0 + (y'y - X'y . m_n) / 2, and w'beta is Student-t with 2 a_n degrees of freedom,
# location w'm_n and squared scale (b_n / a_n) w' Lambda_n^-1 w.

from antecedent.categorical_treatment import CategoricalPosteriorPrior  # noqa: E402

PRIOR = CategoricalPosteriorPrior(
    level_precision=1.0, nuisance_precision=0.5, variance_shape=2.0, variance_scale=1.0
)


def _posterior_reference(levels, outcome, order, reference, weights):
    y = np.asarray(outcome)
    x = np.array(
        [[1.0] + [float(lv == name) for name in order if name != reference] for lv in levels]
    )
    lam = np.diag([0.5] + [1.0] * (len(order) - 1))
    ln = lam + x.T @ x
    m = np.linalg.solve(ln, x.T @ y)
    a_n = 2.0 + len(y) / 2
    b_n = 1.0 + 0.5 * (y @ y - (x.T @ y) @ m)
    w = np.asarray(weights, dtype=float)
    return w @ m, math.sqrt(b_n / a_n * (w @ np.linalg.inv(ln) @ w)), 2 * a_n


def _student_t_mass(location: float, scale: float, df: float, lower: float, upper: float) -> float:
    """Mass of ``location + scale * T(df)`` on ``[lower, upper]`` by Simpson's rule on the density."""
    log_norm = math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0) - 0.5 * math.log(df * math.pi)

    def density(x: float) -> float:
        z = (x - location) / scale
        return math.exp(log_norm - (df + 1.0) / 2.0 * math.log1p(z * z / df)) / scale

    steps = 20_000
    h = (upper - lower) / steps
    total = density(lower) + density(upper)
    total += 4.0 * sum(density(lower + (2 * i - 1) * h) for i in range(1, steps // 2 + 1))
    total += 2.0 * sum(density(lower + 2 * i * h) for i in range(1, steps // 2))
    return total * h / 3.0


def test_the_posterior_section_matches_the_normal_equations_reference() -> None:
    result = abc(pairs=[("b", "c")], posterior=PRIOR)
    posterior = result.posterior
    assert posterior is not None
    for level, weights in (("b", [0, 1, 0]), ("c", [0, 0, 1])):
        location, scale, df = _posterior_reference(LEVELS, OUTCOME, ["a", "b", "c"], "a", weights)
        got = posterior.effect(level)
        assert got.location == pytest.approx(location, abs=1e-9)
        assert got.scale == pytest.approx(scale, abs=1e-9)
        assert got.degrees_of_freedom == pytest.approx(df)
        assert got.mean == pytest.approx(location, abs=1e-9)
        assert _student_t_mass(location, scale, df, *got.interval) == pytest.approx(0.95, abs=1e-9)
    location, scale, _ = _posterior_reference(LEVELS, OUTCOME, ["a", "b", "c"], "a", [0, -1, 1])
    pair = posterior.pair("b", "c")
    assert pair.location == pytest.approx(location, abs=1e-9)
    assert pair.scale == pytest.approx(scale, abs=1e-9)


def test_the_posterior_states_its_estimand_prior_and_standing_and_reports_its_interval() -> None:
    result = abc(posterior=PRIOR)
    posterior = result.posterior
    assert posterior is not None
    assert posterior.estimand.startswith("superpopulation_dummy_coefficient_contrast")
    assert posterior.measurement.unit == "capability:design_based.categorical_treatment_declared"
    assert posterior.supported is False
    assert posterior.prior == PRIOR
    assert abc().posterior is None
    for level in ("b", "c"):
        effect = posterior.effect(level)
        lower, upper = effect.interval
        # The equal-tailed interval of a Student-t law is symmetric about its location.
        assert 0.5 * (lower + upper) == pytest.approx(effect.location, abs=1e-9)
        assert lower < effect.location < upper
    assert [e["interval"] for e in result.to_dict()["posterior"]["effects"]] == [
        list(posterior.effect(level).interval) for level in ("b", "c")
    ]


def test_the_ordered_posterior_reports_its_monotonicity_bounds() -> None:
    result = monotone(posterior=PRIOR)
    mono = result.posterior.monotonicity
    assert mono is not None and mono.direction is Direction.NON_DECREASING
    assert mono.step_probabilities == pytest.approx((0.326276314774, 0.141277992926), abs=1e-9)
    assert mono.lower_bound == pytest.approx(0.0, abs=1e-12)
    assert mono.upper_bound == pytest.approx(0.141277992926, abs=1e-9)


def test_the_ordered_posterior_round_trips_through_its_artifact() -> None:
    result = monotone(posterior=PRIOR)
    again = consume_categorical_effects(bytes(result.export()), expected_identity=result.identity)
    assert again.posterior == result.posterior


def test_an_invalid_posterior_prior_is_a_typed_refusal() -> None:
    bad = CategoricalPosteriorPrior(
        level_precision=0.0, nuisance_precision=0.5, variance_shape=2.0, variance_scale=1.0
    )
    with pytest.raises(CategoricalTreatmentRefusal) as caught:
        abc(posterior=bad)
    assert_registered_refusal(caught.value)
    assert caught.value.reason_code == "invalid_argument"
    with pytest.raises(CausalTypeError):
        abc(posterior={"level_precision": 1.0})
