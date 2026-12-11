"""Latent-class (finite mixture) regime effects through the Python facade.

Oracle (the same dataset as ``crates/antecedent-estimate/tests/latent_class_effects.rs``): a
deterministic, exactly balanced two-class design whose classes are so far apart that every
posterior responsibility is exactly 0 or 1 at the generating parameters. The four noise points of
every ``(a, x)`` cell are ``{+0.5, -0.5, +0.25, -0.25}`` (zero sum inside the cell), so the
within-class regression returns the generating coefficients exactly, with residual variance
``0.15625``.

* class ``P`` (24 rows): ``a`` in {0, 1}, ``x`` in {-1, 0, 1}, ``y = a + 0.5 x + e``;
* class ``Q`` (16 rows): ``a`` in {0, 1}, ``x`` in {-1, 1}, ``y = 20 - 2 a - 0.5 x + e``.

So ``pi = (0.6, 0.4)``, ``tau = (1, -2)``, the canonical (ascending ``tau``) order is ``Q, P``
and the mixture-average effect is ``0.6 * 1 + 0.4 * (-2) = -0.2``. Bootstrap calibration is
deliberately NOT measured here.
"""

from __future__ import annotations

import antecedent
import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.errors import CausalSerializationError, CausalTypeError, CausalUnsupportedError
from antecedent.latent_class import (
    LatentClassRefusal,
    consume_latent_class_artifact,
    latent_class_effects,
)

from _refusal import assert_registered_refusal

NOISE = (0.5, -0.5, 0.25, -0.25)
NOISE_VARIANCE = 0.15625


def build() -> dict[str, np.ndarray]:
    y: list[float] = []
    a: list[float] = []
    x: list[float] = []
    cls: list[int] = []

    def push(arm: float, xv: float, mean: float, label: int) -> None:
        for e in NOISE:
            y.append(mean + e)
            a.append(arm)
            x.append(xv)
            cls.append(label)

    for arm in (0.0, 1.0):
        for xv in (-1.0, 0.0, 1.0):
            push(arm, xv, arm + 0.5 * xv, 0)
    for arm in (0.0, 1.0):
        for xv in (-1.0, 1.0):
            push(arm, xv, 20.0 - 2.0 * arm - 0.5 * xv, 1)
    return {"y": np.array(y), "a": np.array(a), "x": np.array(x), "cls": np.array(cls)}


def fit(d: dict[str, np.ndarray] | None = None, **kwargs):
    d = build() if d is None else d
    kwargs.setdefault("classes", 2)
    kwargs.setdefault("within_class_randomization", True)
    kwargs.setdefault("seed", 11)
    kwargs.setdefault("bootstrap_replicates", 0)
    return latent_class_effects(d["y"], d["a"], {"x": d["x"]}, **kwargs)


def test_latent_fit_has_no_row_ceiling_and_replays_beyond_the_former_one() -> None:
    # The oracle dataset repeated 750 times: 30,000 rows with the same fixed point.
    d = {name: np.tile(column, 750) for name, column in build().items()}
    result = fit(d)
    q, p = result.classes
    assert q.effect == pytest.approx(-2.0, abs=1e-6)
    assert q.weight == pytest.approx(0.4, abs=1e-9)
    assert p.effect == pytest.approx(1.0, abs=1e-6)
    assert result.mixture_effect == pytest.approx(-0.2, abs=1e-6)
    assert result.responsibilities.shape == (30_000, 2)
    again = consume_latent_class_artifact(bytes(result.export()), expected_identity=result.identity)
    assert again.identity == result.identity


def test_latent_digest_bound_artifact_needs_the_dataset_and_respects_the_memory_limit() -> None:
    d = build()
    result = fit(d, data_binding="digest")
    bound = bytes(result.export())
    columns = {"outcome": d["y"], "treatment": d["a"], "covariates": {"x": d["x"]}}
    again = consume_latent_class_artifact(bound, expected_identity=result.identity, **columns)
    assert again.identity == result.identity
    with pytest.raises(LatentClassRefusal) as refused:
        consume_latent_class_artifact(bound)
    assert refused.value.detail == reason_details.latent_class.DATA_REQUIRED
    other = {**columns, "outcome": d["y"] + 1e-9}
    with pytest.raises(LatentClassRefusal) as refused:
        consume_latent_class_artifact(bound, **other)
    assert refused.value.detail == reason_details.latent_class.WRONG_CONTRACT
    with pytest.raises(LatentClassRefusal) as refused:
        consume_latent_class_artifact(
            bytes(fit(d).export()),
            execution=antecedent.Execution(limits=antecedent.ResourceLimits(memory_bytes=1_000)),
        )
    assert refused.value.detail == reason_details.latent_class.MEMORY_BUDGET_EXCEEDED


def test_latent_recovers_hand_derived_two_class_fixed_point() -> None:
    result = fit()
    q, p = result.classes
    assert q.effect == pytest.approx(-2.0, abs=1e-8)
    assert q.weight == pytest.approx(0.4, abs=1e-12)
    assert q.intercept == pytest.approx(20.0, abs=1e-8)
    assert q.covariate_coefficients["x"] == pytest.approx(-0.5, abs=1e-8)
    assert q.residual_variance == pytest.approx(NOISE_VARIANCE, abs=1e-8)
    assert p.effect == pytest.approx(1.0, abs=1e-8)
    assert p.weight == pytest.approx(0.6, abs=1e-12)
    assert p.intercept == pytest.approx(0.0, abs=1e-8)
    assert p.covariate_coefficients["x"] == pytest.approx(0.5, abs=1e-8)
    assert result.mixture_effect == pytest.approx(-0.2, abs=1e-8)
    assert q.effective_n == pytest.approx(16.0, abs=1e-8)
    assert p.effective_n == pytest.approx(24.0, abs=1e-8)
    assert result.min_effect_gap == pytest.approx(3.0, abs=1e-8)
    assert result.separation == pytest.approx(1.0, abs=1e-12)
    assert result.mixture_effect_se is None and q.effect_se is None and result.bootstrap is None
    assert sorted(result.class_order) == [0, 1]
    assert all(c.raw_index == result.class_order[c.index] for c in result.classes)


def test_latent_responsibilities_are_the_exact_class_indicators() -> None:
    d = build()
    result = fit(d)
    assert result.responsibilities.shape == (len(d["y"]), 2)
    np.testing.assert_allclose(result.responsibilities.sum(axis=1), 1.0, atol=1e-12)
    # true class P (0) is canonical 1; true class Q (1) is canonical 0.
    canonical = 1 - d["cls"]
    np.testing.assert_array_equal(result.hard_assignment, canonical)
    np.testing.assert_allclose(
        result.responsibilities[np.arange(len(canonical)), canonical], 1.0, atol=1e-12
    )
    assert result.responsibilities_summary.hard_counts == (16, 24)
    assert result.responsibilities_summary.class_means == pytest.approx((0.4, 0.6), abs=1e-12)


def test_latent_log_likelihood_is_non_decreasing_from_a_contaminated_start() -> None:
    d = build()
    labels = [int(1 - c) if i % 4 == 3 else int(c) for i, c in enumerate(d["cls"])]
    result = fit(d, seed=5, initial_labels=labels)
    trace = result.log_likelihood_trace_head
    assert len(trace) >= 3
    for earlier, later in zip(trace, trace[1:], strict=False):
        assert later >= earlier - 1e-9 * (1.0 + abs(earlier))
    assert result.classes[0].effect == pytest.approx(-2.0, abs=1e-8)
    assert result.classes[1].effect == pytest.approx(1.0, abs=1e-8)
    assert result.classes[1].weight == pytest.approx(0.6, abs=1e-12)


def test_latent_label_permutation_gives_identical_canonical_output() -> None:
    d = build()
    truth = [int(c) for c in d["cls"]]
    swapped = [1 - c for c in truth]
    a = fit(d, seed=1, initial_labels=truth)
    b = fit(d, seed=1, initial_labels=swapped)
    for x, y in zip(a.classes, b.classes, strict=True):
        assert x.effect == pytest.approx(y.effect, abs=1e-12)
        assert x.weight == pytest.approx(y.weight, abs=1e-12)
        assert x.intercept == pytest.approx(y.intercept, abs=1e-12)
        assert x.residual_variance == pytest.approx(y.residual_variance, abs=1e-12)
    assert a.mixture_effect == pytest.approx(b.mixture_effect, abs=1e-12)
    # The mapping is retained and records that the raw labels were swapped.
    assert a.class_order == (1, 0)
    assert b.class_order == (0, 1)
    np.testing.assert_allclose(a.responsibilities, b.responsibilities, atol=1e-12)
    np.testing.assert_array_equal(a.hard_assignment, b.hard_assignment)


def test_latent_seeds_and_row_order_do_not_change_the_canonical_result() -> None:
    d = build()
    baseline = fit(d, seed=1)
    for seed in (2, 3, 7, 12345):
        other = fit(d, seed=seed)
        assert other.mixture_effect == pytest.approx(baseline.mixture_effect, abs=1e-9)
        for x, y in zip(baseline.classes, other.classes, strict=True):
            assert x.effect == pytest.approx(y.effect, abs=1e-9)
            assert x.weight == pytest.approx(y.weight, abs=1e-9)
    flipped = {name: column[::-1].copy() for name, column in d.items()}
    rev = fit(flipped, seed=1)
    assert rev.mixture_effect == pytest.approx(baseline.mixture_effect, abs=1e-9)
    np.testing.assert_allclose(baseline.responsibilities, rev.responsibilities[::-1], atol=1e-9)


def test_latent_mixture_effect_is_the_weighted_sum_of_class_effects() -> None:
    result = fit(seed=2)
    weighted = sum(c.weight * c.effect for c in result.classes)
    assert result.mixture_effect == pytest.approx(weighted, abs=1e-12)
    assert sum(c.weight for c in result.classes) == pytest.approx(1.0, abs=1e-12)
    assert weighted == pytest.approx(0.6 - 0.4 * 2.0, abs=1e-8)


def test_latent_bootstrap_is_seeded_label_aligned_and_not_measured() -> None:
    first = fit(seed=7, bootstrap_replicates=60)
    second = fit(seed=7, bootstrap_replicates=60)
    assert first.to_dict() == second.to_dict(), "the same seed replays bit-identically"
    boot = first.bootstrap
    assert boot is not None and boot.requested == 60
    assert boot.succeeded + boot.failed == 60 and boot.succeeded >= 40
    assert first.mixture_effect_se is not None
    other = fit(seed=8, bootstrap_replicates=60)
    assert other.classes[0].effect_se != first.classes[0].effect_se
    assert other.classes[0].effect == pytest.approx(first.classes[0].effect, abs=1e-9)
    assert first.measurement.unit == "capability:design_based.latent_class_effects"
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert first.calibration == "not_measured"
    assert first.inference_claim == "point_with_bootstrap_se"
    assert "not_measured" in first.caveat
    status = {p.name: p.status for p in first.premises}
    assert status["conditional_randomization_within_class"] == "declared"
    assert status["class_weight_and_separation"] == "checked"


def test_latent_bootstrap_standard_errors_track_the_closed_form() -> None:
    first = fit(seed=7, bootstrap_replicates=60)
    # Closed-form OLS standard error of tau inside an exactly balanced class.
    closed_q = (NOISE_VARIANCE / (16.0 * 0.25)) ** 0.5
    closed_p = (NOISE_VARIANCE / (24.0 * 0.25)) ** 0.5
    se_q, se_p = first.classes[0].effect_se, first.classes[1].effect_se
    # Replicate noise for 60 draws is about 9 percent; observed ratios over four seeds are
    # 0.96 to 1.24, so a 0.8 to 1.35 band rejects a mis-scaled (for example sd/sqrt(n)) SE.
    assert se_q is not None and 0.8 * closed_q < se_q < 1.35 * closed_q
    assert se_p is not None and 0.8 * closed_p < se_p < 1.35 * closed_p
    # Mixture effect = sum_k w_k tau_k with the class shares resampled too: the delta-method
    # variance is sum_k w_k^2 se_k^2 + (tau_P - tau_Q)^2 * w_P w_Q / n (n = 40 rows).
    closed_mixture = (
        0.4**2 * closed_q**2 + 0.6**2 * closed_p**2 + (3.0**2) * 0.6 * 0.4 / 40.0
    ) ** 0.5
    assert first.mixture_effect_se is not None
    assert 0.75 * closed_mixture < first.mixture_effect_se < 1.3 * closed_mixture


def test_latent_weak_class_weight_refuses() -> None:
    with pytest.raises(LatentClassRefusal) as caught:
        fit(min_class_weight=0.5)  # the smaller class has weight 0.4
    assert caught.value.detail == reason_details.latent_class.WEAK_CLASS
    assert caught.value.reason_code == "population_not_estimable"
    assert isinstance(caught.value, CausalUnsupportedError)
    assert_registered_refusal(caught.value)


def _noise_free_single_class():
    a, x, y = [], [], []
    for arm in (0.0, 1.0):
        for xv in (-1.0, 0.0, 1.0):
            for _ in range(4):
                y.append(arm + 0.5 * xv)
                a.append(arm)
                x.append(xv)
    return {"y": np.array(y), "a": np.array(a), "x": np.array(x)}


def _mislabelled_start():
    d = build()
    return [int(1 - c) if i % 4 == 3 else int(c) for i, c in enumerate(d["cls"])]


@pytest.mark.parametrize(
    ("run", "detail", "reason_code", "registered"),
    [
        pytest.param(
            lambda: fit(classes=1),
            reason_details.latent_class.DEGENERATE_CLASS,
            None,
            False,
            id="single-class",
        ),
        pytest.param(
            lambda: fit(_noise_free_single_class(), seed=1),
            reason_details.latent_class.DEGENERATE_CLASS,
            "population_not_estimable",
            False,
            id="noise-free-regime",
        ),
        pytest.param(
            lambda: latent_class_effects(
                build()["y"], build()["a"], {"x": build()["x"]}, classes=2, seed=1
            ),
            reason_details.latent_class.RANDOMIZATION_NOT_DECLARED,
            "required_option_missing",
            True,
            id="randomization-not-declared",
        ),
        pytest.param(
            # The class count is declared, not capped: five classes need at least
            # d + K - 1 = 7 distinct treatment-covariate points, and this design has six.
            lambda: fit(classes=5),
            reason_details.latent_class.DESIGN_SUPPORT_TOO_SMALL,
            "design_rank_deficient",
            True,
            id="design-support-too-small",
        ),
        pytest.param(
            lambda: fit({**build(), "a": np.ones_like(build()["a"])}),
            reason_details.latent_class.TREATMENT_CONSTANT,
            "effect_not_identified",
            False,
            id="treatment-constant",
        ),
        pytest.param(
            lambda: fit(seed=1, initial_labels=_mislabelled_start(), max_iterations=1),
            reason_details.latent_class.NOT_CONVERGED,
            "mechanism_fit_not_converged",
            False,
            id="not-converged",
        ),
    ],
)
def test_latent_degenerate_premise_and_configuration_refusals(
    run, detail, reason_code, registered
) -> None:
    with pytest.raises(LatentClassRefusal) as caught:
        run()
    assert caught.value.detail == detail
    if reason_code is not None:
        assert caught.value.reason_code == reason_code
    if registered:
        assert_registered_refusal(caught.value)


def test_latent_artifact_round_trips_with_a_bit_for_bit_refit() -> None:
    result = fit(seed=7, bootstrap_replicates=10)
    again = consume_latent_class_artifact(bytes(result.export()), expected_identity=result.identity)
    assert again.to_dict() == result.to_dict()
    np.testing.assert_array_equal(again.responsibilities, result.responsibilities)
    assert again.identity == result.identity
    assert again.log_likelihood_trace_head == result.log_likelihood_trace_head
    assert result.responsibilities_summary.digest == again.responsibilities_summary.digest
    from_mapping = consume_latent_class_artifact(
        bytes(result.export()), expected_identity=result.identity._wire()
    )
    assert from_mapping.identity == result.identity


def test_latent_artifact_refuses_a_resealed_change_against_retained_identity() -> None:
    original = fit()
    d = build()
    d["y"] = d["y"].copy()
    d["y"][0] += 0.125
    resealed = fit(d)
    assert consume_latent_class_artifact(bytes(resealed.export())).identity == resealed.identity
    with pytest.raises(LatentClassRefusal) as caught:
        consume_latent_class_artifact(bytes(resealed.export()), expected_identity=original.identity)
    assert caught.value.detail == reason_details.latent_class.WRONG_CONTRACT
    assert caught.value.offending == "data"
    assert caught.value.reason_code == "route_not_supported"
    assert_registered_refusal(caught.value)


def test_latent_artifact_corruption_and_type_errors() -> None:
    result = fit()
    corrupt = bytearray(bytes(result.export()))
    corrupt[len(corrupt) // 2] ^= 0xFF
    with pytest.raises(CausalSerializationError):
        consume_latent_class_artifact(bytes(corrupt))
    with pytest.raises(CausalTypeError):
        consume_latent_class_artifact("not bytes")  # type: ignore[arg-type]
    with pytest.raises(CausalTypeError):
        fit(within_class_randomization="yes")  # type: ignore[arg-type]
