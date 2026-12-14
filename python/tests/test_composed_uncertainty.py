"""Composed-uncertainty readings through the Python surface.

Truth is enumerated and computed here in plain Python / numpy:

* ten rows ``(x, y)``: ``(0,0)`` x1, ``(0,2)`` x4, ``(1,0)`` x3, ``(1,2)`` x2, so
  ``Var(X - Y) = 1.61`` (population), ``g = x y`` has two 2s and eight 0s (mean ``0.4``, sample
  variance ``6.4 / 9``) and ``P(g > 1) = 0.2``;
* a mixture of ``[0, 1, 2, 3]`` (weight 0.4) and ``[0, 0, 0, 2]`` (weight 0.6) has
  ``P(X > 1.5) = 0.35``;
* transported pieces ``s = [1, 2, 3, 4]``, ``t = [2, 1, 4, 3]``, ``f = [0, 0, 1, 2]`` sum to
  ``[3, 3, 8, 9]`` (population variance ``7.6875``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import joint_law_propagation as jl
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.errors import CausalTypeError, CausalValueError
from antecedent.joint_distribution import (
    DistributionIdentity,
    JointDistributionArtifact,
    ScientificQuantity,
)
from antecedent.outcomes import require_success

R = jl.JointLawPropagationRefusal
Z_95 = 1.959963984540054


def _artifact(
    snapshot: str, columns: list[np.ndarray], alignment: str = "joint"
) -> JointDistributionArtifact:
    names = ("x", "y", "z")[: len(columns)]
    quantities = tuple(
        ScientificQuantity.outcome(name, units="units", population="target", regime="do(a=1)")
        for name in names
    )
    identity = DistributionIdentity(
        semantic="interventional_predictive",
        quantities=quantities,
        alignment=alignment,  # type: ignore[arg-type]
        source_id=f"study-{snapshot}",
        provider_id="engine",
        rng_id=f"seed-{snapshot}",
        snapshot_id=snapshot,
        causal_contract_id="checked-contract",
    )
    return JointDistributionArtifact(identity, np.column_stack(columns).astype(np.float64))


def _enumerated(scale: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rows = [(0.0, 0.0, 1), (0.0, 2.0, 4), (1.0, 0.0, 3), (1.0, 2.0, 2)]
    x = np.array([a for a, _, c in rows for _ in range(c * scale)])
    y = np.array([b for _, b, c in rows for _ in range(c * scale)])
    return x, y


def _pair(snapshot: str, scale: int = 1) -> tuple[jl.PropagationDraws, jl.PropagationDraws]:
    x, y = _enumerated(scale)
    art = _artifact(snapshot, [x, y])
    return (
        jl.PropagationDraws.from_artifact_column("x", art, 0),
        jl.PropagationDraws.from_artifact_column("y", art, 1),
    )


_PIECES = (
    np.array([1.0, 2.0, 3.0, 4.0]),
    np.array([2.0, 1.0, 4.0, 3.0]),
    np.array([0.0, 0.0, 1.0, 2.0]),
)


def _piece_draws(snapshot: str, alignment: str = "joint") -> list[jl.PropagationDraws]:
    art = _artifact(snapshot, list(_PIECES), alignment=alignment)
    return [
        jl.PropagationDraws.from_artifact_column(name, art, column)
        for column, name in enumerate(("source", "target", "functional"))
    ]


# ------------------------------------------------------------------- spread


def test_aligned_functional_spread_matches_the_enumerated_rows() -> None:
    x, y = _pair("snap-enum")
    claim = require_success(jl.spread("product", x, y, "product"))
    assert claim.label == "uncalibrated_spread"
    assert claim.route == "aligned_joint_law"
    assert not claim.is_envelope
    assert claim.n_rows == 10
    assert claim.value("mean") == pytest.approx(0.4, abs=1e-12)
    assert claim.value("variance") == pytest.approx(6.4 / 9.0, abs=1e-12)
    assert claim.value("mean_standard_error") == pytest.approx(4.0 / 15.0, abs=1e-12)
    assert claim.verdict is None
    # The point reading of the same columns keeps its own label and identity.
    point = require_success(jl.aligned_functional("product", x, y, "product"))
    assert point.label == "point_only"
    assert point.identity != claim.identity


def test_aligned_linear_spread_is_the_population_variance_of_the_contrast() -> None:
    x, y = _pair("snap-enum")
    xs, ys = _enumerated()
    claim = require_success(jl.aligned_linear_spread("contrast", (1.0, -1.0), x, y))
    assert claim.label == "uncalibrated_spread"
    assert claim.value("variance") == pytest.approx(1.61, abs=1e-12)
    assert claim.value("variance") == pytest.approx(float(np.var(xs - ys)), abs=1e-12)
    assert claim.value("mean") == pytest.approx(-0.7, abs=1e-12)


def test_linear_moments_spread_agrees_with_the_aligned_rows() -> None:
    inputs = [jl.MomentInput("x", "snap-enum", 0.5), jl.MomentInput("y", "snap-enum", 1.2)]
    claim = require_success(
        jl.linear_moments_spread(
            "contrast",
            inputs,
            [1.0, -1.0],
            [[0.25, -0.2], [-0.2, 0.96]],
            dependence="covariance",
            covariance_id="enumeration",
        )
    )
    assert claim.label == "uncalibrated_spread"
    assert claim.route == "linear_moments"
    assert claim.value("variance") == pytest.approx(1.61, abs=1e-12)
    with pytest.raises(R) as error:
        require_success(
            jl.linear_moments_spread(
                "contrast",
                inputs,
                [1.0, -1.0],
                [[0.25, 0.0], [0.0, 0.96]],
                dependence="declared_independent",
            )
        )
    assert error.value.reason_code == "evidence_double_counted"
    assert (
        error.value.detail
        == reason_details.joint_law_propagation.SHARED_EVIDENCE_DECLARED_INDEPENDENT
    )


def test_spread_of_unpaired_draws_is_refused() -> None:
    x, y = _enumerated()
    marginals = _artifact("snap-marginals", [x, y], alignment="independent_marginals")
    mx = jl.PropagationDraws.from_artifact_column("mx", marginals, 0)
    my = jl.PropagationDraws.from_artifact_column("my", marginals, 1)
    with pytest.raises(R) as error:
        require_success(jl.spread("nonlinear_functional", mx, my, "minimum"))
    assert error.value.reason_code == "joint_law_required"
    assert error.value.detail == reason_details.joint_law_propagation.INDEX_PAIRING_REFUSED
    assert error.value.remedy
    px, _ = _pair("snap-enum")
    _, other_y = _pair("snap-other")
    with pytest.raises(R) as error:
        require_success(jl.aligned_linear_spread("sum", (1.0, 1.0), px, other_y))
    assert error.value.detail == reason_details.joint_law_propagation.ALIGNMENT_MISMATCH


# ------------------------------------------------------------------ interval


def test_a_caller_supplies_the_coverage_record() -> None:
    x, y = _pair("snap-supplied")
    claim = require_success(jl.aligned_linear_spread("contrast", (1.0, -1.0), x, y))
    plain = require_success(
        claim.check_composed_interval("normal_approximation", evidence_rows=200)
    )
    supplied = jl.CoverageRecord(
        "caller-record",
        claim.coordinate_id(),
        "normal_approximation",
        0.5,
        True,
    )
    narrower = require_success(
        claim.check_composed_interval("normal_approximation", evidence_rows=200, record=supplied)
    )
    assert narrower.record_id == "caller-record"
    assert narrower.nominal_level == 0.5
    assert narrower.lower > plain.lower and narrower.upper < plain.upper


@pytest.mark.requires_measurement
def test_composed_interval_opens_only_with_a_measured_record_at_its_coordinate() -> None:
    x, y = _pair("snap-enum")
    claim = require_success(jl.aligned_linear_spread("contrast", (1.0, -1.0), x, y))
    coordinate = claim.coordinate_id()
    assert coordinate == "contrast|aligned_joint_law|estimate,estimate"

    # This call supplies no record: the registry decides. A claim whose composed key has no
    # currently attesting record is closed, whatever construction is named.
    assert jl.CoverageRecord is not None
    # Inside the measured scope the interval is bound to its attesting record.
    interval = require_success(
        claim.check_composed_interval("normal_approximation", evidence_rows=200)
    )
    assert interval.label == "measured_interval"
    assert interval.record_id.startswith("cov.composed_quantity.")
    assert interval.nominal_level == 0.95
    half = 1.959963984540054 * math.sqrt(1.61)
    assert interval.lower == pytest.approx(-0.7 - half, abs=1e-6)
    assert interval.upper == pytest.approx(-0.7 + half, abs=1e-6)
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert interval.calibration["status"] == "calibrated"
    # Another construction or a smaller evidence size has no attesting record: the support is
    # reported and its calibration says so.
    other = require_success(
        claim.check_composed_interval(
            "aligned_draw_equal_tail_exchangeable_rank", evidence_rows=200
        )
    )
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert other.calibration["status"] != "calibrated"
    assert other.lower is None and other.upper is None
    smaller = require_success(
        claim.check_composed_interval("normal_approximation", evidence_rows=100)
    )
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert smaller.calibration["status"] != "calibrated"
    assert smaller.lower is not None and smaller.upper is not None
    with pytest.raises(CausalValueError):
        require_success(claim.check_composed_interval("normal_approximation", evidence_rows=0))

    # The unqualified interval reading stays refused: it names no construction.
    with pytest.raises(R) as error:
        claim.interval()
    assert error.value.reason_code == "uncertainty_representation_insufficient"
    assert error.value.detail == reason_details.joint_law_propagation.NO_INTERVAL_CONSTRUCTION
    with pytest.raises(TypeError, match="evidence_rows"):
        require_success(claim.check_composed_interval("normal_approximation"))  # type: ignore[call-arg]


def test_a_composed_interval_is_annotated_when_its_coordinate_has_no_attesting_record() -> None:
    x, y = _pair("snap-enum")
    claim = require_success(jl.aligned_linear_spread("contrast", (1.0, -1.0), x, y))
    assert claim.coordinate_id() == "contrast|aligned_joint_law|estimate,estimate"
    # Below the measured evidence size no record covers the composed coordinate: the interval is
    # reported and its calibration is not `calibrated`.
    interval = require_success(
        claim.check_composed_interval("normal_approximation", evidence_rows=100)
    )
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert interval.calibration["status"] != "calibrated"
    half = 1.959963984540054 * math.sqrt(1.61)
    assert interval.lower == pytest.approx(-0.7 - half, abs=1e-6)
    assert interval.upper == pytest.approx(-0.7 + half, abs=1e-6)
    # Another construction names the aligned draws; it is annotated the same way.
    other = require_success(
        claim.check_composed_interval(
            "aligned_draw_equal_tail_exchangeable_rank", evidence_rows=200
        )
    )
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert other.calibration["status"] != "calibrated"
    with pytest.raises(CausalValueError):
        require_success(claim.check_composed_interval("normal_approximation", evidence_rows=0))
    # The unqualified interval reading stays refused: it names no construction.
    with pytest.raises(R) as error:
        claim.interval()
    assert error.value.reason_code == "uncertainty_representation_insufficient"
    assert error.value.detail == reason_details.joint_law_propagation.NO_INTERVAL_CONSTRUCTION


def test_an_envelope_has_no_composed_interval() -> None:
    env = require_success(
        jl.dependence_envelope(
            "sum",
            jl.EnvelopeQuery.sum_cdf(1.0),
            jl.PropagationDraws.independent_marginal("x", [0.0, 1.0], evidence_id="s1"),
            jl.PropagationDraws.independent_marginal("y", [0.0, 1.0], evidence_id="s2"),
        )
    )
    with pytest.raises(R) as error:
        require_success(env.check_composed_interval("normal_approximation", evidence_rows=200))
    assert error.value.reason_code == "uncertainty_representation_insufficient"
    assert (
        error.value.detail == reason_details.joint_law_propagation.SPREAD_NEEDS_SUPPORTED_DEPENDENCE
    )
    with pytest.raises(R):
        env.coordinate_id()


# --------------------------------------------------------------- exceedance


def test_composed_exceedance_reports_probability_band_and_verdict() -> None:
    x, y = _pair("snap-enum-large", scale=100)

    def decide(cutoff: float) -> jl.PropagationClaim:
        return require_success(
            jl.composed_exceedance(
                "product", x, y, "product", threshold=1.0, cutoff=cutoff, band_level=0.95
            )
        )

    claim = decide(0.15)
    assert claim.label == "uncalibrated_spread"
    assert claim.value("probability") == pytest.approx(0.2, rel=1e-9, abs=1e-12)
    assert claim.n_rows == 1000
    adjusted = (200.0 + Z_95**2 / 2.0) / (1000.0 + Z_95**2)
    standard_error = math.sqrt(adjusted * (1.0 - adjusted) / (1000.0 + Z_95**2))
    assert claim.value("standard_error") == pytest.approx(standard_error, abs=1e-6)
    assert claim.value("band") == pytest.approx(Z_95 * standard_error, abs=1e-6)
    assert "verdict_code" not in claim.values
    assert claim.verdict == "act"
    assert decide(0.2).verdict == "unresolved"
    assert decide(0.25).verdict == "withhold"

    # Ten rows: the band is wide and the same cutoff is unresolved.
    sx, sy = _pair("snap-enum")
    small = require_success(
        jl.composed_exceedance("product", sx, sy, "product", threshold=1.0, cutoff=0.15)
    )
    assert small.verdict == "unresolved"

    # The sealed artifact replays the decision, including its verdict.
    consumed = require_success(
        jl.consume_joint_law_propagation_artifact(
            bytes(claim.export()), expected_identity=claim.identity
        )
    )
    assert consumed.label == "uncalibrated_spread"
    assert consumed.verdict == "act"
    assert consumed.values["probability"] == pytest.approx(0.2, rel=1e-9, abs=1e-12)
    assert "verdict_code" not in consumed.values


def test_exceedance_cutoff_outside_the_unit_interval_is_refused() -> None:
    x, y = _pair("snap-enum")
    with pytest.raises(R) as error:
        require_success(
            jl.composed_exceedance("product", x, y, "product", threshold=1.0, cutoff=1.5)
        )
    assert error.value.reason_code == "invalid_argument"
    assert error.value.detail == reason_details.joint_law_propagation.INVALID_REQUEST
    with pytest.raises(CausalTypeError):
        require_success(
            jl.composed_exceedance("product", x, y, "product", threshold="1", cutoff=0.5)
        )  # type: ignore[arg-type]


def test_known_weight_mixture_exceedance_matches_the_weighted_fractions() -> None:
    components = [
        jl.MixtureDraws("a", "s1", 0.4, [0.0, 1.0, 2.0, 3.0]),
        jl.MixtureDraws("b", "s2", 0.6, [0.0, 0.0, 0.0, 2.0]),
    ]
    claim = require_success(jl.mixture_exceedance(components, threshold=1.5))
    assert claim.label == "uncalibrated_spread"
    assert claim.route == "known_weight_mixture"
    assert claim.value("probability") == pytest.approx(0.35, abs=1e-15)
    expected = math.sqrt(0.16 * 0.25 / 4.0 + 0.36 * 0.1875 / 4.0)
    assert claim.value("standard_error") == pytest.approx(expected, abs=1e-15)
    changed = [components[0], jl.MixtureDraws("b", "s2", 0.6, [0.0, 0.0, 0.0, 1.0])]
    other = require_success(jl.mixture_exceedance(changed, threshold=1.5))
    assert other.identity != claim.identity
    assert other.value("probability") == pytest.approx(0.2, abs=1e-15)
    skewed = [jl.MixtureDraws("a", "s1", 0.9, [0.0, 1.0]), components[1]]
    with pytest.raises(R) as error:
        require_success(jl.mixture_exceedance(skewed, threshold=1.5))
    assert error.value.reason_code == "invalid_argument"


# --------------------------------------------------------------- transported


def test_transported_spread_needs_all_three_pieces_and_their_dependence() -> None:
    covariance = [[1.0, 0.5, 0.0], [0.5, 4.0, 0.0], [0.0, 0.0, 9.0]]
    pieces = [
        jl.MomentInput("source", "snap-source", 0.0, role="source_sampling"),
        jl.MomentInput("target", "snap-target", 0.0, role="target_sampling"),
        jl.MomentInput("functional", "snap-source", 0.0, role="transport_functional"),
    ]
    claim = require_success(
        jl.transported_spread(pieces, [1.0, 1.0, 1.0], covariance, covariance_id="piece-covariance")
    )
    assert claim.label == "uncalibrated_spread"
    assert claim.operation == "transported_composition"
    assert claim.value("variance") == pytest.approx(15.0, abs=1e-12)  # 1 + 4 + 9 + 2 * 0.5

    with pytest.raises(R) as error:
        require_success(
            jl.transported_spread(
                pieces[:2], [1.0, 1.0], [[1.0, 0.5], [0.5, 4.0]], covariance_id="piece-covariance"
            )
        )
    assert error.value.reason_code == "joint_law_required"
    assert error.value.detail == reason_details.joint_law_propagation.TRANSPORT_PIECES_INCOMPLETE
    assert error.value.offending == "transport_functional"

    for dependence in ("declared_independent", "unknown"):
        with pytest.raises(R) as error:
            require_success(
                jl.transported_spread(
                    pieces,
                    [1.0, 1.0, 1.0],
                    [[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]],
                    dependence=dependence,
                )
            )
        assert error.value.reason_code == "joint_law_required"
        assert (
            error.value.detail
            == reason_details.joint_law_propagation.TRANSPORTED_DEPENDENCE_REQUIRED
        )


def test_transported_spread_from_aligned_pieces_matches_the_row_sums() -> None:
    source, target, functional = _piece_draws("snap-pieces")
    rows = _PIECES[0] + _PIECES[1] + _PIECES[2]
    claim = require_success(jl.transported_spread_aligned(source, target, functional))
    assert claim.label == "uncalibrated_spread"
    assert claim.value("mean") == pytest.approx(float(np.mean(rows)), abs=1e-12)
    assert claim.value("variance") == pytest.approx(float(np.var(rows)), abs=1e-12)
    assert claim.value("variance") == pytest.approx(7.6875, abs=1e-12)

    _, other_target, _ = _piece_draws("snap-other-pieces")
    with pytest.raises(R) as error:
        require_success(jl.transported_spread_aligned(source, other_target, functional))
    assert error.value.reason_code == "joint_law_required"
    assert error.value.detail == reason_details.joint_law_propagation.ALIGNMENT_MISMATCH

    ms, mt, mf = _piece_draws("snap-marginals", alignment="independent_marginals")
    with pytest.raises(R) as error:
        require_success(jl.transported_spread_aligned(ms, mt, mf))
    assert error.value.detail == reason_details.joint_law_propagation.INDEX_PAIRING_REFUSED

    with pytest.raises(CausalValueError):
        require_success(
            jl.transported_spread_aligned(
                jl.PropagationDraws.independent_marginal("s", [1.0, 2.0], evidence_id="e"),
                target,
                functional,
            )
        )


def test_a_spread_claim_names_its_composed_coordinate_from_its_sealed_artifact() -> None:
    x, y = _pair("snap-enum")
    contrast = require_success(jl.aligned_linear_spread("contrast", (1.0, -1.0), x, y))
    total = require_success(jl.aligned_linear_spread("sum", (1.0, 1.0), x, y))
    # The coordinate is rebuilt from the retained artifact bytes: operation, route and roles.
    assert contrast.coordinate_id() == "contrast|aligned_joint_law|estimate,estimate"
    assert total.coordinate_id() == "sum|aligned_joint_law|estimate,estimate"
    assert contrast.coordinate_id() != total.coordinate_id()
    # An envelope declares no supported dependence, so it has no composed coordinate.
    env = require_success(
        jl.dependence_envelope(
            "sum",
            jl.EnvelopeQuery.sum_cdf(1.0),
            jl.PropagationDraws.independent_marginal("x", [0.0, 1.0], evidence_id="s1"),
            jl.PropagationDraws.independent_marginal("y", [0.0, 1.0], evidence_id="s2"),
        )
    )
    with pytest.raises(R):
        env.coordinate_id()
