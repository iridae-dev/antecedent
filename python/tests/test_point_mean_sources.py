"""Point-only mean readings of a trial contrast and a dose grid."""

import pytest
from antecedent.joint_distribution import ScientificQuantity
from antecedent.transport._smoothed_dose import SmoothedDoseGridPoint
from antecedent.transport._smoothed_dose_learners import SmoothedDoseLearnersEstimate
from antecedent.transport._trial_aipw_learners import TrialAipwLearnersEstimate


def _quantity(functional: str = "mean") -> ScientificQuantity:
    return ScientificQuantity.of(
        "outcome",
        "y",
        units="outcome",
        population="target",
        regime="do(a=1)-do(a=0)",
        functional=functional,
    )


def _trial_contrast() -> TrialAipwLearnersEstimate:
    return TrialAipwLearnersEstimate(
        estimate=2.0,
        overlap={},
        diagnostics={},
        provenance=(),
        external_nuisances_unverified=True,
        route="TrialAipwLearnerTransport",
        program_identity="abc",
        claim="point_only",
        calibration="not_measured",
        receipts=(),
    )


def _dose_grid() -> SmoothedDoseLearnersEstimate:
    point = SmoothedDoseGridPoint(0.0, 1.0, 1.0, 0.0, {}, {}, {}, 0.0)
    other = SmoothedDoseGridPoint(1.0, 3.0, 3.0, 0.0, {}, {}, {}, 9.0)
    return SmoothedDoseLearnersEstimate(
        grid=(point, other),
        uncertainty={},
        overlap={},
        diagnostics={},
        provenance=(),
        folds={},
        external_nuisances_unverified=True,
        route="SmoothedDoseLearnerTransport",
        program_identity="dose",
        claim="point_only",
        calibration="not_measured",
        variable_names=("a", "y"),
        receipts=(),
    )


@pytest.mark.parametrize(
    ("estimate", "functional", "means", "regime_ids"),
    [
        (_trial_contrast, "mean_difference", (2.0,), None),
        (
            _dose_grid,
            "mean",
            (1.0, 3.0),
            ["do(a=1)-do(a=0):dose=0.0", "do(a=1)-do(a=0):dose=1.0"],
        ),
    ],
    ids=["trial-contrast", "dose-grid"],
)
def test_a_point_estimate_is_read_as_one_mean_per_coordinate(
    estimate, functional, means, regime_ids
) -> None:
    source = estimate().as_mean_source(quantity=_quantity(functional))
    assert source.means == means
    if regime_ids is None:
        assert source.coordinates[0].functional_id == functional
        # A trial contrast is one mean, attested by its program and never verified.
        assert source.provider_id == "abc"
        assert source.trust == "externally_attested"
    else:
        assert [item.regime_id for item in source.coordinates] == regime_ids
        assert source.coordinates[0].units == "outcome"
