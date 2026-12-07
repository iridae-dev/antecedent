"""A bounded worked example, checked against independent normal-update arithmetic."""

import importlib.util
import math
from pathlib import Path

import pytest
from antecedent import design
from antecedent import evidence_ledger as el
from antecedent.outcomes import require_success


def test_assessed_observations_are_reused_with_explicit_overlap_and_references():
    path = Path(__file__).resolve().parents[2] / "examples/python/assess_reuse_observations.py"
    spec = importlib.util.spec_from_file_location("assess_reuse_observations", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run()
    assert result["raw"] > 1.0 and result["adjusted"] < -0.3
    assert result["assumptions"].adjustment_set == ("z",)
    assert result["assumption_report"].available
    assert not result["preflight"].is_blocked
    fit = result["overlap"].fit
    assert fit is not None and fit.converged and not fit.separated
    assert 0 < fit.min < fit.max < 1
    assert all(arm.ess > 50 for arm in fit.arm_ess)
    assert len(result["ranking"].candidates) == 2
    assert all(c.evsi >= 0 for c in result["ranking"].candidates)
    assert result["ranking"].calibration == "not_measured"

    account = result["overlap_account"]
    assert all(pair.overlap == "independent" for pair in account.pairs)
    for key in ("concordant", "conflicting"):
        case = result[key]
        v0, m0 = result["adjusted_variance"], result["adjusted"]
        v, observed = case["variance"], case["estimate"]
        expected_var = 1.0 / (1.0 / v0 + 1.0 / v)
        expected_mean = expected_var * (m0 / v0 + observed / v)
        assert case["borrowed"].mean == pytest.approx(expected_mean)
        assert case["borrowed"].variance == pytest.approx(expected_var)
        assert case["trial_only"].mean == pytest.approx(observed)
        assert case["trial_only"].variance == pytest.approx(v)
        assert case["weak"].mean == pytest.approx(observed * 100.0 / (100.0 + v))
    assert result["conflicting"]["estimate"] > 1.0
    assert result["conflicting"]["borrowed"].mean < result["conflicting"]["trial_only"].mean
    assert abs(result["concordant"]["estimate"] - result["adjusted"]) < 0.3

    # Two equal-variance group estimates reduce to independent sum and difference
    # coordinates. Integrate their likelihood under each declared spread.
    anchor, same = result["concordant"]["group_estimates"]
    different = result["conflicting"]["group_estimates"][0]
    prior_mean, prior_variance = result["adjusted"], result["adjusted_variance"]
    for label, target in (("concordant", same), ("conflicting", different)):
        densities = []
        for spread in (0.0, 1.0):
            conditional_variance = 0.08 + spread**2
            average_variance = prior_variance + conditional_variance / 2.0
            difference_variance = 2.0 * conditional_variance
            exponent = ((anchor + target) / 2.0 - prior_mean) ** 2 / average_variance + (
                anchor - target
            ) ** 2 / difference_variance
            densities.append(
                math.exp(-exponent / 2.0) / math.sqrt(average_variance * difference_variance)
            )
        posterior = result["across_groups"][label]
        assert posterior.tau_posterior == pytest.approx(
            [density / sum(densities) for density in densities]
        )
    assert result["across_groups"]["conflicting"].tau_posterior[1] > 0.99
    assert (
        result["across_groups"]["concordant"].tau_posterior[1]
        < result["across_groups"]["conflicting"].tau_posterior[1]
    )

    with pytest.raises(design.SourceOverlapRefusal):
        require_success(
            design.rank_designs(
                [
                    design.Candidate(
                        "reuse",
                        50,
                        result["checked"].signal,
                        reused_observations=(result["obs_ids"][0],),
                    )
                ],
                decision=result["problem"],
                signal=result["signal"],
            )
        )
    duplicate = result["ledger"].add_source(
        el.SourceDeclaration(
            "overlapping-prior", "prior", observation_ids=(result["trial_ids"][0],)
        )
    )
    with pytest.raises(el.EvidenceLedgerRefusal, match="double"):
        require_success(
            result["ledger"].hierarchical_borrowing(
                "duplicate",
                [el.StudySummary(s, 0.0, 0.08) for s in result["trial_sources"][:2]],
                mean_prior=el.MeanPrior.normal(0.0, 1.0),
                tau_prior=el.TauPrior((0.0,), (1.0,)),
                priors=(duplicate,),
            )
        )
    unknown = result["ledger"].add_source(el.SourceDeclaration("unknown-origin", "prior"))
    with pytest.raises(el.EvidenceLedgerRefusal) as refused:
        require_success(
            result["ledger"].hierarchical_borrowing(
                "unknown",
                [el.StudySummary(s, 0.0, 0.08) for s in result["trial_sources"][:2]],
                mean_prior=el.MeanPrior.normal(0.0, 1.0),
                tau_prior=el.TauPrior((0.0,), (1.0,)),
                priors=(unknown,),
            )
        )
    assert refused.value.reason_code == "evidence_overlap_unknown"
