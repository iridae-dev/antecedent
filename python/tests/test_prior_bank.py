"""Prior-bank catalog filter smoke (P4A)."""

from __future__ import annotations

import math

import antecedent
import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent.outcomes import require_success

from _refusal import assert_registered_refusal


def _confounded(n: int = 120, seed: int = 7):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (z + rng.normal(size=n) > 0).astype(np.float64)
    y = 2.0 * t + z + 0.25 * rng.normal(size=n)
    return {"z": z, "t": t, "y": y}, [("z", "t"), ("z", "y"), ("t", "y")]


def _meta(
    artifact_id: str,
    *,
    outcome: str = "y",
    identification: str = "NonparametricallyIdentified",
) -> antecedent.priors.PriorSourceMeta:
    return antecedent.priors.PriorSourceMeta(
        artifact_id=artifact_id,
        estimand=antecedent.priors.EstimandFingerprint(
            query_kind="ate", treatment="t", outcome=outcome
        ),
        identification=identification,
        design=(
            antecedent.priors.DesignVariable(name="t", role="treatment"),
            antecedent.priors.DesignVariable(name="y", role="outcome"),
            antecedent.priors.DesignVariable(name="z", role="covariate"),
        ),
    )


def _unnamed_artifact_bytes() -> bytes:
    art = antecedent.inference.PosteriorArtifact(
        n_draws=3,
        mean=[0.0, 1.0, 2.0],
        sd=[1.0, 1.0, 0.1],
        # Three draws per quantity at (mean - sd, mean, mean + sd): the sample mean and SD are
        # the summaries and the type-7 quantiles are mean -/+ 0.95 sd.
        q025=[-0.95, 0.05, 1.905],
        q975=[0.95, 1.95, 2.095],
        draws=[-1.0, 0.0, 1.0, 0.0, 1.0, 2.0, 1.9, 2.0, 2.1],
        backend_id="laplace",
        identification="NonparametricallyIdentified",
        quantity_names=["coef_0", "coef_1", "ate"],
        unevaluable_mass=0.0,
    )
    return bytes(antecedent.inference.encode_posterior_artifact(art))


def _summary_only_artifact_bytes(*, ate_mean: float = 2.0, ate_sd: float = 0.2) -> bytes:
    """Build a draws-free artifact from posterior moments alone.

    Mirrors ``_unnamed_artifact_bytes`` but for a caller who only holds mean/sd/
    quantiles (e.g. from a conjugate update computed elsewhere) and has no draws
    array to supply.
    """
    art = antecedent.inference.PosteriorArtifact.from_moments(
        n_draws=64,
        mean=[0.0, 1.0, ate_mean],
        sd=[1.0, 1.0, ate_sd],
        q025=[-1.0, 0.0, ate_mean - 2.0 * ate_sd],
        q975=[1.0, 2.0, ate_mean + 2.0 * ate_sd],
        backend_id="conjugate",
        identification="NonparametricallyIdentified",
        quantity_names=["coef_0", "coef_1", "ate"],
        treatment_contrast=1.0,
        unevaluable_mass=0.0,
    )
    assert list(art.draws) == []
    return bytes(antecedent.inference.encode_posterior_artifact(art))


def test_catalog_filter_accept_reject_partial():
    data, edges = _confounded()
    result = require_success(
        antecedent.analyze(
            data,
            graph=edges,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(n_draws=48),
            refute=False,
            execution=antecedent.Execution(seed=11),
        )
    )
    assert result.posterior is not None
    artifact = bytes(result.export(quantity="posterior"))
    names = list(antecedent.inference.decode_posterior_artifact(artifact).quantity_names)
    assert any(n == "intercept" or n.startswith("coef_") for n in names)
    assert "ate" in names
    # Fitting path should emit durable names, not only coef_{i}.
    assert "intercept" in names or any(n.startswith("coef_") and not n[5:].isdigit() for n in names)

    matching = antecedent.priors.PriorSource(meta=_meta("match"), artifact=artifact)
    wrong = antecedent.priors.PriorSource(meta=_meta("wrong", outcome="other_y"))
    unnamed = antecedent.priors.PriorSource(
        meta=_meta("unnamed"), artifact=_unnamed_artifact_bytes()
    )

    catalog = antecedent.priors.PriorCatalog.from_sources([matching, wrong, unnamed])
    reports = catalog.compatible_with(
        query=antecedent.AverageEffect(treatment="t", outcome="y"),
        variables=["t", "y", "z"],
    )
    by_id = {r.artifact_id: r for r in reports}
    assert by_id["match"].status == "compatible", by_id["match"]
    assert by_id["wrong"].status == "rejected"
    assert by_id["wrong"].reason is not None
    assert by_id["wrong"].reason.get("code") == "estimand_mismatch"
    assert by_id["unnamed"].status == "partial"
    assert "durable_coef_names" in by_id["unnamed"].missing
    assert "ate" in by_id["unnamed"].mappable


def test_meta_cbor_round_trip():
    meta = _meta("rt")
    back = antecedent.priors.PriorSourceMeta.from_cbor(meta.to_cbor())
    assert back.artifact_id == "rt"
    assert back.estimand.treatment == "t"
    assert len(back.design) == 3


def test_rank_orders_usable():
    reports = [
        antecedent.priors.CompatibilityReport(status="compatible", artifact_id="a"),
        antecedent.priors.CompatibilityReport(
            status="partial",
            artifact_id="b",
            missing=("durable_coef_names",),
            mappable=("ate",),
        ),
        antecedent.priors.CompatibilityReport(
            status="rejected",
            artifact_id="c",
            reason={"code": "estimand_mismatch"},
        ),
    ]
    catalog = antecedent.priors.PriorCatalog()
    ranked = catalog.rank(reports, {"b": 0.9, "a": 0.1})
    assert [r.artifact_id for r in ranked] == ["b", "a"]


def test_effect_prior_transfer_shrinks_toward_source():
    """Source A (Z confounder) → target B (+W); EffectFunctional moves mean vs baseline."""
    rng = np.random.default_rng(21)
    n = 160
    z = rng.normal(size=n)
    t = (z + rng.normal(size=n) > 0).astype(np.float64)
    y = 2.0 * t + z + 0.2 * rng.normal(size=n)
    data_a = {"z": z, "t": t, "y": y}
    edges_a = [("z", "t"), ("z", "y"), ("t", "y")]

    source = require_success(
        antecedent.analyze(
            data_a,
            graph=edges_a,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(n_draws=64, backend="conjugate", prior_scale=10.0),
            refute=False,
            execution=antecedent.Execution(seed=3),
        )
    )
    assert source.posterior is not None
    artifact = bytes(source.export(quantity="posterior"))
    source_mean = float(source.posterior.effect_mean)

    w = rng.normal(size=n)
    # Different DGP so weakly informative baseline sits away from source ATE≈2.
    # W confounds T and Y so the target design has an extra coefficient.
    t_b = ((z + w + rng.normal(size=n)) > 0).astype(np.float64)
    y_b = 0.5 * t_b + z + 0.3 * w + 0.2 * rng.normal(size=n)
    data_b = {"z": z, "w": w, "t": t_b, "y": y_b}
    edges_b = [("z", "t"), ("z", "y"), ("w", "t"), ("w", "y"), ("t", "y")]

    baseline = require_success(
        antecedent.analyze(
            data_b,
            graph=edges_b,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(n_draws=64, backend="conjugate", prior_scale=10.0),
            refute=False,
            execution=antecedent.Execution(seed=5),
        )
    )
    assert baseline.posterior is not None
    baseline_mean = float(baseline.posterior.effect_mean)

    mapped = require_success(
        antecedent.analyze(
            data_b,
            graph=edges_b,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(
                n_draws=64,
                backend="conjugate",
                prior_from=artifact,
                mapping=antecedent.priors.PriorMapping.effect_functional("ate"),
            ),
            refute=False,
            execution=antecedent.Execution(seed=5),
        )
    )
    assert mapped.posterior is not None
    mapped_mean = float(mapped.posterior.effect_mean)

    # Effect prior should pull the posterior toward the source ATE vs weak baseline.
    assert abs(mapped_mean - source_mean) < abs(baseline_mean - source_mean)

    # Unset mapping must auto-pick EffectFunctional (not silent coef_i→coef_i).
    auto = require_success(
        antecedent.analyze(
            data_b,
            graph=edges_b,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(
                n_draws=64,
                backend="conjugate",
                prior_from=artifact,
            ),
            refute=False,
            execution=antecedent.Execution(seed=5),
        )
    )
    assert auto.posterior is not None
    auto_mean = float(auto.posterior.effect_mean)
    assert abs(auto_mean - source_mean) < abs(baseline_mean - source_mean)

    with pytest.raises(antecedent.CausalError) as caught:
        require_success(
            antecedent.analyze(
                data_b,
                graph=edges_b,
                query=antecedent.AverageEffect(treatment="t", outcome="y"),
                inference=antecedent.Bayesian(
                    n_draws=32,
                    backend="conjugate",
                    prior_from=artifact,
                    mapping=antecedent.priors.PriorMapping.identical(),
                ),
                refute=False,
                execution=antecedent.Execution(seed=5),
            )
        )
    assert_registered_refusal(caught.value)


def test_summary_only_artifact_round_trips_and_hydrates_prior():
    """A draws-free artifact (``PosteriorArtifact.from_moments``) round-trips through
    encode/decode without inventing draws, and ``Bayesian(prior_from=...)`` hydrates
    from it end to end — hydrate only ever reads posterior mean/sd, never draws.
    """
    artifact_bytes = _summary_only_artifact_bytes(ate_mean=2.0, ate_sd=0.2)

    decoded = antecedent.inference.decode_posterior_artifact(artifact_bytes)
    assert list(decoded.draws) == []
    assert decoded.n_draws == 64
    assert list(decoded.quantity_names) == ["coef_0", "coef_1", "ate"]
    assert decoded.mean[2] == pytest.approx(2.0)

    # Re-encoding the decoded (still draws-free) artifact must stay draws-free.
    reencoded = bytes(antecedent.inference.encode_posterior_artifact(decoded))
    redecoded = antecedent.inference.decode_posterior_artifact(reencoded)
    assert list(redecoded.draws) == []
    assert redecoded.treatment_contrast == decoded.treatment_contrast == 1.0

    rng = np.random.default_rng(31)
    n = 160
    z = rng.normal(size=n)
    t = (z + rng.normal(size=n) > 0).astype(np.float64)
    # Weak true effect, far from the artifact's ate_mean=2.0, so the pull is visible.
    y = 0.4 * t + z + 0.3 * rng.normal(size=n)
    data = {"z": z, "t": t, "y": y}
    edges = [("z", "t"), ("z", "y"), ("t", "y")]

    baseline = require_success(
        antecedent.analyze(
            data,
            graph=edges,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(n_draws=64, backend="conjugate", prior_scale=10.0),
            refute=False,
            execution=antecedent.Execution(seed=9),
        )
    )
    mapped = require_success(
        antecedent.analyze(
            data,
            graph=edges,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(
                n_draws=64,
                backend="conjugate",
                prior_from=artifact_bytes,
                mapping=antecedent.priors.PriorMapping.effect_functional("ate"),
            ),
            refute=False,
            execution=antecedent.Execution(seed=9),
        )
    )
    assert baseline.posterior is not None
    assert mapped.posterior is not None
    baseline_mean = float(baseline.posterior.effect_mean)
    mapped_mean = float(mapped.posterior.effect_mean)
    # A draws-free external prior centered at 2.0 should pull the posterior toward
    # 2.0 relative to the weakly-informative baseline (no external prior).
    assert abs(mapped_mean - 2.0) < abs(baseline_mean - 2.0)


def test_compose_weight_and_conflict():
    """Two sources with mixture weights; conflict shrinks the far source's α."""
    agree = antecedent.priors.ExternalPriorSourceSpec(
        id="agree",
        mean=(0.5,),
        variance=(1.0,),
        weight=antecedent.priors.ExternalPriorWeight(alpha=1.0),
    )
    conflict_src = antecedent.priors.ExternalPriorSourceSpec(
        id="conflict",
        mean=(50.0,),
        variance=(0.25,),
        weight=antecedent.priors.ExternalPriorWeight(alpha=1.0),
    )
    policy = antecedent.priors.ConflictPolicy(p_min=0.05, kl_scale=1.0)
    composed = antecedent.priors.compose_external_priors(
        [agree, conflict_src],
        weights=(0.7, 0.3),
        baseline=([0.0], [4.0]),
        conflict=policy,
        conflict_signals=[
            {"p_value": 0.4, "kl": 0.0},
            {"p_value": 0.001, "kl": 2.0},
        ],
    )
    assert composed.source_ids == ("agree", "conflict")
    assert abs(composed.alphas_applied[0] - 1.0) < 1e-12
    assert composed.alphas_applied[1] < composed.alphas_requested[1]
    assert composed.alphas_applied[1] == 0.0
    assert composed.mixture_weights == (0.7, 0.3)

    # Fit path: already-shrunk composed prior (no re-eval) on a matching design.
    rng = np.random.default_rng(7)
    n = 80
    t = rng.normal(size=n)
    y = 0.5 * t + 0.2 * rng.normal(size=n)
    # No covariates → design is intercept + treatment (2 coefs).
    agree2 = antecedent.priors.ExternalPriorSourceSpec(
        id="agree",
        mean=(0.0, 0.5),
        variance=(100.0, 1.0),
        weight=antecedent.priors.ExternalPriorWeight(alpha=1.0),
    )
    conflict2 = antecedent.priors.ExternalPriorSourceSpec(
        id="conflict",
        mean=(0.0, 50.0),
        variance=(100.0, 0.25),
        weight=antecedent.priors.ExternalPriorWeight(alpha=1.0),
    )
    composed2 = antecedent.priors.compose_external_priors(
        [agree2, conflict2],
        weights=(0.7, 0.3),
        baseline=([0.0, 0.0], [100.0, 100.0]),
        conflict=policy,
        conflict_signals=[
            {"p_value": 0.5, "kl": 0.0},
            {"p_value": 0.001, "kl": 3.0},
        ],
    )
    # Use shrunk alphas without data-bound re-eval (policy already applied).
    prior_for_fit = antecedent.priors.ComposedPrior(
        mean=composed2.mean,
        variance=composed2.variance,
        source_ids=composed2.source_ids,
        alphas_requested=composed2.alphas_requested,
        alphas_applied=composed2.alphas_applied,
        mixture_weights=composed2.mixture_weights,
        sources=composed2.sources,
        baseline_mean=composed2.baseline_mean,
        baseline_variance=composed2.baseline_variance,
        conflict=None,
    )
    result = require_success(
        antecedent.analyze(
            {"t": t, "y": y},
            graph=[("t", "y")],
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(
                n_draws=64,
                backend="conjugate",
                prior_from=prior_for_fit,
            ),
            refute=False,
            execution=antecedent.Execution(seed=7),
        )
    )
    assert result.posterior is not None
    assert composed2.alphas_applied[0] == 1.0
    assert composed2.alphas_applied[1] == 0.0
    # Exact mixture moments. Coordinate 1: components N(0.5, 1) (weight 0.7) and, with the
    # conflicting source's alpha at 0, the baseline N(0, 100) (weight 0.3):
    # mean = 0.7*0.5 = 0.35; var = 0.7*1 + 0.3*100 + 0.7*(0.15)^2 + 0.3*(0.35)^2 = 30.7525.
    # Coordinate 0 has identical components N(0, 100).
    assert composed2.mean == pytest.approx((0.0, 0.35), abs=1e-12)
    assert composed2.variance == pytest.approx((100.0, 30.7525), abs=1e-9)
    # One-dimensional case: components N(0.5, 1) and baseline N(0, 4): 0.35 and 1.9525.
    assert composed.mean == pytest.approx((0.35,), abs=1e-12)
    assert composed.variance == pytest.approx((1.9525,), abs=1e-9)
    assert "external_composed_prior" in composed2.assumption_ids


def test_transport_required_when_populations_differ():
    src = antecedent.priors.ExternalPriorSourceSpec(
        id="us_study",
        mean=(1.0,),
        variance=(1.0,),
        weight=antecedent.priors.ExternalPriorWeight(alpha=0.8),
    )
    with pytest.raises(ValueError, match="transport_policy_required"):
        antecedent.priors.compose_external_priors(
            [src],
            baseline=([0.0], [4.0]),
            source_populations=["us"],
            target_population="eu",
        )


def test_transport_from_prior_source_tags():
    """Catalog meta tags auto-fill source_populations (no manual threading)."""
    src = antecedent.priors.ExternalPriorSourceSpec(
        id="us_study",
        mean=(1.0,),
        variance=(1.0,),
        weight=antecedent.priors.ExternalPriorWeight(alpha=0.8),
    )
    prior_src = antecedent.priors.PriorSource(
        meta=antecedent.priors.PriorSourceMeta(
            artifact_id="us_study",
            estimand=antecedent.priors.EstimandFingerprint(
                query_kind="ate", treatment="t", outcome="y"
            ),
            identification="NonparametricallyIdentified",
            tags={"population": "us"},
        ),
    )
    assert antecedent.priors.populations_from_prior_sources([prior_src]) == ["us"]
    with pytest.raises(ValueError, match="transport_policy_required"):
        antecedent.priors.compose_external_priors(
            [src],
            baseline=([0.0], [4.0]),
            prior_sources=[prior_src],
            target_population="eu",
        )
    # Matching populations → no transport policy required.
    composed = antecedent.priors.compose_external_priors(
        [src],
        baseline=([0.0], [4.0]),
        prior_sources=[prior_src],
        target_population="us",
    )
    assert composed.alphas_applied == (0.8,)
    # Explicit source_populations wins over prior_sources tags.
    with pytest.raises(ValueError, match="transport_policy_required"):
        antecedent.priors.compose_external_priors(
            [src],
            baseline=([0.0], [4.0]),
            prior_sources=[prior_src],
            source_populations=["us"],
            target_population="eu",
        )


def test_transport_with_policy_records_assumption():
    src = antecedent.priors.ExternalPriorSourceSpec(
        id="us_study",
        mean=(2.0,),
        variance=(1.0,),
        weight=antecedent.priors.ExternalPriorWeight(alpha=1.0),
    )
    composed = antecedent.priors.compose_external_priors(
        [src],
        baseline=([0.0], [4.0]),
        source_populations=["us"],
        target_population="eu",
        transport=antecedent.priors.TransportPolicy.invariant_conditional_outcome(),
    )
    # Precision-weighted product with the baseline N(0, 4): precision 1/4 + 1 = 1.25, so
    # variance 0.8 and mean (0*0.25 + 2*1)/1.25 = 1.6.
    assert composed.mean == pytest.approx((1.6,), abs=1e-12)
    assert composed.variance == pytest.approx((0.8,), abs=1e-12)
    assert "external_transport_prior" in composed.assumption_ids
    assert composed.alphas_applied == (1.0,)


def test_transport_propensity_without_weights_zeros_alpha():
    src = antecedent.priors.ExternalPriorSourceSpec(
        id="us_study",
        mean=(2.0,),
        variance=(1.0,),
        weight=antecedent.priors.ExternalPriorWeight(alpha=0.75),
    )
    composed = antecedent.priors.compose_external_priors(
        [src],
        baseline=([0.0], [4.0]),
        source_populations=["us"],
        target_population="eu",
        transport=antecedent.priors.TransportPolicy.invariant_propensity(),
    )
    assert composed.alphas_requested == (0.75,)
    assert composed.alphas_applied == (0.0,)
    assert "external_transport_prior" in composed.assumption_ids


_ESS_ACCOUNTING_CASES = [
    # Single power-path source with a declared ess: effective_ess = alpha*ess, composed_ess
    # sums it (only contributor), kish_ess = 1 for one active weight.
    pytest.param(
        [{"id": "old", "mean": 2.0, "alpha": 0.5, "ess": 40.0}],
        4.0,
        {"effective_ess": (20.0,), "composed_ess": 20.0, "kish_ess": 1.0},
        id="power-path-sums-when-all-sources-declare-ess",
    ),
    # One contributing source lacks ess: composed_ess must be None (a partial sum would
    # misstate composed strength) though the other source's effective_ess is reported.
    # kish_ess over alphas_applied=[0.5, 0.25]: (0.75)^2 / (0.25+0.0625) = 1.8.
    pytest.param(
        [
            {"id": "a", "mean": 2.0, "alpha": 0.5, "ess": 40.0},
            {"id": "b", "mean": 3.0, "alpha": 0.25, "ess": None},
        ],
        4.0,
        {"effective_ess": (20.0, None), "composed_ess": None, "kish_ess": 1.8},
        id="power-path-partial-coverage-is-none",
    ),
    # A dropped (alpha=0) source reports effective_ess=0 despite a large declared ess and
    # does not block composed_ess for the other source.
    pytest.param(
        [
            {"id": "a", "mean": 2.0, "alpha": 0.5, "ess": 40.0},
            {"id": "b", "mean": 5.0, "alpha": 0.0, "ess": 999.0},
        ],
        4.0,
        {"effective_ess": (20.0, 0.0), "composed_ess": 20.0},
        id="dropped-power-source-contributes-nothing",
    ),
    # Mixture path: composed_ess is always None (moment matching folds in between-component
    # spread), but the source's own effective_ess is still reported.
    pytest.param(
        [{"id": "s", "mean": 10.0, "alpha": 1.0, "ess": 50.0, "mixture_weight": 0.4}],
        100.0,
        {"effective_ess": (50.0,), "composed_ess": None, "kish_ess": 1.0},
        id="mixture-path-never-sums-but-reports-per-source",
    ),
    # Neither source declares an ess: every effective_ess entry and composed_ess are None,
    # but kish_ess (weight-only) is reported: (0.8)^2 / (0.25 + 0.09) = 32/17. The
    # precision-weighted product with baseline N(0, 4) has precision 0.25 + 0.5 + 0.3 = 1.05.
    pytest.param(
        [
            {"id": "a", "mean": 2.0, "alpha": 0.5},
            {"id": "b", "mean": 3.0, "alpha": 0.3},
        ],
        4.0,
        {
            "effective_ess": (None, None),
            "composed_ess": None,
            "kish_ess": 32.0 / 17.0,
            "mean": (1.9 / 1.05,),
            "variance": (1.0 / 1.05,),
        },
        id="no-ess-declared-reports-none-but-kish-present",
    ),
]


@pytest.mark.parametrize(("declarations", "baseline_variance", "expected"), _ESS_ACCOUNTING_CASES)
def test_ess_accounting_over_source_declarations(declarations, baseline_variance, expected):
    sources = []
    for declared in declarations:
        weight = antecedent.priors.ExternalPriorWeight(
            alpha=declared["alpha"],
            **(
                {"mixture_weight": declared["mixture_weight"]}
                if "mixture_weight" in declared
                else {}
            ),
        )
        sources.append(
            antecedent.priors.ExternalPriorSourceSpec(
                id=declared["id"],
                mean=(declared["mean"],),
                variance=(1.0,),
                weight=weight,
                ess=declared.get("ess"),
            )
        )
    composed = antecedent.priors.compose_external_priors(
        sources, baseline=([0.0], [baseline_variance])
    )
    for name, value in expected.items():
        actual = getattr(composed, name)
        if value is None:
            assert actual is None, name
        elif isinstance(value, tuple):
            assert len(actual) == len(value), name
            for got, want in zip(actual, value, strict=True):
                if want is None:
                    assert got is None, name
                else:
                    assert got == pytest.approx(want, abs=1e-12), name
        else:
            assert actual == pytest.approx(value, abs=1e-12), name


def test_composed_prior_retains_nondefault_baseline_and_rejects_legacy_missing():
    from dataclasses import replace

    source = antecedent.priors.ExternalPriorSourceSpec(
        id="baseline-check",
        mean=(0.0, 0.0),
        variance=(1.0, 1.0),
        weight=antecedent.priors.ExternalPriorWeight(alpha=0.0),
    )
    composed = antecedent.priors.compose_external_priors(
        [source], baseline=([1.0, 2.0], [4.0, 4.0])
    )
    assert composed.mean == (1.0, 2.0)
    assert composed.variance == (4.0, 4.0)
    assert composed.to_native_dict()["baseline_mean"] == [1.0, 2.0]
    assert composed.to_native_dict()["baseline_variance"] == [4.0, 4.0]
    data = {"t": np.arange(20, dtype=float), "y": np.arange(20, dtype=float)}

    def run(prior):
        return antecedent.analyze(
            data,
            graph=[("t", "y")],
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(n_draws=32, backend="conjugate", prior_from=prior),
        )

    without_conflict = require_success(run(composed))
    with_policy = antecedent.priors.compose_external_priors(
        [source],
        baseline=([1.0, 2.0], [4.0, 4.0]),
        conflict=antecedent.priors.ConflictPolicy(p_min=0.05, kl_scale=1.0),
    )
    with_conflict = require_success(run(with_policy))
    # With alpha zero, re-shrink must still use the declared baseline; it must
    # agree with the no-conflict path rather than silently reverting to V0=100.
    assert with_conflict.posterior.effect_mean == pytest.approx(
        without_conflict.posterior.effect_mean, abs=1e-12
    )
    with pytest.raises(Exception, match="baseline|recompose"):
        run(replace(composed, baseline_mean=None, baseline_variance=None))
    with pytest.raises(Exception, match="baseline|recompose"):
        run(replace(composed, baseline_variance=None))
    with pytest.raises(Exception, match="moments|recompose"):
        run(replace(composed, mean=(1.0, 3.0)))


def test_alpha_prior_sensitivity_on_composed_prior():
    """External compose + refute=full sweeps α multipliers (not isotropic scales)."""
    rng = np.random.default_rng(31)
    n = 100
    z = rng.normal(size=n)
    t = (z + rng.normal(size=n) > 0).astype(np.float64)
    y = 2.0 * t + z + 0.25 * rng.normal(size=n)
    data = {"z": z, "t": t, "y": y}
    edges = [("z", "t"), ("z", "y"), ("t", "y")]

    # Design: intercept, treatment, z — bank a tight prior on treatment = 8.
    src = antecedent.priors.ExternalPriorSourceSpec(
        id="survey_a",
        mean=(0.0, 8.0, 0.0),
        variance=(0.05, 0.05, 0.05),
        weight=antecedent.priors.ExternalPriorWeight(alpha=1.0),
    )
    composed = antecedent.priors.compose_external_priors(
        [src],
        baseline=([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]),
    )
    result = require_success(
        antecedent.analyze(
            data,
            graph=edges,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(
                n_draws=64,
                backend="conjugate",
                prior_from=composed,
            ),
            refute="full",
            execution=antecedent.Execution(seed=31),
        )
    )
    assert result.posterior is not None
    sens = result.validation.prior_sensitivity
    assert sens is not None
    assert sens.alphas is not None
    assert len(sens.alphas) == 5
    assert sens.scales == ()
    assert all(np.isfinite(m) for m in sens.effect_means)
    m0, m1 = sens.effect_means[0], sens.effect_means[-1]
    assert abs(m1 - 8.0) < abs(m0 - 8.0)


_HAND_VALUE_CASES = [
    # from_moments matches both moments exactly. mean=0.3, variance=0.02:
    # kappa = 0.21/0.02 - 1 = 9.5, alpha=2.85, beta=6.65, ess = kappa - 2 = 7.5.
    pytest.param(
        "beta_from_moments",
        (0.3, 0.02),
        {},
        {
            "alpha": pytest.approx(2.85),
            "beta": pytest.approx(6.65),
            "mean": pytest.approx(0.3),
            "variance": pytest.approx(0.02),
            "ess": pytest.approx(7.5),
        },
        False,
        id="beta-from-moments-round-trips-input-moments",
    ),
    # mean=0.5, variance=0.24 sits just inside the support bound (0.25): kappa < 2, so
    # ess < 0 while alpha and beta stay positive: a truthful weaker-than-flat report.
    pytest.param(
        "beta_from_moments",
        (0.5, 0.24),
        {},
        {"mean": pytest.approx(0.5), "variance": pytest.approx(0.24, abs=1e-6)},
        True,
        id="beta-from-moments-can-report-negative-ess",
    ),
    # ess=0 degrades to Beta(1,1)-equivalent strength at the requested mean.
    pytest.param(
        "beta_from_mean_and_ess",
        (0.3,),
        {"ess": 0.0},
        {
            "alpha": pytest.approx(0.6),
            "beta": pytest.approx(1.4),
            "mean": pytest.approx(0.3),
            "ess": pytest.approx(0.0),
        },
        False,
        id="beta-from-mean-and-ess-zero-is-beta-1-1-strength",
    ),
    # Every (mean, ess >= 0) request is satisfiable: no support gate to violate.
    pytest.param(
        "beta_from_mean_and_ess",
        (0.5,),
        {"ess": 10.0},
        {
            "alpha": pytest.approx(6.0),
            "beta": pytest.approx(6.0),
            "mean": pytest.approx(0.5),
            "ess": pytest.approx(10.0),
        },
        False,
        id="beta-from-mean-and-ess-matches-nonnegative-request",
    ),
    # mean=4.0, variance=2.0: shape = 16/2 = 8, rate = 4/2 = 2, ess = 7.
    pytest.param(
        "gamma_from_moments",
        (4.0, 2.0),
        {},
        {
            "shape": pytest.approx(8.0),
            "rate": pytest.approx(2.0),
            "mean": pytest.approx(4.0),
            "variance": pytest.approx(2.0),
            "ess": pytest.approx(7.0),
        },
        False,
        id="gamma-from-moments-round-trips-input-moments",
    ),
    # mean=4.0, variance=32.0: shape = 0.5 < 1, so ess = shape - 1 < 0 with proper shape, rate.
    pytest.param(
        "gamma_from_moments",
        (4.0, 32.0),
        {},
        {"mean": pytest.approx(4.0), "variance": pytest.approx(32.0, abs=1e-6)},
        True,
        id="gamma-from-moments-can-report-negative-ess",
    ),
    # ess=0 degrades to Gamma(shape=1, .), the reference exponential, at the requested mean.
    pytest.param(
        "gamma_from_mean_and_ess",
        (4.0,),
        {"ess": 0.0},
        {
            "shape": pytest.approx(1.0),
            "rate": pytest.approx(0.25),
            "mean": pytest.approx(4.0),
            "ess": pytest.approx(0.0),
        },
        False,
        id="gamma-from-mean-and-ess-zero-is-reference-exponential",
    ),
    pytest.param(
        "gamma_from_mean_and_ess",
        (4.0,),
        {"ess": 7.0},
        {
            "shape": pytest.approx(8.0),
            "rate": pytest.approx(2.0),
            "mean": pytest.approx(4.0),
            "ess": pytest.approx(7.0),
        },
        False,
        id="gamma-from-mean-and-ess-matches-nonnegative-request",
    ),
]


@pytest.mark.parametrize(
    ("constructor", "args", "kwargs", "expected", "negative_ess"), _HAND_VALUE_CASES
)
def test_hyperparameter_constructors_report_hand_derived_values(
    constructor, args, kwargs, expected, negative_ess
):
    h = getattr(antecedent.priors, constructor)(*args, **kwargs)
    for name, value in expected.items():
        assert getattr(h, name) == value, name
    # Shape parameters stay positive and proper, including a truthful negative ess.
    proper = ("alpha", "beta") if constructor.startswith("beta") else ("shape", "rate")
    assert all(getattr(h, name) > 0.0 for name in proper)
    if negative_ess:
        assert h.ess < 0.0


_HYPERPARAMETER_REFUSAL_CASES = [
    # No Beta has moments (mean, variance) once variance reaches mean*(1-mean); exact, no slack.
    pytest.param(
        "beta_from_moments",
        (0.5, 0.25),
        {},
        "variance",
        id="beta-moments-variance-at-bound",
    ),
    pytest.param(
        "beta_from_moments",
        (0.5, 0.3),
        {},
        "variance",
        id="beta-moments-variance-past-bound",
    ),
    pytest.param(
        "beta_from_moments",
        (0.0, 0.01),
        {},
        "mean",
        id="beta-moments-mean-zero",
    ),
    pytest.param(
        "beta_from_moments",
        (1.0, 0.01),
        {},
        "mean",
        id="beta-moments-mean-one",
    ),
    pytest.param(
        "beta_from_mean_and_ess",
        (0.0,),
        {"ess": 1.0},
        "mean",
        id="beta-mean-ess-mean-zero",
    ),
    pytest.param(
        "beta_from_mean_and_ess",
        (1.0,),
        {"ess": 1.0},
        "mean",
        id="beta-mean-ess-mean-one",
    ),
    pytest.param(
        "beta_from_mean_and_ess",
        (0.3,),
        {"ess": -1.0},
        "ess",
        id="beta-mean-ess-negative-ess",
    ),
    pytest.param(
        "gamma_from_moments",
        (0.0, 1.0),
        {},
        "mean",
        id="gamma-moments-mean-zero",
    ),
    pytest.param(
        "gamma_from_moments",
        (-1.0, 1.0),
        {},
        "mean",
        id="gamma-moments-mean-negative",
    ),
    pytest.param(
        "gamma_from_moments",
        (4.0, 0.0),
        {},
        "variance",
        id="gamma-moments-variance-zero",
    ),
    pytest.param(
        "gamma_from_moments",
        (4.0, -1.0),
        {},
        "variance",
        id="gamma-moments-variance-negative",
    ),
    pytest.param(
        "gamma_from_mean_and_ess",
        (0.0,),
        {"ess": 1.0},
        "mean",
        id="gamma-mean-ess-mean-zero",
    ),
    pytest.param(
        "gamma_from_mean_and_ess",
        (-1.0,),
        {"ess": 1.0},
        "mean",
        id="gamma-mean-ess-mean-negative",
    ),
    pytest.param(
        "gamma_from_mean_and_ess",
        (4.0,),
        {"ess": -1.0},
        "ess",
        id="gamma-mean-ess-negative-ess",
    ),
]


@pytest.mark.parametrize(("constructor", "args", "kwargs", "match"), _HYPERPARAMETER_REFUSAL_CASES)
def test_hyperparameter_constructors_refuse_invalid_arguments(constructor, args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        getattr(antecedent.priors, constructor)(*args, **kwargs)


@pytest.mark.parametrize("contrast", [2.0, -2.0])
def test_posterior_round_trip_preserves_named_schema_and_source_contrast(contrast):
    data, edges = _confounded()
    query = antecedent.AverageEffect("t", "y", control_level=0.0, active_level=contrast)
    source = require_success(
        antecedent.analyze(
            data,
            graph=edges,
            query=query,
            inference=antecedent.Bayesian(n_draws=64, backend="conjugate"),
            refute=False,
            execution=antecedent.Execution(seed=13),
        )
    )
    original = bytes(source.export(quantity="posterior"))
    decoded = antecedent.inference.decode_posterior_artifact(original)
    assert decoded.treatment_contrast == contrast
    reencoded = bytes(antecedent.inference.encode_posterior_artifact(decoded))
    restored = antecedent.inference.decode_posterior_artifact(reencoded)
    assert restored.quantity_names == decoded.quantity_names
    assert np.array_equal(restored.draws, decoded.draws)
    assert restored.treatment_contrast == contrast
    for mapping in [
        antecedent.priors.PriorMapping.identical(),
        antecedent.priors.PriorMapping.effect_functional("ate"),
    ]:
        estimates = []
        for artifact in [original, reencoded]:
            result = require_success(
                antecedent.analyze(
                    data,
                    graph=edges,
                    query=antecedent.AverageEffect("t", "y"),
                    inference=antecedent.Bayesian(
                        n_draws=64,
                        backend="conjugate",
                        prior_from=artifact,
                        mapping=mapping,
                    ),
                    refute=False,
                    execution=antecedent.Execution(seed=17),
                )
            )
            estimates.append(result.effect)
        assert estimates[0] == estimates[1]


# -- mapped posterior transfer ----------------------------------------------------------------


def _coefficient(name: str, *, units: str = "dimensionless", functional: str = "coefficient"):
    return antecedent.artifacts.ScientificQuantity(
        variable_id=name,
        variable_name=name.split(":")[1],
        role="covariate",
        units=units,
        population_id="population-1",
        regime_id="observed",
        horizon=0,
        functional_id=functional,
    )


def _exact_gaussian_draws(mean, covariance, sigma2, n=400, seed=3):
    """Finite draws whose population mean and covariance are exactly ``mean``/``covariance``."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, len(mean)))
    z -= z.mean(axis=0)
    z = z @ np.linalg.inv(np.linalg.cholesky(z.T @ z / n)).T
    coefficients = np.asarray(mean) + z @ np.linalg.cholesky(covariance).T
    return np.column_stack([coefficients, np.full(n, sigma2)])


def _source_identity(semantic="parameter_posterior", snapshot="batch-a-snapshot"):
    return antecedent.artifacts.DistributionIdentity(
        semantic=semantic,
        quantities=(
            _coefficient("source:x"),
            _coefficient("source:y"),
            _coefficient("source:sigma2", functional="residual_variance"),
        ),
        alignment="joint",
        source_id="batch-a",
        provider_id="conjugate-gaussian",
        rng_id="deterministic-exact-quadrature",
        snapshot_id=snapshot,
        causal_contract_id="fixed-gaussian-contract",
    )


def _transfer(data, expected, **overrides):
    arguments = {
        "expected_source": expected,
        "source_to_target": {"source:x": "target:x", "source:y": "target:y"},
        "target_quantities": (_coefficient("target:y"), _coefficient("target:x")),
        "target_snapshot_id": "batch-b-snapshot",
        "target_contract_id": "fixed-gaussian-contract",
        "known_residual_variance": 1.0,
    }
    arguments.update(overrides)
    return antecedent.priors.mapped_posterior_transfer(data, **arguments)


def test_mapped_posterior_transfer_runs_under_the_callers_memory_limit_and_token():
    x = np.array([1.0, 2.0])
    sigma = np.linalg.inv(np.eye(2) + np.outer(x, x))
    expected = _source_identity()
    source = antecedent.artifacts.JointDistributionArtifact(
        expected, _exact_gaussian_draws(sigma @ x, sigma, 1.0)
    )
    data = bytes(source.export("batch-a-posterior"))
    plain = _transfer(data, expected)
    scoped = _transfer(
        data,
        expected,
        execution=antecedent.Execution(
            limits=antecedent.ResourceLimits(memory_bytes=1 << 30),
            cancel=antecedent.CancellationToken(),
        ),
    )
    assert scoped.mean == plain.mean
    assert scoped.scale_variance == plain.scale_variance


def test_mapped_posterior_transfer_refuses_under_an_already_cancelled_token():
    x = np.array([1.0, 2.0])
    sigma = np.linalg.inv(np.eye(2) + np.outer(x, x))
    expected = _source_identity()
    source = antecedent.artifacts.JointDistributionArtifact(
        expected, _exact_gaussian_draws(sigma @ x, sigma, 1.0)
    )
    data = bytes(source.export("batch-a-posterior"))
    token = antecedent.CancellationToken()
    token.cancel()
    with pytest.raises(
        antecedent.errors.CausalError, match=reason_details.mapped_posterior_transfer.CANCELLED
    ):
        _transfer(data, expected, execution=antecedent.Execution(cancel=token))


def test_mapped_posterior_transfer_permutes_the_exact_conjugate_posterior_into_the_target_order():
    # Batch A: one row x = (1, 2), y = 1, prior N(0, I), sigma^2 = 1. The exact conjugate
    # posterior is Sigma = (I + x'x)^-1 = [[5, -2], [-2, 2]] / 6 and mean Sigma x' y = (1/6, 1/3).
    x = np.array([1.0, 2.0])
    sigma = np.linalg.inv(np.eye(2) + np.outer(x, x))
    mean = sigma @ x
    np.testing.assert_allclose(mean, [1 / 6, 1 / 3], atol=1e-15)
    expected = _source_identity()
    source = antecedent.artifacts.JointDistributionArtifact(
        expected, _exact_gaussian_draws(mean, sigma, 1.0)
    )
    data = bytes(source.export("batch-a-posterior"))
    prior = _transfer(data, expected)
    # The target lists (y, x): means and the full covariance follow the stable-id bijection.
    assert prior.target_ids == ("target:y", "target:x")
    swap = [1, 0]
    np.testing.assert_allclose(prior.mean, mean[swap], atol=1e-10)
    np.testing.assert_allclose(prior.covariance, sigma[np.ix_(swap, swap)], atol=1e-10)
    assert prior.known_residual_variance == 1.0
    assert prior.correlation is not None
    assert prior.correlation[0][1] == pytest.approx(
        sigma[0, 1] / math.sqrt(sigma[0, 0] * sigma[1, 1]), abs=1e-10
    )
    (receipt,) = [text for name, text in prior.assumptions if name == "mapped_posterior_transfer"]
    assert "batch-a-snapshot" in receipt and "batch-b-snapshot" in receipt
    # The covariance scales with the known residual variance of the target's baseline: a source
    # whose residual-variance coordinate is 4 transfers to a prior with sigma^2 = 4 and V0 = Sigma.
    scaled = antecedent.artifacts.JointDistributionArtifact(
        expected, _exact_gaussian_draws(mean, 4.0 * sigma, 4.0)
    )
    scaled_prior = _transfer(
        bytes(scaled.export("batch-a-scaled")), expected, known_residual_variance=4.0
    )
    np.testing.assert_allclose(scaled_prior.covariance, 4.0 * sigma[np.ix_(swap, swap)], atol=1e-9)
    np.testing.assert_allclose(scaled_prior.scale_variance, np.diag(sigma)[swap], atol=1e-9)


def test_mapped_posterior_transfer_refuses_identity_meaning_map_scale_and_coordinates():
    sigma = np.array([[5.0, -2.0], [-2.0, 2.0]]) / 6.0
    expected = _source_identity()
    draws = _exact_gaussian_draws([1 / 6, 1 / 3], sigma, 1.0)
    data = bytes(antecedent.artifacts.JointDistributionArtifact(expected, draws).export("a"))
    assert _transfer(data, expected).mean[0] == pytest.approx(1 / 3, abs=1e-10)
    errors = antecedent.errors
    # The identity is the consumer's, not the artifact's.
    with pytest.raises(errors.CausalError, match="identity"):
        _transfer(data, _source_identity(snapshot="other"))
    # Only complete joint parameter-posterior draws transfer.
    boot = _source_identity(semantic="bootstrap")
    boot_data = bytes(antecedent.artifacts.JointDistributionArtifact(boot, draws).export("b"))
    with pytest.raises(errors.CausalError, match="parameter_posterior") as meaning:
        _transfer(boot_data, boot)
    assert meaning.value.reason_code == "distribution_meaning_mismatch"
    # The map must be a complete bijection with unique stable ids and identical coordinates.
    details = reason_details.mapped_posterior_transfer
    reused = {"source:x": "target:x", "source:y": "target:x"}
    partial = {"source:x": "target:x"}
    bad_maps = ((reused, details.COEFFICIENT_REUSE), (partial, details.COEFFICIENT_BIJECTION))
    for bad_map, detail in bad_maps:
        with pytest.raises(errors.CausalError) as mapped:
            _transfer(data, expected, source_to_target=bad_map)
        assert mapped.value.reason_code == "quantity_semantics_mismatch"
        assert mapped.value.detail == detail
    with pytest.raises(errors.CausalError) as coordinates:
        _transfer(
            data,
            expected,
            target_quantities=(_coefficient("target:y", units="meters"), _coefficient("target:x")),
        )
    assert coordinates.value.detail == details.COORDINATES_DIFFER
    with pytest.raises(errors.CausalError) as identity:
        _transfer(data, expected, target_snapshot_id="")
    assert identity.value.detail == details.TARGET_IDENTITY_REQUIRED
    # The source's residual variance must equal the target's known variance.
    with pytest.raises(errors.CausalError, match="residual_variance") as scale:
        _transfer(data, expected, known_residual_variance=2.0)
    assert scale.value.reason_code == "prior_transfer_not_hydrated"


def _single_source() -> antecedent.priors.ExternalPriorSourceSpec:
    return antecedent.priors.ExternalPriorSourceSpec(
        id="only",
        mean=(1.0,),
        variance=(1.0,),
        weight=antecedent.priors.ExternalPriorWeight(alpha=1.0),
    )


@pytest.mark.parametrize(
    "declaration",
    [
        pytest.param(
            {"conflict_signals": [{"p_value": 1e-9}]},
            id="signals-without-policy",
        ),
        pytest.param(
            {
                "conflict": antecedent.priors.ConflictPolicy(p_min=0.05, kl_scale=1.0),
                "conflict_signals": [{"p_value": 0.4}, {"p_value": 1e-9}],
            },
            id="signals-length-differs-from-sources",
        ),
    ],
)
def test_invalid_conflict_signals_declarations_are_refused(declaration):
    with pytest.raises(ValueError, match="conflict_signals"):
        antecedent.priors.compose_external_priors(
            [_single_source()], baseline=([0.0], [4.0]), **declaration
        )


def test_beta_binomial_posterior_is_the_closed_form():
    prior = antecedent.priors.BetaHyperparameters(alpha=2.0, beta=3.0)
    post = antecedent.priors.beta_binomial_posterior(
        7, 20, prior=prior, level=0.9, predictive_trials=4
    )
    assert (post.alpha, post.beta) == (9.0, 16.0)
    assert post.mean == pytest.approx(9.0 / 25.0, rel=1e-14)
    assert post.lower < post.mean < post.upper
    assert post.predictive is not None
    assert sum(post.predictive.pmf) == pytest.approx(1.0, abs=1e-12)
    assert post.predictive.mean == pytest.approx(4 * 9.0 / 25.0, rel=1e-12)


def test_exceedance_counts_strictly_above_the_threshold():
    prior = antecedent.priors.BetaHyperparameters(alpha=1.0, beta=1.0)
    post = antecedent.priors.exceedance_posterior([1.0, 2.0, 2.0, 3.0, 5.0], 2.0, prior=prior)
    assert (post.successes, post.trials) == (2, 5)
    assert (post.alpha, post.beta) == (3.0, 4.0)
    with pytest.raises(ValueError, match="finite"):
        antecedent.priors.exceedance_posterior([1.0, float("nan")], 2.0, prior=prior)


def test_gamma_poisson_posterior_is_the_closed_form():
    prior = antecedent.priors.GammaHyperparameters(shape=2.0, rate=1.0)
    post = antecedent.priors.gamma_poisson_posterior(
        [3, 0, 4, 2], prior=prior, predictive_exposure=1.0
    )
    assert (post.shape, post.rate) == (11.0, 5.0)
    assert post.mean == pytest.approx(2.2, rel=1e-14)
    assert post.predictive is not None
    assert sum(post.predictive.pmf) == pytest.approx(1.0, abs=1e-6)


def test_selected_alpha_discounts_a_conflicting_source_and_reports_the_table():
    base = antecedent.priors.BetaHyperparameters(alpha=1.0, beta=1.0)
    outcomes = [i < 12 for i in range(60)]
    selected = antecedent.priors.select_alpha_beta_binomial(90, 100, outcomes, base=base, seed=3)
    assert selected.selected_alpha < 0.2
    assert len(selected.sensitivity) == 21
    assert selected.sensitivity[0].alpha == 0.0
    assert selected.interval[0] <= selected.estimate <= selected.interval[1]
    assert selected.interval == selected.uniform_interval
    assert selected.discrepancy_bound is None
    bounded = antecedent.priors.select_alpha_beta_binomial(
        300, 1000, [i < 30 for i in range(100)], base=base, discrepancy_bound=0.02
    )
    assert bounded.discrepancy_bound == 0.02
    assert (bounded.interval[1] - bounded.interval[0]) < (
        bounded.uniform_interval[1] - bounded.uniform_interval[0]
    )


def test_selected_alpha_refuses_a_mixture_source_and_a_grid_without_zero():
    base = antecedent.priors.BetaHyperparameters(alpha=1.0, beta=1.0)
    with pytest.raises(ValueError, match="start at 0"):
        antecedent.priors.select_alpha_beta_binomial(
            3, 10, [True, False, True], base=base, grid=[0.5, 1.0]
        )
    source = antecedent.priors.ExternalPriorSourceSpec(
        id="s",
        mean=(1.0,),
        variance=(1.0,),
        weight=antecedent.priors.ExternalPriorWeight(alpha=1.0, mixture_weight=0.5),
    )
    with pytest.raises(ValueError, match="power path"):
        antecedent.priors.select_alpha_linear(
            [source],
            [0.0],
            [4.0],
            [[1.0]] * 6,
            [1.0, 2.0, 1.5, 0.5, 1.0, 1.2],
            [1.0],
            known_residual_variance=1.0,
        )


def _neighbourhood_rows(n: int = 400):
    xs = [-2.0 + 4.0 * i / n for i in range(n)]
    effects = [2.0 if abs(x) < 0.5 else 5.0 for x in xs]
    return xs, effects


def test_kernel_weights_equal_hand_values():
    w = antecedent.priors.TransportKernel("epanechnikov", 2.0).weights([0.0, 1.0, 2.0])
    assert w == pytest.approx([1.0, 0.75, 0.0], abs=1e-15)
    g = antecedent.priors.TransportKernel("gaussian", 2.0).weights([2.0])
    assert g[0] == pytest.approx(math.exp(-0.5), abs=1e-15)
    t = antecedent.priors.TransportKernel("tricube", 2.0).weights([1.0])
    assert t[0] == pytest.approx((1.0 - 0.125) ** 3, abs=1e-15)


def test_weighted_target_recovers_the_planted_neighbourhood_effect():
    xs, effects = _neighbourhood_rows()
    weights = [1.0 if abs(x) < 0.5 else 0.0 for x in xs]
    composed = antecedent.priors.compose_external_priors_for_target(
        [_single_source()],
        transport=antecedent.priors.TransportPolicy.invariant_conditional_outcome(),
        unit_effects=effects,
        target_weights=weights,
        baseline=([0.0], [100.0]),
    )
    assert composed.target_overlap is not None
    assert composed.target_overlap.n_support == sum(1 for w in weights if w > 0)
    assert composed.target_overlap.kish_ess == pytest.approx(composed.target_overlap.n_support)
    assert "external_transport_target_weighting" in composed.assumption_ids


def test_kernel_identity_enters_the_composed_prior_assumptions():
    xs, effects = _neighbourhood_rows()
    distances = [abs(x) for x in xs]
    policy = antecedent.priors.TransportPolicy.invariant_conditional_outcome()

    def ids(family: str, bandwidth: float) -> tuple[str, ...]:
        return antecedent.priors.compose_external_priors_for_target(
            [_single_source()],
            transport=policy,
            unit_effects=effects,
            kernel=antecedent.priors.TransportKernel(family, bandwidth),  # type: ignore[arg-type]
            unit_distances=distances,
            baseline=([0.0], [100.0]),
        ).assumption_ids

    base = ids("gaussian", 0.4)
    assert base == ids("gaussian", 0.4)
    assert base != ids("gaussian", 0.5)
    assert base != ids("tricube", 0.4)


def test_thin_overlap_is_refused_with_a_next_attempt():
    xs, effects = _neighbourhood_rows()
    with pytest.raises(ValueError, match="Next attempt"):
        antecedent.priors.compose_external_priors_for_target(
            [_single_source()],
            transport=antecedent.priors.TransportPolicy.invariant_conditional_outcome(),
            unit_effects=effects,
            kernel=antecedent.priors.TransportKernel("gaussian", 0.001),
            unit_distances=[abs(x) for x in xs],
            baseline=([0.0], [100.0]),
        )


def test_bandwidth_sensitivity_lists_the_unsupported_bandwidth():
    xs, effects = _neighbourhood_rows()
    rows = antecedent.priors.transport_bandwidth_sensitivity(
        "epanechnikov", [0.01, 0.5, 1.0], [abs(x) for x in xs], effects
    )
    assert [r.overlap_ok for r in rows] == [False, True, True]
    assert rows[0].refusal is not None and "Next attempt" in rows[0].refusal
    assert rows[1].weighted_mean == pytest.approx(2.0, abs=0.05)


def test_target_declaration_must_be_exactly_one_of_weights_or_kernel():
    with pytest.raises(ValueError, match="exactly one"):
        antecedent.priors.compose_external_priors_for_target(
            [_single_source()],
            transport=antecedent.priors.TransportPolicy.invariant_conditional_outcome(),
            unit_effects=[1.0, 2.0],
        )
