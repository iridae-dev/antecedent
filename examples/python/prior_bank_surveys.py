#!/usr/bin/env python3
"""How can earlier surveys inform the analysis of a new one?

Two simulated surveys provide prior evidence. You rank them using similarity
scores you supply, choose their weights, and combine them for the target
analysis. Antecedent does not infer those similarity judgments.

The surveys are simulated from declared mechanisms with known average effects:
2.0 and 1.5 in the two earlier surveys and 1.8 in the target. These are fixture
truths of the generator, so the example checks that each fitted effect lands near
its declared value and that the combined prior does not pull the target away from
it (each within 0.3). The tolerances are loose because each survey is small. The combined
prior is only as sound as the supplied similarity scores and weights.

Run: `python examples/python/prior_bank_surveys.py`."""

from __future__ import annotations

import dataclasses

import antecedent
import numpy as np
from antecedent.outcomes import require_success


def _survey(
    n: int,
    seed: int,
    *,
    ate: float,
    product: str,
    context: str,
) -> tuple[dict[str, np.ndarray], list[tuple[str, str]], dict[str, str]]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (z + rng.normal(size=n) > 0).astype(np.float64)
    y = ate * t + z + 0.35 * rng.normal(size=n)
    tags = {"product": product, "context": context, "population": "field"}
    return {"z": z, "t": t, "y": y}, [("z", "t"), ("z", "y"), ("t", "y")], tags


def _fit_artifact(
    data: dict[str, np.ndarray],
    edges: list[tuple[str, str]],
    *,
    seed: int,
) -> tuple[bytes, float]:
    outcome = antecedent.analyze(
        data,
        graph=edges,
        query=antecedent.AverageEffect(treatment="t", outcome="y"),
        inference=antecedent.Bayesian(n_draws=96, backend="conjugate"),
        refute="none",
        execution=antecedent.Execution(seed=seed),
    )
    result = require_success(outcome)
    assert result.posterior is not None
    # The prior catalog consumes a posterior payload, not a full execution export.
    posterior = outcome.export(quantity="posterior")
    return bytes(posterior), float(result.posterior.effect_mean)


def main() -> None:
    query = antecedent.AverageEffect(treatment="t", outcome="y")
    edges = [("z", "t"), ("z", "y"), ("t", "y")]

    data_a, _, tags_a = _survey(160, 1, ate=2.0, product="widget", context="launch")
    data_b, _, tags_b = _survey(160, 2, ate=1.5, product="widget", context="retention")
    data_t, _, tags_t = _survey(180, 3, ate=1.8, product="widget", context="expansion")

    art_a, mean_a = _fit_artifact(data_a, edges, seed=11)
    art_b, mean_b = _fit_artifact(data_b, edges, seed=12)

    sources = [
        antecedent.priors.PriorSource(
            meta=antecedent.priors.PriorSourceMeta(
                artifact_id="survey_launch",
                estimand=antecedent.priors.EstimandFingerprint(
                    query_kind="ate", treatment="t", outcome="y"
                ),
                identification="NonparametricallyIdentified",
                tags=tags_a,
                design=(
                    antecedent.priors.DesignVariable(name="t", role="treatment"),
                    antecedent.priors.DesignVariable(name="y", role="outcome"),
                    antecedent.priors.DesignVariable(name="z", role="covariate"),
                ),
            ),
            artifact=art_a,
        ),
        antecedent.priors.PriorSource(
            meta=antecedent.priors.PriorSourceMeta(
                artifact_id="survey_retention",
                estimand=antecedent.priors.EstimandFingerprint(
                    query_kind="ate", treatment="t", outcome="y"
                ),
                identification="NonparametricallyIdentified",
                tags=tags_b,
                design=(
                    antecedent.priors.DesignVariable(name="t", role="treatment"),
                    antecedent.priors.DesignVariable(name="y", role="outcome"),
                    antecedent.priors.DesignVariable(name="z", role="covariate"),
                ),
            ),
            artifact=art_b,
        ),
    ]
    catalog = antecedent.priors.PriorCatalog.from_sources(sources)
    # Product and population must match exactly. How alike the contexts are is a matter of
    # degree, scored by the caller below.
    reports = catalog.compatible_with(
        query=query,
        variables=["z", "t", "y"],
        tags={"product": "widget", "population": "field"},
    )
    # How similar each earlier context is to the target is the caller's judgment; nothing
    # infers it from the data.
    similarity = {"survey_launch": 0.85, "survey_retention": 0.55}
    ranked = catalog.rank(reports, similarity)
    accepted = [r for r in ranked if r.status in ("compatible", "partial")]
    assert accepted, "expected at least one compatible prior source"

    # Each earlier survey becomes a Gaussian prior over the target design's three coefficients;
    # the treatment coefficient carries that survey's posterior mean. The surveys share the
    # target's design, so each enters at full power-prior weight (alpha = 1).
    specs = [
        antecedent.priors.ExternalPriorSourceSpec(
            id="survey_launch",
            mean=(0.0, mean_a, 0.0),
            variance=(1.0, 0.25, 1.0),
            weight=antecedent.priors.ExternalPriorWeight(alpha=1.0),
        ),
        antecedent.priors.ExternalPriorSourceSpec(
            id="survey_retention",
            mean=(0.0, mean_b, 0.0),
            variance=(1.0, 0.25, 1.0),
            weight=antecedent.priors.ExternalPriorWeight(alpha=1.0),
        ),
    ]
    # Similarity sets the mixture weights: the two surveys share 0.6 in proportion to their
    # scores, and the remaining 0.4 stays on the weak baseline prior.
    w_launch = similarity["survey_launch"]
    w_ret = similarity["survey_retention"]
    w_sum = w_launch + w_ret
    composed = antecedent.priors.compose_external_priors(
        specs,
        weights=(0.6 * w_launch / w_sum, 0.6 * w_ret / w_sum),
        baseline=([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]),
        conflict=antecedent.priors.ConflictPolicy(p_min=0.05, kl_scale=1.0),
        conflict_signals=[
            {"p_value": 0.4, "kl": 0.05},
            {"p_value": 0.3, "kl": 0.1},
        ],
        # Source populations are read from the catalog entries. All are "field", like the
        # target, so no transport policy is needed.
        prior_sources=sources,
        target_population=tags_t["population"],
    )
    # The conflict policy has already discounted the weights from the supplied signals; drop
    # it so the fit does not apply it again.
    prior_for_fit = dataclasses.replace(composed, conflict=None)

    target = require_success(
        antecedent.analyze(
            data_t,
            graph=edges,
            query=query,
            inference=antecedent.Bayesian(
                n_draws=96,
                backend="conjugate",
                prior_from=prior_for_fit,
            ),
            refute="full",
            execution=antecedent.Execution(seed=13),
        )
    )
    print("Calibration:", target.inspect().calibration.status)
    assert target.posterior is not None
    assert np.isfinite(target.posterior.effect_mean)
    # Declared truths: the earlier surveys fit their own effects, and the target
    # posterior stays near its declared effect after the combined prior is applied.
    assert abs(mean_a - 2.0) < 0.3, mean_a
    assert abs(mean_b - 1.5) < 0.3, mean_b
    assert abs(target.posterior.effect_mean - 1.8) < 0.3, target.posterior.effect_mean
    assert {r.artifact_id for r in accepted} == {"survey_launch", "survey_retention"}
    sens = target.validation.prior_sensitivity
    assert sens is not None and sens.alphas is not None
    assert target.validation.prior_predictive is not None

    print("accepted sources:", [r.artifact_id for r in accepted])
    print(
        "alphas_requested=",
        composed.alphas_requested,
        "alphas_applied=",
        composed.alphas_applied,
    )
    ppc = target.validation.prior_predictive
    print(f"prior_ppc p={ppc.p_value:.3f} observed={ppc.observed:.3f}")
    print(
        f"target effect_mean={target.posterior.effect_mean:.4f} sd={target.posterior.effect_sd:.4f}"
    )
    print(f"alpha_sensitivity alphas={sens.alphas} means={sens.effect_means}")


if __name__ == "__main__":
    main()
