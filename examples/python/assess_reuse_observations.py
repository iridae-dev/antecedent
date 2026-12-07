#!/usr/bin/env python3
"""Assess a simulated observational fit before reusing it for a decision.

The declared graph adjusts for measured ``z``. The original effect posterior is adapted
for study ranking; its normal moment approximation is also combined with independent,
randomized mean differences in the evidence ledger. A conflicting trial and a trial-only
reference make the influence of borrowing visible. This example does not validate the graph,
the common-effect assumption, or the source-to-prior correspondence by inspection alone.
Run: python examples/python/assess_reuse_observations.py
"""

from __future__ import annotations

import antecedent as ant
import numpy as np
from antecedent import decision, design
from antecedent import evidence_ledger as el
from antecedent.joint_distribution import ScientificQuantity
from antecedent.outcomes import require_success
from antecedent.priors import (
    DesignVariable,
    EstimandFingerprint,
    PriorCatalog,
    PriorSource,
    PriorSourceMeta,
)


def run() -> dict:
    rng = np.random.default_rng(128)
    n = 400
    z = rng.normal(size=n)
    t = (z + rng.normal(0.0, 0.8, n) > 0).astype(float)
    y = -0.5 * t + 2.0 * z + rng.normal(0.0, 1.0, n)
    raw = float(y[t == 1].mean() - y[t == 0].mean())
    graph = [("z", "t"), ("z", "y"), ("t", "y")]
    query = ant.AverageEffect("t", "y")
    outcome = ant.analyze(
        {"z": z, "t": t, "y": y},
        graph=graph,
        query=query,
        inference=ant.Bayesian(n_draws=128, backend="conjugate"),
        refute=False,
        execution=ant.Execution(seed=73),
    )
    fitted = require_success(outcome)
    assert fitted.posterior is not None
    mean = float(fitted.posterior.effect_mean)
    variance = float(fitted.posterior.effect_sd) ** 2
    preflight = outcome.study.diagnose()
    overlap = require_success(outcome.study.diagnose_fit())
    assert overlap.fit is not None

    # The artifact retains the effect draws; the row, population and transport identities
    # supplied below are producer declarations, not inferred from that artifact.
    source = PriorSource(
        PriorSourceMeta(
            "observed-fit",
            EstimandFingerprint("ate", "t", "y"),
            fitted.identification.status,
            design=(
                DesignVariable("z", "covariate"),
                DesignVariable("t", "treatment"),
                DesignVariable("y", "outcome"),
            ),
        ),
        bytes(outcome.export(quantity="posterior")),
    )
    state = ScientificQuantity(
        "effect:y",
        "effect",
        "outcome",
        "outcome units",
        "target",
        "do(t=1)-do(t=0)",
        0,
        "ate",
    )
    obs_ids = tuple(el.observation_id("study", i) for i in range(n))
    trial_ids = tuple(el.observation_id("study", i) for i in range(n, n + 200))
    checked = design.adapt_prior_to_signal(
        PriorCatalog([source]),
        query=query,
        sources=[
            design.PriorSignalSource(
                "observed-fit", "ate", "target", ("observed-study",), obs_ids
            )
        ],
        signal=design.GaussianMeanSignal(4.0),
        state=state,
        target_population="target",
        prior_id="observed-prior",
        candidate_observation_ids=trial_ids,
        resolution=128,
    )
    terminal = decision.Contract(
        (
            decision.Action("hold", (state,), 0.0 * decision.x(0)),
            decision.Action("use", (state,), decision.x(0) + 0.5),
        ),
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
        horizon=0,
    )
    problem = design.DesignDecision.from_contract(
        terminal, prior=checked.prior, state=state
    )
    spec = design.SignalSpec("observed-prior", state, state, ("independent-trial",))
    ranking = require_success(
        design.rank_designs(
            [
                design.Candidate("trial-50", 50, checked.signal),
                design.Candidate("trial-100", 100, checked.signal),
            ],
            decision=problem,
            signal=spec,
            monte_carlo=design.MonteCarlo(4, 4, 16, 0.0),
            mc_error_tolerance=1.0,
        )
    )

    ledger = el.EvidenceLedger()
    prior_source = ledger.add_source(
        el.SourceDeclaration("observed", "prior", observation_ids=obs_ids)
    )
    trial_sources = tuple(
        ledger.add_source(
            el.SourceDeclaration(
                f"randomized-{i}",
                "experiment",
                observation_ids=trial_ids[i * 50 : (i + 1) * 50],
            )
        )
        for i in range(4)
    )
    tau = el.TauPrior((0.0,), (1.0,))
    trial_rng = np.random.default_rng(817)
    # Each scenario has two distinct balanced trials with known conditional variance 1.
    trial_variance = 4.0 / 50
    noise = [trial_rng.normal(size=50) for _ in range(4)]
    assignments = [trial_rng.permutation(np.repeat([0.0, 1.0], 25)) for _ in range(4)]

    def evaluate(effect: float, start: int) -> dict:
        estimates = []
        for assignment, errors in zip(
            assignments[start : start + 2], noise[start : start + 2], strict=True
        ):
            trial_y = effect * assignment + errors
            estimates.append(
                float(trial_y[assignment == 1].mean() - trial_y[assignment == 0].mean())
            )
        estimate = sum(estimates) / 2.0
        likelihood = [
            el.StudySummary(source, estimate, trial_variance)
            for source, estimate in zip(
                trial_sources[start : start + 2], estimates, strict=True
            )
        ]

        def fit(
            label: str, prior: el.MeanPrior, priors: tuple[str, ...] = ()
        ) -> el.HierarchicalPosterior:
            return require_success(
                ledger.hierarchical_borrowing(
                    label, likelihood, mean_prior=prior, tau_prior=tau, priors=priors
                )
            ).value

        borrowed = fit(
            f"borrow-{effect}", el.MeanPrior.normal(mean, variance), (prior_source,)
        )
        weak = fit(f"weak-{effect}", el.MeanPrior.normal(0.0, 100.0))
        trial_only = fit(f"trial-{effect}", el.MeanPrior.flat())
        return {
            "estimate": estimate,
            "group_estimates": tuple(estimates),
            "variance": 4.0 / 100,
            "borrowed": borrowed,
            "weak": weak,
            "trial_only": trial_only,
        }

    concordant = evaluate(-0.5, 0)
    conflicting = evaluate(1.5, 2)

    def borrow_across_groups(
        label: str, target_estimate: float, target_source: str
    ) -> el.HierarchicalPosterior:
        return require_success(
            ledger.hierarchical_borrowing(
                label,
                [
                    el.StudySummary(
                        trial_sources[0], concordant["group_estimates"][0], trial_variance
                    ),
                    el.StudySummary(target_source, target_estimate, trial_variance),
                ],
                mean_prior=el.MeanPrior.normal(mean, variance),
                tau_prior=el.TauPrior((0.0, 1.0), (0.5, 0.5)),
                priors=(prior_source,),
            )
        ).value

    across_groups = {
        "concordant": borrow_across_groups(
            "aligned-groups", concordant["group_estimates"][1], trial_sources[1]
        ),
        "conflicting": borrow_across_groups(
            "conflicting-target", conflicting["group_estimates"][0], trial_sources[2]
        ),
    }

    return {
        "raw": raw,
        "adjusted": mean,
        "adjusted_variance": variance,
        "preflight": preflight,
        "overlap": overlap,
        "assumptions": fitted.identification,
        "assumption_report": outcome.inspect().assumptions,
        "ranking": ranking,
        "checked": checked,
        "problem": problem,
        "signal": spec,
        "ledger": ledger,
        "prior_source": prior_source,
        "trial_sources": trial_sources,
        "obs_ids": obs_ids,
        "trial_ids": trial_ids,
        "overlap_account": ledger.account_observations([prior_source, *trial_sources]),
        "concordant": concordant,
        "conflicting": conflicting,
        "across_groups": across_groups,
    }


def main() -> None:
    result = run()
    print(
        f"Raw association {result['raw']:.3f}; adjusted effect {result['adjusted']:.3f}"
    )
    print("Identification:", result["assumptions"])
    print("Assumptions:", result["assumption_report"])
    print("Preflight blocking:", result["preflight"].blocking)
    print("Fitted propensity:", result["overlap"].fit)
    print("Evidence relationships:", result["overlap_account"].pairs)
    print("Ranked studies:", [(c.id, c.evsi) for c in result["ranking"].candidates])
    for key in ("concordant", "conflicting"):
        case = result[key]
        print(
            key,
            "trial",
            case["estimate"],
            "borrowed",
            case["borrowed"].mean,
            "weak",
            case["weak"].mean,
            "trial-only",
            case["trial_only"].mean,
        )
        print("between-group spread weights:", result["across_groups"][key].tau_posterior)


if __name__ == "__main__":
    main()
