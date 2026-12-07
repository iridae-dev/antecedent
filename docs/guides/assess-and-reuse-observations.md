# Assess and reuse existing observations

The runnable [assess and reuse example](../../examples/python/assess_reuse_observations.py) starts with simulated observational data, inspects a compiled causal analysis, and uses the resulting effect posterior in a study-ranking problem. It also compares borrowing from that fit with a weak-prior and a trial-only analysis of independent randomized evidence. Run it with `python examples/python/assess_reuse_observations.py`.

The fixture assigns treatment more often when a measured baseline variable `z` is high; `z` also increases the outcome. The raw treated-minus-control difference is about **1.82**, while the fitted effect adjusted for `z` is about **−0.55**. The generating effect is −0.5. The graph and adjustment set are declarations for this fixture: the data do not establish that all confounders were measured, that treatment precedes the outcome, or that the causal graph is correct.

The example reads the prepared study's identification and assumptions, fit-free preflight, and fitted propensity range and arm effective sample sizes. The fitted scores are diagnostics of the declared propensity model, not proof of positivity, exchangeability, or transportability. The observed extreme scores should be reviewed even though this fixture's fit converges. Calibration, where unmeasured, is not a coverage claim.

The original posterior artifact supplies retained effect draws to `design.adapt_prior_to_signal`. The caller declares the corresponding population, quantity, evidence lineage, and observation identities. The checked prior is used with a contract-derived decision and native Gaussian signal to compare 50- and 100-observation alternatives. The decision values one additional outcome unit at one utility unit and uses a −0.5 threshold. The signal assumes a known per-observation variance of 4 for the balanced trial contrast; its EVSI is a Monte Carlo point estimate, with ranking uncertainty and calibration not measured. These are hypothetical alternative studies, not completed data or a recommendation with costs included.

The example then takes the observational posterior's reported mean and variance as an **explicit normal approximation** and declares that normal distribution as a mean prior to the evidence ledger. For each of two separately simulated scenarios it supplies two independent, balanced randomized studies, each with a known conditional outcome variance of 1. One scenario has the same true effect as the original data; the other has a different true effect. The ledger checks the declared row identities for overlap before the normal-normal calculation, and the tests check its result against a separate precision-weighted calculation. A flat prior gives the trial-only reference; `Normal(0, 100)` gives an explicitly weak but proper reference. The conflicting scenario shows the cost of insisting on a common effect: borrowing can pull the result far from the randomized evidence.

The ledger checks the declared evidence identities, not whether the supplied normal parameters actually came from that posterior or whether separately named sources share hidden observations. The example constructs the parameters directly from the fit, but another integration must preserve and verify that association itself. The common-effect model fixes the between-study standard deviation to zero; it does not detect or repair a changed mechanism. Independently assigned, disjoint rows alone do not establish that the observational and randomized effects have the same population, estimand, or mechanism. When those assumptions are not credible, use the trial-only result or a justified model for heterogeneity instead of treating borrowing as validated.

The cross-group sensitivity case holds one reference trial fixed and pairs it
with either a concordant target trial or a conflicting one. Each comparison
checks the prior and both trials for shared observations. The declared
between-study standard deviation may be zero or one outcome unit, with equal
prior weight. The conflicting target shifts more posterior weight toward the
larger spread. The result is a sensitivity analysis under the declared
normal-normal model, with the original trial-only references available for
comparison. See the [ledger artifact section](../evidence-ledger.md#artifact)
for how the current format carries operations and numeric summaries.
