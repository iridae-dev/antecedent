# Predictive-check oracle: prior and posterior predictive checks

**Suite path:** `assurance/verification/conformance/bayesian/predictive_checks`

Pinned PyMC 5.28.5 and ArviZ 0.20.0 reference (with SciPy 1.14.1 and NumPy 2.1.3)
for the prior and posterior predictive checks of a Bayesian g-computation on one
frozen 20-row linear data set (`t_i = i - 9.5`, `y = 2, 4, 3, 5, ..., 11, 13`).
Every library version recorded in `expected.json` is read from the run.

`reference.py` reads no Antecedent code. PyMC draws 200,000 replicates per law and
ArviZ summarises them.

- Prior check (tight explicit prior `beta ~ N((4, 0), diag(1e-4, 1e-4))`): the
  library's replicate is mean-only, so the PyMC replicate is the deterministic
  fitted mean `X beta` of `pymc.sample_prior_predictive`, packed as the
  `prior_predictive` group.
- Posterior check (default conjugate prior `beta | sigma2 ~ N(0, sigma2 10^2 I)`,
  `sigma2 ~ InvGamma(.001, .001)`): `pymc.sample` (NUTS, 4 chains) then
  `pymc.sample_posterior_predictive`. The asserted replicate is the library's law
  `y ~ N(X beta, SSR(beta) / chi2_{n+p})`, built in a second PyMC model on the
  same trace; PyMC's textbook replicate `y ~ N(X beta, sigma2)` is recorded as
  context.
- Summaries: `arviz.summary` and `arviz.mcse` of the per-draw replicate mean and
  cross-row SD; tail probabilities from the `arviz.plot_bpv(kind="t_stat")`
  Bayesian p-value `mean(T_rep <= T_obs)` (upper tail with `>=`), whose rounded
  label is checked against the recorded value.
- SciPy closed forms (`norm`, `halfnorm`, `multivariate_t`, `t`, `invgamma`) are
  the cross-check: the script asserts every PyMC summary agrees within six Monte
  Carlo standard errors and records both.

What the reference covers: the replicate-mean and cross-row SD laws (mean, SD)
and the raw tail probabilities of the observed mean and SD. What it does not
cover: PyMC and ArviZ publish no `(1 + count) / (n + 1)` finite-sample
convention, no two-sided `2 min(tails)` capped at 1 and no mean-only dispersion
rule, and no residual-shape or serial axis. The test asserts those from the
published rule, applied to the PyMC raw tail probabilities; the tolerances are
six Monte Carlo standard errors of the 200-replicate summaries.

`crates/antecedent/tests/predictive_check_verification.rs` reads `expected.json`
and compares each published value with it.

    uv run --frozen --script assurance/verification/conformance/bayesian/predictive_checks/reference.py          # rewrite expected.json
    uv run --frozen --script assurance/verification/conformance/bayesian/predictive_checks/reference.py --check --self-test

## Expected summary

Top-level keys: `data, evidence_kind, evidence_proposition, evidence_roles, evidence_source, generation, limitations, oracle, posterior_check, prior_check, reference` (11 fields).
