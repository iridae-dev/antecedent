# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.1.3", "scipy==1.14.1", "arviz==0.20.0", "pymc==5.28.5", "matplotlib==3.9.4"]
# ///
"""Predictive-check laws for one frozen linear data set, from PyMC replicates summarised by ArviZ.

No Antecedent code is imported or run. PyMC (the reference implementation of prior and
posterior predictive sampling: ``pm.sample_prior_predictive`` and ``pm.sample``
followed by ``pm.sample_posterior_predictive``) draws the replicates and ArviZ summarises them:

* the replicate-mean and replicate cross-row-SD summaries come from ``arviz.summary`` and
  ``arviz.mcse`` on the per-draw statistics of the replicates;
* the tail probabilities of the observed statistics come from ``arviz.plot_bpv`` with
  ``kind="t_stat"``: its statistic callable receives the observed rows and the stacked
  replicate rows exactly as ArviZ assembles them, and the Bayesian p-value ArviZ computes is
  ``mean(T(replicate) <= T(observed))`` (the upper tail is the same count with ``>=``). The
  plot's own rounded ``bpv=`` label is checked against the recorded value;
* SciPy closed-form laws (``norm``, ``halfnorm``, ``multivariate_t``, ``t``, ``invgamma``,
  ``binom``) are the cross-check: every PyMC summary is asserted to agree with its closed form
  within the Monte Carlo error before the document is written, and both are recorded.

Prior check: ``beta ~ N((4, 0), diag(1e-4, 1e-4))``; the library's replicate is mean-only, so the
PyMC replicate is the deterministic fitted mean ``X beta`` (a ``pm.Deterministic`` on the
sampled prior), packed as the ``prior_predictive`` group. Posterior check: ``sigma2 ~
InvGamma(.001, .001)``, ``beta | sigma2 ~ N(0, sigma2 * 10^2 I)``, ``y ~ N(X beta, sigma2)`` sampled
with NUTS. Two replicate kinds are drawn from the same posterior: PyMC's standard posterior
predictive ``y_rep ~ N(X beta, sigma2)`` (recorded as context) and the library's
replicate ``y_lib ~ N(X beta, SSR(beta) / chi2_{n+p})`` built in the same model as extra
variables, which feeds the asserted values.

uv run --frozen --script assurance/verification/conformance/bayesian/predictive_checks/reference.py --check --self-test
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import copy
import importlib.metadata
import json
import math
import platform
import warnings
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
from scipy import stats

HERE = Path(__file__).resolve().parent
REL = "assurance/verification/conformance/bayesian/predictive_checks"
N_ROWS = 20
N_SIMS = 200  # replicates the checks under test draw
SIGMAS = (
    6.0  # sigma multiple of every tolerance (two-sided failure probability about 2e-9)
)
DRAWS = 200_000  # replicates per predictive law
CHAINS = 4
SEED = 20240611
SCALE = 10.0  # coefficient prior: beta | sigma2 ~ N(0, sigma2 * SCALE^2 I)
IG_SHAPE = 0.001
IG_RATE = 0.001
PROJECTS = ("pymc", "arviz", "scipy", "numpy", "pytensor", "matplotlib")

t = np.arange(N_ROWS) - 9.5
y = np.array(
    [2 + i // 2 if i % 2 == 0 else 4 + i // 2 for i in range(N_ROWS)], dtype=float
)
x = np.column_stack([np.ones(N_ROWS), t])
p = x.shape[1]
xbar = x.mean(axis=0)


def sample_sd(v) -> float:
    return float(np.std(v, ddof=1))


observed_mean = float(y.mean())
observed_sd = sample_sd(y)
sd_t = sample_sd(t)


def finite_sample_tail(q: float) -> tuple[float, float]:
    """Expected (1 + count) / (1 + n) with count ~ Binomial(N_SIMS, q), and its SD (scipy.stats.binom)."""
    law = stats.binom(N_SIMS, q)
    return (1.0 + law.mean()) / (1.0 + N_SIMS), float(law.std()) / (1.0 + N_SIMS)


def tolerance(se: float) -> float:
    return max(SIGMAS * se, 1e-12)


def tail_entry(q: float, q_se: float = 0.0) -> dict:
    expected, se = finite_sample_tail(q)
    se = math.hypot(se, N_SIMS / (1.0 + N_SIMS) * q_se)
    return {
        "probability": q,
        "expected_reported": expected,
        "monte_carlo_se": se,
        "tolerance": tolerance(se),
    }


def two_sided(lower: float, upper: float) -> float:
    return min(2.0 * min(lower, upper), 1.0)


def chain_draw(values) -> np.ndarray:
    """A (chain, draw) array from a statistic of replicates stored as (chain, draw, row)."""
    return np.asarray(values)


def mcse(values: np.ndarray) -> float:
    """ArviZ Monte Carlo SE of the mean; zero for a constant sequence."""
    if np.ptp(values) == 0.0:
        return 0.0
    return float(np.asarray(az.mcse(values, method="mean")).item())


def ess(values: np.ndarray) -> float:
    return float(np.asarray(az.ess(values, method="bulk")).item())


def statistic_summary(values: np.ndarray) -> dict:
    """arviz.summary of one per-draw replicate statistic, with its MC SE and bulk ESS."""
    row = az.summary(
        az.convert_to_dataset({"s": values}), kind="stats", round_to="none"
    ).loc["s"]
    n_eff = ess(values) if np.ptp(values) > 0.0 else float(values.size)
    return {
        "mean": float(row["mean"]),
        "sd": float(row["sd"]),
        "kurtosis": float(stats.kurtosis(values.ravel(), fisher=False)),
        "mean_mcse": mcse(values),
        "ess_bulk": n_eff,
    }


def bpv_tails(observed_data, idata, group: str, pair: dict | None = None) -> dict:
    """Tails of the observed location and dispersion statistics via arviz.plot_bpv (kind="t_stat").

    The statistic callables record the arrays ArviZ passes: the observed rows and the stacked
    replicate rows. ``plot_bpv`` then forms ``mean(T_rep <= T_obs)``; the upper tail is the same
    count with ``>=``.
    """
    out = {}
    for name, fn in (
        ("location", lambda v: np.mean(v, axis=-1)),
        ("dispersion", lambda v: np.std(v, axis=-1, ddof=1)),
    ):
        seen: list[np.ndarray] = []

        def recorder(v, fn=fn, seen=seen):
            result = fn(np.asarray(v))
            seen.append(np.asarray(result))
            return result

        data = az.InferenceData(
            **{
                "observed_data": observed_data,
                (
                    "prior_predictive" if group == "prior" else "posterior_predictive"
                ): idata,
            }
        )
        axes = az.plot_bpv(
            data,
            kind="t_stat",
            t_stat=recorder,
            group=group,
            data_pairs=pair,
            bpv=True,
            show=False,
        )
        label = np.atleast_1d(axes).ravel()[0].get_legend().get_texts()[0].get_text()
        plt.close("all")
        observed_stat, replicate_stat = float(seen[0]), seen[1].ravel()
        lower_indicator = (replicate_stat <= observed_stat).astype(float)
        upper_indicator = (replicate_stat >= observed_stat).astype(float)
        lower = float(lower_indicator.mean())
        assert label == f"bpv={lower:.2f}", (label, lower)
        out[name] = {
            "observed": observed_stat,
            "replicate_statistic": replicate_stat,
            "lower": lower,
            "upper": float(upper_indicator.mean()),
            "indicators": (lower_indicator, upper_indicator),
            "bpv_label": label,
        }
    return out


def tail_se(indicator: np.ndarray, shape: tuple[int, int]) -> float:
    return mcse(indicator.reshape(shape))


def within(
    label: str, pymc_value: float, scipy_value: float, se: float, slack: float = 0.0
) -> dict:
    """Assert PyMC agrees with the closed form within SIGMAS Monte Carlo SEs (plus a stated slack)."""
    diff = pymc_value - scipy_value
    bound = SIGMAS * se + slack
    assert abs(diff) <= max(bound, 1e-12), (
        f"{label}: pymc {pymc_value} vs scipy {scipy_value} (bound {bound})"
    )
    return {
        "pymc": pymc_value,
        "scipy": scipy_value,
        "monte_carlo_se": se,
        "difference_in_se": diff / se if se > 0.0 else 0.0,
    }


def sd_se(summary: dict) -> float:
    """MC SE of a sample SD from its kurtosis and effective sample size."""
    return summary["sd"] * math.sqrt(
        max(summary["kurtosis"] - 1.0, 0.0) / (4.0 * summary["ess_bulk"])
    )


def var_se(summary: dict) -> float:
    return summary["sd"] ** 2 * math.sqrt(
        max(summary["kurtosis"] - 1.0, 0.0) / summary["ess_bulk"]
    )


def prior_check() -> dict:
    """beta ~ N((4, 0), diag(1e-4, 1e-4)); replicate = X beta (deterministic fitted mean, no observation noise)."""
    prior_mean = np.array([4.0, 0.0])
    prior_var = np.array([1e-4, 1e-4])
    with pm.Model():
        beta = pm.Normal("beta", mu=prior_mean, sigma=np.sqrt(prior_var), shape=p)
        pm.Deterministic(
            "y", pm.math.dot(x, beta)
        )  # the mean-only replicate: the fitted mean itself
        prior = pm.sample_prior_predictive(
            draws=DRAWS, random_seed=SEED, var_names=["beta", "y"]
        )
    fitted = prior.prior["y"].values  # (1, DRAWS, rows)
    shape = fitted.shape[:2]
    replicate = az.convert_to_dataset({"y": fitted}, group="prior_predictive")
    observed = az.from_dict(observed_data={"y": y}).observed_data
    tails = bpv_tails(observed, replicate, "prior")
    mean_summary = statistic_summary(
        tails["location"]["replicate_statistic"].reshape(shape)
    )
    disp_summary = statistic_summary(
        tails["dispersion"]["replicate_statistic"].reshape(shape)
    )

    # SciPy closed forms: replicate mean is norm, replicate cross-row SD is halfnorm.
    mean_law = stats.norm(
        loc=float(xbar @ prior_mean), scale=math.sqrt(float(xbar**2 @ prior_var))
    )
    scale_sd = math.sqrt(prior_var[1]) * sd_t
    disp_law = stats.halfnorm(scale=scale_sd)
    mean_lower, mean_upper = (
        float(mean_law.cdf(observed_mean)),
        float(mean_law.sf(observed_mean)),
    )
    disp_lower, disp_upper = (
        float(disp_law.cdf(observed_sd)),
        float(disp_law.sf(observed_sd)),
    )
    cross = {
        "replicate_mean_mean": within(
            "prior mean",
            mean_summary["mean"],
            float(mean_law.mean()),
            mean_summary["mean_mcse"],
        ),
        "replicate_mean_sd": within(
            "prior mean sd",
            mean_summary["sd"],
            float(mean_law.std()),
            sd_se(mean_summary),
        ),
        "replicate_dispersion_mean": within(
            "prior dispersion mean",
            disp_summary["mean"],
            float(disp_law.mean()),
            disp_summary["mean_mcse"],
        ),
        "replicate_dispersion_sd": within(
            "prior dispersion sd",
            disp_summary["sd"],
            float(disp_law.std()),
            sd_se(disp_summary),
        ),
        "location_lower_tail": {
            "pymc": tails["location"]["lower"],
            "scipy": mean_lower,
        },
        "location_upper_tail": {
            "pymc": tails["location"]["upper"],
            "scipy": mean_upper,
        },
        "dispersion_lower_tail": {
            "pymc": tails["dispersion"]["lower"],
            "scipy": disp_lower,
        },
        "dispersion_upper_tail": {
            "pymc": tails["dispersion"]["upper"],
            "scipy": disp_upper,
        },
    }
    for key in (
        "location_lower_tail",
        "location_upper_tail",
        "dispersion_lower_tail",
        "dispersion_upper_tail",
    ):
        assert abs(cross[key]["pymc"] - cross[key]["scipy"]) <= 1.0 / DRAWS, key
    q = {
        "loc_lo": tails["location"]["lower"],
        "loc_up": tails["location"]["upper"],
        "dis_lo": tails["dispersion"]["lower"],
        "dis_up": tails["dispersion"]["upper"],
    }
    # Draws of one independent sample: the tails sit at 0 or 1, so their Monte Carlo SE is the binomial SE.
    q_se = {k: float(stats.binom(DRAWS, v).std()) / DRAWS for k, v in q.items()}
    lo, up = (
        tail_entry(q["loc_lo"], q_se["loc_lo"]),
        tail_entry(q["loc_up"], q_se["loc_up"]),
    )
    pm_se = mean_summary["sd"] / math.sqrt(N_SIMS)
    psd_se = mean_summary["sd"] * math.sqrt(
        (mean_summary["kurtosis"] - 1.0) / (4.0 * (N_SIMS - 1))
    )
    pd_se = math.hypot(
        disp_summary["sd"] / math.sqrt(N_SIMS), disp_summary["mean_mcse"]
    )
    return {
        "model": "beta ~ N((4, 0), diag(1e-4, 1e-4)); replicate = X beta, no observation noise (residual prior has no finite mean)",
        "pymc": {
            "draws": DRAWS,
            "seed": SEED,
            "function": "pymc.sample_prior_predictive (Deterministic fitted mean) + arviz.summary/mcse/plot_bpv",
            "replicate_mean": mean_summary,
            "replicate_dispersion": disp_summary,
            "bpv_labels": {
                "location": tails["location"]["bpv_label"],
                "dispersion": tails["dispersion"]["bpv_label"],
            },
            "tail_probabilities": q,
            "tail_probability_se": q_se,
        },
        "scipy_closed_form": {
            "replicate_mean": {
                "family": "normal",
                "mean": float(mean_law.mean()),
                "sd": float(mean_law.std()),
                "kurtosis": 3.0,
            },
            "replicate_dispersion": {
                "family": "half_normal",
                "scale": scale_sd,
                "mean": float(disp_law.mean()),
                "sd": float(disp_law.std()),
            },
            "tail_probabilities": {
                "location_lower": mean_lower,
                "location_upper": mean_upper,
                "dispersion_lower": disp_lower,
                "dispersion_upper": disp_upper,
            },
        },
        "cross_check": cross,
        "predictive_mean": {
            "expected": mean_summary["mean"],
            "monte_carlo_se": pm_se,
            "tolerance": tolerance(pm_se),
        },
        "predictive_sd": {
            "expected": mean_summary["sd"],
            "monte_carlo_se": psd_se,
            "tolerance": tolerance(psd_se),
        },
        "predictive_dispersion_mean": {
            "expected": disp_summary["mean"],
            "monte_carlo_se": pd_se,
            "tolerance": tolerance(pd_se),
        },
        "location_tails": {"lower": lo, "upper": up},
        "dispersion_tails": {
            "lower": tail_entry(q["dis_lo"], q_se["dis_lo"]),
            "upper": tail_entry(q["dis_up"], q_se["dis_up"]),
        },
        "p_value": {
            "expected": two_sided(lo["expected_reported"], up["expected_reported"])
        },
        # A mean-only check scores the cross-row SD one-sided: its upper tail is reported as 1 by
        # the stated rule (unbounded noise reaches any larger spread); the test asserts the rule.
        "mean_only_dispersion_rule": {
            "upper_tail_reported": 1.0,
            "dispersion_p_value": 1.0,
        },
    }


def posterior_check() -> dict:
    """Default Normal-inverse-gamma posterior sampled with NUTS; two replicate kinds."""
    n = N_ROWS

    def parameters():
        sigma2 = pm.InverseGamma("sigma2", alpha=IG_SHAPE, beta=IG_RATE)
        beta = pm.Normal("beta", mu=0.0, sigma=SCALE * pm.math.sqrt(sigma2), shape=p)
        return sigma2, pm.math.dot(x, beta)

    with pm.Model():
        sigma2, mu = parameters()
        pm.Normal("y", mu=mu, sigma=pm.math.sqrt(sigma2), observed=y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trace = pm.sample(
                draws=DRAWS // CHAINS,
                tune=2000,
                chains=CHAINS,
                cores=CHAINS,
                random_seed=SEED,
                target_accept=0.9,
                progressbar=False,
            )
    # Replicate model: the same parameters (their values are read from the trace, not resampled)
    # plus the textbook replicate y and the library's replicate y_lib.
    with pm.Model():
        sigma2, mu = parameters()
        pm.Normal("y", mu=mu, sigma=pm.math.sqrt(sigma2), shape=n)
        # The library's replicate law: sigma_rep^2 = SSR(beta) / chi2_{n+p}, y_lib | beta ~ N(X beta, sigma_rep^2).
        ssr = ((y - mu) ** 2).sum()
        chi2 = pm.ChiSquared("chi2_rep", nu=n + p)
        pm.Normal("y_lib", mu=mu, sigma=pm.math.sqrt(ssr / chi2), shape=n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictive = pm.sample_posterior_predictive(
                trace, var_names=["y", "y_lib"], random_seed=SEED + 1, progressbar=False
            )
    divergences = int(trace.sample_stats["diverging"].values.sum())
    diag = az.summary(
        trace, var_names=["sigma2", "beta"], kind="diagnostics", round_to="none"
    )
    r_hat_max, ess_min = float(diag["r_hat"].max()), float(diag["ess_bulk"].min())
    assert divergences == 0 and r_hat_max < 1.01, (divergences, r_hat_max)

    # SciPy closed-form posterior (conjugate Normal-inverse-gamma).
    precision = x.T @ x + np.eye(p) / SCALE**2
    unit_cov = np.linalg.inv(precision)
    mean = unit_cov @ (x.T @ y)
    shape = IG_SHAPE + n / 2.0
    rate = IG_RATE + (y @ y - mean @ precision @ mean) / 2.0
    sigma2_law = stats.invgamma(shape, scale=rate)
    df = 2.0 * shape
    beta_law = stats.multivariate_t(loc=mean, shape=(rate / shape) * unit_cov, df=df)
    coef_cov = np.asarray(beta_law.shape) * df / (df - 2.0)
    fitted_law = stats.t(
        df,
        loc=float(xbar @ mean),
        scale=math.sqrt(float(xbar @ np.asarray(beta_law.shape) @ xbar)),
    )
    chi2_df = n + p
    inv_chi2 = stats.invgamma(chi2_df / 2.0, scale=0.5)
    ssr_at_mean = float(np.sum((y - x @ mean) ** 2))
    expected_ssr = ssr_at_mean + float(np.trace(x.T @ x @ coef_cov))
    expected_sigma2_rep = expected_ssr * float(inv_chi2.mean())
    rep_mean_expected = float(fitted_law.mean())
    rep_mean_variance = float(fitted_law.var()) + expected_sigma2_rep / n
    rep_mean_sd = math.sqrt(rep_mean_variance)

    observed = az.from_dict(observed_data={"y": y}).observed_data
    pp = predictive.posterior_predictive
    shape_cd = pp["y_lib"].values.shape[:2]
    lib = bpv_tails(observed, pp, "posterior", pair={"y": "y_lib"})
    std = bpv_tails(observed, pp, "posterior", pair={"y": "y"})
    lib_mean = statistic_summary(
        lib["location"]["replicate_statistic"].reshape(shape_cd)
    )
    lib_disp = statistic_summary(
        lib["dispersion"]["replicate_statistic"].reshape(shape_cd)
    )
    std_mean = statistic_summary(
        std["location"]["replicate_statistic"].reshape(shape_cd)
    )
    std_disp = statistic_summary(
        std["dispersion"]["replicate_statistic"].reshape(shape_cd)
    )

    post = az.summary(
        trace, var_names=["sigma2", "beta"], kind="stats", round_to="none"
    )
    beta_draws = trace.posterior["beta"].values
    cross = {
        "beta_intercept_mean": within(
            "beta0",
            float(post.loc["beta[0]", "mean"]),
            float(mean[0]),
            mcse(beta_draws[..., 0]),
        ),
        "beta_slope_mean": within(
            "beta1",
            float(post.loc["beta[1]", "mean"]),
            float(mean[1]),
            mcse(beta_draws[..., 1]),
        ),
        "sigma2_mean": within(
            "sigma2",
            float(post.loc["sigma2", "mean"]),
            float(sigma2_law.mean()),
            mcse(trace.posterior["sigma2"].values),
        ),
        "library_replicate_mean_mean": within(
            "rep mean", lib_mean["mean"], rep_mean_expected, lib_mean["mean_mcse"]
        ),
        "library_replicate_mean_variance": within(
            "rep mean variance",
            lib_mean["sd"] ** 2,
            rep_mean_variance,
            var_se(lib_mean),
        ),
    }
    # The library's SD-of-replicate-SDs and tails have no closed form; the tails come from PyMC.
    q = {
        "mean_le": lib["location"]["lower"],
        "mean_ge": lib["location"]["upper"],
        "sd_le": lib["dispersion"]["lower"],
        "sd_ge": lib["dispersion"]["upper"],
    }
    q_se = {
        "mean_le": tail_se(lib["location"]["indicators"][0], shape_cd),
        "mean_ge": tail_se(lib["location"]["indicators"][1], shape_cd),
        "sd_le": tail_se(lib["dispersion"]["indicators"][0], shape_cd),
        "sd_ge": tail_se(lib["dispersion"]["indicators"][1], shape_cd),
    }
    pm_se = rep_mean_sd / math.sqrt(N_SIMS)
    psd_se = lib_mean["sd"] * math.sqrt(
        (lib_mean["kurtosis"] - 1.0) / (4.0 * (N_SIMS - 1))
    )
    pd_se = math.hypot(lib_disp["sd"] / math.sqrt(N_SIMS), lib_disp["mean_mcse"])
    loc_lo, loc_up = (
        tail_entry(q["mean_le"], q_se["mean_le"]),
        tail_entry(q["mean_ge"], q_se["mean_ge"]),
    )
    dis_lo, dis_up = (
        tail_entry(q["sd_le"], q_se["sd_le"]),
        tail_entry(q["sd_ge"], q_se["sd_ge"]),
    )
    return {
        "model": "beta | sigma2 ~ N(0, sigma2 10^2 I), sigma2 ~ InvGamma(.001, .001); replicate = X beta + sigma_rep eps, sigma_rep^2 = SSR(beta) / chi2_{n+p}",
        "pymc": {
            "draws": DRAWS,
            "chains": CHAINS,
            "seed": SEED,
            "sampler": "pymc.sample (NUTS, target_accept 0.9, 2000 tuning draws) + pymc.sample_posterior_predictive",
            "divergences": divergences,
            "r_hat_max": r_hat_max,
            "ess_bulk_min": ess_min,
            "library_replicate": {
                "replicate_mean": lib_mean,
                "replicate_dispersion": lib_disp,
                "bpv_labels": {
                    "location": lib["location"]["bpv_label"],
                    "dispersion": lib["dispersion"]["bpv_label"],
                },
                "tail_probabilities": q,
                "tail_probability_se": q_se,
            },
            "standard_replicate": {
                "note": "pymc.sample_posterior_predictive of y ~ N(X beta, sigma2): the textbook posterior predictive, recorded as context",
                "replicate_mean": std_mean,
                "replicate_dispersion": std_disp,
                "tail_probabilities": {
                    "mean_le": std["location"]["lower"],
                    "mean_ge": std["location"]["upper"],
                    "sd_le": std["dispersion"]["lower"],
                    "sd_ge": std["dispersion"]["upper"],
                },
            },
        },
        "scipy_closed_form": {
            "posterior": {
                "mean": mean.tolist(),
                "unit_covariance": unit_cov.tolist(),
                "shape": shape,
                "rate": rate,
                "coefficient_covariance": coef_cov.tolist(),
                "sigma2_mean": float(sigma2_law.mean()),
            },
            "expected_ssr_over_beta": expected_ssr,
            "expected_sigma2_rep": expected_sigma2_rep,
            "replicate_mean_expected": rep_mean_expected,
            "replicate_mean_variance": rep_mean_variance,
        },
        "cross_check": cross,
        "predictive_mean": {
            "expected": lib_mean["mean"],
            "monte_carlo_se": pm_se,
            "tolerance": tolerance(pm_se),
        },
        "predictive_sd": {
            "expected": lib_mean["sd"],
            "monte_carlo_se": psd_se,
            "tolerance": tolerance(psd_se),
        },
        "predictive_dispersion_mean": {
            "expected": lib_disp["mean"],
            "monte_carlo_se": pd_se,
            "tolerance": tolerance(pd_se),
        },
        "location_tails": {"lower": loc_lo, "upper": loc_up},
        "dispersion_tails": {"lower": dis_lo, "upper": dis_up},
        "p_value": {
            "expected": two_sided(
                loc_lo["expected_reported"], loc_up["expected_reported"]
            ),
            "tolerance": 2.0 * max(loc_lo["tolerance"], loc_up["tolerance"]),
        },
        "dispersion_p_value": {
            "expected": two_sided(
                dis_lo["expected_reported"], dis_up["expected_reported"]
            ),
            "tolerance": 2.0 * max(dis_lo["tolerance"], dis_up["tolerance"]),
        },
    }


def run_versions() -> dict:
    versions = {name: importlib.metadata.version(name) for name in PROJECTS}
    versions["python"] = platform.python_version()
    return versions


def build_document() -> dict:
    versions = run_versions()
    prior, posterior = prior_check(), posterior_check()
    generator = f"{REL}/reference.py"
    lock = f"{REL}/reference.py.lock"
    command = f"uv run --frozen --script {generator} --check --self-test"
    return {
        "evidence_roles": ["software", "verification"],
        "evidence_kind": "internal_known_truth",
        "evidence_source": "crates/antecedent/tests/predictive_check_verification.rs",
        "evidence_proposition": "The prior and posterior predictive checks of a Bayesian g-computation publish the observed mean and SD, the replicate mean and cross-row SD moments and the Monte Carlo tails that the stated replicate laws give, as sampled by PyMC (pm.sample_prior_predictive, pm.sample, pm.sample_posterior_predictive) and summarised by ArviZ (summary, mcse, plot_bpv t-statistic Bayesian p-value), with SciPy closed-form laws as the cross-check.",
        "limitations": "One 20-row linear data set, one tight explicit prior for the prior check and the default prior for the posterior check. The library tails are 200-replicate Monte Carlo counts, so the comparison detects shifts larger than six Monte Carlo standard errors of those counts. The reference covers the replicate-law summaries and the raw tail probabilities of the observed mean and cross-row SD; the (1 + count) / (n + 1) convention, the two-sided doubling capped at 1 and the mean-only dispersion rule are asserted by the test from the published rule, not by PyMC or ArviZ. The posterior replicate law is the check defined in the repository (coefficients from the posterior, replicate variance SSR(beta) / chi2 with n + p degrees of freedom), built in PyMC as extra variables; PyMC's standard posterior predictive is recorded as context. The residual-shape and serial axes are not covered. No calibration.",
        "data": {
            "t": t.tolist(),
            "y": y.tolist(),
            "n_sims": N_SIMS,
            "sigmas": SIGMAS,
            "observed_mean": observed_mean,
            "observed_sd": observed_sd,
        },
        "prior_check": prior,
        "posterior_check": posterior,
        "generation": {
            "script": generator,
            "baseline_pins": [
                "assurance/verification/baselines/pymc.toml",
                "assurance/verification/baselines/arviz.toml",
                "assurance/verification/baselines/scipy.toml",
            ],
            "env": command,
        },
        "reference": {
            "project": "pymc",
            "available": True,
            "version": versions["pymc"],
            "versions": versions,
            "command": command,
            "generator_retained": True,
            "note": "PyMC prior and posterior predictive sampling summarised by ArviZ on the declared data and stated replicate laws, cross-checked against SciPy closed forms; no Antecedent code is imported or run.",
            "outputs": {
                "prior_pymc": prior["pymc"],
                "prior_scipy": prior["scipy_closed_form"],
                "posterior_pymc": posterior["pymc"],
                "posterior_scipy": posterior["scipy_closed_form"],
            },
            "generator": generator,
            "environment_lock": lock,
        },
        "oracle": {
            "kind": "external_package",
            "project": "PyMC",
            "version": versions["pymc"],
            "method": "pymc.sample_prior_predictive (deterministic fitted-mean replicate) and pymc.sample plus pymc.sample_posterior_predictive (NUTS posterior, replicate variance SSR(beta) / chi2_{n+p}) with 200,000 replicates each; arviz.summary, arviz.mcse and the arviz.plot_bpv t-statistic Bayesian p-value for the replicate-law summaries and raw tail probabilities; scipy.stats closed-form laws as the cross-check",
            "generator": generator,
            "generator_retained": True,
            "environment_lock": lock,
            "command": command,
            "asserted_outputs": [
                "data.observed_mean and data.observed_sd",
                "prior and posterior predictive_mean, predictive_sd, predictive_dispersion_mean with tolerances",
                "prior and posterior location_tails and dispersion_tails expected_reported with tolerances (finite-sample convention applied to the PyMC raw tail probability)",
                "prior and posterior p_value and dispersion_p_value (two-sided rule applied to those tails)",
            ],
            "context_only_outputs": [
                "data.t",
                "data.y",
                "prior_check.pymc",
                "prior_check.scipy_closed_form",
                "prior_check.cross_check",
                "posterior_check.pymc",
                "posterior_check.scipy_closed_form",
                "posterior_check.cross_check",
                "reference.outputs",
            ],
            "executing_assertion": "crates/antecedent/tests/predictive_check_verification.rs",
        },
    }


def values_close(left, right) -> bool:
    """Documents compare with isclose; the sampling is seeded but platform libm may differ."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return bool(np.isclose(left, right, rtol=1e-9, atol=1e-12, equal_nan=True))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            values_close(left[k], right[k]) for k in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            values_close(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def check(frozen: dict, actual: dict) -> list[str]:
    problems = []
    if not values_close(frozen, actual):
        problems.append("expected.json differs from the regenerated PyMC result")
    if frozen.get("oracle", {}).get("kind") != "external_package":
        problems.append("incorrect oracle origin")
    reference = frozen.get("reference", {})
    if (
        reference.get("project") != "pymc"
        or reference.get("versions") != run_versions()
    ):
        problems.append("recorded library versions differ from the run")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    actual = build_document()
    path = HERE / "expected.json"
    if not args.check and not args.self_test:
        path.write_text(
            json.dumps(actual, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        return 0
    frozen = json.loads(path.read_text(encoding="utf-8"))
    problems = [f"predictive_checks: {p}" for p in check(frozen, actual)]
    if args.self_test:
        for label, mutate in (
            (
                "tail",
                lambda d: d["prior_check"]["location_tails"]["upper"].update(
                    expected_reported=0.5
                ),
            ),
            (
                "posterior moment",
                lambda d: d["posterior_check"]["predictive_sd"].update(expected=1.0),
            ),
            (
                "posterior tail",
                lambda d: d["posterior_check"]["location_tails"]["lower"].update(
                    expected_reported=0.9
                ),
            ),
            ("origin", lambda d: d["oracle"].update(kind="closed_form")),
            ("pin", lambda d: d["reference"]["versions"].update(pymc="0.0")),
        ):
            changed = copy.deepcopy(frozen)
            mutate(changed)
            if not check(changed, actual):
                problems.append(f"fault escaped: {label}")
    print(
        "\n".join(problems)
        if problems
        else "PyMC predictive-check reference and fault controls passed"
    )
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
