# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.1.3", "scipy==1.14.1", "pandas==2.2.3", "statsmodels==0.14.4"]
# ///
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Pinned external reference for the filtered, smoothed and predictive laws of a nowcast.

A nowcast declares a linear-Gaussian state-space model with fixed parameters

    alpha_{t+1} = T alpha_t + c_t + R eps_t,  eps_t ~ N(0, Q),   alpha_0 ~ N(a0, P0),

latent series x_s = l_s' alpha, observed series that are window aggregates (a sum, a mean or
the last value) of a latent series with independent noise of a declared variance, a ragged edge
and missing values, and target functionals of the latent path. The reference here builds the
same model in `statsmodels.tsa.statespace.kalman_smoother.KalmanSmoother` with the system
matrices supplied, never estimated, and with missing observations as NaN:

* the state is stacked with its own lags, `[alpha_t, alpha_{t-1}, ..., alpha_{t-L}]`, so a
  window aggregate over `length` periods ending at `t` is an ordinary linear observation of the
  stacked state at `t` (the lag-state treatment of temporal aggregation; Harvey 1989,
  Durbin and Koopman 2012, mixed-frequency use in Marcellino-style and Banbura-Modugno
  state-space nowcasts), and a target functional of the latent path ending at the last period
  is a linear read of the stacked filtered state at the last period;
* the filtered and smoothed means, the predictive law of the targets (the filtered law of the
  stacked state read through the functionals) and the log-likelihood are taken from
  statsmodels.

The same quantities are computed a second way with no recursion at all: the whole latent path
is one Gaussian vector, the observations are linear in it plus independent noise, and the
conditional law is the Gaussian conditioning formula. The generator refuses to write a fixture
unless the two agree, and records the largest disagreement.

Observation values are drawn once from the declared model by a seeded NumPy generator and
rounded to four decimals, so the Rust consumer evaluates the very numbers stored here.

    uv run --script assurance/verification/conformance/state/nowcast_kalman/reference.py          # write
    uv run --frozen --script assurance/verification/conformance/state/nowcast_kalman/reference.py --check
"""

from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
from statsmodels.tsa.statespace.kalman_smoother import KalmanSmoother

HERE = Path(__file__).resolve().parent
EXPECTED = HERE / "expected.json"
PINS = {"numpy": "2.1.3", "scipy": "1.14.1", "pandas": "2.2.3", "statsmodels": "0.14.4"}

# A local linear trend: level m_t and slope g_t, with correlated state shocks, a deterministic
# input in the level equation, and a non-diagonal initial covariance.
MODEL = {
    "n_states": 2,
    "n_shocks": 2,
    "transition": [1.0, 1.0, 0.0, 0.8],
    "disturbance_loading": [1.0, 0.0, 0.0, 1.0],
    "state_cov": [0.30, 0.05, 0.05, 0.10],
    "initial_mean": [1.0, 0.2],
    "initial_cov": [1.5, 0.2, 0.2, 0.5],
}
# Latent series: x1 is the level, x2 = 0.5 level + slope.
LATENT = [
    {"name": "x1", "loading": [1.0, 0.0]},
    {"name": "x2", "loading": [0.5, 1.0]},
]
SCOPE = {
    "population": "reference population",
    "regime": "observed",
    "units": "index points",
    "intervention": "none",
    "evidence": [],
}

CASES = (
    {
        "case": "quarterly_sum_and_monthly_indicator_with_ragged_edge",
        "seed": 20240611,
        "clock": 12,
        # c_t of the transition from period t to t + 1, one row of two entries per period.
        "state_input": [[0.05 * t, -0.01] for t in range(12)],
        "observed": [
            {
                "name": "gdp_q", "latent": "x1", "kind": "sum", "length": 3, "stride": 3,
                "offset": 0, "allow_incomplete_trailing": False, "variance": 0.20,
                # window 3 (periods 9-11) is the ragged edge: not yet released.
                "missing_windows": [3],
            },
            {
                "name": "ind_m", "latent": "x2", "kind": "end_of_window", "length": 1,
                "stride": 1, "offset": 0, "allow_incomplete_trailing": False, "variance": 0.10,
                # period 4 is a missing value inside the sample; periods 9-11 are the edge.
                "missing_windows": [4, 9, 10, 11],
            },
        ],
        "targets": [
            {"name": "q4_sum_x1", "kind": "window", "latent": "x1", "window": "sum",
             "start": 9, "length": 3},
            {"name": "last_x2", "kind": "window", "latent": "x2", "window": "end_of_window",
             "start": 11, "length": 1},
            {"name": "h2_mean_x2", "kind": "window", "latent": "x2", "window": "mean",
             "start": 6, "length": 6},
            {"name": "mix", "kind": "weighted",
             "terms": [{"latent": "x1", "period": 10, "weight": 0.5},
                       {"latent": "x2", "period": 11, "weight": -1.0}]},
        ],
    },
    {
        "case": "quarterly_mean_with_incomplete_trailing_window",
        "seed": 20240612,
        "clock": 11,
        "state_input": [],
        "observed": [
            {
                "name": "ind_q", "latent": "x2", "kind": "mean", "length": 3, "stride": 3,
                "offset": 0, "allow_incomplete_trailing": True, "variance": 0.15,
                # window 3 (periods 9-11) runs past the clock of 11 periods: no value.
                "missing_windows": [3],
            },
            {
                "name": "gdp_q", "latent": "x1", "kind": "sum", "length": 3, "stride": 3,
                "offset": 0, "allow_incomplete_trailing": True, "variance": 0.20,
                "missing_windows": [1, 3],
            },
            {
                "name": "ind_m", "latent": "x1", "kind": "end_of_window", "length": 1,
                "stride": 1, "offset": 0, "allow_incomplete_trailing": False, "variance": 0.05,
                "missing_windows": [7, 8, 9, 10],
            },
        ],
        "targets": [
            {"name": "q3_sum_x1", "kind": "window", "latent": "x1", "window": "sum",
             "start": 8, "length": 3},
            {"name": "q2_mean_x2", "kind": "window", "latent": "x2", "window": "mean",
             "start": 3, "length": 3},
        ],
    },
)

WINDOW_WEIGHTS = {"sum": lambda n: [1.0] * n, "mean": lambda n: [1.0 / n] * n,
                  "end_of_window": lambda n: [0.0] * (n - 1) + [1.0]}


def window_count(clock: int, stride: int, offset: int) -> int:
    return 0 if offset >= clock else (clock - 1 - offset) // stride + 1


def latent_loading(name: str) -> np.ndarray:
    return np.array(next(s["loading"] for s in LATENT if s["name"] == name))


def system(case: dict):
    n = MODEL["n_states"]
    t_mat = np.array(MODEL["transition"]).reshape(n, n)
    r_mat = np.array(MODEL["disturbance_loading"]).reshape(n, MODEL["n_shocks"])
    q_mat = np.array(MODEL["state_cov"]).reshape(MODEL["n_shocks"], MODEL["n_shocks"])
    a0 = np.array(MODEL["initial_mean"])
    p0 = np.array(MODEL["initial_cov"]).reshape(n, n)
    clock = case["clock"]
    c = np.zeros((clock, n))
    for t, row in enumerate(case["state_input"]):
        c[t] = row
    return t_mat, r_mat, q_mat, a0, p0, c


def observation_rows(case: dict):
    """Every observation row: (series, window, end period, [(period, latent, weight)], variance)."""
    clock = case["clock"]
    rows = []
    for series in case["observed"]:
        weights = WINDOW_WEIGHTS[series["kind"]](series["length"])
        for k in range(window_count(clock, series["stride"], series["offset"])):
            start = series["offset"] + k * series["stride"]
            end = start + series["length"]
            if end > clock:
                continue  # a window that runs past the clock is not observable
            terms = [(start + i, series["latent"], w) for i, w in enumerate(weights) if w != 0.0]
            rows.append({"series": series["name"], "window": k, "end": end - 1,
                         "terms": terms, "variance": series["variance"],
                         "missing": k in series["missing_windows"]})
    return rows


def target_terms(case: dict):
    out = []
    for target in case["targets"]:
        if target["kind"] == "weighted":
            terms = [(t["period"], t["latent"], t["weight"]) for t in target["terms"]]
        else:
            weights = WINDOW_WEIGHTS[target["window"]](target["length"])
            terms = [(target["start"] + i, target["latent"], w)
                     for i, w in enumerate(weights) if w != 0.0]
        out.append((target["name"], terms))
    return out


def simulate_values(case: dict, rows: list[dict]) -> None:
    """Draw the latent path from the declared model and store the rounded window values."""
    t_mat, r_mat, q_mat, a0, p0, c = system(case)
    rng = np.random.default_rng(case["seed"])
    clock = case["clock"]
    alpha = np.zeros((clock, MODEL["n_states"]))
    alpha[0] = rng.multivariate_normal(a0, p0)
    for t in range(clock - 1):
        alpha[t + 1] = t_mat @ alpha[t] + c[t] + r_mat @ rng.multivariate_normal(
            np.zeros(MODEL["n_shocks"]), q_mat)
    for row in rows:
        mean = sum(w * latent_loading(name) @ alpha[p] for p, name, w in row["terms"])
        row["value"] = round(float(mean + np.sqrt(row["variance"]) * rng.standard_normal()), 4)


def statsmodels_oracle(case: dict, rows: list[dict]) -> dict:
    """The stacked-lag model in statsmodels' KalmanSmoother with supplied matrices."""
    t_mat, r_mat, q_mat, a0, p0, c = system(case)
    n, clock = MODEL["n_states"], case["clock"]
    row_span = max(row["end"] - min(p for p, _, _ in row["terms"]) for row in rows)
    target_span = max(
        clock - 1 - min(p for p, _, _ in terms) for _, terms in target_terms(case)
    )
    lags = max(row_span, target_span)
    k = n * (lags + 1)
    big_t = np.zeros((k, k))
    big_t[:n, :n] = t_mat
    for i in range(1, lags + 1):
        big_t[i * n:(i + 1) * n, (i - 1) * n:i * n] = np.eye(n)
    sel = np.zeros((k, MODEL["n_shocks"]))
    sel[:n] = r_mat
    big_a0 = np.zeros(k)
    big_a0[:n] = a0
    big_p0 = np.zeros((k, k))
    big_p0[:n, :n] = p0
    series_names = [s["name"] for s in case["observed"]]
    design = np.zeros((len(series_names), k))
    endog = np.full((clock, len(series_names)), np.nan)
    for row in rows:
        j = series_names.index(row["series"])
        end = row["end"]
        if row["window"] == 0:
            # every window of a series has the same weights over the lags behind its end
            for p, name, w in row["terms"]:
                lag = end - p
                design[j, lag * n:(lag + 1) * n] += w * latent_loading(name)
        if not row["missing"]:
            endog[end, j] = row["value"]
    h = np.diag([s["variance"] for s in case["observed"]])
    intercept = np.zeros((k, clock))
    intercept[:n, :] = c.T
    model = KalmanSmoother(
        k_endog=len(series_names), k_states=k, k_posdef=MODEL["n_shocks"], nobs=clock
    )
    model.bind(endog)
    model["design"] = design
    model["obs_cov"] = h
    model["transition"] = big_t
    model["state_intercept"] = intercept
    model["selection"] = sel
    model["state_cov"] = q_mat
    model.initialize_known(big_a0, big_p0)
    result = model.smooth()
    final_mean = result.filtered_state[:, -1]
    final_cov = result.filtered_state_cov[:, :, -1]
    names, means, covs = [], [], []
    reads = []
    for name, terms in target_terms(case):
        read = np.zeros(k)
        for p, latent, w in terms:
            lag = clock - 1 - p
            read[lag * n:(lag + 1) * n] += w * latent_loading(latent)
        names.append(name)
        reads.append(read)
    reads = np.array(reads)
    return {
        "filtered_means": result.filtered_state[:n, :].T,
        "smoothed_means": result.smoothed_state[:n, :].T,
        "target_names": names,
        "target_mean": reads @ final_mean,
        "target_cov": reads @ final_cov @ reads.T,
        "log_likelihood": float(result.llf),
        "n_used": int(np.sum(~np.isnan(endog))),
        "n_missing": int(np.sum(np.isnan(endog)) - (clock * len(series_names) - len(rows))),
    }


def brute_force(case: dict, rows: list[dict]) -> dict:
    """The whole latent path as one Gaussian vector, conditioned on the observed values."""
    t_mat, r_mat, q_mat, a0, p0, c = system(case)
    n, r, clock = MODEL["n_states"], MODEL["n_shocks"], case["clock"]
    # alpha_t = M_t u + k_t with u = (alpha_0, eps_0, ..., eps_{clock-2}).
    dim_u = n + (clock - 1) * r
    big_m = np.zeros((clock * n, dim_u))
    big_k = np.zeros(clock * n)
    big_m[:n, :n] = np.eye(n)
    for t in range(clock - 1):
        big_m[(t + 1) * n:(t + 2) * n] = t_mat @ big_m[t * n:(t + 1) * n]
        big_m[(t + 1) * n:(t + 2) * n, n + t * r:n + (t + 1) * r] = r_mat
        big_k[(t + 1) * n:(t + 2) * n] = t_mat @ big_k[t * n:(t + 1) * n] + c[t]
    sigma_u = np.zeros((dim_u, dim_u))
    sigma_u[:n, :n] = p0
    for t in range(clock - 1):
        sigma_u[n + t * r:n + (t + 1) * r, n + t * r:n + (t + 1) * r] = q_mat
    mu_u = np.zeros(dim_u)
    mu_u[:n] = a0
    mu = big_m @ mu_u + big_k
    sigma = big_m @ sigma_u @ big_m.T

    def loading_vector(terms):
        v = np.zeros(clock * n)
        for p, name, w in terms:
            v[p * n:(p + 1) * n] += w * latent_loading(name)
        return v

    observed = [row for row in rows if not row["missing"]]

    def condition(functionals: np.ndarray, upto: int):
        use = [row for row in observed if row["end"] <= upto]
        if not use:
            return functionals @ mu, functionals @ sigma @ functionals.T, 0.0
        d = np.array([loading_vector(row["terms"]) for row in use])
        y = np.array([row["value"] for row in use])
        h = np.diag([row["variance"] for row in use])
        s_y = d @ sigma @ d.T + h
        gain = functionals @ sigma @ d.T @ np.linalg.inv(s_y)
        mean = functionals @ mu + gain @ (y - d @ mu)
        cov = functionals @ sigma @ functionals.T - gain @ d @ sigma @ functionals.T
        _, logdet = np.linalg.slogdet(s_y)
        resid = y - d @ mu
        ll = -0.5 * (len(y) * np.log(2 * np.pi) + logdet + resid @ np.linalg.solve(s_y, resid))
        return mean, cov, float(ll)

    selectors = np.zeros((n, clock * n))
    filtered, smoothed = [], []
    for t in range(clock):
        sel = np.zeros((n, clock * n))
        sel[:, t * n:(t + 1) * n] = np.eye(n)
        filtered.append(condition(sel, t)[0])
        smoothed.append(condition(sel, clock)[0])
    del selectors
    reads = np.array([loading_vector(terms) for _, terms in target_terms(case)])
    mean, cov, ll = condition(reads, clock)
    return {"filtered_means": np.array(filtered), "smoothed_means": np.array(smoothed),
            "target_mean": mean, "target_cov": cov, "log_likelihood": ll}


def solve_case(spec: dict) -> dict:
    rows = observation_rows(spec)
    simulate_values(spec, rows)
    reference = statsmodels_oracle(spec, rows)
    second = brute_force(spec, rows)
    gap = max(
        float(np.max(np.abs(reference[key] - second[key])))
        for key in ("filtered_means", "smoothed_means", "target_mean", "target_cov")
    )
    gap = max(gap, abs(reference["log_likelihood"] - second["log_likelihood"]))
    if gap > 1e-9:
        raise SystemExit(f"{spec['case']}: statsmodels and the Gaussian conditioning differ by {gap}")
    declared = []
    for series in spec["observed"]:
        values = [None] * window_count(spec["clock"], series["stride"], series["offset"])
        for row in rows:
            if row["series"] == series["name"] and not row["missing"]:
                values[row["window"]] = row["value"]
        declared.append({k: v for k, v in series.items() if k != "missing_windows"}
                        | {"values": values})
    return {
        "case": spec["case"],
        "seed": spec["seed"],
        "declaration": {
            "model": MODEL | {"state_input": [x for row in spec["state_input"] for x in row]},
            "clock": spec["clock"],
            "latent": LATENT,
            "observed": declared,
            "targets": spec["targets"],
            "scope": SCOPE,
        },
        "expected": {
            "filtered_means": reference["filtered_means"].tolist(),
            "smoothed_means": reference["smoothed_means"].tolist(),
            "target_names": reference["target_names"],
            "target_mean": reference["target_mean"].tolist(),
            "target_cov": reference["target_cov"].tolist(),
            "log_likelihood": reference["log_likelihood"],
            "n_used": reference["n_used"],
        },
        "agreement_with_gaussian_conditioning": gap,
    }


REVIEW_OWNED = ("reference_review", "executing_assertion")


def committed_review() -> dict:
    if not EXPECTED.is_file():
        return {}
    oracle = json.loads(EXPECTED.read_text(encoding="utf-8")).get("oracle", {})
    return {k: oracle[k] for k in REVIEW_OWNED if k in oracle}


def build() -> dict:
    for package, version in PINS.items():
        installed = importlib.metadata.version(package)
        if installed != version:
            raise SystemExit(f"{package} {installed} is installed; the reference pins {version}")
    document = {
        "oracle": {
            "kind": "external_package",
            "project": "statsmodels",
            "version": PINS["statsmodels"],
            "method": (
                "statsmodels.tsa.statespace.kalman_smoother.KalmanSmoother with supplied system "
                "matrices (no parameter estimation), missing observations as NaN, the state "
                "stacked with its lags so that window aggregates and window targets are linear "
                "reads of the stacked state; cross-checked in the generator against one-shot "
                "Gaussian conditioning of the whole latent path"
            ),
            "generator": "assurance/verification/conformance/state/nowcast_kalman/reference.py",
            "generator_retained": True,
            "environment_lock": "assurance/verification/conformance/state/nowcast_kalman/reference.py.lock",
            "command": "uv run --frozen --script assurance/verification/conformance/state/nowcast_kalman/reference.py --check",
            "limitations": (
                "Two small synthetic cases at fixed declared parameters: the filtering, smoothing "
                "and predictive statements of the model are checked, not the estimation of its "
                "parameters, and not any calibration of the nowcast against outcomes."
            ),
            "asserted_outputs": [
                "cases[*].expected.filtered_means",
                "cases[*].expected.smoothed_means",
                "cases[*].expected.target_mean",
                "cases[*].expected.target_cov",
                "cases[*].expected.log_likelihood",
                "cases[*].expected.n_used",
            ],
            "context_only_outputs": ["seed", "agreement_with_gaussian_conditioning"],
            "historical_exposure": "none: written for this fixture from the statsmodels public API and the Gaussian conditioning formula.",
        },
        "schema_version": 1,
        "cases": [solve_case(spec) for spec in CASES],
    }
    document["oracle"].update(committed_review())
    return document


def main() -> int:
    document = build()
    if "--check" in sys.argv[1:]:
        committed = json.loads(EXPECTED.read_text(encoding="utf-8"))
        problems = []
        stored_oracle = {k: v for k, v in committed["oracle"].items() if k not in REVIEW_OWNED}
        fresh_oracle = {k: v for k, v in document["oracle"].items() if k not in REVIEW_OWNED}
        if fresh_oracle != stored_oracle:
            problems.append("oracle record differs")
        if len(document["cases"]) != len(committed["cases"]):
            problems.append("case count")
        for fresh, stored in zip(document["cases"], committed["cases"], strict=False):
            if fresh["declaration"] != stored["declaration"]:
                problems.append(f"{fresh['case']}: declaration")
            for key in ("filtered_means", "smoothed_means", "target_mean", "target_cov"):
                if not np.allclose(fresh["expected"][key], stored["expected"][key],
                                   rtol=1e-9, atol=1e-11):
                    problems.append(f"{fresh['case']}.{key}")
            if not np.isclose(fresh["expected"]["log_likelihood"],
                              stored["expected"]["log_likelihood"], rtol=1e-9, atol=0):
                problems.append(f"{fresh['case']}.log_likelihood")
        for problem in problems:
            print(f"nowcast reference mismatch: {problem}", file=sys.stderr)
        return 1 if problems else 0
    EXPECTED.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
