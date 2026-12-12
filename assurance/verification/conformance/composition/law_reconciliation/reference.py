# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["hierarchicalforecast==1.5.3"]
# ///
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Pinned external reference for the projection reconciliation of draws over a summing structure.

Reconciliation maps every joint draw `y` of the base forecasts (one coordinate per row of the
summing matrix `S`, aggregate rows first, then one identity row per bottom series) to

    y~ = S G y,   G = (S' W^-1 S)^-1 S' W^-1,

the minimum-trace projection onto the coherent subspace for a base-forecast error covariance
`W` (Wickramasuriya, Athanasopoulos and Hyndman 2019). The reference runs Nixtla's
`hierarchicalforecast` 1.5.3 `MinTrace` on the same `S` and the same base draws (one draw per
horizon column):

* `ols` (W = I) is the route's identity estimator;
* `wls_struct` (W = diag(S 1)) and `wls_var` (W = diag of the mean squared in-sample residuals,
  plus the package's 2e-8 ridge) are the route's declared-diagonal estimator, given the
  diagonal the package used;
* `mint_shrink` (Schafer-Strimmer shrinkage of the residual covariance) is the route's
  shrinkage estimator on the same residual rows.

The same maps are also computed here from the formula, in NumPy, with explicit inverses: for
the first three they must agree with the package to rounding; for the shrinkage estimator the
package adds a ridge of 2e-8 to the diagonal of `W`, so the formula value (with no ridge) is
the stored reference to compare tightly, and the package value is stored to compare loosely.

Base draws and error rows are drawn once with a seeded NumPy generator and rounded to four
decimals, so the Rust consumer evaluates the very numbers stored here.

    uv run --script assurance/verification/conformance/composition/law_reconciliation/reference.py          # write
    uv run --frozen --script assurance/verification/conformance/composition/law_reconciliation/reference.py --check
"""

from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
from hierarchicalforecast.methods import MinTrace

HERE = Path(__file__).resolve().parent
EXPECTED = HERE / "expected.json"
PINS = {"hierarchicalforecast": "1.5.3"}

CASES = (
    {
        "case": "total_of_two",
        "seed": 4101,
        "bottom": ["a", "b"],
        # aggregate rows: (name, [(bottom, weight)])
        "aggregates": [("total", [("a", 1.0), ("b", 1.0)])],
        "draws": 24,
        "error_rows": 40,
    },
    {
        "case": "three_bottom_two_levels_with_a_weighted_row",
        "seed": 4102,
        "bottom": ["a", "b", "c"],
        "aggregates": [
            ("total", [("a", 1.0), ("b", 1.0), ("c", 1.0)]),
            ("ab", [("a", 1.0), ("b", 1.0)]),
            ("mix", [("a", 0.5), ("c", 2.0)]),
        ],
        "draws": 30,
        "error_rows": 50,
    },
)


def summing_matrix(case: dict) -> np.ndarray:
    m = len(case["bottom"])
    rows = []
    for _, terms in case["aggregates"]:
        row = np.zeros(m)
        for bottom, weight in terms:
            row[case["bottom"].index(bottom)] += weight
        rows.append(row)
    return np.vstack([*rows, np.eye(m)])


def projection(s: np.ndarray, w: np.ndarray) -> np.ndarray:
    """G = (S' W^-1 S)^-1 S' W^-1, with explicit inverses (the reference, not the route)."""
    w_inv = np.linalg.inv(w)
    return np.linalg.inv(s.T @ w_inv @ s) @ s.T @ w_inv


def schafer_strimmer(errors: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Shrinkage toward the diagonal on the correlation scale, from the published estimator.

    With the columns centred and standardised (denominator R - 1), r_ij the sample correlation,
    w_kij the product of the standardised errors of row k,
    Var^(r_ij) = R / (R - 1)^3 sum_k (w_kij - mean_k w_kij)^2 and
    lambda = sum_{i != j} Var^(r_ij) / sum_{i != j} r_ij^2, clipped to [0, 1];
    W = D^(1/2) (lambda I + (1 - lambda) R_corr) D^(1/2), D the sample variances.
    """
    r_rows, n = errors.shape
    centred = errors - errors.mean(axis=0)
    sd = np.sqrt((centred**2).sum(axis=0) / (r_rows - 1))
    z = centred / sd
    corr = z.T @ z / (r_rows - 1)
    off = ~np.eye(n, dtype=bool)
    var_r = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            w = z[:, i] * z[:, j]
            var_r[i, j] = r_rows / (r_rows - 1) ** 3 * ((w - w.mean()) ** 2).sum()
    raw = var_r[off].sum() / (corr[off] ** 2).sum()
    lam = min(1.0, max(0.0, raw))
    shrunk = lam * np.eye(n) + (1.0 - lam) * corr
    w_mat = np.diag(sd) @ shrunk @ np.diag(sd)
    return w_mat, lam, raw


def package_reconcile(method: str, s, y_hat, errors=None):
    reconciler = MinTrace(method=method)
    kwargs = {}
    if errors is not None:
        kwargs = {"y_insample": errors.T.copy(), "y_hat_insample": np.zeros_like(errors.T)}
    out = reconciler.fit_predict(S=s, y_hat=y_hat.T.copy(), **kwargs)
    return reconciler, np.asarray(out["mean"]).T


def solve_case(spec: dict) -> dict:
    rng = np.random.default_rng(spec["seed"])
    s = summing_matrix(spec)
    n, m = s.shape
    names = [name for name, _ in spec["aggregates"]] + spec["bottom"]
    # Incoherent base draws: a coherent signal plus independent noise of differing scales.
    bottom = rng.normal([10.0, 6.0, 8.0][:m], [1.5, 1.0, 2.0][:m], size=(spec["draws"], m))
    scales = np.linspace(0.5, 1.5, n)
    base = np.round(bottom @ s.T + rng.normal(0.0, 1.0, size=(spec["draws"], n)) * scales, 4)
    errors = np.round(rng.normal(0.0, 1.0, size=(spec["error_rows"], n)) * scales
                      + 0.4 * rng.normal(size=(spec["error_rows"], 1)), 4)
    coherent_bottom = np.round(rng.normal(5.0, 2.0, size=(spec["draws"], m)), 4)
    coherent = coherent_bottom @ s.T
    estimators = {}

    def record(key, w, package_mean, extra=None):
        g = projection(s, w)
        formula = base @ g.T @ s.T
        if package_mean is not None:
            gap = float(np.max(np.abs(formula - package_mean)))
        else:
            gap = None
        reconciled_cov = np.cov(formula.T, ddof=1)
        estimators[key] = {
            "reconciled": formula.tolist(),
            "bottom": (base @ g.T).tolist(),
            "reconciled_sample_covariance": reconciled_cov.tolist(),
            "projection_g": g.tolist(),
            "coherent_input_image": (coherent @ g.T @ s.T).tolist(),
            "package_reconciled": None if package_mean is None else package_mean.tolist(),
            "formula_vs_package_max_abs_difference": gap,
            **(extra or {}),
        }
        return gap

    # ols: W = I.
    _, mean = package_reconcile("ols", s, base)
    gap = record("identity", np.eye(n), mean)
    assert gap < 1e-9, gap
    # wls_struct: W = diag(S 1).
    pkg, mean = package_reconcile("wls_struct", s, base)
    variances = s.sum(axis=1)
    gap = record("variance_scaling_structural", np.diag(variances), mean,
                 {"variances": variances.tolist()})
    assert gap < 1e-9, gap
    # wls_var: W = diag(mean squared residual) + the package's ridge, given as it used it.
    pkg, mean = package_reconcile("wls_var", s, base, errors)
    used = np.diag(pkg.W).copy()
    gap = record("variance_scaling_residual", np.diag(used), mean, {"variances": used.tolist()})
    assert gap < 1e-9, gap
    # mint_shrink: the formula's W has no ridge; the package's has 2e-8 on the diagonal.
    pkg, mean = package_reconcile("mint_shrink", s, base, errors)
    w_formula, lam, raw = schafer_strimmer(errors)
    w_gap = float(np.max(np.abs(np.asarray(pkg.W) - w_formula)))
    assert w_gap < 1e-6, w_gap
    gap = record("shrinkage", w_formula, mean, {
        "lambda": lam, "raw_lambda": raw,
        "error_rows": errors.tolist(),
        "package_covariance_max_abs_difference": w_gap,
    })
    assert gap < 1e-6, gap
    return {
        "case": spec["case"],
        "seed": spec["seed"],
        "bottom": spec["bottom"],
        "aggregates": [{"name": name, "terms": [{"bottom": b, "weight": w} for b, w in terms]}
                       for name, terms in spec["aggregates"]],
        "row_names": names,
        "summing_matrix": s.tolist(),
        "base_draws": base.tolist(),
        "coherent_bottom_draws": coherent_bottom.tolist(),
        "estimators": estimators,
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
            "project": "hierarchicalforecast",
            "version": PINS["hierarchicalforecast"],
            "environment": {name: importlib.metadata.version(name)
                            for name in ("numpy", "scipy", "pandas")},
            "method": (
                "hierarchicalforecast.methods.MinTrace (ols, wls_struct, wls_var, mint_shrink) "
                "fit_predict on the supplied summing matrix and base draws, and the same "
                "projection computed in NumPy from the formula"
            ),
            "generator": "assurance/verification/conformance/composition/law_reconciliation/reference.py",
            "generator_retained": True,
            "environment_lock": "assurance/verification/conformance/composition/law_reconciliation/reference.py.lock",
            "command": "uv run --frozen --script assurance/verification/conformance/composition/law_reconciliation/reference.py --check",
            "limitations": (
                "Two small synthetic hierarchies, and the identity, declared-diagonal and "
                "shrinkage estimators only; the package's sample-covariance estimator (mint_cov) "
                "and its nonnegative and sparse variants have no counterpart in the route. The "
                "package adds a 2e-8 ridge to the shrinkage covariance, so its shrinkage output "
                "is compared loosely and the formula without the ridge tightly. Reconciliation "
                "of the mean assumes unbiased base forecasts; no coverage of the reconciled "
                "law is claimed."
            ),
            "asserted_outputs": [
                "cases[*].estimators[*].reconciled",
                "cases[*].estimators[*].bottom",
                "cases[*].estimators[*].reconciled_sample_covariance",
                "cases[*].estimators[*].coherent_input_image",
                "cases[*].estimators.shrinkage.lambda",
                "cases[*].estimators.shrinkage.package_reconciled",
            ],
            "context_only_outputs": ["seed", "projection_g", "package_covariance_max_abs_difference"],
            "historical_exposure": "none: written for this fixture from the package's public API and the projection formula.",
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
        for fresh, stored in zip(document["cases"], committed["cases"], strict=False):
            if fresh["base_draws"] != stored["base_draws"]:
                problems.append(f"{fresh['case']}: base draws")
            for key, value in fresh["estimators"].items():
                for field in ("reconciled", "bottom", "reconciled_sample_covariance",
                              "package_reconciled"):
                    if not np.allclose(value[field], stored["estimators"][key][field],
                                       rtol=1e-8, atol=1e-9):
                        problems.append(f"{fresh['case']}.{key}.{field}")
        for problem in problems:
            print(f"law reconciliation reference mismatch: {problem}", file=sys.stderr)
        return 1 if problems else 0
    EXPECTED.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
