# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mapie==1.6.0", "puncc==0.9.3", "numpy==1.26.4", "scipy==1.17.1", "scikit-learn==1.10.0", "pandas==3.0.6", "matplotlib==3.11.2"]
# ///
"""Conformal intervals of the five conformal units, from MAPIE and puncc on fixed predictors.

No Antecedent code is imported or run. Every case fixes the predictions a law supplies, so the
oracle comparison is about the conformal step and never about a regression fit: the predictor
handed to the libraries is a lookup that returns exactly those predictions (feature = row index).

* split (absolute residual, rank ceil((n + 1)(1 - alpha))): ``mapie.regression.SplitConformalRegressor``
  with a prefit lookup predictor; the width is read from the interval at a test row.
* rolling (the latest ``window`` rows carry weight one, the others zero): the same MAPIE class on
  the last ``window`` rows, and ``deel.puncc.regression.SplitCP`` with 0/1 ``weight_func`` weights as
  a second reference.
* weighted (declared weights, test weight one): ``deel.puncc.regression.SplitCP`` with a
  ``weight_func`` (the normalised weights w_i / (sum w + 1) and 1 / (sum w + 1) at +infinity, of
  the nonexchangeable split conformal method); an independent exact rational derivation of the
  weighted quantile is asserted equal. MAPIE implements no weighted calibration.
* conformalized quantile (score max(q_lo - y, y - q_hi), same rank, symmetric correction):
  ``mapie.regression.ConformalizedQuantileRegressor`` with three prefit lookup predictors, run
  with ``symmetric_correction=True``.
* adaptive (alpha_{t+1} = alpha_t + gamma (alpha - err_t) over a sliding window of residuals):
  MAPIE implements the recursion only over a fixed calibration set with its level clipped to [0, 1]
  and strict coverage, so it is not the construction. The reference is an explicit loop written
  here: the recursion and the scoring are the textbook ones, each step's window quantile is read from
  MAPIE ``SplitConformalRegressor`` whenever MAPIE accepts the window size, and from the exact
  rational rank otherwise (recorded per step); the two are asserted equal whenever both exist.

  uv run --frozen --script reference.py          # rewrite expected.json
  uv run --frozen --script reference.py --check  # fail when a fresh run differs from expected.json
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import stats

warnings.simplefilter("ignore")
from deel.puncc.api.prediction import BasePredictor  # noqa: E402
from deel.puncc.regression import SplitCP  # noqa: E402
from mapie.regression import ConformalizedQuantileRegressor, SplitConformalRegressor  # noqa: E402
from sklearn.base import BaseEstimator, RegressorMixin  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "expected.json"
PINS = {
    "mapie": "1.6.0",
    "puncc": "0.9.3",
    "numpy": "1.26.4",
    "scipy": "1.17.1",
    "scikit-learn": "1.10.0",
    "pandas": "3.0.6",
    "matplotlib": "3.11.2",
}
INF = float("inf")


class Lookup(BaseEstimator, RegressorMixin):
    """A fixed predictor: the feature is a row index and the prediction is ``values[index]``."""

    def __init__(self, values=None):
        self.values = values

    def fit(self, X, y=None):  # never called: every use is prefit
        return self

    def predict(self, X):
        return np.asarray(self.values, float)[np.asarray(X)[:, 0].astype(int)]

    def __sklearn_is_fitted__(self):
        return True


def rows(start: int, count: int) -> np.ndarray:
    return np.arange(start, start + count).reshape(-1, 1)


def exact_rank(n: int, alpha: str | float) -> int:
    """ceil((n + 1)(1 - alpha)) in exact rational arithmetic."""
    a = Fraction(alpha) if isinstance(alpha, float) else Fraction(alpha)
    return math.ceil((n + 1) * (1 - a))


def exact_kth(scores, alpha) -> float:
    k = exact_rank(len(scores), alpha)
    return INF if k > len(scores) else sorted(scores)[k - 1]


def mapie_width(predictions, outcomes, alpha: str, test_prediction: float) -> float:
    """Half-width of the MAPIE split interval at a test row whose prediction is given."""
    n = len(outcomes)
    values = np.concatenate([predictions, [test_prediction]])
    model = SplitConformalRegressor(
        estimator=Lookup(values), confidence_level=float(1 - Fraction(alpha)), prefit=True
    )
    try:
        model.conformalize(rows(0, n), np.asarray(outcomes, float))
        _, interval = model.predict_interval(rows(n, 1), allow_infinite_bounds=True)
    except ValueError as refusal:
        # MAPIE 1.6.0 refuses a symmetric (absolute-score) interval whose corrected level exceeds
        # one, whatever allow_infinite_bounds says: there is no finite interval to read.
        assert "too low" in str(refusal), refusal
        return None
    lower, upper = float(interval[0, 0, 0]), float(interval[0, 1, 0])
    assert math.isfinite(lower) and math.isfinite(upper)
    assert abs((upper - test_prediction) - (test_prediction - lower)) <= 1e-12 * max(1, abs(upper))
    return upper - test_prediction


def puncc_width(scores_predictions, outcomes, weights, alpha: str, test_prediction: float) -> float:
    n = len(outcomes)
    values = np.concatenate([scores_predictions, [test_prediction]])
    w = np.asarray(weights, float)
    predictor = BasePredictor(Lookup(values), is_trained=True)
    cp = SplitCP(predictor, train=False, weight_func=lambda X: w[np.asarray(X)[:, 0].astype(int)])
    cp.fit(X_calib=rows(0, n), y_calib=np.asarray(outcomes, float))
    _, lower, upper = cp.predict(rows(n, 1), alpha=float(Fraction(alpha)))
    lower, upper = float(np.ravel(lower)[0]), float(np.ravel(upper)[0])
    if math.isinf(upper):
        return INF
    return upper - test_prediction


def same(a: float, b: float, what: str) -> None:
    assert (math.isinf(a) and math.isinf(b)) or abs(a - b) <= 1e-12 * max(1.0, abs(a)), (what, a, b)


def interval(prediction: float, width: float) -> list[float | None]:
    # JSON has no infinity: a whole-line interval is recorded as null ends.
    return [None, None] if math.isinf(width) else [prediction - width, prediction + width]


# ----------------------------------------------------------------------------------------------
# Split
# ----------------------------------------------------------------------------------------------
SPLIT = [
    # name, alpha, calibration predictions, outcomes, test predictions
    (
        "nineteen_rows_alpha_one_tenth",
        "0.1",
        [round(0.25 * ((i * 7) % 11) - 1.0, 2) for i in range(19)],
        [round(0.25 * ((i * 7) % 11) - 1.0 + (-1) ** i * (0.5 + 0.375 * ((i * 5) % 19)), 4) for i in range(19)],
        [-2.0, 0.5, 4.25],
    ),
    (
        "nine_rows_alpha_one_fifth_integer_rank_product",
        "0.2",
        [0.0] * 9,
        [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0],
        [10.0, -3.0],
    ),
    (
        "nineteen_rows_alpha_one_twentieth_rank_equals_n",
        "0.05",
        [0.5 * (i % 4) for i in range(19)],
        [0.5 * (i % 4) + (-1) ** i * (0.25 + 0.5 * ((i * 3) % 19)) for i in range(19)],
        [1.0],
    ),
    (
        "fifteen_rows_alpha_one_quarter",
        "0.25",
        [0.125 * i for i in range(15)],
        [0.125 * i + (-1) ** (i // 2) * (0.75 + 0.5 * ((i * 4) % 15)) for i in range(15)],
        [0.0, 2.0],
    ),
    (
        "four_rows_alpha_one_tenth_is_the_whole_line",
        "0.1",
        [0.0, 1.0, 2.0, 3.0],
        [0.5, 1.75, 0.25, 4.5],
        [5.0],
    ),
]


def split_case(name, alpha, predictions, outcomes, tests):
    scores = [abs(y - p) for p, y in zip(predictions, outcomes, strict=True)]
    assert len(set(scores)) == len(scores), name
    exact = exact_kth(scores, alpha)
    widths = [mapie_width(predictions, outcomes, alpha, t) for t in tests]
    for w in widths:
        if math.isinf(exact):
            assert w is None, name
        else:
            same(w, exact, f"{name}: mapie vs exact rank")
    n = len(scores)
    return {
        "name": name,
        "alpha": float(Fraction(alpha)),
        "alpha_text": alpha,
        "predictions": predictions,
        "outcomes": outcomes,
        "test_predictions": tests,
        "scores": scores,
        "rank": exact_rank(n, alpha),
        "whole_line": math.isinf(exact),
        "width": None if math.isinf(exact) else exact,
        "mapie_widths": widths,
        "mapie_refuses_the_whole_line": math.isinf(exact),
        "intervals": [interval(t, exact) for t in tests],
        "coverage_lower_bound": float(1 - Fraction(alpha)),
    }


# ----------------------------------------------------------------------------------------------
# Rolling and weighted
# ----------------------------------------------------------------------------------------------
def weighted_exact(scores, weights, alpha: str) -> float:
    """Smallest score (ordered by score, then index) whose cumulative mass reaches 1 - alpha,
    with mass w_i / (sum w + 1) on each score and 1 / (sum w + 1) at +infinity."""
    w = [Fraction(x) for x in weights]
    target = (1 - Fraction(alpha)) * (sum(w) + 1)
    cumulative = Fraction(0)
    for score, _, weight in sorted((s, i, w[i]) for i, s in enumerate(scores)):
        cumulative += weight
        if cumulative >= target:
            return score
    return INF


def reaches_target_exactly(scores, weights, alpha: str) -> bool:
    """Whether a cumulative mass equals 1 - alpha exactly (so a floating-point comparison of the
    two, as puncc makes, can land either side of it)."""
    w = [Fraction(x) for x in weights]
    target = (1 - Fraction(alpha)) * (sum(w) + 1)
    cumulative = Fraction(0)
    for _, _, weight in sorted((s, i, w[i]) for i, s in enumerate(scores)):
        cumulative += weight
        if cumulative == target:
            return True
    return False


def check_puncc(widths, exact, scores, weights, alpha, name):
    """puncc compares float cumulative masses with 1 - alpha without a tolerance. Away from an
    exact tie it must equal the exact weighted quantile; at an exact tie it may take the next
    score, and the case records that it did."""
    if reaches_target_exactly(scores, weights, alpha):
        ordered = sorted(scores)
        allowed = {exact}
        if exact in ordered and ordered.index(exact) + 1 < len(ordered):
            allowed.add(ordered[ordered.index(exact) + 1])
        allowed.add(INF)
        assert all(w in allowed for w in widths), (name, widths, exact)
        return True
    for w in widths:
        same(w, exact, f"{name}: puncc vs exact")
    return False


ROLLING = [
    ("thirty_rows_window_nineteen", "0.1", 19, 30, 3),
    ("twelve_rows_window_five_rank_equals_window", "0.2", 5, 12, 5),
    ("nine_rows_window_larger_than_the_rows", "0.2", 20, 9, 7),
    ("window_three_is_the_whole_line", "0.1", 3, 8, 11),
]


def rolling_case(name, alpha, window, n, salt):
    predictions = [0.25 * ((i * salt) % 9) for i in range(n)]
    outcomes = [
        predictions[i] + (-1) ** i * (0.125 + 0.25 * ((i * 5 + salt) % n)) + 0.0625 * i for i in range(n)
    ]
    tests = [0.5, 3.0]
    scores = [abs(y - p) for p, y in zip(predictions, outcomes, strict=True)]
    used = min(window, n)
    tail = slice(n - used, n)
    assert len(set(scores[tail])) == used, name
    exact = exact_kth(scores[tail], alpha)
    weights = [0.0] * (n - used) + [1.0] * used
    on_window = [mapie_width(predictions[tail], outcomes[tail], alpha, t) for t in tests]
    with_weights = [puncc_width(predictions, outcomes, weights, alpha, t) for t in tests]
    assert exact == weighted_exact(scores, weights, alpha)
    puncc_tie = check_puncc(with_weights, exact, scores, weights, alpha, name)
    for w in on_window:
        if math.isinf(exact):
            assert w is None, name
        else:
            same(w, exact, f"{name}: rolling")
    return {
        "name": name,
        "alpha": float(Fraction(alpha)),
        "alpha_text": alpha,
        "window": window,
        "predictions": predictions,
        "outcomes": outcomes,
        "test_predictions": tests,
        "scores": scores,
        "effective_rows": used,
        "whole_line": math.isinf(exact),
        "width": None if math.isinf(exact) else exact,
        "mapie_window_widths": on_window,
        "puncc_weighted_widths": [None if math.isinf(w) else w for w in with_weights],
        "puncc_at_exact_tie": puncc_tie,
        "intervals": [interval(t, exact) for t in tests],
    }


WEIGHTED = [
    (
        "unequal_declared_weights",
        "0.25",
        [0.5, 1.0, 2.0, 0.25, 3.0, 1.0, 0.5, 1.5],
        None,
    ),
    (
        "zero_weight_rows_are_excluded_from_the_effective_rows",
        "0.2",
        [0.0, 2.0, 1.0, 0.0, 4.0, 0.5, 0.0, 1.0, 2.0, 0.25],
        None,
    ),
    ("small_total_weight_is_the_whole_line", "0.2", [0.125, 0.25, 0.5], None),
    (
        "declared_distances_give_the_coverage_gap",
        "0.25",
        [1.0, 2.0, 0.5, 1.5, 1.0, 0.25],
        [0.0, 0.25, 0.5, 0.125, 0.25, 0.5],
    ),
]


def weighted_case(index, name, alpha, weights, distances):
    n = len(weights)
    predictions = [0.25 * ((i * 3) % 7) for i in range(n)]
    outcomes = [predictions[i] + (-1) ** (i + 1) * (0.5 + 0.375 * ((i * 5 + index) % 11)) for i in range(n)]
    tests = [0.0, 2.5]
    scores = [abs(y - p) for p, y in zip(predictions, outcomes, strict=True)]
    assert len(set(scores)) == n, name
    exact = weighted_exact(scores, weights, alpha)
    widths = [puncc_width(predictions, outcomes, weights, alpha, t) for t in tests]
    puncc_tie = check_puncc(widths, exact, scores, weights, alpha, name)
    case = {
        "name": name,
        "alpha": float(Fraction(alpha)),
        "alpha_text": alpha,
        "weights": weights,
        "distances": distances,
        "predictions": predictions,
        "outcomes": outcomes,
        "test_predictions": tests,
        "scores": scores,
        "effective_rows": sum(1 for w in weights if w > 0),
        "total_weight": float(sum(Fraction(w) for w in weights)),
        "whole_line": math.isinf(exact),
        "width": None if math.isinf(exact) else exact,
        "puncc_widths": [None if math.isinf(w) else w for w in widths],
        "puncc_at_exact_tie": puncc_tie,
        "intervals": [interval(t, exact) for t in tests],
    }
    if distances is not None:
        total = sum(Fraction(w) for w in weights) + 1
        gap = sum(Fraction(w) * Fraction(d) for w, d in zip(weights, distances, strict=True)) / total
        case["coverage_gap"] = float(gap)
        case["coverage_lower_bound"] = float(1 - Fraction(alpha) - gap)
    return case


def equal_weights_case():
    """Weights all one: the weighted rule equals split conformal (the MAPIE split interval)."""
    base = SPLIT[1]
    n = len(base[3])
    weights = [1.0] * n
    scores = [abs(y - p) for p, y in zip(base[2], base[3], strict=True)]
    puncc = puncc_width(base[2], base[3], weights, base[1], base[4][0])
    mapie = mapie_width(base[2], base[3], base[1], base[4][0])
    assert mapie is not None
    assert reaches_target_exactly(scores, weights, base[1])  # puncc may land on the next score
    assert puncc in (mapie, sorted(scores)[sorted(scores).index(mapie) + 1])
    same(weighted_exact(scores, weights, base[1]), mapie, "equal weights: exact vs mapie")
    return {
        "name": "equal_unit_weights_equal_split_conformal",
        "alpha": float(Fraction(base[1])),
        "alpha_text": base[1],
        "weights": weights,
        "predictions": base[2],
        "outcomes": base[3],
        "test_predictions": base[4],
        "width": mapie,
        "intervals": [interval(t, mapie) for t in base[4]],
    }


# ----------------------------------------------------------------------------------------------
# Conformalized quantile regression
# ----------------------------------------------------------------------------------------------
CQR = [
    # name, alpha, lower level, upper level, n, test (mean, sd) pairs, outcome scale
    ("eighteen_rows_alpha_one_fifth", "0.2", 0.1, 0.9, 18, [(0.0, 1.0), (2.0, 0.5)], 1.0),
    ("nineteen_rows_alpha_one_tenth", "0.1", 0.05, 0.95, 19, [(1.0, 0.75)], 1.0),
    ("negative_correction_can_cross_the_bounds", "0.2", 0.1, 0.9, 14, [(0.0, 0.0625)], 0.05),
    ("six_rows_alpha_one_tenth_is_the_whole_line", "0.1", 0.05, 0.95, 6, [(0.0, 1.0)], 1.0),
]


def cqr_case(index, name, alpha, p_lo, p_hi, n, tests, scale):
    means = [0.25 * ((i * 5 + index) % 9) - 1.0 for i in range(n)]
    sds = [0.5 + 0.125 * ((i * 3 + index) % 5) for i in range(n)]
    outcomes = [
        means[i] + (-1) ** i * scale * (0.125 + 0.0625 * ((i * 5 + index) % n)) * (1 + 0.5 * (sds[i] > 0.75))
        for i in range(n)
    ]
    z_lo, z_hi = float(stats.norm.ppf(p_lo)), float(stats.norm.ppf(p_hi))
    lo = [m + s * z_lo for m, s in zip(means, sds, strict=True)]
    hi = [m + s * z_hi for m, s in zip(means, sds, strict=True)]
    t_lo = [m + s * z_lo for m, s in tests]
    t_hi = [m + s * z_hi for m, s in tests]
    mid = [(a + b) / 2 for a, b in zip(lo + t_lo, hi + t_hi, strict=True)]
    scores = [max(a - y, y - b) for a, b, y in zip(lo, hi, outcomes, strict=True)]
    ordered = sorted(scores)
    assert min(b - a for a, b in zip(ordered, ordered[1:], strict=False)) > 1e-6, name  # tolerance of the quantile reads
    exact = exact_kth(scores, alpha)
    model = ConformalizedQuantileRegressor(
        estimator=[Lookup(lo + t_lo), Lookup(hi + t_hi), Lookup(mid)],
        confidence_level=float(1 - Fraction(alpha)),
        prefit=True,
    )
    assert abs(p_lo - float(Fraction(alpha) / 2)) < 1e-15 and abs(p_hi - (1 - float(Fraction(alpha) / 2))) < 1e-15
    if math.isinf(exact):
        # MAPIE refuses a calibration set smaller than 1 / alpha before it computes anything.
        try:
            model.conformalize(rows(0, n), np.asarray(outcomes, float))
        except ValueError as refusal:
            assert "too low" in str(refusal), refusal
            intervals = None
        else:
            raise AssertionError(f"{name}: MAPIE accepted a vacuous rank")
    else:
        model.conformalize(rows(0, n), np.asarray(outcomes, float))
        _, intervals = model.predict_interval(
            rows(n, len(tests)), allow_infinite_bounds=True, symmetric_correction=True
        )
    published = []
    for j in range(len(tests)):
        if math.isinf(exact):
            published.append([None, None])
        else:
            lower, upper = float(intervals[j, 0, 0]), float(intervals[j, 1, 0])
            same(lower, t_lo[j] - exact, f"{name}: lower")
            same(upper, t_hi[j] + exact, f"{name}: upper")
            published.append([lower, upper])
    crossed = [False if math.isinf(exact) else (t_lo[j] - exact) > (t_hi[j] + exact) for j in range(len(tests))]
    return {
        "name": name,
        "alpha": float(Fraction(alpha)),
        "alpha_text": alpha,
        "lower_level": p_lo,
        "upper_level": p_hi,
        "means": means,
        "sds": sds,
        "outcomes": outcomes,
        "test_means_sds": [list(t) for t in tests],
        "lower_quantiles": lo,
        "upper_quantiles": hi,
        "scores": scores,
        "rank": exact_rank(n, alpha),
        "whole_line": math.isinf(exact),
        "correction": None if math.isinf(exact) else exact,
        "mapie_intervals": published,
        "mapie_refuses_the_whole_line": math.isinf(exact),
        "crossed": crossed,
    }


# ----------------------------------------------------------------------------------------------
# Adaptive
# ----------------------------------------------------------------------------------------------
ADAPTIVE = [
    # name, alpha, gamma, window, initial alpha, steps
    ("moderate_step_sliding_window", 0.25, 0.125, 6, None, 18),
    ("large_step_reaches_both_degenerate_levels", 0.25, 0.75, 4, 0.875, 14),
]


def window_width(window, level: float):
    """The window's conformal half-width at ``level`` and where it was read from."""
    n = len(window)
    exact = exact_kth(window, level)
    if n >= 1:
        confidence = 1 - level
        if n >= max(1 / level, 1 / confidence):
            predictions = [0.0] * n
            width = mapie_width(predictions, [float(w) for w in window], repr(level), 0.0)
            if width is None:
                assert math.isinf(exact)
            else:
                same(width, exact, "adaptive window: mapie vs exact rank")
                return exact, "mapie"
    return exact, "exact_rank"


def adaptive_case(index, name, alpha, gamma, window_size, initial, steps):
    predictions = [0.25 * ((i * 3) % 7) for i in range(steps)]
    shocks = [0.25 + 0.25 * ((i * 5 + index) % 7) + (3.0 if i in (7, 8, 9) else 0.0) for i in range(steps)]
    outcomes = [predictions[i] + (-1) ** i * shocks[i] for i in range(steps)]
    residuals = [abs(y - p) for p, y in zip(predictions, outcomes, strict=True)]
    alpha_t = alpha if initial is None else initial
    window: list[float] = []
    misses = 0
    prefixes = []
    trace = []
    for t in range(steps):
        if alpha_t <= 0.0:
            kind, width, source = "whole_line", INF, "level_at_or_below_zero"
        elif alpha_t >= 1.0:
            kind, width, source = "empty", -INF, "level_at_or_above_one"
        else:
            width, source = window_width(window, alpha_t)
            kind = "whole_line" if math.isinf(width) else "finite"
        hit = {"whole_line": True, "empty": False}.get(kind, residuals[t] <= width if kind == "finite" else False)
        misses += 0 if hit else 1
        alpha_t = alpha_t + gamma * (alpha - (0.0 if hit else 1.0))
        window.append(residuals[t])
        if len(window) > window_size:
            window.pop(0)
        # The interval a test row would receive after this step: the window at the new level.
        if alpha_t <= 0.0:
            shape, rank, final = "whole_line", None, None
        elif alpha_t >= 1.0:
            shape, rank, final = "empty", None, None
        else:
            w, _ = window_width(window, alpha_t)
            rank = exact_rank(len(window), Fraction(alpha_t))
            shape, final = ("whole_line", None) if math.isinf(w) else ("finite", w)
        trace.append({"step_kind": kind, "width_source": source, "hit": hit})
        prefixes.append(
            {
                "steps": t + 1,
                "misses": misses,
                "final_alpha": alpha_t,
                "shape": shape,
                "rank": rank,
                "width": final,
            }
        )
    kinds = {r["shape"] for r in prefixes} | {x["step_kind"] for x in trace}
    return {
        "name": name,
        "alpha": alpha,
        "gamma": gamma,
        "window": window_size,
        "initial_alpha": initial,
        "predictions": predictions,
        "outcomes": outcomes,
        "residuals": residuals,
        "test_prediction": 1.0,
        "steps": trace,
        "prefixes": prefixes,
        "long_run_bound_formula": "(max(alpha_1, 1 - alpha_1) + gamma) / (gamma * T)",
        "kinds_exercised": sorted(kinds),
    }


# ----------------------------------------------------------------------------------------------
def build() -> dict:
    return {
        "evidence_roles": ["software", "verification"],
        "evidence_kind": "internal_known_truth",
        "evidence_source": "crates/antecedent/tests/conformal_interval_verification.rs",
        "evidence_proposition": (
            "The split, rolling, weighted, adaptive and conformalized-quantile intervals the conformal "
            "route publishes equal those of MAPIE (split and conformalized quantile regression on a "
            "prefit lookup predictor, and the window of the rolling rule) and of puncc (the declared-"
            "weights split rule), computed on the same predictions, outcomes and weights; the adaptive "
            "recursion is an explicit loop whose window quantiles are read from MAPIE where it accepts "
            "the window and from the exact rational rank otherwise."
        ),
        "limitations": (
            "Small hand-sized tables with dyadic values so that every score, weight and level is exact "
            "in binary arithmetic. MAPIE runs under numpy 1.26.4 because puncc requires numpy below 2. "
            "MAPIE refuses a window smaller than max(1/alpha, 1/(1 - alpha)) although a finite rank "
            "exists, and implements the adaptive recursion only over a fixed calibration set with its "
            "level clipped to [0, 1] and strict coverage; the adaptive reference is therefore a loop "
            "written here, with the per-step source recorded. No claim of coverage is checked by this "
            "fixture: it fixes the interval a given set of scores gives, not its frequency."
        ),
        "split": [split_case(*c) for c in SPLIT],
        "rolling": [rolling_case(*c) for c in ROLLING],
        "weighted": [weighted_case(i, *c) for i, c in enumerate(WEIGHTED)] + [equal_weights_case()],
        "conformalized_quantile": [cqr_case(i, *c) for i, c in enumerate(CQR)],
        "adaptive": [adaptive_case(i, *c) for i, c in enumerate(ADAPTIVE)],
        "oracle": {
            "kind": "external_package",
            "project": "MAPIE and puncc",
            "version": "mapie 1.6.0, puncc 0.9.3",
            "method": (
                "mapie.regression.SplitConformalRegressor (prefit, absolute score) and "
                "ConformalizedQuantileRegressor (prefit, symmetric correction) on fixed lookup predictors; "
                "deel.puncc.regression.SplitCP with weight_func for the declared-weights rule; an explicit "
                "adaptive loop whose window quantiles come from MAPIE or the exact rational rank"
            ),
            "generator": "assurance/verification/conformance/validate/conformal_intervals/reference.py",
            "generator_retained": True,
            "environment_lock": "assurance/verification/conformance/validate/conformal_intervals/reference.py.lock",
            "command": "uv run --frozen --script assurance/verification/conformance/validate/conformal_intervals/reference.py --check",
            "baseline_pin": [
                "assurance/verification/baselines/mapie.toml",
                "assurance/verification/baselines/puncc.toml",
            ],
            "limitations": (
                "Small tables of exact binary values. The coverage gap of declared distances, the "
                "whole-line cases (MAPIE refuses them) and the adaptive recursion (no library "
                "counterpart) are decided by the exact rational rank or a hand-written loop and the "
                "test derives them by hand where stated. No coverage frequency is checked."
            ),
            "asserted_outputs": [
                "split, rolling, weighted and conformalized-quantile half-widths or corrections, ranks and interval ends",
                "the adaptive miss count, final level, rank and interval of every prefix of two sequences",
            ],
            "context_only_outputs": [
                "the case inputs, the per-step width sources of the adaptive loop and the package versions",
            ],
            "executing_assertion": (
                "crates/antecedent/tests/conformal_interval_verification.rs::"
                "split_conformal_intervals_equal_the_mapie_split_regressor, "
                "::rolling_conformal_intervals_equal_mapie_on_the_window, "
                "::weighted_conformal_intervals_equal_the_puncc_declared_weight_rule, "
                "::adaptive_conformal_intervals_follow_the_level_recursion_over_a_sliding_window, "
                "::conformalized_quantile_intervals_equal_the_mapie_quantile_regressor"
            ),
        },
        "reference": {
            "project": "mapie",
            "available": True,
            "version": "1.6.0",
            "generator_retained": True,
            "environment_lock": "assurance/verification/conformance/validate/conformal_intervals/reference.py.lock",
            "generation_location": "retained black-box harness; isolated locked environment",
            "outputs_recorded_once": "expected.json holds the outputs of one run at authoring; earns compare against it and never run the reference",
            "versions": {
                **{p: importlib.metadata.version(p) for p in PINS},
                "python": platform.python_version(),
            },
            "command": "uv run --frozen --script assurance/verification/conformance/validate/conformal_intervals/reference.py --check",
            "note": "MAPIE and puncc on fixed lookup predictors; no Antecedent code is imported or run.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for package, version in PINS.items():
        found = importlib.metadata.version(package)
        assert found == version, f"{package} {found} is not the pinned {version}"
    document = build()
    text = json.dumps(document, indent=1, sort_keys=False, allow_nan=False) + "\n"
    if args.check:
        recorded = json.loads(OUT.read_text(encoding="utf-8"))
        assert recorded == json.loads(text), "expected.json differs from a fresh run"
        print("conformal interval reference: current")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
