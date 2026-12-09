# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["econml==0.17.1", "scikit-learn==1.9.1"]
# ///
"""Retained black-box run of EconML's LinearDRLearner pointwise inference.

Each case fixes the data, the assignment of every row to a cross-fitting fold (the product's
documented seeded fold rule, `fold_plan`, at the recorded seed), the propensity clip and the
overlap trim.  The folds are handed to EconML as the `cv` splits, so the library
cross-fits on exactly the folds the product is given.  The nuisances are the ones the product's
route uses: an unpenalised logistic propensity on the covariates and, for the regression, a
separate ordinary-least-squares fit with an intercept in each treatment arm (`ArmOLS` below is the
only code written here; EconML hands it the covariates and the arm indicator).  The final stage is
LinearDRLearner's own: the cross-fitted doubly robust pseudo-outcome regressed on [1, x] by
ordinary least squares with the HC0 sandwich covariance (`StatsModelsInferenceDiscrete(cov_type="HC0")`).

  est.const_marginal_effect(X)                       -> the fitted CATE at every row
  est.const_marginal_effect_inference(X).stderr      -> its HC0 standard error
  est.const_marginal_effect_interval(X, alpha=...)   -> the pointwise interval, levels 0.9 0.95 0.99
  est.effect_interval(X, T0=0, T1=1, alpha=...)      -> the same interval through effect()

  uv run --frozen --script reference.py --check [--self-test]
  uv run --frozen --script reference.py --write --inputs TABLE.json [--seed 11]   # authoring only

`--write` takes the case inputs (data, clip, trim) from the repository's frozen
hand-reference table named by --inputs and records every EconML output once; `--check` reads
the inputs back from expected.json and compares a fresh run with the recorded outputs.  No product code is imported
or run.
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from econml.dr import LinearDRLearner
from econml.inference import StatsModelsInferenceDiscrete
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
CASES = (
    "five_folds_two_covariates",
    "clip_binds",
    "clip_and_trim",
    "discrete_covariate_profiles",
)
ALPHAS = {"0.9": 0.1, "0.95": 0.05, "0.99": 0.01}
RTOL = 1e-8
PINS = {"econml": "0.17.1", "scikit-learn": "1.9.1"}
ORACLE_SCRIPT = (
    "assurance/verification/conformance/estimate/econml_dr_pointwise/reference.py"
)


class ArmOLS(BaseEstimator, RegressorMixin):
    """Separate ordinary least squares with an intercept in each arm of the last column."""

    def fit(self, features, y):
        arm = features[:, -1] > 0.5
        self.control_ = LinearRegression().fit(features[~arm, :-1], y[~arm])
        self.treated_ = LinearRegression().fit(features[arm, :-1], y[arm])
        return self

    def predict(self, features):
        arm = features[:, -1] > 0.5
        out = self.control_.predict(features[:, :-1])
        if arm.any():
            out[arm] = self.treated_.predict(features[arm, :-1])
        return out


MASK = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
GAMMA = 0xD1B54A32D192ED03


def _splitmix(state: list[int]) -> int:
    state[0] = (state[0] + GOLDEN) & MASK
    z = state[0]
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def fold_plan(treatment: list[float], folds: int, seed: int) -> list[int]:
    """The cross-fitting fold of every row under the product's documented fold rule.

    Each row is its own unit, in row order.  Units are grouped by arm (stratum 0 control,
    1 treated), each group in ascending unit order is shuffled by a Fisher-Yates pass drawn
    from a SplitMix64 stream seeded `seed ^ ((stratum + 1) * GAMMA)` (state `seed' ^ GOLDEN`,
    draw = top 53 bits of an output scaled by 2^-53, swap target
    floor(draw * (i + 1)) for i from the last index down to 1), and the shuffled units are dealt
    to folds by one round-robin counter running across the strata in ascending order.
    """
    fold_of = {}
    counter = 0
    for stratum in (0, 1):
        members = [i for i, t in enumerate(treatment) if (t > 0.5) == bool(stratum)]
        state = [(seed ^ (((stratum + 1) * GAMMA) & MASK)) ^ GOLDEN]
        for i in range(len(members) - 1, 0, -1):
            draw = (_splitmix(state) >> 11) * 2.0**-53
            j = min(int(draw * (i + 1)), i)
            members[i], members[j] = members[j], members[i]
        for unit in members:
            fold_of[unit] = counter % folds
            counter += 1
    return [fold_of[i] for i in range(len(treatment))]


def logistic() -> LogisticRegression:
    return LogisticRegression(C=np.inf, solver="newton-cg", tol=1e-14, max_iter=10_000)


def splits(folds: list[int], k: int) -> list[tuple[np.ndarray, np.ndarray]]:
    f = np.asarray(folds)
    return [(np.flatnonzero(f != j), np.flatnonzero(f == j)) for j in range(k)]


def run(case: dict) -> dict:
    x = np.asarray(case["x"], dtype=float)
    est = LinearDRLearner(
        model_propensity=logistic(),
        model_regression=ArmOLS(),
        cv=splits(case["folds"], int(case["k"])),
        min_propensity=case["clip"] if case["clip"] is not None else 1e-12,
        trimming_threshold=case["trim"],
        random_state=0,
    )
    est.fit(
        np.asarray(case["y"], dtype=float),
        np.asarray(case["t"], dtype=float),
        X=x,
        inference=StatsModelsInferenceDiscrete(cov_type="HC0"),
    )
    inference = est.const_marginal_effect_inference(x)
    out = {
        "cate": [float(v) for v in np.ravel(est.const_marginal_effect(x))],
        "stderr": [float(v) for v in np.ravel(inference.stderr)],
        "ate": float(np.ravel(est.ate(x))[0]),
        "intervals": {},
        "effect_intervals": {},
    }
    for level, alpha in ALPHAS.items():
        lower, upper = est.const_marginal_effect_interval(x, alpha=alpha)
        out["intervals"][level] = {
            "lower": [float(v) for v in np.ravel(lower)],
            "upper": [float(v) for v in np.ravel(upper)],
        }
        lower, upper = est.effect_interval(x, T0=0, T1=1, alpha=alpha)
        out["effect_intervals"][level] = {
            "lower": [float(v) for v in np.ravel(lower)],
            "upper": [float(v) for v in np.ravel(upper)],
        }
    return out


def write(inputs: Path, seed: int) -> int:
    if (HERE / "expected.json").exists():
        raise SystemExit(
            "expected.json is recorded once; remove it to author a new recording"
        )
    source = json.loads(inputs.read_text(encoding="utf-8"))
    cases = []
    for name in CASES:
        case = next(c for c in source["cases"] if c["name"] == name)
        record = {
            key: case[key] for key in ("name", "t", "y", "x", "k", "clip", "trim")
        }
        record["fold_seed"] = seed
        record["folds"] = fold_plan(case["t"], int(case["k"]), seed)
        record["n"] = len(case["t"])
        record.update(run(record))
        cases.append(record)
    document = {
        "tolerance_class": "StableFloat",
        "rtol": RTOL,
        "levels": list(ALPHAS),
        "cases": cases,
        "reference": {
            "project": "econml",
            "available": True,
            "version": PINS["econml"],
            "command": f"uv run --frozen --script {ORACLE_SCRIPT} --check --self-test",
            "generator_retained": True,
            "environment_lock": ORACLE_SCRIPT + ".lock",
            "versions": {
                name: importlib.metadata.version(name)
                for name in (
                    "econml",
                    "scikit-learn",
                    "numpy",
                    "scipy",
                    "pandas",
                    "statsmodels",
                )
            }
            | {"python": sys.version.split()[0]},
            "generation_location": "retained independent black-box harness; isolated locked environment",
            "outputs_recorded_once": "expected.json holds the outputs of one run at authoring; earns compare against it and never run the reference",
        },
    }
    (HERE / "expected.json").write_text(
        json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


def close(a: float, b: float, scale: float) -> bool:
    return abs(a - b) <= RTOL * max(scale, 1e-300) + 1e-12


def close_all(a: list[float], b: list[float]) -> bool:
    scale = max(abs(v) for v in b)
    return len(a) == len(b) and all(close(x, y, scale) for x, y in zip(a, b, strict=True))


def compare(document: dict, name: str, actual: dict) -> list[str]:
    case = next(c for c in document["cases"] if c["name"] == name)
    problems = []
    for field in ("cate", "stderr"):
        if not close_all(case[field], actual[field]):
            problems.append(f"{name}.{field} differs from the regenerated EconML value")
    if not close(case["ate"], actual["ate"], abs(actual["ate"])):
        problems.append(f"{name}.ate differs from the regenerated EconML value")
    for group in ("intervals", "effect_intervals"):
        for level in ALPHAS:
            for end in ("lower", "upper"):
                if not close_all(case[group][level][end], actual[group][level][end]):
                    problems.append(
                        f"{name}.{group}[{level}].{end} differs from the regenerated value"
                    )
    return problems


def check(self_test: bool) -> int:
    document = json.loads((HERE / "expected.json").read_text(encoding="utf-8"))
    problems = []
    if document.get("rtol") != RTOL or document.get("tolerance_class") != "StableFloat":
        problems.append("fixture tolerance changed from the reviewed bound")
    for name in CASES:
        case = next(c for c in document["cases"] if c["name"] == name)
        actual = run(case)
        problems.extend(compare(document, name, actual))
        if self_test:
            changed = copy.deepcopy(document)
            next(c for c in changed["cases"] if c["name"] == name)["stderr"][0] *= (
                1.0001
            )
            if not compare(changed, name, actual):
                problems.append(f"fault escaped: {name} stderr")
            changed = copy.deepcopy(document)
            next(c for c in changed["cases"] if c["name"] == name)["intervals"]["0.99"][
                "upper"
            ][0] += 1e-5
            if not compare(changed, name, actual):
                problems.append(f"fault escaped: {name} interval")
    for package, version in PINS.items():
        if importlib.metadata.version(package) != version:
            problems.append(f"{package} is not the pinned version {version}")
    print(
        "\n".join(problems)
        if problems
        else "EconML references and fault controls passed"
    )
    return int(bool(problems))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--seed",
        type=int,
        default=11,
        help="execution seed of the product run whose folds are used",
    )
    parser.add_argument(
        "--inputs", type=Path, help="frozen hand-reference table read by --write"
    )
    args = parser.parse_args()
    if args.write:
        if args.inputs is None:
            parser.error("--write needs --inputs")
        return write(args.inputs, args.seed)
    return check(args.self_test)


if __name__ == "__main__":
    raise SystemExit(main())
