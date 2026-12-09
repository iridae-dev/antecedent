# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["doubleml==0.11.5", "scikit-learn==1.9.1"]
# ///
"""Retained black-box run of DoubleML's interactive regression model and partially linear model.

Each case fixes the data, the number of folds, the assignment of every row to a fold (the
product's documented seeded fold rule, `fold_plan`, at the recorded seed) and the propensity clip.  The fold assignment is passed to DoubleML through its external sample
splitting, so the library cross-fits on exactly the folds the product is given.  The learners are
the ones the product's route uses: ordinary least squares with an intercept for the outcome
regressions (one per treatment arm for the interactive model, all rows for the partially linear
model) and an unpenalised logistic regression for the propensity, converged tightly.

  DoubleMLIRM(score="ATE").fit()        -> coef, se, confint(level)   (AIPW / doubly robust ATE)
  DoubleMLPLR(score="partialling out")  -> coef, se, confint(level)   (Robinson score)

DoubleML reports the variance of the estimator as mean(psi^2) / J^2 divided by n.  The product
divides the same sum by n - 1 (its standard errors are therefore larger by sqrt(n / (n - 1)));
the fixture records n so that the comparison applies that factor explicitly.

  uv run --frozen --script reference.py --check [--self-test]
  uv run --frozen --script reference.py --write --inputs TABLE.json [--seed 11]   # authoring only

`--write` takes the case inputs (data, clip) from the repository's frozen hand-reference
table named by --inputs and records every DoubleML output once; `--check` reads the inputs back from expected.json
and compares a fresh run with the recorded outputs.  No product code is imported or run.
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import sys
from pathlib import Path

import doubleml as dml
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

HERE = Path(__file__).resolve().parent
CASES = (
    "five_folds_two_covariates",
    "two_folds",
    "clip_binds",
    "small_sample_three_folds",
)
LEVELS = (0.95, 0.9)
RTOL = 1e-9
PINS = {"doubleml": "0.11.5", "scikit-learn": "1.9.1"}
ORACLE_SCRIPT = (
    "assurance/verification/conformance/estimate/doubleml_cross_fit_ate/reference.py"
)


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
    data = dml.DoubleMLData.from_arrays(
        x, np.asarray(case["y"], float), np.asarray(case["t"], float)
    )
    k = int(case["k"])
    clip = case["clip"] if case["clip"] is not None else 1e-12
    out = {}
    for key, model in (
        (
            "irm",
            dml.DoubleMLIRM(
                data,
                ml_g=LinearRegression(),
                ml_m=logistic(),
                n_folds=k,
                score="ATE",
                ps_processor_config=dml.utils.PSProcessorConfig(
                    clipping_threshold=clip, extreme_threshold=1e-12
                ),
                draw_sample_splitting=False,
            ),
        ),
        (
            "plr",
            dml.DoubleMLPLR(
                data,
                ml_l=LinearRegression(),
                ml_m=logistic(),
                n_folds=k,
                score="partialling out",
                draw_sample_splitting=False,
            ),
        ),
    ):
        model.set_sample_splitting(splits(case["folds"], k))
        model.fit()
        out[key] = {
            "coef": float(model.coef[0]),
            "se": float(model.se[0]),
            "confint": {
                str(level): [float(v) for v in model.confint(level=level).to_numpy()[0]]
                for level in LEVELS
            },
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
        record = {key: case[key] for key in ("name", "t", "y", "x", "k", "clip")}
        record["fold_seed"] = seed
        record["folds"] = fold_plan(case["t"], int(case["k"]), seed)
        record["n"] = len(case["t"])
        record.update(run(record))
        cases.append(record)
    document = {
        "tolerance_class": "StableFloat",
        "rtol": RTOL,
        "levels": list(LEVELS),
        "cases": cases,
        "reference": {
            "project": "doubleml",
            "available": True,
            "version": PINS["doubleml"],
            "command": f"uv run --frozen --script {ORACLE_SCRIPT} --check --self-test",
            "generator_retained": True,
            "environment_lock": ORACLE_SCRIPT + ".lock",
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("doubleml", "scikit-learn", "numpy", "scipy", "pandas")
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


def close(a: float, b: float) -> bool:
    return abs(a - b) <= RTOL * max(abs(b), 1e-300) + 1e-12


def compare(document: dict, name: str, actual: dict) -> list[str]:
    case = next(c for c in document["cases"] if c["name"] == name)
    problems = []
    for key in ("irm", "plr"):
        for field in ("coef", "se"):
            if not close(case[key][field], actual[key][field]):
                problems.append(
                    f"{name}.{key}.{field} differs from the regenerated DoubleML value"
                )
        for level in map(str, LEVELS):
            if not all(
                close(a, b)
                for a, b in zip(
                    case[key]["confint"][level], actual[key]["confint"][level], strict=True
                )
            ):
                problems.append(
                    f"{name}.{key}.confint[{level}] differs from the regenerated value"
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
            next(c for c in changed["cases"] if c["name"] == name)["irm"]["se"] *= (
                1.0001
            )
            if not compare(changed, name, actual):
                problems.append(f"fault escaped: {name} irm.se")
            changed = copy.deepcopy(document)
            next(c for c in changed["cases"] if c["name"] == name)["plr"]["confint"][
                "0.9"
            ][0] += 1e-6
            if not compare(changed, name, actual):
                problems.append(f"fault escaped: {name} plr.confint")
    for package, version in PINS.items():
        if importlib.metadata.version(package) != version:
            problems.append(f"{package} is not the pinned version {version}")
    print(
        "\n".join(problems)
        if problems
        else "DoubleML references and fault controls passed"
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
