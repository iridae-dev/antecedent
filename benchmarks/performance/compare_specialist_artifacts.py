"""Write public-route payloads from the installed build and compare them byte for byte."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

_T = TypeVar("_T")


def main() -> int:
    import antecedent as ant
    from antecedent import _native, validation
    from antecedent.estimators import CausalForest
    from antecedent.outcomes import require_success
    from antecedent.quasi import StaggeredRollout

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--compare", type=Path, help="payload directory from the reference build"
    )
    parser.add_argument(
        "--timing-repeats",
        type=int,
        default=0,
        help="time each original fixture after one warmup, with export outside the timer",
    )
    options = parser.parse_args()
    if options.timing_repeats < 0:
        parser.error("--timing-repeats must be nonnegative")
    options.output.mkdir(parents=True, exist_ok=True)

    # Reuse the deterministic public-route tests' data fixtures for both builds.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python" / "tests"))
    from test_compiled_twins_sensitivity_ranges import _confounded, _effect_study
    from test_quasi_rollout import _staggered_panel, _unbalanced

    flavor = _native.build_flavor()
    if options.compare is not None:
        reference_flavor = (options.compare / "build-flavor.txt").read_text().strip()
        if flavor != reference_flavor:
            parser.error(
                f"reference uses {reference_flavor}, current build uses {flavor}"
            )
    (options.output / "build-flavor.txt").write_text(flavor + "\n")
    print(f"Antecedent {flavor} build: {ant.__file__}")
    mismatches = []

    def write(name: str, payload: bytes) -> None:
        if name == "imputation.artifact":
            contract = _native.decode_causal_artifact(payload).contract_json
            assert contract is not None
            version = json.loads(contract)["execution"]["library_version"]
            if options.compare is not None:
                reference_version = (
                    (options.compare / "engine-version.txt").read_text().strip()
                )
                if version != reference_version:
                    parser.error(
                        f"reference uses engine {reference_version}, current engine is {version}"
                    )
            (options.output / "engine-version.txt").write_text(version + "\n")
        (options.output / name).write_bytes(payload)
        print(f"{name} {len(payload)} bytes {hashlib.sha256(payload).hexdigest()}")
        if (
            options.compare is not None
            and payload != (options.compare / name).read_bytes()
        ):
            mismatches.append(name)

    timings: dict[str, list[int]] = {}

    def run(name: str, fit: Callable[[], _T], encode: Callable[[_T], bytes]) -> None:
        payload = encode(fit())
        if options.timing_repeats:
            samples = []
            for _ in range(options.timing_repeats):
                start = time.perf_counter_ns()
                result = fit()
                samples.append(time.perf_counter_ns() - start)
                if encode(result) != payload:
                    raise RuntimeError(
                        f"{name} produced different bytes on a repeated call"
                    )
            timings[name] = samples
        write(name, payload)

    execution = ant.Execution(seed=19, threads=1)

    panel = _unbalanced(_staggered_panel(seed=5, per_cohort=100))
    for estimator, filename in (
        ("imputation", "imputation.artifact"),
        ("sun_abraham", "sun_abraham.artifact"),
    ):
        query = StaggeredRollout("y", "unit", "period", "cohort", estimator=estimator)
        run(
            filename,
            lambda query=query: require_success(
                ant.analyze(panel, query=query, execution=execution)
            ),
            lambda result: bytes(result.export()),
        )

    data = _confounded()
    graph = [("z", "t"), ("z", "y"), ("t", "y")]
    query = ant.AverageEffect("t", "y")
    forest = CausalForest(n_trees=80, min_leaf=8, max_depth=4)
    frequentist = ant.Frequentist(bootstrap=0)
    bayesian = ant.Bayesian(n_draws=48, backend="conjugate")
    run(
        "causal-forest.artifact",
        lambda: require_success(
            ant.analyze(
                data,
                graph=graph,
                query=query,
                estimator=forest,
                inference=frequentist,
                refute=False,
                execution=execution,
            )
        ),
        lambda result: bytes(result.export()),
    )
    run(
        "bayesian-full-refute.artifact",
        lambda: require_success(
            ant.analyze(
                data,
                graph=graph,
                query=query,
                inference=bayesian,
                refute="full",
                execution=execution,
            )
        ),
        lambda result: bytes(result.export()),
    )

    study = _effect_study(data)

    def encode_sensitivity(sensitivity) -> bytes:
        assert sensitivity.range is not None
        record = {
            "method": sensitivity.method,
            "summary": sensitivity.summary,
            "range": {
                item.name: getattr(sensitivity.range, item.name)
                for item in dataclasses.fields(sensitivity.range)
                if not item.name.startswith("_")
            },
        }
        return json.dumps(record, sort_keys=True, default=dataclasses.asdict).encode()

    run(
        "omitted-variable-bias.json",
        lambda: validation.sensitivity_range(study, "omitted_variable_bias"),
        encode_sensitivity,
    )
    if timings:
        (options.output / "timings.json").write_text(
            json.dumps(timings, indent=2) + "\n"
        )
    if mismatches:
        print("Differing payloads: " + ", ".join(mismatches), file=sys.stderr)
        return 1
    if options.compare is not None:
        print("All five payloads match byte for byte.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
