"""Write public-route payloads from the installed build and compare them byte for byte."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path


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
    options = parser.parse_args()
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

    execution = ant.Execution(seed=19, threads=1)

    panel = _unbalanced(_staggered_panel(seed=5, per_cohort=100))
    for estimator, filename in (
        ("imputation", "imputation.artifact"),
        ("sun_abraham", "sun_abraham.artifact"),
    ):
        query = StaggeredRollout("y", "unit", "period", "cohort", estimator=estimator)
        result = require_success(ant.analyze(panel, query=query, execution=execution))
        write(filename, bytes(result.export()))

    data = _confounded()
    graph = [("z", "t"), ("z", "y"), ("t", "y")]
    query = ant.AverageEffect("t", "y")
    forest = require_success(
        ant.analyze(
            data,
            graph=graph,
            query=query,
            estimator=CausalForest(n_trees=80, min_leaf=8, max_depth=4),
            inference=ant.Frequentist(bootstrap=0),
            refute=False,
            execution=execution,
        )
    )
    write("causal-forest.artifact", bytes(forest.export()))
    bayesian = require_success(
        ant.analyze(
            data,
            graph=graph,
            query=query,
            inference=ant.Bayesian(n_draws=48, backend="conjugate"),
            refute="full",
            execution=execution,
        )
    )
    write("bayesian-full-refute.artifact", bytes(bayesian.export()))

    sensitivity = validation.sensitivity_range(
        _effect_study(data), "omitted_variable_bias"
    )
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
    write(
        "omitted-variable-bias.json",
        json.dumps(record, sort_keys=True, default=dataclasses.asdict).encode(),
    )
    if mismatches:
        print("Differing payloads: " + ", ".join(mismatches), file=sys.stderr)
        return 1
    if options.compare is not None:
        print("All five payloads match byte for byte.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
