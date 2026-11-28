"""Measure synthetic point and decision performance for exact Python direct producers."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

from _repo import REPO_ROOT
from evidence_manifests import (
    ANALYZER,
    NORMALIZATION,
    SCHEMA,
    Checker,
    canonical,
    digest,
)
from nix_python_scientific import (
    LOAD_EXACT_TARGET,
    exact_command,
    manifest_inputs,
    prepare_runtime,
    runtime_receipt,
    verify_runtime,
)

RUNNER = (
    LOAD_EXACT_TARGET
    + """
import json
from antecedent._direct_evidence import _observed

unit, native, smoke = sys.argv[5:]
native, smoke = json.loads(native), int(smoke)
plan = target()
assert set(plan) == {'field', 'criterion', 'tolerance', 'minimum_success', 'sizes', 'replicates', 'seed', 'trial'}
trial = plan.pop('trial')
assert inspect.isfunction(trial) and Path(trial.__code__.co_filename).resolve() == path
plan['dgp'] = trial.__name__
if smoke:
    plan['replicates'] = smoke
grid = []
for point, size in enumerate(plan['sizes']):
    pairs = []
    for index in range(plan['replicates']):
        observed = []
        token = _observed.set(observed)
        try:
            result, truth = trial(size, plan['seed'] + point * plan['replicates'] + index)
        finally:
            _observed.reset(token)
        assert any(result is item for item in observed), 'trial did not return a published result'
        assert result.direct_evidence.unit_id == unit and list(result.direct_evidence.native) == native
        value = result
        for step in plan['field']:
            value = value[step] if isinstance(step, int) else getattr(value, step)
        pairs.append([value, truth])
    grid.append(pairs)
print(json.dumps({'plan': plan, 'observations': grid}, allow_nan=False))
"""
)


def capture(
    build: dict, row: dict, unit: str, native: list[str], *, smoke: int = 0
) -> dict:
    """Execute a frozen assay, scoring only successes returned by the exact producer."""
    args = [*exact_command(build, row, RUNNER), unit, json.dumps(native), str(smoke)]
    with tempfile.TemporaryDirectory(prefix="antecedent-direct-performance-") as tmp:
        done = subprocess.run(
            args,
            cwd=tmp,
            env={},
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
    if done.returncode:
        raise RuntimeError(
            f"exact Python performance assay failed\n{done.stderr[-2000:]}"
        )
    return json.loads(done.stdout)


def hits(observations: list, criterion: str, tolerance: float) -> int:
    if not all(isinstance(pair, list) and len(pair) == 2 for pair in observations):
        raise ValueError("every trial needs its observed and known value")
    if criterion == "absolute_error":
        if not all(
            type(value) in (float, int) and math.isfinite(value)
            for pair in observations
            for value in pair
        ):
            raise ValueError("nonfinite or nonnumeric point performance")
        return sum(
            abs(observed - truth) <= tolerance for observed, truth in observations
        )
    if not all(type(value) is bool for pair in observations for value in pair):
        raise ValueError("decision agreement requires Boolean observations and truth")
    return sum(observed is truth for observed, truth in observations)


def score(
    selector: str, unit: str, commit: str, payload: dict, *, engineering: bool = False
) -> dict:
    """Recompute the governing summary, retaining an accurate empirical success rate."""
    test_path, name = selector.split("::", 1)
    plan, observations = payload["plan"], payload["observations"]
    sizes, replicates, seed = (plan[key] for key in ("sizes", "replicates", "seed"))
    criterion, tolerance, nominal = (
        plan[key] for key in ("criterion", "tolerance", "minimum_success")
    )
    field, dgp = plan["field"], plan["dgp"]
    if (
        type(replicates) is not int
        or replicates < (1 if engineering else 400)
        or type(seed) is not int
        or seed < 0
        or not isinstance(sizes, list)
        or len(sizes) != 3
        or sizes != sorted(set(sizes))
        or any(type(size) is not int or size <= 0 for size in sizes)
        or len(observations) != len(sizes)
        or any(len(point) != replicates for point in observations)
        or criterion not in ("absolute_error", "decision_agreement")
        or type(tolerance) not in (float, int)
        or not math.isfinite(tolerance)
        or tolerance < 0
        or (criterion == "decision_agreement" and tolerance != 0)
        or type(nominal) not in (float, int)
        or not 0 < nominal < 1
        or not isinstance(field, list)
        or not field
        or any(
            not (
                (type(step) is int and step >= 0)
                or (
                    isinstance(step, str)
                    and step.isidentifier()
                    and not step.startswith("_")
                )
            )
            for step in field
        )
        or not isinstance(dgp, str)
        or not dgp.isidentifier()
    ):
        raise ValueError(
            "invalid frozen Python performance grid or measurement criterion"
        )
    rounded = round(nominal * 100)
    assay = digest(canonical([unit, selector]))
    rid = f"cov.direct_python.no_graph.frequentist.none.l{rounded}.{name}.v2_validation_not_applicable.{assay}"
    grid = []
    hit_counts = []
    for index, (point, n) in enumerate(zip(observations, sizes, strict=True)):
        covered = hits(point, criterion, tolerance)
        hit_counts.append(covered)
        rate = covered / replicates
        grid.append(
            {
                "point": index,
                "n_min": n,
                "n_max": n,
                "observed": rate,
                "mcse": math.sqrt(rate * (1 - rate) / replicates),
                "replicates": replicates,
                "boundary": rate < nominal,
                "role": "one_sided",
            }
        )
    governing = min(grid, key=lambda point: point["observed"])
    target = (
        "decision agrees with known action"
        if criterion == "decision_agreement"
        else (f"absolute error in {'.'.join(map(str, field))} at most {tolerance}")
    )
    return {
        "id": rid,
        "query": "DirectPython",
        "graph_class": "NoGraph",
        "structure": "fixed",
        "modality": "synthetic",
        "inference": "Frequentist",
        "estimator": unit,
        "interval_method": "none",
        "se_kind": "none",
        "dependence": "independent_replicates",
        "posterior": "",
        "functional": target,
        "identification": "known_synthetic_truth",
        "nominal": nominal,
        "n_min": sizes[0],
        "n_max": sizes[-1],
        "replicates_min": replicates,
        "posterior_draws_min": 0,
        "unidentified_mass_max": 0.0,
        "observed": governing["observed"],
        "mcse": governing["mcse"],
        "replicates": replicates,
        "boundary": governing["boundary"],
        "role": "one_sided",
        "grid": grid,
        "one_sided": {"side": "lower", "target": target},
        "validation_schema": 2,
        "validation": "not_applicable",
        "dgp": f"python/{test_path}::{dgp}",
        "test": f"python/{selector}",
        "calibration_sha": commit,
        "direct_performance": {
            "unit": unit,
            "criterion": criterion,
            "field": ".".join(map(str, field)),
            "tolerance": tolerance,
            "hits": hit_counts,
        },
    }


def verify_performance(receipt: dict, binding: dict) -> None:
    """Independently reconstruct the stored record from its exact publication samples."""
    from evidence_earning import measurement_binding

    (unit,) = receipt["units"]
    record = score(
        receipt["selector"], unit, receipt["source"]["commit"], receipt["performance"]
    )
    record["fingerprint"] = binding["fingerprint"]
    if receipt["record_id"] != record["id"] or measurement_binding(record) != binding:
        raise ValueError(
            "direct Python performance samples do not match the bound measurement"
        )


def performance_fingerprint(inputs: list[dict], receipt: dict) -> str:
    ordered = sorted(inputs, key=lambda entry: (entry["kind"], entry["path"]))
    return digest(canonical([ordered, receipt]))


def assay_test(unit: str, row: dict) -> dict:
    path, assertion = row["performance"]
    return {
        "evidence_test": path,
        "evidence_assertion": assertion,
        "direct_units": [unit],
        "selector": f"{path.removeprefix('python/')}::{assertion}",
        "fixtures": ["scripts/nix_python_calibration.py", *row.get("fixtures", [])],
    }


def assay_manifest(
    root: Path, unit: str, test: dict, inputs: list[dict], build: dict,
    policy: dict, payload: dict,
) -> tuple[dict, dict]:
    import collect_coverage_records as collector
    from calibration_status import record_shape_problems
    from evidence_earning import measurement_binding
    from evidence_manifests import validate

    receipt = runtime_receipt(test, build, policy, "exact-performance")
    record = score(test["selector"], unit, build["source"]["commit"], payload)
    receipt.update(record_id=record["id"], performance=payload)
    record["fingerprint"] = performance_fingerprint(inputs, receipt)
    binding = measurement_binding(record)
    wheel = build["wheel"]
    manifest = {
        "schema": SCHEMA,
        "normalization": NORMALIZATION,
        "analyzer": ANALYZER,
        "compiler": {"release": wheel["rustc"], "commit": wheel["rustc_commit"]},
        "record": binding,
        "inputs": inputs,
        "fallbacks": [],
        "direct_python": receipt,
    }
    validate(manifest, binding)
    if issues := record_shape_problems(record, collector, root):
        raise ValueError("\n".join(issues))
    return record, manifest


def publish_batch(root: Path, batch: list[tuple[dict, dict]], replaced: dict[str, dict]) -> list[str]:
    """Publish all verified assays by one registry replacement of immutable references."""
    from calibration_status import load_records
    from collect_coverage_records import append_attested_records, registry_lock, write_registry
    from evidence_manifests import stored_form
    import evidence_objects

    path = root / "parity/coverage_records.toml"
    measured = {}
    objects = {}
    for record, manifest in batch:
        rid = record["id"]
        if rid in measured:
            raise ValueError(f"duplicate measurement in the direct Python batch: {rid}")
        stored, dependencies = stored_form(manifest)
        data = canonical(stored)
        address = digest(data)
        objects.update(dependencies)
        objects[address] = data
        measured[rid] = {**record, "dependency_manifest": address}
    with registry_lock(path), evidence_objects.locked(root):
        previous = {row["id"]: row for row in load_records(path)}
        if any(previous.get(rid) != row for rid, row in replaced.items()):
            raise ValueError("a direct Python measurement changed while its replacement was running")
        merged = append_attested_records(
            previous, measured, mode="measure-direct", replace_ids=list(replaced),
        )
        evidence_objects.write(root, objects)
        write_registry(merged, path, prune_probes=False)
    return list(measured)


def measure_many(
    root: Path, rows: dict[str, dict], *, replace_ids: set[str] | None = None,
    replace: bool = False,
) -> list[str]:
    """Execute one source-bound runtime and verify the entire batch before publishing."""
    from calibration_status import load_records

    if not rows:
        return []
    root = root.resolve()
    initial = {row["id"]: row for row in load_records(root / "parity/coverage_records.toml")}
    build, policy = prepare_runtime(root)
    checker = Checker(root)
    prepared = []
    for unit, row in rows.items():
        test = assay_test(unit, row)
        native = [path.rsplit("::", 1)[1] for path in row["native"]]
        prepared.append((unit, test, native, manifest_inputs(checker, test, build)))
    performed = [
        (unit, test, inputs, capture(build, test, unit, native))
        for unit, test, native, inputs in prepared
    ]
    if verify_runtime(root, build, {}) != policy:
        raise ValueError("direct Python runtime policy changed during measurement")
    checker = Checker(root)
    batch = []
    for unit, test, inputs, payload in performed:
        if manifest_inputs(checker, test, build) != inputs:
            raise ValueError(f"direct Python evidence inputs changed during measurement: {unit}")
        batch.append(assay_manifest(root, unit, test, inputs, build, policy, payload))
    replaced = {
        row["id"]: initial[row["id"]]
        for row, _ in batch
        if row["id"] in initial and (replace or row["id"] in (replace_ids or ()))
    }
    return publish_batch(root, batch, replaced)


def measure(root: Path, unit: str, row: dict, *, replace: bool = False) -> str:
    (rid,) = measure_many(root, {unit: row}, replace=replace)
    return rid


def select_assays(root: Path, patterns: list[str], *, owed: bool = False) -> tuple[dict[str, dict], set[str]]:
    from calibration_groups import only_matches
    from calibration_status import current_ids, load_records
    from direct_producers import claims

    assays = {unit: row for (_, unit), row in claims(root).items() if row.get("performance")}
    existing = load_records(root / "parity/coverage_records.toml")
    by_unit = {unit: [] for unit in assays}
    for row in existing:
        unit = (row.get("direct_performance") or {}).get("unit")
        if unit in assays and row["test"] == "::".join(assays[unit]["performance"]):
            by_unit[unit].append(row)
    selected = {}
    for pattern in patterns:
        matches = [unit for unit, row in assays.items() if only_matches(
            pattern, unit, "::".join(row["performance"]), *(record["id"] for record in by_unit[unit]),
        )]
        if not matches:
            raise ValueError(f"{pattern!r} matches no source-bound synthetic performance assay")
        selected.update((unit, assays[unit]) for unit in matches)
    if not patterns:
        selected = assays
    recorded = [row for unit in selected for row in by_unit[unit]]
    if not owed or not recorded:
        return dict(sorted(selected.items())), set()
    current = set(current_ids(root, records=recorded))
    return {
        unit: row for unit, row in sorted(selected.items())
        if not any(record["id"] in current for record in by_unit[unit])
    }, {record["id"] for record in recorded} - current


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", default=[], help="direct unit, assay or record pattern")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="select every source-bound direct assay")
    mode.add_argument("--owed", action="store_true", help="skip assays with current measurements")
    parser.add_argument("--dry-run", action="store_true", help="list assays without executing them")
    parser.add_argument("--replace", action="store_true", help="replace existing measurements of selected assays")
    args = parser.parse_args()
    if (args.all and args.only) or not (args.all or args.owed or args.only):
        parser.error("select with --all, --owed, or one or more --only patterns")
    try:
        selected, replace_ids = select_assays(REPO_ROOT, args.only, owed=args.owed)
        if args.dry_run:
            for unit, row in selected.items():
                print(f"{unit}: {'::'.join(row['performance'])}")
        elif not selected:
            print("direct Python calibration: nothing owed")
        else:
            for rid in measure_many(REPO_ROOT, selected, replace_ids=replace_ids, replace=args.replace):
                print(f"recorded {rid}")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
