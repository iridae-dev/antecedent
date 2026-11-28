"""Read historical Python performance receipts and exercise the binding smoke harness."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

from evidence_manifests import canonical, digest
from nix_python_scientific import LOAD_EXACT_TARGET, exact_command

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
