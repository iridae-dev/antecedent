"""Record which public study lifecycles a focused Python test run exercises.

Run with the same interpreter and package as pytest. Pass the JSON destination
first, then pytest's arguments. This is coverage instrumentation, not a timer.
No declarations, data, fitted results or refusal payloads are written.
Pass --dispatch-suite as the first argument after the destination to run
the focused registry checks and fail if any query lacks runtime evidence.
For this suite, retain the actual prepared objects until each test finishes
so Python cannot recycle their addresses between preparation and execution.
Use --replay-dispatch on the controlled fixtures to also repeat the first
successful estimate per registered type and compare the inspection reports.
This opt-in check runs the scientific operation again, including callbacks.
"""

from __future__ import annotations

import json
import struct
import sys
from collections import Counter
from pathlib import Path


def report_bits(value):
    """Preserve signed zeros, NaN payloads, and types in JSON-safe reports."""
    if isinstance(value, float):
        return struct.pack(">d", value)
    if isinstance(value, dict):
        return {key: report_bits(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(report_bits(item) for item in value)
    if value is None or isinstance(value, (str, bool, int)):
        return (type(value), value)
    raise TypeError(f"Unexpected inspection field type {type(value).__name__}")


def main(destination: Path, args: list[str]) -> int:
    import pytest
    from antecedent import prepared
    from antecedent._prepare_route import _COMPILE_ROUTES, _PrepareRoute

    replay = args[:1] == ["--replay-dispatch"]
    check_dispatch = replay or args[:1] == ["--dispatch-suite"]
    if check_dispatch:
        tests = Path("python/tests")
        files = set(tests.glob("test_*prepar*.py"))
        files.update(
            tests / f"test_{name}.py"
            for name in (
                "association_compiled",
                "attribution_lifecycle",
                "binary_iv_bounds",
                "compiled_twins_interference",
                "compiled_twins_longitudinal_regime",
                "compiled_twins_randomized",
                "conditional_effect",
                "continuous_dose_policy",
                "continuous_dose_response",
                "counterfactual_id",
                "longitudinal_regimes",
                "observational_survival",
                "randomized_experiment",
                "synthetic_control",
                "temporal_bayesian_pulse",
                "bayesian_design_routes",
                "compiled_twins_staggered_did",
                "golden_path_structured_queries",
                "quasi_synthetic_did_augmentation",
                "quasi_did",
                "local_polynomial_rd",
                "rd_analyze",
                "quasi_rollout",
                "prepare_design_args",
                "unavailable_a_refusals",
                "unsupported_design_routes",
                "temporal_design_queries",
                "temporal_conditional_sustained",
                "prepared_provider_lifecycle",
                "provider_runtime",
                "provider_native_envelope",
                "temporal_admg_window",
                "iv_bounds_compiled",
                "trial_transport_compiled_twin",
                "weighted_target_transport",
                "golden_path",
                "temporal_query_journeys",
                "compiled_twins_policy_value",
                "compiled_twins_survival_ipcw",
                "survival_outcomes",
                "checked_static_dag_response_lifecycle",
                "response_api",
                "response_gam_derivative_truth",
                "native_response_coordinates",
            )
        )
        args = [
            "-q",
            "-c",
            "python/pyproject.toml",
            "-p",
            "no:cacheprovider",
            "--import-mode=importlib",
            *args[1:],
            *map(str, sorted(files)),
        ]
    if sys.getprofile() is not None:
        raise RuntimeError("an existing profiler is active")
    counts: Counter[tuple[str, str, str, str]] = Counter()
    routes = {
        getattr(_PrepareRoute, method).__code__: method
        for _, method, _ in _COMPILE_ROUTES
    }
    dispatched: Counter[tuple[str, type]] = Counter()
    accepted: set[type] = set()
    executed: set[type] = set()
    live: dict[int, tuple[object, int]] = {}
    linked: Counter[type] = Counter()
    repeated: Counter[type] = Counter()

    class TestBoundary:
        def pytest_runtest_logfinish(self, nodeid, location):
            live.clear()

    registered = {query for queries, _, _ in _COMPILE_ROUTES for query in queries}
    checks: dict[type, str] = {}
    operations = {
        prepared.prepare.__code__: "prepare",
        prepared.estimate.__code__: "estimate",
    }

    def observe(frame, event, result):
        if event != "return":
            return
        operation = operations.get(frame.f_code)
        if operation is None:
            method = routes.get(frame.f_code)
            if method is not None and result is not None:
                dispatched[method, type(frame.f_locals["self"].query)] += 1
            return
        study = result if operation == "prepare" else frame.f_locals.get("study")
        if not isinstance(study, prepared.PreparedAnalysis):
            return
        if result is None:
            status = "raised"
        elif operation == "prepare":
            status = "refused" if study._refused is not None else "prepared"
        else:
            status = "refused" if result.refusal is not None else "executed"
        query = study._declarations.get("query")
        if status == "prepared":
            accepted.add(type(query))
            if check_dispatch:
                live.setdefault(id(study), (study, 0))
        if status == "executed":
            executed.add(type(query))
            if id(study) in live:
                original, runs = live[id(study)]
                assert original is study
                live[id(study)] = (study, runs + 1)
                if replay and type(query) in registered and type(query) not in checks:
                    try:
                        before = report_bits(result.inspect().to_dict())
                        again = prepared.estimate(study)
                        if again.refusal is not None:
                            check = "refused"
                        elif again.value is result.value:
                            check = "same result object"
                        elif before != report_bits(again.inspect().to_dict()):
                            check = "report changed"
                        else:
                            check = "matched"
                    except Exception as error:  # noqa: BLE001 -- fail the gate without logging fixture data
                        check = f"error: {type(error).__name__}"
                    checks[type(query)] = check
                if runs == 0:
                    linked[type(query)] += 1
                elif runs == 1:
                    repeated[type(query)] += 1
        counts[
            operation, type(query).__name__, type(study._engine).__name__, status
        ] += 1

    sys.setprofile(observe)
    try:
        code = pytest.main(args, plugins=[TestBoundary()] if check_dispatch else [])
    finally:
        sys.setprofile(None)
    rows = [
        dict(
            zip(("operation", "query", "engine", "status"), key, strict=True),
            calls=count,
        )
        for key, count in sorted(counts.items())
    ]
    dispatch = [
        {
            "method": method,
            "query": f"{query.__module__}.{query.__qualname__}",
            "returns": dispatched[method, query],
            "prepared": query in accepted,
            "executed": query in executed,
            "replay": checks.get(query),
            "linked_studies": linked[query] if check_dispatch else None,
            "reused_studies": repeated[query] if check_dispatch else None,
        }
        for queries, method, _ in _COMPILE_ROUTES
        for query in queries
    ]
    destination.write_text(
        json.dumps(
            {"pytest_exit": int(code), "calls": rows, "dispatch": dispatch}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    if check_dispatch and not code:
        missing = [
            row
            for row in dispatch
            if not (
                row["returns"]
                and row["prepared"]
                and row["executed"]
                and row["linked_studies"]
                and (not replay or row["replay"] == "matched")
            )
        ]
        if missing or not dispatch:
            print("Incomplete preparation dispatch coverage", missing, file=sys.stderr)
            return 1
        reused = sum(bool(row["reused_studies"]) for row in dispatch)
        print(
            f"Linked preparation to execution for all {len(dispatch)} registered query types"
        )
        print(f"Tests independently reused a study for {reused} types")
        if replay:
            print(f"Matched {len(dispatch)} repeated inspection reports bitwise")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2:]))
