#!/usr/bin/env python3
"""Emit checked-execution citations, and fail when one does not run its retained program.

A supported cell with no citation is not a silent pass and is not support.
A citation whose test keeps or rebuilds a builder, or never runs the retained
program, fails this gate before any test binary starts. Gaussian compiler
integration is covered by cited public behavioral tests, which must be executed
by the acceptance runner; emitting a citation alone does not execute its test.

Checked-recipe obligations for those citations are the route and the test.
They must match the support matrix. Identification and calibration stay on the
support record. A closed cell stays closed. This does not weaken the retained
program check below.

The lowered-dispatch, partial-lowering, builder re-entry, raw-entry and retained-route
checks are `gate_compiled_path.py`.

The evidence rows add the compiler-path, lowered-dispatch and lowering-registry
assertions to the checked-execution citations.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from _repo import load_toml
from gate_recipe_obligations import matrix_alignment_problems
from generate_supported_route_tests import named as supported_route_tests
from test_evidence import checked_execution_body_problems, closure

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = ROOT / "assurance" / "support" / "support_cells.toml"
AXIS = ("query", "graph_class", "structure", "inference", "validation")
_STUDY_BUILDER = re.compile(
    r"\bStudy::(?:tabular|series|series_multi|panel|events)\b|\bStudyBuilder\b"
)


def coordinate_of(cell: dict) -> str:
    return ":".join(str(cell.get(key)) for key in AXIS)


def execution_reentry_problems(body: str, assertion: str) -> list[str]:
    """The retained run must not be a public `Study` built after the builder is gone.

    Only the block that discards the builder is inspected, and only a `Study`
    constructor counts. A later refusal or a second coordinate in that same
    block is still a re-entry: the supported execution was supposed to be over.
    """
    # Closures concatenate helpers as separate top-level blocks. Scan each.
    depth = 0
    start = None
    blocks: list[str] = []
    for index, character in enumerate(body):
        if character == "{":
            if depth == 0:
                start = index
            depth += 1
        elif character == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                blocks.append(body[start : index + 1])
                start = None
    for block in blocks or [body]:
        discards = list(
            re.finditer(
                r"\b(?:drop\s*\(\s*(?:[A-Za-z_][A-Za-z0-9_]*)?builder[A-Za-z0-9_]*\s*\)"
                r"|del\s+(?:[A-Za-z_][A-Za-z0-9_]*)?builder[A-Za-z0-9_]*"
                r"|(?:[A-Za-z_][A-Za-z0-9_]*)?builder[A-Za-z0-9_]*\s*=\s*None)\b",
                block,
                re.I,
            )
        )
        if not discards:
            continue
        # A constructor before the retained run replaced that run. A constructor
        # after `estimate`/`execute` is a separate refusal or coordinate.
        executed = re.compile(
            r"\b(?:execute|estimate(?:_[A-Za-z0-9_]+)?|interval|refresh_series|run|evaluate_exact)\s*\("
        )
        for discard in discards:
            tail = block[discard.end() :]
            study = _STUDY_BUILDER.search(tail)
            if study is None:
                continue
            ran = executed.search(tail)
            if ran is not None and ran.start() < study.start():
                continue
            return [
                f"evidence assertion {assertion!r} re-enters the public builder "
                "instead of running its retained program"
            ]
    return []


def assertion_problems(
    test_rel: str, assertion: str, cache: dict, root: Path = ROOT
) -> list[str]:
    key = (test_rel, assertion)
    if key not in cache:
        path = root / test_rel
        if not path.is_file():
            cache[key] = [f"test {test_rel!r} does not exist"]
        else:
            body = closure(path, assertion)
            cache[key] = checked_execution_body_problems(
                body, assertion
            ) + execution_reentry_problems(body, assertion)
    return cache[key]


def cell_problems(cell: dict, cache: dict, root: Path = ROOT) -> list[str]:
    label = coordinate_of(cell)
    estimators = cell.get("estimators")
    entries = cell.get("checked_execution")
    if not isinstance(estimators, list) or not estimators:
        return [
            f"{label}: supported cell has no estimators, so it has no checked-execution support"
        ]
    if not isinstance(entries, list) or not entries:
        return [
            f"{label}: no retained-execution citation; an unlanded route is not a silent pass "
            "and is not support"
        ]
    problems: list[str] = []
    named: list[str] = []
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            problems.append(f"{label}: checked_execution entry #{index} must be an inline table")
            continue
        estimator, test_rel, assertion = (
            entry.get("estimator"),
            entry.get("test"),
            entry.get("assertion"),
        )
        if not all(
            isinstance(value, str) and value.strip() for value in (estimator, test_rel, assertion)
        ):
            problems.append(
                f"{label}: checked_execution entry #{index} needs estimator, test and assertion"
            )
            continue
        named.append(estimator)
        for problem in assertion_problems(test_rel, assertion, cache, root):
            problems.append(f"{label}::estimator={estimator}: {problem}")
    if len(named) != len(set(named)):
        problems.append(f"{label}: checked_execution names an estimator twice")
    if set(named) != set(estimators):
        problems.append(
            f"{label}: checked_execution estimators {sorted(set(named))} != "
            f"supported estimators {sorted(set(estimators))}"
        )
    return problems


def _check_citations(root: Path) -> tuple[list[dict], list[tuple[str, str, str]], list[str], list[str]]:
    """The supported cells, their citation rows, the citation failures and the alignment failures."""
    cells = load_toml(root / SUPPORTED.relative_to(ROOT)).get("cell", [])
    cache: dict = {}
    failures: list[str] = []
    rows = []
    for cell in cells:
        failures.extend(cell_problems(cell, cache, root))
        coordinate = coordinate_of(cell)
        for entry in cell.get("checked_execution") or []:
            if isinstance(entry, dict):
                rows.append(
                    (
                        f"{coordinate}::estimator={entry.get('estimator')}",
                        str(entry.get("test", "")),
                        str(entry.get("assertion", "")),
                    )
                )

    def cached_cite(test: str, assertion: str) -> list[str]:
        # cell_problems already reported a cached citation. A miss is still checked.
        if (test, assertion) in cache:
            return []
        return assertion_problems(test, assertion, cache, root)

    return cells, rows, failures, matrix_alignment_problems(root, cite=cached_cite)


def citation_problems(root: Path = ROOT) -> list[str]:
    """Every supported cell cites a test that runs its retained program, and the citations
    agree with the support matrix."""
    _, _, failures, alignment = _check_citations(root)
    return [*failures, *alignment]


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} EVIDENCE_OUT SHARD")
    cells, rows, failures, alignment = _check_citations(ROOT)
    if failures or alignment:
        if failures:
            print(
                f"FAIL: checked execution: {len(failures)} supported route(s) bypass the retained plan",
                flush=True,
            )
            for failure in failures:
                print(f"FAIL: {failure}", flush=True)
        if alignment:
            print(
                f"FAIL: recipe obligations: {len(alignment)} cross-check failure(s)",
                flush=True,
            )
            for failure in alignment:
                print(f"FAIL: {failure}", flush=True)
        raise SystemExit(1)
    if not rows:
        raise SystemExit("FAIL: support_cells.toml has no checked-execution citations")
    # Public behavioral assertions replace function-name checks of a parallel demonstration.
    gaussian_tests = "crates/antecedent/src/analysis/execute/prepared_gaussian_tests.rs"
    rows.extend(
        [
            (
                "gaussian_compiled_execution",
                gaussian_tests,
                "prepared_gaussian_retains_the_compiled_program_after_builder_drop",
            ),
            (
                "gaussian_compiled_resource_refusal",
                gaussian_tests,
                "prepared_gaussian_refuses_cancelled_and_insufficient_resource_execution",
            ),
            (
                "gaussian_compiled_retention",
                gaussian_tests,
                "prepared_gaussian_reservations_follow_builder_cache_and_result_lifetimes",
            ),
            (
                "gaussian_compiled_design_width",
                gaussian_tests,
                "prepared_gaussian_quotes_selected_columns_and_resampling_work",
            ),
            (
                "gaussian_compiled_materialization",
                gaussian_tests,
                "prepared_gaussian_materializes_the_actual_categorical_design",
            ),
            (
                "gaussian_compiled_refresh",
                gaussian_tests,
                "prepared_gaussian_refresh_replans_changed_rows_without_reidentifying",
            ),
            (
                "dose_grid_compiled_reuse",
                "crates/antecedent/src/analysis/bayesian_posterior_row.rs",
                "public_preparation_inspects_without_fitting_and_retargets_the_frozen_posterior",
            ),
            (
                "dose_grid_compiled_invalidation",
                "crates/antecedent/src/analysis/bayesian_posterior_row.rs",
                "changed_inputs_refit_and_execution_policy_refuses_before_fitting",
            ),
            (
                "cyclic_compiled_reuse_replay",
                "crates/antecedent/src/analysis/cyclic.rs",
                "common_prepared_handle_retains_fit_retargets_and_independently_replays",
            ),
            (
                "gaussian_compiled_compile_cancellation",
                gaussian_tests,
                "compile_observes_cancellation_and_a_refused_compile_holds_no_lease",
            ),
        ]
    )
    # The finite-discrete cells plan a supplied table under the pool, observe cancellation
    # between plans and survive an independent consumer of the exported joint.
    discrete = "crates/antecedent/src/analysis/finite_discrete.rs"
    rows.extend(
        [
            (
                "discrete_supplied_table",
                discrete,
                "a_supplied_table_and_its_posterior_draws_plan_to_the_hand_expectation",
            ),
            (
                "discrete_independent_consumer",
                discrete,
                "the_supplied_table_survives_an_independent_consumer",
            ),
            (
                "discrete_cancellation",
                discrete,
                "cancellation_stops_planning_before_and_between_plans",
            ),
            (
                "discrete_resource_refusal",
                discrete,
                "a_pool_that_cannot_hold_the_support_enumeration_is_refused_before_planning",
            ),
        ]
    )
    # Layer five declares a projection and a cancellable scan for every route that reads a table.
    rows.append(
        (
            "lowered_scan_operators",
            "crates/antecedent/src/analysis/lowering/scan.rs",
            "the_scan_declares_a_projection_and_a_cancellable_scan",
        )
    )
    # An association counterpart retains its own operation, not the program-only wrapper.
    rows.append(
        (
            "association_retained_operations",
            "crates/antecedent/tests/association_route.rs",
            "every_association_counterpart_retains_its_own_operation_and_executes_its_program",
        )
    )
    # Every supported route dispatches the lowered program compile attached.
    lowered_dispatch = "crates/antecedent/tests/lowered_dispatch.rs"
    # The index ties every supported cell to one route; each route's own test executes its cells.
    rows.append(
        (
            "compiler_path_supported_routes",
            "crates/antecedent/tests/supported_compiler.rs",
            "every_supported_cell_completes_the_compiler_path",
        )
    )
    rows.extend(
        (
            f"compiler_path_route_{name}",
            "crates/antecedent/tests/supported_compiler.rs",
            f"compiler_path_{name}",
        )
        for name, *_ in supported_route_tests()
    )
    rows.extend(
        [
            (
                "lowered_dispatch_refuses_unlowered_plan",
                lowered_dispatch,
                "dispatch_refuses_a_plan_without_a_lowered_program",
            ),
            (
                "lowered_dispatch_refuses_reentry",
                lowered_dispatch,
                "lowered_dispatch_refuses_public_builder_reentry",
            ),
            (
                "lowered_dispatch_identifies_once",
                lowered_dispatch,
                "one_shot_run_identifies_once_per_family",
            ),
            (
                "lowered_dispatch_retained_identification",
                lowered_dispatch,
                "compiled_execution_takes_the_identification_the_program_retained",
            ),
            (
                "lowering_registry_coverage",
                "crates/antecedent/src/analysis/lowering/tests.rs",
                "every_registered_cell_lowers_completely_and_the_supported_routes_name_registered_cells",
            ),
        ]
    )
    shard = sys.argv[2]
    if shard != "all":
        # Keep all citations for one test target together, so one assertion is
        # executed by exactly one shard. Balance by distinct cited assertions.
        tests_by_path = defaultdict(set)
        for _, path, assertion in rows:
            if not path.startswith("crates/"):
                raise SystemExit(f"FAIL: checked shard needs Rust evidence; found {path}")
            tests_by_path[path].add(assertion)
        loads = [0] * 4
        assignment = {}
        for path, tests in sorted(tests_by_path.items(), key=lambda item: (-len(item[1]), item[0])):
            index = min(range(4), key=lambda i: (loads[i], i))
            assignment[path] = index
            loads[index] += len(tests) + 1
        index = int(shard.split("/")[0])
        total = len(rows)
        rows = [row for row in rows if assignment[row[1]] == index]
        if not rows:
            raise SystemExit(f"FAIL: checked shard {shard} has no citations")
        print(f"checked shard {shard}: {len(rows)}/{total} estimator citations", flush=True)
    with Path(sys.argv[1]).open("w", encoding="utf-8", newline="\n") as out:
        for label, path, assertion in rows:
            out.write("[[fixture_evidence]]\n")
            out.write(f"id = {json.dumps(label)}\n")
            out.write(f"evidence_test = {json.dumps(path)}\n")
            out.write(f"evidence_assertion = {json.dumps(assertion)}\n\n")
    print(
        f"checked execution: {len(cells)} supported cells, {len(rows)} estimator citations",
        flush=True,
    )


if __name__ == "__main__":
    main()
