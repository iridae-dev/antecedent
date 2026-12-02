#!/usr/bin/env python3
"""Self-test: the retained-route check fails on each reopened bypass.

    python3 scripts/test_gate_retained_routes.py

Every case copies the sources and records the gate reads, injects one violation,
and requires a problem that the unmodified copy does not report.
"""

import os
import shutil
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from gate_retained_routes import ANALYSIS, ROOT, SRC, retained_route_problems

COPIED_FILES = (
    "assurance/support/supported_routes.toml",
    "contract/reason_codes.toml",
    "assurance/support/claims.toml",
    "assurance/support/generated/matrix_recipes.toml",
    "assurance/support/generated/graphless_units.toml",
    "assurance/support/generated/capability_units.toml",
    "assurance/support/generated/construction_units.toml",
    "assurance/support/capability_records.toml",
    "assurance/unit_index.json",
    "crates/antecedent-estimate/src/lib.rs",
)
LOWERING = f"{ANALYSIS}/lowering"
SEALERS = f"{ANALYSIS}/prepared/sealers"


def overlay(destination: Path) -> None:
    shutil.copytree(
        ROOT / SRC,
        destination / SRC,
        ignore=shutil.ignore_patterns("target", "*.json", "*.md"),
    )
    shutil.copytree(
        ROOT / "crates" / "antecedent" / "tests",
        destination / "crates" / "antecedent" / "tests",
        ignore=shutil.ignore_patterns("*.json", "*.csv", "*.parquet", "fixtures"),
    )
    # The gate scans every crate's source for the module that owns a route's statistics.
    for crate in sorted((ROOT / "crates").iterdir()):
        if crate.name != "antecedent" and (crate / "src").is_dir():
            shutil.copytree(
                crate / "src",
                destination / "crates" / crate.name / "src",
                ignore=shutil.ignore_patterns("target", "*.json", "*.md"),
                dirs_exist_ok=True,
            )
    for rel in COPIED_FILES:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)


def replace(destination: Path, rel: str, old: str, new: str) -> None:
    path = destination / rel
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise SystemExit(f"FAIL: self-test anchor {old!r} is missing from {rel}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def append(destination: Path, rel: str, text: str) -> None:
    path = destination / rel
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


DISPATCH_GUARD = (
    "        let program = self.require_plan_for_study(physical, execution.is_none())?;\n"
    "        let ctx = &ctx.enter_lowered_dispatch(program.identity());\n"
)


def decoy_dispatch_guard(destination: Path, nested: bool) -> None:
    decoy = "physical.require_lowered(None)?; ctx.enter_lowered_dispatch(identity);"
    replacement = "        let _decoy = || { " + decoy + " };\n" if nested else ""
    replace(destination, f"{ANALYSIS}/execute/dispatch.rs", DISPATCH_GUARD, replacement)
    if not nested:
        append(
            destination,
            f"{ANALYSIS}/execute/dispatch.rs",
            "\nfn unrelated_guard() { " + decoy + " }\n",
        )


CASES = {
    "compile entry lost its reentry refusal": lambda d: replace(
        d, f"{ANALYSIS}/execute/compile_planning.rs", "    refuse_reentry(ctx)?;", ""
    ),
    "dispatch entry no longer enters the lowered dispatch scope": lambda d: replace(
        d,
        f"{ANALYSIS}/execute/dispatch.rs",
        DISPATCH_GUARD + "        let mut result = match data {",
        "        let mut result = match data {",
    ),
    "dispatch guard only appears in a neighboring helper": lambda d: decoy_dispatch_guard(d, False),
    "dispatch guard only appears in a nested closure": lambda d: decoy_dispatch_guard(d, True),
    "reentry refusal code dropped": lambda d: replace(
        d, f"{LOWERING}/mod.rs", '"public_builder_reentry"', '"other_code"'
    ),
    "route_not_lowered swallowed": lambda d: append(
        d,
        f"{ANALYSIS}/propagation_chain.rs",
        '\nfn swallow(error: &E) -> bool {\n    error.reason_code() == Some("route_not_lowered")\n}\n',
    ),
    "second ordinary dispatch construction": lambda d: append(
        d,
        f"{ANALYSIS}/prepared/lifecycle.rs",
        "\nfn reroute(mut handle: Handle) {\n    handle.execution = PreparedExecution::OrdinaryDispatch;\n}\n",
    ),
    "fresh run built outside the dispatcher": lambda d: append(
        d,
        f"{ANALYSIS}/prepared/lifecycle.rs",
        "\nfn reroute(op: CheckedRouteOperation) -> PreparedExecution {\n"
        "    PreparedExecution::FreshRun(op)\n}\n",
    ),
    "estimator missing from the family table": lambda d: replace(
        d,
        f"{SEALERS}/estimator.rs",
        "    FamilyEstimator {\n        id: EstimatorId::Dml,\n        served_for_other_shapes: false,\n",
        "    FamilyEstimator {\n        id: EstimatorId::DmlGone,\n        served_for_other_shapes: false,\n",
    ),
    "estimator that is no id added to the family table": lambda d: replace(
        d,
        f"{SEALERS}/estimator.rs",
        "const FAMILY_ESTIMATORS: &[FamilyEstimator] = &[\n",
        "const FAMILY_ESTIMATORS: &[FamilyEstimator] = &[\n    FamilyEstimator {\n"
        "        id: EstimatorId::CausalImpactGone,\n        served_for_other_shapes: false,\n"
        '        reason: "x",\n    },\n',
    ),
    "served estimator in the family table without the flag": lambda d: replace(
        d,
        f"{SEALERS}/estimator.rs",
        "        id: EstimatorId::Aipw,\n        served_for_other_shapes: true,",
        "        id: EstimatorId::Aipw,\n        served_for_other_shapes: false,",
    ),
    "estimator sealers not last": lambda d: replace(
        d,
        f"{SEALERS}/mod.rs",
        "    sealer(ExecutionKind::EstimatorRoute, estimator::estimator_route),\n",
        "",
    ),
    "cell no sealer serves": lambda d: replace(
        d, f"{SEALERS}/design.rs", "Some(RouteInput::Survival", "Some(RouteInput::SurvivalGone"
    ),
    "registered cell without a sealed operation": lambda d: replace(
        d,
        f"{LOWERING}/registry.rs",
        "    StaticAteDag => static_effect as StaticEffect,",
        "    NewRouteCell => static_effect as StaticEffect,\n    StaticAteDag => static_effect as StaticEffect,",
    ),
    "sealed operation without a sealer": lambda d: replace(
        d, f"{SEALERS}/mod.rs", "    sealer(ExecutionKind::Survival, design::survival),\n", ""
    ),
    "sealer that declares no cell": lambda d: replace(
        d,
        f"{SEALERS}/mod.rs",
        "    sealer(ExecutionKind::Survival, design::survival),",
        "    sealer(ExecutionKind::Survival, design::survival),\n"
        "    sealer(ExecutionKind::Randomized, posterior::undeclared_sealer),",
    ),
    "supported route lowers an unregistered cell": lambda d: replace(
        d, "assurance/support/supported_routes.toml", 'lowering = "StaticMediationDag"', 'lowering = "Nope"'
    ),
    "family operation click no longer requires its program": lambda d: replace(
        d,
        f"{ANALYSIS}/prepared/sealed/static_route.rs",
        "        self.require_program(&handle.plan)?;\n        let mut result = handle.analysis.execute_association_tabular",
        "        let mut result = handle.analysis.execute_association_tabular",
    ),
    "family operation wraps the generic dispatcher": lambda d: append(
        d,
        f"{ANALYSIS}/execute/checked_panel_did.rs",
        "\nfn wrap(study: &Study) {\n    study.execute_on();\n}\n",
    ),
}


def missed(label: str, base: str, baseline: frozenset) -> str | None:
    """The label when the check reports nothing new after injecting the case into a copy."""
    with tempfile.TemporaryDirectory() as case_scratch:
        case = Path(case_scratch)
        shutil.copytree(base, case, dirs_exist_ok=True)
        CASES[label](case)
        return None if set(retained_route_problems(case)) - baseline else label


def run_cases() -> None:
    failures = []
    with tempfile.TemporaryDirectory() as scratch:
        base = Path(scratch)
        overlay(base)
        baseline = set(retained_route_problems(base))
        if baseline != set(retained_route_problems(ROOT)):
            raise SystemExit("FAIL: the overlay does not reproduce the repository's findings")
        if baseline:
            raise SystemExit(
                "FAIL: the repository has retained-route findings before mutation:\n"
                + "\n".join(sorted(baseline))
            )
        # A long legitimate entry must not become a baseline violation merely
        # because its admission guard moved past an arbitrary source window.
        with tempfile.TemporaryDirectory() as positive_scratch:
            positive = Path(positive_scratch)
            shutil.copytree(base, positive, dirs_exist_ok=True)
            replace(
                positive,
                f"{ANALYSIS}/execute/dispatch.rs",
                DISPATCH_GUARD,
                "        let _padding = ();\n" * 100 + DISPATCH_GUARD,
            )
            if set(retained_route_problems(positive)) != baseline:
                failures.append("long valid dispatch entry falsely refused")
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
            futures = [pool.submit(missed, label, str(base), frozenset(baseline)) for label in CASES]
            failures.extend(found for future in futures if (found := future.result()))
    if failures:
        raise SystemExit("FAIL: the retained-route check missed: " + ", ".join(failures))


class RetainedRouteGate(unittest.TestCase):
    def test_the_repository_is_clean_and_each_injected_violation_is_reported(self):
        try:
            run_cases()
        except SystemExit as stop:
            if stop.code not in (None, 0):
                self.fail(str(stop.code))


if __name__ == "__main__":
    unittest.main()
