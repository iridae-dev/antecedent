#!/usr/bin/env python3
"""Discover binary64 arithmetic and run Antecedent's standalone numerical checks."""

import argparse
import collections
import dataclasses
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile

from checks import branch_gaps, gaps, run_checks, unit_coverage
from shadow import preflight, summarize_diagnostics
from shadow_split import build_preparation_pass, instrument_archives, llvm_tools


TOOL = Path(__file__).resolve().parent
ROOT = TOOL.parents[1]


@dataclasses.dataclass(frozen=True, order=True)
class Site:
    crate: str
    routine: str
    owner_file: str
    owner_line: int
    owner_byte: int
    file: str
    line: int
    column: int
    end_line: int
    end_column: int
    kind: str


def read_inventory(directory):
    crates = set()
    configs = collections.defaultdict(set)
    sites = set()
    for path in directory.glob("*.tsv"):
        for row in path.read_text().splitlines():
            record, *fields = row.split("\t")
            if record == "crate" and len(fields) == 1:
                crates.add(fields[0])
            elif record == "config" and len(fields) == 3:
                crate, target, features = fields
                configs[crate].add((target, tuple(features.split(",")) if features else ()))
            elif record == "site" and len(fields) == 11:
                crate, routine, owner_file, owner_line, byte, file, line, col, end, end_col, kind = fields
                if not owner_file.startswith("tools/numerical-integrity/"):
                    sites.add(Site(crate, routine, owner_file, int(owner_line), int(byte),
                                   file, int(line), int(col), int(end), int(end_col), kind))
            else:
                raise ValueError(f"{path}: invalid inventory record {row!r}")
    if not crates or not sites:
        raise ValueError("the compiler emitted no binary64 inventory")
    ordered = {
        crate: [{"target": target, "features": features} for target, features in sorted(entries)]
        for crate, entries in sorted(configs.items())
    }
    return sorted(crates), sorted(sites), ordered


def execute(command, *, env=None, capture=False, required=True):
    return subprocess.run(command, cwd=ROOT, env=env, check=required, text=True,
                          stdout=subprocess.PIPE if capture else sys.stderr)


def packages(requested, offline):
    command = ["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"]
    if offline:
        command.append("--offline")
    metadata = json.loads(execute(command, capture=True).stdout)
    members = set(metadata["workspace_members"])
    libraries = {
        pkg["name"]: (target["name"], sorted(pkg["features"]))
        for pkg in metadata["packages"] if pkg["id"] in members
        for target in pkg["targets"] if set(target["kind"]) & {"lib", "cdylib", "rlib"}
    }
    selected = set(requested) if requested else set(libraries) - {"antecedent-test-support"}
    missing = selected - libraries.keys()
    if missing:
        raise ValueError(f"workspace library packages not found: {', '.join(sorted(missing))}")
    return {package: libraries[package] for package in sorted(selected)}



def oracle_packages(libraries, tool):
    by_library = {library: package for package, (library, _) in libraries.items()}
    checks = {source.stem for source in (tool / "checks").glob("*.rs")}
    missing = checks - by_library.keys()
    if missing:
        raise ValueError(f"workspace libraries for standalone oracles not found: {', '.join(sorted(missing))}")
    if not checks:
        raise ValueError("no standalone oracle sources found")
    return {package: info for package, info in libraries.items() if info[0] in checks}


def cargo_options(args):
    options = []
    if args.offline:
        options.append("--offline")
    if args.features:
        options.extend(["--features", args.features])
    if args.no_default_features:
        options.append("--no-default-features")
    if args.target:
        options.extend(["--target", args.target])
    return options


def package_options(selected):
    return [arg for package in selected for arg in ("-p", package)]


def collect(args, work):
    rustc_version = execute(["rustc", "-vV"], capture=True).stdout.strip()
    shadow_clang = (preflight(args.shadow_clang, ROOT, work, rustc_version, args.target)
                    if args.shadow_clang else None)
    tools = llvm_tools(shadow_clang) if shadow_clang else None
    plugin = build_preparation_pass(work, tools) if tools else None
    libraries = packages(args.package, args.offline)
    run_oracles = not (args.inventory_only or args.shadow_unit_tests)
    workspace_shadow = shadow_clang and run_oracles and not args.package
    selected = oracle_packages(libraries, TOOL) if workspace_shadow else libraries
    options = cargo_options(args)
    directory = work / "inventory"
    directory.mkdir()
    driver = work / "driver"
    env = os.environ.copy()
    execute(
        ["rustc", "--edition", "2024", "-C", "rpath=yes", str(TOOL / "driver.rs"), "-o", str(driver)],
        env={**env, "RUSTC_BOOTSTRAP": "1"},
    )
    command = ["cargo", "build" if run_oracles else "check", "--locked", "--lib"]
    if run_oracles:
        command.append("--message-format=json-render-diagnostics")
    if run_oracles or args.shadow_unit_tests:
        env["ANTECEDENT_NUMERIC_COVERAGE"] = "1"
        env["RUSTC_BOOTSTRAP"] = "1"
        if args.check_faer:
            env["ANTECEDENT_NUMERIC_CHECK_FAER"] = "1"
        if shadow_clang:
            env["ANTECEDENT_NUMERIC_SHADOW_CLANG"] = shadow_clang
            env["ANTECEDENT_NUMERIC_SHADOW_IR"] = "1"
        env["LLVM_PROFILE_FILE"] = str(work / "build-%p-%m.profraw")
    command.extend([*package_options(selected), *options])
    build_env = {
        **env,
        "ANTECEDENT_NUMERIC_ROOT": str(ROOT),
        "ANTECEDENT_NUMERIC_INVENTORY": str(directory),
        "CARGO_TARGET_DIR": str(work / "target"),
        "RUSTC_WORKSPACE_WRAPPER": str(driver),
    }
    inventory_env = {name: value for name, value in build_env.items()
                     if not name.startswith("ANTECEDENT_NUMERIC_SHADOW_")
                     and name not in {"ANTECEDENT_NUMERIC_COVERAGE", "ANTECEDENT_NUMERIC_CHECK_FAER"}}
    build = execute(command, capture=run_oracles, env=build_env if run_oracles else inventory_env)
    crates, sites, configs = read_inventory(directory)
    missing = {library for library, _ in selected.values()} - set(configs)
    if missing:
        raise ValueError(f"compiler did not report requested libraries: {', '.join(sorted(missing))}")
    result = {
        "compiler": rustc_version,
        "target": args.target,
        "packages": sorted(selected),
        "features": args.features,
        "default_features": not args.no_default_features,
        "crates": crates,
        "compiler_configurations": configs,
        "features_not_enabled": {
            package: sorted(set(declared) - {
                feature for config in configs[library] for feature in config["features"]
            })
            for package, (library, declared) in selected.items()
        },
        "sites": sites,
    }
    workspace_sites = sites
    if workspace_shadow:
        workspace_inventory = work / "workspace-inventory"
        workspace_inventory.mkdir()
        execute(
            ["cargo", "check", "--locked", "--lib", *package_options(libraries), *options],
            env={**os.environ, "ANTECEDENT_NUMERIC_ROOT": str(ROOT),
                 "ANTECEDENT_NUMERIC_INVENTORY": str(workspace_inventory),
                 "CARGO_TARGET_DIR": str(work / "workspace-target"),
                 "RUSTC_WORKSPACE_WRAPPER": str(driver)},
        )
        workspace_crates, workspace_sites, workspace_configs = read_inventory(workspace_inventory)
        outside = sorted(set(workspace_sites) - set(sites))
        result["workspace_inventory"] = {
            "crates": workspace_crates, "compiler_configurations": workspace_configs,
            "site_count": len(workspace_sites),
            "sites_outside_oracle_build": [dataclasses.asdict(site) for site in outside],
        }
    if shadow_clang and run_oracles:
        modules = instrument_archives(ROOT, work / "target", build.stdout, tools, plugin)
    if run_oracles:
        outcome, bindings, findings, coverage, failed_coverage, boundaries, shadow_findings = run_checks(
            TOOL, ROOT, work, build.stdout, args.target, driver, args.case, args.check_faer, shadow_clang,
        )
        if shadow_clang:
            result["shadow"] = {"clang": shadow_clang, "findings": shadow_findings,
                                "instrumentation": modules,
                                "review_leads": summarize_diagnostics(shadow_findings, ROOT)}
        if args.check_faer:
            result["faer_boundaries"] = boundaries
        result["checks"] = outcome
        result["findings"] = findings
        result["oracle_references"] = bindings
        result["unbound_checks"] = sorted(test for test, calls in bindings.items() if not calls)
        unreached, regimes, counts = gaps(sites, coverage)
        result["sites_reached_only_on_failure"] = [
            site for site in unreached if any(run.reached(site) for run in failed_coverage)
        ]
        result["unreached_sites"] = unreached
        result["routine_regime_gaps"] = regimes
        result["source_coverage_by_crate"] = counts
        result["branch_gaps"] = branch_gaps(sites, coverage)
    if args.baseline_unit_coverage or args.shadow_unit_tests:
        unit_inventory = work / "unit-inventory"
        unit_inventory.mkdir()
        unit_env = {**build_env, "ANTECEDENT_NUMERIC_INVENTORY": str(unit_inventory)}
        if shadow_clang:
            unit_env["CARGO_TARGET_DIR"] = str(work / "unit-target")
            if args.shadow_unit_tests:
                cache = work / "unit-shadow"
                cache.mkdir()
                linker = work / "shadow-linker"
                linker.write_text("#!/bin/sh\nexec " + shlex.join(
                    [sys.executable, str(TOOL / "shadow_link.py")],
                ) + ' "$@"\n')
                linker.chmod(0o700)
                unit_env.update(CARGO_INCREMENTAL="0", CARGO_PROFILE_TEST_DEBUG="line-tables-only",
                                ANTECEDENT_NUMERIC_SHADOW_LINKER=str(linker),
                                ANTECEDENT_NUMERIC_SHADOW_CACHE=str(cache),
                                ANTECEDENT_NUMERIC_SHADOW_PLUGIN=str(plugin))
            else:
                unit_env.pop("ANTECEDENT_NUMERIC_SHADOW_CLANG")
                unit_env.pop("ANTECEDENT_NUMERIC_SHADOW_IR")
        unit = execute(
            ["cargo", "test", "--no-run", "--locked", "--lib",
             "--message-format=json-render-diagnostics", *package_options(libraries), *options],
            capture=True,
            env=unit_env,
            required=not args.shadow_unit_tests,
        )
        baseline, unit_boundaries = unit_coverage(
            unit.stdout, ROOT, work, workspace_sites, args.check_faer, args.shadow_unit_tests,
            args.unit_test, args.unit_timeout,
        )
        if args.shadow_unit_tests:
            result["shadow_clang"] = shadow_clang
            result["package_libraries"] = {package: library for package, (library, _) in libraries.items()}
            baseline["build_exit_code"] = unit.returncode
            baseline["libraries_without_test_binaries"] = sorted(
                {library for library, _ in libraries.values()} - baseline["unit_tests"].keys()
            )
            baseline["shadow_instrumentation"] = {
                name: report for file in sorted(cache.glob("*.json"))
                for name, report in json.loads(file.read_text()).items()
            }
        result["unit_test_baseline"] = baseline
        if args.check_faer:
            result.setdefault("faer_boundaries", {}).update(unit_boundaries)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", "-p", action="append", default=[], help="select a workspace library")
    parser.add_argument("--features", help="Cargo features for the selected libraries")
    parser.add_argument("--no-default-features", action="store_true")
    parser.add_argument("--target", help="explicit Rust compilation target")
    parser.add_argument("--offline", action="store_true", help="resolve dependencies from Cargo's cache")
    parser.add_argument("--case", action="append", default=[],
                        help="run only oracles matching this glob; report the other oracles as skipped")
    parser.add_argument("--baseline-unit-coverage", action="store_true",
                        help="also measure reach from existing unit tests, without oracle credit")
    parser.add_argument("--shadow-clang", metavar="CLANG",
                        help="run with LLVM NSan using a compatible x86_64 Linux Clang runtime")
    parser.add_argument("--shadow-unit-tests", action="store_true",
                        help="run Cargo-discovered workspace unit tests under NSan")
    parser.add_argument("--unit-timeout", type=float, metavar="SECONDS",
                        help="retain warnings and continue when one shadow test binary reaches its time limit")
    parser.add_argument("--unit-test", action="append", default=[],
                        help="replay an exact test name in the shadow workload; may be repeated")
    parser.add_argument("--check-faer", action="store_true",
                        help="check the shared faer adapters with binary128 residuals")
    parser.add_argument("--inventory-only", action="store_true", help="discover arithmetic without running checks")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="write the complete report to stdout")
    output.add_argument("--details", action="store_true", help="print the location of every gap")
    args = parser.parse_args()
    if args.inventory_only and (args.case or args.baseline_unit_coverage or args.check_faer or args.shadow_clang):
        parser.error("--inventory-only does not run oracle cases or the unit-test baseline")
    if args.shadow_unit_tests and not args.shadow_clang:
        parser.error("--shadow-unit-tests requires --shadow-clang")
    if args.unit_test and not args.shadow_unit_tests:
        parser.error("--unit-test requires --shadow-unit-tests")
    if args.unit_timeout is not None and (not args.shadow_unit_tests or not 0 < args.unit_timeout < float("inf")):
        parser.error("--unit-timeout requires --shadow-unit-tests and a positive finite duration")
    if args.shadow_unit_tests and args.case:
        parser.error("--case only selects standalone checks")
    try:
        with tempfile.TemporaryDirectory(prefix="antecedent-binary64-") as work:
            result = collect(args, Path(work))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"binary64 inventory: {error}", file=sys.stderr)
        return 2
    sites = result["sites"]
    faer = collections.Counter(
        event["status"] for events in result.get("faer_boundaries", {}).values() for event in events
    )
    unreached = result.get("unreached_sites", [])
    failure_only = result.get("sites_reached_only_on_failure", [])
    regimes = result.get("routine_regime_gaps", [])
    branches = result.get("branch_gaps", [])
    unbound = result.get("unbound_checks", [])
    failed = [name for name, status in result.get("checks", {}).items() if status == "failed"]
    skipped = [name for name, status in result.get("checks", {}).items() if status == "skipped"]
    baseline_failures = sorted(
        crate for crate, status in result.get("unit_test_baseline", {}).get("unit_tests", {}).items()
        if status != "passed"
    )
    passing = sum(status == "passed" for status in result.get("checks", {}).values())
    if args.json:
        if "unreached_sites" in result:
            result["unreached_sites"] = [dataclasses.asdict(site) for site in unreached]
            result["sites_reached_only_on_failure"] = [dataclasses.asdict(site) for site in failure_only]
        result["sites"] = [dataclasses.asdict(site) for site in sites]
        print(json.dumps(result, indent=2))
    else:
        counts = collections.Counter(site.kind for site in sites)
        routines = {(site.crate, site.owner_file, site.owner_byte) for site in sites}
        print(f"{len(sites)} binary64 sites in {len(routines)} bodies across {len(result['crates'])} crates")
        for kind, count in sorted(counts.items()):
            print(f"{count:7} {kind}")
        for package, features in result["features_not_enabled"].items():
            if features:
                print(f"{package} features outside this run: {', '.join(features)}")
        if not args.inventory_only:
            for crate, counts in result.get("source_coverage_by_crate", {}).items():
                print(f"{counts['source_sites_reached']:7}/{counts['sites']} source sites reached in {crate}")
            if "shadow" in result:
                shadow = result["shadow"]
                counts = shadow["findings"]
                rejected = sum(len(module.get("instrumentation_gaps", ()))
                               for module in shadow["instrumentation"].values())
                missing_modules = sum("error" in module for module in shadow["instrumentation"].values())
                print(f"{sum(len(events) for events in counts.values())} shadow diagnostics "
                      f"across {len(counts)} cases, grouped into {len(shadow['review_leads'])} leads")
                print(f"{rejected} LLVM-rejected definitions, {missing_modules} unavailable IR modules")
                for lead in shadow["review_leads"]:
                    print(f"{lead['location'] or '(no workspace frame)'} {lead['kind']} "
                          f"({lead['count']} reports)")
            if "workspace_inventory" in result:
                workspace = result["workspace_inventory"]
                outside = workspace["sites_outside_oracle_build"]
                print(f"{workspace['site_count']} source sites across the workspace, "
                      f"{len(outside)} outside the oracle build")
                if args.details:
                    for site in outside:
                        print(f"{site['file']}:{site['line']}:{site['column']} {site['routine']} "
                              "outside oracle build")
            if args.check_faer:
                print(f"faer boundary: {faer['passed']} passed, {faer['failed']} failed, "
                      f"{faer['unchecked']} unchecked")
                for name, events in result["faer_boundaries"].items():
                    for event in events:
                        if event["status"] != "passed":
                            print(f"{name}: {event['operation']} {event['status']}: {event['detail']}")
            if "unit_test_baseline" in result:
                baseline = result["unit_test_baseline"]
                for crate, counts in baseline["source_coverage_by_crate"].items():
                    print(f"{counts['source_sites_reached']:7}/{counts['sites']} "
                          f"source sites reached by existing unit tests in {crate}")
                if args.shadow_unit_tests:
                    shadow_modules = baseline["shadow_instrumentation"]
                    unit_leads = baseline["shadow_review_leads"]
                    print(f"{len(shadow_modules)} unit-workload LLVM modules and {len(unit_leads)} shadow leads")
                    if baseline["build_exit_code"]:
                        print(f"unit-workload build exited with status {baseline['build_exit_code']}")
                    for library in baseline["libraries_without_test_binaries"]:
                        print(f"no unit test binary emitted for {library}")
                    print(f"{len(baseline['unreached_sites'])} source sites unreached, "
                          f"{len(baseline['branch_gaps'])} comparisons with unreached outcomes")
                    if args.details:
                        for site in baseline["unreached_sites"]:
                            print(f"{site['file']}:{site['line']}:{site['column']} {site['routine']} "
                                  f"[{site['kind']}] unreached by unit tests")
                        for branch in baseline["branch_gaps"]:
                            print(f"{branch['file']}:{branch['line']}:{branch['column']} "
                                  f"unreached comparison outcome: {', '.join(branch['missing'])}")
                    for lead in unit_leads:
                        print(f"{lead['location'] or '(no workspace frame)'} {lead['kind']} "
                              f"({lead['count']} reports from unit tests)")
                for crate in baseline_failures:
                    print(f"existing unit tests in {crate}: {baseline['unit_tests'][crate]}")
                for crate, reason in baseline["unavailable_profiles"].items():
                    print(f"unit test profile unavailable for {crate}: {reason}")
            if args.details:
                only_failure = set(failure_only)
                for site in unreached:
                    status = "reached only by failing checks" if site in only_failure else "unreached"
                    print(f"{site.file}:{site.line}:{site.column} {site.routine} [{site.kind}] {status}")
                for routine in regimes:
                    print(f"{routine['file']} {routine['routine']} "
                          f"unobserved regimes: {', '.join(routine['candidate_regimes_unobserved'])}")
                for branch in branches:
                    print(f"{branch['file']}:{branch['line']}:{branch['column']} "
                          f"unreached comparison outcome: {', '.join(branch['missing'])}")
            for name in unbound:
                print(f"check has no resolved call into a workspace library: {name}")
            for name in failed:
                print(f"failed check: {name}")
            if "checks" in result:
                print(f"{passing} passing checks, {len(failed)} failures, {len(skipped)} skipped checks, "
                      f"{len(unreached) - len(failure_only)} source sites unreached, "
                      f"{len(failure_only)} source sites reached only by failing checks, "
                      f"{len(regimes)} routines with unobserved candidate regimes, "
                      f"{len(branches)} comparisons with unreached outcomes")
    faer_gaps = args.check_faer and (not faer or faer["failed"] or faer["unchecked"])
    shadow_gaps = any(module.get("instrumentation_gaps") or "error" in module
                      for module in result.get("shadow", {}).get("instrumentation", {}).values())
    baseline = result.get("unit_test_baseline", {})
    unit_shadow_gaps = any(module.get("instrumentation_gaps") or "error" in module
                           for module in baseline.get("shadow_instrumentation", {}).values())
    workspace_gaps = result.get("workspace_inventory", {}).get("sites_outside_oracle_build")
    return int(bool(shadow_gaps or workspace_gaps or unreached or regimes or branches or unbound or failed or skipped
                    or baseline_failures or result.get("unit_test_baseline", {}).get("unavailable_profiles")
                    or unit_shadow_gaps or baseline.get("shadow_review_leads")
                    or baseline.get("unreached_sites") or baseline.get("branch_gaps")
                    or baseline.get("build_exit_code")
                    or faer_gaps or result.get("shadow", {}).get("findings")))


if __name__ == "__main__":
    sys.exit(main())
