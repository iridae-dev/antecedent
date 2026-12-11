#!/usr/bin/env python3
"""The measurement gate's groups: which records each measures, which owe a run,
and running them in parallel on this machine.

`assurance/measurement/measurement_groups.toml` lists the groups, in gate order, and the test binary
and exact tests each runs. `assurance/measurement/measurement_runner.py` measures a (group, grid
point) task, with its inline 2000-replicate recheck, through the shared evidence
runner, and writes the record logs in `target/measurement-records/` that
`scripts/collect_coverage_records.py` reads.

Which records are not current is decided by `assurance/measurement/measurement_status.py`
(the only status computation); this module maps those records to groups.

    python3 assurance/measurement/measurement_groups.py plan [--all]          # what would run
    python3 assurance/measurement/measurement_groups.py plan --owed           # exactly the owed list, nothing alongside
    python3 assurance/measurement/measurement_groups.py pilot [--all] [--jobs N]
    python3 assurance/measurement/measurement_groups.py plan [--all]          # pilot-based projection
    python3 assurance/measurement/measurement_groups.py preflight [--owed] [--jobs N]  # smoke, end to end
    python3 assurance/measurement/measurement_groups.py run [--all] [--jobs N]

A coverage group that emits records is measured at every point of the
sample-size grid (`ANTECEDENT_MEASUREMENT_GRID_POINT`); each (group, grid point)
pair is its own parallel job, selected in the gate with
`ANTECEDENT_MEASUREMENT_GRID_POINTS=<k>`, so the three points of a long group
run side by side instead of one after another.

Each job's `map_replicates` gets `floor(cores / jobs)` worker threads (at least one)
(`ANTECEDENT_MEASUREMENT_THREADS`), so `--jobs` jobs share the machine instead
of each taking all of it; the default is one job per core, one thread each.
The gate's recheck extends a first run (it computes only the replicates the
first run did not), so the plan books it at `(RECHECK_NSIM - NSIM) / NSIM` of the
first run, weighted by the share of each suite's grid points the last measurement
rechecked. A protocol that registers a look between the two (`interim_nsim`) splits
that extension: every rechecked point pays `(interim - NSIM) / NSIM`, and only a point
still outside its tolerance there pays `(RECHECK_NSIM - interim) / NSIM` more; the
recheck rate (`recheck_rates`) states the share of the whole extension that results.

`assurance/measurement.sh` is the one command a developer runs: it
refuses a dirty tree, runs `run`, collects the records and prints the
calibration status.

The default selection and --owed consume the same status items. Missing-only
checks for the expected type of evidence without considering input drift.

Before anything builds, the owed selection must close every owed item (`owed_closure`):
each study, record, interval route, allocated slot and ledger row names a selected group
and, where it is known, the record id that group must emit. `plan` and `run` exit 1 listing
any item no selected group can be shown to close. `preflight` (also `pilot`) optionally
smoke-runs selected groups with the publication trace on and checks the results end to end
(`preflight_problems`). Formal earning checks the publication and the measured result of
each group directly. A run that stops part way resumes: a run of the same commit,
decision context and replicate counts keeps the jobs that finished and passed
(`completed_tasks`) and schedules only the rest; any other run's logs are archived first.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

# scripts/_paths.py holds the import path of the tooling; find it, then import it.
_assurance_sys.path.insert(
    0,
    str(next(p for p in _assurance_path(__file__).resolve().parents if (p / "scripts" / "_paths.py").is_file()) / "scripts"),
)
import _paths  # noqa: E402, F401


import argparse
import fnmatch
import math
import os
import re
import shutil
import subprocess  # noqa: F401  (tests patch measurement_groups.subprocess)
import sys
import threading
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from _repo import REPO_ROOT as ROOT
from _repo import ensure_scripts_on_path, load_toml, strict_git_dirty, strict_git_head

import measurement_decision as _decision

LOG_DIR = ROOT / "target" / "measurement-records"
ARCHIVE_DIR = ROOT / "target" / "measurement-archives"
CONSOLE_DIR = ROOT / "target" / "measurement-console"
REGISTRY = ROOT / "assurance" / "measurement" / "records.toml"
GATE_REGISTRY = ROOT / "assurance" / "measurement" / "measurement_gates.toml"
# Wall-clock seconds of each (group, grid point) task from earlier local runs:
# Label, scoring seconds (empty after recovery), exit, SHA, worker threads, replicates.
# Older rows have no threads column and are read as whole-machine runs.
TIMINGS = ROOT / "target" / "measurement-timings.tsv"
PILOT_TIMINGS = ROOT / "target" / "measurement-pilot-timings.tsv"
# Optional per-task duration estimates, `label<TAB>seconds` rows (assurance/measurement/measurement_estimates.py
# writes them): they order and size the work of a run that has no measured or pilot timing, and
# are never evidence of anything. Named by `--estimates` or this variable; no file is read by default.
ESTIMATES_ENV = "ANTECEDENT_MEASUREMENT_ESTIMATES"
PILOT_LOG_DIR = ROOT / "target" / "measurement-pilot-records"
PILOT_NSIM = 8
CORES = os.cpu_count() or 1
# The harness default (DEFAULT_N_SIM / RECHECK_N_SIM in
# crates/antecedent/tests/common/measurement.rs), unless the gate is told otherwise.
# The registry is the protocol's look table: the first look and the recheck look are its
# first and third entries, as in the Rust harness.
FIRST_NSIM = int(
    os.environ.get(
        "ANTECEDENT_MEASUREMENT_NSIM", _decision.LOOKS[0]["planned_replicates"]
    )
)
RECHECK_NSIM = int(
    os.environ.get(
        "ANTECEDENT_MEASUREMENT_RECHECK_NSIM", _decision.LOOKS[2]["planned_replicates"]
    )
)


def interim_nsim(context: str | None = None) -> int:
    """The registered look between the first pass and the final recheck under the frozen
    family's protocol, or 0 when it registers none or no family is frozen yet (no manifest on
    disk). An unreadable or invalid context or manifest refuses: it never reads as "no look".

    `context` is the decision context JSON a run carries; without it the tree's frozen
    manifest decides. A protocol registers at most one such look: the runner extends a job
    through at most one interim look."""
    import json

    import measurement_decision as decision
    import measurement_family as family

    try:
        if context:
            config = json.loads(context)
        else:
            config = family.current_config(ROOT)
        between = decision.interim_looks(config, FIRST_NSIM, RECHECK_NSIM)
    except FileNotFoundError as error:
        # Only the frozen manifest being absent means "no family frozen yet"; a missing tool
        # (git) or any other missing file is a failure.
        if context or Path(error.filename or "") != ROOT / family.MANIFEST_PATH:
            raise SystemExit(
                f"cannot read the registered looks of the decision protocol: {error}"
            ) from error
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as error:
        raise SystemExit(
            f"cannot read the registered looks of the decision protocol: {error}"
        ) from error
    if len(between) > 1:
        raise SystemExit(
            "a protocol may register at most one look between a first pass and its recheck"
        )
    return between[0] if between else 0


# Groups whose 2000-replicate recheck, when it fires, has run for hours on its
# own on an M-series laptop: the recheck of
# point_derivative_bayesian_default_nominal_coverage ran for more than
# 2 h 50 min, and that of
# interventional_distribution_admg_frontdoor_bayesian_nominal_coverage 1419 s
# (recorded merged-tree measurement).
LONG_PATTERNS = (
    "*: ade_bayesian_*",
    "*: point_derivative_bayesian_*",
    "*: point_derivative_order_2_bayesian_*",
    "*: average_derivative_bayesian_*",
    "*: semi_elasticity_*_bayesian_*",
    "*: elasticity_bayesian_*",
    "*: directional_derivative_bayesian_*",
    "*: response_jacobian_bayesian_*",
    "*: interventional_distribution_admg_frontdoor_bayesian_*",
)

# Sample-size grid points of a record-emitting group (`GRID_POINTS` in
# crates/antecedent/tests/common/measurement.rs). Which groups are grid groups is
# the gate's `grid_group`, printed as `grid <index>` lines by its dry run.
GRID_POINTS = (0, 1, 2)


def threads_per_job(jobs: int) -> int:
    """Worker threads each job's `map_replicates` gets (ANTECEDENT_MEASUREMENT_THREADS),
    so `jobs` concurrent jobs share the cores instead of each taking all of them."""
    return max(1, CORES // jobs)


class SimulationBudget:
    """Reserve a job's workers atomically, including widened tail jobs."""

    def __init__(self, workers: int):
        self.workers = workers
        self.available = workers
        self.condition = threading.Condition()

    def acquire(self, workers: int) -> None:
        """Wait until `workers` are free and take them."""
        if not 1 <= workers <= self.workers:
            raise ValueError("job workers must fit the simulation budget")
        with self.condition:
            self.condition.wait_for(lambda: workers <= self.available)
            self.available -= workers

    def release(self, workers: int) -> None:
        with self.condition:
            self.available += workers
            self.condition.notify_all()

    @contextmanager
    def claim(self, workers: int):
        self.acquire(workers)
        try:
            yield
        finally:
            self.release(workers)


@dataclass
class Group:
    index: int  # 1-based position in the gate
    label: str
    long: bool
    grid: bool  # measured over the sample-size grid
    spec: object | None = None  # measurement_runner.GroupSpec: what the group runs
    evidence: str = "coverage"
    claim: str = ""
    required_records: tuple[str, ...] = ()

    @property
    def head(self) -> str:
        return self.label.partition(": ")[0]

    @property
    def test_filter(self) -> str:
        return self.label.partition(": ")[2]

    @property
    def points(self) -> tuple[int | None, ...]:
        """The grid points the gate measures this group at (`None`: run once)."""
        return GRID_POINTS if self.grid else (None,)

    @property
    def safe(self) -> str:
        """The log name the gate derives (`tr ' /:' '___'`)."""
        return self.label.translate(str.maketrans(" /:", "___"))


def is_long(label: str) -> bool:
    return any(fnmatch.fnmatchcase(label, p) for p in LONG_PATTERNS)


def gate_groups() -> list[Group]:
    """The gate's groups, in gate order, from `assurance/measurement/measurement_groups.toml`."""
    from measurement_runner import load_groups

    groups = [
        Group(
            spec.index,
            spec.label,
            is_long(spec.label),
            spec.grid,
            spec,
            required_records=tuple(assay for _, _, assay in spec.assays),
        )
        for spec in load_groups(ROOT)
    ]
    obligations = load_toml(ROOT / "assurance/measurement/measurement_obligations.toml")
    by_label = {group.label: group for group in groups}
    assigned = set()

    def assign(label: str, evidence: str, claim: str = "") -> None:
        if label not in by_label or label in assigned:
            raise ValueError(f"unknown or repeated measurement obligation: {label}")
        assigned.add(label)
        by_label[label].evidence = evidence
        by_label[label].claim = claim

    for kind in ("gate", "prospective"):
        for label in obligations[kind]:
            assign(label, kind)
    for claim, labels in obligations["claims"].items():
        for label in labels:
            assign(label, "coverage", claim)
    for label, record_ids in obligations.get("required_records", {}).items():
        group = by_label[label]
        if group.evidence != "coverage" or not record_ids:
            raise ValueError(f"invalid required coverage records for {label}")
        group.required_records = tuple(
            dict.fromkeys((*group.required_records, *record_ids))
        )
    if not groups:
        raise SystemExit(
            "assurance/measurement/measurement_groups.toml lists no measurement group"
        )
    return groups


def measures(head: str, test_filter: str, rec: dict) -> bool:
    """Does the gate group `<head>: <test_filter>` (or whole file `<head>`) run `rec`'s test?"""
    path, _, fn = str(rec["test"]).rpartition("::")
    stem = Path(path).stem
    owner = path.split("/")[1] if path.startswith("crates/") else ""
    if not test_filter:  # the group runs every test in the file
        return head == stem
    # A cargo filter matches by substring unless --exact: a superset.
    # The gate labels its sampled transport integration suite by package (the
    # same convention as lib tests), while its records name the integration file.
    package_suite = (
        head == "antecedent-estimate" and stem == "counterfactual_transport_sampled"
    )
    same_file = head == stem or (head == owner and "/src/" in path) or package_suite
    return same_file and test_filter in fn


@dataclass(frozen=True)
class CalibrationTest:
    selector: tuple[str, str, str]
    features: tuple[str, ...]
    ignored: bool


@cache
def _macro_test(path: Path, function: str) -> bool | None:
    """Recognize the single-arm, first-argument generators in measurement targets.

    A supported expansion is one test item or a call forwarding the captured
    identifier as the first argument to another generator. Nested calls,
    conditional definitions and unmatched templates require an explicit test.
    """
    import test_evidence as evidence

    masked, items = evidence.rust_items(path)
    source = masked.skeleton
    pattern = re.compile(
        rf"(?<![:\w])([A-Za-z_]\w*)!\s*\(\s*{re.escape(function)}\s*(?:,|\))"
    )
    tokens = re.compile(r"[{}\[\]()]")
    cursor = depth = 0
    calls = []
    for match in pattern.finditer(source):
        for token in tokens.finditer(source, cursor, match.start()):
            depth += 1 if token[0] in "{[(" else -1
        cursor = match.start()
        if depth == 0:
            calls.append(match)
    if len(calls) != 1 or evidence._attrs_before(source, masked.code, calls[0].start()):
        return None
    call = calls[0]
    macros = [
        item for item in items if item.kind == "macro" and item.start < call.start()
    ]
    visited = set()
    name = call[1]
    while name not in visited:
        visited.add(name)
        candidates = [item for item in macros if item.name == name]
        if len(candidates) != 1:
            return None
        item = candidates[0]
        depth = sum(
            1 if token[0] in "{[(" else -1
            for token in tokens.finditer(source, 0, item.start)
        )
        if depth or evidence._attrs_before(source, masked.code, item.start):
            return None
        lo, hi = item.body
        rule = re.match(
            r"macro_rules!\s*\w+\s*\{\s*\(\s*\$(\w+)\s*:\s*ident\b", source[lo:hi]
        )
        if not rule:
            return None
        end = evidence._match_bracket(source, source.index("(", lo, lo + rule.end()))
        expansion = re.match(r"\s*=>\s*\{", source[end + 1 : hi])
        if not expansion:
            return None
        start = end + expansion.end()
        stop = evidence._match_bracket(source, start)
        if not re.fullmatch(r"\s*;?\s*\}", source[stop + 1 : hi]):
            return None
        capture = re.escape(rule[1])
        if forward := re.fullmatch(
            rf"\s*(\w+)!\s*\(\s*\${capture}\s*,.*\)\s*;\s*",
            source[start + 1 : stop],
            re.DOTALL,
        ):
            name = forward[1]
            continue
        definition = re.search(
            rf"\bfn\s+\${capture}\s*\(\s*\)\s*\{{", source[start + 1 : stop]
        )
        if not definition:
            return None
        offset = start + 1 + definition.start()
        attrs = evidence._attrs_before(source, masked.code, offset)
        body_end = evidence._match_bracket(source, start + definition.end())
        if (
            source[body_end + 1 : stop].strip()
            or not re.fullmatch(r"(?:\s*#\[[^\]]+\])*\s*", source[start + 1 : offset])
            or "#[test]" not in attrs
            or evidence._disabling_cfg(attrs)
        ):
            return None
        return any(attr.startswith("#[ignore") for attr in attrs)
    return None


@cache
def calibration_test(test: str, root: Path = ROOT) -> CalibrationTest | None:
    """Resolve an exact test declaration and the build that makes it runnable."""
    import test_evidence

    source, separator, function = test.rpartition("::")
    if not separator or not source.startswith("crates/") or not source.endswith(".rs"):
        return None
    path = (root / source).resolve()
    if not path.is_relative_to((root / "crates").resolve()) or not path.is_file():
        return None
    target = test_evidence.target_root(path)
    if target is None:
        return None
    root_file, package, args = target
    if args[0] not in ("--lib", "--test"):
        return None
    features = (
        set(args[args.index("--features") + 1].split(","))
        if "--features" in args
        else set()
    )
    masked, items = test_evidence.rust_items(path)
    if any(item.kind == "fn" and item.name == function for item in items):
        problems = test_evidence.rust_test_declaration_problems(
            path, function, features=True
        )
        ignored = f"fn {function} is #[ignore]d"
        if any(problem != ignored for problem in problems):
            return None
        try:
            full = test_evidence.libtest_name(path, function, root_file)
        except ValueError:
            return None
        features.update(test_evidence.rust_test_features(path, function))
        is_ignored = ignored in problems
    else:
        from measurement_source_groups import (
            case_table_test_attrs,
            declared_macro_test_attrs,
        )

        if (
            args[0] != "--test"
            or root_file.resolve() != path
            or test_evidence._file_cfg_disabled(masked, features=True)
        ):
            return None
        case_attrs = case_table_test_attrs(path).get(function)
        # A test its measurement doc declares on a macro call or a `name =>` arm: the same
        # declaration the source groups run it by.
        declared_attrs = (
            declared_macro_test_attrs(path).get(function) if case_attrs is None else None
        )
        if case_attrs is not None or declared_attrs is not None:
            attrs = case_attrs if case_attrs is not None else declared_attrs
            if test_evidence._disabling_cfg(attrs, features=True):
                return None
            features.update(
                feature for attr in attrs for feature in test_evidence._cfg_features(attr)
            )
            is_ignored = case_attrs is not None or "#[ignore]" in attrs
        elif (is_ignored := _macro_test(path, function)) is None:
            return None
        full = function
        features.update(
            feature
            for attr in test_evidence.rust_file_attrs(masked)
            if test_evidence._FEATURE_ONLY_CFG.fullmatch(re.sub(r"\s+", "", attr))
            for feature in test_evidence._cfg_features(attr)
        )
    return CalibrationTest(
        (package, "lib" if args[0] == "--lib" else args[1], full),
        tuple(sorted(features)),
        is_ignored,
    )


def measurement_selector(test: str) -> tuple[str, str, str] | None:
    """Resolve a record's Rust declaration to its exact Cargo and libtest selector."""
    definition = calibration_test(test)
    return definition.selector if definition else None


def measures_current_protocol(group: Group, record: dict) -> bool:
    """Normal measurements target checked selectors; historical replay uses labels."""
    if spec := group.spec:
        selector = measurement_selector(record["test"])
        if (
            selector is None
            or selector[:2] != (spec.package, spec.target)
            or (spec.tests is not None and selector[2] not in spec.tests)
        ):
            return False
        if spec.assays:
            from collect_coverage_records import measurement_product

            return any(
                record.get("id") == assay
                and measurement_product(record) == product
                and record.get("result_unit") == owner.split(":", 1)
                for owner, product, assay in spec.assays
            )
    elif not measures(group.head, group.test_filter, record):
        return False
    if group.head == "evidence_synthesis_measurement" and group.test_filter.startswith(
        "pooled_random_effects_"
    ):
        return (
            record.get("interval_method") == "independent_gaussian_study_t"
            and record.get("role") == "conservative_point"
        )
    if group.head == "sample_split_weighted_effect_measurement":
        marker = "discovery_fraction_0_75.conflict_resolution_treatment_invariant.variance_hc3"
        return (
            str(record.get("functional", ""))
            == "weighted_population_total_effect." + marker
            and record.get("se_kind") == "hc3_sampling_weighted"
            and record.get("interval_method") == "student_t_sandwich_effective_n"
            and str(record.get("id", "")).endswith("." + marker.replace(".", "_"))
        )
    if (
        group.head == "discovered_transport_measurement"
        and group.test_filter
        == "discovered_pag_transport_contrast_complete_procedure_coverage"
    ):
        # The producer reports the bounded-outcome confidence set over the declared joint
        # pretreatment standardization; its earlier percentile-only construction is retired.
        marker = "declared_selection_joint_pretreatment_standardization_bounded_outcome_confidence_set"
        return (
            str(record.get("functional", "")).endswith(
                ".declared_selection_joint_pretreatment_standardization.bounded_outcome_confidence_set"
            )
            and str(record.get("id", "")).endswith("_" + marker)
            and record.get("interval_method")
            == "percentile_bootstrap_or_logical_support"
        )
    if group.head == "sample_split_parent_set_effect_measurement":
        return ".discovery_fraction_0_75" in str(record.get("functional", ""))
    protocol = current_group_protocol(group)
    if protocol:
        if protocol not in str(record.get("functional", "")):
            return False
        if protocol == "reference=cluster_df":
            return record.get("interval_method") == "student_analytic"
        if protocol == "interval_variance=heteroskedastic_arm_linear_training_hc3":
            return (
                record.get("interval_method") == "population_linear_atc_hc3"
                and record.get("se_kind") == "population_linear_heteroskedastic_hc3"
                and str(record.get("functional", "")).startswith("untreated.mean+")
            )
        if protocol == "interval_variance=homoskedastic_gaussian_arm_linear_population":
            return (
                record.get("interval_method") == "population_linear_aipw_score"
                and record.get("se_kind") == "population_linear_homoskedastic"
                and "point_correction=arm_linear_projection"
                in str(record.get("functional", ""))
            )
        if protocol == "weighting=balanced_linear_hc3":
            if group.test_filter == "weighted_ipw_hajek_interval":
                return (
                    record.get("interval_method") == "balanced_population_linear_score"
                    and record.get("se_kind") == "population_linear_homoskedastic"
                    and "interval_variance=homoskedastic_gaussian_arm_linear_population"
                    in str(record.get("functional", ""))
                )
            return record.get("interval_method") == "balanced_population_score"
        if protocol in {
            "matching=population_linear",
            "stratification=regression_linear_hc3",
        }:
            return str(record.get("id", "")).endswith("." + protocol.partition("=")[2])
    return True


def current_group_protocol(group: Group) -> str | None:
    """Construction identity required before old test names count as measured."""
    if group.head == "weighted_interval_measurement":
        return {
            "weighted_aipw_cluster_dml_interval": "reference=cluster_df",
            "weighted_dml_cluster_interval": "reference=cluster_df",
            "weighted_dr_learner_cluster_interval": "reference=cluster_df",
            "weighted_aipw_atc_interval": "interval_variance=heteroskedastic_arm_linear_training_hc3",
            "weighted_aipw_population_linear_interval": "interval_variance=homoskedastic_gaussian_arm_linear_population",
            "weighted_dml_aipw_population_linear_interval": "interval_variance=homoskedastic_gaussian_arm_linear_population",
            "weighted_dr_learner_population_linear_interval": "interval_variance=homoskedastic_gaussian_arm_linear_population",
            "weighted_matching_interval": "matching=population_linear",
            "weighted_distance_matching_interval": "matching=population_linear",
            "weighted_stratification_interval": "stratification=regression_linear_hc3",
            "weighted_ipw_hajek_interval": "weighting=balanced_linear_hc3",
            "weighted_ipw_hajek_cluster_interval": "weighting=balanced_linear_hc3",
        }.get(group.test_filter)
    if (
        group.head == "knn_matching_measurement"
        and group.test_filter == "knn_matching_interval_ci_coverage"
    ):
        return "population_linear"
    return None


@cache
def _workspace_packages(root: Path) -> tuple[tuple[str, Path], ...]:
    """Actual Cargo member names and directories, including member globs."""
    workspace = load_toml(root / "Cargo.toml")["workspace"]
    excluded = {
        path for pattern in workspace.get("exclude", []) for path in root.glob(pattern)
    }
    members = {
        path for pattern in workspace["members"] for path in root.glob(pattern)
    } - excluded
    packages = []
    for member in sorted(members):
        manifest = load_toml(member / "Cargo.toml")
        if "package" in manifest:
            packages.append((manifest["package"]["name"], member))
    return tuple(packages)


@cache
def _suite_owner(root: Path, head: str) -> str | None:
    owners = []
    for package, member in _workspace_packages(root):
        manifest = load_toml(member / "Cargo.toml")
        explicit = any(
            test.get("name") == head
            and (member / test.get("path", f"tests/{head}.rs")).is_file()
            for test in manifest.get("test", [])
        )
        automatic = manifest["package"].get("autotests", True) and any(
            path.is_file()
            for path in (
                member / "tests" / f"{head}.rs",
                member / "tests" / head / "main.rs",
            )
        )
        if explicit or automatic:
            owners.append(package)
    if len(owners) > 1:
        raise SystemExit(
            f"ambiguous measurement test target {head!r}: {', '.join(owners)}"
        )
    return owners[0] if owners else None


@cache
def _suite_features(root: Path, package: str, suite: str) -> tuple[str, ...]:
    """The Cargo features a test target declares as required, in manifest order."""
    for name, member in _workspace_packages(root):
        if name != package:
            continue
        manifest = load_toml(member / "Cargo.toml")
        for test in manifest.get("test", []):
            if test.get("name") == suite:
                return tuple(test.get("required-features", []))
    return ()


@dataclass
class Selection:
    groups: list[Group]
    owed_records: int
    reasons: dict[int, str]  # group index -> why it runs
    # Owed item id -> the (selected group label, record id it must emit) pairs that close it;
    # a record id of None: any record of that group closes it (`owed_closure`).
    closure: dict[str, list[tuple[str, str | None]]] = field(default_factory=dict)
    # Owed items no selected group can be shown to close, each with why.
    unclosed: list[str] = field(default_factory=list)
    # Whether the selection is the whole owed list (no --only or --group narrowing it).
    complete: bool = False


def group_items(
    groups: list[Group], records: list[dict], *, missing_only: bool = False
) -> list[dict]:
    """Each required study needs its own evidence, even if its route has a measured sibling."""
    import gate_carry

    by_head = defaultdict(list)
    by_target = defaultdict(list)
    for record in records:
        if selector := measurement_selector(record["test"]):
            by_target[selector[:2]].append(record)
        path = record["test"].partition("::")[0]
        stem = Path(path).stem
        by_head[stem].append(record)
        if path.startswith("crates/") and "/src/" in path:
            by_head[path.split("/")[1]].append(record)
        elif stem == "counterfactual_transport_sampled":
            by_head["antecedent-estimate"].append(record)

    ledger = gate_carry.gate_rows(GATE_REGISTRY)
    items = []
    for group in groups:
        if group.evidence == "prospective":
            continue
        if group.evidence == "gate":
            rows = gate_carry.rows_of(group.safe, group.points, ledger)
            protocol = current_group_protocol(group)
            if not all(
                row
                and row.get("passed", 0) > 0
                and (protocol is None or row.get("protocol") == protocol)
                for row in rows
            ):
                reason, detail = (
                    "missing_gate",
                    "missing passing receipt for the required protocol",
                )
            elif missing_only:
                continue
            else:
                carried, detail = gate_carry.group_carried(rows)
                if carried:
                    continue
                reason = "stale_gate"
        else:
            candidates = (
                by_target[group.spec.package, group.spec.target]
                if group.spec
                else by_head[group.head]
            )
            matches = (r for r in candidates if measures_current_protocol(group, r))
            reason = "no_record"
            if group.required_records:
                missing = set(group.required_records).difference(
                    r["id"] for r in matches
                )
                if not missing:
                    continue
                detail = "missing coverage: " + ", ".join(sorted(missing))
            elif next(matches, None) is None:
                detail = "no coverage record for the registered study"
            else:
                continue
        items.append(
            {
                "kind": group.evidence,
                "id": f"{group.evidence}:{group.label}",
                "reason": reason,
                "detail": detail,
                "claim": group.claim,
                "groups": [group.label],
            }
        )
    return items


def select(
    groups: list[Group], everything: bool, missing_only: bool = False
) -> Selection:
    if everything:
        return Selection(groups, 0, {g.index: "--all" for g in groups})
    if not missing_only:
        return select_owed(groups)
    import measurement_status as status

    items = group_items(groups, status.load_records(), missing_only=True)
    by_label = {item["groups"][0]: item["detail"] for item in items}
    chosen = [g for g in groups if g.label in by_label]
    return Selection(chosen, len(items), {g.index: by_label[g.label] for g in chosen})


def route_group_matches(group: Group, spec: tuple[str, str]) -> bool:
    """Does the gate group serve a route's `<test file>: <filter>` group spec? A cargo filter is a substring."""
    head, test_filter = spec
    return group.head == head and (not test_filter or test_filter in group.test_filter)


def only_matches(pattern: str, *names: str) -> bool:
    """`--only` matching: a substring or a glob of any of the names."""
    return any(
        pattern in name or fnmatch.fnmatchcase(name, pattern) for name in names if name
    )


# Owed items that name the gate groups which measure them: an interval route with no record, and an
# open ledger row (a cell owed to measurement, a published statement no measurement covers, a supported
# coordinate with no measured estimator grid) whose groups have produced no record.
GROUPED_KINDS = ("route", "ledger")
# Source-declared record IDs encode the interval method before their nominal level.
POINT_RECORD_ID = re.compile(r"^cov\.(?:[^.]+\.){3}none\.l\d+\.")


def select_owed(groups: list[Group], only: list[str] | None = None) -> Selection:
    """Map status items to runnable groups, optionally filtered by label, claim, route or record."""
    ensure_scripts_on_path()
    import measurement_status as status

    items, _statuses, _counts = status.current_owed()
    direct = {i["groups"][0]: i for i in items if i["kind"] in ("coverage", "gate")}
    owed_ids = {i["id"] for i in items if i["kind"] == "record"}
    records = {}
    if owed_ids:
        records = {
            rec["id"]: rec for rec in status.load_records() if rec["id"] in owed_ids
        }
    owed_by_target = defaultdict(list)
    for rid, record in sorted(records.items()):
        if selector := measurement_selector(record["test"]):
            owed_by_target[selector[:2]].append(rid)
    routed_items = [item for item in items if item["kind"] in GROUPED_KINDS]
    reasons: dict[int, str] = {}
    for group in groups:
        item = direct.get(group.label)
        why = [item["detail"]] if item else []
        candidates = (
            owed_by_target[group.spec.package, group.spec.target]
            if group.spec
            else sorted(owed_ids)
        )
        owing = [
            rid
            for rid in candidates
            if rid in records and measures_current_protocol(group, records[rid])
        ]
        if owing:
            why.append(f"{len(owing)} record(s) owed")
        routed = [
            i
            for i in routed_items
            if any(
                route_group_matches(group, status.split_group(spec))
                for spec in i["groups"]
            )
        ]
        if routed:
            routes = [i for i in routed if i["kind"] == "route"]
            if routes:
                why.append(f"{len(routes)} interval route(s) with no record")
            if len(routes) < len(routed):
                why.append(
                    f"{len(routed) - len(routes)} open ledger row(s) with no record"
                )
        if only:
            names = [group.label, *group.required_records]
            if group.spec:
                names.extend(owner for owner, _, _ in group.spec.assays)
            if item:
                names.extend((item["id"], item["claim"]))
            names += [rid for rid in owing] + [
                str(records[rid].get("test", "")) for rid in owing
            ]
            names += [i["id"] for i in routed]
            if not any(only_matches(pattern, *names) for pattern in only):
                continue
        if why:
            reasons[group.index] = "; ".join(why)
    if only and not reasons:
        raise SystemExit(
            f"--only {only!r} matches no owed measurement group, record or route"
        )
    chosen = [g for g in groups if g.index in reasons]
    closure, unclosed = owed_closure(items, chosen, records)
    return Selection(chosen, len(items), reasons, closure, unclosed, complete=not only)


def owed_closure(
    items: list[dict], chosen: list[Group], records: dict[str, dict]
) -> tuple[dict[str, list[tuple[str, str | None]]], list[str]]:
    """Each owed item with the selected producers that close it, and the items none can.

    * a study (`coverage`, `gate`): its own group, owing its required records;
    * a record not current: the selected groups that measure its test under the current protocol;
    * an interval route with no linked record (`unwired`): the selected groups declaring an assay
      owned by the route's capability unit, each owing that assay (a route can close through a
      record another file's group emits for its unit);
    * an allocated slot: the selected groups whose required records name it;
    * a ledger row: the selected groups it names, any record of which closes it.

    A route closes only through an interval record; the preflight checks that from the smoke
    run's output (`preflight_problems`)."""
    import measurement_status as status

    closure: dict[str, list[tuple[str, str | None]]] = {}
    unclosed: list[str] = []
    by_label = {g.label: g for g in chosen}
    interval_owners: dict[str, list[tuple[str, str]]] = defaultdict(list)
    slots: dict[str, list[str]] = defaultdict(list)
    for group in chosen:
        for record in group.required_records:
            slots[record].append(group.label)
        if group.spec is not None:
            for owner, _, assay in group.spec.assays:
                if not POINT_RECORD_ID.match(assay):
                    interval_owners[owner].append((group.label, assay))
    for item in items:
        kind, ident = item["kind"], item["id"]
        expected: list[tuple[str, str | None]] = []
        why = "no selected group produces it"
        if kind in ("coverage", "gate"):
            label = item["groups"][0]
            if label in by_label:
                required = (
                    by_label[label].required_records if kind == "coverage" else ()
                )
                expected = [(label, rid) for rid in required] or [(label, None)]
            else:
                why = f"its study {label!r} is not selected"
        elif kind == "record":
            record = records.get(ident)
            if record is None:
                why = "its record is not in the registry"
            else:
                expected = [
                    (g.label, ident)
                    for g in chosen
                    if measures_current_protocol(g, record)
                    and (
                        g.spec is None
                        or (selector := measurement_selector(record["test"]))
                        and selector[:2] == (g.spec.package, g.spec.target)
                    )
                ]
        elif kind == "route":
            unit = ident.removeprefix("route:").partition("/")[0]
            expected = interval_owners.get(f"capability:{unit}", []).copy()
            expected += [
                (g.label, None)
                for g in chosen
                if any(
                    route_group_matches(g, status.split_group(spec))
                    for spec in item["groups"]
                )
            ]
            why = f"no selected group declares an assay owned by capability:{unit}" + (
                f" or is one of its groups {item['groups']}" if item["groups"] else ""
            )
        elif kind == "slot":
            expected = [(label, ident) for label in slots.get(ident, ())]
            why = "no selected group's required records name this allocated slot"
        elif kind in GROUPED_KINDS:
            if not item["groups"]:
                why = "it names no gate group"
            else:
                expected = [
                    (g.label, None)
                    for g in chosen
                    if any(
                        route_group_matches(g, status.split_group(spec))
                        for spec in item["groups"]
                    )
                ]
                why = f"none of its groups {item['groups']} is a selected gate group"
        if expected:
            closure[ident] = expected
        else:
            unclosed.append(f"{ident}: {why}")
    return closure, unclosed


def require_closure(selection: Selection) -> bool:
    """Print every owed item the selection cannot close; True when the run may proceed.

    Only the complete owed selection is held to it: a narrowed run measures part of the
    list on purpose, and then the unclosed items are reported, not refused."""
    if not selection.unclosed:
        return True
    head = "FAIL" if selection.complete else "note"
    print(
        f"{head}: {len(selection.unclosed)} owed item(s) no selected producer can be shown to close:",
        file=sys.stderr,
    )
    for line in selection.unclosed:
        print(f"  {line}", file=sys.stderr)
    return not selection.complete


def filter_selection(selection: Selection, patterns: list[str]) -> Selection:
    """Restrict the selected work with full group-label globs; typos fail closed."""
    if not patterns:
        return selection
    for pattern in patterns:
        if not any(
            fnmatch.fnmatchcase(group.label, pattern) for group in selection.groups
        ):
            raise SystemExit(f"--group {pattern!r} matches no selected group")
    chosen = [
        group
        for group in selection.groups
        if any(fnmatch.fnmatchcase(group.label, pattern) for pattern in patterns)
    ]
    labels = {g.label for g in chosen}
    closure = {}
    for ident, pairs in selection.closure.items():
        selected = [pair for pair in pairs if pair[0] in labels]
        if selected:
            closure[ident] = pairs if ident.startswith("route:") else selected
    return Selection(
        chosen,
        selection.owed_records,
        {g.index: selection.reasons[g.index] for g in chosen},
        {ident: pairs for ident, pairs in closure.items() if pairs},
        selection.unclosed,
        complete=False,
    )


# --------------------------------------------------------------------------
# Duration estimates.
# --------------------------------------------------------------------------


def pilot_timings() -> dict[str, float]:
    """Per-task first-pass machine seconds projected from a smoke pilot at HEAD.

    The pilot exercises the real estimator and grid point with fewer replicates.
    Its output is never coverage evidence. The projection is approximate because
    fixed process startup and replicate-dependent convergence are not linear.
    """
    out: dict[str, float] = {}
    if not PILOT_TIMINGS.is_file():
        return out
    sha = strict_git_head(ROOT)
    for line in PILOT_TIMINGS.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) != 7 or parts[3] != sha or parts[2] != "0":
            continue
        try:
            elapsed, threads, replicates, test_seconds = (
                float(parts[1]),
                int(parts[4]),
                int(parts[5]),
                float(parts[6]),
            )
        except ValueError:
            continue
        if (
            elapsed > 0
            and 0 <= test_seconds <= elapsed
            and threads > 0
            and replicates == PILOT_NSIM
        ):
            # Scale the test's replicate work, but pay Cargo/gate startup only
            # once. The old projection multiplied the startup of ~1,100 jobs
            # by 50 and substantially overstated their full-pass cost.
            projected = test_seconds * FIRST_NSIM / replicates + elapsed - test_seconds
            out[parts[0]] = projected * min(threads, CORES) / CORES
    return out


def task_label(group: Group, point: int | None) -> str:
    return group.label if point is None else f"{group.label} [grid point {point}]"


def estimate(group: Group, timings: dict[str, float]) -> tuple[float | None, str]:
    """Machine-seconds over every grid point, first run only, and where the
    number comes from (None when there is no data)."""
    labels = [task_label(group, point) for point in group.points]
    if all(label in timings for label in labels):
        return sum(timings[label] for label in labels), "pilot at HEAD"
    # Historical whole-suite wall times were measured while many suites shared
    # the same CPU. Treating each as exclusive machine time inflated the old
    # full-pass forecast to 28 hours. There is no defensible per-group estimate
    # until the exact group and grid point have a pilot timing at this commit.
    return None, "no pilot timing"


def recheck_rates() -> dict[str, float]:
    """Share of the full first-to-final extension each suite's grid points are expected to
    run, by test file stem, from the last measurement's registry. A suite with no record
    has rate 0.

    A point whose registry entry scored more than FIRST_NSIM replicates was rechecked
    (skips only lower a count below its planned look). With an interim look, a point that
    scored more than the midpoint of the interim and final looks ran the final extension
    too; one below it was decided at the interim look and paid only that part. The
    shares are weighted by the cost of each part, so `rate * (RECHECK_NSIM - FIRST_NSIM) /
    FIRST_NSIM` is the expected recheck cost in first runs."""
    if not REGISTRY.is_file():
        return {}
    interim = interim_nsim()
    final_from = (interim + RECHECK_NSIM) / 2 if interim else FIRST_NSIM
    counts: dict[str, list[int]] = {}
    for rec in load_toml(REGISTRY).get("record", []):
        stem = Path(str(rec["test"]).rpartition("::")[0]).stem
        tally = counts.setdefault(stem, [0, 0, 0])
        for point in rec.get("grid", []):
            replicates = int(point["replicates"])
            tally[2] += 1
            tally[0] += int(replicates > FIRST_NSIM)
            tally[1] += int(replicates > final_from)
    span = RECHECK_NSIM - FIRST_NSIM
    out = {}
    for stem, (rechecked, final, total) in counts.items():
        if not total:
            continue
        if interim and span > 0:
            out[stem] = (
                rechecked * (interim - FIRST_NSIM) + final * (RECHECK_NSIM - interim)
            ) / (span * total)
        else:
            out[stem] = rechecked / total
    return out


def _clock(seconds: float) -> str:
    seconds = round(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{secs:02d}s"


def print_plan(selection: Selection, groups: list[Group], jobs: int) -> None:
    timings = pilot_timings()
    rates = recheck_rates()
    threads = threads_per_job(jobs)
    known: list[float] = []
    recheck_extra = 0.0
    longest_task = 0.0
    unknown = 0
    if selection.owed_records:
        print(f"owed measurement items: {selection.owed_records}")
    print(
        f"groups to run: {len(selection.groups)} of {len(groups)} "
        f"(parallel jobs: {jobs}, worker threads per job: {threads}, cores: {CORES}; first-pass replicates: {FIRST_NSIM})"
    )
    # A recheck extends the first run from FIRST_NSIM to RECHECK_NSIM replicates,
    # so it costs (RECHECK_NSIM - FIRST_NSIM) / FIRST_NSIM of the first run.
    recheck_factor = (
        (RECHECK_NSIM - FIRST_NSIM) / FIRST_NSIM if FIRST_NSIM < 2000 else 0.0
    )
    interim = interim_nsim()
    for g in selection.groups:
        seconds, source = estimate(g, timings)
        if seconds is None:
            unknown += 1
            shown = "estimate: no data"
        else:
            known.append(seconds)
            recheck_extra += seconds * rates.get(g.head, 0.0) * recheck_factor
            longest_task = max(
                longest_task, *(timings[task_label(g, p)] for p in g.points)
            )
            shown = f"~{_clock(seconds)} ({source})"
        long_note = "; its recheck, if it fires, can take hours" if g.long else ""
        print(
            f"  group {g.index}: {g.label}  [{selection.reasons[g.index]}; {shown}{long_note}]"
        )
    if not selection.groups:
        return
    if unknown:
        print(
            f"No full-pass duration estimate: {unknown} group(s) lack a pilot at HEAD. "
            "Run `bash assurance/measurement.sh --pilot` before budgeting the measurement."
        )
        return
    # Estimates are machine-seconds (the whole machine on one task). Each job
    # gets `threads` of the CORES cores (ANTECEDENT_MEASUREMENT_THREADS), so
    # the parallel phase takes about the total work, and no schedule beats the
    # longest single task at its thread budget: wall ~ max(total, longest).
    work = sum(known)
    longest_wall = longest_task * CORES / threads
    print(
        f"rough first-pass projection: about {_clock(work)} of machine time for the {len(known)} group(s) with "
        f"timing data, first runs only"
        + (f"; {unknown} group(s) have none" if unknown else "")
        + "."
    )
    print(
        f"expected recheck overhead: about {_clock(recheck_extra)} more (each suite's share of "
        f"grid points rechecked in the last measurement, from {REGISTRY.relative_to(ROOT)}, "
        f"times {recheck_factor:g}x its first run: a recheck extends {FIRST_NSIM} to "
        + (
            f"{interim} replicates and, if still outside tolerance there, to "
            if interim
            else ""
        )
        + f"{RECHECK_NSIM} replicates instead of restarting)."
    )
    print(
        f"wall-clock projection: about {_clock(max(work + recheck_extra, longest_wall))}: total work "
        f"spread over {CORES} cores by {jobs} job(s) of {threads} thread(s), bounded below by "
        f"the longest single task at {threads} thread(s) (~{_clock(longest_wall)} before its "
        f"recheck, {1 + recheck_factor:g}x that if it fires)."
    )
    if any(g.long for g in selection.groups):
        print(
            "This is a projection, not a measured full-pass duration. Run "
            "`bash assurance/measurement.sh --pilot` for timings of the "
            "selected groups on this commit; old loaded-machine suite times "
            "can greatly overstate the duration. Rechecks and convergence "
            "can still vary from the pilot."
        )


# --------------------------------------------------------------------------
# Running.
# --------------------------------------------------------------------------


# Groups whose smoke run passed every end-to-end check, by the commit they ran at
# (`preflight_problems`). These results are for diagnosis and planning.
PREFLIGHT = ROOT / "target" / "measurement-preflight.json"


def preflight_passed(sha: str) -> set[str]:
    """Labels of the groups whose preflight passed at `sha`; none from another commit."""
    import json

    try:
        receipt = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if (
        not isinstance(receipt, dict)
        or receipt.get("sha") != sha
        or not isinstance(receipt.get("passed"), list)
    ):
        return set()
    return {label for label in receipt["passed"] if isinstance(label, str)}


def record_preflight(sha: str, passed: set[str], failed: set[str]) -> None:
    import json

    keep = preflight_passed(sha) - failed
    PREFLIGHT.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT.write_text(
        json.dumps({"sha": sha, "passed": sorted(keep | passed)}, indent=1) + "\n",
        encoding="utf-8",
    )


def _expected_point(point: int | None) -> int:
    # A one-run group leaves the grid point unset; the harness then measures BASE_GRID_POINT (1).
    return 1 if point is None else point


def preflight_problems(
    selection: Selection, log_dir: Path, results: dict, sha: str
) -> dict[str, list[str]]:
    """Group label -> why its smoke run would fail the formal run or its collection.

    Read from the smoke logs the runner wrote at every point of each group (`None`, the unset
    base case, for a one-run group), with the checks the formal run and the collector apply,
    through their own functions:

    * the runner's verdict, including its source-assay and publication-trace checks;
    * each log's collector problems (a failed or empty test, a missing stamp);
    * every emitted record names the grid point its task ran at;
    * every record the selection's closure expects from the group is emitted at every point;
    * the collector accepts the group's lines (`record_lines` and `merge_grid` in smoke mode,
      with the required records and source assays at `sha`);
    * an owed interval route gets an interval record from one of its producers."""
    import collect_coverage_records as collect
    from measurement_runner import stem_of

    problems: dict[str, list[str]] = defaultdict(list)
    required = collect.required_records_at(sha)
    assays = collect.source_assays(ROOT, sha)
    expected: dict[str, set[str]] = defaultdict(set)
    for pairs in selection.closure.values():
        for label, rid in pairs:
            if rid is not None:
                expected[label].add(rid)
    emitted: dict[str, dict[str, dict]] = defaultdict(dict)
    for group in selection.groups:
        if group.spec is None:
            problems[group.label].append("no runnable definition")
            continue
        logs = []
        for point in group.points:
            where = task_label(group, point)
            result = results.get((group.index, point))
            if result is None:
                problems[group.label].append(f"{where}: did not run")
                continue
            if result["status"] != 0:
                problems[group.label].append(
                    f"{where}: "
                    + "; ".join(result["problems"] or ["failed; see its log"])
                )
            log = log_dir / f"{stem_of(log_dir, group.spec, point, False).name}.log"
            if not log.is_file():
                problems[group.label].append(f"{where}: no log")
                continue
            logs.append(log)
            found, _ = collect.log_problems(log)
            problems[group.label].extend(
                f"{where}: {p}" for p in found if "smoke slice" not in p
            )
            text = log.read_text(encoding="utf-8", errors="replace")
            seen = set()
            try:
                lines = collect.study_record_lines(text)
            except (KeyError, TypeError, ValueError) as error:
                problems[group.label].append(
                    f"{where}: unreadable record line: {error}"
                )
                continue
            for record in lines:
                rid = str(record.get("id"))
                seen.add(rid)
                emitted[group.label][rid] = record
                if record.get("grid_point") != _expected_point(point):
                    problems[group.label].append(
                        f"{where}: {rid} reports grid point {record.get('grid_point')}, "
                        f"not {_expected_point(point)}"
                    )
            if missing := expected[group.label] - seen:
                problems[group.label].append(
                    f"{where}: expected record(s) not emitted: {sorted(missing)}"
                )
        if logs:
            rejected: dict[str, dict] = {}
            try:
                collect.merged_records(
                    logs,
                    smoke=True,
                    required_records=required,
                    assays=assays,
                    rejected=rejected,
                )
            except (SystemExit, ValueError, KeyError, TypeError) as error:
                problems[group.label].append(f"collector refuses its lines: {error}")
            for rejection in rejected.values():
                problems[group.label].append(
                    "collector rejects the group: " + "; ".join(rejection["reasons"])
                )
    checked_labels = {group.label for group in selection.groups}
    for ident, pairs in selection.closure.items():
        if not ident.startswith("route:"):
            continue
        producers = {label for label, _ in pairs}
        if not producers <= checked_labels:
            continue
        records = [
            record
            for label, rid in pairs
            for record in (
                [emitted[label].get(rid)]
                if rid is not None
                else emitted[label].values()
            )
        ]
        if not any(
            r and r.get("interval_method") not in (None, "", "none") for r in records
        ):
            for label in producers:
                problems[label].append(
                    f"{ident}: none of its expected records carries an interval"
                )
    return {label: found for label, found in problems.items() if found}


def pilot(selection: Selection, total: int, jobs: int) -> int:
    """Smoke-run the selected groups at every grid point: their timings, and the preflight.

    A smoke run measures nothing; its logs stay apart from coverage logs. Each finished group
    is checked end to end (`preflight_problems`) and the groups that pass are recorded for
    this commit (`PREFLIGHT`), so a later preflight of the same commit runs only the rest."""
    from measurement_runner import Task, execute

    groups = selection.groups
    if not groups:
        print("nothing to pilot")
        return 0
    sha = strict_git_head(ROOT)
    passed = preflight_passed(sha)
    todo = [group for group in groups if group.label not in passed]
    if len(todo) < len(groups):
        print(
            f"preflight: {len(groups) - len(todo)} group(s) already passed at {sha[:12]}; "
            f"smoke-running the other {len(todo)}"
        )
    if not todo:
        return 0 if require_closure(selection) else 1
    if not passed:
        shutil.rmtree(PILOT_LOG_DIR, ignore_errors=True)
    PILOT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    PILOT_TIMINGS.parent.mkdir(parents=True, exist_ok=True)
    by_index = {g.index: g for g in todo}
    tasks = [
        Task(group.spec, point, 1, PILOT_NSIM)
        for group in todo
        for point in group.points
    ]
    lock = threading.Lock()
    failed: list[str] = []
    finished = 0
    started = time.monotonic()

    def done(task: Task, result: dict) -> None:
        nonlocal finished
        label = task_label(by_index[task.group.index], task.point)
        suffix = "" if task.point is None else f".p{task.point}"
        log = PILOT_LOG_DIR / f"{task.group.safe}{suffix}.log"
        elapsed = result["seconds"]
        test_seconds = sum(
            float(value)
            for value in re.findall(
                r"^test result: ok\..*?finished in ([0-9.]+)s",
                log.read_text(encoding="utf-8") if log.is_file() else "",
                re.MULTILINE,
            )
        )
        # Libtest rounds very short tests to 0.00s. A small positive floor
        # avoids declaring their future 400-replicate work to be exactly zero.
        test_seconds = min(elapsed, max(0.01, test_seconds))
        with lock:
            finished += 1
            if result["status"] != 0:
                failed.append(label)
            with PILOT_TIMINGS.open("a", encoding="utf-8", newline="\n") as timings:
                timings.write(
                    f"{label}\t{elapsed:.2f}\t{result['status']}\t{sha}\t1\t{PILOT_NSIM}"
                    f"\t{test_seconds:.2f}\n"
                )
            print(
                f"[{_clock(time.monotonic() - started)}] pilot {finished}/{len(tasks)}: "
                f"{label}: {_clock(elapsed)} {'ok' if result['status'] == 0 else 'FAILED'}",
                flush=True,
            )

    if not passed:
        PILOT_TIMINGS.write_text("", encoding="utf-8", newline="\n")
    print(
        f"piloting {len(tasks)} grid job(s) with {PILOT_NSIM} smoke replicates; no coverage records"
    )
    results = execute(
        ROOT,
        tasks,
        env=_measurement_env(strip_prefix=True),
        log_dir=PILOT_LOG_DIR,
        jobs=jobs,
        first_nsim=PILOT_NSIM,
        recheck_nsim=PILOT_NSIM + 1,
        smoke=True,
        on_done=done,
        preflight=True,
    )
    if strict_git_head(ROOT) != sha or strict_git_dirty(ROOT):
        PILOT_TIMINGS.unlink(missing_ok=True)
        print("FAIL: HEAD or the working tree changed during the pilot")
        return 1
    checked = Selection(
        todo,
        selection.owed_records,
        selection.reasons,
        selection.closure,
        selection.unclosed,
        complete=selection.complete,
    )
    problems = preflight_problems(checked, PILOT_LOG_DIR, results or {}, sha)
    record_preflight(sha, {g.label for g in todo} - problems.keys(), set(problems))
    closed = require_closure(selection)
    if problems:
        print(
            f"FAIL: {len(problems)} group(s) failed the preflight; see {PILOT_LOG_DIR.relative_to(ROOT)}"
        )
        for label, found in sorted(problems.items()):
            print(f"  {label}")
            for line in found[:10]:
                print(f"    {line}")
        return 1
    if failed:
        print(
            f"FAIL: {len(failed)} pilot job(s) failed; see {PILOT_LOG_DIR.relative_to(ROOT)}"
        )
        return 1
    print_plan(selection, gate_groups(), jobs)
    return 0 if closed else 1


def estimated_durations() -> dict[str, float]:
    """Task label -> estimated seconds from the file named by ANTECEDENT_MEASUREMENT_ESTIMATES
    (`label<TAB>seconds`; blank and `#` lines skipped); empty when the variable is unset.

    The lowest-priority source of `last_durations`: a recorded run or a pilot of the same label
    replaces it. A named file that is missing or malformed is an error, not a silent gate order."""
    named = os.environ.get(ESTIMATES_ENV)
    if not named:
        return {}
    path = Path(named)
    if not path.is_file():
        raise SystemExit(f"{ESTIMATES_ENV}={named}: no such file")
    out: dict[str, float] = {}
    for number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip() or line.startswith("#"):
            continue
        label, _, seconds = line.rpartition("\t")
        try:
            out[label] = float(seconds)
        except ValueError:
            raise SystemExit(f"{named}:{number}: want `label<TAB>seconds`") from None
    return out


def last_durations() -> dict[str, float]:
    """The most recent recorded wall time of each task label (target/measurement-timings.tsv),
    falling back to the latest pilot of the label at any commit, projected to the first pass.

    These order and size the work; they are never a budget claim, so a pilot from an earlier
    commit is close enough where no full run has timed the task."""
    out: dict[str, float] = estimated_durations()
    if PILOT_TIMINGS.is_file():
        for line in PILOT_TIMINGS.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) != 7 or parts[2] != "0":
                continue
            try:
                elapsed, replicates, test_seconds = (
                    float(parts[1]),
                    int(parts[5]),
                    float(parts[6]),
                )
            except ValueError:
                continue
            if replicates == PILOT_NSIM and 0 <= test_seconds <= elapsed:
                out[parts[0]] = (
                    test_seconds * FIRST_NSIM / replicates + elapsed - test_seconds
                )
    if not TIMINGS.is_file():
        return out
    for line in TIMINGS.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        try:
            out[parts[0]] = float(parts[1])
        except ValueError:
            continue
    return out


def longest_first(
    tasks: list[tuple[Group, int | None]],
) -> list[tuple[Group, int | None]]:
    """Order tasks by their last recorded duration, longest first (`evidence_capture`);
    tasks with no record keep their gate order after the timed ones."""
    from evidence_capture import longest_first as order

    durations = last_durations()
    return order(tasks, lambda task: durations.get(task_label(*task)))


# Most worker threads a single long task is given (see tail_threads).
MAX_TAIL_THREADS = 4


def tail_threads(
    tasks: list[tuple[Group, int | None]], jobs: int, threads: int
) -> dict[str, int]:
    """Extra worker threads for the tasks that would otherwise set the wall time.

    With `jobs` tasks running at once the run cannot finish before the total recorded work over
    `jobs`; a task whose last single-threaded duration exceeds that share would finish after
    everything else. Such a task gets `ceil(duration / share)` threads (at most
    MAX_TAIL_THREADS), so its replicates spread over cores the short tasks leave idle at the
    tail. Durations come from the last recorded run; untimed tasks keep `threads`."""
    durations = last_durations()
    timed = [
        durations[task_label(g, p)] for g, p in tasks if task_label(g, p) in durations
    ]
    if not timed or jobs <= 1:
        return {}
    share = sum(timed) / jobs
    out: dict[str, int] = {}
    for group, point in tasks:
        label = task_label(group, point)
        seconds = durations.get(label)
        if seconds is not None and seconds > share:
            out[label] = min(
                CORES, max(threads, min(MAX_TAIL_THREADS, math.ceil(seconds / share)))
            )
    return out


def shard_counts(
    tasks: list[tuple[Group, int | None]],
    jobs: int,
    target_seconds: float | None = None,
) -> dict[str, int]:
    """Replicate shards for the tasks that would otherwise set the wall time.

    As for `tail_threads`, a task whose recorded single-threaded duration exceeds the share
    (total work over `jobs`) finishes after everything else; split into `ceil(duration /
    share)` shards (at most `jobs`) it runs on that many cores and the run approaches
    total work over cores (assurance/measurement/measurement_shards.py: the merged result is the one run's).
    A target limits the estimated duration used for that calculation, so a long task
    can checkpoint even in a large queue. Tasks without a duration and `whole` groups
    are not sharded."""
    durations = last_durations()
    timed = [
        durations[task_label(g, p)] for g, p in tasks if task_label(g, p) in durations
    ]
    if not timed or jobs <= 1:
        return {}
    share = sum(timed) / jobs
    if target_seconds is not None:
        share = min(share, target_seconds)
    out: dict[str, int] = {}
    for group, point in tasks:
        label = task_label(group, point)
        seconds = durations.get(label)
        if group.spec is not None and group.spec.whole:
            continue  # pools across its replicates: one process runs it whole
        if seconds is not None and seconds > share:
            out[label] = min(jobs, math.ceil(seconds / share))
    return out


# These measured families can be far slower than their abbreviated pilots:
# temporal anomaly refits, joint panel posterior grids, and MAR cluster replay
# have all taken hours on a single core. Pilots alone must not suppress sharding.
AUTO_SHARD_PATTERNS = (
    "grid_mechanism_design_measurement: anomaly_attribution_temporal_*_frequentist_coverage",
    "temporal_modality_measurement: panel_response_curve_*_bayesian*",
    "graph_imputation_mar_cluster_measurement: graph_imputation_mar_*_cluster_l95",
)
AUTO_SHARD_SECONDS = 1800.0
AUTO_SHARD_LIMIT = 4


def automatic_shard_counts(
    tasks: list[tuple[Group, int | None]], jobs: int
) -> dict[str, int]:
    """Split empirically long jobs, leaving capacity for other pending work."""
    workers = min(CORES, jobs)
    cap = min(AUTO_SHARD_LIMIT, workers if len(tasks) == 1 else workers - 1)
    if cap < 2:
        return {}
    durations = last_durations()
    result = {}
    for group, point in tasks:
        if group.spec is None or group.spec.whole:
            continue
        label = task_label(group, point)
        known_long = any(
            fnmatch.fnmatchcase(group.label, pattern) for pattern in AUTO_SHARD_PATTERNS
        )
        if known_long or durations.get(label, 0.0) >= AUTO_SHARD_SECONDS:
            result[label] = cap
    return result


def archive_logs() -> None:
    """Keep prior evidence and consoles permanently, partitioned by measured SHA.

    Unknown or mixed stamps are retained as such instead of attributed to HEAD.
    Moving directories also preserves incomplete jobs, tallies and failed logs.
    """
    sources = [
        path for path in (LOG_DIR, CONSOLE_DIR) if path.is_dir() and any(path.iterdir())
    ]
    if not sources:
        return
    stamps = set()
    if LOG_DIR.is_dir():
        for log in LOG_DIR.glob("*.log"):
            stamps.update(
                re.findall(
                    r"^measurement-measured-at ([0-9a-f]{40})$",
                    log.read_text(encoding="utf-8"),
                    re.MULTILINE,
                )
            )
    sha = (
        next(iter(stamps)) if len(stamps) == 1 else ("mixed" if stamps else "unstamped")
    )
    destination = (
        ARCHIVE_DIR
        / sha
        / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    )
    destination.mkdir(parents=True)
    for source in sources:
        shutil.move(str(source), str(destination / source.name))
    print(f"archived earlier logs and consoles to {destination}")


def formal_decision_environment(groups: list[Group] | None = None) -> dict[str, str]:
    """Activate only a reviewed complete family, independently of the selected shard.

    Historical gate dry runs, smoke pilots and legacy replay do not call this.
    A caller's inherited config cannot substitute a smaller family or seed domain.
    """
    import measurement_decision as decision
    import measurement_family as family

    if os.environ.get("ANTECEDENT_MEASUREMENT_CONFIRMATION"):
        raise SystemExit(
            "fresh-seed confirmation has no allocated risk in the suite coverage protocol"
        )
    config = family.current_config(ROOT)
    if FIRST_NSIM not in {
        look["planned_replicates"] for look in decision.looks_of(config["id"])
    }:
        raise SystemExit(
            "suite coverage protocol requires a first pass at a registered attempt look "
            f"({', '.join(str(look['planned_replicates']) for look in decision.looks_of(config['id']))})"
        )
    if groups is not None:
        family.validate_measurement_selection(config, [group.label for group in groups])
    return {decision.ENV: decision.canonical_json(config)}


def measurement_source_sha() -> str:
    """Direct runner entry points must obey the same source binding as the wrapper."""
    if strict_git_dirty(ROOT):
        raise SystemExit(
            "formal measurement requires a clean committed source checkout; raw logs are retained"
        )
    return strict_git_head(ROOT)


def _measurement_env(strip_prefix: bool = False) -> dict[str, str]:
    """The caller's environment without the gate's own controls: the runner sets them."""
    return {
        k: v
        for k, v in os.environ.items()
        if not (strip_prefix and k.startswith("ANTECEDENT_MEASUREMENT_"))
        and k
        not in (
            "ANTECEDENT_MEASUREMENT_NSIM",
            "ANTECEDENT_MEASUREMENT_RECHECK_NSIM",
            "ANTECEDENT_MEASUREMENT_DRY_RUN",
            "ANTECEDENT_MEASUREMENT_GRID_POINT",
            "ANTECEDENT_MEASUREMENT_GRID_POINTS",
            "ANTECEDENT_MEASUREMENT_THREADS",
            "ANTECEDENT_MEASUREMENT_REPLICATE_START",
            "ANTECEDENT_MEASUREMENT_PRIOR_TALLIES",
            "ANTECEDENT_MEASUREMENT_TALLY_OUT",
            "ANTECEDENT_MEASUREMENT_LOG_DIR",
            "ANTECEDENT_MEASUREMENT_SMOKE",
            "ANTECEDENT_MEASUREMENT_SHARD",
            "ANTECEDENT_MEASUREMENT_SHA",
            "ANTECEDENT_PARENT_PROTOCOL_VERSION",
            "ANTECEDENT_SYNTHESIS_PROTOCOL_VERSION",
            "ANTECEDENT_WEIGHTED_SPLIT_PROTOCOL",
            "ANTECEDENT_WEIGHTED_CLUSTER_PROTOCOL",
            "ANTECEDENT_MEASUREMENT_DECISION_CONFIG",
            "ANTECEDENT_MEASUREMENT_VALIDATION_DOMAIN",
            "ANTECEDENT_JOINT_RESPONSE_STABLE_CANDIDATE",
        )
    }


# The run whose logs `LOG_DIR` holds: its source commit, decision context, replicate counts
# and the size of `TIMINGS` when it began. A run of the same commit and context resumes it.
RUN_STATE = "run.json"


def start_run_state(sha: str, context: str | None) -> None:
    import json

    offset = TIMINGS.stat().st_size if TIMINGS.is_file() else 0
    (LOG_DIR / RUN_STATE).write_text(
        json.dumps(
            {
                "sha": sha,
                "decision_context": context,
                "first_nsim": FIRST_NSIM,
                "recheck_nsim": RECHECK_NSIM,
                "timings_offset": offset,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def resumable_run(sha: str, context: str | None) -> dict | None:
    """The interrupted or partial run in `LOG_DIR` this run continues, if it ran this very
    commit under this decision context and replicate counts; else None (its logs are archived)."""
    import json

    try:
        state = json.loads((LOG_DIR / RUN_STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(state, dict)
        or state.get("sha") != sha
        or state.get("decision_context") != context
        or state.get("first_nsim") != FIRST_NSIM
        or state.get("recheck_nsim") != RECHECK_NSIM
        or type(state.get("timings_offset")) is not int
    ):
        return None
    return state


def completed_tasks(groups: list[Group], state: dict) -> set[tuple[int, int | None]]:
    """The (group, point) jobs of the run `state` describes that finished and passed: the runner
    appended a passing verdict at its commit, and the job's logs are stamped with that commit
    and decision context, with their coverage beside them and any requested recheck done."""
    from measurement_runner import coverage_path, stem_of

    if not TIMINGS.is_file():
        return set()
    with TIMINGS.open("rb") as timings:
        timings.seek(state["timings_offset"])
        rows = [
            line.decode("utf-8", "replace").rstrip("\n").split("\t") for line in timings
        ]
    verdict = {
        row[0]: row[2] == "0"
        for row in rows
        if len(row) >= 4 and row[3] == state["sha"]
    }
    stamp = f"measurement-measured-at {state['sha']}"
    context = state.get("decision_context")
    out = set()
    for group in groups:
        if group.spec is None:
            continue
        for point in group.points:
            if not verdict.get(task_label(group, point)):
                continue
            stem = stem_of(LOG_DIR, group.spec, point, False)
            logs = [stem.with_name(stem.name + ".log")]
            try:
                text = logs[0].read_text(encoding="utf-8")
                if re.search(r"^measurement-recheck ", text, re.MULTILINE):
                    logs.append(stem.with_name(stem.name + ".recheck.log"))
                texts = [log.read_text(encoding="utf-8") for log in logs]
            except OSError:
                continue
            lines = [set(t.splitlines()) for t in texts]
            if (
                all(stamp in found for found in lines)
                and (
                    context is None
                    or all(
                        f"measurement-decision-context {context}" in found
                        for found in lines
                    )
                )
                and coverage_path(stem).is_file()
            ):
                out.add((group.index, point))
    return out


def run(
    selection: Selection,
    total: int,
    jobs: int,
    shard: bool = False,
    specs: list | None = None,
    shard_seconds: float | None = None,
    capture_first: bool = False,
    resume_publications: bool = False,
) -> int:
    """Measure the selected groups: one Nix build of their test binaries, then every
    (group, grid point) task longest first, `jobs` at a time (assurance/measurement/measurement_runner.py)."""
    import measurement_decision as decision
    from measurement_runner import Task, execute

    groups = selection.groups
    if not groups:
        print("nothing to measure: no record owes a re-measurement")
        return 0
    sha = measurement_source_sha()
    decision_env = formal_decision_environment(groups)
    context = decision_env.get(decision.ENV)
    state = resumable_run(sha, context)
    if state is None:
        archive_logs()
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        start_run_state(sha, context)
        reused: set[tuple[int, int | None]] = set()
    else:
        reused = completed_tasks(groups, state)
        print(
            f"resuming the run at {sha[:12]}: {len(reused)} completed grid job(s) are kept and "
            "collected; only the rest are scheduled",
            flush=True,
        )
    threads = threads_per_job(jobs)
    started = time.monotonic()
    lock = threading.Lock()
    done: list[int] = []
    failed: list[str] = []
    ordered = longest_first(
        [
            (group, point)
            for group in groups
            for point in group.points
            if (group.index, point) not in reused
        ]
    )
    if not ordered:
        print(
            "every selected grid job already completed at this commit; nothing to run"
        )
        return 0
    sharded = (
        shard_counts(ordered, jobs, shard_seconds)
        if shard or shard_seconds is not None
        else {}
    )
    for label, count in automatic_shard_counts(ordered, jobs).items():
        sharded[label] = max(sharded.get(label, 1), count)
    widened = tail_threads(
        [t for t in ordered if task_label(*t) not in sharded], jobs, threads
    )
    tasks = [
        Task(
            group.spec,
            point,
            widened.get(task_label(group, point), threads),
            shards=sharded.get(task_label(group, point), 1),
        )
        for group, point in ordered
    ]

    by_index = {group.index: group for group in groups}

    def finished(task: Task, result: dict) -> None:
        label = task_label(by_index[task.group.index], task.point)
        with lock:
            done.append(task.group.index)
            if result["status"] != 0:
                failed.append(label)
            # A recovered score only repeated its code capture. Keep earlier scoring
            # timings as scheduling estimates, while recording this run's verdict.
            scoring_seconds = (
                "" if result.get("recovered") else f"{result['seconds']:.1f}"
            )
            with TIMINGS.open("a", encoding="utf-8", newline="\n") as timings:
                timings.write(
                    f"{label}\t{scoring_seconds}\t{result['status']}\t{sha}"
                    f"\t{task.threads}\t{FIRST_NSIM}\n"
                )
            verdict = (
                "ok"
                if result["status"] == 0
                else "FAILED: " + "; ".join(result["problems"] or ["see its log"])
            )
            if result.get("recovered"):
                verdict += " (recovered scoring result)"
            print(
                f"[{_clock(time.monotonic() - started)}] {len(done)}/{len(tasks)} group {task.group.index}: "
                f"{verdict} in {_clock(result['seconds'])}"
                + (
                    f" (rechecked, decided at {result.get('decided_nsim', RECHECK_NSIM)} replicates)"
                    if result["rechecked"]
                    else ""
                )
                + f": {label}",
                flush=True,
            )

    print(
        f"building and running {len(tasks)} grid job(s), {jobs} at a time with {threads} thread(s) each; "
        f"first-pass replicates={FIRST_NSIM}",
        flush=True,
    )
    # A task starts only when its threads or shards fit the cores the running ones leave.
    interim = interim_nsim(context)
    execute(
        ROOT,
        tasks,
        env=_measurement_env(),
        log_dir=LOG_DIR,
        jobs=jobs,
        first_nsim=FIRST_NSIM,
        recheck_nsim=RECHECK_NSIM,
        interim_nsim=interim,
        decision_context=decision_env.get(decision.ENV),
        on_done=finished,
        budget=SimulationBudget(CORES),
        groups=specs,
        capture_first=capture_first,
        resume_publications=resume_publications,
    )
    print(
        f"measured {len(groups)} group(s) as {len(tasks)} grid job(s) in {_clock(time.monotonic() - started)}"
    )
    if failed:
        print(f"FAIL: {len(failed)} grid job(s) failed the measurement gate:")
        for label in sorted(failed):
            print(f"  {label}")
        return 1
    return 0


def main() -> int:
    global FIRST_NSIM, RECHECK_NSIM
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("plan", "list the groups that would run"),
        (
            "pilot",
            "smoke-run them at every grid point: timings and the end-to-end preflight",
        ),
        (
            "preflight",
            "the same smoke run as pilot: check every selected group end to end",
        ),
        ("run", "earn measurements for the selected groups"),
    ):
        p = sub.add_parser(name, help=text)
        mode = p.add_mutually_exclusive_group()
        mode.add_argument(
            "--all", action="store_true", help="every group, not only the owed ones"
        )
        mode.add_argument(
            "--owed",
            action="store_true",
            help="exactly the groups that measure what `measurement_status.py status --owed` lists",
        )
        mode.add_argument(
            "--missing-only",
            action="store_true",
            help="only groups without coverage records or complete passed gate evidence; ignore drift",
        )
        p.add_argument(
            "--group",
            action="append",
            default=[],
            metavar="GLOB",
            help="restrict selected groups by full label glob (repeatable; quote wildcards)",
        )
        p.add_argument(
            "--only",
            action="append",
            default=[],
            metavar="PATTERN",
            help="with --owed: only groups whose label, or whose owed record id/test or route, "
            "contains PATTERN or matches it as a glob (repeatable)",
        )
        p.add_argument(
            "--replicates",
            type=int,
            default=FIRST_NSIM,
            metavar="N",
            help="first-pass simulation count for selected groups (minimum 400; default 400)",
        )
        # One job per core, each on one worker thread: list-scheduling the
        # many heterogeneous tasks packs the machine better than nesting each
        # task's own parallelism. `--jobs N` gives each job ceil(cores / N)
        # threads (threads_per_job).
        p.add_argument("--jobs", type=int, default=CORES)
        if name == "run":
            p.add_argument(
                "--capture-first",
                action="store_true",
                help="capture and cache the code evidence for the selected grids before release simulations",
            )
            p.add_argument(
                "--resume-publications",
                action="store_true",
                help="recover a completed scoring process if its coordinator did not save its verdict",
            )
        p.add_argument(
            "--estimates",
            metavar="TSV",
            help=f"per-task duration estimates (`label<TAB>seconds`, see measurement_estimates.py) "
            f"for ordering a run with no recorded timings; sets {ESTIMATES_ENV}",
        )
        p.add_argument(
            "--shards",
            action="store_true",
            help="split each task longer than total work / jobs into replicate shards that run in "
            "parallel and merge into the one run's result (measurement_shards.py); needs durations "
            "from a recorded run, a pilot or --estimates",
        )
        p.add_argument(
            "--shard-seconds",
            type=float,
            metavar="SECONDS",
            help="enable sharding and target this estimated maximum duration per replicate range, "
            "subject to the worker limit; uses existing duration estimates",
        )
    args = parser.parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs must be at least 1")
    if args.shard_seconds is not None and not (0 < args.shard_seconds < math.inf):
        raise SystemExit("--shard-seconds must be positive and finite")
    if args.replicates < 400:
        raise SystemExit("--replicates must be at least 400 for measured measurement")
    if args.only and not args.owed:
        raise SystemExit("--only requires --owed")
    if args.estimates:
        os.environ[ESTIMATES_ENV] = str(Path(args.estimates).resolve())
    FIRST_NSIM = args.replicates
    RECHECK_NSIM = max(2000, FIRST_NSIM + 1)
    groups = gate_groups()
    chosen = (
        select_owed(groups, args.only)
        if args.owed
        else select(groups, args.all, args.missing_only)
    )
    selection = filter_selection(chosen, args.group)
    print_plan(selection, groups, args.jobs)
    if args.command == "plan":
        return 0 if require_closure(selection) else 1
    if args.command in ("pilot", "preflight"):
        return pilot(selection, len(groups), args.jobs)
    if not require_closure(selection):
        return 1
    # The group table is read once (`gate_groups`); the runner reuses it.
    return run(
        selection,
        len(groups),
        args.jobs,
        shard=args.shards,
        shard_seconds=args.shard_seconds,
        specs=[group.spec for group in groups if group.spec is not None],
        capture_first=args.capture_first,
        resume_publications=args.resume_publications,
    )


if __name__ == "__main__":
    sys.exit(main())
