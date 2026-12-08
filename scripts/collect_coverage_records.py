#!/usr/bin/env python3
"""Collect `measurement-record` lines into the coverage registry.

One command after a measurement run:

    python3 scripts/collect_coverage_records.py

It reads `target/measurement-records/*.log` (written by
`assurance/measurement/measurement_groups.py run`), writes `assurance/measurement/records.toml` stamped
with the SHA of the commit the logs were measured at, validates the supported cells'
verification measurement ownership (records attach to units by execution,
`assurance/unit_index.json`, never here), refreshes estimator rows, and regenerates
`crates/antecedent-io-core/data/coverage_records.json`
(loaded by `crates/antecedent-io-core/src/coverage_records_data.rs`;
`assurance/measurement/records.toml` remains the registry).

Every record is measured at each point of its sample-size grid
(`ANTECEDENT_MEASUREMENT_GRID_POINT`, `SampleGrid` in
crates/antecedent/tests/common/measurement.rs): the gate runs each group once
per point and writes `<group>.p<k>.log`. The lines of one record id, one per
point, are merged into one registry row by `merge_grid`: `grid` holds the
coverage measured at every point, `n_min..n_max` spans the points, and the row
is a boundary when any point is (a failing point is never averaged into a
pass). A record is refused unless every grid point is present and the points'
sample sizes strictly increase, so a design that does not scale its `n` with
the grid cannot claim a range.

A boundary record can recover the passing part of its range, but only after an
independent confirmation: the gate re-measures the passing points with fresh
seeds (`ANTECEDENT_MEASUREMENT_CONFIRMATION=1`, logs `<group>.p<k>.confirm.log`),
and the collector keeps those tallies apart from the measurement's, in the
record's `confirmation`. When a contiguous run of at least two grid points, at
the top or the bottom of the grid, passed in the measurement and again in the
confirmation, the record states it as `confirmed_passing_range = [n_lo, n_hi]`.
The failing points and their evidence stay on the record, which remains a
boundary; the runtime (`calibration_slot_with`) calibrates only row counts
inside the confirmed range, governed by the worst passing point. A named
boundary never recovers a range. A confirmation point that failed leaves no
line and its log is dropped with a notice, so that point is unconfirmed.

A grid point that was rechecked at more replicates writes
`<group>.p<k>.recheck.log`; its lines replace that point's first run, because
the recheck's verdict is the one the gate takes. A protocol with an interim look
decides a point there when the recheck has nothing more to ask: that look is then
the `.recheck.log`. A point still outside tolerance at the interim look keeps it as
`<group>.p<k>.interim.log`, and the `.recheck.log` extends it; the interim look
replaces the first run's lines and the final look replaces the interim's. When the
gate re-ran only some of a group's tests (a whole-file group; the log names them in
`measurement-rechecked-test` lines), only those tests' records are replaced; a
test's records come from the last look that ran it.

Every record measured at HEAD is written with `fingerprint`: the dependency
fingerprint of its `test` target (`scripts/evidence_fingerprint.py`) at the
commit it was measured at. `assurance/measurement/measurement_status.py` compares it with the
fingerprint of the tree to say whether the record is current; nothing here or
there fails a code change. Existing records the logs do not re-measure stay in
the registry with the fingerprint they were measured with:

    python3 scripts/collect_coverage_records.py --keep-not_measured

Without it the registry is exactly the logs.

Each `measurement-record` line carries `prefix_digests`: the chained digests of
the first 10 / 32 / 100 / 320 / 1000 replicates of that grid point. The merge
stores them as the record's `probe` table (`probe = { p0 = { 10 = "…", … }, p1 =
…, p2 = … }`), which `assurance/measurement/measurement_probe.py` later compares against a
re-run at another commit. A line without digests leaves the record without a
`probe`; such a record can only become current again by a re-measurement.

For a small independently measured set of cells while older records still owe
re-measurement, `--append-attested --only-cell QUERY:GRAPH:STRUCTURE:INFERENCE:VALIDATION=ID,ID`
adds only new IDs from valid, stamped logs, rejects collisions, preserves every
older record with its original SHA (including stale records), and syncs only
the named supported cells to exactly the named record IDs after checking their
coordinate and declared estimator ownership. It leaves the global gate ledger and estimator rows
alone; preserving an older row does not attest or re-support it.

`--smoke --log-dir <dir> --out <file>` collects the lines of a wiring smoke run
(`ANTECEDENT_MEASUREMENT_SMOKE=1` at a reduced replicate count) into a scratch
registry. Smoke lines measure nothing: every other invocation refuses them, and
`--smoke` refuses to write `assurance/measurement/records.toml` or touch any registry.

Every log must show a passing `test result: ok. N passed` with N >= 1 and no
failure, and end with the `measurement-measured-at <sha>` line the gate wrote
(assurance/measurement/measurement_runner.py); all logs must agree on that sha and it must equal
the stamped one. A run whose groups failed, matched no test, or was measured at
another commit than the one being stamped is refused. Without `--keep-not_measured`
the registry is exactly the logs, and the collector refuses to drop a record id
the registry already holds unless it is named with `--allow-removal <id>`.

`--sha <sha>` stamps that commit instead of HEAD (for logs measured at another
commit, which must say so in their `measurement-measured-at` line); `--no-cells` leaves the registries alone. Without `--sha` the
collector refuses to stamp HEAD while the sources a fingerprint reads differ
from HEAD, because the logs would then describe uncommitted code.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import argparse
import contextlib
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import measurement_decision as coverage_decision
import measurement_decision_logs as coverage_decision_logs
import measurement_family
import measurement_probe
import measurement_status
from _repo import REPO_ROOT as ROOT
from _repo import load_toml, parse_toml, read_text, strict_git_head, write_text

# The schema reader consumes this module's historical configuration reader.
coverage_family = measurement_family

LOG_DIR = ROOT / "target" / "measurement-records"
OUT = ROOT / "assurance" / "measurement" / "records.toml"
GATES = ROOT / "assurance" / "measurement" / "measurement_gates.toml"
GENERATOR = ROOT / "scripts" / "generate_support_matrix_docs.py"

HEADER = """# Coverage records bound onto executions at claim time.
#
# Every row is a `measurement-record` line emitted by a coverage test through
# `CoverageTally::for_record` (crates/antecedent/tests/common/measurement.rs)
# and collected by `scripts/collect_coverage_records.py`, which stamps the SHA
# of the commit the logs were measured at. Do not edit rows by hand; re-run
# the collector. `assurance/measurement/measurement_status.py --check` checks every row. The pass/fail
# groups that emit no record are attested in assurance/measurement/measurement_gates.toml. Each
# row's `fingerprint` is the dependency fingerprint of its `test` target at
# `measurement_sha` (scripts/evidence_fingerprint.py); assurance/measurement/measurement_status.py
# compares it with the tree. It is an annotation: no code change fails on it.
"""

FIELDS = (
    "id",
    "query",
    "graph_class",
    "structure",
    "modality",
    "inference",
    "estimator",
    "interval_method",
    "se_kind",
    "dependence",
    "posterior",
    "functional",
    "identification",
    "nominal",
    "n_min",
    "n_max",
    "replicates_min",
    "posterior_draws_min",
    "unidentified_mass_max",
    "observed",
    "mcse",
    "replicates",
    "boundary",
    "role",
    "grid",
    "dgp",
    "test",
    "measurement_sha",
)

# Fields only some records carry, written after `role` when present: a
# `one_sided` record (CoverageTally::assert_one_sided in
# crates/antecedent/tests/common/measurement.rs) states the side whose true
# extremal bound it covers and its target, `{ side = "lower"|"upper", target }`.
# A boundary record that passed an independent confirmation also states the
# confirmation's points (shaped like `grid`) and the `confirmed_passing_range`
# they establish (`confirmed_passing_range`).
OPTIONAL_FIELDS = (
    "validation_schema",
    "validation",
    "result_unit",
    "assay_product",
    "fixed_design",
    "decision_protocol",
    "one_sided",
    "conservative_point",
    "confirmation",
    "confirmed_passing_range",
    "probe",
)
# Coverage roles a grid point may carry. `gated` passes the two-sided band and
# precision floor/ceiling; `named_boundary` is a documented under-coverage;
# `reported_level` is an unasserted second level; `one_sided` passes a floor at
# the level with no upper band or ceiling (a conservative interval's
# at-least-nominal target). `conservative_point` is separately allowlisted
# for the theorem-supported scalar Gaussian study-mean construction.
ROLES = (
    "gated", "named_boundary", "reported_level", "one_sided", "conservative_point",
    "exact_fixture",
)
ONE_SIDED_SIDES = ("lower", "upper")

# A conservative point method is admitted by its scientific identity and a
# separately reviewed theorem, never by relabeling a failed nominal interval.
GAUSSIAN_STUDY_T_CLAIM = {
    "target": "common_marginal_study_mean",
    "justification": "independent_gaussian_study_t.ibragimov_mueller_2010.v1",
}


def performance_record_problem(record: dict) -> str | None:
    """A product without an interval carries a named minimum success-rate criterion.

    An exact fixture is the one returned output, not a rate over repeated trials.
    """
    if record.get("interval_method") != "none":
        return None
    if record.get("role") == "exact_fixture":
        digests = record.get("prefix_digests")
        probe = record.get("probe")
        if digests is None and isinstance(probe, dict):
            grid = record.get("grid")
            if len(probe) == 1 or (
                isinstance(grid, list)
                and all(isinstance(point, dict) for point in grid)
                and repeated_exact_fixture(grid, [probe.get(f"p{k}") for k in range(GRID_POINTS)])
            ):
                digests = next(iter(probe.values()))
        if (record.get("replicates") != 1 or record.get("one_sided") is not None
                or not isinstance(digests, dict) or set(map(str, digests)) != {"1"}):
            return "an exact fixture is one comparison of its returned values, not a success rate"
        return None
    criterion = record.get("one_sided")
    if (record.get("role") != "one_sided" or not isinstance(criterion, dict)
        or criterion.get("side") != "lower" or not str(criterion.get("target", "")).strip()):
        return "non-interval performance requires a named minimum success-rate criterion"
    return None


def conservative_point_problem(record: dict) -> str | None:
    """Validate the only currently supported conservative point construction."""
    claim = record.get("conservative_point")
    if record.get("role") != "conservative_point":
        return "conservative_point metadata on another role" if claim is not None else None
    if claim != GAUSSIAN_STUDY_T_CLAIM:
        return "conservative_point requires the Gaussian study-mean theorem and target"
    expected = {
        "query": "PooledEffect",
        "graph_class": "NoGraph",
        "structure": "fixed",
        "modality": "summary",
        "inference": "Frequentist",
        "estimator": "evidence.synthesis.equal_study_gaussian",
        "interval_method": "independent_gaussian_study_t",
        "se_kind": "empirical_study_variance",
        "dependence": "independent",
        "posterior": "",
        "identification": "point",
        "functional": "pooled_mean;equal_study_gaussian;studies=5-30",
    }
    if any(record.get(key) != value for key, value in expected.items()):
        return "conservative_point is not the declared independent Gaussian study-t construction"
    if not 0.95 <= float(record.get("nominal", 0.0)) < 1.0:
        return "conservative_point Gaussian study theorem requires confidence at least 0.95"
    if record.get("posterior_draws_min", 0) != 0 or record.get("unidentified_mass_max", 0.0) != 0.0:
        return "conservative_point cannot borrow posterior or partial-identification evidence"
    if record.get("boundary"):
        return "conservative_point cannot be a boundary"
    return None


# Sample-size grid points every record is measured at
# (`GRID_POINTS` in crates/antecedent/tests/common/measurement.rs).
GRID_POINTS = 3
# Fields measured per grid point; every other emitted field is the construction
# and provenance, which must be the same at every point.
POINT_FIELDS = (
    "interval_counts",
    "overlap_refusals",
    "decision_protocol",
    "n_min",
    "n_max",
    "replicates_min",
    "posterior_draws_min",
    "unidentified_mass_max",
    "observed",
    "mcse",
    "replicates",
    "bound_replicates",
    "refused_replicates",
    "result_unit",
    "boundary",
    "role",
    "grid_point",
    "prefix_digests",
)
# Prefix lengths a `prefix_digests` table may carry (`DIGEST_PREFIXES` in
# crates/antecedent/tests/common/measurement.rs).
DIGEST_PREFIXES = (10, 32, 100, 320, 1000)
GRID_ENTRY_FIELDS = (
    "point",
    "n_min",
    "n_max",
    "observed",
    "mcse",
    "replicates",
    "boundary",
    "role",
)


RECHECKED_TEST = re.compile(r"^measurement-rechecked-test (\S+)$", re.M)


# Reads of a log file's bytes by this module, for tests that bound them to one per log.
LOG_READS = [0]


class LogTexts(dict):
    """`{log: text}`: each log of a collection read once and passed to every check.

    A log that is not valid UTF-8 is held decoded leniently, as the lenient readers read
    it, and a strict reader (`strict`) reads it again to raise the decoding error."""

    def __init__(self, logs=()):
        super().__init__()
        self.undecodable: set[Path] = set()
        for log in logs:
            self.add(log)

    def add(self, log: Path) -> str:
        LOG_READS[0] += 1
        data = log.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("utf-8", errors="ignore")
            self.undecodable.add(log)
        self[log] = text
        return text

    def strict(self, log: Path) -> str:
        if log in self.undecodable:
            return read_text(log, errors="strict")
        return self[log] if log in self else self.add(log)

    def lenient(self, log: Path) -> str:
        return self[log] if log in self else self.add(log)


def log_texts(logs: list[Path]) -> LogTexts:
    """Every log of a collection, read once."""
    return LogTexts(logs)


def _log_text(log: Path, texts: LogTexts | None, *, strict: bool = False) -> str:
    """A log's text from the collection's `texts`, or read here when there is none."""
    if texts is None:
        LOG_READS[0] += 1
        return read_text(log, errors="strict" if strict else "ignore")
    return texts.strict(log) if strict else texts.lenient(log)


def rechecked_tests(recheck_log: Path, texts: LogTexts | None = None) -> set[str] | None:
    """The test functions a recheck log re-ran, when the gate re-ran only some
    of a group's tests (`measurement-rechecked-test` lines, written by
    assurance/measurement/measurement_runner.py); `None` when it re-ran the whole group."""
    found = RECHECKED_TEST.findall(_log_text(recheck_log, texts))
    return {name.rpartition("::")[2] for name in found} or None


def study_record_lines(text: str) -> list[dict]:
    """Join an optional count report to its own measured construction and grid point."""
    records = []
    counts = {}
    for line in text.splitlines():
        if line.startswith("measurement-record "):
            records.append(json.loads(line.partition(" ")[2]))
        elif line.startswith("measurement-design-counts "):
            report = json.loads(line.partition(" ")[2])
            key = (report["id"], report["grid_point"])
            values = report["counts"]
            if key in counts or not isinstance(values, dict) or set(values) not in (
                {"interval_counts"}, {"overlap_refusals"},
            ):
                raise ValueError(f"invalid or duplicate design counts for {key}")
            counts[key] = values
    for record in records:
        values = counts.pop((record["id"], record.get("grid_point")), {})
        if values.keys() & record.keys():
            raise ValueError(f"conflicting design counts for {record['id']}")
        record.update(values)
    if counts:
        raise ValueError(f"design counts have no matching measurement: {list(counts)}")
    return records


def measurement_owner(record: dict) -> str | None:
    """Read the exact owner of all attempts, if the current assay recorded one."""
    if "result_unit" not in record:
        return None
    owner = record["result_unit"]
    if (not isinstance(owner, list) or len(owner) != 2
            or owner[0] not in ("matrix", "construction", "graphless", "capability")
            or not isinstance(owner[1], str) or not re.fullmatch(r"[^\s]+", owner[1])):
        raise ValueError(f"invalid result_unit {owner!r}")
    return "\t".join(owner)


# The skip cap of `CoverageTally` (`SKIP_CAP_NUM`/`SKIP_CAP_DEN` and `skips_within_cap` in
# crates/antecedent/tests/common/measurement.rs).
SKIP_CAP = 1 / 100


def owned_attempts_problem(record: dict) -> str | None:
    """Why an owned record does not have its owner bound on every attempt the owner answered.

    A skip or a refusal (a miss scored with no bound execution) is no attempt of any
    publisher: the harness counts it in `refused_replicates`, scores it as a miss, and keeps
    the owner only while the refused share is within the skip cap. Every other replicate
    is bound, so `bound_replicates` lies between the answered count and `replicates` (a skip
    after a bind is bound and refused)."""
    replicates = record.get("replicates")
    bound = record.get("bound_replicates")
    refused = record.get("refused_replicates", 0)
    if type(replicates) is not int or replicates <= 0:
        return "requires a positive replicate count"
    if type(refused) is not int or not 0 <= refused < replicates:
        return f"invalid refused_replicates {refused!r}"
    if type(bound) is not int or not replicates - refused <= bound <= replicates:
        return "requires a bound owner on every attempt the owner answered"
    if refused / replicates > SKIP_CAP + 2 * math.sqrt(SKIP_CAP * (1 - SKIP_CAP) / replicates):
        return f"{refused} of {replicates} replicates refused or skipped, above the skip cap"
    return None


def measurement_product(record: dict) -> str:
    """Read the scored output identity without changing its interval match key."""
    if "assay_product" not in record:
        return record.get("functional", "")
    product = record["assay_product"]
    if not isinstance(product, str) or not product or any(c.isspace() for c in product):
        raise ValueError(f"invalid assay_product {product!r}")
    return product


def measurement_log_group(log: Path) -> str:
    stem = (
        log.name.removesuffix(".log").removesuffix(".recheck").removesuffix(".interim").removesuffix(".confirm")
    )
    return re.sub(r"\.p[012]$", "", stem)


def successor_log(name: str, names) -> str | None:
    """The log whose look extends the look `name` holds: `<stem>.log` is extended by
    `<stem>.interim.log` when the job kept an interim look, else by `<stem>.recheck.log`; the
    interim look is extended by `<stem>.recheck.log`. The final look has no successor."""
    if name.endswith(".recheck.log"):
        return None
    if name.endswith(".interim.log"):
        successor = name.removesuffix(".interim.log") + ".recheck.log"
    else:
        interim = name.removesuffix(".log") + ".interim.log"
        successor = interim if interim in names else name.removesuffix(".log") + ".recheck.log"
    return successor if successor in names else None


def required_records_at(sha: str) -> dict[str, list[str]]:
    """Read the required coverage outputs from the revision the gate ran."""
    path = "assurance/measurement/measurement_obligations.toml"
    try:
        # Distinguish commits before the obligations existed from an unreadable
        # revision. A failed git read cannot waive a registered requirement.
        if not subprocess.check_output(["git", "ls-tree", sha, "--", path], cwd=ROOT):
            return {}
        obligations = parse_toml(measurement_family.read_source(ROOT, path, sha).decode())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"cannot read measurement obligations at {sha}: {error}") from error
    return {
        label.translate(str.maketrans(" /:", "___")): records
        for label, records in obligations.get("required_records", {}).items()
    }


def source_assays(root: Path, sha: str | None = None) -> dict[str, dict]:
    """The source-declared owner, product and protocol of each exact Rust assay."""
    from measurement_source_groups import source_groups

    return {
        rid: {
            "unit": unit.split(":", 1), "product": product,
            "test": f"{group['source']}::{group['tests'][0]}",
            "target": [group["package"], "test", group["target"]],
            "group": group["label"].translate(str.maketrans(" /:", "___")),
            "points": list(range(GRID_POINTS)) if group["grid"] else [1],
        }
        for group in source_groups(root, sha).values()
        for unit, product, rid in group.get("assays", ())
    }


def active_measurements(records: list[dict], assays: dict[str, dict]) -> list[dict]:
    """Keep superseded measurements readable without scheduling or crediting them."""
    migrated_tests = {assay["test"] for assay in assays.values()}
    return [record for record in records
            if record["test"] not in migrated_tests or record["id"] in assays]


def measurement_points(record: dict) -> list[int]:
    """The persisted schedule. Only a source-owned assay can collect a fixed design."""
    return [1] if record.get("fixed_design") is True else list(range(GRID_POINTS))


def record_lines(
    logs: list[Path],
    smoke: bool = False,
    sha: str | None = None,
    confirmation: bool = False,
    *,
    required_records: dict[str, list[str]] | None = None,
    assays: dict[str, dict] | None = None,
    rejected: dict[str, dict] | None = None,
    texts: LogTexts | None = None,
) -> dict[str, dict[int, dict]]:
    """`measurement-record` payloads by record id and grid point.

    A record that does not match its defining Rust assay (no exact owner on every answered
    attempt, another unit, product, test or grid, or an undeclared id of a migrated test)
    refuses the collection, unless `rejected` is given: then the record's whole group is
    rejected, every record of that group is left out, and `rejected[group]` states the
    reasons and the left-out ids, so one bad assay does not stop the other groups.

    A point's recheck log (`<group>.p<k>.recheck.log`) replaces that point's
    first run (`<group>.p<k>.log`): the recheck's verdict is the one the gate
    takes, and a point that failed it emitted no line at all, so the first
    run's line must not survive. A recheck that re-ran only some of a group's
    tests names them (`rechecked_tests`), and replaces only their records; the
    first run's lines of every other test stand."""
    by_name = {log.name: log for log in logs}
    required_records = required_records or {}
    assays = assays or {}
    missing: dict[str, dict[str, set[int]]] = {}
    declared_by_group: dict[str, dict[str, set[int]]] = {}
    migrated_tests = {assay["test"] for assay in assays.values()}
    for rid, assay in assays.items():
        declared_by_group.setdefault(assay["group"], {})[rid] = set(assay["points"])
    out: dict[str, dict[int, dict]] = {}
    group_of: dict[str, str] = {}

    def assay_problem(group: str, message: str) -> None:
        if rejected is None:
            raise ValueError(message)
        rejected.setdefault(group, {"reasons": [], "ids": set()})["reasons"].append(message)

    for log in sorted(logs):
        group = measurement_log_group(log)
        if group not in missing:
            missing[group] = {rid: set(range(GRID_POINTS)) for rid in required_records.get(group, ())}
            if not confirmation:
                missing[group].update(declared_by_group.get(group, {}))
        superseded: set[str] | None = None
        if (partner_name := successor_log(log.name, by_name)) is not None:
            superseded = rechecked_tests(by_name[partner_name], texts)
            if superseded is None:
                continue  # the whole group was re-run
        for payload in study_record_lines(_log_text(log, texts)):
            rid = str(payload["id"])
            group_of.setdefault(rid, group)
            if measurement_owner(payload) is not None and (problem := owned_attempts_problem(payload)):
                assay_problem(group, f"{log.name}: record {rid} {problem}")
                continue
            if problem := validation_record_problem(payload):
                raise SystemExit(f"{log.name}: record {rid}: {problem}")
            if superseded and str(payload["test"]).rpartition("::")[2] in superseded:
                continue
            if bool(payload.pop("smoke", False)) != smoke:
                raise SystemExit(
                    f"{log.name}: record {rid} is a wiring smoke line; it measured nothing and "
                    "only `--smoke` collects it, into a scratch registry"
                    if not smoke
                    else f"{log.name}: record {rid} is not a smoke line; --smoke collects only a "
                    "smoke run's logs"
                )
            if bool(payload.pop("confirmation", False)) != confirmation:
                raise SystemExit(
                    f"{log.name}: record {rid} "
                    + (
                        "is not a confirmation line; confirmation logs hold only the fresh-seed "
                        "re-measurement"
                        if confirmation
                        else "is a confirmation line; it is collected apart from the measurement"
                    )
                )
            measured_at = payload.pop("measured_at", "")
            if sha is not None and not smoke and measured_at != sha:
                raise SystemExit(
                    f"{log.name}: record {rid} says it was measured at {measured_at or '<nothing>'}, "
                    f"not at {sha}; each record carries the commit its harness measured, so a line "
                    "from another run or commit cannot be collected under this one"
                )
            if "grid_point" not in payload:
                raise SystemExit(
                    f"{log.name}: record {rid} carries no grid_point; it was measured before "
                    "the sample-size grid, so re-measure it with assurance/measurement.sh"
                )
            validate_point_decision(payload)
            point = int(payload["grid_point"])
            if assay := assays.get(rid):
                if (group != assay["group"] or point not in assay["points"]
                        or payload.get("test") != assay["test"]
                        or payload.get("result_unit") != assay["unit"]
                        or measurement_product(payload) != assay["product"]):
                    assay_problem(group, f"{log.name}: {rid} differs from its defining Rust assay")
                    continue
            elif group in declared_by_group or payload.get("test") in migrated_tests:
                assay_problem(group, f"{log.name}: {rid} is not a declared assay of this migrated Rust test")
                continue
            if not 0 <= point < GRID_POINTS:
                raise SystemExit(f"{log.name}: record {rid} at grid point {point}")
            seen = out.setdefault(rid, {}).get(point)
            if seen is not None:
                raise SystemExit(
                    f"duplicate record id {rid} at grid point {point} in {log.name}: "
                    "two tallies emit the same id"
                )
            out[rid][point] = payload
            if rid in missing.get(group, {}):
                missing[group][rid].discard(point)
    for group, rejection in (rejected or {}).items():
        dropped = {rid for rid, owner in group_of.items() if owner == group}
        dropped |= set(missing.pop(group, {}))
        rejection["ids"] |= dropped
        for rid in dropped:
            out.pop(rid, None)
    incomplete = [
        f"{group}: {rid} at grid point(s) {', '.join(map(str, sorted(points)))}"
        for group, records in sorted(missing.items())
        for rid, points in sorted(records.items())
        if points
    ]
    if incomplete:
        raise SystemExit("missing required measurement records:\n  " + "\n  ".join(incomplete))
    return out


def validate_point_decision(
    payload: dict, *, expected_config: dict | None = None, final: bool = False
) -> None:
    """Audit stored counts; only the governing final look claims compatibility."""
    value = payload.get("decision_protocol")
    if value is None:
        return
    try:
        coverage_decision.validate_decision(
            value,
            float(payload["nominal"]),
            observed=float(payload["observed"]),
            replicates=int(payload["replicates"]),
            expected_config=expected_config,
            role=str(payload["role"]) if final else None,
        )
    except (ValueError, TypeError, KeyError) as error:
        raise SystemExit(f"invalid coverage decision: {error}") from error


def valid_interval_counts(counts: object, point: dict) -> bool:
    if not isinstance(counts, dict) or set(counts) != {"attempted", "returned", "covered"}:
        return False
    if any(type(n) is not int for n in counts.values()):
        return False
    attempted, returned, covered = counts["attempted"], counts["returned"], counts["covered"]
    decision = point.get("decision_protocol", {})
    observed = point.get("observed")
    return (
        0 <= covered <= returned <= attempted
        and returned > 0
        and returned == point.get("replicates")
        and returned == point.get("bound_replicates", returned)
        and isinstance(decision, dict)
        and attempted == decision.get("planned_replicates", attempted)
        and covered == decision.get("covered", covered)
        and type(observed) in (int, float)
        and abs(covered / returned - observed) < 1e-9
    )


def panel_counts_expected(record: dict) -> bool:
    functional = record.get("functional")
    return (
        record.get("query") == "SyntheticControl"
        and isinstance(functional, str)
        and functional.startswith("synthetic_control/")
    )


def panel_prediction_problem(record: dict, point: dict) -> str | None:
    """Verify nominal coverage for the four prespecified short-history panel cells."""
    if record.get("query") != "SyntheticControl" or str(record.get("dgp", "")).rpartition("::")[-1] != "convex_donor_panel_iid_noise":
        return None
    averages = {"synthetic_control/posterior_average+donors=40+post_periods=5",
                "synthetic_control/predictive_path_average+donors=40+post_periods=5"}
    if record.get("functional") not in averages or point.get("n_min") not in (30, 40):
        return None
    if point.get("n_min") != point.get("n_max") or point.get("role") != "gated" or point.get("boundary") is not False:
        return "nominal panel coverage requires a gated observation at the exact measured design"
    counts = point.get("interval_counts")
    if not valid_interval_counts(counts, point) or counts["attempted"] != 2000:
        return "nominal panel coverage requires 2000 independent attempts"
    observed, n = counts["covered"], counts["returned"]
    attempted = counts["attempted"]
    if (attempted - n) / attempted > 0.01 + 2 * (0.01 * 0.99 / attempted) ** 0.5:
        return "nominal panel exceeded the convergence refusal limit"
    prediction = 0.95
    rate = observed / n
    lower = coverage_decision.binomial_p_value(n, n - observed, 1 - (prediction - 0.025), True)
    upper = coverage_decision.binomial_p_value(n, observed, prediction + 0.025, True)
    if (rate * (1 - rate) / n) ** 0.5 > 0.01 or max(lower, upper) > 0.05 / 4:
        return "held-out frequency lacks the precision or agreement required for nominal panel coverage"
    return None


def requires_overlap_counts(record: dict) -> bool:
    return (
        record.get("query") == "SequentialContrast"
        and str(record.get("dgp", "")).rpartition("::")[-1] == "sequential_panel_wide_probabilities"
    )


def grid_fields_valid(point: dict, record: dict) -> bool:
    if panel_prediction_problem(record, point):
        return False
    if requires_overlap_counts(record) and "overlap_refusals" not in point:
        return False
    if panel_counts_expected(record) != ("interval_counts" in point):
        return False
    if "interval_counts" in point and not valid_interval_counts(point["interval_counts"], point):
        return False
    if "overlap_refusals" in point and (type(point["overlap_refusals"]) is not int or point["overlap_refusals"] < 0):
        return False
    return set(point) - {"decision_protocol", "overlap_refusals", "interval_counts"} == set(GRID_ENTRY_FIELDS)


def grid_entry(payload: dict) -> dict:
    """The registry's `grid` entry of one measured point."""
    return {
        **(
            {"decision_protocol": payload["decision_protocol"]}
            if "decision_protocol" in payload
            else {}
        ),
        **({"interval_counts": payload["interval_counts"]} if "interval_counts" in payload else {}),
        **({"overlap_refusals": payload["overlap_refusals"]} if "overlap_refusals" in payload else {}),
        "point": int(payload["grid_point"]),
        "n_min": int(payload["n_min"]),
        "n_max": int(payload["n_max"]),
        "observed": payload["observed"],
        "mcse": payload["mcse"],
        "replicates": int(payload["replicates"]),
        "boundary": bool(payload["boundary"]),
        "role": str(payload["role"]),
    }


def confirmed_passing_range(grid: list[dict], confirmation: list[dict]) -> list[int] | None:
    """`[n_lo, n_hi]` of the longest contiguous run of at least two grid points,
    touching the top or the bottom of the grid, that passed in the measurement
    and again in the confirmation; `None` when no run qualifies.

    A run in the middle is not a subrange: it would leave failing points on
    both sides of a claim. A tie goes to the upper run, where more data lies."""
    confirmed = {int(p["point"]) for p in confirmation if not p["boundary"]}
    passing = [not p["boundary"] and int(p["point"]) in confirmed for p in grid]
    runs = []
    for start in range(len(grid)):
        for end in range(start + 1, len(grid)):
            touches_end = start == 0 or end == len(grid) - 1
            if touches_end and all(passing[start : end + 1]):
                runs.append((end - start, end, start))
    if not runs:
        return None
    _, end, start = max(runs)
    return [int(grid[start]["n_min"]), int(grid[end]["n_max"])]


def attach_confirmation(rid: str, record: dict, points: dict[int, dict]) -> None:
    """Add a boundary record's independent confirmation and the passing range it
    establishes. Refused unless the confirmation measured the same construction,
    sample sizes and roles as the measurement; ignored for records with nothing
    to recover (not a boundary, or a named boundary, which documents a limit)."""
    if "decision_protocol" in record or any("decision_protocol" in p for p in points.values()):
        raise SystemExit(
            f"record {rid}: fresh-seed confirmation is not allocated risk in suite coverage protocol v1"
        )
    if not record["boundary"] or record["role"] == "named_boundary":
        return
    entries = []
    for k in sorted(points):
        payload = points[k]
        measured = record["grid"][k]
        differs = sorted(
            key for key in payload if key not in POINT_FIELDS and payload[key] != record.get(key)
        )
        if differs:
            raise SystemExit(
                f"record {rid}: confirmation point {k} measured another construction "
                f"({', '.join(differs)} differ from the measurement)"
            )
        entry = grid_entry(payload)
        if (entry["n_min"], entry["n_max"], entry["role"]) != (
            measured["n_min"],
            measured["n_max"],
            measured["role"],
        ):
            raise SystemExit(
                f"record {rid}: confirmation point {k} measured {entry['n_min']}..{entry['n_max']} "
                f"rows as {entry['role']}, not the measurement's {measured['n_min']}.."
                f"{measured['n_max']} as {measured['role']}; a confirmation re-measures the same design"
            )
        entries.append(entry)
    record["confirmation"] = entries
    recovered = confirmed_passing_range(record["grid"], entries)
    if recovered is not None:
        record["confirmed_passing_range"] = recovered


def repeated_exact_fixture(points: list[dict], digests: list[dict | None]) -> bool:
    """One fixed-row comparison repeated in each preallocated slot of an older assay."""
    if len(points) != GRID_POINTS or len(digests) != GRID_POINTS:
        return False
    n = points[0].get("n_min")
    if type(n) is not int or n < 1:
        return False
    first = digests[0]
    return (
        isinstance(first, dict)
        and set(first) == {"1"}
        and isinstance(first["1"], str)
        and re.fullmatch(r"[0-9a-f]{32}", first["1"]) is not None
        and all(digest == first for digest in digests)
        and all(
            point.get("role") == "exact_fixture" and point.get("n_min") == point.get("n_max") == n
            and point.get("replicates") == 1 and point.get("observed") == 1.0
            and point.get("mcse") == 0.0 and point.get("boundary") is False
            for point in points
        )
    )


def merge_grid(rid: str, points: dict[int, dict], *, smoke: bool = False, fixed: bool = False) -> dict:
    """One registry row from a record's per-point payloads.

    The row's scope spans the points; it is a boundary when any point is, and
    its `observed` / `mcse` / `replicates` are the governing point's: the
    lowest-coverage failing point when one failed, otherwise the lowest-coverage
    point."""
    expected = [1] if fixed else list(range(GRID_POINTS))
    missing = [k for k in expected if k not in points]
    if missing:
        raise SystemExit(
            f"record {rid} was not measured at grid point(s) {missing}: a record's range must "
            "span every point of its sample-size grid; run its group at every point"
        )
    if set(points) != set(expected):
        raise ValueError(f"{rid}: unexpected measurement points")
    ordered = [points[k] for k in expected]
    first = ordered[0]
    configs = [
        {key: p["decision_protocol"][key] for key in coverage_decision.CONFIG_FIELDS}
        if "decision_protocol" in p
        else None
        for p in ordered
    ]
    active_configs = [config for config in configs if config is not None]
    if any(config != active_configs[0] for config in active_configs) or (
        active_configs
        and any(
            config is None and p["role"] != "named_boundary"
            for config, p in zip(configs, ordered, strict=True)
        )
    ):
        raise SystemExit(
            f"record {rid}: grid points mix coverage decision families or legacy protocols"
        )
    for payload in ordered:
        validate_point_decision(payload, final=True)
        if not smoke and (problem := panel_prediction_problem(payload, payload)):
            raise SystemExit(f"record {rid}: {problem}")
    for payload in ordered:
        panel = panel_counts_expected(payload)
        if panel != ("interval_counts" in payload) or (
            panel and not valid_interval_counts(payload["interval_counts"], payload)
        ):
            raise SystemExit(f"record {rid}: inconsistent returned-interval counts")
    conditional = "overlap_refusals" in first
    if requires_overlap_counts(first) and not conditional:
        raise SystemExit(f"record {rid}: missing overlap refusal count on a conditional study")
    for payload in ordered:
        if ("overlap_refusals" in payload) != conditional:
            raise SystemExit(f"record {rid}: different coverage denominators across the grid")
        if conditional and (
            type(payload["overlap_refusals"]) is not int or payload["overlap_refusals"] < 0
            or payload.get("bound_replicates") != payload["replicates"]
        ):
            raise SystemExit(f"record {rid}: conditional coverage requires a bound interval per replicate and a valid refusal count")
    for payload in ordered[1:]:
        differs = sorted(
            key
            for key in set(first) | set(payload)
            if key not in POINT_FIELDS and first.get(key) != payload.get(key)
        )
        if differs:
            raise SystemExit(
                f"record {rid}: grid point {payload['grid_point']} measured another construction "
                f"({', '.join(differs)} differ from point 0)"
            )
    fixture_replays = repeated_exact_fixture(ordered, [p.get("prefix_digests") for p in ordered])
    if fixture_replays:
        for payload in ordered:
            coverage_decision_logs.require_exact_comparison(payload)
    else:
        for low, high in zip(ordered, ordered[1:], strict=False):
            if not int(low["n_max"]) < int(high["n_min"]):
                raise SystemExit(
                    f"record {rid}: grid point {high['grid_point']} measured {high['n_min']} rows, not "
                    f"more than point {low['grid_point']}'s {low['n_max']}; the design does not scale "
                    "its sample size with the grid (SampleGrid in tests/common/calibration.rs)"
                )
    roles = {str(p["role"]) for p in ordered}
    unknown = sorted(roles - set(ROLES))
    if unknown:
        raise SystemExit(f"record {rid}: unknown coverage role(s) {unknown}")
    for payload in ordered:
        if problem := conservative_point_problem(payload):
            raise SystemExit(f"record {rid}: {problem}")
        if problem := performance_record_problem(payload):
            raise SystemExit(f"record {rid}: {problem}")
    one_sided = first.get("one_sided")
    if ("one_sided" in roles) != (one_sided is not None):
        raise SystemExit(
            f"record {rid}: a one_sided record, and only one, states one_sided "
            "{ side, target } (CoverageTally::assert_one_sided)"
        )
    if one_sided is not None and (
        not isinstance(one_sided, dict)
        or sorted(one_sided) != ["side", "target"]
        or one_sided["side"] not in ONE_SIDED_SIDES
        or not str(one_sided["target"]).strip()
    ):
        raise SystemExit(
            f"record {rid}: one_sided must be {{ side = lower|upper, target = <non-empty> }}, "
            f"got {one_sided!r}"
        )
    if len(roles) == 1:
        role = roles.pop()
    elif roles == {"gated", "named_boundary"}:
        role = "named_boundary"
    else:
        raise SystemExit(f"record {rid}: grid points carry incompatible roles {sorted(roles)}")
    failing = [p for p in ordered if p["boundary"]]
    governing = min(failing or ordered, key=lambda p: (float(p["observed"]), int(p["grid_point"])))
    record = {key: value for key, value in first.items() if key not in POINT_FIELDS}
    if fixed:
        record["fixed_design"] = True
    owners = [measurement_owner(p) for p in ordered]
    if owners[0] is not None and len(set(owners)) == 1:
        record["result_unit"] = first["result_unit"]
    record.update(
        n_min=min(int(p["n_min"]) for p in ordered),
        n_max=max(int(p["n_max"]) for p in ordered),
        replicates_min=min(int(p["replicates_min"]) for p in ordered),
        posterior_draws_min=min(int(p["posterior_draws_min"]) for p in ordered),
        unidentified_mass_max=max(float(p["unidentified_mass_max"]) for p in ordered),
        observed=governing["observed"],
        mcse=governing["mcse"],
        replicates=governing["replicates"],
        boundary=bool(failing),
        role=role,
        grid=[grid_entry(p) for p in ordered],
    )
    if "decision_protocol" in governing:
        record["decision_protocol"] = governing["decision_protocol"]
    if probe := probe_table(rid, ordered, smoke=smoke):
        record["probe"] = probe
    return record


def probe_table(rid: str, ordered: list[dict], *, smoke: bool = False) -> dict[str, dict[str, str]] | None:
    """The record's `probe`: each grid point's prefix digests, or `None` when the
    lines carry none. Digests must be well formed at every point or absent at all."""
    tables = [p.get("prefix_digests") for p in ordered]
    if all(t is None for t in tables):
        return None
    out: dict[str, dict[str, str]] = {}
    for payload, table in zip(ordered, tables, strict=True):
        point = int(payload["grid_point"])
        exact = payload.get("role") == "exact_fixture"
        # A short smoke slice can end before the first formal fingerprint.
        if smoke and not exact and table == {} and 0 < payload["replicates"] < DIGEST_PREFIXES[0]:
            continue
        ok = (
            isinstance(table, dict)
            and table
            and all(
                str(k).isdigit()
                and int(k) in ({1} if exact else DIGEST_PREFIXES)
                and isinstance(v, str)
                and re.fullmatch(r"[0-9a-f]{32}", v)
                for k, v in table.items()
            )
            and (not exact or set(map(str, table)) == {"1"} and payload.get("replicates") == 1)
        )
        if not ok:
            raise SystemExit(
                f"record {rid}: grid point {point} carries malformed or missing prefix_digests"
            )
        out[f"p{point}"] = {str(k): v for k, v in sorted(table.items(), key=lambda kv: int(kv[0]))}
    return out


CONFIRMATION_LOG = re.compile(r"\.p\d+\.confirm(\.recheck)?\.log$")


def is_confirmation_log(log: Path) -> bool:
    """Whether a log is a fresh-seed confirmation (`<group>.p<k>.confirm[.recheck].log`)."""
    return CONFIRMATION_LOG.search(log.name) is not None


def merged_records(
    logs: list[Path],
    smoke: bool = False,
    sha: str | None = None,
    *,
    required_records: dict[str, list[str]] | None = None,
    assays: dict[str, dict] | None = None,
    rejected: dict[str, dict] | None = None,
    texts: LogTexts | None = None,
) -> dict[str, dict]:
    """Every record the logs measured, merged over its grid points, with the
    independent confirmation of each boundary record that has one.

    With `rejected`, a group whose record differs from its defining Rust assay is left
    out and reported there (`record_lines`) instead of refusing the collection."""
    measured = [log for log in logs if not is_confirmation_log(log)]
    assays = assays or {}
    points_by_record = record_lines(
        measured, smoke, sha, required_records=required_records, assays=assays, rejected=rejected,
        texts=texts,
    )
    rejected_ids = {rid for rejection in (rejected or {}).values() for rid in rejection["ids"]}
    records = {
        rid: merge_grid(rid, points, smoke=smoke, fixed=assays.get(rid, {}).get("points") == [1])
        for rid, points in points_by_record.items()
    }
    confirmations = record_lines(
        [log for log in logs if is_confirmation_log(log)], smoke, sha, confirmation=True, texts=texts,
    )
    for rid, points in confirmations.items():
        if rid in rejected_ids:
            continue
        if rid not in records:
            raise SystemExit(
                f"confirmation logs measured {rid}, which the measurement logs did not; a "
                "confirmation is collected beside the measurement it confirms"
            )
        attach_confirmation(rid, records[rid], points)
    return records


def drop_failed_confirmations(logs: list[Path], texts: LogTexts | None = None) -> list[Path]:
    """`logs` without the confirmation runs that failed.

    A confirmation point that failed its band measured nothing a record can
    state: its point stays unconfirmed, which is the answer, so the failure is
    reported and its logs (the run and its recheck) are left out instead of
    refusing the collection the way a failed measurement does."""
    failed = {
        log.name.replace(".recheck.log", ".log")
        for log in logs
        if is_confirmation_log(log) and log_problems(log, texts)[0]
    }
    for name in sorted(failed):
        print(f"confirmation did not pass, point left unconfirmed: {name}")
    return [log for log in logs if log.name.replace(".recheck.log", ".log") not in failed]


CARGO_RESULT = re.compile(r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed;", re.M)
MEASURED_AT = re.compile(r"^measurement-measured-at ([0-9a-f]{40})$", re.M)


def log_problems(log: Path, texts: LogTexts | None = None) -> tuple[list[str], set[str]]:
    """Why a group log cannot back a registry, and the shas it says it was measured at.

    The record-less groups (CI Type I, uniformity, discovery FPR, SBC) leave no
    artifact but their log, so a group that failed or matched no test would
    otherwise vanish from the registry without a trace."""
    text = _log_text(log, texts)
    results = CARGO_RESULT.findall(text)
    problems = []
    if re.search(r"^(?:test \S+ \.\.\. )?measurement-smoke ", text, re.M):
        problems.append(f"{log.name}: a smoke slice cannot earn a measurement record")
    from graph_reliability_report import check_report, parse_report, required_report
    required = required_report(log.stem)
    if required is not None:
        try:
            report = parse_report(text)
            if (report["score"], report["design"]) != required or check_report(report):
                raise ValueError("incorrect study identity or failed reliability bins")
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            problems.append(f"{log.name}: invalid directed-edge reliability evidence: {error}")
    if any(status == "FAILED" or int(failed) for status, _, failed in results):
        problems.append(f"{log.name}: a test failed")
    if sum(int(passed) for _, passed, _ in results) < 1:
        problems.append(f"{log.name}: no test passed (renamed or filtered away?)")
    return problems, set(MEASURED_AT.findall(text))


def check_logs(logs: list[Path], sha: str, texts: LogTexts | None = None) -> None:
    """Refuse logs of a failed or empty group, or measured at another commit than `sha`."""
    problems: list[str] = []
    selected = set(logs)
    for log in logs:
        found, measured = log_problems(log, texts)
        problems += found
        if not log.name.endswith(".recheck.log"):
            output = _log_text(log, texts)
            if re.search(r"^(?:test \S+ \.\.\. )?measurement-recheck ", output, re.M):
                partner = successor_log(log.name, {path.name for path in selected})
                if partner is None:
                    problems.append(f"{log.name}: requested recheck is missing from the collection")
                else:
                    partner = log.with_name(partner)
                    reran = rechecked_tests(partner, texts)
                    requested = set(re.findall(r"^measurement-recheck-test (\S+)", output, re.M))
                    if reran is not None and requested - reran:
                        problems.append(f"{log.name}: requested tests are missing from the recheck")
        if not measured:
            problems.append(
                f"{log.name}: no measurement-measured-at line (not written by the gate)"
            )
        elif measured != {sha}:
            problems.append(f"{log.name}: measured at {', '.join(sorted(measured))}, not at {sha}")
    if problems:
        raise SystemExit("cannot collect these logs:\n  " + "\n  ".join(problems))
    try:
        coverage_decision_logs.audit_logs(logs, sha, texts=texts)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"invalid frozen-family decision log: {error}") from error


GATES_HEADER = """# Pass/fail measurement groups that emit no coverage record (CI Type I error,
# permutation uniformity, discovery FPR/power, SBC, response calibration).
#
# One row per group log the measurement gate (`assurance/measurement/measurement_groups.py`) wrote and
# `scripts/collect_coverage_records.py` accepted: the group ran, passed at least
# one test and failed none, at `measurement_sha`. Do not edit rows by hand; re-run
# the collector. `assurance/measurement/measurement_status.py --check` checks every row.
"""


def gate_ledger(logs: list[Path], sha: str, texts: LogTexts | None = None) -> dict[str, dict]:
    """A row per record-less group log: which group, how many tests passed, at which commit."""
    rows: dict[str, dict] = {}
    try:
        decisions = coverage_decision_logs.audit_logs(logs, sha, texts=texts)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"invalid frozen-family decision ledger: {error}") from error
    decision_order = {name: index for index, name in enumerate(decisions)}
    for log in logs:
        text = _log_text(log, texts)
        if (
            is_confirmation_log(log)
            or log.name.endswith((".recheck.log", ".interim.log"))
            or any(line.startswith("measurement-record ") for line in text.splitlines())
        ):
            continue
        passed = sum(int(n) for _, n, _ in CARGO_RESULT.findall(text))
        rows[log.name.removesuffix(".log")] = {
            "group": log.name.removesuffix(".log"),
            "passed": passed,
            "measurement_sha": sha,
        }
        from graph_reliability_report import check_report, parse_report, required_report
        if required := required_report(log.stem):
            report = parse_report(text)
            if (report["score"], report["design"]) != required or check_report(report):
                raise ValueError(f"{log.name}: cannot record a failed or mismatched reliability study")
            rows[log.stem]["graph_reliability"] = report
        capture = log.with_name(log.name.removesuffix(".log") + ".coverage.json")
        if capture.is_file():
            import gate_carry

            files = gate_carry.executed_files(json.loads(read_text(capture)))
            if files:
                rows[log.name.removesuffix(".log")]["executed_files"] = files
        raw = [
            {"log": name, **row, "record_id": row["record_id"] or ""}
            for name in sorted(
                (log.name, log.name.removesuffix(".log") + ".interim.log",
                 log.name.removesuffix(".log") + ".recheck.log"),
                key=lambda name: decision_order.get(name, len(decisions)),
            )
            for row in decisions.get(name, [])
        ]
        contexts = [
            json.loads(line.partition(" ")[2])
            for line in text.splitlines()
            if line.startswith("measurement-decision-context ")
        ]
        if contexts:
            rows[log.name.removesuffix(".log")]["coverage_decisions"] = raw
            rows[log.name.removesuffix(".log")]["decision_protocol"] = contexts[0]
        # A test that prints while libtest shows its output shares the line libtest opened
        # with `test <name> ... `, so the marker is read after that prefix too.
        protocols = {
            marker.group(1).strip()
            for line in text.splitlines()
            if (marker := re.match(r"(?:test \S+ \.\.\. )?CALIBRATION_GATE_PROTOCOL (.*)", line))
        }
        if protocols:
            if len(protocols) != 1 or not re.fullmatch(r"[a-z][a-z0-9_]*", next(iter(protocols))):
                raise SystemExit(f"{log.name}: invalid or conflicting measurement protocol markers")
            rows[log.name.removesuffix(".log")]["protocol"] = next(iter(protocols))
    return rows


def write_gate_ledger(rows: dict[str, dict], keep: dict[str, dict] | None = None) -> None:
    merged = {**(keep or {}), **rows}
    lines = [GATES_HEADER]
    for group in sorted(merged):
        row = merged[group]
        lines += [
            "[[gate]]",
            f"group = {toml_value('group', group)}",
            f"passed = {int(row['passed'])}",
            f"measurement_sha = {toml_value('measurement_sha', row['measurement_sha'])}",
        ]
        for optional in ("decision_protocol", "coverage_decisions", "executed_files", "graph_reliability"):
            if optional in row:
                lines.append(f"{optional} = {toml_value(optional, row[optional])}")
        if "protocol" in row:
            lines.append(f"protocol = {toml_value('protocol', row['protocol'])}")
        lines.append("")
    write_text(GATES, "\n".join(lines))


def completed_owed_logs(log_dir: Path, sha: str, offset: int) -> list[Path]:
    """Only complete groups whose runner verdicts were appended in this invocation."""
    from measurement_groups import TIMINGS, gate_groups, task_label

    if offset < 0:
        raise SystemExit("invalid timing file offset")
    if not TIMINGS.is_file():
        return []
    with TIMINGS.open("rb") as timings:
        timings.seek(offset)
        entries = [line.decode().rstrip("\n").split("\t") for line in timings]
    passed = {row[0]: row[2] == "0" for row in entries if len(row) == 6 and row[3] == sha}
    logs = []
    for group in gate_groups():
        if not all(passed.get(task_label(group, point)) for point in group.points):
            continue
        stems = [group.safe if point is None else f"{group.safe}.p{point}" for point in group.points]
        first = [log_dir / f"{stem}.log" for stem in stems]
        if not all(path.is_file() for path in first):
            raise SystemExit(f"runner completed {group.label} but its logs are missing")
        logs.extend(first)
        logs.extend(path for stem in stems for kind in ("interim", "recheck")
                    if (path := log_dir / f"{stem}.{kind}.log").is_file())
    return sorted(logs)


def passing_group_logs(logs: list[Path], sha: str, texts: LogTexts | None = None, *,
                       assays: dict[str, dict] | None = None,
                       required_records: dict[str, list[str]] | None = None) -> list[Path]:
    """Harvest only complete passing groups; never recover selected grid points. `texts`,
    `assays` and `required_records` are the run's, read once."""
    required_records = required_records_at(sha) if required_records is None else required_records
    assays = source_assays(ROOT, sha) if assays is None else assays
    by_group: dict[str, list[Path]] = {}
    for log in logs:
        by_group.setdefault(measurement_log_group(log), []).append(log)
    accepted = []
    for group, members in sorted(by_group.items()):
        reasons = []
        points = {
            int(m.group(1)) for log in members if (m := re.search(r"\.p([012])\.log$", log.name))
        }
        if points and points != {0, 1, 2}:
            reasons.append(f"incomplete sample grid: {sorted(points)}")
        if not any(not log.name.endswith((".recheck.log", ".interim.log", ".confirm.log")) for log in members):
            reasons.append("no first-pass log")
        try:
            check_logs(members, sha, texts)
            merged_records(members, sha=sha, required_records=required_records, assays=assays, texts=texts)
        except (SystemExit, ValueError, KeyError) as error:
            reasons.append(str(error))
        if reasons:
            print(f"passing-only skipped whole group {group}: {'; '.join(reasons)}")
        else:
            accepted.extend(members)
    return sorted(accepted)


def require_frozen_collection_decisions(logs: list[Path], texts: LogTexts | None = None) -> None:
    """New collection needs frozen decision evidence, never inferred from legacy logs.

    Named boundary records are diagnostic and cannot establish a passing range.
    A deterministic exact fixture carries its one successful comparison in the
    frozen source context. It has no sampling decision.
    The current family protocol has no independent confirmation allocation, so
    confirmations cannot be collected as passing evidence under that protocol.

    A pass/fail group (Type I error, power, uniformity, SBC, posterior agreement,
    precision, a reported-only or probe cell) measures no coverage record and makes
    no coverage decision. Its log is collected as a gate-ledger row when it carries
    the one frozen context (which `audit_logs` checks against the family at the
    measured commit) and its tests passed, at least one and none failing; it never
    becomes a coverage record.
    """
    for log in logs:
        if is_confirmation_log(log):
            raise SystemExit(f"{log.name}: confirmation has no allocated decision protocol")
        text = _log_text(log, texts, strict=True)
        contexts = [line for line in text.splitlines() if line.startswith("measurement-decision-context ")]
        decisions = [line for line in text.splitlines() if line.startswith("measurement-decision ")]
        records = [json.loads(line.partition(" ")[2]) for line in text.splitlines()
                   if line.startswith("measurement-record ")]
        if len(contexts) != 1:
            raise SystemExit(f"{log.name}: collection requires one frozen decision context")
        if not records and not decisions:
            results = CARGO_RESULT.findall(text)
            passed = sum(int(n) for _, n, _ in results)
            failed = sum(int(f) for _, _, f in results)
            if not results or passed == 0 or failed:
                raise SystemExit(f"{log.name}: collection requires allocated decision evidence")
            continue
        for record in records:
            if record.get("role") == "named_boundary":
                continue
            if record.get("role") == "exact_fixture":
                try:
                    coverage_decision_logs.require_exact_comparison(record)
                except ValueError as error:
                    raise SystemExit(f"{log.name}: {error}") from error
                continue
            if "decision_protocol" not in record:
                raise SystemExit(f"{log.name}: statistical record lacks decision protocol")
            validate_point_decision(record)


def load_records(
    sha: str,
    log_dir: Path = LOG_DIR,
    smoke: bool = False,
    verify_logs: bool = True,
    allow_gate_only: bool = False,
    selected_logs: list[Path] | None = None,
    allow_empty: bool = False,
    rejected: dict[str, dict] | None = None,
    texts: LogTexts | None = None,
    assays: dict[str, dict] | None = None,
    required_records: dict[str, list[str]] | None = None,
) -> dict[str, dict]:
    """The records the logs measured. `texts`, `assays` (at `sha`) and `required_records`
    are the run's, read once; each is read here when not given."""
    if not log_dir.is_dir():
        raise SystemExit(f"missing {log_dir}: run assurance/measurement.sh first")
    logs = sorted(log_dir.glob("*.log")) if selected_logs is None else selected_logs
    if not logs and allow_empty:
        return {}
    if texts is None:
        texts = log_texts(logs)
    if not smoke:
        require_frozen_collection_decisions(logs, texts)
    if verify_logs and not smoke:
        logs = drop_failed_confirmations(logs, texts)
        check_logs(logs, sha, texts)
    if not verify_logs and not smoke:
        try:
            coverage_decision_logs.audit_logs(logs, sha, texts=texts)
        except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
            raise SystemExit(f"invalid frozen-family decision log: {error}") from error
    records = merged_records(
        logs,
        smoke,
        None if smoke or not verify_logs else sha,
        required_records=None if smoke else (
            required_records_at(sha) if required_records is None else required_records),
        assays=source_assays(ROOT, None) if smoke else (
            source_assays(ROOT, sha) if assays is None else assays),
        rejected=rejected,
        texts=texts,
    )
    for group, rejection in sorted((rejected or {}).items()):
        print(f"rejected group {group} ({len(rejection['ids'])} record(s) left out): "
              + "; ".join(rejection["reasons"]))
    # A pass/fail-only re-run (the record-less groups) measures no record but still
    # refreshes the group ledger; --keep-not_measured keeps every existing record.
    if not records and allow_gate_only and gate_ledger(logs, sha, texts):
        return records
    if not records:
        raise SystemExit(
            f"no measurement-record lines in {log_dir}: nothing measured, so nothing to commit"
            if not rejected else "every group with measurement records was rejected"
        )
    for record in records.values():
        record["measurement_sha"] = sha
    return records


def toml_value(key: str, value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and key != "id":
        return repr(value)
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {toml_value(k, v)}" for k, v in value.items()) + " }"
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return "[\n" + "".join(f"  {toml_value(key, item)},\n" for item in value) + "]"
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(key, item) for item in value) + "]"
    text = str(value)
    if any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        raise ValueError("TOML strings cannot contain Unicode surrogate code points")
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


FINGERPRINT_INPUTS = ("crates", "python", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "rust-toolchain")


def stamp_fingerprints(records: dict[str, dict], sha: str, log_dir: Path = LOG_DIR,
                       *, selected_logs: list[Path] | None = None, texts: dict[Path, str] | None = None,
                       definitions: dict[str, dict] | None = None, groups=None) -> None:
    """Stamp each record with the fingerprint of its test target in the tree.

    Only a tree equal to HEAD in everything a fingerprint reads, measured at HEAD,
    can say what the measurement depended on; logs stamped with another `--sha`
    carry no fingerprint and stay owed to a probe or a re-measurement.

    `texts` are the logs' texts (`log_texts`), `definitions` the source assays at `sha`
    and `groups` the measurement groups, each read once per run by the caller."""
    head = strict_git_head(ROOT)
    if sha != head or not records:
        return
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal", "--", *FINGERPRINT_INPUTS],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    if dirty:
        raise SystemExit(
            "the sources a record's fingerprint reads differ from HEAD, so these logs do not "
            "describe a commit; commit first (or pass --sha):\n  " + "\n  ".join(dirty)
        )
    from evidence_earning import measurement_binding
    from measurement_runner import RunEvidence, bind_records, record_runs
    from nix_evidence_build import Progress

    with Progress(f"collector: fingerprint {len(records)} record(s)"):
        fp = measurement_status.tree_fingerprinter()
        fingerprints = measurement_status.identity_fingerprints(list(records.values()), fp)
    if selected_logs is None:
        runs = record_runs(log_dir)
    else:
        runs = {}
        for log in selected_logs:
            stem = log.name.removesuffix(".log").removesuffix(".recheck").removesuffix(".interim")
            for line in _log_text(log, texts, strict=True).splitlines():
                if line.startswith("measurement-record "):
                    rid = json.loads(line.partition(" ")[2])["id"]
                    runs.setdefault(rid, set()).add(stem)
    if definitions is None:
        definitions = source_assays(ROOT, sha)
    if missing := sorted(rid for rid in definitions.keys() & records.keys() if not fingerprints.get(rid)):
        raise ValueError(f"source-owned measurement has unresolved dependencies: {missing}")
    todo = [rid for rid in records if fingerprints.get(rid)]
    for rid in todo:
        records[rid]["fingerprint"] = fingerprints[rid]
    if not todo:
        return
    evidence = RunEvidence(ROOT, log_dir, groups)
    witnesses: dict[str, dict] = {}

    def witness(stem: str) -> dict:
        if stem not in witnesses:
            witnesses[stem] = json.loads((log_dir / f"{stem}.publication.json").read_text(encoding="utf-8"))
        return witnesses[stem]

    def item(rid: str) -> dict:
        rec = records[rid]
        entry = {"id": rid, "kind": "measurement", "binding": measurement_binding(rec), "test": rec["test"],
                 "dgp": rec.get("dgp", ""), "stems": frozenset(runs.get(rid, set()))}
        if assay := definitions.get(rid):
            if (rec.get("result_unit") != assay["unit"] or measurement_product(rec) != assay["product"]
                    or rec["test"] != assay["test"] or measurement_points(rec) != assay["points"]):
                raise ValueError(f"{rid}: measurement differs from its defining Rust assay")

            def check(built: dict, rid=rid, assay=assay) -> None:
                release = built.get("release")
                if release is None:
                    raise ValueError(f"{rid}: source-owned measurement requires the exact release measurement")
                binary = str(Path(release["output"]) / release["binary"])
                for stem in runs[rid]:
                    seen = witness(stem)
                    if (seen["sha"] != sha or seen["binary"] != binary
                            or seen["test"] != assay["test"].rsplit("::", 1)[1]
                            or [":".join(assay["unit"]), assay["product"], rid] not in seen["assays"]):
                        raise ValueError(f"{rid}: measurement publication witness differs from its exact run")

            entry["check"] = check
            entry["fields"] = {"measurement_publication": {
                key: assay[key] for key in ("unit", "product", "test", "target", "points")}}
        return entry

    published = bind_records(ROOT, sha, [item(rid) for rid in todo], evidence, fp, label="collector")
    for rid, (ref, _) in published.items():
        records[rid]["dependency_manifest"] = ref


def existing_records() -> dict[str, dict]:
    return {rec["id"]: rec for rec in measurement_status.load_records(OUT)}


def keep_not_measured(measured: dict[str, dict]) -> dict[str, dict]:
    """Existing records the logs did not re-measure; their status stays an annotation."""
    return {rid: rec for rid, rec in existing_records().items() if rid not in measured}


@contextlib.contextmanager
def registry_lock(path: Path):
    """Serialize registry read/merge/replace across collectors for the same checkout."""
    handle = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        os.close(handle)


def write_registry(records: dict[str, dict], out: Path = OUT, *, prune_probes: bool = True) -> None:
    from evidence_earning import python_measurement
    if any(python_measurement(record) for record in records.values()):
        raise ValueError("measurement requires a Rust assay")
    lines = [HEADER]
    for rid in sorted(records):
        rec = records[rid]
        lines.append("[[record]]")
        for key in FIELDS:
            if key not in rec:
                raise SystemExit(f"record {rid} is missing {key}; re-run the coverage tests")
            lines.append(f"{key} = {toml_value(key, rec[key])}")
            if key == "measurement_sha" and rec.get("fingerprint"):
                lines.append(f"fingerprint = {toml_value('fingerprint', rec['fingerprint'])}")
                if rec.get('dependency_manifest'):
                    lines.append(f"dependency_manifest = {toml_value('dependency_manifest', rec['dependency_manifest'])}")
            if key == "role":
                lines += [
                    f"{opt} = {toml_value(opt, rec[opt])}"
                    for opt in OPTIONAL_FIELDS
                    if rec.get(opt) is not None
                ]
        lines.append("")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        write_text(temporary, "\n".join(lines))
        if out.exists():
            temporary.chmod(out.stat().st_mode & 0o777)
        os.replace(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)
    if out == OUT and prune_probes:
        # Probe rows describe a measurement; a record measured again or removed
        # leaves its old rows describing nothing.
        dropped = measurement_probe.prune_attestations(list(records.values()))
        if dropped:
            print(f"dropped {dropped} probe attestation(s) of measurements this registry replaces")


def conditional_record_dgp_labels(path: Path) -> set[str]:
    """Exact literal labels emitted by two-branch RecordKey DGP expressions.

    Comments and unrelated strings cannot establish a DGP reference. Both
    branches must be literal labels; arbitrary computed expressions do not resolve.
    """
    from test_evidence import rust_items

    code = rust_items(path)[0].code
    pattern = r'\bdgp\s*:\s*if\s+[^{};]+\{\s*"([^"\\]+)"\s*\}\s*else\s*\{\s*"([^"\\]+)"\s*\}'
    return {label for pair in re.findall(pattern, code) for label in pair}


MEASUREMENT_OWNER_FIELDS = frozenset(
    {
        "estimator",
        "source",
        "source_symbol",
        "evidence_test",
        "evidence_assertion",
    }
)


def measurement_estimator_evidence_problems(cell: dict, root: Path = ROOT) -> list[str]:
    """Verification owners require real native code and non-ignored asserting proof.

    This ownership declaration never changes selectable estimator names or grants
    measurement to another method. Native execution/current records remain required.
    """
    from capability_source import assertion_problems, nontest_rust
    from test_evidence import static_rust_test

    entries = cell.get("measurement_estimators", [])
    if not isinstance(entries, list):
        return ["measurement_estimators must be an evidence list"]
    errors = []
    seen = set()
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or set(entry) != MEASUREMENT_OWNER_FIELDS
            or any(not isinstance(value, str) or not value for value in entry.values())
        ):
            errors.append(
                "measurement_estimators entries require exact nonempty native/evidence fields"
            )
            continue
        name = entry["estimator"]
        if name in seen or name in cell.get("estimators", []):
            errors.append(f"duplicate verification measurement owner {name}")
        seen.add(name)
        source, test = root / entry["source"], root / entry["evidence_test"]
        if (
            not entry["source"].startswith("crates/")
            or "/src/" not in entry["source"]
            or source.suffix != ".rs"
            or not source.is_file()
            or not source.resolve().is_relative_to(root.resolve())
        ):
            errors.append(f"{name}: verification native source must exist inside crates/*/src")
        elif not re.search(r"\b" + re.escape(entry["source_symbol"]) + r"\b", nontest_rust(source)):
            errors.append(f"{name}: native source symbol is absent outside comments/tests")
        if (
            not entry["evidence_test"].startswith("crates/")
            or test.suffix != ".rs"
            or not test.is_file()
            or not test.resolve().is_relative_to(root.resolve())
        ):
            errors.append(f"{name}: native verification ownership evidence must exist")
        else:
            errors.extend(
                f"{name}: {error}"
                for error in static_rust_test(test, entry["evidence_assertion"]).problems
            )
            errors.extend(
                f"{name}: {error}"
                for _, error in assertion_problems(test, entry["evidence_assertion"])
            )
    return errors


def verification_measurement_estimators(cell: dict) -> set[str]:
    """Declared algorithm identities, separate from public estimator selectors."""
    entries = cell.get("measurement_estimators", [])
    if not isinstance(entries, list):
        return set()
    return {
        entry["estimator"]
        for entry in entries
        if isinstance(entry, dict)
        and set(entry) == MEASUREMENT_OWNER_FIELDS
        and all(isinstance(value, str) and value for value in entry.values())
    }


def validation_record_problem(record: dict) -> str | None:
    """A record binds its validation mode and a shared-test structure into its identity."""
    schema, validation = record.get("validation_schema"), record.get("validation")
    if schema != 2 or validation not in {"not_applicable", "none", "cheap", "full"}:
        return "invalid validation schema or mode"
    markers = [part.removeprefix("v2_validation_") for part in str(record.get("id", "")).split(".") if part.startswith("v2_validation_")]
    if markers != [validation]:
        return "validation mode does not match versioned record identity"
    structures = [part.removeprefix("v2_structure_") for part in str(record.get("id", "")).split(".") if part.startswith("v2_structure_")]
    # A structure that shares a test with the fixed graph is named in the id.
    named = [record["structure"]] if record.get("structure") in ("accepted", "graph_posterior") else []
    if structures != named:
        return "structure does not match versioned record identity"
    return None


def resolved_record_validation(record: dict) -> str | None:
    """The validation a well-formed record stamps; never guessed."""
    return None if validation_record_problem(record) else record.get("validation")


def supported_record_structure(cell: dict, record: dict) -> str:
    """The `structure` a record of `cell` carries (an explicit graph is keyed `fixed`)."""
    structure = cell.get("structure")
    return structure if structure in ("accepted", "graph_posterior") else "fixed"


def supported_record_matches(cell: dict, record: dict) -> bool:
    """Exact support coordinates and declared estimator ownership, never axes alone."""
    structure = supported_record_structure(cell, record)
    validation = resolved_record_validation(record)
    if validation not in {"none", "cheap", "full"} or cell.get("validation") != validation:
        return False
    return (
        record.get("query"),
        record.get("graph_class"),
        record.get("inference"),
        record.get("structure"),
    ) == (
        cell.get("query"),
        cell.get("graph_class"),
        cell.get("inference"),
        structure,
    ) and record.get("estimator") in (
        set(cell.get("estimators", [])) | verification_measurement_estimators(cell)
    )


def supported_cells() -> list[dict]:
    """The matrix units the compiler lowers, with the estimators their recipes admit."""
    import derived_units

    return list(derived_units.matrix().values())


def sync_supported_cells(
    records: dict[str, dict],
    only_cells: dict[tuple[str, str, str, str, str], list[str]] | None = None,
) -> int:
    """Validate the supported cells' verification measurement ownership; write nothing.

    A cell's records are the ones whose test executed it (`assurance/unit_index.json`), so a
    cell binds no list. `--only-cell` names cells and the records they must own."""
    seen: set[tuple[str, str, str, str, str]] = set()
    for cell in supported_cells():
        cell_key = (
            cell["query"],
            cell["graph_class"],
            cell["structure"],
            cell["inference"],
            cell["validation"],
        )
        if only_cells is not None and cell_key not in only_cells:
            continue
        seen.add(cell_key)
        errors = measurement_estimator_evidence_problems(cell)
        if "measurement" in cell:
            errors.append("binds a measurement list; records attach by execution")
        for rid in (only_cells or {}).get(cell_key, []):
            rec = records.get(rid)
            if rec is None or not supported_record_matches(cell, rec):
                errors.append(f"record {rid} is absent or not owned by the cell")
        if errors:
            raise SystemExit(f"supported cell {cell_key}: {errors}")
    if only_cells is not None and seen != only_cells.keys():
        raise SystemExit(f"unknown --only-cell coordinates: {sorted(only_cells.keys() - seen)}")
    return 0


def owed_updates(existing: dict[str, dict], measured: dict[str, dict],
                 replacements: list[str]) -> tuple[dict[str, dict], list[str]]:
    """Remeasure owed IDs, preserving current evidence co-emitted by the same group."""
    collisions = [existing[rid] for rid in measured.keys() & existing.keys()]
    if not collisions:
        return measured, replacements
    current = measurement_status.tree_fingerprints(collisions)
    allowed = set(replacements) | {rid for rid, manifest in current.items() if manifest is None}
    updates = {rid: rec for rid, rec in measured.items() if rid not in current or rid in allowed}
    return updates, sorted(allowed)


def append_attested_records(
    existing: dict[str, dict],
    measured: dict[str, dict],
    *,
    mode: str = "--append-attested",
    replace_ids: list[str] | None = None,
) -> dict[str, dict]:
    """Preserve old evidence except explicitly named, freshly measured records."""
    allowed = set(replace_ids or [])
    invalid = sorted(allowed - (existing.keys() & measured.keys()))
    if invalid:
        raise SystemExit(
            "--replace-record requires each ID in both existing and new evidence:\n  "
            + "\n  ".join(invalid)
        )
    collisions = sorted((existing.keys() & measured.keys()) - allowed)
    if collisions:
        raise SystemExit(f"{mode} refuses existing record ids:\n  " + "\n  ".join(collisions))
    return {**existing, **measured}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", help="commit the logs were measured at (default: HEAD)")
    parser.add_argument(
        "--inspect-legacy-logs", action="store_true",
        help="read-only inspection of legacy logs; does not collect, rewrite or attest evidence",
    )
    parser.add_argument(
        "--append-attested",
        action="store_true",
        help="append new attested records without deleting existing, possibly stale rows; "
        "requires --only-cell and does not rewrite the global gate ledger",
    )
    parser.add_argument(
        "--only-cell",
        action="append",
        default=[],
        metavar="QUERY:GRAPH:STRUCTURE:INFERENCE:VALIDATION=ID,ID",
        help="exact supported cell and record IDs to sync when appending (repeat per cell)",
    )
    parser.add_argument(
        "--defer-generated",
        action="store_true",
        help="with --no-cells, collect evidence only; regenerate support assets after the final harvest",
    )
    parser.add_argument(
        "--no-cells",
        action="store_true",
        help="do not validate support cells",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="append only new record IDs, preserving existing rows and gate evidence even when stale",
    )
    parser.add_argument(
        "--owed-completions-from", type=int, metavar="BYTE_OFFSET",
        help="collect completed owed groups from this run, preserving existing current records",
    )
    parser.add_argument(
        "--passing-only",
        action="store_true",
        help="with --keep-existing, harvest only whole completed passing groups; retain failures in logs",
    )
    parser.add_argument(
        "--replace-record",
        action="append",
        default=[],
        metavar="ID",
        help="with --keep-existing, permit fresh evidence to replace this existing record (repeatable)",
    )
    parser.add_argument(
        "--keep-not_measured",
        dest="keep_attested",
        action="store_true",
        help="keep every existing record the logs do not re-measure",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="collect a wiring smoke run's lines into the scratch registry --out",
    )
    parser.add_argument(
        "--allow-removal",
        nargs="+",
        default=[],
        metavar="ID",
        help="record ids the registry holds that this run is allowed to drop "
        "(without --keep-not_measured the registry becomes exactly the logs)",
    )
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR, help="logs to collect")
    parser.add_argument("--out", type=Path, help="scratch registry path (with --smoke only)")
    args = parser.parse_args()
    if args.owed_completions_from is not None and not (args.keep_existing and args.passing_only):
        raise SystemExit("--owed-completions-from requires --keep-existing and --passing-only")
    if args.inspect_legacy_logs:
        if (args.append_attested or args.only_cell or args.defer_generated or args.no_cells
            or args.keep_existing or args.passing_only or args.replace_record or args.keep_attested
            or args.smoke or args.allow_removal or args.out):
            raise SystemExit("--inspect-legacy-logs cannot be combined with collection options")
        if not args.log_dir.is_dir():
            raise SystemExit(f"missing {args.log_dir}")
        logs = sorted(args.log_dir.glob("*.log"))
        if not logs:
            raise SystemExit("no logs to inspect")
        for log in logs:
            problems, stamps = log_problems(log)
            print(f"{log.name}: stamps={','.join(sorted(stamps)) or '<none>'}; "
                  + ("; ".join(problems) if problems else "no group failure detected"))
        print("legacy inspection only; no records or attestations written")
        return 0
    if args.defer_generated and not args.no_cells:
        raise SystemExit("--defer-generated requires --no-cells")
    if args.passing_only and not args.keep_existing:
        raise SystemExit("--passing-only requires --keep-existing")
    if args.replace_record and not args.keep_existing:
        raise SystemExit("--replace-record requires --keep-existing")
    if args.keep_existing and (
        args.keep_attested or args.append_attested or args.allow_removal
    ):
        raise SystemExit(
            "--keep-existing forbids --keep-not_measured/--append-attested/--allow-removal"
        )
    if args.append_attested and (args.keep_attested or args.no_cells or not args.only_cell):
        raise SystemExit(
            "--append-attested requires --only-cell and forbids --keep-not_measured/--no-cells"
        )
    if args.only_cell and not args.append_attested:
        raise SystemExit("--only-cell is only valid with --append-attested")
    only_cells = {}
    for raw in args.only_cell:
        coordinate, separator, id_list = raw.partition("=")
        parts = tuple(coordinate.split(":"))
        ids = id_list.split(",") if separator else []
        if (
            len(parts) != 5
            or any(not part for part in parts)
            or not ids
            or any(not rid for rid in ids)
        ):
            raise SystemExit(f"bad --only-cell coordinate: {raw}")
        if parts in only_cells or len(set(ids)) != len(ids):
            raise SystemExit(f"duplicate --only-cell coordinate or record ID: {raw}")
        only_cells[parts] = ids
    if args.smoke or args.out:
        if not (args.smoke and args.out):
            raise SystemExit("--smoke and --out go together: a smoke run writes a scratch registry")
        if args.out.resolve() == OUT.resolve():
            raise SystemExit(f"--smoke never writes {OUT.relative_to(ROOT)}")
        sha = strict_git_head(ROOT)
        records = load_records(sha, args.log_dir, smoke=True)
        write_registry(records, args.out)
        print(
            f"wrote {len(records)} smoke records to {args.out} (not a registry; measures nothing)"
        )
        return 0
    sha = (
        args.sha
        or strict_git_head(ROOT)
    )
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SystemExit(f"measurement SHA must be 40 hex, got {sha!r}")
    collection_logs = sorted(args.log_dir.glob("*.log"))
    if args.owed_completions_from is not None:
        collection_logs = completed_owed_logs(args.log_dir, sha, args.owed_completions_from)
        if not collection_logs:
            print("no complete passing owed groups from this run")
            return 0
    completed_count = len(collection_logs)
    # Read once for the run: every log's text, the source assays and the obligations at
    # `sha`, each passed to every check that reads them.
    from nix_evidence_build import Progress
    with Progress(f"collector: read {len(collection_logs)} log(s), the source assays and obligations"):
        texts = log_texts(collection_logs)
        assays = source_assays(ROOT, sha)
        required = required_records_at(sha)
    if args.passing_only:
        with Progress(f"collector: check {len(collection_logs)} log(s) by group"):
            collection_logs = passing_group_logs(collection_logs, sha, texts, assays=assays,
                                                 required_records=required)
    incomplete_harvest = args.owed_completions_from is not None and len(collection_logs) < completed_count
    if incomplete_harvest and not collection_logs:
        raise SystemExit("none of the completed groups passed collection checks")
    rejected: dict[str, dict] = {}
    records = load_records(
        sha,
        args.log_dir,
        allow_gate_only=args.keep_attested or args.keep_existing,
        selected_logs=collection_logs,
        allow_empty=args.passing_only,
        rejected=rejected,
        texts=texts,
        assays=assays,
        required_records=required,
    )
    with registry_lock(OUT):
        status = publish_collection(
            args, records, sha, only_cells, collection_logs, incomplete_harvest, rejected,
            texts=texts, assays=assays,
        )
    if rejected:
        print(f"collected the other groups; rejected {len(rejected)} group(s) whose records "
              "differ from their defining Rust assays (their existing records stay as they were)")
        return 1
    return status


def publish_collection(
    args, records, sha, only_cells, collection_logs, incomplete_harvest, rejected=None, *,
    texts: LogTexts | None = None, assays: dict[str, dict] | None = None,
) -> int:
    if args.owed_completions_from is not None:
        records, args.replace_record = owed_updates(existing_records(), records, args.replace_record)
    stamp_fingerprints(records, sha, args.log_dir, selected_logs=collection_logs, texts=texts,
                       definitions=assays)
    if args.append_attested:
        existing = existing_records()
        records = append_attested_records(existing, records)
    elif args.keep_existing:
        existing = existing_records()
        replacements = args.replace_record
        if args.passing_only:
            unknown = set(replacements) - existing.keys()
            if unknown:
                raise SystemExit(
                    "--replace-record does not exist in old evidence: " + ", ".join(sorted(unknown))
                )
            deferred = set(replacements) - records.keys()
            if deferred:
                print(
                    f"passing-only deferred {len(deferred)} replacements whose groups did not complete successfully"
                )
            replacements = [rid for rid in replacements if rid in records]
        records = append_attested_records(
            existing, records, mode="--keep-existing", replace_ids=replacements
        )
        print(
            f"preserved {len(existing) - len(set(replacements))} existing records; replaced {len(set(replacements))} explicitly named records with fresh evidence"
        )
    elif not args.keep_attested:
        existing = existing_records()
        # A rejected group measured nothing this run can state: its existing records stay
        # unchanged (at their own measurement_sha) instead of being deleted or refreshed.
        retained = {rid for rejection in (rejected or {}).values() for rid in rejection["ids"]}
        records = {**{rid: existing[rid] for rid in retained if rid in existing}, **records}
        removals = set(args.allow_removal)
        dropped = sorted(existing.keys() - records.keys() - removals)
        if dropped:
            raise SystemExit(
                f"the logs do not re-measure {len(dropped)} record(s) the registry holds, so this "
                "run would silently delete them (a renamed or unrun group?). Run the missing "
                "groups, use --keep-not_measured, or name each id in --allow-removal:\n  "
                + "\n  ".join(dropped)
            )
    if args.keep_attested:
        kept = keep_not_measured(records)
        print(f"kept {len(kept)} existing records the logs did not re-measure")
        records = {**kept, **records}
    write_registry(records)
    print(f"wrote {len(records)} records to {OUT.relative_to(ROOT)} at {sha}")
    if args.append_attested:
        sync_supported_cells(records, only_cells)
        print(f"appended {len(records) - len(existing)} records; validated the selected supported cells")
        subprocess.run([sys.executable, str(GENERATOR)], cwd=ROOT, check=True)
        return 0
    previous = (
        {g["group"]: g for g in load_toml(GATES).get("gate", [])}
        if (args.keep_attested or args.keep_existing) and GATES.is_file()
        else None
    )
    write_gate_ledger(
        gate_ledger(collection_logs, sha, texts),
        previous,
    )
    print(f"wrote the record-less group ledger to {GATES.relative_to(ROOT)}")
    if not args.no_cells:
        sync_supported_cells(records)
        print("validated the supported cells")
    if args.defer_generated:
        print("deferred generated support assets; evidence registries are preserved")
    else:
        subprocess.run([sys.executable, str(GENERATOR)], cwd=ROOT, check=True)
    if incomplete_harvest:
        print("collected the valid groups; some completed groups failed collection checks")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
