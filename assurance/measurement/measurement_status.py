#!/usr/bin/env python3
"""Calibration status of the coverage records: an annotation on support, a currency check for CI.

A coverage record in `assurance/measurement/records.toml` was measured at some state of
the code. Its `dependency_manifest` is `pass:measurement:<id>` (`scripts/claim_passes.py`):
one file, updated in place, listing what its `test` target depended on when it was
measured. A record is

* `current`            its manifest still matches the tree
                       (`scripts/evidence_manifests.py`), or a passing probe
                       attestation (`assurance/measurement/measurement_probe_attestations.toml`) of
                       its measurement has a manifest that still matches, or a written
                       carry based on an executed receipt attests the inputs;
* `probe_flagged`      not current, and its measurement stored replicate digests,
                       so `assurance/measurement/measurement_probe.py` can reproduce them;
* `measurement_flagged` not current and nothing to probe: only a re-measurement
                       (`assurance/measurement.sh`) makes it current.

A record without a manifest is never current through its measurement.

What is flagged, and why, is the one list the measurement queue runs
(`bash assurance/measurement.sh --owed`). A flagged item has one reason:

* `no_record`           a registered coverage study lacks its own record, or an interval route has no coverage record of its own: a supported
                        interval route of a lowered unit with no measured record, whether
                        records are linked to its capability unit in
                        `assurance/unit_index.json` or none is; and an open ledger row
                        (`assurance/measurement/pending_measurement.toml`, `assurance/measurement/unmeasured_statements.toml`,
                        or a supported coordinate whose estimator grid is not measured) whose
                        named gate groups have produced no record yet, so the flagged run
                        executes them (a row that names no group is flagged and `unwired`);
* `missing_gate`        a pass/fail study lacks a passing receipt for its protocol;
* `stale_gate`          a recorded pass cannot be carried to the working tree;
* `inputs_changed`      a coverage record whose manifest no longer matches the tree (or
                        that has none);
* `probe_mismatch`      a coverage record with a probe attestation that does not cover the
                        tree (a failing or other-tree probe row).

What is owed comes from what the compiler lowers: only a capability record that is a lowered
unit (`derived_units.lowered`) owes its interval routes. A supported interval route is measured
by the coverage records `assurance/unit_index.json` links to its capability unit (or its unit
reports no interval); a route with neither is `unmapped` in `intervals` and cannot be queued. An
interval route of a record that is not a lowered unit is resolved to the lowered unit producing
its interval (`interval_producers.py`) and owes nothing of its own; one that does not resolve is a
`--check` problem. Calibration status never changes support and never refuses a route. Measurement is
measured on a development machine; CI and releases only check, through `--check`,
that nothing is flagged.

    python3 assurance/measurement/measurement_status.py status            # counts, then the flagged ids
    python3 assurance/measurement/measurement_status.py status --flagged  # every flagged item, one per line: record ids, then
                                                            #   `route:<capability record>/<route>` for a route with no record
    python3 assurance/measurement/measurement_status.py status --json     # machine-readable
    python3 assurance/measurement/measurement_status.py intervals         # per interval route, including flagged measurements and refusals
    python3 assurance/measurement/measurement_status.py justify --record ID --reason REASON --author AUTHOR
    python3 assurance/measurement/measurement_status.py backlog           # cells whose interval has no measurement yet
    python3 assurance/measurement/measurement_status.py readiness         # which of those have measurement wiring
    python3 assurance/measurement/measurement_status.py plan              # records owning coverage ids, with their status
    python3 assurance/measurement/measurement_status.py --check           # shape, and nothing flagged (exit 1 otherwise)

The `justify` command records a written carry in `assurance/measurement/measurement_judgments.toml`.
It keeps the measurement, any bounded probe and one judgment span: the judgment covers the whole
of the anchor to the tree, lists the changed inputs it covers, and a new judgment replaces the span
(`scripts/carry_spans.py`). Reports list the records carried by judgment. `--check` is the currency check CI and
releases run: it exits 1 on a malformed coverage record, on an interval route of a record that
is not a lowered unit and resolves to none, and on any flagged item (a record whose
inputs changed or that has no manifest, a probe that does not cover the tree, an interval
route with no record). It executes nothing.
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
import collections
import functools
import json
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import measurement_probe as probe
import measurement_judgments as judgments
from carry_spans import head_commit, make_span
from _repo import REPO_ROOT as ROOT
from _repo import read_text
from evidence_fingerprint import Fingerprinter, coverage_fingerprint
from _repo import parse_toml
from _source_cache import frozen_sources, run_memo

RECORDS = ROOT / "assurance" / "measurement" / "records.toml"

CURRENT = "current"
PROBE_OWED = "probe_flagged"
MEASUREMENT_OWED = "measurement_flagged"
STATUSES = (CURRENT, PROBE_OWED, MEASUREMENT_OWED)
JUDGED = re.compile(r"judgment:([1-9][0-9]*):[0-9a-f]{64}")


@dataclass(frozen=True)
class Status:
    status: str
    via: str  # "measurement" | "probe" | "judgment" | ""
    carry_spans: int = 0


def load_records(path: Path = RECORDS) -> list[dict]:
    if not path.is_file():
        return []
    return parse_toml(read_text(path)).get("record", [])


def load_attestations(path: Path = probe.ATTESTATIONS) -> list[dict]:
    if not path.is_file():
        return []
    return parse_toml(read_text(path)).get("attestation", [])


def tree_fingerprinter(
    root: Path = ROOT, metadata: dict | None = None
) -> Fingerprinter:
    """The fingerprinter measurement compares with: platform-independent, since a
    record is measured on one machine and read on others."""
    if metadata is not None:
        return Fingerprinter(root, metadata, platform=False)
    memo = run_memo("measurement_tree_fingerprinter")
    if root not in memo:
        memo[root] = Fingerprinter(root, metadata, platform=False)
    return memo[root]


def identity_fingerprints(
    records: list[dict], fp: Fingerprinter
) -> dict[str, str | None]:
    """record id -> dependency-closure fingerprint of its test target: the identity a new
    measurement or probe is stamped with (currency is decided by manifests)."""
    by_test: dict[tuple[str, str], str | None] = {}
    out: dict[str, str | None] = {}
    for rec in records:
        key = (str(rec.get("test", "")), str(rec.get("dgp", "")))
        if key not in by_test:
            by_test[key] = coverage_fingerprint(fp, rec)
        out[str(rec.get("id"))] = by_test[key]
    return out


def tree_fingerprints(records: list[dict], root: Path = ROOT) -> dict[str, str | None]:
    """Record id -> the measurement, probe or written carry that makes the record current."""
    from evidence_earning import (
        measurement_binding,
        measurement_digest,
        probe_binding,
        python_measurement,
    )
    from evidence_manifests import run_checker

    checker = run_checker(root)
    carried, _ = judgments.load(root)
    carried_ids = {rid for rid, _ in carried}
    legacy_inputs = None
    attestations_by_id = judgments.by_record(
        load_attestations(
            root / "assurance/measurement/measurement_probe_attestations.toml"
        )
    )
    out: dict[str, str | None] = {}
    # The verdict of a record depends on the record and the tree alone, so one frozen run
    # decides each record once however many readers ask.
    decided = run_memo("measurement_tree_fingerprints")
    for rec in records:
        now = None
        judgment = None
        if python_measurement(rec):
            out[str(rec.get("id"))] = None
            continue
        memo_key = root, json.dumps(rec, sort_keys=True, default=str)
        if memo_key in decided:
            out[str(rec.get("id"))] = decided[memo_key]
            continue
        if reference := rec.get("dependency_manifest"):
            bound = measurement_binding(rec)
            if checker.check(bound, reference, first_failure=True)["current"]:
                now = "manifest:" + reference
        if now is None:
            for row in attestations_by_id.get(rec.get("id"), []):
                if (
                    row.get("dependency_manifest")
                    and probe.covers(rec, row)
                    and _same_platform(root, rec, row)
                    and checker.check(
                        probe_binding(row),
                        row["dependency_manifest"],
                        first_failure=True,
                    )["current"]
                ):
                    now = "manifest:" + row["dependency_manifest"]
                    break
        if now is None and rec.get("id") in carried_ids:
            judgment = carried.get((rec.get("id"), measurement_digest(rec)))
            if judgment:
                try:
                    prior_probes = attestations_by_id.get(rec.get("id"), [])
                    latest = judgment["carry"]["to_fingerprint"]
                    _, reviewed = judgments.review(checker, rec, judgment, prior_probes)
                    if reviewed != latest:
                        legacy_inputs = legacy_inputs or tree_fingerprinter(root)
                        _, reviewed = judgments.review(
                            checker, rec, judgment, prior_probes, legacy=legacy_inputs
                        )
                    if reviewed == latest:
                        now = f"judgment:1:{reviewed}"
                except judgments.REVIEW_ERRORS:
                    pass
        out[str(rec.get("id"))] = decided[memo_key] = now
        _release(checker, rec, attestations_by_id.get(rec.get("id"), []), judgment)
    from evidence_items import save_digests

    save_digests(root)
    return out


def _release(checker, rec: dict, probes: list[dict], judgment: dict | None) -> None:
    """Drop what a decided record's manifests hold: each is read for its own record only, and a
    later reader loads it again."""
    refs = [
        rec.get("dependency_manifest"),
        *(row.get("dependency_manifest") for row in probes),
        *(
            (judgment or {}).get(field)
            for field in ("measurement_receipt", "probe_receipt")
        ),
    ]
    for ref in refs:
        manifest = checker.manifests.pop(ref, None) if isinstance(ref, str) else None
        if manifest is not None:
            checker.items.cache.pop(("selected", id(manifest["inputs"])), None)


def _same_platform(root: Path, rec: dict, row: dict) -> bool:
    """A probe replays digests, so it speaks for a measurement of its own platform only."""
    from evidence_platforms import stored_platform

    earned = stored_platform(root, rec.get("dependency_manifest"))
    probed = stored_platform(root, row.get("dependency_manifest"))
    return earned is None or probed is None or earned == probed


def covered_by_probe(rec: dict, rows: list[dict], now: str | None) -> bool:
    """A passing probe of exactly this measurement whose manifest is current (`now`)."""
    return bool(now) and any(
        probe.covers(rec, row)
        and row.get("dependency_manifest")
        and "manifest:" + row["dependency_manifest"] == now
        for row in rows
    )


def classify(
    records: list[dict], attestations: list[dict], fingerprints: dict[str, str | None]
) -> dict[str, Status]:
    """record id -> status; `fingerprints` holds the `manifest:<ref>` that makes each record
    current now (`tree_fingerprints`), or `None`."""
    rows: dict[str, list[dict]] = {}
    for row in attestations:
        rows.setdefault(str(row.get("record_id", "")), []).append(row)
    out: dict[str, Status] = {}
    for rec in records:
        rid = str(rec.get("id"))
        now = fingerprints.get(rid)
        stored = (
            "manifest:" + rec["dependency_manifest"]
            if rec.get("dependency_manifest")
            else None
        )
        if now and stored == now:
            out[rid] = Status(CURRENT, "measurement")
        elif covered_by_probe(rec, rows.get(rid, []), now):
            out[rid] = Status(CURRENT, "probe", 1)
        elif now and (carry := JUDGED.fullmatch(now)):
            out[rid] = Status(CURRENT, "judgment", int(carry[1]))
        elif probe.stored_prefixes(rec):
            out[rid] = Status(PROBE_OWED, "")
        else:
            out[rid] = Status(MEASUREMENT_OWED, "")
    return out


def active_records(root: Path = ROOT, records: list[dict] | None = None) -> list[dict]:
    """Current-protocol records, including those still owed."""
    from collect_coverage_records import active_measurements, source_assays

    if records is None:
        records = load_records(root / "assurance" / "measurement" / "records.toml")
    return active_measurements(records, source_assays(root))


def current_ids(root: Path = ROOT, *, records: list[dict] | None = None) -> list[str]:
    """Ids of the records that are current in the tree at `root`: the set the runtime snapshot carries."""
    records = active_records(root, records)
    statuses = classify(
        records,
        load_attestations(
            root / "assurance" / "measurement" / "measurement_probe_attestations.toml"
        ),
        tree_fingerprints(records, root=root),
    )
    return sorted(rid for rid, s in statuses.items() if s.status == CURRENT)


def summary(statuses: dict[str, Status]) -> dict[str, int]:
    counts = {name: 0 for name in STATUSES}
    for s in statuses.values():
        counts[s.status] += 1
    counts["current_by_probe"] = sum(1 for s in statuses.values() if s.via == "probe")
    counts["current_by_judgment"] = sum(
        1 for s in statuses.values() if s.via == "judgment"
    )
    return counts


# ---------------------------------------------------------------- interval routes
CALIBRATED = "calibrated"
OUTSIDE_MEASURED_SCOPE = "outside_measured_scope"
MEASURED_BELOW_NOMINAL = "measured_below_nominal"
NOT_MEASURED = "not_measured"
UNMAPPED = "unmapped"  # no record, no allocated slot, no group: it cannot be owed
NO_INTERVAL = "no_interval"  # the route is declared to publish no interval
# Another lowered unit listing the same route owns its interval records: owed once, there.
OWNED_ELSEWHERE = "owned_elsewhere"
INTERVAL_STATES = (
    CALIBRATED,
    OUTSIDE_MEASURED_SCOPE,
    MEASURED_BELOW_NOMINAL,
    MEASUREMENT_OWED,
    NOT_MEASURED,
    UNMAPPED,
    NO_INTERVAL,
    OWNED_ELSEWHERE,
)
CAPABILITY_RECORDS = ROOT / "assurance" / "support" / "capability_records.toml"
NO_INTERVAL_REPORTED = "no_interval_reported"


def load_unit_index() -> dict[tuple[str, str], dict] | None:
    """(kind, id) -> the unit assurance/unit_index.json records: its linked coverage records
    (`measurement`) and its `state`."""
    if not (ROOT / "assurance" / "unit_index.json").is_file():
        return None
    import unit_index

    return unit_index.load(ROOT)


def lowered_units() -> set[str]:
    """The capability units the compiler lowers (`derived_units.lowered`)."""
    import derived_units

    return derived_units.lowered(ROOT)


def interval_route_problems(root: Path = ROOT) -> list[str]:
    """Interval routes of capability records that are not lowered units and do not resolve to
    the lowered unit producing their interval (`interval_producers`): neither owed nor dropped,
    reported here."""
    import interval_producers

    return [
        f"capability_records.toml {route}: an interval route of a record that is not a lowered unit "
        "resolves to no lowered unit (interval_producers.py)"
        for route in interval_producers.unresolved_interval_routes(
            interval_producers.load_capability(root),
            lowered_units(),
            interval_producers.load_code(root),
        )
    ]


def interval_state(
    allocated: list[str],
    by_id: dict[str, dict],
    attesting_ids: set[str] | None = None,
) -> str:
    """The calibration annotation of one interval route.

    * `not_measured`          none of the coverage records the route's record allocates exists;
    * `measured_below_nominal` a measured record misses its nominal band at some grid point;
    * `measurement_flagged`   linked records exist but none currently attests the unit;
    * `outside_measured_scope` the current records pass but some linked or allocated
                               records are stale or missing;
    * `calibrated`            every linked or allocated record is current and passes.
    """
    present = [rid for rid in allocated if rid in by_id]
    if not present:
        return NOT_MEASURED
    current = (
        present
        if attesting_ids is None
        else [rid for rid in present if rid in attesting_ids]
    )
    if any(by_id[rid].get("boundary") for rid in current):
        return MEASURED_BELOW_NOMINAL
    if not current:
        return MEASUREMENT_OWED
    if len(current) < len(allocated):
        return OUTSIDE_MEASURED_SCOPE
    return CALIBRATED


def split_group(spec: str) -> tuple[str, str]:
    """`<test file>: <test filter>` (or just `<test file>`) -> (head, filter)."""
    head, _, test_filter = spec.partition(": ")
    return head, test_filter


def recorded_groups(records: list[dict]) -> set[str]:
    """Match live records to their actual Cargo targets and exact test selection."""
    from collections import defaultdict

    import measurement_groups as runner

    exact = defaultdict(list)
    whole = defaultdict(list)
    for group in runner.gate_groups():
        if (spec := group.spec) is None:
            continue
        if spec.tests is None:
            whole[spec.package, spec.target].append(group)
        else:
            for test in spec.tests:
                exact[spec.package, spec.target, test].append(group)
    measured = set()
    for record in records:
        selector = runner.measurement_selector(record["test"])
        if selector is None:
            continue
        for group in (*exact[selector], *whole[selector[:2]]):
            if group.label not in measured and runner.measures_current_protocol(
                group, record
            ):
                measured.add(group.label)
    return measured


def interval_routes(
    capability: list[dict],
    records: list[dict],
    index: dict[tuple[str, str], dict] | None = None,
    attesting_ids: set[str] | None = None,
    lowered: set[str] | None = None,
    assay_owners: set[str] | None = None,
    publishers: dict[tuple[str, str], set[str]] | None = None,
) -> list[dict]:
    """One row per supported route of a lowered unit that reports an interval, with its
    annotation.

    Only a capability record that is a lowered unit (`lowered`, by default the capability units
    of the unit index) has rows: what is owed comes from what the compiler lowers. Any other
    record's interval route is resolved to the lowered unit producing it
    (`interval_producers`), and one that does not resolve is a `--check` problem
    (`interval_route_problems`). A route is measured by the coverage records the unit index
    links to its unit, and publishes no interval when its unit reports none; a record's own
    `coverage_records` list allocates nothing. A route with no measured record is `unmapped`.

    A route several lowered units list is owed once, by the units that own an interval assay
    (`assay_owners`, the capability units a gate group declares one for) or already hold an
    interval record: a unit with neither is `owned_elsewhere` for that route and names those
    units in `owners`. The same holds for a route whose code publishes its interval under
    other lowered units (`publishers`, by record and route), when every one of them owns an
    interval assay."""
    if lowered is None:
        lowered = {ident for kind, ident in (index or {}) if kind == "capability"}
    by_id = {str(rec.get("id")): rec for rec in records}
    rows = []
    for rec in capability:
        if str(rec["id"]) not in lowered:
            continue
        claim = rec.get("inference_claim")
        unit = index.get(("capability", str(rec["id"]))) if index is not None else None
        current = attesting_ids
        if unit is not None and "measurement_current" in unit:
            linked_current = set(unit["measurement_current"])
            current = linked_current if current is None else linked_current & current
        for route in rec.get("routes") or []:
            if route.get("reason_code") or (route.get("claim") or claim) != "interval":
                continue
            no_interval = route.get("no_interval_reason") or (
                unit is not None
                and unit["state"]["measurement"] == NO_INTERVAL_REPORTED
            )
            allocated = list(unit["measurement"]) if unit is not None else []
            if no_interval:
                allocated = []
            else:
                allocated = [
                    rid
                    for rid in allocated
                    if rid not in by_id
                    or by_id[rid].get("interval_method") not in (None, "", "none")
                ]
            row = {
                "record": str(rec["id"]),
                "route": str(route.get("name", "")),
                "allocated": len(allocated),
                "measured": sum(1 for rid in allocated if rid in by_id),
                "missing_slots": [rid for rid in allocated if rid not in by_id],
            }
            if no_interval:
                row["state"] = NO_INTERVAL
            elif allocated:
                row["state"] = interval_state(allocated, by_id, current)
            elif unit is not None and unit["state"]["measurement"]:
                row["state"] = NOT_MEASURED
            else:
                row["state"] = UNMAPPED
            rows.append(row)
    owners: dict[str, list[str]] = collections.defaultdict(list)
    owning = set(assay_owners or ())
    for row in rows:
        if row["allocated"] or (row["record"] in owning and row["state"] != NO_INTERVAL):
            owners[row["route"]].append(row["record"])
    for row in rows:
        if (
            not row["allocated"]
            and row["record"] not in owning
            and row["state"] in (NOT_MEASURED, UNMAPPED)
            and owners.get(row["route"])
        ):
            row["state"] = OWNED_ELSEWHERE
            row["owners"] = sorted(owners[row["route"]])
    for row in rows:
        published = (publishers or {}).get((row["record"], row["route"]), set())
        if (
            published
            and not row["allocated"]
            and row["record"] not in owning
            and row["record"] not in published
            and row["state"] in (NOT_MEASURED, UNMAPPED)
            and published <= owning
        ):
            row["state"] = OWNED_ELSEWHERE
            row["owners"] = sorted(published)
    return rows


def route_publishers(
    capability: list[dict], lowered: set[str]
) -> dict[tuple[str, str], set[str]]:
    """The capability units whose code publishes each interval route of a lowered record: the
    units the route's own name resolves to, or else those the functions it covers resolve to
    (`interval_producers.resolve`)."""
    import interval_producers

    code = interval_producers.load_code(ROOT)

    def units(name: str) -> set[str]:
        row = interval_producers.resolve("", name, set(), code)
        return {ident for kind, ident in row.units if kind == "capability"}

    out: dict[tuple[str, str], set[str]] = {}
    for rec, route in interval_producers.interval_routes(capability):
        if str(rec["id"]) not in lowered:
            continue
        name = str(route.get("name", ""))
        found = units(name)
        if not found:
            crate = name.partition(".")[0]
            for cover in route.get("covers") or []:
                found |= units(f"{crate}.{cover}")
        if found:
            out[str(rec["id"]), name] = found
    return out


def interval_assay_owners() -> set[str]:
    """The capability units a gate group declares an interval assay for."""
    import measurement_groups as runner

    prefix = "capability:"
    return {
        owner.removeprefix(prefix)
        for group in runner.gate_groups()
        if group.spec is not None
        for owner, _, assay in group.spec.assays
        if owner.startswith(prefix) and not runner.POINT_RECORD_ID.match(assay)
    }


def cmd_intervals(args: argparse.Namespace) -> int:
    capability = parse_toml(read_text(CAPABILITY_RECORDS)).get("record", [])
    records = load_records()
    index = load_unit_index() or {}
    candidate_ids = set()
    for rec in capability:
        unit = index.get(("capability", str(rec["id"])))
        if unit is not None:
            candidate_ids.update(unit.get("measurement_current", unit["measurement"]))
    # A measurement cannot attest a route unless its unit also has a current link.
    candidate_records = [
        record
        for record in records
        if record["id"] in candidate_ids
        and record.get("interval_method") not in (None, "", "none")
    ]
    current = (
        set(current_ids(records=candidate_records)) if candidate_records else set()
    )
    lowered = lowered_units()
    rows = interval_routes(
        capability,
        records,
        index,
        current,
        lowered,
        interval_assay_owners(),
        route_publishers(capability, lowered),
    )
    counts = collections.Counter(row["state"] for row in rows)
    if args.json:
        json.dump({"counts": dict(counts), "routes": rows}, sys.stdout, indent=2)
        print()
        return 0
    print(
        "interval routes: "
        + ", ".join(f"{counts[name]} {name}" for name in INTERVAL_STATES)
        + f" of {len(rows)}"
    )
    for row in rows:
        print(
            f"  {row['state']}: {row['record']} / {row['route']} "
            f"({row['measured']}/{row['allocated']} records)"
        )
    return 0


# ---------------------------------------------------------------- what is owed
NO_RECORD = "no_record"
INPUTS_CHANGED = "inputs_changed"
PROBE_MISMATCH = "probe_mismatch"
OWED_REASONS = (NO_RECORD, INPUTS_CHANGED, PROBE_MISMATCH, "missing_gate", "stale_gate")
ROUTE_PREFIX = "route:"


def record_reason(rec: dict, rows: list[dict], now: str | None) -> str:
    """Why a record that is not current is owed: a probe attestation that does not cover
    the tree is `probe_mismatch`; changed inputs or no manifest, `inputs_changed`."""
    if rows and not covered_by_probe(rec, rows, now):
        return PROBE_MISMATCH
    return INPUTS_CHANGED


def owed_items(
    records: list[dict],
    attestations: list[dict],
    fingerprints: dict[str, str | None],
    route_rows: list[dict],
) -> list[dict]:
    """Everything the measurement task owes, each item with exactly one reason.

    * a record not current (`inputs_changed`, or `probe_mismatch`);
    * an interval route of a lowered unit with no measured record (`no_record`): the route
      itself when no record is linked to its capability unit (`unwired`), or a linked record id
      no record exists for."""
    statuses = classify(records, attestations, fingerprints)
    by_record: dict[str, list[dict]] = {}
    for row in attestations:
        by_record.setdefault(str(row.get("record_id", "")), []).append(row)
    items: list[dict] = []
    for rec in records:
        rid = str(rec.get("id"))
        if statuses[rid].status != CURRENT:
            items.append(
                {
                    "kind": "record",
                    "id": rid,
                    "reason": record_reason(
                        rec, by_record.get(rid, []), fingerprints.get(rid)
                    ),
                    "has_manifest": bool(rec.get("dependency_manifest")),
                    "groups": [],
                }
            )
    seen_slots: set[str] = set()
    for route in route_rows:
        if route["state"] not in (NOT_MEASURED, UNMAPPED):
            continue
        if not route["missing_slots"]:
            items.append(
                {
                    "kind": "route",
                    "id": f"{ROUTE_PREFIX}{route['record']}/{route['route']}",
                    "reason": NO_RECORD,
                    "groups": [],
                    "unwired": True,
                }
            )
            continue
        for slot in route["missing_slots"]:
            if slot not in seen_slots:
                seen_slots.add(slot)
                items.append(
                    {"kind": "slot", "id": slot, "reason": NO_RECORD, "groups": []}
                )
    return items


def owed_counts(items: list[dict]) -> dict[str, int]:
    counts = {reason: 0 for reason in OWED_REASONS}
    for item in items:
        counts[item["reason"]] += 1
    return counts


LEDGER = "ledger"


def ledger_rows(root: Path = ROOT) -> list[dict]:
    """Every open ledger row with the gate groups that measure it, as `{"id", "groups"}`.

    A cell owed to measurement (`assurance/measurement/pending_measurement.toml`) and a published uncertainty
    statement no measurement covers (`assurance/measurement/unmeasured_statements.toml`) each name `groups`:
    the `<test file>: <test filter>` gate groups whose coverage records close the row. A row
    that names none is unwired."""
    sources = (
        (
            "assurance/measurement/pending_measurement.toml",
            "pending",
            lambda row: f"pending:{row['row']}",
        ),
        (
            "assurance/measurement/unmeasured_statements.toml",
            "statement",
            lambda row: f"statement:{row['route']}: {row['statement']}",
        ),
    )
    rows = []
    for name, table, identify in sources:
        path = root / name
        if path.is_file():
            for row in parse_toml(read_text(path)).get(table, []):
                rows.append(
                    {
                        "id": identify(row),
                        "groups": [str(g) for g in row.get("groups", [])],
                    }
                )
    return rows


def backlog_rows() -> list[dict]:
    """Every supported coordinate with no measured estimator grid, with the gate groups
    `readiness` lists as candidates for it (by the coordinate's query, graph, structure and
    inference). A coordinate no group is named for is unwired."""
    groups = measurement_groups()
    return [
        {"id": "cell:" + " / ".join(key), "groups": candidate_groups(key, groups)}
        for key in not_measured_coordinates()
    ]


def ledger_items(rows: list[dict], records: list[dict]) -> list[dict]:
    """The rows whose named groups have produced no record yet, each an owed item.

    A row owes the groups that have no record; a group whose records exist but are not current is
    already owed through those records. A row that names no group is owed and `unwired`: nothing
    can measure it."""
    items = []
    measured = recorded_groups(records)
    for row in rows:
        unmeasured = [spec for spec in row["groups"] if spec not in measured]
        if unmeasured or not row["groups"]:
            items.append(
                {
                    "kind": LEDGER,
                    "id": row["id"],
                    "reason": NO_RECORD,
                    "groups": unmeasured,
                    "unwired": not row["groups"],
                }
            )
    return items


def current_owed() -> tuple[list[dict], dict[str, Status], dict[str, int]]:
    # Reading the tree is all this does: one stat snapshot serves every cached reader.
    with frozen_sources():
        return _current_owed()


def _current_owed() -> tuple[list[dict], dict[str, Status], dict[str, int]]:
    import measurement_groups as runner

    records = active_records()
    attestations = load_attestations()
    fingerprints = tree_fingerprints(records)
    statuses = classify(records, attestations, fingerprints)
    capability = parse_toml(read_text(CAPABILITY_RECORDS)).get("record", [])
    route_rows = interval_routes(
        capability,
        records,
        load_unit_index(),
        {rid for rid, row in statuses.items() if row.status == CURRENT},
        (lowered := lowered_units()),
        interval_assay_owners(),
        route_publishers(capability, lowered),
    )
    items = owed_items(records, attestations, fingerprints, route_rows)
    items += ledger_items(ledger_rows() + backlog_rows(), records)
    items += runner.group_items(runner.gate_groups(), records)
    return items, statuses, summary(statuses)


def cmd_status(args: argparse.Namespace) -> int:
    items, statuses, counts = current_owed()
    reasons = owed_counts(items)
    carried = {rid: row.via for rid, row in sorted(statuses.items()) if row.carry_spans}
    if args.json:
        json.dump(
            {
                "counts": counts,
                "owed_by_reason": reasons,
                "records": {r: s.status for r, s in sorted(statuses.items())},
                "carry_spans": carried,
                "owed": items,
            },
            sys.stdout,
            indent=2,
        )
        print()
    elif args.owed:
        for item in items:
            print(item["id"])
    else:
        print(
            f"measurement records: {counts[CURRENT]} current "
            f"({counts['current_by_probe']} by probe, {counts.get('current_by_judgment', 0)} by judgment), "
            f"{counts[PROBE_OWED]} probe flagged, "
            f"{counts[MEASUREMENT_OWED]} measurement flagged of {len(statuses)}"
        )
        for rid, via in carried.items():
            print(f"  carried by {via}: {rid}")
        never = sum(1 for i in items if i["kind"] == "record" and not i["has_manifest"])
        print(
            f"owed: {len(items)} item(s): "
            + ", ".join(f"{reasons[name]} {name}" for name in OWED_REASONS)
            + f" ({never} record(s) have no manifest)"
        )
        for item in items:
            print(f"  {item['reason']}: {item['id']}")
    return 0


def cmd_justify(args: argparse.Namespace) -> int:
    """Carry a flagged measurement by one written judgment over its whole span, replacing any earlier."""
    from evidence_earning import measurement_digest
    from evidence_manifests import Checker

    if not args.reason.strip() or not args.author.strip():
        print("FAIL: a judgment needs a reason and an author", file=sys.stderr)
        return 2
    ids = set(args.record)
    records = [record for record in load_records() if record["id"] in ids]
    missing = ids - {record["id"] for record in records}
    if missing:
        print(
            f"FAIL: no such coverage records: {', '.join(sorted(missing))}",
            file=sys.stderr,
        )
        return 2
    ledger, problems = judgments.load(ROOT)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    attestations = judgments.by_record(load_attestations())
    current = set(current_ids(records=records))
    checker = Checker(ROOT)
    head = head_commit(ROOT)
    updates = {}
    for record in records:
        rid = record["id"]
        key = (rid, measurement_digest(record))
        if rid in current:
            problems.append(f"{rid}: the measurement is already current")
            continue
        try:
            prior_probes = attestations.get(rid, [])
            row = ledger.get(key) or judgments.new_anchor(checker, record, prior_probes)
            start, reviewed = judgments.review(checker, record, row, prior_probes)
            span = make_span(
                "judgment",
                start,
                reviewed,
                args.reason.strip(),
                args.author.strip(),
                from_commit=record.get("measurement_sha"),
                to_commit=head,
                input_scope="manifest",
                covers=judgments.changed_inputs(checker, record, row),
            )
            updates[key] = {**row, "carry": span}
        except judgments.REVIEW_ERRORS as error:
            problems.append(f"{rid}: {error}")
    if problems:
        print(
            "FAIL: measurement judgments were not saved:\n  " + "\n  ".join(problems),
            file=sys.stderr,
        )
        return 1
    try:
        judgments.write(ROOT, updates)
    except judgments.REVIEW_ERRORS as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    for row in updates.values():
        print(
            f"  justified: {row['record_id']} ({len(row['carry']['covers'])} changed input(s) covered)"
        )
    return 0


# ---------------------------------------------------------------- inventories
BACKLOG_REASON = "estimator_grid_not_measured"
AXES = ("query", "graph_class", "structure", "inference")


def not_measured_coordinates() -> dict[tuple[str, ...], list[dict]]:
    """Cells whose derived measurement reason (`unit_index.measurement_reason`) says no
    coverage record measures their estimator grid, by coordinate."""
    import derived_units
    import gate_support
    import unit_index

    cells = list(derived_units.matrix().values())
    indexed = unit_index.load()
    grouped: dict[tuple[str, ...], list[dict]] = collections.defaultdict(list)
    for cell in cells:
        unit = indexed.get(("matrix", gate_support.cell_ident(cell)), {})
        if unit.get("measurement_reason") == BACKLOG_REASON:
            grouped[tuple(cell[axis] for axis in AXES)].append(cell)
    return dict(sorted(grouped.items()))


def cmd_backlog(args: argparse.Namespace) -> int:
    grouped = not_measured_coordinates()
    print(
        f"measurement backlog: {sum(map(len, grouped.values()))} cells without a measurement "
        f"across {len(grouped)} coordinates"
    )
    for key, cells in grouped.items():
        print(f"  {' / '.join(key)}: {len(cells)}")
    return 0


def _slug(value: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", value).lower()


def _phrase(label: str, phrase: str, *, static_graph: bool = False) -> bool:
    """Underscore-delimited components are tokens: dag does not match cpdag or the dag of temporal_dag."""
    normalized = re.sub(r"[^a-z0-9_]+", "_", label.lower())
    token = _slug(phrase)
    for match in re.finditer(
        r"(?<![a-z0-9])" + re.escape(token) + r"(?![a-z0-9])", normalized
    ):
        if static_graph and normalized[: match.start()].endswith("temporal_"):
            continue
        return True
    return False


def measurement_groups() -> list[tuple[str, str]]:
    """(head, test filter) of every gate group, from assurance/measurement/measurement_groups.toml."""
    from measurement_runner import load_groups

    return [
        (g.label.partition(": ")[0], g.label.partition(": ")[2])
        for g in load_groups(ROOT)
    ]


@functools.cache
def _indexed_groups() -> dict[tuple[str, ...], frozenset[str]]:
    """The measurement groups the unit index assigns to the cells of each coordinate."""
    import unit_index

    found: dict[tuple[str, ...], set[str]] = collections.defaultdict(set)
    for (kind, ident), unit in unit_index.load().items():
        if kind == "matrix":
            found[tuple(ident.split("/")[: len(AXES)])].update(
                unit.get("measurement_groups", [])
            )
    return {key: frozenset(labels) for key, labels in found.items()}


def candidate_groups(key: tuple[str, ...], groups: list[tuple[str, str]]) -> list[str]:
    """Groups whose name matches the coordinate's query, graph and inference, or that the unit
    index assigns to a cell of the coordinate: candidates, never proof of fit."""
    query, graph, structure, inference = key
    static = graph in {"Dag", "Cpdag", "Pag", "Admg"}
    assigned = _indexed_groups().get(tuple(key), frozenset())
    out = []
    for head, test_filter in groups:
        label = f"{head}: {test_filter}" if test_filter else head
        posterior_route = structure != "graph_posterior" or _phrase(label, structure)
        if label in assigned and posterior_route:
            out.append(label)
            continue
        if (
            _phrase(label, query)
            and _phrase(label, graph, static_graph=static)
            and _phrase(label, inference)
            # A graph-posterior coordinate is measured by a group that executes the posterior
            # route; the group of the same graph class given as a structure does not.
            and (structure != "graph_posterior" or _phrase(label, structure))
        ):
            out.append(label)
    return out


def cmd_readiness(args: argparse.Namespace) -> int:
    grouped = not_measured_coordinates()
    groups = measurement_groups()
    print(
        f"measurement readiness: {len(grouped)} not_measured coordinates; no measurement test executed"
    )
    for key in grouped:
        candidates = candidate_groups(key, groups)
        print(f"  {' / '.join(key)}: {len(candidates)} candidate group(s)")
        for label in candidates:
            print(f"    {label}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    capability = parse_toml(read_text(CAPABILITY_RECORDS)).get("record", [])
    records = load_records()
    statuses = classify(records, load_attestations(), tree_fingerprints(records))
    by_id = {str(rec.get("id")) for rec in records}
    owners = [rec for rec in capability if rec.get("coverage_records")]
    print(f"capability records owning coverage ids: {len(owners)}")
    for rec in owners:
        ids = [str(x) for x in rec["coverage_records"]]
        measured = [rid for rid in ids if rid in by_id]
        current = [rid for rid in measured if statuses[rid].status == CURRENT]
        print(
            f"  {rec['id']} ({rec.get('inference_claim')}): {len(ids)} allocated, "
            f"{len(measured)} measured, {len(current)} current"
        )
    return 0


# ---------------------------------------------------------------- shape check
def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _sanitize(label: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in label).strip("_")


def _resolves(root: Path, spec: str, collector) -> bool:
    """Does `<file>::<item>` name a function (or a macro-table entry, or a dgp label) that file defines, or
    `<fixture dir>::<table>` a table of that conformance fixture's expected values?"""
    if "::" not in spec:
        return False
    rel, fn = spec.rsplit("::", 1)
    path = root / rel
    if path.is_dir():
        # A conformance fixture: the item is a table of its expected values.
        expected = path / "expected.json"
        return expected.is_file() and f'"{fn}"' in expected.read_text(encoding="utf-8")
    if not path.is_file():
        return False
    text = path.read_text(errors="ignore", encoding="utf-8")
    if path.suffix != ".rs":
        return False
    if re.search(rf"fn\s+{re.escape(fn)}\s*[(<]", text):
        return True
    if re.search(r'dgp:\s*"' + re.escape(fn) + r'"', text):
        return True
    if re.search(r'"' + re.escape(fn) + r'"', text):
        return True
    if fn in collector.conditional_record_dgp_labels(path):
        return True
    if re.search(rf"\buse\b[^;]*\b{re.escape(fn)}\b[^;]*;", text):
        import test_evidence

        target = test_evidence.target_root(path)
        if target and any(
            item.kind == "fn" and item.name == fn
            for module in test_evidence.target_files(target[0].resolve())
            for item in test_evidence.rust_items(module)[1]
        ):
            return True
    return "macro_rules!" in text and bool(re.search(rf"\b{re.escape(fn)}\b", text))


def _unit_interval(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= float(value) <= 1
    )


def record_shape_problems(
    rec: dict, collector, root: Path, *, resolves=_resolves
) -> list[str]:
    """Why one coverage record is malformed; empty when its shape is sound.

    Shape only: which fields exist, that the grid is internally consistent and that the
    summary is the governing grid point's. Whether a measured rate is acceptable is a
    measurement reading, never a shape problem."""
    problems: list[str] = []
    rid = str(rec.get("id", ""))
    label = f"coverage_records.toml {rid}"
    from evidence_earning import python_measurement

    if python_measurement(rec):
        return [f"{label}: measurement requires a Rust assay"]
    if problem := collector.validation_record_problem(rec):
        problems.append(f"{label}: {problem}")
    missing = [key for key in collector.FIELDS if key not in rec]
    if missing:
        return [*problems, f"{label}: missing {', '.join(missing)}"]
    test = str(rec["test"])
    test_fn = test.rsplit("::", 1)[-1]
    if "fingerprint" in rec and not re.fullmatch(
        r"[0-9a-f]{64}", str(rec["fingerprint"])
    ):
        problems.append(f"{label}: fingerprint must be a sha256 hex digest")
    expected = (
        f"cov.{_snake(rec['query'])}.{_snake(rec['graph_class'])}."
        f"{str(rec['inference']).lower()}.{rec['interval_method']}."
        f"l{round(float(rec['nominal']) * 100)}.{test_fn}"
    )
    if rid != expected and not rid.startswith(expected + "."):
        problems.append(f"{label}: id does not match its fields ({expected}[.<label>])")
    # A schema-2 id carries its validation mode (and a structure named beside the fixed graph) as segments of their
    # own (`.v2_<mode>`) ahead of any label; the label after them is sanitized like any other.
    suffix = rid[len(expected) + 1 :] if rid.startswith(expected + ".") else ""
    suffix = re.sub(r"^(?:v2_[a-z_]+(?:\.|$))+", "", suffix)
    if suffix and _sanitize(suffix) != suffix:
        problems.append(f"{label}: record label is not sanitized")
    sha = str(rec["measurement_sha"])
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        problems.append(f"{label}: measurement_sha must be 40 lowercase hex")
    elif set(sha) == {"0"}:
        problems.append(
            f"{label}: measurement_sha is the zero SHA; nothing was measured"
        )
    for field in ("observed", "mcse", "nominal", "unidentified_mass_max"):
        if not _unit_interval(rec[field]):
            problems.append(f"{label}: {field} not in [0,1]")
    if int(rec["replicates"]) < 1:
        problems.append(f"{label}: replicates must be positive")
    if int(rec["n_min"]) < 1 or int(rec["n_max"]) < int(rec["n_min"]):
        problems.append(f"{label}: measured row-count range is empty")
    if not resolves(root, test, collector):
        problems.append(f"{label}: test {test} does not resolve")
    if not resolves(root, str(rec["dgp"]), collector):
        problems.append(f"{label}: dgp {rec['dgp']} does not resolve")
    role, boundary = str(rec["role"]), bool(rec["boundary"])
    grid = rec["grid"]
    expected_points = collector.measurement_points(rec)
    if rec.get("fixed_design") is not None and (
        rec["fixed_design"] is not True or not rec.get("result_unit")
    ):
        problems.append(f"{label}: a fixed design requires an exact Rust owner")
    if (
        not isinstance(grid, list)
        or len(grid) != len(expected_points)
        or not all(isinstance(p, dict) for p in grid)
    ):
        return [
            *problems,
            f"{label}: grid must hold one measurement per sample-size grid point "
            f"{expected_points}; re-measure with assurance/measurement.sh",
        ]
    if any(not collector.grid_fields_valid(p, rec) for p in grid):
        return [
            *problems,
            f"{label}: grid points must carry exactly {', '.join(collector.GRID_ENTRY_FIELDS)}",
        ]
    if [int(p["point"]) for p in grid] != expected_points:
        problems.append(f"{label}: expected grid points {expected_points} in order")
    probe = rec.get("probe")
    fixture_replays = (
        role == "exact_fixture"
        and rec.get("interval_method") == "none"
        and isinstance(probe, dict)
        and collector.repeated_exact_fixture(
            grid, [probe.get(f"p{point}") for point in expected_points]
        )
    )
    if not fixture_replays and any(
        int(lo["n_max"]) >= int(hi["n_min"])
        for lo, hi in zip(grid, grid[1:], strict=False)
    ):
        problems.append(
            f"{label}: grid sample sizes must strictly increase point to point"
        )
    if (int(rec["n_min"]), int(rec["n_max"])) != (
        min(int(p["n_min"]) for p in grid),
        max(int(p["n_max"]) for p in grid),
    ):
        problems.append(f"{label}: n_min..n_max must span the grid points")
    failing = [p for p in grid if p["boundary"]]
    if boundary != bool(failing):
        problems.append(f"{label}: boundary must be true exactly when a grid point is")
    governing = min(
        failing or grid, key=lambda p: (float(p["observed"]), int(p["point"]))
    )
    if (rec["observed"], rec["mcse"], rec["replicates"]) != (
        governing["observed"],
        governing["mcse"],
        governing["replicates"],
    ):
        problems.append(
            f"{label}: observed / mcse / replicates must be the governing grid point's "
            f"(point {governing['point']})"
        )
    for point in grid:
        where = f"{label} grid point {point['point']}"
        for field in ("observed", "mcse"):
            if not _unit_interval(point[field]):
                problems.append(f"{where}: {field} not in [0,1]")
        if int(point["replicates"]) < 1:
            problems.append(f"{where}: replicates must be positive")
        if int(point["n_min"]) < 1 or int(point["n_max"]) < int(point["n_min"]):
            problems.append(f"{where}: measured row-count range is empty")
        if str(point["role"]) not in collector.ROLES:
            problems.append(f"{where}: unknown role {point['role']}")
    if "probe" in rec:
        table = rec["probe"]
        exact = role == "exact_fixture"
        prefixes = (1,) if exact else collector.DIGEST_PREFIXES
        if not (
            isinstance(table, dict)
            and sorted(table) == [f"p{point}" for point in expected_points]
            and all(
                isinstance(digests, dict)
                and digests
                and (not exact or set(map(str, digests)) == {"1"})
                and all(
                    str(k).isdigit()
                    and int(k) in prefixes
                    and isinstance(v, str)
                    and re.fullmatch(r"[0-9a-f]{32}", v)
                    for k, v in digests.items()
                )
                for digests in table.values()
            )
        ):
            problems.append(
                f"{label}: probe must hold "
                + (
                    "the one comparison"
                    if exact
                    else f"prefix digests ({', '.join(map(str, collector.DIGEST_PREFIXES))})"
                )
                + f" for measured points {expected_points}"
            )
    confirmation = rec.get("confirmation")
    stated_range = rec.get("confirmed_passing_range")
    if confirmation is None and stated_range is not None:
        problems.append(
            f"{label}: confirmed_passing_range without the confirmation behind it"
        )
    elif confirmation is not None:
        if not boundary or role == "named_boundary":
            problems.append(
                f"{label}: a confirmation belongs to a boundary record that is not a named boundary"
            )
        if (
            not isinstance(confirmation, list)
            or not confirmation
            or not all(isinstance(p, dict) for p in confirmation)
            or any(not collector.grid_fields_valid(p, rec) for p in confirmation)
        ):
            problems.append(
                f"{label}: confirmation must list points carrying exactly "
                f"{', '.join(collector.GRID_ENTRY_FIELDS)}"
            )
        else:
            indices = [int(p["point"]) for p in confirmation]
            if indices != sorted(set(indices)) or not set(indices) <= set(
                expected_points
            ):
                problems.append(
                    f"{label}: confirmation points must be distinct grid points in order"
                )
            elif stated_range != collector.confirmed_passing_range(grid, confirmation):
                problems.append(
                    f"{label}: confirmed_passing_range must be the contiguous passing run the "
                    "grid and confirmation establish (collect_coverage_records.confirmed_passing_range)"
                )
    if problem := collector.conservative_point_problem(rec):
        problems.append(f"{label}: {problem}")
    if problem := collector.performance_record_problem(rec):
        problems.append(f"{label}: {problem}")
    one_sided = rec.get("one_sided")
    if role == "one_sided":
        if (
            not isinstance(one_sided, dict)
            or sorted(one_sided) != ["side", "target"]
            or one_sided.get("side") not in ("lower", "upper")
            or not isinstance(one_sided.get("target"), str)
            or not one_sided["target"].strip()
        ):
            problems.append(
                f"{label}: a one_sided record must state one_sided = {{ side = "
                '"lower"|"upper", target = "<non-empty>" }'
            )
    elif one_sided is not None:
        problems.append(f"{label}: one_sided on a {role} record")
    roles = {str(p["role"]) for p in grid}
    if len(roles) > 1 and roles != {"gated", "named_boundary"}:
        problems.append(
            f"{label}: grid points carry incompatible roles {sorted(roles)}"
        )
    else:
        expected_role = "named_boundary" if len(roles) > 1 else next(iter(roles))
        if role != expected_role:
            problems.append(
                f"{label}: role {role} is not the grid points' {expected_role}"
            )
    return problems


def ledger_group_problems(rows: list[dict], table: list[dict], root: Path = ROOT) -> list[str]:
    """Ledger rows that name a gate group missing from the group table, or a group whose test
    target or test does not exist."""
    by_label = {group["label"]: group for group in table}
    problems = []
    for row in rows:
        for label in row["groups"]:
            group = by_label.get(label)
            if group is None:
                problems.append(f"{row['id']}: {label} is not in the group table")
                continue
            source = root / "crates" / group["package"] / "tests" / f"{group['target']}.rs"
            if not source.is_file():
                problems.append(f"{row['id']}: {label}: {source.relative_to(root)} does not exist")
                continue
            text = source.read_text(encoding="utf-8")
            for name in group.get("tests", []):
                function = str(name).rpartition("::")[2]
                # A test is a `fn`, or a name a test macro of the file expands into one.
                if not re.search(rf"\b{re.escape(function)}\b", text):
                    problems.append(f"{row['id']}: {label}: no test {function}")
    return problems


def coordinate_group_problems(coordinates, groups: list[tuple[str, str]]) -> list[str]:
    """Not-measured coordinates with no candidate gate group, or a graph posterior coordinate
    offered a candidate that does not measure a graph posterior."""
    problems = []
    for key in coordinates:
        candidates = candidate_groups(key, groups)
        name = " / ".join(key)
        if not candidates:
            problems.append(f"{name}: no candidate group")
        elif key[2] == "graph_posterior" and not all("graph_posterior" in c for c in candidates):
            problems.append(f"{name}: candidate groups that are not graph_posterior: {candidates}")
    return problems


def shape_problems(root: Path = ROOT) -> list[str]:
    """Malformed records of `assurance/measurement/records.toml`; the only thing this script can fail on."""
    import collect_coverage_records as collector

    path = root / "assurance" / "measurement" / "records.toml"
    if not path.is_file():
        return ["assurance/measurement/records.toml missing"]
    records = parse_toml(read_text(path)).get("record", [])
    problems: list[str] = []
    resolves = functools.cache(_resolves)
    for rec in records:
        try:
            problems.extend(
                record_shape_problems(rec, collector, root, resolves=resolves)
            )
        except (KeyError, TypeError, ValueError) as error:
            problems.append(
                f"coverage_records.toml {rec.get('id')}: malformed ({error!r})"
            )
    ids = [rec.get("id") for rec in records]
    if len(set(ids)) != len(ids):
        problems.append("assurance/measurement/records.toml: duplicate record ids")
    return problems + judgments.load(root)[1]


def cmd_check(args: argparse.Namespace) -> int:
    """Currency of the coverage records: well-formed, and none owed. Executes nothing.

    CI and releases run this. An owed record (inputs changed or no manifest, a probe that
    does not cover the tree, or an interval route with no record) is measured on a development
    machine (`bash scripts/test.sh measurement`) and committed. An interval route of a record
    that is not a lowered unit and resolves to no lowered unit (`interval_route_problems`) is a
    problem, never owed and never dropped. Measurement state still never
    changes support or refuses a route; this check only requires the records to be current."""
    status = 0
    group_table = parse_toml(read_text(ROOT / "assurance/measurement/measurement_groups.toml")).get("group", [])
    problems = shape_problems() + interval_route_problems() + ledger_group_problems(
        ledger_rows(), group_table) + coordinate_group_problems(
        not_measured_coordinates(), measurement_groups())
    if problems:
        print("coverage record shape violations:")
        for problem in problems:
            print(" -", problem)
        status = 1
    else:
        print("coverage record shape: ok")
    items, statuses, counts = current_owed()
    if items:
        reasons = owed_counts(items)
        print(
            f"measurement records owed: {len(items)} item(s): "
            + ", ".join(f"{reasons[name]} {name}" for name in OWED_REASONS)
        )
        for item in items[:50]:
            print(f"  {item['reason']}: {item['id']}")
        if len(items) > 50:
            print(
                f"  ... and {len(items) - 50} more (python3 assurance/measurement/measurement_status.py status --owed)"
            )
        print("measure on a development machine: bash scripts/test.sh measurement")
        status = 1
    else:
        print(f"measurement records current: {counts[CURRENT]}")
    if getattr(args, "check_support_docs", False):
        import generate_support_matrix_docs as generator

        current_ids = sorted(
            rid for rid, row in statuses.items() if row.status == CURRENT
        )
        status |= generator.check(attesting_ids=current_ids)
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 on a malformed coverage record or any owed record; executes nothing",
    )
    parser.add_argument(
        "--check-support-docs",
        action="store_true",
        help="also verify the generated support files against this currency result",
    )
    sub = parser.add_subparsers(dest="command")
    status = sub.add_parser("status")
    status.add_argument(
        "--owed",
        "--flagged",
        action="store_true",
        help="print only the ids of the records that are not current",
    )
    status.add_argument(
        "--json",
        action="store_true",
        help="machine-readable counts and per-record status",
    )
    intervals = sub.add_parser("intervals")
    intervals.add_argument(
        "--json",
        action="store_true",
        help="machine-readable counts and per-route state",
    )
    justify = sub.add_parser(
        "justify", help="carry a flagged measurement by written review"
    )
    justify.add_argument(
        "--record", required=True, action="append", help="coverage record ID"
    )
    justify.add_argument("--reason", required=True)
    justify.add_argument("--author", required=True)
    sub.add_parser("backlog")
    sub.add_parser("readiness")
    sub.add_parser("plan")
    args = parser.parse_args(argv)
    if args.check_support_docs and not args.check:
        parser.error("--check-support-docs requires --check")
    if args.check:
        return cmd_check(args)
    handlers = {
        "status": cmd_status,
        "intervals": cmd_intervals,
        "justify": cmd_justify,
        "backlog": cmd_backlog,
        "readiness": cmd_readiness,
        "plan": cmd_plan,
    }
    if args.command not in handlers:
        parser.error("give a subcommand or --check")
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
