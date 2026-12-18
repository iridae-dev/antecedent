#!/usr/bin/env python3
"""Closure of the unit index.

    python3 scripts/gate_evidence_closure.py                 # record closure
    python3 scripts/gate_evidence_closure.py --claims        # publisher claims
    python3 scripts/gate_evidence_closure.py --open          # list open capabilities and cells
    python3 scripts/gate_evidence_closure.py --require-zero  # fail while a capability or cell is open

The record closure fails when:
  * `assurance/unit_index.json` or `assurance/evidence_links.json` is stale or malformed;
  * a unit names a verification pass with no record, a unit eligible for support has no
    current verification evidence, a supported unit has no current pass that exercised it,
    or a recorded verification pass backs no unit;
  * a compiled route produced a result no unit decided, or a route whose unit is decided as it
    executes (a route cell outside the derived capability routes) ran under no traced test;
  * a publisher owes current synthetic performance evidence, or a coverage record has no unit;
  * a unit's measurement reason contradicts its records: it says it measured nothing or
    reports no interval while a record measures it, or it names a boundary record and none
    measures it;
  * a cell declares a `measurement_reason`: it is derived from the cell's interval
    declaration and records (`unit_index.measurement_reason`);
  * an interval publisher has no measurement record or reason, or states no_interval_reported;
  * an `IntervalMethod` has neither a coverage record nor an `interval_method_reasons` reason in
    the shipped coverage table;
  * crate source that can read `antecedent_io_core::unit_calibration` states a measurement
    as a literal (`measurement: "not_measured"`, a `&str` constant of it, or a comparison
    with it) instead of reading its unit's state.

`--claims` fails when a publisher the compiler can reach owes a claim: an `EstimatorId`, a
`PlanRoute` the lowering table or a program family introduces, a cell, a graphless row, a
temporal modality route or an `owner` row of assurance/support/compiled_path.toml without a
verification check and a measurement declaration (a coverage record the unit index links, a
source-owned assay, a reason, or no interval published).

The measurement declaration is an annotation; it never decides whether a unit runs.

Open capabilities are everything a release can neither support nor close for a stated reason:

  capability    a capability record that is not supported and names no closed question, or
                a capability unit the support gate (`gate_support.check_capability`) does
                not find supported, with the gate's missing evidence
  measurement   a measurement row still owed in `assurance/measurement/pending_measurement.toml`
  statement     a published uncertainty statement no measurement covers
                (`assurance/measurement/unmeasured_statements.toml`)
"""

from __future__ import annotations

import functools
import json
import re
import sys
import tomllib
from pathlib import Path

import _paths  # noqa: F401
from _repo import load_toml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

NO_INTERVAL = "no_interval_reported"
UNMEASURED = "estimator_grid_not_measured"
REASONS = {NO_INTERVAL, UNMEASURED}
SUPPORTED = {"supported", "supported_with_limits"}


def problems() -> list[str]:
    import evidence_links as el
    import unit_index as ui
    import unit_sources as us

    out: list[str] = []
    links = el.load()
    verified, receipt_problems = el.verified_projection(links)
    out.extend(receipt_problems)
    if links != verified:
        out.append("assurance/evidence_links.json differs from its verified trace receipts")
    for table in ("passes", "records"):
        for ident, entry in links[table].items():
            for field in ("executed", "refused", "cited", "returned", "declared"):
                for unit in entry.get(field, []):
                    if len(unit) != 2:
                        out.append(f"evidence links: {table} {ident} has a malformed {field} unit")
    data = ui.build(links=links, verified_links=verified)
    fresh = ui.render(data)
    if not ui.OUT.is_file() or ui.OUT.read_text(encoding="utf-8") != fresh:
        out.append("assurance/unit_index.json is stale: run python3 scripts/unit_index.py")
    index = ui.resolve(data)
    coverage = tomllib.loads((ROOT / "assurance/measurement/records.toml").read_text(encoding="utf-8"))
    interval_records = {r["id"] for r in coverage.get("record", [])
                        if r.get("interval_method") not in (None, "", "none")}
    sources = us.claim_sources()
    statuses = ui.candidate_states()
    eligible = {key for key, status in statuses.items() if status in SUPPORTED}
    eligible.update(key for key in sources if key[0] == "direct")
    eligible.update(key for key in ui.construction_units(sources)
                    if ("matrix", key[1].partition("#")[0]) in eligible)
    eligible.update(key for key in index if key[0] == "method")
    recorded = ui.recorded_verification_passes()
    unit_passes = {selector for unit in index.values() for selector in unit["verification"]}
    operation_passes = operation_verification_passes(recorded - unit_passes)
    out.extend(verification_problems(index, recorded, eligible, operation_passes))
    out.extend(performance_problems(index))

    out.extend(reason_problems(index, sources, interval_records))

    # A record that is not current attaches to no unit and stays owed: that is incomplete
    # measurement, not a record without a unit.
    referenced = set(data["records"]) | set(data.get("unadmitted", {})) | el.stale_measurements()
    orphans = sorted(str(r["id"]) for r in coverage.get("record", [])
                     if str(r["id"]) not in referenced)
    for ident in orphans[:20]:
        out.append(f"coverage record {ident}: referenced by no unit")
    if len(orphans) > 20:
        out.append(f"... and {len(orphans) - 20} more coverage records referenced by no unit")

    out.extend(route_problems(verified))

    published = published_intervals(index, coverage.get("record", []),
                                    links.get("historical_observations", {}), links, verified)
    out.extend(interval_problems(
        {key: unit.get("measurement_reason") for key, unit in index.items()}, published,
        {key for key, unit in index.items() if set(unit["measurement"]) & interval_records}))
    out.extend(measurement_literal_problems())
    out.extend(interval_method_problems())
    return out


def reason_problems(index: dict[tuple[str, str], dict], sources: dict[tuple[str, str], dict],
                    interval_records: set[str]) -> list[str]:
    """A unit's measurement reason agrees with its records, and no cell declares one."""
    out = []
    for (kind, ident), unit in sorted(index.items()):
        row = sources.get((kind, ident)) or {}
        reason = unit.get("measurement_reason")
        if kind == "matrix" and "measurement_reason" in row:
            out.append(f"{kind}:{ident}: declares measurement_reason; a cell's reason is derived "
                       "from its interval declaration and records")
        intervals = set(unit["measurement"]) & interval_records
        if reason == UNMEASURED and unit["measurement"]:
            out.append(f"{kind}:{ident}: states {reason} while {len(unit['measurement'])} "
                       "coverage record(s) measure it")
        elif reason == NO_INTERVAL and intervals:
            out.append(f"{kind}:{ident}: states {reason} while {len(intervals)} "
                       "coverage record(s) measure it")
        if reason == "boundary_record" and not unit["measurement"]:
            out.append(f"{kind}:{ident}: states boundary_record and no coverage record measures it")
    return out


def operation_verification_passes(unattached: set[str]) -> set[str]:
    """Current scientific assertions with receipts bound to a named operation's Rust item."""
    import unit_index as ui
    from evidence_manifests import Checker
    from operation_records import RECORDS
    from verification_records import load_records

    if not unattached:
        return set()
    checks: dict[str, set[tuple[str, str]]] = {}
    for operation in ui.read(str(RECORDS)).get("operations", []):
        for test in operation.get("scientific_tests", []):
            if not test.startswith("unit:"):
                continue
            path, _, name = test.removeprefix("unit:").rpartition("::")
            selector = ui.selector(path, name)
            if selector is not None and selector in unattached:
                checks.setdefault(selector, set()).add((operation["file"], operation["item"]))
    if not checks:
        return set()
    checker = Checker(ROOT)
    records = load_records(ROOT)
    bound = set()
    for selector, operations in checks.items():
        reference = records[selector].get("dependency_manifest")
        if not reference:
            continue
        try:
            receipt = checker.load(reference)
        except (KeyError, OSError, ValueError):
            continue
        for entry in receipt["inputs"]:
            if entry["kind"] != "rust_items" or entry["path"] not in {path for path, _ in operations}:
                continue
            table = checker.items.table(entry["table"])
            items = {table[position] for position in entry["select"].get("full", []) if position >= 0}
            if any((entry["path"], item) in operations for item in items):
                bound.add(selector)
    return ui.current_verification_passes(bound)


def verification_problems(
    index: dict[tuple[str, str], dict],
    recorded: set[str],
    eligible: set[tuple[str, str]],
    operation_passes: set[str] | frozenset[str] = frozenset(),
) -> list[str]:
    """Published units require current witness evidence. Operations may hold their own passes."""
    problems = []
    held = set()
    for (kind, ident), unit in sorted(index.items()):
        label = f"{kind}:{ident}"
        refs = set(unit["verification"])
        current = set(unit["verification_current"])
        witnessed = set(unit.get("verification_executed", ()))
        held.update(refs)
        for selector in sorted(refs - recorded):
            problems.append(f"{label}: {selector} has no passing verification record")
        for selector in sorted(current - refs):
            problems.append(f"{label}: {selector} is marked current without a verification attachment")
        if unit["state"]["support"] in SUPPORTED and not current:
            problems.append(f"{label}: supported with no current verification pass")
        elif unit["state"]["support"] in SUPPORTED and not (current & witnessed):
            problems.append(f"{label}: supported without a current verification pass that exercised this unit")
    missing = [key for key in sorted(eligible)
               if index.get(key, {}).get("state", {}).get("verification") != "current"]
    problems.extend(f"{kind}:{ident}: current verification evidence owed" for kind, ident in missing[:20])
    if len(missing) > 20:
        problems.append(f"... and {len(missing) - 20} more units owe current verification evidence")
    orphaned = sorted(recorded - held - operation_passes)
    problems.extend(f"verification pass {selector}: referenced by no unit or verified operation" for selector in orphaned[:20])
    if len(orphaned) > 20:
        problems.append(f"... and {len(orphaned) - 20} more unreferenced verification passes")
    return problems


def performance_problems(index: dict[tuple[str, str], dict]) -> list[str]:
    owed = [(kind, ident, unit["state"]["measurement_evidence"])
            for (kind, ident), unit in sorted(index.items())
            if unit["publishes_product"] and unit["state"]["measurement_evidence"] != "current"]
    out = [f"{kind}:{ident}: output performance evidence {state}" for kind, ident, state in owed[:20]]
    if len(owed) > 20:
        out.append(f"... and {len(owed) - 20} more publishers need a current synthetic performance measurement")
    return out


LOOKUP = "antecedent-io-core"
MEASUREMENT_LITERAL = re.compile(
    r'measurement\w*"?\s*(?::|!=|==|,)\s*(?:&\w+\s*=\s*)?"not_measured"'
    r'|const\s+\w*MEASUREMENT\w*\s*:\s*&(?:\'static\s+)?str\s*=\s*"not_measured"', re.I)
TEST_MODULE = re.compile(r"#\[cfg\(test\)\]\s*\n\s*(?:pub(?:\(\w+\))?\s+)?mod\s+\w+\s*\{")


def without_test_modules(text: str) -> str:
    """`text` with each `#[cfg(test)] mod` body blanked, keeping line numbers. Braces inside
    strings or comments are counted too, which can only blank less than the whole module."""
    out, at = [], 0
    for found in TEST_MODULE.finditer(text):
        if found.start() < at:
            continue
        depth, end = 1, found.end()
        while end < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        out.append(text[at:found.start()])
        out.append(re.sub(r"[^\n]", " ", text[found.start():end]))
        at = end
    out.append(text[at:])
    return "".join(out)


def lookup_crates() -> set[str]:
    """The unit measurement lookup's crate and the crates whose manifests depend on it."""
    out = {LOOKUP}
    for manifest in (ROOT / "crates").glob("*/Cargo.toml"):
        text = manifest.read_text(encoding="utf-8")
        if re.search(rf"^{LOOKUP}\s*=", text, re.M):
            out.add(manifest.parent.name)
    return out


def measurement_literal_problems(text_of=None) -> list[str]:
    out = []
    for crate in sorted(lookup_crates()):
        for path in sorted((ROOT / "crates" / crate / "src").rglob("*.rs")):
            if path.stem == "tests" or path.stem.endswith("_tests"):
                continue
            text = text_of(path) if text_of else path.read_text(encoding="utf-8")
            for n, line in enumerate(without_test_modules(text).splitlines(), 1):
                if not line.lstrip().startswith("//") and MEASUREMENT_LITERAL.search(line):
                    out.append(f"{path.relative_to(ROOT)}:{n}: states measurement as a literal; "
                               "read antecedent_io_core::unit_calibration for its unit")
    return out


def published_intervals(index: dict[tuple[str, str], dict], records: list[dict],
                        *observations: dict) -> dict[tuple[str, str], set[str]]:
    """Recover interval methods from their actual unit attachments and witnessed returns."""
    interval_methods = {record["id"]: record["interval_method"] for record in records
                        if record.get("interval_method") not in (None, "", "none")}
    out: dict[tuple[str, str], set[str]] = {}
    for key, unit in index.items():
        methods = {interval_methods[name] for name in unit["measurement"] if name in interval_methods}
        if methods:
            out[key] = methods
    for trace in observations:
        for label, methods in trace.get("intervals", {}).items():
            kind, _, ident = label.partition("\t")
            if returned := set(methods) - {"none"}:
                out.setdefault((kind, ident), set()).update(returned)
    return out


def interval_problems(reasons: dict[tuple[str, str], str | None],
                      published: dict[tuple[str, str], set[str]],
                      measured: set[tuple[str, str]] | None = None) -> list[str]:
    out = []
    for (kind, ident), methods in sorted(published.items()):
        key = (kind, ident)
        reason = reasons.get(key)
        if reason == "no_interval_reported":
            out.append(f"{kind}:{ident}: states no_interval_reported while its publisher returned "
                       f"{', '.join(sorted(methods))} intervals")
        elif measured is not None and key in reasons and not reason and key not in measured:
            out.append(f"{kind}:{ident}: publishes an interval and owes a measurement record or reason")
    return out


INTERVAL_METHOD_SOURCE = "crates/antecedent-core/src/interval.rs"
COVERAGE_TABLE = "crates/antecedent-io-core/data/coverage_records.json"
INTERVAL_METHOD_NAME = re.compile(r'Self::(\w+)\s*=>\s*"(\w+)"')


def interval_method_problems(source: str | None = None, table: dict | None = None) -> list[str]:
    """Every `IntervalMethod` has a coverage record or a stated reason in the shipped table."""
    if source is None:
        source = (ROOT / INTERVAL_METHOD_SOURCE).read_text(encoding="utf-8")
    if table is None:
        table = json.loads((ROOT / COVERAGE_TABLE).read_text(encoding="utf-8"))
    body = source.split("fn as_str", 1)[-1].split("#[cfg(test)]", 1)[0]
    methods = dict(INTERVAL_METHOD_NAME.findall(body))
    recorded = {record.get("interval_method") for record in table.get("records", [])}
    reasoned = {row["method"] for row in table.get("interval_method_reasons", [])
                if row.get("reason")}
    return [f"IntervalMethod::{variant}: needs a coverage record or an interval_method_reasons "
            "reason" for variant, name in sorted(methods.items())
            if name not in recorded and variant not in reasoned]


def compiled_routes() -> tuple[set[str], dict[str, str]]:
    """All returnable compiler routes and their statically bound units, where specified."""
    import gate_support as gs

    registry = (ROOT / gs.PLAN_ROUTE_SOURCE).read_text(encoding="utf-8")
    families = (ROOT / gs.PROGRAM_FAMILIES_SOURCE).read_text(encoding="utf-8")
    posterior = set(re.findall(r'=> "(GraphPosterior[A-Za-z]+)",', registry))
    routes = gs.plan_route_variants(registry, families) | posterior
    from support_units import capability_routes

    bound = {route: f"capability\t{unit}" for route, unit in capability_routes(ROOT).items()}
    return routes, bound


def route_problems(links: dict, routes: tuple[set[str], dict[str, str]] | None = None) -> list[str]:
    """A successful return must name its owner, including routes with a static binding."""
    every, bound = compiled_routes() if routes is None else routes
    if not every:
        return ["the compiler route registry is empty"]
    ran = links.get("routes") or {}
    out = [f"route {route}: returned a result without a producing unit"
           for route in sorted(set(links.get("unowned_routes", [])) | {r for r, units in ran.items() if not units})]
    out.extend(f"route {route}: no traced test executes it" for route in sorted(every - set(ran)))
    out.extend(f"route {route}: traced but not a compiled route" for route in sorted(set(ran) - every))
    for route in sorted(bound.keys() & ran.keys()):
        if set(ran[route]) != {bound[route]}:
            out.append(f"route {route}: result owner differs from its compiler binding {bound[route]}")
    return out


# ---------------------------------------------------------------- publisher claims
# A structural envelope or an assumption range is deterministic; it has no coverage.
INTERVAL_ROUTES = {"interval"}
LOWERING_ROW = re.compile(r"^\s+([A-Z][A-Za-z0-9]*) => (\w+) as \w+(?:\s+in\s+capability)?,", re.M)
OWED = "claim is owed"
INTERVAL_WORD = re.compile(
    r"(?<![a-z])(intervals?|bands?|quantiles?|(confidence|credible)[ _](sets?|regions?))(?![a-z])"
)


def publishes_interval(row: dict) -> bool:
    claims = " ".join(str(row.get(key) or "") for key in ("inference_claim", "claim")).lower()
    if INTERVAL_WORD.search(claims):
        return True
    return any(route.get("claim") in INTERVAL_ROUTES for route in row.get("routes") or [])


@functools.cache
def indexed_measurement(root: Path) -> dict[tuple[str, str], tuple[int, str | None]]:
    """(kind, id) -> how many coverage records assurance/unit_index.json links to the unit,
    and the unit's measurement reason there."""
    path = root / "assurance" / "unit_index.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {(u["kind"], u["id"]): (len(u["measurement"]), u.get("measurement_reason")) for u in data["units"]}


def declares_measurement(row: dict, measured: bool = False, reason: str | None = None) -> bool:
    """A coverage record measures the unit, it states a reason, or it publishes no interval."""
    if measured or reason in REASONS:
        return True
    return not publishes_interval(row)


def has_check(row: dict) -> bool:
    """The unit states a claim, composed from the statements of the operations it runs
    (`scripts/check_claims.py`). A unit owes verification
    because the compiler lowers it; its claim says what the verification checks."""
    return bool(row.get("estimand") and row.get("limitations"))


def unit_claim_problems(root: Path = ROOT) -> list[str]:
    """Every publisher the compiler can reach is a unit with a claim and a measurement
    declaration. A name with neither is a missing publisher. A flagged pass is a different
    failure and is not decided here."""
    import gate_support
    import generate_compiled_units
    import unit_index
    import unit_sources
    from measurement_source_groups import source_groups

    problems = gate_support.raw_native_publication_problems(root)
    sources = unit_sources.claim_sources()
    cells = [row for (kind, _), row in sources.items() if kind == "matrix"]
    graphless = [row for (kind, _), row in sources.items() if kind == "graphless"]
    # The route cell of each graphless unit is the compiler's: the generated graphless units.
    graphless_cells = {
        gate_support.graphless_ident(row): row["route"] for row in graphless
    }
    records = {ident: row for (kind, ident), row in sources.items() if kind == "capability"}
    source_declared = {
        owner
        for group in source_groups(root).values()
        for owner, _, _ in group.get("assays", ())
    }
    indexed = indexed_measurement(root)

    def declared(kind: str, ident: str, row: dict) -> bool:
        count, reason = indexed.get((kind, ident), (0, None))
        return f"{kind}:{ident}" in source_declared or declares_measurement(row, bool(count), reason)

    def publisher(unit: str) -> bool:
        record = records.get(unit)
        return record is not None and has_check(record) and declared("capability", unit, record)

    for ident in sorted(gate_support.standalone_capability_publishers(root, problems=problems)):
        if not publisher(ident):
            problems.append(f"standalone capability {ident}: {OWED}")
    for cell in cells:
        ident = gate_support.cell_ident(cell)
        if not has_check(cell) or not declared("matrix", ident, cell):
            problems.append(f"cell {ident}: {OWED}")
    # Graphless publishers are keyed by the compiler's family, design, method and claim.
    # The strategy registry also contains selectors for these routes and for constructions.
    # Claims follow the resulting publisher keys, including the typed construction checks below.
    claimed_routes: set[str] = set()
    for row in graphless:
        ident = gate_support.graphless_ident(row)
        if not has_check(row) or not declared("graphless", ident, row):
            problems.append(f"graphless {ident}: {OWED}")
        elif ident in graphless_cells:
            claimed_routes.add(graphless_cells[ident])
    families = (root / gate_support.PROGRAM_FAMILIES_SOURCE).read_text(encoding="utf-8")
    family_names = set(gate_support.program_family_rows(families))
    derived = generate_compiled_units.route_units(root)
    for name in sorted(family_names):
        if not publisher(derived[name]):
            problems.append(f"route {name}: {OWED}")
    lowering = (root / gate_support.PLAN_ROUTE_SOURCE).read_text(encoding="utf-8")
    bound = {
        row["lowering"]
        for row in load_toml(root / "assurance/support/supported_routes.toml").get("route", [])
    }
    graphless_routes = {graphless_cells[ident] for ident in map(gate_support.graphless_ident, graphless)
                        if ident in graphless_cells}
    emitted = set(bound) | graphless_routes | family_names
    for ident, record in records.items():
        if publisher(ident):
            emitted.update(record.get("plan_routes") or [])
    modalities = unit_index.temporal_modality_checks(root)
    checked_constructions = {
        ident.partition("#")[2] for (kind, ident), check in unit_index.construction_units({
            ("matrix", gate_support.cell_ident(cell)): cell for cell in cells
        }, root=root).items() if kind == "construction" and check is not None
    }
    declared_lowerings = {name for name, _ in LOWERING_ROW.findall(lowering)}
    for route, (key, _, references) in modalities.items():
        if (route not in declared_lowerings or key not in checked_constructions
                or any(gate_support.test_problems(*check.rsplit("::", 1)) for check, _ in references)):
            problems.append(f"temporal modality route {route}: {OWED}")
    emitted.update(modalities.keys())
    for name in sorted(declared_lowerings):
        if name in emitted:
            continue
        problems.append(f"route {name}: {OWED}")
    manifest = load_toml(root / "assurance/support/compiled_path.toml")
    for section in ("row", "python", "verdict"):
        for row in manifest.get(section, []):
            if row.get("disposition") != "owner":
                continue
            unit = str(row.get("unit") or "")
            if unit in family_names or unit in bound or unit in claimed_routes:
                continue
            if not publisher(unit):
                problems.append(f"owner {row.get('path') or row.get('key')}: {OWED}")
    return problems


# ---------------------------------------------------------------- open capabilities
def gate_unsupported_capabilities() -> list[tuple[str, str, str]]:
    """Capability units the support gate does not find supported, with its missing evidence.

    This runs the gate's own rule over the registries (provenance and a resolvable independent
    check) instead of reading the embedded `unit_support_status.json` snapshot: that snapshot is
    rewritten only by the generator, so it can lag the registries, and a unit that lost its
    evidence would stay hidden until regeneration. Record currency is not applied here."""
    import gate_support

    result = gate_support.evaluate(evidence_only=True)
    return [
        ("capability", unit.ident, "; ".join(dict.fromkeys(unit.problems)))
        for unit in result["capabilities"]
        if not unit.supported
    ]


def open_items(
    root: Path = ROOT,
    gate_items: list[tuple[str, str, str]] | None = None,
) -> list[tuple[str, str, str]]:
    """Every open item as (kind, id, what is missing)."""
    import derived_units
    from unit_index import recipe_refusal_text

    records = load_toml(root / "assurance/support/capability_records.toml").get("record", [])
    lowered = set(derived_units.capabilities(root))
    reasons = recipe_refusal_text()
    items = [
        ("matrix", cell, reasons.get(detail, detail))
        for cell, detail in sorted(derived_units.refused(root).items())
    ]
    for row in load_toml(root / "assurance/measurement/pending_measurement.toml").get("pending", []):
        items.append(("measurement", row["row"], f"{row['owed']} ({row['facet']})"))
    declared: set[str] = set()
    for record in records:
        # A record that states a closed question and that no compiled route runs under is a
        # capability not built yet.
        if record.get("closed_question") and str(record["id"]) not in lowered:
            items.append(("closed", record["id"], str(record.get("closed_question", ""))))
            declared.add(str(record["id"]))
    if gate_items is None:
        gate_items = gate_unsupported_capabilities()
    items.extend(item for item in gate_items if item[1] not in declared)
    statements = root / "assurance/measurement/unmeasured_statements.toml"
    if statements.is_file():
        for row in load_toml(statements).get("statement", []):
            items.append(("statement", row["route"], row["statement"]))
    return items


def report_open(require_zero: bool) -> int:
    items = open_items()
    counts: dict[str, int] = {}
    for kind, identifier, missing in items:
        if kind == "closed":
            if not require_zero:
                print(f"{kind:12s} {identifier}: {missing[:160]}")
            continue
        counts[kind] = counts.get(kind, 0) + 1
        print(f"{kind:12s} {identifier}: {missing[:160]}")
    summary = ", ".join(f"{n} {kind}" for kind, n in sorted(counts.items())) or "none"
    print(f"open capabilities: {sum(counts.values())} ({summary})")
    if require_zero and counts:
        print("FAIL: a release has no open capability or meaningful matrix cell")
        return 1
    return 0


def report(found: list[str], what: str) -> int:
    for problem in found:
        print(f"{what}: {problem}", file=sys.stderr)
    if found:
        return 1
    print(f"{what}: ok")
    return 0


def main(argv: list[str]) -> int:
    from _source_cache import frozen_sources

    # Every check only reads the tree: one stat snapshot serves every cached reader.
    with frozen_sources():
        try:
            return _run(argv)
        finally:
            # Digests the run earned persist for the next one; a no-op when it computed none.
            from evidence_items import save_digests

            save_digests(ROOT)


def _run(argv: list[str]) -> int:
    if argv == ["--open"]:
        return report_open(False)
    if argv == ["--require-zero"]:
        return report_open(True)
    if argv == ["--claims"]:
        return report(unit_claim_problems(), "unit claims")
    if argv:
        print("usage: gate_evidence_closure.py [--claims | --open | --require-zero]", file=sys.stderr)
        return 2
    return report(problems(), "evidence closure")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
