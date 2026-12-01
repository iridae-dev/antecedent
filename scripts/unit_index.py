#!/usr/bin/env python3
"""One evidence record per executable unit (ADR 0031): `assurance/unit_index.json`.

    python3 scripts/unit_index.py            # write assurance/unit_index.json
    python3 scripts/unit_index.py --check    # fail when it is stale
    python3 scripts/unit_index.py --diff     # fail when the index drops evidence parity/claims/ attached

A unit is a support-matrix cell, a construction on a cell (`<cell>#<key>`, from
`CONSTRUCTION_CHECKS` in crates/antecedent/src/analysis/builder/finish.rs), a graphless
row or a capability record that is not an alias of cells or rows. Its record is a straight
join, computed and never edited:

  claim        digest of the unit's claim-source row
  scientific   the recorded passes of the checks its claim source cites, and the passes
               whose test executed the unit (assurance/evidence_links.json)
  calibration  the coverage records whose test executed the unit, and the records a
               resolution assigns it (assurance/evidence_resolutions.toml)
  state        derived support status (embedded snapshot) and calibration state

Lower-layer method propositions own their exact independent assertion passes in
their reviewed source scope. These rows carry scientific currency without crediting
a facade publication or adding a product-performance claim.

Support reads only `scientific`; `calibration` annotates. A coverage record whose test ran
under trace but reached no supported unit is `unadmitted`, with the units its test refused:
it measures a construction no unit admits and backs no claim.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import json
import re
import subprocess
import sys
import tomllib
from collections import defaultdict
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "assurance" / "unit_index.json"
FINISH = ROOT / "crates/antecedent/src/analysis/builder/finish.rs"
CONSTRUCTION_ROW = re.compile(
    r'\(\s*"([a-z_]+)",\s*"([^"]+::[^"]+)",\s*"([^"]+)",\s*"([^"]+)",\s*\)', re.S,
)
TEMPORAL_MODALITY_ROW = re.compile(
    r'\(\s*RouteCell::(\w+),\s*"([a-z_]+)",\s*"([^"]+::[^"]+)",\s*"([^"]+)",\s*"([^"]+)",\s*\)',
)
CONSTRUCTION_CHECK_OWED = "no independent check executes the exact construction scope"
CELL_AXES = ("query", "graph_class", "structure", "inference", "validation")
NOT_MEASURED = "not_measured"
ModalityReferences = tuple[tuple[str, tuple[str, ...]], ...]


@cache
def temporal_modality_checks(root: Path = ROOT) -> dict[str, tuple[str, tuple[str, ...], ModalityReferences]]:
    """Typed lowering -> its construction key, matrix scope and ordered exact references."""
    text = (root / FINISH.relative_to(ROOT)).read_text(encoding="utf-8")
    block = text[text.index("const TEMPORAL_MODALITY_CHECKS"):]
    rows = TEMPORAL_MODALITY_ROW.findall(block[:block.index("];")])
    if not rows:
        raise ValueError("invalid temporal modality check scope in finish.rs")
    checks = {}
    for route, key, test, scope, reference in rows:
        axes = tuple(scope.split("/"))
        exact = tuple(reference.split("/"))
        prior_key, prior_axes, references = checks.setdefault(route, (key, axes, []))
        if (len(axes) != len(CELL_AXES) or len(exact) != len(CELL_AXES)
                or (key, axes) != (prior_key, prior_axes)
                or any(owned == exact for _, owned in references)):
            raise ValueError(f"invalid temporal modality check scope for {route} in finish.rs")
        references.append((test, exact))
    return {route: (key, axes, tuple(references)) for route, (key, axes, references) in checks.items()}


@cache
def construction_checks(root: Path = ROOT) -> dict[str, tuple[str, tuple[str, ...], str]]:
    """Construction key -> independent check, matrix axes and required estimator."""
    text = (root / FINISH.relative_to(ROOT)).read_text(encoding="utf-8")
    block = text[text.index("const CONSTRUCTION_CHECKS"):]
    block = block[: block.index("];")]
    rows = CONSTRUCTION_ROW.findall(block)
    checks = {key: (test, tuple(scope.split("/")), estimator) for key, test, scope, estimator in rows}
    if not checks or len(checks) != len(rows) or any(len(axes) != len(CELL_AXES)
                                                    for _, axes, _ in checks.values()):
        raise ValueError("invalid construction check scope in finish.rs")
    for key, scope, references in temporal_modality_checks(root).values():
        if key in checks:
            raise ValueError(f"duplicate construction key {key}")
        checks[key] = references[0][0], scope, "*"
    return checks


def construction_axes_match(cell: dict, axes: tuple[str, ...]) -> bool:
    return all(values == "*" or cell.get(axis) in values.split("|")
               for values, axis in zip(axes, CELL_AXES, strict=True))


@cache
def temporal_modality_references(root: Path) -> dict[str, tuple[str, ModalityReferences]]:
    return {key: (route, references)
            for route, (key, _, references) in temporal_modality_checks(root).items()}


def construction_binding(cell: dict, key: str, *, root: Path = ROOT) -> dict | None:
    """A construction definition applicable to this exact cell."""
    entry = construction_checks(root).get(key)
    if entry is None:
        return None
    check, axes, method = entry
    if ((method != "*" and method not in cell.get("estimators", []))
            or not construction_axes_match(cell, axes)):
        return None
    route, references = temporal_modality_references(root).get(key, (None, ((check, axes),)))
    matching = next(((test, reference) for test, reference in references
                     if construction_axes_match(cell, reference)), None)
    check, reference = matching or references[0]
    return {"route": route, "scope": axes, "estimator": method,
            "scientific_check_scope": reference, "scientific_assertion": check,
            "exact_check": check if matching else None}


def construction_units(sources: dict[tuple[str, str], dict], *,
                       root: Path = ROOT) -> dict[tuple[str, str], str | None]:
    """Enumerate the constructions applicable to a claimed cell, including owed constructions."""
    result = {}
    keys = construction_checks(root)
    for (kind, ident), cell in sources.items():
        if kind != "matrix":
            continue
        for key in keys:
            claim = construction_binding(cell, key, root=root)
            if claim is not None:
                result[("construction", f"{ident}#{key}")] = claim["exact_check"]
    return result


def read(path: str) -> dict:
    return tomllib.loads((ROOT / path).read_text(encoding="utf-8"))


def structural_states(result: dict) -> dict[tuple[str, str], str]:
    from gate_support import UNIT_GROUPS

    return {
        (unit.kind, unit.ident): "supported" if unit.supported else "not_supported"
        for group in UNIT_GROUPS for unit in result.get(group, [])
    }


def recipe_states(result: dict) -> dict[tuple[str, str], str]:
    """Units an admitted compile recipe covers, whatever their evidence.

    A development build admits exactly these. Provenance, independent checks, review
    digests, records and coverage decide only the release standing (`structural_states`
    and the ledger), never this one."""
    from gate_support import UNIT_GROUPS

    return {
        (unit.kind, unit.ident): "not_supported" if unit.recipe else "supported"
        for group in UNIT_GROUPS for unit in result.get(group, [])
    }


@cache
def candidate_result() -> dict:
    """The structurally admissible claims, before any evidence currency checks."""
    import gate_support as gs

    return gs.evaluate(evidence_only=True)


@cache
def candidate_states() -> dict[tuple[str, str], str]:
    return structural_states(candidate_result())


def calibration_state(records: list[str], by_id: dict[str, dict], current: set[str]) -> str:
    import calibration_status as cs

    state = cs.interval_state(records, by_id, current)
    return NOT_MEASURED if state == cs.MEASUREMENT_OWED else state


@cache
def selector(test: str, name: str) -> str | None:
    """The recorded-pass selector of a cited check, as the support gate resolves it."""
    from evidence_fingerprint import locate

    try:
        return locate(ROOT, {"evidence_test": test, "evidence_assertion": name})["selector"]
    except (OSError, ValueError, KeyError):
        return None


@cache
def cited_passes() -> dict[tuple[str, str], set[str]]:
    """Unit -> the selectors of the checks its claim source cites."""
    import gate_support as gs

    out: dict[tuple[str, str], set[str]] = {}

    def cite(key: tuple[str, str], test: object, name: object) -> None:
        found = selector(str(test), str(name)) if test and name else None
        out.setdefault(key, set())
        if found:
            out[key].add(found)

    for cell in read("assurance/support/support_cells.toml").get("cell", []):
        cite(("matrix", gs.cell_ident(cell)), cell.get("evidence_test"), cell.get("evidence_assertion"))
    for row in read("assurance/support/support_graphless.toml").get("support", []):
        citation = gs.graphless_citation(row)
        if citation:
            cite(("graphless", gs.graphless_ident(row)), citation[1], citation[2])
    for record in read("assurance/support/capability_records.toml").get("record", []):
        for fixture in gs.capability_citations(record)[0]:
            cite(("capability", record["id"]), fixture["evidence_test"], fixture["evidence_assertion"])
    for key, claim in gs.raw_native_claims().items():
        if assertion := claim.get("evidence_assertion"):
            cite(key, claim["evidence_test"], assertion)
    return out


def calibration_states(attesting_ids: list[str] | None = None) -> dict[str, str]:
    """`<kind>:<id>` -> calibration state of every unit; it reads no support status, so the
    embedded status snapshot can carry it."""
    return {f"{u['kind']}:{u['id']}": u["state"]["calibration"]
            for u in build(support=False, attesting_ids=attesting_ids)["units"]}


@cache
def recorded_scientific_passes() -> set[str]:
    """Selectors with an actual passing record."""
    import scientific_records as sr

    return {name for name, record in sr.load_records(ROOT).items() if record.get("passed") is True}


def current_scientific_passes(linked: set[str]) -> set[str]:
    """Check currency for the selectors that could support a unit in this projection."""
    import scientific_records as sr

    if not linked:
        return set()
    rows = [
        row for row in sr.all_scientific_rows(ROOT)
        if selector(row["evidence_test"], row["evidence_assertion"]) in linked
    ]
    _, current = sr.classify(ROOT, rows)
    return {row["selector"] for row in current}


def scientific_state(required: set[str], recorded: set[str], current: set[str],
                     executed: set[str]) -> tuple[str, set[str]]:
    missing = required - current
    if executed & current and not missing:
        return "current", missing
    return ("flagged" if recorded else "owed"), missing


def earned_publication_links(required: dict[tuple[str, str], set[str]]) -> dict[str, dict]:
    """Credit the claim from its own exact Nix pass."""
    from claim_passes import pass_ref, read_index
    from evidence_earning import binding
    from evidence_links import scientific_link
    from evidence_objects import Decoded, Store, decode
    from scientific_records import FACADE, load_records

    cited = defaultdict(set)
    for (kind, unit), checks in required.items():
        for check in checks:
            cited[check].add(f"{kind}\t{unit}")
    store = Store(ROOT)
    read = Decoded(store.get)
    index = read_index(ROOT)
    links = {}
    for name, record in load_records(ROOT).items():
        if record.get("passed") is not True:
            continue
        facade = name.startswith(FACADE + "::")
        if not facade and name not in cited:
            continue
        ref = pass_ref("scientific", name)
        if record.get("dependency_manifest") != ref or ref not in index:
            continue
        try:
            manifest = json.loads(store.get(index[ref]))
            if facade and "scientific_publication" not in manifest:
                continue
            links[name] = {}
            identity = decode(manifest["record"], read)
            build = decode(manifest["nix_build"], read)
            if (identity != binding("scientific", name, record["fingerprint"])
                    or build.get("schema") != "nix-build-v1" or build.get("execution") != "exact-binary"):
                continue
            if not facade:
                # A lower-crate test can back a cited claim, but cannot witness a publisher.
                links[name] = {"cited": [unit.split("\t", 1) for unit in sorted(cited[name])]}
                continue
            if name not in cited:
                continue
            facts = decode(manifest["scientific_publication"], read)
            executed = set(facts.get("executed", ()))
            facts["returned"] = sorted(set(facts.get("returned", ())) & executed)
            scoped = scientific_link(facts, cited[name])
            links[name] = {field: [unit.split("\t", 1) for unit in sorted(scoped[field])]
                           for field in ("returned", "declared") if scoped.get(field)}
        except (AttributeError, OSError, TypeError, ValueError, KeyError):
            continue
    return links


def current_citations(passes: dict[str, dict], required: dict[tuple[str, str], set[str]]) -> dict[str, dict]:
    """Retained pass links with their `cited` units read from today's claim sources.

    A citation is the claim source's, not the trace's: a retained projection keeps the
    units that cited a check when it was linked, and a moved citation must not keep the
    pass on the unit that dropped it. Only a check below the facade is linked by citation."""
    from scientific_records import FACADE

    cited: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for key, checks in required.items():
        for check in checks:
            cited[check].add(key)
    out = {}
    for name in sorted(passes.keys() | cited.keys()):
        kept = {field: units for field, units in passes.get(name, {}).items() if field != "cited"}
        if not name.startswith(FACADE + "::") and not any(kept.values()) and cited.get(name):
            kept["cited"] = [list(unit) for unit in sorted(cited[name])]
        out[name] = kept
    return out


def earned_calibration_links(records: dict[str, dict], definitions: dict[str, dict]) -> dict[str, dict]:
    """Credit a source-declared product from its exact, scored Nix publication."""
    from claim_passes import pass_ref
    from collect_coverage_records import measurement_points, measurement_product
    from evidence_earning import measurement_binding
    from evidence_manifests import Checker

    wanted = records.keys() & definitions.keys()
    if not wanted:
        return {}
    checker = Checker(ROOT)
    links = {}
    for rid in wanted:
        record, definition = records[rid], definitions[rid]
        ref = pass_ref("calibration", rid)
        if record.get("dependency_manifest") != ref:
            continue
        try:
            receipt = checker.prior_receipt(measurement_binding(record), ref)
            build = receipt["nix_build"]
            artifact = build["artifact"]
            target = [artifact["crate"], artifact["target_kind"], artifact["target_name"]]
            required = {key: definition[key] for key in ("unit", "product", "test", "target", "points")}
            if ("release" not in build or receipt.get("calibration_publication") != required
                    or target != definition["target"] or record.get("result_unit") != definition["unit"]
                    or measurement_product(record) != definition["product"] or record["test"] != definition["test"]
                    or measurement_points(record) != definition["points"]):
                continue
            links[rid] = {"returned": [definition["unit"]]}
        except (KeyError, TypeError, ValueError, OSError):
            continue
    return links


def refused_interval_units(links: dict, units: dict) -> dict[tuple[str, str], str]:
    """Development can publish a diagnostic outside the admitted matrix."""
    from generate_support_matrix_docs import matches

    rules = read("assurance/support/support_refusal_reasons.toml").get("closed", [])
    refused = {}
    for label, methods in links.get("intervals", {}).items():
        kind, _, ident = label.partition("\t")
        if kind != "matrix" or (kind, ident) in units or not set(methods) - {"none"}:
            continue
        axes = ident.split("/")
        if len(axes) != len(CELL_AXES):
            continue
        cell = dict(zip(CELL_AXES, axes, strict=True))
        refused[(kind, ident)] = next(
            (rule["reason"] for rule in rules if matches(rule, cell)),
            "The compiled coordinate has no admitted support-matrix claim.",
        )
    return refused


def not_a_measured_claim(row: dict | None) -> bool:
    """The record declares that this capability is not a measured claim.

    Absence is not a declaration. An empty inference output list still owes a
    product when the unit publishes.
    """
    return bool(row) and row.get("measured_claim") is False


def publishes_product(kind: str, row: dict | None) -> bool:
    """Whether this unit declares a computed output whose performance can be scored."""
    if kind == "construction":
        return True
    if row is None:
        return False
    if kind in ("matrix", "graphless"):
        return True
    if kind != "capability":
        return False
    if not_a_measured_claim(row):
        return False
    from gate_support import capability_product, compiled_capability_publishers

    publishers = compiled_capability_publishers()
    # Compiler ownership and an explicit Rust publication still owe a check.
    # `measured_claim = false` is the exception, and it is written on the record.
    if row.get("rust_publication") or row.get("id") in publishers:
        return True
    # A supported contract with no inference output publishes no estimand.
    if row.get("inference_claim") == "none" and not row.get("inference_outputs"):
        return False
    return capability_product(row, publishers)


def has_scientific_claim(row: dict | None, *, publishes: bool,
                         required: set[str]) -> bool:
    """Typed refusals and a presentation-only operation inventory grant no scientific standing."""
    if publishes or required or not row:
        return True
    if row.get("support_unit") is False:
        return False
    routes = row.get("routes") or []
    refusal_witness = any(
        fixture.get("role") == "negative" and str(fixture.get("evidence_test", "")).endswith(".rs")
        and selector(fixture["evidence_test"], fixture.get("evidence_assertion", ""))
        for fixture in row.get("fixtures", ())
    )
    return not (row.get("status") == "not_supported" and row.get("closed_question") and routes
                and all(route.get("status") == "closed" for route in routes) and refusal_witness)


def measurement_groups(key: tuple[str, str], claims: dict[str, list[str]]) -> list[str]:
    """The existing measurement jobs that explicitly name this published claim."""
    kind, ident = key
    groups = set()
    for claim, labels in claims.items():
        parts = claim.split(" / ")
        if (kind == "capability" and parts[0] == ident
            or kind == "graphless" and parts == ident.split(":")[:len(parts)]):
            groups.update(labels)
    return sorted(groups)


def measurements_for_unit(
    records: list[str], owners: dict[str, tuple[str, str]], unit: tuple[str, str],
) -> set[str]:
    """A source-owned assay can only contribute to the declared unit's standing."""
    return {record for record in records if owners.get(record, unit) == unit}


def performance_states(
    source: dict | None, historical: list[str], returned: set[str], current: set[str], publishes: bool,
    *, source_assays: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, dict], str]:
    """Judge exact recorded assays and declared products without transferring between them."""
    source = source or {}
    if not_a_measured_claim(source):
        publishes = False
    products = {
        output["id"]: sorted(set(output.get("allocated_coverage_records", [])))
        for output in source.get("inference_outputs", [])
        if output.get("id") and (output.get("public_producers") or output.get("closed_producers")
                                 or output.get("allocated_coverage_records"))
    }
    allocated = {assay: product for product, assays in products.items() for assay in assays}
    for assay, product in (source_assays or {}).items():
        if assay in allocated and allocated[assay] != product:
            raise ValueError(f"{assay}: source declaration names a different performance product")
        assays = products.setdefault(product, [])
        if assay not in assays:
            assays.append(assay)
    declared = set(source.get("coverage_records", [])) | set(source.get("candidate_coverage_records", []))
    declared.update(record for records in products.values() for record in records)
    assays = {
        record: (
            "current" if record in current and record in returned
            else "flagged" if record in returned else "owed"
        )
        for record in sorted(declared | returned)
    }

    def state(records: list[str]) -> str:
        if records and all(assays[record] == "current" for record in records):
            return "current"
        if any(assays[record] in {"current", "flagged"} for record in records):
            return "flagged"
        return "owed"

    product_states = {name: {"assays": sorted(records), "state": state(records)}
                      for name, records in sorted(products.items())}
    complete = (
        declared and all(assays[record] == "current" for record in assays)
        and all(value["state"] == "current" for value in product_states.values())
    )
    if not publishes:
        summary = "not_applicable"
    elif complete:
        summary = "current"
    elif historical or returned:
        summary = "flagged"
    else:
        summary = "owed"
    return assays, product_states, summary


def build(support: bool = True, attesting_ids: list[str] | None = None,
          candidates: dict[tuple[str, str], str] | None = None, *,
          links: dict | None = None, verified_links: dict | None = None,
          ledger_current: set[str] | None = None, include_method_scopes: bool = True) -> dict:
    import calibration_status as cs
    from calibration_source_groups import source_groups
    from collect_coverage_records import active_measurements, source_assays
    import evidence_baseline as eb
    import evidence_links as el
    import evidence_residue as er
    from scientific_records import FACADE
    sources = er.claim_sources()
    aliases = {key for key, row in sources.items() if er.is_alias(key, row)}
    constructions = construction_units(sources)
    units: dict[tuple[str, str], dict] = {
        key: {"scientific": set(), "calibration": set()}
        for key in sources.keys() | constructions.keys() if key not in aliases
    }
    registered_assays = defaultdict(dict)
    registered_groups = defaultdict(set)
    assay_owners = {}
    for group in source_groups(ROOT).values():
        for owner, product, assay in group.get("assays", ()):
            kind, _, ident = owner.partition(":")
            key = (kind, ident)
            registered_assays[key][assay] = product
            registered_groups[key].add(group["label"])
            assay_owners[assay] = key
    required = dict(cited_passes()) if support else {}
    if support:
        for key, row in sources.items():
            if row.get("scientific_debt"):
                required[key] = {f"{key[1]}: {row['scientific_debt']}"}
        for key, check in constructions.items():
            if check is None:
                required[key] = {f"{key[1]}: {CONSTRUCTION_CHECK_OWED}"}
            else:
                test, _, name = check.rpartition("::")
                required[key] = {selector(test, name) or check}
    if links is None:
        links = el.load() if (ROOT / "assurance/evidence_links.json").is_file() else {"passes": {}, "records": {}}
    if verified_links is None:
        verified_links, _ = el.verified_projection(links)
    _, current_record_links = el.current_link_ids(links, verified_links)
    current_pass_links: set[str] = set()
    recorded_passes = recorded_scientific_passes() if support else set()
    scientific_links = links["passes"]
    if support:
        scientific_links = current_citations(scientific_links, required)
        earned = earned_publication_links(required)
        scientific_links = {**scientific_links, **earned}
        current_pass_links = {name for name, entry in earned.items() if entry}
    coverage = {str(r["id"]): r for r in read("assurance/measurement/records.toml").get("record", [])}
    definitions = source_assays(ROOT)
    active = {record["id"] for record in active_measurements(list(coverage.values()), definitions)}
    earned_measurements = earned_calibration_links(coverage, definitions)
    calibration_links = {**links["records"], **earned_measurements}
    current_record_links = ((current_record_links & active) - definitions.keys()) | earned_measurements.keys()
    refused = refused_interval_units(links, units)
    traced_science: dict[tuple[str, str], set[str]] = {}
    executed_science: dict[tuple[str, str], set[str]] = {}
    traced_measurements: dict[tuple[str, str], set[str]] = {}
    returned_measurements: dict[tuple[str, str], set[str]] = {}
    for table, half in (("passes", "scientific"), ("records", "calibration")):
        if half == "scientific" and not support:
            continue
        entries = scientific_links if half == "scientific" else calibration_links
        for ident, entry in entries.items():
            if half == "scientific" and ident not in recorded_passes:
                continue
            returned = {tuple(u) for u in entry.get("returned", [])}
            decided = {tuple(u) for field in ("declared", "executed") for u in entry.get(field, [])}
            if half == "scientific" and not ident.startswith(FACADE + "::"):
                # A unit that publishes no result has none to carry its id: the kernel
                # assertion its claim cites is the execution that backs it. A publisher
                # still needs a facade test handed its result.
                decided |= {tuple(u) for u in entry.get("cited", [])}
            for kind, unit in er.reached_units(entry):
                key = (kind, unit)
                if key in units and er.credits(entry, key):
                    # A source-owned assay measures the unit its declaration names. A stale
                    # declared link does not keep the record on a sibling.
                    target = key
                    if half == "calibration" and (owner := assay_owners.get(ident)) not in (None, key):
                        if owner not in units:
                            continue
                        target = owner
                    units[target][half].add(ident)
                    if target != key:
                        continue
                    if half == "scientific" and ident in current_pass_links:
                        traced_science.setdefault(key, set()).add(ident)
                        if key in returned or key in decided and not publishes_product(kind, sources.get(key)):
                            executed_science.setdefault(key, set()).add(ident)
                    elif half == "calibration" and key in returned and ident in active:
                        returned_measurements.setdefault(key, set()).add(ident)
                        if ident in current_record_links:
                            traced_measurements.setdefault(key, set()).add(ident)
    measurement_claims = read("assurance/measurement/calibration_obligations.toml").get("claims", {})
    baseline = {(item["kind"], item["id"]): item for item in eb.load()["items"]}
    for res in er.load_resolutions():
        # A narrowing names the unit whose claim no longer holds the evidence; a retirement none.
        if res.get("kind") not in ("same", "split", "merged"):
            continue
        if er.resolution_problems([res], baseline, sources):
            continue
        targets = [er.unit_key(str(u)) for u in res.get("units") or []]
        for evidence in er.evidence_of(res):
            half, _, ident = evidence.partition(":")
            for key in targets:
                if key not in units:
                    continue
                if half == "record" and ident in coverage:
                    units[key]["calibration"].add(ident)
                elif half == "pass" and ident in recorded_passes:
                    units[key]["scientific"].add(ident)

    held_passes = {selector for unit in units.values() for selector in unit["scientific"]}
    unowned_lower = {selector for selector in recorded_passes - held_passes
                     if selector.startswith("antecedent-") and selector.count("::") >= 2}
    method_scopes = {}
    if unowned_lower and include_method_scopes:
        from method_assertions import owners

        method_scopes = owners(ROOT, unowned_lower)
    method_passes = {selector for scope in method_scopes.values() for selector in scope["assertions"]}
    possible_science = current_pass_links | method_passes
    current_passes = set()
    if support:
        current_passes = (current_scientific_passes(possible_science) if ledger_current is None
                          else possible_science & ledger_current)
    if attesting_ids is None:
        to_check = [coverage[name] for name in sorted(current_record_links & coverage.keys())]
        attesting_ids = cs.current_ids(ROOT, records=to_check) if to_check else []
    attesting = set(attesting_ids)
    states = (candidate_states() if candidates is None else candidates) if support else {}
    passes = sorted(held_passes | method_passes)
    records = sorted({r for u in units.values() for r in u["calibration"]})
    pass_at = {p: i for i, p in enumerate(passes)}
    record_at = {r: i for i, r in enumerate(records)}
    out = []
    for key in sorted(units):
        kind, ident = key
        unit = units[key]
        row = sources.get(key) if kind != "construction" else None
        reason = row.get("calibration_reason") if row else None
        calibration = sorted(r for r in unit["calibration"] if r in coverage)
        if kind == "construction" and not calibration:
            reason = "estimator_grid_not_measured"
        eligible = measurements_for_unit(calibration, assay_owners, key)
        valid_measurements = sorted(traced_measurements.get(key, set()) & attesting & eligible)
        current = traced_science.get(key, set()) & current_passes
        executed = executed_science.get(key, set()) & current
        emits_product = publishes_product(kind, row)
        assertions = required.get(key, set())
        evidence, owed = scientific_state(assertions, unit["scientific"], current, executed)
        if not current and not has_scientific_claim(row, publishes=emits_product, required=assertions):
            evidence = "not_applicable"
        parent = ("matrix", ident.partition("#")[0]) if kind == "construction" else key
        candidate = states.get(key, "not_supported")
        support_status = candidate if support and evidence == "current" else "not_supported"
        if kind == "construction" and support_status == "supported":
            parent_recorded = units[parent]["scientific"]
            parent_current = traced_science.get(parent, set()) & current_passes
            parent_evidence, _ = scientific_state(
                required.get(parent, set()), parent_recorded, parent_current, executed_science.get(parent, set()),
            )
            if parent_evidence != "current":
                support_status = "not_supported"
        assays, products, measurement_state = performance_states(
            row, sorted(eligible), returned_measurements.get(key, set()) & eligible,
            set(valid_measurements), emits_product, source_assays=registered_assays.get(key),
        )
        interval_records = sorted(
            r for r in eligible if coverage[r].get("interval_method") not in (None, "", "none")
        )
        out.append({
            "kind": kind,
            "id": ident,
            "claim": er.unit_digest(sources, key),
            "publishes_product": emits_product,
            "measurement_groups": sorted(set(measurement_groups(key, measurement_claims))
                                         | registered_groups.get(key, set())),
            "scientific": [pass_at[p] for p in sorted(unit["scientific"])],
            "scientific_current": [pass_at[p] for p in sorted(current)],
            "scientific_executed": [pass_at[p] for p in sorted(executed)],
            "scientific_owed": sorted(owed),
            "calibration": [record_at[r] for r in calibration],
            "calibration_current": [record_at[r] for r in valid_measurements],
            "calibration_reason": reason,
            "performance_assays": assays,
            "performance_products": products,
            "state": {
                "support": support_status,
                "scientific": evidence,
                "calibration": calibration_state(interval_records, coverage, set(valid_measurements)),
                "calibration_evidence": measurement_state,
            },
        })
    for (kind, ident), detail in refused.items():
        out.append({
            "kind": kind,
            "id": ident,
            "claim": None,
            "publishes_product": False,
            "scientific": [],
            "scientific_current": [],
            "scientific_executed": [],
            "scientific_owed": [],
            "calibration": [],
            "calibration_current": [],
            "calibration_reason": "support_not_admitted",
            "support_reason": detail,
            "state": {"support": "not_supported", "scientific": "owed",
                      "calibration": NOT_MEASURED, "calibration_evidence": "not_applicable"},
        })
    for ident, scope in method_scopes.items():
        required_science = set(scope["assertions"])
        earned = required_science & current_passes
        evidence, owed = scientific_state(required_science, required_science, earned, earned)
        current_positions = [pass_at[selector] for selector in sorted(earned)]
        out.append({
            "kind": "method",
            "id": ident,
            "claim": er.digest(scope),
            "method_source": scope["source"],
            "publishes_product": False,
            "measurement_groups": [],
            "scientific": [pass_at[selector] for selector in sorted(required_science)],
            "scientific_current": current_positions,
            "scientific_executed": current_positions,
            "scientific_owed": sorted(owed),
            "calibration": [],
            "calibration_current": [],
            "calibration_reason": None,
            "state": {"support": "not_supported", "scientific": evidence,
                      "calibration": NOT_MEASURED, "calibration_evidence": "not_applicable"},
        })
    out.sort(key=lambda row: (row["kind"], row["id"]))
    held = set(records)
    observed_unadmitted = set(verified_links.get("unadmitted_records", [])) & set(links.get("unadmitted_records", []))
    unadmitted = {
        ident: sorted(f"{k}:{u}" for k, u in (tuple(x) for x in entry.get("refused", [])))
        for ident, entry in sorted(links["records"].items())
        if ident in coverage and ident not in held and ident in observed_unadmitted
        and entry == verified_links["records"].get(ident)
    }
    return {
        "about": "ADR 0031 unit index; generated by scripts/unit_index.py; never edited",
        "passes": passes,
        "records": records,
        "unadmitted": unadmitted,
        "units": out,
    }


def require_scientific(unit, indexed: dict | None) -> None:
    """Record the evidence a supported publisher still needs in the publication snapshot."""
    if not indexed or indexed["state"]["support"] != "supported":
        missing = indexed["scientific_owed"] if indexed else []
        for selector in missing or [unit.ident]:
            if selector not in unit.owed:
                unit.owed.append(selector)
                unit.problems.append(f"flagged: {selector}: current scientific execution link owed")


def scientific_support(result: dict, index: dict[tuple[str, str], dict]) -> None:
    """Require credited current passes for every unit in a publication snapshot."""
    from gate_support import UNIT_GROUPS

    for group in UNIT_GROUPS:
        for unit in result.get(group, []):
            if unit.supported:
                require_scientific(unit, index.get((unit.kind, unit.ident)))
    result["evidence_only"] = False


def construction_support_states(result: dict, index: dict[tuple[str, str], dict] | None = None) -> list[dict]:
    """The embedded construction gate uses the current pass and the parent cell's status."""
    import gate_support as gs

    if index is None:
        index = resolve(build(attesting_ids=[]))
    parents = {unit.ident: unit for unit in result["matrix"]}
    out = []
    for (kind, ident), indexed in sorted(index.items()):
        if kind != "construction":
            continue
        cell, _, key = ident.partition("#")
        unit = gs.Unit(kind, ident, list(parents[cell].problems))
        if unit.supported:
            require_scientific(unit, indexed)
            if not unit.supported:
                unit.problems.insert(0, f"construction_evidence:{key}")
        out.append({"id": ident, **gs.derived_status(unit)})
    return out


def render(data: dict) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n"


def load(root: Path = ROOT) -> dict[tuple[str, str], dict]:
    """(kind, id) -> unit record with pass and record positions resolved to ids."""
    return resolve(json.loads((root / "assurance" / "unit_index.json").read_text(encoding="utf-8")))


def matrix_records(root: Path = ROOT) -> dict[str, list[str]]:
    """Cell id -> the coverage records the index links to the cell and its constructions."""
    out: dict[str, set[str]] = {}
    if not (root / "assurance" / "unit_index.json").is_file():
        return {}
    for (kind, ident), unit in load(root).items():
        if kind in ("matrix", "construction"):
            out.setdefault(ident.partition("#")[0], set()).update(unit["calibration"])
    return {cell: sorted(records) for cell, records in out.items()}


def resolve(data: dict) -> dict[tuple[str, str], dict]:
    """[`load`] over an index already in memory, such as a fresh [`build`]."""
    out = {}
    for unit in data["units"]:
        out[(unit["kind"], unit["id"])] = {
            **unit,
            "scientific": [data["passes"][i] for i in unit["scientific"]],
            "scientific_current": [data["passes"][i] for i in unit.get("scientific_current", [])],
            "scientific_executed": [data["passes"][i] for i in unit.get("scientific_executed", [])],
            "calibration": [data["records"][i] for i in unit["calibration"]],
            "calibration_current": [data["records"][i] for i in unit.get("calibration_current", [])],
        }
    return out


def committed_claims() -> dict[tuple[str, str], dict]:
    """`(kind, id-with-colons-as-underscores)` -> the claim file at HEAD.

    The worktree may already have deleted `parity/claims/`. The report is against the
    committed files, and it has to be empty before that deletion is committed.
    """
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "parity/claims"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    paths = [line for line in listed.stdout.splitlines() if line.endswith(".json")]
    if not paths:
        return {}
    proc = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=ROOT, input="".join(f"HEAD:{path}\n" for path in paths).encode(),
        capture_output=True, check=True,
    )
    out: dict[tuple[str, str], dict] = {}
    pos = 0
    blob = proc.stdout
    for path in paths:
        newline = blob.index(b"\n", pos)
        header = blob[pos:newline].decode()
        pos = newline + 1
        if header.endswith(" missing"):
            continue
        size = int(header.rsplit(" ", 1)[1])
        kind, _, name = path.removeprefix("parity/claims/").partition("/")
        out[(kind, name.removesuffix(".json"))] = json.loads(blob[pos:pos + size])
        pos += size + 1
    return out


def differential(index: dict[tuple[str, str], dict]) -> dict[str, list[str]]:
    """Evidence a committed claim attached that the index dropped.

    A resolution keeps its evidence when a merged, split or same target holds it, or when
    a narrowing leaves it held by some unit. Empty before `parity/claims/` is deleted.
    """
    import evidence_residue as er

    claims = committed_claims()
    coverage = {str(r["id"]) for r in read("assurance/measurement/records.toml").get("record", [])}
    by_item: dict[str, list[dict]] = {}
    for res in er.load_resolutions():
        by_item.setdefault(str(res.get("item", "")), []).append(res)
    held: dict[str, dict[str, set[tuple[str, str]]]] = {"record": {}, "pass": {}}
    for key, unit in index.items():
        for rid in unit["calibration"]:
            held["record"].setdefault(rid, set()).add(key)
        for pid in unit["scientific"]:
            held["pass"].setdefault(pid, set()).add(key)

    def settled(item: str, evidence: str) -> bool:
        half, _, ident = evidence.partition(":")
        for res in by_item.get(item, []):
            if evidence not in er.evidence_of(res) and "*" not in er.evidence_of(res):
                continue
            if res.get("kind") in ("same", "split", "merged"):
                targets = {er.unit_key(str(u)) for u in res.get("units") or []}
                if held[half].get(ident, set()) & targets:
                    return True
            elif res.get("kind") == "narrowed" and ident in held[half]:
                return True
            elif res.get("kind") == "retired":
                return True
        return False

    variants: dict[str, set[str]] = {}
    for (kind, ident), unit in index.items():
        if kind == "construction":
            variants.setdefault(ident.partition("#")[0], set()).update(unit["calibration"])
    report: dict[str, list[str]] = {}
    for (kind, ident), unit in index.items():
        if kind == "construction":
            continue
        item = f"{kind}:{ident}"
        claim = claims.get((kind, ident.replace(":", "_")))
        if claim is None:
            continue
        records = set(unit["calibration"]) | (variants.get(ident, set()) if kind == "matrix" else set())
        dropped = [f"pass:{p}" for p in claim.get("assertions") or []
                   if p not in unit["scientific"] and not settled(item, f"pass:{p}")]
        dropped += [f"record:{r}" for r in claim.get("measurements") or []
                    if r in coverage and r not in records and not settled(item, f"record:{r}")]
        if dropped:
            report[item] = dropped
    return report


def main() -> int:
    text = render(build())
    if "--check" in sys.argv:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != text:
            print("assurance/unit_index.json is stale: run python3 scripts/unit_index.py", file=sys.stderr)
            return 1
        print("unit index: current")
        return 0
    if "--diff" in sys.argv:
        report = differential(resolve(json.loads(text)))
        dropped = sum(len(v) for v in report.values())
        print(f"differential: {len(report)} unit(s) would drop {dropped} attachment(s)")
        if "--json" in sys.argv:
            print(json.dumps(report, indent=1, sort_keys=True))
        return 1 if report else 0
    OUT.write_text(text, encoding="utf-8")
    data = json.loads(text)
    measured = sum(1 for u in data["units"] if u["calibration"])
    print(f"wrote {OUT.relative_to(ROOT)}: {len(data['units'])} units, {len(data['passes'])} passes, "
          f"{len(data['records'])} records, {measured} units with calibration records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
