#!/usr/bin/env python3
"""One evidence record per executable unit (ADR 0031, 0032): `assurance/unit_index.json`.

    python3 scripts/unit_index.py            # write assurance/unit_index.json

`scripts/gate_evidence_closure.py` fails when the committed index differs from a rebuild.

A unit is what the compiler lowers (`derived_units`, the generated unit files): a matrix
coordinate with a compile recipe, a construction on it (`<cell>#<key>`), a graphless route or a
capability route's unit. A record no compiled route runs under is not a unit; its checks are
operation assurance. A unit's record is a straight join, computed and never edited:

  claim        digest of the unit's claim source: its derived row and the text of its claim
  verification   the recorded passes whose test returned the unit or declared it
               (assurance/evidence_links.json), and a construction's exact check
  measurement  the coverage records whose test executed the unit
  measurement_reason
               why the unit states no measurement, derived for cells and constructions:
               `no_interval_reported` when every traced run of the cell reported no interval,
               `estimator_grid_not_measured` when it publishes an interval and no record
               measures it; the same for a graphless route. A capability unit reports no
               interval the same way, from its traced runs; otherwise its record declares its
               reason.
  state        derived support status (embedded snapshot) and measurement state

Support reads only `verification`; `measurement` annotates. A coverage record whose test ran
under trace but reached no supported unit is `unadmitted`, with the units its test refused:
it measures a construction no unit admits and backs no claim.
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


import json
import sys
import tomllib
from collections import defaultdict
from functools import cache
from pathlib import Path

from _source_cache import frozen_sources
import derived_outputs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / derived_outputs.UNIT_INDEX
CONSTRUCTIONS = ROOT / "assurance/support/generated/construction_units.toml"
CONSTRUCTION_CHECK_OWED = "no independent check executes the exact construction scope"
CELL_AXES = ("query", "graph_class", "structure", "inference", "validation")
NOT_MEASURED = "not_measured"
NO_INTERVAL = "no_interval_reported"
UNMEASURED = "estimator_grid_not_measured"
ModalityReferences = tuple[tuple[str, tuple[str, ...]], ...]


@cache
def constructions(root: Path = ROOT) -> tuple[dict, ...]:
    """Each construction's declaration, generated from `support::Construction`: key, scope,
    required estimator, typed lowering and checks."""
    rows = tomllib.loads((root / CONSTRUCTIONS.relative_to(ROOT)).read_text(encoding="utf-8")).get("construction")
    if not rows:
        raise ValueError("no construction declarations in assurance/support/generated/construction_units.toml")
    for row in rows:
        scopes = [row["scope"], *(check["scope"] for check in row.get("checks", []))]
        if not row.get("checks") or any(len(scope) != len(CELL_AXES) for scope in scopes):
            raise ValueError(f"invalid construction declaration {row.get('key')}")
    return tuple(rows)


@cache
def temporal_modality_checks(root: Path = ROOT) -> dict[str, tuple[str, tuple[str, ...], ModalityReferences]]:
    """Typed lowering -> its construction key, matrix scope and ordered exact references."""
    return {
        row["route"]: (row["key"], tuple(row["scope"]),
                       tuple((check["test"], tuple(check["scope"])) for check in row["checks"]))
        for row in constructions(root) if row.get("route")
    }


@cache
def construction_checks(root: Path = ROOT) -> dict[str, tuple[str, tuple[str, ...], str]]:
    """Construction key -> its first check, matrix axes and required estimator."""
    return {row["key"]: (row["checks"][0]["test"], tuple(row["scope"]), row["estimator"])
            for row in constructions(root)}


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
    _check, axes, method = entry
    if ((method != "*" and method not in cell.get("estimators", []))
            or not construction_axes_match(cell, axes)):
        return None
    routed = temporal_modality_references(root).get(key)
    if routed:
        route, references = routed
    else:
        route = None
        row = next(row for row in constructions(root) if row["key"] == key)
        references = tuple((item["test"], tuple(item["scope"])) for item in row["checks"])
    matching = next(((test, reference) for test, reference in references
                     if construction_axes_match(cell, reference)), None)
    check, reference = matching or references[0]
    return {"route": route, "scope": axes, "estimator": method,
            "verification_check_scope": reference, "verification_assertion": check,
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
    from _repo import parse_toml

    return parse_toml((ROOT / path).read_text(encoding="utf-8"))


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
    import measurement_status as cs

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
    """Unit -> the selectors of the checks named beside its declaration in Rust: a raw native
    product's independent check. No claim cites a check (ADR 0032)."""
    import gate_support as gs

    out: dict[tuple[str, str], set[str]] = {}
    for key, claim in gs.raw_native_claims().items():
        if assertion := claim.get("evidence_assertion"):
            found = selector(claim["evidence_test"], assertion)
            out[key] = {found} if found else set()
    return out


def measurement_states(attesting_ids: list[str] | None = None) -> dict[str, str]:
    """`<kind>:<id>` -> measurement state of every unit; it reads no support status, so the
    embedded status snapshot can carry it."""
    return {f"{u['kind']}:{u['id']}": u["state"]["measurement"]
            for u in build(support=False, attesting_ids=attesting_ids)["units"]}


@cache
def recorded_verification_passes() -> set[str]:
    """Selectors with an actual passing record."""
    import verification_records as sr

    return {name for name, record in sr.load_records(ROOT).items() if record.get("passed") is True}


def current_verification_passes(linked: set[str]) -> set[str]:
    """Check currency for the selectors that could support a unit in this projection."""
    import verification_records as sr

    if not linked:
        return set()
    rows = [
        row for row in sr.all_verification_rows(ROOT)
        if selector(row["evidence_test"], row["evidence_assertion"]) in linked
    ]
    _, current = sr.classify(ROOT, rows)
    return {row["selector"] for row in current}


def verification_state(required: set[str], recorded: set[str], current: set[str],
                     executed: set[str]) -> tuple[str, set[str]]:
    missing = required - current
    # A selector that never credited this unit is another test's check. A current
    # publication that returned or declared the unit is its record.
    unmet = {selector for selector in missing if selector in recorded}
    if executed & current and not unmet:
        return "current", unmet
    return ("flagged" if recorded else "owed"), missing


def publication_link(facts: dict) -> dict[str, list[list[str]]]:
    """The units a Nix publication backs: results the test was handed, and its declarations.

    A return counts when the unit executed or the test also declared that returned unit.
    The paired observations cover dispatch paths that stamp the result without a separate
    admission event. A declaration with no execution list still names the asserted unit.
    """
    executed = set(facts.get("executed") or ())
    returned = set(facts.get("returned") or ())
    declared = set(facts.get("declared") or ())
    if executed:
        witnessed = executed | (returned & declared)
        returned &= witnessed
        if declared & witnessed:
            declared &= witnessed
    entry: dict[str, list[list[str]]] = {}
    if returned:
        entry["returned"] = [unit.split("\t", 1) for unit in sorted(returned)]
    if declared:
        entry["declared"] = [unit.split("\t", 1) for unit in sorted(declared)]
    return entry


def earned_publication_links(required: dict[tuple[str, str], set[str]],
                             root: Path = ROOT) -> dict[str, dict]:
    """Credit each exact Nix pass with the units its publication executed.

    A facade publication keeps every unit it returned or declared. A citation does not
    discard those units. A lower-crate pass still backs only the units that cite it.
    """
    from claim_passes import pass_ref, read_index
    from evidence_earning import binding
    from evidence_objects import Decoded, Store, decode
    from verification_records import FACADE, load_records

    cited = defaultdict(set)
    for (kind, unit), checks in required.items():
        for check in checks:
            cited[check].add(f"{kind}\t{unit}")
    store = Store(root)
    read = Decoded(store.get)
    index = read_index(root)
    links = {}
    for name, record in load_records(root).items():
        if record.get("passed") is not True:
            continue
        facade = name.startswith(FACADE + "::")
        if not facade and name not in cited:
            continue
        ref = pass_ref("verification", name)
        if record.get("dependency_manifest") != ref or ref not in index:
            continue
        try:
            manifest = json.loads(store.get(index[ref]))
            if facade and "verification_publication" not in manifest:
                continue
            links[name] = {}
            identity = decode(manifest["record"], read)
            build = decode(manifest["nix_build"], read)
            if (identity != binding("verification", name, record["fingerprint"])
                    or build.get("schema") != "nix-build-v1" or build.get("execution") != "exact-binary"):
                continue
            if not facade:
                # A lower-crate test can back a cited claim, but cannot witness a publisher.
                links[name] = {"cited": [unit.split("\t", 1) for unit in sorted(cited[name])]}
                continue
            facts = decode(manifest["verification_publication"], read)
            links[name] = publication_link(facts)
        except (AttributeError, OSError, TypeError, ValueError, KeyError):
            continue
    return links


def apply_earned_links(trace: dict[str, dict], earned: dict[str, dict]) -> dict[str, dict]:
    """An earned publication replaces its trace. An empty earned entry leaves the trace."""
    merged = dict(trace)
    for name, entry in earned.items():
        if entry:
            merged[name] = entry
    return merged


def current_citations(passes: dict[str, dict], required: dict[tuple[str, str], set[str]]) -> dict[str, dict]:
    """Retained pass links with their `cited` units read from today's claim sources.

    A citation is the claim source's, not the trace's: a retained projection keeps the
    units that cited a check when it was linked, and a moved citation must not keep the
    pass on the unit that dropped it. Only a check below the facade is linked by citation."""
    from verification_records import FACADE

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


def earned_measurement_links(records: dict[str, dict], definitions: dict[str, dict]) -> dict[str, dict]:
    """Credit a source-declared product from its exact, scored Nix publication."""
    from claim_passes import pass_ref
    from collect_coverage_records import measurement_points, measurement_product
    from evidence_earning import measurement_binding
    from evidence_manifests import run_checker

    wanted = records.keys() & definitions.keys()
    if not wanted:
        return {}
    checker = run_checker(ROOT)
    links = {}
    for rid in wanted:
        record, definition = records[rid], definitions[rid]
        ref = pass_ref("measurement", rid)
        if record.get("dependency_manifest") != ref:
            continue
        try:
            receipt = checker.prior_receipt(measurement_binding(record), ref)
            build = receipt["nix_build"]
            artifact = build["artifact"]
            target = [artifact["crate"], artifact["target_kind"], artifact["target_name"]]
            required = {key: definition[key] for key in ("unit", "product", "test", "target", "points")}
            if ("release" not in build or receipt.get("measurement_publication") != required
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
    import derived_units as du

    details = recipe_refusal_text()
    refusals = {**du.not_applicable(), **du.refused()}
    refused = {}
    for label, methods in links.get("intervals", {}).items():
        kind, _, ident = label.partition("\t")
        if kind != "matrix" or (kind, ident) in units or not set(methods) - {"none"}:
            continue
        if len(ident.split("/")) != len(CELL_AXES):
            continue
        detail = refusals.get(ident)
        refused[(kind, ident)] = details.get(detail, "The compiled coordinate has no admitted support-matrix claim.")
    return refused


@cache
def recipe_refusal_text() -> dict[str, str]:
    """`support_recipe` detail id -> its text (`contract/reason_details.toml`)."""
    details = tomllib.loads((ROOT / "contract/reason_details.toml").read_text(encoding="utf-8"))
    return {row["id"]: row["meaning"] for row in details.get("detail", [])
            if row.get("family") == "support_recipe"}


def traced_no_product(products: list[str] | tuple[str, ...] | None) -> bool:
    """Every traced return of the unit was marked as carrying no scorable product.

    A route marks its return when its result is a decision, a derivation or a replay receipt
    with no computed value (`finish_without_product`). A unit no traced return reached, or
    one that returned a value on any route, still publishes.
    """
    return bool(products) and set(products) == {"none"}


def measurement_reason(kind: str, row: dict | None, measurement: list[str],
                       intervals: list[str] | None = None, *, interval_measured: bool = False) -> str | None:
    """Why a unit states no measurement.

    A cell, graphless route or capability unit whose every traced run reported no interval
    (`intervals == ["none"]`, from the evidence links) reports no interval: a capability route
    states it where it publishes (`finish_without_interval`). A cell, construction or graphless
    route that publishes an interval and that no coverage record measures states that its
    estimator grid is not measured. Any other capability record states its own reason.

    A linked record that measures an interval method shows the unit publishes one, so such a
    unit never reports no interval (verification traces alone may have seen only `none`), and
    a unit any record measures never states that its grid is unmeasured. A record that is
    not current still reaches the unit's measurement state as owed."""
    if kind in ("matrix", "graphless", "capability") and intervals == ["none"] and not interval_measured:
        return NO_INTERVAL
    if kind in ("matrix", "construction", "graphless"):
        return None if measurement else UNMEASURED
    reason = row.get("measurement_reason") if row else None
    return None if measurement and reason == UNMEASURED else reason


def publishes_product(kind: str, row: dict | None, products: list[str] | None = None, *,
                      source_assay: bool = False) -> bool:
    """Whether this unit declares a computed output whose performance can be scored.

    `products` is what the evidence trace saw the unit's returns carry
    (`traced_no_product`). A source-owned assay declares a product even if
    verification exercised only another return from the same unit."""
    if kind == "construction":
        return True
    if row is None:
        return False
    if kind in ("matrix", "graphless"):
        return True
    if kind != "capability":
        return False
    if source_assay:
        return True
    if traced_no_product(products):
        return False
    from gate_support import compiled_capability_publishers

    # Compiler ownership and an explicit Rust publication owe a check, unless every traced
    # return of the unit carried no scorable product.
    return bool(row.get("rust_publication")) or row.get("id") in compiled_capability_publishers()


def has_verification_claim(row: dict | None, *, publishes: bool,
                         required: set[str]) -> bool:
    """Every unit owes verification: a unit is what the compiler lowers (ADR 0032). A record
    that publishes no result and that the compiler does not lower is not a unit, and its checks
    are operation assurance."""
    return True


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
    *, source_assays: dict[str, str] | None = None, foreign: set[str] | frozenset[str] = frozenset(),
) -> tuple[dict[str, str], dict[str, dict], str]:
    """Judge exact recorded assays and declared products without transferring between them.

    `foreign` holds the assays whose source declaration names another unit: only that unit
    can return them, so a record that still lists one does not owe it here."""
    source = source or {}
    products = {
        output["id"]: sorted(set(output.get("allocated_coverage_records", [])) - foreign)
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
    # A candidate study becomes a release obligation through a declared output
    # or a source-owned assay. Historical candidate studies keep their evidence.
    declared = set(source.get("coverage_records", [])) - foreign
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
          ledger_current: set[str] | None = None) -> dict:
    import evidence_links as el
    import measurement_status as cs
    import unit_sources as us
    from collect_coverage_records import active_measurements, source_assays
    from measurement_source_groups import source_groups
    from verification_records import FACADE
    sources = us.claim_sources()
    aliases = {key for key, row in sources.items() if us.is_alias(key, row)}
    constructions = construction_units(sources)
    units: dict[tuple[str, str], dict] = {
        key: {"verification": set(), "measurement": set()}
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
            if row.get("verification_debt"):
                required[key] = {f"{key[1]}: {row['verification_debt']}"}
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
    traced_products: dict[str, list[str]] = links.get("products", {})
    current_pass_links: set[str] = set()
    recorded_passes = recorded_verification_passes() if support else set()
    verification_links = links["passes"]
    if support:
        verification_links = current_citations(verification_links, required)
        earned = earned_publication_links(required)
        verification_links = apply_earned_links(verification_links, earned)
        current_pass_links = {name for name, entry in earned.items() if entry}
    coverage = {str(r["id"]): r for r in read("assurance/measurement/records.toml").get("record", [])}
    definitions = source_assays(ROOT)
    active = {record["id"] for record in active_measurements(list(coverage.values()), definitions)}
    earned_measurements = earned_measurement_links(coverage, definitions)
    measurement_links = {**links["records"], **earned_measurements}
    current_record_links = ((current_record_links & active) - definitions.keys()) | earned_measurements.keys()
    refused = refused_interval_units(links, units)
    traced_science: dict[tuple[str, str], set[str]] = {}
    executed_science: dict[tuple[str, str], set[str]] = {}
    traced_measurements: dict[tuple[str, str], set[str]] = {}
    returned_measurements: dict[tuple[str, str], set[str]] = {}
    for _table, half in (("passes", "verification"), ("records", "measurement")):
        if half == "verification" and not support:
            continue
        entries = verification_links if half == "verification" else measurement_links
        for ident, entry in entries.items():
            if half == "verification" and ident not in recorded_passes:
                continue
            returned = {tuple(u) for u in entry.get("returned", [])}
            decided = {tuple(u) for field in ("declared", "executed") for u in entry.get(field, [])}
            if half == "verification" and not ident.startswith(FACADE + "::"):
                # A unit that publishes no result has none to carry its id: the kernel
                # assertion its claim cites is the execution that backs it. A publisher
                # still needs a facade test handed its result.
                decided |= {tuple(u) for u in entry.get("cited", [])}
            for kind, unit in us.reached_units(entry):
                key = (kind, unit)
                if key in units and us.credits(entry, key):
                    # A source-owned assay measures the unit its declaration names. A stale
                    # declared link does not keep the record on a sibling.
                    target = key
                    if half == "measurement" and (owner := assay_owners.get(ident)) not in (None, key):
                        if owner not in units:
                            continue
                        target = owner
                    units[target][half].add(ident)
                    if target != key:
                        continue
                    if half == "verification" and ident in current_pass_links:
                        traced_science.setdefault(key, set()).add(ident)
                        # A result handed back or an evidence_unit! declaration backs a publisher.
                        # Citation alone does not: a publisher has to be on the facade pass.
                        declared_now = {tuple(u) for u in entry.get("declared", [])}
                        if key in returned or key in declared_now or (
                            key in decided and not publishes_product(
                                kind, sources.get(key), traced_products.get(f"{kind}\t{unit}"),
                                source_assay=key in registered_assays)
                        ):
                            executed_science.setdefault(key, set()).add(ident)
                    elif half == "measurement" and key in returned and ident in active:
                        returned_measurements.setdefault(key, set()).add(ident)
                        if ident in current_record_links:
                            traced_measurements.setdefault(key, set()).add(ident)
    measurement_claims = read("assurance/measurement/measurement_obligations.toml").get("claims", {})

    held_passes = {selector for unit in units.values() for selector in unit["verification"]}
    possible_science = current_pass_links
    current_passes = set()
    if support:
        current_passes = (current_verification_passes(possible_science) if ledger_current is None
                          else possible_science & ledger_current)
    if attesting_ids is None:
        to_check = [coverage[name] for name in sorted(current_record_links & coverage.keys())]
        attesting_ids = cs.current_ids(ROOT, records=to_check) if to_check else []
    attesting = set(attesting_ids)
    states = (candidate_states() if candidates is None else candidates) if support else {}
    passes = sorted(held_passes)
    records = sorted({r for u in units.values() for r in u["measurement"]})
    pass_at = {p: i for i, p in enumerate(passes)}
    record_at = {r: i for i, r in enumerate(records)}
    out = []
    for key in sorted(units):
        kind, ident = key
        unit = units[key]
        row = sources.get(key) if kind != "construction" else None
        measurement = sorted(r for r in unit["measurement"] if r in coverage)
        reason = measurement_reason(kind, row, measurement,
                                    sorted(links.get("intervals", {}).get(f"{kind}\t{ident}", ())) or None,
                                    interval_measured=any(
                                        coverage[r].get("interval_method") not in (None, "", "none")
                                        for r in measurement))
        eligible = measurements_for_unit(measurement, assay_owners, key)
        valid_measurements = sorted(traced_measurements.get(key, set()) & attesting & eligible)
        current = traced_science.get(key, set()) & current_passes
        executed = executed_science.get(key, set()) & current
        emits_product = publishes_product(
            kind, row, traced_products.get(f"{kind}\t{ident}"), source_assay=key in registered_assays
        )
        assertions = required.get(key, set())
        evidence, owed = verification_state(assertions, unit["verification"], current, executed)
        if not current and not has_verification_claim(row, publishes=emits_product, required=assertions):
            evidence = "not_applicable"
        parent = ("matrix", ident.partition("#")[0]) if kind == "construction" else key
        candidate = states.get(key, "not_supported")
        support_status = candidate if support and evidence == "current" else "not_supported"
        if kind == "construction" and support_status == "supported":
            parent_recorded = units[parent]["verification"]
            parent_current = traced_science.get(parent, set()) & current_passes
            parent_evidence, _ = verification_state(
                required.get(parent, set()), parent_recorded, parent_current, executed_science.get(parent, set()),
            )
            if parent_evidence != "current":
                support_status = "not_supported"
        assays, products, measurement_state = performance_states(
            row, sorted(eligible), returned_measurements.get(key, set()) & eligible,
            set(valid_measurements), emits_product, source_assays=registered_assays.get(key),
            foreign={assay for assay, owner in assay_owners.items() if owner != key},
        )
        interval_records = sorted(
            r for r in eligible if coverage[r].get("interval_method") not in (None, "", "none")
        )
        out.append({
            "kind": kind,
            "id": ident,
            "claim": us.unit_digest(sources, key),
            "publishes_product": emits_product,
            "measurement_groups": sorted(set(measurement_groups(key, measurement_claims))
                                         | registered_groups.get(key, set())),
            "verification": [pass_at[p] for p in sorted(unit["verification"])],
            "verification_current": [pass_at[p] for p in sorted(current)],
            "verification_executed": [pass_at[p] for p in sorted(executed)],
            "verification_owed": sorted(owed),
            "measurement": [record_at[r] for r in measurement],
            "measurement_current": [record_at[r] for r in valid_measurements],
            "measurement_reason": reason,
            "performance_assays": assays,
            "performance_products": products,
            "state": {
                "support": support_status,
                "verification": evidence,
                "measurement": calibration_state(interval_records, coverage, set(valid_measurements)),
                "measurement_evidence": measurement_state,
            },
        })
    for (kind, ident), detail in refused.items():
        out.append({
            "kind": kind,
            "id": ident,
            "claim": None,
            "publishes_product": False,
            "verification": [],
            "verification_current": [],
            "verification_executed": [],
            "verification_owed": [],
            "measurement": [],
            "measurement_current": [],
            "measurement_reason": "support_not_admitted",
            "support_reason": detail,
            "state": {"support": "not_supported", "verification": "owed",
                      "measurement": NOT_MEASURED, "measurement_evidence": "not_applicable"},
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


def require_verification(unit, indexed: dict | None) -> None:
    """Record the evidence a supported publisher still needs in the publication snapshot."""
    if not indexed or indexed["state"]["support"] != "supported":
        missing = indexed["verification_owed"] if indexed else []
        for selector in missing or [unit.ident]:
            if selector not in unit.owed:
                unit.owed.append(selector)
                unit.problems.append(f"flagged: {selector}: current verification execution link owed")


def verification_support(result: dict, index: dict[tuple[str, str], dict]) -> None:
    """Require credited current passes for every unit in a publication snapshot."""
    from gate_support import UNIT_GROUPS

    for group in UNIT_GROUPS:
        for unit in result.get(group, []):
            if unit.supported:
                require_verification(unit, index.get((unit.kind, unit.ident)))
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
            require_verification(unit, indexed)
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
            out.setdefault(ident.partition("#")[0], set()).update(unit["measurement"])
    return {cell: sorted(records) for cell, records in out.items()}


def resolve(data: dict) -> dict[tuple[str, str], dict]:
    """[`load`] over an index already in memory, such as a fresh [`build`]."""
    out = {}
    for unit in data["units"]:
        out[(unit["kind"], unit["id"])] = {
            **unit,
            "verification": [data["passes"][i] for i in unit["verification"]],
            "verification_current": [data["passes"][i] for i in unit.get("verification_current", [])],
            "verification_executed": [data["passes"][i] for i in unit.get("verification_executed", [])],
            "measurement": [data["records"][i] for i in unit["measurement"]],
            "measurement_current": [data["records"][i] for i in unit.get("measurement_current", [])],
        }
    return out


def main() -> int:
    if sys.argv[1:]:
        print("usage: python3 scripts/unit_index.py", file=sys.stderr)
        return 2
    with frozen_sources():
        text = render(build())
    OUT.write_text(text, encoding="utf-8")
    data = json.loads(text)
    measured = sum(1 for u in data["units"] if u["measurement"])
    print(f"wrote {OUT.relative_to(ROOT)}: {len(data['units'])} units, {len(data['passes'])} passes, "
          f"{len(data['records'])} records, {measured} units with measurement records")
    return 0


if __name__ == "__main__":
    # Other tools import `unit_index`; run that module so its cached results are computed once.
    import unit_index as _module

    sys.exit(_module.main())
