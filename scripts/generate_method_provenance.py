#!/usr/bin/env python3
"""Generate the method-provenance table results cite their sources from.

A result names the provenance records behind the route it executed: the identifier, the
estimator and any capability. The links already exist and this script only joins them:

- ``crates/antecedent/src/strategy_table/ids.rs``: each identifier and estimator row carries a
  ``provenance`` pair (family, step), resolved through ``scripts/provenance_links.py``
  (``ALIAS``, ``FAMILY``);
- ``assurance/support/capability_records.toml``: a capability id whose provenance record has the same stem;
- ``assurance/support/compiled_units.toml`` ``[[method_provenance]]``: the declared records of a unit
  (added to its own record) or of an estimator whose strategy-table pointer names no record, and
  the reason a compiled unit has none;
- ``assurance/verification/provenance/*.toml``: per record, the published sources, the implementation deviations,
  what the bounded method review leaves out, and the record digest;
- ``assurance/verification/provenance/citation_metadata.json``: authors and year retained from the DOI registry by
  ``scripts/verify_provenance_citations.py``, and whether the DOI resolved to the recorded title.

Only citations and short deviation text are embedded, never whole records. A wrapper record
(``non_algorithm_review.kind = "wrapper"``) brings in the records that carry its numerics.

    python3 scripts/generate_method_provenance.py           # write
    python3 scripts/generate_method_provenance.py --check   # fail when the snapshot is stale
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo
from _repo import REPO_ROOT as ROOT  # noqa: E402
from provenance_links import (  # noqa: E402
    ALIAS, FAMILY, method_review_digest, method_review_problems,
    non_algorithm_digest, non_algorithm_review_problems,
)
from verify_provenance_citations import verdict  # noqa: E402

SNAPSHOT = ROOT / "crates/antecedent-io-core/data/method_provenance.json"
IDS = ROOT / "crates/antecedent/src/strategy_table/ids.rs"
CAPABILITIES = ROOT / "assurance/support/capability_records.toml"
CITATIONS = ROOT / "assurance/verification/provenance/citation_metadata.json"
COMPILED_UNITS = ROOT / "assurance/support/compiled_units.toml"

ROW = re.compile(r"\b(IdentifierData|EstimatorData)\s*\{(?P<body>[^{}]*)\}", re.S)
NAME = re.compile(r'\bname:\s*"([^"]+)"')
PAIR = re.compile(r'\bprovenance:\s*\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\)')
SAME = re.compile(r'\bprovenance:\s*same_step\(\s*"([^"]+)"\s*\)')
# The sentence of a bounded review's scope that names what the review does not cover.
NOT_COVERED = re.compile(r"(?:^|(?<=[.;]\s))Not (?P<rest>[^.]+(?:\.[0-9][^.]*)*)\.")


def load(path: Path) -> dict:
    return _repo.load_toml(path)


def strategy_rows() -> dict[str, dict[str, tuple[str, str]]]:
    """``{"identifier": {name: (family, step)}, "estimator": {...}}`` from the strategy table."""
    rows: dict[str, dict[str, tuple[str, str]]] = {"identifier": {}, "estimator": {}}
    for match in ROW.finditer(IDS.read_text(encoding="utf-8")):
        body = match.group("body")
        name = NAME.search(body)
        pair = PAIR.search(body)
        same = SAME.search(body)
        if not name or not (pair or same):
            continue
        role = "identifier" if match.group(1) == "IdentifierData" else "estimator"
        rows[role][name.group(1)] = (
            (pair.group(1), pair.group(2)) if pair else (same.group(1), same.group(1))
        )
    return rows


def resolve_pair(family: str, step: str, stems: set[str]) -> list[str]:
    """The records a (family, step) pointer names: the step's own record, else the family's."""
    for candidate in (step, ALIAS.get(step, step)):
        if candidate in stems:
            return [candidate]
    resolved = ALIAS.get(family, family)
    if resolved in stems:
        return [resolved]
    return [member for member in FAMILY.get(family, ()) if member in stems]


def scope_limits(record: dict) -> list[str]:
    """What the bounded method review states it does not cover, one item per sentence."""
    scope = (record.get("method_review") or {}).get("scope") or ""
    return [
        f"not covered by the method review: {m.group('rest').strip()}"
        for m in NOT_COVERED.finditer(scope)
    ]


def sources(record: dict, cache: dict) -> list[dict]:
    out = []
    for paper in record.get("papers") or []:
        source: dict = {"title": paper["title"].strip()}
        doi = paper.get("doi")
        meta = cache.get(doi.lower(), {}) if doi else {}
        if meta.get("authors"):
            source["authors"] = list(meta["authors"])
        if meta.get("year"):
            source["year"] = int(meta["year"])
        if doi:
            source["doi"] = doi
            source["doi_verified"] = (
                verdict({"doi": doi, "title": paper["title"]}, cache)
                == "bibliographic_identity_verified"
            )
        if paper.get("url"):
            source["url"] = paper["url"]
        source["sections"] = [s.strip() for s in paper.get("sections") or []]
        out.append(source)
    return out


def record_entry(stem: str, record: dict, cache: dict, known: set[str]) -> dict:
    """Report a bounded review only while the record and its reviewed sources match."""
    review = record.get("non_algorithm_review") or {}
    digest = non_algorithm_digest(record) if review else method_review_digest(record)
    kind = "none"
    if review:
        if not non_algorithm_review_problems(ROOT, record, known):
            kind = "non_algorithm_review"
    elif record.get("method_review") and not method_review_problems(ROOT, record):
        kind = "method_review"
    entry: dict = {
        "id": stem,
        "digest": digest,
        "review": kind,
        "sources": sources(record, cache),
        "deviations": [d.strip() for d in record.get("implementation_deviations") or []],
        "scope_limits": scope_limits(record),
    }
    if review.get("kind") == "wrapper":
        entry["covered_by"] = list(review.get("covered_by") or [])
    return entry


def dedupe(items: list[str]) -> list[str]:
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


def declared_links(
    stems: set[str], capability: dict[str, list[str]], references: dict[str, str],
    estimators: set[str],
) -> tuple[list[str], dict[str, list[str]]]:
    """Apply the declared `[[method_provenance]]` entries; return the gaps and the estimator links.

    A unit entry adds its records after the unit's own record, or states why a compiled unit
    has none. An estimator entry names the records of an estimator whose strategy-table pointer
    resolves to none. Every compiled unit ends with records or a stated reason, and every graphless
    row with records.
    """
    from support_units import capability_routes

    units = load(COMPILED_UNITS)
    compiled = set(capability_routes(ROOT).values())
    import derived_units

    graphless = set(derived_units.graphless())
    known_units = compiled | references.keys() | graphless
    gaps: set[str] = set()
    declared: set[str] = set()
    by_estimator: dict[str, list[str]] = {}
    for entry in units.get("method_provenance", []):
        records = entry.get("records", [])
        if missing := set(records) - stems:
            raise ValueError(f"{entry}: unknown provenance records {sorted(missing)}")
        if "estimator" in entry:
            name = entry["estimator"]
            if name not in estimators or name in by_estimator or not records or "unit" in entry:
                raise ValueError(f"stale or duplicate estimator method provenance entry for {name}")
            by_estimator[name] = dedupe(records)
            continue
        unit = entry["unit"]
        if unit not in known_units or unit in declared:
            raise ValueError(f"stale or duplicate method provenance entry for {unit}")
        declared.add(unit)
        reason = entry.get("unavailable", "").strip()
        if bool(records) == bool(reason):
            raise ValueError(f"{unit}: declare records or state why provenance is unavailable")
        if records:
            capability[unit] = dedupe(capability.get(unit, []) + records)
        elif unit in capability or unit not in compiled:
            raise ValueError(f"{unit}: provenance is declared unavailable for a unit that has a record")
        else:
            gaps.add(unit)
    # A capability record can name its retained method directly. Use that
    # declaration after explicit bindings and reviewed unavailable dispositions.
    for unit in compiled - capability.keys() - gaps:
        reference = references.get(unit, "")
        match = re.fullmatch(r"assurance/verification/provenance/([\w.-]+)\.toml", reference)
        if match and match[1] in stems:
            capability[unit] = [match[1]]
    if missing := compiled - capability.keys() - gaps:
        raise ValueError(f"compiled units without a method provenance disposition: {sorted(missing)}")
    # A graphless statement row (a band or an adjusted p-value family published beside the
    # pointwise intervals of the same fit) runs the method of its family, design and method,
    # so it reads that method's records, as gate_support.Provenance.method does.
    for unit in sorted(graphless - capability.keys()):
        prefix = unit.rpartition(":")[0] + ":"
        same_method = sorted(u for u in declared if u.startswith(prefix) and u in capability)
        if same_method:
            capability[unit] = list(capability[same_method[0]])
    if missing := graphless - capability.keys():
        raise ValueError(f"graphless rows that name no method provenance record: {sorted(missing)}")
    return sorted(gaps), by_estimator


def build() -> dict:
    files = sorted(
        p for p in (ROOT / "assurance/verification/provenance").glob("*.toml")
        if p.name != "_template.toml"
    )
    records = {p.stem: load(p) for p in files}
    stems = set(records)
    cache = json.loads(CITATIONS.read_text(encoding="utf-8")) if CITATIONS.is_file() else {}

    rows = strategy_rows()
    import check_claims

    claims = check_claims.capability_claims(ROOT)
    references = {r["id"]: str(r.get("reference") or claims.get(r["id"], {}).get("reference", ""))
                  for r in load(CAPABILITIES).get("record") or []}
    table: dict[str, dict[str, list[str]]] = {"identifier": {}, "estimator": {}, "capability": {}}
    for capability in sorted(references):
        own = ALIAS.get(capability, capability)
        if own in stems:
            table["capability"][capability] = [own]
    gaps, by_estimator = declared_links(stems, table["capability"], references, set(rows["estimator"]))
    unlinked: dict[str, list[str]] = {"identifier": [], "estimator": [], "capability": gaps}
    for role in ("identifier", "estimator"):
        for name, (family, step) in sorted(rows[role].items()):
            # The strategy-table pointer names the record of the executed estimator; a declared
            # estimator entry is read only when the pointer names no record.
            pointed = resolve_pair(family, step, stems)
            declared = by_estimator.get(name, []) if role == "estimator" else []
            if pointed and declared:
                raise ValueError(f"estimator {name}: the strategy-table pointer already names a record")
            linked = pointed or declared
            if linked:
                table[role][name] = dedupe(linked)
            else:
                unlinked[role].append(name)
    cited = {stem for keyed in table.values() for linked in keyed.values() for stem in linked}
    # A wrapper's numerics live in its covered_by records; cite those too.
    pending = sorted(cited)
    while pending:
        stem = pending.pop()
        review = records[stem].get("non_algorithm_review") or {}
        for covered in review.get("covered_by") or [] if review.get("kind") == "wrapper" else []:
            if covered in stems and covered not in cited:
                cited.add(covered)
                pending.append(covered)
    return {
        "format": 1,
        "records": [record_entry(stem, records[stem], cache, stems) for stem in sorted(cited)],
        **table,
        # Strategy-table ids whose provenance pointer resolves to no record: a result reports
        # them as unlinked rather than citing a guess.
        "unlinked": unlinked,
    }


def render(table: dict) -> str:
    return json.dumps(table, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail when the snapshot is stale")
    args = parser.parse_args()
    expected = render(build())
    if args.check:
        if not SNAPSHOT.is_file() or SNAPSHOT.read_text(encoding="utf-8") != expected:
            print(
                f"{SNAPSHOT.relative_to(ROOT)} is stale; run python3 scripts/generate_method_provenance.py"
            )
            return 1
        print("method provenance table: current")
        return 0
    SNAPSHOT.write_text(expected, encoding="utf-8", newline="\n")
    print(f"wrote {SNAPSHOT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
