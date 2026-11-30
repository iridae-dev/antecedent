#!/usr/bin/env python3
"""Baseline evidence that no execution link or resolution covers (ADR 0031).

Read through `python3 scripts/evidence_links.py residue`. For every item supported at a
baseline ref (`assurance/evidence_baseline.json`), each scientific pass and coverage record
that backed it must, today, link to the item's unit (`assurance/evidence_links.json`) or be
covered by a resolution (`assurance/evidence_resolutions.toml`) bound to the current digests
of both sides. What is left is the residue, classified:

  lost       the pass or record no longer exists
  moved      it exists and links only to other units
  uncovered  it exists and links to no unit at all
  ambiguous  its test executed several units of the item's kind, declared none of them, and was
             handed no result of the item's unit
  refused    its test executed the item's unit, and the unit refused
  retired    the item's unit no longer has a claim source

A resolution names a baseline item, the evidence it settles (`*` for all of it), the units
it now belongs to, a kind (same, split, merged, narrowed, retired), a reason and an author.
It goes stale when the baseline item or any named unit's claim source changes.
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


import functools
import hashlib
import json
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
RESOLUTIONS = ROOT / "assurance" / "evidence_resolutions.toml"
RESOLUTION_KINDS = ("same", "split", "merged", "narrowed", "retired")
RESIDUE_KINDS = ("lost", "moved", "uncovered", "ambiguous", "refused", "retired")
# Claim sources in the current tree. `evidence_baseline` names the same registries at their
# paths under the baseline refs, which still store them under parity/.
CELLS = "assurance/support/support_cells.toml"
GRAPHLESS = "assurance/support/support_graphless.toml"
CAPABILITIES = "assurance/support/capability_records.toml"


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def claim_sources() -> dict[tuple[str, str], dict]:
    """(kind, id) -> the current claim-source row of every unit."""
    import evidence_baseline as eb

    def read(path: str) -> dict:
        return tomllib.loads((ROOT / path).read_text(encoding="utf-8"))

    rows: dict[tuple[str, str], dict] = {}
    for cell in read(CELLS).get("cell", []):
        rows[("matrix", eb.cell_ident(cell))] = cell
    for row in read(GRAPHLESS).get("support", []):
        rows[("graphless", eb.graphless_ident(row))] = row
    for record in read(CAPABILITIES).get("record", []):
        rows[("capability", str(record["id"]))] = record
    from gate_support import raw_native_claims

    for key, claim in raw_native_claims(ROOT).items():
        record = rows.get(key)
        if record is None:
            rows[key] = claim
            continue
        if any(record.get(field) != claim[field] for field in ("native_binding", "rust_operation")):
            raise ValueError(f"Rust publication {key[1]} does not match its declared native result")
        rows[key] = {**claim, **record}
        rows[key].pop("scientific_debt")
    return rows


def unit_key(text: str) -> tuple[str, str]:
    kind, _, ident = text.partition(":")
    return kind, ident


def item_digest(item: dict) -> str:
    return digest({"kind": item["kind"], "id": item["id"], "evidence": item["evidence"]})


def claim(row: dict) -> dict:
    """A claim source without its record attachments, which execution links replace."""
    import evidence_baseline as eb

    attached = {"calibration", "measurement_suite", "historical_coverage_records", *eb.CAPABILITY_LISTS}
    kept = {k: v for k, v in row.items() if k not in attached}
    if isinstance(kept.get("inference_outputs"), list):
        kept["inference_outputs"] = [
            {k: v for k, v in output.items() if k not in attached} if isinstance(output, dict) else output
            for output in kept["inference_outputs"]]
    return kept


def unit_digest(sources: dict[tuple[str, str], dict], unit: tuple[str, str]) -> str | None:
    if unit[0] == "construction":
        from unit_index import construction_binding

        cell, _, key = unit[1].partition("#")
        row = sources.get(("matrix", cell))
        if row is None or not key:
            return None
        binding = construction_binding(row, key)
        if binding is None:
            return None
        return digest({"construction": unit[1], "cell": claim(row), "definition": binding})
    row = sources.get(unit)
    return digest(claim(row)) if row is not None else None


def load_resolutions() -> list[dict]:
    if not RESOLUTIONS.is_file():
        return []
    return list(tomllib.loads(RESOLUTIONS.read_text(encoding="utf-8")).get("resolution", []))


def resolution_problems(resolutions: list[dict], items: dict[tuple[str, str], dict],
                        sources: dict[tuple[str, str], dict]) -> list[str]:
    problems = []
    for n, res in enumerate(resolutions, 1):
        where = f"resolution {n} ({res.get('item', '?')})"
        for field in ("item", "evidence", "kind", "units", "reason", "author", "baseline_digest", "unit_digests"):
            if field not in res:
                problems.append(f"{where}: missing {field}")
        if res.get("kind") not in RESOLUTION_KINDS:
            problems.append(f"{where}: kind must be one of {', '.join(RESOLUTION_KINDS)}")
        item = items.get(unit_key(str(res.get("item", ""))))
        if item is None:
            problems.append(f"{where}: names no baseline item")
            continue
        if res.get("baseline_digest") != item_digest(item):
            problems.append(f"{where}: stale, the baseline item changed")
        held = {f"pass:{p}" for e in item["evidence"].values() for ps in e["scientific"].values() for p in ps} | {
            f"record:{r}" for e in item["evidence"].values() for r in e["calibration"]}
        for evidence in evidence_of(res):
            if evidence != "*" and evidence not in held:
                problems.append(f"{where}: {evidence} is not evidence of the item")
        units = [unit_key(str(u)) for u in res.get("units") or []]
        if res.get("kind") == "retired" and units:
            problems.append(f"{where}: a retirement names no units")
        if res.get("kind") != "retired" and not units:
            problems.append(f"{where}: names no units")
        expected = {f"{k}:{i}": unit_digest(sources, (k, i)) for k, i in units}
        if any(v is None for v in expected.values()):
            problems.append(f"{where}: names a unit with no claim source")
        elif res.get("unit_digests", {}) != expected:
            problems.append(f"{where}: stale, a named unit's claim source changed")
        if not str(res.get("reason", "")).strip():
            problems.append(f"{where}: needs a reason")
    return problems


REACHED = ("executed", "returned", "cited", "declared")


def reached_units(entry: dict) -> list[tuple[str, str]]:
    """The units a link entry reaches: executed by its test, cited by a claim source, or named
    by a record below the facade (a declaration above it names an executed unit)."""
    return list(dict.fromkeys(tuple(u) for field in REACHED for u in entry.get(field, [])))


def is_alias(key: tuple[str, str], row: dict) -> bool:
    """A capability record standing for cells or rows, whose evidence is theirs."""
    return key[0] == "capability" and bool(row.get("matrix_units") or row.get("graphless_units"))


def evidence_of(res: dict) -> list[str]:
    """The evidence a resolution settles: one `pass:`/`record:` name, a list of them, or `*`."""
    evidence = res.get("evidence", "")
    return [str(e) for e in evidence] if isinstance(evidence, list) else [str(evidence)]


def settled_evidence(resolutions: list[dict]) -> dict[tuple[str, str], set[str]]:
    """Baseline item -> the evidence its resolutions settle (`*` for all of it)."""
    settled: dict[tuple[str, str], set[str]] = {}
    for res in resolutions:
        settled.setdefault(unit_key(str(res.get("item", ""))), set()).update(evidence_of(res))
    return settled


@functools.cache
def _resolution_context() -> tuple[dict[str, dict], dict[tuple[str, str], dict]]:
    import evidence_baseline as eb

    return {f"{i['kind']}:{i['id']}": i for i in eb.load()["items"]}, claim_sources()


def resolution(item: str, evidence: list[str], kind: str, units: list[str], reason: str,
               author: str = "charles") -> dict:
    """A resolution bound to the current digests of the baseline item and of each named unit."""
    items, sources = _resolution_context()
    if item not in items:
        raise SystemExit(f"{item}: names no baseline item")
    if kind not in RESOLUTION_KINDS:
        raise SystemExit(f"{kind}: kind must be one of {', '.join(RESOLUTION_KINDS)}")
    digests = {u: unit_digest(sources, unit_key(u)) for u in units}
    if any(d is None for d in digests.values()):
        raise SystemExit(f"{item}: names a unit with no claim source")
    return {"item": item, "evidence": evidence if len(evidence) != 1 else evidence[0], "kind": kind,
            "units": units, "reason": reason, "author": author,
            "baseline_digest": item_digest(items[item]), "unit_digests": digests}


def render_resolution(res: dict) -> str:
    def value(v: object) -> str:
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{json.dumps(k)} = {json.dumps(x)}" for k, x in v.items()) + " }"
        if isinstance(v, list) and len(json.dumps(v)) > 80:
            return "[\n" + "".join(f"  {json.dumps(x)},\n" for x in v) + "]"
        return json.dumps(v)

    return "[[resolution]]\n" + "".join(f"{k} = {value(v)}\n" for k, v in res.items())


def append_resolutions(resolutions: list[dict]) -> None:
    head = "" if RESOLUTIONS.is_file() else (
        "# ADR 0031 evidence resolutions: baseline evidence that no execution link covers, settled\n"
        "# by a reasoned resolution bound to the digests of both sides. Written with\n"
        "# `scripts/evidence_links.py resolve`; a stale entry is an error.\n")
    text = RESOLUTIONS.read_text(encoding="utf-8") if RESOLUTIONS.is_file() else head
    RESOLUTIONS.write_text(text + "".join("\n" + render_resolution(r) for r in resolutions),
                           encoding="utf-8")


def credits(entry: dict, key: tuple[str, str]) -> bool:
    """A returned result or an assertion selects its own unit across all unit kinds."""
    chosen = {tuple(u) for u in entry.get("declared", [])}
    if chosen:
        return key in chosen
    witnessed = {tuple(u) for field in ("returned", "cited") for u in entry.get(field, [])}
    if witnessed:
        return key in witnessed
    ran = {tuple(u) for u in entry.get("executed", [])}
    refused = {tuple(u) for u in entry.get("refused", [])}
    return ran == {key} and not refused


def residue_class(entry: dict, key: tuple[str, str]) -> tuple[str, list[str]] | None:
    reached = reached_units(entry)
    kind, ident = key
    credited = {unit for unit in reached if credits(entry, unit)}
    matching = {unit for unit in reached if unit == key or
                (kind == "matrix" and unit[0] == "construction" and unit[1].partition("#")[0] == ident)}
    if matching & credited:
        return None
    if key in {tuple(unit) for unit in entry.get("refused", [])}:
        label, other = "refused", credited or reached
    elif credited:
        label, other = "moved", credited
    elif reached:
        label, other = "ambiguous", reached
    else:
        label, other = "uncovered", ()
    return label, sorted(f"{unit_kind}:{unit}" for unit_kind, unit in other)


def residue() -> tuple[list[dict], list[str]]:
    import evidence_baseline as eb
    import evidence_links as el

    baseline = eb.load()
    links = el.load()
    sources = claim_sources()
    science = {str(r["test"]) for r in tomllib.loads(
        (ROOT / "assurance/verification/records.toml").read_text(encoding="utf-8")).get("record", [])}
    coverage = {str(r["id"]) for r in tomllib.loads(
        (ROOT / "assurance/measurement/records.toml").read_text(encoding="utf-8")).get("record", [])}
    items = {(i["kind"], i["id"]): i for i in baseline["items"]}
    resolutions = load_resolutions()
    problems = resolution_problems(resolutions, items, sources)
    settled = settled_evidence([r for r in resolutions if not resolution_problems([r], items, sources)])

    out = []
    for key, item in sorted(items.items()):
        kind, ident = key
        done = settled.get(key, set())
        if "*" in done:
            continue
        if key not in sources:
            out.append({"item": f"{kind}:{ident}", "evidence": "*", "residue": "retired", "links": []})
            continue
        passes = {p for e in item["evidence"].values() for ps in e["scientific"].values() for p in ps}
        records = {r for e in item["evidence"].values() for r in e["calibration"]}
        for evidence, exists, entry in (
            *((f"pass:{p}", p in science, links["passes"].get(p, {})) for p in sorted(passes)),
            *((f"record:{r}", r in coverage, links["records"].get(r, {})) for r in sorted(records)),
        ):
            if evidence in done:
                continue
            if not exists:
                out.append({"item": f"{kind}:{ident}", "evidence": evidence, "residue": "lost", "links": []})
                continue
            if classification := residue_class(entry, key):
                label, readers = classification
                out.append({"item": f"{kind}:{ident}", "evidence": evidence,
                            "residue": label, "links": readers})
    return out, problems


def main(args) -> int:
    rows, problems = residue()
    for problem in problems:
        print(f"evidence resolutions: {problem}", file=sys.stderr)
    if getattr(args, "json", False):
        print(json.dumps(rows, indent=1))
    else:
        by = Counter((r["residue"], r["item"].split(":", 1)[0], r["evidence"].split(":", 1)[0]) for r in rows)
        print(f"evidence residue: {len(rows)} unmatched baseline evidence")
        for (label, kind, evidence), n in sorted(by.items()):
            print(f"  {label:9} {kind:10} {evidence:6} {n}")
    return 1 if rows or problems else 0
