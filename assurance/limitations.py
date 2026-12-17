"""Reconcile reviewed limitations with live Assurance inputs, without reading planning prose.

Run python3 assurance/limitations.py [--json] [--owner FA-10]. A digest is a
review checkpoint, never evidence that a property holds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _paths  # noqa: E402, F401
import site_inventory as sites
from _repo import REPO_ROOT, load_toml

REGISTER = "assurance/limitation_review.json"

# Work ownership is policy, never a unit definition or assertion of coverage.
# Remove a work item from this set when closing it. No open obligation may remain.
OPEN_WORK = frozenset(f"FA-{n}" for n in range(10, 19)) | {"FC-6", "FC-12"}



def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class Obligation:
    source: str
    detail: object
    binding: str


def reviews(text, names):
    """The additional review uses unique suffixes and occasionally shares a row."""
    section = None
    current = []
    fields = set()
    seen = set()

    def finish():
        if current and (not {"Scope", "Control"} <= fields or not fields & {"Limits", "Assumptions"}):
            raise ValueError(f"{section} review {current}: missing scope, control or bounds")

    def resolve(heading):
        resolved = []
        for suffix in re.findall(r"`([^`]+)`", heading):
            matches = [sid for sid in names[section] if sid == suffix or sid.endswith("." + suffix)]
            if len(matches) != 1:
                raise ValueError(f"{section} review: unresolved or ambiguous {suffix}")
            sid = matches[0]
            if (section, sid) in seen:
                raise ValueError(f"{section} review: duplicate {sid}")
            seen.add((section, sid))
            resolved.append(sid)
        if not resolved:
            raise ValueError(f"unreadable review heading {heading}")
        return resolved

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("## "):
            finish()
            section = line[3:].lower()
            current = []
        elif line.startswith(("| Identity site |", "| Standing site |")):
            finish()
            section = line.split()[1].lower()
            current = []
        elif line.startswith(("### ", "| `")) and section not in names:
            raise ValueError(f"review outside a known section: {line}")
        elif section in names and line:
            if line.startswith("|"):
                if re.fullmatch(r"\| *-+ *\| *-+ *\|", line):
                    continue
                columns = line.split("|")
                if len(columns) != 4 or columns[-1] or not columns[2].strip():
                    raise ValueError(f"invalid review row: {line}")
                for sid in resolve(columns[1]):
                    yield section, sid, line
                continue
            if line.startswith("### "):
                finish()
                current = resolve(line)
                fields = set()
            elif line.startswith("- **"):
                match = re.fullmatch(r"- \*\*(.+?)\*\* +(.+)", line)
                if not current or not match or match[1] in fields:
                    raise ValueError(f"invalid review field: {line}")
                fields.add(match[1])
            for sid in current:
                yield section, sid, line
    finish()


def review_target(index, file, item):
    """Bind the reason for an exclusion to the production body it describes."""
    if problem := index.item_problem(file, item):
        raise ValueError(f"{file} {item}: {problem}")
    src = index.parsed(file)
    if (not sites.coverage.production_file(Path(file)) or
            not sites.coverage._production(src, src.by_locator[item])):
        raise ValueError(f"{file} {item}: test-only review target")
    token = src.digest(item, "full")
    if not token:
        raise ValueError(f"{file} {item}: missing production digest")
    return token


def exclusion_binding(index, file, item):
    """Include local uses when reviewing a helper whose callers supply its roles.

    A name reference can trigger re-review but never establishes a call or
    test coverage. Keep the scope explicit: this is not cross-module resolution.
    """
    token = review_target(index, file, item)
    src = index.parsed(file)
    name = src.by_locator[item].name
    reference = re.compile(rf"\b{re.escape(name)}\b")
    uses = []
    for locator, node in src.by_locator.items():
        if locator == item or node.kind not in {"fn", "const", "static"}:
            continue
        if (reference.search(src.skel, node.head_end, node.end)
                and sites.coverage._production(src, node)):
            uses.append((locator, review_target(index, file, locator)))
    return digest([token, sorted(uses)]) if uses else token


def review_annotations(kind, data, decisions, index):
    for row in data.get("non_sites", []):
        if set(row) != {"file", "items", "reason"} or not isinstance(row["items"], list) or not row["items"]:
            raise ValueError(f"{kind}: exclusions need a file, nonempty items and a reason")
        file = row["file"]
        for item in row["items"]:
            yield (f"excluded/{kind}/{file}/{item}", row["reason"], exclusion_binding(index, file, item))
    for category, files in decisions[kind].items():
        for file, items in files.items():
            for item, reason in items.items():
                bind = exclusion_binding if category == "excluded" else review_target
                yield (f"candidate/{kind}/{category}/{file}/{item}", reason, bind(index, file, item))


def operation_test_binding(index, selector):
    """Fingerprint the selected assertion, without awarding execution credit."""
    from review_items import items_digest
    from test_evidence import closure

    kind, _, ref = selector.partition(":")
    file, _, name = ref.rpartition("::")
    if kind == "unit":
        items = sites.coverage.unit_items(index, selector)
        if len(items) != 1:
            raise ValueError(f"{selector}: expected one Rust test")
        src, node = items[0]
        token = src.digest(node.locator, "full")
    elif kind == "python" and file.endswith(".py") and name:
        token, problem = items_digest(index.root / file, [f"fn {name}"])
        if problem:
            raise ValueError(f"{selector}: unresolved operation test")
    else:
        raise ValueError(f"{selector}: unresolved operation test")
    helpers = closure(index.root / file, name)
    if not token or not helpers.strip():
        raise ValueError(f"{selector}: missing operation test source closure")
    return digest([token, helpers])


def operation_obligations(index, operations, proof_bindings):
    """Review even empty limitation lists against the actual code-bound checks."""
    from operation_records import record_justification, verified_operations

    verified = verified_operations(index.records)
    seen = set()
    test_tokens = {}
    for op in operations:
        oid = op["id"]
        if oid in seen:
            raise ValueError(f"{oid}: duplicate operation")
        seen.add(oid)
        checks = record_justification(index.records, op)
        if not checks or checks != op["justification"]:
            raise ValueError(f"{oid}: missing or stale operation justification")
        token = index.parsed(op["file"]).digest(op["item"], "full")
        if token is None:
            raise ValueError(f"{oid}: missing operation implementation")
        records = verified.get(oid, [])
        links = {record: proof_bindings[record] for record in records}
        tests = {}
        for check in checks:
            if check["kind"] == "test":
                ref = check["test"]
                if ref not in test_tokens:
                    test_tokens[ref] = operation_test_binding(index, ref)
                tests[ref] = test_tokens[ref]
            elif (check["binds"] not in {"code", "model", "none"} or not check["names"]
                  or any(not isinstance(name, str) or not name.strip() for name in check["names"])):
                raise ValueError(f"{oid}: malformed formal evidence")
        if not tests and not any(c.get("binds") in {"code", "model"} for c in checks):
            raise ValueError(f"{oid}: no linked test or bound check")
        binding = [op["file"], op["item"], token, op["implementation"], checks, links, tests]
        if not op["limitations"]:
            reason = op.get("empty", {}).get("limitations")
            direct = [c for c in checks if c.get("binds") == "code" and isinstance(c.get("scope"), str) and c["scope"].strip()
                      and c["kind"] in {"verified_implementation", "bounded_model_check"}]
            if not direct or not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{oid}: empty limitations need a reason and a code-bound scope")
            yield f"operation_scope/{oid}", dict(reason=reason, checks=direct), binding
        for value in op["limitations"]:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{oid}: empty limitation")
            yield (f"operation/{oid}/{digest(value)[:16]}",
                   dict(limit=value, records=records, checks=checks), binding)
    missing = verified.keys() - seen
    if missing:
        raise ValueError(f"missing operation records: {sorted(missing)}")


def campaign_inputs(root, case, fingerprinter=None):
    """Include the selected target and shared diagnostic sources, never infer a kill."""
    import adversarial

    paths = adversarial._case_files(root, case["runner"], case["test"])
    if case["runner"] != "kernel":
        from evidence_fingerprint import Fingerprinter

        base = root.resolve()
        paths = [base / path.relative_to(root) for path in paths]
        # Source scanning needs the package directory, not Cargo dependency resolution.
        scanner = fingerprinter or Fingerprinter(base, metadata={"packages": []})
        if case["runner"] in {"rust", "facade", "kani"}:
            crate = {"rust": base / "assurance/adversarial",
                     "facade": base / "crates/antecedent",
                     "kani": base / "assurance/proofs/kani"}[case["runner"]]
            scan = scanner.scan_rust(paths, crate, test_build=True)
            paths = sorted(set(paths) | scan.files)
        elif case["runner"] == "python":
            paths = sorted(set(paths) | {p for path in paths for p in scanner.scan_python(path).files})
        return [root / path.relative_to(base) for path in paths], None
    target = adversarial._kernel_target(root, case)
    features = adversarial._kernel_features(root, case)
    crate = paths[0].relative_to(root).parts[1]
    # The adapter and its comparison may live in different Rust modules.
    # Test support can be supplied by a direct Cargo dependency.
    from evidence_binding import _dependency_names
    packages = {crate} | _dependency_names(load_toml(root / "crates" / crate / "Cargo.toml"))
    literal = '"' + case["assertion"]
    helpers = {path for path, text in adversarial._runner_sources(root, "kernel")
               if literal in text and path.relative_to(root).parts[1] in packages}
    if not helpers:
        raise ValueError(f"{case['id']}: missing kernel assertion source")
    return sorted(set(paths) | helpers), (target, features)


def direct_control_candidates(index, runs):
    """Join unique mutation spans to actual same-selector entries, never award a kill.

    A test that also enters a neighbouring writer does not make the mutant
    a control for that writer. Shared or indirect controls need separate review.
    """
    import adversarial

    observed = {}
    for case in index.campaign["cases"]:
        if case["runner"] != "kernel":
            continue
        paths = adversarial._case_files(index.root, "kernel", case["test"])
        if len(paths) != 1:
            raise ValueError(f"{case['id']}: ambiguous or missing kernel source")
        ref = f"unit:{paths[0].relative_to(index.root)}::{case['test']}"
        if ref in runs:
            observed[case["id"]] = ref
    candidates = {}
    for mutant in index.campaign["mutations"]:
        file = mutant["file"]
        cases = sorted(set(mutant["caught_by"]) & observed.keys())
        if not cases:
            continue
        parsed = index.parsed(file)
        if parsed is None:
            continue
        try:
            span = adversarial.mutated_function_span(parsed.text, mutant["old"], mutant["new"])
        except ValueError:
            # Non-function, token-equivalent and unsupported edits have no direct owner.
            continue
        for case in cases:
            ref = observed[case]
            for source, item in runs[ref]:
                if file != source:
                    continue
                node = parsed.by_locator[item]
                if (node.head_end, node.end) == span:
                    candidates.setdefault((file, item), []).append(
                        dict(mutation=mutant["id"], case=case, selector=ref))
    return candidates


def discover(root, *, index=None):
    index = index or sites.Index(root)
    return _discover_checked(root, index, sites.checked_snapshot(root, index))


def _discover_checked(root, index, snapshot):
    """Reuse the inventory gate's validated snapshot without re-profiling."""
    result = {}

    def add(key, path, detail, binding=None):
        if key in result:
            raise ValueError(f"duplicate obligation {key}")
        result[key] = Obligation(str(path), detail, digest([key, str(path), detail, binding]))

    import adversarial
    import formal_receipts
    from proofs import check_files

    files = {}

    def file_digest(rel):
        if rel not in files:
            files[rel] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        return files[rel]

    proof_bindings = {}
    for record in index.records["records"]:
        key = "proof/" + record["id"]
        if record["id"] in proof_bindings or not record["checks"]:
            raise ValueError(f"{key}: duplicate proof or no checks")
        evidence = [formal_receipts.binding(record)]
        for check in record["checks"]:
            evidence.extend((rel, file_digest(rel)) for rel in check_files(check))
            for kind in ("rust_items", "model_items"):
                for locator in check.get(kind, []):
                    source = index.parsed(locator["file"])
                    for item in locator["items"]:
                        token = source.digest(item, "full")
                        if token is None:
                            raise ValueError(f"{key}: unresolved {kind} {item}")
                        evidence.append((kind, locator["file"], item, token))
        proof_binding = digest(evidence)
        proof_bindings[record["id"]] = proof_binding
        for field in ("scope", "trusted", "limitations"):
            values = [record[field]] if field == "scope" else record[field]
            for value in values:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{key}: empty {field}")
                add(f"{key}/{field}/{digest(value)[:16]}", "assurance/proof_records.toml",
                    value, proof_binding)
    operations = "assurance/operation_records.toml"
    for key, detail, binding in operation_obligations(
        index, load_toml(root / operations)["operations"], proof_bindings
    ):
        add(key, operations, detail, binding)
    folder = Path("assurance/identity")
    inventories, production, decisions = sites.checked_inventories(root, index, snapshot)
    names = {kind: {s["id"] for s in data["sites"]} for kind, data in inventories.items()}
    review = folder / "fixed_assertion_review.md"
    blocks = {}
    for kind, sid, line in reviews((root / review).read_text(), names):
        blocks.setdefault((kind, sid), []).append(line)
    # This is discovery of kernel review candidates, never a support-unit index.
    runs = snapshot["execution"]
    problems = adversarial.validate(root, index.campaign)
    if problems:
        raise ValueError("invalid adversarial evidence: " + "; ".join(problems))
    controls = direct_control_candidates(index, runs)
    hits = {}
    for ref, locations in runs.items():
        for file, item in locations:
            hits.setdefault((file, item), []).append(ref)
    for kind, items in production.items():
        for (file, item), mechanism in items.items():
            add(f"source/{kind}/{file}/{item}", file,
                dict(mechanism=mechanism, entered_by=sorted(hits.get((file, item), []))),
                review_target(index, file, item))
    candidates = folder / "site_candidates.toml"
    for kind, data in inventories.items():
        path = folder / f"{kind}_sites.toml"
        for site in data["sites"]:
            sid = site["id"]
            key = f"{kind}/{sid}"
            binding, checks = sites.coverage.evidence(site, index)
            detail = dict(property=sites.coverage.property_of(site), checks=checks,
                          follow_up=sites.coverage.follow_up(site, checks),
                          note=site.get("note"), reason=site.get("reason"),
                          concern=site.get("concern"))
            direct = controls.get((site["file"], site["item"]), [])
            if direct:
                detail["direct_control_candidates"] = direct
            add(key, path, detail, binding)
            if (kind, sid) in blocks:
                add("review/" + key, review, blocks[kind, sid], binding)
            for c in site.get("collections", []):
                if c["concern"]:
                    add(f"collection/{sid}/{c['name']}", path, c["concern"], binding)
        for key, reason, token in review_annotations(kind, data, decisions, index):
            add(key, path if key.startswith("excluded/") else candidates, reason, token)
    campaign = "assurance/adversarial/adversarial_campaign.toml"
    from evidence_fingerprint import Fingerprinter
    fingerprinter = Fingerprinter(root.resolve(), metadata={"packages": []})
    for case in index.campaign["cases"]:
        paths, selection = campaign_inputs(root, case, fingerprinter)
        sources = sorted(str(path.relative_to(root)) for path in paths)
        inputs = [index.campaign["runners"][case["runner"]], [(p, file_digest(p)) for p in sources]]
        if selection:
            inputs.append(selection)
        add("case/" + case["id"], campaign, case, inputs)
    for mutation in index.campaign["mutations"]:
        add("mutation/" + mutation["id"], campaign, mutation,
            [file_digest(mutation["file"]), [result["case/" + c].binding for c in mutation["caught_by"]]])
    return result


def proof_owner(record):
    family = record.partition(".")[0]
    if family == "composition":
        if record.endswith(".unit_evidence"):
            return "FA-17"
        return "FA-13"
    return {
        "identity": "FA-10", "claim_standing": "FA-11", "support": "FA-11",
        "contract": "FA-14", "obligation": "FA-14", "proposal": "FA-14",
        "ledger": "FA-15", "acceptance": "FA-16", "artifact": "FA-16",
        "revalidation": "FC-6", "prepared": "FC-6", "state": "FA-18",
        "compiler": "FC-12", "execution": "FA-18", "design": "FC-12",
    }.get(family)


def disposition(key, row):
    """Conservative follow-up by source and property. Execution alone resolves nothing."""
    category, *path = key.split("/")
    if category == "excluded" or category == "candidate" and path[1] == "excluded":
        if not isinstance(row.detail, str) or not row.detail.strip():
            raise ValueError(f"{key}: exclusion needs a reason")
        return "inapplicable", row.detail
    if category == "proof":
        record, field, _ = path
        if field == "scope":
            return "bounded", row.detail
        if field == "trusted" and row.detail == "the Lean 4 kernel":
            return "external", row.detail
        if field not in {"limitations", "trusted"}:
            raise ValueError(f"{key}: unclassified proof field")
        owner = proof_owner(record)
    elif category == "operation_scope":
        return "bounded", row.detail["reason"]
    elif category == "operation":
        records = set(row.detail["records"])
        owners = {proof_owner(record) for record in records}
        if None in owners:
            raise ValueError(f"{key}: unclassified proof owner")
        checks = row.detail["checks"]
        # A translation cannot discharge another record's model-to-code gap,
        # even when both records belong to the same scientific family.
        direct = {c["record"] for c in checks if c.get("binds") == "code"}
        if len(owners) != 1 or records - direct:
            owners.add("FA-18")
        if not owners <= OPEN_WORK:
            raise ValueError(f"{key}: no open assignment for {sorted(owners - OPEN_WORK)}")
        return "assigned", sorted(owners)
    elif category in {"case", "mutation"}:
        owner = "FA-12"
    elif category in {"identity", "standing", "collection", "candidate", "review", "source"}:
        kind = path[0] if category in {"candidate", "review", "source"} else category
        owner = {"identity": "FA-10", "collection": "FA-10", "standing": "FA-11"}.get(kind)
    else:
        owner = None
    if owner not in OPEN_WORK:
        raise ValueError(f"{key}: no open assignment ({owner})")
    return "assigned", [owner]


def checkpoint(live):
    """One review digest per source class. No roster or verdict is stored."""
    groups = {}
    for key, row in sorted(live.items()):
        state, reason = disposition(key, row)
        group = key.partition("/")[0]
        # Keep existing single-owner checkpoints stable.
        value = reason[0] if state == "assigned" and len(reason) == 1 else reason
        groups.setdefault(group, []).append((key, row.binding, state, value))
    return {group: {"count": len(rows), "sha256": digest(rows)}
            for group, rows in groups.items()}


def validate(live, previous):
    current = checkpoint(live)
    problems = []
    for group in sorted(current.keys() | previous.keys()):
        if group not in current:
            problems.append(f"{group}: orphan review")
        elif group not in previous:
            problems.append(f"{group}: missing review")
        elif previous[group] != current[group]:
            problems.append(f"{group}: stale review, inspect python3 assurance/limitations.py --json")
    return problems


def _checked_errors(root, index, snapshot):
    live = _discover_checked(root, index, snapshot)
    return validate(live, json.loads((root / REGISTER).read_text()))


def errors(root=REPO_ROOT, *, index=None):
    try:
        index = index or sites.Index(root)
        return _checked_errors(root, index, sites.checked_snapshot(root, index))
    except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError, RuntimeError) as exc:
        return [f"cannot reconcile limitations: {exc}"]


def unit_report(root):
    """The compiler supplies the domain, execution supplies observations."""
    import derived_units
    import unit_index

    units = derived_units.units(root)
    observed = unit_index.load(root) if (root / "assurance/unit_index.json").is_file() else {}
    for kind, ident in sorted(units | observed.keys()):
        key = (kind, ident)
        row = observed.get(key, {})
        yield dict(kind=kind, id=ident, compiled=key in units, indexed=key in observed,
                   verification=row.get("verification", []), measurement=row.get("measurement", []),
                   verification_current=row.get("verification_current", []),
                   measurement_current=row.get("measurement_current", []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit one JSON object per obligation")
    parser.add_argument("--owner")
    parser.add_argument("--units", action="store_true", help="compare compiler units to generated evidence links")
    parser.add_argument("--checkpoint", action="store_true", help="print candidate review digests")
    args = parser.parse_args()
    if args.units:
        rows = list(unit_report(REPO_ROOT))
        gaps = [r for r in rows if r["compiled"] != r["indexed"]]
        for row in rows if args.json else gaps:
            print(json.dumps(row, sort_keys=True))
        if not args.json:
            print(f"{sum(r['compiled'] for r in rows)} compiler units, {len(gaps)} index mismatches")
        return int(bool(gaps))
    live = discover(REPO_ROOT)
    if args.checkpoint:
        print(json.dumps(checkpoint(live), indent=2, sort_keys=True))
        return 0
    counts = Counter()
    for key, row in sorted(live.items()):
        state, reason = disposition(key, row)
        owners = reason if state == "assigned" else []
        if args.owner and args.owner not in owners:
            continue
        counts.update(owners or [state])
        if args.json:
            print(json.dumps(dict(id=key, state=state, owners=owners, reason=reason if not owners else None, **vars(row)), sort_keys=True))
        elif args.owner:
            print(key, row.detail)
    if not args.json:
        print(json.dumps(counts, sort_keys=True))
    problems = validate(live, json.loads((REPO_ROOT / REGISTER).read_text()))
    for problem in problems:
        print(problem, file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError, RuntimeError) as exc:
        sys.exit(f"cannot reconcile limitations: {exc}")
