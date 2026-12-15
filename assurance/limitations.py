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

REGISTER = "assurance/limitations.toml"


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
    current = None
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].lower()
            current = None
        elif line.startswith(("| Identity site |", "| Standing site |")):
            section = line.split()[1].lower()
        elif section in names:
            if line.startswith("### ") or line.startswith("| `"):
                heading = line.split("|")[1] if line.startswith("|") else line
                current = []
                for suffix in re.findall(r"`([^`]+)`", heading):
                    matches = [sid for sid in names[section] if sid == suffix or sid.endswith("." + suffix)]
                    if len(matches) != 1:
                        raise ValueError(f"{section} review: unresolved or ambiguous {suffix}")
                    current.append(matches[0])
                if not current:
                    raise ValueError(f"unreadable review heading {line}")
            if current and line.strip():
                for sid in current:
                    yield section, sid, line.strip()


def discover(root):
    index = sites.Index(root)
    result = {}

    def add(key, path, detail, binding=None):
        if key in result:
            raise ValueError(f"duplicate obligation {key}")
        result[key] = Obligation(str(path), detail, digest([key, str(path), detail, binding]))

    for record in index.records["records"]:
        key = "proof/" + record["id"]
        for field in ("scope", "trusted", "limitations"):
            values = [record[field]] if field == "scope" else record[field]
            for value in values:
                add(f"{key}/{field}/{digest(value)[:16]}", "assurance/proof_records.toml",
                    value, [record["proposition"], record["checks"], record["operations"]])
    operations = "assurance/operation_records.toml"
    for op in load_toml(root / operations)["operations"]:
        for value in op["limitations"]:
            add(f"operation/{op['id']}/{digest(value)[:16]}", operations, value,
                [op["file"], op["item"], op["implementation"], op["justification"]])
    folder = Path("assurance/identity")
    inventories = {kind: sites.load(root, spec) for kind, spec in sites.INVENTORIES.items()}
    names = {kind: {s["id"] for s in data["sites"]} for kind, data in inventories.items()}
    review = folder / "fixed_assertion_review.md"
    blocks = {}
    for kind, sid, line in reviews((root / review).read_text(), names):
        blocks.setdefault((kind, sid), []).append(line)
    candidates = folder / "site_candidates.toml"
    decisions = load_toml(root / candidates)
    for kind, data in inventories.items():
        path = folder / f"{kind}_sites.toml"
        for site in data["sites"]:
            sid = site["id"]
            key = f"{kind}/{sid}"
            binding, checks = sites.coverage.evidence(site, index)
            detail = dict(property=sites.coverage.property_of(site), checks=checks,
                          follow_up=sites.coverage.follow_up(site, checks),
                          note=site.get("note"), reason=site.get("reason"))
            add(key, path, detail, binding)
            if (kind, sid) in blocks:
                add("review/" + key, review, blocks[kind, sid], binding)
            for c in site.get("collections", []):
                if c["concern"]:
                    add(f"collection/{sid}/{c['name']}", path, c["concern"], binding)
        for row in data.get("non_sites", []):
            add(f"excluded/{kind}/{row['file']}/{row['fn']}", path, row["reason"])
        for category, files in decisions[kind].items():
            for file, items in files.items():
                for item, reason in items.items():
                    add(f"candidate/{kind}/{category}/{file}/{item}", candidates, reason)
    campaign = "assurance/adversarial/adversarial_campaign.toml"
    cases = {case["id"]: case for case in index.campaign["cases"]}
    for case in cases.values():
        add("case/" + case["id"], campaign, case)
    for mutation in index.campaign["mutations"]:
        add("mutation/" + mutation["id"], campaign, mutation,
            [cases[c] for c in mutation["caught_by"]])
    return result


def validate(live, data):
    errors = []
    seen = set()
    resolved = set()
    owners = data["work"]
    allowed = {f"FA-{n}" for n in range(10, 19)} | {f"FC-{n}" for n in range(2, 13)}
    for owner, status in owners.items():
        if owner not in allowed or status not in {"open", "closed"}:
            errors.append(f"invalid work item {owner} ({status})")
    for state, group in data["dispositions"].items():
        if state not in {"assigned", "bounded", "external", "inapplicable", "resolved"}:
            errors.append(f"unknown disposition {state}")
        for reason, rows in group.items():
            if state == "assigned":
                if owners.get(reason) != "open" or reason not in allowed:
                    errors.append(f"unknown or closed assignment {reason}")
            elif not reason.strip():
                errors.append(f"{state} needs a justification")
            for key, binding in rows.items():
                if key in seen:
                    errors.append(f"{key}: duplicate disposition")
                seen.add(key)
                if key not in live:
                    errors.append(f"{key}: orphan disposition")
                    continue
                row = live[key]
                if row.binding != binding:
                    errors.append(f"{key}: stale disposition")
                if state == "external" and not (key.startswith("proof/") and "/trusted/" in key):
                    errors.append(f"{key}: only explicit trust premises can be external")
                if state == "inapplicable" and not (
                    key.startswith("excluded/") or key.startswith("candidate/") and "/excluded/" in key
                ):
                    errors.append(f"{key}: no exclusion")
                if state == "resolved":
                    resolved.add(key)
                    evidence = data.get("resolutions", {}).get(key)
                    if not evidence or evidence == key or evidence not in live or not evidence.startswith(
                        ("proof/", "case/", "mutation/")
                    ):
                        errors.append(f"{key}: missing supporting evidence")
                if state == "bounded" and not (key.startswith("proof/") and "/scope/" in key):
                    errors.append(f"{key}: bounded requires an explicit proof scope")
    errors.extend(f"{key}: orphan resolution" for key in sorted(data.get("resolutions", {}).keys() - resolved))
    errors.extend(f"{key}: missing disposition" for key in sorted(live.keys() - seen))
    return errors


def errors(root=REPO_ROOT):
    try:
        return validate(discover(root), load_toml(root / REGISTER))
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        return [f"cannot reconcile limitations: {exc}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--owner")
    args = parser.parse_args()
    live = discover(REPO_ROOT)
    data = load_toml(REPO_ROOT / REGISTER)
    problems = validate(live, data)
    by_key = {key: (state, reason) for state, group in data["dispositions"].items()
              for reason, rows in group.items() for key in rows}
    counts = Counter()
    for key, row in sorted(live.items()):
        state, reason = by_key.get(key, ("missing", ""))
        if args.owner and args.owner != reason:
            continue
        counts[reason if state == "assigned" else state] += 1
        if args.json:
            print(json.dumps(dict(id=key, state=state, reason=reason, **vars(row)), sort_keys=True))
        elif args.owner:
            print(key, row.detail)
    if not args.json:
        print(json.dumps(counts, sort_keys=True))
    for problem in problems:
        print(problem, file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
