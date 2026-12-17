"""Reconcile reviewed limitations with live Assurance inputs, without reading planning prose.

Run python3 assurance/limitations.py [--json] [--owner FA-10] [--summary]. A digest is a
review checkpoint, never evidence that a property holds.

Each obligation is dispositioned from evidence: execution entries, class
correspondence, generated and campaign results, and structured bounds. States:
resolved, bounded, external, inapplicable, assigned and open. An open row reports
the work item that owns the gap and the machine-readable reasons it is open.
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
import limitation_entries
import site_inventory as sites
from _repo import REPO_ROOT, load_toml

REGISTER = "assurance/limitation_review.json"

# Work ownership is policy, never a unit definition or assertion of coverage.
# Remove a work item from this set when closing it. No open obligation may remain.
OPEN_WORK = frozenset(f"FA-{n}" for n in range(10, 19)) | {"FC-6", "FC-12"}
# The identity, standing and controls items own the evidence itself; a bound may not hand
# a gap in that evidence back to them.
SOURCE_OWNERS = {"identity": "FA-10", "collection": "FA-10", "standing": "FA-11"}
CONTROLS_OWNER = "FA-12"
EVIDENCE_OWNERS = frozenset({*SOURCE_OWNERS.values(), CONTROLS_OWNER})
CAMPAIGN = "assurance/adversarial/adversarial_campaign.toml"
# Primitive-level controls of the unordered classes.
PRIMITIVE_FILES = frozenset({"crates/antecedent-core/src/identity.rs",
                             "crates/antecedent-core/src/framing.rs",
                             "crates/antecedent-core/src/canonical_order.rs"})
PRIMITIVE_PROPERTIES = ("order", "multiplicity")
PRIMITIVE_RECORD = "identity.canonical_framing_injective"
UNORDERED = ("set", "multiset")
STANDING_PROPERTIES = {"elevation", "premise", "stale_authority", "restoration", "propagation", "recomputation"}
# Standing property a mutation must plant to be a control for an action or a facet.
ACTION_PROPERTIES = {
    "set": {"elevation"}, "transform": {"elevation"},
    "compose": {"elevation", "premise", "propagation"},
    "carry": {"propagation", "stale_authority"},
    "restore": {"restoration"}, "check": {"premise", "admission"},
}
FACET_PROPERTIES = {
    "kind": {"elevation"}, "identification": {"elevation", "premise"}, "domains": {"premise", "propagation"},
    "support": {"elevation", "premise"}, "trust": {"stale_authority"}, "statement": {"propagation", "elevation"},
    "calibration": {"stale_authority"}, "revalidation": {"recomputation", "propagation"},
    "obligations": {"premise"},
}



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
            if problems := limitation_entries.entry_problems(value, OPEN_WORK):
                raise ValueError(f"{oid}: {'; '.join(problems)}")
            yield (f"operation/{oid}/{digest(limitation_entries.text(value))[:16]}",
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


class Live(dict):
    """Live obligations plus the evidence they are dispositioned against."""

    context = None


def discover(root, *, index=None):
    index = index or sites.Index(root)
    return _discover_checked(root, index, sites.checked_snapshot(root, index))


def _discover_checked(root, index, snapshot):
    """Reuse the inventory gate's validated snapshot without re-profiling."""
    result = Live()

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
                if field == "limitations":
                    if problems := limitation_entries.entry_problems(value, OPEN_WORK):
                        raise ValueError(f"{key}: {'; '.join(problems)}")
                elif not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{key}: empty {field}")
                # A string keeps its identifier when it becomes a structured entry.
                add(f"{key}/{field}/{digest(limitation_entries.text(value))[:16]}",
                    "assurance/proof_records.toml", value, proof_binding)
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
            if "bound" in site:
                detail["bound"] = site["bound"]
            direct = controls.get((site["file"], site["item"]), [])
            if direct:
                detail["direct_control_candidates"] = direct
            add(key, path, detail, binding)
            if (kind, sid) in blocks:
                add("review/" + key, review, blocks[kind, sid], binding)
            for c in site.get("collections", []):
                if c["concern"]:
                    detail = c["concern"] if "bound" not in c else dict(concern=c["concern"], bound=c["bound"])
                    add(f"collection/{sid}/{c['name']}", path, detail, binding)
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
    result.context = evidence_context(root, index, snapshot, inventories, decisions)
    return result


def evidence_context(root, index, snapshot, inventories, decisions):
    """Generated mutations and the results that match the current sources."""
    import adversarial

    generated = adversarial.generated_mutations(root)
    results = adversarial.current_results(root, index.campaign, generated)
    return Evidence(index=index, snapshot=snapshot, inventories=inventories, campaign=index.campaign,
                    generated=generated, results=results, records=index.records["records"],
                    decisions=decisions)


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


@dataclass(frozen=True)
class Disposition:
    state: str
    owners: tuple = ()
    reasons: tuple = ()
    reason: str | None = None
    strength: str | None = None

    def value(self):
        """The part of the disposition a review checkpoint binds."""
        if self.state == "assigned" and not self.reasons:
            return list(self.owners)
        if self.state == "open":
            return dict(owners=list(self.owners), reasons=list(self.reasons))
        if self.strength:
            return dict(reason=self.reason, strength=self.strength)
        if self.reasons:
            return dict(reason=self.reason, owners=list(self.owners), reasons=list(self.reasons))
        return self.reason


def reason(code, detail, **extra):
    return dict(code=code, detail=detail, **extra)


def _detected(row, strength=None):
    return bool(row) and row.get("outcome") == "detected" and (strength is None or row.get("strength") == strength)


def _entry(site):
    return site["file"], site["item"]


class Evidence:
    """The execution, generated-mutation and campaign evidence that dispositions read.

    Everything is injected so a fixture can stand for the snapshot and the results.
    """

    def __init__(self, *, index, snapshot, inventories, campaign, generated, results, records,
                 decisions=None, correspondence=None):
        self.index = index
        self.sites = {kind: {s["id"]: s for s in data["sites"]} for kind, data in inventories.items()}
        self.entered = {}
        self.selectors = {}
        for ref, locations in snapshot["execution"].items():
            self.selectors[ref] = {tuple(loc) for loc in locations}
            for loc in self.selectors[ref]:
                self.entered.setdefault(loc, set()).add(ref)
        self.snapshot = snapshot
        self.campaign = list(campaign["mutations"])
        self.generated = {}
        for mutation in generated:
            self.generated.setdefault(mutation["site"], []).append(mutation)
        self.results = results
        self.records = {r["id"] for r in records}
        self.decisions = decisions or {}
        self._correspondence = correspondence
        self._classes = None
        self._memo = {}

    # -- helpers
    def correspondence(self, site):
        if self._correspondence:
            return self._correspondence(site)
        if self._classes is None:
            self._classes = sites.coverage.ClassMap(self.index, self.sites["identity"].values())
        return sites.coverage.class_correspondence(site, self.index, self.snapshot, self._classes)

    def sites_at(self, kind, file, item):
        return [s for s in self.sites.get(kind, {}).values() if _entry(s) == (file, item)]

    def excluded(self, kind, file, item):
        return self.decisions.get(kind, {}).get("excluded", {}).get(file, {}).get(item)

    def _bounded(self, bound, reasons, kind):
        problems = limitation_entries.bound_problems(bound, OPEN_WORK, EVIDENCE_OWNERS)
        if problems:
            raise ValueError(f"{kind}: {'; '.join(problems)}")
        owners = (bound["owner"],) if bound["kind"] == "assigned" else ()
        return Disposition(bound["kind"], owners, tuple(reasons), bound["reason"])

    def _primitive_controls(self):
        """Reasons the primitive-level controls of the unordered classes fail."""
        reasons = []
        for prop in PRIMITIVE_PROPERTIES:
            controls = [m for m in self.campaign if m["file"] in PRIMITIVE_FILES and m.get("property") == prop]
            if not controls:
                reasons.append(f"no campaign mutation with property {prop} in the primitives")
                continue
            missed = sorted(m["id"] for m in controls if not _detected(self.results.get(m["id"])))
            if missed:
                reasons.append(f"property {prop} controls not detected: {missed}")
        if PRIMITIVE_RECORD not in self.records:
            reasons.append(f"formal record {PRIMITIVE_RECORD} is absent")
        return reasons

    # -- sites
    def site(self, kind, sid):
        key = kind, sid
        if key not in self._memo:
            site = self.sites[kind][sid]
            reasons = self._identity(site) if kind == "identity" else self._standing(site)
            if not reasons:
                self._memo[key] = Disposition("resolved", reason="evidence current")
            elif "bound" in site:
                self._memo[key] = self._bounded(site["bound"], reasons, sid)
            else:
                self._memo[key] = Disposition("open", (SOURCE_OWNERS[kind],), tuple(reasons))
        return self._memo[key]

    def _identity(self, site):
        reasons = []
        if not self.entered.get(_entry(site)):
            reasons.append(reason("a", "no executed selector entered the item"))
        reached, problems = self.correspondence(site)
        if problems:
            reasons.append(reason("b", "; ".join(sorted(problems))))
        omissions = [m for m in self.generated.get("identity/" + site["id"], []) if m.get("generated") == "omission"]
        weak = sorted(m["id"] for m in omissions if not _detected(self.results.get(m["id"]), "switch_hit"))
        if weak:
            reasons.append(reason("c", f"{len(weak)} of {len(omissions)} omission mutations not detected with switch_hit",
                                  mutations=weak[:3]))
        if set(reached) & set(UNORDERED):
            if missing := self._primitive_controls():
                reasons.append(reason("d", "; ".join(missing)))
        return reasons

    def _standing(self, site):
        reasons = []
        selectors = self.entered.get(_entry(site), set())
        if not selectors:
            reasons.append(reason("entered", "no executed selector entered the item"))
        generated = self.generated.get("standing/" + site["id"], [])
        if not generated:
            reasons.append(reason("mutations", "no generated standing mutation exists for the site"))
        else:
            weak = sorted(m["id"] for m in generated if not _detected(self.results.get(m["id"]), "switch_hit"))
            if weak:
                reasons.append(reason("mutations", f"{len(weak)} of {len(generated)} generated mutations not detected with switch_hit",
                                      mutations=weak[:3]))
        executed = {file for ref in selectors for file, _ in self.selectors[ref]}
        controls = {m.get("property") for m in [*self.campaign, *(g for gs in self.generated.values() for g in gs)]
                    if m["file"] in executed and m.get("property") in STANDING_PROPERTIES | {"admission"}
                    and _detected(self.results.get(m["id"]))}
        missing = [] if ACTION_PROPERTIES[site["action"]] & controls else [f"action {site['action']}"]
        missing += [f"facet {f}" for f in site["facets"] if not FACET_PROPERTIES[f] & controls]
        if missing:
            reasons.append(reason("controls", "no detected control of the matching standing property for " + ", ".join(missing)))
        return reasons

    def collection_bound(self, sid, name):
        site = self.sites["identity"].get(sid, {})
        return next((c.get("bound") for c in site.get("collections", []) if c["name"] == name), None)


_RANK = {"open": 0, "assigned": 1, "external": 2, "bounded": 3, "resolved": 4, "inapplicable": 5}


def _combine(parts):
    """Several registered sites at one item: the weakest state, with every reason."""
    parts = sorted(parts, key=lambda d: _RANK[d.state])
    worst = parts[0]
    if worst.state == "resolved" or len(parts) == 1:
        return worst
    reasons = tuple(r for d in parts if d.state == worst.state for r in d.reasons)
    return Disposition(worst.state, worst.owners, reasons, worst.reason)


def _owner(key, kind):
    owner = SOURCE_OWNERS.get(kind)
    if owner not in OPEN_WORK:
        raise ValueError(f"{key}: no open assignment ({owner})")
    return owner


def _need(ctx, key):
    if ctx is None:
        raise ValueError(f"{key}: dispositioning needs an evidence context")
    return ctx


def _structured(key, entry):
    """A limitation entry: a string defers to the record's owner logic, a table carries its own."""
    if isinstance(entry, str):
        return None
    if problems := limitation_entries.entry_problems(entry, OPEN_WORK):
        raise ValueError(f"{key}: {'; '.join(problems)}")
    if entry["disposition"] == "assigned":
        return Disposition("assigned", (entry["owner"],), reason=entry["text"])
    return Disposition(entry["disposition"], reason=entry["text"])


def evaluate(key, row, ctx=None):
    """The disposition of one obligation from its evidence. Execution alone resolves nothing."""
    category, *path = key.split("/")
    if category == "excluded" or category == "candidate" and path[1] == "excluded":
        if not isinstance(row.detail, str) or not row.detail.strip():
            raise ValueError(f"{key}: exclusion needs a reason")
        return Disposition("inapplicable", reason=row.detail)
    if category == "proof":
        record, field, _ = path
        if field == "scope":
            return Disposition("bounded", reason=row.detail)
        if field == "trusted" and row.detail == "the Lean 4 kernel":
            return Disposition("external", reason=row.detail)
        if field not in {"limitations", "trusted"}:
            raise ValueError(f"{key}: unclassified proof field")
        if field == "limitations" and (done := _structured(key, row.detail)):
            return done
        owner = proof_owner(record)
    elif category == "operation_scope":
        return Disposition("bounded", reason=row.detail["reason"])
    elif category == "operation":
        if done := _structured(key, row.detail.get("limit", "")):
            return done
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
        return Disposition("assigned", tuple(sorted(owners)))
    elif category in {"identity", "standing"}:
        _owner(key, category)
        return _need(ctx, key).site(category, path[0])
    elif category == "source":
        ctx = _need(ctx, key)
        kind = path[0]
        owner = _owner(key, kind)
        file = row.source
        item = key[len(f"source/{kind}/{file}/"):]
        found = ctx.sites_at(kind, file, item)
        if found:
            return _combine([ctx.site(kind, s["id"]) for s in found])
        if why := ctx.excluded(kind, file, item):
            return Disposition("inapplicable", reason=why)
        return Disposition("open", (owner,), (reason("unregistered", "unregistered mechanism"),))
    elif category == "review":
        _owner(key, path[0])
        site = _need(ctx, key).site(path[0], path[1])
        if site.state != "resolved":
            return site
        lines = row.detail if isinstance(row.detail, list) else [row.detail]
        limits = [re.sub(r"^- \*\*(?:Limits|Assumptions)\*\* *", "", line) for line in lines
                  if re.match(r"- \*\*(?:Limits|Assumptions)\*\*", line)]
        return Disposition("bounded", reason=" ".join(limits) or " ".join(lines))
    elif category == "collection":
        ctx = _need(ctx, key)
        owner = _owner(key, "collection")
        sid, name = path[0], "/".join(path[1:])
        concern = row.detail["concern"] if isinstance(row.detail, dict) else row.detail
        if (bound := ctx.collection_bound(sid, name)) is not None:
            return ctx._bounded(bound, [reason("concern", concern)], key)
        return Disposition("open", (owner,), (reason("concern", concern),))
    elif category == "case":
        found = _need(ctx, key).results.get(path[0])
        if found is None:
            return Disposition("open", (CONTROLS_OWNER,), (reason("stale", "not executed at current sources"),))
        if found.get("outcome") != "passed":
            return Disposition("open", (CONTROLS_OWNER,), (reason("baseline", f"baseline {found.get('outcome')}"),))
        return Disposition("resolved", reason="baseline passed at current sources")
    elif category == "mutation":
        found = _need(ctx, key).results.get(path[0])
        if found is None:
            return Disposition("open", (CONTROLS_OWNER,), (reason("stale", "not executed at current sources"),))
        outcome = found.get("outcome")
        if outcome == "detected":
            return Disposition("resolved", reason="detected", strength=found.get("strength"))
        code = {"undetected": "survivor"}.get(outcome, outcome)
        return Disposition("open", (CONTROLS_OWNER,), (reason(code, "survivor" if code == "survivor" else str(outcome)),))
    elif category == "candidate":
        return Disposition("open", (_owner(key, path[0]),), (reason("candidate", "unregistered candidate"),))
    else:
        owner = None
    if owner not in OPEN_WORK:
        raise ValueError(f"{key}: no open assignment ({owner})")
    return Disposition("assigned", (owner,))


def disposition(key, row, ctx=None):
    """(state, reason): the owners for an assigned or open row, otherwise the reason."""
    found = evaluate(key, row, ctx)
    return found.state, (list(found.owners) if found.state in {"assigned", "open"} else found.reason)


def checkpoint(live):
    """One review digest per source class. No roster or verdict is stored."""
    groups = {}
    ctx = getattr(live, "context", None)
    for key, row in sorted(live.items()):
        found = evaluate(key, row, ctx)
        if found.state in {"assigned", "open"} and not set(found.owners) <= OPEN_WORK:
            raise ValueError(f"{key}: no open assignment for {sorted(set(found.owners) - OPEN_WORK)}")
        group = key.partition("/")[0]
        # Keep existing single-owner checkpoints stable.
        value = found.value()
        if found.state == "assigned" and isinstance(value, list) and len(value) == 1:
            value = value[0]
        groups.setdefault(group, []).append((key, row.binding, found.state, value))
    return {group: {"count": len(rows), "sha256": digest(rows)}
            for group, rows in groups.items()}


def summary(live):
    """Counts per owner and state, and the most common reasons rows are open."""
    ctx = getattr(live, "context", None)
    by_state, by_owner, reasons = Counter(), {}, Counter()
    for key, row in sorted(live.items()):
        found = evaluate(key, row, ctx)
        by_state[found.state] += 1
        for owner in found.owners or ("-",):
            by_owner.setdefault(owner, Counter())[found.state] += 1
        if found.state == "open":
            for why in found.reasons:
                reasons[f"{key.partition('/')[0]}/{why['code']}"] += 1
    return dict(by_state=dict(by_state), by_owner={o: dict(c) for o, c in sorted(by_owner.items())},
                top_open_reasons=reasons.most_common(20))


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
    parser.add_argument("--summary", action="store_true", help="counts per owner and state, and the top open reasons")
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
    if args.summary:
        print(json.dumps(summary(live), indent=2, sort_keys=True))
        return 0
    counts = Counter()
    for key, row in sorted(live.items()):
        found = evaluate(key, row, live.context)
        owners = list(found.owners)
        if args.owner and args.owner not in owners:
            continue
        counts.update(owners or [found.state])
        if args.json:
            print(json.dumps(dict(id=key, state=found.state, owners=owners, reasons=list(found.reasons),
                                  reason=found.reason, strength=found.strength, **vars(row)), sort_keys=True))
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
