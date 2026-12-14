"""Conservative source discovery and independently pinned evidence for site_inventory.

A match is a review candidate, never an assertion of semantic reachability.
Macros, aliases, indirect calls and unrecognised vocabularies need human review.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from formal_index import Index

# The identity boundary follows Identity.lean, Framing.lean and the labelled
# graph equivalence checks. A digest or a decoder alone supplies no evidence
# that this item chooses the semantics of a collection.
WRITER = re.compile(
    r"\b(?:CanonicalWriter|CanonPut|CanonicalEncode|CanonicalSink|CanonicalEncoder|"
    r"(?:u32|digest|word)_multiset|digest_set|canonical_label_order|canonical_pair|"
    r"sort_identity_pairs|is_canonical|sorted_digests)\b"
)
SINK = re.compile(
    r"\b(\w+)\s*(?::\s*&\s*mut\s+(?:\w+::)*CanonicalWriter\b|"
    r"=\s*(?:\w+::)*CanonicalWriter\s*::\s*new\b)"
)
SORT = re.compile(r"\.(?:sort(?:_unstable)?(?:_by(?:_key)?)?|dedup(?:_by(?:_key)?)?)\s*\(")
CANONICAL = re.compile(r"\b(?:is_strictly_ascending|windows|dedup|canonical_pair|canonical_label_order|sort_identity_pairs)\s*\(")
RESTORE = re.compile(r"^(?:(?:decode|restore|deserialize|from_wire|from_bytes)(?:_\w+)?|\w+_from_wire)$")
LABEL = r"(?:ClaimKind|IdentificationStatus|DomainStatus|ProviderTrust|CalibrationStanding|SupportStatus|StandingEffect)"
DEMAND = re.compile(r"\b(?:ClaimDemand|TerminalSpec|ParentSpec|MeasuredIntervalProgram|PointProgram)\s*\{")
CHANGE = re.compile(
    rf"\b(?:ClaimEnvelope|ClaimStanding|StatementStanding|ComposedStanding|{LABEL})\b"
)
TEST = re.compile(r"#\s*\[\s*(?:test|cfg\s*\(\s*test\s*\))\s*\]")
ROUTES = "crates/antecedent/tests/standing_demand.rs"


def identity_mechanism(node, head, body):
    if node.name == "is_canonical" and "IdentityWire" in node.locator and CANONICAL.search(body):
        return "canonical_form"
    if re.search(r"\b(?:GraphIdentityWire|DagWire|AdmgWire|LabeledStaticGraphIdentityWire)\b", head) and (
            CANONICAL.search(body) or SORT.search(body)):
        return "labelled_graph"
    if node.name == "sorted_digests" and SORT.search(body):
        return "collection"
    # A writer parameter is a framing implementation. For a local writer,
    # require the function itself to return or define an identity. A caller
    # constructing another object and passing through a digest is out of scope.
    if not (SINK.search(head) or re.search(r"->[^{}]*(?:Digest|Identity|\[u8;\s*32\])", head)
            or re.search(r"(?:^|_)(?:identity|digest|fingerprint)(?:_|$)", node.name)):
        return None
    for sink in SINK.findall(head + body):
        receiver = rf"\b{re.escape(sink)}\s*\."
        if re.search(receiver + r"\s*(?:digest_set|digest_multiset|u32_multiset)\s*\(", body):
            return "canonical_form"
        if SORT.search(body) and re.search(receiver, body):
            return "canonical_form"
        if re.search(r"\bfor\b[^{};]+\bin\b[^{};]*\{[^{}]*" + receiver, body):
            return "collection"
        if re.search(receiver + r"\s*word\s*\([^;{}]*?\.len\s*\(", body) and "for " in body:
            return "collection"
    return None


def standing_mechanism(node, head, body):
    if DEMAND.search(body):
        return "demand"
    output = head.partition("->")[2]
    if RESTORE.fullmatch(node.name) and (
            CHANGE.search(output) or "Self" in output and CHANGE.search(node.locator)):
        return "restoration"
    if (re.search(r"\bClaimEnvelope\s*(?:::new\s*\(|\{)", body)
            or re.search(rf"\.(?:kind|standing|support|trust|identification)\s*=\s*{LABEL}::", body)
            or re.search(rf"->\s*{LABEL}\b", head) and re.search(rf"\b{LABEL}::[A-Z]", body)):
        return "transformation"
    return None


def _production(src, node):
    while node:
        if any(TEST.search(src.skel[a:b]) for a, b in node.attrs + node.inner):
            return False
        node = node.parent
    return True


def discover(root: Path, index: Index):
    """Return file/item pairs and reasons. A new match always needs a disposition."""
    found = {name: {} for name in ("identity", "standing")}
    for path in sorted((root / "crates").glob("*/src/**/*.rs")):
        rel = path.relative_to(root)
        if rel.parts[1] == "antecedent-test-support" or "tests" in rel.parts or (
                path.stem == "tests" or path.stem.endswith("_tests")):
            continue
        text = path.read_text(encoding="utf-8")
        if not any(pattern.search(text) for pattern in (WRITER, CHANGE, DEMAND)):
            continue
        src = index.parsed(str(rel))
        if src is None:
            raise ValueError(f"{rel}: cannot parse production candidates")
        for locator, node in src.by_locator.items():
            if node.kind not in {"fn", "const", "static"} or not _production(src, node):
                continue
            key = str(rel), locator
            head = src.skel[node.start:node.head_end]
            body = src.skel[node.head_end:node.end]
            if kind := identity_mechanism(node, head, body):
                found["identity"][key] = kind
            if kind := standing_mechanism(node, head, body):
                found["standing"][key] = kind
    return found


def unit_items(index, selector):
    rel, _, name = selector.removeprefix("unit:").rpartition("::")
    src = index.parsed(rel)
    if src is None:
        return []
    return [(src, node) for node in src.by_locator.values()
            if node.kind == "fn" and node.name == name and any(
                re.fullmatch(r"#\s*\[\s*test\s*\]", src.skel[a:b]) for a, b in node.attrs)]


def route_sites(index):
    """Join the independently stated route table to enclosing production items.

    The Rust syn test is responsible for matching each literal and checking its
    publication. Require unique owners here so a forwarding wrapper cannot stand
    in for the function that actually sets the demand.
    """
    src = index.parsed(ROUTES)
    if src is None:
        raise ValueError(f"{ROUTES}: cannot parse route table")
    table = src.by_locator["const:ROUTES#0"]
    rows = src.kept[table.start:table.end]
    pattern = re.compile(r'\(\s*"([^"]+)",\s*"([^"]+)",\s*"([^"]+)",\s*"([^"]+)",?\s*\)')
    routes = defaultdict(list)
    for file, method, form, publication in pattern.findall(rows):
        rel = "crates/antecedent/src/" + file
        source = index.parsed(rel)
        owner, _, fn = method.rpartition("::")
        hits = []
        if source:
            for loc, node in source.by_locator.items():
                if node.kind != "fn" or node.name != fn or not _production(source, node):
                    continue
                if owner and not loc.startswith(f"impl:{owner}#"):
                    continue
                if re.search(rf"\b{re.escape(form)}\s*\{{", source.skel[node.head_end:node.end]):
                    hits.append(loc)
        if len(hits) != 1:
            raise ValueError(f"{rel}: {method} does not resolve uniquely to a {form} construction")
        routes[rel, hits[0]].append((form, publication))
    if not routes or rows.count('"') != 8 * sum(map(len, routes.values())):
        raise ValueError(f"{ROUTES}: cannot read all route rows")
    return routes


# Each open match carries a concrete next step. It receives no coverage credit.
FOLLOW_UP = {
    "labelled_graph": "Check the wire under variable relabelling and graph edge permutations.",
    "collection": "Identify the collection entering the digest and test its ordering and duplicate policy.",
    "canonical_form": "Compare the canonical order and duplicate policy with an independent collection model.",
    "restoration": "Trace restored facets to retained evidence and test refusal of a stronger restored label.",
    "transformation": "Trace emitted facets and check them against the independent input-to-output rule.",
    "demand": "Join the demand to the route table and verify its publication.",
}
DEMAND_TEST = f"unit:{ROUTES}::every_claim_demand_states_the_kind_its_route_publishes"
KEY_TEST = ("unit:crates/antecedent-io-core/src/identity/canonical_tests.rs::"
            "decoded_identity_keys_match_set_iteration_through_length_five")
TRUST_TEST = ("unit:crates/antecedent-contract/src/provider_trust.rs::"
              "trust_wire_matches_the_declared_vocabulary_under_single_ascii_edits")
TRAIL_TEST = ("unit:crates/antecedent-stats/src/result_law/tests.rs::"
              "standing_trails_match_forward_fold_through_three_steps")
DIRECTORY = Path("assurance/identity")


def reconcile(name, sites, discovered, review, index):
    errors = []
    registered = {(s["file"], s["item"]): s for s in sites}
    if name == "standing":
        for key in route_sites(index):
            if DEMAND_TEST not in registered.get(key, {}).get("checks", []):
                errors.append(f"{key}: route missing standing site or publication check")
    pending = {}
    for kind, files in review.items():
        if kind not in FOLLOW_UP and kind != "excluded":
            errors.append(f"unknown disposition {kind}")
            continue
        for file, items in files.items():
            for item in items:
                key = file, item
                if key in pending or key in registered:
                    errors.append(f"{key}: duplicate disposition")
                if kind == "excluded":
                    if not isinstance(items, dict) or not isinstance(items[item], str) or not items[item].strip():
                        errors.append(f"{key}: exclusion needs a reason")
                elif kind != discovered.get(key):
                    errors.append(f"{key}: stale {kind} candidate")
                pending[key] = kind
    for key in sorted(discovered.keys() - registered.keys() - pending.keys()):
        errors.append(f"{key}: unregistered {discovered[key]} candidate")
    for key in sorted(pending.keys() - discovered.keys()):
        errors.append(f"{key}: candidate disappeared")
    return errors


# Only the shared category-law adapters have a known independent finite
# expectation. A loop or a test whose name contains 'law' is insufficient.
HELPERS = {
    "antecedent": ("identity_laws", "set_laws multiset_laws ordered_laws"),
    "antecedent-core": ("identity_site_laws", "set_law multiset_law ordered_law"),
    "antecedent-io-core": ("identity_site_laws", "set_laws multiset_laws ordered_laws"),
    "antecedent-contract": ("identity_laws", "assert_set assert_canonical_set assert_multiset assert_ordered"),
}


def property_of(site):
    if "facets" in site:
        return site["action"] + " " + ", ".join(site["facets"])
    return ", ".join(f"{c['name']} ({c['class']})" for c in site["collections"])


def evidence(site, index):
    """Report evidence per selector. Never infer that a call token proves reachability."""
    scope = {}
    bindings = []
    src = index.parsed(site["file"])
    node = src.by_locator[site["item"]]
    bindings.append(src.digest(site["item"], "full"))
    for ref in sorted(site["checks"]):
        kind, _, target = ref.partition(":")
        if kind == "unit":
            items = unit_items(index, ref)
            if len(items) != 1:
                raise ValueError(f"{ref} needs a unique #[test] function")
            test, fn = items[0]
            bindings.append(test.digest(fn.locator, "full"))
            body = test.skel[fn.head_end:fn.end]
            if ref == KEY_TEST:
                scope[ref] = "CBOR round trip and independent set iteration on 364 key lists through length five"
                continue
            if ref == TRUST_TEST:
                scope[ref] = "eight trust spellings and every single ASCII insertion, substitution and deletion"
                continue
            if ref == TRAIL_TEST:
                scope[ref] = "forward fold through length 3, 36 entries per step, both final record choices"
                continue
            if target.startswith(ROUTES + "::"):
                scope[ref] = "source scan" if "reads_every_construction_form" not in ref else "scanner fixture"
                continue
            direct = bool(re.search(rf"\b{re.escape(node.name)}\s*\(", body))
            entry = "entry name in body" if direct else "adapter path unconfirmed"
            crate = Path(site["file"]).parts[1]
            module, helpers = HELPERS.get(crate, ("", ""))
            laws = [law for law in helpers.split() if re.search(rf"\b{law}\s*\(", body)]
            if laws and target.startswith(f"crates/{crate}/src/"):
                helper = index.parsed(f"crates/{crate}/src/{module}.rs")
                bindings.append(helper.digest("", "full"))
                scope[ref] = "finite fixture laws " + ", ".join(laws) + " / " + entry
            elif re.search(r"\bfor\s+.+?\bin\b", body):
                scope[ref] = "loop with unverified oracle / " + entry
            elif re.search(r"\b(?:assert(?:_eq|_ne)?!|all_distinct\s*\()", body):
                scope[ref] = "fixed assertions / " + entry
            else:
                scope[ref] = "unverified helper / " + entry
        elif kind == "assurance":
            record = next(r for r in index.records["records"] if r["id"] == target)
            matches = {field for check in record["checks"] for field in ("rust_items", "model_items")
                       for binding in check.get(field, [])
                       if binding["file"] == site["file"] and site["item"] in binding["items"]}
            scope[ref] = "record " + (", ".join(sorted(matches)) if matches else "without direct item binding")
        elif kind == "adversarial":
            case = next(c for c in index.campaign["cases"] if c["id"] == target)
            scope[ref] = "campaign " + case["kind"]
        else:
            scope[ref] = {"kani": "bounded harness", "aeneas": "translation theorem"}[kind]
    # Changes to the production body, selector, test body or property require
    # a separate review. Prose edits to the site's history are irrelevant.
    property_fields = {key: site[key] for key in ("action", "facets", "feeds") if key in site}
    if "collections" in site:
        property_fields["collections"] = [
            (c["name"], c["class"], c["canonical"]) for c in site["collections"]
        ]
    payload = [site["id"], site["file"], site["item"], property_fields, scope, bindings]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return digest, scope


def evidence_errors(sites, pinned, index):
    errors = []
    for sid in sorted(pinned.keys() - {s["id"] for s in sites}):
        errors.append(f"{sid}: missing site for evidence binding")
    for site in sites:
        try:
            binding, _ = evidence(site, index)
            if binding != pinned.get(site["id"]):
                errors.append(f"{site['id']}: evidence changed, inspect with audit before updating binding")
        except ValueError as exc:
            errors.append(str(exc))
    return errors


def follow_up(site, checks):
    """Report the gap even for a site linked to a stronger check by name."""
    if not checks:
        return site["reason"] + " Add a production adapter and independent expected outcome."
    if KEY_TEST in checks:
        return "Keys 0, 1, 2 only. Exercise annotation, graph and schema context separately."
    if TRUST_TEST in checks:
        return "Parser and encoder only. Verify each artifact independently validates authority for its label."
    if TRAIL_TEST in checks:
        return "The model proves labels. Extend the finite Rust comparison for longer provenance and blocker lists."
    if DEMAND_TEST in checks:
        return "Source-level declarations only. Compare against execution and restored publication per route."
    if "facets" in site:
        if site["action"] == "restore":
            return FOLLOW_UP["restoration"]
        if site["facets"] == ["statement"]:
            return "Replay covers the declared group effect. Trace actual callers supplying the trail entry."
        return ("Selector reachability and facet coverage need review. "
                "Vary each stated input facet at this item and compare the emitted or refused standing.")
    if any(s.startswith("finite fixture") for s in checks.values()):
        return ("Only accepted fixture variants in the named laws. Trace each adapter and test every "
                "collection independently, including variants the constructor refuses.")
    return ("The item-to-property path is unverified. Trace the named entry point and compare "
            "accepted permutations, repetitions and removals against each stated class.")
