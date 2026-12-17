"""Conservative source discovery and independently pinned evidence for site_inventory.

A match is a review candidate, never an assertion of semantic reachability.
Macros, aliases, indirect calls and unrecognised vocabularies need human review.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import rust_items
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
    rf"\b(?:ClaimEnvelope|ClaimStanding|UnitMeasurement|{LABEL})\b"
)
TEST = re.compile(r"#\s*\[\s*(?:test|cfg\s*\(\s*test\s*\))\s*\]")
DEMAND_SCAN = "crates/antecedent/tests/standing_demand.rs"


_WRITER_CALL = re.compile(r"\s*\.\s*(\w+)\s*\(")
_SEQUENCES = {"mapped_words", "reals", "words", "u32s", "texts", "digests"}


def _sequence_write(node, body, sink, source):
    """Follow receiver calls, skipping their arguments with the Rust item parser."""
    for match in re.finditer(rf"(?<![.\w]){re.escape(sink)}\b", body):
        position = match.end()
        while call := _WRITER_CALL.match(body, position):
            if call[1] in _SEQUENCES:
                # A sort elsewhere (e.g. quantiles) says nothing about these values.
                arg = re.match(r"\s*&?\s*(\w+)\s*[,)]", body[call.end():])
                if arg and re.search(rf"(?<![.\w]){re.escape(arg[1])}\s*{SORT.pattern}", body[:match.start()]):
                    return "canonical_form"
                return "collection"
            if source is None:
                break
            close = source.close.get(node.head_end + call.end() - 1)
            if close is None:
                break
            position = close + 1 - node.head_end
    return None


def identity_mechanism(node, head, body, source=None):
    if node.name == "is_canonical" and "IdentityWire" in node.locator and CANONICAL.search(body):
        return "canonical_form"
    if re.search(r"\b(?:GraphIdentityWire|DagWire|AdmgWire|LabeledStaticGraphIdentityWire)\b", head) and (
            CANONICAL.search(body) or SORT.search(body)):
        return "labelled_graph"
    if node.name == "sorted_digests" and SORT.search(body):
        return "collection"
    # A bulk write can select collection semantics inside a constructor even
    # when its return type and name never mention the embedded identity.
    identifies = (SINK.search(head) or re.search(r"->[^{}]*(?:Digest|Identity|\[u8;\s*32\])", head)
                  or re.search(r"(?:^|_)(?:identity|digest|fingerprint)(?:_|$)", node.name))
    for sink in SINK.findall(head + body):
        sequence = _sequence_write(node, body, sink, source)
        if not identifies and not sequence:
            continue
        receiver = rf"\b{re.escape(sink)}\s*\."
        if re.search(receiver + r"\s*(?:digest_set|digest_multiset|u32_multiset)\s*\(", body):
            return "canonical_form"
        if sequence:
            return sequence
        if SORT.search(body) and re.search(receiver, body):
            return "canonical_form"
        if re.search(r"\bfor\b[^{};]+\bin\b[^{};]*\{[^{}]*" + receiver, body):
            return "collection"
        if re.search(receiver + r"\s*word\s*\([^;{}]*?\.len\s*\(", body) and "for " in body:
            return "collection"
    return None


def standing_mechanism(node, head, body):
    output = head.partition("->")[2]
    if RESTORE.fullmatch(node.name) and (
            CHANGE.search(output) or "Self" in output and CHANGE.search(node.locator)):
        return "restoration"
    if (re.search(r"\bClaimEnvelope\s*(?:::new\s*\(|\{)", body)
            or re.search(rf"\.(?:kind|standing|support|trust|identification)\s*=\s*{LABEL}::", body)
            or re.search(rf"->\s*{LABEL}\b", head) and re.search(rf"\b{LABEL}::[A-Z]", body)):
        return "transformation"
    if DEMAND.search(body):
        return "demand"
    return None


def production_file(rel: Path) -> bool:
    """Apply the same Rust source boundary to discovery, profiles and reviews."""
    parts = rel.parts
    if rel.suffix != ".rs" or ".." in parts or "tests" in parts:
        return False
    if rel.stem == "tests" or rel.stem.endswith("_tests"):
        return False
    return (parts[:2] == ("python", "src") or
            (len(parts) >= 4 and parts[0] == "crates" and parts[2] == "src"
             and parts[1] != "antecedent-test-support"))


def _production(src, node):
    while node:
        if any(TEST.search(src.skel[a:b]) for a, b in node.attrs + node.inner):
            return False
        node = node.parent
    return True


def discover(root: Path, index: Index):
    """Return file/item pairs and reasons. A new match always needs a disposition."""
    found = {name: {} for name in ("identity", "standing")}
    sources = (root / "crates").glob("*/src/**/*.rs")
    bindings = (root / "python/src").rglob("*.rs")
    for path in sorted((*sources, *bindings)):
        rel = path.relative_to(root)
        if not production_file(rel):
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
            if kind := identity_mechanism(node, head, body, src):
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


# Each open match carries a concrete next step. It receives no coverage credit.
FOLLOW_UP = {
    "labelled_graph": "Check the wire under variable relabelling and graph edge permutations.",
    "collection": "Identify the collection entering the digest and test its ordering and duplicate policy.",
    "canonical_form": "Compare the canonical order and duplicate policy with an independent collection model.",
    "restoration": "Trace restored facets to retained evidence and test refusal of a stronger restored label.",
    "transformation": "Trace emitted facets and check them against the independent input-to-output rule.",
    "demand": "Check publication independently of the demand.",
}
DEMAND_TEST = f"unit:{DEMAND_SCAN}::demand_constructions_respect_their_program_form"
DIRECTORY = Path("assurance/identity")


# Collection class policy lives in the canonical primitives. A writer that sorts,
# deduplicates or builds a local ordered/hashed collection chooses the class itself.
LOCAL_NORMALIZATION = re.compile(
    r"\.\s*(?:sort(?:_unstable)?(?:_by(?:_key)?)?|sort_by_cached_key|dedup(?:_by(?:_key)?)?)\s*\(|"
    r"\b(?:BTreeSet|HashSet|BTreeMap|HashMap)\s*::\s*(?:new|from|from_iter|with_capacity|default)\b|"
    r"\bcollect\s*::\s*<\s*(?:\w+::)*(?:BTreeSet|HashSet|BTreeMap|HashMap)\b|"
    r"\blet\s+(?:mut\s+)?\w+\s*:\s*(?:\w+::)*(?:BTreeSet|HashSet|BTreeMap|HashMap)\b"
)

# Primitive -> collection class. Ordered writes need no primitive.
CORE_PRIMITIVES = "crates/antecedent-core/src/identity.rs"
ORDER_MODULE = "crates/antecedent-core/src/canonical_order.rs"
PRIMITIVE_CLASS = {
    "word_set": "set", "u32_set": "set", "text_set": "set", "digest_set": "set",
    "sorted_set": "set", "encoded_set": "set", "is_set": "set",
    "word_multiset": "multiset", "u32_multiset": "multiset", "text_multiset": "multiset",
    "digest_multiset": "multiset", "sorted_multiset": "multiset", "encoded_multiset": "multiset",
    "is_multiset": "multiset", "encode_set": "multiset", "encode_variable_set": "multiset",
}
ORDER_FUNCTIONS = {"set": "set", "multiset": "multiset", "is_set": "set", "is_multiset": "multiset"}
ORDERED_WRITES = re.compile(r"\.\s*(?:ordered_items|words|u32s|texts|digests|reals|mapped_words)\s*\(")
_CALL = re.compile(r"(?<![\w])(?:(\w+)\s*::\s*)?(\w+)\s*(?:::\s*<[^()]*?>)?\s*\(")


def primitive_items(index):
    """The canonical primitive items, which a profile must record entering."""
    found = {}
    src = index.parsed(CORE_PRIMITIVES)
    if src is not None:
        for locator, node in src.by_locator.items():
            if (node.kind == "fn" and node.parent is not None and node.parent.locator.startswith("impl:CanonicalWriter#")
                    and (node.name in PRIMITIVE_CLASS or node.name == "ordered_items")):
                found[CORE_PRIMITIVES, locator] = PRIMITIVE_CLASS.get(node.name, "ordered")
    src = index.parsed(ORDER_MODULE)
    if src is not None:
        for locator, node in src.by_locator.items():
            if node.kind == "fn" and node.parent is src.root and node.name in ORDER_FUNCTIONS:
                found[ORDER_MODULE, locator] = ORDER_FUNCTIONS[node.name]
    return found


def local_normalization(src, node):
    """Statements in the item body that choose a collection class by themselves."""
    body = src.skel[node.head_end:node.end]
    return sorted({re.sub(r"\s+", " ", m.group(0)).strip() for m in LOCAL_NORMALIZATION.finditer(body)})


def _body_classes(body):
    """Classes of the canonical primitives called in `body`, and the called names."""
    classes = set()
    names = set()
    for m in _CALL.finditer(body):
        qualifier, name = m.groups()
        names.add(name)
        if name in ("set", "multiset"):
            # Only the data-level module; a bare `set(` is something else.
            if qualifier in ("canonical_order", "order"):
                classes.add(ORDER_FUNCTIONS[name])
        elif name in PRIMITIVE_CLASS:
            classes.add(PRIMITIVE_CLASS[name])
    if ORDERED_WRITES.search(body) or re.search(r"\bfor\b[^{};]+\bin\b", body):
        classes.add("ordered")
    return classes, names


class ClassMap:
    """Static class reach of registered identity sites, with delegation to registered callees."""

    def __init__(self, index, sites):
        self.index = index
        self.sites = list(sites)
        self.by_name = {}
        for site in self.sites:
            src = index.parsed(site["file"])
            node = src.by_locator.get(site["item"]) if src else None
            if node is not None:
                self.by_name.setdefault((_crate(site["file"]), node.name), []).append(site)
        self.memo = {}

    def direct(self, site):
        src = self.index.parsed(site["file"])
        node = src.by_locator[site["item"]]
        return _body_classes(src.skel[node.head_end:node.end]), src, node

    def reach(self, site, stack=()):
        """(direct classes, delegated classes, ambiguity problems)."""
        key = site["id"]
        if key in self.memo:
            return self.memo[key]
        (direct, names), src, node = self.direct(site)
        delegated, problems = set(), []
        for name in sorted(names):
            candidates = [c for c in self.by_name.get((_crate(site["file"]), name), ())
                          if c["id"] != site["id"] and c["id"] not in stack]
            if not candidates:
                continue
            reaches = [self._unordered(c, stack + (site["id"],)) for c in candidates]
            if all(r == reaches[0] for r in reaches):
                delegated |= reaches[0]
            else:
                problems.append(f"ambiguous callee {name}: {sorted(c['id'] for c in candidates)} reach different classes")
        result = self.memo[key] = (direct, delegated, problems)
        return result

    def _unordered(self, site, stack):
        direct, delegated, _ = self.reach(site, stack)
        return (direct | delegated) & {"set", "multiset"}


def _crate(file):
    parts = Path(file).parts
    return parts[1] if parts[0] == "crates" else "/".join(parts[:2])


def class_correspondence(site, index, snapshot=None, registry=None):
    """(reached classes, problems) of one registered identity site.

    Static over the item body, plus delegation to callees that are registered
    sites in the same crate. A declared set or multiset that no primitive in the
    item or its registered callees reaches is a problem; so is an unordered
    primitive written directly with no declared collection of that class, and any
    local normalization in the body.
    """
    registry = registry if isinstance(registry, ClassMap) else ClassMap(index, registry or [site])
    direct, delegated, problems = registry.reach(site)
    src = index.parsed(site["file"])
    problems = list(problems)
    declared = {c["class"] for c in site["collections"]}
    reached = (direct | delegated)
    for cls in ("set", "multiset"):
        if cls in declared and cls not in reached:
            problems.append(f"declared {cls} collection but no {cls} primitive is reached")
        if cls in direct and cls not in declared:
            problems.append(f"{cls} primitive reached with no declared {cls} collection")
    if found := local_normalization(src, src.by_locator[site["item"]]):
        problems.append("local normalization: " + ", ".join(found))
    return reached, problems


def confirmed_classes(site, index, snapshot):
    """Classes whose primitive an executed selector entered together with the site item."""
    primitives = primitive_items(index)
    confirmed = set()
    for locations in snapshot["execution"].values():
        entered = {tuple(loc) for loc in locations}
        if (site["file"], site["item"]) in entered:
            confirmed |= {cls for key, cls in primitives.items() if key in entered}
    return confirmed


def correspondence_errors(sites, index, snapshot=None):
    registry = ClassMap(index, sites)
    return [f"{s['id']}: {problem}" for s in sites
            for problem in class_correspondence(s, index, snapshot, registry)[1]]


def normalization_errors(registered, discovered, pending, index):
    """Identity writers that normalize a collection locally, unless excluded with a reason."""
    errors = []
    for key in sorted(registered.keys() | discovered.keys()):
        if pending.get(key) == "excluded":
            continue
        src = index.parsed(key[0])
        node = src.by_locator.get(key[1]) if isinstance(src, rust_items.File) else None
        if node is None:
            continue
        if found := local_normalization(src, node):
            errors.append(f"{key}: identity writer normalizes a collection locally ({', '.join(found)}); "
                          "use the canonical primitives or exclude it with a reason")
    return errors


def reconcile(name, sites, discovered, review, index):
    errors = []
    registered = {(s["file"], s["item"]): s for s in sites}
    if name == "standing":
        # The syntax visitor evaluates all facade constructors. It grants no
        # semantic credit to transformations or to similarly named wire types.
        if problem := index.problem(DEMAND_TEST):
            errors.append(f"demand scan: {problem}")
        discovered = {key: kind for key, kind in discovered.items()
                      if kind != "demand" or not key[0].startswith("crates/antecedent/src/")}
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
    if name == "identity":
        errors += normalization_errors(registered, discovered, pending, index)
    return errors


# Only the shared category-law adapters have a known independent finite
# expectation. A loop or a test whose name contains 'law' is insufficient.
HELPERS = {
    "antecedent-design": ("identity_laws", "set_laws set_laws_restricted multiset_laws ordered_laws injective"),
    "antecedent": ("identity_laws", "set_laws set_laws_restricted multiset_laws ordered_laws ordered_array_laws ordered_swaps_laws injective all_distinct bit_exact bit_distinct_pairs"),
    "antecedent-core": ("identity_site_laws", "set_law set_law_restricted multiset_law ordered_law injective"),
    "antecedent-io-core": ("identity_site_laws", "set_laws set_laws_restricted multiset_laws ordered_laws"),
    "antecedent-contract": ("identity_laws", "assert_set assert_set_restricted assert_canonical_set assert_multiset assert_ordered assert_injective "
                            "assert_evidence_source_sets_and_presence assert_support_levels_order_and_variant_admission"),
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
            direct = bool(re.search(rf"\b{re.escape(node.name)}\s*\(", body))
            entry = "entry name in body" if direct else "adapter path unconfirmed"
            crate = Path(site["file"]).parts[1]
            module, helpers = HELPERS.get(crate, ("", ""))
            laws = [law for law in helpers.split() if re.search(rf"\b{law}\s*\(", body)]
            if "identity_collection_laws::" in body:
                shared = index.parsed("crates/antecedent-core/src/identity_collection_laws.rs")
                bindings.append(shared.digest("", "full"))
            if laws and (target.startswith(f"crates/{crate}/src/") or
                         (target.startswith(f"crates/{crate}/tests/") and f"{module}::" in body)):
                helper = index.parsed(f"crates/{crate}/src/{module}.rs")
                bindings.append(helper.digest("", "full"))
                if "identity_collection_laws" in helper.skel:
                    shared = index.parsed("crates/antecedent-core/src/identity_collection_laws.rs")
                    bindings.append(shared.digest("", "full"))
                # A list of distinct digests is still a fixed example. Pin the
                # helper without crediting generated equivalence comparisons.
                if set(laws) <= {"all_distinct", "bit_distinct_pairs", "bit_exact"}:
                    scope[ref] = "fixed assertions / " + entry
                else:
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
