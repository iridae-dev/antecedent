"""Conservative source discovery and independently pinned evidence for site_inventory.

A match is a review candidate, never an assertion of semantic reachability.
Macros, aliases, indirect calls and unrecognised vocabularies need human review.
"""

from __future__ import annotations

import functools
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
    "word_set": "set", "u32_set": "set", "text_set": "set", "digest_set": "set", "real_set": "set", "real_multiset": "multiset",
    "sorted_set": "set", "encoded_set": "set", "is_set": "set",
    "word_multiset": "multiset", "u32_multiset": "multiset", "text_multiset": "multiset",
    "digest_multiset": "multiset", "sorted_multiset": "multiset", "encoded_multiset": "multiset",
    "keyed_multiset": "multiset",
    "is_multiset": "multiset", "encode_set": "multiset", "encode_variable_set": "multiset",
    "by_unique_key": "set", "multiset_by_key": "multiset", "ordered_items_uncounted": "ordered", "ordered_stream": "ordered",
}
ORDER_FUNCTIONS = {"set": "set", "multiset": "multiset", "is_set": "set", "is_multiset": "multiset",
                   "by_unique_key": "set", "multiset_by_key": "multiset", "ordered": "ordered"}
ORDERED_METHODS = {"ordered_items", "ordered_items_uncounted", "ordered_stream", "words", "u32s", "texts", "digests", "reals", "mapped_words"}
ORDERED_WRITES = re.compile(
    r"\.\s*(?:ordered_items_uncounted|ordered_stream|ordered_items|words|u32s|texts|digests|reals|mapped_words)\s*\(|"
    r"\bcanonical_order\s*::\s*ordered\s*(?:::\s*<[^()]*?>)?\s*\(")
# Every collection goes through a collection primitive once writers have migrated to them: an
# ordered declaration owes an ordered primitive, and a registered site may not write elements in a loop.
REQUIRE_COLLECTION_PRIMITIVES = True
# A writer method always takes the value it writes, so a call with no argument is a getter.
ELEMENT_WRITE = re.compile(
    r"\.\s*(?:word|text|real|bytes|byte|presence|encode|u32|u8|u16|u64|digest|bool|tag|str|string|float|int)\s*\(\s*[^)\s]")
_LOOP = re.compile(r"(?<![\w.])(?:for\b(?P<for>[^{;]*?)\bin\b(?P<iter>[^{;]*)|while\b[^{;]*)\{|\.\s*for_each\s*\(")
_FIXED_ITER = re.compile(r"^\s*(?:&\s*)?(?:\[[^\]]*\]|\d+\s*\.\.=?\s*\d+)\s*$")


def _matching(text, start, open_char, close_char):
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_char:
            depth += 1
        elif text[i] == close_char:
            depth -= 1
            if depth == 0:
                return i
    return None


_LOCAL_WRITER = re.compile(r"\blet\s+(?:mut\s+)?(\w+)\s*=\s*(?:\w+\s*::\s*)*CanonicalWriter\s*::\s*new\b")


def _outer_writes(loop_body):
    """`loop_body` without the statements that write to a writer the loop itself creates.

    A writer made and finished inside each iteration is a per-element digest or key derivation,
    not the identity stream. What it computes reaches the identity only through a primitive.
    """
    for name in {m.group(1) for m in _LOCAL_WRITER.finditer(loop_body)}:
        loop_body = re.sub(rf"\b{re.escape(name)}\s*\.[^;]*;", ";", loop_body)
    return loop_body


def raw_collection_loops(body):
    """Loops in `body` whose iteration writes elements through the writer, bypassing a primitive.

    A loop over an array literal or a literal range has its count fixed by the code, so it is a
    fixed-arity record and not a collection.
    """
    found = []
    for m in _LOOP.finditer(body):
        if m.group(0).startswith("."):
            start = m.end() - 1
            end = _matching(body, start, "(", ")")
            kind = "for_each"
        else:
            start = m.end() - 1
            end = _matching(body, start, "{", "}")
            kind = "while" if m.group("iter") is None and not m.group("for") else "for"
            if m.group("iter") is not None and _FIXED_ITER.match(m.group("iter")):
                continue
        if end is not None and ELEMENT_WRITE.search(_outer_writes(body[start:end])):
            found.append(kind)
    return found
_CALL = re.compile(r"(?<![\w])(?:(\w+)\s*::\s*)?(\w+)\s*(?:::\s*<[^()]*?>)?\s*\(")


def primitive_items(index):
    """The canonical primitive items, which a profile must record entering."""
    found = {}
    src = index.parsed(CORE_PRIMITIVES)
    if src is not None:
        for locator, node in src.by_locator.items():
            if (node.kind == "fn" and node.parent is not None and node.parent.locator.startswith("impl:CanonicalWriter#")
                    and (node.name in PRIMITIVE_CLASS or node.name in ORDERED_METHODS)):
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
    if ORDERED_WRITES.search(body):
        classes.add("ordered")
    if {"is_set", "is_multiset"} & names == {"is_set"} and "multiset" in classes:
        # Sorting with repeats kept, then refusing any repeat, is the set of the unique items:
        # no repeat reaches the identity.
        classes.discard("multiset")
    return classes, names


_UNORDERED = {"set", "multiset"}
_TRACKED = {"set", "multiset", "ordered"}


def _owed(site):
    """The declared classes whose primitive the site owes."""
    owed = {c["class"] for c in site["collections"]} & _UNORDERED
    if REQUIRE_COLLECTION_PRIMITIVES and any(c["class"] == "ordered" for c in site["collections"]):
        owed.add("ordered")
    return owed
_TRANSPARENT = {"Box", "Arc", "Rc", "Cow", "Self"}
_CALL_SITE = re.compile(r"\b((?:\w+\s*::\s*(?:<[^()<>]*>\s*::\s*)?)*)(\w+)\s*(?:::\s*<[^()]*?>\s*)?\(")


_TEMPLATES = {
    "param": r"\b@@\s*:\s*([^,)=]+)",
    "let_typed": r"\blet\s+(?:mut\s+)?@@\s*:\s*([^=;]+)",
    "let_built": r"\blet\s+(?:mut\s+)?@@\s*=\s*(?:&\s*)?(?:mut\s+)?([A-Z]\w*)\s*(?:::|\{)",
    "let_bound": r"\blet\s+(?:mut\s+)?@@\b",
    "field": r"\b@@\s*:\s*([^,{}]+)",
}


@functools.lru_cache(maxsize=None)
def _pattern(kind, name):
    return re.compile(_TEMPLATES[kind].replace("@@", re.escape(name)))


def _search(kind, name, text):
    return _pattern(kind, name).search(text)


def _receiver(text):
    """The simple receiver chain (`a.b.c`) that ends `text`, as names; empty when it is not simple."""
    end = len(text.rstrip())
    start = end
    while start and (text[start - 1].isalnum() or text[start - 1] in "_."):
        start -= 1
    chain = text[start:end].strip(".")
    return chain.split(".") if chain and not chain[0].isdigit() else []


_USE_ITEM = re.compile(r"\s*(?P<path>[\w:]*?)(?:\s+as\s+(?P<alias>\w+))?\s*$")
_KEYWORDS = {"if", "while", "for", "match", "return", "loop", "fn", "let", "in", "as", "else", "move", "mut", "ref",
             "Some", "Ok", "Err", "Self", "self", "super", "crate", "where", "impl", "dyn", "pub", "use", "mod"}


def _crate(file):
    parts = Path(file).parts
    return parts[1] if parts[0] == "crates" else "/".join(parts[:2])


def _ident(crate):
    return crate.replace("-", "_")


def _module_path(file):
    parts = list(Path(file).parts)
    stem = parts[-1].removesuffix(".rs")
    src = parts.index("src")
    inner = parts[src + 1:-1]
    return inner if stem in ("lib", "main", "mod") else inner + [stem]


def _strip_generics(text):
    """`text` without any `<...>` group, nested groups included."""
    out, depth = [], 0
    for ch in text:
        if ch == "<":
            depth += 1
        elif ch == ">" and depth:
            depth -= 1
        elif not depth:
            out.append(ch)
    return "".join(out)


def _impl_type(header):
    """The type an impl header implements for: `<T> Trait for Type<T> where ...` gives `Type`."""
    text = _strip_generics(header.split(" where ")[0])
    text = text.split(" for ")[-1]
    names = re.findall(r"\w+", text)
    return names[-1] if names else ""


def _use_paths(text):
    """(alias, path) pairs and glob prefixes of one `use` item."""
    pairs, globs = [], []

    def walk(prefix, body):
        body = body.strip()
        depth, start, parts = 0, 0, []
        for i, ch in enumerate(body):
            depth += ch == "{"
            depth -= ch == "}"
            if ch == "," and not depth:
                parts.append(body[start:i])
                start = i + 1
        parts.append(body[start:])
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if "{" in part:
                head, _, rest = part.partition("{")
                walk(prefix + [s for s in re.findall(r"\w+", head)], rest.rsplit("}", 1)[0])
            elif part.endswith("*"):
                globs.append(prefix + re.findall(r"\w+", part[:-1]))
            else:
                m = _USE_ITEM.fullmatch(part)
                if not m:
                    continue
                path = prefix + [s for s in m["path"].split("::") if s]
                if path and path[-1] == "self":
                    path = path[:-1]
                if path:
                    pairs.append((m["alias"] or path[-1], path))

    walk([], text.replace("::{", "::{").strip())
    return pairs, globs


class Fn:
    """One production function: where it is, what it calls, which primitives it writes."""

    __slots__ = ("file", "locator", "node", "name", "crate", "module", "impl", "owner", "classes", "calls",
                 "src", "id")

    def __init__(self, file, src, node):
        self.file, self.src, self.node, self.locator, self.name = file, src, node, node.locator, node.name
        self.crate = _crate(file)
        mods, owner, parent = [], None, node.parent
        while parent is not None and parent.kind != "root":
            if parent.kind == "mod":
                mods.append(parent.name)
            elif parent.kind in ("impl", "trait") and owner is None:
                owner = parent
            parent = parent.parent
        self.module = _module_path(file) + mods[::-1]
        self.owner = owner
        self.impl = (_impl_type(owner.name) if owner.kind == "impl" else owner.name) if owner else None
        self.id = (file, node.locator)
        body = src.skel[node.head_end:node.end]
        self.classes, _ = _body_classes(body)
        self.calls = None


class Workspace:
    """Every production function of the workspace, resolved by name, owner type, module and `use` path."""

    def __init__(self, index):
        self.index = index
        self.fns = {}
        self.by_name = {}
        self.types = {}
        self.structs = {}
        self.imports = {}
        self.globs = {}
        self.crates = set()
        self.words = {}
        self.receivers = {}
        root = index.root
        paths = [*sorted((root / "crates").glob("*/src/**/*.rs")), *sorted((root / "python/src").rglob("*.rs"))]
        for path in paths:
            rel = path.relative_to(root)
            if production_file(rel):
                self._add(str(rel))

    def _add(self, file):
        src = self.index.parsed(file)
        if src is None:
            return
        crate = _crate(file)
        self.crates.add(crate)
        imports, globs = {}, []
        for node in src.by_locator.values():
            if not _production(src, node):
                continue
            if node.kind == "use":
                pairs, glob = _use_paths(node.name)
                imports.update(pairs)
                globs += glob
            elif node.kind in ("struct", "enum"):
                self.structs.setdefault((crate, node.name), []).append((src, node))
            elif node.kind == "fn":
                fn = Fn(file, src, node)
                self.fns[fn.id] = fn
                self.by_name.setdefault((crate, fn.name), []).append(fn)
                if fn.impl:
                    self.types.setdefault((crate, fn.impl), set()).add(fn.id)
        self.imports[file], self.globs[file] = imports, globs

    def _names(self, file):
        if file not in self.words:
            self.words[file] = set(re.findall(r"\b[A-Z]\w*", self.index.parsed(file).skel))
        return self.words[file]

    # -- calls of a function
    def calls(self, fn):
        if fn.calls is None:
            body = fn.src.skel[fn.node.head_end:fn.node.end]
            found = []
            for m in _CALL_SITE.finditer(body):
                name = m[2]
                if name in _KEYWORDS or name in PRIMITIVE_CLASS or name in ORDER_FUNCTIONS and m[1]:
                    continue
                path = re.findall(r"\w+", re.sub(r"<[^()<>]*>", "", m[1]))
                before = body[max(0, m.start() - 160):m.start()].rstrip()
                method = before.endswith(".") and not before.endswith("..")
                receiver = None
                if method:
                    receiver = _receiver(before[:-1])
                found.append((name, path, method, receiver))
            fn.calls = found
        return fn.calls

    # -- types
    def _types_in(self, text, crate):
        """Workspace types named by a field or parameter type, looking through transparent wrappers."""
        names = [n for n in re.findall(r"\b[A-Z]\w*", re.sub(r"'\w+", "", text))]
        names = [n for n in names if n not in _TRANSPARENT]
        if len(names) == 1 and (crate, names[0]) in self.types:
            outer = re.sub(r"[&\s]|\bmut\b|'\w+", "", text)
            if re.fullmatch(r"(?:(?:Box|Arc|Rc|Cow)<)*\w+>*", outer):
                return {names[0]}
        return set()

    def receiver_types(self, fn, chain):
        """Owner types of a simple receiver (`self`, `self.a.b`, a typed parameter or let), else None."""
        key = fn.id, tuple(chain)
        if key not in self.receivers:
            self.receivers[key] = self._receiver_types(fn, chain) if chain else None
        return self.receivers[key]

    def _receiver_types(self, fn, chain):
        crate = fn.crate
        head, rest = chain[0], chain[1:]
        if head == "self":
            current = {fn.impl} if fn.impl else set()
        else:
            head_text = fn.src.skel[fn.node.start:fn.node.head_end]
            body = fn.src.skel[fn.node.head_end:fn.node.end]
            m = (_search("param", head, head_text)
                 or _search("let_typed", head, body))
            if m:
                current = self._types_in(m[1], crate)
            else:
                m = _search("let_built", head, body)
                current = {m[1]} if m and (crate, m[1]) in self.types else set()
        for field in rest:
            nxt = set()
            for ty in current:
                for src, node in self.structs.get((crate, ty), ()):
                    m = _search("field", field, src.skel[node.head_end:node.end])
                    if m:
                        nxt |= self._types_in(m[1], crate)
            current = nxt
        return current or None

    # -- resolution
    def _crate_of(self, fn, path):
        """(crate, remaining path) a path leads to through `crate`, `use` aliases and crate names."""
        crate = fn.crate
        head = path[0] if path else None
        if head in ("crate", "self", "super"):
            return crate, [s for s in path[1:] if s not in ("super", "self")]
        seen = 0
        while head in self.imports.get(fn.file, {}) and seen < 8:
            path = self.imports[fn.file][head] + path[1:]
            head, seen = path[0], seen + 1
        if head in ("crate", "self", "super"):
            return crate, [s for s in path[1:] if s not in ("super", "self")]
        for other in self.crates:
            if _ident(other) == head:
                return other, path[1:]
        return crate, path

    def _local_binding(self, fn, name):
        """Whether `name(` calls a parameter or local closure of `fn` rather than a function."""
        head = fn.src.skel[fn.node.start:fn.node.head_end]
        body = fn.src.skel[fn.node.head_end:fn.node.end]
        return bool(_search("param", name, head) or _search("let_bound", name, body))

    def _dispatch_trait(self, fn, receiver):
        """The trait a parameter receiver is bounded by (`impl Trait` or a generic bound), else None."""
        if not receiver or len(receiver) != 1:
            return None
        head = fn.src.skel[fn.node.start:fn.node.head_end]
        m = _search("param", receiver[0], head)
        if not m:
            return None
        bound = re.search(r"\bimpl\s+(\w+)", m[1])
        if bound:
            return bound[1]
        name = re.fullmatch(r"&?\s*(?:mut\s+)?(\w+)", m[1].strip())
        if name:
            bound = re.search(rf"\b{name[1]}\s*:\s*(\w+)", head)
            if bound:
                return bound[1]
        return None

    def resolve(self, fn, call):
        name, path, method, receiver = call
        crate = fn.crate
        if method:
            owners = self.receiver_types(fn, receiver) if receiver else None
            pool = [f for f in self.by_name.get((crate, name), ()) if f.owner is not None]
            if owners:
                typed = [f for f in pool if f.impl in owners]
                if typed:
                    return typed
                return [f for f in pool if f.owner.kind == "trait"]
            trait = self._dispatch_trait(fn, receiver)
            if trait:
                # A receiver of a generic or `impl Trait` parameter can be any implementor in
                # the crate; the types a site names narrow them afterwards.
                implementors = [f for f in pool if f.owner.kind == "impl"
                                and re.search(rf"\b{trait}\s+for\b", f.owner.name)]
                if implementors:
                    return implementors
            # An unknown receiver can only be a type its file can name.
            known = self._names(fn.file)
            return [f for f in pool if f.impl in known] or pool
        if path:
            owner = path[-1]
            if owner == "Self" and fn.impl:
                owner = fn.impl
            if owner[:1].isupper():
                target_crate, rest = self._crate_of(fn, path) if owner != fn.impl else (crate, [])
                pool = [f for f in self.by_name.get((target_crate, name), ()) if f.impl == owner]
                if not pool and target_crate == crate:
                    pool = [f for f in self.by_name.get((crate, name), ()) if f.impl == owner]
                return pool
            target_crate, rest = self._crate_of(fn, path)
            pool = [f for f in self.by_name.get((target_crate, name), ()) if f.owner is None]
            narrowed = [f for f in pool if f.module[-len(rest):] == rest] if rest else pool
            return narrowed or pool
        if self._local_binding(fn, name):
            return []
        pool = [f for f in self.by_name.get((crate, name), ()) if f.owner is None]
        same = [f for f in pool if f.file == fn.file and f.module == fn.module]
        if same:
            return same
        imported = self.imports.get(fn.file, {}).get(name)
        if imported:
            target_crate, rest = self._crate_of(fn, imported)
            found = [f for f in self.by_name.get((target_crate, name), ()) if f.owner is None]
            narrowed = [f for f in found if f.module[-len(rest[:-1]):] == rest[:-1]] if len(rest) > 1 else found
            if narrowed or found:
                return narrowed or found
        for glob in self.globs.get(fn.file, ()):
            target_crate, rest = self._crate_of(fn, glob)
            found = [f for f in self.by_name.get((target_crate, name), ()) if f.owner is None
                     and (not rest or f.module[-len(rest):] == rest)]
            if found and (target_crate != crate or found):
                return found
        same_file = [f for f in pool if f.file == fn.file]
        return same_file or pool


class ClassMap:
    """Static class reach of identity sites through every production function of the workspace.

    A site reaches the classes of the primitives its body writes and, transitively,
    those of every production function it calls. Calls resolve by owner type,
    module path and `use` path before name alone. A call that stays ambiguous
    contributes only the classes all its candidates agree on and is reported when
    it could have supplied a class the site declares.
    """

    def __init__(self, index, sites):
        self.index = index
        self.sites = list(sites)
        self.workspace = Workspace(index)
        self.graph = {}
        self.reached = {}
        self._solved = False

    def _edges(self, fn):
        if fn.id not in self.graph:
            self.graph[fn.id] = [(call, tuple(f for f in self.workspace.resolve(fn, call) if f.id != fn.id))
                                 for call in self.workspace.calls(fn)]
        return self.graph[fn.id]

    def _solve(self):
        """Least fixpoint of reach over the call graph; cycles terminate because classes only grow."""
        if self._solved:
            return
        fns = self.workspace.fns
        for fn in fns.values():
            self._edges(fn)
        reach = {key: set(fn.classes & _TRACKED) for key, fn in fns.items()}
        callers = {}
        for key, edges in self.graph.items():
            for _, candidates in edges:
                for cand in candidates:
                    callers.setdefault(cand.id, set()).add(key)
        pending = list(fns)
        while pending:
            key = pending.pop()
            gained = set(reach[key])
            for _, candidates in self.graph[key]:
                agreed = set.intersection(*(reach[c.id] for c in candidates)) if candidates else set()
                gained |= agreed
            if gained != reach[key]:
                reach[key] = gained
                pending.extend(callers.get(key, ()))
        self.reached = reach
        self._solved = True

    def _fn(self, site):
        return self.workspace.fns.get((site["file"], site["item"]))

    def direct(self, site):
        src = self.index.parsed(site["file"])
        node = src.by_locator[site["item"]]
        return _body_classes(src.skel[node.head_end:node.end]), src, node

    def reach(self, site):
        """(direct classes, delegated classes, ambiguity problems)."""
        fn = self._fn(site)
        (direct, _), _, _ = self.direct(site)
        if fn is None:
            return direct, set(), []
        self._solve()
        delegated = set()
        for _, candidates in self._edges(fn):
            if candidates:
                delegated |= set.intersection(*(self.reached[c.id] for c in candidates))
        missing = _owed(site) - (direct | delegated) - self.combined(site)
        if not missing:
            return direct, delegated, []
        extra, problems = self._through_ambiguity(fn, missing)
        return direct, delegated | extra, problems if missing - extra else []

    def _combiner_reached(self, site, combiner):
        """Whether the reviewed combiner function is called by the site or by a method of its own type.

        The recording methods of a type accumulate what the site reads, so a combiner they call
        is the one that realizes the collection.
        """
        fn = self._fn(site)
        target = (combiner["file"], combiner["item"])
        if fn is None or target not in self.workspace.fns:
            return False
        self._solve()
        starts = [fn]
        if fn.impl:
            starts += [f for f in self.workspace.fns.values() if f.file == fn.file and f.impl == fn.impl]
        seen, stack = set(), list(starts)
        while stack:
            current = stack.pop()
            if current.id in seen:
                continue
            seen.add(current.id)
            if current.id == target:
                return True
            for _, candidates in self._edges(current):
                stack.extend(candidates)
        return False

    def combined(self, site):
        """Set and multiset classes the site realizes through a reviewed commutative combiner.

        A class counts only when every collection of that class names a combiner the site reaches.
        """
        by_class = {}
        for collection in site["collections"]:
            by_class.setdefault(collection["class"], []).append(collection)
        return {cls for cls, group in by_class.items() if cls in _UNORDERED and all(
            "combiner" in c and self._combiner_reached(site, c["combiner"]) for c in group)}

    def _mentions(self, fn):
        key = "mentions", fn.id
        if key not in self.reached:
            self.reached[key] = set(re.findall(r"\b[A-Z]\w*", fn.src.skel[fn.node.start:fn.node.end]))
        return self.reached[key]

    def _chain_types(self, fn, chain):
        """Struct types a parameter and field chain (`input.model`) leads to, wrappers looked through."""
        ws = self.workspace
        head = fn.src.skel[fn.node.start:fn.node.head_end]
        m = _search("param", chain[0], head) if chain[0] != "self" else None
        if chain[0] == "self":
            current = {fn.impl} if fn.impl else set()
        elif m:
            current = {n for n in re.findall(r"\b[A-Z]\w*", re.sub(r"'\w+", "", m[1])) if n not in _TRANSPARENT}
        else:
            return set()
        for field in chain[1:]:
            nxt = set()
            for ty in current:
                for src, node in [s for (_, name), found in ws.structs.items() if name == ty for s in found]:
                    f = _search("field", field, src.skel[node.start:node.end])
                    if f:
                        nxt |= {n for n in re.findall(r"\b[A-Z]\w*", re.sub(r"'\w+", "", f[1]))
                                if n not in _TRANSPARENT}
            current = nxt
        return current

    def _argument_types(self, fn):
        """Types of the values a site hands to `Declaration::field`: those impls can be dispatched to."""
        key = "arguments", fn.id
        if key not in self.reached:
            body = fn.src.skel[fn.node.head_end:fn.node.end]
            types = set()
            for m in re.finditer(r"\.field\(\s*\"[^\"]*\"\s*,\s*&?\s*(\w+(?:\.\w+)*)\s*\)", body):
                types |= self._chain_types(fn, m[1].split("."))
            for m in re.finditer(r"\b(\w+(?:\.\w+)+)\.encode\(", body):
                types |= self._chain_types(fn, m[1].split("."))
            self.reached[key] = types
        return self.reached[key]

    def _through_ambiguity(self, start, missing):
        """Classes reached through ambiguous calls and, for what stays ambiguous, its problems.

        An ambiguous call dispatches to one of several same-named candidates. The types the
        site (or the function making the call) names narrow them: a candidate for a type
        neither names is not one the value can have. Every remaining candidate counts as
        possible, so a class they reach is reached; a call no name narrows is reported.
        """
        named = self._mentions(start) | self._argument_types(start)
        extra, problems = set(), []
        level, seen = [start], {start.id}
        while level and missing - extra:
            following, here = [], []
            for fn in level:
                for call, candidates in self._edges(fn):
                    reaches = [self.reached[c.id] for c in candidates]
                    chosen = candidates
                    if len(candidates) > 1 and any(r != reaches[0] for r in reaches):
                        chosen = [c for c in candidates if c.impl in named | self._mentions(fn) | self._argument_types(fn)]
                        if chosen:
                            for c in chosen:
                                extra |= self.reached[c.id]
                        elif missing & set().union(*reaches):
                            where = "" if fn.id == start.id else f" (in {fn.name})"
                            here.append(f"ambiguous callee {call[0]}{where}: "
                                            f"{sorted(c.file + '::' + c.locator for c in candidates)} reach different classes")
                    for cand in chosen:
                        if cand.id not in seen:
                            seen.add(cand.id)
                            following.append(cand)
            problems = problems or here
            level = following
        return extra, sorted(set(problems))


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
    reached = direct | delegated | registry.combined(site)
    for cls in ("set", "multiset", "ordered"):
        if cls in declared and cls not in reached and (cls != "ordered" or REQUIRE_COLLECTION_PRIMITIVES):
            problems.append(f"declared {cls} collection but no {cls} primitive is reached")
        if cls in direct and cls != "ordered" and cls not in declared:
            problems.append(f"{cls} primitive reached with no declared {cls} collection")
    if found := local_normalization(src, src.by_locator[site["item"]]):
        problems.append("local normalization: " + ", ".join(found))
    if REQUIRE_COLLECTION_PRIMITIVES:
        node = src.by_locator[site["item"]]
        if loops := raw_collection_loops(src.skel[node.head_end:node.end]):
            problems.append(f"{site['id']} writes collection elements in a {loops[0]} loop "
                            f"({len(loops)} loop(s)); use a collection primitive")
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
