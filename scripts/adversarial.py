#!/usr/bin/env python3
"""Adversarial campaign: generated cases against production code and the defects they catch.

`assurance/adversarial/adversarial_campaign.toml` lists the required cases (one generated test each, of
kind preserving, changing, invalid or bound) and the mutations: defects deliberately
introduced into production code, each naming the cases that must catch it.

    python3 scripts/adversarial.py check                # static: cases exist, mutations apply
    python3 scripts/adversarial.py run                  # run every case; all must run and pass
    python3 scripts/adversarial.py run --mutations      # then apply each mutation and rerun
    python3 scripts/adversarial.py run --runners rust   # only the cases of the named runners (CI)
    python3 scripts/adversarial.py python-dev-baseline  # diagnostic only; no evidence credit
    python3 scripts/adversarial.py generated [--list]   # static: mutations derived from production code
                                                        # (statement omissions and collection-class
                                                        # mutations at primitive call sites)
    python3 scripts/adversarial.py run --mutations --generated --record
                                                        # run as the surfaces do, generated ones too,
                                                        # and merge the results into control_results.json

Records are per surface element: `python3 scripts/surfaces.py earn` runs each case and
each mutation the surfaces it earns need once (`run_campaign`), never in the source checkout, and
derives each surface's outcome from those runs (`surface_outcome`). Rust mutations run as mutant
schemata: one copy of the commit holds every one behind a runtime switch, its test binaries are
built once, and each mutant runs only its catching cases with its switch set. The rest are
applied one at a time in disposable worktrees with persistent incremental builds. A run here
records nothing.

    python3 scripts/adversarial.py schemata             # static: which mutations schematize
    python3 scripts/adversarial.py schemata --build [--sample N | --kernel-only]
                                                        # build the schemata copy, time a few runs

A required case that did not run is a failure, never a pass. A mutation is reported as
detected (a named case failed), undetected (every named case passed) or unexecuted (the
mutation did not apply or a runner could not run); undetected and unexecuted both fail
the campaign. Each mutated file is restored, and the run fails if any is left changed.

The `aeneas` runner retranslates Rust and needs AENEAS_DIR (assurance/proofs/rust/extract.sh); the
`facade` runner runs the in-crate site tests of the facade crate (unit tests named `site_*`, whose
private identity functions no public crate reaches); the
`kani` runner needs cargo kani at the pinned version (assurance/proofs/toolchain.toml) and checks one named
harness per invocation under its timeout; the `python` runner builds the extension into an
environment that satisfies the package (`requires-python`). Review digests of Python
items stay bound under `assurance/proofs/python-version`, because `ast.unparse` changes between
patch releases; these cases call the library and do not hash syntax. The
`facade` runner runs one named test of the antecedent crate (its unit tests and the standing
integration tests) per invocation, for checks on production code the adversarial workspace
cannot reach.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import _paths  # noqa: F401
import formal_receipts
import lean_packages
from _repo import REPO_ROOT, load_toml, scientific_target_feature_args, test_target
from formal_receipts import clean_environment, committed_source

CAMPAIGN = Path("assurance/adversarial/adversarial_campaign.toml")
KINDS = {"preserving", "changing", "invalid", "bound"}
# What a mutation breaks. Every mutation names exactly one; the check only rules out a property its
# edit cannot be breaking (`property_errors`), it never infers one.
IDENTITY_PROPERTIES = ("order", "multiplicity", "membership", "omission", "association",
                       "representation", "framing", "graph", "comparator")
STANDING_PROPERTIES = ("elevation", "premise", "stale_authority", "restoration", "propagation",
                       "recomputation")
SHARED_PROPERTIES = ("admission",)
PROPERTIES = frozenset(IDENTITY_PROPERTIES + STANDING_PROPERTIES + SHARED_PROPERTIES)
MUTATION_KEYS = frozenset({"id", "file", "old", "new", "caught_by", "property"})
GENERATED_KEYS = MUTATION_KEYS | {"generated", "site"}
# A collection-class mutation edits no text: the probe in the test binaries applies its operator at
# one call site of a collection primitive.
COLLECTION_KEYS = frozenset({"id", "file", "caught_by", "property", "generated", "site", "location",
                             "operator", "primitive", "statement"})
GENERATED_CASE = "generated.case."
COLLECTION_MUTANT_ENV = "ANTECEDENT_COLLECTION_MUTANT"
COLLECTION_TRACE_ENV = "ANTECEDENT_COLLECTION_TRACE"
COLLECTION_OPERATOR = "collection_class"
# Where each runner's case names are declared, for the static check.
SOURCES = {
    "kernel": ("crates", "**/*.rs", r"#\[test\][^{{]*?fn\s+{name}\b"),
    "rust": ("assurance/adversarial/tests", "*.rs", r"fn\s+{name}\b"),
    "python": ("python/tests", "test_adversarial_*.py", r"def\s+{name}\b"),
    "kani": ("assurance/proofs/kani/src", "*.rs", r"#\[kani::proof\][^{{]*?fn\s+{name}\b"),
    "facade": ("crates/antecedent", "**/*.rs", r"#\[test\][^{{]*?fn\s+{name}\b"),
}
LEAN_MODULES = {"lean": "assurance/proofs", "aeneas": "assurance/proofs/rust"}
# Lean output a translated mutant can replace; restored in a disposable checkout after each mutant.
GENERATED_LEAN = "assurance/proofs/rust/AntecedentRust/Extracted"


def load(root: Path) -> dict:
    return load_toml(root / CAMPAIGN)


@cache
def _runner_sources(root: Path, runner: str) -> tuple[tuple[Path, str], ...]:
    """Every source file a runner declares its cases in, read once per process."""
    directory, pattern, _ = SOURCES[runner]
    paths = sorted((root / directory).glob(pattern))
    if runner == "kernel":
        paths = [path for path in paths if len(path.relative_to(root / directory).parts) >= 3
                 and path.relative_to(root / directory).parts[1] in {"src", "tests"}]
    return tuple((path, path.read_text(encoding="utf-8")) for path in paths)


@cache
def _case_files(root: Path, runner: str, name: str) -> tuple[Path, ...]:
    if runner in LEAN_MODULES:
        path = root / LEAN_MODULES[runner] / (name.replace(".", "/") + ".lean")
        return (path,) if path.is_file() else ()
    _, _, regex = SOURCES[runner]
    rx = re.compile(regex.format(name=re.escape(name)), re.S)
    # The declaration spells the name, so a file without it cannot declare the case.
    return tuple(path for path, text in _runner_sources(root, runner)
                 if name in text and rx.search(text))


def _case_sources(root: Path, case: dict, runner: str | None = None) -> tuple[Path, ...]:
    """The source files declaring a case: the file a generated case names, else its declarations."""
    if case.get("source"):
        path = root / case["source"]
        return (path,) if path.is_file() else ()
    return _case_files(root, runner or case["runner"], case["test"])


def _replay_errors(cases: list[dict], runners: dict) -> list[str]:
    """When the campaign accompanies formal records it must exercise every replay runner."""
    errors = []
    selected = {(case.get("runner"), case.get("test")) for case in cases}
    for rid, replay in formal_receipts.REPLAYS.items():
        runner = "facade" if replay.facade else "rust"
        for name in replay.tests:
            if (runner, name.split("::")[-1]) not in selected:
                errors.append(f"{rid}: missing {runner} replay case {name}")
    facade = runners.get("facade", {}).get("command", [])
    if not any(facade[i:i+2] == ["--features", "development"] for i in range(len(facade))):
        errors.append("facade replay requires the development feature")
    return errors


def validate(root: Path, campaign: dict) -> list[str]:
    errors: list[str] = []
    runners = campaign.get("runners", {})
    cases = campaign.get("cases", [])
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        errors.append("duplicate case ids")
    for case in cases:
        if case.get("kind") not in KINDS:
            errors.append(f"{case['id']}: kind must be one of {sorted(KINDS)}")
        if case.get("runner") not in runners:
            errors.append(f"{case['id']}: unknown runner {case.get('runner')!r}")
        elif case.get("generated"):
            if case["runner"] != "kernel" or not _generated_case_declared(root, case):
                errors.append(f"{case['id']}: a generated case is one #[test] of its source file, run by the kernel runner")
        elif not _case_files(root, case["runner"], case["test"]):
            errors.append(f"{case['id']}: test {case['test']} is not declared for runner {case['runner']}")
        elif case["runner"] == "kernel":
            try:
                _kernel_target(root, case)
            except (ValueError, KeyError, OSError):
                errors.append(f"{case['id']}: kernel case needs one test source and an assertion marker")
    if (root / "assurance/proof_records.toml").is_file():
        errors.extend(_replay_errors(cases, runners))
    for kind in ("preserving", "changing", "invalid"):
        if not any(c.get("kind") == kind for c in cases):
            errors.append(f"no {kind} case: the campaign needs positive and negative cases")
    mutations = campaign.get("mutations", [])
    if not mutations:
        errors.append("no mutations: the campaign must show it catches a deliberate defect")
    mutation_ids = [m["id"] for m in mutations]
    if len(mutation_ids) != len(set(mutation_ids)):
        errors.append("duplicate mutation ids")
    by_id = {c["id"]: c for c in cases}
    for mutation in mutations:
        mid = mutation["id"]
        generated = "generated" in mutation
        errors.extend(_field_errors(mutation))
        if _is_collection(mutation):
            if not errors:
                errors.extend(collection_errors(root, mutation))
            unknown = set(mutation.get("caught_by", [])) - set(ids)
            if unknown:
                errors.append(f"{mid}: caught_by must name existing cases (unknown {sorted(unknown)})")
            continue
        if mutation["old"] == mutation["new"]:
            errors.append(f"{mid}: mutation does not change the source")
        path = root / mutation["file"]
        if not path.is_file():
            errors.append(f"{mid}: no file {mutation['file']}")
        elif path.read_text(encoding="utf-8").count(mutation["old"]) != 1:
            errors.append(f"{mid}: the text to mutate does not occur exactly once in {mutation['file']}")
        else:
            errors.extend(property_errors(root, mutation))
        unknown = set(mutation.get("caught_by", [])) - set(ids)
        if unknown or (not mutation.get("caught_by") and not generated):
            errors.append(f"{mid}: caught_by must name existing cases (unknown {sorted(unknown)})")
        if len(mutation.get("caught_by", [])) != len(set(mutation.get("caught_by", []))):
            errors.append(f"{mid}: duplicate catching cases")
        for catcher in mutation.get("caught_by", []):
            case = by_id.get(catcher, {})
            if case.get("runner") == "python":
                marker = case.get("assertion")
                if not isinstance(marker, str) or not marker.strip():
                    errors.append(f"{mid}: Python catcher {case['id']} needs an assertion marker")
    return errors


# Mutation properties. A mutation names the one property it breaks (`PROPERTIES`). A property the
# edit's own tokens decide is checked against them; the rest are accepted as declared.

_ORDER_TOKEN = re.compile(
    r"sort\w*|reverse|rev|swap\w*|\w*cmp\w*|Ordering|Equal|\w*order\w*|canonical\w*|min|max|"
    r"min_by\w*|max_by\w*|windows|rotate\w*|position|binary_search\w*|BTree\w+|\w*Set\w*|"
    r"(?:\w+_)?(?:multi)?set(?:_\w+)?")
_MULTIPLICITY_TOKEN = re.compile(
    r"dedup\w*|insert\w*|contains\w*|retain\w*|len|count\w*|distinct\w*|unique\w*|repeat\w*|"
    r"windows|entry|HashSet|BTreeSet|\w*Set\w*|(?:\w+_)?(?:multi)?set(?:_\w+)?")
# Calls an omitting edit may introduce: they build a neutral value, they write nothing.
_NEUTRAL_CALLS = frozenset({"vec", "len", "Some", "None", "Ok", "from", "new", "default", "empty",
                            "clone", "into", "to_vec", "as_bytes", "as_str", "iter", "collect"})
_TEST_ATTRIBUTE = re.compile(r"#\s*\[\s*(?:test|cfg\s*\(\s*test\s*\))\s*\]")


def _field_errors(mutation: dict) -> list[str]:
    """A mutation carries its known fields and exactly one property of the vocabulary."""
    mid = mutation.get("id", "?")
    collection = _is_collection(mutation)
    keys = COLLECTION_KEYS if collection else GENERATED_KEYS if "generated" in mutation else MUTATION_KEYS
    errors = []
    for key in sorted(set(mutation) - keys):
        errors.append(f"{mid}: unknown field {key!r}")
    required = COLLECTION_KEYS if collection else {"id", "file", "old", "new", "caught_by", "property"}
    for key in sorted(required - set(mutation)):
        errors.append(f"{mid}: missing field {key!r}")
    value = mutation.get("property")
    if isinstance(value, list):
        errors.append(f"{mid}: a mutation names one property, not {value!r}")
    elif "property" in mutation and value not in PROPERTIES:
        errors.append(f"{mid}: property {value!r} is not one of {sorted(PROPERTIES)}")
    return errors


def _changed_tokens(old: str, new: str) -> tuple[list[str], list[str]]:
    """The tokens of `old` that `new` no longer holds and the tokens `new` adds, after the common
    prefix and suffix are dropped."""
    a, b = [t.text for t in lex(old)], [t.text for t in lex(new)]
    prefix = 0
    while prefix < min(len(a), len(b)) and a[prefix] == b[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(len(a), len(b)) - prefix and a[-1 - suffix] == b[-1 - suffix]:
        suffix += 1
    return a[prefix:len(a) - suffix], b[prefix:len(b) - suffix]


def _call_names(tokens: list[str]) -> set[str]:
    return {name for name, after in zip(tokens, tokens[1:]) if after in {"(", "!"} and _is_ident(name)}


def _in_test_code(root: Path, mutation: dict) -> bool:
    """Whether the edit lies in a test file, a law helper file or an item marked as test code."""
    import rust_items

    path = Path(mutation["file"])
    parts = path.parts
    if "tests" in parts or any(word in path.stem for word in ("test", "laws")):
        return True
    text = (root / path).read_text(encoding="utf-8")
    try:
        source = rust_items.File(text)
        node = source.innermost(text.index(mutation["old"]))
    except (ValueError, rust_items.ParseError):
        return False
    while node is not None and node.kind != "root":
        if any(_TEST_ATTRIBUTE.fullmatch(source.skel[a:b]) for a, b in node.attrs + node.inner):
            return True
        if node.kind == "mod" and node.name in {"tests", "test"}:
            return True
        node = node.parent
    return False


def _orders_in_function(root: Path, mutation: dict) -> bool:
    """Whether the function the edit lies in orders something: an edit may change only the
    condition that guards the sort."""
    text = (root / mutation["file"]).read_text(encoding="utf-8")
    try:
        start, end = mutated_function_span(text, mutation["old"], mutation["new"])
    except ValueError:
        return False
    return any(_ORDER_TOKEN.fullmatch(t.text) for t in lex(text[start:end]))


def property_errors(root: Path, mutation: dict) -> list[str]:
    """Why the edit cannot be breaking its declared property, from its tokens alone. Properties
    these rules do not decide (membership, association, representation, framing, graph and the
    standing properties) pass as declared. `order` touches an ordering token (sort, reverse, swap,
    a comparison, an `Ordering`, a canonical order or a set primitive), `multiplicity` a
    deduplication, set, membership or count token, `omission` removes tokens (or multiplies or
    masks a value by zero) without a call that writes anything new, and `comparator` lies in test
    or law-helper code."""
    mid, declared = mutation["id"], mutation.get("property")
    try:
        removed, added = _changed_tokens(mutation["old"], mutation["new"])
    except ValueError:
        return []
    if declared == "order" and not any(_ORDER_TOKEN.fullmatch(t) for t in removed + added) \
            and not _orders_in_function(root, mutation):
        return [f"{mid}: an order mutation must touch an ordering token, or lie in a function that orders (sort, reverse, "
                "swap, comparison, Ordering, canonical order or a set primitive)"]
    if declared == "multiplicity" and not any(_MULTIPLICITY_TOKEN.fullmatch(t) for t in removed + added):
        return [f"{mid}: a multiplicity mutation must touch a deduplication, set, membership or count token"]
    if declared == "omission":
        neutralized = any(a in {"*", "&"} and b in {"0", "0.0"} for a, b in zip(added, added[1:]))
        if not removed and not neutralized:
            return [f"{mid}: an omission mutation must delete tokens of the original"]
        introduced = _call_names([t.text for t in lex(mutation["new"])]) - _NEUTRAL_CALLS - _call_names(
            [t.text for t in lex(mutation["old"])])
        if introduced:
            return [f"{mid}: an omission mutation adds no call, but this one adds {sorted(introduced)}"]
    if declared == "comparator" and not _in_test_code(root, mutation):
        return [f"{mid}: a comparator mutation must be planted in test or law-helper code"]
    return []


def check(root: Path = REPO_ROOT) -> int:
    campaign = load(root)
    collection = GENERATED_OPERATORS[COLLECTION_OPERATOR](root)
    errors = validate(root, campaign)
    for mutation in collection:
        errors.extend(_field_errors(mutation) or collection_errors(root, mutation))
    for error in errors:
        print(f"adversarial: {error}", file=sys.stderr)
    if not errors:
        print(f"adversarial: {len(campaign['cases'])} cases and {len(campaign['mutations'])} mutations declared; "
              f"{len(collection)} collection-class mutations derived")
    return 1 if errors else 0


def _marked(message: str, marker: str) -> bool:
    """A property marker may have context but cannot prefix a longer identifier."""
    if not marker or not message.startswith(marker):
        return False
    suffix = message[len(marker):]
    return not suffix or marker.endswith((":", " ")) or suffix.startswith((" ", ":"))


def _assertion_literal(tokens, start: int) -> str:
    """Read the explicit format string after the assertion's positional arguments."""
    macro = tokens[start].text
    pairs = _pairs(tokens)
    i, end = start + 3, pairs[start + 2]
    for _ in range(1 if macro == "assert" else 2):
        while i < end and tokens[i].text != ",":
            i = pairs.get(i, i) + 1
        i += 1
    if i < end and tokens[i].text.startswith('"'):
        return json.loads(tokens[i].text)
    return ""


ASSERTION_MACROS = ("assert", "assert_eq", "assert_ne")


def _marked_assertion(root: Path, full: str, location: str, marker: str | None, macro: str | None,
                      compiled: dict[str, str] | None = None, source: Path | None = None) -> bool:
    """Bind the marker to the actual macro, including shared comparison helpers.

    Resolve diagnostics only against discovered Rust files. Schemata can move
    an assertion, so prefer the exact compiled source over restored originals.
    Without a marker (a generated case) the failure counts only when the panic location is the
    start of an `assert!`, `assert_eq!` or `assert_ne!` invocation of the selected test or of a
    helper it calls: a panic, an unwrap or a timeout is never an assertion.
    """
    import rust_items

    leaf = full.split("::")[-1]
    paths = (source,) if source is not None else _case_files(root, "kernel", leaf)
    match = re.fullmatch(r"(.+):([1-9]\d*):([1-9]\d*)", location)
    if len(paths) != 1 or not match:
        return False
    try:
        path = next(p for p, _ in _runner_sources(root, "kernel")
                    if p.relative_to(root).as_posix() == match[1])
        text = (compiled or {}).get(match[1])
        source = rust_items.File(text if text is not None else path.read_text(encoding="utf-8"))
        offset = source.offset(int(match[2]), int(match[3]))
        node = source.innermost(offset)
        if node.kind != "fn":
            return False
        # The selected test may call a shared helper, never credit a sibling test.
        if any(re.fullmatch(r"#\s*\[\s*test\s*\]", source.skel[a:b]) for a, b in node.attrs):
            if node.name != leaf or path != paths[0]:
                return False
        tokens = lex(source.text[node.start:node.end])
        start = next(i for i, t in enumerate(tokens) if t.start + node.start == offset)
        found = [t.text for t in tokens[start:start + 3]]
        if marker is None:
            return found[0] in ASSERTION_MACROS and found[1:] == ["!", "("]
        if found != [macro, "!", "("]:
            return False
        return _marked(_assertion_literal(tokens, start), marker)
    except (OSError, ValueError, IndexError, KeyError, StopIteration, rust_items.ParseError):
        return False


@cache
def _test_helpers(package: Path) -> frozenset[Path]:
    """Collect out-of-line test modules declared at the library root."""
    import rust_items

    lib = package / "src/lib.rs"
    if not lib.is_file():
        return frozenset()
    source = rust_items.File(lib.read_text(encoding="utf-8"))
    return frozenset(lib.parent / f"{node.name}.rs" for node in source.root.children
                     if node.kind == "mod" and source.skel[node.start:node.end].rstrip().endswith(";")
                     and any(re.fullmatch(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]", source.skel[a:b])
                             for a, b in node.attrs))


def _legacy_assertion(root: Path, runner: str, full: str, location: str, message: str,
                      body: str, compiled: dict[str, str] | None = None) -> bool:
    """Resolve an unmarked legacy panic to a source assertion macro, not a property.

    Shared test helpers are allowed, as in `_marked_assertion`. Unknown source
    files, multiple matching macros, and macros outside the selected test in
    the selected file fail closed. Proptest reports its inner assertion line
    after a possibly multiline diagnostic, not at the outer panic location.
    """
    import rust_items

    leaf = full.split("::")[-1]
    selected = _case_files(root, runner, leaf)
    if len(selected) != 1:
        return False
    package = root / ("assurance/adversarial" if runner == "rust" else "crates/antecedent")
    is_proptest = message.startswith("Test failed: assertion failed:")
    location_match = re.fullmatch(r"(.+):([1-9]\d*):([1-9]\d*)", location)
    if not location_match:
        return False

    def resolve(name: str) -> Path | None:
        # Match only known, package-bounded sources; never open a diagnostic path.
        paths = {selected[0], *_test_helpers(package)}
        paths.update((package / "tests").rglob("*.rs"))
        matches = [p for p in paths
                   if name in {p.relative_to(root).as_posix(), p.relative_to(package).as_posix()}
                   and p.resolve().is_relative_to(package.resolve())]
        return matches[0] if len(matches) == 1 else None

    try:
        path = resolve(location_match[1])
        line, column = int(location_match[2]), int(location_match[3])
        if is_proptest:
            if path != selected[0]:
                return False
            inner = re.findall(r" at ([^\s]+):([1-9]\d*)\.\nminimal failing input:", body)
            if len(inner) != 1:
                return False
            path, line = resolve(inner[0][0]), int(inner[0][1])
        if path is None:
            return False
        rel = path.relative_to(root).as_posix()
        text = (compiled or {}).get(rel)
        source = rust_items.File(text if text is not None else path.read_text(encoding="utf-8"))
        lines = source.text.splitlines(keepends=True)
        if line > len(lines):
            return False
        start = sum(map(len, lines[:line - 1]))
        end = start + len(lines[line - 1])
        tokens = lex(source.text)
        if is_proptest:
            candidates = [i for i, t in enumerate(tokens[:-1])
                          if start <= t.start < end and t.text in {"prop_assert", "prop_assert_eq", "prop_assert_ne"}
                          and tokens[i + 1].text == "!"]
        else:
            offset = source.offset(line, column)
            candidates = [i for i, t in enumerate(tokens[:-1]) if t.start == offset
                          and t.text in {"assert", "assert_eq", "assert_ne"} and tokens[i + 1].text == "!"]
        if len(candidates) != 1:
            return False
        token = tokens[candidates[0]]
        if is_proptest:
            # The outer panic must be the selected file's proptest invocation,
            # not an arbitrary panic that prints a forged inner location.
            outer_rel = selected[0].relative_to(root).as_posix()
            outer_text = (compiled or {}).get(outer_rel)
            outer_source = rust_items.File(outer_text if outer_text is not None else selected[0].read_text(encoding="utf-8"))
            outer_tokens = lex(outer_source.text)
            outer_offset = outer_source.offset(int(location_match[2]), column)
            outer_macros = [i for i, t in enumerate(outer_tokens[:-1])
                            if t.start == outer_offset and t.text == "proptest" and outer_tokens[i + 1].text == "!"]
            if len(outer_macros) != 1:
                return False
            pairs = _pairs(outer_tokens)
            invocation = outer_macros[0] + 2
            functions = []
            for i in range(invocation + 1, pairs[invocation] - 2):
                if outer_tokens[i].text == "fn" and outer_tokens[i + 1].text == leaf:
                    opening = pairs[i + 2] + 1
                    if outer_tokens[opening].text == "{":
                        functions.append((opening, pairs[opening]))
            if len(functions) != 1:
                return False
            if path == selected[0] and source.innermost(token.start).kind == "macro" and not (
                    functions[0][0] < candidates[0] < functions[0][1]):
                return False
            expected = "prop_assert"
            for op, kind in (("==", "prop_assert_eq"), ("!=", "prop_assert_ne")):
                if message.startswith(f"Test failed: assertion failed: `(left {op} right)`"):
                    expected = kind
            if token.text != expected:
                return False
        else:
            prefix = {"assert": "assertion failed:", "assert_eq": "assertion `left == right` failed",
                      "assert_ne": "assertion `left != right` failed"}[token.text]
            if token.text == "assert":
                # A custom assert! prints only its message. A payload supplied
                # entirely by interpolation cannot identify a property.
                literal = _assertion_literal(tokens, candidates[0])
                if literal:
                    label, brace, _ = literal.partition("{")
                    if not label.strip() or not (message.startswith(label) if brace else message == label):
                        return False
                elif not message.startswith(prefix):
                    return False
            elif not message.startswith(prefix):
                return False
        node = source.innermost(token.start)
        if node.kind == "fn" and any(re.fullmatch(r"#\s*\[\s*test\s*\]", source.skel[a:b]) for a, b in node.attrs):
            return path == selected[0] and node.name == leaf
        # Proptest item macros enclose their generated test functions.
        if is_proptest and node.kind == "macro":
            return path == selected[0]
        # A non-test helper may be used, but only from test sources or the
        # selected facade file, never arbitrary production code.
        return node.kind == "fn" and (path == selected[0] or path.is_relative_to(package / "tests")
                                      or path in _test_helpers(package))
    except (OSError, ValueError, IndexError, KeyError, rust_items.ParseError):
        return False


def _rust_assertion(output: str, full: str, marker: str | None = "", root: Path | None = None,
                    compiled: dict[str, str] | None = None, *, runner: str = "kernel",
                    source: Path | None = None) -> bool:
    """Require a captured assertion from the exact failing libtest case."""
    sections = re.findall(
        r"^---- (\S+) stdout ----\n(.*?)(?=^---- \S+ stdout ----|^failures:$|\Z)",
        output, re.M | re.S,
    )
    bodies = [body for name, body in sections if name == full]
    if len(bodies) != 1:
        return False
    # Match the diagnostic immediately following the panic location. A line
    # printed by the test before an unrelated unwrap panic cannot stand in.
    panics = re.findall(r"^thread '([^']+)'(?: \(\d+\))? panicked at ([^\n]+):\n([^\n]*)",
                        bodies[0], re.M)
    if len(panics) != 1 or panics[0][0] != full:
        return False
    # Match the property message itself. A different assertion may quote
    # the expected marker in a value or contain it as a suffix of its label.
    diagnostic = re.match(
        r"(?:Test failed: )?assertion (?:`left [!=]= right` )?failed(?::\s*|$)",
        panics[0][2],
    )
    _, location, message = panics[0]
    if marker is None:
        return root is not None and _marked_assertion(root, full, location, None, None, compiled, source)
    if runner in {"rust", "facade"}:
        return root is not None and _legacy_assertion(root, runner, full, location, message, bodies[0], compiled)
    if diagnostic is None:
        return (root is not None and _marked(message, marker)
                and _marked_assertion(root, full, location, marker, "assert", compiled))
    if not marker:
        return True
    if not _marked(message[diagnostic.end():], marker):
        return False
    if root is None:
        return False
    for operator, macro in (("==", "assert_eq"), ("!=", "assert_ne")):
        if message.startswith(f"assertion `left {operator} right` failed:"):
            return _marked_assertion(root, full, location, marker, macro, compiled)
    return False


def _outcomes(runner: str, output: str, returncode: int, names: list[str], *, marker: str | None = "",
              prefix: str = "", kernel_root: Path | None = None,
              compiled: dict[str, str] | None = None, source: Path | None = None) -> dict[str, str]:
    """passed / failed / not run, per required case name, from one runner's output."""
    if returncode < 0:
        return dict.fromkeys(names, "not run")
    if runner == "kernel" and marker is not None and not marker.strip():
        return dict.fromkeys(names, "not run")
    if runner in {"rust", "facade", "kernel"}:
        # A filter may run similarly named tests, and multiple binaries can
        # report the same leaf. Never attribute those failures by substring.
        reports = re.findall(r"^test (\S+) \.\.\. (ok|FAILED|ignored)\b", output, re.M)
        # Libtest applies substring filters. Another passing test could touch
        # the mutant guard and lend its hit to the selected test's failure.
        if runner == "kernel" and (len(names) != 1 or len(reports) != 1
                                   or reports[0][0].split("::")[-1] != names[0]):
            return dict.fromkeys(names, "not run")
        if prefix and any(not full.startswith(prefix) and full.split("::")[-1] in names
                          for full, _ in reports):
            return dict.fromkeys(names, "not run")
        if returncode not in (0, 101) or re.search(r"^error: could not compile", output, re.M):
            return dict.fromkeys(names, "not run")
        if (returncode == 101) != any(status == "FAILED" for _, status in reports):
            return dict.fromkeys(names, "not run")
        if any(outcome == "FAILED" and (not returncode or full.split("::")[-1] not in names)
               for full, outcome in reports):
            return dict.fromkeys(names, "not run")
        if any(status == "FAILED" and not _rust_assertion(output, full, marker, kernel_root, compiled, runner=runner,
                                                source=source)
               for full, status in reports):
            return dict.fromkeys(names, "not run")
        result = {}
        for name in names:
            matches = [status for full, status in reports if full == name or full.endswith("::" + name)]
            result[name] = ({"ok": "passed", "FAILED": "failed"}.get(matches[0], "not run")
                            if len(matches) == 1 else "not run")
        return result
    if runner == "python":
        # Text output is not an authoritative pytest report.
        return dict.fromkeys(names, "not run")
    if runner == "kani":
        # Each invocation requests one harness. Unwind failures and runtime
        # checks are findings, but do not demonstrate the property assertion.
        absent = dict.fromkeys(names, "not run")
        harnesses = re.findall(r"^Checking harness (\S+)\.\.\.$", output, re.M)
        verdicts = re.findall(r"^VERIFICATION:- (SUCCESSFUL|FAILED)$", output, re.M)
        if len(harnesses) != 1 or names != [harnesses[0].split("::")[-1]]:
            return absent
        failures = re.findall(r"^Failed Checks: (.*)$", output, re.M)
        if returncode == 0 and verdicts == ["SUCCESSFUL"] and not failures:
            return dict.fromkeys(names, "passed")
        if (returncode == 1 and verdicts == ["FAILED"] and failures
                and all(message.startswith("assertion failed:") for message in failures)):
            return dict.fromkeys(names, "failed")
        return absent
    result: dict[str, str] = {}
    diagnostics = re.findall(r"^(\S+\.lean):\d+:\d+: error\S*: (.*)$", output, re.M)
    global_error = bool(re.search(r"^error(?:\[.*?\])?:", output, re.M))
    for name in names:  # lake lean elaborates the module once its imports are built
        # Accept recognizable proof failures only. Build errors, failed imports
        # and unclassified diagnostics cannot establish a killed mutation.
        module = re.escape(name.replace(".", "/") + ".lean")
        errors = [message for path, message in diagnostics if re.fullmatch(rf"(?:\S*/)?{module}", path)]
        other_errors = any(not re.fullmatch(rf"(?:\S*/)?{module}", path) for path, _ in diagnostics)
        unloaded = any(re.match(r"unknown module prefix|object file .* does not exist", error)
                       for error in errors)
        result[name] = ("passed" if returncode == 0 and not diagnostics and not global_error
                        else "failed" if returncode == 1 and errors and not unloaded
                        and not other_errors and not global_error and all(
                            re.search(r"unsolved goals|tactic .* failed|`[^`]+` made no progress", error, re.I)
                            for error in errors) else "not run")
    return result


def run_cases(root: Path, campaign: dict, only: set[str] | None = None,
              env: dict[str, str] | None = None,
              done: Callable[[list[str]], None] | None = None, *,
              diagnostic_python_environment: Path | None = None) -> dict[str, str]:
    """Run the cases (all, or those in `only`) and return passed / failed / not run per case id.
    `env` is added to the clean environment of every command; `done` is told the ids of each group
    of cases as it finishes."""
    runners = campaign["runners"]
    by_runner: dict[str, list[dict]] = {}
    for case in campaign["cases"]:
        if only is None or case["id"] in only:
            by_runner.setdefault(case["runner"], []).append(case)
    outcomes: dict[str, str] = {}
    for runner, cases in by_runner.items():
        spec = runners[runner]
        # An exact uv sync prunes unrelated packages. Keep its environment
        # private to this checkout and use it for all isolated case invocations.
        runner_env = env
        if runner == "python":
            runner_env = {**(env or {}), "UV_PROJECT_ENVIRONMENT": str(
                diagnostic_python_environment or root.resolve() / "target/adversarial-python")}
            if diagnostic_python_environment is not None:
                runner_env.update({"PYO3_PYTHON": str(diagnostic_python_environment / "bin/python"),
                                   "CARGO_PROFILE_TEST_OPT_LEVEL": "0",
                                   "ANTECEDENT_TEST_RECEIPT_ACTIVE": "1",
                                   "ANTECEDENT_SKIP_NATIVE_BUILD": "0",
                                   "ANTECEDENT_ALLOW_DEBUG_NATIVE": "1"})
        development = runner == "python" and diagnostic_python_environment is not None
        if not development and not prepare(root, runner, runner_env):
            outcomes.update((case["id"], "not run") for case in cases)
            if done:
                done([case["id"] for case in cases])
            continue
        # A runner with `case_args` runs one invocation per case (a Kani harness each, under the
        # runner's `timeout`); otherwise one invocation runs every case of the runner.
        groups = [[case] for case in cases] if "case_args" in spec else [cases]
        if runner == "rust" and only is not None:
            # Selected cases run only in their own integration binaries, filtered to their tests.
            by_target: dict[str, list[dict]] = {}
            for case in cases:
                for path in _case_files(root, runner, case["test"]):
                    by_target.setdefault(path.stem, []).append(case)
            for target, target_cases in by_target.items():
                names = sorted({case["test"] for case in target_cases})
                target_spec = {**spec, "command": spec["command"] + ["--test", target, "--", *names]}
                outcomes.update(_run_group(root, runner, target_spec, target_cases, env))
                if done:
                    done([case["id"] for case in target_cases])
            continue
        if runner == "python":
            if diagnostic_python_environment is None:
                outcomes.update(_python_cases(root, spec, cases, runner_env, done))
            else:
                expected = ["uv", "run", "--no-sync", "python", "-m", "pytest"]
                if spec["command"][:6] != expected:
                    outcomes.update((case["id"], "not run") for case in cases)
                    continue
                command = ["bash", str(root / "scripts/test.sh"), "python", *spec["command"][6:]]
                wrapper = {**spec, "timeout": spec.get("timeout", 3600), "command": command}
                found = _python_cases(root, wrapper, cases, runner_env, done)
                if not _development_extension(root, diagnostic_python_environment / "bin/python", runner_env):
                    found = dict.fromkeys(found, "not run")
                outcomes.update(found)
            continue
        for group in groups:
            outcomes.update(_run_group(root, runner, spec, group, env))
            if done:
                done([case["id"] for case in group])
    return outcomes


def prepare(root: Path, runner: str, env: dict[str, str] | None = None) -> bool:
    commands = []
    directory = root
    if runner == "python":
        directory = root / "python"
        # An interpreter the package accepts. The patch in assurance/proofs/python-version is
        # the one `ast.unparse` review digests were bound under; it is not a requirement of
        # these cases or of Antecedent (see python/pyproject.toml requires-python).
        commands = [
            ["uv", "sync", "--locked", "--group", "dev", "--no-install-project"],
            ["uv", "run", "--no-sync", "maturin", "develop", "--locked", "--release", "--skip-install"],
            ["uv", "run", "--no-sync", "python", "-c",
             "import antecedent; assert antecedent.build_flavor() == 'release'"],
        ]
    elif runner in LEAN_MODULES:
        # `lake lean` builds a case's imports itself; building the specifications and the
        # translation here first reports a broken build once, before any case runs.
        try:
            lean_packages.require(["assurance/proofs"] + (["assurance/proofs/rust"] if runner == "aeneas" else []), root)
        except SystemExit as stop:
            print(f"adversarial: {stop}", file=sys.stderr)
            return False
        specifications = ["lake", "build", "Plausible", "Antecedent.Standing",
                          "Antecedent.Identity", "Antecedent.Acceptance", "Antecedent.Framing",
                          "Antecedent.Contract", "Antecedent.Revalidation"]
        if not setup(specifications, root / "assurance/proofs", env):
            return False
        if runner == "aeneas":
            directory = root / LEAN_MODULES[runner]
            if not setup(["bash", "assurance/proofs/rust/extract.sh"], root, env):
                return False
            if (
                not (directory / '.lake/build/bin/cache').exists()
                and not setup(['lake', 'exe', 'cache', 'get'], directory, env)
            ):
                return False
            commands = [["lake", "build", "AntecedentRust.Extracted.Standing.Funs",
                         "AntecedentRust.Extracted.Transform.Funs",
                         "AntecedentRust.Extracted.Revalidation.Funs",
                         "AntecedentRust.Extracted.Support.Funs",
                         "AntecedentRust.Extracted.Framing.Funs"]]
    return all(setup(command, directory, env) for command in commands)


def _environment(env: dict[str, str] | None) -> dict[str, str]:
    result = {**clean_environment(), **(env or {})}
    # Textual runs and builds must never inherit an active schemata switch.
    for key in ("ANTECEDENT_MUTANT", "ANTECEDENT_MUTANT_HIT", COLLECTION_MUTANT_ENV, COLLECTION_TRACE_ENV,
                "PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        result.pop(key, None)
    return result


def setup(command: list[str], directory: Path, env: dict[str, str] | None = None) -> bool:
    try:
        return subprocess.run(command, cwd=directory, env=_environment(env),
                              timeout=3600).returncode == 0
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"adversarial: setup failed: {error}", file=sys.stderr)
        return False


def _kernel_target(root: Path, case: dict) -> tuple[str, str | None, str]:
    """Resolve the Cargo package, optional integration target and required module prefix."""
    paths = _case_sources(root, case, "kernel")
    marker = case.get("assertion")
    if len(paths) != 1 or (not case.get("generated") and (not isinstance(marker, str) or not marker.strip())):
        raise ValueError(f"{case['id']}: cannot resolve kernel assertion")
    return _crate_target(root, case, paths[0])


def _crate_target(root: Path, case: dict, source: Path) -> tuple[str, str | None, str]:
    parts = source.relative_to(root).parts
    crate = parts[1]
    package = load_toml(root / "crates" / crate / "Cargo.toml")["package"]["name"]
    if parts[2] == "src":
        return package, None, ""
    if parts[2] != "tests" or len(parts) != 4:
        raise ValueError(f"{case['id']}: cannot resolve integration target")
    return package, *test_target(crate, source.stem, root)


def _kernel_features(root: Path, case: dict) -> list[str]:
    _, target, _ = _kernel_target(root, case)
    crate = _case_sources(root, case, "kernel")[0].relative_to(root).parts[1]
    selection = ["--test", target] if target else ["--lib"]
    return scientific_target_feature_args(root / "crates" / crate / "Cargo.toml", selection)


def _pytest_outcomes(path: Path, returncode: int, names: list[str],
                     module: str, marker: str = "") -> dict[str, str]:
    absent = dict.fromkeys(names, "not run")
    try:
        report = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return absent
    cases = report.findall(".//testcase")
    if (len(names) != 1 or len(cases) != 1 or cases[0].get("name") != names[0]
            or report.findall(".//error")):
        return absent
    case = cases[0]
    classname = case.get("classname", "")
    if not module or classname != module:
        return absent
    if case.findall("error") or case.findall("skipped"):
        return absent
    failures = case.findall("failure")
    if not failures and returncode == 0:
        return {names[0]: "passed"}
    message = failures[0].get("message", "") if len(failures) == 1 else ""
    if marker and returncode == 1 and message.partition("\n")[0] == "AssertionError: " + marker:
        return {names[0]: "failed"}
    return absent


def _run_group(root: Path, runner: str, spec: dict, cases: list[dict],
               env: dict[str, str] | None = None, report_path: Path | None = None) -> dict[str, str]:
    if runner == "python" and report_path is None:
        with tempfile.TemporaryDirectory(prefix="adversarial-pytest-") as temporary:
            return _run_group(root, runner, spec, cases, env, Path(temporary) / "results.xml")
    command = list(spec["command"])
    if runner == "python":
        command.append(f"--junitxml={report_path}")
    marker = prefix = ""
    if runner == "kernel":
        # Derive the package from the unique Rust test source. The selector
        # and a property-specific assertion must both survive the substitution.
        if len(cases) != 1:
            return {case["id"]: "not run" for case in cases}
        try:
            package, target, prefix = _kernel_target(root, cases[0])
            features = _kernel_features(root, cases[0])
        except (ValueError, KeyError, OSError):
            return {cases[0]["id"]: "not run"}
        marker = cases[0]["assertion"]
        command += ["-p", package] + (["--test", target] if target else ["--lib"]) + features
    if "case_args" in spec:
        test = cases[0]["test"]
        command += [arg.format(test=test, module=test.replace(".", "/") + ".lean")
                    for arg in spec["case_args"]]
    try:
        # A session of its own, so a timeout ends the whole process group (cargo kani leaves
        # its CBMC solver running when only cargo is killed).
        proc = subprocess.Popen(
            command, cwd=root / spec["directory"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True, env=_environment(env),
        )
    except OSError as error:
        print(f"adversarial: runner {runner} could not start: {error}", file=sys.stderr)
        return {c["id"]: "not run" for c in cases}
    try:
        stdout, stderr = proc.communicate(timeout=spec.get("timeout"))
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        names = ", ".join(c["test"] for c in cases)
        print(f"adversarial: runner {runner} exceeded {spec['timeout']} s on {names}", file=sys.stderr)
        return {c["id"]: "not run" for c in cases}
    output = stdout + stderr
    if runner == "python":
        sources = _case_files(root, "python", cases[0]["test"])
        try:
            module = ".".join(sources[0].relative_to(root / spec["directory"]).with_suffix("").parts)
        except (IndexError, ValueError):
            module = ""
        names = (_pytest_outcomes(report_path, proc.returncode, [c["test"] for c in cases], module,
                                 cases[0].get("assertion", ""))
                 if len(sources) == 1 and module else {c["test"]: "not run" for c in cases})
    else:
        names = _outcomes(runner, output, proc.returncode, [c["test"] for c in cases],
                          marker=marker, prefix=prefix, kernel_root=root)
    if proc.returncode != 0 and not any(outcome == "failed" for outcome in names.values()):
        names = dict.fromkeys(names, "not run")
        print(f"adversarial: runner {runner} failed before running its cases:\n{output[-3000:]}", file=sys.stderr)
    return {case["id"]: names[case["test"]] for case in cases}


def _restore_generated(checkout: Path, head: str) -> None:
    formal_receipts.git(checkout, "restore", "--source", head, "--worktree", "--", GENERATED_LEAN)


@contextmanager
def disposable_source(root: Path, checkout: Path):
    """A separate clean checkout of the candidate may retain its ignored build caches."""
    checkout = checkout.resolve()
    if checkout == root.resolve():
        raise ValueError("the disposable checkout must be separate from the source checkout")
    head = formal_receipts.git(root, "rev-parse", "HEAD").decode().strip()
    if formal_receipts.git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("a mutation run requires a clean source checkout")
    if formal_receipts.git(checkout, "rev-parse", "HEAD").decode().strip() != head:
        raise ValueError("the disposable checkout must start at the destination commit")
    if formal_receipts.git(checkout, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("the disposable checkout must start clean")
    try:
        yield checkout, head
    finally:
        # A translated mutant can replace the tracked Lean output. Restore only
        # the generated directory in this explicitly disposable checkout.
        _restore_generated(checkout, head)
    if formal_receipts.git(checkout, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("the disposable checkout still contains changed source files")
    if (formal_receipts.git(root, "rev-parse", "HEAD").decode().strip() != head
            or formal_receipts.git(root, "status", "--porcelain", "--untracked-files=all")):
        raise ValueError("the source checkout changed during the campaign")


def run(root: Path = REPO_ROOT, mutations: bool = False, runners: set[str] | None = None,
        checkout: Path | None = None) -> int:
    if mutations:
        try:
            source = committed_source(root) if checkout is None else disposable_source(root, checkout)
            with source as (snapshot, _head):
                return _run(snapshot, True, runners)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"adversarial: {error}", file=sys.stderr)
            return 1
    if checkout is not None:
        print("adversarial: --disposable-checkout requires --mutations", file=sys.stderr)
        return 2
    return _run(root, False, runners)


def surface_outcome(cases: set[str], mutations: set[str], outcomes: dict[str, str],
                    results: dict[str, tuple[str, list[str]]], name: str = "") -> dict | None:
    """One surface element's outcome from the campaign's runs: its cases and the cases that
    detected each of its mutations, or `None` (reported) when a case did not pass or a mutation
    was not detected."""
    label = f"{name}: " if name else ""
    bad = sorted(case for case in cases if outcomes.get(case) != "passed")
    if bad:
        print(f"adversarial: {label}case(s) did not pass: {bad}", file=sys.stderr)
        return None
    detections: dict[str, list[str]] = {}
    for mid in sorted(mutations):
        verdict, detected = results.get(mid, ("unexecuted", []))
        if verdict != "detected":
            print(f"adversarial: {label}mutation {mid} {verdict}", file=sys.stderr)
            return None
        detections[mid] = detected
    return {"cases": sorted(cases), "detected_by": detections}


def _mutate(root: Path, campaign: dict, mutation: dict,
            env: dict[str, str] | None = None, *,
            diagnostic_python_environment: Path | None = None) -> tuple[str, list[str]]:
    """Apply one mutation, run the cases that must catch it, restore the file."""
    path = root / mutation["file"]
    original = path.read_text(encoding="utf-8")
    if original.count(mutation["old"]) != 1:
        return "unexecuted", []
    try:
        path.write_text(original.replace(mutation["old"], mutation["new"], 1), encoding="utf-8")
        results = (run_cases(root, campaign, set(mutation["caught_by"]), env,
                             diagnostic_python_environment=diagnostic_python_environment)
                   if diagnostic_python_environment is not None
                   else run_cases(root, campaign, set(mutation["caught_by"]), env))
    finally:
        path.write_text(original, encoding="utf-8")
    return _verdict({case: results.get(case, "not run") for case in mutation["caught_by"]},
                    required_markers(campaign, mutation))


class Progress:
    """What the campaign has done, printed at least once per `interval` seconds."""

    def __init__(self, cases: int, mutations: int, slots: int, interval: float = 60.0):
        self.cases_total, self.mutations_total = cases, mutations
        self.cases_done = self.mutations_done = 0
        self.current: list[str | None] = [None] * slots
        self.interval = interval
        self.started = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def case_group(self, ids: list[str]) -> None:
        with self._lock:
            self.cases_done += len(ids)

    def working(self, slot: int, label: str | None) -> None:
        with self._lock:
            self.current[slot] = label

    def mutation_done(self) -> None:
        with self._lock:
            self.mutations_done += 1

    def line(self) -> str:
        with self._lock:
            elapsed = int(time.monotonic() - self.started)
            slots = "; ".join(f"slot {i}: {label}" for i, label in enumerate(self.current) if label)
            return (f"adversarial: cases {self.cases_done}/{self.cases_total}, mutations "
                    f"{self.mutations_done}/{self.mutations_total}; {slots or 'idle'}; elapsed "
                    f"{elapsed // 3600}:{elapsed // 60 % 60:02}:{elapsed % 60:02}")

    @contextmanager
    def reporting(self):
        def report():
            while not self._stop.wait(self.interval):
                print(self.line(), flush=True)

        thread = threading.Thread(target=report, daemon=True)
        thread.start()
        try:
            yield self
        finally:
            self._stop.set()
            thread.join()
            print(self.line(), flush=True)


def _git_text(root: Path, *args: str) -> str:
    return formal_receipts.git(root, *args).decode().strip()


def disposable_checkouts(root: Path, head: str, count: int, base: Path) -> list[tuple[Path, bool]]:
    """`count` worktrees of the repository at `head` under `base`, each `(path, created)`. An
    existing one is reused, with its build caches, only when it is a worktree of this repository
    and clean; it is then moved to `head`, which rewrites only the files that differ, so its
    incremental build stays warm."""
    checkouts: list[tuple[Path, bool]] = []
    common = (root / _git_text(root, "rev-parse", "--git-common-dir")).resolve()
    for index in range(count):
        path = (base / f"{root.resolve().name}-mutant-{index}").resolve()
        if path == root.resolve():
            raise ValueError("a disposable checkout cannot be the source checkout")
        if path.exists():
            if (path / _git_text(path, "rev-parse", "--git-common-dir")).resolve() != common:
                raise ValueError(f"{path} exists and is not a worktree of this repository")
            if _git_text(path, "status", "--porcelain", "--untracked-files=all"):
                raise ValueError(f"{path} exists and is not clean")
            formal_receipts.git(path, "checkout", "--quiet", "--detach", head)
            checkouts.append((path, False))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            formal_receipts.git(root, "worktree", "add", "--quiet", "--detach", str(path), head)
            checkouts.append((path, True))
    return checkouts


def build_environment(checkout: Path) -> dict[str, str]:
    """A persistent target directory of the worktree's own, compiled incrementally, so a mutant
    rebuilds only the mutated crate and its dependents and relinks."""
    return {"CARGO_TARGET_DIR": str(checkout / "target"), "CARGO_INCREMENTAL": "1"}


def _facade_target(root: Path, case: dict) -> tuple[str | None, str]:
    paths = _case_files(root, "facade", case["test"])
    if len(paths) != 1:
        raise ValueError(f"{case['id']}: ambiguous facade test source")
    package, target, prefix = _crate_target(root, case, paths[0])
    if package != "antecedent":
        raise ValueError(f"{case['id']}: unsupported facade package")
    return target, prefix


def _binaries(root: Path, case: dict) -> tuple[str, ...]:
    """The test binary a case runs in: its integration test file for the rust runner, else the
    runner (one build serves every case of the other runners)."""
    if case["runner"] == "rust":
        return tuple(sorted(path.stem for path in _case_files(root, "rust", case["test"]))) or ("rust",)
    if case["runner"] == "facade":
        target, _ = _facade_target(root, case)
        return ("test:" + target if target else "lib",)
    if case["runner"] == "kernel":
        package, target, _ = _kernel_target(root, case)
        return (f"{package}:{'test:' + target if target is not None else 'lib'}",)
    return (case["runner"],)


def _schematized(mutation: dict, runner_of: dict[str, str]) -> bool:
    """Whether every catcher runs in a compiled Rust runner (a generated mutation also needs one)."""
    if "generated" in mutation and not mutation["caught_by"]:
        return False
    return all(runner_of[c] in SCHEMATA_RUNNERS for c in mutation["caught_by"])


def mutated_crate(mutation: dict) -> str:
    parts = Path(mutation["file"]).parts
    return "/".join(parts[:2]) if parts[0] == "crates" else parts[0]


def mutation_groups(root: Path, campaign: dict, mutations: list[dict]) -> list[list[dict]]:
    """Mutations grouped by (mutated crate, test binaries of the cases that must catch them),
    largest group first. A group runs back to back in one worktree: each mutant recompiles the
    mutated crate and its dependents incrementally, and the same binaries relink."""
    cases = {case["id"]: case for case in campaign["cases"]}
    groups: dict[tuple, list[dict]] = {}
    for mutation in sorted(mutations, key=lambda m: m["id"]):
        binaries = tuple(sorted({b for cid in mutation["caught_by"] for b in _binaries(root, cases[cid])}))
        groups.setdefault((mutated_crate(mutation), binaries), []).append(mutation)
    return sorted(groups.values(), key=lambda group: (-len(group), group[0]["id"]))


def case_groups(root: Path, campaign: dict, ids: set[str]) -> list[list[str]]:
    """Case ids grouped by test binary, largest group first."""
    groups: dict[tuple, list[str]] = {}
    for case in campaign["cases"]:
        if case["id"] in ids:
            groups.setdefault((case["runner"], _binaries(root, case)), []).append(case["id"])
    return sorted(groups.values(), key=lambda group: (-len(group), group[0]))


def run_campaign(root: Path, campaign: dict, cases: set[str], mutations: set[str],
                 workers: int = 3, base: Path | None = None, keep: bool = True,
                 interval: float = 60.0, jobs: int | None = None,
                 schemata: bool = True, strengths: dict[str, str] | None = None
                 ) -> tuple[dict[str, str], dict[str, tuple[str, list[str]]]]:
    """Run each case in `cases` and each mutation in `mutations` once.

    Nothing runs in the source checkout. A mutation whose catching cases all run in a compiled Rust
    runner runs as a mutant schema (see "Mutant schemata" below): one copy of the commit
    (`<base>/<repository>-schemata`, its own persistent CARGO_TARGET_DIR inside) holds every such
    mutation behind a runtime switch, its test binaries are built once, the cases of those runners
    run there once unmutated, and then each mutation runs only its catching cases with its switch
    set, `jobs` at once. Every other case and mutation (other runners, and mutations that cannot
    be schematized or whose schema does not compile) runs in `workers` disposable worktrees of the
    commit (under `base`, by default beside the source checkout), each with its own persistent,
    incremental CARGO_TARGET_DIR: the cases grouped by test binary, then each mutation applied,
    its cases run and the file restored, grouped by mutated crate and test binaries, a group back
    to back in one worktree. A mutation runs only when its catching cases passed unmutated.
    Returns the outcomes of the cases that ran and, per mutation, its verdict and the cases that
    detected it. The worktrees and the schemata copy are kept for the next run unless `keep` is
    false and this call created them."""
    errors = validate(root, campaign)
    if errors:
        raise ValueError("; ".join(errors))
    by_id = {mutation["id"]: mutation for mutation in campaign["mutations"]}
    unknown = sorted(mutations - set(by_id))
    if unknown:
        raise ValueError(f"unknown mutation(s) {unknown}")
    known_cases = {case["id"] for case in campaign["cases"]}
    needed = {case for mid in mutations for case in by_id[mid]["caught_by"]}
    baseline = (set(cases) | needed) & known_cases
    if not baseline and not mutations:
        return {}, {}
    head = _git_text(root, "rev-parse", "HEAD")
    if _git_text(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("a campaign run requires a clean source checkout")
    base = base or root.resolve().parent
    jobs = jobs or default_jobs()
    runner_of = {case["id"]: case["runner"] for case in campaign["cases"]}
    eligible = [by_id[mid] for mid in sorted(mutations)
                if schemata and _schematized(by_id[mid], runner_of) and not _is_collection(by_id[mid])]
    # A collection-class mutation edits no source: it runs on the same binaries with the probe's switch.
    collected_ids = [mid for mid in sorted(mutations)
                     if schemata and _is_collection(by_id[mid]) and _schematized(by_id[mid], runner_of)]
    # Every Rust mutation of the campaign is compiled in, whichever run; the copy's sources then
    # change only where the commit changed, and a later run rebuilds only that.
    compiled = [m for m in campaign["mutations"]
                if schemata and _schematized(m, runner_of) and not _is_collection(m)]
    schema_cases: set[str] = set()
    if collected_ids or (eligible and SchemataPlan(root, eligible, campaign=campaign).sites):
        schema_cases = {case for case in baseline if runner_of[case] in SCHEMATA_RUNNERS}
    copy = (base / f"{root.resolve().name}-schemata").resolve()
    copy_created = bool(schema_cases) and not copy.exists()
    slots = max(1, min(workers, max(len(case_groups(root, campaign, baseline - schema_cases)),
                                    len(mutations), 1)))
    progress = Progress(len(baseline), len(mutations), max(slots, jobs if schema_cases else 0), interval)
    outcomes: dict[str, str] = {}
    results: dict[str, tuple[str, list[str]]] = {}
    checkouts: list[tuple[Path, bool]] = []
    built: tuple[SchemataBuild, SchemataPlan] | None = None
    try:
        with progress.reporting():
            if schema_cases:
                progress.working(0, "schemata build")
                try:
                    built = build_schemata(root, head, campaign, compiled, schema_cases, copy)
                except (OSError, ValueError, subprocess.CalledProcessError) as error:
                    print(f"adversarial: the schemata build failed: {error}", file=sys.stderr)
                progress.working(0, None)
                if built is None:
                    schema_cases = set()
                else:
                    outcomes.update(built[0].baseline(jobs, progress))

            def worktrees() -> list[tuple[Path, bool]]:
                if not checkouts:
                    checkouts.extend(disposable_checkouts(root, head, slots, base))
                return checkouts

            def cases_in(slot: int, checkout: Path, group: list[str]) -> None:
                progress.working(slot, f"cases of {campaign_runner(campaign, group[0])} "
                                       f"({len(group)})")
                outcomes.update(run_cases(checkout, campaign, set(group),
                                          build_environment(checkout), done=progress.case_group))

            first = case_groups(root, campaign, baseline - schema_cases)
            if first:
                _in_worktrees(root, head, worktrees(), first, cases_in, progress)
            runnable = []
            for mutation in [by_id[mid] for mid in sorted(mutations)]:
                if "generated" in mutation:
                    # A generated mutation runs against the selectors that pass unmutated.
                    passing = [c for c in mutation["caught_by"] if outcomes.get(c) == "passed"]
                    if passing:
                        runnable.append({**mutation, "caught_by": passing})
                    else:
                        reason = ("no test entered its site" if not mutation["caught_by"]
                                  else "no entering test passed unmutated")
                        print(f"adversarial: mutation {mutation['id']} not run: {reason}", file=sys.stderr)
                        results[mutation["id"]] = ("unexecuted", [])
                        progress.mutation_done()
                elif all(outcomes.get(case) == "passed" for case in mutation["caught_by"]):
                    runnable.append(mutation)
                else:
                    print(f"adversarial: mutation {mutation['id']} not run: a case that must catch "
                          "it did not pass unmutated", file=sys.stderr)
                    results[mutation["id"]] = ("unexecuted", [])
                    progress.mutation_done()
            schematized = [m for m in runnable if built and (m["id"] in built[1].sites or _is_collection(m))]
            textual = [m for m in runnable if m not in schematized]
            for mutation in [m for m in textual if "generated" in m]:
                # Generated mutations run only as schemata with the switch hit observed.
                print(f"adversarial: mutation {mutation['id']} not run: its schema was not built",
                      file=sys.stderr)
                results[mutation["id"]] = ("unexecuted", [])
                progress.mutation_done()
            textual = [m for m in textual if "generated" not in m]
            if built:
                refused = {mid: why for mid, why in built[1].refused.items() if mid in mutations}
                print(f"adversarial: {len(schematized)} mutation(s) run as schemata, {len(textual)} "
                      f"applied one by one", flush=True)
                for mid, why in sorted(refused.items()):
                    print(f"adversarial:   {mid} applied one by one: {why}", flush=True)
                if schematized:
                    results.update(built[0].mutants(schematized, built[1], jobs, progress))

            def mutants_in(slot: int, checkout: Path, group: list[dict]) -> None:
                for mutation in group:
                    progress.working(slot, mutation["id"])
                    if (_git_text(checkout, "rev-parse", "HEAD") != head
                            or _git_text(checkout, "status", "--porcelain", "--untracked-files=all")):
                        raise ValueError(f"{checkout} changed before mutation {mutation['id']}")
                    try:
                        verdict = _mutate(checkout, campaign, mutation, build_environment(checkout))
                    finally:
                        _restore_generated(checkout, head)
                        progress.mutation_done()
                    if (_git_text(checkout, "rev-parse", "HEAD") != head
                            or _git_text(checkout, "status", "--porcelain", "--untracked-files=all")):
                        raise ValueError(f"{checkout} changed after mutation {mutation['id']}")
                    results[mutation["id"]] = verdict

            if textual:
                _in_worktrees(root, head, worktrees(), mutation_groups(root, campaign, textual),
                              mutants_in, progress)
    finally:
        for path, created in checkouts:
            if created and not keep:
                formal_receipts.git(root, "worktree", "remove", "--force", str(path))
        if copy_created and not keep:
            shutil.rmtree(copy, ignore_errors=True)
    for case in baseline:
        outcomes.setdefault(case, "not run")
    for mid in mutations:
        results.setdefault(mid, ("unexecuted", []))
    if strengths is not None:
        for mid in mutations:
            strengths[mid] = execution_strength(
                campaign, by_id[mid], results[mid][1],
                bool(built) and (mid in built[1].sites or _is_collection(by_id[mid])))
    if (_git_text(root, "rev-parse", "HEAD") != head
            or _git_text(root, "status", "--porcelain", "--untracked-files=all")):
        raise ValueError("the source checkout changed during the campaign")
    return outcomes, results


# Mutant schemata. Every Rust mutation whose catchers use compiled Rust runners is
# compiled into one copy of the commit, guarded by a runtime switch: the body of the function the
# mutation edits becomes `if crate::__antecedent_mutant(ID) { MUTANT BODY } else { ORIGINAL BODY }`
# (one guard per mutation of that function), and each affected crate gains the switch, which reads
# ANTECEDENT_MUTANT once. The test binaries are built once; each mutant then runs only its catching
# cases with the switch set, and each case runs once with it unset. A function body is the unit,
# so any edit inside one schematizes (an expression, a statement, a match arm) and the mutant body
# is exactly the textual mutant's. The original body stays where it was, and the mutant bodies are
# written on the line of its opening brace, so the unmutated build keeps every line number. An
# edit outside a function body (a signature, a field, an attribute, a constant), in a `const fn`
# or a macro, or one the combined build does not compile, runs the textual way instead.

SCHEMATA_RUNNERS = frozenset({"rust", "facade", "kernel"})
SCHEMATA_SWITCH = "ANTECEDENT_MUTANT"
SCHEMATA_HIT = "ANTECEDENT_MUTANT_HIT"
_SWITCH_FN = "__antecedent_mutant"
SCHEMATA_HELPER = (
    "\n#[doc(hidden)] #[allow(dead_code)] #[inline] pub(crate) fn " + _SWITCH_FN + "(id: u64) -> bool "
    "{ static ACTIVE: ::std::sync::OnceLock<u64> = ::std::sync::OnceLock::new(); "
    "let active = *ACTIVE.get_or_init(|| ::std::env::var(\"" + SCHEMATA_SWITCH + "\").ok()"
    ".and_then(|v| v.parse().ok()).unwrap_or(0)) == id; "
    "if active { static HIT: ::std::sync::OnceLock<()> = ::std::sync::OnceLock::new(); "
    "HIT.get_or_init(|| { if let Some(path) = ::std::env::var_os(\"" + SCHEMATA_HIT + "\") { "
    "if let Ok(mut f) = ::std::fs::OpenOptions::new().create_new(true).write(true).open(path) { "
    "let _ = ::std::io::Write::write_all(&mut f, id.to_string().as_bytes()); } } }); } active }\n")
_RAW_STRING = re.compile(r'[bc]?r(#*)"')
_KEYWORDS = frozenset(["as", "break", "const", "continue", "crate", "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "type", "unsafe", "use", "where", "while", "async", "await", "dyn"])


class Token:
    __slots__ = ("text", "start", "end")

    def __init__(self, text: str, start: int, end: int):
        self.text, self.start, self.end = text, start, end


def lex(text: str) -> list[Token]:
    """Rust tokens (comments and whitespace dropped). Multi-character operators come out as
    single characters; `emit` keeps adjacent tokens adjacent, so they reassemble."""
    tokens: list[Token] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if text.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            if depth:
                raise ValueError("unterminated block comment")
            i = j
            continue
        start = i
        raw = _RAW_STRING.match(text, i)
        if raw:
            close = '"' + raw.group(1)
            j = text.find(close, raw.end())
            if j < 0:
                raise ValueError("unterminated raw string")
            i = j + len(close)
        elif c == '"' or (c in "bc" and text.startswith('"', i + 1)):
            j = i + (1 if c == '"' else 2)
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            if j >= n:
                raise ValueError("unterminated string")
            i = j + 1
        elif c == "'" or (c == "b" and text.startswith("'", i + 1)):
            j = i + (1 if c == "'" else 2)
            if j < n and text[j] == "\\":
                k = text.find("'", j + 2)
                if k < 0:
                    raise ValueError("unterminated character literal")
                i = k + 1
            elif j + 1 < n and text[j + 1] == "'":
                i = j + 2
            else:  # a lifetime or a label
                k = j
                while k < n and (text[k].isalnum() or text[k] == "_"):
                    k += 1
                i = k
        elif c.isdigit():
            j = i + 1
            while j < n:
                if text[j].isalnum() or text[j] == "_" or text[j] in "+-" and text[j - 1] in "eE" and not text[i:j].startswith(("0x", "0b", "0o")) or text[j] == "." and j + 1 < n and text[j + 1].isdigit():
                    j += 1
                else:
                    break
            i = j
        elif c.isalpha() or c == "_" or c.isidentifier():
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            i = j
        else:
            i += 1
        tokens.append(Token(text[start:i], start, i))
    return tokens


def _pairs(tokens: list[Token]) -> dict[int, int]:
    """Index of each opening bracket -> index of its closing one."""
    pairs: dict[int, int] = {}
    stack: list[int] = []
    for index, token in enumerate(tokens):
        if token.text in "([{":
            stack.append(index)
        elif token.text in ")]}":
            if not stack or "([{"[")]}".index(token.text)] != tokens[stack[-1]].text:
                raise ValueError(f"unbalanced {token.text!r} at offset {token.start}")
            pairs[stack.pop()] = index
    if stack:
        raise ValueError("unbalanced brackets")
    return pairs


def _is_ident(text: str) -> bool:
    return (text[:1].isalpha() or text[:1] == "_") and text not in _KEYWORDS


def _macro_spans(tokens: list[Token], pairs: dict[int, int]) -> list[tuple[int, int]]:
    """Token ranges inside a macro's input or a `macro_rules!` definition."""
    spans = []
    for i in range(len(tokens) - 2):
        name, bang = tokens[i], tokens[i + 1]
        if bang.text != "!" or name.end != bang.start or not _is_ident(name.text):
            continue
        j = i + 2
        if name.text == "macro_rules" and _is_ident(tokens[j].text):
            j += 1
        if j < len(tokens) and tokens[j].text in "([{" and j in pairs:
            spans.append((j, pairs[j]))
    return spans


def _functions(tokens: list[Token], pairs: dict[int, int]) -> list[tuple[int, int, str]]:
    """(opening brace, closing brace, reason it cannot carry a schema or "") of each function body."""
    macros = _macro_spans(tokens, pairs)
    out = []
    for i, token in enumerate(tokens):
        if token.text != "fn" or i + 1 >= len(tokens) or not _is_ident(tokens[i + 1].text):
            continue
        j = i + 2
        while j < len(tokens) and tokens[j].text not in "{;":
            j = pairs[j] + 1 if tokens[j].text in "([" else j + 1
        if j >= len(tokens) or tokens[j].text != "{":
            continue
        qualifiers = []
        k = i - 1
        while k >= 0 and tokens[k].text not in {";", "}", "{", "]"}:
            qualifiers.append(tokens[k].text)
            k -= 1
        reason = ""
        if "const" in qualifiers:
            reason = "the mutated function is a const fn"
        elif any(a < i < b for a, b in macros):
            reason = "the mutated function is inside a macro"
        elif tokens[j + 1].text == "#" and tokens[j + 2].text == "!":
            reason = "the mutated function body opens with an inner attribute"
        out.append((j, pairs[j], reason))
    return out


def one_line(literal: str) -> str:
    """A string literal of the same value on one line: a line continuation (backslash, newline and
    the whitespace after it) is dropped and a newline or carriage return in it is escaped. Raw
    strings and other tokens are returned unchanged."""
    if not (literal.startswith('"') or literal[:2] in ('b"', 'c"')):
        return literal
    if "\n" not in literal and "\r" not in literal:
        return literal
    out, i = [], 0
    while i < len(literal):
        c = literal[i]
        if c == "\\" and i + 1 < len(literal):
            if literal[i + 1] in "\r\n":
                i += 1
                while i < len(literal) and literal[i] in " \t\r\n":
                    i += 1
                continue
            out.append(literal[i:i + 2])
            i += 2
            continue
        out.append({"\n": "\\n", "\r": "\\r"}.get(c, c))
        i += 1
    return "".join(out)


def emit(text: str, tokens: list[Token]) -> str:
    """The tokens on one line: each run of whitespace and comments between two tokens becomes one
    space, tokens that touched still touch, and a string literal spanning lines is written on one
    line with the same value (`one_line`), so the program is unchanged."""
    pieces = []
    for index, token in enumerate(tokens):
        if index and tokens[index - 1].end != token.start:
            pieces.append(" ")
        pieces.append(one_line(text[token.start:token.end]))
    return "".join(pieces)


def schema_switch(mutation_id: str) -> int:
    """The mutation's nonzero switch value, stable when other mutations are added or removed."""
    return int(hashlib.sha256(mutation_id.encode("utf-8")).hexdigest()[:15], 16) or 1


def _guard(switch: int) -> str:
    return f"if crate::{_SWITCH_FN}({switch}) {{ "


Span = tuple[int, int]


def mutation_body(tokens, functions, mtokens):
    """Innermost function enclosing the actual changed tokens, ignoring anchor context."""
    a, b = [t.text for t in tokens], [t.text for t in mtokens]
    prefix = 0
    while prefix < min(len(a), len(b)) and a[prefix] == b[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(len(a), len(b)) - prefix and a[-1 - suffix] == b[-1 - suffix]:
        suffix += 1
    if prefix == len(a) == len(b):
        raise ValueError("the mutation changes no token")
    enclosing = [f for f in functions if f[0] < prefix and f[1] >= len(a) - suffix]
    if not enclosing:
        raise ValueError("the mutation is not inside a function body")
    return max(enclosing)


def mutated_function_span(text: str, old: str, new: str) -> Span:
    """Half-open character span including the original function's braces."""
    if not old or text.count(old) != 1:
        raise ValueError("expected one mutation anchor")
    tokens = lex(text)
    functions = _functions(tokens, _pairs(tokens))
    start, end, _ = mutation_body(tokens, functions, lex(text.replace(old, new, 1)))
    return tokens[start].start, tokens[end].end


def schematize(text: str, mutants: dict[str, str]) -> tuple[str, dict[str, tuple[Span, Span]], dict[str, str]]:
    """Rewrite `text` so each mutant (mutation id -> the whole file with that mutation applied)
    runs when its switch is set. Returns the rewritten text, per schematized mutation the UTF-8
    byte ranges of its mutant body and of its function's whole guarded chain, and per refused
    mutation the reason. Every schematized mutation is checked: resolving its switch gives the
    mutant token for token, and resolving none gives the original."""
    refused: dict[str, str] = {}
    try:
        tokens = lex(text)
        pairs = _pairs(tokens)
    except ValueError as error:
        return text, {}, dict.fromkeys(mutants, f"the file does not tokenize: {error}")
    functions = _functions(tokens, pairs)
    chosen: dict[str, tuple[int, int, list[Token], str]] = {}
    for mid, mutant in sorted(mutants.items()):
        try:
            mtokens = lex(mutant)
        except ValueError as error:
            refused[mid] = f"the mutant does not tokenize: {error}"
            continue
        try:
            inner = mutation_body(tokens, functions, mtokens)
        except ValueError as error:
            refused[mid] = str(error)
            continue
        if inner[2]:
            refused[mid] = inner[2]
            continue
        chosen[mid] = (inner[0], inner[1], mtokens, mutant)
    # A mutation in a function nested inside another mutated function is guarded at the outer one.
    outer = {(o, c) for o, c, _, _ in chosen.values()}
    bodies: dict[tuple[int, int], dict[str, str]] = {}
    for mid, (o, c, mtokens, mutant) in sorted(chosen.items()):
        oo, cc = min(((x, y) for x, y in outer if x <= o and y >= c), key=lambda r: r[0])
        mclose = cc + len(mtokens) - len(tokens)
        if mtokens[oo].text != "{" or mtokens[mclose].text != "}":
            refused[mid] = "the mutation does not keep the function body's braces"
            continue
        bodies.setdefault((oo, cc), {})[mid] = emit(mutant, mtokens[oo + 1:mclose])
    pieces: list[str] = []
    size = 0
    last = 0
    sites: dict[str, tuple[Span, Span]] = {}

    def put(piece: str) -> int:
        nonlocal size
        pieces.append(piece)
        size += len(piece.encode("utf-8"))
        return size

    for (o, c), group in sorted(bodies.items()):
        put(text[last:tokens[o].end])
        site_start = size
        spans = {}
        for index, (mid, body) in enumerate(sorted(group.items())):
            start = put((" " if index == 0 else " else ") + _guard(schema_switch(mid)))
            spans[mid] = (start, put(body))
            put(" }")
        put(" else {")
        put(text[tokens[o].end:tokens[c].start])
        site_end = put("}")
        for mid, span in spans.items():
            sites[mid] = (span, (site_start, site_end))
        last = tokens[c].start
    put(text[last:])
    rewritten = "".join(pieces)
    # The check: each switch reproduces its mutant, and no switch the original.
    wrong = [mid for mid in sites if _token_texts(resolve_schemata(rewritten, schema_switch(mid)))
             != _token_texts(mutants[mid])]
    if _token_texts(resolve_schemata(rewritten, 0)) != _token_texts(text):
        wrong = list(sites)
    if wrong:
        for mid in wrong:
            refused[mid] = "the schema does not reproduce the mutant"
        rest = {mid: mutants[mid] for mid in sites if mid not in wrong}
        rewritten, sites, more = schematize(text, rest) if rest else (text, {}, {})
        refused.update(more)
    return rewritten, sites, refused


def _token_texts(text: str) -> list[str]:
    """The token stream, each string literal by its one-line spelling (same value)."""
    return [one_line(token.text) for token in lex(text)]


def resolve_schemata(text: str, switch: int) -> str:
    """The source a schematized file behaves as with the switch at `switch` (0: unset): each
    guarded chain is replaced by the body it selects. The switch function itself is removed."""
    text = text.replace(SCHEMATA_HELPER, "")
    tokens = lex(text)
    pairs = _pairs(tokens)

    def guard(i: int) -> bool:
        return (i + 8 < len(tokens) and [t.text for t in tokens[i:i + 6]]
                == ["if", "crate", ":", ":", _SWITCH_FN, "("] and tokens[i + 7].text == ")"
                and tokens[i + 8].text == "{")

    pieces, last, i = [], 0, 0
    while i < len(tokens):
        if not guard(i):
            i += 1
            continue
        start, selected = i, None
        while True:
            body = i + 8
            if selected is None and int(tokens[i + 6].text) == switch:
                selected = body
            i = pairs[body] + 1
            if tokens[i].text != "else":
                raise ValueError("a guarded chain ends without the original body")
            if guard(i + 1):
                i += 1
                continue
            if selected is None:
                selected = i + 1
            i = pairs[i + 1] + 1
            break
        pieces += [text[last:tokens[start].start], text[tokens[selected].end:tokens[pairs[selected]].start]]
        last = tokens[i - 1].end
    pieces.append(text[last:])
    return "".join(pieces)


def crate_root(path: str) -> str | None:
    """The library root of the crate a `crates/<name>/src/` file belongs to."""
    parts = Path(path).parts
    if len(parts) > 3 and parts[0] == "crates" and parts[2] == "src" and parts[3] != "bin":
        return "/".join(parts[:3]) + "/lib.rs"
    return None


def source_reading_cases(root: Path, campaign: dict) -> set[str]:
    """Cases declared in a file that reads sources under CARGO_MANIFEST_DIR at run time. A textual
    mutant shows them the mutated text; the schemata copy shows the commit's, so a mutation such a
    case must catch is applied the textual way."""
    out = set()
    for case in campaign["cases"]:
        if case["runner"] not in SCHEMATA_RUNNERS:
            continue
        for path in _case_sources(root, case):
            text = path.read_text(encoding="utf-8")
            if "CARGO_MANIFEST_DIR" in text and re.search(r"read_to_string|read_dir|fs::read\b", text):
                out.add(case["id"])
    return out


def _included_sources(root: Path) -> set[str]:
    """Files some Rust source embeds as text or bytes (`include_str!`, `include_bytes!`): a schema
    there would change the embedded text, so those files are not schematized."""
    scan = subprocess.run(["git", "grep", "-n", "-E", r"include_(str|bytes)!\(", "--", "*.rs"], cwd=root,
                           capture_output=True, text=True)
    # Git grep reports one for a successful scan with no matches. A missing
    # index or other failure must not make embedded sources look switchable.
    if scan.returncode not in (0, 1):
        raise ValueError(f"cannot check embedded Rust sources: {scan.stderr.strip()}")
    found = scan.stdout
    out = set()
    for line in found.splitlines():
        name = line.split(":", 1)[0]
        for target in re.findall(r'include_(?:str|bytes)!\(\s*"([^"]+)"', line):
            path = os.path.normpath(os.path.join(os.path.dirname(name), target))
            out.add(Path(path).as_posix())
    return out


class SchemataPlan:
    """The rewritten files (helpers included), per schematized mutation its file, switch, body and
    chain byte ranges, and per refused mutation the reason."""

    def __init__(self, root: Path, mutations: list[dict], excluded: dict[str, str] | None = None,
                 head: str | None = None, campaign: dict | None = None):
        def read(name: str) -> str:
            if head is None:
                return (root / name).read_text(encoding="utf-8")
            return formal_receipts.git(root, "show", f"{head}:{name}").decode("utf-8")

        self.files: dict[str, str] = {}
        self.sites: dict[str, tuple[str, int, tuple[int, int], tuple[int, int]]] = {}
        self.refused: dict[str, str] = dict(excluded or {})
        switches = Counter(schema_switch(mutation["id"]) for mutation in mutations)
        by_file: dict[str, list[dict]] = {}
        included = _included_sources(root)
        readers = source_reading_cases(root, campaign) if campaign else set()
        for mutation in mutations:
            if mutation["id"] in self.refused:
                continue
            if switches[schema_switch(mutation["id"])] != 1:
                self.refused[mutation["id"]] = "the mutant switch collides with another mutation"
                continue
            if readers & set(mutation["caught_by"]):
                self.refused[mutation["id"]] = ("a catching case reads the crate's sources at run time, "
                                                "where the schemata copy shows the commit's text")
                continue
            if mutation["file"] in included:
                self.refused[mutation["id"]] = "the mutated file is compiled in as text (include_str!)"
                continue
            if crate_root(mutation["file"]) is None or not (root / crate_root(mutation["file"])).is_file():
                self.refused[mutation["id"]] = "the mutated file is not in a library crate"
                continue
            by_file.setdefault(mutation["file"], []).append(mutation)
        for name, group in sorted(by_file.items()):
            text = read(name)
            mutants = {}
            for mutation in group:
                if text.count(mutation["old"]) != 1:
                    self.refused[mutation["id"]] = "the text to mutate does not occur exactly once"
                else:
                    mutants[mutation["id"]] = text.replace(mutation["old"], mutation["new"], 1)
            rewritten, sites, refused = schematize(text, mutants)
            self.refused.update(refused)
            if sites:
                self.files[name] = rewritten
                for mid, (body, chain) in sites.items():
                    self.sites[mid] = (name, schema_switch(mid), body, chain)
        for lib in sorted({crate_root(site[0]) for site in self.sites.values()}):
            self.files[lib] = (self.files.get(lib) or read(lib)) + SCHEMATA_HELPER

    def attribute(self, path: str, start: int, end: int) -> set[str]:
        """The mutations a compiler error at bytes [start, end) of `path` belongs to: the mutant
        body it lies in, else every mutation of the guarded chain it lies in."""
        sites = [(mid, site) for mid, site in self.sites.items() if site[0] == path]
        bodies = {mid for mid, site in sites if site[2][0] <= start and end <= site[2][1]}
        if bodies:
            return bodies
        return {mid for mid, site in sites if site[3][0] <= start and end <= site[3][1]}

    def attribute_error(self, spans: list[tuple[str, int, int]]) -> set[str]:
        """The mutations an error belongs to: those its primary span lies in, else any span."""
        for chosen in (spans[:1], spans):
            owners = set().union(*(self.attribute(*span) for span in chosen)) if chosen else set()
            if owners:
                return owners
        return set()


def sync_copy(root: Path, head: str, copy: Path, overrides: dict[str, str]) -> int:
    """Make `copy` hold the tracked files of `head`, with `overrides` (path -> text) in place of
    theirs. Only files whose content differs from the last sync are written, so the copy's
    incremental build stays warm. Returns the number of files written."""
    manifest_path = copy / ".schemata-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    shown_path = copy / SHOWN
    if shown_path.is_file():
        # Put back the schemata `show_originals` swapped out after the last build, with the times
        # they were built at, so the build sees them unchanged.
        for path, (key, mtime) in json.loads(shown_path.read_text(encoding="utf-8")).items():
            if path in overrides and manifest.get(path) == key == _schema_key(overrides[path]):
                (copy / path).write_text(overrides[path], encoding="utf-8")
                os.utime(copy / path, ns=(mtime, mtime))
            else:
                manifest[path] = "shown"  # the commit's text: rewritten below if it should differ
        shown_path.unlink()
    listing = subprocess.run(["git", "ls-tree", "-r", "-z", "--full-tree", head], cwd=root,
                             check=True, capture_output=True).stdout.decode("utf-8")
    desired: dict[str, str] = {}
    blobs: dict[str, tuple[str, str]] = {}
    for entry in filter(None, listing.split("\0")):
        meta, path = entry.split("\t", 1)
        mode, kind, sha = meta.split()
        if kind != "blob":
            continue
        if path in overrides:
            desired[path] = _schema_key(overrides[path])
        else:
            desired[path] = f"{mode}:{sha}"
            blobs[path] = (mode, sha)
    stale = [path for path, key in desired.items() if manifest.get(path) != key or not (copy / path).exists()]
    for path in set(manifest) - set(desired):
        (copy / path).unlink(missing_ok=True)
    wanted = [path for path in stale if path in blobs]
    if wanted:
        batch = subprocess.run(["git", "cat-file", "--batch"], cwd=root, check=True, capture_output=True,
                               input="".join(blobs[path][1] + "\n" for path in wanted).encode()).stdout
        offset = 0
        for path in wanted:
            header_end = batch.index(b"\n", offset)
            size = int(batch[offset:header_end].split()[2])
            data = batch[header_end + 1:header_end + 1 + size]
            offset = header_end + 2 + size
            target = copy / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() or target.exists():
                target.unlink()
            if blobs[path][0] == "120000":
                target.symlink_to(data.decode("utf-8"))
            else:
                target.write_bytes(data)
                if blobs[path][0] == "100755":
                    target.chmod(0o755)
    for path in stale:
        if path in overrides:
            (copy / path).parent.mkdir(parents=True, exist_ok=True)
            (copy / path).write_text(overrides[path], encoding="utf-8")
    manifest_path.write_text(json.dumps(desired, sort_keys=True), encoding="utf-8")
    return len(stale)


SHOWN = ".schemata-shown.json"


def _schema_key(text: str) -> str:
    return "schema:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def show_originals(root: Path, head: str, copy: Path, overrides: dict[str, str]) -> None:
    """After the build, put the commit's own text back in place of each schematized file: the
    binaries are already built, and tests that read the crate's sources at run time (through
    CARGO_MANIFEST_DIR) must read the commit, not the schemata. The next `sync_copy` restores
    the schemata with their build times, so nothing is rebuilt."""
    shown = {}
    for path in sorted(overrides):
        target = copy / path
        shown[path] = (_schema_key(overrides[path]), target.stat().st_mtime_ns)
        target.write_bytes(formal_receipts.git(root, "show", f"{head}:{path}"))
    (copy / SHOWN).write_text(json.dumps(shown, indent=1), encoding="utf-8")


def default_jobs() -> int:
    """Mutant runs at once: most of the cores, leaving two."""
    return max(1, min(8, (os.cpu_count() or 4) - 2))


class SchemataBuild:
    """The schemata copy of `head` and its test binaries, built once; runs cases with a switch."""

    def __init__(self, root: Path, campaign: dict, copy: Path, cases: set[str]):
        self.root, self.campaign, self.copy = root, campaign, copy
        self.cases = {case["id"]: case for case in campaign["cases"] if case["id"] in cases}
        self.env = {"CARGO_TARGET_DIR": str(copy / "target"), "CARGO_INCREMENTAL": "1"}
        self.executables: dict[str, list[tuple[Path, Path]]] = {}
        self.seconds: dict[str, float] = {}
        self.compiled: dict[str, str] = {}

    def commands(self) -> list[tuple[str, list[str], Path]]:
        runners = self.campaign["runners"]
        out = []
        stems = sorted({stem for case in self.cases.values() if case["runner"] == "rust"
                        for stem in _binaries(self.root, case)})
        if stems:
            spec = runners["rust"]
            out.append(("rust", spec["command"] + [arg for stem in stems for arg in ("--test", stem)]
                        + ["--no-run", "--message-format=json"], self.copy / spec["directory"]))
        if any(case["runner"] == "facade" for case in self.cases.values()):
            spec = runners["facade"]
            out.append(("facade", spec["command"] + ["--no-run", "--message-format=json"],
                        self.copy / spec["directory"]))
        targets = sorted({(*_kernel_target(self.root, case)[:2], tuple(_kernel_features(self.root, case)))
                          for case in self.cases.values() if case["runner"] == "kernel"},
                         key=lambda item: (item[0], item[1] or "", item[2]))
        lib_features = {features for _, target, features in targets if target is None}
        for features in sorted(lib_features):
            spec = runners["kernel"]
            packages = sorted({package for package, target, args in targets
                               if target is None and args == features})
            select = [arg for package in packages for arg in ("-p", package)]
            out.append(("kernel", spec["command"] + select + ["--lib", *features, "--no-run", "--message-format=json"],
                        self.copy / spec["directory"]))
        for package, target, features in targets:
            if target is not None:
                spec = runners["kernel"]
                out.append(("kernel", spec["command"] + ["-p", package, "--test", target, *features,
                            "--no-run", "--message-format=json"], self.copy / spec["directory"]))
        return out

    def build(self) -> list[tuple[list[tuple[str, int, int]], str]]:
        """Build every test binary the cases run in; returns the compiler errors, each as its
        spans (path relative to the copy, byte start, byte end; primary first) and its first
        line. Empty when it built."""
        errors: list[tuple[list[tuple[str, int, int]], str]] = []
        self.executables = {}
        for runner, command, directory in self.commands():
            began = time.monotonic()
            proc = subprocess.run(command, cwd=directory, env=_environment(self.env),
                                  capture_output=True, text=True)
            print(f"adversarial: schemata build of the {runner} runner's binaries: "
                  f"{time.monotonic() - began:.0f} s", flush=True)
            found = []
            for line in proc.stdout.splitlines():
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if message.get("reason") == "compiler-artifact" and message.get("executable"):
                    package = Path(message["manifest_path"]).parent
                    target = message["target"]
                    if runner == "rust":
                        if package != directory.resolve() or "test" not in target["kind"]:
                            continue
                        key = f"rust:{target['name']}"
                    elif runner == "facade":
                        if package != (self.copy / "crates/antecedent").resolve():
                            continue
                        if "test" in target["kind"]:
                            key = f"facade:test:{target['name']}"
                        elif "lib" in target["kind"] and message.get("profile", {}).get("test"):
                            key = "facade:lib"
                        else:
                            continue
                    if runner == "kernel":
                        name = load_toml(package / "Cargo.toml")["package"]["name"]
                        target = message["target"]
                        if not {"lib", "test"}.intersection(target["kind"]):
                            continue
                        suffix = "test:" + target["name"] if "test" in target["kind"] else "lib"
                        key = f"kernel:{name}:{suffix}"
                    self.executables.setdefault(key, []).append((package, Path(message["executable"])))
                elif (message.get("reason") == "compiler-message"
                      and message["message"].get("level") == "error"):
                    package = Path(message.get("manifest_path", directory)).parent
                    text = (message["message"].get("rendered") or message["message"].get("message")
                            or "error").strip().splitlines()
                    found.append((self._spans(message["message"], (directory, package)), text[0]))
            if proc.returncode != 0:
                if not found:
                    raise ValueError(f"the schemata build of the {runner} runner failed:\n"
                                     f"{proc.stderr[-3000:]}")
                errors += found
        return errors

    def _spans(self, message: dict, bases: tuple[Path, ...]) -> list[tuple[str, int, int]]:
        """The message's spans inside the copy, primary spans first, then macro call sites and
        the spans of its notes."""
        spans = sorted(message.get("spans") or [], key=lambda span: not span.get("is_primary"))
        out = []
        while spans:
            span = spans.pop(0)
            path = Path(span["file_name"])
            for base in bases:
                candidate = path if path.is_absolute() else base / path
                try:
                    relative = candidate.resolve().relative_to(self.copy.resolve()).as_posix()
                except ValueError:
                    continue
                if (self.copy / relative).is_file():
                    out.append((relative, span["byte_start"], span["byte_end"]))
                    break
            if span.get("expansion"):
                spans.append(span["expansion"]["span"])
        for child in message.get("children") or []:
            out += self._spans(child, bases)
        return out

    def _invoke(self, exe: Path, package: Path, names: list[str], switch: int | str,
                timeout: float, require_hit: bool = False) -> tuple[str, int]:
        if not require_hit:
            return self._invoke_binary(exe, package, names, switch, timeout, None)
        with tempfile.TemporaryDirectory(prefix="adversarial-mutant-hit-") as temporary:
            return self._invoke_binary(exe, package, names, switch, timeout, Path(temporary) / "hit")

    @staticmethod
    def _invoke_binary(exe: Path, package: Path, names: list[str], switch: int | str,
                       timeout: float, hit_path: Path | None) -> tuple[str, int]:
        """`switch` is a schema's number, or a collection mutant's `location:operator` text."""
        env = _environment({"CARGO_MANIFEST_DIR": str(package)})
        env.pop(SCHEMATA_SWITCH, None)
        if isinstance(switch, str):
            env[COLLECTION_MUTANT_ENV] = switch
        elif switch:
            env[SCHEMATA_SWITCH] = str(switch)
        if hit_path is not None:
            env[SCHEMATA_HIT] = str(hit_path)
        try:
            proc = subprocess.Popen([str(exe), *names], cwd=package, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, start_new_session=True)
        except OSError as error:
            return f"could not start {exe}: {error}", -1
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return f"timed out after {timeout:.0f} s", -1
        if hit_path is not None:
            try:
                hit = hit_path.read_text(encoding="ascii")
            except (OSError, UnicodeError):
                hit = ""
            if not switch or hit != str(switch):
                return "mutant guard was not observed for this invocation", -1
        return stdout + stderr, proc.returncode

    def run(self, case_ids: list[str], switch: int | str = 0, timeout: float = 3600.0) -> dict[str, str]:
        """passed / failed / not run per case, as the runner's own command reports them."""
        outcomes: dict[str, str] = {}
        for cid in case_ids:
            case = self.cases[cid]
            runner = case["runner"]
            if runner == "rust":
                paths = _case_files(self.root, runner, case["test"])
                if len(paths) != 1:
                    outcomes[cid] = "not run"
                    continue
                key, prefix = "rust:" + paths[0].stem, ""
            elif runner == "facade":
                try:
                    target, prefix = _facade_target(self.root, case)
                except ValueError:
                    outcomes[cid] = "not run"
                    continue
                key = "facade:" + ("test:" + target if target else "lib")
            elif runner == "kernel":
                key = "kernel:" + _binaries(self.root, case)[0]
                prefix = _kernel_target(self.root, case)[2]
            else:
                outcomes[cid] = "not run"
                continue
            executables = self.executables.get(key, [])
            if len(executables) != 1:
                outcomes[cid] = "not run"
                continue
            package, exe = executables[0]
            # Resolve the full libtest name from the selected binary, including
            # proptest-generated tests and suite module prefixes.
            try:
                listing = subprocess.run([str(exe), "--list"], cwd=package,
                    env=_environment({"CARGO_MANIFEST_DIR": str(package)}),
                    capture_output=True, text=True, timeout=timeout)
            except (OSError, subprocess.TimeoutExpired):
                outcomes[cid] = "not run"
                continue
            names = [line[:-6] for line in listing.stdout.splitlines() if line.endswith(": test")]
            if listing.returncode:
                outcomes[cid] = "not run"
                continue
            from site_execution import select
            try:
                source, = _case_sources(self.root, case)
                full = select(names, prefix, case["test"], str(source))
            except (ValueError, KeyError):
                outcomes[cid] = "not run"
                continue
            output, code = self._invoke(exe, package, [full, "--exact"], switch, timeout,
                                        require_hit=bool(switch))
            reports = re.findall(r"^test (\S+) \.\.\. (ok|FAILED|ignored)\b", output, re.M)
            if len(reports) != 1 or reports[0][0] != full:
                outcomes[cid] = "not run"
                continue
            marker = (None if case.get("generated") else case["assertion"]) if runner == "kernel" else ""
            found = _outcomes(runner, output, code, [case["test"]], marker=marker,
                              prefix=prefix, kernel_root=self.root, compiled=self.compiled,
                              source=source if case.get("generated") else None)
            outcomes[cid] = found[case["test"]]
        return outcomes

    def baseline(self, jobs: int, progress: Progress, first_slot: int = 0) -> dict[str, str]:
        """Each case once with the switch unset, a test binary per job."""
        units: list[list[str]] = []
        by_binary: dict[tuple, list[str]] = {}
        for cid, case in self.cases.items():
            by_binary.setdefault((case["runner"], _binaries(self.root, case)), []).append(cid)
        units = sorted(by_binary.values(), key=lambda unit: (-len(unit), unit[0]))
        outcomes: dict[str, str] = {}
        slots: queue.Queue = queue.Queue()
        for slot in range(first_slot, first_slot + jobs):
            slots.put(slot)

        def one(unit: list[str]) -> None:
            slot = slots.get()
            progress.working(slot, f"unmutated cases ({len(unit)})")
            began = time.monotonic()
            try:
                outcomes.update(self.run(unit))
            finally:
                for cid in unit:
                    self.seconds[cid] = time.monotonic() - began
                progress.case_group(unit)
                progress.working(slot, None)
                slots.put(slot)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(one, units))
        return outcomes

    def mutants(self, mutations: list[dict], plan: SchemataPlan, jobs: int, progress: Progress,
                first_slot: int = 0) -> dict[str, tuple[str, list[str]]]:
        """Each mutation's catching cases with its switch set, `jobs` at once. A run longer than
        ten times the unmutated cases (at least five minutes) is stopped: its cases did not run."""
        results: dict[str, tuple[str, list[str]]] = {}
        slots: queue.Queue = queue.Queue()
        for slot in range(first_slot, first_slot + jobs):
            slots.put(slot)

        def one(mutation: dict) -> None:
            slot = slots.get()
            progress.working(slot, mutation["id"])
            try:
                cases = list(mutation["caught_by"])
                timeout = max(300.0, 10 * sum(self.seconds.get(cid, 30.0) for cid in cases))
                switch = (plan.sites[mutation["id"]][1] if mutation["id"] in plan.sites
                          else collection_switch(mutation))
                found = self.run(cases, switch, timeout)
                outcome = {case: found.get(case, "not run") for case in cases}
                results[mutation["id"]] = (_generated_verdict(outcome) if "generated" in mutation
                                           else _verdict(outcome, required_markers(self.campaign, mutation)))
            finally:
                progress.mutation_done()
                progress.working(slot, None)
                slots.put(slot)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(one, mutations))
        return results


def required_markers(campaign: dict, mutation: dict) -> set[str]:
    """Every explicit property marker on a catching case must be observed."""
    return {case["id"] for case in campaign["cases"]
            if case["id"] in mutation["caught_by"] and case.get("assertion")}


def valid_detection(campaign: dict, mutation: dict, actual: object) -> bool:
    """Check that the reported catchers satisfy this mutation's property requirements."""
    return (isinstance(actual, list) and bool(actual)
            and all(isinstance(case, str) for case in actual)
            and len(actual) == len(set(actual))
            and required_markers(campaign, mutation) <= set(actual) <= set(mutation["caught_by"]))


def _verdict(results: dict[str, str], required: set[str] | None = None) -> tuple[str, list[str]]:
    if not results or any(v not in {"passed", "failed"} for v in results.values()):
        return "unexecuted", []
    if required:
        if not required.issubset(results):
            return "unexecuted", []
        if any(results[case] != "failed" for case in required):
            return "undetected", []
    if any(v == "failed" for v in results.values()):
        return "detected", sorted(case for case, verdict in results.items() if verdict == "failed")
    return "undetected", []


def _generated_verdict(results: dict[str, str]) -> tuple[str, list[str]]:
    """A generated mutation has many entering tests and no marker: it is detected when any of them
    failed at an assertion, undetected when all passed, inconclusive when some did not run and none
    failed."""
    if not results:
        return "unexecuted", []
    failed = sorted(case for case, verdict in results.items() if verdict == "failed")
    if failed:
        return "detected", failed
    if any(verdict != "passed" for verdict in results.values()):
        return "inconclusive", []
    return "undetected", []


def build_schemata(root: Path, head: str, campaign: dict, mutations: list[dict], cases: set[str],
                   copy: Path, rounds: int = 8,
                   say: Callable[[str], None] = print) -> tuple[SchemataBuild, SchemataPlan] | None:
    """Sync the copy to `head` with every schematizable mutation in place and build the test
    binaries of `cases`. A mutation whose schema does not compile is excluded and the build
    repeated (incrementally); `None` when an error cannot be attributed to a mutation."""
    if copy.exists() and any(copy.iterdir()) and not (copy / ".schemata-manifest.json").is_file():
        raise ValueError(f"{copy} exists and is not a schemata copy")
    copy.mkdir(parents=True, exist_ok=True)
    # A schema that did not compile stays excluded while its file and its edit are unchanged, so a
    # later run does not rediscover it with another build.
    remembered_path = copy / ".schemata-excluded.json"
    remembered = json.loads(remembered_path.read_text(encoding="utf-8")) if remembered_path.is_file() else {}
    keys = {}
    for mutation in mutations:
        try:
            text = formal_receipts.git(root, "show", f"{head}:{mutation['file']}")
        except subprocess.CalledProcessError:
            continue
        keys[mutation["id"]] = hashlib.sha256(
            text + b"\0" + mutation["old"].encode() + b"\0" + mutation["new"].encode()).hexdigest()
    excluded = {mid: entry["reason"] for mid, entry in remembered.items()
                if keys.get(mid) == entry.get("key")}
    build = SchemataBuild(root, campaign, copy, cases)

    def remember() -> None:
        remembered_path.write_text(json.dumps(
            {mid: {"key": keys.get(mid), "reason": why} for mid, why in sorted(excluded.items())},
            indent=1), encoding="utf-8")

    for number in range(1, rounds + 1):
        plan = SchemataPlan(root, mutations, excluded, head, campaign)
        written = sync_copy(root, head, copy, plan.files)
        say(f"adversarial: schemata build {number}: {len(plan.sites)} mutation(s) in "
            f"{len(plan.files)} file(s); {written} file(s) written")
        began = time.monotonic()
        build.compiled = plan.files
        errors = build.build()
        say(f"adversarial: schemata build {number} took {time.monotonic() - began:.0f} s; "
            f"{len(errors)} error span(s)")
        if not errors:
            remember()
            show_originals(root, head, copy, plan.files)
            return build, plan
        unattributed, added = [], 0
        for spans, message in errors:
            owners = plan.attribute_error(spans)
            if not owners:
                where = ", ".join(f"{path}@{start}" for path, start, _ in spans[:2]) or "?"
                unattributed.append(f"{where}: {message}")
            for mid in owners - set(excluded):
                excluded[mid] = f"its schema does not compile: {message}"
                added += 1
        if not added:
            say("adversarial: the schemata build failed outside any schema: " + "; ".join(unattributed[:5]))
            return None
        remember()
        say(f"adversarial: {added} schema(s) excluded; rebuilding")
    say(f"adversarial: the schemata build still failed after {rounds} rounds")
    return None


def campaign_runner(campaign: dict, case_id: str) -> str:
    return next(case["runner"] for case in campaign["cases"] if case["id"] == case_id)


def _in_worktrees(root: Path, head: str, checkouts: list[tuple[Path, bool]], groups: list,
                  run: Callable[[int, Path, list], None], progress: Progress) -> None:
    """Run `groups` (largest first) across the worktrees, each worktree taking the next group when
    it finishes one. A worktree that fails stops; the others take its remaining groups."""
    if not groups:
        return
    pending: queue.Queue = queue.Queue()
    for group in groups:
        pending.put(group)

    def work(slot: int, path: Path) -> None:
        with disposable_source(root, path) as (checkout, _head):
            try:
                while True:
                    try:
                        group = pending.get_nowait()
                    except queue.Empty:
                        break
                    run(slot, checkout, group)
            finally:
                progress.working(slot, None)

    with ThreadPoolExecutor(max_workers=len(checkouts)) as pool:
        futures = [pool.submit(work, slot, path) for slot, (path, _) in enumerate(checkouts)]
        for future in futures:
            try:
                future.result()
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                print(f"adversarial: a disposable worktree stopped: {error}", file=sys.stderr)


def _run(root: Path, mutations: bool, runners: set[str] | None) -> int:
    campaign = load(root)
    errors = validate(root, campaign)
    unknown = (runners or set()) - set(campaign["runners"])
    if unknown:
        errors.append(f"unknown runner(s) {sorted(unknown)}")
    if mutations and runners:
        errors.append("--mutations runs every runner a mutation names; it takes no --runners")
    if errors:
        for error in errors:
            print(f"adversarial: {error}", file=sys.stderr)
        return 1
    selected = None if runners is None else {c["id"] for c in campaign["cases"] if c["runner"] in runners}
    if selected is not None:
        campaign = {**campaign, "cases": [c for c in campaign["cases"] if c["id"] in selected]}
    outcomes = run_cases(root, campaign)
    bad = {k: v for k, v in outcomes.items() if v != "passed"}
    for case in campaign["cases"]:
        print(f"  {outcomes[case['id']]:8} {case['kind']:10} {case['id']}")
    if bad:
        print(f"adversarial: {len(bad)} required case(s) did not pass: {sorted(bad)}", file=sys.stderr)
        return 1
    if not mutations:
        print(f"adversarial: {len(outcomes)} cases passed")
        return 0
    report: dict[str, str] = {}
    for mutation in campaign["mutations"]:
        report[mutation["id"]], _ = _mutate(root, campaign, mutation)
    for mid, status in report.items():
        print(f"  {status:10} {mid}")
    failing = {k: v for k, v in report.items() if v != "detected"}
    if failing:
        print(f"adversarial: mutations not detected: {failing}", file=sys.stderr)
        return 1
    print(f"adversarial: {len(outcomes)} cases passed; {len(report)} mutations detected")
    return 0


def schemata_report(root: Path, build: bool = False, sample: int = 0, base: Path | None = None,
                    keep: bool = False, jobs: int | None = None, kernel_only: bool = False) -> int:
    """Which mutations schematize, and with `build`, build the schemata copy of HEAD, then run
    `sample` schematized mutations (spread over the campaign) and their cases unmutated, timing
    each step. Kernel-only mode requires all exclusively kernel-caught mutations.
    Records nothing. The copy is removed afterwards unless `keep`."""
    if sample < 0 or (kernel_only and sample):
        raise ValueError("use a nonnegative sample or the complete kernel selection")
    if build and _git_text(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("schemata builds require a clean source checkout")
    campaign = load(root)
    if problems := validate(root, campaign):
        raise ValueError("; ".join(problems))
    runner_of = {case["id"]: case["runner"] for case in campaign["cases"]}
    eligible = [m for m in campaign["mutations"]
                if all(runner_of[c] in SCHEMATA_RUNNERS for c in m["caught_by"])]
    if kernel_only:
        eligible = [m for m in eligible if all(runner_of[c] == "kernel" for c in m["caught_by"])]
        if not eligible:
            raise ValueError("no kernel mutations found")
    began = time.monotonic()
    plan = SchemataPlan(root, eligible, campaign=campaign)
    print(f"adversarial: {len(campaign['mutations'])} mutation(s); {len(eligible)} caught only by the "
          f"selected Rust runners; {len(plan.sites)} schematize in {len(plan.files)} file(s) "
          f"({time.monotonic() - began:.1f} s); applied one by one: "
          f"{len(eligible) - len(plan.sites)}")
    for mid, why in sorted(plan.refused.items()):
        print(f"  {mid}: {why}")
    if not build:
        return 0
    head = _git_text(root, "rev-parse", "HEAD")  # the build reads the commit, not the checkout
    copy = ((base or root.resolve().parent) / f"{root.resolve().name}-schemata").resolve()
    created = not copy.exists()
    cases = {c for m in eligible for c in m["caught_by"]}
    try:
        began = time.monotonic()
        built = build_schemata(root, head, campaign, eligible, cases, copy)
        if built is None:
            return 1
        build_seconds = time.monotonic() - began
        schema, final = built
        print(f"adversarial: schemata built in {build_seconds:.0f} s; {len(final.sites)} schematized, "
              f"{len(final.refused)} applied one by one")
        for mid, why in sorted(final.refused.items()):
            if mid not in plan.refused:
                print(f"  {mid}: {why}")
        chosen = [m for m in eligible if m["id"] in final.sites]
        if not kernel_only:
            chosen = chosen[::max(1, len(chosen) // sample)][:sample] if sample else []
        if not chosen:
            return int(kernel_only or bool(sample))
        failed = kernel_only and len(chosen) != len(eligible)
        schema.cases = {cid: case for cid, case in schema.cases.items()
                        if cid in {c for m in chosen for c in m["caught_by"]}}
        progress = Progress(len(schema.cases), len(chosen), jobs or default_jobs(), 60.0)
        with progress.reporting():
            began = time.monotonic()
            unmutated = schema.baseline(jobs or default_jobs(), progress)
            print(f"adversarial: {len(unmutated)} case(s) unmutated in {time.monotonic() - began:.0f} s: "
                  f"{dict(sorted(Counter(unmutated.values()).items()))}")
            for mutation in chosen:
                if any(unmutated.get(c) != "passed" for c in mutation["caught_by"]):
                    failed = True
                    print(f"  not run    {mutation['id']} (a catching case did not pass unmutated)")
                    continue
                began = time.monotonic()
                verdict = schema.mutants([mutation], final, 1, progress)[mutation["id"]]
                failed |= (verdict[0] != "detected" or not verdict[1]
                           or not set(verdict[1]).issubset(mutation["caught_by"]))
                print(f"  {verdict[0]:10} {mutation['id']} ({time.monotonic() - began:.1f} s; "
                      f"{', '.join(runner_of[c] for c in mutation['caught_by'])})", flush=True)
        if head != _git_text(root, "rev-parse", "HEAD") or _git_text(root, "status", "--porcelain"):
            raise ValueError("source changed during the schemata run")
        return int(failed)
    finally:
        if created and not keep:
            shutil.rmtree(copy, ignore_errors=True)


def errors(root: Path = REPO_ROOT) -> list[str]:
    """The campaign declaration's problems: unknown cases, mutations that do not apply."""
    return validate(root, load(root))


def _python_cases(root, spec, cases, env, done=None):
    """Run each Python case with its own selection and fresh JUnit report."""
    outcomes = {}
    for case in cases:
        single = {**spec, "command": [*spec["command"], "-k", case["test"]]}
        outcomes.update(_run_group(root, "python", single, [case], env))
        if done:
            done([case["id"]])
    return outcomes


def _development_extension(root: Path, python: Path, env: dict[str, str]) -> bool:
    """Verify both the loaded native binary's checkout and its build flavor."""
    check = [str(python), "-c", (
        "import pathlib, antecedent, antecedent._native as native; "
        "raise SystemExit(0 if antecedent.build_flavor() == 'development' and "
        f"pathlib.Path(native.__file__).resolve().parent == pathlib.Path({str(root / 'python' / 'antecedent')!r}).resolve() else 1)"
    )]
    return setup(check, root / "python", env)


def python_dev_baseline(root: Path) -> int:
    """Run isolated Python baseline cases on the installed development extension.

    This does not build, mutate, or write campaign evidence. It is not a release run.
    """
    campaign = load(root)
    problems = validate(root, campaign)
    if problems:
        for problem in problems:
            print(f"adversarial: {problem}", file=sys.stderr)
        return 1
    cases = [case for case in campaign["cases"] if case["runner"] == "python"]
    if not cases:
        print("adversarial: no Python cases", file=sys.stderr)
        return 1
    python = root / "python" / ".venv" / "bin" / "python"
    env = {"ANTECEDENT_ALLOW_DEBUG_NATIVE": "1", "PYTHONPATH": str(root / "python")}
    if not _development_extension(root, python, env):
        print("adversarial: installed development extension required", file=sys.stderr)
        return 1
    original = campaign["runners"]["python"]
    # Bypass uv setup/sync entirely; reuse the current checkout's installed interpreter.
    if original["command"][:6] != ["uv", "run", "--no-sync", "python", "-m", "pytest"]:
        print("adversarial: unexpected Python runner command", file=sys.stderr)
        return 1
    command = [str(python), "-m", "pytest", *original["command"][6:]]
    outcomes = _python_cases(root, {**original, "command": command}, cases, env)
    for case in cases:
        print(f"  {outcomes[case['id']]:8} {case['id']}")
    print("adversarial: development diagnostic only; no evidence credit")
    return int(any(outcome != "passed" for outcome in outcomes.values()))


def python_dev_mutation(root: Path, checkout: Path, mutation_id: str) -> int:
    """One textual diagnostic in a disposable checkout, with a private development extension.

    This emits no receipt; it is not a release-mode campaign result.
    """
    try:
        with disposable_source(root, checkout) as (snapshot, _head):
            campaign = load(snapshot)
            errors = validate(snapshot, campaign)
            if errors:
                raise ValueError("; ".join(errors))
            found = [m for m in campaign["mutations"] if m["id"] == mutation_id]
            if len(found) != 1:
                raise ValueError(f"unknown or ambiguous mutation {mutation_id}")
            mutation = found[0]
            runners = {case["id"]: case["runner"] for case in campaign["cases"]}
            python_cases = {case for case in mutation["caught_by"] if runners[case] == "python"}
            if not python_cases:
                raise ValueError("diagnostic mutation must name a Python catcher")
            with tempfile.TemporaryDirectory(prefix="adversarial-dev-python-") as temporary:
                environment = Path(temporary) / "environment"
                env = build_environment(snapshot)
                baseline = run_cases(snapshot, campaign, set(mutation["caught_by"]), env,
                                     diagnostic_python_environment=environment)
                if any(baseline.get(case) != "passed" for case in mutation["caught_by"]):
                    print(f"adversarial: development baseline incomplete: {baseline}", file=sys.stderr)
                    return 1
                verdict, detected = _mutate(snapshot, campaign, mutation, env,
                                             diagnostic_python_environment=environment)
                print(f"adversarial: development diagnostic only; {mutation_id}: {verdict} {detected}; no receipt")
                return int(verdict != "detected" or not python_cases.intersection(detected))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"adversarial: development diagnostic failed: {error}", file=sys.stderr)
        return 1


# Generated mutations. A mutation derived from production code on every call, never stored in the
# campaign: `GENERATED_OPERATORS` maps an operator name to a function of the repository root that
# returns its mutations. `omission` deletes one statement of an identity site's body that writes to
# the identity; its catchers are the unit tests the execution snapshot records as entering that site.

SITE_BINDINGS = Path("assurance/identity/site_bindings.toml")
IDENTITY_SITES = Path("assurance/identity/identity_sites.toml")
_WRITER_SINK = re.compile(
    r"\b(\w+)\s*(?::\s*&\s*mut\s+(?:impl\s+|dyn\s+)?(?:\w+::)*(?:CanonicalWriter|CanonicalSink|CanonicalEncoder)\b"
    r"|=\s*(?:\w+::)*CanonicalWriter\s*::\s*new\b)")
_BLOCK_STARTS = frozenset({"if", "for", "while", "loop", "match", "unsafe"})
_NEVER_DELETED = frozenset({"let", "return", "break", "continue", "if", "for", "while", "loop", "match",
                            "unsafe", "fn", "use", "const", "static", "struct", "enum", "impl", "mod"})
_DEBUG_MACROS = re.compile(r"(?:debug_)?assert\w*|panic|unreachable|todo|unimplemented|dbg|e?println|"
                           r"debug\w*|trace|log")
_COLLECTING = frozenset({"push", "extend", "insert", "push_str", "extend_from_slice", "append"})
_IDENTITY_WORDS = re.compile(r"identity|digest|encode|hash|fingerprint|canonical|writer|frame")


def _statements(tokens: list[Token], pairs: dict[int, int], lo: int, hi: int,
                skip: list[tuple[int, int]]) -> list[tuple[int, int, bool]]:
    """(first token, last token, the statement ends in `;`) of each statement of the block whose
    braces are tokens `lo` and `hi`, nested blocks included. Macro input and nested functions are
    not searched."""
    out: list[tuple[int, int, bool]] = []

    def inner(a: int, b: int) -> None:
        """Blocks inside a bracketed group (a closure's body)."""
        j = a + 1
        while j < b:
            if tokens[j].text == "{" and not any(x < j < y for x, y in skip):
                block(j, pairs[j])
                j = pairs[j] + 1
            elif tokens[j].text in "([":
                inner(j, pairs[j])
                j = pairs[j] + 1
            else:
                j += 1

    def block(a: int, b: int) -> None:
        i = a + 1
        start = i
        while i < b:
            token = tokens[i].text
            if token in "([{":
                close = pairs[i]
                if token == "{":
                    if not any(x < i < y for x, y in skip):
                        block(i, close)
                    follows = tokens[close + 1].text if close + 1 < b else ""
                    if tokens[start].text in _BLOCK_STARTS | {"{"} and follows not in {"else", ".", "?", ")", ",", ";"}:
                        i = close + 1
                        start = i
                        continue
                else:
                    inner(i, close)
                i = close + 1
                continue
            if token == ";":
                out.append((start, i, True))
                start = i + 1
            i += 1

    block(lo, hi)
    return out


def _write_sinks(head: str, body: str) -> set[str]:
    return {match[1] for match in _WRITER_SINK.finditer(head + body)}


def _qualifies(texts: list[str], sinks: set[str]) -> bool:
    """Whether the statement (without its `;`) writes to the identity through a sink: a call chain
    on it, a call that passes it on (`value.encode(writer)`, a helper taking the writer), or a
    `CanonicalWriter` primitive named with its path."""
    if not texts or texts[0] in _NEVER_DELETED or texts[0] == "#" or texts[0] == "'":
        return False
    if len(texts) > 1 and texts[1] == "!" and _DEBUG_MACROS.fullmatch(texts[0]):
        return False
    if texts[0] in sinks and len(texts) > 1 and texts[1] == ".":
        return True
    for i, text in enumerate(texts):
        if text in sinks and i and texts[i - 1] in {"(", ",", "mut", "&"} and i + 1 < len(texts) \
                and texts[i + 1] in {")", ","}:
            return True
        if text == "CanonicalWriter" and texts[i + 1:i + 2] == [":"]:
            return True
    return False


def _later_use(texts: list[str], later: list[list[str]], sinks: set[str]) -> bool:
    """A push or insert into a local the identity is written from afterwards."""
    if len(texts) < 4 or not any(t in _COLLECTING for t in texts[:6]) or not _is_ident(texts[0]):
        return False
    target = texts[0]
    return any(target in other and (_qualifies(other, sinks) or any(_IDENTITY_WORDS.search(t) for t in other))
               for other in later)


def _unique_edit(text: str, tokens: list[Token], first: int, last: int, floor: int,
                 ceiling: int) -> tuple[str, str] | None:
    """The `old` and `new` texts that delete tokens first..last: enough surrounding tokens that
    `old` occurs once in the file, or `None`."""
    start, end = tokens[first].start, tokens[last].end
    for before in range(0, first - floor + 1):
        a = tokens[first - before].start
        old, new = text[a:end], text[a:start]
        if text.count(old) == 1:
            return old, new
    for after in range(1, min(ceiling - last, 12) + 1):
        b = tokens[last + after].end
        for before in range(0, first - floor + 1):
            a = tokens[first - before].start
            old, new = text[a:b], text[a:start] + text[end:b]
            if text.count(old) == 1:
                return old, new
    return None


def omission_candidates(text: str, source, node) -> list[dict]:
    """Every statement of the item's body that deletes cleanly and writes to the identity:
    {"statement": its tokens, "old": ..., "new": ...}, in source order."""
    tokens = lex(text)
    pairs = _pairs(tokens)
    brace = next((i for i, t in enumerate(tokens) if t.start >= node.head_end and t.text == "{"), None)
    if brace is None or tokens[pairs[brace]].end > node.end + 1:
        return []
    close = pairs[brace]
    floor = next(i for i, t in enumerate(tokens) if t.start >= node.start)
    macros = _macro_spans(tokens, pairs)
    nested = [(a, b) for a, b, _ in _functions(tokens, pairs) if brace < a and b < close]
    statements = _statements(tokens, pairs, brace, close, macros + nested)
    head = text[node.start:node.head_end]
    sinks = _write_sinks(head, text[node.head_end:node.end])
    if not sinks:
        return []
    texts = [[t.text for t in tokens[a:b]] for a, b, _ in statements]
    found, seen = [], Counter()
    for index, (a, b, _) in enumerate(statements):
        if any(x < a < y for x, y in macros) or any(x < a < y for x, y in nested):
            continue
        if a and tokens[a - 1].text == "]":
            continue  # an attributed statement (cfg, debug_assertions) is not production behaviour
        if not (_qualifies(texts[index], sinks) or _later_use(texts[index], texts[index + 1:], sinks)):
            continue
        edit = _unique_edit(text, tokens, a, b, floor, close - 1)
        if edit is None:
            continue
        key = "\0".join(texts[index] + [";"])
        seen[key] += 1
        found.append({"statement": texts[index] + [";"], "occurrence": seen[key] - 1, "old": edit[0], "new": edit[1]})
    return found


def _statement_digest(statement: list[str], occurrence: int) -> str:
    material = " ".join(statement) + ("" if not occurrence else f"\0{occurrence}")
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]


@cache
def _bindings(root: Path) -> dict:
    return load_toml(root / SITE_BINDINGS)


@cache
def _entered_index(root: Path) -> dict[tuple[str, str], list[str]]:
    index: dict[tuple[str, str], list[str]] = {}
    for selector, entered in _bindings(root).get("execution", {}).items():
        if _kernel_selector(selector):
            for file, item in entered:
                index.setdefault((file, item), []).append(selector)
    return {key: sorted(set(value)) for key, value in index.items()}


def entering_selectors(root: Path, file: str, item: str) -> list[str]:
    """Selectors (`unit:<file>::<test>`) whose recorded execution entered the item, in order."""
    return list(_entered_index(root).get((file, item), []))


def _kernel_selector(selector: str) -> bool:
    path = selector.removeprefix("unit:").rpartition("::")[0]
    parts = Path(path).parts
    return (selector.startswith("unit:") and len(parts) >= 4 and parts[0] == "crates"
            and parts[2] in {"src", "tests"} and path.endswith(".rs"))


def generated_case(selector: str) -> dict:
    """The kernel case that runs one selector: the named test of its source file, no marker."""
    path, _, leaf = selector.removeprefix("unit:").rpartition("::")
    return {"id": GENERATED_CASE + selector, "kind": "changing", "runner": "kernel", "test": leaf,
            "source": path, "generated": True}


def _generated_case_declared(root: Path, case: dict) -> bool:
    path = root / case.get("source", "")
    if not path.is_file() or not _kernel_selector("unit:" + case["source"] + "::" + case["test"]):
        return False
    return bool(re.search(r"#\[test\][^{{]*?fn\s+" + re.escape(case["test"]) + r"\b",
                          path.read_text(encoding="utf-8"), re.S))


@cache
def _site_sources(root: Path, file: str):
    import rust_items

    text = (root / file).read_text(encoding="utf-8")
    return text, rust_items.File(text)


def omission_mutations(root: Path) -> list[dict]:
    """Delete one writing statement of each identity site's body (property `omission`)."""
    sites = load_toml(root / IDENTITY_SITES).get("sites", [])
    out = []
    for site in sites:
        try:
            text, source = _site_sources(root, site["file"])
        except (OSError, ValueError):
            continue
        node = source.by_locator.get(site["item"])
        if node is None or node.kind != "fn" or node.head_end >= node.end:
            continue
        selectors = entering_selectors(root, site["file"], site["item"])
        for candidate in omission_candidates(text, source, node):
            out.append({
                "id": f"generated.omission.{site['id']}.{_statement_digest(candidate['statement'], candidate['occurrence'])}",
                "file": site["file"], "old": candidate["old"], "new": candidate["new"],
                "caught_by": [GENERATED_CASE + selector for selector in selectors],
                "property": "omission", "generated": "omission", "site": f"identity/{site['id']}"})
    return out


def _entered_by_selectors(operator: Callable[[Path], list[dict]]) -> Callable[[Path], list[dict]]:
    """A standing operator whose mutations name no catcher is caught by the selectors that
    entered its site; a declared catcher (a constant no selector enters) is kept."""
    def derive(root: Path) -> list[dict]:
        if not (root / standing_operators.SITES).is_file():
            return []
        sites = {f"{standing_operators.SITE_KIND}/{site['id']}": site
                 for site in load_toml(root / standing_operators.SITES).get("sites", [])}
        out = operator(root)
        for mutation in out:
            if not mutation["caught_by"]:
                site = sites[mutation["site"]]
                mutation["caught_by"] = [GENERATED_CASE + selector
                                         for selector in entering_selectors(root, site["file"], site["item"])]
        return out
    return derive


# Collection-class mutations. Every identity collection is written through a primitive that
# declares its class (ordered, set or multiset); in test builds the primitive reports its call
# site and applies a class operator when the environment names that site. One mutation per call
# site of a primitive inside a registered identity site's body and per operator that applies to the
# primitive's class. Nothing is edited: the run sets the switch and requires the probe's hit file.

COLLECTION_PRIMITIVE_FILES = ("crates/antecedent-core/src/identity.rs",
                              "crates/antecedent-core/src/canonical_order.rs",
                              "crates/antecedent-core/src/canonical_probe.rs")
COLLECTION_ORDERED_WRITERS = frozenset({"words", "u32s", "reals", "digests", "texts", "ordered_items",
                                      "ordered_items_uncounted", "ordered_stream"})
# A stream is consumed in order, so reversing it does not apply.
COLLECTION_NO_REVERSE = frozenset({"ordered_stream"})
COLLECTION_SET_WRITERS = frozenset({"word_set", "u32_set", "digest_set", "text_set", "real_set",
                                    "sorted_set", "encoded_set"})
COLLECTION_MULTISET_WRITERS = frozenset({"word_multiset", "u32_multiset", "digest_multiset",
                                         "text_multiset", "real_multiset", "sorted_multiset",
                                         "encoded_multiset", "keyed_multiset"})
COLLECTION_DECLARATIONS = {"set": "set", "multiset": "multiset", "ordered": "ordered",
                           "by_unique_key": "keyed", "multiset_by_key": "multiset"}
# The operators that apply to each class, and the property each breaks. A keyed set refuses a
# repeated key, so tolerating one changes nothing for the unique keys it is called with.
COLLECTION_OPERATORS = {
    "ordered": ("reverse", "drop_last"),
    "set": ("as_ordered", "as_multiset", "drop_last"),
    "multiset": ("as_ordered", "as_set", "drop_last"),
    "keyed": ("as_ordered", "drop_last"),
}
COLLECTION_PROPERTY = {"as_ordered": "order", "reverse": "order", "as_multiset": "multiplicity",
                       "as_set": "multiplicity", "drop_last": "omission"}


def collection_class(primitive: str) -> str | None:
    """The class of a writer primitive or data-level declaration, or `None`."""
    if primitive in COLLECTION_ORDERED_WRITERS:
        return "ordered"
    if primitive in COLLECTION_SET_WRITERS:
        return "set"
    if primitive in COLLECTION_MULTISET_WRITERS:
        return "multiset"
    return COLLECTION_DECLARATIONS.get(primitive)


def _is_collection(mutation: dict) -> bool:
    return mutation.get("generated") == COLLECTION_OPERATOR


def collection_switch(mutation: dict) -> str:
    """The text `ANTECEDENT_COLLECTION_MUTANT` holds for the mutation."""
    return f"{mutation['location']}:{mutation['operator']}"


def _declared_from_canonical_order(text: str, name: str) -> bool:
    """Whether a bare `name(` of the file is a data-level declaration: imported from
    `canonical_order`."""
    for match in re.finditer(r"canonical_order\s*::\s*(?:(\w+)|\{([^}]*)\})", text):
        if match[1] == name or (match[2] and name in re.findall(r"\w+", match[2])):
            return True
    return False


def collection_calls(text: str, tokens: list[Token], lo: int, hi: int) -> list[dict]:
    """The calls of collection primitives among tokens lo..hi, in source order: the primitive, its
    class, the call site as rustc reports it (a method call at its name, a path call at the start
    of its path) and the token index of the name."""
    out = []
    for i in range(lo, hi):
        name = tokens[i].text
        if not _is_ident(name) or i + 1 >= len(tokens) or tokens[i + 1].text != "(":
            continue
        kind = collection_class(name)
        if kind is None:
            continue
        before = tokens[i - 1].text if i else ""
        anchor = i
        if before == ".":
            if name in COLLECTION_DECLARATIONS:
                continue
        elif before == ":" and i >= 2 and tokens[i - 2].text == ":":
            if name not in COLLECTION_DECLARATIONS:
                continue
            j = i  # the path `a::b::name` starts at its first segment
            while (j >= 3 and tokens[j - 1].text == ":" and tokens[j - 2].text == ":"
                   and (_is_ident(tokens[j - 3].text) or tokens[j - 3].text in {"crate", "self", "super"})):
                j -= 3
                anchor = j
            if not any(t.text == "canonical_order" for t in tokens[anchor:i]):
                continue
        else:
            if name not in COLLECTION_DECLARATIONS or not _declared_from_canonical_order(text, name):
                continue
            if before == "fn":
                continue
        start = tokens[anchor if before != "." else i].start
        line = text.count("\n", 0, start) + 1
        column = start - (text.rfind("\n", 0, start) + 1) + 1
        out.append({"primitive": name, "class": kind, "token": i, "line": line, "column": column})
    return out


def collection_class_mutations(root: Path) -> list[dict]:
    """One mutation per call site of a collection primitive in an identity site's body and per
    operator that applies to its class (properties order, multiplicity and omission)."""
    sites = load_toml(root / IDENTITY_SITES).get("sites", [])
    out = []
    for site in sites:
        try:
            text, source = _site_sources(root, site["file"])
        except (OSError, ValueError):
            continue
        node = source.by_locator.get(site["item"])
        if node is None or node.kind != "fn" or node.head_end >= node.end:
            continue
        tokens = lex(text)
        pairs = _pairs(tokens)
        brace = next((i for i, t in enumerate(tokens) if t.start >= node.head_end and t.text == "{"), None)
        if brace is None or tokens[pairs[brace]].end > node.end + 1:
            continue
        close = pairs[brace]
        nested = [(a, b) for a, b, _ in _functions(tokens, pairs) if brace < a and b < close]
        statements = _statements(tokens, pairs, brace, close, _macro_spans(tokens, pairs) + nested)
        selectors = entering_selectors(root, site["file"], site["item"])
        for call in collection_calls(text, tokens, brace + 1, close):
            if any(a < call["token"] < b for a, b in nested):
                continue
            enclosing = [(a, b) for a, b, _ in statements if a <= call["token"] <= b]
            if enclosing:
                a, b = min(enclosing, key=lambda span: span[1] - span[0])
                statement = " ".join(text[tokens[a].start:tokens[b].end].split())
            else:
                statement = text.splitlines()[call["line"] - 1].strip()
            location = f"{site['file']}:{call['line']}:{call['column']}"
            for operator in COLLECTION_OPERATORS[call["class"]]:
                if operator == "reverse" and call["primitive"] in COLLECTION_NO_REVERSE:
                    continue
                out.append({
                    "id": f"generated.collection.{site['id']}.{operator}.{call['line']}:{call['column']}",
                    "file": site["file"], "site": f"identity/{site['id']}",
                    "property": COLLECTION_PROPERTY[operator], "generated": COLLECTION_OPERATOR,
                    "location": location, "operator": operator, "primitive": call["primitive"],
                    "statement": statement,
                    "caught_by": [GENERATED_CASE + selector for selector in selectors]})
    return out


def collection_errors(root: Path, mutation: dict) -> list[str]:
    """Why the mutation does not name a call of a collection primitive that its operator applies to."""
    mid = mutation["id"]
    kind = collection_class(mutation["primitive"])
    if kind is None:
        return [f"{mid}: {mutation['primitive']!r} is not a collection primitive"]
    if mutation["operator"] not in COLLECTION_OPERATORS[kind]:
        return [f"{mid}: operator {mutation['operator']!r} does not apply to the {kind} class"]
    if COLLECTION_PROPERTY[mutation["operator"]] != mutation["property"]:
        return [f"{mid}: operator {mutation['operator']!r} breaks {COLLECTION_PROPERTY[mutation['operator']]!r}, "
                f"not {mutation['property']!r}"]
    prefix = mutation["file"] + ":"
    if not mutation["location"].startswith(prefix):
        return [f"{mid}: location {mutation['location']!r} is not in {mutation['file']}"]
    try:
        line, column = (int(part) for part in mutation["location"][len(prefix):].split(":"))
        text = (root / mutation["file"]).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return [f"{mid}: no readable call site {mutation['location']!r}"]
    lines = text.splitlines()
    if not 1 <= line <= len(lines):
        return [f"{mid}: line {line} is not in {mutation['file']}"]
    if not any(call["primitive"] == mutation["primitive"] and call["line"] == line and call["column"] == column
               for call in collection_calls(text, lex(text), 0, len(lex(text)))):
        return [f"{mid}: no call of {mutation['primitive']} at {mutation['location']}"]
    return []


import standing_operators  # noqa: E402  (it imports this module lazily)

GENERATED_OPERATORS: dict[str, Callable[[Path], list[dict]]] = {
    "omission": omission_mutations,
    COLLECTION_OPERATOR: collection_class_mutations,
    **{name: _entered_by_selectors(operator) for name, operator in standing_operators.OPERATORS.items()},
}


def generated_mutations(root: Path = REPO_ROOT) -> list[dict]:
    """The mutations every operator derives from the production code, by id."""
    out = [mutation for name in sorted(GENERATED_OPERATORS) for mutation in GENERATED_OPERATORS[name](root)]
    ids = Counter(mutation["id"] for mutation in out)
    if duplicated := sorted(mid for mid, count in ids.items() if count > 1):
        raise ValueError(f"generated mutation ids collide: {duplicated}")
    return sorted(out, key=lambda mutation: mutation["id"])


def generated_cases(root: Path, mutations: list[dict]) -> list[dict]:
    """The kernel cases the generated mutations name, once each."""
    selectors = sorted({cid.removeprefix(GENERATED_CASE) for m in mutations for cid in m["caught_by"]})
    return [generated_case(selector) for selector in selectors]


def with_generated(root: Path, campaign: dict, mutations: list[dict] | None = None) -> dict:
    """The campaign with its generated cases and mutations added."""
    mutations = generated_mutations(root) if mutations is None else mutations
    return {**campaign, "cases": [*campaign["cases"], *generated_cases(root, mutations)],
            "mutations": [*campaign["mutations"], *mutations]}


def site_gaps(root: Path) -> list[str]:
    """Identity sites no recorded test entered, whatever statements they hold: no generated
    mutation of theirs can run, so each is a gap the campaign reports."""
    sites = load_toml(root / IDENTITY_SITES).get("sites", [])
    return sorted(site["id"] for site in sites if not entering_selectors(root, site["file"], site["item"]))


def generated_report(root: Path, listing: bool = False) -> int:
    mutations = generated_mutations(root)
    per_crate = Counter(mutated_crate(m) for m in mutations)
    unexecuted = [m for m in mutations if not m["caught_by"]]
    print(f"adversarial: {len(mutations)} generated mutation(s) in {len(per_crate)} crate(s); "
          f"{len(mutations) - len(unexecuted)} with an entering selector, {len(unexecuted)} unexecuted")
    for crate, count in sorted(per_crate.items()):
        print(f"  {count:5} {crate}")
    if listing:
        for mutation in mutations:
            print(f"  {mutation['id']}  ({len(mutation['caught_by'])} selector(s))")
    gaps = site_gaps(root)
    print(f"adversarial: {len(gaps)} identity site(s) with no entering selector")
    for gap in gaps:
        print(f"  {gap}")
    return 0


# Execution strength and the results checkpoint. Every run result says how it was obtained and is
# never upgraded: a schemata detection needs the observed switch hit, a textual rebuild is
# `textual`, Kani, Lean and Aeneas are `formal`, pytest is `python`. The checkpoint records one
# row per mutation bound to the sources it ran against; a row whose binding no longer matches is
# stale and readers treat it as absent.

RESULTS = Path("assurance/adversarial/control_results.json")
RESULTS_SCHEMA = 1
STRENGTHS = ("textual", "python", "formal", "switch_hit")  # weakest first


def case_strength(runner: str, schematized: bool) -> str:
    if runner == "python":
        return "python"
    if runner in {"kani", "lean", "aeneas"}:
        return "formal"
    return "switch_hit" if schematized and runner in SCHEMATA_RUNNERS else "textual"


def execution_strength(campaign: dict, mutation: dict, detected: list[str], schematized: bool) -> str:
    """The weakest strength among the cases that detected the mutation (all its catchers when none
    did)."""
    runner_of = {case["id"]: case["runner"] for case in campaign["cases"]}
    pool = [cid for cid in (detected or mutation["caught_by"]) if cid in runner_of]
    if not pool:
        return STRENGTHS[0]
    return min((case_strength(runner_of[cid], schematized) for cid in pool), key=STRENGTHS.index)


def _digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"


def case_binding(root: Path, case: dict) -> str:
    """The case's declaration and the sources it is declared in."""
    sources = _case_sources(root, case) if case.get("runner") in {*SOURCES, *LEAN_MODULES} else ()
    material = json.dumps(case, sort_keys=True) + "".join(
        f"\0{path.relative_to(root).as_posix()}:{_digest_file(path)}" for path in sources)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _case_index(root: Path, campaign: dict, mutations: list[dict]) -> dict[str, dict]:
    index = {case["id"]: case for case in campaign["cases"]}
    for mutation in mutations:
        for cid in mutation.get("caught_by", []):
            if cid not in index and cid.startswith(GENERATED_CASE):
                index[cid] = generated_case(cid.removeprefix(GENERATED_CASE))
    return index


def mutation_binding(root: Path, mutation: dict, cases: dict[str, dict]) -> str:
    """The mutated file's digest, the edit, the declared property and the input bindings of every
    catching case."""
    if _is_collection(mutation):
        parts = [_digest_file(root / mutation["file"]), mutation["location"], mutation["operator"],
                 mutation["statement"], mutation["primitive"], str(mutation.get("property")),
                 *(_digest_file(root / name) for name in COLLECTION_PRIMITIVE_FILES)]
    else:
        parts = [_digest_file(root / mutation["file"]), mutation["old"], mutation["new"],
                 str(mutation.get("property"))]
    parts += [case_binding(root, cases[cid]) if cid in cases else "missing"
              for cid in mutation.get("caught_by", [])]
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def load_results(root: Path) -> dict:
    try:
        document = json.loads((root / RESULTS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) and document.get("schema") == RESULTS_SCHEMA else {}


def current_results(root: Path, campaign: dict, generated: list[dict] | None = None) -> dict[str, dict]:
    """The checkpoint's rows whose binding matches the current sources, by mutation id. A row for a
    mutation that changed, whose catching cases changed or whose file changed is absent."""
    mutations = [*campaign["mutations"], *(generated or [])]
    cases = _case_index(root, campaign, mutations)
    stored = load_results(root).get("results", {})
    out = {}
    for mutation in mutations:
        row = stored.get(mutation["id"])
        if (isinstance(row, dict) and row.get("binding") == mutation_binding(root, mutation, cases)
                and row.get("outcome") in {"detected", "undetected", "unexecuted", "inconclusive"}
                and row.get("strength") in STRENGTHS):
            out[mutation["id"]] = row
    return out


def results_document(root: Path, campaign: dict, mutations: list[dict], outcomes: dict[str, str],
                     results: dict[str, tuple[str, list[str]]], strengths: dict[str, str],
                     existing: dict | None = None, prune_generated: bool = False) -> dict:
    """The checkpoint after a run: the existing rows, those of the mutations that ran replaced by
    new ones, and the rows of mutations that no longer exist dropped."""
    cases = _case_index(root, campaign, mutations)
    document = existing if existing and existing.get("schema") == RESULTS_SCHEMA else {}
    rows = dict(document.get("results", {}))
    baselines = dict(document.get("baselines", {}))
    for mutation in mutations:
        mid = mutation["id"]
        if mid not in results:
            continue
        verdict, detected = results[mid]
        rows[mid] = {"outcome": verdict, "strength": strengths.get(mid, STRENGTHS[0]),
                     "catchers": sorted(detected), "property": mutation.get("property"),
                     "binding": mutation_binding(root, mutation, cases)}
    for cid, outcome in outcomes.items():
        if outcome in {"passed", "failed"} and cid in cases:
            baselines[cid] = {"outcome": outcome, "binding": case_binding(root, cases[cid])}
    live = {m["id"] for m in mutations}
    rows = {mid: row for mid, row in rows.items()
            if mid in live or (mid.startswith("generated.") and not prune_generated)}
    live_cases = set(cases)
    baselines = {cid: row for cid, row in baselines.items()
                 if cid in live_cases or (cid.startswith(GENERATED_CASE) and not prune_generated)}
    digest = hashlib.sha256((root / CAMPAIGN).read_bytes()).hexdigest()
    return {"schema": RESULTS_SCHEMA, "campaign": digest,
            "results": dict(sorted(rows.items())), "baselines": dict(sorted(baselines.items()))}


def record(root: Path, document: dict) -> None:
    (root / RESULTS).write_text(json.dumps(document, indent=1, sort_keys=False) + "\n", encoding="utf-8")


def run_recorded(root: Path = REPO_ROOT, generated: bool = False, write: bool = False,
                 base: Path | None = None, jobs: int | None = None) -> int:
    """Run every case and mutation (the generated ones too) as the surface runs do, and with
    `write` merge their results into the checkpoint."""
    campaign = load(root)
    extra = generated_mutations(root) if generated else []
    campaign = with_generated(root, campaign, extra) if generated else campaign
    if problems := validate(root, campaign):
        for problem in problems:
            print(f"adversarial: {problem}", file=sys.stderr)
        return 1
    mutations = campaign["mutations"]
    strengths: dict[str, str] = {}
    outcomes, results = run_campaign(root, campaign, {c["id"] for c in campaign["cases"]},
                                     {m["id"] for m in mutations}, base=base, jobs=jobs,
                                     strengths=strengths)
    if write:
        record(root, results_document(root, campaign, mutations, outcomes, results, strengths,
                                      load_results(root), prune_generated=generated))
    bad = sorted(cid for cid, outcome in outcomes.items() if outcome != "passed")
    tally = Counter(verdict for verdict, _ in results.values())
    print(f"adversarial: {len(outcomes) - len(bad)} of {len(outcomes)} case(s) passed; mutations "
          f"{dict(sorted(tally.items()))}")
    for cid in bad[:50]:
        print(f"  case did not pass: {cid}")
    missed = sorted(mid for mid, (verdict, _) in results.items() if verdict != "detected")
    for mid in missed[:50]:
        print(f"  {results[mid][0]:12} {mid}")
    return int(bool(bad or missed))


def main(argv: list[str]) -> int:
    if argv == ["python-dev-baseline"]:
        return python_dev_baseline(REPO_ROOT)
    if len(argv) == 3 and argv[0] == "python-dev-mutation":
        return python_dev_mutation(REPO_ROOT, Path(argv[1]), argv[2])
    if argv == ["check"]:
        return check()
    if argv[:1] == ["schemata"]:
        rest = argv[1:]
        sample = int(rest[rest.index("--sample") + 1]) if "--sample" in rest else 0
        base = Path(rest[rest.index("--base") + 1]) if "--base" in rest else None
        return schemata_report(REPO_ROOT, build="--build" in rest, sample=sample, base=base,
                               keep="--keep" in rest, kernel_only="--kernel-only" in rest)
    if argv[:1] == ["generated"]:
        return generated_report(REPO_ROOT, listing="--list" in argv[1:])
    if argv[:1] == ["run"]:
        rest = argv[1:]
        if "--generated" in rest or "--record" in rest:
            if "--runners" in rest or "--disposable-checkout" in rest:
                print("adversarial: --generated and --record run every runner as the surfaces do", file=sys.stderr)
                return 2
            return run_recorded(generated="--generated" in rest, write="--record" in rest)
        runners = None
        if "--runners" in rest:
            index = rest.index("--runners")
            runners = set(rest[index + 1].split(",")) if index + 1 < len(rest) else set()
        checkout = None
        if "--disposable-checkout" in rest:
            index = rest.index("--disposable-checkout")
            if index + 1 >= len(rest):
                print("adversarial: --disposable-checkout requires a path", file=sys.stderr)
                return 2
            checkout = Path(rest[index + 1])
        return run(mutations="--mutations" in rest, runners=runners, checkout=checkout)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
