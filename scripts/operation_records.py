#!/usr/bin/env python3
"""Operation records: one description, with the same fields, for every verified operation.

`assurance/operation_records.toml` holds one record per verified operation: every operation an
assurance record (`assurance/proof_records.toml`) lists in its `operations`. A record is keyed
by the operation's existing identity, its defining Rust path (`id`), and is attached to the
operation's code by `file` and `item` (a scripts/rust_items.py locator). Its fields are those
of the roadmap's operation records:

    inputs          named quantities and the kinds of evidence accepted
    output          the resulting quantity and its identity
    premises        what must hold; each premise names the token (reason code, refusal
                    variant or the call that refuses) the operation refuses or restricts with
                    when it fails (`refused_with`, found in the operation's item or in the
                    helper `item` of the same file it delegates to), or says why the operation
                    cannot check it (`unchecked`); `tests` name the cases that remove it
    transformation  the formula, estimation step or computation
    justification   generated: every check of every assurance record listing the operation,
                    by kind (`binds`: whether the check's digest binds the operation's item
                    as code it covers or as an item its specification models, so a change to
                    it stales the check), and the identity-site checks that run on its item
    implementation  generated: how the operation is reached (public path, facade re-exports,
                    compiled-path disposition, plan route and support unit) and which
                    assurance records bind its item by digest
    obligations     requirements not yet met that the output carries to its users, each with
                    the identifier it is carried in (`carried_in`)
    limitations     what is not justified

An operation may instead (or also) be justified by verification tests that exercise it: the
optional `verification_tests` lists their selectors, `unit:<file>::<test fn>` for a Rust `#[test]`
and `python:<file>::<test fn>` for a Python test function. Each becomes a justification entry of
kind `verification_test`, a kind kept apart from the proof checks (it names no tool, binds no item
by digest and is never merged into one "verified" label). A record justified by tests alone has
`bound_by = []`; it makes no calibration claim and never raises standing.

The defining item is a Rust item by default. A Python function under `python/antecedent/` is
`item = "py:<function>"` (or `py:<Class>.<method>`) with the id `python::<module>::<function>`; a file
under `spec/` is `item = "spec:file"` with the id `spec::<path without extension, :: for />`. These
kinds have no public-API snapshot, compiled-path row or digest binding: their implementation says
only `defined_in`, and a refusal token or carrier is searched for in the function's source (the file's
text for a specification).

A list field may be empty only with a reason in `empty.<field>`. A record attached to a plan
route (`route`) whose support unit is a capability record takes `inputs`, `output` and
`transformation` from that record instead of hand-written text. `generated` names the fields
this script owns; every other field is written by hand.

    python3 scripts/operation_records.py check        # every verified operation has a current record
    python3 scripts/operation_records.py --write      # regenerate the generated fields, add skeletons

`check` reads files only and fails when a verified operation has no record, a record describes
no verified operation, a field is empty without a reason, a referenced item, refusal token,
carried identifier, route, test or assurance record does not exist, an assurance check binds
an operation's item without the record listing the operation, or a generated field or the
file's layout differs from what `--write` produces. scripts/test_operation_records.py shows that
deliberately broken inputs are rejected.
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


import json
import re
import sys
from pathlib import Path

import rust_items
from _repo import REPO_ROOT, load_toml
from formal_index import Index

RECORDS = Path("assurance/operation_records.toml")
ASSURANCE = Path("assurance/proof_records.toml")
SITES = Path("assurance/identity/identity_sites.toml")
COMPILED_PATH = Path("assurance/support/compiled_path.toml")
CAPABILITIES = Path("assurance/support/capability_records.toml")
PUBLIC_API = Path("release/public_api")
REGISTRY_FILES = (
    "crates/antecedent/src/analysis/lowering/registry.rs",
    "crates/antecedent/src/analysis/lowering/program_families.rs",
)

FIELDS = (
    "inputs", "output", "premises", "transformation", "justification", "implementation",
    "obligations", "limitations",
)
KEY_FIELDS = ("id", "file", "item")
OPTIONAL_KEYS = ("route", "empty", "verification_tests")
TEST_KIND = "verification_test"
LIST_FIELDS = {"inputs", "premises", "obligations", "limitations"}
MAY_BE_EMPTY = {"premises", "obligations", "limitations"}
ALWAYS_GENERATED = ("justification", "implementation")
CAPABILITY_FIELDS = ("inputs", "output", "transformation")
PREMISE_KEYS = {"premise"}
PREMISE_OPTIONAL = {"refused_with", "item", "unchecked", "tests"}
OBLIGATION_KEYS = {"obligation", "carried_in"}

HEADER = """\
# Operation records: one description, with the same fields, for every verified operation.
#
# Read, checked and partly generated by scripts/operation_records.py (see its docstring and
# adr/0029-operation-records.md). A record is keyed by the operation's defining Rust path and
# attached to its code by `file` and `item`. `generated` names the fields the script writes;
# edit the others by hand, then run `python3 scripts/operation_records.py --write`.
#
# A verified operation is one an assurance record lists in `operations`
# (assurance/proof_records.toml). The record never raises a result's standing and makes no
# calibration claim: `justification` says which checks of which kind stand behind the
# operation, and an obligation is discharged only by a checked rule or valid evidence.

schema = 1
"""


class Problem(Exception):
    pass


# -- sources --------------------------------------------------------------------------------


class Sources:
    """The registries the generated fields are computed from."""

    def __init__(self, root: Path, assurance: dict | None = None):
        self.root = root
        self.index = Index(root, records=assurance)
        self.assurance = self.index.records
        self.sites = load_toml(root / SITES).get("sites", [])
        self.campaign = self.index.names("adversarial")
        self.harnesses = self.index.names("kani")
        rows = load_toml(root / COMPILED_PATH).get("row", [])
        self.compiled_rows = {row["path"]: row for row in rows}
        from support_units import capability_routes

        self.unit_routes = {
            route: {"unit": unit, "unit_kind": "capability"}
            for route, unit in capability_routes(root).items()
        }
        self.capabilities = {r["id"]: r for r in load_toml(root / CAPABILITIES).get("record", [])}
        registry = "\n".join((root / rel).read_text(encoding="utf-8") for rel in REGISTRY_FILES)
        import gate_compiled_path

        self.routes = gate_compiled_path.route_names(registry)
        self.family_units = dict(
            re.findall(r"^\s*([A-Z]\w*)\s*=>\s*\w+\s*,\s*unit\s+\"([^\"]*)\"", registry, re.M)
        )
        self._public: PublicApi | None = None

    def public_api(self) -> PublicApi:
        if self._public is None:
            lines: list[str] = []
            for path in sorted((self.root / PUBLIC_API).glob("*.txt")):
                lines += path.read_text(encoding="utf-8").splitlines()
            self._public = PublicApi(lines)
        return self._public

    def parsed(self, rel: str) -> rust_items.File | None:
        return self.index.parsed(rel)

    def item_code(self, rel: str, locator: str) -> str | None:
        """The item's tokens with literals kept (comments and docs dropped); for a Python function
        (`py:<name>`) its source, for a specification file (`spec:file`) the file's text."""
        if locator.startswith(("py:", "spec:")):
            return _foreign_item_code(self.root / rel, rel, locator)
        parsed = self.parsed(rel)
        if parsed is None:
            return None
        node = parsed.by_locator.get(locator)
        return None if node is None else parsed._norm(node.start, node.end)


PYTHON_ROOT = "python/antecedent/"
SPEC_ROOT = "spec/"


def item_kind(op: dict) -> str:
    """Where the operation is defined: a Rust item, a Python function or a specification file."""
    item = op.get("item", "")
    return "python" if item.startswith("py:") else "spec" if item.startswith("spec:") else "rust"


def _python_function(text: str, dotted: str):
    import ast

    try:
        scope = ast.parse(text)
    except SyntaxError:
        return None
    node = None
    for name in dotted.split("."):
        node = next((n for n in getattr(scope, "body", []) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                     and n.name == name), None)
        if node is None:
            return None
        scope = node
    return node if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else None


def _foreign_item_code(path: Path, rel: str, locator: str) -> str | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    if locator.startswith("spec:"):
        return text if locator == "spec:file" else None
    import ast

    node = _python_function(text, locator[len("py:"):])
    return None if node is None else ast.get_source_segment(text, node) or ""


def _foreign_id(op: dict) -> str | None:
    """The identity a Python or specification record takes from its file and item, or None."""
    file, item = op["file"], op["item"]
    if item_kind(op) == "python":
        if not file.startswith(PYTHON_ROOT) or not file.endswith(".py"):
            return None
        module = file[len("python/"):-len(".py")].replace("/", "::")
        return f"python::{module}::{item[len('py:'):].replace('.', '::')}"
    if not file.startswith(SPEC_ROOT) or item != "spec:file":
        return None
    return "spec::" + file[len(SPEC_ROOT):].rsplit(".", 1)[0].replace("/", "::")


_ATTRS = r"^(?:#\[[^\]]*\] )*"
_PUB_USE = re.compile(_ATTRS + r"pub use ([\w:]+) = ([\w:]+)$")
_PUB_FN = re.compile(_ATTRS + r"pub (?:const )?(?:unsafe )?(?:async )?fn ([\w:]+)[<(]")
_PUB_TYPE = re.compile(_ATTRS + r"pub (?:struct|enum|union|trait|type) ([\w:]+)")
_PUB_METHOD = re.compile(_ATTRS + r"pub fn <([\w:]+)[<>].*?\bfn (\w+)[<(]")


class PublicApi:
    """The public-API snapshots (release/public_api): public functions, types, methods and
    re-exports, by the canonical paths rustdoc gives them."""

    def __init__(self, lines: list[str]):
        self.reexports: dict[str, str] = {}
        self.fns: set[str] = set()
        self.types: set[str] = set()
        self.methods: set[tuple[str, str]] = set()
        for line in lines:
            if m := _PUB_USE.match(line):
                self.reexports[m.group(1)] = m.group(2)
            elif m := _PUB_METHOD.match(line):
                self.methods.add((m.group(1), m.group(2)))
            elif m := _PUB_FN.match(line):
                self.fns.add(m.group(1))
            elif m := _PUB_TYPE.match(line):
                self.types.add(m.group(1))

    def target(self, path: str) -> str:
        seen = set()
        while path in self.reexports and path not in seen:
            seen.add(path)
            path = self.reexports[path]
        return path

    def resolve(self, path: str, known: set[str]) -> str | None:
        """The canonical path of an item defined at `path`: itself, a re-export of it, or the
        path a private module's `pub use` publishes it at (a module segment dropped)."""
        segments = path.split("::")
        for keep in range(len(segments) - 1, 0, -1):
            candidate = self.target("::".join(segments[:keep] + segments[-1:]))
            if candidate in known:
                return candidate
        return None

    def aliases(self, canonical: str) -> list[str]:
        return sorted(a for a in self.reexports if a != canonical and self.target(a) == canonical)


def implementation(src: Sources, op: dict) -> dict:
    """How the operation is reached and which assurance records bind its item."""
    out: dict = {}
    if item_kind(op) != "rust":
        out["defined_in"] = item_kind(op)
        out["bound_by"] = []
        return out
    api = src.public_api()
    path = op["id"]
    canonical: str | None
    aliases: list[str] = []
    if "impl:" in op.get("item", ""):
        type_path, _, name = path.rpartition("::")
        canonical_type = api.resolve(type_path, api.types)
        canonical = f"{canonical_type}::{name}" if (canonical_type, name) in api.methods else None
    else:
        canonical = api.resolve(path, api.fns)
        if canonical is not None:
            aliases = api.aliases(canonical)
    if canonical is not None:
        out["public_path"] = canonical
        facade = sorted({p for p in [canonical, *aliases] if p.split("::")[0] == "antecedent"})
        if facade:
            out["facade_paths"] = facade
        dispositions = sorted(
            f"{p}: {src.compiled_rows[p]['disposition']}"
            for p in {canonical, *aliases, path}
            if p in src.compiled_rows
        )
        if dispositions:
            out["compiled_path"] = dispositions
    else:
        out["visibility"] = "crate"
    route = op.get("route")
    if route:
        out["route"] = route
        unit_row = src.unit_routes.get(route)
        if unit_row:
            out["unit"] = unit_row["unit"]
            out["unit_kind"] = unit_row["unit_kind"]
        elif src.family_units.get(route):
            out["unit"] = src.family_units[route]
            out["unit_kind"] = "program_family"
    out["bound_by"] = sorted(
        record["id"] for record in src.assurance.get("records", []) if _binds(record, op)
    )
    return out


def _binds(record: dict, op: dict) -> bool:
    """Whether a check of the assurance record names the operation's item among its Rust items."""
    return any(_check_binds(check, op) for check in record.get("checks", []))


def _binding(check: dict, op: dict) -> str:
    """How a check binds the operation's item by digest: as a Rust item it covers (`code`), as a
    production item its specification models without translating it (`model`), or not."""
    for field, how in (("rust_items", "code"), ("model_items", "model")):
        if any(b["file"] == op.get("file") and op.get("item") in b["items"] for b in check.get(field, [])):
            return how
    return "none"


def _check_binds(check: dict, op: dict) -> bool:
    return _binding(check, op) != "none"


def justification(src: Sources, op: dict) -> list[dict]:
    """Every check of every assurance record listing the operation, by kind, and the
    identity-site checks that run on its item. Kinds are kept apart, never merged."""
    out: list[dict] = []
    for record in src.assurance.get("records", []):
        if op["id"] not in record.get("operations", []):
            continue
        for check in record.get("checks", []):
            names = check.get("theorems") or [h["name"] for h in check.get("harnesses", [])]
            out.append({
                "record": record["id"],
                "kind": check["kind"],
                "tool": check["tool"],
                "binds": _binding(check, op),
                "names": list(names),
            })
            if out[-1]["binds"] == "model":
                out[-1]["model_assumptions"] = record["trusted"]
            if check["kind"] in {"bounded_model_check", "verified_implementation"}:
                out[-1]["scope"] = record["scope"]
    for site in src.sites:
        if site["file"] == op.get("file") and site["item"] == op.get("item"):
            checks = [c for c in site["checks"] if not c.startswith("assurance:")]
            if checks:
                # An identity site's checks run on the production item (assurance/identity/site_inventory.py).
                out.append({"site": site["id"], "kind": "identity_site", "names": checks})
    for selector in op.get("verification_tests", []):
        out.append({"kind": TEST_KIND, "test": selector})
    return out


def capability_fields(src: Sources, op: dict) -> dict | None:
    """inputs, output and transformation from the capability record of the operation's route."""
    route = op.get("route")
    unit_row = src.unit_routes.get(route) if route else None
    if not unit_row or unit_row["unit_kind"] != "capability":
        return None
    record = src.capabilities.get(unit_row["unit"])
    if record is None:
        return None
    return {
        "inputs": [record["evidence_family"]],
        "output": f"{record['estimand']} ({record['inference_claim']})",
        "transformation": record["provider"],
    }


def generate(src: Sources, op: dict) -> dict:
    """The record with its generated fields recomputed."""
    op = dict(op)
    owned = list(ALWAYS_GENERATED)
    derived = capability_fields(src, op)
    if derived is not None:
        op.update(derived)
        owned += list(CAPABILITY_FIELDS)
    op["justification"] = justification(src, op)
    op["implementation"] = implementation(src, op)
    op["generated"] = sorted(owned)
    return op


def verified_operations(assurance: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for record in assurance.get("records", []):
        for op_id in record.get("operations", []):
            out.setdefault(op_id, []).append(record["id"])
    return out


# -- validation -----------------------------------------------------------------------------


def _impl_type(locator: str) -> str | None:
    parts = locator.split("/")
    if len(parts) < 2 or not parts[-2].startswith("impl:"):
        return None
    header = parts[-2][len("impl:"):].rsplit("#", 1)[0]
    if header.startswith("<"):
        depth = 0
        for i, ch in enumerate(header):
            depth += {"<": 1, ">": -1}.get(ch, 0)
            if depth == 0:
                header = header[i + 1:]
                break
    if " for " in header:
        header = header.split(" for ", 1)[1]
    m = re.match(r"[A-Za-z_]\w*", header.strip())
    return m.group(0) if m else None


def _verification_test_problem(src: Sources, ref: str) -> str | None:
    """Why a verification-test selector names no test, or None when it does."""
    kind, _, name = ref.partition(":")
    if kind == "unit":
        return src.index.problem(ref, ("unit",))
    if kind == "python":
        rel, _, test = name.rpartition("::")
        path = src.root / rel
        if not rel.endswith(".py") or not path.is_file():
            return "names no Python file"
        found = re.search(rf"^\s*(?:async\s+)?def\s+{re.escape(test)}\b", path.read_text(encoding="utf-8"), re.M)
        return None if found else "names no test function"
    return "has an unknown verification-test kind"


def _test_exists(src: Sources, ref: str) -> bool:
    return src.index.problem(ref, ("unit", "adversarial", "kani")) is None


def _token_in(code: str, token: str) -> bool:
    return f'"{token}"' in code or re.search(rf"(?<![\w]){re.escape(token)}(?![\w])", code) is not None


def validate(src: Sources, data: dict) -> list[str]:
    errors: list[str] = []
    ops = data.get("operations", [])
    verified = verified_operations(src.assurance)
    record_ids = {r["id"] for r in src.assurance.get("records", [])}
    seen: set[str] = set()
    for op_id, recs in sorted(verified.items()):
        if not any(op.get("id") == op_id for op in ops):
            errors.append(f"{op_id}: verified by {recs} but has no operation record")
    for op in ops:
        oid = op.get("id", "<no id>")
        if oid in seen:
            errors.append(f"{oid}: duplicate record")
        seen.add(oid)
        allowed = set(KEY_FIELDS) | set(FIELDS) | set(OPTIONAL_KEYS) | {"generated"}
        missing = (set(KEY_FIELDS) | set(FIELDS) | {"generated"}) - set(op)
        extra = set(op) - allowed
        if missing or extra:
            errors.append(f"{oid}: missing {sorted(missing)} unexpected {sorted(extra)}")
            continue
        tests = op.get("verification_tests", [])
        if not isinstance(tests, list) or not all(isinstance(t, str) for t in tests):
            errors.append(f"{oid}: `verification_tests` is a list of test selectors")
            tests = []
        if len(set(tests)) != len(tests):
            errors.append(f"{oid}: `verification_tests` names a test twice")
        for ref in tests:
            problem = _verification_test_problem(src, ref)
            if problem is not None:
                errors.append(f"{oid}: verification test {ref!r} {problem}")
        if oid not in verified and not tests:
            errors.append(f"{oid}: no assurance record lists it in `operations` and no verification test justifies it; "
                          "records describe justified operations")
        # Attachment: the item exists, in the operation's crate (or Python package or specification
        # directory), under the operation's name.
        kind_of = item_kind(op)
        code = src.item_code(op["file"], op["item"])
        if kind_of != "rust":
            if _foreign_id(op) != oid:
                errors.append(f"{oid}: a {kind_of} record is keyed {_foreign_id(op)!r} by its file {op['file']} and item {op['item']}")
            if code is None:
                errors.append(f"{oid}: no {kind_of} item {op['item']} in {op['file']}")
                code = ""
        else:
            crate = oid.split("::")[0]
            if not op["file"].startswith(f"crates/{crate.replace('_', '-')}/src/"):
                errors.append(f"{oid}: {op['file']} is not in crate {crate}")
            if code is None:
                errors.append(f"{oid}: no Rust item {op['item']} in {op['file']}")
                code = ""
            else:
                name = op["item"].rsplit("/", 1)[-1]
                kind, _, rest = name.partition(":")
                if kind != "fn" or rest.rsplit("#", 1)[0] != oid.rsplit("::", 1)[-1]:
                    errors.append(f"{oid}: item {op['item']} is not fn {oid.rsplit('::', 1)[-1]}")
                impl_type = _impl_type(op["item"])
                segments = oid.split("::")
                if impl_type is not None and (len(segments) < 3 or segments[-2] != impl_type):
                    errors.append(f"{oid}: item {op['item']} is a method of {impl_type}, not of {segments[-2]}")
        # Every assurance record whose checks bind the item lists the operation.
        for record in src.assurance.get("records", []):
            if _binds(record, op) and oid not in record.get("operations", []):
                errors.append(f"{oid}: assurance record {record['id']} binds its item but does not list it in `operations`")
        # Fields: present, typed, non-empty unless a reason says why.
        empty = op.get("empty", {})
        if not isinstance(empty, dict):
            errors.append(f"{oid}: `empty` maps a field to the reason it is empty")
            empty = {}
        for field, reason in empty.items():
            if field not in MAY_BE_EMPTY:
                errors.append(f"{oid}: `{field}` may not be empty; no reason excuses it")
            elif op.get(field):
                errors.append(f"{oid}: `{field}` is not empty but `empty.{field}` gives a reason")
            if not isinstance(reason, str) or not reason.strip():
                errors.append(f"{oid}: `empty.{field}` states no reason")
        for field in ("output", "transformation"):
            if not isinstance(op[field], str) or not op[field].strip():
                errors.append(f"{oid}: `{field}` is empty")
        for field in LIST_FIELDS:
            value = op[field]
            if not isinstance(value, list):
                errors.append(f"{oid}: `{field}` must be a list")
            elif not value and field not in empty:
                errors.append(f"{oid}: `{field}` is empty without a stated reason (empty.{field})")
        for text in [*op["inputs"], *op["limitations"]]:
            if not isinstance(text, str) or not text.strip():
                errors.append(f"{oid}: blank entry in inputs or limitations")
        for premise in op["premises"]:
            if not isinstance(premise, dict) or not set(premise) >= PREMISE_KEYS or set(premise) - PREMISE_KEYS - PREMISE_OPTIONAL:
                errors.append(f"{oid}: a premise is {{premise, refused_with [item] | unchecked, tests?}}: {premise!r}")
                continue
            if not premise["premise"].strip():
                errors.append(f"{oid}: blank premise")
            enforced = [k for k in ("refused_with", "unchecked") if k in premise]
            if len(enforced) != 1:
                errors.append(f"{oid}: premise {premise['premise']!r} names exactly one of refused_with or unchecked")
            elif "refused_with" in premise:
                where = premise.get("item", op["item"])
                where_code = code if where == op["item"] else src.item_code(op["file"], where)
                if where_code is None:
                    errors.append(f"{oid}: no Rust item {where} in {op['file']}")
                elif not _token_in(where_code, premise["refused_with"]):
                    errors.append(f"{oid}: refusal token {premise['refused_with']!r} does not occur in {where}")
            elif "item" in premise:
                errors.append(f"{oid}: premise {premise['premise']!r} names an item but no refusal token")
            elif "unchecked" in premise and not premise["unchecked"].strip():
                errors.append(f"{oid}: premise {premise['premise']!r} is unchecked without a reason")
            for ref in premise.get("tests", []):
                if not _test_exists(src, ref):
                    errors.append(f"{oid}: test {ref!r} does not exist")
        for obligation in op["obligations"]:
            if not isinstance(obligation, dict) or set(obligation) != OBLIGATION_KEYS:
                errors.append(f"{oid}: an obligation is {{obligation, carried_in}}: {obligation!r}")
                continue
            if not obligation["obligation"].strip():
                errors.append(f"{oid}: blank obligation")
            if not _token_in(code, obligation["carried_in"]):
                errors.append(f"{oid}: obligation carrier {obligation['carried_in']!r} does not occur in {op['item']}")
        route = op.get("route")
        if route is not None and route not in src.routes:
            errors.append(f"{oid}: route {route!r} is not a PlanRoute or program family of the lowering registry")
        # Generated fields are what the sources say now.
        expected = generate(src, op)
        for field in expected["generated"]:
            if op.get(field) != expected[field]:
                errors.append(f"{oid}: generated field `{field}` is stale; run python3 scripts/operation_records.py --write")
        if oid in verified and not expected["implementation"]["bound_by"]:
            errors.append(f"{oid}: no check binds its item by digest, so editing it stales nothing; "
                          "add it to a check's rust_items or model_items")
        if op["generated"] != expected["generated"]:
            errors.append(f"{oid}: `generated` must be {expected['generated']}")
        for entry in op["justification"]:
            if "record" in entry and entry["record"] not in record_ids:
                errors.append(f"{oid}: assurance record {entry['record']!r} does not exist")
    return errors


# -- rendering ------------------------------------------------------------------------------


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_value(x)}" for k, x in v.items()) + " }"
    raise Problem(f"cannot write {v!r}")


def _field(key: str, v) -> list[str]:
    if isinstance(v, list) and v and (isinstance(v[0], dict) or len(_value(v)) > 80):
        return [f"{key} = ["] + [f"    {_value(x)}," for x in v] + ["]"]
    return [f"{key} = {_value(v)}"]


def render(data: dict) -> str:
    out = [HEADER]
    for op in data.get("operations", []):
        out.append("[[operations]]")
        for key in (*KEY_FIELDS, "route", "verification_tests", "generated", *FIELDS, "empty"):
            if key in op:
                out += _field(key, op[key])
        out.append("")
    return "\n".join(out)


def _skeleton(src: Sources, op_id: str) -> dict:
    """A record for a newly verified operation, located from the assurance records' Rust items
    when they name it, its hand-written fields left for an author to fill."""
    name = op_id.rsplit("::", 1)[-1]
    file, item = "", ""
    for record in src.assurance.get("records", []):
        if op_id not in record.get("operations", []):
            continue
        for check in record["checks"]:
            for binding in check.get("rust_items", []):
                for locator in binding["items"]:
                    if locator.rsplit("/", 1)[-1].startswith(f"fn:{name}#"):
                        file, item = binding["file"], locator
    return {"id": op_id, "file": file, "item": item, "inputs": [], "output": "", "premises": [],
            "transformation": "", "justification": [], "implementation": {}, "obligations": [],
            "limitations": [], "generated": []}


def write(root: Path = REPO_ROOT) -> int:
    src = Sources(root)
    data = load_toml(root / RECORDS) if (root / RECORDS).is_file() else {"operations": []}
    ops = data.get("operations", [])
    known = {op["id"] for op in ops}
    ops += [_skeleton(src, op_id) for op_id in sorted(verified_operations(src.assurance)) if op_id not in known]
    data["operations"] = [generate(src, op) for op in ops]
    (root / RECORDS).write_text(render(data), encoding="utf-8")
    print(f"operation records: {len(data['operations'])} written")
    return 0


def errors(root: Path = REPO_ROOT) -> list[str]:
    """Every problem of the operation records at `root`, including a layout `--write` would change."""
    src = Sources(root)
    text = (root / RECORDS).read_text(encoding="utf-8")
    data = load_toml(root / RECORDS)
    found = validate(src, data)
    if not found and render(data) != text:
        found.append(f"{RECORDS} is not in the layout --write produces; run python3 scripts/operation_records.py --write")
    return found


def check(root: Path = REPO_ROOT) -> int:
    found = errors(root)
    for error in found:
        print(f"operation records: {error}", file=sys.stderr)
    if not found:
        print(f"operation records: {len(load_toml(root / RECORDS)['operations'])} verified operations described")
    return 1 if found else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["check"]:
        return check()
    if argv[:1] == ["--write"]:
        return write()
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
