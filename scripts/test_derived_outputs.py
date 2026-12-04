"""The files assurance writes from records or runs bind neither the trace key nor any record.

`derived_outputs.TRACE_OUTPUTS` lists what the post-trace generators regenerate from the
trace. These tests fail when a generator writes a file the list does not declare (so the trace
key would still watch it), and when the trace key hashes a declared file's content.

`derived_outputs.ASSURANCE_OUTPUTS` lists every file an assurance step writes from records or
runs. These tests fail when one of `ASSURANCE_GENERATORS` writes a file the module does not
declare, when a listed file is not its generator's, and when a verification, measurement,
probe, formal or surface binding, or a test fingerprint, hashes a listed file.
"""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import ast
import json
import posixpath
import fnmatch
import importlib
import tempfile
import unittest
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import derived_outputs
from evidence_trace_receipts import TRACE_OUTPUT, TraceInputs
from test_verification_records import Fixture

ROOT = Path(__file__).resolve().parents[1]
WRITERS = {"write_text", "write_bytes", "atomic_json", "write_snapshot"}
# Writers whose written path is not their first argument: name -> argument index.
PATH_ARGUMENT = {"_compare_or_write": 1}
# A path segment built at run time.
ANY = "*"


class _Unresolved(Exception):
    pass


class _Parameter(Exception):
    """The written path is a parameter: the function is a helper, judged at its callers."""


class _Temporary(Exception):
    """The written path is a temporary file, moved into place by a later, resolved write."""


class _Many(Exception):
    """The written path is a loop variable over several paths."""

    def __init__(self, paths: list[str]):
        super().__init__(paths)
        self.paths = paths


def _temporaries(fn: ast.FunctionDef | None) -> set[str]:
    """Names bound by `with tempfile.NamedTemporaryFile(...) as name` in `fn`."""
    found = set()
    for node in ast.walk(fn) if fn is not None else ():
        if isinstance(node, ast.With):
            for item in node.items:
                call = item.context_expr
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                        and call.func.attr == "NamedTemporaryFile"
                        and isinstance(item.optional_vars, ast.Name)):
                    found.add(item.optional_vars.id)
    return found


def _loop_values(name: str, fn: ast.FunctionDef | None) -> list[ast.AST] | None:
    """The values `name` takes in `for name[, ...] in <literal>[.items()]` in `fn`."""
    for node in ast.walk(fn) if fn is not None else ():
        if not isinstance(node, ast.For):
            continue
        target = node.target
        first = target.elts[0] if isinstance(target, ast.Tuple) and target.elts else target
        if not (isinstance(first, ast.Name) and first.id == name):
            continue
        source = node.iter
        if isinstance(source, ast.Call) and isinstance(source.func, ast.Attribute) and source.func.attr == "items":
            source = source.func.value
        if isinstance(source, ast.Name):
            assigned = [n.value for n in ast.walk(fn) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == source.id for t in n.targets)]
            source = assigned[-1] if assigned else source
        if isinstance(source, ast.Dict):
            return list(source.keys)
        if isinstance(source, (ast.Tuple, ast.List)):
            return [e.elts[0] if isinstance(e, ast.Tuple) else e for e in source.elts]
    return None


def _functions(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def _enclosing(tree: ast.Module, node: ast.AST) -> ast.FunctionDef | None:
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and any(n is node for n in ast.walk(fn)):
            inner = [f for f in ast.walk(fn) if f is not fn and isinstance(f, ast.FunctionDef)
                     and any(n is node for n in ast.walk(f))]
            if not inner:
                return fn
    return None


def _resolve(expr: ast.AST, module, tree: ast.Module, fn: ast.FunctionDef | None, depth: int = 0) -> str:
    """The repository-relative path `expr` writes, with `*` for a segment built at run time."""
    if depth > 8:
        raise _Unresolved(ast.unparse(expr))
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.JoinedStr):
        return ANY
    if isinstance(expr, ast.Name):
        if fn is not None:
            if expr.id == "root" and expr.id in {a.arg for a in fn.args.args + fn.args.kwonlyargs}:
                # By convention every generator's `root` parameter is the repository root.
                return "."
            if expr.id in {a.arg for a in fn.args.args + fn.args.kwonlyargs}:
                raise _Parameter(expr.id)
            values = _loop_values(expr.id, fn)
            if values is not None:
                raise _Many([_resolve(value, module, tree, fn, depth + 1) for value in values])
            assigned = [n.value for n in ast.walk(fn) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == expr.id for t in n.targets)]
            if assigned:
                return _resolve(assigned[-1], module, tree, fn, depth + 1)
        if hasattr(module, expr.id):
            return _as_rel(getattr(module, expr.id))
        raise _Unresolved(expr.id)
    if isinstance(expr, ast.Attribute):
        if isinstance(expr.value, ast.Name) and expr.value.id == "self" and expr.attr == "root":
            return "."
        if isinstance(expr.value, ast.Name) and expr.value.id in _temporaries(fn):
            raise _Temporary(ast.unparse(expr))
        if isinstance(expr.value, ast.Name) and not hasattr(module, expr.value.id):
            try:  # a module the function imports locally
                return _as_rel(getattr(importlib.import_module(expr.value.id), expr.attr))
            except (ImportError, AttributeError) as exc:
                raise _Unresolved(ast.unparse(expr)) from exc
        try:
            return _as_rel(eval(compile(ast.Expression(expr), "<path>", "eval"), vars(module)))
        except Exception as exc:
            raise _Unresolved(ast.unparse(expr)) from exc
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        left = _resolve(expr.left, module, tree, fn, depth + 1)
        right = _resolve(expr.right, module, tree, fn, depth + 1)
        return posixpath.normpath(f"{left}/{right}")
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name) and func.id == "Path" and len(expr.args) == 1:
            return _resolve(expr.args[0], module, tree, fn, depth + 1)
        if isinstance(func, ast.Attribute) and func.attr in ("with_suffix", "with_name"):
            return _resolve(func.value, module, tree, fn, depth + 1).rsplit("/", 1)[0] + "/" + ANY
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "self":
            methods = [m for c in tree.body if isinstance(c, ast.ClassDef) for m in c.body
                       if isinstance(m, ast.FunctionDef) and m.name == func.attr]
            returns = [n.value for m in methods for n in ast.walk(m) if isinstance(n, ast.Return) and n.value is not None]
            if len(methods) == 1 and len(returns) == 1:
                return _resolve(returns[0], module, tree, methods[0], depth + 1)
        if isinstance(func, ast.Name) and func.id in _functions(tree):
            callee = _functions(tree)[func.id]
            returns = [n.value for n in ast.walk(callee) if isinstance(n, ast.Return) and n.value is not None]
            if len(returns) == 1:
                return _resolve(returns[0], module, tree, callee, depth + 1)
    raise _Unresolved(ast.unparse(expr))


def _as_rel(value) -> str:
    path = Path(value)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError as exc:
        raise _Unresolved(str(value)) from exc


def generator_writes(generators=None) -> tuple[dict[str, list[str]], list[str]]:
    """Path written -> the write sites, over the generators (the post-trace ones by default);
    and the sites whose path this test cannot resolve."""
    writes: dict[str, list[str]] = {}
    unresolved: list[str] = []
    for name in derived_outputs.POST_TRACE_GENERATORS if generators is None else generators:
        module = importlib.import_module(name)
        source = Path(module.__file__)
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id in WRITERS and node.args:
                target = node.args[0]
            elif isinstance(func, ast.Name) and len(node.args) > PATH_ARGUMENT.get(func.id, len(node.args)):
                target = node.args[PATH_ARGUMENT[func.id]]
            elif (isinstance(func, ast.Attribute) and func.attr == "replace" and len(node.args) == 2
                  and isinstance(func.value, ast.Name) and func.value.id == "os"):
                target = node.args[1]
            elif isinstance(func, ast.Attribute) and func.attr in WRITERS:
                target = func.value
            else:
                continue
            site = f"{source.name}:{node.lineno}"
            try:
                paths = [_resolve(target, module, tree, _enclosing(tree, node))]
            except _Many as many:
                paths = many.paths
            except (_Parameter, _Temporary):
                continue
            except _Unresolved as exc:
                unresolved.append(f"{site}: {exc}")
                continue
            for path in paths:
                writes.setdefault(posixpath.normpath(path), []).append(site)
    return writes, unresolved


def declared(path: str) -> bool:
    if path in derived_outputs.TRACE_OUTPUTS or path in derived_outputs.SOURCE_OUTPUTS:
        return True
    # The trace's own receipts and lists, and the release notes no build reads.
    return any(fnmatch.fnmatch(path, f"{base}/*")
               for base in ("target", derived_outputs.RELEASE_NOTES_DIR))


class GeneratorWrites(unittest.TestCase):
    def test_every_post_trace_write_is_declared(self):
        writes, unresolved = generator_writes()
        self.assertEqual(unresolved, [], "a post-trace write whose path this test cannot resolve")
        undeclared = {path: sites for path, sites in writes.items() if not declared(path)}
        self.assertEqual(undeclared, {}, "declare the output in derived_outputs.TRACE_OUTPUTS "
                         "(written from the trace) or SOURCE_OUTPUTS (from the sources alone)")
        # The resolver finds the outputs the generators are known to write.
        for path in (derived_outputs.MEASUREMENT_STANDING, derived_outputs.UNIT_INDEX,
                     derived_outputs.EVIDENCE_LINKS, derived_outputs.VERIFICATION_TESTS):
            self.assertIn(path, writes)

    def test_trace_key_hashes_no_trace_output(self):
        with patch("evidence_fingerprint.load_metadata", return_value={"packages": []}):
            inputs = TraceInputs(ROOT)
        for rel in sorted(derived_outputs.TRACE_OUTPUTS):
            self.assertEqual(inputs._digest(ROOT / rel), TRACE_OUTPUT, rel)
            self.assertNotIn(ROOT / rel, inputs.file_states, rel)
        for rel in sorted(derived_outputs.SOURCE_OUTPUTS):
            self.assertNotEqual(inputs._digest(ROOT / rel), TRACE_OUTPUT, rel)


def assurance_declared(path: str) -> bool:
    """A write of an assurance generator: an assurance output, a source output, or a file no
    build and no record reads."""
    return (derived_outputs.unbound(path) or path in derived_outputs.SOURCE_OUTPUTS
            or any(fnmatch.fnmatch(path, f"{base}/*") for base in ("target", derived_outputs.RELEASE_NOTES_DIR)))


def _module_paths(name: str) -> set[str]:
    """Repository paths a module names in its module-level constants."""
    found = set()
    for value in vars(importlib.import_module(name)).values():
        if isinstance(value, (str, Path)) and str(value):
            try:
                found.add(posixpath.normpath(_as_rel(value)))
            except _Unresolved:
                continue
    return found


class AssuranceOutputs(unittest.TestCase):
    def test_every_assurance_generator_write_is_declared(self):
        writes, unresolved = generator_writes(derived_outputs.ASSURANCE_GENERATORS)
        self.assertEqual(unresolved, [], "an assurance write whose path this test cannot resolve")
        undeclared = {path: sites for path, sites in writes.items() if not assurance_declared(path)}
        self.assertEqual(undeclared, {}, "declare the output in derived_outputs.ASSURANCE_OUTPUTS "
                         "(written from records or runs) or SOURCE_OUTPUTS (from the sources alone)")

    def test_each_listed_output_is_written_by_its_generator(self):
        outputs = {**derived_outputs.ASSURANCE_OUTPUTS, **derived_outputs.ASSURANCE_OUTPUT_DIRS}
        for path, generator in sorted(outputs.items()):
            writes, _ = generator_writes([generator])
            written = {w.removesuffix("/*") for w in writes}
            self.assertTrue(path in written or path in _module_paths(generator),
                            f"{generator} neither writes nor names {path}")

    def test_the_standing_and_snapshot_tables_are_listed(self):
        for path in (derived_outputs.SURFACE_STANDING, derived_outputs.MEASUREMENT_STANDING,
                     derived_outputs.COVERAGE_SNAPSHOT, derived_outputs.UNIT_STATUS_SNAPSHOT,
                     derived_outputs.UNIT_INDEX, derived_outputs.GRAPHLESS_CLAIMS):
            self.assertTrue(derived_outputs.unbound(path), path)
        for path in derived_outputs.SOURCE_OUTPUTS:
            self.assertFalse(derived_outputs.unbound(path), path)


class NoRecordBindsAnAssuranceOutput(unittest.TestCase):
    """Every binding path leaves out the files assurance writes from records or runs."""

    OUTPUT = derived_outputs.SURFACE_STANDING
    READER = "crates/antecedent-io-core/src/release_standing.rs"

    def setUp(self):
        import evidence_manifests as em

        self.em = em
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "assurance/measurement").mkdir(parents=True)
        self.write("tools/evidence-analyzer/pin.toml", 'release = "1.85.1"\ncommit = "abc"\n')
        self.write(self.OUTPUT, 'const STANDING: &[&str] = &["one"];\n')
        self.write(self.READER, 'fn reads() -> usize { 1 }\n')
        self.binding = {"kind": "verification", "key": "crate::test", "fingerprint": "f", "measurement": None}

    def write(self, rel, text):
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def current(self, inputs) -> bool:
        em = self.em
        manifest = {"schema": 1, "normalization": em.NORMALIZATION, "record": self.binding,
                    "compiler": {"release": "1.85.1", "commit": "abc"}, "analyzer": em.ANALYZER,
                    "inputs": inputs, "fallbacks": []}
        ref, _, _ = em.store_manifest(self.root, manifest)
        return em.Checker(self.root, {}).check(self.binding, ref)["current"]

    def entry(self, kind, rel):
        return {"kind": kind, "path": rel, "role": "compile",
                "digest": self.em.Checker(self.root, {}).input_digest(kind, rel)}

    def items(self, rel, *, listed=True):
        """The item entries of a record that executed `rel`'s function."""
        import evidence_items as ei
        import evidence_objects as eo

        inventory = ei.Inventory.read([json.dumps({"t": "mod", "key": "r#", "file": rel, "chain": [],
                                                   "parent": None, "name": ""})])
        selection = ei.Selection(self.root, inventory)
        text = (self.root / rel).read_text(encoding="utf-8")
        selection.execute(rel, text.index("{"))
        with patch.object(ei, "unbound", derived_outputs.unbound if listed else (lambda _: False)):
            entries, tables = selection.entries(self.em.Checker(self.root, {}), ["crates"], "crates")
        eo.write(self.root, tables)
        return [e for e in entries if e["kind"] == "rust_items"]

    def test_a_stored_input_on_an_output_never_flags(self):
        self.write(self.OUTPUT, 'fn standing() -> usize { 1 }\n')
        # As a manifest stored before the file was listed would bind it.
        stored = [self.entry("evidence_file", self.OUTPUT), self.entry("file", self.OUTPUT),
                  *self.items(self.OUTPUT, listed=False), self.entry("evidence_file", self.READER)]
        self.assertTrue(any(e["kind"] == "rust_items" for e in stored))
        self.assertTrue(self.current(stored))
        self.write(self.OUTPUT, 'fn standing() -> usize { 2 }\n')
        self.assertTrue(self.current(stored))
        self.write(self.READER, 'fn reads() -> usize { 2 }\n')
        self.assertFalse(self.current(stored))

    def test_an_earned_selection_binds_no_output(self):
        self.write(self.OUTPUT, 'fn standing() -> usize { 1 }\n')
        self.assertEqual(self.items(self.OUTPUT), [])
        self.assertEqual([e["path"] for e in self.items(self.READER)], [self.READER])

    def test_a_tree_leaves_the_outputs_out(self):
        directory = str(PurePosixPath(derived_outputs.GRAPHLESS_CLAIMS).parent)
        self.write(derived_outputs.GRAPHLESS_CLAIMS, "pub(crate) const ROWS: &[&str] = &[];\n")
        tree = self.entry("tree", directory)
        self.write(derived_outputs.GRAPHLESS_CLAIMS, 'pub(crate) const ROWS: &[&str] = &["x"];\n')
        self.assertTrue(self.current([tree]))
        self.write(self.READER, 'fn reads() -> usize { 3 }\n')
        self.assertFalse(self.current([tree]))

    def test_a_guard_reads_no_output(self):
        import evidence_items as ei

        checker = self.em.Checker(self.root, {})
        files = ei._rust_files(checker, ["crates"])
        self.assertIn(self.READER, files)
        self.assertNotIn(self.OUTPUT, files)

    def test_a_test_fingerprint_hashes_every_output_as_one_constant(self):
        from evidence_fingerprint import ASSURANCE_OUTPUT, file_digest

        for rel in sorted(derived_outputs.ASSURANCE_OUTPUTS):
            self.write(rel, "any\n")
            self.assertEqual(file_digest(self.root / rel, self.root), ASSURANCE_OUTPUT, rel)
        self.assertNotEqual(file_digest(self.root / self.READER, self.root), ASSURANCE_OUTPUT)

    def test_a_surface_record_binds_no_output(self):
        import surfaces
        from evidence_fingerprint import file_digest

        fingerprints = object.__new__(surfaces.Fingerprints)
        fingerprints.root, fingerprints.digest = self.root, file_digest
        bound = fingerprints._files([self.root / self.OUTPUT, self.root / self.READER])
        self.assertEqual(list(bound), [self.READER])

    def test_a_formal_receipt_binds_no_output(self):
        import formal_receipts

        files, _ = formal_receipts.crate_sources(self.em.Checker(self.root, {}), "antecedent-io-core")
        self.assertNotIn(self.OUTPUT, files)


class TraceKey(Fixture):
    def key(self) -> str:
        with patch("evidence_fingerprint.load_metadata", return_value=self.metadata):
            inputs = TraceInputs(self.root)
        return inputs.target_key("top", self.root / "crates/top/tests/t.rs", (), [], [], {})

    def test_a_regenerated_trace_output_keeps_the_key_and_a_source_does_not(self):
        self.write("crates/leaf/src/lib.rs",
                   'include!("../data/standing.rs");\ninclude!("../data/table.rs");\n')
        self.write("crates/leaf/data/standing.rs", "const OWED: &[&str] = &[];\n")
        self.write("crates/leaf/data/table.rs", "const TABLE: &[&str] = &[];\n")
        outputs = derived_outputs.TRACE_OUTPUTS | {"crates/leaf/data/standing.rs"}
        with patch.object(derived_outputs, "TRACE_OUTPUTS", outputs):
            original = self.key()
            self.write("crates/leaf/data/standing.rs", 'const OWED: &[&str] = &["capability:x"];\n')
            self.assertEqual(self.key(), original)
            self.write("crates/leaf/data/table.rs", 'const TABLE: &[&str] = &["x"];\n')
            self.assertNotEqual(self.key(), original)


if __name__ == "__main__":
    unittest.main()
