"""The files the steps after an evidence trace write are never inputs of its key.

`derived_outputs.TRACE_OUTPUTS` lists what the post-trace generators regenerate from the
trace. These tests fail when a generator writes a file the list does not declare (so the trace
key would still watch it), and when the trace key hashes a declared file's content.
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
import posixpath
import fnmatch
import importlib
import unittest
from pathlib import Path
from unittest.mock import patch

import derived_outputs
from evidence_trace_receipts import TRACE_OUTPUT, TraceInputs
from test_verification_records import Fixture

ROOT = Path(__file__).resolve().parents[1]
WRITERS = {"write_text", "write_bytes", "atomic_json", "write_snapshot"}
# A path segment built at run time.
ANY = "*"


class _Unresolved(Exception):
    pass


class _Parameter(Exception):
    """The written path is a parameter: the function is a helper, judged at its callers."""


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
            if expr.id in {a.arg for a in fn.args.args + fn.args.kwonlyargs}:
                raise _Parameter(expr.id)
            assigned = [n.value for n in ast.walk(fn) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == expr.id for t in n.targets)]
            if assigned:
                return _resolve(assigned[-1], module, tree, fn, depth + 1)
        if hasattr(module, expr.id):
            return _as_rel(getattr(module, expr.id))
        raise _Unresolved(expr.id)
    if isinstance(expr, ast.Attribute):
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


def generator_writes() -> tuple[dict[str, list[str]], list[str]]:
    """Path written -> the write sites, over the post-trace generators; and unresolved sites."""
    writes: dict[str, list[str]] = {}
    unresolved: list[str] = []
    for name in derived_outputs.POST_TRACE_GENERATORS:
        module = importlib.import_module(name)
        source = Path(module.__file__)
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id in WRITERS and node.args:
                target = node.args[0]
            elif isinstance(func, ast.Attribute) and func.attr in WRITERS:
                target = func.value
            else:
                continue
            site = f"{source.name}:{node.lineno}"
            try:
                writes.setdefault(_resolve(target, module, tree, _enclosing(tree, node)), []).append(site)
            except _Parameter:
                continue
            except _Unresolved as exc:
                unresolved.append(f"{site}: {exc}")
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
