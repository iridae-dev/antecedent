#!/usr/bin/env python3
"""Discover producer-owned evidence units at the Python result boundary."""

from __future__ import annotations

import ast
import functools
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANNOTATION = "_direct_evidence.producer"
CALIBRATION_REASONS = {"no_interval_reported", "estimator_grid_not_measured"}


def field(node: ast.ClassDef, name: str) -> ast.AnnAssign | None:
    return next(
        (
            member
            for member in node.body
            if isinstance(member, ast.AnnAssign)
            and isinstance(member.target, ast.Name)
            and member.target.id == name
        ),
        None,
    )


def imported_names(tree: ast.Module) -> dict[str, tuple[str, str]]:
    return {
        alias.asname or alias.name: (node.module or "", alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }


def owner(node: ast.AST, parents: dict[ast.AST, ast.AST], kind):
    while node in parents:
        node = parents[node]
        if isinstance(node, kind):
            return node
    return None


def qualified(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> str:
    names = [node.name]
    while scope := owner(node, parents, (ast.FunctionDef, ast.ClassDef)):
        names.append(scope.name)
        node = scope
    return ".".join(reversed(names))


def native_calls(
    function: ast.FunctionDef, imports: dict[str, tuple[str, str]]
) -> set[str]:
    def native_name(expression: ast.AST) -> str | None:
        if isinstance(expression, ast.Name):
            module, name = imports.get(expression.id, ("", ""))
            if module.rsplit(".", 1)[-1] == "_native":
                return name
        if (
            isinstance(expression, ast.Attribute)
            and ast.unparse(expression.value) == "_native"
        ):
            return expression.attr
        return None

    native = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Call):
            if name := native_name(node.func):
                native.add(name)
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "_call"
                and node.args
                and (name := native_name(node.args[0]))
            ):
                native.add(name)
    return native


def read_claims(root: Path) -> tuple[dict[tuple[str, str], dict], list[str]]:
    package = root / "python" / "antecedent"
    trees = {
        file.relative_to(root).as_posix(): ast.parse(file.read_text(encoding="utf-8"))
        for file in sorted(package.rglob("*.py"))
    }
    result_shapes = {}
    for path, tree in trees.items():
        for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
            status = field(cls, "support_status")
            value = (
                ast.unparse(status.value) if status and status.value is not None else ""
            )
            if field(cls, "direct_evidence") or (
                value.startswith("_direct_status.")
                and value != "_direct_status.NOT_ASSESSED"
            ):
                result_shapes[(Path(path).stem, cls.name)] = path, cls

    native_paths = defaultdict(list)
    names = re.compile(
        r"^\s*(?:pub(?:\([^\n]*\))?\s+)?fn\s+([a-z_][a-z_0-9]*)\s*\(", re.MULTILINE
    )
    exposed = re.compile(r"wrap_pyfunction!\(\s*([a-z_][a-z_0-9]*)\s*,")
    for source in sorted((root / "python" / "src").rglob("*.rs")):
        content = source.read_text(encoding="utf-8")
        bridge_names = set(exposed.findall(content))
        for name in (name for name in names.findall(content) if name in bridge_names):
            native_paths[name].append(f"{source.relative_to(root).as_posix()}::{name}")

    found = {}
    problems = []
    for path, tree in trees.items():
        parents = {
            child: node
            for node in ast.walk(tree)
            for child in ast.iter_child_nodes(node)
        }
        imports = imported_names(tree)
        results = {
            name: value
            for (module, name), value in result_shapes.items()
            if module == Path(path).stem
        }
        for alias, (module, name) in imports.items():
            if (module.rsplit(".", 1)[-1], name) in result_shapes:
                results[alias] = result_shapes[module.rsplit(".", 1)[-1], name]

        factories = defaultdict(set)
        # _from_raw only projects an already executed native result. Its unit is the one carried
        # by that result. Calculations that create a new scientific answer declare their own unit.
        if path != "python/antecedent/_from_raw.py":
            for call in ast.walk(tree):
                if not isinstance(call, ast.Call) or not isinstance(
                    call.func, ast.Name
                ):
                    continue
                if call.func.id in results:
                    function = owner(call, parents, ast.FunctionDef)
                    if function is not None:
                        factories[function].add(call.func.id)

        annotations = {
            node: [
                decorator
                for decorator in node.decorator_list
                if isinstance(decorator, ast.Call)
                and ast.unparse(decorator.func) == ANNOTATION
            ]
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        for function, declared in annotations.items():
            result_names = factories.get(function, set())
            where = f"{path}::{qualified(function, parents)}"
            if not result_names and not declared:
                continue
            if len(result_names) != 1 or len(declared) != 1:
                problems.append(
                    f"{where}: each direct result factory needs one producer annotation and one result shape"
                )
                continue
            result_path, result_cls = results[next(iter(result_names))]
            if field(result_cls, "direct_evidence") is None:
                problems.append(
                    f"{where}: result {result_cls.name} cannot carry direct evidence"
                )
                continue
            try:
                args = {
                    kw.arg: ast.literal_eval(kw.value) for kw in declared[0].keywords
                }
                native = args["native"]
                reason = args["calibration_reason"]
                truth = args.get("known_truth")
                performance = args.get("performance")
                fixtures = args.get("fixtures", ())
                if declared[0].args or set(args) - {
                    "native",
                    "calibration_reason",
                    "known_truth",
                    "performance",
                    "fixtures",
                }:
                    raise ValueError("unexpected producer metadata")
                if (
                    not isinstance(native, tuple)
                    or len(set(native)) != len(native)
                    or set(native) != native_calls(function, imports)
                ):
                    raise ValueError(
                        "native binding differs from the calls the producer makes"
                    )
                if any(len(native_paths[name]) != 1 for name in native):
                    raise ValueError("native binding must name an exact Rust function")
                if reason not in CALIBRATION_REASONS:
                    raise ValueError("producer needs a calibration reason")
                for purpose, cited in (
                    ("known_truth", truth),
                    ("performance", performance),
                ):
                    if cited is None:
                        continue
                    if (
                        not isinstance(cited, tuple)
                        or len(cited) != 2
                        or not all(isinstance(value, str) and value for value in cited)
                    ):
                        raise ValueError(
                            f"{purpose} must name a test file and exact function"
                        )
                    exact_python_assertion(root, *cited)
                if not isinstance(fixtures, tuple) or not all(
                    isinstance(path, str)
                    and path
                    and not Path(path).is_absolute()
                    and ".." not in Path(path).parts
                    and (root / path).exists()
                    for path in fixtures
                ):
                    raise ValueError("fixtures must name repository paths")
            except (ValueError, TypeError, KeyError) as error:
                problems.append(f"{where}: {error}")
                continue
            module = Path(path).relative_to("python/antecedent").with_suffix("")
            qualified_name = ".".join(
                part.lstrip("_").lower()
                for part in qualified(function, parents).split(".")
            )
            ident = f"direct.{'.'.join(module.parts)}.{qualified_name}"
            key = "direct", ident
            if key in found:
                problems.append(f"{where}: duplicate direct unit {ident}")
                continue
            row = {
                "id": ident,
                "producer": where,
                "result": f"{result_path}::{result_cls.name}",
                "native": [native_paths[name][0] for name in native],
                "calibration_reason": reason,
                "claim": ast.get_docstring(function)
                or ast.get_docstring(result_cls)
                or result_cls.name,
            }
            if truth:
                row.update(
                    evidence_test=truth[0],
                    evidence_assertion=truth[1],
                    fixtures=list(fixtures),
                )
            if performance:
                row["performance"] = list(performance)
            found[key] = row
    return found, problems


def exact_python_assertion(root: Path, path: str, name: str) -> None:
    test = Path(path)
    if (
        test.is_absolute()
        or ".." in test.parts
        or test.suffix != ".py"
        or test.parts[:2] != ("python", "tests")
    ):
        raise ValueError("direct known truth must name a test file in python/tests")
    if (
        not name.isidentifier()
        or not name.startswith("test_")
        or not (root / test).is_file()
    ):
        raise ValueError(
            "direct known truth must name an existing top-level test function"
        )
    tests = [
        node
        for node in ast.parse((root / test).read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(tests) != 1:
        raise ValueError("direct known truth does not resolve to one function")
    if tests[0].decorator_list:
        raise ValueError("direct exact assertions cannot use test decorators")
    args = tests[0].args
    if args.posonlyargs or args.args or args.vararg or args.kwonlyargs or args.kwarg:
        raise ValueError("direct exact assertions take no fixture arguments")


@functools.cache
def claims(root: Path = ROOT) -> dict[tuple[str, str], dict]:
    found, problems = read_claims(root)
    if problems:
        raise ValueError("\n".join(problems))
    return found


def scientific_rows(root: Path) -> list[dict]:
    grouped = {}
    for (_, unit), row in claims(root).items():
        if "evidence_test" not in row:
            continue
        test, assertion = row["evidence_test"], row["evidence_assertion"]
        item = grouped.setdefault(
            (test, assertion),
            {
                "id": f"direct::{test}::{assertion}",
                "evidence_test": test,
                "evidence_assertion": assertion,
                "fixtures": set(),
                "roles": ["scientific"],
                "direct_units": [],
            },
        )
        item["direct_units"].append(unit)
        item["fixtures"].update(row.get("fixtures", []))
        item["fixtures"].add(row["producer"].split("::", 1)[0])
        item["fixtures"].update(entry.split("::", 1)[0] for entry in row["native"])
    return [
        {
            **row,
            "fixtures": sorted(row["fixtures"]),
            "direct_units": sorted(row["direct_units"]),
        }
        for row in grouped.values()
    ]


if __name__ == "__main__":
    found, problems = read_claims(ROOT)
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    if not problems:
        print(f"direct producers: {len(found)} units")
    raise SystemExit(bool(problems))
