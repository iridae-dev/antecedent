"""What a build recipe says, apart from how it is written.

A record names the Nix recipes, the flake lock and the policy code its build was
made under. Bound by raw bytes, a comment or a reformatting of any of them owes
every record. The checker reads the repository only (it never evaluates Nix), so a
recipe is bound by the content that decides what it builds:

* `nix`: the expression's tokens. Comments and whitespace between tokens are not
  part of it; the contents of strings (builder scripts included) are, exactly.
* `flake-lock`: the locked entries of the inputs the recipes read
  (`lock.nodes.<name>.locked`), as canonical JSON. Other nodes, key order and
  indentation are not part of it.
* `python`: the module's syntax tree without docstrings: every constant, name and
  statement the policy evaluates, not its comments, layout or documentation.
* `json`: the value, as canonical JSON.
* `cargo-manifest`: a `Cargo.toml` as the build of one executable reads it
  (`cargo_projection`): comments, lints, package metadata, workspace membership, the
  versions of path dependencies and the other targets' declarations are not part of it,
  nor are the development dependencies of a package whose tests are not built.

What this does not prove: two recipes with different tokens may still build the
same derivation; telling that needs a Nix evaluation, which a currency check does
not run. Such a change owes the records the recipe builds.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import tomllib

FORMS = ("nix", "flake-lock", "python", "json", "cargo-manifest")
_LOCK_NODE = re.compile(r"\block\s*\.\s*nodes\s*\.\s*([A-Za-z_][\w-]*)\s*\.\s*locked\b")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def form_of(path: str) -> str | None:
    """The form a recipe file is bound in; `None` keeps its bytes."""
    if path.endswith(".nix"):
        return "nix"
    if path.rsplit("/", 1)[-1] == "flake.lock":
        return "flake-lock"
    if path.endswith(".py"):
        return "python"
    if path.endswith(".json"):
        return "json"
    return None


def nix_tokens(text: str) -> list[str]:
    """The tokens of a Nix expression: comments dropped, strings kept whole.

    A string runs to its closing delimiter with `${ … }` interpolations kept as written
    (their braces are matched, and strings inside them skipped), so nothing inside a
    string is ever taken for a comment. Raises `ValueError` on an unterminated string or
    comment."""
    out: list[str] = []
    p, n = 0, len(text)

    def string_end(start: int) -> int:
        indented = text.startswith("''", start)
        q = start + (2 if indented else 1)
        while q < n:
            if indented:
                if text.startswith("'''", q) or text.startswith("''$", q):
                    q += 3
                elif text.startswith("''\\", q):
                    q += 4
                elif text.startswith("''", q):
                    return q + 2
                elif text.startswith("${", q):
                    q = interpolation_end(q + 2)
                else:
                    q += 1
            else:
                if text[q] == "\\":
                    q += 2
                elif text[q] == '"':
                    return q + 1
                elif text.startswith("${", q):
                    q = interpolation_end(q + 2)
                else:
                    q += 1
        raise ValueError("unterminated Nix string")

    def interpolation_end(q: int) -> int:
        depth = 1
        while q < n:
            c = text[q]
            if c == '"' or text.startswith("''", q):
                q = string_end(q)
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return q + 1
            q += 1
        raise ValueError("unterminated Nix interpolation")

    while p < n:
        c = text[p]
        if c.isspace():
            p += 1
        elif c == "#":
            end = text.find("\n", p)
            p = n if end == -1 else end
        elif text.startswith("/*", p):
            end = text.find("*/", p + 2)
            if end == -1:
                raise ValueError("unterminated Nix comment")
            p = end + 2
        elif c == '"' or text.startswith("''", p):
            end = string_end(p)
            out.append(text[p:end])
            p = end
        else:
            m = re.compile(r"[A-Za-z0-9_.'+~/<>:@?=!&|*-]+|.", re.S).match(text, p)
            # A path or URL may hold `/*` or `#` only inside a string; split a word there.
            word = m.group(0)
            cut = min((i for i in (word.find("#"), word.find("/*")) if i > 0), default=len(word))
            out.append(word[:cut])
            p += cut
    return out


def lock_nodes(recipes: list[str]) -> list[str]:
    """The flake inputs a set of recipe texts read from the lock, sorted."""
    return sorted({name for text in recipes for name in _LOCK_NODE.findall(text)})


def python_tree(text: str) -> str:
    """A module's syntax tree without its docstrings."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body \
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return _dump(tree)


# Fields the grammar gained after Python 3.11; an empty one is left out of the dump.
_LATER_FIELDS = frozenset({"type_params"})


def _dump(node: object) -> str:
    """`ast.dump(node, annotate_fields=True, include_attributes=False)` as Python 3.11 prints it.

    `ast.dump` itself changes with the interpreter (3.12 adds `type_params`, 3.13 omits empty
    fields), which would make a recipe's digest depend on the Python that computes it. This
    prints the 3.11 form on every interpreter, so a digest recorded under one is current under
    any other."""
    if isinstance(node, ast.AST):
        cls = type(node)
        args = []
        for name in node._fields:
            if name in _LATER_FIELDS and not getattr(node, name, None):
                continue
            try:
                value = getattr(node, name)
            except AttributeError:
                continue
            if value is None and getattr(cls, name, ...) is None:
                continue
            args.append(f"{name}={_dump(value)}")
        return f"{cls.__name__}({', '.join(args)})"
    if isinstance(node, list):
        return "[" + ", ".join(_dump(item) for item in node) + "]"
    return repr(node)


# `[package]` and `[workspace.package]` keys that describe the package to people and registries:
# no build reads them. `version` is read only through `CARGO_PKG_VERSION` (`CargoOptions.version`).
_PACKAGE_METADATA = frozenset({
    "description", "authors", "license", "license-file", "repository", "homepage", "documentation",
    "readme", "keywords", "categories", "publish", "exclude", "include", "metadata"})
_DEPENDENCY_TABLES = ("dependencies", "build-dependencies", "dev-dependencies")
# Cargo's declarations of other executables: the build of one never reads another's.
_TARGET_TABLES = ("test", "bench", "example")


def cargo_options(*, selected: bool, target: str | None, version: bool, target_file: bool = False,
                  inert_features: dict[str, list[str]] | None = None) -> dict:
    """The facts a manifest's projection depends on, as a manifest entry records them.

    `selected`: the package's own tests (or library tests) are built, so its
    `[dev-dependencies]` are read. `target`: the record's own test target. `version`: a bound
    text reads `CARGO_PKG_*`, so the package version is read. `target_file`: the target's
    source is `tests/<target>.rs`, which cargo discovers without a declaration. `inert_features`: per
    dependency, features whose being enabled changes nothing the record binds
    (`inert_features`); left out when there are none."""
    options = {"selected": bool(selected), "target": target, "version": bool(version)}
    if target_file:
        options["target_file"] = True
    if inert_features:
        options["inert_features"] = {name: sorted(features) for name, features in sorted(inert_features.items())}
    return options


def cargo_projection(data: bytes, options: dict) -> dict:
    """`Cargo.toml` as the build of one executable reads it, as plain data."""
    import tomllib
    table = tomllib.loads(data.decode("utf-8"))

    def drop_path_versions(dependencies: object) -> None:
        if isinstance(dependencies, dict):
            for spec in dependencies.values():
                if isinstance(spec, dict) and "path" in spec:
                    spec.pop("version", None)

    def package(value: object) -> None:
        if isinstance(value, dict):
            for key in _PACKAGE_METADATA | (set() if options["version"] else {"version"}):
                value.pop(key, None)

    inert = options.get("inert_features") or {}

    def drop_inert_features(dependencies: object) -> set[str]:
        """Remove inert features from the specs; the dependencies that had one."""
        touched = set()
        if isinstance(dependencies, dict):
            for name, spec in dependencies.items():
                if name in inert and isinstance(spec, dict) and isinstance(spec.get("features"), list):
                    kept = [f for f in spec["features"] if f not in inert[name]]
                    if len(kept) != len(spec["features"]):
                        touched.add(name)
                    if kept:
                        spec["features"] = kept
                    else:
                        del spec["features"]
        return touched

    def dependencies(owner: dict, top: bool = False) -> None:
        for name in _DEPENDENCY_TABLES:
            if name == "dev-dependencies" and not options["selected"]:
                owner.pop(name, None)
            else:
                drop_path_versions(owner.get(name))
                touched = drop_inert_features(owner.get(name))
                if top and name == "dev-dependencies":
                    # A development dependency left with nothing but the workspace's own entry,
                    # for a package the normal dependencies already name the same way, adds nothing.
                    regular = owner.get("dependencies") or {}
                    for dep in touched:
                        spec = regular.get(dep)
                        if owner[name][dep] == {"workspace": True} and isinstance(spec, dict) \
                                and spec.get("workspace") is True and not spec.get("optional") \
                                and "default-features" not in spec and "default_features" not in spec:
                            del owner[name][dep]
                    if name in owner and not owner[name]:
                        del owner[name]

    package(table.get("package"))
    table.pop("lints", None)
    dependencies(table, top=True)
    for platform in (table.get("target") or {}).values():
        if isinstance(platform, dict):
            dependencies(platform)
    workspace = table.get("workspace")
    if isinstance(workspace, dict):
        for key in ("members", "default-members", "exclude", "metadata", "lints"):
            workspace.pop(key, None)
        package(workspace.get("package"))
        drop_path_versions(workspace.get("dependencies"))
        drop_inert_features(workspace.get("dependencies"))
    target = options.get("target")
    # Autodiscovery only finds targets; a declared test target is the one cargo discovers when
    # it is declared with the default path (`build_manifest_digest` reads it the same way).
    auto = (table.get("package") or {}).pop("autotests", True)
    for name in _TARGET_TABLES:
        entries = table.pop(name, None)
        if entries is None:
            continue
        if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            raise ValueError("invalid target declarations")
        own = [e for e in entries if name == "test" and target is not None and e.get("name") == target]
        if own:
            table[name] = own
    if target is not None and options.get("target_file"):
        own = table.get("test")
        if own:
            own[0].setdefault("path", f"tests/{target}.rs")
        elif auto:
            table["test"] = [{"name": target, "path": f"tests/{target}.rs"}]
    if target is not None and not table.get("test") and table.get("package") is not None \
            and not (auto and options.get("target_file")):
        table["package"]["autotests"] = auto
    return table


def digest(form: str, data: bytes, *, nodes: list[str] | None = None, options: dict | None = None) -> str:
    """The digest of a recipe's content in `form`; `ValueError` when it is not of that form."""
    try:
        text = data.decode("utf-8")
        if form == "cargo-manifest":
            if not isinstance(options, dict):
                raise ValueError("no manifest options")
            return _sha(b"cargo-manifest\0" + _canonical(cargo_projection(data, options)))
        if form == "nix":
            return _sha(b"nix-tokens\0" + _canonical(nix_tokens(text)))
        if form == "flake-lock":
            lock = json.loads(text)
            if not isinstance(nodes, list) or not nodes:
                raise ValueError("no flake input named")
            return _sha(b"flake-lock\0" + _canonical({name: lock["nodes"][name]["locked"] for name in nodes}))
        if form == "python":
            return _sha(b"python-tree\0" + python_tree(text).encode("utf-8"))
        if form == "json":
            return _sha(b"json\0" + _canonical(json.loads(text)))
    except (UnicodeDecodeError, SyntaxError, KeyError, TypeError, json.JSONDecodeError,
            tomllib.TOMLDecodeError) as error:
        raise ValueError(f"not a {form} recipe: {error}") from error
    raise ValueError(f"unknown recipe form {form!r}")


def cargo_entry(path: str, data: bytes, options: dict) -> dict:
    """The manifest input of a `Cargo.toml` bound as its build reads it; its `raw` digest is the
    file's bytes, which a build record names. `ValueError` when it is not a manifest."""
    return {"kind": "build_recipe", "path": path, "role": "external", "form": "cargo-manifest",
            "raw": _sha(data), "options": dict(options), "digest": digest("cargo-manifest", data, options=options)}


def entry(path: str, data: bytes, role: str, *, recipes: list[str] | None = None) -> dict | None:
    """The manifest input of one recipe file, or `None` when it has no content form.

    `recipes` are the texts of the recipe set, which say which lock entries are read."""
    form = form_of(path)
    if form is None:
        return None
    bound = {"kind": "build_recipe", "path": path, "role": role, "form": form, "raw": _sha(data)}
    try:
        if form == "flake-lock":
            bound["nodes"] = lock_nodes(recipes or [])
            bound["digest"] = digest(form, data, nodes=bound["nodes"])
        else:
            bound["digest"] = digest(form, data)
    except ValueError:
        return None
    return bound
