"""The derived support units, read from the files the unit generator writes.

`crates/antecedent/tests/matrix_recipes.rs` writes, from Rust tables:

- `assurance/support/generated/capability_units.toml`: each compiled route outside the support
  matrix with its capability unit (`program_families!`, `ROUTE_UNITS`), the raw native products
  and the capability owners of `compiled_path.toml`;
- `assurance/support/generated/graphless_units.toml`: each graphless unit (`graphless_rows!`)
  with its route, estimators and run-time thresholds.

`graphless_rows` joins each graphless unit with its claim row in
`assurance/support/support_graphless.toml`, so a reader sees one row per unit as before.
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

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAPABILITY_UNITS = "assurance/support/generated/capability_units.toml"
GRAPHLESS_UNITS = "assurance/support/generated/graphless_units.toml"
GRAPHLESS_CLAIMS = "assurance/support/support_graphless.toml"
GRAPHLESS_KEYS = ("family", "design", "method", "inference_claim")


def _read(root: Path, rel: str) -> dict:
    path = root / rel
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def graphless_key(row: dict) -> tuple[str, str, str, str]:
    return tuple(str(row[field]) for field in GRAPHLESS_KEYS)  # type: ignore[return-value]


def graphless_units(root: Path = ROOT) -> list[dict]:
    """Every graphless unit of the Rust table, with its route, estimators and thresholds."""
    return list(_read(root, GRAPHLESS_UNITS).get("unit", []))


def graphless_claims(root: Path = ROOT) -> dict[tuple[str, str, str, str], dict]:
    """The hand-written claim row of each graphless unit, by key."""
    return {graphless_key(row): row for row in _read(root, GRAPHLESS_CLAIMS).get("support", [])}


def graphless_rows(root: Path = ROOT) -> list[dict]:
    """One row per graphless unit: the unit's generated fields joined with its claim row."""
    claims = graphless_claims(root)
    rows = []
    for unit in graphless_units(root):
        row = dict(claims.get(graphless_key(unit), {}))
        row.update(unit)
        rows.append(row)
    return rows


def capability_routes(root: Path = ROOT) -> dict[str, str]:
    """`PlanRoute::as_str` name -> the capability unit the compiled route runs under."""
    return dict(_read(root, CAPABILITY_UNITS).get("routes", {}))


def capability_units(root: Path = ROOT) -> list[str]:
    """Every capability unit derived from code."""
    return list(_read(root, CAPABILITY_UNITS).get("units", []))


# ------------------------------------------------------------------ publication sites
# A capability unit id as Rust spells it: dotted lower-case words.
_UNIT_LITERAL = r'"([a-z_]+(?:\.[a-z0-9_]+)+)"'
_FN = re.compile(r"\bfn\s+(\w+)\s*(?:<[^>{]*>)?\s*\(([^)]*)\)\s*(->\s*[^{;]+)?\{")


def _rust_sources(root: Path) -> dict[Path, str]:
    """Library Rust sources: every crate's `src` and the Python binding, without test modules."""
    paths = [*root.glob("crates/*/src/**/*.rs"), *root.glob("python/src/**/*.rs")]
    return {
        path: path.read_text(encoding="utf-8")
        for path in sorted(paths)
        if "tests" not in path.relative_to(root).parts[:-1] and not path.name.endswith("tests.rs")
        and "/data/" not in path.as_posix()
    }


def _bodies(text: str) -> list[tuple[str, list[tuple[int, str]], str, str]]:
    """(name, (position, name) of each `&str` parameter, return type, body) of every `fn`."""
    found = []
    for match in _FN.finditer(text):
        depth, index = 1, match.end()
        while depth and index < len(text):
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            index += 1
        params = [
            (position, name)
            for position, (name, kind) in enumerate(re.findall(r"(\w+)\s*:\s*([^,]+)", match[2]))
            if re.match(r"&(?:'static\s+)?str\b", kind.strip())
        ]
        found.append((match[1], params, match[3] or "", text[match.end():index]))
    return found


def publication_units(root: Path = ROOT) -> set[str]:
    """Capability units a Rust publication site names, read from code.

    A site is `UnitId::new("unit")`; a call of a publication helper (a function whose `&str`
    parameter reaches `UnitId::new`, a capability calibration lookup or another helper) with a
    unit literal among its arguments; a unit literal returned by a `-> &'static str` function
    whose result is handed to a helper; or a `("unit", "antecedent.…")` unit and entry pair.
    """
    sources = {path: _without_test_modules(text) for path, text in _rust_sources(root).items()}
    def crate(path: Path) -> str:
        return path.relative_to(root).parts[1] if path.relative_to(root).parts[0] == "crates" else "python"

    functions = [(crate(path), *fn) for path, text in sources.items() for fn in _bodies(text)]
    sinks = r"(?:UnitId::new|capability_calibration|unit_calibration::capability)"
    # A publication helper and the argument position of the unit it publishes under.
    helpers: dict[tuple[str, str], int] = {}
    for owner, name, params, _, body in functions:
        for position, param in params:
            if re.search(rf"\b{sinks}\(\s*{param}\s*\)", body):
                helpers.setdefault((owner, name), position)
    unit_fns = {(owner, name): body for owner, name, _, ret, body in functions if "&'static str" in ret}
    units: set[str] = set()
    for path, text in sources.items():
        owner = crate(path)
        units.update(re.findall(rf"UnitId::new\(\s*{_UNIT_LITERAL}", text))
        for call in re.finditer(r"\b(\w+)\s*\(", text):
            position = helpers.get((owner, call[1]))
            if position is None or re.search(r"\bfn\s+$", text[max(0, call.start() - 4):call.start()]):
                continue
            args = _arguments(text, call.end())
            if position >= len(args):
                continue
            arg = args[position].strip()
            if literal := re.fullmatch(_UNIT_LITERAL, arg):
                units.add(literal[1])
            elif (inner := re.match(r"(\w+)\s*\(", arg)) and (owner, inner[1]) in unit_fns:
                units.update(re.findall(_UNIT_LITERAL, unit_fns[(owner, inner[1])]))
        units.update(re.findall(rf'\(\s*{_UNIT_LITERAL}\s*,\s*"antecedent\.[\w.]+"\s*,?\s*\)', text))
    return {unit for unit in units if not unit.startswith("antecedent.")}


def _without_test_modules(text: str) -> str:
    """`text` with every `#[cfg(test)]` module body removed."""
    out, index = [], 0
    for match in re.finditer(r"#\[cfg\((?:all\(\s*)?test\b[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*mod\s+\w+\s*\{", text):
        if match.start() < index:
            continue
        out.append(text[index:match.start()])
        depth, cursor = 1, match.end()
        while depth and cursor < len(text):
            depth += {"{": 1, "}": -1}.get(text[cursor], 0)
            cursor += 1
        index = cursor
    out.append(text[index:])
    return "".join(out)


def _arguments(text: str, start: int) -> list[str]:
    """The top-level arguments of the call whose `(` ends just before `start`."""
    args, depth, current = [], 0, []
    for char in text[start:start + 4000]:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            if depth == 0:
                args.append("".join(current))
                return args
            depth -= 1
        elif char == "," and depth == 0:
            args.append("".join(current))
            current = []
            continue
        current.append(char)
    return args
