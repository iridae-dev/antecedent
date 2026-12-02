#!/usr/bin/env python3
"""Operation statements and the claims composed from them (ADR 0032, 0034).

A statement is written beside the code of the operation it is about, with the
`support::statement!` macro (`crates/antecedent/src/support/statements.rs`). The operations
that state something:

  RouteCell::X                  a route cell of `route_lowerings!`
  EstimatorId::X                an estimator a recipe admits (its variant doc comment states
                                it when no statement names it)
  Construction::X               a construction the builder attaches to a coordinate
  GraphlessRoute::X             a graphless route
  units_generated::X            the capability unit a lowering row names
  RawNativeProduct::X           a raw native product

A unit's claim is composed from the statements of the operations its recipe runs (the
generated unit files, `derived_units`): a matrix unit from its route cell and the estimators
its recipe admits, a construction unit from its construction and the cell it runs on, a
graphless unit from its route, a capability unit from its own statement. The scope is
generated from the recipe; the refusal prose from the typed refusals: the recipe refusals of
the coordinates next to a matrix unit and the details a statement names under `refuses`, with
the text of `contract/reason_details.toml`; a graphless unit's thresholds from its route.
Nothing here decides support.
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
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import derived_units as du

ROOT = du.ROOT
SOURCE = Path("crates/antecedent/src")
IDS = SOURCE / "strategy_table/ids.rs"
CONSTRUCTION = SOURCE / "support/construction.rs"
GRAPHLESS_ROUTES = SOURCE / "analysis/lowering/graphless_routes.rs"
UNIT_CONSTS = SOURCE / "support/units_generated.rs"
RAW_NATIVE = SOURCE / "support/raw_native.rs"
THRESHOLDS = Path("crates/antecedent-io-core/src/graphless_support.rs")
REASON_DETAILS = Path("contract/reason_details.toml")

TEXT_FIELDS = ("estimand", "applies", "states", "theorem", "reference", "guarantee",
               "graph_class", "question", "closed_question")
FIELDS = ("operation", "when", *TEXT_FIELDS, "refuses")
REQUIRED = ("operation", "states")
AXIS_TYPES = {
    "SupportQuery": "query",
    "SupportGraphClass": "graph_class",
    "SupportStructure": "structure",
    "SupportInference": "inference",
    "SupportValidation": "validation",
}
SNAKE_AXES = {"structure", "validation"}
INVOCATION = re.compile(r"(?:[A-Za-z_][A-Za-z0-9_]*::)*statement!\s*\{")


@dataclass(frozen=True)
class Statement:
    file: str
    line: int
    operation: tuple[str, str]
    when: dict[str, frozenset[str]]
    text: dict[str, str]
    refuses: tuple[str, ...] = ()
    problems: tuple[str, ...] = field(default=())

    @property
    def label(self) -> str:
        return f"{self.file}:{self.line}"

    def holds_on(self, cell: dict[str, str]) -> bool:
        return all(cell.get(axis) in values for axis, values in self.when.items())


# ---------------------------------------------------------------- Rust source reading
def _snake(name: str) -> str:
    return re.sub(r"(?<!^)([A-Z])", r"_\1", name).lower()


def _string(text: str, start: int) -> tuple[str, int]:
    """The value of the Rust string literal at `start` and the index after it."""
    raw = re.match(r'r(#*)"', text[start:])
    if raw:
        hashes = raw.group(1)
        body = start + raw.end()
        end = text.index('"' + hashes, body)
        return text[body:end], end + 1 + len(hashes)
    if text[start] != '"':
        raise ValueError("expected a string literal")
    out: list[str] = []
    i = start + 1
    while True:
        ch = text[i]
        if ch == '"':
            return "".join(out), i + 1
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1]
        if nxt == "\n":
            i += 2
            while text[i] in " \t\n\r":
                i += 1
            continue
        simple = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"', "'": "'"}
        if nxt in simple:
            out.append(simple[nxt])
            i += 2
        elif nxt == "x":
            out.append(chr(int(text[i + 2:i + 4], 16)))
            i += 4
        elif nxt == "u":
            close = text.index("}", i)
            out.append(chr(int(text[i + 3:close], 16)))
            i = close + 1
        else:
            raise ValueError(f"unknown escape \\{nxt}")


def _skip_space(text: str, i: int) -> int:
    while True:
        while i < len(text) and text[i] in " \t\n\r":
            i += 1
        if text.startswith("//", i):
            i = text.index("\n", i)
            continue
        return i


def _expression(text: str, i: int) -> tuple[str, int]:
    """Source of the expression at `i` up to the comma or brace that closes it."""
    depth = 0
    start = i
    while True:
        ch = text[i]
        if ch == '"':
            _, i = _string(text, i)
            continue
        if ch in "([":
            depth += 1
        elif ch in ")]":
            if depth == 0:
                break
            depth -= 1
        elif (ch == "," or ch == "}") and depth == 0:
            break
        i += 1
    return re.sub(r"\s+", "", text[start:i]), i


def _list(text: str, i: int) -> tuple[list[str], int]:
    if text[i] != "[":
        raise ValueError("expected a list")
    i += 1
    items: list[str] = []
    while True:
        i = _skip_space(text, i)
        if text[i] == "]":
            return items, i + 1
        item, i = _expression(text, i)
        items.append(item)
        i = _skip_space(text, i)
        if text[i] == ",":
            i += 1


def _invocations(text: str) -> list[tuple[int, dict[str, object]]]:
    """(line, fields) of every `statement!` in `text`."""
    found = []
    for match in INVOCATION.finditer(text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        # Only an invocation that starts its line declares a statement; comments name it too.
        if text[line_start:match.start()].strip():
            continue
        i = match.end()
        fields: dict[str, object] = {}
        while True:
            i = _skip_space(text, i)
            if text[i] == "}":
                break
            name = re.match(r"[a-z_]+", text[i:])
            if name is None:
                raise ValueError(f"line {text.count(chr(10), 0, i) + 1}: expected a field")
            key = name.group(0)
            i = _skip_space(text, i + name.end())
            if text[i] != ":":
                raise ValueError(f"line {text.count(chr(10), 0, i) + 1}: expected ':' after {key}")
            i = _skip_space(text, i + 1)
            if key in ("when", "refuses"):
                value, i = _list(text, i)
            elif key == "operation":
                value, i = _expression(text, i)
            else:
                value, i = _string(text, i)
            if key in fields:
                raise ValueError(f"line {text.count(chr(10), 0, i) + 1}: {key} given twice")
            fields[key] = value
            i = _skip_space(text, i)
            if text[i] == ",":
                i += 1
        found.append((text.count("\n", 0, match.start()) + 1, fields))
    return found


def _tail(path: str) -> tuple[str, str]:
    """`a::b::Type::Variant(...)` -> ("Type", "Variant(...)")."""
    head = path.split("(", 1)[0]
    parts = head.split("::")
    rest = path[len(head):]
    return (parts[-2] if len(parts) > 1 else ""), parts[-1] + rest


@cache
def _estimator_variants(root: Path) -> dict[str, str]:
    import gate_support

    parsed = gate_support.parse_estimators((root / IDS).read_text(encoding="utf-8"))
    return {row["variant"]: wire for wire, row in parsed.items()}


@cache
def estimator_docs(root: Path = ROOT) -> dict[str, str]:
    """Wire name -> the doc comment of its `EstimatorId` variant, which states the estimator
    when no `statement!` names it."""
    text = (root / IDS).read_text(encoding="utf-8")
    body = text[text.index("pub enum EstimatorId {"):]
    body = body[:body.index("\n}")]
    docs: dict[str, str] = {}
    pending: list[str] = []
    for line in body.splitlines()[1:]:
        stripped = line.strip()
        if stripped.startswith("///"):
            pending.append(stripped[3:].strip())
        elif re.fullmatch(r"\w+,", stripped):
            docs[stripped[:-1]] = " ".join(pending)
            pending = []
        elif stripped:
            pending = []
    wire = _estimator_variants(root)
    return {wire[variant]: doc for variant, doc in docs.items() if variant in wire and doc}


@cache
def _construction_keys(root: Path) -> dict[str, str]:
    text = (root / CONSTRUCTION).read_text(encoding="utf-8")
    body = text[text.index("pub const fn key(self)"):]
    body = body[:body.index("\n    }\n")]
    return dict(re.findall(r'Self::(\w+) => "([^"]+)"', body))


@cache
def _graphless_routes(root: Path) -> dict[str, str]:
    text = (root / GRAPHLESS_ROUTES).read_text(encoding="utf-8")
    rows = re.findall(
        r'^\s+(\w+) in \w+ per "[^"]+" \{\s*key: "([^"]+)"\s*/\s*"([^"]+)"\s*/\s*"([^"]+)"\s*/\s*"([^"]+)"',
        text, re.M)
    return {name: ":".join(key) for name, *key in rows}


@cache
def _unit_consts(root: Path) -> dict[str, str]:
    text = (root / UNIT_CONSTS).read_text(encoding="utf-8")
    return dict(re.findall(r'const (\w+): UnitId =\s*UnitId::new\("([^"]+)"\)', text))


@cache
def _raw_products(root: Path) -> dict[str, str]:
    text = (root / RAW_NATIVE).read_text(encoding="utf-8")
    return dict(re.findall(r'^\s+(\w+) => "(raw_native\.[^"]+)",', text, re.M))


def resolve(path: str, root: Path = ROOT) -> tuple[str, str] | None:
    """The unit-side key of a statement's operation: (kind, id)."""
    kind, variant = _tail(path)
    if kind == "RouteCell":
        inner = re.fullmatch(r"GraphPosterior\((?:\w+::)*GraphPosteriorCell::(\w+)\)", variant)
        if inner:
            return ("route", "GraphPosterior" + inner.group(1))
        return ("route", variant) if re.fullmatch(r"\w+", variant) else None
    table = {
        "EstimatorId": ("estimator", _estimator_variants),
        "Construction": ("construction", _construction_keys),
        "GraphlessRoute": ("graphless", _graphless_routes),
        "units_generated": ("capability", _unit_consts),
        "RawNativeProduct": ("capability", _raw_products),
    }.get(kind)
    if table is None:
        return None
    name, lookup = table
    ident = lookup(root).get(variant)
    return (name, ident) if ident else None


def _axis_value(path: str) -> tuple[str, str] | None:
    kind, variant = _tail(path)
    axis = AXIS_TYPES.get(kind)
    if axis is None or not re.fullmatch(r"\w+", variant):
        return None
    return axis, _snake(variant) if axis in SNAKE_AXES else variant


def _detail(path: str) -> str | None:
    match = re.fullmatch(r"(?:\w+::)*reason_details::(\w+)::([A-Z0-9_]+)", path)
    return f"{match.group(1)}.{match.group(2).lower()}" if match else None


@cache
def statements(root: Path = ROOT) -> tuple[Statement, ...]:
    """Every `statement!` under the facade crate's source, in path and line order."""
    out: list[Statement] = []
    for path in sorted((root / SOURCE).rglob("*.rs")):
        text = path.read_text(encoding="utf-8")
        if "statement!" not in text or path.name == "statements.rs":
            continue
        rel = path.relative_to(root).as_posix()
        for line, fields in _invocations(text):
            problems: list[str] = []
            for key in fields:
                if key not in FIELDS:
                    problems.append(f"unknown field {key!r}")
            for key in REQUIRED:
                if not fields.get(key):
                    problems.append(f"{key} is missing or empty")
            order = [key for key in FIELDS if key in fields]
            if [key for key in fields if key in FIELDS] != order:
                problems.append("fields out of order")
            operation = resolve(str(fields.get("operation", "")), root)
            if operation is None:
                problems.append(f"operation {fields.get('operation')!r} names no operation")
            when: dict[str, set[str]] = {}
            for item in fields.get("when", []) or []:
                value = _axis_value(str(item))
                if value is None:
                    problems.append(f"when {item!r} is not a support axis value")
                else:
                    when.setdefault(value[0], set()).add(value[1])
            refuses = []
            for item in fields.get("refuses", []) or []:
                detail = _detail(str(item))
                if detail is None:
                    problems.append(f"refuses {item!r} is not a reason_details constant")
                else:
                    refuses.append(detail)
            text_fields = {k: str(v) for k, v in fields.items() if k in TEXT_FIELDS}
            out.append(Statement(
                file=rel,
                line=line,
                operation=operation or ("", str(fields.get("operation"))),
                when={axis: frozenset(values) for axis, values in when.items()},
                text=text_fields,
                refuses=tuple(refuses),
                problems=tuple(problems),
            ))
    return tuple(out)


@cache
def by_operation(root: Path = ROOT) -> dict[tuple[str, str], list[Statement]]:
    out: dict[tuple[str, str], list[Statement]] = {}
    for found in statements(root):
        if not found.problems:
            out.setdefault(found.operation, []).append(found)
    return out


# ---------------------------------------------------------------- generated prose
@cache
def reason_text(root: Path = ROOT) -> dict[str, str]:
    data = tomllib.loads((root / REASON_DETAILS).read_text(encoding="utf-8"))
    return {row["id"]: row["meaning"] for row in data.get("detail", [])}


@cache
def threshold_names(root: Path = ROOT) -> dict[str, str]:
    """GraphlessThresholds field -> its doc line, lower-cased and without the full stop."""
    text = (root / THRESHOLDS).read_text(encoding="utf-8")
    body = text[text.index("pub struct GraphlessThresholds"):]
    body = body[:body.index("\n}\n")]
    out = {}
    for doc, name in re.findall(r"((?:\s*/// .*\n)+)\s*pub (\w+):", body):
        line = " ".join(part.strip()[4:] for part in doc.strip().splitlines())
        out[name] = line.rstrip(".")
    return out


def threshold_prose(row: dict, root: Path = ROOT) -> str:
    """The run-time thresholds of a graphless route, in the words of their declaration."""
    names = threshold_names(root)
    parts = []
    for key, value in row.items():
        if key not in names or key == "assignment_unit":
            continue
        doc = names[key]
        if isinstance(value, bool):
            parts.append(doc[0].lower() + doc[1:])
        else:
            parts.append(f"{doc[0].lower() + doc[1:]}: {value:g}" if isinstance(value, float)
                         else f"{doc[0].lower() + doc[1:]}: {value}")
    if not parts:
        return ""
    return "Admitted at run time only when the observed support meets the route's thresholds: " \
        + "; ".join(parts) + "."


def refusal_prose(details: list[tuple[str, list[str]]], root: Path = ROOT) -> str:
    """`(detail, where)` -> one sentence per detail with its registered text."""
    text = reason_text(root)
    out = []
    for detail, where in details:
        meaning = text.get(detail, detail).rstrip()
        meaning = meaning if meaning.endswith(".") else meaning + "."
        prefix = f"Refused for {', '.join(where)}" if where else "Refuses"
        out.append(f"{prefix} ({detail}): {meaning}")
    return " ".join(out)


def neighbour_refusals(cell: dict[str, str], root: Path = ROOT) -> list[tuple[str, list[str]]]:
    """The recipe refusals of the coordinates one structure, inference or validation step
    away, grouped by detail in first-seen order."""
    refusals = {**du.not_applicable(root), **du.refused(root)}
    grouped: dict[str, list[str]] = {}
    axes = {"structure": ("explicit", "accepted", "graph_posterior"),
            "inference": ("Frequentist", "Bayesian"),
            "validation": ("none", "cheap", "full")}
    for axis, values in axes.items():
        for value in values:
            if value == cell[axis]:
                continue
            other = du.cell_ident({**cell, axis: value})
            detail = refusals.get(other)
            if detail:
                grouped.setdefault(detail, []).append(f"{axis} {value}")
    return list(grouped.items())


# ---------------------------------------------------------------- composition
def _join(parts: list[str]) -> str:
    return " ".join(part.strip() for part in parts if part and part.strip())


def _matching(found: list[Statement], cell: dict[str, str] | None) -> list[Statement]:
    """The statements of one operation that hold on `cell`, unqualified first."""
    held = [s for s in found if cell is None or s.holds_on(cell)]
    return [s for s in held if not s.when] + [s for s in held if s.when]


def _cell_parts(cell: dict[str, str], route: str, estimators: list[str],
                ops: dict[tuple[str, str], list[Statement]]) -> tuple[list[str], list[Statement]]:
    used: list[Statement] = []
    parts: list[str] = []
    for found in _matching(ops.get(("route", route), []), cell):
        used.append(found)
        parts.append(found.text["states"])
    docs = estimator_docs()
    for estimator in estimators:
        stated = _matching(ops.get(("estimator", estimator), []), cell)
        for found in stated:
            used.append(found)
            parts.append(f"Estimator {estimator}: {found.text['states']}")
        if not ops.get(("estimator", estimator)) and docs.get(estimator):
            parts.append(f"Estimator {estimator}: {docs[estimator]}")
    return parts, used


def _fields(used: list[Statement], names: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        values = list(dict.fromkeys(s.text[name] for s in used if s.text.get(name)))
        if values:
            out[name] = _join(values)
    return out


def _refuses(used: list[Statement]) -> list[tuple[str, list[str]]]:
    return [(detail, []) for detail in dict.fromkeys(d for s in used for d in s.refuses)]


def matrix_claim(ident: str, unit: dict, root: Path = ROOT) -> tuple[dict, list[str]]:
    ops = by_operation(root)
    cell = du.cell_of(ident)
    parts, used = _cell_parts(cell, unit["route"], unit["estimators"], ops)
    missing = []
    if not ops.get(("route", unit["route"])):
        missing.append(f"route {unit['route']}")
    docs = estimator_docs(root)
    missing.extend(f"estimator {e}" for e in unit["estimators"]
                   if not ops.get(("estimator", e)) and not docs.get(e))
    refusals = _refuses(used) + neighbour_refusals(cell, root)
    claim = {
        "estimand": _fields(used, ("estimand",)).get("estimand", cell["query"]),
        "scope": (f"graph class {cell['graph_class']}; structure {cell['structure']}; "
                  f"inference {cell['inference']}; validation {cell['validation']}; "
                  f"route {unit['route']}; estimators {', '.join(unit['estimators'])}"),
        "limitations": _join([*parts, refusal_prose(refusals, root)]),
        **_fields(used, ("applies", "theorem", "reference", "guarantee", "graph_class", "question")),
    }
    claim["evidence_kind"] = ("frozen_external_oracle" if claim.get("reference")
                              else "internal_known_truth")
    return claim, missing


def construction_claim(ident: str, root: Path = ROOT) -> tuple[dict, list[str]]:
    ops = by_operation(root)
    cell_ident, _, key = ident.partition("#")
    cell = du.cell_of(cell_ident)
    unit = du.matrix(root).get(cell_ident)
    own = _matching(ops.get(("construction", key), []), cell)
    missing = [] if ops.get(("construction", key)) else [f"construction {key}"]
    parts = [s.text["states"] for s in own]
    used = list(own)
    if unit is not None:
        cell_parts, cell_used = _cell_parts(cell, unit["route"], unit["estimators"], ops)
        parts.extend(cell_parts)
        used.extend(cell_used)
    claim = {
        "estimand": _fields(own, ("estimand",)).get("estimand", cell["query"]),
        "scope": (f"construction {key} on graph class {cell['graph_class']}; structure "
                  f"{cell['structure']}; inference {cell['inference']}; validation "
                  f"{cell['validation']}"
                  + (f"; route {unit['route']}" if unit else "")),
        "limitations": _join([*parts, refusal_prose(_refuses(used), root)]),
    }
    return claim, missing


def graphless_claim(ident: str, row: dict, root: Path = ROOT) -> tuple[dict, list[str]]:
    own = by_operation(root).get(("graphless", ident), [])
    missing = [] if own else [f"graphless route {ident}"]
    family, design, method, inference_claim = ident.split(":")
    claim = {
        "estimand": _fields(own, ("estimand",)).get("estimand", inference_claim),
        "scope": (f"{family} / {design} / {method}; route {row.get('route')}; assignment over "
                  f"{row.get('assignment_unit', 'unit')}"
                  + (f"; {s}" if (s := _fields(own, ('applies',)).get('applies')) else "")),
        "limitations": _join([*(s.text["states"] for s in own), threshold_prose(row, root),
                              refusal_prose(_refuses(own), root)]),
        **_fields(own, ("theorem", "reference", "guarantee", "graph_class", "question")),
    }
    return claim, missing


def capability_claim(ident: str, root: Path = ROOT) -> tuple[dict, list[str]]:
    own = by_operation(root).get(("capability", ident), [])
    missing = [] if own else [f"capability {ident}"]
    routes = sorted(route for route, unit in du.capability_routes(root).items() if unit == ident)
    lowered = (f"Lowered by {', '.join(routes)}." if routes
               else "A raw native product." if ident in du.raw_products(root) else "")
    claim = {
        "estimand": _fields(own, ("estimand",)).get("estimand", ""),
        "scope": _join([_fields(own, ("applies",)).get("applies", ""), lowered]),
        "limitations": _join([*(s.text["states"] for s in own), refusal_prose(_refuses(own), root)]),
        **_fields(own, ("theorem", "reference", "guarantee", "graph_class", "question",
                        "closed_question")),
    }
    return claim, missing


@cache
def composition(root: Path = ROOT) -> tuple[dict[tuple[str, str], dict],
                                             dict[tuple[str, str], tuple[str, ...]]]:
    """(kind, id) -> the composed claim of every reachable unit, and (kind, id) -> the
    operations its recipe runs that state nothing (only units that run one)."""
    claims: dict[tuple[str, str], dict] = {}
    unstated: dict[tuple[str, str], tuple[str, ...]] = {}

    def keep(key: tuple[str, str], built: tuple[dict, list[str]]) -> None:
        claim, absent = built
        claims[key] = claim
        if absent:
            unstated[key] = tuple(absent)

    for ident, unit in du.matrix(root).items():
        keep(("matrix", ident), matrix_claim(ident, unit, root))
    for ident in du.constructions(root):
        keep(("construction", ident), construction_claim(ident, root))
    for ident, row in du.graphless(root).items():
        keep(("graphless", ident), graphless_claim(ident, row, root))
    for ident in du.capabilities(root):
        keep(("capability", ident), capability_claim(ident, root))
    return claims, unstated


def composed(root: Path = ROOT) -> tuple[dict[tuple[str, str], dict], tuple[str, ...]]:
    """(kind, id) -> the composed claim of every reachable unit, and every operation a unit's
    recipe runs that states nothing."""
    claims, unstated = composition(root)
    missing: dict[str, set[str]] = {}
    for key, ops in unstated.items():
        for op in ops:
            missing.setdefault(op, set()).add(f"{key[0]}:{key[1]}")
    gaps = tuple(f"{op}: states nothing, and {len(units)} unit(s) run it"
                 for op, units in sorted(missing.items()))
    return claims, gaps


def problems(root: Path = ROOT) -> list[str]:
    """Statements that do not parse or name nothing, operations stated twice on the same
    coordinates, statements no unit runs, and operations a unit runs that state nothing."""
    found = statements(root)
    out = [f"{s.label}: {problem}" for s in found for problem in s.problems]
    seen: dict[tuple, str] = {}
    for s in found:
        if s.problems:
            continue
        key = (s.operation, tuple(sorted((axis, tuple(sorted(v))) for axis, v in s.when.items())))
        if key in seen:
            out.append(f"{s.label}: {s.operation[0]} {s.operation[1]} is stated twice "
                       f"for the same coordinates (also {seen[key]})")
        seen[key] = s.label
    reached: set[tuple[str, str]] = set()
    for ident, unit in du.matrix(root).items():
        reached.add(("route", unit["route"]))
        reached.update(("estimator", e) for e in unit["estimators"])
    reached.update(("construction", ident.partition("#")[2]) for ident in du.constructions(root))
    reached.update(("graphless", ident) for ident in du.graphless(root))
    reached.update(("capability", ident) for ident in du.capabilities(root))
    for s in found:
        if not s.problems and s.operation not in reached:
            out.append(f"{s.label}: {s.operation[0]} {s.operation[1]} is run by no unit")
    details = reason_text(root)
    for s in found:
        for detail in s.refuses:
            if detail not in details:
                out.append(f"{s.label}: refuses {detail}, which is not registered")
    claims, gaps = composed(root)
    out.extend(gaps)
    for key, claim in sorted(claims.items()):
        for name in ("estimand", "limitations"):
            if not claim.get(name):
                out.append(f"{key[0]}:{key[1]}: composed {name} is empty")
    return out
