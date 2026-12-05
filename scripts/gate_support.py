"""One support rule for every supported unit, and the one support count.

A unit is what the compiler lowers (ADR 0032), read from the generated unit files
(`derived_units`):

  matrix cell     generated/matrix_recipes.toml     a coordinate with a compile recipe
  graphless row   generated/graphless_units.toml    a graphless route the compiler lowers
  capability      generated/capability_units.toml   the unit of a compiled route outside the
                                                    matrix, or of a raw native product
  construction    generated/construction_units.toml a construction on a matrix cell

What a unit states is its claim, composed from the statements of the operations it runs
(`scripts/check_claims.py`, ADR 0034); a claim never decides support.

One rule decides support for every unit:

  provenance   a provenance record (assurance/verification/provenance/*.toml) exists for the
               algorithm: the cell's admissible estimators, the graphless row's method, the
               capability's record or modules
  current      a current verification pass from a verification test that returned the unit's
  pass         result or declared it with `evidence_unit!` (the unit index, from the execution
               links). A flagged or missing pass makes the unit not_supported with missing
               evidence `flagged: <selector>`, until the verification lane re-earns it. The
               release build refuses the unit like any other not_supported route; the
               development build runs it with `would_refuse`.

API and stage routes listed under a capability record are entry points. They have no support
status of their own: a route is open only as an entry point of a supported unit, and refuses with
`not_supported` otherwise. Route counts are never a support count.

This module is a library, not a gate: the unit rule (`evaluate`) and the one support count
(`summarize`, `headline`) feed the unit index, the support-matrix generator and the evidence
tooling. Whether a claim is valid is shown when its verification record is earned; the
pull-request gate checks only that the records are current.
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
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from _repo import REPO_ROOT as ROOT
from _repo import ensure_scripts_on_path

ensure_scripts_on_path()

import _repo  # noqa: E402
import provenance_links  # noqa: E402
import test_evidence  # noqa: E402

RECORDS = "assurance/support/capability_records.toml"
UNIT_INDEX = "assurance/unit_index.json"
IDS = "crates/antecedent/src/strategy_table/ids.rs"

CELL_AXES = ("query", "graph_class", "structure", "inference", "validation")
GRAPHLESS_AXES = ("family", "design", "method")



@dataclass
class Unit:
    kind: str  # matrix | graphless | capability
    ident: str
    problems: list[str] = field(default_factory=list)
    # Ledger selectors of the cited verification checks whose record is owed.
    owed: list[str] = field(default_factory=list)
    # Why no admitted compile recipe covers the unit. These are also problems, but they are
    # the only ones a development build reads: evidence never enters them.
    recipe: list[str] = field(default_factory=list)

    @property
    def supported(self) -> bool:
        return not self.problems

    def require_current(self, ledger: Ledger | None, test: str, name: str) -> None:
        """Not supported while the cited check has no current passing record."""
        selector = ledger.owed(test, name) if ledger is not None else None
        if selector is not None and selector not in self.owed:
            self.owed.append(selector)
            self.problems.append(f"{OWED_PREFIX}{selector}")

    @property
    def owed_only(self) -> bool:
        """Not supported for no reason other than owed verification records."""
        return bool(self.problems) and all(p.startswith(OWED_PREFIX) for p in self.problems)


def _load(rel: str) -> dict:
    return _repo.load_toml(ROOT / rel)


OWED_PREFIX = "flagged: "


class Ledger:
    """Which cited verification checks have a current passing record in the ledger.

    Classification is `verification_records.classify`: the fingerprint comes from
    `evidence_fingerprint`, the records from `assurance/verification/records.toml`. Nothing here
    fingerprints or reads records itself. A cited check that is not a verification row can
    never be recorded, so it is owed."""

    def __init__(self) -> None:
        self._owed: dict[tuple[str, str], str] | None = None
        self._current: set[tuple[str, str]] = set()
        self.current_selectors: set[str] = set()

    def _load(self) -> None:
        import verification_records

        rows = verification_records.all_verification_rows(ROOT)
        owed, current = verification_records.classify(ROOT, rows)
        self.set_classification(owed, current)

    def set_classification(self, owed: list[dict], current: list[dict]) -> None:
        key = lambda item: (item["evidence_test"], item["evidence_assertion"])  # noqa: E731
        self._owed = {key(i): i["selector"] for i in owed}
        self._current = {key(i) for i in current}
        self.current_selectors = {i["selector"] for i in current if "selector" in i}

    def owed(self, test: str, name: str) -> str | None:
        """The ledger selector when the check's record is owed or missing; None when current."""
        if self._owed is None:
            self._load()
        assert self._owed is not None
        if (test, name) in self._current:
            return None
        if (test, name) in self._owed:
            return self._owed[(test, name)]
        from evidence_fingerprint import locate

        try:
            return locate(ROOT, {"evidence_test": test, "evidence_assertion": name})["selector"]
        except ValueError:
            return f"{test}::{name}"

    def counts(self) -> tuple[int, int]:
        if self._owed is None:
            self._load()
        assert self._owed is not None
        return len(self._current), len(self._owed)


_TEST_CACHE: dict[tuple[str, str, bool], list[str]] = {}


def test_problems(path: str, name: str, *, verification: bool = False) -> list[str]:
    """Check the declaration under the ordinary or explicit verification execution policy."""
    key = (path, name, verification)
    if key not in _TEST_CACHE:
        file = ROOT / path
        if not file.is_file():
            found = [f"{path}: missing"]
        elif path.endswith(".rs"):
            found = list(test_evidence.static_rust_test(
                file, name, features=verification, allow_ignored=verification,
            ).problems)
        elif path.endswith(".py"):
            found = list(test_evidence.static_python_test(file, name))
        else:
            found = [f"{path}: not a Rust or Python test"]
        _TEST_CACHE[key] = found
    return _TEST_CACHE[key]


_SIMULATIONS: set[tuple[str, str]] | None = None


def measurement_simulations() -> set[tuple[str, str]]:
    """Registered repeated-sampling measurement checks (engineering/test_registry.toml)."""
    global _SIMULATIONS
    if _SIMULATIONS is None:
        _SIMULATIONS = {
            (r["evidence_test"], r["evidence_assertion"])
            for r in test_evidence.registered_measurement_simulations()
        }
    return _SIMULATIONS


def parse_estimators(ids_text: str) -> dict[str, dict]:
    """Wire name -> {variant, identifiers, provenance} from the exhaustive estimator_data match."""
    start = ids_text.index("const fn estimator_data")
    body = ids_text[start:]
    constants = {
        m.group(1): re.findall(r"IdentifierId::(\w+)", m.group(2))
        for m in re.finditer(r"const (\w+): &\[IdentifierId\] =\s*&\[(.*?)\];", ids_text, re.S)
    }
    identifier_names = {}
    ident_start = ids_text.index("const fn identifier_data")
    for m in re.finditer(
        r"IdentifierId::(\w+) => IdentifierData \{(.*?)\n        \},", ids_text[ident_start:], re.S
    ):
        name = re.search(r'name: "([^"]+)"', m.group(2))
        if name:
            identifier_names[m.group(1)] = name.group(1)
    out: dict[str, dict] = {}
    for m in re.finditer(r"EstimatorId::(\w+) => EstimatorData \{(.*?)\n        \},", body, re.S):
        block = m.group(2)
        name = re.search(r'name: "([^"]+)"', block).group(1)
        compat = re.search(r"compatible:\s*(\w+)", block).group(1)
        pair = re.search(r'provenance:\s*\(\s*"([^"]+)",\s*"([^"]+)",?\s*\)', block)
        same = re.search(r'provenance:\s*same_step\("([^"]+)"\)', block)
        provenance = (pair.group(1), pair.group(2)) if pair else (same.group(1), same.group(1))
        out[name] = {
            "variant": m.group(1),
            "identifiers": [identifier_names.get(v, v) for v in constants.get(compat, [])],
            "provenance": provenance,
        }
    return out


class Provenance:
    """Which provenance record an implementation id resolves to."""

    def __init__(self) -> None:
        self.stems = provenance_links.stems(ROOT)
        self.estimators = parse_estimators((ROOT / IDS).read_text(encoding="utf-8"))

    def estimator(self, wire_id: str) -> str | None:
        """None when the estimator's family resolves to a record; else why not."""
        info = self.estimators.get(wire_id)
        if info is None:
            return f"estimator {wire_id!r} is not a closed EstimatorId"
        family = info["provenance"][0]
        members = provenance_links.FAMILY.get(family, (family,))
        missing = [m for m in members if provenance_links.resolve(m, self.stems) is None]
        if missing:
            return f"estimator {wire_id!r}: no provenance record for {', '.join(missing)}"
        return None

    def module(self, module: str) -> list[str]:
        return [s for s in provenance_links.records_for(module, ROOT) if s in self.stems]

    def method(self, unit: str) -> dict | None:
        """The unit's `[[method_provenance]]` row of compiled_units.toml: its method's `records`,
        or `unavailable` disclosing that it has none. A graphless statement row (a band or an
        adjusted p-value family published beside the pointwise intervals of the same fit) runs
        the method of its family, design and method, so it reads that method's row."""
        if not hasattr(self, "_methods"):
            self._methods = {
                row["unit"]: row for row in _load(COMPILED_UNITS).get("method_provenance", [])
                if isinstance(row, dict) and "unit" in row
            }
        found = self._methods.get(unit)
        if found is None and unit.count(":") == 3:
            prefix = unit.rpartition(":")[0] + ":"
            same_method = [row for ident, row in sorted(self._methods.items()) if ident.startswith(prefix)]
            if same_method:
                found = same_method[0]
        return found


# --------------------------------------------------------------------------- matrix cells
def cell_ident(cell: dict) -> str:
    return "/".join(str(cell.get(axis)) for axis in CELL_AXES)


def check_cell(cell: dict, prov: Provenance, ledger: Ledger | None = None,
               fixture_cache: dict | None = None) -> Unit:
    """A matrix unit: its recipe's admissible estimators each resolve to a provenance record."""
    unit = Unit("matrix", cell_ident(cell))
    estimators = cell.get("estimators") or []
    if not estimators:
        unit.problems.append("no provenance: the recipe admits no estimator")
        unit.recipe.append("the recipe admits no estimator")
    for est in estimators:
        if est not in prov.estimators:
            unit.recipe.append(f"estimator {est!r} is not a closed EstimatorId")
        why = prov.estimator(est)
        if why:
            unit.problems.append(f"no provenance: {why}")
    return unit


# --------------------------------------------------------------------------- graphless rows
def graphless_ident(row: dict) -> str:
    return f"{row['family']}:{row['design']}:{row['method']}:{row['inference_claim']}"


def check_graphless(row: dict, prov: Provenance, ledger: Ledger | None = None) -> Unit:
    """A graphless unit: its method has a provenance record or discloses that it has none."""
    unit = Unit("graphless", graphless_ident(row))
    declared = prov.method(unit.ident)
    if declared is None:
        unit.problems.append("no provenance: compiled_units.toml declares no method provenance for this unit")
        unit.recipe.append("compiled_units.toml declares no method provenance for this unit")
    elif not declared.get("records"):
        unit.problems.append(f"no provenance: {declared.get('unavailable') or 'the method names no record'}")
    else:
        missing = [r for r in declared["records"] if r not in prov.stems]
        if missing:
            unit.problems.append(f"no provenance: no provenance record {', '.join(missing)}")
    return unit


# --------------------------------------------------------------------------- capabilities
def selector_matches(selector: dict, row: dict, axes: tuple[str, ...]) -> bool:
    return all(row.get(k) == v for k, v in selector.items() if k in axes)


def record_modules(record: dict) -> list[str]:
    paths: list[str] = []
    for key in ("search_impl", "surface_rust", "surface", "surface_pyo3"):
        paths += [p for p in record.get(key) or [] if isinstance(p, str)]
    return paths


def _provenance_names(text: str, ident: str) -> bool:
    """Whether a provenance record names `ident`, including as one token of a longer quote."""
    if f'"{ident}"' in text or f"feature {ident}" in text:
        return True
    return any(
        re.search(rf"(?<![\w.]){re.escape(ident)}(?![\w.])", span)
        for span in re.findall(r"`([^`]*)`", text)
    )


_DECLARATION_FILES: dict[str, tuple[str, ...]] | None = None


def capability_declaration_files(root: Path = ROOT) -> dict[str, tuple[str, ...]]:
    """Capability id -> source files whose `evidence_unit!` declaration names it."""
    global _DECLARATION_FILES
    if _DECLARATION_FILES is not None and root == ROOT:
        return _DECLARATION_FILES
    found: dict[str, list[str]] = {}
    pattern = re.compile(r'evidence_unit!\(\s*"capability"\s*,\s*"([^"]+)"\s*\)')
    for path in (root / "crates").rglob("*.rs"):
        rel = path.relative_to(root).as_posix()
        if "/tests/" in rel:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if "evidence_unit!" not in text:
            continue
        for ident in pattern.findall(text):
            found.setdefault(ident, []).append(rel)
    cached = {ident: tuple(paths) for ident, paths in found.items()}
    if root == ROOT:
        _DECLARATION_FILES = cached
    return cached


def record_provenance(record: dict, prov: Provenance) -> list[str]:
    """Provenance records for a capability: named by its id, or naming one of its modules."""
    ident, capability = record["id"], record.get("capability", record["id"])
    found = [s for s in (ident, capability) if s in prov.stems]
    for stem in sorted(prov.stems):
        if stem in found:
            continue
        text = _PROVENANCE_TEXT.setdefault(
            stem, (provenance_links.directory(ROOT) / f"{stem}.toml").read_text(encoding="utf-8")
        )
        if _provenance_names(text, ident):
            found.append(stem)
    if not found:
        for module in capability_declaration_files().get(ident, ()):
            for stem in prov.module(module):
                if stem in found:
                    continue
                text = _PROVENANCE_TEXT.setdefault(
                    stem, (provenance_links.directory(ROOT) / f"{stem}.toml").read_text(encoding="utf-8")
                )
                if module in text:
                    found.append(stem)
    for module in record_modules(record):
        found += [s for s in prov.module(module) if s not in found]
    return found


_PROVENANCE_TEXT: dict[str, str] = {}


def cited_checks(root: Path = ROOT) -> list[dict]:
    """The verification checks named outside the verification test registry: a raw native
    product's independent check (`raw_products!`) and a construction's exact check
    (`support::Construction::checks`). Each must be a verification row, or it could never earn its record. They are the
    inventory the verification lane earns; none attaches a pass to a unit, which only a test
    returning or declaring the unit does. Measurement simulations are excluded."""
    import derived_units
    import unit_index

    simulations = measurement_simulations()
    found: dict[tuple[str, str], dict] = {}
    for claim in raw_native_claims(root).values():
        if name := claim.get("evidence_assertion"):
            path = claim["evidence_test"]
            found.setdefault((path, name), {"evidence_test": path, "evidence_assertion": name,
                                            "id": f"capability:{claim['id']}", "fixtures": []})
    checks = [(key, check) for key, (check, _, _) in unit_index.construction_checks(root).items()]
    checks.extend((key, check) for key, _, references in unit_index.temporal_modality_checks(root).values()
                  for check, _ in references[1:])
    for key, check in checks:
        path, _, name = check.rpartition("::")
        found.setdefault((path, name), {"evidence_test": path, "evidence_assertion": name,
                                        "id": f"construction:{key}", "fixtures": []})
    return [row for key, row in sorted(found.items()) if key not in simulations]


def check_capability(record: dict, prov: Provenance, ledger: Ledger | None = None) -> Unit:
    """A capability unit: a provenance record names it or its modules."""
    unit = Unit("capability", record["id"])
    if not record_provenance(record, prov):
        unit.problems.append("no provenance: no provenance record names this capability or its modules")
    return unit


# --------------------------------------------------------------------------- run
UNIT_GROUPS = ("matrix", "graphless", "capabilities", "constructions")
RAW_NATIVE_SOURCE = "crates/antecedent/src/support/raw_native.rs"
RAW_NATIVE_TESTS = "crates/antecedent/src/support/raw_native/tests.rs"
RAW_NATIVE_CHECK_OWED = "no independent Rust check executes this exact native publication"


def raw_native_claims(root: Path = ROOT) -> dict[tuple[str, str], dict]:
    """Derive raw native obligations from the Rust types that stamp production results."""
    path = root / RAW_NATIVE_SOURCE
    if not path.is_file():
        return {}
    code = test_evidence.mask_rust(path.read_text(encoding="utf-8")).code
    _, _, body = code.partition("\nraw_products! {")
    block, _, _ = body.partition("\n}")
    declared = re.findall(
        r'^\s*(\w+)\s*=>\s*"(raw_native\.[a-z][a-z_0-9]*)",\s*"([^"]+)"'
        r'(?:,\s*"([a-z][a-z_0-9]*)")?;\s*$', block, re.M,
    )
    assertions = [name for _, _, _, name in declared if name]
    if (not declared or len({ident for _, ident, _, _ in declared}) != len(declared)
            or len({variant for variant, _, _, _ in declared}) != len(declared)
            or len(set(assertions)) != len(assertions)
            or len([line for line in block.splitlines() if line.strip()]) != len(declared)):
        raise ValueError(f"{RAW_NATIVE_SOURCE}: missing or duplicate raw Rust publication declarations")
    return {
        ("capability", ident): {
            "id": ident,
            "rust_publication": RAW_NATIVE_SOURCE,
            "native_binding": ident.split(".", 1)[1],
            "rust_variant": variant,
            "rust_operation": operation,
            **({"evidence_test": RAW_NATIVE_TESTS, "evidence_assertion": assertion}
               if assertion else {"verification_debt": RAW_NATIVE_CHECK_OWED}),
            "measurement_reason": "no_interval_reported",
        }
        for variant, ident, operation, assertion in declared
    }


def raw_native_publication_problems(root: Path = ROOT) -> list[str]:
    """Check the concrete Rust return, independent Rust check, and thin Python adapter."""
    claims = raw_native_claims(root)
    if not claims:
        return []
    masked, items = test_evidence.rust_items(root / RAW_NATIVE_SOURCE)
    returned: dict[str, list[str]] = {}
    for item in items:
        if item.kind != "fn":
            continue
        body = masked.skeleton[slice(*item.body)]
        for variable, variant in re.findall(
            r'\blet\s+(\w+)\s*=\s*RawNativeProduct::(\w+)\.begin\(', body,
        ):
            if re.search(rf'\b{re.escape(variable)}\.finish\(', body):
                returned.setdefault(variant, []).append(item.name)

    adapted: dict[str, list[str]] = {}
    for path in (root / "python/src").rglob("*.rs"):
        text = path.read_text(encoding="utf-8")
        if "antecedent::support::raw_native::" not in text:
            continue
        masked, items = test_evidence.rust_items(path)
        for item in items:
            if item.kind != "fn" or not any(attr.startswith("#[pyfunction]") for attr in item.attrs):
                continue
            body = masked.skeleton[slice(*item.body)]
            for producer in re.findall(r'\bantecedent::support::raw_native::(\w+)\(', body):
                if "crate::direct_publication::capture" in body:
                    adapted.setdefault(producer, []).append(item.name)

    test_path = root / RAW_NATIVE_TESTS
    test_bodies = {}
    if test_path.is_file():
        masked, items = test_evidence.rust_items(test_path)
        test_bodies = {item.name: masked.skeleton[slice(*item.body)] for item in items
                       if item.kind == "fn" and any(attr.startswith("#[test]") for attr in item.attrs)}
    problems = []
    for claim in claims.values():
        variant = claim["rust_variant"]
        producer = claim["native_binding"]
        expected = [producer]
        if (actual := returned.pop(variant, [])) != expected:
            problems.append(f"{claim['id']}: expected Rust success boundary {expected}, found {actual}")
        if (actual := adapted.pop(producer, [])) != expected:
            problems.append(f"{claim['id']}: expected Python adapter {expected}, found {actual}")
        if assertion := claim.get("evidence_assertion"):
            body = test_bodies.get(assertion, "")
            if not re.search(rf'\b{re.escape(producer)}\(', body):
                problems.append(f"{claim['id']}: {assertion} does not call the Rust publisher")
    for variant in sorted(returned):
        problems.append(f"raw Rust publication {variant}: no typed owner declaration")
    for producer in sorted(adapted):
        problems.append(f"raw Python adapter {producer}: no typed Rust publisher")
    return problems


def evaluate(ledger: Ledger | None = None, evidence_only: bool = False) -> dict:
    """Check structural candidates, then apply the same earned support as the runtime.

    An already classified ledger can be reused by the verification lane.
    """
    import derived_units
    import unit_index
    from unit_sources import claim_sources

    prov = Provenance()
    sources = claim_sources()
    raw = raw_native_claims()
    records = _load(RECORDS).get("record") or []
    derived = set(derived_units.capabilities())

    fixture_cache: dict = {}
    matrix = [check_cell(row, prov, None, fixture_cache)
              for (kind, _), row in sources.items() if kind == "matrix"]
    graphless = [check_graphless(row, prov, None)
                 for (kind, _), row in sources.items() if kind == "graphless"]

    structural: list[str] = []
    capabilities: list[Unit] = []
    for (kind, ident), row in sources.items():
        if kind != "capability":
            continue
        if ("capability", ident) in raw and ident not in {r["id"] for r in records}:
            unit = Unit(kind, ident)
            if debt := row.get("verification_debt"):
                unit.problems.append(debt)
            else:
                check = test_problems(row["evidence_test"], row["evidence_assertion"], verification=True)
                if check:
                    unit.problems.append(f"no independent check: {check[0]}")
            capabilities.append(unit)
            continue
        capabilities.append(check_capability(row, prov, None))
    # A record no compiled route runs under is not a unit: its checks are operation assurance.
    non_units = [rec["id"] for rec in records if rec["id"] not in derived]
    engineering = [ident for ident in non_units
                   if next(r for r in records if r["id"] == ident).get("support_unit") is False]
    parents = {unit.ident: unit for unit in matrix}
    constructions = [
        Unit(kind, ident, [*parents[ident.partition("#")[0]].problems,
                          *([unit_index.CONSTRUCTION_CHECK_OWED] if check is None else [])],
             recipe=list(parents[ident.partition("#")[0]].recipe))
        for (kind, ident), check in sorted(unit_index.construction_units(sources).items())
    ]
    result = {
        "matrix": matrix,
        "graphless": graphless,
        "capabilities": capabilities,
        "constructions": constructions,
        "closed_records": len(non_units) - len(engineering),
        "aliased": [],
        "engineering": engineering,
        "structural": structural,
        "records_current_owed": (0, 0),
        "evidence_only": True,
    }
    if not evidence_only:
        if ledger is not None:
            result["records_current_owed"] = ledger.counts()
        data = unit_index.build(
            attesting_ids=[], candidates=unit_index.structural_states(result),
            ledger_current=ledger.current_selectors if ledger is not None else None,
        )
        unit_index.verification_support(result, unit_index.resolve(data))
    return result


OWED = "flagged: a current passing record or executable evidence link is owed"
STALE = "independent check: a reviewed item or fixture changed since its review digest was bound"


def cause(problem: str) -> str:
    """The reason class of a problem, without the unit-specific names."""
    if problem.startswith(OWED_PREFIX):
        return OWED
    if "stale" in problem and "reference_review" in problem:
        return STALE
    if problem.startswith("no provenance"):
        if "no estimator" in problem:
            return "provenance: the cell names no estimator"
        if "estimator" in problem:
            return "provenance: an estimator has no provenance record"
        if "method provenance" in problem:
            return "provenance: compiled_units.toml declares no method provenance for the unit"
        if "names this capability" in problem:
            return "provenance: no provenance record names the capability or its modules"
        return "provenance: no provenance record names the implementing module"
    m = re.match(r"no independent check: evidence_kind (\w+) is not", problem)
    if m:
        return f"independent check: evidence_kind {m.group(1)} is not known truth or an external oracle"
    if "no truth or parity fixture" in problem:
        return "independent check: no truth or parity fixture"
    return "independent check: " + problem.removeprefix("no independent check: ")[:70]


def summarize(result: dict) -> dict:
    """The counts every human-facing page quotes: one supported-unit count."""
    groups = {k: result.get(k, []) for k in UNIT_GROUPS}
    ok = {k: sum(1 for u in v if u.supported) for k, v in groups.items()}
    failing = [u for v in groups.values() for u in v if not u.supported]
    return {
        **ok,
        "evidence_only": result.get("evidence_only", False),
        "total": sum(ok.values()),
        "not_supported": len(failing),
        "not_supported_owed": sum(1 for u in failing if u.owed_only),
        "not_supported_other": sum(1 for u in failing if not u.owed_only),
        "listed_matrix": len(groups["matrix"]),
        "matrix_ok": {u.ident for u in groups["matrix"] if u.supported},
        "failing": failing,
    }


# The derived status fields of every embedded support file. They are a pure function of the
# evidence registries and the ledger's currency, never evidence themselves, so a fingerprint
# of an embedded file must drop exactly these keys.
DERIVED_STATUS_FIELDS = ("status", "missing_evidence")


def derived_status(unit: Unit) -> dict:
    """The embedded status of one unit: `supported`, or `not_supported` with its missing evidence."""
    if unit.supported:
        return {"status": "supported", "missing_evidence": []}
    return {"status": "not_supported", "missing_evidence": sorted(dict.fromkeys(unit.problems))}


def headline(summary: dict) -> str:
    """The one support headline. Pages quote this line and no other support count."""
    candidates = summary.get("evidence_only", False)
    population = "Structurally eligible candidate units" if candidates else "Supported units"
    excluded = "structurally ineligible" if candidates else "not supported"
    headline = (
        f"{population}: {summary['total']} (matrix cells {summary['matrix']}, "
        f"graphless rows {summary['graphless']}, capabilities outside the matrix "
        f"{summary['capabilities']}, constructions {summary['constructions']}); "
        f"{excluded}: {summary['not_supported']}"
    )
    if candidates:
        return headline
    return (
        f"{headline} (verification evidence owed only {summary.get('not_supported_owed', 0)}, "
        f"other {summary.get('not_supported_other', 0)})"
    )


# --------------------------------------------------------------------------- compiled units
COMPILED_UNITS = "assurance/support/compiled_units.toml"
PLAN_ROUTE_SOURCE = "crates/antecedent/src/analysis/lowering/registry.rs"
PROGRAM_FAMILIES_SOURCE = "crates/antecedent/src/analysis/lowering/program_families.rs"
# The `PlanRoute::as_str` names of the variants that carry a string and so stay written out in
# the registry.
STRING_ROUTE_VARIANTS = {"CyclicFamily", "ExperimentPlanning", "PropagationChain"}


def _literal_publication_match(
    code: str, syntax: str, *, optional: bool = False,
) -> set[str] | None:
    """Read a finite match whose arms return literal standalone publication gates."""
    gate = re.compile(
        r'\s*(?:\w+::)*begin_publication\(\s*(?:None|Some\(\w+\))\s*,\s*'
        r'&(?:\w+::)*SupportKey::Unit\(\s*(?:\w+::)*UnitId::new\(\s*'
        r'"([\w.]+)"\s*,?\s*\)\s*,?\s*\)\s*,\s*(?:"[\w.:]+"|[A-Za-z_]\w*)'
        r'\s*,?\s*\)\s*' + (r'\.\s*map\(\s*Some\s*\)\s*' if optional else '')
    )
    units = set()

    def parsed_arm(arm: str) -> bool:
        if optional and re.fullmatch(r'\s*Ok\(\s*None\s*\)\s*', arm):
            return True
        literal = gate.fullmatch(arm)
        if literal is None:
            return False
        units.add(literal[1])
        return True

    arm_start = resume = 0
    arrow = None
    for token in re.finditer(r"=>|[(){}\[\],]", syntax):
        position = token.start()
        if position < resume:
            continue
        value = token[0]
        if value in {"(", "{", "["}:
            # Skip delimiters inside the arm pattern or its gate arguments.
            resume = test_evidence._match_bracket(syntax, position) + 1
            if value == "{" and arrow is not None and not syntax[arrow:position].strip():
                if not parsed_arm(code[position + 1:resume - 1]):
                    return None
                arrow = None
                remainder = syntax[resume:].lstrip()
                if remainder.startswith(","):
                    resume = len(syntax) - len(remainder) + 1
                arm_start = resume
        elif value == "=>":
            if arrow is not None:
                return None
            arrow = token.end()
        elif value == ",":
            if arrow is None or not parsed_arm(code[arrow:position]):
                return None
            arrow = None
            arm_start = resume = token.end()
    if arrow is not None:
        if not parsed_arm(code[arrow:]):
            return None
    elif syntax[arm_start:].strip():
        return None
    return units or None


_PUBLICATION_SUCCESS = r'\s*\.\s*(?:returned(?:_interval)?|finish(?:_with)?)\s*\('


def _publication_rebound(identifier: str, prefix: str) -> bool:
    name = re.escape(identifier)
    return bool(re.search(
        r'\blet\s+(?:mut\s+)?' + name + r'\b|\b' + name + r'\s*=(?!=)',
        prefix,
    ))


def _optional_publication_return(identifier: str, tail: str) -> bool:
    """Recognize a successful receipt reached via unwrapping the same optional gate."""
    unwrap = re.search(
        r'\bif\s+let\s+Some\(\s*(\w+)\s*\)\s*=\s*' + re.escape(identifier) + r'\s*(\{)',
        tail,
    )
    if unwrap is None or _publication_rebound(identifier, tail[:unwrap.start()]):
        return False
    opening = unwrap.start(2)
    closing = test_evidence._match_bracket(tail, opening)
    body = tail[opening + 1:closing]
    receiver = unwrap[1]
    returned = re.search(r'\b' + re.escape(receiver) + _PUBLICATION_SUCCESS, body)
    return returned is not None and not _publication_rebound(receiver, body[:returned.start()])


def standalone_capability_publishers(root: Path, *, problems: list[str] | None = None) -> set[str]:
    """Find static unit owners actually used at a standalone Rust publication boundary."""
    files = []
    constants: dict[str, set[str]] = {}
    owner = r'(?:(?:\w+::)*UnitId::new\(\s*"([^"]+)"\s*,?\s*\)|([A-Za-z_]\w*))'
    for path in (root / "crates/antecedent/src").rglob("*.rs"):
        raw = path.read_text(encoding="utf-8")
        if not ("UnitId" in raw or "begin_publication(" in raw):
            continue
        masked, items = test_evidence.rust_items(path)
        local: dict[str, set[str]] = {}
        for constant, literal in re.findall(
            r'\bconst\s+([A-Z][A-Z0-9_]*)\s*:\s*(?:\w+::)*UnitId\s*=\s*'
            r'(?:\w+::)*UnitId::new\(\s*"([^"]+)"\s*,?\s*\)',
            masked.code,
        ):
            constants.setdefault(constant, set()).add(literal)
            local.setdefault(constant, set()).add(literal)
        files.append((path, masked, items, local))
    found = set()
    for path, masked, items, local in files:
        for item in items:
            if item.kind != "fn" or any(attr.startswith("#[test") for attr in item.attrs):
                continue
            body = masked.code[slice(*item.body)]
            syntax = masked.skeleton[slice(*item.body)]
            for match in re.finditer(r'\blet\s+(\w+)\s*=\s*match\s+&?\w+\s*(\{)', syntax):
                opening = match.start(2)
                closing = test_evidence._match_bracket(syntax, opening)
                arms = body[opening + 1:closing]
                if not re.search(r'\bbegin_publication\s*\(', syntax[opening + 1:closing]):
                    continue
                tail = syntax[closing + 1:]
                direct = re.search(r'\b' + re.escape(match[1]) + _PUBLICATION_SUCCESS, tail)
                optional = _optional_publication_return(match[1], tail)
                if not (optional or (direct and not _publication_rebound(match[1], tail[:direct.start()]))):
                    continue
                units = _literal_publication_match(
                    arms, syntax[opening + 1:closing], optional=optional,
                )
                if units is not None:
                    found.update(units)
                    continue
                problem = f"{path.relative_to(root)}::{item.name}: unresolved standalone publication match"
                if problems is None:
                    raise ValueError(problem)
                problems.append(problem)
            for match in re.finditer(
                r'\blet\s+(\w+)\s*=\s*(?:match\s+)?(?:\w+::)*(?:begin_publication|when_supported)\s*\('
                r'[^;]*?\bSupportKey::Unit\(\s*' + owner + r'\s*,?\s*\)',
                body,
            ):
                token, literal, constant = match.groups()
                if not re.search(
                    r'\b' + re.escape(token) + _PUBLICATION_SUCCESS,
                    body[match.end():],
                ):
                    continue
                if literal:
                    found.add(literal)
                else:
                    declarations = re.findall(
                        r'\blet\s+' + re.escape(constant) + r'\s*=\s*(?:\w+::)*UnitId::new\(\s*'
                        r'"([^"]+)"\s*,?\s*\)',
                        body[:match.start()],
                    )
                    choices = set(declarations) or local.get(constant, constants.get(constant, set()))
                    if len(choices) == 1:
                        found.update(choices)
                        continue
                    detail = (f"ambiguous typed unit {constant}: {', '.join(sorted(choices))}"
                              if choices else f"unresolved typed unit {constant}")
                    problem = f"{path.relative_to(root)}::{item.name}: {detail}"
                    if problems is None:
                        raise ValueError(problem)
                    problems.append(problem)
    return found


@cache
def compiled_capability_publishers(root: Path = ROOT) -> set[str]:
    """Take capability candidates from the same route table and boundaries the compiler uses."""
    from support_units import capability_routes

    return set(capability_routes(root).values()) \
        | standalone_capability_publishers(root) | {ident for _, ident in raw_native_claims(root)}


def capability_product(record: dict, compiled_publishers: set[str]) -> bool:
    """A capability publishes a result when a compiled route or a publication boundary runs it."""
    return record.get("id") in compiled_publishers


def program_family_rows(families_text: str) -> dict[str, str]:
    """Each program-family variant of `program_families.rs` with the `RouteFamily` that lowers it
    (its unit is derived from the two, `generate_compiled_units.route_units`)."""
    return dict(re.findall(r"^\s+([A-Z][A-Za-z0-9]*) => ([A-Z][A-Za-z0-9]*);", families_text, re.M))


def plan_route_variants(registry_text: str, families_text: str) -> set[str]:
    """Every named variant of `PlanRoute`: the matrix cells of the `route_lowerings!` table in the
    registry, the program families of `program_families.rs`, and the string-carrying variants."""
    start = registry_text.find("route_lowerings! {")
    cells = re.findall(
        r"^\s+([A-Z][A-Za-z0-9]*) => [a-z_0-9]+ as [A-Za-z0-9]+(?:\s+in\s+capability)?,",
        registry_text[start:] if start >= 0 else "",
        re.M,
    )
    if not cells:
        return set()
    return set(cells) | set(program_family_rows(families_text)) | STRING_ROUTE_VARIANTS
