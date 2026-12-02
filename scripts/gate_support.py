"""One support rule for every supported unit, and the one support count.

A supported unit is one scientific combination or one named Rust publication:

  matrix cell     assurance/support/support_cells.toml        one [[cell]] per (query, graph class,
                                                    structure, inference, validation)
  graphless row   assurance/support/support_graphless.toml    one [[support]] per design-family method
  capability      assurance/support/capability_records.toml   one supported [[record]] for a capability
                  outside the matrix               with no matrix axes (transport stages,
                                                    adaptive procedures, decisions, bridges)
  construction    compiler construction registry  one qualified construction on a matrix cell

A record whose scientific combination is already a matrix cell or graphless row names it with
`matrix_units` (selectors over the five cell axes) or `graphless_units` (selectors over family,
design, method). Such a record is an alias of those units: it is not counted again, and its
routes are entry points of them.

One rule decides support for every unit:

  provenance   a provenance record (assurance/verification/provenance/*.toml) exists for the algorithm
  independent  an executed check against something other than this library's own output:
  check        known truth, an analytic or enumerated value, or an external/reference
               implementation. Internal consistency, a frozen own output (regression pin)
               and "implementation exists" never count.

  current      every scientific check the unit cites has a CURRENT PASSING record in the
  record       scientific-records ledger (assurance/verification/records.toml, maintained by
               assurance/verification/scientific_records.py). A record is current while the fingerprint of
               everything the check depends on is unchanged. A flagged or missing record
               (including a failing check, which is never recorded) makes the unit
               not_supported with missing evidence `flagged: <selector>`, until the scientific
               lane re-earns it. The release build refuses the unit like any other
               not_supported route; the development build runs it with `would_refuse`.

API and stage routes listed under a record are entry points. They have no support status of
their own: a route is open only as an entry point of a supported unit, and refuses with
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
from collections import Counter
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from _repo import REPO_ROOT as ROOT
from _repo import ensure_scripts_on_path

ensure_scripts_on_path()

import _repo  # noqa: E402
import provenance_links  # noqa: E402
import test_evidence  # noqa: E402
from evidence_kinds import KNOWN_TRUTH_KINDS, fixture_kind_problems  # noqa: E402

CELLS = "assurance/support/support_cells.toml"
GRAPHLESS = "assurance/support/support_graphless.toml"
RECORDS = "assurance/support/capability_records.toml"
UNIT_INDEX = "assurance/unit_index.json"
IDS = "crates/antecedent/src/strategy_table/ids.rs"

CELL_AXES = ("query", "graph_class", "structure", "inference", "validation")
GRAPHLESS_AXES = ("family", "design", "method")

# Fixture roles that are an independent verification check. `truth` is exact agreement with a
# closed form, an enumerated model or a simulation truth; `parity` is agreement with a
# reference implementation. Positive, negative, artifact, invariance, budget, lifecycle and
# regression fixtures are software checks; a calibration fixture is a measured coverage
# attestation and is a separate claim (see the coverage records).
INDEPENDENT_FIXTURE_ROLES = ("truth", "parity")
# A record fixture may state its own evidence kind; only a known-truth kind counts.
CALIBRATION_ROLE = "calibration"


@dataclass
class Unit:
    kind: str  # matrix | graphless | capability
    ident: str
    problems: list[str] = field(default_factory=list)
    # Ledger selectors of the cited scientific checks whose record is owed.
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
        """Not supported for no reason other than owed scientific records."""
        return bool(self.problems) and all(p.startswith(OWED_PREFIX) for p in self.problems)


def _load(rel: str) -> dict:
    return _repo.load_toml(ROOT / rel)


OWED_PREFIX = "flagged: "


class Ledger:
    """Which cited scientific checks have a current passing record in the ledger.

    Classification is `scientific_records.classify`: the fingerprint comes from
    `evidence_fingerprint`, the records from `assurance/verification/records.toml`. Nothing here
    fingerprints or reads records itself. A cited check that is not a scientific row can
    never be recorded, so it is owed."""

    def __init__(self) -> None:
        self._owed: dict[tuple[str, str], str] | None = None
        self._current: set[tuple[str, str]] = set()
        self.current_selectors: set[str] = set()

    def _load(self) -> None:
        import scientific_records

        rows = scientific_records.all_scientific_rows(ROOT)
        owed, current = scientific_records.classify(ROOT, rows)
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


def test_problems(path: str, name: str, *, scientific: bool = False) -> list[str]:
    """Check the declaration under the ordinary or explicit scientific execution policy."""
    key = (path, name, scientific)
    if key not in _TEST_CACHE:
        file = ROOT / path
        if not file.is_file():
            found = [f"{path}: missing"]
        elif path.endswith(".rs"):
            found = list(test_evidence.static_rust_test(
                file, name, features=scientific, allow_ignored=scientific,
            ).problems)
        elif path.endswith(".py"):
            found = list(test_evidence.static_python_test(file, name))
        else:
            found = [f"{path}: not a Rust or Python test"]
        _TEST_CACHE[key] = found
    return _TEST_CACHE[key]


_SIMULATIONS: set[tuple[str, str]] | None = None


def calibration_simulations() -> set[tuple[str, str]]:
    """Registered repeated-sampling calibration checks (engineering/test_registry.toml)."""
    global _SIMULATIONS
    if _SIMULATIONS is None:
        _SIMULATIONS = {
            (r["evidence_test"], r["evidence_assertion"])
            for r in test_evidence.registered_calibration_simulations()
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
    unit = Unit("matrix", cell_ident(cell))
    estimators = cell.get("estimators") or []
    if not estimators:
        unit.problems.append("no provenance: the cell names no estimator")
        unit.recipe.append("the cell names no estimator")
    for est in estimators:
        if est not in prov.estimators:
            unit.recipe.append(f"estimator {est!r} is not a closed EstimatorId")
        why = prov.estimator(est)
        if why:
            unit.problems.append(f"no provenance: {why}")
    kind = cell.get("evidence_kind")
    if kind not in KNOWN_TRUTH_KINDS:
        unit.problems.append(
            f"no independent check: evidence_kind {kind} is not known truth or an external oracle"
        )
        return unit
    fixture = cell.get("known_truth_fixture")
    if not isinstance(fixture, str) or not (ROOT / fixture).exists():
        unit.problems.append(f"no independent check: known_truth_fixture {fixture!r} is missing")
    else:
        key = (fixture, kind, cell.get("inference"), repr(cell.get("evidence_fields")))
        if fixture_cache is None:
            problems = fixture_kind_problems(ROOT, cell)
        else:
            if key not in fixture_cache:
                fixture_cache[key] = fixture_kind_problems(ROOT, cell)
            problems = fixture_cache[key]
        for why in problems:
            unit.problems.append(f"no independent check: {why}")
    test, name = cell.get("evidence_test"), cell.get("evidence_assertion")
    if not (test and name):
        unit.problems.append("no independent check: no evidence_test/evidence_assertion")
    else:
        if (test, name) in calibration_simulations():
            unit.problems.append(
                f"no independent check: {test}::{name} is a calibration simulation, not an independent check"
            )
        why_not = test_problems(test, name)
        for why in why_not:
            unit.problems.append(f"no independent check: {test}::{name}: {why}")
        if not why_not:
            unit.require_current(ledger, test, name)
    return unit


# --------------------------------------------------------------------------- graphless rows
def graphless_ident(row: dict) -> str:
    return f"{row['family']}:{row['design']}:{row['method']}:{row['inference_claim']}"


def check_graphless(row: dict, prov: Provenance, ledger: Ledger | None = None) -> Unit:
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
    # The independent check is `independent_check`; a row that names none falls back to its
    # `known_truth_test`. A registered calibration simulation never satisfies the rule.
    citation = graphless_citation(row)
    if citation is None:
        unit.problems.append("no independent check: no independent_check or known_truth_test")
    else:
        field_name, path, name = citation
        ref = f"{path}::{name}"
        if (path, name) in calibration_simulations():
            unit.problems.append(
                f"no independent check: {field_name} {ref} is a calibration simulation, not an independent check"
            )
        why_not = test_problems(path, name)
        for why in why_not:
            unit.problems.append(f"no independent check: {field_name} {ref}: {why}")
        if not why_not:
            unit.require_current(ledger, path, name)
    return unit


# --------------------------------------------------------------------------- capabilities
def selector_matches(selector: dict, row: dict, axes: tuple[str, ...]) -> bool:
    return all(row.get(k) == v for k, v in selector.items() if k in axes)


def record_modules(record: dict) -> list[str]:
    paths: list[str] = []
    for key in ("search_impl", "surface_rust", "surface", "surface_pyo3"):
        paths += [p for p in record.get(key) or [] if isinstance(p, str)]
    return paths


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
        if f'"{ident}"' in text or f"`{ident}`" in text or f"feature {ident}" in text:
            found.append(stem)
    for module in record_modules(record):
        found += [s for s in prov.module(module) if s not in found]
    return found


_PROVENANCE_TEXT: dict[str, str] = {}


def graphless_citation(row: dict) -> tuple[str, str, str] | None:
    """A graphless row's independent check: (field, test path, function), or None."""
    ref = row.get("independent_check") or row.get("known_truth_test")
    field_name = "independent_check" if row.get("independent_check") else "known_truth_test"
    if not isinstance(ref, str) or "::" not in ref:
        return None
    path, name = ref.split("::", 1)
    defining = test_evidence.rust_defining_file(ROOT / path, name) if path.endswith(".rs") else None
    if defining is not None:
        path = defining.relative_to(ROOT).as_posix()
    return field_name, path, name


def capability_citations(record: dict) -> tuple[list[dict], list[str]]:
    """A capability's fixtures in an independent role with a known-truth kind and a cited
    test, and why the others in that role do not count (before resolving the test)."""
    cited, notes = [], []
    for fx in record.get("fixtures") or []:
        if fx.get("role") not in INDEPENDENT_FIXTURE_ROLES:
            continue
        kind = fx.get("evidence_kind")
        if kind is not None and kind not in KNOWN_TRUTH_KINDS:
            notes.append(f"{fx['id']}: evidence_kind {kind}")
            continue
        if not (fx.get("evidence_test") and fx.get("evidence_assertion")):
            notes.append(f"{fx['id']}: no cited test")
            continue
        cited.append(fx)
    return cited, notes


def cited_checks(root: Path = ROOT) -> list[dict]:
    """Every check the support rule cites as a unit's independent check outside the claim
    registries (graphless rows, capability records, constructions): each must be a scientific row, or it
    could never earn the record the rule requires. Calibration simulations are excluded,
    as the rule excludes them."""
    import unit_index

    simulations = calibration_simulations()
    found: dict[tuple[str, str], dict] = {}
    for row in _repo.load_toml(root / GRAPHLESS).get("support") or []:
        citation = graphless_citation(row)
        if citation is not None:
            _, path, name = citation
            found.setdefault((path, name), {"evidence_test": path, "evidence_assertion": name,
                                            "id": f"{GRAPHLESS}::{graphless_ident(row)}", "fixtures": []})
    for record in _repo.load_toml(root / RECORDS).get("record") or []:
        if not unit_index.publishes_product("capability", record) \
                or record.get("matrix_units") or record.get("graphless_units"):
            continue
        for fx in capability_citations(record)[0]:
            found.setdefault((fx["evidence_test"], fx["evidence_assertion"]),
                             {"evidence_test": fx["evidence_test"], "evidence_assertion": fx["evidence_assertion"],
                              "id": f"{RECORDS}::{record['id']}", "fixtures": []})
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


def independent_fixtures(record: dict) -> tuple[list[dict], list[str]]:
    """Fixtures that are an independent check, and why others in the role set do not count."""
    good: list[dict] = []
    cited, notes = capability_citations(record)
    for fx in cited:
        test, name = fx["evidence_test"], fx["evidence_assertion"]
        if (test, name) in calibration_simulations():
            notes.append(f"{fx['id']}: {test}::{name} is a calibration simulation")
            continue
        why = test_problems(test, name, scientific=True)
        if why:
            notes.append(f"{fx['id']}: {test}::{name}: {why[0]}")
            continue
        good.append(fx)
    return good, notes


def check_capability(record: dict, prov: Provenance, ledger: Ledger | None = None) -> Unit:
    unit = Unit("capability", record["id"])
    if not record_provenance(record, prov):
        unit.problems.append("no provenance: no provenance record names this capability or its modules")
    good, notes = independent_fixtures(record)
    if not good:
        have = Counter(f.get("role") for f in record.get("fixtures") or [])
        extra = "; ".join(notes[:2]) if notes else "no truth or parity fixture"
        calibration = have.get(CALIBRATION_ROLE, 0)
        unit.problems.append(
            "no independent check: "
            + extra
            + (f" ({calibration} calibration fixture(s) are coverage attestations, not a truth check)" if calibration else "")
        )
    for fx in good:
        unit.require_current(ledger, fx["evidence_test"], fx["evidence_assertion"])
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
            "status": "not_supported",
            "rust_publication": RAW_NATIVE_SOURCE,
            "native_binding": ident.split(".", 1)[1],
            "rust_variant": variant,
            "rust_operation": operation,
            **({"evidence_test": RAW_NATIVE_TESTS, "evidence_assertion": assertion}
               if assertion else {"scientific_debt": RAW_NATIVE_CHECK_OWED}),
            "calibration_reason": "no_interval_reported",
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
    import unit_index
    from unit_sources import claim_sources

    prov = Provenance()
    cells = _load(CELLS).get("cell") or []
    rows = _load(GRAPHLESS).get("support") or []
    records = _load(RECORDS).get("record") or []
    compiled_publishers = compiled_capability_publishers()

    fixture_cache = {}
    matrix = [check_cell(c, prov, None, fixture_cache) for c in cells]
    graphless = [check_graphless(r, prov, None) for r in rows]

    structural: list[str] = []
    aliased: list[tuple[str, int, int]] = []
    capabilities: list[Unit] = []
    closed = 0
    engineering: list[str] = []
    for rec in records:
        if not capability_product(rec, compiled_publishers):
            if rec.get("support_unit") is False:
                engineering.append(rec["id"])
            else:
                closed += 1
            continue
        m_sel = rec.get("matrix_units") or []
        g_sel = rec.get("graphless_units") or []
        if m_sel or g_sel:
            hit_m = [c for c in cells if any(selector_matches(s, c, CELL_AXES) for s in m_sel)]
            hit_g = [r for r in rows if any(selector_matches(s, r, GRAPHLESS_AXES) for s in g_sel)]
            for sel_list, hits, label in ((m_sel, hit_m, "matrix_units"), (g_sel, hit_g, "graphless_units")):
                for sel in sel_list:
                    axes = CELL_AXES if label == "matrix_units" else GRAPHLESS_AXES
                    bad = [k for k in sel if k not in axes]
                    if bad:
                        structural.append(f"{rec['id']}: {label} selector has unknown key(s) {bad}")
                    elif not any(selector_matches(sel, h, axes) for h in hits):
                        structural.append(f"{rec['id']}: {label} selector {sel} matches no unit")
            aliased.append((rec["id"], len(hit_m), len(hit_g)))
            continue
        capabilities.append(check_capability(rec, prov, None))
    sources = claim_sources()
    for (kind, ident), row in raw_native_claims().items():
        if any(rec["id"] == ident for rec in records):
            continue
        unit = Unit(kind, ident)
        if debt := row.get("scientific_debt"):
            unit.problems.append(debt)
        else:
            check = test_problems(row["evidence_test"], row["evidence_assertion"], scientific=True)
            if check:
                unit.problems.append(f"no independent check: {check[0]}")
        capabilities.append(unit)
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
        "closed_records": closed,
        "aliased": aliased,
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
            include_method_scopes=False,
        )
        unit_index.scientific_support(result, unit_index.resolve(data))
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
        f"{headline} (scientific evidence owed only {summary.get('not_supported_owed', 0)}, "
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
    """Compiler ownership implies evidence debt independently of historical claim metadata."""
    return record.get("id") in compiled_publishers or (
        record.get("status") == "supported" and record.get("support_unit") is not False
    )


def program_family_rows(families_text: str) -> dict[str, str]:
    """Each program-family variant of `program_families.rs` with its `unit "..."` key."""
    return {
        name: unit
        for name, unit in re.findall(
            r'^\s+([A-Z][A-Za-z0-9]*) => [A-Za-z0-9]+, unit "([^"]*)";', families_text, re.M
        )
    }


def plan_route_variants(registry_text: str, families_text: str) -> set[str]:
    """Every named variant of `PlanRoute`: the matrix cells of the `route_lowerings!` table in the
    registry, the program families of `program_families.rs`, and the string-carrying variants."""
    start = registry_text.find("route_lowerings! {")
    cells = re.findall(
        r'^\s+([A-Z][A-Za-z0-9]*) => [a-z_0-9]+ as [A-Za-z0-9]+(?:\s+in\s+"[^"]+")?,',
        registry_text[start:] if start >= 0 else "",
        re.M,
    )
    if not cells:
        return set()
    return set(cells) | set(program_family_rows(families_text)) | STRING_ROUTE_VARIANTS
