#!/usr/bin/env python3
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

The same run checks the sources the units come from: the support axes against the live public
surface, the n/a and refusal-reason rules, the generated graphless supports, and the transport
stage registry.

    python3 scripts/gate_support.py                    # fail on any unit that violates the rule
    python3 scripts/gate_support.py --evidence-only    # structural candidate inventory only
    python3 scripts/gate_support.py --report           # print every violation and the not-supported
                                                       # breakdown (owed records vs other), exit 0
    python3 scripts/gate_support.py --cited-tests      # also resolve every cited test through
                                                       # `cargo test -- --list` (builds, never runs)
    python3 scripts/gate_support.py --cited-tests --matrix-shard 3   # one eighth of the matrix cells
    python3 scripts/gate_support.py --transport PATH   # check one transport registry (self-tests)
    python3 scripts/gate_support.py --self-test        # stubbed listings, no compile

The default run is static source reading: no cargo, no test execution. Cited tests are resolved
as declared, compiled, non-ignored test functions; executing them stays with the evidence runners.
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


import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from functools import cache
from itertools import product
from pathlib import Path

from _repo import REPO_ROOT as ROOT
from _repo import ensure_scripts_on_path

ensure_scripts_on_path()

import _repo  # noqa: E402
import provenance_links  # noqa: E402
import route_behaviour  # noqa: E402
import test_evidence  # noqa: E402
from evidence_kinds import EVIDENCE_KINDS as ALL_EVIDENCE_KINDS  # noqa: E402
from evidence_kinds import KNOWN_TRUTH_KINDS, fixture_kind_problems  # noqa: E402
from test_evidence import (  # noqa: E402
    checked_execution_body_problems,
    closure,
    resolve_python_test,
    resolve_rust_test,
)
from transport_replay_contract import (  # noqa: E402
    posterior_consumer_problems,
    shared_evidence_problems,
    source_replay_problems,
)

CELLS = "assurance/support/support_cells.toml"
GRAPHLESS = "assurance/support/support_graphless.toml"
RECORDS = "assurance/support/capability_records.toml"
MANIFEST = "assurance/support/capabilities/route_manifest.toml"
UNIT_INDEX = "assurance/unit_index.json"
IDS = "crates/antecedent/src/strategy_table/ids.rs"

CELL_AXES = ("query", "graph_class", "structure", "inference", "validation")
GRAPHLESS_AXES = ("family", "design", "method")

# Fixture roles that are an independent scientific check. `truth` is exact agreement with a
# closed form, an enumerated model or a simulation truth; `parity` is agreement with a
# reference implementation. Positive, negative, artifact, invariance, budget, lifecycle and
# regression fixtures are software checks; a calibration fixture is a measured coverage
# attestation and is a separate claim (see check_capability_records / coverage records).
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


def route_estimator(route: dict, estimators: dict[str, dict]) -> dict | None:
    """The estimator a route runs: its own wire id, else the one its notes name."""
    if route["id"] in estimators:
        return estimators[route["id"]]
    for wire_id, info in estimators.items():
        if re.search(rf"\bestimator {re.escape(wire_id)}\b", route["notes"]):
            return info
    return None


# Graphless routes that dispatch through an analysis module and execute in an estimate module
# that owns the provenance record.
GRAPHLESS_EXECUTING_MODULE = {
    route: "crates/antecedent-estimate/src/association.rs"
    for route in (
        "association.descriptive.static",
        "association.descriptive.temporal",
        "bayesian.association.descriptive.static",
        "bayesian.association.descriptive.temporal",
    )
}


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


def graphless_routes(row: dict, manifest: dict) -> list[dict]:
    """The manifest routes that run this row: by route id, else by the retained test it cites."""
    prefix = f"graphless.{row['family']}.{row['design']}.{row['method']}"
    found = [r for r in manifest["route"] if r["id"] == prefix or r["id"].startswith(prefix + ".")]
    if found:
        return found
    cited = {row.get("known_truth_test"), row.get("retained_route_test")} - {None}
    return [r for r in manifest["route"] if r.get("retained_route_test") in cited]


def check_graphless(row: dict, prov: Provenance, manifest: dict, ledger: Ledger | None = None) -> Unit:
    unit = Unit("graphless", graphless_ident(row))
    routes = graphless_routes(row, manifest)
    if not routes:
        unit.problems.append("no provenance: the route manifest has no route for this row")
        unit.recipe.append("the route manifest has no route for this row")
    else:
        modules: list[str] = []
        pairs: list[str] = []
        for route in routes:
            modules.append(str(route["owning_module"]).split(" ")[0])
            if route["id"] in GRAPHLESS_EXECUTING_MODULE:
                modules.append(GRAPHLESS_EXECUTING_MODULE[route["id"]])
            info = route_estimator(route, prov.estimators)
            pairs += list(info["provenance"]) if info else []
        named = [s for m in modules for s in prov.module(m)] + [
            p for p in pairs if provenance_links.resolve(p, prov.stems)
        ]
        if not named:
            unit.problems.append(
                f"no provenance: no provenance record names {', '.join(dict.fromkeys(modules))}"
            )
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
    compiled_publishers = compiled_capability_publishers(root)
    for record in _repo.load_toml(root / RECORDS).get("record") or []:
        if not capability_product(record, compiled_publishers) \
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
    manifest = _load(MANIFEST)
    compiled_publishers = compiled_capability_publishers()

    fixture_cache = {}
    matrix = [check_cell(c, prov, None, fixture_cache) for c in cells]
    graphless = [check_graphless(r, prov, manifest, None) for r in rows]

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
        if "route manifest" in problem:
            return "provenance: no route for the row in the route manifest"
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



# --------------------------------------------------------------------------- graphless citations
def graphless_cited() -> list[tuple[Path, str]]:
    import generate_graphless_support as graphless

    cited = sorted(
        {
            row[field]
            for row in graphless.load_rows()
            for field in ("known_truth_test", "retained_route_test")
        }
    )
    if not cited:
        sys.exit("graphless support evidence list is empty")
    # A citation by module file resolves to the child module file that defines the test, the
    # same file the generator's calibration-simulation exclusion keys on.
    out = set()
    for citation in cited:
        source = graphless.citation_source(citation)
        if source is None:
            path, function = citation.split("::")
            out.add((ROOT / path, function))
        else:
            out.add((ROOT / source[0], source[1]))
    return sorted(out)


def graphless_cited_problems(
    cited: list[tuple[Path, str]], excluded: set[tuple[str, str]] | None = None
) -> list[str]:
    """Each cited graphless test must be listed by cargo, non-ignored, and in the software lane."""
    found = []
    for path, function in cited:
        relative = path.relative_to(ROOT).as_posix()
        if excluded and (relative, function) in excluded:
            found.append(f"{relative}::{function}: calibration simulation is excluded from the software lane")
            continue
        _, reasons = resolve_rust_test(path, function)
        found.extend(f"{relative}::{function}: {reason}" for reason in reasons)
    return found


def graphless_self_test() -> None:
    """Stub the cargo listing so the fail-closed behaviour is checked without compiling: a cited
    name listed only under another module, or listed as ignored, must fail; the exact listing
    must pass. A citation by module file resolves to the child module file that defines the
    test, and a calibration simulation cited that way is still excluded."""
    import generate_graphless_support as graphless

    cited = graphless_cited()

    def listing_key(path: Path, function: str) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        _, crate, target = test_evidence.target_root(path)
        return crate, tuple(target), tuple(sorted(set(test_evidence.rust_test_features(path, function))))

    targets: dict[tuple[str, tuple[str, ...], tuple[str, ...]], set[str]] = {}
    for path, function in cited:
        root_file, _, _ = test_evidence.target_root(path)
        targets.setdefault(listing_key(path, function), set()).add(
            test_evidence.libtest_name(path, function, root_file)
        )
    path0, function0 = cited[0]
    root0, _, _ = test_evidence.target_root(path0)
    key0 = listing_key(path0, function0)
    full0 = test_evidence.libtest_name(path0, function0, root0)

    def run(name: str, listing: dict, ignored: set[str], want_fail: bool) -> None:
        test_evidence._CARGO_LIST_CACHE.clear()
        for key, names in listing.items():
            test_evidence._CARGO_LIST_CACHE[key] = (set(names), ignored if key == key0 else set(), None)
        got = graphless_cited_problems(cited)
        if bool(got) != want_fail:
            sys.exit(
                f"graphless self-test {name}: expected {'failure' if want_fail else 'pass'}, got {got}"
            )
        print(f"ok  {name}")

    run("exact listing passes", targets, set(), False)
    moved = {k: set(v) for k, v in targets.items()}
    moved[key0] = (moved[key0] - {full0}) | {f"elsewhere::tests::{function0}"}
    run("same function name in another module fails", moved, set(), True)
    run("cited test listed as ignored fails", targets, {full0}, True)
    excluded = {(path0.relative_to(ROOT).as_posix(), function0)}
    if not graphless_cited_problems([(path0, function0)], excluded):
        sys.exit("graphless self-test: excluded simulation must be incomplete")
    print("ok  excluded simulation is incomplete")

    # A registered simulation that lives in a child module file, cited by its parent module
    # file: the citation resolves to the defining file, and the exclusion applies to it there.
    def parent_module(child: Path) -> Path:
        return child.parent.parent / f"{child.parent.name}.rs"

    simulation = next(
        (
            r
            for r in test_evidence.registered_calibration_simulations()
            if "/src/" in r["evidence_test"]
            and Path(r["evidence_test"]).name != "mod.rs"
            and (ROOT / parent_module(Path(r["evidence_test"]))).is_file()
        ),
        None,
    )
    if simulation is None:
        sys.exit("graphless self-test: no registered simulation in a child module file to resolve")
    child = Path(simulation["evidence_test"])
    parent = parent_module(child)
    name = simulation["evidence_assertion"]
    citation = f"{parent.as_posix()}::{name}"
    if graphless.citation_source(citation) != (child.as_posix(), name):
        sys.exit(f"graphless self-test: {citation} must resolve to {child.as_posix()}")
    print("ok  module-file citation resolves to its child module file")
    if (child.as_posix(), name) not in graphless.calibration_simulations():
        sys.exit(f"graphless self-test: {citation} must be a calibration simulation by its defining file")
    print("ok  simulation cited by module file is excluded by its defining file")
    print("graphless support self-test: ok")


def graphless_generated_problems() -> list[str]:
    """The generated graphless supports are current (generate_graphless_support.py --check)."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_graphless_support.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return []
    return [line for line in (result.stdout + result.stderr).splitlines() if line.strip()] or [
        "generate_graphless_support.py --check failed"
    ]


# --------------------------------------------------------------------------- support matrix
MATRIX_EVIDENCE_KINDS = ALL_EVIDENCE_KINDS - {"process_attested"}


# --------------------------------------------------------------------------- compiled units
COMPILED_UNITS = "assurance/support/compiled_units.toml"
UNIT_STATUS = "crates/antecedent-io-core/data/unit_support_status.json"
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
    table = root / COMPILED_UNITS
    routes = _repo.load_toml(table).get("route", []) if table.is_file() else []
    return {
        row["unit"] for row in routes if row.get("unit_kind") == "capability"
    } | standalone_capability_publishers(root) | {ident for _, ident in raw_native_claims(root)}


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
        r"^\s+([A-Z][A-Za-z0-9]*) => [a-z_0-9]+ as [A-Za-z0-9]+,",
        registry_text[start:] if start >= 0 else "",
        re.M,
    )
    if not cells:
        return set()
    return set(cells) | set(program_family_rows(families_text)) | STRING_ROUTE_VARIANTS


def compiled_unit_problems(
    compiled: dict | None = None,
    records: list[dict] | None = None,
    status: dict | None = None,
    rows: list[dict] | None = None,
    registry_text: str | None = None,
    families_text: str | None = None,
    check_files: bool = True,
) -> list[str]:
    """Every compiled route bound to a support unit names a unit that exists, and the record of
    that unit agrees with the binding. A unit is one of three kinds of source, and a compiled
    route outside the support matrix is bound to a capability record or a graphless row by
    assurance/support/compiled_units.toml; the Rust table is generated from that file.

    Every program family and every string-carrying route has a unit binding."""
    compiled = compiled if compiled is not None else _load(COMPILED_UNITS)
    records = records if records is not None else _load(RECORDS).get("record") or []
    status = status if status is not None else json.loads((ROOT / UNIT_STATUS).read_text(encoding="utf-8"))
    rows = rows if rows is not None else _load(GRAPHLESS).get("support") or []
    if registry_text is None:
        registry_text = (ROOT / PLAN_ROUTE_SOURCE).read_text(encoding="utf-8")
    if families_text is None:
        families_text = (ROOT / PROGRAM_FAMILIES_SOURCE).read_text(encoding="utf-8")
    variants = plan_route_variants(registry_text, families_text)
    family_units = program_family_rows(families_text)

    record_ids: dict[str, dict] = {}
    for record in records:
        record_ids[record["id"]] = record
        record_ids.setdefault(record.get("capability", record["id"]), record)
    status_ids = {unit["id"] for unit in status.get("capabilities") or []}
    graphless_ids = {graphless_ident(row) for row in rows}

    found: list[str] = []
    bound: dict[str, set[str]] = {}
    seen: set[str] = set()
    for row in compiled.get("route") or []:
        route, kind, unit = row.get("lowering"), row.get("unit_kind"), row.get("unit")
        where = f"{COMPILED_UNITS}: {route}"
        if route in seen:
            found.append(f"{where}: bound twice")
        seen.add(route)
        if variants and route not in variants:
            found.append(f"{where}: not a PlanRoute variant")
        if route in family_units and family_units[route] != unit:
            found.append(
                f"{where}: unit {unit} but the {PROGRAM_FAMILIES_SOURCE} row says "
                f"{family_units[route] or 'no unit'}"
            )
        if kind == "capability":
            if unit not in record_ids:
                found.append(f"{where}: unit {unit} is not a record in {RECORDS}")
            if unit not in status_ids:
                found.append(f"{where}: unit {unit} has no derived status in {UNIT_STATUS}")
            bound.setdefault(unit, set()).add(route)
        elif kind == "graphless":
            if unit not in graphless_ids:
                found.append(f"{where}: unit {unit} is not a row in {GRAPHLESS}")
        else:
            found.append(f"{where}: unit_kind {kind!r} is neither capability nor graphless")
        entry = row.get("entry") or {}
        for lang in ("rust", "python"):
            path = entry.get(lang)
            if not path:
                found.append(f"{where}: entry has no {lang} path")
            elif check_files and not (ROOT / path).is_file():
                found.append(f"{where}: entry {lang} path {path} does not exist")

    for name, unit in sorted(family_units.items()):
        if unit and name not in seen:
            found.append(f"{PROGRAM_FAMILIES_SOURCE}: {name} names unit {unit} but {COMPILED_UNITS} binds no such route")

    if "unbound" in compiled:
        found.append(f"{COMPILED_UNITS}: [[unbound]] waivers are forbidden")
    must_bind = set(family_units) | (STRING_ROUTE_VARIANTS if variants else set())
    for name in sorted(must_bind - seen):
        found.append(
            f"{name}: no unit; bind it in {COMPILED_UNITS} (and the {PROGRAM_FAMILIES_SOURCE} unit "
            "column for a program family)"
        )
    for unit, routes in sorted(bound.items()):
        declared = (record_ids.get(unit) or {}).get("compiled_routes")
        if declared is not None and set(declared) != routes:
            found.append(
                f"{RECORDS}: {unit} compiled_routes {sorted(declared)} != {COMPILED_UNITS} {sorted(routes)}"
            )
    for record in records:
        declared = record.get("compiled_routes")
        if declared and record["id"] not in bound:
            found.append(f"{RECORDS}: {record['id']} lists compiled_routes but {COMPILED_UNITS} binds none to it")
    return found


def compiled_units_generated_problems() -> list[str]:
    """The generated route to unit table is current (generate_compiled_units.py --check)."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_compiled_units.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return []
    return [line for line in (result.stdout + result.stderr).splitlines() if line.strip()] or [
        "generate_compiled_units.py --check failed"
    ]


def compiled_units_self_test() -> None:
    """Stubbed sources: the shipped binding passes, and each broken binding is named."""
    from unittest.mock import patch

    import generate_compiled_units as generator

    if compiled_unit_problems():
        sys.exit(f"compiled units self-test: the shipped bindings fail: {compiled_unit_problems()}")
    print("ok  shipped compiled units pass")
    registry = "route_lowerings! {\n    StaticAteDag => static_effect as StaticEffect,\n}"
    families = (
        '            ObservationalPolicy => DesignBased, unit "estimate.demo";\n'
        '            MnarFixedShift => DesignBased, unit "estimate.demo";\n'
    )
    records = [{"id": "estimate.demo", "capability": "estimate.demo"}]
    status = {"capabilities": [{"id": "estimate.demo", "status": "supported", "missing_evidence": []}]}
    route = {"lowering": "MnarFixedShift", "unit_kind": "capability", "unit": "estimate.demo",
             "entry": {"rust": "a.rs", "python": "a.py"}}
    other_routes = [dict(route, lowering=name)
                    for name in ["ObservationalPolicy", *sorted(STRING_ROUTE_VARIANTS)]]
    bound_routes = [route, *other_routes]

    def run(name: str, want: str | None, **overrides) -> None:
        args = {"compiled": {"route": bound_routes}, "records": records,
                "status": status, "rows": [],
                "registry_text": registry, "families_text": families, "check_files": False}
        args.update(overrides)
        got = compiled_unit_problems(**args)
        if want is None and got:
            sys.exit(f"compiled units self-test {name}: expected a pass, got {got}")
        if want is not None and not any(want in problem for problem in got):
            sys.exit(f"compiled units self-test {name}: expected `{want}`, got {got}")
        print(f"ok  {name}")

    run("a bound capability passes", None)
    run("a unit with no record fails", "is not a record", records=[])
    run("a unit with no derived status fails", "no derived status", status={"capabilities": []})
    run("a route that is not a PlanRoute fails", "not a PlanRoute variant",
        compiled={"route": [dict(route, lowering="NoSuchRoute"), *other_routes]})
    run("a family row naming another unit fails", "row says",
        families_text=families.replace("estimate.demo", "estimate.other"))
    run("a family row naming a unit nothing binds fails", "binds no such route",
        compiled={"route": other_routes})
    run("a route bound twice fails", "bound twice",
        compiled={"route": [route, *bound_routes]})
    run("an unknown unit kind fails", "neither capability nor graphless",
        compiled={"route": [dict(route, unit_kind="matrix"), *other_routes]})
    run("a graphless unit with no row fails", "is not a row",
        compiled={"route": [dict(route, unit_kind="graphless", unit="a:b:c:d"), *other_routes]})
    run("an entry with no python path fails", "no python path",
        compiled={"route": [dict(route, entry={"rust": "a.rs"}), *other_routes]})
    run("a record whose compiled_routes disagree fails", "compiled_routes",
        records=[dict(records[0], compiled_routes=["ObservationalPolicy"])])
    run("a record listing routes that nothing binds fails", "binds none",
        records=[dict(records[0], compiled_routes=["ObservationalPolicy"])],
        compiled={"route": []})
    run("a family with no bound route fails", "ObservationalPolicy: no unit",
        compiled={"route": [row for row in bound_routes if row["lowering"] != "ObservationalPolicy"]})
    missing_named_route = [row for row in bound_routes if row["lowering"] != "PropagationChain"]
    run("a string-carrying route without a binding fails", "PropagationChain: no unit",
        compiled={"route": missing_named_route})
    waiver = {"lowering": "PropagationChain", "reason": "no owning record"}
    run("an unbound waiver fails even with a reason", "[[unbound]] waivers are forbidden",
        compiled={"route": missing_named_route, "unbound": [waiver]})
    run("a record whose compiled_routes agree passes", None,
        records=[dict(records[0], compiled_routes=[row["lowering"] for row in bound_routes])])

    def reject_generator_input(source: dict, check, expected: str) -> None:
        with patch.object(generator, "load_toml", return_value=source):
            try:
                check()
            except SystemExit as error:
                if expected in str(error):
                    return
                raise
        sys.exit(f"compiled units self-test: expected generator refusal {expected!r}")

    reject_generator_input({"unbound": [waiver]}, generator.load_routes,
                           "[[unbound]] waivers are forbidden")
    for positive in ("supported", "supported_with_limits"):
        label = {"status": positive, "meaning": "Planted grant.",
                 "results": ["python/antecedent/planted.py::Planted"]}
        reject_generator_input({"direct_status": [label]}, generator.load_direct_statuses,
                               "cannot grant support")
    print("compiled units self-test: ok")


def regression_pin_problem(fixture: str, inference: str) -> str | None:
    """Why `fixture` cannot back known truth for a cell of this inference mode.

    A fixture whose `oracle.kind` is `regression_pin` holds frozen output of this library. Only
    the inference modes its oracle lists in `independent_inferences` (a part checked against an
    independent reference beside the pin) may cite it as truth."""
    path = ROOT / fixture / "expected.json"
    if not path.is_file():
        return None
    try:
        oracle = json.loads(path.read_text(encoding="utf-8")).get("oracle")
    except (OSError, ValueError):
        return None
    if (
        isinstance(oracle, dict)
        and oracle.get("kind") == "regression_pin"
        and inference not in (oracle.get("independent_inferences") or [])
    ):
        return (
            f"known_truth_fixture {fixture} is a regression_pin fixture (frozen output of "
            f"this library) and lists no independent {inference} reference; the cell is "
            "evidence_kind = regression_pin, not known truth"
        )
    return None


def matrix_problems(shard: str = "all", *, resolve: bool = False) -> tuple[list[str], str]:
    """The support-matrix contract: axes match the live surface, n/a and refusal rules are
    well-formed, and every candidate cell identifies its evidence. With `resolve`, every
    cited test of the shard (`all` or 0..7) is also resolved to an executing test through
    `cargo test -- --list`, and checked for its retained checked execution."""
    root = ROOT
    fail: list[str] = []
    matrix_shard = shard

    def in_shard(index: int) -> bool:
        return matrix_shard == "all" or (index - 1) % 8 == int(matrix_shard)

    if resolve and matrix_shard != "all":
        print(f"support matrix: resolving the cited tests of shard {matrix_shard}/8", flush=True)

    def load(rel: str) -> dict:
        path = root / rel
        if not path.is_file():
            fail.append(f"{rel}: missing")
            return {}
        try:
            return _repo.load_toml(path)
        except tomllib.TOMLDecodeError as exc:
            fail.append(f"{rel}: not valid TOML: {exc}")
            return {}


    axes = load("assurance/support/support_axes.toml")
    na_doc = load("assurance/support/support_n_a.toml")
    closed_doc = load("assurance/support/support_refusal_reasons.toml")
    lic_doc = load("assurance/support/support_cells.toml")

    queries = list(axes.get("queries") or [])
    stage_queries = list(axes.get("stage_queries") or [])
    off_axis_public_queries = list(axes.get("off_axis_public_queries") or [])
    public_query_companions = list(axes.get("public_query_companions") or [])
    graph_classes = list(axes.get("graph_classes") or [])
    off_axis_graph_classes = list(axes.get("off_axis_graph_classes") or [])
    structures = list(axes.get("structures") or [])
    inferences = list(axes.get("inferences") or [])
    validations = list(axes.get("validations") or [])
    all_queries = queries + stage_queries

    # --- live Python root query names -------------------------------------------
    init_text = (root / "python/antecedent/__init__.py").read_text(encoding="utf-8")
    mod = ast.parse(init_text)
    public: list[str] | None = None
    for node in mod.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "__all__" in names and isinstance(node.value, (ast.List, ast.Tuple)):
                public = []
                for elt in node.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        public.append(elt.value)
                break
    if public is None:
        fail.append("python/antecedent/__init__.py: could not parse __all__")
        public = []

    # Queries live between the "Queries" and "Graphs" comment blocks in __all__.
    q_start = init_text.find("# Queries")
    q_end = init_text.find("# Graphs")
    if q_start < 0 or q_end < 0 or q_end <= q_start:
        fail.append("python/antecedent/__init__.py: missing # Queries / # Graphs markers in __all__")
        live_queries: list[str] = []
    else:
        block = init_text[q_start:q_end]
        live_queries = re.findall(r'"([A-Za-z][A-Za-z0-9]+)"', block)

    # TransportQuery stays on the support-matrix query axis (supported trial-IPW
    # cell) but lives on `antecedent.transport.advanced`, not root `__all__`.
    root_queries = [q for q in queries if q != "TransportQuery"]
    # Public query class names can differ from the stable support query axis.
    # Keep those mappings explicit so adding a user-facing type does not silently
    # rename support cells or their evidence records.
    query_axis_aliases = {"NestedCounterfactual": "NestedCounterfactualEffect"}
    mapped_live_queries = [query_axis_aliases.get(q, q) for q in live_queries]
    # The root namespace is frozen (docs/api_naming.md). Geometric queries and the
    # companions that are actually re-exported there belong in the Queries block.
    # The design families are public on their stage modules, not at the root.
    public_names = set(public)
    root_companions = [name for name in public_query_companions if name in public_names]
    expected_root_queries = root_queries + root_companions
    if sorted(expected_root_queries) != sorted(mapped_live_queries):
        fail.append(
            "assurance/support/support_axes.toml root query exports != python __all__ query names: "
            f"axes={sorted(expected_root_queries)} live={sorted(mapped_live_queries)}"
        )
    # Python spellings that are not the support-axis id.
    class_to_axis = {"LongitudinalRegime": "LongitudinalRegimeQuery"}
    stage_files = [
        root / "python/antecedent/experiment.py",
        root / "python/antecedent/policy.py",
        root / "python/antecedent/survival.py",
        root / "python/antecedent/regimes.py",
        root / "python/antecedent/query.py",
    ]
    found_public_types: set[str] = set()
    for path in stage_files:
        for name in re.findall(
            r"^class ([A-Za-z][A-Za-z0-9]*)\b", path.read_text(encoding="utf-8"), re.M
        ):
            found_public_types.add(class_to_axis.get(name, name))
    needed_public_types = set(off_axis_public_queries) | set(public_query_companions)
    missing_public_types = sorted(needed_public_types - found_public_types)
    if missing_public_types:
        fail.append(
            "support-axis public types missing from the stage or query modules: "
            + ", ".join(missing_public_types)
        )
    if set(off_axis_public_queries) & set(queries):
        fail.append("off_axis_public_queries overlaps geometric queries")
    if set(public_query_companions) & (set(queries) | set(off_axis_public_queries)):
        fail.append("public_query_companions overlaps query kinds")

    for name in ["Frequentist", "Bayesian"]:
        if name not in public:
            fail.append(f"{name} is an inference axis value but is not in python __all__")

    for name in stage_queries:
        if name == "TransportQuery":
            src_path = root / "python/antecedent/transport/_impl"
        else:
            src_path = root / "python/antecedent/interference.py"
        if src_path.is_dir():
            src = "\n".join(path.read_text(encoding="utf-8") for path in sorted(src_path.rglob("*.py")))
        elif src_path.is_file():
            src = src_path.read_text(encoding="utf-8")
        else:
            src = ""
        if f"class {name}" not in src:
            fail.append(f"{name}: no class {name} in {src_path.relative_to(root)}")

    # --- live GraphClass variants ------------------------------------------------
    accepted = (root / "crates/antecedent/src/accepted.rs").read_text(encoding="utf-8")
    m = re.search(r"pub enum GraphClass \{([^}]+)\}", accepted, re.S)
    if not m:
        fail.append("crates/antecedent/src/accepted.rs: could not parse GraphClass")
        live_graphs: list[str] = []
    else:
        live_graphs = re.findall(r"^\s+([A-Z][A-Za-z0-9]+),", m.group(1), re.M)
    # GraphClass must be on the axis. Classification-only extras (tier-rule
    # backgrounds) may appear in addition; they are not GraphClass variants.
    TIER_EXTRAS = {"CoDetermined", "Unknown"}
    if not set(live_graphs) <= set(graph_classes) | set(off_axis_graph_classes):
        fail.append(
            "assurance/support/support_axes.toml graph_classes must contain GraphClass: "
            f"axes={sorted(graph_classes)} live={sorted(live_graphs)}"
        )
    unknown_extras = set(graph_classes) - set(live_graphs) - TIER_EXTRAS
    if unknown_extras:
        fail.append(
            "assurance/support/support_axes.toml graph_classes has extras that are not "
            f"GraphClass or tier-rule axes: {sorted(unknown_extras)}"
        )
    if not set(graph_classes) >= TIER_EXTRAS:
        fail.append(
            "assurance/support/support_axes.toml graph_classes must include "
            f"{sorted(TIER_EXTRAS)} (classification-only tier-rule axes)"
        )
    if set(off_axis_graph_classes) - set(live_graphs):
        fail.append("off_axis_graph_classes includes names absent from GraphClass")
    if set(off_axis_graph_classes) & set(graph_classes):
        fail.append("off_axis_graph_classes overlaps geometric graph_classes")

    expected_structures = {"explicit", "accepted", "graph_posterior"}
    if set(structures) != expected_structures:
        fail.append(f"structures must be {sorted(expected_structures)}; got {structures}")
    expected_inferences = {"Frequentist", "Bayesian"}
    if set(inferences) != expected_inferences:
        fail.append(f"inferences must be {sorted(expected_inferences)}; got {inferences}")
    expected_validations = {"none", "cheap", "full"}
    if set(validations) != expected_validations:
        fail.append(f"validations must be {sorted(expected_validations)}; got {validations}")

    for seq, label in (
        (queries, "queries"),
        (stage_queries, "stage_queries"),
        (off_axis_public_queries, "off_axis_public_queries"),
        (public_query_companions, "public_query_companions"),
        (graph_classes, "graph_classes"),
        (off_axis_graph_classes, "off_axis_graph_classes"),
        (structures, "structures"),
        (inferences, "inferences"),
        (validations, "validations"),
    ):
        if len(seq) != len(set(seq)):
            fail.append(f"assurance/support/support_axes.toml {label} has duplicates")
        if any(not isinstance(x, str) or not x.strip() for x in seq):
            fail.append(f"assurance/support/support_axes.toml {label} has an empty value")

    # --- n/a predicates ----------------------------------------------------------
    na_rules = na_doc.get("n_a") or []
    AXIS_KEYS = {
        "queries": set(all_queries),
        "graph_classes": set(graph_classes),
        "structures": set(structures),
        "inferences": set(inferences),
        "validations": set(validations),
    }
    for i, rule in enumerate(na_rules, 1):
        if not isinstance(rule.get("reason"), str) or not rule["reason"].strip():
            fail.append(f"assurance/support/support_n_a.toml rule #{i}: missing reason")
        for key, legal in AXIS_KEYS.items():
            vals = rule.get(key)
            if vals is None:
                continue
            if not isinstance(vals, list) or not vals:
                fail.append(f"assurance/support/support_n_a.toml rule #{i}: {key} must be a non-empty list")
                continue
            for v in vals:
                if v not in legal:
                    fail.append(
                        f"assurance/support/support_n_a.toml rule #{i}: {key} value {v!r} is not an axis value"
                    )


    def rule_matches(rule: dict, cell: dict) -> bool:
        mapping = {
            "queries": "query",
            "graph_classes": "graph_class",
            "structures": "structure",
            "inferences": "inference",
            "validations": "validation",
        }
        for rule_key, cell_key in mapping.items():
            allowed = rule.get(rule_key)
            if allowed is not None and cell[cell_key] not in allowed:
                return False
        return True


    def is_n_a(cell: dict) -> bool:
        return any(rule_matches(rule, cell) for rule in na_rules)


    # Cited evidence is read through scripts/test_evidence.py, the one reader of test
    # source for the gates: the cited function must be an executing test and, with the
    # helpers it calls, must consume its fixture and build the row's axis values.

    closed_rules = closed_doc.get("closed") or []
    for i, rule in enumerate(closed_rules, 1):
        if not isinstance(rule.get("reason"), str) or not rule["reason"].strip():
            fail.append(f"assurance/support/support_refusal_reasons.toml rule #{i}: missing reason")
        for key, legal in AXIS_KEYS.items():
            vals = rule.get(key)
            if vals is None:
                continue
            if not isinstance(vals, list) or not vals:
                fail.append(f"assurance/support/support_refusal_reasons.toml rule #{i}: {key} must be a non-empty list")
                continue
            for v in vals:
                if v not in legal:
                    fail.append(
                        f"assurance/support/support_refusal_reasons.toml rule #{i}: {key} value {v!r} is not an axis value"
                    )


    def is_closed(cell: dict) -> bool:
        return (not is_n_a(cell)) and any(rule_matches(rule, cell) for rule in closed_rules)


    # --- supported cells ----------------------------------------------------------
    cells = lic_doc.get("cell") or []
    if resolve:
        citations = []
        for index, row in enumerate(cells, 1):
            if not in_shard(index):
                continue
            candidates = [(row.get("evidence_test"), row.get("evidence_assertion"))]
            entries = row.get("checked_execution")
            if isinstance(entries, list):
                candidates.extend((e.get("test"), e.get("assertion")) for e in entries if isinstance(e, dict))
            citations.extend((root / p, n) for p, n in candidates if isinstance(p, str) and isinstance(n, str))
        test_evidence.prefetch_rust_listings(citations)
    seen: set[tuple[str, ...]] = set()
    required = (
        "query",
        "graph_class",
        "structure",
        "inference",
        "validation",
        "staged",
        "evidence_kind",
    )
    legal_q = set(all_queries)

    # Estimator wire-ids recorded on supported rows (secondary axis; not cartesian).
    # When present, every entry must be a non-empty string. Empty lists are allowed
    # only when the row honestly has no estimator evidence (classify_estimator then
    # refuses every concrete EstimatorId, including the five not_measured families).
    def check_estimators(label: str, row: dict) -> None:
        named = row.get("estimators")
        if named is None:
            return
        if not isinstance(named, list):
            fail.append(f"{label}: estimators must be a list of wire-ids")
            return
        for est in named:
            if not isinstance(est, str) or not est.strip():
                fail.append(f"{label}: estimators entries must be non-empty strings")


    def check_evidence_test(label: str, row: dict) -> None:
        for problem in test_evidence.row_evidence_problems(row):
            fail.append(f"{label}: {problem}")


    # Every supported estimator on a row executes through a retained checked
    # operation: one checked_execution entry per estimator, each citing an
    # executing test that discards its builder, executes the plan, and inspects it.
    def check_checked_execution(label: str, row: dict) -> None:
        for problem in test_evidence.checked_execution_problems(row):
            fail.append(f"{label}: {problem}")


    for i, row in enumerate(cells, 1):
        if i % 50 == 0:
            print(f"support matrix: checked {i}/{len(cells)} supported cells", flush=True)
        label = f"assurance/support/support_cells.toml cell #{i}"
        for key in required:
            if key not in row:
                fail.append(f"{label}: missing {key}")
        check_estimators(label, row)
        q = row.get("query")
        g = row.get("graph_class")
        s = row.get("structure")
        inf = row.get("inference")
        v = row.get("validation")
        if q not in legal_q:
            fail.append(f"{label}: query {q!r} is not an axis value")
        if g not in set(graph_classes):
            fail.append(f"{label}: graph_class {g!r} is not an axis value")
        if s not in set(structures):
            fail.append(f"{label}: structure {s!r} is not an axis value")
        if inf not in set(inferences):
            fail.append(f"{label}: inference {inf!r} is not an axis value")
        if v not in set(validations):
            fail.append(f"{label}: validation {v!r} is not an axis value")
        if row.get("staged") is not True:
            fail.append(f"{label}: staged must be true (analyze-only is not support)")
        kind = row.get("evidence_kind")
        if not isinstance(kind, str) or kind not in MATRIX_EVIDENCE_KINDS:
            fail.append(f"{label}: evidence_kind is required and must be a known kind")
        if row.get("status") is not None:
            fail.append(f"{label}: status is illegal on a matrix cell")
        fixture = row.get("known_truth_fixture")
        fail.extend(f"{label}: {problem}" for problem in fixture_kind_problems(root, row))
        if kind in KNOWN_TRUTH_KINDS:
            if not isinstance(fixture, str) or not fixture.strip():
                fail.append(f"{label}: {kind} requires known_truth_fixture")
            elif not (root / fixture).exists():
                fail.append(f"{label}: known_truth_fixture {fixture!r} does not exist")
            elif (why := regression_pin_problem(fixture, inf)) is not None:
                fail.append(f"{label}: {why}")
            elif not (row.get("evidence_test") and row.get("evidence_assertion")):
                fail.append(
                    f"{label}: {kind} requires evidence_test/evidence_assertion whose own "
                    "function consumes the fixture"
                )
        elif kind == "regression_pin":
            if fixture is not None:
                fail.append(
                    f"{label}: regression_pin must not name known_truth_fixture; a frozen "
                    "output of this library is not truth (name the pin fixture in limitations)"
                )
            if not str(row.get("limitations", "")).strip():
                fail.append(f"{label}: regression_pin requires limitations saying what is pinned")
            if not (row.get("evidence_test") and row.get("evidence_assertion")):
                fail.append(f"{label}: regression_pin requires evidence_test/evidence_assertion")
        elif kind == "internal_cross_check":
            if fixture is not None:
                fail.append(
                    f"{label}: internal_cross_check must not name known_truth_fixture; "
                    "that would present contextual data as independent truth evidence"
                )
            test_rel = row.get("evidence_test")
            assertion = row.get("evidence_assertion")
            if not isinstance(test_rel, str) or not test_rel.strip():
                fail.append(f"{label}: internal_cross_check requires evidence_test")
            elif not isinstance(assertion, str) or not assertion.strip():
                fail.append(f"{label}: internal_cross_check requires evidence_assertion")
        # Every named test must be an executing test function, whatever the kind.
        test_rel = row.get("evidence_test")
        assertion = row.get("evidence_assertion")
        has_test = isinstance(test_rel, str) and bool(test_rel.strip())
        has_assertion = isinstance(assertion, str) and bool(assertion.strip())
        if has_test != has_assertion:
            fail.append(f"{label}: evidence_test and evidence_assertion must be set together")
        elif has_test and resolve and in_shard(i):
            check_evidence_test(label, row)
        if resolve and in_shard(i):
            check_checked_execution(label, row)
        if row.get("staged") is True and not (has_test and has_assertion):
            fail.append(f"{label}: staged cell needs an executing evidence_test/evidence_assertion")
        key = (q, g, s, inf, v)
        if key in seen:
            fail.append(f"{label}: duplicate cell {key}")
        seen.add(key)
        cell = {
            "query": q,
            "graph_class": g,
            "structure": s,
            "inference": inf,
            "validation": v,
        }
        if all(cell.values()) and is_n_a(cell):
            fail.append(f"{label}: cell is n/a under support_n_a.toml; cannot support it")
        if row.get("evidence_kind") not in KNOWN_TRUTH_KINDS:
            fail.append(f"{label}: this cell needs an independent known-truth check or external oracle")

    # --- counts ------------------------------------------------------------------
    if all_queries and graph_classes and structures and inferences and validations:
        cartesian = 0
        n_a_count = 0
        reason_backed_refused_count = 0
        for q, g, s, inf, v in product(all_queries, graph_classes, structures, inferences, validations):
            cartesian += 1
            cell = {
                "query": q,
                "graph_class": g,
                "structure": s,
                "inference": inf,
                "validation": v,
            }
            if is_n_a(cell):
                n_a_count += 1
            elif (q, g, s, inf, v) not in seen and is_closed(cell):
                reason_backed_refused_count += 1
        refused = cartesian - n_a_count - len(cells)
        if refused < 0:
            fail.append("supported + n/a exceeds the cartesian product")
        if reason_backed_refused_count > refused:
            fail.append("reason-backed refusals exceed refused cells")
    else:
        cartesian = n_a_count = reason_backed_refused_count = refused = 0
        fail.append("axes are incomplete; cannot form a cartesian product")

    summary = (
        f"Support matrix OK ({cartesian} cells; {len(cells)} declared candidates; "
        f"{n_a_count} n/a; {reason_backed_refused_count} refused with reasons; "
        f"{refused - reason_backed_refused_count} refused without reasons)"
    )
    return fail, summary


def transport_problems(registry_path: Path | None = None, *, resolve: bool = False) -> list[str]:
    """The transport stage registry contract, independent of the analyze axes. With `resolve`,
    cited Rust tests are resolved through `cargo test -- --list`; otherwise by source reading.
    An explicit registry path exists for gate self-tests; evidence still resolves in this tree."""
    root = ROOT
    registry_path = registry_path or root / "assurance/support/transport_stages.toml"

    def resolve_test(path: Path, assertion: str) -> list[str]:
        if not resolve:
            return test_problems(path.relative_to(ROOT).as_posix(), assertion)
        if path.suffix == ".py":
            return list(resolve_python_test(path, assertion))
        return list(resolve_rust_test(path, assertion)[1])

    registry = _repo.load_toml(registry_path)
    # Stage, status, reason code and claim of a record-owned route are generated from its
    # record (scripts/route_behaviour.py); a row states only the contract a stage adds.
    generated = route_behaviour.load(root / route_behaviour.GENERATED)
    merged, restated = route_behaviour.stage_routes(root, registry, generated)
    registry = {**registry, "routes": merged}
    owned = {r["route"] for entry in (generated or {}).values() for r in entry["routes"]}
    errors: list[str] = list(restated)
    if registry.get("version") != 1 or registry.get("default") != "closed":
        errors.append("transport stages require version 1 and default=closed")
    seen = set()
    for route in registry.get("routes", []):
        name = route.get("route")
        if not name or name in seen:
            errors.append(f"duplicate or missing transport route: {name}")
        seen.add(name)
        if route.get("stage") not in {
            "identify",
            "representation",
            "evaluate",
            "uncertainty",
            "prepare",
            "consume",
        }:
            errors.append(f"invalid stage: {name}")
        contract_keys = (
            "graph",
            "evidence",
            "functional",
            "guarantee",
            "evidence_test",
            "evidence_assertion",
        )
        if route.get("status") == "supported":
            # A record-owned route that states no contract of its own is evidenced by its
            # record's executed fixtures (scripts/check_capability_records.py).
            for key in () if name in owned and not any(route.get(k) for k in contract_keys) else contract_keys:
                if not route.get(key):
                    errors.append(f"{name}: missing {key}")
            path, assertion = route.get("evidence_test"), route.get("evidence_assertion")
            if path and assertion:
                evidence_path = root / path
                problems: list[str] = []
                if evidence_path.suffix in (".rs", ".py"):
                    problems = resolve_test(evidence_path, assertion)
                else:
                    problems = [f"{name}: evidence must be a collected Rust or Python test"]
                errors.extend(problems)
                # A public stage route executes through its retained checked plan:
                # the cited test drops its builder, executes, and inspects the plan.
                contract = route.get("execution_contract", "retained_checked_plan")
                if contract not in {
                    "retained_checked_plan", "source_bound_replay", "posterior_consumer_replay"
                }:
                    errors.append(f"{name}: unknown execution contract {contract}")
                elif not problems and contract == "posterior_consumer_replay":
                    errors.extend(
                        f"{name}: {problem}"
                        for problem in posterior_consumer_problems(
                            route, evidence_path.read_text(encoding="utf-8")
                        )
                    )
                elif not problems and contract == "source_bound_replay":
                    errors.extend(
                        f"{name}: {problem}"
                        for problem in source_replay_problems(
                            root, route, evidence_path.read_text(encoding="utf-8")
                        )
                    )
                elif (
                    not problems
                    and name.startswith("antecedent.transport.")
                    # The sensitivity module seals a decision artifact a consumer recomputes;
                    # it has no builder or retained plan to discard.
                    and not name.startswith("antecedent.transport.sensitivity.")
                ):
                    errors.extend(
                        f"{name}: {problem}"
                        for problem in checked_execution_body_problems(
                            closure(evidence_path, assertion), assertion
                        )
                    )
            if (name.startswith("antecedent.transport.") and route.get("stage") == "identify"
                    and route.get("guarantee") != "sound_incomplete"):
                pinned = {
                    "antecedent.transport.advanced.identify_classical": (
                        "complete_in_classical_evidence_scope",
                        "classical_complete_source_experimental_family",
                        "https://arxiv.org/abs/1312.7485v1",
                    ),
                    "antecedent.transport.advanced.identify_meta": (
                        "complete_in_classical_meta_evidence_scope",
                        "classical_complete_multi_source_experimental_families",
                        "https://proceedings.mlr.press/v31/bareinboim13a.pdf",
                    ),
                }
                if pinned.get(name) != (
                    route.get("guarantee"),
                    route.get("evidence"),
                    route.get("reference"),
                ):
                    errors.append(f"{name}: completeness requires its pinned classical evidence scope")
                path, assertion = (
                    route.get("conformance_test"),
                    route.get("conformance_assertion"),
                )
                if not path or not assertion:
                    errors.append(f"{name}: completeness requires consuming Rust branch conformance")
                else:
                    errors.extend(resolve_test(root / path, assertion))
        elif route.get("status") != "closed" or not route.get("reason_code"):
            errors.append(f"{name}: expected supported or a reason-backed closed contract")
    FAMILIES = {
        f"transport_{name}"
        for name in (
            "direct_regression",
            "standardize_regression",
            "target_only",
            "recursive_district",
            "negative_witness",
            "catalog_binding",
            "complementary_sources",
            "support_local",
            "grid_joint_inference",
            "multisample_inference",
            "prepared_lifecycle",
            "artifact_acceptance",
            "budget_refusal",
        )
    }
    EVIDENCE_CLASSES = {
        "external_parity",
        "exact_scm_truth",
        "internal_cross_check",
        "theoretical_witness",
        "statistical_calibration",
        "inferential_plumbing",
        "resampling_property",
    }
    roles: dict[str, dict[str, tuple[str, str]]] = {}
    for row in registry.get("fixture_evidence", []):
        rid, family, role = row.get("id"), row.get("family"), row.get("role")
        if family not in FAMILIES or role not in {"positive", "counterexample"}:
            errors.append(f"{rid}: unknown fixture family or role")
            continue
        if rid != f"{family}.{role}" or role in roles.setdefault(family, {}):
            errors.append(f"{rid}: id must be the unique <family>.<role>")
        if row.get("evidence_class") not in EVIDENCE_CLASSES or not row.get("limits"):
            errors.append(f"{rid}: requires a known evidence_class and stated limits")
        path, assertion = row.get("evidence_test", ""), row.get("evidence_assertion", "")
        roles[family][role] = (path, assertion)
        if path.endswith((".rs", ".py")):
            errors.extend(resolve_test(root / path, assertion))
        else:
            errors.append(f"{rid}: evidence must be a collected Rust or Python test")
    for family in sorted(FAMILIES):
        pair = roles.get(family, {})
        if set(pair) != {"positive", "counterexample"}:
            errors.append(f"{family}: requires a positive and a counterexample row")
        elif pair["positive"] == pair["counterexample"]:
            errors.append(f"{family}: one assertion cannot be both positive and counterexample")
    # Every supported route owns its evidence: one assertion cited by several routes
    # proves at most one of them, so a shared citation is an error, not a warning.
    errors.extend(shared_evidence_problems(registry.get("routes", [])))
    required = {
        "antecedent.transport.identify",
        "antecedent.transport.reload_lowered_expression",
    }
    if not required.issubset(seen):
        errors.append("missing current public transport stage")
    coverage_ids = {
        row.get("id")
        for row in _repo.load_toml(root / "assurance/measurement/records.toml").get("record", [])
    }
    for route in registry.get("routes", []):
        for cid in route.get("coverage") or []:
            if cid not in coverage_ids:
                errors.append(f"{route.get('route')}: unknown coverage record {cid}")
        if route.get("coverage") and route.get("calibration_reason"):
            errors.append(
                f"{route.get('route')}: a route cannot cite coverage records and also state "
                "calibration_reason; the records must measure the route's own estimator"
            )
        for key in ("scm", "tolerance", "calibration_reason"):
            value = route.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                errors.append(f"{route.get('route')}: {key} must be a non-empty string")
    for row in registry.get("fixture_evidence", []):
        for key in ("scm", "tolerance"):
            value = row.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                errors.append(f"{row.get('id')}: {key} must be a non-empty string")
    return errors


# --------------------------------------------------------------------------- run
def count_main(report: bool, evidence_only: bool = False, ledger: Ledger | None = None) -> int:
    result = evaluate(ledger=ledger, evidence_only=evidence_only)
    summary = summarize(result)
    failing = summary["failing"]
    print(headline(summary))
    if result["aliased"]:
        names = ", ".join(f"{i} ({m} cells, {g} rows)" for i, m, g in result["aliased"])
        print(f"Aliases of matrix or graphless units, not counted again: {names}")
    if result["engineering"]:
        print(
            "Engineering capabilities (no scientific claim, not support units): "
            + ", ".join(sorted(result["engineering"]))
        )
    if ledger is not None and not evidence_only:
        current, owed = result["records_current_owed"]
        print(f"Scientific records: {current} current, {owed} owed")
    reasons: Counter[tuple[str, str]] = Counter()
    only_stale: Counter[str] = Counter()
    for unit in failing:
        causes = {cause(p) for p in unit.problems}
        for c in causes:
            reasons[(unit.kind, c)] += 1
        if causes == {STALE}:
            only_stale[unit.kind] += 1
    for (kind, reason), count in sorted(reasons.items(), key=lambda kv: (kv[0][0], -kv[1])):
        print(f"  {kind}: {reason}: {count} unit(s)")
    if only_stale:
        print(
            "  failing only on a stale review digest (re-read the changed items, then rebind with scripts/bind_review_digests.py): "
            + ", ".join(f"{k} {v}" for k, v in sorted(only_stale.items()))
        )
    for item in result["structural"]:
        print(f"FAIL (link): {item}")
    for unit in failing:
        if unit.owed_only:
            print(f"FAIL [{unit.kind}] {unit.ident}: " + "; ".join(unit.problems))
            continue
        print(f"FAIL [{unit.kind}] {unit.ident}")
        for problem in unit.problems:
            print(f"    - {problem}")
    if (failing or result["structural"]) and not report:
        return 1
    return 0


def structure_problems() -> list[str]:
    """The sources the units come from, read statically."""
    found, summary = matrix_problems()
    print(summary if not found else "support matrix: FAILED")
    found = [f"support matrix: {p}" for p in found]
    transport = transport_problems()
    if not transport:
        print("transport stage registry: ok")
    found += [f"transport stages: {p}" for p in transport]
    graphless_current = graphless_generated_problems()
    if not graphless_current:
        print("generated graphless supports: current")
    found += [f"graphless supports: {p}" for p in graphless_current]
    compiled = compiled_unit_problems() + compiled_units_generated_problems()
    if not compiled:
        print("compiled units: bound to existing units, generated table current")
    found += [f"compiled units: {p}" for p in compiled]
    import gate_evidence_closure as gate_unit_claims

    claims = gate_unit_claims.unit_claim_problems()
    if not claims:
        print("unit claims: compiler publishers declare ownership and evidence obligations")
    found += [f"unit claims: {p}" for p in claims]
    return found


def cited_test_problems(shard: str) -> list[str]:
    """Every cited test resolves to a compiled, non-ignored test (builds test binaries to list
    them; runs nothing)."""
    found = []
    whole = shard in ("all", "0")  # the graphless and transport citations ride with the first shard
    if whole:
        cited = graphless_cited()
        test_evidence.prefetch_rust_listings(cited)
        print(f"== resolving {len(cited)} graphless evidence citation(s) via cargo test -- --list", flush=True)
        excluded = (
            set()
            if os.environ.get("ANTECEDENT_RUN_CALIBRATION_SIMULATIONS") == "1"
            else {(r["evidence_test"], r["evidence_assertion"]) for r in test_evidence.registered_calibration_simulations()}
        )
        found += graphless_cited_problems(cited, excluded)
    matrix, summary = matrix_problems(shard, resolve=True)
    found += [f"support matrix: {p}" for p in matrix]
    if whole:
        found += [f"transport stages: {p}" for p in transport_problems(resolve=True)]
    if not found:
        print(f"cited support evidence: ok ({summary})")
    return found


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        graphless_self_test()
        compiled_units_self_test()
        return 0
    if "--transport" in argv:
        path = Path(argv[argv.index("--transport") + 1])
        found = transport_problems(path)
        if found:
            print("Transport stage gate FAILED:\n" + "\n".join(f" - {e}" for e in found))
            return 1
        print("Transport stage contracts OK")
        return 0
    report = "--report" in argv
    evidence_only = "--evidence-only" in argv
    if "--cited-tests" in argv:
        shard = argv[argv.index("--matrix-shard") + 1] if "--matrix-shard" in argv else "all"
        capabilities = []
        scientific = set()
        if "--release-receipts" in argv:
            directory = Path(argv[argv.index("--release-receipts") + 1])
            test_evidence.release_passes = test_evidence.ReleasePasses(directory)
            test_evidence.release_passes.collect_python()
            if shard in ("all", "0"):
                rows = _repo.load_toml(directory / "capabilities.toml")["fixture_evidence"]
                capabilities = sorted({(ROOT / row["evidence_test"], row["evidence_assertion"]) for row in rows})
                scientific = {(ROOT / row["evidence_test"], row["evidence_assertion"])
                              for row in rows if row["id"].endswith((".truth", ".parity"))}
        found = cited_test_problems(shard)
        test_evidence.prefetch_rust_listings(capabilities)
        for path, name in capabilities:
            problems = (resolve_rust_test(path, name, scientific=(path, name) in scientific)[1]
                        if path.suffix == ".rs" else resolve_python_test(path, name))
            found.extend(f"capability {path}::{name}: {problem}" for problem in problems)
        if test_evidence.release_passes:
            for lane, used in test_evidence.release_passes.used.items():
                print(f"{len(used)} distinct citations resolved from {lane}")
        for problem in found:
            print(f"FAIL: {problem}", file=sys.stderr)
        return 1 if found and not report else 0
    ledger = None
    record_status = 0
    if "--check-scientific" in argv:
        import scientific_records

        owed, current = scientific_records.classify(ROOT, scientific_records.all_scientific_rows(ROOT))
        record_status = scientific_records.report_status(ROOT, owed, current, check=True)
        ledger = Ledger()
        ledger.set_classification(owed, current)
        if not record_status and "--write-current" in argv:
            destination = Path(argv[argv.index("--write-current") + 1])
            destination.write_text(json.dumps([(r["evidence_test"], r["evidence_assertion"]) for r in current]), encoding="utf-8")
    status = count_main(report, evidence_only, ledger) or record_status
    found = structure_problems()
    for problem in found:
        print(f"FAIL: {problem}")
    return 1 if (status or (found and not report)) else 0


if __name__ == "__main__":
    from _source_cache import verified_source_snapshot

    if "--self-test" in sys.argv:
        sys.exit(main(sys.argv[1:]))
    with verified_source_snapshot():
        result = main(sys.argv[1:])
    sys.exit(result)
