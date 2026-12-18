#!/usr/bin/env python3
"""Generate the inventory of artifact kinds into contract/artifact_inventory.toml.

One row per artifact kind: where it is registered, its category, the Rust files that
write and read it, the Python consumer, and the composition-bundle node kind that
carries it. Nothing here is curated except `OVERRIDES`; every other value is read
from code.

Sources read:
  * `artifact_kinds.rs` of `antecedent-io-core` and `antecedent-io` (constants, and the
    literal kinds their uniqueness test lists);
  * `KIND_INVENTORY` of `catalog_role.rs` (kind, table, continuation and producer roles);
  * versioned kind constants (`..._KIND`, `..._FEATURE` or `..._ARTIFACT = "name_v1"`) in `*_artifact*` modules of the io
    crates and of `antecedent-design`;
  * the bundle node vocabulary (`composition_bundle/vocabulary.rs`) and the role to node
    kind map (`node_kind_for_role`);
  * `_CONSUMERS` of `python/antecedent/_artifact_protocol.py`.

Categories (first matching rule wins):
  infrastructure  the frame or a shared payload, never a family: kind in INFRASTRUCTURE_KINDS
  bundle          a bundle node kind with no artifact kind of its own, and the bundle container
  carriage        carries the values of a law and is read as a law: kind names a distribution,
                  posterior, image or draw carrier (CARRIAGE_WORDS)
  input           a record a study consumes: kind names a ledger, claim, callback, receipt,
                  baseline, contract, source, scores, handoff, revalidation, verification,
                  discovery, measurement model, provider, policy program or query
                  (INPUT_WORDS), or a catalog section or legacy magic
  study           every other kind: a prepared operation and its result

`OVERRIDES` records the kinds the rules cannot decide, each with its reason.

Usage:
  python3 -I scripts/generate_artifact_inventory.py            write the file
  python3 -I scripts/generate_artifact_inventory.py --check    fail when it is stale
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "contract" / "artifact_inventory.toml"

IO_CORE = "crates/antecedent-io-core/src"
IO = "crates/antecedent-io/src"
DESIGN = "crates/antecedent-design/src"
KIND_REGISTRIES = {"io-core": f"{IO_CORE}/artifact_kinds.rs", "io": f"{IO}/artifact_kinds.rs"}
CATALOG_ROLE = f"{IO_CORE}/catalog_role.rs"
VOCABULARY = f"{DESIGN}/composition_bundle/vocabulary.rs"
PRODUCER_REFERENCE = f"{DESIGN}/composition_bundle/producer_reference.rs"
BUNDLE_MODULE = f"{DESIGN}/composition_bundle.rs"
PYTHON_PROTOCOL = "python/antecedent/_artifact_protocol.py"

INFRASTRUCTURE_KINDS = {
    "causal_payload",
    "compact_runtime_export_v1",
    "ANTSPILL",
    # Artifact modules that register no kind string of their own and carry no family.
    "retained_artifact",
    "stream_artifact",
    "preference_artifact_error",
    "joint_panel_artifact_support",
}
CARRIAGE_WORDS = ("distribution", "posterior", "image", "draws")
INPUT_WORDS = (
    "ledger",
    "claim",
    "callback",
    "receipt",
    "baseline",
    "interface_contract",
    "frozen_scores",
    "source",
    "handoff",
    "revalidation",
    "verification",
    "discovery",
    "measurement_model",
    "provider",
    "policy_program",
    "observation_query",
    "monitoring_contract",
)

# kind -> (category, reason). Only where the word rules above cannot decide.
OVERRIDES: dict[str, tuple[str, str]] = {
    "analysis_result": (
        "study",
        "the sealed analysis result is the claim of a study, not a record it consumes",
    ),
    "cohort_decision_source_v1": (
        "input",
        "a retained model and weighted cohort a decision reads as its source",
    ),
    "selective_discovery_v1": (
        "study",
        "the selective-discovery result is a replayable operation, not a record it consumes",
    ),
    "composition_verification_v1": (
        "input",
        "a verification record a composition cites; it carries no operation",
    ),
    "adaptive_monitoring_contract_v1": (
        "input",
        "a declared monitoring contract an adaptive inference reads",
    ),
    "scientific_bridge_v1": (
        "study",
        "the bridge result is a replayable operation; only its image is a carriage",
    ),
    "predictive_assessment_scope_v1": (
        "input",
        "the scope an assessment is sealed against, read by it",
    ),
    "observation_query_v1": (
        "study",
        "an observation query computes a law, a posterior or a count; it is an operation",
    ),
    "provider_verification_receipt_v1": (
        "input",
        "a receipt that a provider was verified; read by provider-backed studies",
    ),
    "sampled_counterfactual_transport_v1": (
        "study",
        "a replayable transport operation, not a carriage of draws alone",
    ),
    "temporal_initial_state_marginalization": (
        "study",
        "a replayable temporal operation",
    ),
    "checked_mixed_source_point_v2": (
        "study",
        "a checked transport point over a mixed source; the word source names its evidence, not its role",
    ),
    "binary_verma_continuous_beta_slice_posterior_internal_v1": (
        "study",
        "a nested-Markov posterior analysis, replayable as an operation; not a law carrier",
    ),
    "bayesian_posterior_row_v1": (
        "study",
        "a posterior row of a Bayesian dose analysis, replayable as an operation",
    ),
    "observation_query_aggregate_v1": ("study", "a feature of the observation-query operation"),
    "observation_query_dependent_measured_v1": (
        "study",
        "a feature of the observation-query operation",
    ),
    "observation_query_general_v1": ("study", "a feature of the observation-query operation"),
    "observation_query_joint_measured_v1": (
        "study",
        "a feature of the observation-query operation",
    ),
    "causal_posterior": (
        "carriage",
        "the posterior draws of a fitted model, carried as a law",
    ),
}

# bundle node tag -> kind, where the tag is not the kind without its version suffix.
BUNDLE_KIND_TAGS = {
    "recalc_receipt_v1": "recalculation_receipt",
    "decision_result_v1": "decision_result",
    "decision_contract_v1": "decision_contract",
    "predictive_chain_decision_v1": "predictive_chain_decision",
    "provider_result_v1": "external_claim",
    "sensitivity_decision_v1": "sensitivity",
    "external_response_claim_v1": "external_claim",
    "causal_posterior": "distribution",
    "joint_distribution_v1": "distribution",
}

SKIP_PARTS = ("tests", "test_support", "_tests", "tests.rs")
WRITE_MARK = re.compile(
    r"\bfn (?:encode|write|export|to_bytes|save)\w*|\bEncodedArtifact\b|\bArtifactManifest\b"
)
READ_MARK = re.compile(
    r"\bfn (?:decode|read|load|consume|open|from_bytes|verify|replay)\w*"
    r"|\bArtifactReader\b|\bread_from\b"
)


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def rust_files(base: str) -> list[Path]:
    files = []
    for path in sorted((ROOT / base).rglob("*.rs")):
        name = rel(path)
        if any(part in path.name or f"/{part}/" in name for part in SKIP_PARTS):
            continue
        if path.name in {"reason_details.rs"} or "/generated/" in name or "/data/" in name:
            continue
        files.append(path)
    return files


def registry_kinds() -> dict[str, dict]:
    """kind -> {table, constants}, from both artifact_kinds.rs files."""
    kinds: dict[str, dict] = {}
    for table, path in KIND_REGISTRIES.items():
        source = text(ROOT / path)
        for const, kind in re.findall(r'const (\w+): &str = "([^"]+)";', source):
            row = kinds.setdefault(kind, {"table": table, "constants": set()})
            row["constants"].add(const)
        listing = re.search(r"vec!\[(.*?)\];", source, re.S)
        for kind in re.findall(r'^\s*"([^"]+)",\s*$', listing.group(1) if listing else "", re.M):
            kinds.setdefault(kind, {"table": table, "constants": set()})
    return kinds


def catalog_rows() -> list[dict]:
    source = text(ROOT / CATALOG_ROLE)
    rows = []
    pattern = re.compile(
        r'row\("([^"]+)",\s*"([^"]+)",\s*(None|Some\((\w+)\)),\s*(None|Some\((\w+)\))\)'
    )
    for kind, table, _, continuation, _, producer in pattern.findall(source):
        rows.append(
            {
                "kind": kind,
                "table": table,
                "continuation": continuation or None,
                "producer": producer or None,
            }
        )
    return rows


def module_kinds() -> dict[str, str]:
    """Versioned literal kind constants in artifact modules: kind -> defining file."""
    found: dict[str, str] = {}
    pattern = re.compile(
        r'const \w*(?:KIND|FEATURE|ARTIFACT)\w*: &str =\s*"([a-z][a-z0-9_]*_v\d+)";'
    )
    for base in (IO_CORE, IO, DESIGN):
        for path in rust_files(base):
            if "artifact" not in rel(path) and path.name != "composition_bundle.rs":
                continue
            for kind in pattern.findall(text(path)):
                found.setdefault(kind, rel(path))
    return found


def bundle_vocabulary() -> tuple[dict[str, str], dict[str, str]]:
    """Variant -> tag, and catalog role constant -> variant."""
    tags = dict(
        re.findall(r'^\s+(\w+) => "([a-z_]+)", ', text(ROOT / VOCABULARY), re.M)
    )
    roles = dict(re.findall(r"(\w+) => NodeKind::(\w+),", text(ROOT / PRODUCER_REFERENCE)))
    return tags, roles


def python_consumers() -> dict[str, str]:
    source = text(ROOT / PYTHON_PROTOCOL)
    block = re.search(r"_CONSUMERS: dict\[.*?\] = \{(.*?)\n\}", source, re.S)
    consumers: dict[str, str] = {}
    if block:
        pattern = re.compile(r'"([^"]+)":\s*\(\s*"([^"]+)",\s*"([^"]+)"\s*,?\s*\)')
        for kind, module, function in pattern.findall(block.group(1)):
            consumers[kind] = f"python/antecedent/{module.replace('.', '/')}.py::{function}"
    return consumers


def normal(kind: str) -> str:
    return re.sub(r"_v\d+$", "", kind)


def references(
    kind: str, constants: set[str], sources: list[tuple[str, str]], bare: bool
) -> tuple[list[str], list[str], list[str]]:
    """Files naming the kind: (all, writers, readers). A magic is matched unquoted."""
    quoted = kind if bare else f'"{kind}"'
    names = [re.compile(rf"\b{re.escape(const)}\b") for const in sorted(constants)]
    every, writers, readers = [], [], []
    for path, body in sources:
        if quoted not in body and not (
            "artifact_kinds" in body and any(name.search(body) for name in names)
        ):
            continue
        if path.endswith(("/artifact_kinds.rs", "/catalog_role.rs", "/migrate.rs")):
            continue
        every.append(path)
        if WRITE_MARK.search(body):
            writers.append(path)
        if READ_MARK.search(body):
            readers.append(path)
    return every, writers, readers


def stem_tokens(name: str) -> set[str]:
    stem = Path(name).stem
    return {t for t in re.split(r"_|\.", stem) if t and not re.fullmatch(r"v\d+|artifact|wire", t)}


def define_module(kind: str, files: list[str], hint: str | None) -> str:
    """The module that defines the kind: the hint, else the best name match among its files."""
    if hint:
        return hint
    wanted = stem_tokens(kind)
    ranked = sorted(
        files,
        key=lambda path: (
            "artifact" not in path,
            -len(wanted & stem_tokens(path)),
            "/wire" in path,
            path,
        ),
    )
    return ranked[0] if ranked else ""


def categorize(kind: str, table: str) -> tuple[str, str]:
    if kind in OVERRIDES:
        category, reason = OVERRIDES[kind]
        return category, f"override: {reason}"
    if kind in INFRASTRUCTURE_KINDS:
        return "infrastructure", "rule: the frame or a shared payload"
    if table == "section":
        return "input", "rule: a catalog section of another artifact"
    if table == "magic":
        return "input", "rule: a legacy magic payload read as an input"
    if any(word in kind for word in CARRIAGE_WORDS):
        return "carriage", "rule: a law carrier"
    if any(word in kind for word in INPUT_WORDS):
        return "input", "rule: names a record a study consumes"
    return "study", "rule: a prepared operation and its result"


def quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def array(values: list[str]) -> str:
    if not values:
        return "[]"
    return "[\n" + "".join(f"    {quote(value)},\n" for value in values) + "]"


def build() -> tuple[list[dict], list[str]]:
    registry = registry_kinds()
    catalog = catalog_rows()
    literal = module_kinds()
    tags, roles = bundle_vocabulary()
    consumers = python_consumers()

    kinds: dict[str, dict] = {}
    for kind, info in registry.items():
        kinds[kind] = {"table": info["table"], "constants": set(info["constants"]), "module": None}
    for row in catalog:
        info = kinds.setdefault(
            row["kind"], {"table": row["table"], "constants": set(), "module": None}
        )
        info["catalog_table"] = row["table"]
        info["producer_role"] = row["producer"]
    for kind, path in literal.items():
        info = kinds.setdefault(kind, {"table": path.split("/")[1], "constants": set(), "module": None})
        info["module"] = path
    kinds.setdefault(
        "composition_bundle_v1", {"table": "design", "constants": set(), "module": BUNDLE_MODULE}
    )
    for info in kinds.values():
        info["table"] = {"antecedent-io-core": "io-core", "antecedent-io": "io", "antecedent-design": "design"}.get(
            info["table"], info["table"]
        )

    sources = []
    for base in ("crates/antecedent-io-core/src", "crates/antecedent-io/src",
                 "crates/antecedent-design/src", "crates/antecedent/src"):
        for path in rust_files(base):
            sources.append((rel(path), text(path)))

    role_kind = {}
    for kind, info in kinds.items():
        role = info.get("producer_role")
        if role and role in roles:
            role_kind[kind] = tags[roles[role]]
    bundle_tags = set(tags.values())
    by_normal = {normal(tag): tag for tag in bundle_tags}

    rows = []
    claimed_tags: set[str] = set()
    problems: list[str] = []
    for kind in sorted(kinds):
        info = kinds[kind]
        bare = info.get("catalog_table") in {"magic", "section"}
        every, writers, readers = references(kind, info["constants"], sources, bare)
        module = define_module(kind, every, info["module"] or (CATALOG_ROLE if bare else None))
        bundle = role_kind.get(kind)
        if bundle is None and kind in BUNDLE_KIND_TAGS and BUNDLE_KIND_TAGS[kind] in bundle_tags:
            bundle = BUNDLE_KIND_TAGS[kind]
        if bundle is None and normal(kind) in by_normal:
            bundle = by_normal[normal(kind)]
        if bundle:
            claimed_tags.add(bundle)
        category, basis = categorize(kind, info.get("catalog_table", info["table"]))
        if kind == "composition_bundle_v1":
            category, basis = "bundle", "rule: the bundle container itself"
        consumer_python = consumers.get(kind)
        rows.append(
            {
                "kind": kind,
                "table": info["table"],
                "module": module,
                "category": category,
                "basis": basis,
                "producers": writers,
                "consumers": sorted(set(readers) - set(writers)) + sorted(set(readers) & set(writers)),
                "python_consumer": consumer_python or "",
                "bundle_kind": bundle or "",
            }
        )
    claimed_files = {row["module"] for row in rows} | {
        path for row in rows for path in row["producers"]
    }
    seen_kinds = {row["kind"] for row in rows}
    for base in (IO_CORE, IO, DESIGN):
        for path in sorted((ROOT / base).glob("*_artifact*.rs")):
            name = rel(path)
            if name in claimed_files or "tests" in path.name:
                continue
            stem = path.stem
            if stem in seen_kinds:
                continue
            category, basis = categorize(stem, "module")
            if stem in INFRASTRUCTURE_KINDS:
                basis = "rule: a shared artifact helper with no kind of its own"
            else:
                basis = basis + "; the module registers no kind string, so the kind is its name"
            rows.append(
                {
                    "kind": stem,
                    "table": "module",
                    "module": name,
                    "category": category,
                    "basis": basis,
                    "producers": [name] if WRITE_MARK.search(text(path)) else [],
                    "consumers": [name] if READ_MARK.search(text(path)) else [],
                    "python_consumer": "",
                    "bundle_kind": "",
                }
            )
            seen_kinds.add(stem)
    for tag in sorted(bundle_tags - claimed_tags):
        rows.append(
            {
                "kind": tag,
                "table": "design",
                "module": VOCABULARY,
                "category": "bundle",
                "basis": "rule: a bundle node kind with no artifact kind of its own",
                "producers": [],
                "consumers": [],
                "python_consumer": "",
                "bundle_kind": tag,
            }
        )
    seen = set()
    for row in rows:
        if row["kind"] in seen:
            problems.append(f"duplicate kind {row['kind']}")
        seen.add(row["kind"])
        if not row["module"]:
            problems.append(f"{row['kind']}: no defining module found")
    return rows, problems


def render(rows: list[dict]) -> str:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    out = [
        "# Generated by scripts/generate_artifact_inventory.py from code. Do not edit.",
        "# Regenerate with `python3 -I scripts/generate_artifact_inventory.py`.",
        "# " + ", ".join(f"{name} {counts[name]}" for name in sorted(counts)) + f", total {len(rows)}",
        "",
    ]
    for row in sorted(rows, key=lambda r: (r["category"], r["kind"])):
        out.append("[[artifact]]")
        for key in ("kind", "table", "module", "category", "basis"):
            out.append(f"{key} = {quote(row[key])}")
        out.append(f"producers = {array(row['producers'])}")
        out.append(f"consumers = {array(row['consumers'])}")
        out.append(f"python_consumer = {quote(row['python_consumer'])}")
        out.append(f"bundle_kind = {quote(row['bundle_kind'])}")
        out.append("")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail when the file is stale")
    args = parser.parse_args()
    rows, problems = build()
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    rendered = render(rows)
    if args.check:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
        if current != rendered:
            print(f"{rel(OUTPUT)} is stale; run scripts/generate_artifact_inventory.py", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(rendered, encoding="utf-8")
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    print(", ".join(f"{name} {counts[name]}" for name in sorted(counts)), f"total {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
