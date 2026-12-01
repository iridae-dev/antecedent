"""Generate the graphless claim table for Rust and the graphless support documentation.

The graphless units, their routes, estimators and run-time thresholds are the Rust table
`graphless_rows!`; `assurance/support/generated/graphless_units.toml` lists them. Their claims
(limitations and cited checks) are the rows of `assurance/support/support_graphless.toml`, one per
unit. This script checks the two agree key for key and writes the claim table the runtime
publishes with a supported row, and the documentation page of both.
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


import argparse
import functools
import json
import re

import support_units
import test_evidence
from _repo import REPO_ROOT as ROOT
from _repo import load_toml, source_url

SOURCE = ROOT / "assurance/support/support_graphless.toml"
RUST = ROOT / "crates/antecedent-io-core/src/graphless_support/claims_generated.rs"
DOC = ROOT / "docs/graphless-support-matrix.md"
KEYS = ("family", "design", "method", "inference_claim")
INTEGER_LIMITS = (
    "min_rows",
    "min_assignment_units_per_arm",
    "min_blocks",
    "min_block_arm",
    "min_factorial_cell",
    "min_action_rows",
    "min_reported_intervals",
    "min_policy_matches",
    "min_reference_matches",
    "min_bin_rows",
    "min_bin_arm_rows",
    "min_group_rows",
    "min_group_arm_rows",
    "min_local_rows",
    # Bootstrap replicates or posterior draws that produced the interval.
    "min_interval_resamples",
)
FLOAT_LOWER_LIMITS = (
    "min_effective_sample_size",
    "min_dose_density",
    "min_expected_arm_units",
    # Absolute first-stage estimate over its standard error.
    "min_first_stage_t",
)
FLOAT_UPPER_LIMITS = ("max_normalized_weight",)
BOOLEAN_REQUIREMENTS = (
    "requires_uncoupled_constraints",
    "requires_disjoint_nuisance_training",
    "requires_rank_ownership",
    "requires_balanced_sequences",
    "requires_known_density",
)



def rust_f64(value: object) -> str:
    """A Rust f64 literal; integral values of five or more digits get `_` separators."""
    text = repr(float(value))
    whole, dot, frac = text.partition(".")
    if dot and frac == "0" and whole.lstrip("-").isdigit() and len(whole.lstrip("-")) >= 5:
        sign = "-" if whole.startswith("-") else ""
        return f"{sign}{int(whole.lstrip('-')):_}.0"
    return text

def citation_source(citation: str) -> tuple[str, str] | None:
    """(defining file relative to the repository, function) of a `path::function` citation.

    A citation may name a Rust module file whose child module file defines the test; the
    calibration-simulation exclusion and the cited-test gate key on the defining file
    (`test_evidence.rust_defining_file`), so the two always agree."""
    path, sep, function = citation.partition("::")
    if not sep or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", function):
        return None
    source = test_evidence.rust_defining_file(ROOT / path, function)
    if source is None:
        return None
    return source.relative_to(ROOT).as_posix(), function


@functools.cache
def calibration_simulations() -> set[tuple[str, str]]:
    """Registered repeated-sampling calibration simulations, as (defining file, function)."""
    return {
        (row["evidence_test"], row["evidence_assertion"])
        for row in test_evidence.registered_calibration_simulations(ROOT)
    }


def load_claims() -> list[dict]:
    claims = load_toml(SOURCE)["support"]
    seen: set[tuple[str, ...]] = set()
    for row in claims:
        key = tuple(row[field] for field in KEYS)
        if key in seen:
            raise ValueError(f"duplicate graphless claim key: {key}")
        seen.add(key)
        for field in (*KEYS, "known_truth_test", "retained_route_test", "limitations"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{key}: missing {field}")
        for evidence in ("known_truth_test", "retained_route_test"):
            _, sep, function = row[evidence].partition("::")
            if not sep or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", function):
                raise ValueError(f"{key}: invalid {evidence} citation")
            source = citation_source(row[evidence])
            if source is None:
                raise ValueError(f"{key}: missing {evidence} function")
            # Known truth is a deterministic software-lane check. A repeated-sampling coverage
            # simulation is calibration evidence: it annotates the row's intervals through the
            # coverage records and never decides whether the row runs. The check keys on the
            # defining file, so citing the simulation by its parent module file cannot pass.
            if evidence == "known_truth_test" and source in calibration_simulations():
                raise ValueError(
                    f"{key}: known_truth_test {row[evidence]} is a calibration simulation; "
                    "cite a deterministic known-truth check"
                )
    return sorted(claims, key=lambda row: tuple(row[field] for field in KEYS))


def load_rows(claims: list[dict]) -> list[dict]:
    """The claim rows joined with the graphless units of the Rust table, which must agree."""
    seen = {tuple(row[field] for field in KEYS) for row in claims}
    units = {support_units.graphless_key(unit) for unit in support_units.graphless_units(ROOT)}
    if not units:
        raise ValueError(f"{support_units.GRAPHLESS_UNITS} is missing; run the unit generator")
    if missing := sorted(units - seen):
        raise ValueError(f"graphless units without a claim row: {missing}")
    if orphans := sorted(seen - units):
        raise ValueError(f"graphless claim rows naming no unit of graphless_rows!: {orphans}")
    return sorted(support_units.graphless_rows(ROOT), key=lambda row: tuple(row[field] for field in KEYS))


def rust(rows: list[dict]) -> str:
    lines = [
        "//! The claim each graphless unit publishes when it admits a study, generated from",
        "//! `assurance/support/support_graphless.toml` by `scripts/generate_graphless_support.py`;",
        "//! do not edit by hand. Sorted by key.",
        "",
        "use super::GraphlessSupportRow;",
        "",
        "/// The published claim of one graphless unit.",
        "pub(super) struct GraphlessClaim {",
        "    family: &'static str,",
        "    design: &'static str,",
        "    method: &'static str,",
        "    inference_claim: &'static str,",
        "    /// Scope restrictions published with the support.",
        "    pub(super) limitations: &'static str,",
        "    /// Known-truth check cited for the row.",
        "    pub(super) known_truth_test: &'static str,",
        "    /// Retained result and artifact route check cited for the row.",
        "    pub(super) retained_route_test: &'static str,",
        "}",
        "",
        "const NO_CLAIM: GraphlessClaim = GraphlessClaim {",
        '    family: "",',
        '    design: "",',
        '    method: "",',
        '    inference_claim: "",',
        '    limitations: "",',
        '    known_truth_test: "",',
        '    retained_route_test: "",',
        "};",
        "",
        "/// The claim of `row`.",
        "pub(super) fn claim_of(row: &GraphlessSupportRow) -> &'static GraphlessClaim {",
        "    let sought = (row.family, row.design, row.method, row.inference_claim);",
        "    CLAIMS",
        "        .binary_search_by(|claim| {",
        "            (claim.family, claim.design, claim.method, claim.inference_claim).cmp(&sought)",
        "        })",
        "        .map_or(&NO_CLAIM, |index| &CLAIMS[index])",
        "}",
        "",
        "const CLAIMS: &[GraphlessClaim] = &[",
    ]
    for row in rows:
        lines.append("    GraphlessClaim {")
        for field in (*KEYS, "limitations", "known_truth_test", "retained_route_test"):
            lines.append(f"        {field}: {json.dumps(row[field], ensure_ascii=False)},")
        lines.append("    },")
    return "\n".join([*lines, "];", ""])


def docs(rows: list[dict]) -> str:
    lines = [
        "# Graphless design-family support matrix",
        "",
        "This table is separate from the graph/structure support axes in",
        "[the geometric matrix](support-matrix.md). A query is supported only when",
        "its exact family, design, method, inference claim, and observed",
        "support thresholds match a row; each row has a provenance record and an",
        "executed independent scientific check, and an interval row also has an",
        "independent check of that interval's construction. Any other combination",
        "is not supported: a release build refuses it with `not_supported`, and a",
        "development build runs it and reports `would_refuse`. Calibration status",
        "annotates each reported interval and never decides whether a row runs.",
        "See [How Antecedent checks its scientific methods](guides/scientific-verification.md#the-evidence-model).",
        "",
        "| Family | Design | Method | Inference claim | Observed support | Evidence |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        evidence = ", ".join(
            f"[`{row[field].split('::')[-1]}`]({source_url(row[field].split('::')[0])})"
            for field in ("known_truth_test", "retained_route_test")
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    *(f"`{row[field]}`" for field in KEYS),
                    ", ".join(
                        [
                            *(
                                f">= {row[field]} {field.removeprefix('min_').replace('_', ' ')}"
                                for field in INTEGER_LIMITS
                                if row.get(field)
                            ),
                            *(
                                f">= {row[field]} {field.removeprefix('min_').replace('_', ' ')}"
                                for field in FLOAT_LOWER_LIMITS
                                if row.get(field)
                            ),
                            *(
                                f"<= {row[field]} {field.removeprefix('max_').replace('_', ' ')}"
                                for field in FLOAT_UPPER_LIMITS
                                if row.get(field)
                            ),
                            *(
                                f"<= {row['max_covariates']} covariates"
                                for _ in [0]
                                if row.get("max_covariates")
                            ),
                            *(
                                f"probability >= {row['min_probability']}"
                                for _ in [0]
                                if row.get("min_probability")
                            ),
                            "all intervals"
                            if row.get("all_reported_intervals")
                            else "interval published",
                            *(
                                field.removeprefix("requires_").replace("_", " ")
                                for field in BOOLEAN_REQUIREMENTS
                                if row.get(field)
                            ),
                        ]
                    ),
                    evidence,
                ]
            )
            + " |"
        )
    lines.append("")
    for row in rows:
        lines.append(f"**{row['design']} limits:** {row['limitations']}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    claims = load_claims()
    outputs = [(RUST, lambda: rust(claims)), (DOC, lambda: docs(load_rows(claims)))]
    for target, render in outputs:
        expected = render()
        if args.check:
            if not target.exists() or target.read_text(encoding="utf-8") != expected:
                raise SystemExit(
                    f"{target.relative_to(ROOT)} is stale; regenerate graphless support"
                )
        else:
            target.write_text(expected, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
