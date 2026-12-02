"""Generate the graphless claim table for Rust and the graphless support documentation.

The graphless claims of `assurance/support/claims.toml` (each one's limitations and the two
tests the public `GraphlessSupportStatus::Supported` names) become
`crates/antecedent-io-core/src/support_graphless_data.rs`. The claims are text: support is the
route's recipe and a current verification pass. The routes, their route cells and their run-time
thresholds are the compiler's: `assurance/support/generated/graphless_units.toml`, written by
`crates/antecedent/tests/matrix_recipes.rs`, is read for the documentation.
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
import json

from _repo import REPO_ROOT as ROOT
from _repo import load_toml, source_url

SOURCE = ROOT / "assurance/support/claims.toml"
ROUTES = ROOT / "assurance/support/generated/graphless_units.toml"
RUST = ROOT / "crates/antecedent-io-core/src/support_graphless_data.rs"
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
TEXT = ("known_truth_test", "retained_route_test", "limitations")
BOOLEAN_REQUIREMENTS = (
    "requires_uncoupled_constraints",
    "requires_disjoint_nuisance_training",
    "requires_rank_ownership",
    "requires_balanced_sequences",
    "requires_known_density",
)



def load_rows() -> list[dict]:
    """One row per graphless claim: its route key and its text."""
    rows = []
    seen: set[tuple[str, ...]] = set()
    for claim in load_toml(SOURCE).get("claim", []):
        for selector in claim.get("units") or []:
            if selector.get("kind") != "graphless":
                continue
            key = tuple(selector[field] for field in KEYS)
            if key in seen:
                raise ValueError(f"duplicate graphless claim key: {key}")
            seen.add(key)
            row = {**dict(zip(KEYS, key)), **{field: claim.get(field) for field in TEXT}}
            for field in TEXT:
                if not isinstance(row[field], str) or not row[field].strip():
                    raise ValueError(f"{key}: graphless claim has no {field}")
            rows.append(row)
    return sorted(rows, key=lambda row: tuple(row[field] for field in KEYS))


def load_routes() -> dict[tuple[str, ...], dict]:
    """The compiler's graphless routes by key, with their thresholds."""
    return {
        tuple(unit[field] for field in KEYS): unit
        for unit in load_toml(ROUTES).get("unit", [])
    }


def rust(rows: list[dict]) -> str:
    fields = (*KEYS, "known_truth_test", "retained_route_test", "limitations")
    lines = [
        "//! Generated from the graphless claims of `assurance/support/claims.toml`; do not edit by hand.",
        "pub(crate) struct GraphlessClaimRow {",
        *(f"    pub(crate) {field}: &'static str," for field in fields),
        "}",
        "pub(crate) const CLAIMS: &[GraphlessClaimRow] = &[",
    ]
    for row in rows:
        lines.append("    GraphlessClaimRow {")
        lines.extend(
            f"        {field}: {json.dumps(row[field], ensure_ascii=False)}," for field in fields
        )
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
        "executed independent verification check, and an interval row also has an",
        "independent check of that interval's construction. Any other combination",
        "is not supported: a release build refuses it with `not_supported`, and a",
        "development build runs it and reports `would_refuse`. Calibration status",
        "annotates each reported interval and never decides whether a row runs.",
        "See [How Antecedent checks its scientific methods](guides/scientific-verification.md#the-evidence-model).",
        "",
        "| Family | Design | Method | Inference claim | Observed support | Evidence |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    routes = load_routes()
    for claim in rows:
        row = {**claim, **routes.get(tuple(claim[field] for field in KEYS), {})}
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
    rows = load_rows()
    for target, expected in ((RUST, rust(rows)), (DOC, docs(rows))):
        if args.check:
            if not target.exists() or target.read_text(encoding="utf-8") != expected:
                raise SystemExit(
                    f"{target.relative_to(ROOT)} is stale; regenerate graphless support"
                )
        else:
            target.write_text(expected, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
