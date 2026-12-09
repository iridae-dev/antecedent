"""Generate the graphless support documentation.

The routes, their route cells and their run-time thresholds are the compiler's:
`assurance/support/generated/graphless_units.toml`, written by
`crates/antecedent/tests/matrix_recipes.rs`. A route's limitations are its claim, composed from
its operation statement (`scripts/check_claims.py`), and its evidence is the tests that
verify its unit (`scripts/producer_closure.py`: the tests that declare it with `evidence_unit!`
or that the evidence trace records returning it), and the release-migration tests that carry it
across releases. They are written to the documentation and to
`crates/antecedent-io-core/src/support_graphless_data.rs`, which the graphless classifier
publishes beside a supported route. The claims are text: support is the route's recipe and a
current verification pass.

    python3 scripts/generate_graphless_support.py           # write both
    python3 scripts/generate_graphless_support.py --check   # fail when either is stale
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import argparse
import json

from _repo import REPO_ROOT as ROOT
from _repo import load_toml, source_url

ROUTES = ROOT / "assurance/support/generated/graphless_units.toml"
DOC = ROOT / "docs/graphless-support-matrix.md"
RUST = ROOT / "crates/antecedent-io-core/src/support_graphless_data.rs"
INVENTORY = ROOT / "crates/antecedent-io/tests/fixtures/previous_release_route_inventory.toml"
MIGRATION = "crates/antecedent-io/tests/release_migration_consumers.rs"
# The migration test that carries every graphless route of the previous release's inventory
# onto the route that extends it, and the one that carries every current graphless route into
# the next release.
CARRIES_PREVIOUS = "every_previous_route_gets_an_explicit_outcome_and_none_is_a_break"
CARRIES_CURRENT = "every_current_graphless_route_is_carried_into_the_next_release"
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
    # Subjects whose outcome is observed, and whose history follows the regime.
    "min_observed_subjects",
    "min_matching_subjects",
)
FLOAT_LOWER_LIMITS = (
    "min_effective_sample_size",
    "min_dose_density",
    "min_expected_arm_units",
    # Probability of remaining under observation, across every subject and period.
    "min_censoring_probability",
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



def load_rows() -> list[dict]:
    """One row per graphless route: its key, its composed limitations and the tests that
    verify its unit."""
    import check_claims
    import producer_closure

    claims = check_claims.claim_of(ROOT)
    units = {("graphless", ":".join(unit[field] for field in KEYS))
             for unit in load_toml(ROUTES).get("unit", [])}
    verification = producer_closure.gather(ROOT).verification
    rows = []
    for _, ident in sorted(units):
        claim = claims.get(("graphless", ident))
        if claim is None or not claim.get("limitations"):
            raise ValueError(f"{ident}: the graphless route has no composed claim")
        tests = sorted({p.test for p in verification.get(("graphless", ident), [])
                        if not p.unrunnable})
        rows.append({**dict(zip(KEYS, ident.split(":"), strict=False)), "limitations": claim["limitations"],
                     "tests": tests})
    retained = retained_tests(rows)
    for row in rows:
        row["retained"] = retained[tuple(row[field] for field in KEYS)]
    return sorted(rows, key=lambda row: tuple(row[field] for field in KEYS))


def retained_tests(rows: list[dict]) -> dict[tuple[str, ...], list[str]]:
    """Route key -> the migration tests that keep it across releases: the test that carries the
    previous release's routes, for a route one of them extends (by the consumer's rule: the
    previous id is the route's `graphless.<family>.<design>.<method>` or extends it), and the
    test that carries every current route into the next release."""
    source = (ROOT / MIGRATION).read_text(encoding="utf-8")
    for name in (CARRIES_PREVIOUS, CARRIES_CURRENT):
        if f"fn {name}(" not in source:
            raise ValueError(f"{MIGRATION}: no test {name}")
    previous = [route["id"] for route in load_toml(INVENTORY).get("route", [])
                if route.get("status") == "graphless"]
    out = {}
    for row in rows:
        route = f"graphless.{row['family']}.{row['design']}.{row['method']}"
        carried = any(p == route or p.startswith(route + ".") for p in previous)
        names = [CARRIES_PREVIOUS] * carried + [CARRIES_CURRENT]
        out[tuple(row[field] for field in KEYS)] = [f"{MIGRATION}::{name}" for name in names]
    return out


def load_routes() -> dict[tuple[str, ...], dict]:
    """The compiler's graphless routes by key, with their thresholds."""
    return {
        tuple(unit[field] for field in KEYS): unit
        for unit in load_toml(ROUTES).get("unit", [])
    }


def rust(rows: list[dict]) -> str:
    """The claim of each graphless route as the classifier publishes it."""
    lines = [
        "//! The claim of each graphless route: its limitations, composed from its operation",
        "//! statement, the tests that verify its unit and the release-migration tests that",
        "//! carry it across releases. Generated by",
        "//! `scripts/generate_graphless_support.py`; do not edit.",
        "pub(crate) struct GraphlessClaimRow {",
        *(f"    pub(crate) {field}: &'static str,"
          for field in (*KEYS, "limitations", "tests", "retained")),
        "}",
        "pub(crate) const CLAIMS: &[GraphlessClaimRow] = &[",
    ]
    for row in rows:
        lines.append("    GraphlessClaimRow {")
        values = {**row, "tests": "; ".join(row["tests"]), "retained": "; ".join(row["retained"])}
        lines.extend(f"        {field}: {json.dumps(values[field], ensure_ascii=False)},"
                     for field in (*KEYS, "limitations", "tests", "retained"))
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
            f"[`{test.split('::')[-1]}`]({source_url(test.split('::')[0])})"
            for test in row["tests"]
        ) or "none declared"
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
    outputs = {DOC: docs(rows), RUST: rust(rows)}
    if args.check:
        stale = [path for path, text in outputs.items()
                 if not path.exists() or path.read_text(encoding="utf-8") != text]
        if stale:
            raise SystemExit(", ".join(str(path.relative_to(ROOT)) for path in stale)
                             + " stale; regenerate graphless support")
        return
    for path, text in outputs.items():
        path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
