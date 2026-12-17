#!/usr/bin/env python3
"""Classify each standing site by how it establishes standing, and write the table.

    python3 scripts/standing_structure.py write   # regenerate assurance/identity/standing_structure.md
    python3 scripts/standing_structure.py check   # fail when the file is not the current output

A class is derived from the site item's own code, never annotated:

* `derivation`: the site builds or checks a claim derived from parents by the one derivation
  rule (`derived_exceeds_parents`, `derived_departs_from_parents`, `compose_claims`) or is a
  predicate of that rule;
* `shared law`: the site reads a named shared rule (a total order, a gate or a table) and states
  the facet it returns;
* `restoration`: the site decodes a stored standing, which the consumer re-derives or verifies;
* `refusal`: a predicate or validation that only admits or refuses;
* `carry`: the site copies a standing from its input unchanged;
* `fixed`: the site states only the weakest value of each facet it sets (an unknown domain,
  an unavailable slot, `not_measured`, no coverage), adds owed obligations, or builds a receipt
  from fixed lists;
* `local`: the site classifies a facet from data with logic of its own. Only these could
  elevate standing; each owes independent expectations at its entry.

The generated operators (`standing_operators`) apply to every class; the counts column is how
many mutations each derives from the site body.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import _paths  # noqa: F401
import rust_items
import standing_operators as operators
from _repo import REPO_ROOT, load_toml

OUTPUT = Path("assurance/identity/standing_structure.md")
SITES = operators.SITES

# Checked derivation: the rule and the callers that apply it.
DERIVATION = re.compile(
    r"\b(?:derived_exceeds_parents|derived_departs_from_parents|compose_claims|"
    r"identification_strengthened|identification_elevated|calibration_elevated|obligations_lost|"
    r"derive_bridged_claim(?:_propagating)?)\b"
)
# Shared laws, in the order a body is matched; the first that matches names the law.
LAWS = (
    ("identification strength order", r"\b(?:strength_rank|listing_status|identified_atom_status|cap_envelope_status|"
     r"most_conservative_identification_status|resolve_posterior_status|identification_status_ok_for_case)\b"),
    ("point identification rule", r"\b(?:status_identifies_a_point|slot_claim_kind)\b"),
    ("support severity order", r"\.severity\(|\b(?:check_static_point_labels|mixed_support_status|weaken_to_extrapolative)\b"),
    ("revalidation order", r"\b(?:Revalidation::worst|worst|revalidation_class|loss_class|status_step|effective_class|"
     r"effective_status|PlannerRule|StageStatus|ChangeKind|ObservedEffect|invalidation|Staircase)\b"),
    ("measured-coverage gate", r"\b(?:calibration_slots?|capability_interval_slot|calibration_view|"
     r"NO_INTERVAL_REPORTED|CONSTRUCTION_NOT_MEASURED|calibration_status|CalibrationSlotWire)\b"),
    ("obligation merge", r"\b(?:compose_obligation_records|obligation_decision|obligation_passed_on|"
     r"obligation_unresolved|source_obligations|with_source_assumptions)\b"),
    ("composition table", r"\b(?:specification|StandingEffect|UnitTrail)\b"),
    ("checked preview", r"\bhandle_preview\b"),
    ("provider trust rule", r"\b(?:resolve_trust|of_provider|TrustStanding::of_provider)\b"),
    ("receipt chain", r"\b(?:chain_retains|merge_unique)\b"),
)
# Sites that define or apply a shared law by where they live (module of the law), as
# (pattern on the site id, law).
ID_LAWS = (
    (r"^contract\.(?:revalidate|ledger)\.|^core\.recalc\.|^io_core\.(?:recalc_receipt|ledger_artifact)|"
     r"^facade\.(?:recalc_|composition_verification\.(?:stage_effects|query_revalidation|"
     r"invalidation_effects|CompositionVerification)|transport_revalidation\.revalidate)|"
     r"^contract\.transport_revalidation\.(?:revalidate|TransportScene)|^state\.|^validate\.staleness",
     "revalidation order"),
    (r"^stats\.result_law\.", "composition table"),
    (r"^contract\.(?:obligation|evidence_obligation|transform)\.|^contract\.law\.|^contract\.bridge\.(?:source_obligations|with_source)",
     "obligation merge"),
    (r"^contract\.claim\.(?:chain_retains|merge_unique|HandoffReceipt\.chain)", "receipt chain"),
    (r"provider_trust|ProviderTrust|TrustStanding|bound_trust|resolve_trust|composition_boundary\.calibration_status",
     "provider trust rule"),
    (r"interval|calibration|measured_inference", "measured-coverage gate"),
    (r"^io_core\.consume\.(?:claim_kind|claim_domain|support_empirical|slot_claim_kind)", "consumer's standing rules"),
)
FIXED_ID = re.compile(
    r"HandoffReceipt\.(?:lossless|lossy_scalar|opaque_forward)$|^contract\.bridge\.bridge_receipt$|"
    r"derived_handoff$|CalibrationView\.default$|status_tag$|bridge_draws$|identify_tiered_unknown$|"
    r"BoundStudy\.context$|withdrawal_reason$|unstated_support$"
)
CARRY_ID = re.compile(r"attested_evidence$")

# Names whose facets are weakest by construction.
WEAKEST = re.compile(
    r"unavailable\(|\bUnknown\b|not_measured|NotMeasured|NotApplicable|Undeclared|MissingEvidence|"
    r"PointOnly|CalibrationView::default"
)
BRANCHES = re.compile(r"\b(?:if|match|while|for)\b")

# A site whose class is not what its code alone shows, with the reason.
OVERRIDES = {
    "contract.bridge.DrawsPlan.finish": (
        "fixed",
        "bridged_domains(); cannot call the derivation rule: the plan retains the source's "
        "identities, evidence and execution, not its envelope",
    ),
    "contract.world_point.compose_checked_world_points": (
        "derivation",
        "binds parent premises into a proof identity; the claim is built by finish_checked_claim",
    ),
    "contract.world_point.CheckedWorldPoint.limitations": ("fixed", "names what the result does not establish"),
    "contract.claim.ClaimEnvelope.new": ("fixed", "calibration not_measured, attested evidence empty"),
    "facade.checked_claim_composition.finish_checked_claim": (
        "derivation",
        "domains unknown, slots unavailable; refused by derived_exceeds_parents",
    ),
}
LEAVES = {
    "contract.claim.derived_exceeds_parents",
}
ROUTE = {
    "derivation": "derived_exceeds_parents / derived_departs_from_parents",
    "restoration": "consumer re-derives or verifies against the sealed record",
    "refusal": "admits or refuses only",
    "carry": "copies the input's standing",
    "fixed": "weakest value of each facet it states",
    "local": "own logic; independent expectations at its entry",
}


def _stripped(text: str) -> str:
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"\"(?:[^\"\\]|\\.)*\"", '""', text)


def classify(site: dict, body: str) -> tuple[str, str]:
    """`(class, route)` of a site from its action and its item text."""
    if site["id"] in OVERRIDES:
        return OVERRIDES[site["id"]]
    code = _stripped(body)
    if site["action"] == "restore":
        return "restoration", ROUTE["restoration"]
    if FIXED_ID.search(site["id"]):
        return "fixed", "fixed values and lists"
    if CARRY_ID.search(site["id"]):
        return "carry", ROUTE["carry"]
    if DERIVATION.search(code):
        return "derivation", ROUTE["derivation"]
    for name, pattern in LAWS:
        if re.search(pattern, code):
            return "shared law", name
    for pattern, name in ID_LAWS:
        if re.search(pattern, site["id"]):
            return "shared law", name
    if site["action"] == "check":
        return "refusal", ROUTE["refusal"]
    if WEAKEST.search(code) and not BRANCHES.search(code):
        return "fixed", ROUTE["fixed"]
    if site["action"] == "carry":
        return "carry", ROUTE["carry"]
    if site["facets"] == ["obligations"] and site["action"] in {"set", "transform"}:
        return "fixed", "adds owed obligations"
    return "local", ROUTE["local"]


def rows(root: Path) -> list[dict]:
    root = Path(root)
    sites = load_toml(root / SITES)["sites"]
    counts = {name: {} for name in operators.OPERATORS}
    for name, operator in operators.OPERATORS.items():
        for record in operator(root):
            site = record["site"].split("/", 1)[1]
            counts[name][site] = counts[name].get(site, 0) + 1
    parsed: dict[str, rust_items.File] = {}
    out = []
    for site in sites:
        rel = site["file"]
        if rel not in parsed:
            parsed[rel] = rust_items.File((root / rel).read_text(encoding="utf-8"))
        node = parsed[rel].by_locator[site["item"]]
        body = parsed[rel].text[node.start:node.end]
        kind, route = classify(site, body)
        out.append(
            {
                "id": site["id"],
                "action": site["action"],
                "facets": ",".join(site["facets"]),
                "class": kind,
                "route": route,
                "drop": counts["drop_parent"].get(site["id"], 0),
                "default": counts["default_facet"].get(site["id"], 0),
                "effect": counts["declared_effect"].get(site["id"], 0),
            }
        )
    return out


CLASS_ORDER = ("derivation", "shared law", "restoration", "refusal", "carry", "fixed", "local")

RULE = """# Standing structure

Standing is established in one of three ways, and a site owes the correspondence of its way:

1. Through the checked derivation. A claim built from parent claims states no stronger kind,
   identification status or mass, domain status or calibration than any parent holds, and keeps
   every obligation a parent left open (`derived_exceeds_parents`; a relay is further held to
   `derived_departs_from_parents`). A site on this route owes that it supplies every parent it
   was given: the generated `drop_parent` mutations check it.
2. Through a shared law: a total order (identification strength, support severity, revalidation),
   a gate (measured coverage, point identification), or a table (the composition table's
   standing effects). The law is verified once; a site reading it owes that it reads every input
   and states every facet: the generated `drop_parent` and `default_facet` mutations check it.
3. With logic of its own (`local`). Only these sites can state a standing no shared rule bounds.
   Each owes independent expectations at its production entry, and the generated mutations
   apply to them as to every other site.

A site that restores or carries a standing states none of its own: a restored standing is
re-derived or verified by the consumer against the sealed record, and a carried one is the
input's. A refusal only admits or refuses.

The composition table declares the standing effect of each operation (`TRANSPORT` ...
`ATTRIBUTE`). `TableOperation::specification` dispatches every declaration by an exhaustive
match; `UnitTrail::record` and `carried_decision_standing` read the declared effect, and the
`declared_effect` operator replaces each declaration with each other effect.

Two sites that build or bind standing from parents cannot apply the rule to a claim:
`DrawsPlan::finish` is handed the source's identities, evidence and execution but not its
envelope, so it states only the bridged domains (all unknown); `compose_checked_world_points`
builds a checked arithmetic result that is not a claim, so it binds the parents' premises into
its proof identity and states no standing.

Generated by `scripts/standing_structure.py`; do not edit by hand.
"""


def render(table: list[dict]) -> str:
    lines = [RULE, "## Summary", "", "| class | sites |", "| --- | ---: |"]
    for kind in CLASS_ORDER:
        lines.append(f"| {kind} | {sum(1 for row in table if row['class'] == kind)} |")
    lines += [f"| total | {len(table)} |", "", "## Sites", ""]
    lines += [
        "| site | action | facets | class | route | drop | default | effect |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    ranked = sorted(table, key=lambda row: (CLASS_ORDER.index(row["class"]), row["id"]))
    for row in ranked:
        lines.append(
            f"| {row['id']} | {row['action']} | {row['facets']} | {row['class']} | {row['route']} "
            f"| {row['drop']} | {row['default']} | {row['effect']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    mode = argv[1] if len(argv) > 1 else "check"
    text = render(rows(REPO_ROOT))
    path = REPO_ROOT / OUTPUT
    if mode == "write":
        path.write_text(text, encoding="utf-8")
        return 0
    if mode == "check":
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            print(f"{OUTPUT} is not current; run `python3 scripts/standing_structure.py write`", file=sys.stderr)
            return 1
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
