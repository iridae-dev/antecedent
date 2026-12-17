#!/usr/bin/env python3
"""Report how each standing site establishes standing, derived from the site's own code.

    python3 scripts/standing_structure.py report            # counts per class
    python3 scripts/standing_structure.py report local      # the sites of one class, with their law
    python3 scripts/standing_structure.py report --all      # every site

Nothing is written or kept: the report is a discovery aid for reviewing the sites that state
standing with logic of their own, and it records no verdict.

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
# Discovery aid only: a site that lives in the module that defines a shared law applies that law
# even when its own text names none of the law's functions (a method of the law's own type).
# These patterns name modules, never individual sites.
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

# Names whose facets are weakest by construction.
WEAKEST = re.compile(
    r"unavailable\(|\bUnknown\b|not_measured|NotMeasured|NotApplicable|Undeclared|MissingEvidence|"
    r"PointOnly|CalibrationView::default"
)
BRANCHES = re.compile(r"\b(?:if|match|while|for)\b")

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
    code = _stripped(body)
    if site["action"] == "restore":
        return "restoration", ROUTE["restoration"]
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

def summary(table: list[dict]) -> str:
    lines = [f"{kind:12} {sum(1 for row in table if row['class'] == kind):4}" for kind in CLASS_ORDER]
    return "\n".join([*lines, f"{'total':12} {len(table):4}"])


def listing(table: list[dict], kind: str | None) -> str:
    chosen = [row for row in table if kind is None or row["class"] == kind]
    ranked = sorted(chosen, key=lambda row: (CLASS_ORDER.index(row["class"]), row["id"]))
    return "\n".join(
        f"{row['class']:12} {row['id']} [{row['action']}; {row['facets']}] {row['route']} "
        f"(drop {row['drop']}, default {row['default']}, effect {row['effect']})"
        for row in ranked
    )


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] != "report":
        print(__doc__)
        return 2
    table = rows(REPO_ROOT)
    argument = argv[2] if len(argv) > 2 else None
    if argument is None:
        print(summary(table))
    elif argument == "--all":
        print(listing(table, None))
    elif argument in CLASS_ORDER:
        print(listing(table, argument))
    else:
        print(f"unknown class {argument!r}; one of {', '.join(CLASS_ORDER)} or --all", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
