#!/usr/bin/env python3
"""Generate the cross-family conformance rows from the public route table.

One row per route family. Each row lists the route ids of
assurance/support/capabilities/route_manifest.toml that the family owns, the representative
studies the facade conformance suite runs, and the test that discharges each
shared obligation. A route id absent from every row fails
crates/antecedent/tests/family_contract_conformance.rs.

    python3 scripts/generate_family_conformance.py            # rewrite the row table
    python3 scripts/generate_family_conformance.py --check    # fail when it is stale
"""

from __future__ import annotations

import sys

from _repo import REPO_ROOT, load_toml, read_text, write_text

MANIFEST = REPO_ROOT / "assurance/support/capabilities/route_manifest.toml"
ROWS = REPO_ROOT / "assurance/support/capabilities/family_conformance.toml"

OBLIGATIONS = {
    "uncertainty_ports": "uncertainty_is_published_through_typed_ports_or_refused_naming_the_next_attempt",
    "reuse": "reuse_invalidates_exactly_the_dependency_keys",
    "decision_demand": "a_decision_demand_is_satisfied_or_refused_by_carrier",
    "artifact_consumer": "a_saved_result_is_re_derived_by_an_independent_consumer",
    "plan_view": "the_plan_view_agrees_with_the_lowered_program",
    "refusal_next_attempt": "every_refusal_names_its_next_attempt",
}

# Manifest target -> route family (`RouteFamily::as_str`).
FAMILY_OF_TARGET = {
    "static_effect": [
        "AverageEffect",
        "ConditionalEffect",
        "InterventionalDistribution",
        "PathSpecificEffect",
        "Counterfactual",
        "NestedCounterfactualEffect",
    ],
    "static_response": [
        "AverageDerivative",
        "DirectionalDerivative",
        "Elasticity",
        "PointDerivative",
        "ResponseJacobian",
        "SemiElasticity",
        "InterventionResponse",
        "ResponseCurve",
        "DoseResponse",
    ],
    "structural": [
        "AnomalyAttribution",
        "ChangeAttribution",
        "MediationEffect",
        "Attribute",
        "MechanismChange",
        "UnitChange",
        "Simulate",
        "intrinsic_influence",
        "mechanism_selection",
    ],
    "temporal": [
        "PulseEffect",
        "SustainedEffect",
        "TemporalConditionalPulse",
        "TemporalConditionalSustained",
        "TemporalMediationEffect",
        "temporal_effect",
    ],
    "design_based": [
        "TransportQuery",
        "InterferenceQuery",
        "interference",
        "InterferenceExposureContrast",
        "survival",
        "Survival",
        "continuous_dose_policy",
        "randomized_effect",
        "RandomizedEffect",
        "policy_value",
        "PolicyValue",
        "PolicyProgramValue",
        "difference_in_differences",
        "longitudinal_regime",
        "LongitudinalRegime",
        "complier_effect",
        "local_polynomial_ratio",
        "SyntheticControl",
        "SequentialContrast",
        "HistoryMatch",
        "TemporalDesign",
        "IvBounds",
    ],
    "discovery": ["Discover"],
    "associational": ["Association"],
    "propagation_chain": ["ComposedQuantity", "MeasurementCorrectedFunctional"],
    "graph_posterior": [],
    "cyclic": [],
    "planning": [],
}

# Representative studies the facade suite runs per family. A study is built through the
# family's own public entry: a `Study` for most families, the cyclic family preparation, the
# experiment-planning compile and the propagation-chain compile for the others.
REPRESENTATIVES = {
    "static_effect": [
        "static_effect",
        "static_effect_doubly_robust",
        "static_effect_bayesian",
        "static_effect_class",
    ],
    "static_response": ["static_response"],
    "structural": ["structural_attribution"],
    "temporal": ["temporal_effect", "temporal_effect_class"],
    "design_based": ["randomized_design"],
    "discovery": ["discovery_search"],
    "graph_posterior": ["graph_posterior_effect"],
    "cyclic": ["cyclic_feedback_pair"],
    "planning": ["planning_cluster_power"],
    "propagation_chain": ["propagation_chain_five_stage"],
    "associational": [
        "association_static",
        "association_temporal",
        "association_static_bayesian",
        "association_temporal_bayesian",
    ],
}

ORDER = [
    "static_effect",
    "static_response",
    "structural",
    "temporal",
    "design_based",
    "discovery",
    "graph_posterior",
    "cyclic",
    "planning",
    "propagation_chain",
    "associational",
    "categorical_posterior_candidate",
    "graph_imputation",
    "joint_panel",
]

# Families that own no route in the public route table and have no representative study in the
# suite. Each states what the family does and what discharging the obligations needs. The suite
# requires the gap and the next step to be nonempty and no study to exist for the family.
GAPS = {
    "categorical_posterior_candidate": (
        "A bounded compiler-owned categorical posterior candidate: it retains the declared "
        "sampling design, per-row subject identities and the exact observed categorical source, "
        "fits a declared normal-inverse-gamma model per level, and exposes no posterior result, "
        "causal claim or decision carrier; its only interval is a measured inference that a "
        "covering coverage record supports. It is compiled through its own request, not a Study "
        "route, so the route table lists no route for it and the shared obligation suite runs "
        "no study for it.",
        "Compile a representative request through the candidate entry and discharge the six "
        "shared obligations on it, or record why the bounded candidate (no claim, no decision "
        "carrier) is outside each.",
    ),
    "graph_imputation": (
        "A bounded compiled graph-selection imputation composite: a mixture over the retained "
        "DAGs of one treatment-to-outcome contrast, each graph's own Bayesian g-computation "
        "operation sealed into the lowered program, executed and replayed through the single "
        "native implementation, with its interval reported only through the measured route when "
        "a current coverage record covers the execution. It is built through its own candidate "
        "entry, not a route-table row, so the route table lists no route for it and the shared "
        "obligation suite runs no study for it.",
        "Build a representative candidate through its entry and discharge the six shared "
        "obligations on it, or record why the bounded composite is outside each.",
    ),
    "joint_panel": (
        "The joint multi-channel panel response, its time-varying and multiply imputed forms, "
        "the program search and selection over it, the experiment update and the design-native "
        "joint functionals, each lowered to its own program and executed inside that program's "
        "dispatch. They are prepared through Study::prepare_joint_panel and their own compile "
        "entries, not route-table rows, so the route table lists no route for them and the "
        "shared obligation suite runs no study for them.",
        "Prepare a representative joint panel through Study::prepare_joint_panel and discharge "
        "the six shared obligations on it, or record why the family is outside each.",
    ),
}


def quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def array(items: list[str]) -> str:
    return "[" + ", ".join(quote(item) for item in items) + "]"


def render() -> str:
    routes = load_toml(MANIFEST)["route"]
    owner = {target: family for family, targets in FAMILY_OF_TARGET.items() for target in targets}
    unmapped = sorted({r["target"] for r in routes} - owner.keys())
    if unmapped:
        sys.exit(f"route targets with no family: {unmapped}; map them in FAMILY_OF_TARGET")
    by_family: dict[str, list[str]] = {family: [] for family in ORDER}
    if sorted(set(FAMILY_OF_TARGET) - set(ORDER)):
        sys.exit("a mapped family is missing from ORDER")
    for route in routes:
        by_family[owner[route["target"]]].append(route["id"])
    lines = [
        "# Cross-family contract conformance rows, one per route family.",
        "# Generated by scripts/generate_family_conformance.py from",
        "# assurance/support/capabilities/route_manifest.toml; do not edit by hand.",
        "#",
        "# `routes` lists every route id the family owns. A route id missing from every row",
        "# fails crates/antecedent/tests/family_contract_conformance.rs. A covered family names",
        "# the representative studies the suite runs and the test that discharges each shared",
        "# obligation on all of them.",
        "",
        "schema = 1",
    ]
    for family in ORDER:
        lines += ["", "[[family]]", f"id = {quote(family)}"]
        if family in GAPS:
            gap, next_step = GAPS[family]
            lines.append('status = "gap"')
            lines.append(f"gap = {quote(gap)}")
            lines.append(f"next_step = {quote(next_step)}")
            lines.append("routes = []")
            continue
        if family not in REPRESENTATIVES:
            sys.exit(f"family `{family}` has no representative study; add one to the suite")
        lines.append('status = "covered"')
        lines.append(f"representatives = {array(REPRESENTATIVES[family])}")
        for key, test in OBLIGATIONS.items():
            lines.append(f"{key} = {quote(test)}")
        lines.append(f"routes = {array(by_family[family])}")
    return "\n".join(lines) + "\n"


def main() -> int:
    text = render()
    if "--check" in sys.argv:
        if not ROWS.exists() or read_text(ROWS) != text:
            print("assurance/support/capabilities/family_conformance.toml is stale; run this script")
            return 1
        return 0
    write_text(ROWS, text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
