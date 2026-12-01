#!/usr/bin/env python3
"""Write the supported rows of the generated cell blocks of assurance/support/support_cells.toml.

One generator, one family table. Every block is a run of `[[cell]]` rows of one shape: a
query, graph class, structure source, inference mode and validation, one estimator, one
fixture, one evidence test file and one assertion per row, the limitation text of the cell and the
calibration lines of `support_calibration`. A family differs only in the axes it spans and the
text it states. The blocks and their families:

  functional_graph_posterior   path-specific effect, interventional distribution and mediation over
                               a graph posterior of Dag, ADMG, temporal-ADMG, CPDAG and PAG atoms
  path_specific_mixed          the path-specific effect on a supplied or accepted ADMG, TemporalAdmg,
                               CPDAG and PAG
  distribution_classes         the interventional distribution on a supplied or accepted CPDAG and PAG
  mediation_mixed              the mediation decomposition on those mixed graphs and classes
  distribution_validation      cheap and full validation of an interventional distribution
  window_contrasts, window_contrast_posterior, window_mediation, window_mediation_posterior,
  window_mediation_pag         the cells that read the unrolled window of a stationary template

Each block sits between marker comments in the file and is rewritten in place, so the script is
idempotent:

    python3 scripts/generate_support_cell_blocks.py          # rewrite the blocks
    python3 scripts/generate_support_cell_blocks.py --check  # fail if a block is stale

SPDX-License-Identifier: MIT OR Apache-2.0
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
import sys
from pathlib import Path

from support_calibration import calibration_lines

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = ROOT / "assurance" / "support" / "support_cells.toml"
SELF = "scripts/generate_support_cell_blocks.py"

STRUCTURES = ("explicit", "accepted")
INFERENCES = ("Frequentist", "Bayesian")


def cell_row(
    query: str,
    klass: str,
    structure: str,
    inference: str,
    validation: str,
    estimator: str,
    fixture: str,
    test_file: str,
    assertion: str,
    checked_assertion: str,
    limitations: str,
) -> str:
    """One supported `[[cell]]` row: the shape every family shares."""
    cell = {
        "query": query,
        "graph_class": klass,
        "structure": structure,
        "inference": inference,
        "validation": validation,
        "estimators": [estimator],
    }
    return (
        "[[cell]]\n"
        f'query = "{query}"\n'
        f'graph_class = "{klass}"\n'
        f'structure = "{structure}"\n'
        f'inference = "{inference}"\n'
        f'validation = "{validation}"\n'
        f'estimators = ["{estimator}"]\n'
        "staged = true\n"
        'evidence_kind = "internal_known_truth"\n'
        f'known_truth_fixture = "{fixture}"\n'
        f'evidence_test = "{test_file}"\n'
        f'evidence_assertion = "{assertion}"\n'
        "checked_execution = [\n"
        f'  {{ estimator = "{estimator}", test = "{test_file}", assertion = "{checked_assertion}" }},\n'
        "]\n"
        f'limitations = "{limitations}"\n'
        + calibration_lines(cell)
    )


# --- functional cells over a graph posterior ---
GP_FIXTURE = "assurance/verification/conformance/estimate/functional_graph_posterior_mixtures"
GP_TEST = "crates/antecedent/tests/functional_graph_posterior_mixture_truth.rs"

GP_CLASSES = ("Dag", "Admg", "TemporalAdmg", "Cpdag", "Pag")
GP_VALIDATIONS = ("none", "cheap", "full")

# family -> (query, test stem, what the query is, the fixture's mixtures)
GP_FAMILIES = {
    "PathSpecificEffect": (
        "path_specific",
        "A path-restricted natural effect (the effect of the treatment on the outcome through one "
        "selected mediator node)",
        "The fixture's atoms are the Markovian DAG that generated the table (edge g-formula, "
        "0.15625), the DAG whose sibling parent of the treatment is adjusted (0.1875), a DAG with "
        "no directed path through the selected child and an ADMG whose latent common cause of the "
        "selected and the complementary child is a recanting district (both unidentified mass); a "
        "CPDAG atom whose completions disagree publishes the mean of its identified completions "
        "with its identified set; a PAG with every edge visible beside one whose treatment edges "
        "are invisible carries the whole conditional value.",
    ),
    "InterventionalDistribution": (
        "distribution",
        "An interventional distribution P(Y | do(T = 1)) of a binary outcome",
        "The fixture's atoms are the DAG whose treatment-mediator edge is forward (sum over the "
        "mediator of P(x | t) P(y | t, x), P(Y = 1) = 0.6875), the DAG whose mediator is a "
        "sibling parent of the treatment (adjusted, 0.625), an ADMG whose front-door structure "
        "reads the front-door functional, a CPDAG whose completions disagree (mean 0.65625 with "
        "the identified set) and a PAG with every edge visible beside one whose treatment edges "
        "are invisible (unidentified mass). The mixture is the posterior-weighted mean "
        "probability of each outcome level.",
    ),
    "MediationEffect": (
        "mediation",
        "A mediation decomposition into the total, natural direct and pure natural indirect "
        "effect",
        "The fixture's atoms are, on a table with a covariate that confounds treatment, mediator "
        "and outcome, the graph that adjusts the covariate (total 0.15625, natural direct "
        "0.15625, pure natural indirect 0.0625), the graph that omits it (unadjusted 0.2656, "
        "0.2503, 0.1091) and a graph in which a descendant of the treatment confounds mediator "
        "and outcome (unidentified mass); the Dag atoms read the linear table whose parent "
        "regressions are solved exactly (direct 1, indirect 6 against a confounder-omitted "
        "direct 1.5); a PAG with every edge visible beside one with invisible treatment edges "
        "carries the whole conditional value. Each component is mixed over the atoms that "
        "identify it, never total minus direct.",
    ),
}


def gp_estimator(query: str, klass: str) -> str:
    if query == "InterventionalDistribution":
        return "functional.distribution"
    if query == "MediationEffect" and klass == "Dag":
        return "mediation.linear"
    return "functional.effect"


def gp_limitations(query: str, klass: str, inference: str, validation: str) -> str:
    _, what, atoms = GP_FAMILIES[query]
    inference_text = (
        "Frequentist: each atom is evaluated by its own plug-in, with the row bootstrap of the "
        "whole procedure for uncertainty when replicates are requested."
        if inference == "Frequentist"
        else "Bayesian: the atoms run in one context and their draws are pooled draw by draw; "
        "the posterior mean is checked within the fixture's declared band."
    )
    validation_text = (
        "Cheap and full validation stay refused on the none cell. "
        if validation == "none"
        else f"Validation {validation} runs each atom's own refuter suite against that atom's "
        "own estimate and mixes the reports of each refuter by posterior weight; a mixed verdict "
        "passes only if every contributing atom passes (checked against the verdicts the same "
        "refuters give when each atom runs alone), and a refuter that ran on only part of the "
        "mass says so (refute.envelope.partial_coverage). The permutation placebos are compared "
        "for presence only, because each context draws its own permutation. The verdicts are "
        "checks, not a calibration claim. "
    )
    return (
        f"{what} over a graph posterior of {klass} atoms, unconditional finite-discrete table "
        f"(a linear table for the Dag mediation atoms), validation {validation}. Every atom is "
        "answered by the executor the query has on a supplied structure of the atom's kind and "
        "the atoms mix by posterior probability: the value is the posterior-weighted mean over "
        "the atoms that identify and evaluate it; an atom the identifier refuses is unidentified "
        "posterior mass and is not redistributed, stated in the result, which resolves its "
        "status to graph-dependent. " + atoms + " " + inference_text + " The mixture equals the "
        "hand-weighted mean of each atom's identified functional evaluated in exact rational "
        "arithmetic from the table (assurance/verification/conformance/estimate/functional_graph_posterior_mixtures; "
        "the count tables are those of the single-graph fixtures, whose generators enumerate the "
        "structural noise cells). " + validation_text + "The components of a mediation are mixed one by one and no estimate.mediation.joint is disclosed over a graph posterior. A graph posterior atom cannot hold a "
        "bow (a directed and a bidirected edge on one pair); such an atom is refused when the "
        "posterior is built. No sampling interval is claimed to cover; no coverage record "
        "measures this construction."
    )



# --- functional cells on supplied mixed graphs and classes ---
PATH_FIXTURE = "assurance/verification/conformance/estimate/path_specific_mixed_graphs"
PATH_TEST = "crates/antecedent/tests/path_specific_mixed_graph_route_evidence.rs"

# graph class -> (test stem, what the graph is, the identification the fixture case exercises)
PATH_CLASSES = {
    "Admg": (
        "admg",
        "a supplied ADMG",
        "The fixture case is T -> A, T -> B, A -> Y, B -> Y with a latent common cause of A and Y "
        "(A <-> Y): the selected child shares a district with the outcome, so the path-specific "
        "identifier reads the district formula, not the total-effect or adjustment functional "
        "(truth 0.125 against a total effect of 0.25).",
    ),
    "TemporalAdmg": (
        "temporal_admg",
        "the contemporaneous projection of a supplied TemporalAdmg",
        "The projection keeps the static ADMG functional, so the cell reads the same fixture case "
        "as the static ADMG (truth 0.125 against a total effect of 0.25).",
    ),
    "Cpdag": (
        "cpdag",
        "a supplied CPDAG",
        "The fixture case is the Markovian graph with every edge compelled, so the class has one "
        "completion and the effect is that completion's edge g-formula (truth 0.15625 against a "
        "total effect of 0.375). A class whose completions disagree publishes the enumeration-"
        "weighted mean with the identified set over the identified completions, and a completion "
        "with no directed path through the selected child is unidentified mass; the fixture's "
        "collider class pins the set [0.15625, 0.1875] with one third unidentified mass.",
    ),
    "Pag": (
        "pag",
        "a supplied PAG",
        "The fixture case is the Markovian graph with every mark decided and every edge out of the "
        "treatment and into the outcome visible, so every ADMG sharing the m-separation model of "
        "its MAG completion yields one functional and the effect is a point (truth 0.15625 against "
        "a total effect of 0.375). A PAG whose candidates disagree publishes the identified set and "
        "a single refused candidate refuses the effect.",
    ),
}

DIST_FIXTURE = "assurance/verification/conformance/estimate/interventional_distribution_classes"
DIST_TEST = "crates/antecedent/tests/interventional_distribution_class_route_evidence.rs"

DIST_CLASSES = {
    "Cpdag": (
        "cpdag",
        "a supplied or accepted CPDAG",
        "The fixture case is the Markovian graph with every edge compelled, so the class has one "
        "completion and the distribution is a point (P(Y=1 | do(T=1)) = 0.6875). A class whose "
        "completions disagree leaves the distribution partially identified and publishes, atom by "
        "atom, the lowest and highest probability over the identified completions with the "
        "enumeration-weighted mean beside them (estimate.distribution.class_envelope; the "
        "fixture's two-completion class pins [0.625, 0.6875] for the atom Y=1 and mean 0.65625), "
        "never a probability over completions; a completion the algorithm refuses is "
        "unidentified mass.",
    ),
    "Pag": (
        "pag",
        "a supplied or accepted PAG",
        "The fixture case is the Markovian graph with every mark decided and visible, so every "
        "ADMG sharing the m-separation model of its MAG completion yields one functional and the "
        "distribution is a point (P(Y=1 | do(T=1)) = 0.6875). A PAG whose candidates disagree "
        "publishes the per-atom envelope, and one refused candidate refuses the distribution, "
        "since no functional is then correct for every model the PAG represents.",
    ),
}


MED_FIXTURE = "assurance/verification/conformance/estimate/mediation_mixed_graphs"
MED_TEST = "crates/antecedent/tests/mediation_mixed_graph_route_evidence.rs"

MED_CLASSES = {
    "Admg": (
        "admg",
        "a supplied or accepted ADMG",
        "The fixture case is a covariate W with a latent common cause of W and the outcome "
        "(W <-> Y), W -> T, W -> M, T -> M, T -> Y, M -> Y: total 0.15625, natural direct "
        "0.15625, pure natural indirect 0.0625. A frequentist bootstrap replicate evaluates the "
        "three components at one resampled table and estimate.mediation.joint discloses the "
        "paired draws (means checked against the enumerated components).",
    ),
    "TemporalAdmg": (
        "temporal_admg",
        "the contemporaneous projection of a supplied or accepted TemporalAdmg",
        "The projection keeps the static ADMG decomposition, so the cell reads the same fixture "
        "case as the static ADMG (total 0.15625, natural direct 0.15625, pure natural indirect "
        "0.0625) and discloses the same paired joint.",
    ),
    "Cpdag": (
        "cpdag",
        "a supplied or accepted CPDAG",
        "The fixture case is the Markovian graph C -> T, W -> M, T -> M, T -> Y, M -> Y with every "
        "edge compelled, so the class has one completion (total 0.25, natural direct 0.15625, "
        "pure natural indirect 0.1875). Each component is the class result of the path-specific "
        "executor; the frequentist components are resampled separately and no joint is "
        "disclosed, while the Bayesian-bootstrap draws are paired and estimate.mediation.joint "
        "discloses them.",
    ),
    "Pag": (
        "pag",
        "a supplied or accepted PAG",
        "The fixture case is the same Markovian graph with every mark decided and visible, so "
        "every ADMG sharing the m-separation model of its MAG completion yields one functional "
        "per component (total 0.25, natural direct 0.15625, pure natural indirect 0.1875). Each "
        "component is the class result of the path-specific executor; the Bayesian cell publishes the "
        "components' posterior means without draws, and no estimate.mediation.joint is disclosed "
        "over a PAG.",
    ),
}


def med_validation_text(validation: str) -> str:
    if validation == "none":
        return "Cheap and full validation stay refused on the none cell. "
    return (
        f"Validation {validation} runs the mediation-native suite (sequential-ignorability "
        "sensitivity, a mediator placebo, and subset stability of the three components "
        + ("and, under full, further stability refits " if validation == "full" else "")
        + "refitted together). On the exact-law table scaled to 40 times the rows the mediator "
        "placebo leaves the total effect in the total and direct components and removes the "
        "indirect one, and every subset refit returns its enumerated component, each within 0.03 "
        "with every verdict passing; the sensitivity grid is a diagnostic the reference does not "
        "assert (its statistic has no independent closed form here), and the verdicts are checks, "
        "not a calibration claim. "
    )


def med_limitations(klass: str, inference: str, validation: str = "none") -> str:
    _, what, case = MED_CLASSES[klass]
    return (
        "Mediation decomposition of one treatment on one outcome through the declared mediators, "
        f"on {what}, validation none, unconditional finite-discrete table: the total, natural "
        "direct and pure natural indirect effect E[Y(a0, M(a1))] - E[Y(a0)], each identified by "
        f"the path-specific identifier and evaluated by the finite-discrete plug-in. {case} "
        f"{mixed_inference_text(inference)} The components equal the exact enumerated truths of the "
        "generating structural model on the retained exact-law table (assurance/verification/conformance/estimate/"
        "mediation_mixed_graphs; the independent generator evaluates the outcome equation under "
        "each treatment and mediator-treatment argument, not a mediation formula); the pure "
        "indirect effect is never total minus direct, and a mediator-outcome confounder the graph "
        "states is refused as not identified. "
        + med_validation_text(validation)
        + "Graph-posterior structures and conditional queries stay refused. No sampling "
        "interval is claimed to cover; no coverage record measures this construction."
    )


def mixed_validation_text(validation: str) -> str:
    if validation == "none":
        return "Cheap and full validation stay refused on the none cell. "
    suite = (
        "placebo treatment, subset stability and the sensitivity grid"
        if validation == "cheap"
        else "placebo treatment, placebo outcome, subset stability, bootstrap stability of the "
        "whole procedure and the sensitivity grid"
    )
    return (
        f"Validation {validation} refits the compiled program on perturbed copies of the table "
        f"({suite}; the Bayesian cell runs the prior sensitivity in place of the stability "
        "refuters). On the exact-law table scaled to 40 times the rows the placebos give the "
        "null value 0 and the stability refuters give the enumerated effect, each within 0.02, "
        "and every verdict passes; the sensitivity grid is a diagnostic the reference does not "
        "assert, and the verdicts are checks, not a calibration claim. A resample that empties a "
        "cell the functional reads has that refuter refused with its reason. "
    )


def path_limitations(klass: str, inference: str, validation: str = "none") -> str:
    _, what, case = PATH_CLASSES[klass]
    return (
        "Natural path-restricted effect of one treatment on one outcome through a selected set of "
        f"mediator nodes, on {what}, validation none, unconditional finite-discrete table. {case} "
        f"{mixed_inference_text(inference)} The effect equals the exact enumerated cross-world truth "
        "of the generating structural model on the retained exact-law table (assurance/verification/conformance/"
        "estimate/path_specific_mixed_graphs; the independent generator evaluates the structural "
        "equations under the cross-world assignment, not an identification formula), and a latent "
        "common cause of the selected and the complementary child is refused as a recanting "
        "district. " + mixed_validation_text(validation) + "Graph-posterior structures and conditional "
        "queries stay refused. No sampling interval is claimed to cover; no coverage record measures this "
        "construction."
    )


def dist_limitations(klass: str, inference: str, validation: str = "none") -> str:
    _, what, case = DIST_CLASSES[klass]
    return (
        f"Unconditional finite-discrete interventional distribution on {what}, validation none. "
        f"{case} {mixed_inference_text(inference)} The probabilities equal the exact enumerated "
        "interventional law of the generating structural model on the retained exact-law table "
        "(assurance/verification/conformance/estimate/interventional_distribution_classes; the independent generator "
        "evaluates the outcome equation under the intervention, not an identification formula). "
        "Cheap and full validation are their own cells; conditional queries (IDC) and graph-posterior "
        "structures stay refused. No sampling interval is claimed to cover; no coverage record measures this "
        "construction."
    )


def mixed_inference_text(inference: str) -> str:
    if inference == "Frequentist":
        return (
            "Frequentist: the identified functional is evaluated by the finite-discrete plug-in, "
            "with a bootstrap of the rows for uncertainty when replicates are requested."
        )
    return (
        "Bayesian: the posterior is the Dirichlet row posterior of the same functional; the "
        "posterior mean is checked within the fixture's declared band."
    )



# --- cheap and full validation of an interventional distribution ---
DV_TEST = "crates/antecedent/tests/distribution_validation_route_evidence.rs"
DV_VALIDATIONS = ("cheap", "full")
DV_FRONT_DOOR = "assurance/verification/conformance/estimate/admg_frontdoor_distribution"
DV_CLASSES = "assurance/verification/conformance/estimate/interventional_distribution_classes"

# graph class -> (test stem, fixture, what the graph is, what the fixture case exercises)
DV_GRAPHS = {
    "Admg": (
        "admg",
        DV_FRONT_DOOR,
        "a supplied or accepted ADMG",
        "The fixture case is the front-door graph T -> M -> Y with a latent common cause of T and "
        "Y (T <-> Y): P(Y=1 | do(T=1)) = 0.625, from the SCM, not from the front-door formula.",
    ),
    "TemporalAdmg": (
        "temporal_admg",
        DV_FRONT_DOOR,
        "the contemporaneous projection of a supplied or accepted TemporalAdmg",
        "The projection keeps the static ADMG functional, so the cell reads the same front-door "
        "case (P(Y=1 | do(T=1)) = 0.625).",
    ),
    "Cpdag": (
        "cpdag",
        DV_CLASSES,
        "a supplied or accepted CPDAG",
        "The fixture case is the Markovian graph with every edge compelled, so the class has one "
        "completion and the distribution is a point (P(Y=1 | do(T=1)) = 0.6875).",
    ),
    "Pag": (
        "pag",
        DV_CLASSES,
        "a supplied or accepted PAG",
        "The fixture case is the Markovian graph with every mark decided and visible, so every "
        "ADMG sharing the m-separation model of its MAG completion yields one functional and the "
        "distribution is a point (P(Y=1 | do(T=1)) = 0.6875).",
    ),
}


def dv_inference_text(inference: str) -> str:
    if inference == "Frequentist":
        return "Frequentist: the identified functional is evaluated by the finite-discrete plug-in. "
    return (
        "Bayesian: the posterior is the Dirichlet row posterior of the same functional and its "
        "mean is checked within a 0.02 band. "
    )


def dv_validation_text(validation: str) -> str:
    suite = (
        "the distribution placebo and subset stability"
        if validation == "cheap"
        else "the distribution placebo, subset stability and bootstrap stability"
    )
    return (
        f"Validation {validation} refits the compiled program on perturbed copies of the table "
        f"({suite}; the Bayesian cell runs the prior sensitivity in place of the stability "
        "refuters), each a joint statistic over the vector of atom probabilities. The atoms are "
        "levels of a law, so the treatment-keyed null refuters do not apply. On the exact-law "
        "table scaled to several times the rows the distribution placebo gives the observed marginal "
        "share of the outcome counted from the rows, and every stability refit stays at the "
        "enumerated law, each within 0.02 with every verdict passing; the verdicts are checks, "
        "not a calibration claim. A resample that empties a cell the functional reads has that "
        "refuter refused with its reason, and a high-leverage twelve-row table is flagged or "
        "named in that diagnostic. "
    )


def dv_limitations(klass: str, inference: str, validation: str) -> str:
    _, _, what, case = DV_GRAPHS[klass]
    return (
        f"Unconditional finite-discrete interventional distribution on {what}, validation "
        f"{validation}. {case} {dv_inference_text(inference)}{dv_validation_text(validation)}"
        "Conditional queries (IDC) and graph-posterior structures stay refused. No sampling "
        "interval is claimed to cover; no coverage record measures this construction."
    )



# --- the unrolled window of a stationary template ---
TW_FIXTURE = "assurance/verification/conformance/estimate/temporal_window_truth"
TW_TEST = "crates/antecedent/tests/temporal_window_route_evidence.rs"
TW_ESTIMATOR = "functional.effect"

ALL_VALIDATIONS = ("none", "cheap", "full")
CONTRAST_QUERIES = (
    "PulseEffect",
    "SustainedEffect",
    "TemporalConditionalPulse",
    "TemporalConditionalSustained",
)

CONTRAST_TEXT = {
    "PulseEffect": (
        "a pulse of the treatment at the first treated period read at the next period",
        "pulse 1/8",
    ),
    "SustainedEffect": (
        "the treatment held at the first treated period and the one after it, read at the "
        "second",
        "sustained 3/8",
    ),
    "TemporalConditionalPulse": (
        "a pulse of the treatment contrasted within the levels of a modifier read at the first "
        "treated period and averaged over the modifier",
        "conditional pulse 1/8",
    ),
    "TemporalConditionalSustained": (
        "the held treatment contrasted within the levels of a modifier read at the first treated "
        "period and averaged over the modifier",
        "conditional sustained 3/8",
    ),
}

# What each inference does with the same functional.
TW_INFERENCE_TEXT = {
    "Frequentist": (
        "Frequentist: the identified functional is evaluated by the finite-discrete plug-in on "
        "the lag-aligned window table, with circular blocks of consecutive windows (never shorter "
        "than the window) for uncertainty when replicates are requested."
    ),
    "Bayesian": (
        "Bayesian: one Dirichlet weight is shared by each block of consecutive windows and the "
        "posterior mean is checked within the fixture's declared band."
    ),
}

CONTRAST_VALIDATION = (
    "Cheap validation refits the plug-in on a random contiguous stretch of 80% of the windows "
    "and on windows whose treatment columns are rotated together by whole windows; full adds a "
    "50% stretch and a split-half stationarity test. On the exact-law series the stretch refits "
    "return the contrast within 0.1, the rotated treatment gives a contrast within 0.1 of zero "
    "and each half carries the enumerated contrast; on the series whose treatment is reversed "
    "halfway (each half the exact law of its own process, contrasts negated) the split-half "
    "check fails with p below 0.01 while the pooled contrast cancels. The verdicts of the clean "
    "series are not asserted: the stretch, placebo and split-half p-values are diagnostics at "
    "a 5% level, not a calibration claim."
)

MEDIATION_VALIDATION = (
    "Cheap and full validation run the mediation-native suite on the window table. On the "
    "exact-law series the mediator rotated by whole windows keeps the total effect and removes "
    "the indirect one (within 0.05) and every subset refit returns the enumerated component "
    "(within 0.05); on a TemporalPag the placebo reports of every member of the identified set "
    "bracket the enumerated indirect effect on the clean series and report zero before and after "
    "rotation on a series whose mediator is detached from the outcome; the sensitivity grid is a diagnostic the reference does not assert, and the "
    "verdicts are checks, not a calibration claim."
)


def tw_validation_text(validation: str, family: str) -> str:
    if validation == "none":
        return "Cheap and full validation are separate cells. "
    suite = CONTRAST_VALIDATION if family == "contrast" else MEDIATION_VALIDATION
    return f"Validation {validation}: " + suite + " "


def contrast_limitations(query: str, structure: str, inference: str, validation: str) -> str:
    what, value = CONTRAST_TEXT[query]
    posterior = structure == "graph_posterior"
    source = (
        "a graph posterior of lagged TemporalAdmg atoms, each atom identified on the unrolled "
        "window of its own template and mixed by posterior weight"
        if posterior
        else "a supplied or accepted TemporalAdmg"
    )
    mixture = (
        "The fixture posterior has three atoms: the generating template (weight 0.5, the "
        "enumerated value), a template without the treatment edge (weight 0.3, exactly zero) "
        "and a bow-arc template (weight 0.2, a hedge, unidentified mass): the mixture is the "
        "posterior-weighted mean over the identified atoms, 0.625 of the enumerated value, the "
        "unidentified mass is 0.2 and the status resolves to graph-dependent. "
        if posterior
        else "The fixture also reads a template that declares a latent cause of the "
        "covariate and the outcome, which the district formula identifies to the same value. "
    )
    return (
        f"Contrast of {what}, on {source}, unconditional on any variable but the modifier, "
        f"finite-discrete series. The window holds three periods (the history, the treated "
        f"period and the outcome period) and is identified by the complete ID algorithm "
        f"(IDC for a conditional contrast). The enumerated truth of the fixture is {value}. "
        f"{TW_INFERENCE_TEXT[inference]} {mixture}"
        "The contrast equals the exact enumerated truth of the generating structural model on "
        "a series whose consecutive windows have exactly the law of the process "
        "(assurance/verification/conformance/estimate/temporal_window_truth; the independent generator evaluates the "
        "structural equations under the intervention on every noise cell, not an "
        "identification formula). A window that holds a hedge is refused with the next "
        "attempts, and a modifier a treated period can reach is refused. "
        + tw_validation_text(validation, "contrast")
        + "Contemporaneous atoms and multiple outcome horizons are refused. No sampling "
        "interval is claimed to cover; no coverage record measures this construction."
    )


def mediation_limitations(
    structure: str, inference: str, validation: str, klass: str
) -> str:
    if klass == "TemporalPag":
        source = (
            "a graph posterior of TemporalPag atoms"
            if structure == "graph_posterior"
            else "a supplied or accepted TemporalPag"
        )
        reading = (
            "each stationary MAG completion of the template is unfolded one template lag "
            "further back than the window, marginalized onto it by the inducing-path rule and "
            "read through the ADMGs that share its MAG; the contrast is reported only when "
            "every candidate identifies it, as a point when the candidates yield one functional "
            "and as the identified set over the distinct functionals otherwise. The fixture "
            "checks that the enumerated total, natural direct and pure natural indirect effects "
            "lie in the published identified set (or equal the point). "
        )
        extra = (
            "The fixture posterior has two atoms: the template with a parent of the treatment "
            "(weight 0.7) and the template with none, whose edges are invisible and whose "
            "mediation is not identified (weight 0.3, unidentified mass); the status resolves "
            "to graph-dependent. "
            if structure == "graph_posterior"
            else "A treatment with only invisible edges is refused as not identified. "
        )
    else:
        source = (
            "a graph posterior of lagged TemporalAdmg atoms, each atom identified on the "
            "unrolled window of its own template and mixed by posterior weight"
            if structure == "graph_posterior"
            else "a supplied or accepted TemporalAdmg"
        )
        reading = (
            "the path-specific identifier decides the total, natural direct and pure natural "
            "indirect effects on the unrolled window ADMG (the edge g-formula, or the district "
            "formula with the recanting-district criterion). "
        )
        extra = (
            "The fixture posterior has three atoms: the generating template (weight 0.5), a "
            "template whose mediator does not reach the outcome (weight 0.3, no path runs "
            "through the mediator, so the indirect effect is not identified there: unidentified "
            "mass) and a template with a latent cause of the mediator and the outcome one period "
            "earlier (weight 0.2, identified by the district formula to the same value): the "
            "indirect effect is the posterior-weighted mean over the identified atoms, the "
            "unidentified mass is 0.3 and the status resolves to graph-dependent. "
            if structure == "graph_posterior"
            else "A latent common cause of the mediator and the outcome in the same period "
            "is refused as not identified. "
        )
    return (
        f"Natural mediation of one treatment on one outcome at the pulse period through the "
        f"declared mediator, on {source}, finite-discrete series: {reading}"
        "The treatment is the pulse period's coordinate, the outcome the horizon period's "
        "coordinate and the mediators the declared variable at every period between them. "
        f"{TW_INFERENCE_TEXT[inference]} {extra}"
        "The total effect 5/16, the natural direct effect 5/16 and the pure natural indirect "
        "effect 1/8 equal the exact enumerated truths of the generating structural model on a "
        "series whose consecutive windows have exactly the law of the process "
        "(assurance/verification/conformance/estimate/temporal_window_truth; the independent generator evaluates the "
        "outcome equation under each treatment and mediator-treatment argument, not a "
        "mediation formula); the pure indirect effect is never total minus direct. "
        + tw_validation_text(validation, "mediation")
        + "One outcome horizon per study. No sampling interval is claimed to cover; no "
        "coverage record measures this construction."
    )


# --- the rows of each family ---------------------------------------------------------------


def gp_rows() -> str:
    out: list[str] = []
    for query, (stem, _, _) in GP_FAMILIES.items():
        checked_stem = "interventional_distribution" if stem == "distribution" else stem
        checked = f"{checked_stem}_graph_posterior_executes_from_the_retained_plan_without_the_builder"
        evidence = {
            "path_specific": "path_specific_graph_posterior_is_the_weighted_mean_of_the_atoms_identified_functionals_under_every_suite",
            "distribution": "interventional_distribution_graph_posterior_is_the_weighted_mean_of_the_atoms_identified_laws_under_every_suite",
            "mediation": "mediation_graph_posterior_is_the_weighted_mean_of_the_atoms_components_under_every_suite",
        }[stem]
        for klass in GP_CLASSES:
            for inference in INFERENCES:
                for validation in GP_VALIDATIONS:
                    out.append(
                        cell_row(
                            query,
                            klass,
                            "graph_posterior",
                            inference,
                            validation,
                            gp_estimator(query, klass),
                            GP_FIXTURE,
                            GP_TEST,
                            evidence,
                            checked,
                            gp_limitations(query, klass, inference, validation),
                        )
                    )
    return "\n".join(out)


def mixed_rows(
    query: str,
    classes: dict,
    fixture: str,
    test_file: str,
    estimator: str,
    stem: str,
    limitations,
    validations: tuple[str, ...] = ("none",),
) -> str:
    out: list[str] = []
    for klass in classes:
        short = classes[klass][0]
        for structure in STRUCTURES:
            for inference, validation in [(i, v) for i in INFERENCES for v in validations]:
                test = f"{stem}_{short}_{structure}_{inference.lower()}_{validation}"
                out.append(
                    cell_row(
                        query,
                        klass,
                        structure,
                        inference,
                        validation,
                        estimator,
                        fixture,
                        test_file,
                        test,
                        test,
                        limitations(klass, inference, validation),
                    )
                )
    return "\n".join(out)


def dv_rows() -> str:
    out: list[str] = []
    for klass, (short, fixture, _, _) in DV_GRAPHS.items():
        for structure in STRUCTURES:
            for inference in INFERENCES:
                for validation in DV_VALIDATIONS:
                    test = f"distribution_{short}_{structure}_{inference.lower()}_{validation}"
                    out.append(
                        cell_row(
                            "InterventionalDistribution",
                            klass,
                            structure,
                            inference,
                            validation,
                            "functional.distribution",
                            fixture,
                            DV_TEST,
                            test,
                            test,
                            dv_limitations(klass, inference, validation),
                        )
                    )
    return "\n".join(out)


def tw_block(queries, klass, structures, validations, assertions, checked, limitations) -> str:
    out = []
    for query in queries:
        for structure in structures:
            for inference in INFERENCES:
                for validation in validations:
                    out.append(
                        cell_row(
                            query,
                            klass,
                            structure,
                            inference,
                            validation,
                            TW_ESTIMATOR,
                            TW_FIXTURE,
                            TW_TEST,
                            assertions[validation == "none"],
                            checked,
                            limitations(query, structure, inference, validation),
                        )
                    )
    return "\n".join(out)


def window_contrasts() -> str:
    return tw_block(
        CONTRAST_QUERIES,
        "TemporalAdmg",
        ("explicit", "accepted"),
        ALL_VALIDATIONS,
        (
            "temporal_admg_window_validation_reports_the_known_refits_and_detects_a_planted_break",
            "temporal_admg_window_contrasts_match_the_enumerated_truth_on_both_inferences",
        ),
        "temporal_admg_window_contrasts_run_from_the_retained_plan_without_the_builder",
        contrast_limitations,
    )


def window_contrast_posterior() -> str:
    return tw_block(
        CONTRAST_QUERIES,
        "TemporalAdmg",
        ("graph_posterior",),
        ALL_VALIDATIONS,
        (
            "temporal_admg_window_posterior_validation_mixes_the_per_atom_window_suite",
            "temporal_admg_window_posterior_mixes_by_posterior_weight_and_accounts_for_unidentified_mass",
        ),
        "temporal_admg_window_posterior_runs_from_the_retained_plan_without_the_builder",
        contrast_limitations,
    )


def window_mediation() -> str:
    return tw_block(
        ("TemporalMediationEffect",),
        "TemporalAdmg",
        ("explicit", "accepted"),
        ALL_VALIDATIONS,
        (
            "temporal_admg_window_mediation_validation_runs_the_mediation_suite_on_the_window_table",
            "temporal_admg_window_mediation_matches_the_enumerated_decomposition_on_both_inferences",
        ),
        "temporal_admg_window_mediation_runs_from_the_retained_plan_without_the_builder",
        lambda _query, structure, inference, validation: mediation_limitations(
            structure, inference, validation, "TemporalAdmg"
        ),
    )


def window_mediation_posterior() -> str:
    return tw_block(
        ("TemporalMediationEffect",),
        "TemporalAdmg",
        ("graph_posterior",),
        ALL_VALIDATIONS,
        (
            "temporal_admg_window_mediation_posterior_validation_mixes_the_per_atom_reports",
            "temporal_admg_window_mediation_posterior_mixes_each_component_over_the_atoms_that_identify_it",
        ),
        "temporal_admg_window_mediation_posterior_mixes_each_component_over_the_atoms_that_identify_it",
        lambda _query, structure, inference, validation: mediation_limitations(
            structure, inference, validation, "TemporalAdmg"
        ),
    )


def window_mediation_pag() -> str:
    validation = "temporal_pag_window_mediation_validation_runs_the_mediation_suite_on_every_member"

    def text(_query, structure, inference, validation_axis):
        return mediation_limitations(structure, inference, validation_axis, "TemporalPag")

    explicit = tw_block(
        ("TemporalMediationEffect",),
        "TemporalPag",
        ("explicit", "accepted"),
        ALL_VALIDATIONS,
        (
            validation,
            "temporal_pag_window_mediation_brackets_the_enumerated_decomposition_on_both_inferences",
        ),
        "temporal_pag_window_mediation_runs_from_the_retained_plan_without_the_builder",
        text,
    )
    posterior = tw_block(
        ("TemporalMediationEffect",),
        "TemporalPag",
        ("graph_posterior",),
        ALL_VALIDATIONS,
        (
            validation,
            "temporal_pag_window_mediation_posterior_accounts_for_the_atom_it_cannot_identify",
        ),
        "temporal_pag_window_mediation_posterior_accounts_for_the_atom_it_cannot_identify",
        text,
    )
    return explicit + "\n" + posterior



# The family table: block name -> (rows, whether a blank line precedes the end marker).
BLOCKS = {
    "functional_graph_posterior": (gp_rows, False),
    "mediation_mixed": (
        lambda: mixed_rows(
            "MediationEffect",
            MED_CLASSES,
            MED_FIXTURE,
            MED_TEST,
            "functional.effect",
            "mediation",
            med_limitations,
            ("none", "cheap", "full"),
        ),
        False,
    ),
    "path_specific_mixed": (
        lambda: mixed_rows(
            "PathSpecificEffect",
            PATH_CLASSES,
            PATH_FIXTURE,
            PATH_TEST,
            "functional.effect",
            "path_specific",
            path_limitations,
            ("none", "cheap", "full"),
        ),
        False,
    ),
    "distribution_classes": (
        lambda: mixed_rows(
            "InterventionalDistribution",
            DIST_CLASSES,
            DIST_FIXTURE,
            DIST_TEST,
            "functional.distribution",
            "distribution",
            dist_limitations,
        ),
        False,
    ),
    "distribution_validation": (dv_rows, False),
    "window_contrasts": (window_contrasts, True),
    "window_contrast_posterior": (window_contrast_posterior, True),
    "window_mediation": (window_mediation, True),
    "window_mediation_posterior": (window_mediation_posterior, True),
    "window_mediation_pag": (window_mediation_pag, True),
}


def markers(name: str) -> tuple[str, str]:
    return (
        f"# generated:{name}:begin ({SELF})\n",
        f"# generated:{name}:end\n",
    )


def apply(text: str) -> str:
    for name, (rows, blank_before_end) in BLOCKS.items():
        begin, end = markers(name)
        fresh = begin + "\n" + rows() + ("\n" if blank_before_end else "") + end
        # A block written under another generator's name is adopted in place.
        existing = re.search(rf"^# generated:{name}:begin \([^)\n]*\)\n", text, re.M)
        if existing:
            head = text[: existing.start()]
            tail = text[existing.end() :].split(end, 1)[1]
            text = head + fresh + tail
        else:
            text = text.rstrip("\n") + "\n\n" + fresh
    return text


def main() -> int:
    text = SUPPORTED.read_text(encoding="utf-8")
    updated = apply(text)
    if "--check" in sys.argv[1:]:
        if updated != text:
            print("assurance/support/support_cells.toml: a generated cell block is stale")
            return 1
        return 0
    if updated != text:
        SUPPORTED.write_text(updated, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
