"""Freeze the complete gate roster and reviewed source-fixed coverage-label family.

The per-group cap is a fail-closed guard, not a justification for data-adaptive
hypothesis selection. The reviewed source footprint is hashed separately; changed
label-producing code requires another explicit review before a new family is frozen.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

# scripts/_paths.py holds the import path of the tooling; find it, then import it.
_assurance_sys.path.insert(
    0,
    str(next(p for p in _assurance_path(__file__).resolve().parents if (p / "scripts" / "_paths.py").is_file()) / "scripts"),
)
import _paths  # noqa: E402, F401


import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import measurement_allocations as allocations
import measurement_decision as decision
from _repo import REPO_ROOT as ROOT
from _rust_source import lex
from _repo import parse_toml

MANIFEST_PATH = "assurance/measurement/measurement_family_manifest.json"
AUDIT_PATH = "assurance/measurement/measurement_family_labels.json"
# The gate's group table; a commit from before it held the groups in a shell driver,
# under one of the earlier names (newest first).
GATE_PATH = "assurance/measurement/measurement_groups.toml"
EARLIER_GATE_PATHS = (
    "scripts/measure_calibration_groups.sh",
    "scripts/gate_calibration.sh",
)
ACCEPTANCE_PATH = "release/acceptance_manifest.toml"
# The schema of every frozen family manifest and label audit, from the first: an identity of
# published data, kept when the vocabulary was renamed, as a slot keeps its index.
SCHEMA = "source_fixed_calibration_family.v1"

# Reviewed producer provenance, not an automated proof from a runtime cell cap.
LABEL_REVIEW = {
    "dependent_policy_measurement.rs": "One source-fixed cluster-exposure construction: clusters of four, saturation levels 0..4 dealt in a balanced shuffled cycle, fixed policy 'half' (probability 0.5) and the literal truth BASE + (OWN + SPILL)/2. The label is the literal policy name and the frequentist percentile bootstrap interval; no label is chosen from outcomes.",
    "pooled_structure_and_prior_selection.rs": "The two source-declared outcome-prior studies use fixed uniform and bias-aware selection protocols, predetermined candidate discounts and a fixed Gaussian data-generating design. They score the two named published intervals separately. Outcomes can drive the prespecified selection procedure but do not choose a hypothesis or label.",
    "longitudinal_joint_sensitivity_measurement.rs": "Two literal score labels fixed before measurement: full sensitivity box and both decision extrema jointly.",
    "discovered_transport_measurement.rs": "Literal protocol versions and fixed requested discovery and transport constructions. The two source-declared deterministic performance studies score known trial arm means and contrasts, or exact confidence-set branches and endpoints. Seeds specify the row order, arm frequencies and support bounds before the live publisher returns.",
    "measurement_backlog.rs": "Prespecified mediation contrast labels and dose GRID/curve-dose arrays; helper labels passed from fixed query constructors.",
    "nested_markov_bayesian_measurement.rs": "Caller-declared functional labels from fixed nominal/boundary test configurations.",
    "sample_split_parent_set_effect_measurement.rs": "Literal producer-version labels; parent discovery outcomes do not choose a coverage hypothesis.",
    "temporal_response_measurement.rs": "Fixed test/horizon/dose procedures. Atom tallies are created after simulation from observed adjustment sets, but all labels belong to the fixed graph subset universe: CPDAG at most2 sets x3 cells x3 tests, PAG at most4 sets x3 cells x3 tests. Source-possible whole-file bound162, including empty/unobserved allowed subsets; observed historical135 is not the family definition.",
    "measurement_bayesian_static.rs": "Optional labels supplied by declared static query coordinates; finite source case/dose arrays.",
    "temporal_frequentist.rs": "Prespecified functional contrast labels at two source-fixed confidence levels.",
    "static_measurement.rs": "Constant dose GRID, fixed contrast tables, and literal linear-outcome labels.",
    "weighted_interval_measurement.rs": "Literal interval-construction versions; no labels selected using measurement outcomes.",
    "panel_measurement.rs": "Two fixed dose labels and deterministic sample-grid unit count.",
    "measurement_temporal_class.rs": "Optional labels from finite caller-declared query contrast cases.",
    "bayesian_temporal.rs": "Finite declared component-name tuples, deterministically lowercased before simulation.",
    "derivative_measurement.rs": "Fixed derivative-coordinate indices from the declared finite target dimension.",
    "measurement_response.rs": "Dose/shift/horizon labels from fixed caller query grids, constructed before replicate mapping.",
    "measurement_temporal.rs": "Caller-supplied declared temporal-query labels; no observed-statistic label generation.",
    "mixture_interval_measurement.rs": "Literal x=1, fixed dose grids, and finite direct/mediated/total contrast tuples.",
    "decision_reliability_interval_measurement.rs": "Finite declared coupling labels and literal shared-rho construction; selected action remains one fixed procedure target.",
    "measurement_counterfactual.rs": "Declared counterfactual-world labels from fixed query construction.",
    "practitioner_scale_measurement.rs": "Source-fixed named dose/horizon coordinates and two declared confidence levels.",
    "adaptive_whole_procedure_measurement.rs": "Literal selected_contrast scores the whole selection algorithm, rather than choosing a hypothesis from observed coverage.",
    "nested_markov_fisher_measurement.rs": "Debug rendering of a finite caller-declared functional enum.",
    "mnar_interval_measurement.rs": "Declared-shift and arm-missingness band labels from a finite source grid; a replicate whose realized cell differs from the measured one is redrawn, so observed data never choose a label.",
    "categorical_posterior_measurement.rs": "Level-count and row-multiplier labels k2_r1 to k8_r16 from finite source loops; the three imbalances cycled inside a record are fixed settings, not outcomes.",
    "grid_functional_effect_measurement.rs": "Each source-fixed graph, inference and validation variant has one closed-form truth per measured coordinate. The test scores the published scalar or curve points separately from their 95% intervals. Non-point-identified paths score only the published identified set at its own level.",
    "grid_functional_posterior_measurement.rs": "One test per graph-posterior PAG coordinate scoring the identified set the route publishes, at the coordinate's own source-fixed level (0.95 frequentist, 0.90 Bayesian): one tally per fixed validation variant, named by its variant index, each checked to report the base identified set bit for bit; the coordinate list, truths and variants are source-fixed before any replicate runs, never chosen from outcomes.",
    "grid_temporal_effect_measurement.rs": "One test per supported temporal-effect coordinate through the shared sibling driver: the scored targets (labels and closed-form truths) are a caller-declared list handed to the driver before any replicate runs, at most three per test, at the two source-fixed levels; the sibling variants are the fixed validation modes and the accepted twin of the coordinate, never chosen from outcomes.",
    "grid_response_measurement.rs": "The static response tests fix each graph, inference, validation and scored coordinate in Rust. The driver reads the returned points and 95% interval endpoints for every variant and compares them independently with the closed-form truths.",
    "grid_temporal_response_measurement.rs": "The frequentist temporal response tests fix each graph, validation and scored coordinate in Rust. The driver compares the returned points and published 95% intervals independently with the closed-form truths.",
    "grid_temporal_response_bayesian_measurement.rs": "The Bayesian temporal response tests fix each graph, validation and scored coordinate in Rust. The driver compares the returned points and published 95% intervals independently with the closed-form truths, conditional on the observed adjusters for the queries that report such a mean.",
    "grid_static_measurement.rs": "Static estimator studies use fixed structure and validation variants and source-fixed truths. Typed scalar studies score each variant's published 0.95 interval and its point estimate at a target accuracy of 0.95, with fixed absolute error tolerances of 0.5 outcome units for intervention responses and 0.125 probability units for binary distributions. Other studies use at most three caller-declared targets per variant and two source-fixed coverage levels. No target, variant, label or criterion depends on outcomes.",
    "grid_mechanism_design_measurement.rs": "Source-fixed mechanism and trial-transport variants test the returned estimate and published interval independently. Network-interference designs retain their previous coverage procedure. The synthetic truths, validation variants and record labels are fixed before measurement.",
    "fitted_model_measurement.rs": "Nineteen source-fixed designs of the fitted-model routes (change, root-cause, path, feature-relevance, anomaly and intrinsic-influence attributions, policy values, a temporal change and rollout, the posterior probability of a mechanism change and two structure posteriors) on linear-Gaussian laws with closed-form truths; labels are literal names of the published quantities fixed in source (total_change, mechanism_x, mechanism_y, the path, feature, anomaly and noise-source names, the policy quantities, the rollout steps), each scored at the reported 0.95 level and at 0.90 re-formed from the same draws; no label, level or coordinate is chosen from outcomes.",
    "dose_grid_statements_measurement.rs": "Five source-fixed bias-aware dose-grid designs (exact quadratic and cubic means with declared third-derivative bounds of zero and M) at the fixed bandwidth: each pointwise label is a literal quantity name (level, derivative) joined to a dose of the constant grid 1, 1.5, 2, 2.5, 3, and the one joint label is the literal band, each scored at the reported 0.95 level against a closed-form truth; no label, level or coordinate is chosen from outcomes.",
    "predictive_check_measurement.rs": "Four source-fixed predictive-check designs. Data are generated from the stated prior law and model to score the prior check's false rejection and from a shifted prior for its power; data from the fitted straight-line model score the posterior check's false rejection and data with neglected curvature its power. No label is chosen from outcomes.",
    "refuter_error_rates_measurement.rs": "Eleven source-fixed refuter error-rate designs (static and series, frequentist and Bayesian predictive check; sound procedure, spurious effect, misreported target): each label is the string id of a refuter kind taken from the design's literal kind list, and every record is a non-rejection rate at the source-fixed 1 - 0.05 level against a known null; the detection rates are printed, not asserted, and no kind, violation or level is chosen from outcomes.",
    "panel_did_statements_measurement.rs": "Eight source-fixed difference-in-differences designs (dynamic, group and calendar rollout aggregations, group-time and pre-trend bands, three unbalanced-panel estimators, an augmented panel): each label is the literal name carried by a declared target of the design's fixed target list (summary, each component, band) scored at the reported 0.95 level against a closed-form cell effect; no target, label or level is chosen from outcomes.",
    "fitted_model_statements_measurement.rs": "Twenty source-fixed designs of the fitted-model attribution and simulation routes (mechanism-refit bootstrap and Dirichlet or block-weight posteriors of path, feature, anomaly, unit-change, structure-change, robust-change, temporal component and influence targets, and of interventional samples, unit effects and counterfactuals) on linear-Gaussian laws with closed-form truths; labels are literal names of the published quantities in each test's fixed label list, each scored at the reported 0.95 level and at 0.90 re-formed from the same draws; no label, level or coordinate is chosen from outcomes.",
    "conjugate_prior_measurement.rs": "Seven source-fixed conjugate-prior designs (stated and misspecified Beta-Binomial and Gamma-Poisson priors; the select-then-estimate power-prior uniform interval at source displacements of 0, 1, 2, 4 and 8 target standard errors, its bias-aware interval at 0, 0.5 and 1 under a declared bound of one standard error, and the Beta-Binomial interval at five fixed truth and bound cells): each tally name is a literal design name joined to a displacement or truth taken from the design's fixed constant list, scored at the reported 0.95 level against a closed-form truth; no name, displacement, bound or level is chosen from outcomes.",
    "graph_posterior_weighted_target_measurement.rs": "Three source-fixed designs (a moderate and a thin overlap regime of the frequentist mixture, and a moderate regime of the Bayesian mixture) of the structure-posterior mixture for a kernel-weighted target: each label is a literal kernel centre and bandwidth from the design's fixed list, scored at the reported 0.95 level against the closed-form kernel-weighted effect of the planted modified effect; the two posterior structures and their masses are source-fixed, and no label, level or bandwidth is chosen from outcomes.",
    "temporal_design_statements_measurement.rs": "Twenty-five source-fixed temporal-design panels (pointwise coordinates, sup-t bands, Holm family errors, quartile effects, dose-grid derivative and bias-aware intervals, longer-horizon survival): each label is a literal coordinate name paired with its closed-form truth in the test's declared target list, or the literal band, scored at the reported 0.95 level; no coordinate, label or level is chosen from outcomes.",
    "adaptive_procedure_measurement.rs": "Five source-fixed adaptive-procedure fixtures on one declared Thompson assignment (martingale gap, decision report, anytime exclusion, ordered p-values, weighting simulation). Each label is that literal quantity, scored against the fixture of the published report. No label is chosen from outcomes.",
    "closed_form_measurement.rs": "Two source-fixed closed forms: the missing-outcome departure at the declared deltas, and the transport assumption range on three declared specifications. Labels are the literal names of those quantities. No label or delta is chosen from outcomes.",
    "compiled_twins_interval_families.rs": "Choice-point labels and compiled-interval row labels are literal names in the test's declared tables (pooled and hierarchical posterior and stopping, operating characteristics, study rankings, and the compiled interval rows). Each record scores the published point or interval of that fixed row. No label is chosen from outcomes.",
    "compiled_twins_z_mechanism_sensitivity.rs": "Five literal assumption-range labels (joint mechanism, outcome kernel, treatment-level kernel, root mechanism, conditional mechanism) on one fixed graph. Each record scores that row's published identified set. No label is chosen from outcomes.",
    "composition_chain.rs": "One source-fixed kernel-weighted effect under a declared graph posterior and outcome-prior selection. The record is that interval at the reported level. The construction is fixed in the test; outcomes do not choose a label.",
    "decision_reliability_measurement.rs": "Six source-fixed decision-reliability fixtures (enumerated ranking probabilities, the winner's-curse bound of two unit normals, the Wilson interval at one half and size 100, the optimality set, the selection-corrected interval, and the AR(1) Monte Carlo error). Each label is a literal quantity name scored against the hand value. No label is chosen from outcomes.",
    "diagnostic_fixture_measurement.rs": "Seven source-fixed diagnostic fixtures (moments, treatment arms, a shared-snapshot batch, the baseline, a prepared study, an added-column artifact, and a target refutation). Each label is that literal diagnostic, scored against the number the published diagnostic returns on its fixed input. No label is chosen from outcomes.",
    "measurement_measurement.rs": "Source-fixed measurement fixtures (binary prevalence and risk difference, categorical proportions and contrast, exposure, soft exposure, detection and latent class). Each label is a literal quantity name scored against the hand value. No label is chosen from outcomes.",
    "flagship_measurement.rs": "Four source-fixed flagship fixtures: the three mixed-module policies, the affine utility update, the cost-prior update, and the enumerated period update. Each label is that literal update, scored against the hand relation of the fixed workflow. No label is chosen from outcomes.",
    "mechanism_revision_discovery_measurement.rs": "One exact fixture with a literal label: the proposals of a structure in which a second cause of one variable was planted, scored against the hand enumeration of the proposal set (count, kind, parent coordinates, obligation count, unresolved count). No tolerance band and no label chosen from outcomes.",
    "mechanism_revision_interventional_measurement.rs": "One source-fixed simulation design and one exact fixture with literal labels. Two structures of Y given X that share an observational law, the generating one fitted on its own sample and the reverse factorization on another, are stacked on a third sample observed under do(X = x0) with x0 alternating between -1 and 1; the equal-tailed interval of the stacked contrast is scored against the generating slope, and the decision over the structures against the action the generating structure makes optimal. No label is chosen from outcomes.",
    "mechanism_revision_measurement.rs": "Two source-fixed simulation designs and three exact hand-value fixtures with literal labels. The exact fixtures score the finite stack (weight 7/9 and the mixture event probabilities), the weighted decision values and the decision belief against their enumerations. The simulation designs: a stack of two alternative structures with one true, each candidate fitted on its own sample and validated on an independent one (contrast interval, contrast Wald band under both candidate dependences, outcome interval), and the pooled coefficient of a specialization with every context fitted from n simulated rows under a declared between-context variance. The joint pooling adds the same design over the vector of intercept and slope with a declared between-context covariance (the 95% ellipsoid of the first specialization against its realized vector, and its slope interval), an exact fixture of the decision by the nonlinear contract x_a x_b, ranked through the design ranking entry over the pooled joint law, against the planted optimum of two planted correlations (acting worth 8/15, and holding), and one exact fixture of the correlated two-context posterior against its hand values. Each label is the literal design, scored against its simulated truth or hand value. No label is chosen from outcomes.",
    "mechanism_composition_point_measurement.rs": "Two source-fixed mechanism-composition fixtures: the hand linear-Gaussian joint law and contrast, and the hand delta-method variance under the declared cross-covariance. Each label is that literal law, scored against the closed form. No label is chosen from outcomes.",
    "design_bound_ranking_measurement.rs": "Two source-fixed design rankings: the conjugate-normal preposterior regret of two sample sizes, and the repair ranking that credits only the verified confounder measurement. Each label is that literal ranking, scored against the hand relation. No label is chosen from outcomes.",
    "chain_decision_measurement.rs": "Two source-fixed chain decisions: the finite-sum utilities of a retained predictive law, and the robust dominance bounds of a bounded count model. Each label is that literal decision, scored against the hand sum. No label is chosen from outcomes.",
    "compiled_design_planning_measurement.rs": "Two source-fixed compiled design plans: identification flags of a plain edge and a bidirected edge, and the identified-mass gain of intervening on the treatment. Each label is that literal plan, scored against the hand count. No label is chosen from outcomes.",
    "joint_alignment_measurement.rs": "One source-fixed joint law: the two-point law (0, 0) and (1, 2) has means 1/2 and 1, covariance 1/2 and E[XY] = 1. The label is that literal law. No label is chosen from outcomes.",
    "joint_bayesian_candidate_measurement.rs": "One source-fixed joint Bayesian candidate: the two-by-two Gaussian precision mean and variance, the actual fit and draw counts, and a threshold change that reuses those draws. The label is that literal diagnostic. No label is chosen from outcomes.",
    "chain_recovery_measurement.rs": "One source-fixed chain-recovery posterior: a concentration of 1e-8 on the enumerated ordered-response pattern stays at that pattern's recovery. The label is that literal recovery. No label is chosen from outcomes.",
    "binary_recovery_measurement.rs": "One source-fixed binary-recovery posterior: a concentration of 1e-8 on the enumerated m-graph pattern stays at that pattern's recovery. The label is that literal recovery. No label is chosen from outcomes.",
    "counterfactual_transport_point_measurement.rs": "One source-fixed counterfactual transport: the front-door latent district probability equals the value enumerated from the finite structural model. The label is that literal probability. No label is chosen from outcomes.",
    "mechanism_selection_measurement.rs": "One source-fixed mechanism selection: a constant column ties the discrete and constant families at score zero, and the first listed family is kept. The label is that literal selection. No label is chosen from outcomes.",
    "mnar_sensitivity_measurement.rs": "One source-fixed missing-outcome shift: treated outcomes 1 through 6 with four missing and control outcomes 0 through 4 with five missing. The label is that literal shift. No label is chosen from outcomes. A second source-fixed design scores the sampling interval at one declared exponential tilt: Gaussian arms with fixed observed fractions and a fixed tilt parameter, scored against the closed-form tilted contrast under a static record key.",
    "effect_constancy_consumers_measurement.rs": "One source-fixed ranking: sources at distance 0.1 and 1.1 from the target score -0.1 and -1.1, and the affine policy shares no leader, both leaders, or treatment. The label is that literal ranking. No label is chosen from outcomes.",
    "evidence_plan_measurement.rs": "One source-fixed evidence plan: an experiment closes the hedge and a survey of the variables already measured does not. The label is that literal gate. No label is chosen from outcomes.",
    "generalized_propensity_measurement.rs": "One source-fixed generalized-propensity contrast: the three-level full-population effects and level means match the fixed-fold reference. The label is that literal contrast. No label is chosen from outcomes.",
    "target_refutation_retained_measurement.rs": "One source-fixed retained-target refutation: the compiled prior-sensitivity report equals the direct check on the same refit draws. The label is that literal equality. No label is chosen from outcomes.",
    "repair_ranking_measurement.rs": "One source-fixed repair ranking: the joint source experiment is the only sufficient candidate, and a one-operation budget leaves one candidate unevaluated. The label is that literal ranking. No label is chosen from outcomes.",
    "observational_survival_measurement.rs": "Two source-fixed observational survival records: the influence-function standard error equals the retained-score deviation, and the closed-form arm summaries sit within four of those standard errors. The labels are those literal checks. No label is chosen from outcomes.",
    "temporal_history_binding_measurement.rs": "One source-fixed prepared-panel design: a fair-coin decision, a fair binary baseline L, declared retention 0.9 for L = 1 and 0.3 for L = 0 with retention drawn at those probabilities, and a terminal outcome 1 + 2A + 3L plus standard normal noise, prepared from timestamped events and bound to its longitudinal query. It scores the compiled 0.95 pointwise interval of the inverse-probability always-treat value against the literal truth 4.5 over 500/1000/2000 subjects. The label is the literal design name declared_retention; no label, level or probability is chosen from outcomes.",
    "temporal_counterfactual_measurement.rs": "One source-fixed temporal counterfactual: both action histories replayed on the same exogenous noise give a contrast of 4.9. The label is that literal contrast. No label is chosen from outcomes.",
    "dose_grid_functional_measurement.rs": "One source-fixed dose-grid level: the local quadratic on an exact quadratic table recovers the four known levels. The label is that literal recovery. No label is chosen from outcomes.",
    "joint_participant_inference_measurement.rs": "One source-fixed joint participant posterior: a participant seen by a survey and a behaviour log contributes one joint term, so the weights are 0.4 and 0.6 and the projected state probabilities 0.5 and 0.75. The label is those literal weights. No label is chosen from outcomes.",
    "finite_joint_observation_measurement.rs": "One source-fixed finite joint posterior: a fully observed participant and a behaviour-only participant give weights 4/11 and 7/11 and projected behaviour probabilities 0.5 and 0.7. The label is those literal weights. No label is chosen from outcomes.",
    "proposal_arrival_measurement.rs": "One source-fixed proposal arrival: unequal delivered arms keep each world's own proportion, 0.3 and 0.55. The label is that literal proportion. No label is chosen from outcomes.",
    "adaptive_choice_arrival_measurement.rs": "Two source-fixed designs. The exact fixture: two profiles, one task and responses first, first, second on the grid 1/4, 2/4, 3/4 give posterior masses 0.15, 0.4 and 0.45 and mean weights 0.575 and 0.425, and its label is that literal enumeration. The coverage design: weights of three profiles drawn from the flat prior on the grid of multiples of 1/8, four participants answering two of three pair tasks under the declared contested-first rule with exploration 0.25, and the label is the equal-tail 0.95 interval of the first profile's published weight posterior scored against the drawn weight. No label is chosen from outcomes.",
    "aligned_arrival_posterior_measurement.rs": "One source-fixed adaptive trial: two independent arms with uniform priors, rates drawn from those priors, four participants per arm with two binary responses each, scored for coverage of the generating active-arm rate by the equal-tail 0.95 interval of the published draws. The label is the literal arm-rate coordinate. No label is chosen from outcomes.",
    "off_policy_measurement.rs": "One source-fixed off-policy interval: four logged returns have weighted mean 4 and Wald limits at the hand standard error. The label is that literal interval. A second design scores the Wald interval against the known target policy value: declared logging and target policies, two-action Gaussian returns, a static record key and no label. No label is chosen from outcomes.",
    "observational_policy_measurement.rs": "One source-fixed observational policy: the threshold policy's value and its score standard error are the closed form and the retained scores. The label is that literal value. No label is chosen from outcomes.",
    "nested_markov_pilot_measurement.rs": "One source-fixed nested-Markov law: the fitted cells and the interventional contrast equal the latent-summed structural model, and P(X1 = 0) is 0.6. The label is that literal law. No label is chosen from outcomes.",
    "observation_query_measurement.rs": "One source-fixed observation query: the screening posterior, the evidence counts and the confounded conditional are the hand values. The label is that literal value. No label is chosen from outcomes.",
    "pag_direct_measurement.rs": "One source-fixed PAG law: the published beyond-adjustment formula's 32 outcome atoms are the Equation 14 factor product under do(X1=1, X2=0). The label is that literal product. No label is chosen from outcomes.",
    "raw_native_measurement.rs": "One source-fixed raw native point per publisher: each closed form is that publisher's own independent reference. The label is that literal point. No label is chosen from outcomes.",
    "exact_point_measurement.rs": "One source-fixed point per publisher: the policy value, outcome slope, edge effect, response grid, tier E-value, marked likelihood and offspring functionals are those publishers' hand values. The label is that literal point. No label is chosen from outcomes.",
    "hand_enumeration_measurement.rs": "One source-fixed enumeration per publisher: the contrast set, the path spread, the conjugate transport posterior and the inverse-odds mean are those publishers' hand values. The label is that literal value. No label is chosen from outcomes.",
    "joint_law_readings_measurement.rs": "One source-fixed joint-law reading per publisher: the correlation-range endpoints, the linear spread, the mixture exceedance, the transported row-sum spread, the transported moments and the enumerated product spread are those publishers' hand values. The label is that literal value. No label is chosen from outcomes.",
    "transported_constructor_measurement.rs": "One source-fixed transported constructor per publisher: the policy value, the period shift, the adaptive-trial contrast, the pooled estimate, the borrowed posterior, the transported-prior update and the bridged terminal are those publishers' hand values. The label is that literal value. No label is chosen from outcomes.",
    "decision_evidence_measurement.rs": "One source-fixed decision-evidence point per publisher: the matched-pair law, the excursion law, the adaptive regime, the switchback score covariance, the cluster means and the static-regime contrast are those publishers' hand values. The label is that literal value. No label is chosen from outcomes.",
    "published_hand_measurement.rs": "One source-fixed hand value per publisher: the finite-discrete contrast, the planner's sample sizes and design effects, the cohort mean and the declared shift are those publishers' hand values. The label is that literal value. No label is chosen from outcomes.",
    "composed_forward_measurement.rs": "One source-fixed composed-forward law: the finite intervention probabilities and the Gaussian intervention means are that publisher's enumerated values. The label is that literal value. No label is chosen from outcomes.",
    "typed_mechanism_moment_measurement.rs": "One source-fixed Gaussian moment per typed-mechanism publisher: the fit, the refit, the transported mean and its parameter variance are those publishers' sample moments. The label is that literal value. No label is chosen from outcomes.",
    "enumerated_law_measurement.rs": "One source-fixed enumerated value per publisher: the regression-calibration slope of the factorial design and the frontdoor probability of the count table are those publishers' closed forms. The label is that literal value. No label is chosen from outcomes.",
    "prior_composition_measurement.rs": "One source-fixed external-prior composition: the Gaussian precision sum, the Beta count update and the Gamma count update are that publisher's closed forms. The label is that literal value. No label is chosen from outcomes.",
    "finite_scm_measurement.rs": "One source-fixed finite-SCM contrast: the natural direct and indirect effects are that publisher's enumeration of the declared mechanisms. The label is that literal value. No label is chosen from outcomes.",
    "discretized_scm_measurement.rs": "One source-fixed discretized Gaussian contrast: the quantile-cell means and the closed-form intervention means are that publisher's formulas. The label is that literal value. No label is chosen from outcomes.",
    "z_transport_point_measurement.rs": "One source-fixed z-transport law: the target risks are that publisher's evaluation of the enumerated structural equations. The label is that literal value. No label is chosen from outcomes.",
    "preference_decision_measurement.rs": "One source-fixed preference decision: the value ranges, worst-case regrets and switch are that publisher's linear programs. The label is that literal value. No label is chosen from outcomes.",
    "preference_set_measurement.rs": "One source-fixed compatible preference set: the learned rate bounds are the inequalities those choices write. The label is that literal value. No label is chosen from outcomes.",
    "admg_conditional_measurement.rs": "One source-fixed conditional ADMG transport: the target conditional is that publisher's normalization of the enumerated joint. The label is that literal value. No label is chosen from outcomes.",
    "factorized_joint_measurement.rs": "One source-fixed factorized joint-cell mean: the cell means and frequencies are that publisher's fit of the counted table. The label is that literal value. No label is chosen from outcomes.",
    "observation_recovery_measurement.rs": "One source-fixed binary observation recovery: the recovered law and the two interventions are that publisher's enumeration of the declared mechanisms. The label is that literal value. No label is chosen from outcomes.",
    "two_step_temporal_measurement.rs": "One source-fixed two-step temporal transport: the sequence means are that publisher's enumeration of the target mechanisms. The label is that literal value. No label is chosen from outcomes.",
    "mixed_source_measurement.rs": "One source-fixed mixed-source front door: the two interventional risks are that publisher's evaluation of the enumerated structural model. The label is that literal value. No label is chosen from outcomes.",
    "z_transport_composition_measurement.rs": "Two source-fixed z-transport combinations: each joint is the product of its component laws. Each label is that literal value. No label is chosen from outcomes.",
    "closed_form_publishers_measurement.rs": "Four source-fixed closed forms: the two-by-two logistic contrast, the lag-law prediction, the absolute root-cause scores, and the reduced normal-equation coefficient. Each label is that literal value. No label is chosen from outcomes.",
    "hand_law_measurement.rs": "Two source-fixed hand laws: the weighted normal equations of a four-row file, and the transported Gaussian mean and variance under do(X=2). Each label is that literal value. No label is chosen from outcomes.",
    "image_and_chain_measurement.rs": "Two source-fixed images: the affine map of an identified interval, and the recovered chain joint of the enumerated structural model. Each label is that literal value. No label is chosen from outcomes.",
    "likelihood_correction_measurement.rs": "Three source-fixed formulas: the Poisson and marked intensities, the Rogan-Gladen correction, and the weighted cohort contrasts. Each label is that literal value. No label is chosen from outcomes.",
    "supplied_formula_measurement.rs": "Three source-fixed formulas: the VanderWeele-Ding E-value, the matched-pair Gamma power, and the saturated logistic proportion. Each label is that literal value. No label is chosen from outcomes.",
    "supplied_sensitivity_measurement.rs": "Five source-fixed closed forms: the robustness value of a supplied summary, the mediation break-even at its own correlation, the standardised prior shift, the predictive tail fraction, and the weighted regression slope with its robustness value. Each label is that literal value. No label is chosen from outcomes.",
    "trial_aipw_caller_measurement.rs": "One source-fixed contrast: the noise-free trial outcome 1 + 2 t transports to 2. The label is that literal contrast. No label is chosen from outcomes.",
    "external_gain_measurement.rs": "One source-fixed gain: the clamped rows are 0.7 tanh(x) plus paired noise, so least squares returns 0.7. The label is that literal gain. No label is chosen from outcomes.",
    "smoothed_dose_caller_measurement.rs": "One source-fixed dose grid: the independent oracle estimates at doses 1, 2 and 3. The label is that literal grid. No label is chosen from outcomes.",
    "linear_equilibrium_measurement.rs": "One source-fixed equilibrium: x0 = 0.4 x1 + 1 and x1 = 0.5 x0, so the solve is (1.25, 0.625). The label is that literal pair. No label is chosen from outcomes.",
    "transported_additive_measurement.rs": "One source-fixed contrast: 4.5 + 1.125 E[z] is 5.34375 on the target law and 5.4 on the source law. The label is that literal pair. No label is chosen from outcomes.",
    "plugin_scenario_measurement.rs": "Two source-fixed outputs: three events in four treated rows are 3/4, and the scenario envelopes are y - 0.29 and 0.5 y on P(y=1) of 0.55 and 0.6125. Each label is that literal output. No label is chosen from outcomes.",
    "sealed_report_measurement.rs": "One source-fixed score pair: a standard normal at 0 has CRPS (sqrt(2) - 1) / sqrt(pi) and log score 0.5 ln(2 pi). The label is that literal pair. No label is chosen from outcomes.",
    "typed_functional_measurement.rs": "Two source-fixed decision outputs: mass 1/4 at 0 and 3/4 at 2 gives 3/2, 3/4, 3/4 and 2, and the joint rows (0, 2) and (2, 0) give utilities 0, 1 and 1. Each label is that literal output. No label is chosen from outcomes.",
    "structure_stability_measurement.rs": "One source-fixed frequency table: three copies of the reference, one collider and one sparse graph among six requested resamples give frequencies 0.6, 1, 0.8 and 0. The label is that literal count. No label is chosen from outcomes.",
    "structural_robustness_measurement.rs": "One source-fixed identified set: A in [2, 8] and B in [4, 6] have regrets 4 and 4, and [1, 2] times [3, 4] minus 1 is [2, 7]. The label is that literal output. No label is chosen from outcomes.",
    "composition_boundary_measurement.rs": "One source-fixed boundary: the four draws have means 2 and 3, and the value of the maximum is 3.75, so perfect information is worth 0.75. The label is that literal triple. No label is chosen from outcomes.",
    "inverse_ranking_measurement.rs": "Two source-fixed outputs: four Bernoulli rows have means 1/4, 1/2 and 3/4, and four ranking states with one three-way tie have best-action shares 7/12, 1/3 and 1/12. Each label is that literal output. No label is chosen from outcomes.",
    "sensitivity_composition_measurement.rs": "One source-fixed switch: A = 2 - gamma crosses B = 1 between 0.5 and 1.5, so the linear crossing is 1. The label is that literal bracket. No label is chosen from outcomes.",
    "bridge_premise_measurement.rs": "One source-fixed discrepancy: both trial lines are 0.5 + 2 x plus a constant, so the difference is that constant and the standard error is the residual-variance formula. The label is that literal grid. No label is chosen from outcomes.",
    "patient_surrogate_measurement.rs": "One source-fixed identified set: two joint arm laws, so the benefit bounds and the improver probability are the scaled Frechet margins. The label is those literal margins. No label is chosen from outcomes.",
    "assessed_bridge_measurement.rs": "One source-fixed shift: both trial lines share the slope 0.62 and the target intercept is 0.20 higher, so every grid difference is 0.20 and the fixed action is 0.38. The label is that literal shift. No label is chosen from outcomes.",
    "propagation_chain_measurement.rs": "One source-fixed algebra: the independent product mean is 1, the enclosure of 2 e - c is [-0.4, 1.9], and the sampling draws plus a unit bias average to [2, 3]. The label is that literal algebra. No label is chosen from outcomes.",
    "procedure_law_measurement.rs": "Two source-fixed laws: a follow-up binomial probability 0.16, a resource stop of mass 1, and a two-pull success probability 0.24; and design effects 1.9, 5.5/9, 0.6 and 2. Each label is that literal law. No label is chosen from outcomes.",
    "grid_exact_measurement.rs": "One source-fixed mean: the supplied law P(y = 1 | do(x = 1)) = 0.7 is the executable coordinate. The label is that literal mean. No label is chosen from outcomes.",
    "msm_bounds_measurement.rs": "One source-fixed range: two exact strata have identified effect 0.3 and Lambda-2 bounds 0.04375 and 0.4875, and a three-atom law has bounds 0.375 and 2/3. The label is that literal range. No label is chosen from outcomes.",
    "mechanism_discrepancy_measurement.rs": "One source-fixed diagnostic: a slope shift of 0.5 has Wald statistic 0.25/0.36, and a shift of both coefficients has statistic 25/6. The label is that literal statistic. No label is chosen from outcomes.",
    "recalc_exact_measurement.rs": "One source-fixed recalculation point per publisher: the Verma means and the composite utilities are those publishers' hand values. The label is that literal point. No label is chosen from outcomes.",
    "recalc_update_measurement.rs": "One source-fixed updated posterior per publisher: the hierarchical moments are the hand posterior of a point-mass between-group scale, and the reweighted slope mean is the exact grid enumeration of the logistic posterior over every observation, scored for coverage by the published mean plus or minus 1.96 of its own standard errors over independent seeds. The label is that literal quantity. No label is chosen from outcomes.",
    "posterior_mean_measurement.rs": "Twenty-two source-fixed posterior means. Each label is a literal quantity name (vector, categorical, local quadratic, dose grid, decision functionals and inverses, refresh, constancy, MSM, mechanism, score contrasts, transport scores, latent class, mediation and scenario covariance), scored against the hand update of that fixture. No label or coordinate is chosen from outcomes.",
    "predictive_assessment_measurement.rs": "Source-fixed proper scores, a score-difference variance, measurement diagnostics and a distribution-drift diagnostic. Each label is a literal score name, scored against the hand value of that fixed case. No label is chosen from outcomes.",
    "sample_split_measurement.rs": "One source-fixed split. The records are the declared discovery analysis and the HC1 and HC3 analysis-effect estimates that split publishes. Labels are those literal quantities. No label is chosen from outcomes.",
    "sequential_policy_measurement.rs": "One source-fixed sequential policy: ten hand policy values and two rollout means. Labels are the literal policy names. No label is chosen from outcomes.",
}


# Every additional producer/consumer receives a named review; there is no generic
# approval for a new unlabelled constructor file.
SOURCE_REVIEW = {
    "recovery_held_out_regimes_measurement.rs": "The held-out regime, equations, clamp interventions, contrast and level are fixed by the test and its declared training regimes. The independent equilibrium solve provides the truths before measurement.",
    "bayesian_basis_measurement.rs": "The declared all-observed CATE, 0.90 interval level and fixed covariate and treatment design set the hypothesis. The quadratic response and true contrast are fixed before posterior draws.",
    "model_measurement.rs": "Each model intervention names its quantities and Gaussian reference moments in a fixed caller list. Reported simulations are compared to those predeclared means, variances, clipped mass or dependence quantities.",
    "adaptive_measurement.rs": "The repeated-measures design and batch statistic list are fixed at each test. Bias and variance comparisons use the predeclared design and closed-form variance, with the fixed 0.95 batch intervals.",
    "associational_producers_measurement.rs": "One source-fixed external-prior transport construction. The tempered Gaussian reweighting and overlap formulas are evaluated by hand for the literal sources and compared with the published values. No label is chosen from outcomes.",
    "cyclic_producers_measurement.rs": "Source-fixed linear cyclic constructions with literal weights and intercepts: the equilibrium of a two-variable family, the action worlds of Cramer's rule, a clamped external feedback and a seeded target-feedback population outcome at the 0.95 level. Each label is that literal construction scored against its closed form. No label is chosen from outcomes.",
    "design_based_producers_measurement.rs": "Source-fixed design-based constructions on independent seeded streams: four pooled draws routes scored by Rubin coverage of the planted pooled effect at level 0.95, a counted-table joint-cells fit scored against the hand means, a sequential rollout standard error scored for coverage of the known mean at level 0.95 and a split-effect estimate at level 0.95. Grids, seeds, truths and levels are fixed in source before any replicate runs. No label is chosen from outcomes.",
    "discovered_envelope_measurement.rs": "Two source-fixed exact fixtures: the chain and the collider each have a literal enumerated Markov equivalence class, read through the compiled class route and through the direct structural call. Each label is that literal enumeration. No label is chosen from outcomes.",
    "discovery_producers_measurement.rs": "Source-fixed planted discovery structures (chain, colliders, a lag-1 series and regime series) with literal edges and seeded streams. Each study scores recovery of the planted class, link set or regime graphs at the fixed level. The scoped search is scored on a planted four-variable structure against the planted class and against the hand count of its depth-zero tests. The planted structure is declared before sampling. No label is chosen from outcomes.",
    "graph_imputation_producers_measurement.rs": "Three source-fixed graph-imputation worlds with literal logistic and Gaussian target laws and a confounded transport frame. Each scores the published decision cell at level 0.95 over the fixed grid and seeds. Truths follow from the declared laws. No label is chosen from outcomes.",
    "joint_panel_producers_measurement.rs": "Source-fixed planted joint-panel designs: a saturating dose curve with a known interaction contrast of 24/49, scored by coverage of the published draw interval (percentile of Gaussian draws, or the Rubin t interval under imputation) at level 0.95, a planted program optimum for program search, and hand-valued selection and experiment-update fixtures. Truths, grids and seeds are fixed in source. No label is chosen from outcomes.",
    "planning_producers_measurement.rs": "Three source-fixed planning fixtures: a Dirichlet enumeration of study rankings, hand-utility conditional study rankings and the evidence obligation a literal hedge graph requires. Each label is that literal construction scored against its hand value. No label is chosen from outcomes.",
    "structural_producers_measurement.rs": "Source-fixed structural fixtures with literal rows, discrepancy bands, multinomial covariances and finite-law tables. Each published value is scored against the hand OLS, HC3, Cramer, closed-form or Bayes-rule value of that literal construction. No label is chosen from outcomes.",
    "preference_choice_model_measurement.rs": "One prespecified three-option logit choice experiment draws independent uniform attributes and Gumbel errors for a single decider. The model-covariance Wald interval targets the fixed trade-off of 1.5 at level 0.95. Grid sizes derive from 200 choice records, the label is literal, and failed fits count as missed publications.",
    "integrated_schedule_decision.rs": "Two source-fixed studies share the same eight-cell bounded-outcome, sequential assignment, censoring and independent target baseline laws. Each fixes the candidate schedules, structural alternatives, utility cost worlds and sample-size ratio before sampling. The final optimum set is a hit only if it covers every true maximizing schedule in every world and in their union. Refused overlap replicates remain in the denominator. One design includes ties. Neither the label nor the known truth is selected from fitted outcomes.",
    "longitudinal_schedule_measurement.rs": "Three source-fixed two-decision fair-coin laws, four binary schedules, two fixed candidates for the optimum multiplicity, and 199 subject-level draws. The fixed family scores coverage of all three contrasts to never-treat over the 400/800/1600 source grid. The other laws train on alternating rows and independently evaluate the chosen schedule and all six class contrasts. The selected-value target is the known population value of the realized trained schedule, paired with a separately predeclared nominal lower bound on inclusion of every true optimum. Unique and tied studies have distinct declared outcome laws, and refused overlap remains in both denominators. Neither the family, labels nor score construction is chosen from outcomes.",
    "longitudinal_regime_measurement.rs": "Source-fixed fair-coin always-treat designs. The four-decision study holds conditional censoring survival at 0.95, freezes external fold-indexed Q predictions, and scores the compiled 0.95 normal interval against the additive Gaussian outcome's value of six over 2400/4800/9600 subjects. The two uncensored two-decision studies use a binary baseline and additive Gaussian terminal outcome with population value 3.75 over 400/800/1600 subjects. Each scores the compiled 0.95 percentile interval of 199 whole-subject refits, with fixed internal fold exclusion or a separate external training fold. Refused refits remain in the denominator. The targets, labels, interval levels and hypotheses are fixed before any measurement.",
    "longitudinal_joint_sensitivity_measurement.rs": "One source-fixed independent-subject fair-coin history and assignment design with final recording probability 0.75 and prespecified Bernoulli outcome regression. Nominal 0.95 simultaneous sup-norm bootstrap with 199 shared-subject refits and a prespecified three-coordinate box at 800/1600/3200 subjects. The literal all_corners and joint_extrema labels score containment in the published intervals. The projected extrema use a one-sided coverage floor. Refused support remains in both denominators. No target, construction, label, cutoff or level is chosen from the measurements.",
    "fitted_dependent_measurement_measurement.rs": "One source-fixed labelled joint-indicator validation design with two construct rows and four fixed joint cells per row. The 150/300/600 sample-size grid, Dirichlet prior, equal-tail 0.95 interval, outcome coordinate and analytic truth are fixed before sampling; the runtime calibration basis is checked against the declared record. No label or target is chosen from outcomes.",
    "graph_narrow_policy_measurement.rs": "One source-fixed graph-checked held-out policy design with binary policy information x, wider nuisance adjustment x,w, known assignment probabilities and a 500/1000/2000-row grid. The executed action in each x stratum determines the exact conditional target before interval scoring; the 0.95 Wald method and runtime calibration basis are fixed. No label or target is chosen by observed coverage.",
    "graph_imputation_transport_measurement.rs": "One source-fixed root-treatment, binary pretreatment modifier design with source MAR outcomes and an independently sampled target covariate frame. The 60/120/240 source-and-target grid redoes imputation, graph scoring, child target standardization, fit and utility in every replicate. The 0.95 target-effect interval (Rubin's rules with Barnard-Rubin degrees of freedom across the completed tables) is taken from the compiled route and scored against analytic truth conditional on its target frame; the runtime basis is bound before coverage is seen. The pooled interval replaced order statistics of the two-table draw mixture, and the target standardization dropped a source bootstrap of frame means its weights already reproduce, after measured under-coverage; the construction is keyed separately.",
    "joint_transport_predictive_measurement.rs": "One source-fixed Gaussian trial with the same declared baseline and known noise in the target. The 60/120/240 source-and-target grid refits the producer, draws paired target outcomes through the compiler and scores the 0.95 nearest-rank treated-outcome interval against an independent future target unit. The executed model and target-noise basis is bound before coverage is seen; this is predictive coverage, not action-choice reliability.",
    "iid_sampling_assumption_union_measurement.rs": "One source-fixed IID Gaussian mean and fixed assumption range [0,1]. The 60/120/240 raw-unit grid reruns compiler-generated joint-row resampling and every chain for 200 bootstrap replicates per outer sample. The event is simultaneous coverage of the known identified-set endpoints [1,2], scored at 0.95 through a scalar-equivalent transform; the route's exact basis is bound before coverage is seen.",
    "graph_narrow_cross_fitted_policy_measurement.rs": "One source-fixed graph-checked three-fold policy learner uses binary x while nuisance adjustment uses x,w and known row-level assignment. The 500/1000/2000-row grid reruns the whole cross-fitting schedule and scores the distinct 0.95 candidate against the route's stated target, the population value of each realized fold policy weighted by its fold's share of the scored rows, including unstable fold policies. The target replaced the row-wise conditional means of the scored rows after a measured coverage of one showed those were not the quantity the influence-score interval estimates; the interval itself is unchanged. No interval or hypothesis is chosen from observed coverage.",
    "cyclic_posterior_predictive_measurement.rs": "One source-fixed two-equation Gaussian feedback system with known covariance, one fitted cyclic weight and two hard-clamp worlds. The 120/240/480 training-row grid refits the joint MCMC posterior, draws population disturbances, solves both worlds and compiles utility each replicate; the ordinary-world 0.95 outcome interval is scored against an independent future equilibrium under the same model. Diagnostics and runtime basis are checked before coverage is seen. The warmup-tuned random walk with dispersed chain starts replaced a fixed-step walk from one start after 9 of 400 replicates at the largest grid point failed the convergence gate.",
    "conjugate_prior_measurement.rs": "Fixed conjugate-posterior and select-then-estimate power-prior procedures, closed-form or declared truths and one reported confidence level; the discount selection is part of each scored procedure, never chosen from empirical coverage.",
    "calibration_coverage.rs": "Runtime coverage consumer/tests only; no Monte Carlo hypothesis producer.",
    "adaptive_inference_measurement.rs": "Fixed declared adaptive procedure, arm truths, stopping rules and source-selected confidence levels; whole-procedure target is fixed.",
    "adaptive_procedure_prior_predictive_measurement.rs": "Fixed prior-predictive generators and procedure configurations; measurement outcomes do not select the prior or hypothesis.",
    "cohort_linear_effect_measurement.rs": "Fixed cohort test names, source-declared effect/truth and confidence levels.",
    "inference_metrics.rs": "Error-rate tallies named from the caller's fixed test, covariance-kind/direction loop and sample size; each is a non-rejection rate at the source-fixed 1 - 0.05 level, never chosen from outcomes.",
    "candidate_calibration.rs": "Shared candidate tally constructor takes caller static test/DGP/method identity and declared confidence; callers are source-fixed gate cases.",
    "count_fitted_posterior_measurement.rs": "Fixed count-family posterior construction, truths and test confidence.",
    "counterfactual_transport_sampled.rs": "Fixed sampled counterfactual transport test configurations and static record keys.",
    "coverage_determinism.rs": "Small explicit deterministic test constructors; no measured outcome selects a family.",
    "joint_bayesian_transport_measurement.rs": "Fixed declared joint Bayesian transport cases/levels and static producer keys.",
    "knn_matching_measurement.rs": "One fixed matching interval whole procedure, source-named tally and confidence.",
    "learned_joint_measurement.rs": "Fixed learned-joint/query cases and declared confidence; the learning algorithm is part of each fixed procedure.",
    "observational_effects_measurement.rs": "Fixed source-named effect/policy procedures; policy selection is inside the scored fixed procedure, not selected from empirical coverage.",
    "quadratic_dose_measurement.rs": "Fixed quadratic-dose contrasts and test-declared confidence.",
    "recovery_whole_method_measurement.rs": "Fixed whole-method recovery cases including refusals; static truths/producer identities.",
    "temporal_unit_measurement.rs": "Fixed temporal units, query configurations and confidence levels.",
    "coverage_records_data.rs": "Embedded registry consumer/tests only; no measurement hypothesis constructor.",
    "batch_retarget_measurement.rs": "Finite prespecified retarget rows and batch contrasts with static test keys.",
    "prepared_adjusted_retarget_measurement.rs": "Two fixed adjusted-retarget interval procedures with source-declared Fisher/HC1 keys, fixed four-cell target and truth, and one 0.95 confidence level; observed coverage selects no hypothesis.",
    "measurement_admg.rs": "Fixed ADMG estimators, generative models and caller static test/level arguments.",
    "measurement_anomaly_bayesian.rs": "Fixed anomaly queries and Bayesian posterior constructions; static record identities.",
    "measurement_attribution_bayesian.rs": "Fixed attribution functionals and declared posterior confidence.",
    "measurement_design.rs": "Fixed randomized-design procedures and named confidence targets.",
    "measurement_design_bayesian.rs": "Fixed randomized Bayesian-design procedures/priors and confidence targets.",
    "measurement_distribution_admg.rs": "Finite fixed distribution-query configurations and static record keys.",
    "measurement_estimate.rs": "Prespecified estimator/DGP/test tuples; constructor levels are declared constants.",
    "measurement_posterior_draws.rs": "Source-fixed posterior draw-count/row-count design cases and confidence.",
    "class_posterior_measurement.rs": "Fixed class-posterior procedures and declared source test configurations.",
    "cluster_dml_measurement.rs": "Fixed whole-cluster DML procedure configurations/targets; no empirical label selection.",
    "dml_outcome_prior_measurement.rs": "Three fixed prior-strength constructions (weak, informative, misspecified) with a literal functional label; no labels selected using measurement outcomes.",
    "count_conjugate_measurement.rs": "Two fixed conjugate-count designs (Beta exceedance, Gamma rate) with literal test-named tallies at the declared level; truths are drawn from the stated prior and no outcome selects a label.",
    "measurement_bind.rs": "Shared immutable construction/record-key binding, no measurement outcomes choose hypotheses.",
    "reported.rs": "Shared per-test reporting wrapper; one source-fixed test execution context, no empirical hypothesis selection.",
    "cross_world_interval_measurement.rs": "Fixed cross-world interval/query cases and static record identifiers.",
    "evidence_synthesis_measurement.rs": "Fixed6 study counts across4 declared heterogeneity regimes; distinct source-fixed legacy/new pooling methods and confidence.",
    "joint_law_composed_interval_measurement.rs": "Finite prespecified joint-law composed query constructions and confidence.",
    "joint_sensitivity_measurement.rs": "Fixed sensitivity parameters, model/grid families and named confidence targets.",
    "learned_continuous_measurement.rs": "Fixed learned continuous procedures and generative configurations; learning is inside each fixed scoring procedure.",
    "missing_outcome_measurement.rs": "Prespecified missingness/outcome constructors and static test identities.",
    "multilevel_interval_measurement.rs": "Fixed multilevel interval/query cases and source-declared confidence.",
    "mz_transport_measurement.rs": "Fixed limited-experiment transport queries and static producer identities. The source-declared studies measure the empirical publisher’s 999-replicate target mean interval on independent-study and shared-unit sample-size grids against the directly enumerated target SCM. A withheld interval misses that replicate.",
    "predictive_score_interval_measurement.rs": "Prespecified predictive-score methods/truths/levels and source-fixed test names.",
    "randomized_interval_measurement.rs": "Fixed randomized procedures and source-declared interval levels.",
    "sample_split_effect_measurement.rs": "Fixed sample-split procedures and named interval targets.",
    "sample_split_weighted_effect_measurement.rs": "Fixed legacy half-split and current three-quarter discovery procedures; current treatment-invariant conflict rule is a fixed method, not selected from coverage outcomes. Producer version labels are finite, with one declared confidence level.",
    "scientific_bridge_interval_measurement.rs": "Finite prespecified scientific bridge queries, models and confidence. The two trial-pairs additions fix shared vs independent source law, equal sample counts, 399 refits and nominal 0.95 on the 40/80/160 grid. They use two literal hypotheses and do not choose them from outcomes.",
    "smoothed_dose_measurement.rs": "Source-fixed smoothing/dose query cases and static interval identifiers.",
    "static_envelope_measurement.rs": "Fixed envelope query/functionals; endpoint selection is inside the scored fixed algorithm.",
    "static_mixture_measurement.rs": "Prespecified static mixture/posterior constructions and source-fixed confidence.",
    "temporal_class_measurement.rs": "Fixed temporal graph-class procedures, declared horizons and confidence.",
    "temporal_recalc_measurement.rs": "Fixed temporal recalculation scenarios/queries and static keys.",
    "transport_statistical_measurement.rs": "Finite source-declared transport construction/target cases and confidence.",
    "z_transport_surrogate_measurement.rs": "Fixed surrogate/transport procedures and static producer test identities.",
    "choice_interval_measurement.rs": "Fixed pooled and hierarchical choice-share cells: option counts, respondents on the sample grid and declared hyperpriors; the scored share is drawn from the declared prior.",
    "graph_imputation_interval_measurement.rs": "Fixed graph-imputation prior-predictive cells with declared priors and effects; candidate measurements, no label chosen from outcomes.",
    "recovery_held_out_regimes.rs": "Fixed held-out clamp regimes of a known cyclic linear truth; coverage designs are source-declared and nothing records a coverage number from outcomes.",
    "measurement_binding.rs": "The public linear-adjustment assay uses a source-fixed confounded treatment design at 150, 300 and 600 rows, known effect 2 and nominal level 0.95. Every replicate binds the exact matrix owner and calibration basis of its returned analytic interval. The engineering fixtures select no measurement labels.",
    "learned_continuous_bootstrap_measurement.rs": "Fixed learned-continuous joint outer bootstrap procedure, the Good scenario of the declared DGP under both sampling designs and static record keys.",
    "randomized_quantile_hand_measurement.rs": "Two source-fixed randomized quantile designs. The hand table: on arms 1..=20 and 3..=22 the declared-grid median is 10 and 12, the effect is 2, both densities are 1/19, and the interval is 2 plus or minus 1.959963984540054 times the influence standard error; its label is that literal table. The coverage design: a fair-coin treatment with Gaussian arms of known median effect 0.5 on a grid declared from the law, scored at the 0.95 level with a static record key and no label. No label is chosen from outcomes.",
    "randomized_quantile_interval_measurement.rs": "Fixed randomized-quantile median-effect design with a known truth and static record key; the quantile and arms are source-declared.",
    "matched_odds_ratio_interval_measurement.rs": "Fixed 1:1 matched-pair design with a declared conditional odds ratio and static record key.",
    "descriptive_comparison_interval_measurement.rs": "Fixed two-arm proportion design scored on two source-declared reporting scales with static record keys.",
    "nonlinear_mediation_interval_measurement.rs": "Fixed Gaussian-mediator quadratic-outcome design with closed-form natural effects; the three effect labels are source-declared and the record keys are the estimate's own calibration basis.",
    "mechanism_composition_interval_measurement.rs": "Fixed recursive Gaussian chain with closed-form interventional means, composed and transported variants, and static record keys.",
    "transport_weighted_target_measurement.rs": "Fixed planted-neighbourhood design with a declared kernel family and a source-declared bandwidth grid per test; the bandwidth labels and the record key are fixed in source.",
    "weighted_target_effect_measurement.rs": "Fixed planted heterogeneous-effect design with a Gaussian kernel target at a source-declared centre and a source-declared bandwidth grid per test; the centre and bandwidth labels, the closed-form truth and the record key are fixed in source.",
    "weighted_target_transport_measurement.rs": "Fixed planted effect-modification design (trial N(0,1), target N(1,1)) with a Gaussian kernel target at a source-declared centre and a source-declared bandwidth grid per test; the centre and bandwidth labels, the closed-form truth and the record key are fixed in source.",
    "typed_transported_mechanism_interval_measurement.rs": "Fixed Poisson source and shifted target design with closed-form interventional mean and a static record key.",
    "sequential_off_policy_interval_measurement.rs": "Fixed two-action off-policy design with declared logging and target policies, known target value and a static record key.",
    "bayesian_randomized_measurement.rs": "Twelve source-fixed designs of the Bayesian design posteriors (finite-population and superpopulation arm contrasts, switchback, complier effect, piecewise survival, dose policy, the few-cluster reference posterior and the model-based arm effect), each scoring one named coordinate's equal-tailed 0.95 posterior interval against its analytic truth with static record keys; no label, level or coordinate is chosen from outcomes.",
    "bayesian_dose_grid_measurement.rs": "Three source-fixed designs of the Bayesian randomized dose grid on one exactly quadratic law (level, derivative, contrast), each at one 0.95 level with a static record key and a prior fixed in source.",
    "temporal_routes_measurement.rs": "Six source-fixed designs of the sequential contrast, the sequential regime and binary policy posteriors and the within-period history routes (the cross-fit Wald interval and the modular posterior of the always-treat against never-treat contrast at five folds, the Bayesian-bootstrap regime value with frozen Q predictions under a fair coin, the Bayesian-bootstrap incremental policy value, the fixed-b period interval of the history match against the population effect on the treated, and the history outcome model's posterior against its design-conditional effect), each scoring the one interval the route publishes at one 0.95 level against a closed-form truth with static record keys; no label, level, fold count or coordinate is chosen from outcomes.",
    "temporal_wider_range_measurement.rs": "Fifty-four source-fixed designs repeating base temporal-design, sequential-contrast and regime-survival panels with one axis moved (decision lags two and three of every lag-taking design, assignment probabilities on each row's floor, a sequential panel whose true action probabilities reach 0.07 and 0.93, regime survival with thin treatment overlap and with heavy censoring), each scoring the one interval the route publishes at one 0.95 level against the base design's closed-form or simulated truth with static record keys; no lag, probability, censoring rate or coordinate is chosen from outcomes. In each wide sequential group reserve a second hypothesis slot for coverage conditional on publication, with fixed independent panel streams 0x5E20201 (Wald) and 0x5E20202 (Bayesian absolute-deviation radius). The first slot and its all-panel outcome remain historical. Only a typed fitted-overlap refusal redraws; a refusal count creates no additional hypothesis.",
    "temporal_design_measurement.rs": "Ten source-fixed temporal-design panels (two-arm, multi-arm, categorical, factorial, interference, three dose targets, quantile, regime survival), each scored on one named coordinate against its known truth in frequentist and Bayesian form at one 0.95 level with static record keys; no label and no coordinate is chosen from outcomes.",
    "measurement_composition_measurement.rs": "Sixteen source-fixed designs of the measurement corrections and the aligned posterior composition (binary prevalence and risk difference, classical error with declared and estimated variance, repeated measurements, the latent-posterior substitution and imputation routes, pooled differential transport, the two-arm temporal misclassification correction in both modes, and the contrast of two aligned posterior means), each scoring one named coordinate's published 0.95 interval against its closed-form truth with static record keys; the homogeneous pooled case is held one-sided because its interval is conservative at the variance boundary by construction.",
    "measured_exposure_measurement.rs": "Five source-fixed designs of the measured-exposure route (shared and outcome-differential misclassification, calibrated soft probabilities, covariate-dependent detection, repeat codings of a latent facet), each scoring the Rubin pooled 0.95 interval of the planted exposure effect against its closed-form truth; every estimator, functional, dependence and interval label is a literal at the test's call site and no label depends on a simulated outcome.",
    "measurement_exposure_measurement.rs": "Eight source-fixed designs of the exposure-error corrections (outcome-specific and shared validated exposure misclassification, soft exposures by substitution and by imputation, covariate-dependent detection declared exactly and with estimated parameters, binary and ordinal repeat codings), each scoring one named coordinate's published 0.95 interval against its closed-form truth; every estimator, functional and interval label is a literal in the source and no label depends on a simulated outcome.",
    "measurement_composition_horizon_measurement.rs": "Four source-fixed designs of the horizon composition interval on one two-lag linear law (cumulative effect and horizon contrast, joint block bootstrap and block-weight draws), each at the 0.95 level against the closed-form composed truth with static record keys.",
    "local_designs_measurement.rs": "Nine source-fixed local-ratio designs (fuzzy jump and kink at the MSE-optimal bandwidth, fuzzy jump at a declared bandwidth with the density test, sharp jump and kink in calendar time under AR(1) errors in bootstrap and block-posterior form, fixed-bandwidth Bayesian jump and kink on the model's own local-linear likelihood), each scoring the route's published 0.95 interval (and the 0.90 quantiles of the same posterior draws) against the generated ratio with static record keys; no label, bandwidth or level is chosen from outcomes.",
    "joint_response_measurement.rs": "Sixteen source-fixed joint-response designs (nine native designs in frequentist and Bayesian form, three held-out randomized selections at exact ties, near ties and a separated winner, one continuous structural selection, the reference decomposition against static and two-period worlds, and the experiment update), each scoring the interval the result publishes for one prespecified target at one 0.95 level with static record keys; the conformal contrast and both decomposition regions are held one-sided because they are Bonferroni constructions; a replicate whose runtime key leaves the cell's support condition is a skip, never a relabelled record.",
    "bounds_association_measurement.rs": "Ten source-fixed designs of the binary-instrument bounds and of the descriptive association: the Imbens-Manski row-bootstrap interval and the endpoint posterior quantiles of the bounds, each held one-sided against the true sharp lower and the true sharp upper bound of a known response-type mixture (an interval built for the whole identified set over-covers by construction), and the slope of a linear regression in six forms (standard error at the normal quantile and resampling spread for rows and for one autoregressive series, the conjugate marginal and the block Bayesian bootstrap), each scoring the one interval the route states at one 0.95 level against the population slope with static record keys on the design axes; no label, level or endpoint is chosen from outcomes.",
    "panel_did_measurement.rs": "Ten source-fixed difference-in-differences designs (the staggered rollout's simple aggregate under three estimators, both comparisons and both resampling schemes; the covariate-adjusted two-period effect under three nuisance methods; the augmented panel with the true predictions supplied; the rollout's Bayesian bootstrap and the two-period Normal-Inverse-Gamma posterior), each scoring the route's published 0.95 interval against the generated effect with static record keys; no label, estimator or level is chosen from outcomes.",
    "synthetic_control_measurement.rs": "Eight source-fixed synthetic-control designs (the donor-weight posterior's average effect; the predictive path's average, first and last post period; the conformal set of the first and last post period and of a constant effect at permutation counts that are multiples of twenty; the placebo-variance interval of three staggered adoptions among exchangeable units), each scoring the route's published 0.95 interval against the generated effect with static record keys; no label, period or level is chosen from outcomes. For the Bayesian predictive average reserve a second construction slot for the within-path average on the independent fixed stream xor 0x5041544800000000. The original marginal-average slot and observations are retained. Donors and post horizon are fixed inside each group, pre-treatment periods index its three planned grid looks, and returned-interval counts add no hypothesis.",
    "joint_panel_measurement.rs": "Source-fixed joint-panel designs (reviewed and broader Michaelis-Menten and Hill families, finite-lag and time-varying specifications, prepared joint response) whose record names are the literal test names fixed by the two test macros, each scored at the one declared 0.95 level against a closed-form or prior-drawn truth; no outcome selects a design, test or level.",
    "discovery_statements_measurement.rs": "Ten source-fixed structure-search designs (order-MCMC, structure-MCMC, CI-screened, ancestral-graph class, exact edge-marginal and bounded-lag template posteriors) on fixed linear laws with a known true structure class or a prior-drawn indicator, one literal test-named credible-set tally at the declared level each; no outcome selects a search, structure or level.",
    "panel_did_range_measurement.rs": "Two source-fixed difference-in-differences range designs (the two-period posterior at its row floor and the augmented panel with in-sample nuisance fits) with a closed-form truth and one declared 0.95 level; the design axes and test names are literal.",
    "synthetic_control_range_measurement.rs": "Ten source-fixed synthetic-control range designs (predictive-path intervals and conformal sets at one and three post periods) on the base design's panel with closed-form effects and literal pre-period counts chosen so the permutation size is exact; the design axes and test names are literal.",
    "bayesian_randomized_statements_measurement.rs": "Three source-fixed Bayesian randomized designs (finite-population Bernoulli arms under the sharp null and varying unit effects, and the cluster Bayesian bootstrap at twenty-five to forty-nine clusters per arm) with closed-form truths and the one declared 0.95 level; the design axes and test names are literal.",
    "bounds_association_range_measurement.rs": "Two source-fixed conjugate association designs at the literal prior scales 6 and 1000 on the base linear design with the population slope 2 and one declared 0.95 level; the scales are fixed before any run and no outcome selects a design or level.",
    "measurement_composition_statements_measurement.rs": "Twenty-five source-fixed measurement-correction and composition designs (categorical correction, regression calibration, SIMEX, temporal misclassification beyond two arms, composed sums, weighted sums, products and ratios) with closed-form truths and one declared 0.95 level; the design axes and test names are literal.",
    "temporal_routes_range_measurement.rs": "Four source-fixed sequential-contrast designs (ten balanced and eight unbalanced cross-fit folds, Wald and posterior intervals) on the base panel with the closed-form contrast 2.82 and one declared 0.95 level; the fold splits are literal cycles and the test names are literal.",
    "temporal_design_range_measurement.rs": "Four source-fixed regime-survival designs (horizons one and two, bootstrap and posterior intervals) on the base survival law with a truth simulated from that law and one declared 0.95 level; the horizons and test names are literal.",
    "delayed_entry_incidence_measurement.rs": "Six source-fixed two-cause randomized designs with independent delayed entry and either unweighted or fixed known censoring survival. Two score the pointwise 0.95 target-cause interval at horizon three, and four score the simultaneous 0.95 whole-grid bands for survival and incidence. A seventh source-fixed design scores the whole pre-entry standardized survival contrast under baseline-dependent entry and censoring at 1000, 2000 and 4000 observed subjects per arm, with exact source mixture weights and one censoring refit per same-subject bootstrap draw. The seven gates count every attempted study and treat absence of a supported publication as a miss. A prespecified closed-form curve at all observed grid points defines each binary whole-grid coverage event; no outcome selects a cause, horizon, method or record.",
    "bounds_association_statements_measurement.rs": "Fifteen source-fixed association designs (stratum mean and probability, logistic and Poisson slopes, Pearson and distance correlation, row and block bootstrap spread, Bayesian bootstrap, temporal stratum mean) with closed-form truths and one declared 0.95 level; the design axes and test names are literal.",
    "local_designs_statements_measurement.rs": "Seven source-fixed local-ratio designs (declared-bandwidth kink with diagnostics, temporal fuzzy jump, kink and step at the selected bandwidth, and their Bayesian counterparts) with a closed-form ratio truth and one declared 0.95 level; the design axes and test names are literal.",
    "temporal_routes_statements_measurement.rs": "One source-fixed sequential-regime design (the Bayesian-bootstrap posterior with cross-fitted Q predictions) on the base two-decision trial with the closed-form value 3.82 and one declared 0.95 level; the design axes and test name are literal.",
    "conjugate_routes_measurement.rs": "Nine source-fixed designs of the conjugate count routes and the select-then-estimate power priors (exceedance and rate under a stated or source-count prior drawn from itself; the Beta-Binomial, Gamma-Poisson and Gaussian-linear selections at a displaced truth for the uniform interval and a truth inside the declared bound for the bias-aware one), each scoring the one interval the route reports at the one declared 0.95 level against the drawn or fixed truth with literal record keys; no label, level, bound or truth is chosen from outcomes.",
    "graphless_wider_range_measurement.rs": "Source-fixed designs that repeat base designs of the cluster Bayesian bootstrap, synthetic control, panel difference-in-differences, binary-instrument bounds and association routes at support ranges the base grids do not reach (more clusters per arm, more donors, other post-period counts, pre-period counts that are not multiples of twenty, and sizes four times the base grid's largest); each scores the route's published 0.95 interval against the generated truth with static record keys, and no label, size or level is chosen from outcomes. For the Bayesian predictive average reserve a second construction slot for the within-path average on the independent fixed stream xor 0x5041544800000000. The original marginal-average slot and observations are retained. Donors and post horizon are fixed inside each group, pre-treatment periods index its three planned grid looks, and returned-interval counts add no hypothesis.",
    "bridge_transport_premise_measurement.rs": "One source-fixed pair of independent Gaussian source and target trial lines on a fixed surrogate design, differing by a known intercept. The 60/120/240-trial-per-scope grid refits both lines through the compiler and scores simultaneous Bonferroni 0.95 Wald discrepancy bands on five prespecified overlap points against the known target-minus-source line; the runtime design basis is bound before coverage is seen. No label or target is chosen from outcomes.",
    "cluster_sampling_assumption_union_measurement.rs": "One source-fixed design of independent Gaussian clusters, each contributing two correlated raw unit rows, with fixed assumption range [0,1]. The 60/120/240-row grid regenerates clusters, reruns 200 compiler-generated complete-cluster bootstrap resamples and recompiles the whole chain; the event is joint containment of the known set [1,2] at 0.95 under the bound cluster-design basis.",
    "continuous_chain_transport_measurement.rs": "One source-fixed randomized linear sequential DAG with independent structural errors and independent target baselines. The 120/240/480-unit grid scores the 200-resample paired arm-stratified 0.95 percentile whole-contrast interval against analytic truth 2; the runtime basis is bound and refusals are counted. No label or target is chosen from outcomes.",
    "event_count_measurement.rs": "One source-fixed exponential-kernel Hawkes cluster process simulated independently of the fitted model. The history windows are 128, 256 and 512 time units; the record scopes each point by its measured event counts. Each replicate refits the forecast (16 refits, 256 paths) and scores the 0.90 smoothed-rank count interval on a fixed two-unit window against the simulated future count; the runtime basis is bound before coverage is seen. The smoothed-rank construction, separately keyed, replaced inclusive nearest-rank quantiles after a measured over-coverage traced to their always-included tied boundary counts.",
    "graph_imputation_binary_cluster_measurement.rs": "Two source-fixed binary-target graph-imputation designs (randomized and pretreatment-confounded assignment) with MAR source outcomes and independent two-row target clusters. The 60/120/240-row grid reruns 40 whole-cluster target resamples of the full graph, imputation, transport, fit and decision schedule, each on its own imputation and posterior streams, and scores the 0.95 replicate order-statistic effect interval against known target-population truth; the runtime basis is bound before coverage is seen. The replicate order statistics over per-replicate streams replaced a forty-draw nearest-rank interval over one shared stream after measured under-coverage; the construction is keyed separately.",
    "graph_imputation_kernel_cluster_measurement.rs": "Two source-fixed continuous-target graph-imputation designs (randomized and pretreatment-confounded assignment) with MAR source outcomes and independent two-row target clusters. The 60/120/240-row grid reruns 40 whole-cluster target resamples of the full graph, imputation, mean-calibrated kernel transport, fit and decision schedule, each on its own imputation and posterior streams, and scores the 0.95 replicate order-statistic effect interval against known target-population truth; the runtime basis is bound before coverage is seen. The weakly informative prior (scale 10) replaced a scale-1 prior that shrank the effect, and the replicate order statistics over per-replicate streams replaced a forty-draw nearest-rank interval over one shared stream, after a measured coverage near one half; the construction is keyed separately.",
    "graph_imputation_kernel_transport_measurement.rs": "One source-fixed design with continuous source and target covariate frames, randomized binary treatment, MAR Gaussian outcomes and known linear effect modification. The 60/120/240-row grid reruns imputation, graph selection, kernel target standardization calibrated to the frame's covariate means, child posterior fit and utility, and scores the 0.95 target-frame interval (Rubin's rules with Barnard-Rubin degrees of freedom across the completed tables) against analytic truth conditional on the frame; the runtime basis is bound before coverage is seen. The weakly informative prior (scale 10) replaced a scale-1 prior that shrank the effect toward zero, and the mean measurement and pooled interval replaced the fixed-bandwidth ratio and mixture order statistics, after a measured coverage near one half; the construction is keyed separately.",
    "graph_imputation_mar_cluster_measurement.rs": "Four source-fixed declared-MAR target-cluster designs (binary or kernel target, randomized or confounded assignment) with a partially observed modifier whose known observation probability depends on an always-observed covariate. Each replicate refits the 40-resample graph-imputation transport and utility schedule, each resample on its own imputation and posterior streams, and scores the 0.95 replicate order-statistic interval against the analytic target-population effect under the bound runtime scope; labels come from the four fixed test functions. The selection targets covering every pretreatment covariate and the 100/200/400-row grid replaced a declaration every replicate refused as not S-admissible and a 60-row base point where a stratum could miss an arm; no coverage was scored under the old declaration.",
    "graph_imputation_predictive_measurement.rs": "Four source-fixed individual-outcome designs (Bernoulli or Gaussian outcome, control or active world) with MAR source outcomes and an independent binary target frame. Each replicate recompiles graph selection, imputation, transport, predictive worlds and the joint decision, checks the world-specific runtime basis and scores the 0.95 interval against a future individual drawn from the frame (its generated outcome when Gaussian, its known success probability when Bernoulli, pooled across the completed tables by Rubin's rules on the logit scale); labels come from the four fixed test functions. Scoring the success probability replaced scoring a future 0/1 outcome, which a [0,1] interval always covered, after a measured coverage of one, and a residual stream keyed by the execution seed replaced one fixed stream after measured under-coverage of the active world; the construction is keyed separately.",
    "graph_imputation_predictive_cluster_measurement.rs": "Four source-fixed predictive designs (Bernoulli or Gaussian outcome, control or active world) under independent two-row target clusters and a known response law. Graph, imputation and target predictive fit rerun across 40 whole-cluster resamples, each on its own imputation and posterior streams; a future population individual (its outcome when Gaussian, its success probability when Bernoulli) and the known-optimum decision are scored under their bound scopes; labels come from the four fixed test functions. Scoring the success probability replaced scoring a future 0/1 outcome after a measured coverage of one, and per-replicate streams replaced one shared stream; the construction is keyed separately.",
    "graph_narrow_cross_fitted_subsampling_policy_measurement.rs": "The source-fixed graph-checked three-fold policy design of graph_narrow_cross_fitted_policy_measurement on a near-tie outcome law. The 500/1000/2000-row grid reruns all folds with 100 half-sample subsamples and scores the basic subsampling 0.95 interval, with the finite-population sqrt(m/(n-m)) deviation scaling and (B + 1) p quantile positions, against the route's stated target, the population value of each realized fold policy weighted by its fold's share of the scored rows, after an independent replay. The target replaced the row-wise conditional means of the scored rows, and the scaling and positions replaced sqrt(m/n) and type-7 quantiles, after a measured coverage of one; the construction is keyed separately. No label or target is chosen by observed coverage.",
    "sampled_temporal_path_transport_measurement.rs": "One source-fixed finite-SCM mediation design with covariate shift; every cited source and target regime is sampled independently. The 20000/40000/80000-unit-per-regime grid scores the clamped paired-delta 0.95 whole-contrast interval against the finite oracle and binds the runtime basis; refusals are counted. One uniform draw per sampled unit replaced a sampler that redrew inside its binary search after most replicates were refused for unseen cells; no coverage was scored under the old sampler's law.",
    "trial_ipw_predictive_measurement.rs": "One source-fixed known-randomization trial and independent target units sharing a Gaussian outcome law with a known treatment effect. Each replicate fits the normalized IPW predictive decision, scores the 0.95 nearest-rank treated-outcome interval against a fresh target outcome, checks the exact interval basis and action-choice scope, and reports the true-optimum choice rate.",
    "validated_linear_adjustment_measurement.rs": "Six source-fixed explicit or accepted DAG and validation variants share a Gaussian threshold-confounding study with true ATE 1.75. Each scores the reported 0.95 interval and a separate point accuracy criterion of absolute error at most 0.5. Case labels, the 200/400/800 sample grid, truth and cutoffs are fixed in source before measurement.",
    "assessed_bridge_posterior_decision_reference.rs": "Two fixed decision performance studies, with one declared non-interval product and one rate target each. The posterior study alternates two planted target intercepts and independently samples Gaussian trial observations on a fixed grid. It compares the published expected-regret choice to the analytic optimum under the planted target line and transferred source innovation. The affine study alternates two separated intercept ranges and scores the native transported utility and selected action against the exact moments of the fixed source law. Each study uses its own fixed seed domains, source declaration and typed owner.",
    "mz_transport_point_reference.rs": "One source-fixed exact MZ point study. Each seed varies shared latent-bit probabilities in the complementary two-source SCM and alternates the contrast sign. The live publisher returns both complete target laws and their active-minus-baseline risk difference, all scored against the closed-form target readouts at absolute tolerance 1e-12 under the fixed exact point criterion.",
    "temporal_path_specific_measurement.rs": "One source-fixed direct effect: the time-ordered path transport of the covariate-shift mediation model has target probabilities 1/2 and 23/64 and contrast 9/64. The label is that literal contrast. No label is chosen from outcomes.",
    "transport_exact_measurement.rs": "One prespecified invariant binary threshold SCM family. Each seeded replicate draws both thresholds, passes the source laws to the native exact transport publisher and scores all four returned masses against the analytic target law at absolute tolerance 1e-12. There is no sampled outcome or interval; the fixed label and seed derive from the test definition.",
    "temporal_modality_measurement.rs": "Two source-fixed temporal pulse constructions on independent streams. Each replicate samples 64 independent groups at 48/64/128 time points per group, with AR(1) treatment and noise at coefficient 0.6 within each group. It runs the declared panel or multi-environment route, binds its own published analytic interval and scores the lag-one effect 1.35. Both modalities use a fixed explicit graph and no refutation, and each has its own exact source declaration.",
    "association_iv_bounds_measurement.rs": "Ten source-fixed repeated-sampling designs on the public facade at the 0.95 reported level. Six score graphless association slope intervals: sandwich, studentized row bootstrap and conjugate posterior on 200 independent rows against the population slope 2, and Newey-West, fixed-b circular-block bootstrap and block Bayesian bootstrap on a 200-point AR(1) series against slope 0.5. Four score the binary-instrument Imbens-Manski and Bayesian-bootstrap endpoint intervals (1000 rows, 400 draws) against the sharp lower and upper bounds of a known response-type mixture. Base sizes, seeds, truths, level and the one-sided endpoint role are literal in source; a refusal or withheld interval is a skip. No label is chosen from outcomes.",
    "chain_attached_decision_measurement.rs": "Three source-fixed exact fixtures with the literal label hand_value at level 0.95: the ordinary contract, the preference-set ranges and the certified route on a noiseless 240-dose table y = 0.5 + 1.5 t, plus one noisy sin-perturbed table, each scored against hand utilities (0.75 and 1.25, ranges over a stated price interval, a planted optimum). Each is one execution of fixed inputs, so there is no sample grid. No label or target is chosen from outcomes.",
    "chain_bridge_claim_measurement.rs": "Two source-fixed exact fixtures with the literal label hand_value at level 0.95: a Rogan-Gladen correction at sensitivity 0.9 and specificity 0.8 compared with (p - 0.2)/0.7, and a bridge of a fixed 4001-point normal grid (mean 1, sd 0.3) through 0.5 + 2x compared with closed-form means and variances (independent and covariance-declared uncertain maps). Monte Carlo tolerances are stated in source (six standard errors on the mean, ten percent on the variance). No label or target is chosen from outcomes.",
    "chain_component_decision_measurement.rs": "Two source-fixed repeated-sampling designs on one cyclic Gaussian system (planted coupling 0.3, noise sd 0.2, traffic clamped at 0 and 1). The 260-row grid redraws the training rows and reruns the complete compiled route each replicate. The scored 0.95 equal-tailed interval of the paired change in wishlists is compared with 0.3/0.8, and the bounded decision with logistic(1.625) - logistic(1.25). The runtime basis is bound before coverage is seen; failed replicates are skips. No label or target is chosen from outcomes.",
    "chain_decision_units_measurement.rs": "Four source-fixed exact fixtures with the literal label hand_value at level 0.95: two-state joint scenarios, supplied claims under two structures, and a preference set with literal ranges (A in [6, 10], B in [4.5, 5.5], and the 0.9-scaled structure). Each decision is compared with its hand value in one execution; there is no sample grid. No label or target is chosen from outcomes.",
    "chain_measured_exposure_measurement.rs": "Two source-fixed repeated-sampling designs of the same shared-misclassification scenario (exposure recorded at sensitivity 0.85 and specificity 0.9, 16 imputed columns, planted effect 2) on a 600-row base grid, one scoring the imputation unit and one the pooling unit on independent streams. Each scores the Rubin-pooled Student-t interval at the 0.95 reported level against the planted effect, with the route's own construction bound before coverage is seen. No label or target is chosen from outcomes.",
    "chain_posterior_interval_measurement.rs": "Two source-fixed exact fixtures with the literal label hand_value at level 0.95: the published equal-tailed interval of the five draws {3, 1, 4, 0, 2} against type-7 quantiles computed in the test from the sorted draws at masses 1/2, 0.8 and 0.2. No sampling and no grid. No label or target is chosen from outcomes.",
    "chain_source_inverse_measurement.rs": "Four source-fixed exact fixtures with the literal label hand_value at level 0.95: a cohort contrast on a noiseless fixture (weights 0.2, 0.3, 0.5), a transported response and its feasibility against a literal target, and observational scenarios on eight literal rows (P(y=1) = 1/2, P(y=1 | x=1) = 3/4). Each is compared with its hand value in one execution; there is no sample grid. No label or target is chosen from outcomes.",
    "composition_capability_measurement.rs": "Eleven source-fixed exact fixtures on finite enumerated laws (a posterior-draw interval is scored against the analytic quantiles of a known Gaussian posterior). Labels are literal strings passed at each call site, the level is the constant 0.95, and each fixture is one execution of fixed inputs with a stated tolerance, so there is no sample grid. No label or target is chosen from outcomes.",
    "counterfactual_capability_measurement.rs": "Five source-fixed exact fixtures with literal call-site labels at level 0.95: path-specific edge contrasts of a linear mediation SCM, the staged temporal executor against hand abduction, the finite-action inverse of E[Y | do(a)] = 1 + 2a >= 3, the mixed-source proof search against the enumerated P(Y=1 | do(X)), and a joint linear response contrast of 0.5. Truths follow from the declared laws; there is no sample grid. No label or target is chosen from outcomes.",
    "decision_capability_measurement.rs": "Six source-fixed designs. Five are exact fixtures with literal call-site labels at level 0.95 (retained panel posterior weights against the independently written Gaussian likelihood, a whole-subject bootstrap identity, a graph-imputation effect 2 + 1.5 mean(x), the Hawkes bridge). One repeated-sampling design scores the source-fixed 0.90 smoothed-rank count interval of the recursive-refit forecast against an exchangeable future count from an independent branching simulator (cutoff on the standard grid at 256, 16 refits). No label or target is chosen from outcomes.",
    "design_composition_measurement.rs": "Three source-fixed designs at the nominal 0.95 level with literal call-site labels. Two are one-execution exact fixtures against enumerated decision values (the four-row joint prior with EVSI 3/16 and EVPI 1/2, and the engine posterior rows worth 1/4, 1/2 and -9/40). One scores the Monte Carlo estimate over independent seeds, as a normal interval from its own reported standard error, for coverage of the trapezoid quadrature at 0.95. No label, target or threshold is chosen from outcomes.",
    "design_capability_measurement.rs": "Twelve source-fixed designs at the nominal 0.95 level with literal call-site labels. Eleven are one-execution exact fixtures against values derived beside the generator, with literal EVSI and EVPI constants, a weighted-draws belief valued by enumeration, and a finite-action decision against hand expected utilities. One is a seeded-replicate performance rate: the adaptive paired-draw ranker (candidates n = 1 and n = 4, two-point prior) must pick the closed-form larger EVSI in a fixed share of independently seeded rankings. No label, target or threshold is chosen from outcomes.",
    "discovery_capability_measurement.rs": "Four source-fixed designs. The collider decision rule on a 5x5x5 full-factorial table and the pooled posterior over four completed tables (against the equal-weight mixture of per-table exact posteriors) are exact fixtures with literal labels. The chain class posterior set (150-row base grid) and the one-lag template posterior (200-step base grid) score whether the smallest set of at least the stated mass holds the planted structure, with the literal label true_structure at the reported 0.95 level and the 0.90 gate level, one-sided at the lower edge. The planted structure is declared before sampling. No label or target is chosen from outcomes.",
    "estimate_capability_measurement.rs": "Thirty-eight source-fixed designs of three kinds. Hand-valued exact fixtures use literal labels at 0.95. Frozen-rule full-fit studies use a fixed cell table (model-based and HC0-HC3 covariances under homoskedastic or heteroskedastic residuals) with labels formed from cell and criterion, and rules stated in source (at least 2000 full fits, bias within 5 MCSE, size within 3 MCSE, power at least 0.9) on the standard grid. Repeated-sampling designs score intervals or points at fixed sizes and source-named levels (0.95; 0.90 and 0.95 pairs for the cohort-mean study; four AIPW ridge and lasso cells keyed by a literal case table) against generating values; derivative-band labels are the literal indices j=0..J. The declared-prior categorical posterior study has one static record key (no label): three declared levels with equal arms on the standard grid around 64 rows per level, truth the level-1 coefficient drawn from the stated normal-inverse-gamma prior, scored by the equal-tailed 0.95 posterior interval of level-1 minus the reference. Seeds, truths and tolerances are fixed in source. No label, level or target is chosen from outcomes.",
    "gcm_capability_measurement.rs": "Fifteen source-fixed designs: five exact fixtures (graph falsification pairs, squared-effect noise shares, path product 6, hard do(y=4) draws, rollout and detection references) and ten repeated-sampling designs on a fixed base grid scoring intervals and posteriors for coverage of closed-form targets. Labels come from literal arrays (noise_z, noise_t, noise_y, change_total, and so on), each tallied at both the 0.95 reported level and the 0.90 gate level. Truths follow from the declared laws. No label, level or target is chosen from outcomes.",
    "joint_law_pairing_measurement.rs": "Two source-fixed exact fixtures with the literal label hand_value at level 0.95: two world branches of one retained cyclic family (8 posterior draws) must publish aligned joint laws whose columns equal the branches' own draws row for row, and paired laws must sit side by side as columns. There is no sampling or grid. No label or target is chosen from outcomes.",
    "measurement_capability_measurement.rs": "Three source-fixed exact fixtures with the literal label known_truth at level 0.95: pooled differential transport of six sources validated at sensitivity 0.9 and specificity 0.85 (corrected prevalence 0.3), continuous SIMEX on X ~ N(0, 1) with measurement variance 0.25 (corrected slope 2), and a measured-exposure structure effect (4000 rows, 800 validation rows, tolerance 0.35) against the closed-form kernel-weighted effect 1.5 + 0.5z. Each is a single tolerance comparison, so there is no sample grid. No label or target is chosen from outcomes.",
    "preference_capability_measurement.rs": "Four source-fixed designs. The certified trade-off enclosure, the BCa recovery against an every-row delete-one reference and the effect-constancy consumers are exact fixtures with the literal label known_truth at 0.95. One repeated-sampling design (grid base 200 records) draws a single decider's three-option logit choices at consistency 1 and trade-off 1.5 and scores the 0.95 Wald interval for 1.5 under the runtime calibration basis. No label or target is chosen from outcomes.",
    "provider_callback_measurement.rs": "Four source-fixed exact fixtures with the literal label hand_value at level 0.95: each runs a deterministic callback with a known return through one route and requires the published values to equal the provider's returned values exactly, one execution each. There is no sampling or grid. No label or target is chosen from outcomes.",
    "recalculation_capability_measurement.rs": "Sixteen source-fixed designs at level 0.95. Thirteen are one-execution exact fixtures on finite laws with literal call-site labels. Two score the studentized and basic paired-effect intervals of the temporal recalculation on a binary two-step shared-shock law against the enumerated dynamic effect (grid base 128, fixed seeds), and one scores the prepared score-retarget interval at 800 rows against the tilted effect of a confounded logistic design. No label or target is chosen from outcomes.",
    "remaining_capability_measurement.rs": "Nine source-fixed exact fixtures with the literal label hand_value at level 0.95, each on a law fixed by enumeration or by the route's own definition (uncertain initial state, new-period refresh, Cochran's Q, synthetic-control convex combination, maximin and admissibility choices, the robust verdict, a unit change, repeated-measures weighting). There is no sample grid. No label or target is chosen from outcomes.",
    "resampled_sampling_assumption_union_measurement.rs": "Five source-fixed repeated-sampling designs of the compiler-owned assumption unions (stratified-cluster, stratified moving-block, moving-block, supplied whole-chain, panel-block). Each draws raw rows about 1 with the fixed bias range [0, 1], so the true set is [1, 2], reruns the complete 200-replicate chain per outer sample and scores simultaneous coverage of both endpoints at the 0.95 reported level. Truths, grids, seeds and level are literal in source; no label or target is chosen from outcomes.",
    "retained_sensitivity_capability_measurement.rs": "Twenty-one source-fixed exact fixtures with the literal label hand_value at level 0.95: each calls a retained sensitivity range on a fixture with a known generating law and scores it against a value written in the test without the kernel (normal equations, E-value, robustness value, indirect effect, the stratified contrast at Lambda = 1, posterior-draw quantiles, MSM period parameters). One execution per fixture, no sample grid. No label or target is chosen from outcomes.",
    "sensitivity_capability_measurement.rs": "Two source-fixed repeated-sampling designs of the joint sensitivity endpoint interval: the conservative endpoint percentile bootstrap (199 refits, 0.95) over a 400-row base grid with a fixed binary law. The zero box is two-sided against the baseline 0.37 and the positive box (fraction 0.05) is one-sided at the upper edge against the true extremal vertex. Fractions, sides, truths and level are literal in source. No hypothesis is chosen from outcomes.",
    "transport_capability_measurement.rs": "Source-fixed designs at level 0.95, each a single run with no sample grid. Point and decision products (shared-row covariance, conjugate Gaussian joint posterior, learned posterior, discovered-class estimates, transport grid, mechanism composition) are exact fixtures with the literal label hand_value against enumerated or closed-form values. Interval products (smoothed dose, outcome posterior, learned contrasts, temporal dependent interval) are scored by seeded repeated sampling at one fixed size against a known generating value; a replicate that withholds its interval is a skip. Sizes, seeds, truths and bootstrap counts are literal in source. No label or target is chosen from outcomes.",
    "joint_sensitivity_measurement_engineering.rs": "Engineering test, not published measurement: it checks the calibration truth is the extremal vertex of the exact law and that the one-sided assertion accepts over-coverage and refuses a shortfall. Its single tally is a synthetic record of literal counts fed to the acceptance rule; nothing is measured.",
    "measurement_binding_engineering.rs": "Engineering test of the tally and binding machinery, not published measurement: literal keys (fixed_tally_arithmetic, point_accuracy_protocol_fixture, validation_test) at 0.95 and 0.90 on hand-written intervals check owner exclusivity, record identity, validation versioning, mixed-replicate rejection and that point performance fabricates no interval. No label, level or target comes from an outcome.",
    "mixture_interval_measurement_engineering.rs": "Engineering test, not published measurement: its only tally is a synthetic 0.90 rule tally of literal counts checking the coverage band, recheck and precision-floor arithmetic; the rest are fixed-fixture checks of enumerated completions, atoms, unidentified mass and shared-block covariance. Nothing is scored for publication.",
    "refuter_error_rates_measurement_engineering.rs": "Engineering test, not published measurement: its single tally records three literal outcomes to show that refuter decision rates bind the refuter with interval method none, carry no mean length and publish no record id. Nothing is measured.",
    "sample_split_parent_set_effect_measurement_engineering.rs": "Engineering test, not published measurement: three tallies named in the test at the source-fixed level summarize the denominators, refusals, widths and recovery of one fixed run (2000 base rows, log-shift 1.0) so the test can assert those are published. They produce no record; nothing is chosen from outcomes.",
    "static_measurement_engineering.rs": "Engineering test, not published measurement: the only tally labels the three mediation contrasts with the literal total, direct and mediated to check they are keyed apart on one dataset; no replicate is scored. The rest are fixed-fixture pins of the shared data laws and CPDAG completions.",
    "weighted_interval_measurement_engineering.rs": "Engineering test, not published measurement: tallies only read record identities, with the label taken from the construction the route reports (population_linear or regression_linear_hc3) and probes on the fixed identity_probe design. Its fixed-seed sanity bound (every centre within 0.12 of the population effect) is a regression assertion read against fixed-seed output, not a published tally or hypothesis.",
}
PATH_REVIEW = {
    "crates/antecedent-io-core/src/calibration.rs": "Runtime measurement lookup and its test fixtures; no Monte Carlo family producer.",
    "crates/antecedent/tests/common/measurement_design_counts.rs": "Reports auxiliary counts and tests nominal coverage at four exact 40-donor panel designs on an independent stream. Their final look, precision and simultaneous equivalence bounds are fixed before validation. The second sequential tally sums refusals and has no independent statistical assertion or coverage record.",
    "crates/antecedent/tests/common/measurement.rs": "Shared tally definition plus bounded unit fixtures; actual named hypothesis labels/levels come from audited caller sources.",
    "crates/antecedent-estimate/src/bayesian/tests.rs": "Four fixed conjugate temporal coverage designs with literal tally names at the source-fixed 90% level; the equal-tailed interval rule is fixed before simulation.",
    "crates/antecedent-estimate/src/dml.rs": "Four fixed learner methods with literal tally names at the fixture's declared nominal level; one source-fixed DGP and truth.",
    "crates/antecedent/tests/common/grid_cell.rs": "The shared driver fixes the scorer, target list, labels, and variant order before running replicates. Each variant executes and scores its own result. Published interval and point checks are separate tallies, usually at the published 95% level and a caller-fixed minimum point success rate. Legacy two-level tests may also reconstruct 90% intervals, which cannot receive publication credit.",
    "crates/antecedent/tests/common/measured_scalar.rs": "Shared binder only: it builds no tally and fixes no label, level or target. It copies the construction a measured route itself publishes (its calibration basis and scope) onto the caller's tally, owned by the capability unit the caller names, so a test cannot record a construction the route does not report. Labels, levels and targets come from the audited callers.",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def producer_calls(text: str, labels: bool = True) -> list[dict]:
    source = lex(text)
    out = []
    pattern = (
        r"\.labelled\s*\("
        if labels
        else r"\bCoverageTally\s*::\s*(?:new|for_record)\s*\("
    )
    for match in re.finditer(pattern, source.skeleton):
        start = match.end()
        depth = 1
        end = start
        while end < len(source.skeleton) and depth:
            char = source.skeleton[end]
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            end += 1
        if depth:
            raise ValueError("unclosed label producer")
        argument = source.kept[start : end - 1].strip()
        out.append(
            {
                "line": text.count("\n", 0, match.start()) + 1,
                "call": source.kept[match.start() : start].strip(),
                "argument": argument,
            }
        )
    return out


def labelled_calls(text: str) -> list[dict]:
    return producer_calls(text)


def _source_paths(root: Path, sha: str | None) -> list[str]:
    if sha:
        result = subprocess.run(
            ["git", "grep", "-l", "CoverageTally", sha, "--", "crates"],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode not in (0, 1):
            raise ValueError(result.stderr.strip())
        return sorted(
            line.partition(":")[2]
            for line in result.stdout.splitlines()
            if line.endswith(".rs")
        )
    return sorted(
        path.relative_to(root).as_posix()
        for path in (root / "crates").rglob("*.rs")
        if "CoverageTally" in path.read_text(encoding="utf-8")
    )


@cache
def _immutable_source(root: Path, path: str, sha: str) -> bytes:
    return subprocess.check_output(
        ["git", "show", f"{sha}:{path}"], cwd=root, stderr=subprocess.DEVNULL
    )


def read_source(root: Path, path: str, sha: str | None = None) -> bytes:
    if sha and path == GATE_PATH:
        for candidate in (path, *EARLIER_PATHS[GATE_PATH], *EARLIER_GATE_PATHS):
            try:
                return _read_source_at(root, candidate, sha)
            except subprocess.CalledProcessError:
                if candidate == EARLIER_GATE_PATHS[-1]:
                    raise
    return _read_source_at(root, path, sha)


# Earlier names of the frozen family's files (newest first): a commit from before a move
# holds them there, and its record is read from that commit.
EARLIER_PATHS = {
    MANIFEST_PATH: (
        "assurance/measurement/calibration_family_manifest.json",
        "scripts/calibration_family_manifest.json",
    ),
    AUDIT_PATH: (
        "assurance/measurement/calibration_family_labels.json",
        "scripts/calibration_family_labels.json",
    ),
    GATE_PATH: (
        "assurance/measurement/calibration_groups.toml",
        "parity/calibration_groups.toml",
    ),
    allocations.PATH: (
        "assurance/measurement/calibration_decision_allocations.json",
        "parity/calibration_decision_allocations.json",
    ),
    ACCEPTANCE_PATH: ("parity/acceptance_manifest.toml",),
    "assurance/measurement/measurement_decision.py": (
        "assurance/measurement/calibration_decision.py",
        "scripts/calibration_decision.py",
    ),
}


def _read_source_at(root: Path, path: str, sha: str | None) -> bytes:
    if sha:
        candidates = (path, *EARLIER_PATHS.get(path, ()))
        for candidate in candidates:
            try:
                # Cache complete object identities; mutable refs and live files stay fresh.
                if re.fullmatch(r"[0-9a-f]{40}", sha):
                    return _immutable_source(root.resolve(), candidate, sha)
                return subprocess.check_output(
                    ["git", "show", f"{sha}:{candidate}"],
                    cwd=root,
                    stderr=subprocess.DEVNULL,
                )
            except subprocess.CalledProcessError:
                if candidate == candidates[-1]:
                    raise
    return (root / path).read_bytes()


def reviewed_label_audit(root: Path = ROOT) -> dict:
    sources = []
    for path in _source_paths(root, None):
        data = read_source(root, path)
        calls = labelled_calls(data.decode())
        review = (
            PATH_REVIEW.get(path)
            or LABEL_REVIEW.get(Path(path).name)
            or SOURCE_REVIEW.get(Path(path).name)
        )
        if not review:
            raise ValueError(
                f"new tally producer/consumer requires explicit source-fixed-family review: {path}"
            )
        sources.append(
            {
                "path": path,
                "sha256": _sha(data),
                "labelled_calls": calls,
                "constructor_calls": producer_calls(data.decode(), labels=False),
                "review": review,
            }
        )
    return {
        "schema": SCHEMA,
        "reviewed_cell_cap_per_group": decision.CELL_CAP,
        "review_scope": "Frozen coverage compatibility hypotheses; every level/label is a separate cell. Labels and procedures are fixed before their current prospective validation outcomes; method revisions informed by older data require an independent registered domain and a distinct cumulative hypothesis slot.",
        "source_possible_cap_invariant": "Every group/grid has at most256 source-possible asserted cells across all branch outcomes and registered looks, including recordless, conditionally empty and alternate-confidence tallies. Runtime emitted-count enforcement only complements this source review.",
        "transitive_provider_review": "Caller-provided labels, target names and levels were reviewed at fixed test/query construction sites. Imported functional enums and numeric helper values describe fixed algorithms; none select a coverage hypothesis from the current prospective validation outcomes. Older development evidence may motivate a separately allocated method revision before its independent validation. The direct constructor/label footprint and named reviews are an audited invariant, not an automated transitive dataflow proof.",
        "prospective_validation_domain": decision.DOMAIN,
        "historical_cardinality_audit": {
            "source_sha": "c30e10304f4bd85a01ad81dd133a360ddc95c2f1",
            "group": "temporal_response_measurement",
            "maximum_distinct_tally_ids": 135,
            "source_possible_upper_bound": 162,
            "source_possible_derivation": "42 curve +24 persistent-treatment +6 intervention +6 sequence +6 Bayesian-intervention +8 selected-observation +6 observation-sequence +10 horizon-dependent +18 CPDAG atom +36 PAG atom cells; adjustment labels range over all fixed-graph eligible subsets, including unobserved subsets.",
            "basis": "Source-defined construction cardinality only; observed coverage values were not used to choose the cap.",
        },
        "sources": sources,
    }


def source_validation_domain(root: Path = ROOT, sha: str | None = None) -> str:
    """Bind historical metadata to its measured source's literal domain declaration."""
    if sha is None:
        return decision.DOMAIN
    tree = ast.parse(
        read_source(root, "assurance/measurement/measurement_decision.py", sha)
    )
    declarations = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "DOMAIN"
            for target in node.targets
        )
    ]
    if len(declarations) != 1 or not isinstance(declarations[0], ast.Constant):
        raise ValueError("measured source lacks one literal validation domain")
    domain = declarations[0].value
    if not isinstance(domain, str) or domain not in decision.DOMAINS:
        raise ValueError("measured source declares an unregistered validation domain")
    return domain


def validate_label_audit(
    audit: dict, root: Path = ROOT, sha: str | None = None
) -> None:
    if (
        audit.get("schema") != SCHEMA
        or audit.get("reviewed_cell_cap_per_group") != decision.CELL_CAP
        or audit.get("prospective_validation_domain")
        != source_validation_domain(root, sha)
    ):
        raise ValueError("unknown source-fixed label audit")
    sources = audit.get("sources")
    if not isinstance(sources, list) or [
        row.get("path") for row in sources
    ] != _source_paths(root, sha):
        raise ValueError(
            "tally producer footprint changed; explicitly review the complete source family"
        )
    for row in sources:
        data = read_source(root, row["path"], sha)
        if (
            row.get("sha256") != _sha(data)
            or row.get("labelled_calls") != labelled_calls(data.decode())
            or row.get("constructor_calls")
            != producer_calls(data.decode(), labels=False)
            or not row.get("review")
        ):
            raise ValueError(f"source-fixed label review is stale: {row['path']}")


# These studies replaced one fixed fixture with an independent repeated-sampling
# design at three sizes. The changed hypotheses receive new slots. Their previous
# once-only slots remain reserved, and earlier manifests retain their original roster.
GRID_REALLOCATIONS = {
    1920: (
        2692,
        "grid_functional_effect_measurement: counterfactual_dag_given_none_frequentist_point",
    ),
    1921: (
        2693,
        "grid_functional_effect_measurement: counterfactual_dag_given_validation_frequentist_point",
    ),
}


def group_slots(table: dict, declarations: dict[int, dict] | None = None):
    """Yield each permanent family slot; reserved slots have no runnable study."""
    rows = table["group"]
    reserved = list(table.get("reserved_group_indices", []))
    declarations = dict(declarations or {})
    for index, (replacement, label) in GRID_REALLOCATIONS.items():
        row = declarations.get(index)
        if row is not None and row["grid"] and row["label"] == label:
            if replacement in declarations:
                raise ValueError(f"new grid slot {replacement} is already occupied")
            declarations[replacement] = declarations.pop(index)
            reserved.append(index)
    size = len(rows) + len(reserved) + len(declarations)
    if any(type(i) is not int or not 1 <= i <= size for i in reserved) or len(
        set(reserved)
    ) != len(reserved):
        raise ValueError("invalid reserved measurement group indices")
    unused = set(reserved)
    if any(not 1 <= index <= size or index in unused for index in declarations):
        raise ValueError(
            "source measurement group slots must fill migrated slots or append contiguously"
        )
    labels = {row["label"].translate(str.maketrans(" /:", "___")) for row in rows}
    targets = {}
    for row in rows:
        targets.setdefault(
            (row["package"], row["target"], bool(row["ignored"])), []
        ).append(row)
    for index in sorted(declarations):
        row = declarations[index]
        label = row["label"]
        safe = label.translate(str.maketrans(" /:", "___"))
        key = (row["package"], row["target"], row["ignored"])
        peers = targets.setdefault(key, [])
        if safe in labels or any(
            "tests" not in peer or row["tests"][0] in peer["tests"] for peer in peers
        ):
            raise ValueError(
                f"{label}: source measurement group overlaps an existing group"
            )
        labels.add(safe)
        peers.append(row)
    active = iter(rows)
    for index in range(1, size + 1):
        if index in unused:
            yield index, None
        elif index in declarations:
            yield index, declarations[index]
        else:
            yield index, next(active)


def gate_roster(
    gate: bytes, acceptance: bytes, declarations: dict[int, dict] | None = None
) -> list[dict]:
    """The complete roster: the group table's rows, or an earlier shell driver's dry run."""
    if not gate.startswith(b"#!"):
        import tomllib

        slots = group_slots(parse_toml(gate.decode("utf-8")), declarations)
        groups = [
            {"index": i, "label": row["label"], "grid": bool(row["grid"])}
            if row is not None
            else {"index": i, "label": f"reserved slot {i}", "grid": False}
            for i, row in slots
        ]
        return _complete_roster(groups)
    if declarations:
        raise ValueError("source measurement groups require the frozen TOML roster")
    # Execute only the earlier driver's dry-run path in a scratch source tree.
    # This obtains the complete roster even when the caller selected a shard.
    with tempfile.TemporaryDirectory(prefix="measurement-family-") as directory:
        root = Path(directory)
        (root / "scripts").mkdir()
        (root / "parity").mkdir()
        (root / EARLIER_GATE_PATHS[0]).write_bytes(gate)
        # The earlier driver reads the acceptance manifest under its earlier name.
        for path in (ACCEPTANCE_PATH, *EARLIER_PATHS[ACCEPTANCE_PATH]):
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(acceptance)
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(
                ("ANTECEDENT_MEASUREMENT_", "ANTECEDENT_CALIBRATION_")
            )
        }
        # The earlier driver reads its settings under the earlier vocabulary.
        env.update(
            ANTECEDENT_CALIBRATION_DRY_RUN="1",
            ANTECEDENT_CALIBRATION_NSIM="400",
            ANTECEDENT_CALIBRATION_RECHECK_NSIM="2000",
        )
        result = subprocess.run(
            ["bash", str(root / EARLIER_GATE_PATHS[0])],
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )
    grid = {
        int(m.group(1))
        for m in re.finditer(r"^grid (\d+)$", result.stdout, re.MULTILINE)
    }
    groups = [
        {"index": int(m.group(1)), "label": m.group(2), "grid": int(m.group(1)) in grid}
        for m in re.finditer(r"^group (\d+): (.+)$", result.stdout, re.MULTILINE)
    ]
    return _complete_roster(groups)


def _complete_roster(groups: list[dict]) -> list[dict]:
    if (
        not groups
        or [g["index"] for g in groups] != list(range(1, len(groups) + 1))
        or len({g["label"] for g in groups}) != len(groups)
        or len({g["label"].translate(str.maketrans(" /:", "___")) for g in groups})
        != len(groups)
    ):
        raise ValueError("the gate did not give a complete unique source roster")
    return groups


def build_manifest(root: Path = ROOT, audit: dict | None = None) -> dict:
    from measurement_source_groups import source_groups

    audit = audit or json.loads((root / AUDIT_PATH).read_text(encoding="utf-8"))
    validate_label_audit(audit, root)
    gate = read_source(root, GATE_PATH)
    acceptance = read_source(root, ACCEPTANCE_PATH)
    declarations = source_groups(root)
    manifest = {
        "schema": SCHEMA,
        "decision_protocol": decision.ID,
        "validation_domain": decision.DOMAIN,
        "family_alpha": decision.ALPHA,
        "family_grid_points": decision.GRID_POINTS,
        "cell_cap_per_group": decision.CELL_CAP,
        "looks": [dict(x) for x in decision.LOOKS],
        "gate_sha256": _sha(gate),
        "acceptance_sha256": _sha(acceptance),
        "label_audit_sha256": decision.digest(audit),
        "groups": gate_roster(gate, acceptance, declarations),
    }
    if declarations:
        manifest["source_groups_sha256"] = decision.digest(declarations)

    if decision.DOMAIN != decision.LEGACY_DOMAIN:
        manifest["hypothesis_allocations_sha256"] = allocation_digest(
            root, None, manifest["groups"]
        )
    return manifest


def original_roster(root: Path = ROOT) -> list[dict]:
    """The complete roster of the original frozen family, read from its immutable source."""
    manifest = json.loads(read_source(root, MANIFEST_PATH, allocations.ORIGINAL_SOURCE))
    return manifest["groups"]


def allocation_digest(root: Path, sha: str | None, groups: list[dict]) -> str:
    """Digest of the cumulative allocation receipt, validated against the original roster.

    The receipt's risk budget, slot owners and indices belong to the original family
    (`allocations.ROSTER_DIGEST` is the digest of that roster, so it never moves when the
    gate gains a group). `groups`, the roster of the tree being frozen, only has to still
    contain every allocation owner by label."""
    raw = read_source(root, allocations.PATH, sha)
    allocations.validate(
        json.loads(raw), original_roster(root), source_validation_domain(root, sha)
    )
    owners = {allocations.GROUP, allocations.PAG_EXTENSION["group"]["label"]}
    if not {allocations.current_label(owner) for owner in owners} <= {
        allocations.current_label(group["label"]) for group in groups
    }:
        raise ValueError("an allocation owner group is absent from the gate roster")
    return _sha(raw)


def validate_manifest(
    manifest: dict, audit: dict, root: Path = ROOT, sha: str | None = None
) -> dict:
    from measurement_source_groups import source_groups

    validate_label_audit(audit, root, sha)
    gate = read_source(root, GATE_PATH, sha)
    acceptance = read_source(root, ACCEPTANCE_PATH, sha)
    declarations = source_groups(root, sha)
    # A frozen family is read under the protocol it names: an earlier family keeps its own
    # look table, and its records keep validating against it.
    protocol = manifest.get("decision_protocol")
    expected = {
        "schema": SCHEMA,
        "decision_protocol": protocol,
        "validation_domain": source_validation_domain(root, sha),
        "family_alpha": decision.ALPHA,
        "family_grid_points": decision.GRID_POINTS,
        "cell_cap_per_group": decision.CELL_CAP,
        "looks": [dict(x) for x in decision.looks_of(protocol)],
        "gate_sha256": _sha(gate),
        "acceptance_sha256": _sha(acceptance),
        "label_audit_sha256": decision.digest(audit),
        "groups": gate_roster(gate, acceptance, declarations),
    }
    if declarations:
        expected["source_groups_sha256"] = decision.digest(declarations)
    if expected["validation_domain"] != decision.LEGACY_DOMAIN:
        expected["hypothesis_allocations_sha256"] = allocation_digest(
            root, sha, expected["groups"]
        )
    if manifest != expected:
        raise ValueError(
            "family manifest differs from its complete frozen source roster/audit"
        )
    return decision.config_for_manifest(manifest)


@cache
def config_at_sha(sha: str, root: Path = ROOT) -> dict:
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("family provenance requires a full source SHA")
    manifest = json.loads(read_source(root, MANIFEST_PATH, sha))
    audit = json.loads(read_source(root, AUDIT_PATH, sha))
    return validate_manifest(manifest, audit, root, sha)


def followup_allocation(config: dict) -> tuple[str, dict] | None:
    """A new random domain spends only its explicitly reserved construction slot."""
    decision.validate_config(config)
    domain = config["validation_domain"]
    if domain in (decision.LEGACY_DOMAIN, decision.MEASUREMENT_DOMAIN):
        return None
    if domain == decision.HC3_DOMAIN:
        return allocations.GROUP, {
            "record_id": allocations.RECORD + "_variance_hc3",
            "functional": allocations.FUNCTIONAL + ".variance_hc3",
            "interval_method": "student_t_sandwich_effective_n",
            "se_kind": "hc3_sampling_weighted",
            "nominal": 0.95,
        }
    if domain == decision.PAG_DOMAIN:
        entry = allocations.PAG_EXTENSION
    elif domain == decision.PAG_CONFIDENCE_SET_DOMAIN:
        entry = allocations.PAG_CONFIDENCE_SET_EXTENSION
    else:
        raise ValueError("unallocated followup validation domain")
    return entry["group"]["label"], entry["new_slot"]


def validate_measurement_selection(config: dict, labels: list[str]) -> None:
    """Reject an unallocated new-domain group before build or numerical dispatch."""
    allocation = followup_allocation(config)
    if allocation is not None:
        if not labels or {allocations.current_label(label) for label in labels} != {
            allocations.current_label(allocation[0])
        }:
            raise ValueError(
                "followup validation domain permits only its allocated group"
            )
        if (config["family_groups"], config["family_cells"]) != (757, 581376):
            raise ValueError("followup validation changed the original risk budget")
        if (
            config["validation_domain"] == decision.HC3_DOMAIN
            and os.environ.get("ANTECEDENT_WEIGHTED_SPLIT_PROTOCOL", "3") != "3"
        ):
            raise ValueError(
                "HC3 validation requires its allocated protocol3 construction"
            )
        return
    if config["validation_domain"] == decision.MEASUREMENT_DOMAIN:
        # An ordinary measurement admits every group of the frozen current roster.
        current = json.loads(read_source(ROOT, MANIFEST_PATH))
        if not labels or not set(labels) <= {
            group["label"] for group in current["groups"]
        }:
            raise ValueError(
                "measurement group is absent from the frozen current roster"
            )
        return
    original = json.loads(read_source(ROOT, MANIFEST_PATH, allocations.ORIGINAL_SOURCE))
    roster = {group["label"] for group in original["groups"]}
    if not set(labels) <= roster:
        raise ValueError("legacy validation group is absent from the original roster")


def validate_measurement_construction(config: dict, label: str, record: dict) -> None:
    """No emitted foreign construction can inherit a reserved domain's evidence."""
    allocation = followup_allocation(config)
    if allocation is None:
        return
    expected_label, expected = allocation
    if allocations.current_label(label) != allocations.current_label(
        expected_label
    ) or any(
        record.get("id" if key == "record_id" else key) != expected[key]
        for key in ("record_id", "functional", "interval_method", "se_kind", "nominal")
    ):
        raise ValueError("unallocated construction in followup validation domain")


def current_config(root: Path = ROOT) -> dict:
    return validate_manifest(
        json.loads((root / MANIFEST_PATH).read_text(encoding="utf-8")),
        json.loads((root / AUDIT_PATH).read_text(encoding="utf-8")),
        root,
    )


# Published grid slots reviewed to run once. Every slot owns the cells of all
# `decision.GRID_POINTS` points whatever its grid flag, so dropping the two size looks
# spends no new risk and keeps the slot's hypothesis; a once slot never becomes a grid.
GRID_TO_ONCE_REVIEW = {
    1919: "Exact fixture: a fixed CPDAG table compared once per variant with the published point; the table does not depend on n or a seed, so size looks test nothing.",
    1920: "Exact fixture: a deterministic 500-row table compared once with the pinned expected point; size looks test nothing.",
    1921: "Exact fixture: one fixed 240-row table on the seeded validation-noise stream compared once with the generating effect 3 at tolerance 0.05; size looks test nothing.",
    1922: "Exact fixture: a fixed table with a literal three-atom graph posterior compared once with the pinned expected point; size looks test nothing.",
    1937: "Repeated sampling at a source-fixed size (30 clusters per arm) seeded by the replicate alone: the three grid points drew identical data, so the grid only duplicated one look.",
    1938: "Repeated sampling at a source-fixed size (40 rows per cell) seeded by the replicate alone: the three grid points drew identical data, so the grid only duplicated one look.",
    1939: "Repeated sampling at a source-fixed size (24 clusters per group) seeded by the replicate alone: the three grid points drew identical data, so the grid only duplicated one look.",
    1966: "The five contamination ranges use fixed finite mechanism laws. The same endpoints are checked against hand-computed extrema at every replicate; there is no sample-size axis.",
    1967: "Exact fixture: each literal published choice point is compared once with its published value; the sampled choice-share coverage stays the grid slot 1968.",
    1977: "Exact fixture: the deterministic exact-law envelope is checked once for containment instead of being repeated as replicates.",
    1978: "Exact fixture: fixed finite studies compared once with hand pooled values; it already ran one execution, three times over the grid.",
    1979: "The affine bridge reads one Gaussian source estimate with a fixed known SE of 0.05. Its scope is this fixed source law, with one prospective look schedule on the base seed stream.",
    1989: "Exact fixture: hand-computed score cases compared once; it already ran one execution, three times over the grid.",
    1990: "Exact fixture: a seeded split on a fixed generated table compared once with pinned reference tables; it already ran one execution, three times over the grid.",
    1991: "Exact fixture: one fixed ranking law compared once with the pinned reliability figures; the tiled sizes repeat the same frequencies, so size looks test nothing.",
    1992: "Exact fixture: the decision interval is compared once at the base sample size; the other sizes are checked in the test, so no size loses its check.",
    2325: "Exact fixture: the vector treatment study is a deterministic comparison of returned values, scored once at the base sample size; the other sizes are checked in the test, so no size loses its check.",
    2326: "Exact fixture: the categorical treatment study is a deterministic comparison of returned values, scored once at the base sample size; the other sizes are checked in the test, so no size loses its check.",
    2327: "Exact fixture: the categorical monotonicity study is a deterministic comparison of returned values, scored once at the base sample size; the other sizes are checked in the test, so no size loses its check.",
    1996: "Exact fixture: the five published effect points use literal row counts and seeds with explicit Rubin arithmetic comparisons. The base point preserves the established fixture.",
}


def _preserve_published_source_slots(previous: dict, current: dict) -> None:
    if "source_groups_sha256" not in previous:
        return
    if len(current["groups"]) < len(previous["groups"]):
        raise ValueError("published source calibration slots cannot be removed")
    for old, new in zip(previous["groups"], current["groups"]):
        reserved = f"reserved slot {old['index']}"
        # A renamed test target keeps its slots (`allocations.current_label`).
        old = {**old, "label": allocations.current_label(old["label"])}
        if old["grid"] and not new["grid"] and old["index"] in GRID_TO_ONCE_REVIEW:
            old = {**old, "grid": False}
        if old != new and (new["label"] != reserved or old["label"] == reserved):
            raise ValueError(
                f"published calibration slot {old['index']} cannot change owners or grid"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--ack-source-fixed-label-review", action="store_true")
    args = parser.parse_args()
    if args.refresh:
        if not args.ack_source_fixed_label_review:
            raise SystemExit(
                "refresh requires explicit --ack-source-fixed-label-review after reviewing finite label/target producers"
            )
        audit = reviewed_label_audit()
        manifest = build_manifest(audit=audit)
        prior = ROOT / MANIFEST_PATH
        if prior.is_file():
            _preserve_published_source_slots(json.loads(prior.read_bytes()), manifest)
        (ROOT / AUDIT_PATH).write_text(
            json.dumps(audit, indent=2) + "\n", encoding="utf-8"
        )
        (ROOT / MANIFEST_PATH).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    config = current_config()
    print(decision.canonical_json(config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
