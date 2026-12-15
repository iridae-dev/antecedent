//! Exact graphless design-family support predicate.
//!
//! A graphless design runs as a route the compiler lowers: the compiler's graphless routes
//! (`crates/antecedent/src/analysis/lowering/graphless_routes.rs`) name each route's key and
//! its run-time thresholds. The route table here (`data/graphless_routes.rs`) is generated
//! from those routes, so artifact verification reads the thresholds the compiler admitted
//! under, not a hand list. The claim published beside each route (its limitations, the tests
//! that verify it and the tests that carry it across releases) is composed from the statement beside its row in the compiler and
//! generated into `support_graphless_data.rs` by `scripts/generate_graphless_support.py`; it
//! never decides support. The facade's checked execution and artifact verification both decide
//! through [`GraphlessThresholds::admits`], so the two cannot drift apart.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "support_graphless_data.rs"]
mod data;

use data::CLAIMS;
use data::GraphlessClaimRow;

/// Exact graphless design, method, and inference claim to classify.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GraphlessSupportKey<'a> {
    /// Query family, such as `randomized_effect`.
    pub family: &'a str,
    /// Assignment design, such as `complete` or `cluster`.
    pub design: &'a str,
    /// Concrete estimator method; similar methods cannot inherit support.
    pub method: &'a str,
    /// Exact inference claim, including confidence level and pointwise scope.
    pub inference_claim: &'a str,
}

/// Graphless key for a sequential-DR interval at a declared decision horizon.
#[must_use]
pub const fn sequential_dr_key(periods: usize) -> Option<GraphlessSupportKey<'static>> {
    let design = match periods {
        2 => "known_sequential_randomized_two_period",
        3 => "known_sequential_randomized_three_period",
        4 => "known_sequential_randomized_four_period",
        _ => return None,
    };
    Some(GraphlessSupportKey {
        family: "longitudinal_regime",
        design,
        method: "subject_excluded_q_sequential_dr_scores",
        inference_claim: "conditional_q_pointwise_95_normal_interval",
    })
}

/// Graphless owner of a declared two-decision fitted-Q calibration law.
#[must_use]
pub fn fitted_q_key(design: &str) -> Option<GraphlessSupportKey<'static>> {
    let design = match design {
        "fitted_q_binary_baseline_h2_internal_crossfit_gaussian_v1" => {
            "fitted_q_binary_baseline_h2_internal_crossfit_gaussian_v1"
        }
        "fitted_q_binary_baseline_h2_external_split_gaussian_v1" => {
            "fitted_q_binary_baseline_h2_external_split_gaussian_v1"
        }
        _ => return None,
    };
    Some(GraphlessSupportKey {
        family: "longitudinal_regime",
        design,
        method: "fold_owned_subject_refit_percentile",
        inference_claim: "fixed_regime_value_pointwise_95_percentile_interval",
    })
}

/// Graphless owner of the declared fixed or learned four-schedule study.
#[must_use]
pub fn longitudinal_schedule_key(design: &str) -> Option<GraphlessSupportKey<'static>> {
    let (design, method, inference_claim) = match design {
        "fixed_schedule_family" => (
            "fixed_h2_four_schedules_vs_never_treat_gaussian_v1",
            "paired_schedule_score_max_t",
            "simultaneous_95_fixed_schedule_contrasts",
        ),
        "learned_schedule_unique_optimum" => (
            "learned_h2_four_schedules_unique_gaussian_v1",
            "held_out_schedule_value_and_paired_score_max_t",
            "pointwise_95_selected_value_and_simultaneous_95_optimum_set",
        ),
        "learned_schedule_tied_optima" => (
            "learned_h2_four_schedules_tied_gaussian_v1",
            "held_out_schedule_value_and_paired_score_max_t",
            "pointwise_95_selected_value_and_simultaneous_95_optimum_set",
        ),
        _ => return None,
    };
    Some(GraphlessSupportKey { family: "longitudinal_regime", design, method, inference_claim })
}

/// Graphless key of the inverse-probability regime value under declared action and retention
/// probabilities.
#[doc(hidden)]
pub const LONGITUDINAL_IPW_KEY: GraphlessSupportKey<'static> = GraphlessSupportKey {
    family: "longitudinal_regime",
    design: "known_sequential_randomized_declared_retention",
    method: "retention_weighted_sequential_ipw_scores",
    inference_claim: "pointwise_95_normal_interval",
};

/// Graphless key of the additive marginal structural model under known sequential
/// randomization.
#[doc(hidden)]
pub const LONGITUDINAL_MSM_KEY: GraphlessSupportKey<'static> = GraphlessSupportKey {
    family: "longitudinal_regime",
    design: "known_sequential_randomized_additive_msm",
    method: "stabilized_ipw_cr1_scores",
    inference_claim: "intercept_and_period_effects_pointwise_95_normal_intervals",
};

/// Graphless key of the two-period g-formula value under fixed, known outcome predictions.
#[doc(hidden)]
pub const FIXED_Q_G_FORMULA_KEY: GraphlessSupportKey<'static> = GraphlessSupportKey {
    family: "longitudinal_regime",
    design: "known_sequential_randomized_two_period",
    method: "fixed_known_q_g_formula_scores",
    inference_claim: "conditional_q_pointwise_95_normal_interval",
};

/// Fewest completed refits from which a stored fitted-Q percentile interval is read at all. A
/// fixed design choice; the route's own `min_interval_resamples` is the stricter count that
/// admits the interval.
#[doc(hidden)]
pub const FITTED_Q_MIN_COMPLETED_REFITS: usize = 99;

/// A fitted-Q interval is read only when at most one refit in this many requested was lost
/// (a loss share of 5%). A fixed design choice.
#[doc(hidden)]
pub const FITTED_Q_REFIT_LOSS_DIVISOR: usize = 20;

/// Observed design and inference support for an exact graphless support.
#[allow(
    clippy::struct_excessive_bools,
    reason = "each flag records a distinct observed support condition; they are not a state enum"
)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GraphlessAssignmentSupport {
    /// `unit`, `cluster`, or independent `sequence`, matched to the supported design.
    pub assignment_unit: &'static str,
    /// Number assigned to the treatment arm.
    pub treated: usize,
    /// Number assigned to the reference arm.
    pub control: usize,
    /// True only after the estimator actually published its 95% interval.
    pub interval_95_published: bool,
    /// Number of analyzed outcome rows.
    pub rows: usize,
    /// Number of separate randomization blocks or independent sequences.
    pub blocks: usize,
    /// Smallest realized assignment count in any block arm.
    pub min_block_arm: usize,
    /// Smallest realized count in any factorial cell.
    pub min_factorial_cell: usize,
    /// Smallest realized count across every named action.
    pub min_action_rows: usize,
    /// Smallest declared probability across every action and row.
    pub min_probability: f64,
    /// Smaller of the expected treated and expected control rows: the arm's summed known
    /// assignment probabilities. Zero when the design declares no per-row probabilities.
    pub min_expected_arm_units: f64,
    /// Number of distinct published pointwise intervals.
    pub reported_intervals: usize,
    /// Number of fitted pre-assignment ANCOVA covariates.
    pub covariates: usize,
    /// Whether every contrast named by the query has an interval.
    pub all_reported_intervals: bool,
    /// Realized matches for the evaluated policy and reference.
    pub policy_matches: usize,
    /// Realized reference matches.
    pub reference_matches: usize,
    /// Smallest held-out rank bin and observed arm count within a bin.
    pub min_bin_rows: usize,
    /// Smallest observed arm count within a held-out rank bin.
    pub min_bin_arm_rows: usize,
    /// Smallest fixed baseline group and observed compared-arm count.
    pub min_group_rows: usize,
    /// Smallest compared-arm count within a fixed baseline group.
    pub min_group_arm_rows: usize,
    /// Smallest local kernel window across fixed dose-policy targets.
    pub min_local_rows: usize,
    /// Smallest effective sample size across fixed dose-policy windows.
    pub min_effective_sample_size: f64,
    /// Largest normalized kernel weight across fixed dose-policy windows.
    pub max_normalized_weight: f64,
    /// Smallest observed-dose density across fixed dose-policy windows.
    pub min_dose_density: f64,
    /// Caller declares the supplied observed-dose density known, not fitted here.
    pub known_density: bool,
    /// Global action constraints do not couple subject recommendations.
    pub uncoupled_constraints: bool,
    /// Outcome nuisance predictions use declared disjoint training subjects.
    pub disjoint_nuisance_training: bool,
    /// Ranking training IDs are declared and disjoint from evaluation IDs.
    pub rank_ownership: bool,
    /// Every independent sequence has the same observed number of periods.
    pub balanced_sequences: bool,
}

/// Run-time thresholds the observed support of one graphless route must meet. A zero count,
/// a zero real, a `false` requirement and a zero maximum impose nothing.
#[allow(
    clippy::struct_excessive_bools,
    reason = "each requirement is an independent gate of the route, not a state enum"
)]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphlessThresholds {
    /// `unit`, `cluster`, or independent `sequence`: the unit the route's assignment is over.
    pub assignment_unit: &'static str,
    /// Fewest analyzed outcome rows.
    pub min_rows: usize,
    /// Fewest assignment units in each of the treatment and reference arms.
    pub min_assignment_units_per_arm: usize,
    /// Fewest randomization blocks or independent sequences.
    pub min_blocks: usize,
    /// Fewest assignments in any block arm.
    pub min_block_arm: usize,
    /// Fewest rows in any factorial cell.
    pub min_factorial_cell: usize,
    /// Fewest rows of any named action.
    pub min_action_rows: usize,
    /// Fewest distinct published pointwise intervals.
    pub min_reported_intervals: usize,
    /// Fewest realized matches of the evaluated policy.
    pub min_policy_matches: usize,
    /// Fewest realized reference matches.
    pub min_reference_matches: usize,
    /// Fewest rows in any held-out rank bin.
    pub min_bin_rows: usize,
    /// Fewest observed arm rows within any held-out rank bin.
    pub min_bin_arm_rows: usize,
    /// Fewest rows in any fixed baseline group.
    pub min_group_rows: usize,
    /// Fewest compared-arm rows within any fixed baseline group.
    pub min_group_arm_rows: usize,
    /// Fewest rows in any local kernel window.
    pub min_local_rows: usize,
    /// Fewest bootstrap replicates or posterior draws behind the published interval.
    pub min_interval_resamples: usize,
    /// Fewest subjects whose outcome is observed.
    pub min_observed_subjects: usize,
    /// Fewest subjects whose observed history follows the evaluated regime.
    pub min_matching_subjects: usize,
    /// Smallest effective sample size across the fixed dose-policy windows.
    pub min_effective_sample_size: f64,
    /// Smallest observed-dose density across the fixed dose-policy windows.
    pub min_dose_density: f64,
    /// Smallest expected treated and expected control rows.
    pub min_expected_arm_units: f64,
    /// Smallest absolute first-stage estimate over its standard error.
    pub min_first_stage_t: f64,
    /// Largest normalized kernel weight; zero imposes no maximum.
    pub max_normalized_weight: f64,
    /// Most fitted pre-assignment covariates; zero imposes no maximum.
    pub max_covariates: usize,
    /// Smallest declared probability across every action and row.
    pub min_probability: f64,
    /// Smallest declared probability of remaining under observation across every subject and
    /// period.
    pub min_censoring_probability: f64,
    /// Every contrast the query names has an interval.
    pub all_reported_intervals: bool,
    /// Global action constraints do not couple subject recommendations.
    pub requires_uncoupled_constraints: bool,
    /// Outcome nuisance predictions use declared disjoint training subjects.
    pub requires_disjoint_nuisance_training: bool,
    /// Ranking training ids are declared and disjoint from evaluation ids.
    pub requires_rank_ownership: bool,
    /// Every independent sequence has the same observed number of periods.
    pub requires_balanced_sequences: bool,
    /// The supplied observed-dose density or exposure probability is declared known.
    pub requires_known_density: bool,
}

/// One threshold of a route, for rendering the generated tables.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThresholdValue {
    /// A count.
    Count(usize),
    /// A real number.
    Real(f64),
    /// A requirement.
    Flag(bool),
}

impl ThresholdValue {
    /// Whether the threshold imposes nothing.
    #[must_use]
    pub fn is_unset(self) -> bool {
        match self {
            Self::Count(count) => count == 0,
            Self::Real(real) => real == 0.0,
            Self::Flag(flag) => !flag,
        }
    }
}

impl GraphlessThresholds {
    /// Thresholds that impose nothing, over independent units.
    pub const NONE: Self = Self {
        assignment_unit: "unit",
        min_rows: 0,
        min_assignment_units_per_arm: 0,
        min_blocks: 0,
        min_block_arm: 0,
        min_factorial_cell: 0,
        min_action_rows: 0,
        min_reported_intervals: 0,
        min_policy_matches: 0,
        min_reference_matches: 0,
        min_bin_rows: 0,
        min_bin_arm_rows: 0,
        min_group_rows: 0,
        min_group_arm_rows: 0,
        min_local_rows: 0,
        min_interval_resamples: 0,
        min_observed_subjects: 0,
        min_matching_subjects: 0,
        min_effective_sample_size: 0.0,
        min_dose_density: 0.0,
        min_expected_arm_units: 0.0,
        min_first_stage_t: 0.0,
        max_normalized_weight: 0.0,
        max_covariates: 0,
        min_probability: 0.0,
        min_censoring_probability: 0.0,
        all_reported_intervals: false,
        requires_uncoupled_constraints: false,
        requires_disjoint_nuisance_training: false,
        requires_rank_ownership: false,
        requires_balanced_sequences: false,
        requires_known_density: false,
    };

    /// Every threshold but the assignment unit, by name, in the order the generated tables
    /// write them.
    #[doc(hidden)]
    #[must_use]
    pub const fn entries(&self) -> [(&'static str, ThresholdValue); 31] {
        use ThresholdValue::{Count, Flag, Real};
        [
            ("min_rows", Count(self.min_rows)),
            ("min_assignment_units_per_arm", Count(self.min_assignment_units_per_arm)),
            ("min_blocks", Count(self.min_blocks)),
            ("min_block_arm", Count(self.min_block_arm)),
            ("min_factorial_cell", Count(self.min_factorial_cell)),
            ("min_action_rows", Count(self.min_action_rows)),
            ("min_reported_intervals", Count(self.min_reported_intervals)),
            ("min_policy_matches", Count(self.min_policy_matches)),
            ("min_reference_matches", Count(self.min_reference_matches)),
            ("min_bin_rows", Count(self.min_bin_rows)),
            ("min_bin_arm_rows", Count(self.min_bin_arm_rows)),
            ("min_group_rows", Count(self.min_group_rows)),
            ("min_group_arm_rows", Count(self.min_group_arm_rows)),
            ("min_local_rows", Count(self.min_local_rows)),
            ("min_interval_resamples", Count(self.min_interval_resamples)),
            ("min_observed_subjects", Count(self.min_observed_subjects)),
            ("min_matching_subjects", Count(self.min_matching_subjects)),
            ("min_effective_sample_size", Real(self.min_effective_sample_size)),
            ("min_dose_density", Real(self.min_dose_density)),
            ("min_expected_arm_units", Real(self.min_expected_arm_units)),
            ("min_first_stage_t", Real(self.min_first_stage_t)),
            ("max_normalized_weight", Real(self.max_normalized_weight)),
            ("max_covariates", Count(self.max_covariates)),
            ("min_probability", Real(self.min_probability)),
            ("min_censoring_probability", Real(self.min_censoring_probability)),
            ("all_reported_intervals", Flag(self.all_reported_intervals)),
            ("requires_uncoupled_constraints", Flag(self.requires_uncoupled_constraints)),
            ("requires_disjoint_nuisance_training", Flag(self.requires_disjoint_nuisance_training)),
            ("requires_rank_ownership", Flag(self.requires_rank_ownership)),
            ("requires_balanced_sequences", Flag(self.requires_balanced_sequences)),
            ("requires_known_density", Flag(self.requires_known_density)),
        ]
    }

    /// Whether `observed` meets every threshold but the resampling ones.
    #[must_use]
    pub fn admits(&self, observed: GraphlessAssignmentSupport) -> bool {
        let row = self;
        let meets_minimum = |value: f64, minimum: f64, slack: f64| {
            value.is_finite() && value >= 0.0 && value + slack >= minimum
        };
        row.assignment_unit == observed.assignment_unit
            && observed.treated >= row.min_assignment_units_per_arm
            && observed.control >= row.min_assignment_units_per_arm
            && observed.interval_95_published
            && observed.rows >= row.min_rows
            && observed.blocks >= row.min_blocks
            && observed.min_block_arm >= row.min_block_arm
            && observed.min_factorial_cell >= row.min_factorial_cell
            && observed.min_action_rows >= row.min_action_rows
            && meets_minimum(observed.min_probability, row.min_probability, 1e-12)
            && meets_minimum(observed.min_expected_arm_units, row.min_expected_arm_units, 1e-9)
            && observed.reported_intervals >= row.min_reported_intervals
            && (row.max_covariates == 0 || observed.covariates <= row.max_covariates)
            && (!row.all_reported_intervals || observed.all_reported_intervals)
            && observed.policy_matches >= row.min_policy_matches
            && observed.reference_matches >= row.min_reference_matches
            && observed.min_bin_rows >= row.min_bin_rows
            && observed.min_bin_arm_rows >= row.min_bin_arm_rows
            && observed.min_group_rows >= row.min_group_rows
            && observed.min_group_arm_rows >= row.min_group_arm_rows
            && observed.min_local_rows >= row.min_local_rows
            && meets_minimum(
                observed.min_effective_sample_size,
                row.min_effective_sample_size,
                1e-12,
            )
            && (row.max_normalized_weight == 0.0
                || ((0.0..=1.0).contains(&observed.max_normalized_weight)
                    && observed.max_normalized_weight <= row.max_normalized_weight + 1e-12))
            && meets_minimum(observed.min_dose_density, row.min_dose_density, 1e-12)
            && (!row.requires_uncoupled_constraints || observed.uncoupled_constraints)
            && (!row.requires_disjoint_nuisance_training || observed.disjoint_nuisance_training)
            && (!row.requires_rank_ownership || observed.rank_ownership)
            && (!row.requires_balanced_sequences || observed.balanced_sequences)
            && (!row.requires_known_density || observed.known_density)
    }

    /// Whether the resampling thresholds are met by `resampled`.
    #[must_use]
    pub fn admits_resampling(&self, resampled: GraphlessResampleSupport) -> bool {
        resampled.first_stage_t >= self.min_first_stage_t
            && resampled.interval_resamples >= self.min_interval_resamples
    }
}

/// One graphless route the compiler lowers: the route cell that lowers it, its key and its
/// run-time thresholds. Generated from the compiler's routes.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphlessRouteRow {
    /// Name of the route cell that lowers the route (`PlanRoute::as_str`).
    pub cell: &'static str,
    /// Family, design, method and inference claim: the route's unit.
    pub key: (&'static str, &'static str, &'static str, &'static str),
    /// Run-time thresholds of the route.
    pub thresholds: GraphlessThresholds,
}

impl GraphlessRouteRow {
    /// The route's support key.
    #[must_use]
    pub const fn support_key(&self) -> GraphlessSupportKey<'static> {
        GraphlessSupportKey {
            family: self.key.0,
            design: self.key.1,
            method: self.key.2,
            inference_claim: self.key.3,
        }
    }

    /// The route's id, as an artifact stores it.
    #[must_use]
    pub fn id(&self) -> String {
        route_id(self.cell, self.support_key())
    }
}

/// The id of the route `key` that the route cell `cell` lowers:
/// `cell/family:design:method:inference_claim`.
#[must_use]
pub fn route_id(cell: &str, key: GraphlessSupportKey<'_>) -> String {
    format!("{cell}/{}:{}:{}:{}", key.family, key.design, key.method, key.inference_claim)
}

include!("../data/graphless_routes.rs");

/// Every graphless route the compiler lowers, sorted by key.
#[must_use]
pub fn graphless_routes() -> &'static [GraphlessRouteRow] {
    GRAPHLESS_ROUTES
}

/// The graphless route whose key is `key`, if the compiler lowers one.
#[must_use]
pub fn graphless_route(key: GraphlessSupportKey<'_>) -> Option<&'static GraphlessRouteRow> {
    let sought = (key.family, key.design, key.method, key.inference_claim);
    let index = GRAPHLESS_ROUTES.binary_search_by(|row| row.key.cmp(&sought)).ok()?;
    GRAPHLESS_ROUTES.get(index)
}

/// The run-time thresholds of the graphless route whose key is `key`, whatever the standing of
/// its records.
#[doc(hidden)]
#[must_use]
pub fn graphless_route_thresholds(key: GraphlessSupportKey<'_>) -> Option<GraphlessThresholds> {
    graphless_route(key).map(|route| route.thresholds)
}

/// The graphless route an artifact names by its id ([`GraphlessRouteRow::id`]).
#[must_use]
pub fn graphless_route_by_id(id: &str) -> Option<&'static GraphlessRouteRow> {
    let (cell, key) = id.split_once('/')?;
    let mut parts = key.splitn(4, ':');
    let key = GraphlessSupportKey {
        family: parts.next()?,
        design: parts.next()?,
        method: parts.next()?,
        inference_claim: parts.next()?,
    };
    graphless_route(key).filter(|row| row.cell == cell)
}

/// Runtime status for one exact graphless support key.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphlessSupportStatus {
    /// Exact support and assignment support matched.
    Supported {
        /// Scope restrictions published with the support: the route's claim, composed from
        /// the statement of its operation.
        limitations: &'static str,
        /// The tests that verify the route's unit (`path::test`, separated by `; `).
        known_truth_test: &'static str,
        /// The tests that keep the route across releases (`path::test`, separated by `; `):
        /// the release-migration test that carries the previous release's route it extends,
        /// if any, and the one that carries it into the next release.
        retained_route_test: &'static str,
    },
    /// No exact row or too little independent assignment support.
    Refused,
}

/// Derived support status of the graphless rows (`data/unit_support_status.json`), written by
/// `scripts/generate_support_matrix_docs.py` from the evidence registries and the
/// verification-records ledger. A row whose status is not `supported` is not admitted.
#[doc(hidden)]
#[cfg(not(antecedent_trace_attribution))]
pub const UNIT_STATUS: &str = include_str!("../data/unit_support_status.json");

// Private smoke builds only. The trace runner binds these exact bytes into its receipt.
#[doc(hidden)]
#[cfg(antecedent_trace_attribution)]
pub const UNIT_STATUS: &str = include_str!(concat!(
    env!("ANTECEDENT_ATTRIBUTION_SNAPSHOT_ROOT"),
    "/unit_support_status.json"
));

#[cfg(any(test, antecedent_trace_attribution))]
#[derive(serde::Deserialize)]
struct UnitStatusFile {
    graphless: Vec<GraphlessUnitStatus>,
}

#[cfg(any(test, antecedent_trace_attribution))]
#[derive(serde::Deserialize)]
struct GraphlessUnitStatus {
    family: String,
    design: String,
    method: String,
    inference_claim: String,
    status: String,
    candidate: Option<bool>,
    #[serde(default)]
    missing_evidence: Vec<String>,
}

type GraphlessKey = (&'static str, &'static str, &'static str, &'static str);

#[cfg(not(antecedent_trace_attribution))]
include!("../data/graphless_admission.rs");

struct GraphlessStanding {
    key: GraphlessKey,
    /// An admitted compile recipe covers the row, whatever the currency of its records.
    candidate: bool,
    /// The row's records are current as well, so a release build admits it.
    admitted: bool,
    /// The evidence a release build lacks for the row; empty when `admitted`.
    missing: &'static [&'static str],
}

impl GraphlessStanding {
    /// Whether this build admits the row: a release build needs current records, a
    /// development build only the admitted compile recipe.
    const fn supported(&self) -> bool {
        if cfg!(feature = "development") { self.candidate } else { self.admitted }
    }
}

#[cfg(any(test, antecedent_trace_attribution))]
fn status_rows(status: &str) -> Vec<GraphlessStanding> {
    let Ok(file) = serde_json::from_str::<UnitStatusFile>(status) else {
        return Vec::new();
    };
    let mut rows: Vec<_> = file
        .graphless
        .into_iter()
        .map(|row| {
            let candidate = snapshot_row_candidate(&row.status, row.candidate);
            let admitted = release_admits_snapshot_row(&row.status, row.candidate);
            let evidence: &'static [&'static str] = if admitted {
                &[]
            } else {
                Box::leak(
                    row.missing_evidence
                        .into_iter()
                        .map(|item| &*Box::leak(item.into_boxed_str()))
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                )
            };
            GraphlessStanding {
                key: (
                    Box::leak(row.family.into_boxed_str()),
                    Box::leak(row.design.into_boxed_str()),
                    Box::leak(row.method.into_boxed_str()),
                    Box::leak(row.inference_claim.into_boxed_str()),
                ),
                candidate,
                admitted,
                missing: evidence,
            }
        })
        .collect();
    rows.sort_unstable_by(|left, right| left.key.cmp(&right.key));
    if rows.windows(2).any(|pair| pair[0].key == pair[1].key) {
        return Vec::new();
    }
    rows
}

/// Whether this build admits a snapshot row. A release build admits a row whose compile recipe
/// is admitted and whose records are current. A development build (cargo feature
/// `development`) admits every row with an admitted compile recipe, whatever the currency of
/// its records; where a release build would refuse such a row, the gate that passes it records
/// the would-refuse entry instead.
#[doc(hidden)]
#[must_use]
pub fn admits_snapshot_row(status: &str, candidate: Option<bool>) -> bool {
    if cfg!(feature = "development") {
        snapshot_row_candidate(status, candidate)
    } else {
        release_admits_snapshot_row(status, candidate)
    }
}

/// Whether a release build admits a snapshot row: an admitted compile recipe and current records.
#[doc(hidden)]
#[must_use]
pub fn release_admits_snapshot_row(status: &str, candidate: Option<bool>) -> bool {
    status == "supported" && candidate == Some(true)
}

/// Whether an admitted compile recipe covers a snapshot row, whatever its records' currency.
fn snapshot_row_candidate(status: &str, candidate: Option<bool>) -> bool {
    candidate == Some(true) && matches!(status, "supported" | "not_supported")
}

fn status_table() -> &'static [GraphlessStanding] {
    #[cfg(not(antecedent_trace_attribution))]
    return GRAPHLESS_ADMISSION;
    #[cfg(antecedent_trace_attribution)]
    {
        static TABLE: std::sync::OnceLock<Vec<GraphlessStanding>> = std::sync::OnceLock::new();
        TABLE.get_or_init(|| status_rows(UNIT_STATUS))
    }
}

fn status_of<'a>(
    table: &'a [GraphlessStanding],
    key: GraphlessSupportKey<'_>,
) -> Option<&'a GraphlessStanding> {
    let sought = (key.family, key.design, key.method, key.inference_claim);
    let index = table.binary_search_by(|row| row.key.cmp(&sought)).ok()?;
    table.get(index)
}

/// The evidence a release build lacks for a graphless row: the snapshot's missing evidence for
/// a row whose records are not current. A development build admits such a row when its compile
/// recipe is admitted, so a row it supports can still list evidence here; that list is what
/// its would-refuse entry names.
#[must_use]
pub fn graphless_missing_evidence(key: GraphlessSupportKey<'_>) -> &'static [&'static str] {
    status_of(status_table(), key).filter(|row| !row.admitted).map_or(&[], |row| row.missing)
}

/// Whether this build admits the route `key` names on its standing: a release build needs its
/// records current, a development build only its admitted compile recipe. The route's
/// thresholds are checked separately against what execution observed.
#[doc(hidden)]
#[must_use]
pub fn graphless_standing_admits(key: GraphlessSupportKey<'_>) -> bool {
    status_of(status_table(), key).is_some_and(GraphlessStanding::supported)
}

/// Code of the diagnostic by which a result records a graphless route it ran under; its
/// [`ROUTE_FIELD`] holds the route id. A result records one per route it decided an output
/// under.
pub const GRAPHLESS_ROUTE_CODE: &str = "estimate.graphless.route";

/// The routes an artifact records: every [`GRAPHLESS_ROUTE_CODE`] diagnostic and the route a
/// design-posterior statement names. `Err` when a recorded id names no route of the compiler's
/// route table.
pub(crate) fn recorded_routes(
    diagnostics: &[crate::analysis_wire::DiagnosticWire],
) -> Result<Vec<&'static GraphlessRouteRow>, String> {
    diagnostics
        .iter()
        .filter(|diagnostic| {
            diagnostic.code == GRAPHLESS_ROUTE_CODE || diagnostic.code == DESIGN_POSTERIOR_ROW_CODE
        })
        .filter_map(|diagnostic| {
            diagnostic.fields.iter().find(|(name, _)| name == ROUTE_FIELD).map(|(_, id)| id)
        })
        .map(|id| graphless_route_by_id(id).ok_or_else(|| format!("unknown graphless route {id}")))
        .collect()
}

std::thread_local! {
    /// The routes recorded by the artifact under verification; `None` outside verification and
    /// for an artifact written before results recorded their routes.
    static RECORDED: std::cell::RefCell<Option<Vec<&'static GraphlessRouteRow>>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `verify` with `routes` as the routes the artifact under verification records. Every
/// admission inside decides an output through its recorded route; an empty list (an artifact
/// written before results recorded their routes) verifies by the key its sections state.
pub(crate) fn with_recorded_routes<T>(
    routes: Vec<&'static GraphlessRouteRow>,
    verify: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<Vec<&'static GraphlessRouteRow>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            RECORDED.with(|recorded| *recorded.borrow_mut() = previous);
        }
    }
    let recorded = (!routes.is_empty()).then_some(routes);
    let _restore = Restore(RECORDED.with(|current| current.replace(recorded)));
    verify()
}

/// How an output whose sections state `key` is verified.
enum StoredRoute {
    /// The artifact records no route for this output (it predates recorded routes, or ran
    /// outside verification): the key its sections state is the route, legacy fallback.
    Legacy,
    /// The artifact records this output's route, and the sections agree with it.
    Recorded(&'static GraphlessRouteRow),
    /// The artifact records a route for this output that the sections do not state.
    Disagrees,
}

/// The recorded route of the output `key` names: a recorded route of the same family and
/// inference claim (one published output). The sections must state exactly that route.
fn stored_route(key: GraphlessSupportKey<'_>) -> StoredRoute {
    RECORDED.with(|recorded| {
        let recorded = recorded.borrow();
        let Some(routes) = recorded.as_ref() else { return StoredRoute::Legacy };
        let mut same_output = routes
            .iter()
            .filter(|route| route.key.0 == key.family && route.key.3 == key.inference_claim)
            .peekable();
        if same_output.peek().is_none() {
            return StoredRoute::Legacy;
        }
        same_output
            .find(|route| route.support_key() == key)
            .map_or(StoredRoute::Disagrees, |route| StoredRoute::Recorded(route))
    })
}

/// Whether the route the artifact records for the output `key` names, if any, is `key`.
pub(crate) fn recorded_route_agrees(key: GraphlessSupportKey<'_>) -> bool {
    !matches!(stored_route(key), StoredRoute::Disagrees)
}

/// The supported route that admits `key` under `observed`, if any. Under verification the
/// route is the one the artifact records for this output, and its thresholds come from the
/// compiler's route table by that id; a recorded route the sections disagree with admits
/// nothing.
fn find_support(
    key: GraphlessSupportKey<'_>,
    observed: GraphlessAssignmentSupport,
) -> Option<&'static GraphlessRouteRow> {
    match stored_route(key) {
        StoredRoute::Legacy => supported_in(status_table(), key, observed),
        StoredRoute::Recorded(route) => (graphless_standing_admits(route.support_key())
            && route.thresholds.admits(observed))
        .then_some(route),
        StoredRoute::Disagrees => None,
    }
}

fn supported_in(
    table: &[GraphlessStanding],
    key: GraphlessSupportKey<'_>,
    observed: GraphlessAssignmentSupport,
) -> Option<&'static GraphlessRouteRow> {
    if !status_of(table, key).is_some_and(GraphlessStanding::supported) {
        return None;
    }
    graphless_route(key).filter(|route| route.thresholds.admits(observed))
}

/// Whether the route `key` names is supported and its thresholds are met by `observed`.
#[must_use]
pub fn graphless_admits(
    key: GraphlessSupportKey<'_>,
    observed: GraphlessAssignmentSupport,
) -> bool {
    find_support(key, observed).is_some()
}

/// The claim of the route `key` names.
fn claim_of(key: GraphlessSupportKey<'_>) -> Option<&'static GraphlessClaimRow> {
    CLAIMS.iter().find(|row| {
        row.family == key.family
            && row.design == key.design
            && row.method == key.method
            && row.inference_claim == key.inference_claim
    })
}

/// Classify a graphless design against the compiler's graphless routes.
/// This lookup cannot grant a geometric support-matrix cell by analogy.
#[must_use]
pub fn classify_graphless(
    key: GraphlessSupportKey<'_>,
    observed: GraphlessAssignmentSupport,
) -> GraphlessSupportStatus {
    find_support(key, observed).and_then(|route| claim_of(route.support_key())).map_or(
        GraphlessSupportStatus::Refused,
        |claim| GraphlessSupportStatus::Supported {
            limitations: claim.limitations,
            known_truth_test: claim.tests,
            retained_route_test: claim.retained,
        },
    )
}

/// Support key of the independent-factor Horvitz–Thompson 2×2 reading of a four-cell multi-arm
/// randomized design: the factor-A and factor-B main effects and their interaction with
/// Young-inequality variance bounds. Execution, contract emission and artifact verification
/// all classify that result under this key.
pub const FACTORIAL_BERNOULLI_KEY: GraphlessSupportKey<'static> = GraphlessSupportKey {
    family: "randomized_effect",
    design: "factorial_2x2_bernoulli",
    method: "independent_factor_ht_young_bound_contrasts",
    inference_claim: "three_pointwise_95_normal_intervals",
};

/// Assignment-design label of a randomized result read as independent-factor 2×2 contrasts.
pub const FACTORIAL_BERNOULLI_DESIGN: &str = "factorial_2x2_bernoulli";

/// Smallest observed risk set at any event in the delayed-entry
/// target-cause cumulative incidence support rows.
#[doc(hidden)]
pub const INCIDENCE_MIN_EVENT_RISK_SET: usize = 25;

/// Fewest valid draws behind a published survival or incidence scalar interval. A fixed design
/// choice: the registered designs run 299 arm-stratified draws.
#[doc(hidden)]
pub const SURVIVAL_SCALAR_MIN_DRAWS: u32 = 299;

/// Minimum observed subjects per arm for a delayed-entry incidence interval.
#[doc(hidden)]
#[must_use]
pub const fn incidence_min_arm(fixed_known_censoring: bool) -> usize {
    if fixed_known_censoring { 200 } else { 160 }
}

/// Release scope of the standalone delayed-entry pointwise incidence interval.
///
/// The registered designs use 299 arm-stratified draws. Requests that reach the
/// band threshold enter the separate whole-grid procedure, even if its band is
/// later withheld. Both observed event and restriction-horizon risk sets must
/// reach the delayed-entry risk-set floor.
#[doc(hidden)]
#[must_use]
pub fn delayed_entry_incidence_support_profile(
    event_risk: Option<usize>,
    horizon_risk: Option<usize>,
    requested: Option<u32>,
    completed: Option<u32>,
) -> bool {
    event_risk.is_some_and(|risk| risk >= INCIDENCE_MIN_EVENT_RISK_SET)
        && horizon_risk.is_some_and(|risk| risk >= INCIDENCE_MIN_EVENT_RISK_SET)
        && requested.is_some_and(|requested| {
            requested < antecedent_stats::survival::SURVIVAL_BAND_MIN_REPLICATES
        })
        && completed.is_some_and(|completed| completed >= SURVIVAL_SCALAR_MIN_DRAWS)
}

/// Calibration target for the audited delayed-entry incidence study.
///
/// The benchmark uses 299 requested and completed draws at three balanced arm
/// sizes. The weighted benchmark uses the fixed six-knot censoring grid and
/// its recorded positivity floor. These are narrower than the executable
/// graphless support conditions. The study covers all attempted draws of the
/// data-generating law, with withheld publications counted as misses. It does
/// not measure coverage conditional on a particular realized risk-set size.
#[doc(hidden)]
#[must_use]
pub fn incidence_calibration_functional(
    query: &crate::query_wire::SurvivalQueryWire,
    minimum_event_risk_set: Option<usize>,
    minimum_horizon_risk_set: Option<usize>,
    replicates_requested: Option<u32>,
    replicates_ok: Option<u32>,
    assignment_counts: Option<[usize; 2]>,
) -> Option<String> {
    if query.stratified_censoring.is_some() {
        return None;
    }
    let cause = query.target_cause?;
    query.delayed_entry?;
    let fixed_known = !query.censoring_columns.is_empty();
    let censoring = if fixed_known { "fixed_known" } else { "unweighted" };
    let minimum_arm = incidence_min_arm(fixed_known);
    let supported = delayed_entry_incidence_support_profile(
        minimum_event_risk_set,
        minimum_horizon_risk_set,
        replicates_requested,
        replicates_ok,
    ) && assignment_counts
        .is_some_and(|[control, treated]| control.min(treated) >= minimum_arm);
    let measured_design = cause == 1
        && query.tau.to_bits() == 3.0_f64.to_bits()
        && query.independent_observation
        && query.independent_given.is_empty()
        && replicates_requested == Some(299)
        && replicates_ok == Some(299)
        && benchmark_balanced_arms(assignment_counts, minimum_arm)
        && (!fixed_known || benchmark_fixed_censoring_grid(query));
    let scope = if !supported {
        "+scope=insufficient"
    } else if measured_design {
        ""
    } else {
        "+scope=unmeasured_design"
    };
    Some(format!(
        "incidence_difference+entry=delayed+censoring={censoring}+cause={cause}+tau={:016x}{scope}",
        query.tau.to_bits(),
    ))
}

const SURVIVAL_BENCHMARK_EVENT_GRID: [f64; 4] = [0.0, 1.0, 2.0, 3.0];
const SURVIVAL_BENCHMARK_CENSORING_GRID: [f64; 6] = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0];

fn benchmark_balanced_arms(assignment_counts: Option<[usize; 2]>, minimum_arm: usize) -> bool {
    assignment_counts.is_some_and(|[control, treated]| {
        control == treated && [minimum_arm, 2 * minimum_arm, 4 * minimum_arm].contains(&control)
    })
}

fn benchmark_fixed_censoring_grid(query: &crate::query_wire::SurvivalQueryWire) -> bool {
    query.censoring_times == SURVIVAL_BENCHMARK_CENSORING_GRID
        && query.censoring_probability_floor.map(f64::to_bits) == Some(0.01_f64.to_bits())
}

/// Calibration functional of a full-grid survival or incidence band. The bare
/// key locates repeated-study evidence on the registered benchmark geometry.
/// That evidence is about the simulated law, which an observed table cannot establish.
#[doc(hidden)]
#[must_use]
pub fn survival_band_calibration_functional(
    query: &crate::query_wire::SurvivalQueryWire,
    assignment_counts: Option<[usize; 2]>,
    requested: Option<u32>,
    completed: u32,
    times: &[f64],
) -> Option<String> {
    let measured_draws = requested == Some(399) && completed == 399;
    if let Some(fit) = &query.stratified_censoring {
        let strata = [fit.entry_stratum, fit.censoring_stratum];
        let measured_design = measured_draws
            && benchmark_balanced_arms(assignment_counts, 1_000)
            && times == SURVIVAL_BENCHMARK_EVENT_GRID
            && query.independent_observation
            && strata[0] != strata[1]
            && query.independent_given.len() == strata.len()
            && strata.iter().all(|id| query.independent_given.contains(id))
            && conditional_survival_band_key(
                query.delayed_entry.is_some(),
                query.target_cause.is_some(),
                query.tau,
                fit.population_weights,
                fit.minimum_probability,
            )
            .is_some();
        let scope = if assignment_counts.is_none_or(|[a, b]| a.min(b) < 1_000) {
            "+scope=insufficient"
        } else if measured_design {
            ""
        } else {
            "+scope=unmeasured_design"
        };
        let entry = if query.delayed_entry.is_some() { "standardized" } else { "none" };
        let endpoint = query
            .target_cause
            .map_or_else(|| "survival".to_owned(), |cause| format!("incidence:{cause}"));
        return Some(format!(
            "difference_band+entry={entry}+censoring=stratified_refit+endpoint={endpoint}+tau={:016x}+population={:016x}/{:016x}+floor={:016x}{scope}",
            query.tau.to_bits(),
            fit.population_weights[0].to_bits(),
            fit.population_weights[1].to_bits(),
            fit.minimum_probability.to_bits(),
        ));
    }
    query.delayed_entry?;
    let fixed_known = !query.censoring_columns.is_empty();
    let censoring = if fixed_known { "fixed_known" } else { "unweighted" };
    let endpoint =
        query.target_cause.map_or_else(|| "survival".into(), |cause| format!("incidence:{cause}"));
    let minimum_arm = incidence_min_arm(fixed_known);
    let measured_design = measured_draws
        && benchmark_balanced_arms(assignment_counts, minimum_arm)
        && query.tau.to_bits() == 3.0_f64.to_bits()
        && matches!(query.target_cause, None | Some(1))
        && query.independent_observation
        && query.independent_given.is_empty()
        && if fixed_known {
            times == SURVIVAL_BENCHMARK_CENSORING_GRID && benchmark_fixed_censoring_grid(query)
        } else {
            times == SURVIVAL_BENCHMARK_EVENT_GRID
        };
    let scope = if assignment_counts.is_none_or(|[a, b]| a.min(b) < minimum_arm) {
        "+scope=insufficient"
    } else if measured_design {
        ""
    } else {
        "+scope=unmeasured_design"
    };
    Some(format!(
        "difference_band+entry=delayed+censoring={censoring}+endpoint={endpoint}+tau={:016x}{scope}",
        query.tau.to_bits(),
    ))
}

/// Coordinate earned for the pre-entry standardized survival band with an owned censoring fit.
#[doc(hidden)]
pub const STANDARDIZED_CONDITIONAL_SURVIVAL_BAND: GraphlessSupportKey<'static> =
    GraphlessSupportKey {
        family: "survival",
        design: "binary_entry_and_censoring_strata_two_arm_individual_randomized",
        method: "arm_stratified_subject_bootstrap_stratified_censoring_refit",
        inference_claim: "simultaneous_95_standardized_survival_difference_band",
    };

/// The initial standardized release scope with a fixed horizon, target and censoring floor.
#[doc(hidden)]
pub fn conditional_survival_band_key(
    delayed_entry: bool,
    incidence: bool,
    tau: f64,
    population_weights: [f64; 2],
    censoring_floor: f64,
) -> Option<GraphlessSupportKey<'static>> {
    (delayed_entry
        && !incidence
        && tau.to_bits() == 3.0_f64.to_bits()
        && population_weights.map(f64::to_bits) == [0.5_f64.to_bits(); 2]
        && censoring_floor.to_bits() == 0.05_f64.to_bits())
    .then_some(STANDARDIZED_CONDITIONAL_SURVIVAL_BAND)
}

/// Exact scalar-interval claim of a randomized survival query.
#[doc(hidden)]
#[must_use]
pub const fn survival_pointwise_key(
    delayed_entry: bool,
    fixed_known_censoring: bool,
    competing_incidence: bool,
) -> Option<GraphlessSupportKey<'static>> {
    if competing_incidence && !delayed_entry {
        return None;
    }
    Some(GraphlessSupportKey {
        family: "survival",
        design: if delayed_entry {
            "delayed_entry_two_arm_individual_randomized"
        } else {
            "two_arm_individual_randomized"
        },
        method: if fixed_known_censoring {
            "arm_stratified_subject_bootstrap_ipcw_product_limit"
        } else {
            "arm_stratified_subject_bootstrap_product_limit"
        },
        inference_claim: if competing_incidence {
            "cumulative_incidence_difference_at_horizon_pointwise_95_percentile_interval"
        } else {
            "rmst_and_horizon_survival_pointwise_95_percentile_intervals"
        },
    })
}

/// Exact full-grid band claim of a randomized survival query.
#[doc(hidden)]
#[must_use]
pub const fn survival_band_key(
    delayed_entry: bool,
    fixed_known_censoring: bool,
    competing_incidence: bool,
) -> Option<GraphlessSupportKey<'static>> {
    if fixed_known_censoring && !delayed_entry {
        return None;
    }
    Some(GraphlessSupportKey {
        family: "survival",
        design: if delayed_entry {
            "delayed_entry_two_arm_individual_randomized"
        } else {
            "two_arm_individual_randomized"
        },
        method: if fixed_known_censoring {
            "arm_stratified_subject_bootstrap_ipcw_supremum_band"
        } else {
            "arm_stratified_subject_bootstrap_supremum_band"
        },
        inference_claim: if competing_incidence {
            "simultaneous_95_cumulative_incidence_difference_band"
        } else {
            "simultaneous_95_survival_difference_band"
        },
    })
}

/// Fewest observed rows in every cell before the three pointwise intervals are published.
pub const FACTORIAL_BERNOULLI_MIN_CELL_ROWS: usize = 30;

/// Uncertainty label of the independent-factor 2×2 reading with its three published intervals.
pub const FACTORIAL_BERNOULLI_INTERVAL_UNCERTAINTY: &str =
    "factorial_bernoulli_ht_young_bound_pointwise_normal_intervals";

/// Uncertainty label of the independent-factor 2×2 reading reported as points and bounds only.
pub const FACTORIAL_BERNOULLI_POINT_UNCERTAINTY: &str =
    "factorial_bernoulli_ht_young_variance_bound_no_interval";

/// Code of the diagnostic a same-sample (estimated-slope) CUPED result carries: the
/// estimator's own diagnostic, whose structured fields state the covariate the adjustment read
/// (a scientific premise: it must be pre-assignment). Execution writes the fields and artifact
/// verification requires them.
pub const ESTIMATED_CUPED_DIAGNOSTIC: &str = "estimate.randomized.estimated_cuped_ht_itt";

/// Field of the [`ESTIMATED_CUPED_DIAGNOSTIC`] that holds the covariate's variable id, in
/// decimal.
pub const ESTIMATED_CUPED_COVARIATE_FIELD: &str = "covariate";

/// The structured fields of the [`ESTIMATED_CUPED_DIAGNOSTIC`] of an adjustment by the
/// covariate with variable id `covariate`.
#[must_use]
pub fn estimated_cuped_fields(covariate: u32) -> Vec<(String, String)> {
    vec![(ESTIMATED_CUPED_COVARIATE_FIELD.to_owned(), covariate.to_string())]
}

/// Code of the diagnostic by which a Bayesian design posterior states the support row it ran
/// under. Such a result has no design section of its own, so the row key and the observed
/// support ride in the diagnostic's fields.
pub const DESIGN_POSTERIOR_ROW_CODE: &str = "estimate.design_posterior.graphless_support";

/// Field of a route-stating diagnostic that holds the id of the graphless route the result
/// ran under ([`GraphlessRouteRow::id`]). Artifact verification reads the route's thresholds
/// from the compiler's route table by this id.
pub const ROUTE_FIELD: &str = "route";

/// Codes of the diagnostics by which a result with a design section states the support row
/// the section meets. The section's own `supported` field stays `false`; the artifact check
/// recomputes the row from the stored query and section for every such diagnostic.
pub const ASSOCIATION_SLOPE_ROW_CODE: &str = "estimate.association.graphless_support";
/// Sharp instrument bounds: the interval for the endpoints of the identified set.
pub const IV_BOUNDS_ROW_CODE: &str = "estimate.iv_bounds.graphless_support";
/// Sequential contrast: the normal interval of the cross-fit scores.
pub const CROSSFIT_CONTRAST_ROW_CODE: &str = "estimate.sequential_contrast.graphless_support";
/// History match: the fixed-b period interval.
pub const PERIOD_HISTORY_ROW_CODE: &str = "estimate.history_match.graphless_support";
/// Temporal design: the pointwise intervals of the design's coordinates.
pub const TEMPORAL_DESIGN_ROW_CODE: &str = "estimate.temporal_design.graphless_support";
/// Augmented panel difference in differences: the whole-cluster bootstrap interval.
pub const AUGMENTED_DID_ROW_CODE: &str = "estimate.panel_did.augmented.graphless_support";
/// Every code by which a design section's support row is stated.
pub const SECTION_ROW_CODES: [&str; 6] = [
    ASSOCIATION_SLOPE_ROW_CODE,
    IV_BOUNDS_ROW_CODE,
    CROSSFIT_CONTRAST_ROW_CODE,
    PERIOD_HISTORY_ROW_CODE,
    TEMPORAL_DESIGN_ROW_CODE,
    AUGMENTED_DID_ROW_CODE,
];

/// The fields of the [`DESIGN_POSTERIOR_ROW_CODE`] diagnostic for `key` under `observed`.
#[must_use]
pub fn design_posterior_row_statement(
    key: GraphlessSupportKey<'_>,
    observed: GraphlessAssignmentSupport,
    resampled: GraphlessResampleSupport,
) -> Vec<(String, String)> {
    let text = |name: &str, value: &str| (name.to_owned(), value.to_owned());
    let count = |name: &str, value: usize| (name.to_owned(), value.to_string());
    let real = |name: &str, value: f64| (name.to_owned(), format!("{value:?}"));
    let flag = |name: &str, value: bool| (name.to_owned(), value.to_string());
    let mut fields = vec![
        text("family", key.family),
        text("design", key.design),
        text("method", key.method),
        text("inference_claim", key.inference_claim),
        text("assignment_unit", observed.assignment_unit),
        count("treated", observed.treated),
        count("control", observed.control),
        count("rows", observed.rows),
        count("blocks", observed.blocks),
        count("min_action_rows", observed.min_action_rows),
        count("min_group_rows", observed.min_group_rows),
        count("min_local_rows", observed.min_local_rows),
        count("reported_intervals", observed.reported_intervals),
        real("min_probability", observed.min_probability),
        real("min_expected_arm_units", observed.min_expected_arm_units),
        flag("all_reported_intervals", observed.all_reported_intervals),
        flag("known_density", observed.known_density),
        flag("balanced_sequences", observed.balanced_sequences),
        real("first_stage_t", resampled.first_stage_t),
        count("interval_resamples", resampled.interval_resamples),
    ];
    // Policy and reference matches are stated only by a design that counts them.
    if observed.policy_matches > 0 || observed.reference_matches > 0 {
        fields.push(count("policy_matches", observed.policy_matches));
        fields.push(count("reference_matches", observed.reference_matches));
    }
    fields
}

/// Whether the row and observed support a [`DESIGN_POSTERIOR_ROW_CODE`] diagnostic states are
/// admitted by the support table. A missing or unreadable field is not admitted.
#[must_use]
pub fn design_posterior_row_stated(fields: &[(String, String)]) -> bool {
    let get = |name: &str| {
        fields.iter().find(|(field, _)| field == name).map(|(_, value)| value.as_str())
    };
    let count = |name: &str| get(name).and_then(|value| value.parse::<usize>().ok());
    let real = |name: &str| {
        get(name).and_then(|value| value.parse::<f64>().ok()).filter(|value| value.is_finite())
    };
    let flag = |name: &str| get(name).and_then(|value| value.parse::<bool>().ok());
    let assignment_unit = match get("assignment_unit") {
        Some("unit") => "unit",
        Some("cluster") => "cluster",
        Some("sequence") => "sequence",
        _ => return false,
    };
    let (Some(family), Some(design), Some(method), Some(inference_claim)) =
        (get("family"), get("design"), get("method"), get("inference_claim"))
    else {
        return false;
    };
    let observed = (|| {
        Some(GraphlessAssignmentSupport {
            assignment_unit,
            treated: count("treated")?,
            control: count("control")?,
            rows: count("rows")?,
            blocks: count("blocks")?,
            min_action_rows: count("min_action_rows")?,
            min_group_rows: count("min_group_rows")?,
            min_local_rows: count("min_local_rows")?,
            reported_intervals: count("reported_intervals")?,
            min_probability: real("min_probability")?,
            min_expected_arm_units: real("min_expected_arm_units")?,
            all_reported_intervals: flag("all_reported_intervals")?,
            known_density: flag("known_density")?,
            balanced_sequences: flag("balanced_sequences")?,
            policy_matches: count("policy_matches").unwrap_or(0),
            reference_matches: count("reference_matches").unwrap_or(0),
            interval_95_published: true,
            ..Default::default()
        })
    })();
    // Absent on a statement of a row without these thresholds.
    let resampled = GraphlessResampleSupport {
        first_stage_t: real("first_stage_t").unwrap_or(0.0),
        interval_resamples: count("interval_resamples").unwrap_or(0),
    };
    let key = GraphlessSupportKey { family, design, method, inference_claim };
    // A statement that names its route is checked against that route of the compiler's route
    // table; the route must be the one its key states.
    if let Some(id) = get(ROUTE_FIELD)
        && graphless_route_by_id(id).is_none_or(|route| route.support_key() != key)
    {
        return false;
    }
    observed.is_some_and(|observed| graphless_admits_resampled(key, observed, resampled))
}

/// Observed resampling support of the rows that carry a resampling threshold: a first-stage
/// strength or a count of interval resamples. It travels beside
/// [`GraphlessAssignmentSupport`]; such rows are looked up through
/// [`graphless_admits_resampled`] only.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GraphlessResampleSupport {
    /// Absolute first-stage estimate over its standard error (infinite for a first stage
    /// without error); zero when the design has no first stage.
    pub first_stage_t: f64,
    /// Bootstrap replicates or posterior draws that produced the published interval.
    pub interval_resamples: usize,
}

/// Whether some supported route matches `key`, is satisfied by `observed`, and has its
/// resampling thresholds met by `resampled`.
#[must_use]
pub fn graphless_admits_resampled(
    key: GraphlessSupportKey<'_>,
    observed: GraphlessAssignmentSupport,
    resampled: GraphlessResampleSupport,
) -> bool {
    find_support(key, observed).is_some_and(|route| route.thresholds.admits_resampling(resampled))
}

#[cfg(test)]
mod survival_calibration_tests {
    use super::{
        SURVIVAL_BENCHMARK_CENSORING_GRID, SURVIVAL_BENCHMARK_EVENT_GRID,
        incidence_calibration_functional, survival_band_calibration_functional,
    };

    use crate::query_wire::{StratifiedCensoringWire, SurvivalQueryWire};

    fn query() -> SurvivalQueryWire {
        SurvivalQueryWire {
            duration: 0,
            event: 1,
            treatment: 2,
            tau: 3.0,
            delayed_entry: Some(3),
            target_cause: Some(1),
            independent_observation: true,
            independent_given: Vec::new(),
            censoring_times: Vec::new(),
            censoring_columns: Vec::new(),
            censoring_probability_floor: None,
            stratified_censoring: None,
        }
    }

    #[test]
    fn survival_bands_calibrate_only_at_the_exact_benchmark_geometry() {
        let mut query = query();
        let event_grid = &SURVIVAL_BENCHMARK_EVENT_GRID;
        let censoring_grid = &SURVIVAL_BENCHMARK_CENSORING_GRID;
        let band = |query: &SurvivalQueryWire, counts, requested, completed, times: &[f64]| {
            survival_band_calibration_functional(
                query,
                Some(counts),
                Some(requested),
                completed,
                times,
            )
            .unwrap()
        };
        for n in [160, 320, 640] {
            assert!(!band(&query, [n, n], 399, 399, event_grid).contains("+scope="));
        }
        for function in [
            band(&query, [159, 161], 399, 399, event_grid),
            band(&query, [200, 200], 399, 399, event_grid),
            band(&query, [319, 321], 399, 399, event_grid),
            band(&query, [320, 320], 400, 399, event_grid),
            band(&query, [320, 320], 399, 398, event_grid),
            band(&query, [320, 320], 399, 399, &[0.0, 1.0, 1.75, 3.0]),
        ] {
            assert!(function.contains("+scope="), "{function}");
        }

        query.target_cause = Some(2);
        let wrong_cause = incidence_calibration_functional(
            &query,
            Some(25),
            Some(25),
            Some(299),
            Some(299),
            Some([320; 2]),
        );
        assert!(wrong_cause.unwrap().ends_with("+scope=unmeasured_design"));
        query.target_cause = Some(1);
        query.tau = 2.0;
        let wrong_horizon = incidence_calibration_functional(
            &query,
            Some(25),
            Some(25),
            Some(299),
            Some(299),
            Some([320; 2]),
        );
        assert!(wrong_horizon.unwrap().ends_with("+scope=unmeasured_design"));
        query.tau = 3.0;

        query.censoring_times = censoring_grid.to_vec();
        query.censoring_columns = (4..10).collect();
        query.censoring_probability_floor = Some(0.01);
        assert!(!band(&query, [200; 2], 399, 399, censoring_grid).contains("+scope="));
        query.censoring_probability_floor = Some(0.05);
        assert!(
            band(&query, [200; 2], 399, 399, censoring_grid).ends_with("+scope=unmeasured_design")
        );

        query.censoring_times.clear();
        query.censoring_columns.clear();
        query.censoring_probability_floor = None;
        query.target_cause = None;
        query.independent_given = vec![4, 5];
        query.stratified_censoring = Some(StratifiedCensoringWire {
            entry_stratum: 4,
            censoring_stratum: 5,
            population_weights: [0.5; 2],
            minimum_probability: 0.05,
        });
        for n in [1_000, 2_000, 4_000] {
            assert!(!band(&query, [n; 2], 399, 399, event_grid).contains("+scope="));
        }
        for function in [
            band(&query, [1_999, 2_001], 399, 399, event_grid),
            band(&query, [2_000; 2], 400, 400, event_grid),
        ] {
            assert!(function.ends_with("+scope=unmeasured_design"), "{function}");
        }
        query.independent_given = vec![4];
        assert!(
            band(&query, [2_000; 2], 399, 399, event_grid).ends_with("+scope=unmeasured_design")
        );
    }
}

#[cfg(test)]
mod status_tests {
    use super::{
        GraphlessAssignmentSupport, GraphlessResampleSupport, GraphlessSupportKey,
        sequential_dr_key, status_of, status_rows, supported_in,
    };

    #[test]
    fn development_admits_a_structural_candidate_and_release_requires_a_pass() {
        assert_eq!(
            super::admits_snapshot_row("not_supported", Some(true)),
            cfg!(feature = "development")
        );
        assert!(!super::release_admits_snapshot_row("not_supported", Some(true)));
        assert!(super::release_admits_snapshot_row("supported", Some(true)));
        assert!(super::admits_snapshot_row("supported", Some(true)));
        assert!(!super::admits_snapshot_row("supported", Some(false)));
        assert!(!super::admits_snapshot_row("not_supported", None));
        assert!(!super::admits_snapshot_row("supported", None));
        assert!(!super::admits_snapshot_row("invalid", Some(true)));
    }

    #[cfg(not(antecedent_trace_attribution))]
    #[test]
    fn compiled_graphless_admission_matches_the_reviewed_snapshot() {
        let from_json = status_rows(super::UNIT_STATUS);
        assert_eq!(from_json.len(), super::GRAPHLESS_ADMISSION.len());
        for (parsed, generated) in from_json.iter().zip(super::GRAPHLESS_ADMISSION) {
            assert_eq!(parsed.key, generated.key);
            assert_eq!(parsed.candidate, generated.candidate);
            assert_eq!(parsed.admitted, generated.admitted);
            assert_eq!(parsed.missing, generated.missing);
        }
    }

    /// A row that release-mode data marks `not_supported` is excluded from admission;
    /// a `supported` row is not.
    #[test]
    fn a_not_supported_graphless_row_in_the_status_data_is_excluded() {
        let row = |method: &str, status: &str| {
            format!(
                r#"{{"family":"f","design":"d","method":"{method}","inference_claim":"c","status":"{status}","candidate":{},"missing_evidence":[]}}"#,
                status == "supported"
            )
        };
        let named = row("named", "not_supported")
            .replace(r#""missing_evidence":[]"#, r#""missing_evidence":["flagged: x"]"#);
        let json = format!(
            r#"{{"graphless":[{},{},{named}],"capabilities":[]}}"#,
            row("owed", "not_supported"),
            row("current", "supported")
        );
        let table = status_rows(&json);
        let key =
            |method| GraphlessSupportKey { family: "f", design: "d", method, inference_claim: "c" };
        assert!(!status_of(&table, key("owed")).unwrap().supported());
        assert!(status_of(&table, key("current")).unwrap().supported());
        assert_eq!(status_of(&table, key("named")).unwrap().missing, ["flagged: x"]);
    }

    /// An owed row with an admitted compile recipe is supported in a development build and
    /// refused in a release build, and lists what a release build lacks either way.
    #[test]
    fn an_owed_candidate_row_is_supported_only_in_development() {
        let json = r#"{"graphless":[{"family":"f","design":"d","method":"m","inference_claim":"c","status":"not_supported","candidate":true,"missing_evidence":["flagged: x"]}]}"#;
        let table = status_rows(json);
        let key =
            GraphlessSupportKey { family: "f", design: "d", method: "m", inference_claim: "c" };
        let row = status_of(&table, key).unwrap();
        assert!(row.candidate && !row.admitted);
        assert_eq!(row.supported(), cfg!(feature = "development"));
        assert_eq!(row.missing, ["flagged: x"]);
    }

    #[test]
    fn only_an_exact_current_snapshot_row_admits_a_graphless_construction() {
        let key = sequential_dr_key(2).unwrap();
        let observed = GraphlessAssignmentSupport {
            assignment_unit: "unit",
            interval_95_published: true,
            rows: 500,
            reported_intervals: 1,
            min_probability: 0.5,
            disjoint_nuisance_training: true,
            ..GraphlessAssignmentSupport::default()
        };
        let supported = serde_json::json!({
            "family": key.family,
            "design": key.design,
            "method": key.method,
            "inference_claim": key.inference_claim,
            "status": "supported",
            "candidate": true,
        });
        let rowset = |rows| status_rows(&serde_json::json!({"graphless": rows}).to_string());
        let earned = rowset(vec![supported.clone()]);
        let missing = rowset(Vec::<serde_json::Value>::new());
        let duplicate = rowset(vec![supported.clone(), supported.clone()]);
        let mut different = supported;
        different["method"] = "another estimator".into();
        let foreign = rowset(vec![different]);
        let malformed = status_rows("{");
        let resampled = GraphlessResampleSupport::default();
        let route = supported_in(&earned, key, observed).unwrap();
        assert_eq!(route.support_key(), key);
        assert!(route.thresholds.admits(observed));
        assert!(route.thresholds.admits_resampling(resampled));
        for table in [&missing, &duplicate, &foreign, &malformed] {
            assert!(supported_in(table, key, observed).is_none());
        }
    }
}

#[cfg(test)]
mod classify_tests {
    use super::{
        GraphlessAssignmentSupport, GraphlessSupportKey, GraphlessSupportStatus, classify_graphless,
    };

    const PANEL: GraphlessSupportKey<'static> = GraphlessSupportKey {
        family: "difference_in_differences",
        design: "panel_2x2",
        method: "cluster_change_scores_cr1",
        inference_claim: "pointwise_95_normal_interval",
    };
    const DOSE: GraphlessSupportKey<'static> = GraphlessSupportKey {
        family: "continuous_dose_policy",
        design: "fixed_group_kernel",
        method: "inverse_density_kernel_paired_scores",
        inference_claim: "policy_reference_incremental_pointwise_95_normal_intervals",
    };

    fn panel(treated: usize, published: bool) -> GraphlessAssignmentSupport {
        GraphlessAssignmentSupport {
            assignment_unit: "cluster",
            treated,
            control: treated,
            interval_95_published: published,
            reported_intervals: 1,
            ..GraphlessAssignmentSupport::default()
        }
    }

    fn dose(max_normalized_weight: f64) -> GraphlessAssignmentSupport {
        GraphlessAssignmentSupport {
            assignment_unit: "unit",
            interval_95_published: true,
            rows: 600,
            reported_intervals: 3,
            min_group_rows: 300,
            min_local_rows: 80,
            min_effective_sample_size: 50.0,
            min_dose_density: 0.2,
            max_normalized_weight,
            all_reported_intervals: true,
            known_density: true,
            ..GraphlessAssignmentSupport::default()
        }
    }

    fn supported(status: GraphlessSupportStatus) -> bool {
        matches!(status, GraphlessSupportStatus::Supported { .. })
    }

    #[test]
    fn classify_graphless_refuses_below_the_arm_floor_and_keeps_normalized_weight_scale() {
        assert!(matches!(
            classify_graphless(
                GraphlessSupportKey {
                    family: "not_a_family",
                    design: "panel_2x2",
                    method: "cluster_change_scores_cr1",
                    inference_claim: "pointwise_95_normal_interval",
                },
                panel(30, true),
            ),
            GraphlessSupportStatus::Refused
        ));
        assert!(matches!(
            classify_graphless(PANEL, panel(29, true)),
            GraphlessSupportStatus::Refused
        ));
        assert!(matches!(
            classify_graphless(PANEL, panel(30, false)),
            GraphlessSupportStatus::Refused
        ));
        let met = classify_graphless(PANEL, panel(30, true));
        assert_eq!(supported(met), cfg!(feature = "development"));
        if let GraphlessSupportStatus::Supported { limitations, .. } = met {
            assert!(limitations.starts_with("Balanced two-period panel"));
            assert!(limitations.contains("at least 30 independent clusters"));
        }

        let normalize = |weights: &[f64]| {
            let sum = weights.iter().sum::<f64>();
            weights.iter().copied().map(|weight| weight / sum).fold(0.0_f64, f64::max)
        };
        let raw = vec![1.0; 20];
        let scaled: Vec<f64> = raw.iter().map(|weight| weight * 7.0).collect();
        let normalized = normalize(&raw);
        assert_eq!(normalized.to_bits(), normalize(&scaled).to_bits());
        let cap = 0.05;
        let slack = 1e-12;
        assert!(normalized <= cap + slack);
        let past = cap + slack + slack;
        assert!(past > cap + slack);
        let thresholds = super::graphless_route_thresholds(DOSE).unwrap();
        assert!(thresholds.admits(dose(normalized)));
        for bad in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!thresholds.admits(dose(bad)));
            assert!(!thresholds.admits(GraphlessAssignmentSupport {
                min_effective_sample_size: bad,
                ..dose(normalized)
            }));
            assert!(
                !thresholds.admits(GraphlessAssignmentSupport {
                    min_dose_density: bad,
                    ..dose(normalized)
                })
            );
        }
        let at_status = classify_graphless(DOSE, dose(normalized));
        let past_status = classify_graphless(DOSE, dose(past));
        let scaled_status = classify_graphless(DOSE, dose(normalize(&scaled)));
        assert!(matches!(
            classify_graphless(DOSE, dose(f64::NAN)),
            GraphlessSupportStatus::Refused
        ));
        assert!(matches!(
            classify_graphless(DOSE, dose(f64::INFINITY)),
            GraphlessSupportStatus::Refused
        ));
        assert!(matches!(
            classify_graphless(DOSE, dose(f64::NEG_INFINITY)),
            GraphlessSupportStatus::Refused
        ));
        if cfg!(feature = "development") {
            assert!(supported(at_status), "weight at the named slack is admitted");
            assert!(
                matches!(past_status, GraphlessSupportStatus::Refused),
                "a normalized weight past the cap is refused"
            );
            assert_eq!(supported(at_status), supported(scaled_status));
        } else {
            assert!(matches!(at_status, GraphlessSupportStatus::Refused));
            assert!(matches!(past_status, GraphlessSupportStatus::Refused));
            assert!(matches!(scaled_status, GraphlessSupportStatus::Refused));
        }
    }
}

#[cfg(test)]
mod recorded_route_tests {
    use super::{
        GRAPHLESS_ROUTE_CODE, GraphlessSupportKey, ROUTE_FIELD, StoredRoute, graphless_route,
        recorded_routes, stored_route, with_recorded_routes,
    };
    use crate::analysis_wire::DiagnosticWire;

    const PANEL: GraphlessSupportKey<'static> = GraphlessSupportKey {
        family: "difference_in_differences",
        design: "panel_2x2",
        method: "cluster_change_scores_cr1",
        inference_claim: "pointwise_95_normal_interval",
    };
    const CROSS_SECTION: GraphlessSupportKey<'static> = GraphlessSupportKey {
        family: "difference_in_differences",
        design: "repeated_cross_section_2x2",
        method: "four_cell_cluster_scores_cr1",
        inference_claim: "pointwise_95_normal_interval",
    };

    fn recorded(id: &str) -> DiagnosticWire {
        DiagnosticWire {
            code: GRAPHLESS_ROUTE_CODE.into(),
            kind: "scientific".into(),
            severity: "info".into(),
            message: String::new(),
            artifact_id: None,
            fields: vec![(ROUTE_FIELD.into(), id.into())],
        }
    }

    #[test]
    fn an_output_verifies_through_its_recorded_route_and_refuses_a_disagreeing_one() {
        let panel = graphless_route(PANEL).unwrap();
        let routes = recorded_routes(&[recorded(&panel.id())]).unwrap();
        with_recorded_routes(routes, || {
            assert!(matches!(stored_route(PANEL), StoredRoute::Recorded(route) if route == panel));
            // The sections state another route for the same output.
            assert!(matches!(stored_route(CROSS_SECTION), StoredRoute::Disagrees));
            // An output with no recorded route verifies by the key its sections state.
            let band = GraphlessSupportKey { inference_claim: "other_claim", ..PANEL };
            assert!(matches!(stored_route(band), StoredRoute::Legacy));
        });
        // An artifact without recorded routes verifies by its sections' keys.
        assert!(matches!(stored_route(CROSS_SECTION), StoredRoute::Legacy));
        assert!(recorded_routes(&[recorded("PanelDid/no:such:route:key")]).is_err());
    }
}
