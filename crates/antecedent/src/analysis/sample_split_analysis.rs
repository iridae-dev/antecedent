//! Discovery followed by analysis on a row split, in the analysis facade.
//!
//! [`discover_on_split`] partitions the rows of a table by a declared [`SplitRule`], runs
//! static discovery on the discovery part only, and keeps the [`SampleSplitReceipt`] that binds
//! the analysis part to that discovery. [`SplitDiscovery::check_analysis_table`] is the gate a
//! downstream analysis passes through: it refuses a table that is not the receipt's analysis
//! rows, and returns an [`AnalysisBinding`] that a claim carries so the discovery and the
//! split it rests on are part of the claim's identity.
//!
//! # Order of operations, masks and weights
//!
//! Rows are filtered before they are split: first the analysis mask, then complete cases over
//! the searched variables; the excluded rows are recorded in the receipt and belong to neither
//! part, and the rule assigns only the rows that remain. Weights are gathered with their rows,
//! unnormalized; weighted discovery reads the discovery part's weights through
//! `weighted_parcorr`, and the analysis part's weights, original row ids and Kish effective
//! sample size are exposed for a downstream weighted estimate
//! ([`SplitDiscovery::analysis_weights`], [`SplitDiscovery::analysis_row_ids`],
//! [`SplitDiscovery::analysis_effective_sample_size`]). The derivation, the estimands and the
//! normalization contract are in `antecedent_discovery::selective::reuse`.
//!
//! # Weighted estimation on the analysis part
//!
//! [`SplitDiscovery::estimate_analysis_effect`] estimates a linear treatment effect on the
//! analysis part with the part's own weights declared as sampling weights, adjusting for a
//! declared set (typically the treatment's parents in the discovered graph). Its estimand,
//! normalization and uncertainty are stated on [`SplitAnalysisEffect`]: the effect in the
//! weighted population the analysis part's weights represent, conditional on the selected
//! graph; weights are normalized to mean one over the rows used (the estimate is the same
//! under any rescaling); the standard error is the sampling-weighted sandwich (HC3, or the
//! cluster sandwich over declared analysis-part clusters); rows of weight zero are excluded and
//! counted; and the Kish effective sample size is reported beside the row count. The interval
//! it supports ([`SplitAnalysisEffect::interval`], at the request's level) is a Student interval at the effective sample
//! size, a computed value whose whole-method coverage is a separate claim that stays `not_measured`
//! until `tests/sample_split_weighted_effect_measurement.rs` has been measured.
//!
//! # What the binding supports
//!
//! Because discovery saw none of the analysis rows, an analysis of those rows that treats the
//! discovered (or declared) graph as given is calibrated for the analysis procedure's own
//! sampling error *given that graph*. The binding says exactly that and no more
//! ([`AnalysisBinding::conditional_on_selected_graph`]). It does not by itself support "the
//! interval covers the true effect": that is a property of the whole method (split,
//! discovery, graph acceptance, estimation), and it is supported only for the one construction
//! that was measured, through [`super::sample_split_effect`], whose interval is attested from
//! a coverage record keyed `discovered_sample_split`. For any other analysis of the analysis
//! rows the whole-method measurement is owed ([`AnalysisBinding::measurement`]).
//!
//! No per-dataset statement is made either way: whether a discovered graph recovers the true
//! one rests on faithfulness and causal sufficiency, which cannot be tested from the table
//! that is being discovered on.
//!
//! The same rows used to select and to analyse are the reuse case:
//! [`SplitDiscovery::request_unsplit_interval`] returns the refusal, and the evidence ledger
//! sees the shared observations ([`split_evidence_sources`]).
//!
//! # Refresh with outcome-only data
//!
//! A binding belongs to its receipt. New outcome-only rows are a new split: call
//! [`discover_on_split`] again with the declared rule, and the discovery, receipt, binding and
//! every downstream claim are recomputed against it. Nothing is patched in place, and a
//! refresh never converts reuse into a split.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::evidence_ledger::SourceDeclaration;
use antecedent_core::{CanonicalWriter, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_discovery::selective::{
    CiTestSpec, DiscoveryOutcome, SelectiveDiscoveryError, SelectiveRunReport,
    StaticDiscoveryContract, StaticSelectiveDiscovery, column_digest, digest_hex,
    request_downstream_interval,
};
use antecedent_estimate::{
    AnalyticSeKind, EstimationError, EstimationWorkspace, LinearAdjustmentAte,
    SamplingWeightRecord, SamplingWeights,
};
use antecedent_stats::WeightedPartialCorrelation;

pub use antecedent_discovery::selective::reuse::{
    SampleSplitReceipt, SplitRows, SplitRule, split_rows,
};

use super::selective_discovery::discovery_rows_source;
use crate::analysis::supplied_terminal::{enter_family, table_identity};
use crate::planner::lowered::ProgramCell;

const BINDING_TAG: &str = "antecedent.sample_split_analysis.binding.v1";

/// The standing of whole-method calibration for a split analysis: the state of its unit.
#[deprecated(since = "3.1.0", note = "use measurement()")]
#[must_use]
pub fn whole_method_calibration() -> &'static str {
    calibration_label()
}

fn calibration_label() -> &'static str {
    crate::support::capability_calibration(
        crate::support::units_generated::DISCOVERY_SAMPLE_SPLIT_DISCOVERY.as_str(),
    )
}

/// A split, the discovery run on its discovery part, and the receipt tying them together.
#[derive(Debug)]
pub struct SplitDiscovery {
    split: SplitRows,
    outcome: DiscoveryOutcome,
    report: SelectiveRunReport,
    variables: Vec<VariableId>,
}

/// What an analysis table passed [`SplitDiscovery::check_analysis_table`] under.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AnalysisBinding {
    /// Identity of the split receipt (rule, row sets and both parts' content).
    pub receipt_identity: [u8; 32],
    /// Identity of the structure discovery returned on the discovery part.
    pub structure_identity: [u8; 32],
    /// Identity of the discovery result.
    pub result_identity: [u8; 32],
    /// Content identity of the analysis part that was checked.
    pub analysis_data_identity: [u8; 32],
    /// Identity of this binding: all of the above.
    pub identity: [u8; 32],
}

impl AnalysisBinding {
    /// Whether the supported statement is conditional on the selected graph. Always true: the
    /// route removes the dependence between selection and analysis, it does not state that the
    /// selected graph is right.
    #[must_use]
    pub const fn conditional_on_selected_graph(&self) -> bool {
        true
    }

    /// Standing of the whole-method calibration: [`whole_method_calibration`].
    #[deprecated(since = "3.1.0", note = "use measurement()")]
    #[must_use]
    pub fn whole_method_calibration(&self) -> &'static str {
        calibration_label()
    }

    /// What the measurement records say about the whole split method: the products of the
    /// sample-split discovery unit.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::DISCOVERY_SAMPLE_SPLIT_DISCOVERY,
        )
    }
}

/// Test names that read the table's observation weights.
const WEIGHTED_TESTS: [&str; 2] = ["weighted_parcorr", "weighted_partial_corr"];

/// The contract discovery runs under on `part`.
///
/// Weighted discovery uses the weighted partial-correlation test on the discovery part's own
/// weights (its identity names the weights, so a retained statistic is served only to the same
/// weights). A weight that no declared test reads, or a weighted test without weights, is
/// refused: a split must not drop weights silently or invent them.
fn contract_on_part(
    contract: &StaticDiscoveryContract,
    part: &TabularData,
) -> Result<StaticDiscoveryContract, SelectiveDiscoveryError> {
    let weighted_test = matches!(
        &contract.ci_test,
        CiTestSpec::Named(name)
            if WEIGHTED_TESTS.contains(&name.trim().to_ascii_lowercase().as_str())
    );
    let refuse = |detail, remedy: &str| {
        SelectiveDiscoveryError::refused(
            antecedent_core::reason_code!("option_not_applicable"),
            detail,
            remedy,
        )
    };
    match (part.storage().weights(), weighted_test) {
        (None, false) => Ok(contract.clone()),
        (Some(weights), true) => {
            let mut weighted = contract.clone();
            weighted.ci_test = CiTestSpec::declared(
                format!("weighted_parcorr:weights={}", digest_hex(&column_digest(weights))),
                Arc::new(WeightedPartialCorrelation::new(weights.to_vec())),
            );
            Ok(weighted)
        }
        (Some(_), false) => Err(refuse(
            antecedent_core::reason_details::selective_discovery::WEIGHTS_NOT_READ_BY_TEST,
            "the table carries observation weights but the declared test ignores them; declare \
             `weighted_parcorr`, or split an unweighted table",
        )),
        (None, true) => Err(refuse(
            antecedent_core::reason_details::selective_discovery::WEIGHTED_TEST_WITHOUT_WEIGHTS,
            "`weighted_parcorr` needs observation weights and the table carries none",
        )),
    }
}

/// Split `data` by `rule` and run `contract` on the discovery part.
///
/// Rows are filtered (analysis mask, then complete cases over `contract.variables`) before they
/// are split; see [`split_rows`]. The receipt records the exclusions and the content of the
/// source and of both parts over `contract.variables`. The analysis part carries every column
/// of `data`, so an analysis may use covariates discovery did not search, and the weights of
/// its rows, unnormalized ([`SplitDiscovery::analysis_weights`]).
///
/// # Errors
///
/// A non-numeric column, a rule that leaves a part empty or names a row twice, out of range or
/// excluded, a part without positive weight, weights that the declared test does not read (or a
/// weighted test without weights; all refused before discovery runs), or a refused contract or
/// an algorithm failure or cancellation in discovery.
pub fn discover_on_split(
    contract: &StaticDiscoveryContract,
    data: &TabularData,
    rule: SplitRule,
    ctx: &ExecutionContext,
) -> Result<SplitDiscovery, SelectiveDiscoveryError> {
    let (scoped, publication) = enter_family(
        ctx,
        ProgramCell::SampleSplitDiscovery,
        "StaticSelectiveDiscovery::run",
        discovery_question(
            contract.identity().map_err(|error| error.to_string()),
            table_identity(data),
            &rule,
        ),
    )
    .map_err(|error| {
        SelectiveDiscoveryError::refused(error.code(), error.detail, error.message())
    })?;
    let ctx = &scoped;
    let split = split_rows(data, &contract.variables, rule)?;
    let contract = contract_on_part(contract, &split.discovery)?;
    let mut adapter = StaticSelectiveDiscovery::new();
    let report = adapter.run_kernel(&contract, &split.discovery, ctx)?;
    let outcome = adapter.outcome().cloned().ok_or_else(|| {
        SelectiveDiscoveryError::refused(
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::selective_discovery::NOTHING_RETAINED,
            "the discovery run retained no outcome",
        )
    })?;
    publication.finish_without_interval(Ok(SplitDiscovery {
        split,
        outcome,
        report,
        variables: contract.variables.clone(),
    }))
}

impl SplitDiscovery {
    /// What the measurement records say about the whole split method: the products of the
    /// sample-split discovery unit.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::DISCOVERY_SAMPLE_SPLIT_DISCOVERY,
        )
    }

    /// The rows discovery used.
    #[must_use]
    pub const fn discovery_rows(&self) -> &TabularData {
        &self.split.discovery
    }

    /// The only rows a downstream analysis may use.
    #[must_use]
    pub const fn analysis_rows(&self) -> &TabularData {
        &self.split.analysis
    }

    /// The record of the split.
    #[must_use]
    pub const fn receipt(&self) -> &SampleSplitReceipt {
        &self.split.receipt
    }

    /// The original row index of each analysis row, in the part's row order.
    #[must_use]
    pub fn analysis_row_ids(&self) -> &[usize] {
        &self.split.analysis_row_ids
    }

    /// The original row index of each discovery row, in the part's row order.
    #[must_use]
    pub fn discovery_row_ids(&self) -> &[usize] {
        &self.split.discovery_row_ids
    }

    /// The weights of the analysis rows, unnormalized, or `None` for an unweighted source.
    #[must_use]
    pub fn analysis_weights(&self) -> Option<&[f64]> {
        self.split.analysis_weights()
    }

    /// Kish effective sample size of the analysis weights (`None` when unweighted).
    #[must_use]
    pub fn analysis_effective_sample_size(&self) -> Option<f64> {
        self.split.analysis_effective_sample_size()
    }

    /// The structure discovery returned on the discovery part.
    #[must_use]
    pub const fn outcome(&self) -> &DiscoveryOutcome {
        &self.outcome
    }

    /// What the discovery request did.
    #[must_use]
    pub const fn report(&self) -> &SelectiveRunReport {
        &self.report
    }

    /// Re-derive the partition from the rule and the recorded exclusions, and check the stored
    /// identities, the parts' row ids, masks, weights and content against the receipt.
    ///
    /// # Errors
    ///
    /// As [`SplitRows::verify`].
    pub fn verify(&self) -> Result<(), SelectiveDiscoveryError> {
        self.split.verify(&self.variables)
    }

    /// Replay the split on `source` and require it to be the table the receipt describes.
    ///
    /// # Errors
    ///
    /// As [`SampleSplitReceipt::verify_against_source`].
    pub fn verify_against_source(
        &self,
        source: &TabularData,
    ) -> Result<(), SelectiveDiscoveryError> {
        self.split.receipt.verify_against_source(source, &self.variables)
    }

    /// Check that `table` is the receipt's analysis part and bind it to this discovery.
    ///
    /// # Errors
    ///
    /// A receipt that does not re-derive, or a table whose searched columns differ in content
    /// or row count from the recorded analysis part: the discovery rows, the unsplit table or
    /// any other rows (`selective_discovery.analysis_rows_not_the_split_part`).
    pub fn check_analysis_table(
        &self,
        table: &TabularData,
    ) -> Result<AnalysisBinding, SelectiveDiscoveryError> {
        let receipt = &self.split.receipt;
        receipt.check_analysis_table(table, &self.variables)?;
        let mut writer = CanonicalWriter::new(BINDING_TAG);
        writer
            .bytes(&receipt.identity)
            .bytes(&self.outcome.structure_identity)
            .bytes(&self.outcome.result_identity)
            .bytes(&receipt.analysis_data.digest);
        Ok(AnalysisBinding {
            receipt_identity: receipt.identity,
            structure_identity: self.outcome.structure_identity,
            result_identity: self.outcome.result_identity,
            analysis_data_identity: receipt.analysis_data.digest,
            identity: writer.finish(),
        })
    }

    /// Ask for an interval on account of discovery for an analysis that reused the rows
    /// discovery saw (the unsplit table, or the discovery part).
    ///
    /// # Errors
    ///
    /// Always `not_supported`
    /// (`selective_discovery.downstream_interval_not_supported`): split the rows.
    pub fn request_unsplit_interval(
        &self,
    ) -> Result<std::convert::Infallible, SelectiveDiscoveryError> {
        request_downstream_interval(&self.outcome)
    }
}

/// The evidence-ledger declarations of the split's two parts under one snapshot id.
///
/// Returns `(discovery, analysis)`. Declare the unsplit table with the same `snapshot_id` (for
/// example [`super::selective_discovery::discovery_data_source`] over `0..n_rows`): either
/// part then overlaps it on exactly the rows it holds, and the two parts are independent of
/// each other.
///
/// The rows are the original row indices of the split table, so an excluded row belongs to
/// neither part.
///
/// # Errors
///
/// A receipt whose rule no longer assigns rows (as [`SampleSplitReceipt::verify`]).
pub fn split_evidence_sources(
    receipt: &SampleSplitReceipt,
    snapshot_id: &[u8],
) -> Result<(SourceDeclaration, SourceDeclaration), SelectiveDiscoveryError> {
    let (discovery, analysis) = receipt.assigned_rows()?;
    Ok((
        discovery_rows_source("discovery rows of the split", snapshot_id, &discovery),
        discovery_rows_source("analysis rows of the split", snapshot_id, &analysis),
    ))
}

/// What to estimate on the analysis part of a split.
#[derive(Clone, Debug, PartialEq)]
pub struct AnalysisEffectRequest {
    /// Treatment column.
    pub treatment: VariableId,
    /// Outcome column.
    pub outcome: VariableId,
    /// Adjustment columns; the discovered treatment parents are the declared choice.
    pub adjustment: Vec<VariableId>,
    /// Control and active treatment levels of the contrast.
    pub levels: (f64, f64),
    /// Cluster label of every analysis row, in the part's row order, for the cluster
    /// sandwich; `None` treats rows as the independent units.
    pub clusters: Option<Vec<u32>>,
    /// Level of the interval the effect carries, strictly between zero and one.
    pub level: f64,
}

/// A linear effect estimated on the analysis part of a split, weighted by that part's weights.
///
/// **Estimand.** The coefficient of the treatment contrast in the weighted least-squares
/// regression of the outcome on the treatment and the adjustment columns: the effect in the
/// weighted population the analysis part's weights represent, conditional on the graph that
/// chose the adjustment set (discovery saw none of these rows). Without weights it is the
/// ordinary least-squares coefficient.
///
/// **Normalization.** Estimates and standard errors depend on the weights only up to scale;
/// they are normalized to mean one over the rows used. The weight sum is reported unnormalized
/// and is never read as a population size.
///
/// **Uncertainty.** The standard error is the sampling-weighted sandwich recorded by
/// [`Self::se_kind`] (HC3 by default, or explicit historical HC1), or the cluster sandwich
/// when clusters are declared; [`Self::interval`] turns it into a Student interval
/// at the effective sample size, labelled with its `not_measured` whole-method calibration.
///
/// **Effective sample size.** The Kish size of the weights of the rows used is in
/// [`Self::sampling_weights`]; `None` for an unweighted source.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitAnalysisEffect {
    /// The estimated effect of the declared contrast.
    pub effect: f64,
    /// Sandwich standard error of [`Self::effect`].
    pub standard_error: f64,
    /// The standard-error construction that ran.
    pub se_kind: AnalyticSeKind,
    /// What the part's weights did: rows used, zero-weight rows excluded, effective size.
    pub sampling_weights: Option<SamplingWeightRecord>,
    /// Rows the effect was estimated on.
    pub rows: u64,
    /// Coefficients of the regression: the intercept, the treatment and the adjustment columns.
    pub coefficients: u64,
    /// Original row index of each analysis row, in the part's row order (including rows that
    /// had weight zero).
    pub analysis_row_ids: Vec<usize>,
    /// The binding of this analysis to the split receipt and the discovery it followed.
    pub binding: AnalysisBinding,
    /// The Student interval at the request's level, computed and published inside the routed
    /// estimation.
    pub interval: SplitEffectInterval,
}

/// The question of a split discovery: the contract, the table and the split rule.
fn discovery_question(
    contract: Result<[u8; 32], String>,
    data: [u8; 32],
    rule: &SplitRule,
) -> [u8; 32] {
    use crate::analysis::supplied_identity::{Declaration, Digest};
    let mut declaration = Declaration::new("antecedent.sample_split_analysis.discovery.v2");
    match contract {
        Ok(identity) => declaration.field("contract", &Digest(identity)),
        Err(error) => declaration.field("contract_refused", &error),
    };
    declaration.field("data", &Digest(data));
    match rule {
        SplitRule::Explicit { discovery_rows } => {
            declaration
                .field("rule", "explicit")
                .field("rows", &discovery_rows.iter().map(|&row| row as u64).collect::<Vec<u64>>());
        }
        SplitRule::SeededPermutation { seed, discovery_fraction } => {
            declaration
                .field("rule", "seeded_permutation")
                .field("seed", seed)
                .field("fraction", discovery_fraction);
        }
        #[allow(unreachable_patterns, reason = "the foreign rule enum may grow")]
        _ => {
            declaration.field("rule", "unencodable");
        }
    }
    declaration.finish()
}

/// A Student interval around a [`SplitAnalysisEffect`]: a computed value whose coverage is
/// `not_measured`, never an attested claim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitEffectInterval {
    /// Nominal level.
    pub level: f64,
    /// Lower endpoint.
    pub lower: f64,
    /// Upper endpoint.
    pub upper: f64,
    /// Degrees of freedom of the Student quantile: the effective sample size of the rows used
    /// (the row count when unweighted) less the regression's coefficients.
    pub degrees_of_freedom: f64,
    /// Standing of the whole-method calibration: [`whole_method_calibration`]. The
    /// design that measures it is `tests/sample_split_weighted_effect_measurement.rs`.
    pub calibration: &'static str,
}

impl SplitAnalysisEffect {
    /// The population the effect speaks for.
    pub const TARGET_POPULATION: &'static str =
        "the weighted population the analysis part's weights represent, given the selected graph";

    /// The interval of the effect at the request's level: `effect ± t · standard_error`, with
    /// the Student quantile at the effective sample size of the rows used less the
    /// regression's coefficients, because unequal weights carry less information than the row
    /// count says. It was computed and published by the routed estimation that produced the
    /// effect; its coverage over discovery, acceptance and estimation together is
    /// `not_measured` ([`SplitEffectInterval::calibration`]).
    #[must_use]
    pub const fn interval(&self) -> SplitEffectInterval {
        self.interval
    }
}

/// The Student interval of an estimated effect at `level`.
fn student_interval(
    effect: f64,
    standard_error: f64,
    sampling_weights: Option<&SamplingWeightRecord>,
    rows: u64,
    coefficients: u64,
    level: f64,
) -> Result<SplitEffectInterval, EstimationError> {
    if !(level > 0.0 && level < 1.0) {
        return Err(EstimationError::refused(
            antecedent_core::reason_code!("invalid_argument"),
            "the interval level must lie strictly between 0 and 1",
        ));
    }
    #[allow(clippy::cast_precision_loss, reason = "row and coefficient counts are small")]
    let information = sampling_weights.map_or(rows as f64, |record| record.effective_sample_size);
    #[allow(clippy::cast_precision_loss, reason = "coefficient counts are small")]
    let degrees_of_freedom = information - coefficients as f64;
    if !(degrees_of_freedom.is_finite() && degrees_of_freedom > 0.0) {
        return Err(EstimationError::refused(
            antecedent_core::reason_code!("invalid_argument"),
            "the effective sample size does not exceed the regression's coefficients",
        ));
    }
    // By symmetry the upper quantile is minus the lower one at `(1 - level) / 2`; evaluating
    // the small tail directly avoids `1 - tiny` rounding to exactly one.
    let quantile = -antecedent_stats::student_t_ppf((1.0 - level) / 2.0, degrees_of_freedom);
    Ok(SplitEffectInterval {
        level,
        lower: effect - quantile * standard_error,
        upper: effect + quantile * standard_error,
        degrees_of_freedom,
        calibration: calibration_label(),
    })
}

impl SplitDiscovery {
    /// What the measurement records say about the whole split method: the products of the
    /// sample-split discovery unit.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::DISCOVERY_SAMPLE_SPLIT_DISCOVERY,
        )
    }

    /// The rows discovery used.
    #[must_use]
    pub const fn discovery_rows(&self) -> &TabularData {
        &self.split.discovery
    }

    /// The only rows a downstream analysis may use.
    #[must_use]
    pub const fn analysis_rows(&self) -> &TabularData {
        &self.split.analysis
    }

    /// The record of the split.
    #[must_use]
    pub const fn receipt(&self) -> &SampleSplitReceipt {
        &self.split.receipt
    }

    /// The original row index of each analysis row, in the part's row order.
    #[must_use]
    pub fn analysis_row_ids(&self) -> &[usize] {
        &self.split.analysis_row_ids
    }

    /// The original row index of each discovery row, in the part's row order.
    #[must_use]
    pub fn discovery_row_ids(&self) -> &[usize] {
        &self.split.discovery_row_ids
    }

    /// The weights of the analysis rows, unnormalized, or `None` for an unweighted source.
    #[must_use]
    pub fn analysis_weights(&self) -> Option<&[f64]> {
        self.split.analysis_weights()
    }

    /// Kish effective sample size of the analysis weights (`None` when unweighted).
    #[must_use]
    pub fn analysis_effective_sample_size(&self) -> Option<f64> {
        self.split.analysis_effective_sample_size()
    }

    /// The structure discovery returned on the discovery part.
    #[must_use]
    pub const fn outcome(&self) -> &DiscoveryOutcome {
        &self.outcome
    }

    /// What the discovery request did.
    #[must_use]
    pub const fn report(&self) -> &SelectiveRunReport {
        &self.report
    }

    /// Re-derive the partition from the rule and the recorded exclusions, and check the stored
    /// identities, the parts' row ids, masks, weights and content against the receipt.
    ///
    /// # Errors
    ///
    /// As [`SplitRows::verify`].
    pub fn verify(&self) -> Result<(), SelectiveDiscoveryError> {
        self.split.verify(&self.variables)
    }

    /// Replay the split on `source` and require it to be the table the receipt describes.
    ///
    /// # Errors
    ///
    /// As [`SampleSplitReceipt::verify_against_source`].
    pub fn verify_against_source(
        &self,
        source: &TabularData,
    ) -> Result<(), SelectiveDiscoveryError> {
        self.split.receipt.verify_against_source(source, &self.variables)
    }

    /// Check that `table` is the receipt's analysis part and bind it to this discovery.
    ///
    /// # Errors
    ///
    /// A receipt that does not re-derive, or a table whose searched columns differ in content
    /// or row count from the recorded analysis part: the discovery rows, the unsplit table or
    /// any other rows (`selective_discovery.analysis_rows_not_the_split_part`).
    pub fn check_analysis_table(
        &self,
        table: &TabularData,
    ) -> Result<AnalysisBinding, SelectiveDiscoveryError> {
        let receipt = &self.split.receipt;
        receipt.check_analysis_table(table, &self.variables)?;
        let mut writer = CanonicalWriter::new(BINDING_TAG);
        writer
            .bytes(&receipt.identity)
            .bytes(&self.outcome.structure_identity)
            .bytes(&self.outcome.result_identity)
            .bytes(&receipt.analysis_data.digest);
        Ok(AnalysisBinding {
            receipt_identity: receipt.identity,
            structure_identity: self.outcome.structure_identity,
            result_identity: self.outcome.result_identity,
            analysis_data_identity: receipt.analysis_data.digest,
            identity: writer.finish(),
        })
    }

    /// Ask for an interval on account of discovery for an analysis that reused the rows
    /// discovery saw (the unsplit table, or the discovery part).
    ///
    /// # Errors
    ///
    /// Always `not_supported`
    /// (`selective_discovery.downstream_interval_not_supported`): split the rows.
    pub fn request_unsplit_interval(
        &self,
    ) -> Result<std::convert::Infallible, SelectiveDiscoveryError> {
        request_downstream_interval(&self.outcome)
    }
}

/// The evidence-ledger declarations of the split's two parts under one snapshot id.
///
/// Returns `(discovery, analysis)`. Declare the unsplit table with the same `snapshot_id` (for
/// example [`super::selective_discovery::discovery_data_source`] over `0..n_rows`): either
/// part then overlaps it on exactly the rows it holds, and the two parts are independent of
/// each other.
///
/// The rows are the original row indices of the split table, so an excluded row belongs to
/// neither part.
///
/// # Errors
///
/// A receipt whose rule no longer assigns rows (as [`SampleSplitReceipt::verify`]).
pub fn split_evidence_sources(
    receipt: &SampleSplitReceipt,
    snapshot_id: &[u8],
) -> Result<(SourceDeclaration, SourceDeclaration), SelectiveDiscoveryError> {
    let (discovery, analysis) = receipt.assigned_rows()?;
    Ok((
        discovery_rows_source("discovery rows of the split", snapshot_id, &discovery),
        discovery_rows_source("analysis rows of the split", snapshot_id, &analysis),
    ))
}

/// What to estimate on the analysis part of a split.
#[derive(Clone, Debug, PartialEq)]
pub struct AnalysisEffectRequest {
    /// Treatment column.
    pub treatment: VariableId,
    /// Outcome column.
    pub outcome: VariableId,
    /// Adjustment columns; the discovered treatment parents are the declared choice.
    pub adjustment: Vec<VariableId>,
    /// Control and active treatment levels of the contrast.
    pub levels: (f64, f64),
    /// Cluster label of every analysis row, in the part's row order, for the cluster
    /// sandwich; `None` treats rows as the independent units.
    pub clusters: Option<Vec<u32>>,
    /// Level of the interval the effect carries, strictly between zero and one.
    pub level: f64,
}

/// A linear effect estimated on the analysis part of a split, weighted by that part's weights.
///
/// **Estimand.** The coefficient of the treatment contrast in the weighted least-squares
/// regression of the outcome on the treatment and the adjustment columns: the effect in the
/// weighted population the analysis part's weights represent, conditional on the graph that
/// chose the adjustment set (discovery saw none of these rows). Without weights it is the
/// ordinary least-squares coefficient.
///
/// **Normalization.** Estimates and standard errors depend on the weights only up to scale;
/// they are normalized to mean one over the rows used. The weight sum is reported unnormalized
/// and is never read as a population size.
///
/// **Uncertainty.** The standard error is the sampling-weighted sandwich recorded by
/// [`Self::se_kind`] (HC3 by default, or explicit historical HC1), or the cluster sandwich
/// when clusters are declared; [`Self::interval`] turns it into a Student interval
/// at the effective sample size, labelled with its `not_measured` whole-method calibration.
///
/// **Effective sample size.** The Kish size of the weights of the rows used is in
/// [`Self::sampling_weights`]; `None` for an unweighted source.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitAnalysisEffect {
    /// The estimated effect of the declared contrast.
    pub effect: f64,
    /// Sandwich standard error of [`Self::effect`].
    pub standard_error: f64,
    /// The standard-error construction that ran.
    pub se_kind: AnalyticSeKind,
    /// What the part's weights did: rows used, zero-weight rows excluded, effective size.
    pub sampling_weights: Option<SamplingWeightRecord>,
    /// Rows the effect was estimated on.
    pub rows: u64,
    /// Coefficients of the regression: the intercept, the treatment and the adjustment columns.
    pub coefficients: u64,
    /// Original row index of each analysis row, in the part's row order (including rows that
    /// had weight zero).
    pub analysis_row_ids: Vec<usize>,
    /// The binding of this analysis to the split receipt and the discovery it followed.
    pub binding: AnalysisBinding,
    /// The Student interval at the request's level, computed and published inside the routed
    /// estimation.
    pub interval: SplitEffectInterval,
}

/// A Student interval around a [`SplitAnalysisEffect`]: a computed value whose coverage is
/// `not_measured`, never an attested claim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitEffectInterval {
    /// Nominal level.
    pub level: f64,
    /// Lower endpoint.
    pub lower: f64,
    /// Upper endpoint.
    pub upper: f64,
    /// Degrees of freedom of the Student quantile: the effective sample size of the rows used
    /// (the row count when unweighted) less the regression's coefficients.
    pub degrees_of_freedom: f64,
    /// Standing of the whole-method calibration: [`whole_method_calibration`]. The
    /// design that measures it is `tests/sample_split_weighted_effect_measurement.rs`.
    pub calibration: &'static str,
}

impl SplitAnalysisEffect {
    /// The population the effect speaks for.
    pub const TARGET_POPULATION: &'static str =
        "the weighted population the analysis part's weights represent, given the selected graph";

    /// The `level` interval of the effect: `effect ± t · standard_error`, with the Student
    /// quantile at the effective sample size of the rows used less the regression's
    /// coefficients, because unequal weights carry less information than the row count says.
    /// Its coverage over discovery, acceptance and estimation together is `not_measured`
    /// ([`SplitEffectInterval::calibration`]).
    ///
    /// # Errors
    ///
    /// A level outside `(0, 1)`, or an effective sample size that does not exceed the
    /// regression's coefficients.
    pub fn interval(&self, level: f64) -> Result<SplitEffectInterval, EstimationError> {
        if !(level > 0.0 && level < 1.0) {
            return Err(EstimationError::refused(
                antecedent_core::reason_code!("invalid_argument"),
                "the interval level must lie strictly between 0 and 1",
            ));
        }
        #[allow(clippy::cast_precision_loss, reason = "row and coefficient counts are small")]
        let information = self
            .sampling_weights
            .as_ref()
            .map_or(self.rows as f64, |record| record.effective_sample_size);
        #[allow(clippy::cast_precision_loss, reason = "coefficient counts are small")]
        let degrees_of_freedom = information - self.coefficients as f64;
        if !(degrees_of_freedom.is_finite() && degrees_of_freedom > 0.0) {
            return Err(EstimationError::refused(
                antecedent_core::reason_code!("invalid_argument"),
                "the effective sample size does not exceed the regression's coefficients",
            ));
        }
        // By symmetry the upper quantile is minus the lower one at `(1 - level) / 2`; evaluating
        // the small tail directly avoids `1 - tiny` rounding to exactly one.
        let quantile = -antecedent_stats::student_t_ppf((1.0 - level) / 2.0, degrees_of_freedom);
        Ok(SplitEffectInterval {
            level,
            lower: self.effect - quantile * self.standard_error,
            upper: self.effect + quantile * self.standard_error,
            degrees_of_freedom,
            calibration: calibration_label(),
        })
    }
}

impl SplitDiscovery {
    /// Estimate a linear effect on the analysis part, weighted by the part's own weights.
    ///
    /// The estimate rests on the analysis rows alone, so it is conditional on the selected
    /// graph and never reuses the rows discovery saw; the returned binding says so. Independent
    /// rows use HC3, correcting each residual for its weighted regression leverage. Declared
    /// clusters keep their cluster sandwich.
    ///
    /// # Errors
    ///
    /// A receipt that does not re-derive, weights that are invalid on the analysis part, a
    /// singular design, or fewer than two clusters when clusters are declared.
    pub fn estimate_analysis_effect(
        &self,
        request: &AnalysisEffectRequest,
        ctx: &ExecutionContext,
    ) -> Result<SplitAnalysisEffect, EstimationError> {
        self.estimate_analysis_effect_with_kind(request, ctx, SplitSandwich::Hc3)
    }

    /// Estimate the same effect with the historical HC1 independent-row sandwich.
    ///
    /// This explicit construction retains the original point, variance and interval for
    /// legacy replay. The ordinary entry point uses HC3 to correct finite-sample leverage.
    /// Declared clusters retain their cluster sandwich in either entry point.
    ///
    /// # Errors
    /// The same receipt, data and fit errors as [`Self::estimate_analysis_effect`].
    pub fn estimate_analysis_effect_hc1(
        &self,
        request: &AnalysisEffectRequest,
        ctx: &ExecutionContext,
    ) -> Result<SplitAnalysisEffect, EstimationError> {
        self.estimate_analysis_effect_with_kind(request, ctx, SplitSandwich::Hc1)
    }

    fn estimate_analysis_effect_with_kind(
        &self,
        request: &AnalysisEffectRequest,
        ctx: &ExecutionContext,
        requested: SplitSandwich,
    ) -> Result<SplitAnalysisEffect, EstimationError> {
        let sandwich = if request.clusters.is_some() { SplitSandwich::Cluster } else { requested };
        let cell = match sandwich {
            SplitSandwich::Hc3 => ProgramCell::SampleSplitEffectHc3,
            SplitSandwich::Hc1 => ProgramCell::SampleSplitEffectHc1,
            SplitSandwich::Cluster => ProgramCell::SampleSplitEffectCluster,
        };
        let (scoped, publication) =
            enter_family(ctx, cell, "SplitDiscovery::estimate_analysis_effect", {
                use crate::analysis::supplied_identity::{Declaration, Digest};
                let mut declaration =
                    Declaration::new("antecedent.sample_split_analysis.effect.v2");
                declaration
                    .field("receipt", &Digest(self.receipt().identity))
                    .field("treatment", &request.treatment)
                    .field("outcome", &request.outcome)
                    .field("adjustment", &request.adjustment)
                    .field("control", &request.levels.0)
                    .field("active", &request.levels.1)
                    .field("clusters", &request.clusters)
                    .field(
                        "sandwich",
                        match sandwich {
                            SplitSandwich::Hc3 => "hc3",
                            SplitSandwich::Hc1 => "hc1",
                            SplitSandwich::Cluster => "cluster",
                        },
                    )
                    .field("level", &request.level);
                declaration.finish()
            })
            .map_err(|error| {
                EstimationError::refused_detail(error.code(), error.detail, error.message())
            })?;
        let ctx = &scoped;
        let se_kind = sandwich.se_kind();
        let binding =
            self.check_analysis_table(self.analysis_rows()).map_err(|error| match error {
                SelectiveDiscoveryError::Refused { code, detail, remedy } => {
                    EstimationError::refused_detail(code, detail, remedy)
                }
                other => EstimationError::data_msg(other.to_string()),
            })?;
        let (control, active) = request.levels;
        let query = antecedent_core::AverageEffectQuery::with_levels(
            request.treatment,
            request.outcome,
            control,
            active,
        );
        let mut arena = antecedent_expr::CausalExprArena::new();
        let functional = arena.backdoor_ate(
            request.treatment,
            request.outcome,
            &request.adjustment,
            antecedent_core::Value::f64(active),
            antecedent_core::Value::f64(control),
        );
        let estimand = antecedent_expr::IdentifiedEstimand::backdoor(
            "backdoor.adjustment",
            Arc::from(request.adjustment.clone()),
            functional,
        );
        let mut estimator =
            LinearAdjustmentAte::new().with_bootstrap_replicates(0).with_se_kind(se_kind);
        if let Some(weights) = self.analysis_weights() {
            estimator = estimator.with_sampling_weights(SamplingWeights::new(weights.to_vec())?);
        }
        if let Some(clusters) = &request.clusters {
            estimator = estimator.with_source_cluster_ids(clusters.clone());
        }
        let prepared = estimator.prepare(self.analysis_rows(), &estimand, &query)?;
        let fit = estimator.fit_kernel(
            &prepared,
            &mut EstimationWorkspace::default(),
            ctx,
            antecedent_core::AssumptionSet::new(),
        )?;
        let rows = fit.provenance.n_obs.unwrap_or(0);
        let coefficients = 2 + request.adjustment.len() as u64;
        let standard_error = fit.se_analytic();
        let interval = student_interval(
            fit.ate,
            standard_error,
            fit.diagnostics.sampling_weights.as_ref(),
            rows,
            coefficients,
            request.level,
        );
        publication.finish(interval.map(|interval| SplitAnalysisEffect {
            effect: fit.ate,
            standard_error,
            se_kind: fit.uncertainty.analytic.kind.unwrap_or(se_kind),
            sampling_weights: fit.diagnostics.sampling_weights,
            rows,
            coefficients,
            analysis_row_ids: self.analysis_row_ids().to_vec(),
            binding,
            interval,
        }))
    }
}

#[derive(Clone, Copy)]
enum SplitSandwich {
    Hc3,
    Hc1,
    Cluster,
}

impl SplitSandwich {
    const fn se_kind(self) -> AnalyticSeKind {
        match self {
            Self::Hc3 => AnalyticSeKind::Hc3,
            Self::Hc1 => AnalyticSeKind::Hc1,
            Self::Cluster => AnalyticSeKind::Cluster,
        }
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn rule(seed: u64, fraction: f64) -> SplitRule {
        SplitRule::SeededPermutation { seed, discovery_fraction: fraction }
    }

    #[test]
    fn the_discovery_question_is_deterministic_and_follows_every_input() {
        let base = discovery_question(Ok([1; 32]), [2; 32], &rule(7, 0.5));
        assert_eq!(base, discovery_question(Ok([1; 32]), [2; 32], &rule(7, 0.5)));
        assert_ne!(base, discovery_question(Ok([9; 32]), [2; 32], &rule(7, 0.5)));
        assert_ne!(base, discovery_question(Ok([1; 32]), [9; 32], &rule(7, 0.5)));
        assert_ne!(base, discovery_question(Ok([1; 32]), [2; 32], &rule(8, 0.5)));
        assert_ne!(base, discovery_question(Ok([1; 32]), [2; 32], &rule(7, 0.6)));
    }

    #[test]
    fn the_effect_interval_follows_the_level() {
        let at = |level| student_interval(1.0, 0.5, None, 100, 3, level).unwrap();
        assert_eq!(at(0.95), at(0.95));
        assert!(at(0.99).upper > at(0.95).upper);
        assert!(student_interval(1.0, 0.5, None, 100, 3, 1.0).is_err());
    }
}
