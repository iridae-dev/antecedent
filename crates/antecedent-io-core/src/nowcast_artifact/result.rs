//! Executing a compiled nowcast and reconciling its law.
//!
//! The result carries the predictive law of the targets (a Gaussian law whose normality is the
//! declared model law, with its declaration and law identity), the filtered and smoothed state
//! summaries the kernel exposes, the scalar observations the model contradicts, and, when
//! declared, the reconciliation of the law over the aggregation structure with its lineage.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::evidence_ledger::{EvidenceLedger, SourceId};
use antecedent_core::{CanonicalWriter, CausalRng, ExecutionContext, SemanticDigest};
use antecedent_model::reconcile::{CoherenceCheck, ErrorEstimator, ReconciledDraws, reconcile};
use antecedent_model::statespace::{
    FilterOptions, PredictiveLaw, SmootherOptions, predictive_law, smooth,
};
use antecedent_stats::result_law::{
    AlignmentKey, DrawsLaw, LawDeclaration, ObligationRef, Operation, ResultLaw,
};
use serde::{Deserialize, Serialize};

use super::compile::{
    CompiledNowcast, CompiledReconciliation, compile_reconciliation, poll, quote, quote_run,
};
use super::declaration::{NowcastDeclaration, ReconciliationDeclaration};
use super::refusal::{
    NowcastRefusal, details, from_law, from_model, from_reconcile, operation_undeclared, parameter,
    reconciled as reconcile_refusal,
};

const TAG_CONTENT: &str = "antecedent.nowcast.reconciliation.content.v1";
const TAG_RUN: &str = "antecedent.nowcast.reconciliation.base_draws.run.v1";
const TAG_LAYOUT: &str = "antecedent.nowcast.reconciliation.base_draws.layout.v1";

/// A scalar observation the model contradicts: the model already determines the observed
/// quantity exactly and the observed value differs from the determined one.
#[derive(Clone, Debug, PartialEq)]
pub struct InconsistentScalar {
    /// The observation row, `series[window]`.
    pub row: String,
    /// The clock period at which the row is observed.
    pub period: usize,
    /// The residual against the determined value.
    pub residual: f64,
}

/// A reconciliation of a law over a declared aggregation structure, with its lineage.
///
/// The reconciled draws satisfy the structure: every aggregate equals the structure applied
/// to its bottom values within the stated numerical tolerance, and a draw set that does not is
/// refused. The reconciled law has its own law identity; an assessment of the base law does not
/// carry over to it. The premise that the base forecasts are unbiased is an obligation on the
/// reconciled declaration. The method does not repair a bias.
#[derive(Clone, Debug)]
pub struct Reconciliation {
    reconciled: ReconciledDraws,
    source_law_identity: SemanticDigest,
    seed: u64,
    rolling_error_source: Option<SourceId>,
    measurement_unit: Option<(String, String)>,
}

impl Reconciliation {
    /// What the measurement records of the unit the result ran under say about its products. A
    /// result computed outside the compiler ran under no unit.
    #[must_use]
    pub fn measurement(&self) -> crate::unit_measurement::Measurement {
        self.measurement_unit
            .as_ref()
            .map_or_else(crate::unit_measurement::Measurement::without_unit, |(kind, id)| {
                crate::unit_measurement::Measurement::of_unit(kind, id)
            })
    }

    /// Record the unit the compiler ran the result under.
    #[doc(hidden)]
    pub fn set_measurement_unit(&mut self, unit: Option<(&str, &str)>) {
        self.measurement_unit = unit.map(|(kind, id)| (kind.to_owned(), id.to_owned()));
    }

    /// The reconciled draws at every level (aggregates, then bottom series), `n_draws x
    /// n_rows`, under the alignment key of the base draws.
    #[must_use]
    pub const fn draws(&self) -> &DrawsLaw {
        self.reconciled.draws()
    }

    /// The reconciled draws at the bottom level, `n_draws x n_bottom`.
    #[must_use]
    pub const fn bottom_draws(&self) -> &DrawsLaw {
        self.reconciled.bottom_draws()
    }

    /// The reconciled draws as a result law.
    #[must_use]
    pub fn law(&self) -> ResultLaw {
        self.reconciled.law()
    }

    /// Row names of [`Self::draws`].
    #[must_use]
    pub fn row_names(&self) -> &[String] {
        self.reconciled.row_names()
    }

    /// Column names of [`Self::bottom_draws`].
    #[must_use]
    pub fn bottom_names(&self) -> &[String] {
        self.reconciled.bottom_names()
    }

    /// The declaration of the reconciled law: the base declaration with a digest that records
    /// the base law's identity, the structure and the covariance choice.
    #[must_use]
    pub const fn declaration(&self) -> &LawDeclaration {
        self.reconciled.declaration()
    }

    /// The identity of the reconciled law. It differs from the base law's.
    #[must_use]
    pub const fn law_identity(&self) -> SemanticDigest {
        self.reconciled.law_identity()
    }

    /// The ledger source whose per-origin error sample was admitted, when supplied.
    #[must_use]
    pub const fn rolling_error_source(&self) -> Option<SourceId> {
        self.rolling_error_source
    }

    fn with_rolling_error_source(mut self, source: SourceId) -> Self {
        self.reconciled = self.reconciled.with_error_evidence(source.digest());
        self.rolling_error_source = Some(source);
        self
    }

    /// The identity of the retained-draws law that was reconciled.
    #[must_use]
    pub const fn base_law_identity(&self) -> SemanticDigest {
        self.reconciled.base_identity()
    }

    /// The identity of the law the base draws were taken from (the Gaussian predictive law of
    /// a nowcast).
    #[must_use]
    pub const fn source_law_identity(&self) -> SemanticDigest {
        self.source_law_identity
    }

    /// The identity of the declared summing structure.
    #[must_use]
    pub const fn structure_identity(&self) -> SemanticDigest {
        self.reconciled.structure_identity()
    }

    /// The error-covariance estimator that was used.
    #[must_use]
    pub const fn estimator(&self) -> &ErrorEstimator {
        self.reconciled.estimator()
    }

    /// The coherence checks the returned draws and the reconciliation map passed.
    #[must_use]
    pub const fn coherence(&self) -> CoherenceCheck {
        self.reconciled.coherence()
    }

    /// The seed of the base draws.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// The number of reconciled draws.
    #[must_use]
    pub fn n_draws(&self) -> usize {
        self.reconciled.n_draws()
    }

    /// The reconciliation as stored in an artifact.
    #[must_use]
    pub fn to_wire(&self) -> ReconciliationResultWire {
        let (estimator, lambda, raw_lambda, error_rows) = match self.reconciled.estimator() {
            ErrorEstimator::Identity => ("identity", None, None, None),
            ErrorEstimator::VarianceScaling => ("variance_scaling", None, None, None),
            ErrorEstimator::Shrinkage { lambda, raw_lambda, n_error_rows } => (
                "shrinkage",
                Some(lambda.to_bits()),
                Some(raw_lambda.to_bits()),
                Some(*n_error_rows),
            ),
            _ => ("unknown", None, None, None),
        };
        let check = self.reconciled.coherence();
        let mut content = CanonicalWriter::new(TAG_CONTENT);
        content.reals(self.reconciled.all_levels()).reals(self.reconciled.bottom());
        ReconciliationResultWire {
            row_names: self.reconciled.row_names().to_vec(),
            bottom_names: self.reconciled.bottom_names().to_vec(),
            estimator: estimator.to_owned(),
            lambda_bits: lambda,
            raw_lambda_bits: raw_lambda,
            n_error_rows: error_rows,
            structure_identity: self.reconciled.structure_identity().to_hex(),
            source_law_identity: self.source_law_identity.to_hex(),
            base_law_identity: self.reconciled.base_identity().to_hex(),
            law_identity: self.reconciled.law_identity().to_hex(),
            content_digest: content.finish_hex(),
            n_draws: self.reconciled.n_draws(),
            seed: self.seed,
            projection_residual_bits: check.projection_residual().to_bits(),
            projection_tolerance_bits: check.projection_tolerance().to_bits(),
            max_violation_bits: check.max_violation().to_bits(),
            max_tolerance_ratio_bits: check.max_tolerance_ratio().to_bits(),
        }
    }
}

/// The stored form of a [`Reconciliation`]: lineage, identities and the checks it passed, with
/// the reconciled draws as a content digest (they are reproduced by seed on replay).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReconciliationResultWire {
    /// Row names of the all-levels draws.
    pub row_names: Vec<String>,
    /// Bottom-level names.
    pub bottom_names: Vec<String>,
    /// The estimator: `identity`, `variance_scaling` or `shrinkage`.
    pub estimator: String,
    /// The shrinkage intensity used, as bits.
    pub lambda_bits: Option<u64>,
    /// The shrinkage intensity before clipping, as bits.
    pub raw_lambda_bits: Option<u64>,
    /// Error rows a shrinkage estimate was formed from.
    pub n_error_rows: Option<usize>,
    /// Identity of the declared structure.
    pub structure_identity: String,
    /// Identity of the law the base draws were taken from.
    pub source_law_identity: String,
    /// Identity of the retained-draws law that was reconciled.
    pub base_law_identity: String,
    /// Identity of the reconciled law.
    pub law_identity: String,
    /// Digest of the reconciled draws.
    pub content_digest: String,
    /// Number of reconciled draws.
    pub n_draws: usize,
    /// Seed of the base draws.
    pub seed: u64,
    /// Largest entry of `G S - I`, as bits.
    pub projection_residual_bits: u64,
    /// The tolerance it was held to, as bits.
    pub projection_tolerance_bits: u64,
    /// Largest coherence violation over draws and rows, as bits.
    pub max_violation_bits: u64,
    /// Largest violation as a fraction of its tolerance, as bits.
    pub max_tolerance_ratio_bits: u64,
}

/// A scalar contradiction as stored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InconsistentScalarWire {
    /// The observation row.
    pub row: String,
    /// The clock period.
    pub period: usize,
    /// The residual, as bits.
    pub residual_bits: u64,
}

/// The stored form of a [`NowcastResult`]: every real as its bit pattern.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NowcastResultWire {
    /// The target names, in declared order.
    pub names: Vec<String>,
    /// The predictive means, as bits.
    pub mean_bits: Vec<u64>,
    /// The predictive covariance, row-major, as bits.
    pub covariance_bits: Vec<u64>,
    /// The law identity of the predictive law.
    pub law_identity: String,
    /// The declaration digest of the predictive law.
    pub declaration_digest: String,
    /// The log-likelihood over the scalars used, as bits.
    pub log_likelihood_bits: u64,
    /// Scalars that entered the likelihood.
    pub n_used: usize,
    /// Observed scalars the model already determined, with an agreeing value.
    pub n_zero_information: usize,
    /// Design rows not observed.
    pub n_missing: usize,
    /// Observed scalars the model determined and the value contradicted.
    pub inconsistent: Vec<InconsistentScalarWire>,
    /// Filtered state means, `horizon x n_states`, as bits.
    pub filtered_means_bits: Vec<u64>,
    /// Smoothed state means, `horizon x n_states`, as bits, when requested.
    pub smoothed_means_bits: Option<Vec<u64>>,
    /// The reconciliation, when declared.
    pub reconciliation: Option<ReconciliationResultWire>,
}

/// The result of a nowcast.
#[derive(Clone, Debug)]
pub struct NowcastResult {
    plan_identity: SemanticDigest,
    nowcast: NowcastDeclaration,
    predictive: PredictiveLaw,
    horizon: usize,
    n_states: usize,
    filtered_means: Vec<f64>,
    smoothed_means: Option<Vec<f64>>,
    log_likelihood: f64,
    n_used: usize,
    n_zero_information: usize,
    n_missing: usize,
    inconsistent: Vec<InconsistentScalar>,
    reconciliation: Option<Reconciliation>,
    measurement_unit: Option<(String, String)>,
}

impl NowcastResult {
    /// What the measurement records of the unit the result ran under say about its products. A
    /// result computed outside the compiler ran under no unit.
    #[must_use]
    pub fn measurement(&self) -> crate::unit_measurement::Measurement {
        self.measurement_unit
            .as_ref()
            .map_or_else(crate::unit_measurement::Measurement::without_unit, |(kind, id)| {
                crate::unit_measurement::Measurement::of_unit(kind, id)
            })
    }

    /// Record the unit the compiler ran the result under.
    ///
    /// A reconciliation declared in the same plan ran under that unit, so it carries the same
    /// measurement. A reconciliation run afterwards is its own program and stamps itself.
    #[doc(hidden)]
    pub fn set_measurement_unit(&mut self, unit: Option<(&str, &str)>) {
        self.measurement_unit = unit.map(|(kind, id)| (kind.to_owned(), id.to_owned()));
        if let Some(reconciliation) = &mut self.reconciliation {
            reconciliation.set_measurement_unit(unit);
        }
    }

    /// The identity of the plan that produced the result.
    #[must_use]
    pub const fn plan_identity(&self) -> SemanticDigest {
        self.plan_identity
    }

    /// The declaration the result was computed from.
    #[must_use]
    pub const fn nowcast_declaration(&self) -> &NowcastDeclaration {
        &self.nowcast
    }

    /// The names of the target functionals, in declared order.
    #[must_use]
    pub fn names(&self) -> &[String] {
        self.predictive.names()
    }

    /// The predictive means of the targets.
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        self.predictive.mean()
    }

    /// The predictive covariance of the targets, row-major.
    #[must_use]
    pub fn covariance(&self) -> &[f64] {
        self.predictive.covariance()
    }

    /// The predictive law: Gaussian, with the declared model law as the basis of its
    /// normality.
    #[must_use]
    pub fn law(&self) -> ResultLaw {
        self.predictive.law()
    }

    /// The declaration of the predictive law.
    #[must_use]
    pub const fn declaration(&self) -> &LawDeclaration {
        self.predictive.declaration()
    }

    /// The identity of the predictive law under its declaration; no draw enters it.
    #[must_use]
    pub const fn law_identity(&self) -> SemanticDigest {
        self.predictive.law_identity()
    }

    /// `n_draws` joint draws of the targets under a draw-index alignment key naming the law and
    /// `seed`. Draw `i` depends only on `(seed, i)`.
    ///
    /// # Errors
    /// A typed refusal when the draws exceed the context's limits or the law cannot be factored.
    pub fn draws(
        &self,
        n_draws: usize,
        seed: u64,
        ctx: &ExecutionContext,
    ) -> Result<DrawsLaw, NowcastRefusal> {
        self.predictive.draws(n_draws, seed, ctx).map_err(|error| from_model(&error))
    }

    /// Filtered state means `E[alpha_t | y_{<=t}]`, `horizon x n_states` row-major.
    #[must_use]
    pub fn filtered_means(&self) -> &[f64] {
        &self.filtered_means
    }

    /// Smoothed state means `E[alpha_t | y]`, `horizon x n_states`, when requested.
    #[must_use]
    pub fn smoothed_means(&self) -> Option<&[f64]> {
        self.smoothed_means.as_deref()
    }

    /// Number of clock periods.
    #[must_use]
    pub const fn horizon(&self) -> usize {
        self.horizon
    }

    /// Number of states of the model.
    #[must_use]
    pub const fn n_states(&self) -> usize {
        self.n_states
    }

    /// The log-likelihood of the data over the scalars used.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// Scalar observations that entered the likelihood.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }

    /// Observed scalars the model already determined and the value agreed with.
    #[must_use]
    pub const fn n_zero_information(&self) -> usize {
        self.n_zero_information
    }

    /// Observation rows that were not observed (a ragged edge or a missing value). They are
    /// skipped, never imputed.
    #[must_use]
    pub const fn n_missing(&self) -> usize {
        self.n_missing
    }

    /// Count of observed scalars the model determined exactly and the value contradicted.
    #[must_use]
    pub fn n_inconsistent(&self) -> usize {
        self.inconsistent.len()
    }

    /// The contradicted scalars with their residuals.
    #[must_use]
    pub fn inconsistent_scalars(&self) -> &[InconsistentScalar] {
        &self.inconsistent
    }

    /// The reconciliation of the law, when one was declared.
    #[must_use]
    pub const fn reconciliation(&self) -> Option<&Reconciliation> {
        self.reconciliation.as_ref()
    }

    /// Reconcile the predictive law over a declared aggregation structure, after the fact.
    ///
    /// The base draws are the ones a declared reconciliation of the same plan would use, so
    /// the reconciled law equals the one a composed plan returns for the same declaration. The
    /// outcome is not part of this result's artifact; declare the reconciliation in the plan
    /// for one study that replays from one artifact.
    ///
    /// # Errors
    /// As [`reconcile_law`].
    #[doc(hidden)]
    pub fn reconcile(
        &self,
        plan: &ReconciliationDeclaration,
        ctx: &ExecutionContext,
    ) -> Result<Reconciliation, NowcastRefusal> {
        poll(ctx)?;
        let compiled = compile_reconciliation(plan, self.predictive.names())?;
        check_draw_cells(compiled.draws, self.predictive.dim())?;
        let cells = (compiled.draws as u128).saturating_mul(self.predictive.dim() as u128);
        quote(ctx, cells.saturating_mul(self.predictive.dim() as u128), cells.saturating_mul(24))?;
        let draws = self
            .predictive
            .draws(compiled.draws, compiled.seed, ctx)
            .map_err(|error| from_model(&error))?;
        run_reconciliation(
            &compiled,
            &ResultLaw::Draws(draws),
            self.predictive.declaration(),
            self.predictive.names(),
            self.predictive.law_identity(),
            ctx,
        )
    }

    /// Reconcile after admitting the rolling error sample against the current ledger.
    ///
    /// # Errors
    /// As [`Self::reconcile`], or a mismatch, unknown overlap, or training/test overlap.
    #[doc(hidden)]
    pub fn reconcile_rolling(
        &self,
        plan: &ReconciliationDeclaration,
        ledger: &EvidenceLedger,
        source: SourceId,
        ctx: &ExecutionContext,
    ) -> Result<Reconciliation, NowcastRefusal> {
        poll(ctx)?;
        plan.covariance.admit_rolling_errors(ledger, source)?;
        self.reconcile(plan, ctx).map(|result| result.with_rolling_error_source(source))
    }

    /// The result as stored in an artifact.
    #[must_use]
    pub fn to_wire(&self) -> NowcastResultWire {
        NowcastResultWire {
            names: self.predictive.names().to_vec(),
            mean_bits: self.predictive.mean().iter().map(|v| v.to_bits()).collect(),
            covariance_bits: self.predictive.covariance().iter().map(|v| v.to_bits()).collect(),
            law_identity: self.predictive.law_identity().to_hex(),
            declaration_digest: self.predictive.declaration().declaration().to_hex(),
            log_likelihood_bits: self.log_likelihood.to_bits(),
            n_used: self.n_used,
            n_zero_information: self.n_zero_information,
            n_missing: self.n_missing,
            inconsistent: self
                .inconsistent
                .iter()
                .map(|scalar| InconsistentScalarWire {
                    row: scalar.row.clone(),
                    period: scalar.period,
                    residual_bits: scalar.residual.to_bits(),
                })
                .collect(),
            filtered_means_bits: self.filtered_means.iter().map(|v| v.to_bits()).collect(),
            smoothed_means_bits: self
                .smoothed_means
                .as_ref()
                .map(|means| means.iter().map(|v| v.to_bits()).collect()),
            reconciliation: self.reconciliation.as_ref().map(Reconciliation::to_wire),
        }
    }
}

/// Premises the nowcast states and does not discharge: a missing value is skipped rather than
/// imputed, the parameters are the declared ones, and the predictive law is the declared model's.
fn nowcast_premises(fit: SemanticDigest) -> [ObligationRef; 3] {
    [
        ObligationRef::new(fit, "missing_at_random"),
        ObligationRef::new(fit, "parameter_treatment"),
        ObligationRef::new(fit, "model_correctness"),
    ]
}

/// Reconcile the jointly aligned draws `base` of a law over a compiled structure.
fn run_reconciliation(
    plan: &CompiledReconciliation,
    base: &ResultLaw,
    declaration: &LawDeclaration,
    names: &[String],
    source_law_identity: SemanticDigest,
    ctx: &ExecutionContext,
) -> Result<Reconciliation, NowcastRefusal> {
    let reconciled = reconcile(&plan.structure, base, declaration, names, &plan.covariance, ctx)
        .map_err(|error| from_reconcile(&error))?;
    Ok(Reconciliation {
        reconciled,
        source_law_identity,
        seed: plan.seed,
        rolling_error_source: None,
        measurement_unit: None,
    })
}

/// Reconcile any law with named coordinates over a declared aggregation structure.
///
/// A law of retained joint draws is reconciled as it is. Any other law is sampled `draws`
/// times from `seed` when it declares the sample operation, and refused naming the law and the
/// operation when it does not: nothing is approximated from another operation. The coordinates
/// of the law must be exactly the rows of the structure, by name.
///
/// # Errors
/// A typed refusal: a law that does not declare sampling, a structure row or law coordinate
/// without a counterpart, a rank-deficient or incoherent structure, a covariance that is not
/// positive definite, unaligned draws, or a budget or cancellation refusal.
#[doc(hidden)]
pub fn reconcile_law(
    law: &ResultLaw,
    declaration: &LawDeclaration,
    names: &[String],
    plan: &ReconciliationDeclaration,
    ctx: &ExecutionContext,
) -> Result<Reconciliation, NowcastRefusal> {
    poll(ctx)?;
    if names.len() != law.dimension() {
        return Err(reconcile_refusal(
            format!("{} names for a law of {} coordinates", names.len(), law.dimension()),
            details::SERIES_MISMATCH,
            antecedent_core::reason_code!("invalid_argument"),
            "name every coordinate of the law",
        ));
    }
    CompiledReconciliation::for_law(plan, names)?.execute_law(law, declaration, names, ctx)
}

impl CompiledReconciliation {
    /// Compile the structure against the input's column names.
    ///
    /// # Errors
    /// A malformed structure or unmatched names.
    pub fn for_law(
        plan: &ReconciliationDeclaration,
        names: &[String],
    ) -> Result<Self, NowcastRefusal> {
        compile_reconciliation(plan, names)
    }

    /// Names in the result's column order.
    #[must_use]
    pub fn row_names(&self) -> &[String] {
        self.structure.row_names()
    }

    /// Reconcile a law with the compiled structure.
    ///
    /// # Errors
    /// As [`reconcile_law`] after the structure has been compiled.
    pub fn execute_law(
        &self,
        law: &ResultLaw,
        declaration: &LawDeclaration,
        names: &[String],
        ctx: &ExecutionContext,
    ) -> Result<Reconciliation, NowcastRefusal> {
        poll(ctx)?;
        let source_identity = law.law_identity(declaration);
        let sampled;
        let base: &ResultLaw = if law.as_draws().is_some() {
            law
        } else {
            if !law.declares(Operation::Sample) {
                return Err(operation_undeclared(format!(
                    "the {} law does not declare {}",
                    law.form(),
                    Operation::Sample
                )));
            }
            check_draw_cells(self.draws, law.dimension())?;
            let cells = (self.draws as u128).saturating_mul(law.dimension() as u128);
            quote(ctx, cells.saturating_mul(law.dimension() as u128), cells.saturating_mul(24))?;
            let mut rng = CausalRng::from_seed(self.seed);
            let drawn = law.sample(self.draws, &mut rng, ctx).map_err(|error| from_law(&error))?;
            let mut run = CanonicalWriter::new(TAG_RUN);
            run.bytes(source_identity.as_bytes()).word(self.seed);
            let layout = CanonicalWriter::new(TAG_LAYOUT).finish();
            let alignment = AlignmentKey::DrawIndex {
                run: SemanticDigest::from_bytes(run.finish()),
                chain_layout: SemanticDigest::from_bytes(layout),
            };
            sampled = ResultLaw::Draws(drawn.with_alignment(alignment));
            &sampled
        };
        run_reconciliation(self, base, declaration, names, source_identity, ctx)
    }
}

impl CompiledNowcast {
    /// Run the filter (and the smoother when declared), form the predictive law of the targets
    /// and, when declared, reconcile it.
    ///
    /// The work and storage of every stage are quoted against the context before anything
    /// proportional to them is allocated, and cancellation is polled between the stages and
    /// inside each kernel.
    ///
    /// # Errors
    /// A typed refusal for a budget the context does not admit, cancellation, a numerical
    /// failure or an incoherent reconciliation.
    pub fn execute(&self, ctx: &ExecutionContext) -> Result<NowcastResult, NowcastRefusal> {
        poll(ctx)?;
        quote_run(self, ctx)?;
        let options = FilterOptions::default();
        let smoothed_means = if self.declaration.smooth {
            let options = SmootherOptions::default().with_covariances(false);
            let output = smooth(&self.model, &self.design, &self.observations, &options, ctx)
                .map_err(|error| from_model(&error))?;
            Some(output.state_means().to_vec())
        } else {
            None
        };
        poll(ctx)?;
        let predictive = predictive_law(
            &self.model,
            &self.design,
            &self.observations,
            &self.loading,
            &self.targets,
            &self.scope,
            &options,
            ctx,
        )
        .map_err(|error| from_model(&error))?;
        // The filter states the fit. The premises the method leaves unresolved are recorded
        // on that declaration, beside the kernel, before any downstream operation reads it.
        let fit = *predictive.declaration().declaration();
        let predictive = predictive.with_obligations(nowcast_premises(fit));
        let reconciliation = match &self.reconciliation {
            Some(plan) => {
                check_draw_cells(plan.draws, predictive.dim())?;
                let draws = predictive
                    .draws(plan.draws, plan.seed, ctx)
                    .map_err(|error| from_model(&error))?;
                let base = ResultLaw::Draws(draws);
                Some(run_reconciliation(
                    plan,
                    &base,
                    predictive.declaration(),
                    predictive.names(),
                    predictive.law_identity(),
                    ctx,
                )?)
            }
            None => None,
        };
        let inconsistent = predictive
            .inconsistent_scalars()
            .iter()
            .map(|conflict| InconsistentScalar {
                row: self.design.row_name(conflict.row).to_owned(),
                period: conflict.period,
                residual: conflict.residual,
            })
            .collect();
        let filtered_means = predictive.filtered_means().to_vec();
        let (log_likelihood, n_used) = (predictive.log_likelihood(), predictive.n_used());
        let (n_zero_information, n_missing) =
            (predictive.n_zero_information(), predictive.n_missing());
        Ok(NowcastResult {
            plan_identity: self.identity,
            nowcast: self.declaration.clone(),
            predictive,
            horizon: self.design.horizon(),
            n_states: self.design.base_dim(),
            filtered_means,
            smoothed_means,
            log_likelihood,
            n_used,
            n_zero_information,
            n_missing,
            inconsistent,
            reconciliation,
            measurement_unit: None,
        })
    }
}

/// A count of `draws` joint draws of `dimension` coordinates, checked to fit the address space
/// before any allocation.
pub(super) fn check_draw_cells(draws: usize, dimension: usize) -> Result<(), NowcastRefusal> {
    match draws.checked_mul(dimension).and_then(|cells| cells.checked_mul(8)) {
        Some(bytes) if isize::try_from(bytes).is_ok() => Ok(()),
        _ => Err(parameter(format!(
            "{draws} draws of {dimension} coordinates do not fit the address space"
        ))),
    }
}
