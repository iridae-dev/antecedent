//! Prepared smoothed dose-response transport grid.
//!
//! Preparation checks the smoothed-dose query, derives the transport certificate once
//! and validates the request (bounds, known density, dose support, local support)
//! before any nuisance is fitted. Estimation cross-fits the outcome and membership
//! nuisances on the retained rows under the frozen seed and never identifies again;
//! refresh replaces the rows of the same schema and sampling design and keeps the
//! certificate. The result is the grid of points with their quadrature, smoothing-bias
//! and support records and the interval status.
//!
//! [`PreparedSmoothedDose::interval`] reports the pointwise joint outer-refit
//! percentile-bootstrap interval of `antecedent_estimate::smoothed_dose_interval_internal`
//! with the calibration slot of the smoothed-dose coverage records; calibration annotates
//! the interval and never withholds it. A replicate that fails withholds every interval
//! for that stated reason.
use super::StudyBuilder;
use super::transport_common::{err, estimate_err};
use crate::analysis::supplied_identity::{Declaration, Wire, encoded};
use crate::analysis::supplied_terminal::{enter_family, enter_family_ambient};
use crate::planner::lowered::ProgramCell;
use crate::support::unit::UnitId;
use antecedent_core::{ExecutionContext, SmoothedDoseTransportQuery};
use antecedent_estimate::{
    EstimatorMenu, SmoothedDoseEstimate, SmoothedDoseInput, SmoothedDoseOptions,
};
use antecedent_graph::SelectionDiagram;
use antecedent_identify::{TransportIdentification, TransportIdentifier};
use antecedent_io::IoError;
use antecedent_io::smoothed_dose_artifact::{
    SmoothedDoseArtifactInput, SmoothedDoseArtifactWire, SmoothedDoseConsumeLimits,
};

const DOSE_RESPONSE_UNIT: UnitId = UnitId::new("design_based.smoothed_dose_response");

/// A prepared smoothed dose transport: frozen certificate, query, rows, options and seed.
#[derive(Clone, Debug)]
pub struct PreparedSmoothedDose {
    diagram: SelectionDiagram,
    query: SmoothedDoseTransportQuery,
    identification: TransportIdentification,
    input: std::sync::Arc<SmoothedDoseInput>,
    options: SmoothedDoseOptions,
    variable_names: Vec<String>,
    seed: u64,
    zero_weight_rows: u64,
}

/// The pointwise bootstrap interval of a smoothed dose-response grid with its calibration.
#[derive(Clone, Debug)]
pub struct SmoothedDoseInterval {
    run: antecedent_estimate::SmoothedDoseIntervalRun,
    calibration: antecedent_io_core::contract_section::CalibrationSlotWire,
    unit: UnitId,
}

impl SmoothedDoseInterval {
    /// The capability that produced this run.
    #[must_use]
    pub const fn unit(&self) -> UnitId {
        self.unit
    }

    /// The point run the interval is built around.
    #[must_use]
    pub const fn point(&self) -> &SmoothedDoseEstimate {
        &self.run.point
    }

    /// Pointwise percentile interval per grid dose; `None` for every dose when a replicate
    /// failed (see [`Self::uncertainty_reason`]).
    #[must_use]
    pub fn intervals(&self) -> &[Option<(f64, f64)>] {
        &self.run.intervals
    }

    /// Why no interval was produced, when none was.
    #[must_use]
    pub fn uncertainty_reason(&self) -> Option<&str> {
        self.run.uncertainty_reason.as_deref()
    }

    /// The refusal of every failed bootstrap replicate, as `(replicate, reason)` in replicate
    /// order; empty when every replicate succeeded.
    #[must_use]
    pub fn failure_reasons(&self) -> &[(u32, String)] {
        &self.run.failure_reasons
    }

    /// Successful replicate estimates, one per grid dose, in replicate order.
    #[must_use]
    pub fn replicates(&self) -> &[(u32, Vec<f64>)] {
        &self.run.replicates
    }

    /// Calibration of the reported interval.
    #[deprecated(since = "3.1.0", note = "use measurement()")]
    #[must_use]
    pub const fn calibration(&self) -> &antecedent_io_core::contract_section::CalibrationSlotWire {
        &self.calibration
    }

    /// What the measurement records say about the products of the unit this ran under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(self.unit)
    }
}

/// One execution: the verified artifact wire that carries the grid and its evidence.
#[derive(Clone, Debug)]
pub struct SmoothedDoseResult {
    wire: SmoothedDoseArtifactWire,
    identity: String,
    unit: Option<UnitId>,
}

impl SmoothedDoseResult {
    /// The capability that produced a live result. A replay has no publication unit.
    #[must_use]
    pub const fn unit(&self) -> Option<UnitId> {
        self.unit
    }

    /// What the measurement records say about the products of the unit this ran under; a replay has no publication unit and states so.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::publication_measurement(self.unit)
    }

    /// The grid with its fold models, diagnostics and the interval status.
    #[must_use]
    pub const fn estimate(&self) -> &SmoothedDoseEstimate {
        &self.wire.result
    }

    /// Frozen scientific execution identity.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// The verified artifact wire.
    #[must_use]
    pub const fn wire(&self) -> &SmoothedDoseArtifactWire {
        &self.wire
    }

    /// Export the grid with its certificate, rows, fold models and evidence; a consumer
    /// replays it without fitting.
    ///
    /// # Errors
    /// Verification or encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        self.wire.verify(
            SmoothedDoseConsumeLimits::default(),
            &ExecutionContext::production_default(self.wire.seed),
        )?;
        crate::analysis::family_container::wrap(FAMILY_KIND, &self.wire.export()?)
    }
}

/// Independently consume an artifact: re-derive the certificate, recompute the folds,
/// re-predict every nuisance from the stored fold models and replay the grid bit for
/// bit, without fitting or resampling. The replay runs under `limits` (rows, covariates
/// and a memory limit below the mandatory cap) and `ctx`'s cancellation token and hard
/// memory limit.
///
/// # Errors
/// Any decoding or verification failure; a replay workspace above the memory limit;
/// cancellation (`transport_budget_cancel`).
pub fn consume_smoothed_dose_artifact(
    bytes: &[u8],
    limits: SmoothedDoseConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<SmoothedDoseResult, IoError> {
    let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
    let consumed = SmoothedDoseArtifactWire::consume(bytes, limits, ctx)?;
    let identity = consumed.wire.identity()?;
    Ok(SmoothedDoseResult { wire: consumed.wire, identity, unit: None })
}

impl StudyBuilder {
    /// Prepare the smoothed dose-response transport grid.
    ///
    /// `variable_names` names every graph coordinate (binding them into the artifact's
    /// verified identity), or is empty.
    ///
    /// # Errors
    /// A malformed query, an uncertified graph, a request outside the frozen bounds, an
    /// estimated density, invalid or thin dose support, invalid rows or cancellation.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "the operation accepts owned input as part of its interface"
    )]
    pub fn smoothed_dose_transport(
        diagram: SelectionDiagram,
        query: SmoothedDoseTransportQuery,
        input: SmoothedDoseInput,
        options: SmoothedDoseOptions,
        variable_names: Vec<String>,
        ctx: &ExecutionContext,
    ) -> Result<PreparedSmoothedDose, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "smoothed dose transport prepare")
            .map_err(estimate_err)?;
        query.validate().map_err(err)?;
        if !variable_names.is_empty()
            && variable_names.len() != diagram.causal_graph().nodes().len()
        {
            return Err(err("variable names must cover every graph coordinate"));
        }
        let identification = TransportIdentifier::new().identify_with_context_kernel(
            &diagram,
            &query.transport_query(),
            ctx,
        )?;
        // Rows of sampling weight zero stand for no population: they are deleted before anything
        // else, and the artifact binds the rows that were analysed.
        let (input, zero_weight_rows) = input.without_zero_weight_rows().map_err(estimate_err)?;
        antecedent_estimate::validate_smoothed_dose(&identification, &query, &input, &options)
            .map_err(estimate_err)?;
        Ok(PreparedSmoothedDose {
            diagram,
            query,
            identification,
            input: std::sync::Arc::new(input),
            options,
            variable_names,
            seed: ctx.rng.master_seed(),
            zero_weight_rows,
        })
    }

    /// The estimator menu for this graph and smoothed-dose query under the release
    /// default options: inspection only.
    ///
    /// # Errors
    /// A malformed query or an identification failure that is not itself a menu outcome.
    pub fn smoothed_dose_menu(
        diagram: &SelectionDiagram,
        query: &SmoothedDoseTransportQuery,
        options: Option<&SmoothedDoseOptions>,
    ) -> Result<EstimatorMenu, IoError> {
        query.validate().map_err(err)?;
        let identification =
            TransportIdentifier::new().identify(diagram, &query.transport_query())?;
        Ok(antecedent_estimate::smoothed_dose_estimator_menu(&identification, query, options, None))
    }
}

impl PreparedSmoothedDose {
    /// Estimate on the retained rows and frozen seed. The certificate is not re-derived.
    ///
    /// # Errors
    /// Fit, support (`dose_response.membership_overlap`), quadrature
    /// (`dose_response.quadrature_tolerance`), a workspace estimate above the mandatory
    /// memory cap or the context's lower hard limit, or cancellation.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<SmoothedDoseResult, IoError> {
        self.publish_dose(ctx, "PreparedSmoothedDose::estimate", |scoped, unit| {
            self.estimate_point(scoped, unit).map(|output| (output, None))
        })
    }

    fn estimate_point(
        &self,
        ctx: &ExecutionContext,
        unit: UnitId,
    ) -> Result<SmoothedDoseResult, IoError> {
        let mut ctx = ctx.clone();
        ctx.rng = antecedent_core::RngFactory::from_seed(self.seed);
        let result = antecedent_estimate::estimate_smoothed_dose(
            &self.identification,
            &self.query,
            &self.input,
            &self.options,
            &ctx,
        )
        .map_err(estimate_err)?;
        let wire = SmoothedDoseArtifactWire::checked(SmoothedDoseArtifactInput {
            graph: self.diagram.causal_graph(),
            selections: self.diagram.selection_targets().iter().map(|v| v.raw()).collect(),
            query: &self.query,
            variable_names: &self.variable_names,
            identification: &self.identification,
            input: &self.input,
            options: &self.options,
            seed: self.seed,
            result: &result,
            ctx: &ctx,
        })?;
        let identity = wire.identity()?;
        Ok(SmoothedDoseResult { wire, identity, unit: Some(unit) })
    }

    /// The pointwise joint outer-refit percentile-bootstrap interval of the grid, built
    /// on the frozen seed, with its calibration slot.
    ///
    /// # Errors
    /// The refusals of the estimate, a bootstrap below the replicate floor
    /// (`dose_response.bootstrap_below_floor`), a workspace above the memory cap, or
    /// cancellation.
    pub fn interval(&self, ctx: &ExecutionContext) -> Result<SmoothedDoseInterval, IoError> {
        self.publish_dose(ctx, "PreparedSmoothedDose::interval", |scoped, unit| {
            self.estimate_interval(scoped, unit)
        })
    }

    fn estimate_interval(
        &self,
        ctx: &ExecutionContext,
        unit: UnitId,
    ) -> Result<(SmoothedDoseInterval, Option<&'static str>), IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "smoothed dose interval")
            .map_err(estimate_err)?;
        let mut ctx = ctx.clone();
        ctx.rng = antecedent_core::RngFactory::from_seed(self.seed);
        let run = antecedent_estimate::smoothed_dose_interval_internal(
            &self.identification,
            &self.query,
            &self.input,
            &self.options,
            &ctx,
        )
        .map_err(estimate_err)?;
        let calibration = smoothed_dose_interval_slot(
            unit,
            &run.intervals,
            self.options.coverage_level,
            self.input.outcome.len() as u64,
            run.replicates.len(),
        );
        let method =
            if run.intervals.iter().any(Option::is_some) { "percentile_bootstrap" } else { "none" };
        Ok((SmoothedDoseInterval { run, calibration, unit }, Some(method)))
    }

    fn publish_dose<T>(
        &self,
        ctx: &ExecutionContext,
        entry: &'static str,
        evaluate: impl FnOnce(&ExecutionContext, UnitId) -> Result<(T, Option<&'static str>), IoError>,
    ) -> Result<T, IoError> {
        let design = (
            self.input.serial_lag.is_some(),
            self.input.cluster.is_some(),
            self.input.sampling_weights.is_some(),
        );
        let cell = match design {
            (true, _, true) => ProgramCell::SmoothedDoseSerialWeighted,
            (true, _, false) => ProgramCell::SmoothedDoseSerial,
            (false, true, true) => ProgramCell::SmoothedDoseClusteredWeighted,
            (false, true, false) => ProgramCell::SmoothedDoseClustered,
            (false, false, true) => ProgramCell::SmoothedDoseWeighted,
            (false, false, false) => ProgramCell::SmoothedDoseResponse,
        };
        let question =
            input_question("antecedent.transport.smoothed_dose_response.v2", &self.input)?;
        let (scoped, publication) = enter_family(ctx, cell, entry, question)
            .map_err(antecedent_estimate::EstimationError::from)?;
        let route = cell.plan_route();
        let unit = UnitId::new(route.unit().unwrap_or(route.as_str()));
        let (result, method) = evaluate(&scoped, unit)?;
        if let Some(method) = method {
            publication.returned_interval(method);
            Ok(result)
        } else {
            publication.finish(Ok(result))
        }
    }

    /// Replace the rows with a compatible snapshot after validation; the certificate,
    /// query, options and seed are unchanged.
    ///
    /// # Errors
    /// A changed feature schema or sampling design (`transport.reprepare_required`),
    /// invalid rows, an invalid or thin dose support, or cancellation.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "the operation accepts owned input as part of its interface"
    )]
    pub fn refresh(
        &self,
        input: SmoothedDoseInput,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "smoothed dose refresh")
            .map_err(estimate_err)?;
        if input.features != self.input.features || input.sampling != self.input.sampling {
            return Err(err(antecedent_core::reason_details::transport::REPREPARE_REQUIRED));
        }
        let (input, zero_weight_rows) = input.without_zero_weight_rows().map_err(estimate_err)?;
        antecedent_estimate::validate_smoothed_dose(
            &self.identification,
            &self.query,
            &input,
            &self.options,
        )
        .map_err(estimate_err)?;
        Ok(Self { input: std::sync::Arc::new(input), zero_weight_rows, ..self.clone() })
    }

    /// Rows of declared sampling weight zero that were deleted before preparation (they stand
    /// for no population; the artifact binds the rows that remain).
    #[must_use]
    pub const fn zero_weight_rows(&self) -> u64 {
        self.zero_weight_rows
    }

    /// Reconfigure the execution stream while sharing the immutable input and checked certificate.
    /// # Errors
    /// Cancellation or physical workspace refusal under the caller's policy.
    pub fn with_seed(&self, seed: u64, ctx: &ExecutionContext) -> Result<Self, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "transport execution reconfiguration")
            .map_err(estimate_err)?;
        let bytes = antecedent_estimate::smoothed_dose::smoothed_dose_workspace_bytes(
            self.query.grid.len(),
            &self.input,
            &self.options,
            ctx,
            true,
        );
        let cap = antecedent_estimate::smoothed_dose::smoothed_dose_memory_cap(ctx);
        if bytes.is_none_or(|bytes| bytes > cap) {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("transport_budget_cancel"),
                message: "smoothed dose workspace budget during execution reconfiguration".into(),
            });
        }
        let mut branch = self.clone();
        branch.seed = seed;
        Ok(branch)
    }

    /// The estimator menu for this prepared graph, query and options.
    #[must_use]
    pub fn estimator_menu(&self) -> EstimatorMenu {
        antecedent_estimate::smoothed_dose_estimator_menu(
            &self.identification,
            &self.query,
            Some(&self.options),
            Some(self.input.sampling),
        )
    }

    /// The frozen smoothed-dose query.
    #[must_use]
    pub const fn query(&self) -> &SmoothedDoseTransportQuery {
        &self.query
    }

    /// The frozen request options.
    #[must_use]
    pub const fn options(&self) -> &SmoothedDoseOptions {
        &self.options
    }

    /// The certificate derived at preparation.
    #[must_use]
    pub const fn identification(&self) -> &TransportIdentification {
        &self.identification
    }
}

use antecedent_io::bayesian_posterior_row_artifact::{
    PosteriorRowConsumeLimits, PosteriorRowResultWire,
};
use antecedent_io::smoothed_dose_posterior_artifact::{
    SmoothedDosePosteriorArtifactInput, SmoothedDosePosteriorArtifactWire,
    SmoothedDosePosteriorModelWire,
};

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "smoothed-dose";

/// Kind of the study-container node that holds a posterior encoding.
const POSTERIOR_KIND: &str = "smoothed-dose-posterior";

/// One posterior execution: the verified artifact wire that carries the joint posterior of
/// `psi_h` over the grid and the evidence it replays from.
///
/// The posterior is the Bayesian counterpart of the point estimate of
/// [`PreparedSmoothedDose::estimate`] on the same coordinate (the smoothed dose response at
/// each grid dose under the same certificate). It is explicitly unsupported with calibration
/// `not_measured`; the interval route of the point estimate stays closed.
#[derive(Clone, Debug)]
pub struct SmoothedDosePosteriorResult {
    wire: SmoothedDosePosteriorArtifactWire,
    unit: Option<UnitId>,
}

impl SmoothedDosePosteriorResult {
    /// The capability that produced a live result. A replay has no publication unit.
    #[must_use]
    pub const fn unit(&self) -> Option<UnitId> {
        self.unit
    }

    /// What the measurement records say about the products of the unit this ran under; a replay has no publication unit and states so.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::publication_measurement(self.unit)
    }

    /// The retained posterior: per-dose summaries, joint covariance across the grid and the
    /// exact Gaussian moments when the residual variance is known.
    #[must_use]
    pub const fn result(&self) -> &PosteriorRowResultWire {
        &self.wire.result
    }

    /// The verified artifact wire.
    #[must_use]
    pub const fn wire(&self) -> &SmoothedDosePosteriorArtifactWire {
        &self.wire
    }

    /// Export the posterior with its certificate, rows and model; a consumer replays it.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        crate::analysis::family_container::wrap(POSTERIOR_KIND, &self.wire.export()?)
    }
}

/// Independently consume a smoothed-dose posterior artifact: re-derive the certificate from
/// the stored graph and query, recompute the posterior from the stored rows and seed, and
/// accept only a bit-identical result.
///
/// # Errors
/// Any decoding or verification failure, with its typed reason.
pub fn consume_smoothed_dose_posterior_artifact(
    bytes: &[u8],
    limits: PosteriorRowConsumeLimits,
) -> Result<SmoothedDosePosteriorResult, IoError> {
    let bytes = &crate::analysis::family_container::unwrap(bytes, POSTERIOR_KIND)?;
    let wire = SmoothedDosePosteriorArtifactWire::consume_typed(bytes, limits)?;
    Ok(SmoothedDosePosteriorResult { wire, unit: None })
}

/// Consume a smoothed-dose posterior artifact under caller execution authority.
///
/// # Errors
/// Any decoding or verification failure, including cancellation or admission refusal.
pub fn consume_smoothed_dose_posterior_artifact_with_context(
    bytes: &[u8],
    limits: PosteriorRowConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<SmoothedDosePosteriorResult, IoError> {
    let bytes = &crate::analysis::family_container::unwrap(bytes, POSTERIOR_KIND)?;
    let wire = SmoothedDosePosteriorArtifactWire::consume_typed_with_context(bytes, limits, ctx)?;
    Ok(SmoothedDosePosteriorResult { wire, unit: None })
}

impl PreparedSmoothedDose {
    /// The Bayesian posterior of the smoothed dose response over the grid, under
    /// the declared outcome model, on the retained rows and certificate.
    ///
    /// # Errors
    /// A typed refusal: an uncertified graph, a grid window outside the declared dose
    /// support, fewer than `min_local_rows` source rows in a window, no target rows, or an
    /// invalid prior or draw count.
    pub fn posterior_with_context(
        &self,
        model: SmoothedDosePosteriorModelWire,
        ctx: &ExecutionContext,
    ) -> Result<SmoothedDosePosteriorResult, IoError> {
        self.publish_posterior(model, Some(ctx), "PreparedSmoothedDose::posterior_with_context")
    }

    /// The posterior under the context-free native workspace cap.
    ///
    /// # Errors
    /// Invalid premises or posterior inputs.
    #[deprecated(since = "3.1.0", note = "use posterior_with_context; removed in 4.0")]
    pub fn posterior(
        &self,
        model: SmoothedDosePosteriorModelWire,
    ) -> Result<SmoothedDosePosteriorResult, IoError> {
        self.publish_posterior(model, None, "PreparedSmoothedDose::posterior")
    }

    fn publish_posterior(
        &self,
        model: SmoothedDosePosteriorModelWire,
        ctx: Option<&ExecutionContext>,
        entry: &'static str,
    ) -> Result<SmoothedDosePosteriorResult, IoError> {
        let cell = ProgramCell::SmoothedDoseOutcomePosterior;
        let question =
            input_question("antecedent.transport.smoothed_dose_posterior.v2", &self.input)?;
        let (scoped, publication) = match ctx {
            Some(ctx) => enter_family(ctx, cell, entry, question),
            None => enter_family_ambient(cell, entry, question),
        }
        .map_err(antecedent_estimate::EstimationError::from)?;
        let route = cell.plan_route();
        let unit = UnitId::new(route.unit().unwrap_or(route.as_str()));
        let input = SmoothedDosePosteriorArtifactInput {
            graph: self.diagram.causal_graph(),
            selections: self.diagram.selection_targets().iter().map(|v| v.raw()).collect(),
            query: &self.query,
            variable_names: &self.variable_names,
            identification: &self.identification,
            input: &self.input,
            model,
        };
        let wire = match ctx {
            Some(_) => SmoothedDosePosteriorArtifactWire::checked_with_context(input, &scoped),
            None => antecedent_core::numerical_admission::with_context(&scoped, || {
                SmoothedDosePosteriorArtifactWire::checked(input)
            }),
        }?;
        let result = SmoothedDosePosteriorResult { wire, unit: Some(unit) };
        publication.returned_interval("posterior_quantile");
        Ok(result)
    }
}

/// Calibration match key and scope of the smoothed dose-response bootstrap band.
fn smoothed_dose_interval_basis(
    level: f64,
    row_count: u64,
    replicates: usize,
) -> antecedent_io_core::calibration::CalibrationBasisWire {
    use antecedent_io_core::calibration::{
        CalibrationBasisWire, CalibrationKeyWire, CalibrationScopeWire,
    };
    CalibrationBasisWire {
        key: CalibrationKeyWire {
            validation: "not_applicable".into(),
            query: "ClassicalTransport".into(),
            graph_class: "Admg".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: "transport.smoothed_dose_transport_aipw".into(),
            interval_method: "percentile_bootstrap".into(),
            se_kind: "percentile".into(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: "smoothed_dose_response".into(),
            level,
            identification: "point".into(),
        },
        scope: CalibrationScopeWire {
            row_count,
            replicates_ok: Some(u32::try_from(replicates).unwrap_or(u32::MAX)),
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
    }
}

/// The slot of the band: what the coverage records give the route's construction when every
/// grid point has an interval, and not measured when any point has none.
fn smoothed_dose_interval_slot<T>(
    unit: UnitId,
    intervals: &[Option<T>],
    level: f64,
    row_count: u64,
    replicates: usize,
) -> antecedent_io_core::contract_section::CalibrationSlotWire {
    if intervals.is_empty() || intervals.iter().any(Option::is_none) {
        antecedent_io_core::contract_section::CalibrationSlotWire::not_measured(
            antecedent_io_core::calibration::NO_INTERVAL_REPORTED,
        )
    } else if unit == DOSE_RESPONSE_UNIT {
        antecedent_io_core::calibration::capability_interval_slot(
            unit.as_str(),
            &smoothed_dose_interval_basis(level, row_count, replicates),
        )
    } else {
        antecedent_io_core::contract_section::CalibrationSlotWire::not_measured(
            antecedent_io_core::calibration::CONSTRUCTION_NOT_MEASURED,
        )
    }
}

/// The identity of one smoothed dose-response entry: the rows and declared design, by the
/// input's wire encoding (covariate columns, outcome, doses, densities, source membership,
/// sampling, weights, clusters and lag).
fn question_of(tag: &str, input: &SmoothedDoseInput) -> [u8; 32] {
    let mut d = Declaration::new(tag);
    d.field("input", &Wire(input));
    d.finish()
}

fn input_question(tag: &str, input: &SmoothedDoseInput) -> Result<[u8; 32], IoError> {
    encoded("smoothed_dose", || question_of(tag, input))
        .map_err(|error| IoError::Convert(error.to_string()))
}

#[cfg(test)]
mod standing_tests {
    use super::*;

    fn input(outcome: f64) -> SmoothedDoseInput {
        SmoothedDoseInput {
            features: vec![0],
            covariates: vec![vec![0.5, 1.5]],
            outcome: vec![outcome, 0.0],
            dose: vec![1.0, 2.0],
            dose_density: vec![0.5, 0.5],
            source: vec![true, false],
            sampling: antecedent_estimate::TrialSampling::NestedCohort,
            sampling_weights: None,
            cluster: None,
            serial_lag: None,
        }
    }

    #[test]
    fn the_smoothed_dose_question_is_deterministic_and_binds_every_number() {
        let tag = "antecedent.test.smoothed_dose.v1";
        let base = question_of(tag, &input(1.0));
        assert_eq!(base, question_of(tag, &input(1.0)));
        assert_ne!(base, question_of(tag, &input(1.5)));
        let mut weighted = input(1.0);
        weighted.sampling_weights = Some(vec![1.0, 1.0]);
        assert_ne!(base, question_of(tag, &weighted));
        assert_ne!(base, question_of("antecedent.test.other.v1", &input(1.0)));
    }

    use antecedent_io_core::calibration::NO_INTERVAL_REPORTED;
    use antecedent_io_core::contract_section::CalibrationStatus;

    #[test]
    fn site_smoothed_dose_slot_is_keyed_by_the_route_and_set_only_by_records() {
        let basis = smoothed_dose_interval_basis(0.95, 1200, 499);
        assert_eq!(basis.key.query, "ClassicalTransport");
        assert_eq!(basis.key.estimator, "transport.smoothed_dose_transport_aipw");
        assert_eq!(basis.key.functional, "smoothed_dose_response");
        assert_eq!((basis.scope.row_count, basis.scope.replicates_ok), (1200, Some(499)));
        let slot =
            smoothed_dose_interval_slot(DOSE_RESPONSE_UNIT, &[Some(()), Some(())], 0.95, 1200, 499);
        assert_eq!(slot.basis.as_ref(), Some(&basis));
        // The status is set only by supplied records, never by the live measurement.
        crate::analysis::calibration_fixture::assert_slot_is_set_only_by_records(&basis);
        // One grid point without an interval, or no grid: the band is not calibrated.
        for intervals in [vec![Some(()), None], Vec::new()] {
            let none = smoothed_dose_interval_slot(DOSE_RESPONSE_UNIT, &intervals, 0.95, 1200, 499);
            assert_eq!(none.status, CalibrationStatus::NotMeasured);
            assert_eq!(none.reason.as_deref(), Some(NO_INTERVAL_REPORTED));
        }
        let clustered = UnitId::new("design_based.smoothed_dose_clustered");
        let declared = smoothed_dose_interval_slot(clustered, &[Some(())], 0.95, 1200, 499);
        assert_eq!(declared.status, CalibrationStatus::NotMeasured);
        assert!(declared.basis.is_none());
    }
}
