//! Prepared learned continuous-outcome trial transport.
//!
//! Preparation checks the binary-contrast query, derives the transport certificate once
//! and validates the request before any nuisance is fitted. Estimation cross-fits every
//! nuisance on the retained rows under the frozen seed and never identifies again;
//! refresh replaces the rows of the same schema and sampling design and keeps the
//! certificate. Estimation returns the point with provenance and diagnostics;
//! [`PreparedLearnedContinuous::interval`] returns the pointwise analytic influence
//! interval under the declared IID sampling design (`bootstrap = 0`);
//! [`PreparedLearnedContinuous::bootstrap_interval`] returns the joint outer-refit
//! percentile-bootstrap interval for a request of two or more replicates, with the
//! calibration slot of its exact coverage records.
use super::StudyBuilder;
use super::learned_trial::input_identity;
use super::learned_trial::learned_transport_refusal;
use super::transport_common::{err, estimate_err};
use crate::analysis::supplied_identity::{Canonical, Declaration, Digest, Wire, unencodable};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use crate::support::unit::UnitId;
use antecedent_core::{ExecutionContext, TransportQuery};
use antecedent_estimate::{
    EstimatorMenu, LearnedContinuousEstimate, LearnedContinuousOptions, TrialAipwInput,
};
use antecedent_graph::SelectionDiagram;
use antecedent_identify::{TransportIdentification, TransportIdentifier};
use antecedent_io::IoError;
use antecedent_io::learned_continuous_artifact::{
    LearnedContinuousArtifactInput, LearnedContinuousArtifactWire, LearnedContinuousConsumeLimits,
};

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "learned-continuous";

const CONTINUOUS_POINT: UnitId = UnitId::new("design_based.learned_continuous_trial_point");
const CONTINUOUS_ANALYTIC: UnitId = UnitId::new("design_based.learned_continuous_trial_analytic");
const CONTINUOUS_BOOTSTRAP: UnitId = UnitId::new("design_based.learned_continuous_trial_bootstrap");

/// A prepared learned continuous transport: frozen certificate, rows, options and seed.
#[derive(Clone, Debug)]
pub struct PreparedLearnedContinuous {
    diagram: SelectionDiagram,
    query: TransportQuery,
    identification: TransportIdentification,
    input: std::sync::Arc<TrialAipwInput>,
    options: LearnedContinuousOptions,
    variable_names: Vec<String>,
    seed: u64,
}

/// The joint outer-refit percentile-bootstrap interval of the mean contrast with its calibration.
#[derive(Clone, Debug)]
pub struct LearnedContinuousBootstrapInterval {
    run: antecedent_estimate::learned_trial::TrialAipwEstimate,
    calibration: antecedent_io_core::contract_section::CalibrationSlotWire,
}

impl LearnedContinuousBootstrapInterval {
    /// The point run the interval is built around.
    #[must_use]
    pub const fn point(&self) -> &antecedent_estimate::learned_trial::TrialAipwEstimate {
        &self.run
    }

    /// The percentile interval; `None` when a replicate failed (see [`Self::uncertainty_reason`]).
    #[must_use]
    pub const fn interval(&self) -> Option<(f64, f64)> {
        self.run.interval
    }

    /// Why no interval was produced, when none was.
    #[must_use]
    pub fn uncertainty_reason(&self) -> Option<&str> {
        self.run.uncertainty_reason.as_deref()
    }

    /// Successful replicate estimates, in replicate order.
    #[must_use]
    pub fn replicates(&self) -> &[(u32, f64)] {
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
        crate::support::capability_measurement(CONTINUOUS_BOOTSTRAP)
    }
}

/// One execution: the verified artifact wire that carries the point and its evidence.
#[derive(Clone, Debug)]
pub struct LearnedContinuousResult {
    wire: LearnedContinuousArtifactWire,
    identity: String,
    publication_unit: Option<UnitId>,
}

impl LearnedContinuousResult {
    /// The exact Rust publisher for a live result. Independently consumed results have no publisher.
    #[must_use]
    pub fn publication_unit(&self) -> Option<&'static str> {
        self.publication_unit.map(UnitId::as_str)
    }

    /// What the measurement records say about the products of the unit this ran under; a consumed result has no publisher and states so.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::publication_measurement(self.publication_unit)
    }

    /// The point estimate with provenance, diagnostics and the interval status.
    #[must_use]
    pub const fn estimate(&self) -> &LearnedContinuousEstimate {
        &self.wire.result
    }

    /// Frozen scientific execution identity.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// The verified artifact wire.
    #[must_use]
    pub const fn wire(&self) -> &LearnedContinuousArtifactWire {
        &self.wire
    }

    /// Export the point with its certificate, rows and evidence; no fitting is stored
    /// and none is needed to consume it.
    ///
    /// # Errors
    /// Verification or encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        self.wire.verify(LearnedContinuousConsumeLimits::default())?;
        crate::analysis::family_container::wrap(FAMILY_KIND, &self.wire.export()?)
    }
}

/// Independently consume an artifact: re-derive the certificate, recompute the folds,
/// replay the point and diagnostics bit for bit and re-check the interval status,
/// without fitting or resampling.
///
/// # Errors
/// Any decoding or verification failure.
pub fn consume_learned_continuous_artifact(
    bytes: &[u8],
    limits: LearnedContinuousConsumeLimits,
) -> Result<LearnedContinuousResult, IoError> {
    let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
    let consumed = LearnedContinuousArtifactWire::consume(bytes, limits)?;
    let identity = consumed.wire.identity()?;
    Ok(LearnedContinuousResult { wire: consumed.wire, identity, publication_unit: None })
}

impl StudyBuilder {
    /// Prepare the learned continuous-outcome trial-to-target mean contrast.
    ///
    /// `variable_names` names every graph coordinate (binding them into the artifact's
    /// verified identity), or is empty.
    ///
    /// # Errors
    /// An unsupported query, an uncertified graph, a request outside the frozen bounds,
    /// insufficient randomization overlap, invalid rows or cancellation.
    pub fn learned_continuous_transport(
        diagram: SelectionDiagram,
        query: TransportQuery,
        input: TrialAipwInput,
        options: LearnedContinuousOptions,
        variable_names: Vec<String>,
        ctx: &ExecutionContext,
    ) -> Result<PreparedLearnedContinuous, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "learned continuous transport prepare")
            .map_err(estimate_err)?;
        antecedent_estimate::validate_trial_query(&query).map_err(err)?;
        if !variable_names.is_empty()
            && variable_names.len() != diagram.causal_graph().nodes().len()
        {
            return Err(err("variable names must cover every graph coordinate"));
        }
        let identification =
            TransportIdentifier::new().identify_with_context_kernel(&diagram, &query, ctx)?;
        antecedent_estimate::validate_learned_continuous(&identification, &input, &options)
            .map_err(estimate_err)?;
        Ok(PreparedLearnedContinuous {
            diagram,
            query,
            identification,
            input: std::sync::Arc::new(input),
            options,
            variable_names,
            seed: ctx.rng.master_seed(),
        })
    }

    /// The estimator menu for this graph, query and learners: inspection only.
    ///
    /// # Errors
    /// An identification failure that is not itself a menu outcome.
    pub fn learned_continuous_menu(
        diagram: &SelectionDiagram,
        query: &TransportQuery,
        learners: Option<(antecedent_estimate::LearnerSpec, antecedent_estimate::LearnerSpec)>,
    ) -> Result<EstimatorMenu, IoError> {
        let identification = TransportIdentifier::new().identify(diagram, query)?;
        Ok(antecedent_estimate::transport_estimator_menu(&identification, query, learners))
    }
}

/// A selection diagram by io-core's transport identity wire (canonical graph, sorted selection
/// targets) and its dense node labels.
struct DiagramIdentity<'a>(&'a SelectionDiagram);

impl Canonical for DiagramIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        match antecedent_io_core::transport_identity(Some(self.0), None) {
            Ok(wire) => Wire(&wire).encode(out),
            Err(_) => unencodable(out, "selection diagram"),
        }
        // The wire indexes dense nodes; each dense node's label names its variable.
        self.0.causal_graph().nodes().encode(out);
    }
}

/// A transport query by its wire form.
struct QueryIdentity<'a>(&'a TransportQuery);

impl Canonical for QueryIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        match antecedent_io::transport_query_to_wire(self.0) {
            Ok(wire) => Wire(&wire).encode(out),
            Err(_) => unencodable(out, "transport query"),
        }
    }
}

/// The identity of the declared inputs of an estimate under `tag`: the diagram, the query, the
/// options, the seed, the variable names and the identity of the exact rows.
fn continuous_question(
    tag: &str,
    diagram: &SelectionDiagram,
    query: &TransportQuery,
    options: &LearnedContinuousOptions,
    seed: u64,
    variable_names: &[String],
    input: [u8; 32],
) -> [u8; 32] {
    let mut d = Declaration::new(tag);
    d.field("diagram", &DiagramIdentity(diagram))
        .field("query", &QueryIdentity(query))
        .field("options", &Wire(options))
        .field("seed", &seed)
        .field("variable_names", variable_names)
        .field("input", &Digest(input));
    d.finish()
}

impl PreparedLearnedContinuous {
    /// The identity of the declared inputs of an estimate under `tag`: the diagram, the
    /// query, the options, the seed and the exact rows.
    fn question(&self, tag: &str) -> [u8; 32] {
        continuous_question(
            tag,
            &self.diagram,
            &self.query,
            &self.options,
            self.seed,
            &self.variable_names,
            input_identity(&self.input),
        )
    }

    /// Estimate on the retained rows and frozen seed. The certificate is not re-derived.
    ///
    /// # Errors
    /// Fit, support (`learned_transport.membership_overlap`), budget or cancellation failure.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<LearnedContinuousResult, IoError> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::LearnedContinuousTrialPoint,
            CONTINUOUS_POINT.as_str(),
            self.question("antecedent.learned_continuous_trial_point.v2"),
        )
        .map_err(learned_transport_refusal)?;
        publication.finish(self.fit_artifact(
            &scoped,
            CONTINUOUS_POINT,
            antecedent_estimate::estimate_learned_continuous,
        ))
    }

    fn fit_artifact(
        &self,
        ctx: &ExecutionContext,
        unit: UnitId,
        fit: fn(
            &TransportIdentification,
            &TrialAipwInput,
            &LearnedContinuousOptions,
            &ExecutionContext,
        ) -> Result<LearnedContinuousEstimate, antecedent_estimate::EstimationError>,
    ) -> Result<LearnedContinuousResult, IoError> {
        let mut ctx = ctx.clone();
        ctx.rng = antecedent_core::RngFactory::from_seed(self.seed);
        let result =
            fit(&self.identification, &self.input, &self.options, &ctx).map_err(estimate_err)?;
        let wire = LearnedContinuousArtifactWire::checked(LearnedContinuousArtifactInput {
            graph: self.diagram.causal_graph(),
            selections: self.diagram.selection_targets().iter().map(|v| v.raw()).collect(),
            query: &self.query,
            variable_names: &self.variable_names,
            identification: &self.identification,
            input: &self.input,
            options: &self.options,
            seed: self.seed,
            result: &result,
        })?;
        let identity = wire.identity()?;
        Ok(LearnedContinuousResult { wire, identity, publication_unit: Some(unit) })
    }

    /// Whether the options request a bootstrap interval (two or more replicates are formed by
    /// [`Self::bootstrap_interval`]; the analytic [`Self::interval`] takes none).
    #[must_use]
    pub const fn bootstrap_requested(&self) -> bool {
        self.options.bootstrap != 0
    }

    /// The joint outer-refit percentile-bootstrap interval on the frozen seed, admitted by
    /// its own construction and annotated by its matching coverage records.
    ///
    /// # Errors
    /// The refusals of the estimate, a bootstrap below the replicate floor
    /// (`learned_transport.bootstrap_below_floor`), a workspace above the memory cap, or
    /// cancellation.
    pub fn bootstrap_interval(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<LearnedContinuousBootstrapInterval, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "learned continuous bootstrap interval")
            .map_err(estimate_err)?;
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::LearnedContinuousTrialBootstrap,
            CONTINUOUS_BOOTSTRAP.as_str(),
            self.question("antecedent.learned_continuous_trial_bootstrap.v2"),
        )
        .map_err(learned_transport_refusal)?;
        let mut ctx = scoped;
        ctx.rng = antecedent_core::RngFactory::from_seed(self.seed);
        let run = antecedent_estimate::learned_continuous_interval_internal(
            &self.identification,
            &self.input,
            &self.options,
            &ctx,
        )
        .map_err(estimate_err)?;
        let calibration = bootstrap_interval_slot(
            run.interval.is_some(),
            self.options.coverage_level,
            self.input.outcome.len() as u64,
            run.replicates.len(),
        );
        if run.interval.is_some() {
            publication.returned_interval(antecedent_estimate::PERCENTILE_BOOTSTRAP);
        } else {
            publication.returned();
        }
        Ok(LearnedContinuousBootstrapInterval { run, calibration })
    }

    /// Compute the design-specific analytic influence interval and exportable result.
    ///
    /// # Errors
    /// Fit, support, budget or cancellation failure. A non-zero bootstrap request refuses
    /// with `estimator_inference_mismatch`: this route is the analytic interval, and the
    /// bootstrap interval is [`Self::bootstrap_interval`].
    pub fn interval(&self, ctx: &ExecutionContext) -> Result<LearnedContinuousResult, IoError> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::LearnedContinuousTrialAnalytic,
            CONTINUOUS_ANALYTIC.as_str(),
            self.question("antecedent.learned_continuous_trial_analytic.v2"),
        )
        .map_err(learned_transport_refusal)?;
        let result = self.fit_artifact(
            &scoped,
            CONTINUOUS_ANALYTIC,
            antecedent_estimate::learned_continuous::estimate_learned_continuous_analytic_interval,
        )?;
        publication.returned_interval("analytic_se");
        Ok(result)
    }

    /// Replace the rows with a compatible snapshot after validation; the certificate,
    /// options and seed are unchanged.
    ///
    /// # Errors
    /// A changed feature schema or sampling design (`transport.reprepare_required`),
    /// invalid rows, insufficient randomization overlap or cancellation.
    pub fn refresh(&self, input: TrialAipwInput, ctx: &ExecutionContext) -> Result<Self, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "learned continuous refresh")
            .map_err(estimate_err)?;
        if input.features != self.input.features || input.sampling != self.input.sampling {
            return Err(err(antecedent_core::reason_details::transport::REPREPARE_REQUIRED));
        }
        antecedent_estimate::validate_learned_continuous(
            &self.identification,
            &input,
            &self.options,
        )
        .map_err(estimate_err)?;
        Ok(Self { input: std::sync::Arc::new(input), ..self.clone() })
    }

    /// Reconfigure the execution stream while sharing the immutable input and checked certificate.
    /// # Errors
    /// Cancellation or physical workspace refusal under the caller's policy.
    pub fn with_seed(&self, seed: u64, ctx: &ExecutionContext) -> Result<Self, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "transport execution reconfiguration")
            .map_err(estimate_err)?;
        antecedent_estimate::learned_trial::check_trial_aipw_resources(
            &self.input,
            &self.options.trial_options(0),
            ctx,
        )
        .map_err(estimate_err)?;
        let mut branch = self.clone();
        branch.seed = seed;
        Ok(branch)
    }

    /// The estimator menu for this prepared graph, query and learners.
    #[must_use]
    pub fn estimator_menu(&self) -> EstimatorMenu {
        antecedent_estimate::transport_estimator_menu_with(
            &self.identification,
            &self.query,
            &antecedent_estimate::MenuContext {
                options: Some(self.options),
                learners: None,
                sampling: Some(self.input.sampling),
            },
        )
    }

    /// Frozen feature schema.
    #[must_use]
    pub fn features(&self) -> &[u32] {
        &self.input.features
    }

    /// The frozen request options.
    #[must_use]
    pub const fn options(&self) -> &LearnedContinuousOptions {
        &self.options
    }

    /// The certificate derived at preparation.
    #[must_use]
    pub const fn identification(&self) -> &TransportIdentification {
        &self.identification
    }
}

/// Calibration match key and scope of the joint outer-refit percentile-bootstrap interval.
fn bootstrap_interval_basis(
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
            estimator: "transport.learned_trial_aipw".into(),
            interval_method: "percentile_bootstrap".into(),
            se_kind: "percentile".into(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: "target_mean_contrast".into(),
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

/// The slot of the bootstrap interval: not measured when no interval was reported, otherwise
/// what the coverage records give the route's construction.
fn bootstrap_interval_slot(
    reported: bool,
    level: f64,
    row_count: u64,
    replicates: usize,
) -> antecedent_io_core::contract_section::CalibrationSlotWire {
    if reported {
        antecedent_io_core::calibration::capability_interval_slot(
            CONTINUOUS_BOOTSTRAP.as_str(),
            &bootstrap_interval_basis(level, row_count, replicates),
        )
    } else {
        antecedent_io_core::contract_section::CalibrationSlotWire::not_measured(
            antecedent_io_core::calibration::NO_INTERVAL_REPORTED,
        )
    }
}

#[cfg(test)]
#[path = "../../tests/learned_continuous_dgp/mod.rs"]
mod learned_continuous_dgp;

#[cfg(test)]
mod standing_tests {
    use super::learned_continuous_dgp;
    use super::*;
    use antecedent_io::calibration::CONSTRUCTION_NOT_MEASURED;
    use antecedent_io_core::calibration::NO_INTERVAL_REPORTED;
    use antecedent_io_core::contract_section::CalibrationStatus;

    #[test]
    fn site_bootstrap_slot_is_keyed_by_the_route_and_set_only_by_records() {
        use antecedent_estimate::{LearnerSpec, LinearSpec};
        let basis = bootstrap_interval_basis(0.95, 800, 499);
        assert_eq!(basis.key.query, "ClassicalTransport");
        assert_eq!(basis.key.estimator, "transport.learned_trial_aipw");
        assert_eq!(basis.key.interval_method, "percentile_bootstrap");
        assert_eq!(basis.key.identification, "point");
        assert_eq!((basis.scope.row_count, basis.scope.replicates_ok), (800, Some(499)));
        let slot = bootstrap_interval_slot(true, 0.95, 800, 499);
        assert_eq!(slot.basis.as_ref(), Some(&basis));
        // The status is set only by supplied records, never by the live measurement.
        crate::analysis::calibration_fixture::assert_slot_is_set_only_by_records(&basis);
        // No interval: never calibrated, whatever record matches the construction.
        let none = bootstrap_interval_slot(false, 0.95, 800, 499);
        assert_eq!(none.status, CalibrationStatus::NotMeasured);
        assert_eq!(none.reason.as_deref(), Some(NO_INTERVAL_REPORTED));
        assert_eq!(none.record_id, None);

        let ctx = ExecutionContext::for_tests(2);
        let (diagram, query, names) = learned_continuous_dgp::graph();
        let input = learned_continuous_dgp::draw(
            learned_continuous_dgp::Design::IndependentSamples,
            learned_continuous_dgp::Scenario::Good,
            80,
            60,
            2,
        );
        let options = LearnedContinuousOptions {
            outcome: LearnerSpec::Linear(LinearSpec::default()),
            folds: 2,
            bootstrap: 2,
            coverage_level: 0.95,
            ..LearnedContinuousOptions::default()
        };
        let prepared = StudyBuilder::learned_continuous_transport(
            diagram.clone(),
            query.clone(),
            input.clone(),
            options,
            names.clone(),
            &ctx,
        )
        .expect("a prepared transport");
        let fit = prepared.bootstrap_interval(&ctx).expect("two replicates report an interval");
        assert!(fit.interval().is_some());
        #[allow(deprecated, reason = "the interval slot is the standing under test")]
        let slot = fit.calibration();
        assert_eq!(slot.status, CalibrationStatus::NotMeasured);
        assert_eq!(slot.reason.as_deref(), Some(CONSTRUCTION_NOT_MEASURED));
        assert_ne!(slot.status, CalibrationStatus::Calibrated);
        assert_eq!(slot.record_id, None);
        let carried = slot.basis.as_ref().expect("the slot carries its basis");
        assert_eq!(carried.scope.row_count, 140);
        assert_eq!(carried.scope.replicates_ok, Some(2));
        let mass: f64 = carried.scope.unidentified_mass;
        assert_eq!(mass.to_bits(), 0.0_f64.to_bits());
        let mut one_replicate = options;
        one_replicate.bootstrap = 1;
        let one = StudyBuilder::learned_continuous_transport(
            diagram.clone(),
            query.clone(),
            input.clone(),
            one_replicate,
            names.clone(),
            &ctx,
        )
        .expect("one replicate is still a prepared transport");
        assert!(one.bootstrap_interval(&ctx).is_err(), "one replicate is below the floor");
        let mut non_finite_options = options;
        non_finite_options.coverage_level = f64::NAN;
        assert!(
            StudyBuilder::learned_continuous_transport(
                diagram,
                query,
                input,
                non_finite_options,
                names,
                &ctx,
            )
            .is_err(),
            "a non-finite level is refused before an interval exists"
        );
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_core::{
        ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery, VariableId,
    };
    use std::sync::Arc;

    fn fixture(target: &str) -> (SelectionDiagram, TransportQuery) {
        let treatment = VariableId::from_raw(0);
        let outcome = VariableId::from_raw(2);
        let mut graph = antecedent_graph::Admg::with_variables(3);
        let source_node = graph.dense_of_static(treatment).unwrap();
        let target_node = graph.dense_of_static(outcome).unwrap();
        graph.insert_directed(source_node, target_node).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
        let query = TransportQuery::new(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome,
                treatment: ContinuousDomain::new(
                    treatment,
                    GridSpec::Values(Arc::from([0.0, 1.0])),
                ),
            }),
            "trial",
            target,
            [treatment],
        );
        (diagram, query)
    }

    #[test]
    fn the_continuous_question_binds_every_declared_input() {
        let (diagram, query) = fixture("target");
        let (_, other_query) = fixture("elsewhere");
        let options = LearnedContinuousOptions::default();
        let names = vec!["x".to_owned()];
        let tag = "antecedent.learned_continuous_trial_point.v2";
        let base = continuous_question(tag, &diagram, &query, &options, 7, &names, [1; 32]);
        assert_eq!(base, continuous_question(tag, &diagram, &query, &options, 7, &names, [1; 32]));
        assert_ne!(
            base,
            continuous_question(tag, &diagram, &other_query, &options, 7, &names, [1; 32])
        );
        let mut more_folds = options;
        more_folds.folds += 1;
        assert_ne!(
            base,
            continuous_question(tag, &diagram, &query, &more_folds, 7, &names, [1; 32])
        );
        assert_ne!(base, continuous_question(tag, &diagram, &query, &options, 8, &names, [1; 32]));
        assert_ne!(
            base,
            continuous_question(tag, &diagram, &query, &options, 7, &["z".to_owned()], [1; 32])
        );
        assert_ne!(base, continuous_question(tag, &diagram, &query, &options, 7, &names, [2; 32]));
        let other_tag = "antecedent.learned_continuous_trial_analytic.v2";
        assert_ne!(
            base,
            continuous_question(other_tag, &diagram, &query, &options, 7, &names, [1; 32])
        );
    }
}
