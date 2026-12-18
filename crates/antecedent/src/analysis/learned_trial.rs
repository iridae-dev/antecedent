//! Learner-backed trial modality of the common prepared-study lifecycle.
use super::{PreparedStudy, StudyBuilder};
use antecedent_core::{ExecutionContext, TransportQuery};
use antecedent_estimate::{TrialAipwInput, TrialAipwOptions};
use antecedent_graph::SelectionDiagram;
use antecedent_identify::{TransportIdentification, TransportIdentifier};
use antecedent_io::{IoError, learned_trial_wire::LearnedTrialWire};
use std::sync::Arc;

use super::transport_common::err;
use crate::analysis::compiled_discovered_transport::Encoded;
use crate::analysis::supplied_identity::{Declaration, Digest, SetOf, Wire};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "learned-trial";

/// The identity of the rows of a trial input: every column, treatment, membership and
/// randomization value by its exact bits, and the declared sampling design.
pub(super) fn input_identity(input: &TrialAipwInput) -> [u8; 32] {
    let mut writer = antecedent_core::CanonicalWriter::new("antecedent.trial_aipw_input.v2");
    writer.words(&input.features.iter().map(|feature| u64::from(*feature)).collect::<Vec<_>>());
    writer.ordered_items(&input.covariates, |writer, column| {
        writer.words(&column.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
    });
    writer.words(&input.outcome.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
    writer.words(&input.treatment.iter().map(|value| u64::from(*value)).collect::<Vec<_>>());
    writer.words(&input.source.iter().map(|value| u64::from(*value)).collect::<Vec<_>>());
    writer.words(&input.randomization.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
    writer.text(match input.sampling {
        antecedent_estimate::TrialSampling::NestedCohort => "nested_cohort",
        antecedent_estimate::TrialSampling::IndependentSamples => "independent_samples",
    });
    writer.finish()
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Result::map_err passes the owned refusal to this adapter."
)]
pub(super) fn learned_transport_refusal(error: antecedent_core::NotSupported) -> IoError {
    IoError::Refused { code: error.code(), message: error.message().to_owned() }
}

/// Checked structural request and immutable trial/target snapshot.
#[derive(Clone, Debug)]
pub struct LearnedTrialState {
    diagram: SelectionDiagram,
    query: TransportQuery,
    identification: TransportIdentification,
    input: Arc<TrialAipwInput>,
    options: TrialAipwOptions,
    seed: u64,
}
/// Retained score evidence and its scientific execution identity.
#[derive(Clone, Debug)]
pub struct LearnedTrialResult {
    wire: LearnedTrialWire,
    identity: String,
}
impl LearnedTrialResult {
    /// Target nonparticipant contrast and nominal uncertainty.
    #[must_use]
    pub fn estimate(&self) -> &antecedent_estimate::TrialAipwEstimate {
        &self.wire.result
    }
    /// Frozen scientific execution identity.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }
    /// Export complete score evidence without fitting.
    /// # Errors
    /// Inconsistent claim or encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        crate::analysis::family_container::wrap(FAMILY_KIND, &self.wire.export()?)
    }
    /// Core compiler reasoning; structural premises and estimation assumptions are distinct.
    #[must_use]
    pub fn reasoning(&self) -> antecedent_contract::ReasoningView {
        trial_reasoning(self.wire.result.uncertainty_reason.as_deref())
    }
    /// Verified portable consumption without model fitting or resampling.
    /// # Errors
    /// Invalid artifact or score evidence.
    pub fn consume(bytes: &[u8]) -> Result<Self, IoError> {
        let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
        let wire = LearnedTrialWire::consume(bytes)?;
        let identity = wire.identity()?;
        Ok(Self { wire, identity })
    }
}
fn trial_reasoning(unavailable: Option<&str>) -> antecedent_contract::ReasoningView {
    use antecedent_contract::{
        AssumptionSlot, IdentificationSlot, ObligationKind, ObligationRecord, ObligationScope,
        ReasoningView, SlotAvailability, SupportSlot, UncertaintyComponent, UncertaintySlot,
        UncertaintySource,
    };
    use antecedent_core::{AssumptionSource, AssumptionStatus, IdentificationStatus};
    ReasoningView::new(
        SlotAvailability::Available(IdentificationSlot::identified_singleton(
            IdentificationStatus::NonparametricallyIdentified,
        )),
        SlotAvailability::Available(SupportSlot::new(
            "stage_contract",
            Some(Arc::from("transport.learned_trial_aipw")),
            SlotAvailability::Available(Arc::from("trial_and_target_overlap_required")),
        )),
        unavailable.map_or_else(
            || {
                SlotAvailability::Available(UncertaintySlot::new(vec![UncertaintyComponent::new(
                    UncertaintySource::Sampling,
                    "nominal_pointwise_joint_outer_bootstrap_uncalibrated",
                    false,
                )]))
            },
            SlotAvailability::unavailable,
        ),
        SlotAvailability::Available(AssumptionSlot::new(vec![ObligationRecord::new(
            "transport.trial_aipw",
            ObligationScope::Program,
            AssumptionSource::UserDeclared,
            ObligationKind::UserAssertion,
            AssumptionStatus::Declared,
            "Randomized source treatment with supplied assignment probabilities; representative IID target nonparticipants; declared sampling design; baseline S-admissibility and overlap. Nuisance consistency and bootstrap regularity are separate from graphical identification. No calibration claim.",
        )])),
    )
}
impl StudyBuilder {
    /// Prepare the certified learner-backed binary trial-to-target contrast.
    /// # Errors
    /// Unsupported target, certificate, sampling contract, or learner configuration.
    pub fn learned_trial_transport(
        diagram: SelectionDiagram,
        query: TransportQuery,
        input: TrialAipwInput,
        options: TrialAipwOptions,
        ctx: &ExecutionContext,
    ) -> Result<PreparedStudy<LearnedTrialState>, IoError> {
        if ctx.cancellation.is_cancelled() {
            return Err(err("trial transport cancelled"));
        }
        antecedent_estimate::validate_trial_query(&query).map_err(err)?;
        let identification = TransportIdentifier::new()
            .identify_with_context_kernel(&diagram, &query, ctx)
            .map_err(err)?;
        antecedent_estimate::validate_trial_aipw(&identification, &input, &options).map_err(err)?;
        Ok(PreparedStudy {
            state: LearnedTrialState {
                diagram,
                query,
                identification,
                input: Arc::new(input),
                options,
                seed: ctx.rng.master_seed(),
            },
        })
    }
}
impl PreparedStudy<LearnedTrialState> {
    /// Borrow the exact retained transport proof without identifying or fitting.
    #[must_use]
    pub fn identification(&self) -> &TransportIdentification {
        &self.state.identification
    }

    /// Preview invalidations without fitting or publishing replacement state.
    /// # Errors
    /// Scientific identity encoding failure.
    pub fn preview_transform(
        &self,
        intent: antecedent_contract::TransformIntent,
    ) -> Result<antecedent_contract::TransformationReport, IoError> {
        use antecedent_core::{IdentityDomain, IdentityRef};
        let identity = antecedent_io::identity::digest_wire(
            IdentityDomain::Execution,
            &(
                antecedent_io::admg_to_wire(self.state.diagram.causal_graph())?,
                self.state.diagram.selection_targets().iter().map(|v| v.raw()).collect::<Vec<_>>(),
                antecedent_io::query_wire::transport_query_to_wire(&self.state.query)?,
                self.state.input.as_ref(),
                &self.state.options,
                self.state.seed,
            ),
        )?;
        Ok(super::exact::handle_preview(
            intent,
            vec![IdentityRef::new(IdentityDomain::Execution, identity)],
            format!(
                "{}: structural or evidence contract changed",
                antecedent_core::reason_details::transport::REPREPARE_REQUIRED
            ),
        ))
    }
    /// Reconfigure the physical policy and stream without fitting or copying rows.
    /// # Errors
    /// Workspace refusal or cancelled execution.
    pub fn with_seed(&self, seed: u64, ctx: &ExecutionContext) -> Result<Self, IoError> {
        antecedent_estimate::learned_trial::check_trial_aipw_resources(
            &self.state.input,
            &self.state.options,
            ctx,
        )
        .map_err(super::transport_common::estimate_err)?;
        let mut branch = self.clone();
        branch.state.seed = seed;
        Ok(branch)
    }
    /// Reidentify and validate new declarations against the same owned input.
    /// No rows are copied and no nuisance model is fitted. Variable coordinates
    /// must retain their meaning; adapters must validate their display schema.
    /// # Errors
    /// Invalid query, certificate, learner, resource admission, or cancellation.
    pub fn reconfigure(
        &self,
        diagram: SelectionDiagram,
        query: TransportQuery,
        options: TrialAipwOptions,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        if ctx.cancellation.is_cancelled() {
            return Err(err("trial transport cancelled"));
        }
        antecedent_estimate::validate_trial_query(&query).map_err(err)?;
        let identification = TransportIdentifier::new()
            .identify_with_context_kernel(&diagram, &query, ctx)
            .map_err(err)?;
        antecedent_estimate::validate_trial_aipw(&identification, &self.state.input, &options)
            .map_err(err)?;
        antecedent_estimate::learned_trial::check_trial_aipw_resources(
            &self.state.input,
            &options,
            ctx,
        )
        .map_err(super::transport_common::estimate_err)?;
        Ok(Self {
            state: LearnedTrialState {
                diagram,
                query,
                identification,
                input: Arc::clone(&self.state.input),
                options,
                seed: ctx.rng.master_seed(),
            },
        })
    }

    /// Bind a compatible immutable snapshot without executing an estimate.
    /// # Errors
    /// Invalid rows, changed schema/sampling or cancellation.
    pub fn bind_snapshot(
        &self,
        input: TrialAipwInput,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        let mut branch = self.clone();
        branch.replace_snapshot(input, ctx)?;
        Ok(branch)
    }

    /// Metadata-only compiler reasoning.
    #[must_use]
    pub fn inspect(&self) -> antecedent_contract::ReasoningView {
        trial_reasoning(Some("not_executed"))
    }
    /// Frozen feature schema.
    #[must_use]
    pub fn features(&self) -> &[u32] {
        &self.state.input.features
    }
    /// Estimate on the retained snapshot and frozen seed.
    /// # Errors
    /// Fit, support, budget, or cancellation failure.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<LearnedTrialResult, IoError> {
        fit_with_publication(
            ctx,
            self.state.options.bootstrap != 0,
            fit_question(&self.state),
            |scoped| self.fit_retained(scoped),
        )
    }

    fn fit_retained(&self, ctx: &ExecutionContext) -> Result<LearnedTrialResult, IoError> {
        let mut ctx = ctx.clone();
        ctx.rng = antecedent_core::RngFactory::from_seed(self.state.seed);
        let result = antecedent_estimate::estimate_trial_aipw(
            &self.state.identification,
            &self.state.input,
            &self.state.options,
            &ctx,
        )
        .map_err(err)?;
        let wire = LearnedTrialWire {
            version: 1,
            graph: antecedent_io::admg_to_wire(self.state.diagram.causal_graph())?,
            selections: self.state.diagram.selection_targets().iter().map(|v| v.raw()).collect(),
            query: antecedent_io::query_wire::transport_query_to_wire(&self.state.query)?,
            input: (*self.state.input).clone(),
            options: self.state.options,
            seed: self.state.seed,
            result,
        };
        let identity = wire.identity()?;
        Ok(LearnedTrialResult { wire, identity })
    }
    /// Replace a compatible snapshot after validation, without retaining old results.
    /// # Errors
    /// Changed schema/sampling contract, cancellation, or invalid data.
    pub fn replace_snapshot(
        &mut self,
        input: TrialAipwInput,
        ctx: &ExecutionContext,
    ) -> Result<(), IoError> {
        if ctx.cancellation.is_cancelled() {
            return Err(err("trial transport cancelled"));
        }
        if input.features != self.state.input.features
            || input.sampling != self.state.input.sampling
        {
            return Err(err(antecedent_core::reason_details::transport::REPREPARE_REQUIRED));
        }
        antecedent_estimate::validate_trial_aipw(
            &self.state.identification,
            &input,
            &self.state.options,
        )
        .map_err(err)?;
        self.state.input = Arc::new(input);
        Ok(())
    }
    /// Atomically replace the compatible snapshot and execute it.
    /// # Errors
    /// Schema/sampling change or failed candidate execution; old state remains intact.
    pub fn refresh(
        &mut self,
        input: TrialAipwInput,
        ctx: &ExecutionContext,
    ) -> Result<LearnedTrialResult, IoError> {
        let candidate = self.bind_snapshot(input, ctx)?;
        let question = fit_question(&candidate.state);
        fit_with_publication(ctx, candidate.state.options.bootstrap != 0, question, |scoped| {
            let result = candidate.fit_retained(scoped)?;
            *self = candidate;
            Ok(result)
        })
    }
}

/// The identity of the declared inputs of a trial fit: the diagram (its graph by its canonical
/// identity, its selection targets as a set), the query, the options (by their wire form), the
/// seed and the exact rows, under the tag of the family the options select.
fn fit_question(state: &LearnedTrialState) -> [u8; 32] {
    let tag = if state.options.bootstrap != 0 {
        "antecedent.learned_trial_aipw_bootstrap.v2"
    } else {
        "antecedent.learned_trial_aipw_point.v2"
    };
    let mut d = Declaration::new(tag);
    d.field("graph", state.diagram.causal_graph())
        .field("selection_targets", &SetOf(state.diagram.selection_targets()))
        .field("query", &Encoded(&state.query))
        .field("options", &Wire(&state.options))
        .field("seed", &state.seed)
        .field("input", &Digest(input_identity(&state.input)));
    d.finish()
}

fn fit_with_publication(
    ctx: &ExecutionContext,
    bootstrap: bool,
    question: [u8; 32],
    fit: impl FnOnce(&ExecutionContext) -> Result<LearnedTrialResult, IoError>,
) -> Result<LearnedTrialResult, IoError> {
    if bootstrap {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::LearnedTrialAipwBootstrap,
            "transport.learned_trial_aipw.bootstrap",
            question,
        )
        .map_err(learned_transport_refusal)?;
        let result = fit(&scoped)?;
        if result.wire.result.interval.is_some() {
            publication.returned_interval(antecedent_estimate::PERCENTILE_BOOTSTRAP);
        } else {
            publication.returned();
        }
        Ok(result)
    } else {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::LearnedTrialAipwPoint,
            "transport.learned_trial_aipw.point",
            question,
        )
        .map_err(learned_transport_refusal)?;
        publication.finish(fit(&scoped))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use antecedent_core::{
        ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery, VariableId,
    };
    pub(in crate::analysis) fn fixture()
    -> (SelectionDiagram, TransportQuery, TrialAipwInput, TrialAipwOptions) {
        let mut graph = antecedent_graph::Admg::with_variables(2);
        graph
            .insert_directed(
                antecedent_graph::DenseNodeId::from_raw(0),
                antecedent_graph::DenseNodeId::from_raw(1),
            )
            .unwrap();
        let diagram = SelectionDiagram::try_new(graph, vec![]).unwrap();
        let query = TransportQuery::new(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: VariableId::from_raw(1),
                treatment: ContinuousDomain::new(
                    VariableId::from_raw(0),
                    GridSpec::Values(Arc::from([0., 1.])),
                ),
            }),
            "trial",
            "target",
            [VariableId::from_raw(0)],
        );
        let input = TrialAipwInput {
            features: vec![],
            covariates: vec![],
            outcome: (0..200)
                .map(|i| if i < 120 { 1. + 2. * f64::from(i % 2) } else { 0. })
                .collect(),
            treatment: (0..200).map(|i| i % 2 == 1).collect(),
            source: (0..200).map(|i| i < 120).collect(),
            randomization: vec![0.5; 200],
            sampling: antecedent_estimate::TrialSampling::IndependentSamples,
        };
        let options = TrialAipwOptions {
            outcome: antecedent_estimate::LearnerSpec::Linear(
                antecedent_estimate::LinearSpec::default(),
            ),
            folds: 3,
            bootstrap: 5,
            ..Default::default()
        };
        (diagram, query, input, options)
    }
    #[test]
    fn the_fit_question_is_deterministic_and_binds_rows_options_and_seed() {
        let ctx = ExecutionContext::for_tests(8);
        let build = |shift: f64, bootstrap: u32| {
            let (diagram, query, mut input, options) = fixture();
            input.outcome[0] += shift;
            StudyBuilder::learned_trial_transport(
                diagram,
                query,
                input,
                TrialAipwOptions { bootstrap, ..options },
                &ctx,
            )
            .unwrap()
        };
        let base = fit_question(&build(0.0, 5).state);
        assert_eq!(base, fit_question(&build(0.0, 5).state));
        assert_ne!(base, fit_question(&build(0.5, 5).state));
        assert_ne!(base, fit_question(&build(0.0, 6).state));
        assert_ne!(base, fit_question(&build(0.0, 0).state));
    }

    #[test]
    fn scientific_reconfiguration_shares_owned_rows_and_keeps_the_source_unchanged() {
        crate::evidence_unit!("capability", "design_based.learned_trial_aipw_point");
        let (diagram, query, input, options) = fixture();
        let ctx = ExecutionContext::for_tests(8);
        let study = StudyBuilder::learned_trial_transport(
            diagram.clone(),
            query.clone(),
            input,
            options,
            &ctx,
        )
        .unwrap();
        let baseline = study.estimate(&ctx).unwrap();
        let branch = study
            .reconfigure(diagram, query, TrialAipwOptions { bootstrap: 0, ..options }, &ctx)
            .unwrap();
        assert!(Arc::ptr_eq(&study.state.input, &branch.state.input));
        assert_eq!(study.state.options.bootstrap, 5);
        assert_eq!(branch.state.options.bootstrap, 0);
        assert_eq!(baseline.estimate().replicates.len(), 5);
        let changed = branch.estimate(&ctx).unwrap();
        assert!((changed.estimate().estimate - 2.0).abs() < 1e-10);
        assert!(changed.estimate().replicates.is_empty());
        assert_eq!(study.estimate(&ctx).unwrap().identity(), baseline.identity());
    }

    #[test]
    fn retained_trial_proof_reads_execute_no_scientific_work() {
        let (diagram, query, input, options) = fixture();
        let ctx = ExecutionContext::for_tests(8);
        let study =
            StudyBuilder::learned_trial_transport(diagram, query, input, options, &ctx).unwrap();
        let observed = antecedent_core::execution_attempt::observe_execution(|| {
            let proof = study.identification();
            assert!(matches!(proof, TransportIdentification::Transportable { .. }));
            let _ = proof.outcome();
            let _ = study.inspect();
            Ok::<_, IoError>(())
        });
        assert!(observed.result.is_ok());
        assert!(observed.report.is_empty());
    }

    #[test]
    fn trial_result_is_replayed_and_refresh_is_atomic() {
        let (diagram, query, input, options) = fixture();
        let ctx = ExecutionContext::for_tests(8);
        let mut study =
            StudyBuilder::learned_trial_transport(diagram, query, input.clone(), options, &ctx)
                .unwrap();
        let result = study.estimate(&ctx).unwrap();
        assert!((result.estimate().estimate - 2.).abs() < 1e-10);
        let loaded = LearnedTrialResult::consume(&result.export().unwrap()).unwrap();
        assert_eq!(loaded.identity(), result.identity());
        assert_eq!(loaded.estimate().replicates.len(), 5);
        let mut bad = input;
        bad.randomization.fill(0.);
        assert!(study.refresh(bad, &ctx).is_err());
        assert_eq!(study.estimate(&ctx).unwrap().identity(), result.identity());
        let mut bad = result.wire.clone();
        bad.result.estimate += 1.;
        assert!(bad.verify().is_err());
        let mut bad = result.wire.clone();
        bad.result.replicates[0].0 = 5;
        assert!(bad.verify().is_err());
        let mut bad = result.wire.clone();
        bad.version = 2;
        assert!(bad.verify().is_err());
    }

    /// Cross-format: a learned-trial artifact is never read as a
    /// learned-continuous or smoothed-dose artifact (each checks its own
    /// version and feature marker first).
    #[test]
    fn a_learned_trial_artifact_is_refused_by_the_learned_continuous_consumers() {
        let (diagram, query, input, options) = fixture();
        let ctx = ExecutionContext::for_tests(8);
        let study =
            StudyBuilder::learned_trial_transport(diagram, query, input, options, &ctx).unwrap();
        let bytes = study.estimate(&ctx).unwrap().export().unwrap();
        assert!(
            crate::consume_learned_continuous_artifact(
                &bytes,
                antecedent_io::learned_continuous_artifact::LearnedContinuousConsumeLimits::default(
                )
            )
            .is_err()
        );
        assert!(
            crate::consume_smoothed_dose_artifact(
                &bytes,
                antecedent_io::smoothed_dose_artifact::SmoothedDoseConsumeLimits::default(),
                &ctx
            )
            .is_err()
        );
    }

    #[test]
    fn fa7_aligned_trial_fields() {
        let (_, _, base, _) = fixture();
        crate::identity_laws::injective(
            &(0..128).collect::<Vec<_>>(),
            |m| *m,
            |&m| {
                let mut v = base.clone();
                v.features = vec![0, 1];
                v.covariates = vec![vec![0.; 200], vec![1.; 200]];
                v.covariates[0][0] = 2.;
                if m & 1 != 0 {
                    v.features.reverse();
                }
                if m & 2 != 0 {
                    v.covariates.reverse();
                }
                if m & 4 != 0 {
                    v.covariates[usize::from(m & 2 != 0)].reverse();
                }
                if m & 8 != 0 {
                    v.outcome.swap(0, 1);
                }
                if m & 16 != 0 {
                    v.treatment.swap(0, 1);
                }
                if m & 32 != 0 {
                    v.source.swap(0, 120);
                }
                if m & 64 != 0 {
                    v.randomization[0] = 0.25;
                }
                Some(input_identity(&v))
            },
        );
    }
    /// The covariate columns are a counted ordered list: moving a value across a column
    /// boundary, adding an empty column or reordering the columns names another input.
    #[test]
    fn site_learned_trial_input_identity_frames_the_covariate_columns() {
        let (_, _, base, _) = fixture();
        let with = |columns: Vec<Vec<f64>>| {
            let mut input = base.clone();
            input.covariates = columns;
            input_identity(&input)
        };
        crate::identity_laws::all_distinct(&[
            with(vec![]),
            with(vec![vec![]]),
            with(vec![vec![], vec![]]),
            with(vec![vec![1.0, 2.0]]),
            with(vec![vec![1.0], vec![2.0]]),
            with(vec![vec![1.0], vec![2.0], vec![]]),
            with(vec![vec![], vec![1.0], vec![2.0]]),
        ]);
        crate::identity_laws::ordered_laws(
            &[vec![1.0, 2.0], vec![3.0], vec![4.0, 5.0]],
            |columns| Some(with(columns.to_vec())),
        );
    }
}
