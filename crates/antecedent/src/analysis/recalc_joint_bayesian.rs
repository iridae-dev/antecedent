//! Checked joint transport recalculation with a native aligned candidate posterior.
//! No calibrated public posterior or interval is issued: calibration stays `not_measured`.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::recalc_bayesian::{BayesianLaw, PosteriorSummarySpec};
use super::recalc_common::{Fields, literal};
use super::recalc_receipt::{DecisionValue, RecalcReceipt, UtilitySpec};
use antecedent_core::{TransportQuery, recalc::RecalcPlan};
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointTransportFit, JointTransportModel, JointTransportOptions,
    PriorProvenance, SourceData, SourceDependence, SourceSharing, TargetData, TransportGraphClass,
    VaryingBlock,
};
use antecedent_graph::SelectionDiagram;

/// Raw structural and numerical premises, never a caller-authored transport certificate.
#[derive(Clone, Debug)]
pub struct JointBayesianRequest {
    /// Original selection diagram used by the existing structural identifier.
    pub diagram: SelectionDiagram,
    /// Original target/source causal response query and checked evidence catalog.
    pub query: TransportQuery,
    /// Declared joint source-effect sharing and Gaussian priors.
    pub model: JointTransportModel,
    /// Actual source units and identity of the likelihood-consumed observations.
    pub sources: Vec<SourceData>,
    /// Actual target covariates and their identity; target outcomes are never accepted.
    pub target: TargetData,
    /// Actual original engine draw count and stream seed.
    pub options: JointTransportOptions,
    /// Inspection projection over native emitted target-effect draws.
    pub summary: PosteriorSummarySpec,
    /// Native expected effect net-benefit rule, with calibration still `not_measured`.
    pub utility: UtilitySpec,
}
/// Inspection-only candidate outcome. It is not a public supported interval result.
#[derive(Debug)]
pub struct JointBayesianRecalcOutcome {
    /// Actual shared invalidation plan.
    pub plan: RecalcPlan,
    /// Actual checked identification, posterior solves and aligned draw work.
    pub receipt: RecalcReceipt,
    /// Original Gaussian posterior inspection, never a calibrated public interval.
    pub law: BayesianLaw,
    /// Candidate expected effect decision projection.
    pub decision: DecisionValue,
}
struct JointBayesianLive {
    identification: std::sync::Arc<antecedent_identify::TransportIdentification>,
    fit: std::sync::Arc<JointTransportFit>,
    artifact:
        std::sync::Arc<antecedent_io::joint_bayesian_transport_artifact::JointBayesianArtifactWire>,
    law: BayesianLaw,
    decision: DecisionValue,
}
/// Retention boundary of a genuine raw-query checked transport fit.
pub struct JointBayesianSession {
    previous: antecedent_core::recalc::StageIdentities,
    live: Option<JointBayesianLive>,
    boundary: antecedent_core::recalc::Boundary,
}
fn data_identity_fields(fields: Fields, identity: &DataIdentity) -> Fields {
    fields.text(&identity.snapshot_digest).texts(&identity.datum_ids)
}
fn prior_fields(fields: Fields, prior: &GaussianPrior) -> Fields {
    let fields = fields.reals(&prior.mean).reals(&prior.covariance);
    match &prior.provenance {
        PriorProvenance::Declared => fields.text("declared"),
        PriorProvenance::Bank { bank_id, consumed } => {
            let mut fields = fields.text("bank").text(bank_id).len(consumed.len());
            for identity in consumed {
                fields = data_identity_fields(fields, identity);
            }
            fields
        }
    }
}
fn model_fields(model: &JointTransportModel) -> Fields {
    let fields = Fields::new()
        .text(match model.graph {
            TransportGraphClass::FixedDag => "fixed_dag",
            TransportGraphClass::Admg => "admg",
            TransportGraphClass::GraphPosterior => "graph_posterior",
        })
        .ids(&model.features)
        .text(match model.varying {
            VaryingBlock::Intercept => "intercept",
            VaryingBlock::InterceptAndCovariates => "intercept_and_covariates",
        })
        .text(match model.sharing {
            SourceSharing::IndependentVaryingBlocks => "independent_varying_blocks",
            SourceSharing::SharedVaryingBlock => "shared_varying_block",
        })
        .text(match model.dependence {
            SourceDependence::IndependentSamples => "independent_samples",
            SourceDependence::OverlappingUnits => "overlapping_units",
            SourceDependence::Unknown => "unknown",
        });
    let fields = prior_fields(fields, &model.priors.invariant);
    prior_fields(fields, &model.priors.varying)
        .real(model.max_unsupported_mass)
        .real(model.conflict_z_threshold)
}
fn sources_fields(sources: &[SourceData]) -> Fields {
    let mut fields = Fields::new().len(sources.len());
    for source in sources {
        fields = data_identity_fields(fields.text(&source.id), &source.identity);
        let treatment: Vec<u8> = source.treatment.iter().map(|&t| u8::from(t)).collect();
        fields = fields.bytes(&treatment).reals(&source.outcome).len(source.covariates.len());
        for column in &source.covariates {
            fields = fields.reals(column);
        }
        fields = fields.real(source.noise_variance);
    }
    fields
}
fn target_fields(target: &TargetData) -> Fields {
    let mut fields = data_identity_fields(Fields::new(), &target.identity)
        .len(target.rows)
        .len(target.covariates.len());
    for column in &target.covariates {
        fields = fields.reals(column);
    }
    fields
}
fn diagram_fields(diagram: &SelectionDiagram) -> Fields {
    let graph = diagram.causal_graph();
    let selections: Vec<u32> = diagram.selection_targets().iter().map(|v| v.raw()).collect();
    Fields::new()
        .nodes(graph.nodes())
        .wire(&antecedent_io::admg_to_wire(graph).ok())
        .ids(&selections)
}
impl JointBayesianRequest {
    fn validate(
        &self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<(), super::recalc_receipt::RecalcRunError> {
        use super::recalc_receipt::{RecalcRequestCode, RecalcRunError};
        self.summary.validate()?;
        self.utility.validate()?;
        if ctx.cancellation.is_cancelled() {
            return Err(RecalcRunError::Request(RecalcRequestCode::Cancelled));
        }
        if self.diagram.causal_graph().has_bidirected() {
            return Err(RecalcRunError::Request(RecalcRequestCode::JointBayesianGraphUnsupported));
        }
        let metadata_bytes = self.metadata_bytes();
        if self.sources.is_empty()
            || self.options.draws < 2
            || self.target.rows == 0
            || self.target.covariates.len() != self.model.features.len()
            || self.target.covariates.iter().any(|column| column.len() != self.target.rows)
            || self.sources.iter().any(|source| {
                source.treatment.is_empty()
                    || source.outcome.len() != source.treatment.len()
                    || source.covariates.len() != self.model.features.len()
                    || source.covariates.iter().any(|column| column.len() != source.treatment.len())
            })
        {
            return Err(RecalcRunError::Request(RecalcRequestCode::JointBayesianInvalidData));
        }
        self.admit_workspace(ctx, metadata_bytes)
    }
    /// Admit the fit's size through the helper the fit itself uses, then charge the working set
    /// of the request (rows, draws and the model's dense matrices, at the model's own parameter
    /// count) and `metadata_bytes` against the caller's memory budget before any solve.
    fn admit_workspace(
        &self,
        ctx: &antecedent_core::ExecutionContext,
        metadata_bytes: usize,
    ) -> Result<(), super::recalc_receipt::RecalcRunError> {
        use super::recalc_receipt::{RecalcRequestCode, RecalcRunError};
        use antecedent_estimate::joint_bayesian_transport::{
            FitSizeRefusal, admit_fit_size, declared_parameters,
        };
        let p = declared_parameters(&self.model, self.sources.len());
        admit_fit_size(p, self.options.draws, self.sources.len() + 1, ctx).map(drop).map_err(
            |refusal| {
                RecalcRunError::Request(match refusal {
                    FitSizeRefusal::Memory(_) => RecalcRequestCode::MemoryBudgetExceeded,
                    FitSizeRefusal::Parameters(_) | FitSizeRefusal::Draws(_) => {
                        RecalcRequestCode::BayesianWorkspaceLimit
                    }
                })
            },
        )?;
        let raw = self
            .sources
            .iter()
            .fold(0usize, |values, source| {
                values.saturating_add(
                    source.treatment.len().saturating_mul(2 + self.model.features.len()),
                )
            })
            .saturating_add(self.target.rows.saturating_mul(self.model.features.len()));
        let values = raw
            .saturating_mul(p)
            .saturating_add(self.options.draws.saturating_mul(p.saturating_add(17)))
            .saturating_add(p.saturating_mul(p).saturating_mul(32));
        // Eight bytes per value, doubled for the working copies the fit makes of its inputs.
        let bytes = u64::try_from(values)
            .unwrap_or(u64::MAX)
            .saturating_mul(16)
            .saturating_add(u64::try_from(metadata_bytes).unwrap_or(u64::MAX));
        if ctx.memory_limit_bytes().into_iter().any(|limit| bytes > limit) {
            return Err(RecalcRunError::Request(RecalcRequestCode::MemoryBudgetExceeded));
        }
        Ok(())
    }
    /// The bytes of identity text and prior values the request carries, which `admit_workspace`
    /// charges against the caller's memory budget.
    fn metadata_bytes(&self) -> usize {
        use antecedent_estimate::joint_bayesian_transport::PriorProvenance;
        let identity_bytes =
            |identity: &antecedent_estimate::joint_bayesian_transport::DataIdentity| {
                identity
                    .datum_ids
                    .iter()
                    .fold(identity.snapshot_digest.len(), |size, id| size.saturating_add(id.len()))
            };
        let mut bytes = identity_bytes(&self.target.identity);
        for source in &self.sources {
            bytes = bytes
                .saturating_add(source.id.len())
                .saturating_add(identity_bytes(&source.identity));
        }
        for prior in [&self.model.priors.invariant, &self.model.priors.varying] {
            bytes = bytes.saturating_add(
                prior.mean.len().saturating_add(prior.covariance.len()).saturating_mul(8),
            );
            if let PriorProvenance::Bank { bank_id, consumed } = &prior.provenance {
                bytes = bytes.saturating_add(bank_id.len());
                for identity in consumed {
                    bytes = bytes.saturating_add(identity_bytes(identity));
                }
            }
        }
        bytes
    }
    /// Dependency identities include every source unit, prior and consumed-evidence declaration.
    #[must_use]
    pub fn identities(&self) -> antecedent_core::recalc::StageIdentities {
        use antecedent_core::recalc::{Stage, StageIdentities};
        let mut ids = StageIdentities::new();
        ids.set(Stage::Graph, diagram_fields(&self.diagram).identity("joint.graph.v1"));
        let catalog = self
            .query
            .catalog
            .as_ref()
            .map(antecedent_io::transport_catalog_wire::EvidenceCatalogWire::from_catalog);
        let query = antecedent_core::CausalQuery::Transport(self.query.clone());
        ids.set(
            Stage::Query,
            Fields::new()
                .wire(&antecedent_io::causal_query_to_wire(&query).ok())
                .wire(&catalog)
                .identity("joint.query.v1"),
        );
        ids.set(Stage::Regime, literal("joint.regime.v1", "randomized.binary.known_noise"));
        ids.set(Stage::Evidence, Fields::new().wire(&catalog).identity("joint.evidence.v1"));
        ids.set(
            Stage::SourcePopulation,
            Fields::new()
                .texts(&self.sources.iter().map(|source| source.id.as_str()).collect::<Vec<_>>())
                .identity("joint.source.v1"),
        );
        ids.set(Stage::TargetPopulation, literal("joint.target.v1", "declared.target.covariates"));
        ids.set(
            Stage::DataSnapshot,
            Fields::new()
                .bytes(&sources_fields(&self.sources).into_bytes())
                .bytes(&target_fields(&self.target).into_bytes())
                .identity("joint.units.v1"),
        );
        ids.set(Stage::RowDesign, literal("joint.rows.v1", "identity_bound_source_units"));
        ids.set(Stage::TreatmentGrid, literal("joint.actions.v1", "binary.0_1"));
        ids.set(
            Stage::LearnerFoldsRng,
            Fields::new()
                .bytes(&model_fields(&self.model).into_bytes())
                .len(self.options.draws)
                .word(self.options.seed)
                .identity("joint.inference.v1"),
        );
        ids.set(
            Stage::Identification,
            literal("joint.checked.v1", "original.transport.identifier"),
        );
        ids.set(Stage::ScoreArtifact, literal("joint.posterior.v1", "native.aligned.candidate"));
        ids.set(
            Stage::Law,
            Fields::new()
                .real(self.summary.lower_probability)
                .real(self.summary.upper_probability)
                .real(self.summary.threshold)
                .identity("joint.projection.v1"),
        );
        ids.set(Stage::Utility, super::recalc_cell::utility_identity(self.utility));
        ids.set(Stage::Decision, literal("joint.decision.v1", "candidate.expected_net_benefit"));
        // The projection states an uncertainty claim with no calibration record, and its draws
        // are rows of one aligned joint posterior over the sources: the alignment is the draw
        // count, the seed and the source units it was drawn for.
        ids.set_calibration(&antecedent_core::recalc::CalibrationInput::NotMeasured);
        ids.set_coupling(&antecedent_core::recalc::CouplingInput::AlignedJoint {
            alignment: Fields::new()
                .texts(&self.sources.iter().map(|source| source.id.as_str()).collect::<Vec<_>>())
                .len(self.options.draws)
                .word(self.options.seed)
                .identity("joint.coupling.v1"),
        });
        ids
    }
}
impl Default for JointBayesianSession {
    fn default() -> Self {
        Self::new()
    }
}
impl JointBayesianSession {
    /// Empty internal candidate session, with no public interval authority.
    #[must_use]
    pub fn new() -> Self {
        Self {
            previous: antecedent_core::recalc::StageIdentities::new(),
            live: None,
            boundary: antecedent_core::recalc::Boundary::InProcess,
        }
    }
    /// Resume semantic identities. Caller flags cannot create a retained posterior.
    #[must_use]
    pub fn resume(
        previous: antecedent_core::recalc::StageIdentities,
        context: antecedent_core::recalc::ResumeContext,
    ) -> Self {
        Self {
            previous,
            live: None,
            boundary: antecedent_core::recalc::Boundary::FreshProcess(
                antecedent_core::recalc::ResumeContext {
                    supplied_data: context.supplied_data,
                    ..antecedent_core::recalc::ResumeContext::default()
                },
            ),
        }
    }
    /// Actual native state boundary.
    #[must_use]
    pub const fn boundary(&self) -> antecedent_core::recalc::Boundary {
        self.boundary
    }
    /// Whether a native candidate fit is retained, never an optimistic supplied flag.
    #[must_use]
    pub const fn is_live(&self) -> bool {
        self.live.is_some()
    }
    /// Actual native retained candidate fit for inspection only.
    #[must_use]
    pub fn fit(&self) -> Option<&JointTransportFit> {
        self.live.as_ref().map(|live| live.fit.as_ref())
    }
    /// Last successful dependency identities.
    #[must_use]
    pub const fn identities(&self) -> &antecedent_core::recalc::StageIdentities {
        &self.previous
    }
    /// Existing sealed candidate artifact; no repeated fitting or sampling at export.
    /// # Errors
    /// No retained candidate or refused original artifact encoding.
    pub fn export_result(&self) -> Result<Vec<u8>, super::recalc_receipt::RecalcRunError> {
        let live = self.live.as_ref().ok_or(super::recalc_receipt::RecalcRunError::NoLiveState(
            antecedent_core::recalc::Stage::ScoreArtifact,
        ))?;
        live.artifact.export().map_err(|error| crate::CausalError::Serialization(error).into())
    }
}
/// The question of a joint Bayesian recalculation: the own digest of every stage the request's
/// dependency identities declare (graph, query, units, model, options, summary and utility).
fn recalculation_question(ids: &antecedent_core::recalc::StageIdentities) -> [u8; 32] {
    use crate::analysis::supplied_identity::{Canonical, Declaration};
    struct Stages<'a>(&'a antecedent_core::recalc::StageIdentities);
    impl Canonical for Stages<'_> {
        fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
            // The declared stages are a set keyed by stage, so the count of declared stages
            // frames the list.
            out.sorted_set(self.0.stages().collect(), |out, stage| {
                out.text(&stage.label()).bytes(self.0.own(*stage).as_bytes());
            });
        }
    }
    let mut d = Declaration::new("antecedent.recalculation.joint_bayesian.v2");
    d.field("stages", &Stages(ids));
    d.finish()
}

/// Execute a raw-query checked candidate model or inspect its retained target-effect draws.
/// This route publishes no calibrated posterior or confidence interval.
/// # Errors
/// Missing unit support, original identification/likelihood/prior ownership refusals, bounds, or
/// receipt errors.
#[allow(
    clippy::too_many_lines,
    reason = "plans the staged recalculation and runs each stage the plan marks changed against one receipt recorder and one live session, so the stage bodies share the counters and the previous session"
)]
pub fn execute_joint_bayesian_with_receipt(
    session: &mut JointBayesianSession,
    request: &JointBayesianRequest,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<JointBayesianRecalcOutcome, super::recalc_receipt::RecalcRunError> {
    use super::recalc_receipt::{
        Counter, LawValue, RecalcRequestCode, RecalcRunError, ReceiptRecorder, decide,
    };
    use antecedent_core::recalc::{
        Boundary, RecalcCapabilities, RequestSupport, RetargetSupport, Stage, StageStatus,
    };
    use antecedent_expr::execution_counts::{StaticWork, count_static_work, note_static_work};
    use antecedent_identify::execution_counts::count_checked_identifications;
    use antecedent_prob::fit_counts::count_bayesian_work;
    use std::sync::Arc;
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::JointBayesianRecalculation,
        "antecedent.execute_joint_bayesian_with_receipt",
        recalculation_question(&request.identities()),
    )
    .map_err(crate::CausalError::from)?;
    let ctx = &scoped;
    request.validate(ctx)?;
    let ids = request.identities();
    let plan = RecalcPlan::plan(
        &session.previous,
        &ids,
        &RecalcCapabilities {
            retarget: RetargetSupport::NotDeclared,
            request: RequestSupport::OnGrid,
            boundary: session.boundary,
        },
    );
    if !plan.is_executable() {
        return Err(RecalcRunError::Refused(Box::new(plan)));
    }
    let changed = |stage| matches!(plan.status(stage), Some(StageStatus::Recomputed { .. }));
    let mut recorder = ReceiptRecorder::charged_to(ctx);
    let old = session.live.as_ref();
    let (identification, fit, artifact) = if changed(Stage::ScoreArtifact) {
        request.admit_workspace(ctx, 0)?;
        let (identification, checks) = count_checked_identifications(|| {
            if changed(Stage::Identification) {
                antecedent_identify::TransportIdentifier
                    .identify(&request.diagram, &request.query)
                    .map(Arc::new)
                    .map_err(crate::CausalError::from)
                    .map_err(RecalcRunError::from)
            } else {
                old.map(|live| Arc::clone(&live.identification))
                    .ok_or(RecalcRunError::NoLiveState(Stage::Identification))
            }
        });
        recorder.record(Counter::Identification, checks);
        let identification = identification?;
        #[allow(deprecated)]
        let (produced, work) = count_bayesian_work(|| {
            antecedent_io::joint_bayesian_transport_artifact::JointBayesianArtifactWire::build(
                &identification,
                &request.model,
                &request.sources,
                &request.target,
                request.options,
                ctx,
            )
        });
        recorder.record(Counter::ModelFit, work.model_fits);
        recorder.record(Counter::PosteriorDraw, work.posterior_draws);
        let (artifact, fit) = produced.map_err(crate::CausalError::Serialization)?;
        (identification, Arc::new(fit), Arc::new(artifact))
    } else {
        let live = old.ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?;
        (Arc::clone(&live.identification), Arc::clone(&live.fit), Arc::clone(&live.artifact))
    };
    let law = if changed(Stage::Law) {
        let (law, work) = count_static_work(|| {
            let width = fit.draws.names.len();
            let column = fit
                .draws
                .names
                .iter()
                .position(|name| name == "effect.target")
                .ok_or(RecalcRunError::Request(RecalcRequestCode::BayesianEffectUnavailable))?;
            let values =
                fit.draws.values.chunks_exact(width).map(|row| row[column]).collect::<Vec<_>>();
            let law = super::recalc_bayesian::summarize_issued_values(&values, request.summary)?;
            note_static_work(StaticWork::LawSummary);
            Ok::<_, RecalcRunError>(law)
        });
        recorder.record(Counter::LawSummary, work.law_summaries);
        law?
    } else {
        old.ok_or(RecalcRunError::NoLiveState(Stage::Law))?.law
    };
    let decision = if changed(Stage::Decision) {
        decide(LawValue { ate: law.mean, std_error: f64::NAN }, request.utility, &mut recorder)?
    } else {
        old.ok_or(RecalcRunError::NoLiveState(Stage::Decision))?.decision
    };
    let receipt = recorder.finish(&plan)?;
    session.live = Some(JointBayesianLive { identification, fit, artifact, law, decision });
    session.previous = ids;
    session.boundary = Boundary::InProcess;
    if changed(Stage::ScoreArtifact) || changed(Stage::Law) || changed(Stage::Decision) {
        publication.returned();
    }
    Ok(JointBayesianRecalcOutcome { plan, receipt, law, decision })
}

#[cfg(test)]
mod question_tests {
    use super::recalculation_question;
    use antecedent_core::recalc::{Stage, StageIdentities, StageIdentity};

    #[test]
    fn fa7_stage_role_map() {
        let mut cases = Vec::new();
        for graph in 0..3_u8 {
            for utility in 0..3_u8 {
                for reverse in [false, true] {
                    let mut entries = [(Stage::Graph, graph), (Stage::Utility, utility)];
                    if reverse {
                        entries.reverse();
                    }
                    let mut stages = StageIdentities::new();
                    for (stage, value) in entries {
                        if value != 0 {
                            stages = stages.with(stage, StageIdentity::of("shared", &[&[value]]));
                        }
                    }
                    cases.push(((graph, utility), recalculation_question(&stages)));
                }
            }
        }
        for (a, x) in &cases {
            for (b, y) in &cases {
                assert_eq!(a == b, x == y);
            }
        }
    }

    #[test]
    fn site_recalc_joint_bayesian_the_declared_stages_are_counted() {
        use antecedent_core::CanonicalWriter;
        let identity = |label: &[u8]| StageIdentity::of("stage", &[label]);
        let both = StageIdentities::new()
            .with(Stage::Utility, identity(b"u"))
            .with(Stage::Graph, identity(b"g"));
        let mut expected = CanonicalWriter::new("antecedent.recalculation.joint_bayesian.v2");
        expected.text("stages").word(2);
        expected.text("graph").bytes(identity(b"g").as_bytes());
        expected.text("utility").bytes(identity(b"u").as_bytes());
        assert_eq!(recalculation_question(&both), expected.finish());
        // No declared stage is a counted empty list, not an absent field.
        let mut empty = CanonicalWriter::new("antecedent.recalculation.joint_bayesian.v2");
        empty.text("stages").word(0);
        assert_eq!(recalculation_question(&StageIdentities::new()), empty.finish());
    }

    #[test]
    fn the_recalculation_question_binds_every_declared_stage() {
        let ids = |graph: &[u8], utility: &[u8]| {
            StageIdentities::new()
                .with(Stage::Graph, StageIdentity::of("graph", &[graph]))
                .with(Stage::Utility, StageIdentity::of("utility", &[utility]))
        };
        let base = recalculation_question(&ids(b"g", b"u"));
        assert_eq!(base, recalculation_question(&ids(b"g", b"u")));
        assert_ne!(base, recalculation_question(&ids(b"h", b"u")));
        assert_ne!(base, recalculation_question(&ids(b"g", b"v")));
        assert_ne!(
            base,
            recalculation_question(
                &StageIdentities::new().with(Stage::Graph, StageIdentity::of("graph", &[b"g"]))
            )
        );
    }
}
