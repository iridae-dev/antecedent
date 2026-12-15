//! The opt-in descriptive fallback: what can be said, and what evidence would help, when the
//! causal question is refused for want of identification.
//!
//! A causal query the declared structure does not identify ends in a refusal. That refusal is
//! the answer to the causal question and stays so. [`Study::analyze_with_fallback`] adds two
//! things beside it, and only when the caller asks for them:
//!
//! * the **associational** description of the same outcome, treatment and adjustment variables,
//!   built through [`Study::compile`] as the compiled associational route (never a bypass),
//!   labelled noncausal, and carrying the original refusal's reason code in its identification
//!   layer. It describes the observed law. It is not the effect of an intervention, it is not
//!   identified, and it ranks no action;
//! * the **evidence needs** the failure determines: the verified evidence obligations, the
//!   evidence-gathering next actions and, when the caller declares candidate studies, the ranked
//!   [`EvidencePlan`](super::evidence_plan::EvidencePlan) of the options that would close the
//!   gap.
//!
//! The refusal is returned unchanged. Each of the other two parts is either present or carries a
//! typed reason it is not ([`FallbackUnavailable`]): no association form exists for the query
//! kind, a variable is not measured, the modality has no associational counterpart, the declared
//! graph is not one the identifiers read, or the graph identifies the effect (so the refusal came
//! from the estimator and no structural gap is owed). A query that succeeds returns the ordinary
//! result and never an [`AnalysisWithFallback`]. A search that stopped at a budget, a
//! cancellation, a resource limit, an invalid argument and every data or estimation error are
//! not identification-class refusals and are returned as the errors they are.
//!
//! The declared selection rule of the adjustment variables is [`fallback_roles`]: the outcome
//! and the treatment of the query; the conditioning set is the measured parents of the treatment
//! in the declared directed or bidirected graph together with the query's declared effect
//! modifiers (the declared modifiers alone when the graph is of another class).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;
use std::fmt;
use std::fmt::Write as _;
use std::sync::Arc;

use antecedent_contract::{ClaimEnvelope, EvidenceObligation, NextAction};
use antecedent_core::{
    AssociationQuery, AssumptionSet, AverageEffectQuery, CausalQuery, ExecutionContext, VariableId,
};
use antecedent_design::structure_identification::{GraphIdentFlag, identifies};
use antecedent_design::{CandidateGeneration, failure_routes, generate_candidates};
use antecedent_graph::Admg;
use antecedent_identify::{DerivationTrace, IdentificationPerformanceRecord, IdentificationResult};

use super::builder::{DataInput, data_schema};
use super::contract::evidence_next_actions;
use super::evidence_plan::{
    EvidencePlanRequest, EvidencePlanResult, STUDY_POPULATION, plan_over_routes, variable_names,
};
use super::execute::Study;
use crate::analysis::supplied_identity::{Canonical, Declaration, Wire};
use crate::analysis::supplied_terminal::enter_family;
use crate::error::CausalError;
use crate::inference::InferenceMode;
use crate::planner::lowered::ProgramCell;
use crate::result::StudyResult;

/// What the descriptive part of a fallback is, in one sentence a report repeats.
pub const NONCAUSAL_NOTICE: &str = "The associational result describes the observed law of the \
columns. It is not an answer to the causal question: it is not the effect of an intervention, it \
is not identified, and it ranks no action.";

/// The part of an [`AnalysisWithFallback`] a [`FallbackUnavailable`] is about.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FallbackPart {
    /// The associational description.
    Associational,
    /// The evidence needs and the evidence plan.
    Evidence,
}

impl FallbackPart {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Associational => "associational",
            Self::Evidence => "evidence_plan",
        }
    }
}

/// A typed reason one part of a fallback is not provided.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FallbackUnavailable {
    /// The part that is missing.
    pub part: FallbackPart,
    /// Registered reason code (a runtime-refusal code).
    pub code: String,
    /// Stable `fallback.*` detail, or the detail of the refusal behind it.
    pub detail: String,
    /// What is missing and the next attempt that would provide it.
    pub message: String,
}

impl FallbackUnavailable {
    fn new(
        part: FallbackPart,
        code: impl Into<String>,
        detail: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self { part, code: code.into(), detail: detail.into(), message: message.into() }
    }
}

impl fmt::Display for FallbackUnavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.detail, self.message)
    }
}

impl std::error::Error for FallbackUnavailable {}

/// The roles the declared selection rule reads off the refused causal query.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FallbackRoles {
    /// The outcome column.
    pub outcome: VariableId,
    /// The treatment column, the one predictor of the description.
    pub treatment: VariableId,
    /// The conditioning columns, ascending: the measured parents of the treatment in the
    /// declared graph and the query's declared effect modifiers.
    pub adjustment: Vec<VariableId>,
    /// Name of the rule that chose the conditioning columns.
    pub rule: &'static str,
}

/// What a fallback is asked for beyond the refusal itself.
#[derive(Default)]
pub struct FallbackRequest {
    /// Studies the caller declares (cost, timing, recruitment and sample size are the caller's,
    /// never defaulted). With candidates the evidence part carries the ranked plan; without,
    /// the obligations, the next actions and the candidate templates.
    pub evidence: Option<EvidencePlanRequest>,
}

/// The associational part: the compiled description and its noncausal claim.
#[derive(Debug)]
pub struct AssociationalFallback {
    /// The roles the selection rule read off the refused query.
    pub roles: FallbackRoles,
    /// The result of the compiled associational route.
    pub result: StudyResult,
    /// Its claim: kind `associational`, identification not claimed.
    pub claim: ClaimEnvelope,
    /// The compiled associational study that produced the result, so a caller can inspect,
    /// re-estimate or rebind the description like any other prepared study.
    pub prepared: crate::PreparedStudy,
}

/// The ranked plan of a fallback.
#[derive(Debug)]
pub enum RankedPlan {
    /// No candidate studies were declared, so no plan was asked for.
    NotRequested,
    /// The options that close the gap, verified and ordered.
    Ranked(Box<EvidencePlanResult>),
    /// Candidates were declared and the plan refused; the typed reason.
    Unavailable(FallbackUnavailable),
}

/// The evidence that would resolve the identification failure.
#[derive(Debug)]
pub struct EvidenceNeeds {
    /// Variable names by id: the study's variables, then the unmeasured common causes of the
    /// graph's bidirected edges.
    pub names: Vec<String>,
    /// The variables of the declared graph, by id: the ones measured today.
    pub observed: Vec<VariableId>,
    /// The verified obligations, each with its proof step. An assumption obligation is listed
    /// and satisfiable by no study.
    pub obligations: Vec<EvidenceObligation>,
    /// The evidence-gathering next actions the obligations imply.
    pub next_actions: Vec<NextAction>,
    /// The unfinished studies the obligations determine.
    pub candidate_templates: CandidateGeneration,
    /// The ranked plan over the declared candidates.
    pub ranking: RankedPlan,
}

/// The unchanged refusal of an identification-class failure and, beside it, a noncausal
/// description and the evidence that would resolve the failure.
#[derive(Debug)]
pub struct AnalysisWithFallback {
    /// The original refusal, exactly as the causal query raised it.
    pub refusal: CausalError,
    /// The compiled associational description, or why there is none.
    pub associational: Result<AssociationalFallback, FallbackUnavailable>,
    /// The obligations, next actions and plan, or why there are none.
    pub evidence: Result<EvidenceNeeds, FallbackUnavailable>,
}

impl AnalysisWithFallback {
    /// Whether the associational part ranks actions: never.
    #[must_use]
    pub const fn ranks_actions(&self) -> bool {
        false
    }

    /// Whether any part answers the causal question: never. The refusal is its answer.
    #[must_use]
    pub const fn answers_causal_question(&self) -> bool {
        false
    }

    /// Plain statement of what was returned and what it is not.
    #[must_use]
    pub fn explain(&self) -> String {
        let mut text =
            format!("The causal question was refused: {}. {NONCAUSAL_NOTICE}", self.refusal);
        match &self.associational {
            Ok(part) => {
                let payload = part.result.association();
                let analysis =
                    payload.map_or("association", |p| p.estimate.selection.analysis.as_str());
                let _ = write!(
                    text,
                    " Associational description: {analysis} of the outcome on the treatment \
                     holding {} column(s) fixed (rule {}).",
                    part.roles.adjustment.len(),
                    part.roles.rule
                );
            }
            Err(reason) => {
                let _ = write!(text, " No associational description: {reason}");
            }
        }
        match &self.evidence {
            Ok(needs) => {
                let _ = write!(
                    text,
                    " Evidence that would resolve the refusal: {} obligation(s), {} next \
                     action(s).",
                    needs.obligations.len(),
                    needs.next_actions.len()
                );
                match &needs.ranking {
                    RankedPlan::Ranked(plan) => {
                        let _ = write!(
                            text,
                            " Ranked plan over the declared studies: {} option(s).",
                            plan.plan.options.len()
                        );
                    }
                    RankedPlan::Unavailable(reason) => {
                        let _ = write!(text, " No ranked plan: {reason}");
                    }
                    RankedPlan::NotRequested => {
                        text.push_str(" Declare candidate studies to rank the options.");
                    }
                }
            }
            Err(reason) => {
                let _ = write!(text, " No evidence plan: {reason}");
            }
        }
        text
    }
}

/// What [`Study::analyze_with_fallback`] returns.
#[derive(Debug)]
#[non_exhaustive]
pub enum FallbackOutcome {
    /// The causal query succeeded: the ordinary result, never a fallback.
    Causal(Box<StudyResult>),
    /// The causal query was refused for identification; the refusal beside its description.
    Described(Box<AnalysisWithFallback>),
}

fn no_form(query: &CausalQuery) -> FallbackUnavailable {
    FallbackUnavailable::new(
        FallbackPart::Associational,
        "route_not_supported",
        "fallback.no_association_form",
        format!(
            "no association form exists for a {:?} query: the description relates one outcome to \
             one treatment, and this query has no such reading. Next attempt: state the \
             associational question directly with an AssociationQuery",
            query.kind()
        ),
    )
}

fn unmeasured(part: FallbackPart, what: &str) -> FallbackUnavailable {
    FallbackUnavailable::new(
        part,
        "invalid_argument",
        "fallback.variable_not_measured",
        format!(
            "{what} is not a measured column of the study's data, so there is nothing to \
             describe or to plan over. Next attempt: measure it, or state the query over the \
             measured columns"
        ),
    )
}

/// The directed or bidirected graph the structure-level evidence reads.
fn failure_graph(study: &Study) -> Option<Admg> {
    study
        .graph
        .as_admg()
        .cloned()
        .or_else(|| study.graph.as_dag().and_then(|dag| Admg::from_dag(dag).ok()))
}

/// The measured parents of `treatment` in `graph`.
fn measured_parents(graph: &Admg, treatment: VariableId, width: usize) -> Vec<VariableId> {
    let Some(node) = graph.dense_of_static(treatment) else {
        return Vec::new();
    };
    graph
        .parents(node)
        .iter()
        .filter_map(|parent| graph.static_variable(*parent))
        .filter(|variable| variable.as_usize() < width)
        .collect()
}

/// The roles the declared selection rule reads off a refused query.
///
/// An average or conditional effect has an association form: the outcome against the treatment,
/// holding fixed the measured parents of the treatment (the covariates the declared graph says
/// move it) and the declared effect modifiers. Every other query kind has none.
///
/// # Errors
///
/// [`FallbackUnavailable`] when the query kind has no association form or a variable it names is
/// not a measured column.
pub fn fallback_roles(study: &Study) -> Result<FallbackRoles, FallbackUnavailable> {
    let (treatment, outcome, modifiers) = match &study.query {
        CausalQuery::AverageEffect(query) => {
            (query.treatment, query.outcome, query.effect_modifiers.to_vec())
        }
        CausalQuery::ConditionalEffect(query) => {
            (query.inner.treatment, query.inner.outcome, query.inner.effect_modifiers.to_vec())
        }
        other => return Err(no_form(other)),
    };
    let width = data_schema(&study.data).variables().len();
    for (what, variable) in [("the treatment", treatment), ("the outcome", outcome)]
        .into_iter()
        .chain(modifiers.iter().map(|modifier| ("an effect modifier", *modifier)))
    {
        if variable.as_usize() >= width {
            return Err(unmeasured(FallbackPart::Associational, what));
        }
    }
    let graph = failure_graph(study);
    let mut adjustment: BTreeSet<VariableId> = modifiers.into_iter().collect();
    let rule = if let Some(graph) = &graph {
        adjustment.extend(measured_parents(graph, treatment, width));
        "measured_parents_of_treatment_and_declared_modifiers"
    } else {
        "declared_modifiers_only"
    };
    adjustment.remove(&treatment);
    adjustment.remove(&outcome);
    Ok(FallbackRoles { outcome, treatment, adjustment: adjustment.into_iter().collect(), rule })
}

/// The evidence-gathering next actions of `obligations`: `measure_variable:<name>` for a
/// variable the obligations name that `observed` does not hold, `run_experiment:<name>` for a
/// variable an obligation sets, `find_instrument` and `collect_panel`. An assumption obligation
/// yields no action, because no study satisfies it. `names` spells variables by id.
#[must_use]
pub fn failure_next_actions(
    obligations: &[EvidenceObligation],
    observed: &[VariableId],
    names: &[String],
) -> Vec<NextAction> {
    evidence_next_actions(obligations, observed, &|variable| {
        names.get(variable.as_usize()).cloned().unwrap_or_else(|| format!("v{}", variable.raw()))
    })
}

/// What a failed identification adds to a capability report: the evidence-gathering next
/// actions, one supported neighbor per route family that could repair it, and one unresolved
/// obligation per evidence obligation (an assumption obligation is `uncheckable`: no study
/// establishes it).
#[derive(Clone, Debug)]
pub struct FailureCapabilityParts {
    /// `measure_variable`, `run_experiment`, `find_instrument`, `collect_panel` actions.
    pub next_actions: Vec<NextAction>,
    /// One neighbor per route family: the evidence regime that would replace the observed law.
    pub neighbors: Vec<antecedent_contract::SupportedNeighbor>,
    /// One unresolved obligation per evidence obligation, carrying its proof step as the
    /// required check.
    pub unmet_obligations: Vec<antecedent_contract::ObligationRecord>,
}

/// The capability-report parts of the verified `obligations` of a failed identification.
#[must_use]
pub fn failure_capability_parts(
    obligations: &[EvidenceObligation],
    observed: &[VariableId],
    names: &[String],
) -> FailureCapabilityParts {
    use antecedent_contract::{ObligationKind, ObligationRecord, PremiseChange, SupportedNeighbor};
    use antecedent_core::{AssumptionSource, AssumptionStatus};

    let next_actions = failure_next_actions(obligations, observed, names);
    let mut families: Vec<&str> =
        obligations.iter().map(|o| o.provenance.family.as_ref()).collect();
    families.sort_unstable();
    families.dedup();
    let neighbors = families
        .into_iter()
        .map(|family| {
            let own: Vec<EvidenceObligation> = obligations
                .iter()
                .filter(|o| o.provenance.family.as_ref() == family)
                .cloned()
                .collect();
            let action = failure_next_actions(&own, observed, names)
                .first()
                .map_or_else(|| "establish_assumption".to_owned(), |a| a.id.to_string());
            SupportedNeighbor::new(
                format!("identified_by:{family}"),
                vec![PremiseChange::new("evidence", "observational_base_law", family)],
                action,
            )
        })
        .collect();
    let unmet_obligations = obligations
        .iter()
        .map(|o| {
            let assumption = !o.satisfiable_by_study();
            let record = ObligationRecord::new(
                format!("evidence.{}", o.id),
                o.scope,
                AssumptionSource::Derived { from: Arc::from("identification_failure") },
                if assumption { ObligationKind::Uncheckable } else { ObligationKind::CheckNotRun },
                if assumption { AssumptionStatus::Untestable } else { AssumptionStatus::Declared },
                Arc::clone(&o.reason),
            );
            match o.provenance.proof_step.as_deref() {
                Some(step) => record.with_required_check(step),
                None => record,
            }
        })
        .collect();
    FailureCapabilityParts { next_actions, neighbors, unmet_obligations }
}

/// `base` with the failure's evidence needs appended: the report a refused study's host
/// record carries (actions, neighbors and unmet obligations), the base entries first.
#[must_use]
pub(super) fn failure_capability(
    base: &antecedent_contract::OperationReport,
    obligations: &[EvidenceObligation],
    observed: &[VariableId],
    names: &[String],
) -> antecedent_contract::OperationReport {
    let parts = failure_capability_parts(obligations, observed, names);
    let mut report = base.clone();
    let mut actions = base.next_actions.to_vec();
    actions.extend(parts.next_actions);
    let mut neighbors = base.neighbors.to_vec();
    neighbors.extend(parts.neighbors);
    let mut unmet = base.unmet_obligations.to_vec();
    unmet.extend(parts.unmet_obligations);
    report.next_actions = Arc::from(actions);
    report.neighbors = Arc::from(neighbors);
    report.unmet_obligations = Arc::from(unmet);
    report
}

/// Cancellation and resource limits are not scientific: they are returned, never described.
fn is_stop(error: &CausalError) -> bool {
    matches!(error.peeled(), CausalError::Cancelled { .. } | CausalError::Resource { .. })
}

fn stopped(ctx: &ExecutionContext) -> Result<(), CausalError> {
    if ctx.cancellation.is_cancelled() {
        return Err(CausalError::Cancelled { stage: super::stage::STAGE_IDENTIFY });
    }
    Ok(())
}

type Provided<T> = Result<Result<T, FallbackUnavailable>, CausalError>;

impl Study {
    /// Run the causal query; when it is refused for identification, return the unchanged
    /// refusal beside a noncausal description and the evidence that would resolve it.
    ///
    /// A query that succeeds returns [`FallbackOutcome::Causal`] with the ordinary result.
    /// Any other failure (a budget stop, a cancellation, an invalid argument, a data or
    /// estimation error, a search that stopped at a cap) is returned as the error it is.
    ///
    /// # Errors
    ///
    /// The query's own non-identification failures, and a cancellation or resource limit that
    /// stops the description or the plan.
    pub fn analyze_with_fallback(
        &self,
        request: &FallbackRequest,
        ctx: &ExecutionContext,
    ) -> Result<FallbackOutcome, CausalError> {
        match self.run(ctx) {
            Ok(result) => Ok(FallbackOutcome::Causal(Box::new(result))),
            Err(refusal) if refusal.is_identification_refusal() => {
                let associational = self.describe_refused(&refusal, ctx)?;
                stopped(ctx)?;
                let evidence = self.evidence_needs(request, ctx)?;
                Ok(FallbackOutcome::Described(Box::new(AnalysisWithFallback {
                    refusal,
                    associational,
                    evidence,
                })))
            }
            Err(other) => Err(other),
        }
    }

    /// The variable names a caller spells candidate studies in for this study's fallback: the
    /// study's variables, then the unmeasured common cause of each bidirected edge of the
    /// declared graph (`common_cause_of_<a>_<b>`). `None` when the declared graph is not one
    /// the evidence routes read, so no plan can be asked for.
    #[must_use]
    pub fn fallback_candidate_names(&self) -> Option<Vec<String>> {
        let graph = failure_graph(self)?;
        let names: Vec<Arc<str>> = data_schema(&self.data)
            .variables()
            .iter()
            .map(|variable| Arc::clone(&variable.name))
            .collect();
        Some(super::evidence_plan::graph_variable_names(&names, &graph, None))
    }

    /// The study over the same data and declarations whose query is the association `query`,
    /// or why the data modality has none.
    fn associational_counterpart(
        &self,
        query: AssociationQuery,
    ) -> Result<Study, FallbackUnavailable> {
        let builder = match &self.data {
            DataInput::Tabular(data) => Study::tabular(data.clone()),
            DataInput::Temporal(data) => Study::series(data.clone()),
            _ => {
                return Err(FallbackUnavailable::new(
                    FallbackPart::Associational,
                    "route_not_supported",
                    "fallback.modality_not_described",
                    "the associational route describes the rows of one table or the points of \
                     one series; this study holds panel, event or multi-environment data. Next \
                     attempt: describe one table or one series with an AssociationQuery",
                ));
            }
        };
        let mut builder = builder
            .query(CausalQuery::Association(query))
            .inference(self.settings.inference.clone())
            // A posterior is drawn with n_draws: only a resampling spread reads replicates.
            .bootstrap_replicates(match self.settings.inference {
                InferenceMode::Bayesian(_) => 0,
                InferenceMode::Frequentist => self.settings.bootstrap_replicates,
            });
        if let Some(design) = self.declared.sampling_design {
            builder = builder.sampling_design(design);
        }
        if let Some(missing) = &self.declared.missing {
            builder = builder.missing(missing.clone());
        }
        if let Some(participants) = &self.declared.participants {
            builder = builder.participants(participants.clone());
        }
        builder.build().map_err(|error| refused_association(&error))
    }

    /// The compiled associational description of the refused query.
    fn describe_refused(
        &self,
        refusal: &CausalError,
        ctx: &ExecutionContext,
    ) -> Provided<AssociationalFallback> {
        let roles = match fallback_roles(self) {
            Ok(roles) => roles,
            Err(unavailable) => return Ok(Err(unavailable)),
        };
        let reason = refusal.reason_code().unwrap_or("effect_not_identified");
        let query = AssociationQuery::new(roles.outcome, [roles.treatment])
            .with_conditioning(roles.adjustment.clone())
            .following_refusal(reason);
        let study = match self.associational_counterpart(query) {
            Ok(study) => study,
            Err(unavailable) => return Ok(Err(unavailable)),
        };
        let run = || -> Result<(StudyResult, ClaimEnvelope, crate::PreparedStudy), CausalError> {
            let prepared = study.prepare(ctx)?;
            let result = prepared.estimate_retained(ctx)?;
            let contract = prepared.contract()?;
            let claim = result.claim(&contract, ctx)?;
            Ok((result, claim, prepared))
        };
        match run() {
            Ok((result, claim, prepared)) => {
                Ok(Ok(AssociationalFallback { roles, result, claim, prepared }))
            }
            Err(error) if is_stop(&error) => Err(error),
            Err(error) => Ok(Err(refused_association(&error))),
        }
    }

    /// The treatment, outcome, variable names and graph the evidence is read from, when the
    /// refusal is one the declared structure explains.
    fn failure_setting(&self) -> Result<FailureSetting, FallbackUnavailable> {
        let (treatment, outcome) = match &self.query {
            CausalQuery::AverageEffect(query) => (query.treatment, query.outcome),
            CausalQuery::ConditionalEffect(query) => (query.inner.treatment, query.inner.outcome),
            other => {
                return Err(FallbackUnavailable::new(
                    FallbackPart::Evidence,
                    "route_not_supported",
                    "fallback.no_association_form",
                    format!(
                        "evidence obligations are read off the identification of one treatment \
                         and one outcome, and a {:?} query has neither. Next attempt: ask the \
                         average effect of the treatment on the outcome",
                        other.kind()
                    ),
                ));
            }
        };
        let names: Vec<Arc<str>> = data_schema(&self.data)
            .variables()
            .iter()
            .map(|variable| Arc::clone(&variable.name))
            .collect();
        if treatment.as_usize() >= names.len() || outcome.as_usize() >= names.len() {
            return Err(unmeasured(FallbackPart::Evidence, "the treatment or the outcome"));
        }
        let Some(graph) = failure_graph(self) else {
            return Err(FallbackUnavailable::new(
                FallbackPart::Evidence,
                "route_not_supported",
                "fallback.graph_class_not_read",
                "the evidence routes (back-door, front-door, instrument, hedge) are read from a \
                 declared directed or bidirected graph, and this study declares another graph \
                 class. Next attempt: declare a Dag or an Admg",
            ));
        };
        match identifies(&graph, treatment, outcome) {
            Ok(GraphIdentFlag::Unidentified) => {}
            Ok(GraphIdentFlag::Identified) => {
                return Err(FallbackUnavailable::new(
                    FallbackPart::Evidence,
                    "invalid_argument",
                    antecedent_core::reason_details::identification_repair::NOT_A_FAILURE,
                    "the declared graph identifies the effect, so the refusal came from the \
                     estimator or the data and no structural evidence gap is owed. Next \
                     attempt: read the refusal's remedy",
                ));
            }
            Err(error) => {
                return Err(FallbackUnavailable::new(
                    FallbackPart::Evidence,
                    error.code,
                    error.detail,
                    error.message,
                ));
            }
        }
        Ok(FailureSetting { treatment, outcome, names, graph })
    }

    /// The obligations, next actions and (with declared candidates) the ranked plan.
    fn evidence_needs(
        &self,
        request: &FallbackRequest,
        ctx: &ExecutionContext,
    ) -> Provided<EvidenceNeeds> {
        let FailureSetting { treatment, outcome, names, graph } = match self.failure_setting() {
            Ok(setting) => setting,
            Err(unavailable) => return Ok(Err(unavailable)),
        };
        stopped(ctx)?;
        let publication = enter_family(
            ctx,
            ProgramCell::FallbackEvidenceNeeds,
            "AnalysisWithFallback::evidence_needs",
            evidence_needs_question(treatment, outcome, &names, &graph, request.evidence.as_ref()),
        );
        let (scoped, publication) = match publication {
            Ok(entered) => entered,
            Err(error) => {
                return Ok(Err(FallbackUnavailable::new(
                    FallbackPart::Evidence,
                    error.code(),
                    error.detail,
                    error.to_string(),
                )));
            }
        };
        let observed: Vec<VariableId> = (0..names.len())
            .filter_map(|raw| u32::try_from(raw).ok().map(VariableId::from_raw))
            .filter(|variable| graph.dense_of_static(*variable).is_some())
            .collect();
        // The product the study's own compiled program retained when its identification
        // refused; the structure-level product only when the route retained none.
        let retained = self
            .compile(ctx)
            .ok()
            .and_then(|plan| plan.lowered().and_then(|l| l.refused_identification()).cloned())
            .filter(|result| result.status == antecedent_core::IdentificationStatus::NotIdentified);
        let failed = retained.unwrap_or_else(|| {
            IdentificationResult::not_identified(
                CausalQuery::average_effect(AverageEffectQuery::binary_ate(treatment, outcome)),
                DerivationTrace::default(),
                AssumptionSet::new(),
                IdentificationPerformanceRecord::default(),
            )
        });
        let routes = match failure_routes(&failed, &graph, &observed, STUDY_POPULATION, None) {
            Ok(routes) => routes,
            Err(error) => {
                return Ok(Err(FallbackUnavailable::new(
                    FallbackPart::Evidence,
                    error.code,
                    error.detail,
                    error.message,
                )));
            }
        };
        let labels = variable_names(&names, &routes, &graph);
        let obligations = routes.obligations();
        let next_actions = failure_next_actions(&obligations, &observed, &labels);
        let candidate_templates = generate_candidates(&obligations);
        let ranking = match &request.evidence {
            None => RankedPlan::NotRequested,
            Some(plan_request) => {
                match plan_over_routes(&routes, labels.clone(), plan_request, &scoped) {
                    Ok(plan) => RankedPlan::Ranked(Box::new(plan)),
                    Err(error) => {
                        stopped(ctx)?;
                        RankedPlan::Unavailable(FallbackUnavailable::new(
                            FallbackPart::Evidence,
                            error.code(),
                            error.detail(),
                            error.to_string(),
                        ))
                    }
                }
            }
        };
        let result = EvidenceNeeds {
            names: labels,
            observed,
            obligations,
            next_actions,
            candidate_templates,
            ranking,
        };
        publication.returned_interval("none");
        Ok(Ok(result))
    }
}

/// A declared evidence plan request, as the identity of a question: every candidate by its
/// label and semantic identity, the objective, the search bounds, the sensitivity finding and
/// the value request.
struct EvidenceRequestIdentity<'a>(&'a EvidencePlanRequest);

impl Canonical for EvidenceRequestIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        use antecedent_design::repair::RepairObjective;
        let request = self.0;
        out.word(request.candidates.len() as u64);
        for candidate in &request.candidates {
            out.text(&candidate.label).text(&candidate.semantic_id());
        }
        match request.objective {
            RepairObjective::MinimizeCost => out.text("minimize_cost"),
            RepairObjective::MinimizeSampleBudget => out.text("minimize_sample_budget"),
        };
        out.word(request.limits.search.operations as u64)
            .word(request.limits.search.depth as u64)
            .word(request.limits.memory_limit_bytes);
        match &request.sensitivity {
            Some(finding) => {
                out.presence(true).text(finding.method.as_str()).real(finding.strength);
                out.word(u64::from(finding.robust));
            }
            None => {
                out.presence(false);
            }
        }
        match &request.value {
            Some(value) => {
                out.presence(true);
                Wire(&value.decision).encode(out);
                out.word(value.studies.len() as u64);
                for study in &value.studies {
                    out.text(&study.label);
                    Wire(&study.signal).encode(out);
                    Wire(&study.provider).encode(out);
                    out.texts(&study.reused_observation_ids);
                }
                value.cost_map.as_ref().map(Wire).encode(out);
                out.word(u64::from(value.require_net_value));
                out.texts(&value.prior_observation_ids).texts(&value.source_digests);
                out.word(value.rng_seed);
                value.monte_carlo.as_ref().map(Wire).encode(out);
            }
            None => {
                out.presence(false);
            }
        }
    }
}

/// The question of one evidence-needs publication: the failed query's roles, the study's
/// variable names, the declared graph and the evidence request.
fn evidence_needs_question(
    treatment: VariableId,
    outcome: VariableId,
    names: &[Arc<str>],
    graph: &Admg,
    evidence: Option<&EvidencePlanRequest>,
) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.design.fallback_evidence_needs.v2");
    declaration.field("treatment", &treatment).field("outcome", &outcome);
    declaration.field("names", names).field("graph", graph);
    declaration.field("evidence", &evidence.map(EvidenceRequestIdentity));
    declaration.finish()
}

/// What the evidence is read from: the refused query's treatment and outcome, the study's
/// variable names and the declared graph the complete algorithm does not identify them on.
struct FailureSetting {
    treatment: VariableId,
    outcome: VariableId,
    names: Vec<Arc<str>>,
    graph: Admg,
}

/// The typed reason the compiled associational route could not describe the data.
fn refused_association(error: &CausalError) -> FallbackUnavailable {
    FallbackUnavailable::new(
        FallbackPart::Associational,
        error.reason_code().unwrap_or("route_not_supported"),
        "fallback.association_refused",
        error.to_string(),
    )
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn question(outcome: u32, names: &[&str]) -> [u8; 32] {
        let names: Vec<Arc<str>> = names.iter().map(|name| Arc::from(*name)).collect();
        evidence_needs_question(
            VariableId::from_raw(0),
            VariableId::from_raw(outcome),
            &names,
            &Admg::empty(),
            None,
        )
    }

    #[test]
    fn an_evidence_needs_question_binds_the_roles_and_names() {
        assert_eq!(question(1, &["x", "y"]), question(1, &["x", "y"]));
        assert_ne!(question(1, &["x", "y"]), question(2, &["x", "y"]));
        assert_ne!(question(1, &["x", "y"]), question(1, &["x", "z"]));
    }
    #[test]
    fn fa7_evidence_request_keeps_candidates_and_costs_together() {
        use antecedent_design::{
            DurableStudyCandidate, RepairLimits, RepairObjective, StudyCostDeclaration, StudyKind,
            UnitRules,
        };
        let cases = [
            vec![("a", 2_u64), ("b", 3)],
            vec![("b", 3), ("a", 2)],
            vec![("a", 3), ("b", 2)],
            vec![("a", 2), ("a", 2)],
        ];
        let digest = |rows: &Vec<(&str, u64)>| {
            let candidates = rows
                .iter()
                .map(|(label, cost)| DurableStudyCandidate {
                    label: Arc::from(*label),
                    kind: StudyKind::Observation,
                    population: Arc::from(STUDY_POPULATION),
                    interventions: Arc::from([]),
                    measured: Arc::from([VariableId::from_raw(0)]),
                    joint_measurement: true,
                    sample_size: 10,
                    recruitment: Arc::from("sample"),
                    timing: Arc::from("baseline"),
                    unit_rules: UnitRules {
                        unit: Arc::from("person"),
                        cluster: None,
                        whole_cluster_sampling: false,
                    },
                    cost: StudyCostDeclaration {
                        units: *cost,
                        unit_label: Arc::from("usd"),
                        sample_budget: 10,
                    },
                    feasible: true,
                    feasibility_notes: Arc::from([]),
                    expected_evidence: Arc::from([]),
                    external_provider: None,
                })
                .collect();
            let request = EvidencePlanRequest {
                candidates,
                objective: RepairObjective::MinimizeCost,
                limits: RepairLimits::default(),
                sensitivity: None,
                value: None,
            };
            let mut writer = antecedent_core::CanonicalWriter::new("fa7.fallback.evidence");
            EvidenceRequestIdentity(&request).encode(&mut writer);
            writer.finish()
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(a == b, digest(a) == digest(b));
            }
        }
    }
    #[test]
    fn fa7_evidence_value_keeps_study_reuse_source_and_seed_roles() {
        use super::super::design_ranking::{
            DecisionDeclWire, MonteCarloDeclWire, PriorDeclWire, ProviderDeclWire, SignalDeclWire,
        };
        use super::super::evidence_plan::{EvidenceValueRequest, StudyValueWire};
        use antecedent_contract::{QuantityRole, ScientificQuantity};
        use antecedent_design::{RepairLimits, RepairObjective};
        use antecedent_io::quantity_wire::ScientificQuantityWire;
        let quantity = |id: &str| {
            ScientificQuantityWire::from(&ScientificQuantity {
                variable_id: id.into(),
                variable_name: id.into(),
                role: QuantityRole::Outcome,
                units: "unit".into(),
                population_id: "target".into(),
                regime_id: "observational".into(),
                horizon: 0,
                functional_id: "state".into(),
                conditioning: vec![],
                transform_id: "identity".into(),
            })
        };
        let study = |label: &str, reused: &str| StudyValueWire {
            label: label.into(),
            signal: SignalDeclWire {
                prior_id: "prior".into(),
                state_quantity: quantity("state"),
                observation_quantity: quantity("signal"),
                rng_seed: 11,
                evidence_lineage: vec!["lineage".into()],
                conditional_independence: "iid_given_state".into(),
                max_sample_size: None,
                max_support: None,
            },
            provider: ProviderDeclWire::Binomial,
            reused_observation_ids: vec![reused.into()],
        };
        let value = EvidenceValueRequest {
            decision: DecisionDeclWire {
                contract_identity: "contract".into(),
                state_quantity: None,
                utility_unit: "utility".into(),
                action_ids: vec!["abstain".into(), "bet".into()],
                intercepts: vec![0.0, -0.5],
                slopes: vec![0.0, 1.0],
                utility_table: None,
                aligned_prior: None,
                prior: PriorDeclWire::Draws { states: vec![0.25, 0.75] },
            },
            studies: vec![study("a", "reuse-a"), study("b", "reuse-b")],
            cost_map: None,
            require_net_value: false,
            prior_observation_ids: vec!["prior-obs".into()],
            source_digests: vec!["source".into()],
            rng_seed: 5,
            monte_carlo: Some(MonteCarloDeclWire {
                min_batches: 4,
                max_batches: 4,
                batch_size: 4,
                rank_uncertainty_threshold: 0.0,
            }),
        };
        let digest = |value: &EvidenceValueRequest| {
            let request = EvidencePlanRequest {
                candidates: vec![],
                objective: RepairObjective::MinimizeCost,
                limits: RepairLimits::default(),
                sensitivity: None,
                value: Some(value.clone()),
            };
            let mut writer = antecedent_core::CanonicalWriter::new("fa7.fallback.value");
            EvidenceRequestIdentity(&request).encode(&mut writer);
            writer.finish()
        };
        let mut reordered = value.clone();
        reordered.studies.swap(0, 1);
        let mut reassociated = value.clone();
        reassociated.studies[0].reused_observation_ids = vec!["reuse-b".into()];
        reassociated.studies[1].reused_observation_ids = vec!["reuse-a".into()];
        let mut roles = value.clone();
        roles.prior_observation_ids = vec!["source".into()];
        roles.source_digests = vec!["prior-obs".into()];
        let mut seed = value.clone();
        seed.rng_seed += 1;
        let mut signal_seed = value.clone();
        signal_seed.studies[0].signal.rng_seed += 1;
        let mut batches = value.clone();
        batches.monte_carlo.as_mut().unwrap().batch_size += 1;
        let variants = [value, reordered, reassociated, roles, seed, signal_seed, batches];
        let identities = variants.iter().map(digest).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(identities.len(), variants.len());
    }
}

#[cfg(test)]
mod failure_capability_standing {
    use super::failure_capability_parts;
    use antecedent_contract::{
        EvidenceObligationKind, ObligationKind, ObligationRecord, ObligationScope,
        unrepresentable_assumption_obligation,
    };
    use antecedent_core::{AssumptionSource, AssumptionStatus, VariableId};

    #[test]
    fn failure_parts_do_not_treat_an_assumption_as_a_passed_check() {
        let empty = failure_capability_parts(&[], &[], &[]);
        assert!(empty.unmet_obligations.is_empty());
        assert!(empty.neighbors.is_empty());
        let record = ObligationRecord::new(
            "assumption.not_a_check",
            ObligationScope::Program,
            AssumptionSource::UserDeclared,
            ObligationKind::Uncheckable,
            AssumptionStatus::Declared,
            "the assumption is not a study",
        );
        let obligation = unrepresentable_assumption_obligation(&record);
        assert_eq!(obligation.kind, EvidenceObligationKind::EstablishAssumption);
        let parts =
            failure_capability_parts(&[obligation], &[VariableId::from_raw(0)], &["y".into()]);
        assert_eq!(parts.unmet_obligations.len(), 1);
        assert_eq!(parts.unmet_obligations[0].kind, ObligationKind::Uncheckable);
        assert_eq!(parts.unmet_obligations[0].status, AssumptionStatus::Untestable);
        assert_ne!(parts.unmet_obligations[0].status, AssumptionStatus::Supported);
    }

    fn joint(variables: &[u32], family: &str) -> antecedent_contract::EvidenceObligation {
        use antecedent_contract::{
            EvidenceObligation, EvidenceObligationSpec, ObligationProvenance, ObligationRegime,
        };
        use std::sync::Arc;
        EvidenceObligation::try_new(EvidenceObligationSpec {
            quantities: std::collections::BTreeMap::new(),
            kind: EvidenceObligationKind::ProvideJointLaw,
            scope: ObligationScope::Factor,
            variables: variables
                .iter()
                .copied()
                .map(VariableId::from_raw)
                .collect::<Vec<_>>()
                .into(),
            population: Some(Arc::from("study")),
            regime: ObligationRegime {
                interventions: Arc::from([]),
                conditioned_on: Arc::from([]),
                joint: variables.len() > 1,
            },
            reason: Arc::from("owed"),
            required_slots: Arc::from([Arc::from(format!("{family}:step"))]),
            min_additional_samples: None,
            provenance: ObligationProvenance {
                family: Arc::from(family),
                source: Arc::from("contract"),
                proof_step: Some(Arc::from("step")),
            },
        })
        .unwrap()
    }

    #[test]
    fn failure_capability_parts_keep_assumption_standing_beside_a_study_obligation() {
        let names = ["t".into(), "y".into(), "u".into()];
        let observed = [VariableId::from_raw(0), VariableId::from_raw(1)];
        let measure = joint(&[0, 1, 2], "backdoor");
        let established =
            failure_capability_parts(std::slice::from_ref(&measure), &observed, &names);
        assert_eq!(
            established.next_actions.iter().map(|action| action.id.as_ref()).collect::<Vec<_>>(),
            vec!["measure_variable:u"]
        );
        assert_eq!(established.neighbors.len(), 1);
        assert_eq!(established.neighbors[0].coordinate.as_ref(), "identified_by:backdoor");
        assert_eq!(established.neighbors[0].required_action.as_ref(), "measure_variable:u");
        assert_eq!(established.unmet_obligations[0].kind, ObligationKind::CheckNotRun);
        assert_eq!(established.unmet_obligations[0].status, AssumptionStatus::Declared);
        assert_ne!(established.unmet_obligations[0].status, AssumptionStatus::Supported);

        let seen = joint(&[0, 1], "frontdoor");
        let retained = failure_capability_parts(&[seen], &observed, &names);
        assert!(retained.next_actions.is_empty());
        assert_eq!(retained.unmet_obligations[0].kind, ObligationKind::CheckNotRun);
        assert_eq!(retained.neighbors[0].required_action.as_ref(), "establish_assumption");

        let assumption = {
            let record = ObligationRecord::new(
                "assumption.not_a_check",
                ObligationScope::Program,
                AssumptionSource::UserDeclared,
                ObligationKind::Uncheckable,
                AssumptionStatus::Declared,
                "the assumption is not a study",
            );
            unrepresentable_assumption_obligation(&record)
        };
        let mixed = failure_capability_parts(&[measure, assumption], &observed, &names);
        assert_eq!(mixed.unmet_obligations[0].kind, ObligationKind::CheckNotRun);
        assert_eq!(mixed.unmet_obligations[1].kind, ObligationKind::Uncheckable);
        assert_eq!(mixed.unmet_obligations[1].status, AssumptionStatus::Untestable);
        assert_eq!(mixed.neighbors.len(), 2);
        let duplicated = failure_capability_parts(
            &[joint(&[1, 2], "backdoor"), joint(&[1, 2], "backdoor")],
            &observed,
            &names,
        );
        assert_eq!(duplicated.neighbors.len(), 1);
        assert_eq!(duplicated.next_actions.len(), 1);
    }
}
