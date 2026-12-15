//! Forward sources of an inverse query, and the associational observational route.
//!
//! An inverse query ([`super::inverse_query`]) asks which declared actions meet a
//! target on a forward claim. The claim is only as good as the route that
//! produced it, so each source is adapted with its own refusals and its identity
//! travels into the result and the sealed artifact:
//!
//! * **Composed mechanisms.**
//!   [`PreparedMechanismComposition::inverse_forward_source`] exports each
//!   action's composition query, consumes the artifact again (premises digest
//!   recomputed, premises recompiled, query replayed to identical bits) and
//!   hands the replayed results to [`composed_forward_source`]. A linear-Gaussian
//!   intervention with outcome coordinates supplies a conditional analytic law; mean
//!   coordinates and contrasts remain point estimates. A finite-table composition supplies the
//!   exact finite law of each action under the caller's numeric coding of the
//!   outcome levels.
//! * **Cohort contrast.** [`cohort_source`]: the weighted mean contrast of a
//!   retained effect model over a declared cohort, a point. A cohort under a
//!   declared covariate shift is a transported response and is read only under
//!   [`TransportedInputPolicy::AcceptsTransported`].
//! * **Transported response.** [`transported_source`]: a value carried to a
//!   target population, as a point or a transported law.
//!
//! Every source is refused an interval region
//! ([`ForwardSourceRefusal::IntervalNotSupported`]); a point is refused a
//! quantile, a probability, a nonlinear utility and an outcome-law input. A
//! source's own variance is an uncalibrated diagnostic and never becomes a
//! feasibility statement.
//!
//! # Lifecycle
//!
//! * **Evaluate / seal.** The compiled inverse route of the source's kind
//!   ([`super::input_decision_programs::compile_inverse_on_source`]) runs the query; [`evaluate`] returns the engine's result beside the
//!   source's [`ForwardOrigin`]; [`seal`] binds the origin into an inverse-query
//!   artifact that [`super::inverse_query::export`] writes and
//!   [`super::inverse_query::consume`] re-derives (the consumer recomputes the
//!   claim digest and refuses an origin that does not describe the embedded
//!   claim). The origin is a declaration of where the numbers came from; a
//!   replay checks the numbers are the ones the origin names, not that the
//!   origin is authentic.
//! * **Refresh.** New outcome-only data refits the source model, and a refit
//!   composition or a recomputed cohort or transported response is a *new
//!   source*: **recompute** the source law, claim digest and receipt; **keep**
//!   the declared query grid and constraints; **refuse** data of another
//!   population, quantity or arm (the coordinate and transport checks refuse it
//!   when the new source is built). A sealed artifact is never refreshed in
//!   place.
//!
//! # Observational scenarios
//!
//! The compiled `ObservationalScenarioInverse` route
//! ([`super::input_decision_programs::compile_observational_scenarios`]) answers, as the
//! deprecated [`evaluate_observational`] did, "which declared covariate scenarios do
//! the units that reach this outcome fall in" by Bayes inversion of a supplied
//! aligned observational law. The result is associational: it ranks no action
//! (`ranks_actions` is `false`), is not an intervention effect and carries no
//! interval. [`verify_observational`] re-derives a stored result from the law
//! and the query. The law is an input; new data means a new law and a new
//! result.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{ExternalRefusal, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::cohort_decision::CohortDecisionSource;
use antecedent_io::distribution_artifact::DistributionArtifact;
use antecedent_model::compose::MechanismFamily;

pub use super::design_exports::design_crate::decision_transported_source::{
    TransportDeclaration, TransportReceipt, TransportedRefusal, TransportedResponse,
    TransportedRoute, TransportedValue,
};
pub use super::design_exports::design_crate::inverse_forward_source::{
    ComposedActionResponse, ComposedFamily, ComposedResponse, FORWARD_ORIGIN_VERSION,
    ForwardOrigin, ForwardRepresentation, ForwardSourceKind, ForwardSourceRefusal, InverseDemand,
    SourcedInverseResult, SupportedForwardSource, forward_claim_digest, query_needs_law,
};
pub use super::design_exports::design_crate::inverse_observational_scenarios::{
    OBSERVATIONAL_SCENARIO_SCOPE_NOTE, OBSERVATIONAL_SCENARIO_VERSION, ObservationalScenarioError,
    ObservationalScenarioQuery, ObservationalScenarioResult, OutcomeEvent, ScenarioCell,
    ScenarioCondition, ScenarioReport,
};
pub use antecedent_contract::provider_transport::TransportedInputPolicy;
use antecedent_design::inverse_forward_source::{
    cohort_forward_source, composed_forward_source, composed_forward_source_accepting,
    evaluate_inverse_on_source, seal_on_source, seal_per_action_on_source,
    transported_forward_source,
};
use antecedent_design::inverse_observational_scenarios::{
    evaluate_observational_scenarios, verify_observational_scenarios,
};

use super::inverse_query::{InverseQuery, InverseQueryArtifact};
use super::mechanism_composition::{
    CompositionQueryWire, MechanismCompositionRefusal, PreparedMechanismComposition,
    consume_mechanism_composition_artifact,
};
use crate::analysis::supplied_identity::{Canonical, Declaration, Wire};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use crate::support::DeferredPublications;

const SUPPORT_NOT_EARNED: &str =
    antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED;

/// One action's composition query and how its outcome is coded.
#[derive(Clone, Debug, PartialEq)]
pub struct ComposedActionQuery {
    /// The declared action this query answers.
    pub action_id: String,
    /// The coordinate the action's utility reads (the interventional mean of
    /// the outcome, or the contrast).
    pub coordinate: ScientificQuantity,
    /// The composition query: a Gaussian intervention law or contrast for a
    /// linear-Gaussian composition, a finite intervention distribution for a
    /// finite-table composition.
    pub query: CompositionQueryWire,
    /// Numeric value of each outcome level, for a finite distribution only.
    pub level_values: Vec<(String, f64)>,
}

/// The queries of a forward source, each action's every field in order.
struct ActionsIdentity<'a>(&'a [ComposedActionQuery]);

impl Canonical for ActionsIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        out.word(self.0.len() as u64);
        for action in self.0 {
            out.text(&action.action_id);
            action.coordinate.encode(out);
            Wire(&action.query).encode(out);
            out.word(action.level_values.len() as u64);
            for (level, value) in &action.level_values {
                out.text(level).real(*value);
            }
        }
    }
}

/// The question of a composed forward source: the declared mechanisms, the action queries,
/// the transport receipt and what the consumer accepts of a transported claim.
fn forward_source_question(
    declared: &[&str],
    actions: &[ComposedActionQuery],
    transport: Option<&TransportReceipt>,
    accept: TransportedInputPolicy,
) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.composed_forward_source.v2");
    d.field("declared_mechanisms", declared)
        .field("actions", &ActionsIdentity(actions))
        .field("transport", &transport.map(Wire))
        .field(
            "accept",
            match accept {
                TransportedInputPolicy::NativeTargetOnly => "native_target_only",
                TransportedInputPolicy::AcceptsTransported => "accepts_transported",
            },
        );
    d.finish()
}

/// A composition refusal read as a replay mismatch: the artifact exported a
/// moment ago did not consume to the same premises, so the origin is not the
/// one the composition computed.
fn replay_refusal(error: &MechanismCompositionRefusal) -> ForwardSourceRefusal {
    let detail = error
        .details()
        .first()
        .copied()
        .unwrap_or(antecedent_core::reason_details::mechanism_composition::ARTIFACT_INVALID);
    ForwardSourceRefusal::Artifact {
        code: error.code(),
        text: format!("{detail}: the composition's exported query did not replay to its premises"),
    }
}

/// Re-type an export failure the artifact layer reports only as replay text.
///
/// A query outside the composition's family or naming a variable it does not
/// have is an unsupported request, and a failed solve is a numerical failure;
/// neither is an invalid artifact. Coherence findings and every other typed
/// refusal pass through unchanged.
fn retype_export_refusal(
    refusal: MechanismCompositionRefusal,
    action: &str,
) -> MechanismCompositionRefusal {
    let [only] = refusal.refusals.as_slice() else {
        return refusal;
    };
    if only.detail != antecedent_core::reason_details::mechanism_composition::ARTIFACT_INVALID {
        return refusal;
    }
    let text = only.offending.clone().unwrap_or_default();
    if let Some(message) = text.strip_prefix("replay failed: unsupported: ") {
        return MechanismCompositionRefusal {
            refusals: vec![
                ExternalRefusal::new(
                    antecedent_core::reason_code!("route_not_supported"),
                    "compose",
                    antecedent_core::reason_details::mechanism_composition::REQUEST_UNSUPPORTED,
                )
                .with_offending(format!("action `{action}`: {message}"))
                .with_remedy(
                    "declare the action's query in the composition's own family (a mean \
                     contrast or intervention law for linear-Gaussian mechanisms, a finite \
                     intervention distribution for tabular ones) over variables the \
                     composition has",
                ),
            ],
        };
    }
    if let Some(message) = text.strip_prefix("replay failed: numerical error: ") {
        return MechanismCompositionRefusal {
            refusals: vec![
                ExternalRefusal::new(
                    antecedent_core::reason_code!("invalid_argument"),
                    "compose",
                    antecedent_core::reason_details::mechanism_composition::NUMERICAL_FAILURE,
                )
                .with_offending(format!("action `{action}`: {message}"))
                .with_remedy("the composition's numbers could not be solved for this query"),
            ],
        };
    }
    refusal
}

/// Why a composed forward source was refused, with the composition's own
/// typed refusal kept intact.
///
/// A composition that cannot answer an action's query (a mean contrast
/// without a declared joint law, a time-varying mechanism, an unsupported
/// family, a finite query of a Gaussian composition) refuses with its own
/// registered code, namespaced detail, offending subject and remedy. That
/// refusal is carried here unchanged under
/// [`ComposedSourceRefusal::Composition`]; the forward-source refusals
/// (coding, family, transport receipt, replay mismatch) stay under
/// [`ComposedSourceRefusal::Source`]. Only a replay that does not reproduce the
/// exported premises reads as an invalid origin.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ComposedSourceRefusal {
    /// The exact composed forward source has not earned current scientific support.
    NotSupported(antecedent_core::NotSupported),
    /// The composition refused one action's query.
    Composition {
        /// The action whose query was refused.
        action_id: String,
        /// The composition's refusal, every defect in checker order.
        refusal: MechanismCompositionRefusal,
    },
    /// The forward-source adapter refused.
    Source(ForwardSourceRefusal),
}

impl ComposedSourceRefusal {
    /// Registered reason code of the refusal.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::NotSupported(refusal) => refusal.code(),
            Self::Composition { refusal, .. } => refusal.code(),
            Self::Source(source) => source.code(),
        }
    }

    /// Namespaced detail of the first refusal.
    #[must_use]
    pub fn detail(&self) -> String {
        match self {
            Self::NotSupported(_) => SUPPORT_NOT_EARNED.to_owned(),
            Self::Composition { refusal, .. } => refusal.refusals.first().map_or_else(
                || {
                    antecedent_core::reason_details::mechanism_composition::ARTIFACT_INVALID
                        .to_owned()
                },
                |r| r.detail.clone(),
            ),
            Self::Source(source) => source.detail(),
        }
    }

    /// Every structured refusal, in checker order. A source refusal is one.
    #[must_use]
    pub fn refusals(&self) -> Vec<ExternalRefusal> {
        match self {
            Self::NotSupported(_) => vec![self.to_refusal()],
            Self::Composition { refusal, .. } => refusal.refusals.clone(),
            Self::Source(source) => vec![source.to_refusal()],
        }
    }

    /// The first structured refusal, with its stated remedy where the route
    /// has one.
    #[must_use]
    pub fn to_refusal(&self) -> ExternalRefusal {
        match self {
            Self::NotSupported(refusal) => {
                ExternalRefusal::new(refusal.code(), "inverse_forward_source", SUPPORT_NOT_EARNED)
                    .with_offending(refusal.to_string())
            }
            Self::Composition { refusal, .. } => {
                refusal.refusals.first().cloned().unwrap_or_else(|| {
                    ExternalRefusal::new(
                        refusal.code(),
                        "inverse_forward_source",
                        antecedent_core::reason_details::mechanism_composition::ARTIFACT_INVALID,
                    )
                })
            }
            Self::Source(source) => source.to_refusal(),
        }
    }

    /// The action whose query was refused, for a composition refusal.
    #[must_use]
    pub fn action_id(&self) -> Option<&str> {
        match self {
            Self::Composition { action_id, .. } => Some(action_id),
            Self::Source(_) | Self::NotSupported(_) => None,
        }
    }

    /// The refusal as the forward-source refusal type: a composition refusal
    /// keeps its code and detail but its structured form is flattened. Use
    /// [`Self::to_refusal`] to keep the offending subject and remedy.
    #[must_use]
    pub fn into_forward_source_refusal(self) -> ForwardSourceRefusal {
        match self {
            Self::NotSupported(refusal) => ForwardSourceRefusal::Artifact {
                code: refusal.code(),
                text: format!("{SUPPORT_NOT_EARNED}: {refusal}"),
            },
            Self::Composition { refusal, .. } => {
                let detail = refusal.details().first().copied().unwrap_or(
                    antecedent_core::reason_details::mechanism_composition::ARTIFACT_INVALID,
                );
                ForwardSourceRefusal::Artifact {
                    code: refusal.code(),
                    text: format!("{detail}: the mechanism composition refused the action's query"),
                }
            }
            Self::Source(source) => source,
        }
    }
}

impl std::fmt::Display for ComposedSourceRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotSupported(refusal) => write!(f, "{refusal}"),
            Self::Composition { action_id, refusal } => {
                write!(f, "action `{action_id}`: {refusal}")
            }
            Self::Source(source) => write!(f, "{source}"),
        }
    }
}

impl std::error::Error for ComposedSourceRefusal {}

impl From<ForwardSourceRefusal> for ComposedSourceRefusal {
    fn from(value: ForwardSourceRefusal) -> Self {
        Self::Source(value)
    }
}

impl PreparedMechanismComposition {
    /// Replay one query per action through the composition artifact and adapt
    /// the results as a supported forward source of an inverse query.
    ///
    /// Each action's query is sealed and consumed again before its result is
    /// read, so the numbers handed to the inverse engine are the replayed ones
    /// and carry the verified premises digest. Mechanisms the analyst declared
    /// rather than estimated are carried into the origin as assumed.
    ///
    /// A composition that admitted mechanisms fitted in another population or
    /// regime is a carried (transported) claim: it needs the `transport`
    /// receipt of that carrying and is read only under `AcceptsTransported`; the
    /// origin then carries the receipt and its support label, never `supported`.
    ///
    /// This is [`Self::inverse_forward_source_typed`] with a composition
    /// refusal flattened into [`ForwardSourceRefusal::Artifact`]: the code and
    /// the first detail survive, the offending subject and remedy do not.
    ///
    /// # Errors
    /// As [`Self::inverse_forward_source_typed`].
    pub fn inverse_forward_source(
        &self,
        actions: &[ComposedActionQuery],
        transport: Option<TransportReceipt>,
        accept: TransportedInputPolicy,
        ctx: &ExecutionContext,
    ) -> Result<SupportedForwardSource, ForwardSourceRefusal> {
        self.inverse_forward_source_typed(actions, transport, accept, ctx)
            .map_err(ComposedSourceRefusal::into_forward_source_refusal)
    }

    /// As [`Self::inverse_forward_source`], keeping the composition's own typed
    /// refusal (registered code, namespaced detail, offending subject, expected
    /// and supplied semantics, remedy) when it refuses an action's query.
    ///
    /// # Errors
    /// [`ComposedSourceRefusal::NotSupported`] if the exact forward source lacks standing.
    /// [`ComposedSourceRefusal::Composition`] when the composition refuses an
    /// action's query (a mean contrast without a declared joint law, a family
    /// the composition does not execute, a query of another family, a
    /// cancellation). [`ComposedSourceRefusal::Source`] for a replay that does
    /// not reproduce the exported premises (an invalid origin) and for every
    /// refusal of [`composed_forward_source_accepting`]: no action, a repeated
    /// action or coordinate, a mean addressed by an outcome-law coordinate, a
    /// finite outcome whose levels are not coded exactly once, an admitted
    /// composition without its transport receipt, a transported claim under
    /// `NativeTargetOnly`.
    pub fn inverse_forward_source_typed(
        &self,
        actions: &[ComposedActionQuery],
        transport: Option<TransportReceipt>,
        accept: TransportedInputPolicy,
        ctx: &ExecutionContext,
    ) -> Result<SupportedForwardSource, ComposedSourceRefusal> {
        if transport.is_none() && !self.admitted_variables().is_empty() {
            return Err(ComposedSourceRefusal::Source(ForwardSourceRefusal::ComposedInvalid(
                "a composition with mechanisms admitted from another context carries the \
                 transport receipt of that carrying",
            )));
        }
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::ComposedForwardSource,
            "antecedent.inverse_sources.PreparedMechanismComposition.inverse_forward_source_typed",
            forward_source_question(
                &self.declared_mechanisms(),
                actions,
                transport.as_ref(),
                accept,
            ),
        )
        .map_err(ComposedSourceRefusal::NotSupported)?;
        let family = if self.family() == MechanismFamily::LinearGaussian {
            ComposedFamily::LinearGaussian
        } else {
            ComposedFamily::Tabular
        };
        let mut responses = Vec::with_capacity(actions.len());
        for action in actions {
            let (export, _) =
                DeferredPublications::capture(|| self.export(action.query.clone(), &scoped));
            let export = export.map_err(|refusal| ComposedSourceRefusal::Composition {
                action_id: action.action_id.clone(),
                refusal: retype_export_refusal(refusal, &action.action_id),
            })?;
            let consumed = consume_mechanism_composition_artifact(
                &export.bytes,
                Some(&export.premises_digest),
                &scoped,
            )
            .map_err(|e| ComposedSourceRefusal::Source(replay_refusal(&e)))?;
            responses.push(ComposedActionResponse {
                action_id: action.action_id.clone(),
                coordinate: action.coordinate.clone(),
                premises_digest: consumed.premises_digest,
                query: action.query.clone(),
                result: consumed.result,
                level_values: action.level_values.clone(),
            });
        }
        let response = ComposedResponse {
            family,
            assumed_mechanisms: self.declared_mechanisms().into_iter().map(str::to_owned).collect(),
            transport,
            actions: responses,
        };
        publication.finish(
            composed_forward_source_accepting(&response, accept)
                .map_err(ComposedSourceRefusal::Source),
        )
    }
}

/// A cohort-mean contrast as a forward source.
///
/// # Errors
/// [`ForwardSourceRefusal::TransportedNotAccepted`] for a cohort under a
/// declared covariate shift offered under `NativeTargetOnly`, and every refusal
/// of [`transported_source`] for one accepted.
pub fn cohort_source(
    source: &CohortDecisionSource,
    accept: TransportedInputPolicy,
) -> Result<SupportedForwardSource, ForwardSourceRefusal> {
    cohort_forward_source(source, accept)
}

/// A transported response as a forward source.
///
/// # Errors
/// [`ForwardSourceRefusal::TransportedNotAccepted`] under `NativeTargetOnly`.
pub fn transported_source(
    response: &TransportedResponse,
    accept: TransportedInputPolicy,
) -> Result<SupportedForwardSource, ForwardSourceRefusal> {
    transported_forward_source(response, accept)
}

/// A composed-mechanism response (already replayed) as a forward source.
///
/// # Errors
/// As [`composed_forward_source`].
pub fn composed_source(
    response: &ComposedResponse,
) -> Result<SupportedForwardSource, ForwardSourceRefusal> {
    composed_forward_source(response)
}

/// Evaluate an inverse query on a supported source; the result carries the
/// source's origin.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note names.
///
/// # Errors
/// An interval region (refused for every source), a quantile, probability,
/// nonlinear utility or outcome-law input on a point, and any engine refusal.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled inverse route of the source's kind (input_decision_programs::compile_inverse_on_source), which calls this kernel function with the same inputs"
)]
pub fn evaluate(
    query: &InverseQuery,
    source: &SupportedForwardSource,
    demand: InverseDemand,
) -> Result<SourcedInverseResult, ForwardSourceRefusal> {
    evaluate_inverse_on_source(query, source, demand)
}

/// Evaluate and seal a query on a source with one claim for every action,
/// binding the origin into the artifact.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note names.
///
/// # Errors
/// [`ForwardSourceRefusal::PerActionNotSealable`] for a source that answers each
/// action separately (use [`seal_per_action`]), and every refusal of [`evaluate`].
#[deprecated(
    since = "3.1.0",
    note = "use the compiled inverse route of the source's kind (input_decision_programs::compile_inverse_on_source), which calls this kernel function with the same inputs"
)]
pub fn seal(
    query: InverseQuery,
    source: &SupportedForwardSource,
    demand: InverseDemand,
) -> Result<InverseQueryArtifact, ForwardSourceRefusal> {
    seal_on_source(query, source, demand)
}

/// Evaluate and seal one single-action artifact per answered action.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note names.
///
/// # Errors
/// As [`seal`], for a source that answers each action separately.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled inverse route of the source's kind (input_decision_programs::compile_inverse_on_source), which calls this kernel function with the same inputs"
)]
pub fn seal_per_action(
    query: &InverseQuery,
    source: &SupportedForwardSource,
    demand: InverseDemand,
) -> Result<Vec<(String, InverseQueryArtifact)>, ForwardSourceRefusal> {
    seal_per_action_on_source(query, source, demand)
}

/// What an inspection of a forward source shows.
#[derive(Clone, Debug, PartialEq)]
pub struct ForwardSourceInspection {
    /// `composed_mechanism`, `cohort_contrast` or `transported_response`.
    pub kind: &'static str,
    /// `point_only` or `law`.
    pub representation: &'static str,
    /// Support label of the claim.
    pub support: String,
    /// Always `uncertainty_representation_insufficient`: no source supplies an interval region.
    pub interval_region: &'static str,
    /// Whether the claim was carried from another population.
    pub transported: bool,
    /// Populations the claim was learned in, for a transported claim.
    pub source_populations: Vec<String>,
    /// Population the claim was carried to, for a transported claim.
    pub target_population: Option<String>,
    /// Mechanisms the analyst wrote down rather than estimated.
    pub assumed_mechanisms: Vec<String>,
    /// Digest of the claim handed to the engine.
    pub claim_digest: String,
}

/// Plain-data summary of a source's origin.
#[must_use]
pub fn inspect_origin(origin: &ForwardOrigin) -> ForwardSourceInspection {
    ForwardSourceInspection {
        kind: origin.kind.as_str(),
        representation: origin.representation.as_str(),
        support: origin.support.clone(),
        interval_region: "uncertainty_representation_insufficient",
        transported: origin.transport.is_some(),
        source_populations: origin
            .transport
            .as_ref()
            .map(|t| t.source_populations.clone())
            .unwrap_or_default(),
        target_population: origin.transport.as_ref().map(|t| t.target_population.clone()),
        assumed_mechanisms: origin.assumed_mechanisms.clone(),
        claim_digest: origin.claim_digest.clone(),
    }
}

/// Answer an observational-scenario question on an aligned observational law.
///
/// The result is associational: it ranks no action and is not an intervention
/// effect.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note names.
///
/// # Errors
/// An empty, repeated or oversized scenario list, a non-finite threshold, a
/// scenario that conditions on the outcome, a missing or masked coordinate,
/// non-joint alignment, a law that is not observational, a non-finite draw and
/// an event with no mass.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled ObservationalScenarioInverse route (input_decision_programs::compile_observational_scenarios), which calls this kernel function with the same inputs"
)]
pub fn evaluate_observational(
    query: &ObservationalScenarioQuery,
    law: &DistributionArtifact,
) -> Result<ObservationalScenarioResult, ObservationalScenarioError> {
    evaluate_observational_scenarios(query, law)
}

/// Re-derive a stored observational-scenario result from its law and query.
///
/// # Errors
/// Every refusal of [`evaluate_observational`] and
/// [`ObservationalScenarioError::ResultMismatch`] when any stored value differs.
pub fn verify_observational(
    result: &ObservationalScenarioResult,
    query: &ObservationalScenarioQuery,
    law: &DistributionArtifact,
) -> Result<(), ObservationalScenarioError> {
    verify_observational_scenarios(result, query, law)
}

/// What an inspection of an observational-scenario result shows.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservationalScenarioInspection {
    /// Always `associational`.
    pub standing: &'static str,
    /// Always `false`.
    pub ranks_actions: bool,
    /// Always `false`.
    pub is_intervention_effect: bool,
    /// `P(E)`.
    pub event_mass: f64,
    /// Mass of the event no declared scenario explains.
    pub uncovered_event_mass: f64,
    /// Whether the arithmetic is exact (no Monte-Carlo error is claimed
    /// otherwise).
    pub exact: bool,
    /// `(scenario, P(E | S), P(S | E))` in declaration order.
    pub scenarios: Vec<(String, Option<f64>, f64)>,
    /// The scope note the result carries.
    pub scope_note: &'static str,
}

/// Plain-data summary of an observational-scenario result.
#[must_use]
pub fn inspect_observational(
    result: &ObservationalScenarioResult,
) -> ObservationalScenarioInspection {
    ObservationalScenarioInspection {
        standing: "associational",
        ranks_actions: result.ranks_actions,
        is_intervention_effect: result.is_intervention_effect,
        event_mass: result.event_mass,
        uncovered_event_mass: result.uncovered_event_mass,
        exact: result.exact,
        scenarios: result
            .scenarios
            .iter()
            .map(|s| (s.id.clone(), s.event_given_scenario, s.scenario_given_event))
            .collect(),
        scope_note: result.scope_note,
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn action(value: f64, level: f64) -> ComposedActionQuery {
        ComposedActionQuery {
            action_id: "a".into(),
            coordinate: ScientificQuantity {
                variable_id: "y".into(),
                variable_name: "y".into(),
                role: antecedent_contract::QuantityRole::Outcome,
                units: "units".into(),
                population_id: "target".into(),
                regime_id: "do(a=1)".into(),
                horizon: 0,
                functional_id: "outcome".into(),
                conditioning: vec![],
                transform_id: "identity".into(),
            },
            query: CompositionQueryWire::GaussianInterventionLaw {
                interventions: vec![("x".into(), value)],
                outcome: "y".into(),
            },
            level_values: vec![("hi".into(), level)],
        }
    }

    #[test]
    fn the_forward_source_question_binds_every_input() {
        let policy = TransportedInputPolicy::NativeTargetOnly;
        let base = forward_source_question(&["m"], &[action(1.0, 1.0)], None, policy);
        assert_eq!(base, forward_source_question(&["m"], &[action(1.0, 1.0)], None, policy));
        assert_ne!(base, forward_source_question(&["n"], &[action(1.0, 1.0)], None, policy));
        assert_ne!(base, forward_source_question(&["m"], &[action(1.5, 1.0)], None, policy));
        assert_ne!(base, forward_source_question(&["m"], &[action(1.0, 2.0)], None, policy));
        assert_ne!(
            base,
            forward_source_question(
                &["m"],
                &[action(1.0, 1.0)],
                None,
                TransportedInputPolicy::AcceptsTransported
            )
        );
    }
    #[test]
    fn fa7_actions_keep_order_and_query_level_associations() {
        type Action<'a> = (&'a str, f64, Vec<(&'a str, f64)>);
        let cases = [
            vec![
                ("a", 1.0_f64, vec![("low", 0.0_f64), ("high", 1.0)]),
                ("b", 2.0, vec![("low", 2.0)]),
            ],
            vec![("b", 2.0, vec![("low", 2.0)]), ("a", 1.0, vec![("low", 0.0), ("high", 1.0)])],
            vec![("a", 2.0, vec![("low", 0.0), ("high", 1.0)]), ("b", 1.0, vec![("low", 2.0)])],
            vec![("a", 1.0, vec![("high", 1.0), ("low", 0.0)]), ("b", 2.0, vec![("low", 2.0)])],
            vec![("a", 1.0, vec![("low", 1.0), ("high", 0.0)]), ("b", 2.0, vec![("low", 2.0)])],
            vec![("a", 1.0, vec![("low", 0.0), ("low", 0.0)]), ("b", 2.0, vec![("low", 2.0)])],
        ];
        let key = |rows: &Vec<Action<'_>>| {
            rows.iter()
                .map(|(id, value, levels)| {
                    (
                        (*id).to_owned(),
                        value.to_bits(),
                        levels
                            .iter()
                            .map(|(name, n)| ((*name).to_owned(), n.to_bits()))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let digest = |rows: &Vec<Action<'_>>| {
            let actions = rows
                .iter()
                .map(|(id, value, levels)| {
                    let mut a = action(*value, 0.0);
                    a.action_id = (*id).into();
                    a.level_values = levels.iter().map(|(name, n)| ((*name).into(), *n)).collect();
                    a
                })
                .collect::<Vec<_>>();
            forward_source_question(
                &["m"],
                &actions,
                None,
                TransportedInputPolicy::NativeTargetOnly,
            )
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }
    }
}
