//! Prepared exact binary observation recovery: graph-supported
//! recovery, not MAR/IPCW.
//!
//! Preparation decides once (class check, checked recovery formula or verified
//! nonrecoverability witness, and the downstream effect by ordinary target ID,
//! all under one budget) and validates the named observed pattern law.
//! Estimation evaluates the retained derivation and never decides again. Refresh
//! replaces the observed law only for the snapshot the frozen catalog binds.
//! The route is point-only: exact laws carry no sampling uncertainty.
use super::StudyBuilder;
use antecedent_core::{EvidenceCatalog, ExecutionContext};
use antecedent_estimate::{RecoveredLaw, evaluate_exact_recovery, evaluate_recovered_effect};
use antecedent_expr::{Assignment, ExactDiscreteLaw, ExactDistribution, ExactEvaluationLimits};
use antecedent_graph::Admg;
use antecedent_identify::recovery::m_graph_signature;
use antecedent_identify::{
    ObservationRecoveryQuery, RecoveredEffectQuery, RecoveryDecision, RecoveryDerivation,
    RecoveryDetail, RecoveryError, RecoveryLimits, decide_observation_recovery,
};
use antecedent_io::IoError;
use antecedent_io::recovery_artifact::{
    RecoveredEffectWire, RecoveryArtifactInput, RecoveryArtifactWire, RecoveryConsumeLimits,
    recovery_io_error,
};

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "observation-recovery";

/// A prepared recovery: frozen derivation, catalog, observed law and requests.
#[derive(Clone, Debug)]
pub struct PreparedObservationRecovery {
    graph: Admg,
    catalog: EvidenceCatalog,
    effect: Option<RecoveredEffectQuery>,
    derivation: RecoveryDerivation,
    observed: ExactDiscreteLaw,
    requests: Vec<Assignment>,
    limits: ExactEvaluationLimits,
}

/// One execution: the recovered law and the effect point of every request.
#[derive(Clone, Debug)]
pub struct ObservationRecoveryResult {
    recovered: RecoveredLaw,
    effects: Vec<ExactDistribution>,
}

/// The identity of one recovery estimate: every effect request in order (each assignment by its
/// variables and values) and the evaluation limits.
fn estimate_question(requests: &[Assignment], limits: ExactEvaluationLimits) -> [u8; 32] {
    use crate::analysis::supplied_identity::{Canonical, Declaration};
    use antecedent_core::CanonicalEncode;

    struct Requests<'a>(&'a [Assignment]);

    impl Canonical for Requests<'_> {
        fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
            out.ordered_items(self.0, |out, request| {
                out.ordered_items(request.entries(), |out, (variable, value)| {
                    CanonicalEncode::encode(variable, out);
                    CanonicalEncode::encode(value, out);
                });
            });
        }
    }

    let mut d = Declaration::new("antecedent.observation_recovery.estimate.v2");
    d.field("requests", &Requests(requests))
        .field("operations", &limits.operations)
        .field("depth", &limits.depth);
    d.finish()
}

impl ObservationRecoveryResult {
    /// The recovered full law `P(X(1), O)` with its provenance.
    #[must_use]
    pub const fn recovered(&self) -> &RecoveredLaw {
        &self.recovered
    }

    /// The effect point of every request, in request order.
    #[must_use]
    pub fn effects(&self) -> &[ExactDistribution] {
        &self.effects
    }

    /// Export this result with its derivation, observed law and requests for an
    /// independent consumer.
    ///
    /// # Errors
    /// The premises do not encode.
    pub fn export(&self, prepared: &PreparedObservationRecovery) -> Result<Vec<u8>, IoError> {
        self.export_named(prepared, &[])
    }

    /// [`Self::export`], binding the name of every m-graph node into the verified
    /// identity so a consumer can refuse relabelled names.
    ///
    /// # Errors
    /// As [`Self::export`], or names that do not cover the m-graph.
    pub fn export_named(
        &self,
        prepared: &PreparedObservationRecovery,
        variable_names: &[String],
    ) -> Result<Vec<u8>, IoError> {
        RecoveryArtifactWire::checked(&RecoveryArtifactInput {
            graph: &prepared.graph,
            effect: prepared.effect.as_ref(),
            derivation: &prepared.derivation,
            catalog: &prepared.catalog,
            observed: &prepared.observed,
            recovered: &self.recovered,
            requests: &prepared.requests,
            effects: &self.effects,
            limits: prepared.limits,
            variable_names,
        })?
        .export()
        .and_then(|bytes| crate::analysis::family_container::wrap(FAMILY_KIND, &bytes))
    }
}

/// Independently consume a recovery artifact: re-decide under the stored limits,
/// re-check the formula, recompute the recovered law and every effect point bit
/// for bit, without fetching data.
///
/// # Errors
/// Any reconstruction or replay failure, with the observation-recovery reason code.
pub fn consume_observation_recovery_artifact(
    bytes: &[u8],
    limits: RecoveryConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<ObservationRecoveryResult, IoError> {
    let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
    let consumed = RecoveryArtifactWire::consume_with_limits(bytes, limits, ctx)?;
    Ok(ObservationRecoveryResult { recovered: consumed.recovered, effects: consumed.effects })
}

fn refused(error: &RecoveryError) -> IoError {
    recovery_io_error(error)
}

/// The observed law, the effect requests and the work limits a recovery preparation evaluates.
pub struct RecoveryEvaluation {
    /// The observed joint law the recovered law is checked against.
    pub observed: ExactDiscreteLaw,
    /// Assignments at which the recovered effect is evaluated.
    pub requests: Vec<Assignment>,
    /// Work limits of the exact evaluation.
    pub limits: ExactEvaluationLimits,
}

impl StudyBuilder {
    /// Decide recovery once and prepare exact evaluation of the recovered law and,
    /// when `effect` is given, of its effect at every request.
    ///
    /// # Errors
    /// Any decision refusal (a nonrecoverable decision refuses with
    /// `transport_proven_non_transportable`), requests without an effect, or an
    /// observed law that is not the named one.
    pub fn observation_recovery(
        graph: Admg,
        query: &ObservationRecoveryQuery,
        catalog: EvidenceCatalog,
        effect: Option<RecoveredEffectQuery>,
        decision: RecoveryLimits,
        evaluation: RecoveryEvaluation,
        ctx: &ExecutionContext,
    ) -> Result<PreparedObservationRecovery, IoError> {
        let RecoveryEvaluation { observed, requests, limits } = evaluation;
        let derivation = match decide_observation_recovery(
            &graph,
            query,
            &catalog,
            effect.as_ref(),
            decision,
            ctx,
        )
        .map_err(|e| refused(&e))?
        {
            RecoveryDecision::Recovered(derivation) => *derivation,
            RecoveryDecision::NonRecoverable(witness) => {
                return Err(refused(&RecoveryError::new(
                    RecoveryDetail::NonrecoverableWitness,
                    format!(
                        "self-censoring edge {:?} -> {:?}: a verified witness shows the target is not recoverable for every model Markov to the m-graph",
                        witness.edge.0, witness.edge.1
                    ),
                )));
            }
        };
        PreparedObservationRecovery::from_derivation(
            graph,
            catalog,
            effect,
            derivation,
            RecoveryEvaluation { observed, requests, limits },
            ctx,
        )
    }
}

impl PreparedObservationRecovery {
    /// Prepare from a derivation already decided on `graph`, `catalog` and
    /// `effect` (a surface that holds a decision prepares through this, so the
    /// decision is never repeated). The inputs are checked against the
    /// derivation's record (m-graph signature, observed distribution, effect
    /// query) before the named observed law is validated against it.
    ///
    /// # Errors
    /// Inputs that are not the derivation's, requests without an effect, or an
    /// observed law that is not the named one.
    pub fn from_derivation(
        graph: Admg,
        catalog: EvidenceCatalog,
        effect: Option<RecoveredEffectQuery>,
        derivation: RecoveryDerivation,
        evaluation: RecoveryEvaluation,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        let RecoveryEvaluation { observed, requests, limits } = evaluation;
        let invalid = |message: &str| {
            refused(&RecoveryError::new(RecoveryDetail::InvalidDerivation, message))
        };
        if effect.is_none() && !requests.is_empty() {
            return Err(refused(&RecoveryError::new(
                RecoveryDetail::InvalidQuery,
                "effect requests need a downstream effect query",
            )));
        }
        let record = derivation.record();
        if m_graph_signature(&graph) != record.graph_signature {
            return Err(invalid("the m-graph is not the one the derivation was decided on"));
        }
        if catalog.distribution(derivation.query().observed_regime).as_ref()
            != Some(derivation.observed())
        {
            return Err(invalid("the catalog does not name the derivation's observed law"));
        }
        match (&effect, &record.effect) {
            (None, None) => {}
            (Some(effect), Some(stored)) => {
                let wire = RecoveredEffectWire::from_query(effect)?;
                let mut outcomes = wire.outcomes;
                outcomes.sort_unstable();
                let mut treatments = wire.treatments;
                treatments.sort_unstable();
                if wire.directed != stored.edges
                    || outcomes != stored.outcomes
                    || treatments != stored.treatments
                {
                    return Err(invalid("the effect query is not the derivation's"));
                }
            }
            _ => return Err(invalid("the effect query is not the derivation's")),
        }
        evaluate_exact_recovery(&derivation, &observed, ctx).map_err(|e| refused(&e))?;
        Ok(Self { graph, catalog, effect, derivation, observed, requests, limits })
    }

    /// Evaluate the retained derivation: the recovered law, then every effect
    /// request. Never decides again. Exact laws are point-only.
    ///
    /// # Errors
    /// Cancellation or an evaluation refusal.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<ObservationRecoveryResult, IoError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::ObservationRecoveryEstimate,
            "PreparedObservationRecovery::estimate",
            estimate_question(&self.requests, self.limits),
        )
        .map_err(antecedent_estimate::EstimationError::from)?;
        let recovered = evaluate_exact_recovery(&self.derivation, &self.observed, &scoped)
            .map_err(|e| refused(&e))?;
        let effects = self
            .requests
            .iter()
            .map(|request| {
                evaluate_recovered_effect(
                    &self.derivation,
                    &recovered,
                    request.clone(),
                    self.limits,
                    &scoped,
                )
                .map_err(|e| refused(&e))
            })
            .collect::<Result<Vec<_>, _>>()?;
        publication.finish(Ok(ObservationRecoveryResult { recovered, effects }))
    }

    /// Replace the observed pattern law under the snapshot the frozen catalog
    /// binds; the derivation and requests are unchanged. A law of another
    /// population, regime or snapshot is refused and needs a new preparation.
    ///
    /// # Errors
    /// An observed law outside the frozen contract.
    pub fn refresh(
        &self,
        observed: ExactDiscreteLaw,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        evaluate_exact_recovery(&self.derivation, &observed, ctx).map_err(|e| refused(&e))?;
        Ok(Self { observed, ..self.clone() })
    }

    /// The frozen derivation.
    #[must_use]
    pub const fn derivation(&self) -> &RecoveryDerivation {
        &self.derivation
    }

    /// The retained observed pattern law.
    #[must_use]
    pub const fn observed(&self) -> &ExactDiscreteLaw {
        &self.observed
    }

    /// The retained effect requests.
    #[must_use]
    pub fn requests(&self) -> &[Assignment] {
        &self.requests
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_core::{Value, VariableId};

    fn request(value: f64) -> Assignment {
        Assignment::from_pairs([(VariableId::from_raw(1), Value::f64(value))])
    }

    #[test]
    fn fa7_recovery_request_order() {
        crate::identity_laws::ordered_laws(&[0.1, 0.2, 0.3], |items| {
            let requests = items.iter().map(|&x| request(x)).collect::<Vec<_>>();
            Some(estimate_question(&requests, ExactEvaluationLimits::default()))
        });
    }

    #[test]
    fn the_recovery_question_is_deterministic_and_binds_requests_and_limits() {
        let limits = ExactEvaluationLimits::default();
        let base = estimate_question(&[request(0.5)], limits);
        assert_eq!(base, estimate_question(&[request(0.5)], limits));
        assert_ne!(base, estimate_question(&[request(0.25)], limits));
        let tighter = ExactEvaluationLimits { operations: limits.operations - 1, ..limits };
        assert_ne!(base, estimate_question(&[request(0.5)], tighter));
    }
}
