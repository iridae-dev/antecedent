//! DAG completions of a supplied CPDAG as one finite scenario set, and the
//! shared-data covariance of scenario estimates.
//!
//! Preparation enumerates the completions of the CPDAG (fully observed
//! nodes, bounded by the search budget), binds evidence to each completion, decides each through the
//! classical catalog route on one shared budget and compiles each identified one
//! against supplied exact laws; estimation evaluates the retained plans and never
//! re-identifies. The report keeps every completion whatever its status, an
//! unweighted structural envelope over the identified ones, and the identified,
//! unidentified, unevaluated and never-enumerated counts apart, never
//! renormalized. No graph probability is assigned and no inferential statement
//! across completions is supported.
//!
//! [`StudyBuilder::scenario_shared_covariance`] is the separate point-only cell:
//! one joint covariance matrix of per-scenario plug-in estimates from the same
//! complete-row sample, never an interval.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::StudyBuilder;
use crate::analysis::supplied_identity::{Canonical, Declaration, SetOf};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_core::{ExecutionContext, SearchLimits};
use antecedent_estimate::cpdag_scenarios::{CpdagScenarioReport, PreparedCpdagScenarios};
use antecedent_estimate::scenario_covariance::ScenarioCovariance;
use antecedent_expr::{Assignment, ExactEvaluationLimits, ExactTransportData};
use antecedent_identify::ClassicalTransportQuery;
use antecedent_identify::sid::cpdag_completion::{CpdagCompletionInput, CpdagEvidence};
use antecedent_identify::sid::scenarios::ScenarioCoordinate;
use antecedent_io::IoError;
use antecedent_io::cpdag_completion_artifact::{
    CPDAG_COMPLETION_ARTIFACT_FEATURE, CpdagCompletionArtifactWire, CpdagConsumeLimits,
    CpdagScenarioPremises,
};
use antecedent_io::scenario_covariance_artifact::{
    CovarianceSpec, SCENARIO_COVARIANCE_ARTIFACT_FEATURE, ScenarioCovarianceArtifactWire,
    ScenarioCovarianceConsumeLimits,
};
use std::sync::Arc;

#[allow(
    clippy::needless_pass_by_value,
    reason = "Result::map_err passes the owned refusal to this adapter."
)]
fn publication_refusal(error: antecedent_core::support_gate::NotSupported) -> IoError {
    IoError::Refused { code: error.code(), message: error.message().to_owned() }
}

/// A decided, compiled set of CPDAG completions.
#[derive(Clone, Debug)]
pub struct PreparedCpdagCompletionScenarios {
    inner: PreparedCpdagScenarios,
    premises: CpdagScenarioPremises,
}

/// The exact laws, the request and the work limits a completion preparation evaluates.
pub struct CpdagEvaluation {
    /// Supplied exact laws.
    pub data: ExactTransportData,
    /// The assignment each completion is evaluated at.
    pub request: Assignment,
    /// Work limits of the exact evaluation.
    pub limits: ExactEvaluationLimits,
}

/// The identity of one shared-covariance computation: the whole spec.
fn scenario_covariance_question(spec: &CovarianceSpec) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.transport.scenario_covariance.v2");
    declaration.field("spec", &crate::analysis::supplied_identity::Wire(spec));
    declaration.finish()
}

/// A CBOR-encoded wire value, or the marker that it did not encode.
struct Encoded(Result<Vec<u8>, ()>);

impl Encoded {
    fn of<T: serde::Serialize>(value: &T) -> Self {
        Self(antecedent_io::to_cbor(value).map_err(|_| ()))
    }
}

impl Canonical for Encoded {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        match &self.0 {
            Ok(bytes) => {
                out.text("cbor").bytes(bytes);
            }
            Err(()) => crate::analysis::supplied_identity::unencodable(out, "cbor wire value"),
        }
    }
}

/// Every premise of one completion preparation, as plain values: the CPDAG, the coordinate
/// schema, the question, the evidence, the shared budget, the supplied laws, the request and
/// the evaluation limits.
struct CompletionIdentity {
    cpdag: Encoded,
    coordinates: Encoded,
    outcomes: Vec<u32>,
    treatments: Vec<u32>,
    source: String,
    target: String,
    evidence: Encoded,
    search_operations: usize,
    search_depth: usize,
    memory_limit_bytes: Option<u64>,
    laws: Encoded,
    max_support_rows: usize,
    request: Encoded,
    operation_limit: usize,
    depth_limit: usize,
}

impl CompletionIdentity {
    fn of(premises: &CpdagScenarioPremises) -> Self {
        use antecedent_io::cpdag_completion_artifact::{CpdagEvidenceWire, CpdagWire};
        use antecedent_io::transport_scenario_artifact::ScenarioCoordinateWire;
        let coordinates = super::transport_common::ordered_coordinates(
            premises.coordinates.iter().map(ScenarioCoordinateWire::from_coordinate).collect(),
        );
        let mut evidence = CpdagEvidenceWire::from_evidence(&premises.evidence);
        // Preparation refuses evidence that binds one completion twice, so the key is unique.
        let bindings = antecedent_core::canonical_order::by_unique_key(
            std::mem::take(&mut evidence.bindings),
            |binding| binding.completion.clone(),
        );
        Self {
            cpdag: match CpdagWire::from_cpdag(&premises.input.cpdag) {
                Ok(wire) => Encoded::of(&wire),
                Err(_) => Encoded(Err(())),
            },
            coordinates: Encoded::of(&coordinates),
            outcomes: premises.query.outcomes.iter().map(|v| v.raw()).collect(),
            treatments: premises.query.treatments.iter().map(|v| v.raw()).collect(),
            source: premises.query.source.to_string(),
            target: premises.query.target.to_string(),
            evidence: match bindings {
                Ok(bindings) => {
                    evidence.bindings = bindings;
                    Encoded::of(&evidence)
                }
                Err(_) => Encoded(Err(())),
            },
            search_operations: premises.budget.operations,
            search_depth: premises.budget.depth,
            memory_limit_bytes: premises.memory_limit_bytes,
            laws: match super::transport_common::law_wires(&premises.data) {
                Ok(laws) => Encoded::of(&laws),
                Err(_) => Encoded(Err(())),
            },
            max_support_rows: premises.data.max_support_rows(),
            request: Encoded::of(&super::transport_common::assignments(&premises.request)),
            operation_limit: premises.evaluation.operations,
            depth_limit: premises.evaluation.depth,
        }
    }
}

impl Canonical for CompletionIdentity {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        self.cpdag.encode(out);
        self.coordinates.encode(out);
        SetOf(&self.outcomes).encode(out);
        SetOf(&self.treatments).encode(out);
        self.source.encode(out);
        self.target.encode(out);
        self.evidence.encode(out);
        self.search_operations.encode(out);
        self.search_depth.encode(out);
        self.memory_limit_bytes.encode(out);
        self.laws.encode(out);
        self.max_support_rows.encode(out);
        self.request.encode(out);
        self.operation_limit.encode(out);
        self.depth_limit.encode(out);
    }
}

/// The identity of one completion-scenario estimate.
fn completion_question(identity: &CompletionIdentity) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.transport.cpdag_completion.v2");
    declaration.field("premises", identity);
    declaration.finish()
}

impl StudyBuilder {
    /// Enumerate every DAG completion of `input`, bind `evidence` to each, decide
    /// each once on the shared `budget` and compile each identified completion
    /// against supplied exact laws.
    ///
    /// # Errors
    /// `route_not_supported` / `cpdag_scenarios.selection_or_latent`; `invalid_argument` /
    /// `cpdag_scenarios.not_a_cpdag`, `cpdag_scenarios.evidence_identity_mismatch`;
    /// `schema_mismatch` for a catalog, law or request outside the shared
    /// coordinate schema; invalid query, catalog or laws; or a request that fails
    /// for every completion. A budget or cancellation stop is not an error: it
    /// comes back in the report's receipt.
    pub fn cpdag_completion_scenarios(
        input: CpdagCompletionInput,
        coordinates: Arc<[ScenarioCoordinate]>,
        query: ClassicalTransportQuery,
        evidence: CpdagEvidence,
        budget: SearchLimits,
        evaluation: CpdagEvaluation,
        ctx: &ExecutionContext,
    ) -> Result<PreparedCpdagCompletionScenarios, IoError> {
        let CpdagEvaluation { data, request, limits } = evaluation;
        let premises = CpdagScenarioPremises {
            input,
            coordinates,
            query,
            evidence,
            budget,
            memory_limit_bytes: ctx.memory_limit_bytes(),
            data,
            request,
            evaluation: limits,
        };
        let inner = premises.prepare(ctx)?;
        Ok(PreparedCpdagCompletionScenarios { inner, premises })
    }

    /// The joint sampling covariance of the declared scenario estimates over one
    /// shared row table: point only, never an interval.
    ///
    /// # Errors
    /// `route_not_supported` / `scenario_covariance.unknown_dependence` for a
    /// different snapshot, unit list or undeclared dependence; the other
    /// `scenario_covariance.*` refusals of the estimators.
    pub fn scenario_shared_covariance(
        spec: &CovarianceSpec,
        ctx: &ExecutionContext,
    ) -> Result<ScenarioCovariance, IoError> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::DeclaredScenarioCovariance,
            "StudyBuilder::scenario_shared_covariance",
            scenario_covariance_question(spec),
        )
        .map_err(publication_refusal)?;
        publication.finish(spec.compute_kernel(&scoped))
    }
}

impl PreparedCpdagCompletionScenarios {
    /// Evaluate every compiled completion and report all of them.
    ///
    /// # Errors
    /// A numerical failure or cancellation.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<CpdagScenarioReport, IoError> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::CpdagCompletionEstimate,
            "PreparedCpdagCompletionScenarios::estimate",
            completion_question(&CompletionIdentity::of(&self.premises)),
        )
        .map_err(publication_refusal)?;
        let report = self.inner.evaluate(&scoped)?;
        if report.receipt.is_none() {
            publication.returned();
        }
        Ok(report)
    }

    /// The decided completions and compiled plans.
    #[must_use]
    pub const fn prepared(&self) -> &PreparedCpdagScenarios {
        &self.inner
    }

    /// The premises the completions were decided under.
    #[must_use]
    pub const fn premises(&self) -> &CpdagScenarioPremises {
        &self.premises
    }

    /// Export a report with every premise needed for independent replay. A report
    /// truncated by an operation, depth or memory bound exports with its recorded
    /// limits; one truncated by cancellation does not.
    ///
    /// # Errors
    /// The premises do not encode, or the report was truncated by cancellation.
    pub fn export(&self, report: &CpdagScenarioReport) -> Result<Vec<u8>, IoError> {
        let family =
            CpdagCompletionArtifactWire::checked(&self.premises, &self.inner, report)?.export()?;
        super::family_container::seal_io(CPDAG_COMPLETION_ARTIFACT_FEATURE, &family)
    }
}

/// Independently replay a completion artifact and return the recomputed report.
///
/// # Errors
/// Any limit, digest, reconstruction or report mismatch.
pub fn consume_cpdag_scenarios_artifact(
    bytes: &[u8],
    limits: CpdagConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<CpdagScenarioReport, IoError> {
    let family = super::family_container::unseal_io(bytes, CPDAG_COMPLETION_ARTIFACT_FEATURE)?;
    Ok(CpdagCompletionArtifactWire::consume_with_limits(&family, limits, ctx)?.1)
}

/// Export a covariance with its row table and scenario declarations.
///
/// # Errors
/// The premises do not encode.
pub fn export_scenario_covariance(
    spec: &CovarianceSpec,
    covariance: &ScenarioCovariance,
) -> Result<Vec<u8>, IoError> {
    let family = ScenarioCovarianceArtifactWire::checked(spec, covariance)?.export()?;
    super::family_container::seal_io(SCENARIO_COVARIANCE_ARTIFACT_FEATURE, &family)
}

/// Independently recompute an exported covariance and return it.
///
/// # Errors
/// Any limit, digest, reconstruction or result mismatch, or a scenario declared
/// on a different snapshot (`scenario_covariance.unknown_dependence`).
pub fn consume_scenario_covariance_artifact(
    bytes: &[u8],
    limits: ScenarioCovarianceConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<ScenarioCovariance, IoError> {
    let family = super::family_container::unseal_io(bytes, SCENARIO_COVARIANCE_ARTIFACT_FEATURE)?;
    Ok(ScenarioCovarianceArtifactWire::consume_with_limits(&family, limits, ctx)?.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(operations: usize) -> CompletionIdentity {
        CompletionIdentity {
            cpdag: Encoded(Ok(vec![1])),
            coordinates: Encoded(Ok(vec![2])),
            outcomes: vec![2],
            treatments: vec![0],
            source: "source".into(),
            target: "target".into(),
            evidence: Encoded(Ok(vec![3])),
            search_operations: operations,
            search_depth: 4,
            memory_limit_bytes: None,
            laws: Encoded(Ok(vec![4])),
            max_support_rows: 100,
            request: Encoded(Ok(vec![5])),
            operation_limit: 1000,
            depth_limit: 8,
        }
    }

    #[test]
    fn the_completion_question_is_deterministic_and_binds_the_premises() {
        let base = completion_question(&identity(500));
        assert_eq!(base, completion_question(&identity(500)));
        assert_ne!(base, completion_question(&identity(501)));
        let mut changed = identity(500);
        changed.cpdag = Encoded(Ok(vec![9]));
        assert_ne!(base, completion_question(&changed));
        let mut changed = identity(500);
        changed.laws = Encoded(Ok(vec![9]));
        assert_ne!(base, completion_question(&changed));
        let mut changed = identity(500);
        changed.treatments = vec![1];
        assert_ne!(base, completion_question(&changed));
        let mut changed = identity(500);
        changed.memory_limit_bytes = Some(1 << 20);
        assert_ne!(base, completion_question(&changed));
        let mut reordered = identity(500);
        reordered.outcomes = vec![2, 2];
        assert_eq!(base, completion_question(&reordered));
    }
}
