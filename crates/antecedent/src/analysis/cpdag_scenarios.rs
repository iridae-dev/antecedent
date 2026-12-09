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
use crate::analysis::supplied_terminal::{enter_family, rendered_question};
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
    CpdagCompletionArtifactWire, CpdagConsumeLimits, CpdagScenarioPremises,
};
use antecedent_io::scenario_covariance_artifact::{
    CovarianceSpec, ScenarioCovarianceArtifactWire, ScenarioCovarianceConsumeLimits,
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
        let (_, publication) = enter_family(
            ctx,
            ProgramCell::DeclaredScenarioCovariance,
            "StudyBuilder::scenario_shared_covariance",
            rendered_question("antecedent.transport.scenario_covariance.v1", &[spec]),
        )
        .map_err(publication_refusal)?;
        publication.finish(spec.compute_kernel(ctx))
    }
}

impl PreparedCpdagCompletionScenarios {
    /// Evaluate every compiled completion and report all of them.
    ///
    /// # Errors
    /// A numerical failure or cancellation.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<CpdagScenarioReport, IoError> {
        let (_, publication) = enter_family(
            ctx,
            ProgramCell::CpdagCompletionEstimate,
            "PreparedCpdagCompletionScenarios::estimate",
            rendered_question("antecedent.transport.cpdag_completion.v1", &[self]),
        )
        .map_err(publication_refusal)?;
        let report = self.inner.evaluate(ctx)?;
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
        CpdagCompletionArtifactWire::checked(&self.premises, &self.inner, report)?.export()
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
    Ok(CpdagCompletionArtifactWire::consume_with_limits(bytes, limits, ctx)?.1)
}

/// Export a covariance with its row table and scenario declarations.
///
/// # Errors
/// The premises do not encode.
pub fn export_scenario_covariance(
    spec: &CovarianceSpec,
    covariance: &ScenarioCovariance,
) -> Result<Vec<u8>, IoError> {
    ScenarioCovarianceArtifactWire::checked(spec, covariance)?.export()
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
    Ok(ScenarioCovarianceArtifactWire::consume_with_limits(bytes, limits, ctx)?.1)
}
