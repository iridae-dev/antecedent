//! Exhaustive bounded program search over checked response quantities.
//!
//! The causal compiler supplies the response law. This owner checks operational feasibility
//! and delegates every statistical functional to the existing decision engine. Exhaustion
//! certifies the supplied finite set under its retained law, never a continuous or statistical
//! optimum. Failed or unsupported source coordinates refuse a complete certificate.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, DecisionFunctional,
    ProgramObjective, ProgramSearchContract, SourceRepresentation, StructuralPolicy,
};
use crate::decision_eval::{
    ActionLaw, DecisionResult, MeanSource, evaluate_contract_for_program_search,
    evaluate_contract_on_means_for_program_search,
};
use antecedent_contract::ScientificQuantity;
use antecedent_core::execution_attempt::{Operation, OperationGuard};
use antecedent_core::{CanonicalWriter, ExecutionContext, VariableId};
use antecedent_io_core::distribution_artifact::{DistributionArtifact, DistributionCalibration};
use std::collections::HashSet;
use std::sync::Arc;

/// One controllable coordinate, including its schedule offset and physical cost.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgramControl {
    /// Causal variable the compiled program changes.
    pub variable: VariableId,
    /// Offset relative to the program origin; distinct offsets remain distinct controls.
    pub offset: i32,
    /// Inclusive lower bound.
    pub lower: f64,
    /// Inclusive upper bound.
    pub upper: f64,
    /// Nonnegative linear cost per unit of this nonnegative control.
    pub unit_cost: f64,
}
/// Deterministic operational restriction on control values: dot(coefficients, controls) <= bound.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgramRestriction {
    /// Stable restriction identity.
    pub id: String,
    /// One coefficient per control, including each scheduled offset.
    pub coefficients: Vec<f64>,
    /// Inclusive upper bound.
    pub bound: f64,
}
/// Explicit finite search space, not an optimizer over an implied continuous box.
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteProgramDomain {
    /// Controllable variables and schedules.
    pub controls: Vec<ProgramControl>,
    /// Optional total cost bound across all scheduled coordinates.
    pub budget: Option<f64>,
    /// Additional hard operational restrictions.
    pub restrictions: Vec<ProgramRestriction>,
}
/// One candidate and its already compiled response coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgramCandidate {
    /// Stable program identity, also used by the response compiler.
    pub id: String,
    /// One value per scheduled control coordinate.
    pub controls: Vec<f64>,
    /// Response quantities in the search objective's input order.
    pub inputs: Vec<ScientificQuantity>,
}
/// Decision population, horizon, utility units and caller enumeration limit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramSearchScope {
    /// Exact response population identity.
    pub population: String,
    /// Exact response horizon, zero for a static target.
    pub horizon: u32,
    /// Common units of compared utility values.
    pub utility_units: String,
    /// Maximum candidates this consumer accepts. The search quotes the candidates and the
    /// controls against the execution.
    pub max_candidates: usize,
}
/// Input the search consumes, selected against the existing source-demand contract.
#[derive(Clone, Copy)]
pub enum ProgramSearchSource<'a> {
    /// Means permit affine expected utility without simulating a law.
    Means(&'a MeanSource),
    /// One aligned retained law permits its declared functionals and risk constraints.
    Law(&'a DistributionArtifact),
}
/// Typed search refusal; the numerical law cannot turn an invalid search into a result.
#[derive(Debug, thiserror::Error)]
pub enum ProgramSearchError {
    /// Invalid space, candidate, contract, source or statistical functional.
    #[error("program_search: {0}")]
    Invalid(String),
    /// Caller resources refused before output allocation.
    #[error("program_search resource refusal: {0}")]
    Resource(String),
    /// A typed upstream refusal (an estimator, codec or earlier stage) with its cause kept
    /// reachable through [`std::error::Error::source`].
    #[error("program_search: {context}: {source}")]
    Upstream {
        /// What the search was doing when the upstream error arose.
        context: String,
        /// The original typed error.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },
    /// Caller cancellation; no partial result is certified.
    #[error("program search cancelled")]
    Cancelled,
    /// The quoted candidates and controls do not fit the execution. The search was not entered.
    #[error("{summary}")]
    Budget {
        /// The receipt.
        receipt: Box<antecedent_core::SearchReceipt>,
        /// Receipt summary.
        summary: String,
    },
}
impl ProgramSearchError {
    /// Wrap a typed upstream error, keeping it as the error source.
    pub fn upstream(
        context: impl Into<String>,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::Upstream { context: context.into(), source: Box::new(source) }
    }
}
#[cfg(test)]
mod upstream_error_tests {
    use super::ProgramSearchError;
    use std::error::Error;

    #[test]
    fn an_upstream_error_keeps_its_typed_cause_reachable() {
        let cause = "x".parse::<u32>().unwrap_err();
        let error = ProgramSearchError::upstream("raw-dose feature index", cause.clone());
        assert!(error.to_string().contains("raw-dose feature index"));
        assert!(error.to_string().contains(&cause.to_string()));
        let source = error.source().expect("source is retained");
        assert_eq!(source.to_string(), cause.to_string());
    }
}
fn invalid(error: impl std::fmt::Debug) -> ProgramSearchError {
    ProgramSearchError::Invalid(format!("{error:?}"))
}
fn cancelled(ctx: &ExecutionContext) -> Result<(), ProgramSearchError> {
    if ctx.cancellation.is_cancelled() { Err(ProgramSearchError::Cancelled) } else { Ok(()) }
}
/// The operational bound that excluded a program.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OperationalReason {
    /// A control value lies outside its declared bounds.
    ControlBounds,
    /// The scheduled cost exceeds the budget.
    Budget,
    /// A declared operational restriction (by id) is exceeded.
    Restriction(String),
}

impl OperationalReason {
    /// The reason as the stable label the result has always carried: `control bounds`,
    /// `budget`, or the restriction id.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::ControlBounds => "control bounds",
            Self::Budget => "budget",
            Self::Restriction(id) => id,
        }
    }
}

impl PartialEq<str> for OperationalReason {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl std::fmt::Display for OperationalReason {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Operational or statistical feasibility of one finite program.
#[derive(Clone, Debug, PartialEq)]
pub enum ProgramFeasibility {
    /// Every deterministic and law-based constraint passed.
    Feasible,
    /// This operational bound failed before a statistical ranking was attempted.
    Operational(OperationalReason),
    /// One or more hard risk constraints excluded this candidate.
    Risk(Vec<String>),
}
/// One evaluated candidate; an infeasible candidate has no objective value.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgramSearchRow {
    /// Candidate identity.
    pub id: String,
    /// Controls actually checked.
    pub controls: Vec<f64>,
    /// Actual linear scheduled cost.
    pub cost: f64,
    /// Feasibility with a concrete exclusion reason.
    pub feasibility: ProgramFeasibility,
    /// Objective functional under the retained source law; not an optimality probability.
    pub value: Option<f64>,
}
/// Complete finite-set result. A sampled-law ranking carries no selected-decision support.
#[derive(Clone, Debug)]
pub struct FiniteProgramSearchResult {
    /// Every declared candidate, including excluded ones.
    pub rows: Vec<ProgramSearchRow>,
    /// All equally best feasible programs; empty when none is feasible.
    pub best: Vec<String>,
    /// Identity of the actual finite set and scheduled controls.
    pub candidate_set_identity: [u8; 32],
    /// Exact objective and risk contract used for this search.
    pub search_identity: [u8; 32],
    /// Exact supplied response source identity, including its law or means.
    pub source_identity: String,
    /// Finite-set exhaustion under the supplied source; never a continuous optimum.
    pub exhaustive: bool,
    /// Whether source integration was exact under its declared finite law.
    pub exact_finite_law: bool,
    /// Whole selected-decision reliability has not been measured by this computation.
    pub reliability: &'static str,
    /// Bounds on the continuous-search gap are unavailable from finite exhaustion.
    pub continuous_gap: Option<f64>,
    retention: Arc<antecedent_core::execution::AdmissionLease>,
}
impl FiniteProgramSearchResult {
    /// Retained admission, not process RSS or an allocator measurement.
    #[must_use]
    pub fn admitted_bytes(&self) -> u64 {
        self.retention.observe_current();
        self.retention.remainder().bytes()
    }
}
/// Frozen search over actual compiled candidates; changing only the objective refits no response.
#[derive(Clone, Debug)]
pub struct PreparedFiniteProgramSearch {
    contract: ProgramSearchContract,
    domain: FiniteProgramDomain,
    candidates: Arc<[ProgramCandidate]>,
    population: String,
    horizon: u32,
    units: String,
    identity: [u8; 32],
}
impl PreparedFiniteProgramSearch {
    /// Compile a bounded candidate space and operational contract without evaluating a model.
    ///
    /// # Errors
    /// Invalid contracts, bounds, schedules, costs, duplicate candidates or consumer size limits.
    pub fn compile(
        contract: ProgramSearchContract,
        domain: FiniteProgramDomain,
        candidates: Vec<ProgramCandidate>,
        scope: ProgramSearchScope,
        ctx: &ExecutionContext,
    ) -> Result<Self, ProgramSearchError> {
        cancelled(ctx)?;
        validate_programs(&contract, &domain, &candidates, &scope)?;
        let identity = candidate_set_identity(&contract, &domain, &candidates);
        Ok(Self {
            contract,
            domain,
            candidates: candidates.into(),
            population: scope.population,
            horizon: scope.horizon,
            units: scope.utility_units,
            identity,
        })
    }
    /// Preserve response candidates and their identity while changing downstream utility/risk only.
    ///
    /// # Errors
    /// A changed response-input space or invalid replacement contract.
    pub fn with_objective(
        &self,
        contract: ProgramSearchContract,
    ) -> Result<Self, ProgramSearchError> {
        contract.validate().map_err(invalid)?;
        if contract.space != self.contract.space {
            return Err(invalid("objective update changed the response input space"));
        }
        let mut next = self.clone();
        next.contract = contract;
        Ok(next)
    }
    /// Exhaustively evaluate all feasible declared candidates through the original decision engine.
    ///
    /// # Errors
    /// Missing/unsupported quantities, insufficient law, resource refusal, invalid functional
    /// or cancellation. Partial enumeration never produces a complete certificate.
    pub fn execute(
        &self,
        source: ProgramSearchSource<'_>,
        ctx: &ExecutionContext,
    ) -> Result<FiniteProgramSearchResult, ProgramSearchError> {
        cancelled(ctx)?;
        let mut results = ctx
            .try_map_indexed(1, |_, worker| self.execute_on_worker(source, worker))
            .map_err(|error| match error {
                antecedent_core::execution::MapExecutionError::Work(error) => error,
                antecedent_core::execution::MapExecutionError::Admission(error) => {
                    if ctx.cancellation.is_cancelled() {
                        ProgramSearchError::Cancelled
                    } else {
                        ProgramSearchError::Resource(error.to_string())
                    }
                }
            })?;
        results.pop().ok_or_else(|| invalid("admitted search produced no result"))
    }
    fn execute_on_worker(
        &self,
        source: ProgramSearchSource<'_>,
        ctx: &ExecutionContext,
    ) -> Result<FiniteProgramSearchResult, ProgramSearchError> {
        cancelled(ctx)?;
        let (retained_bytes, scratch_bytes) = self.memory_quote(&source)?;
        let bytes = retained_bytes
            .checked_add(scratch_bytes)
            .ok_or_else(|| ProgramSearchError::Resource("quote overflow".into()))?;
        if let Err(receipt) = antecedent_stats::execution_quote::probe_execution_quote(
            ctx,
            bytes.max(1),
            bytes,
            bytes,
            "program search candidates and controls",
        ) {
            let summary = receipt.summary();
            return Err(ProgramSearchError::Budget { receipt: Box::new(receipt), summary });
        }
        let retention = Arc::new(
            ctx.acquire_admission(0, retained_bytes)
                .map_err(crate::program_search::admission_error)?,
        );
        let _scratch = ctx
            .acquire_admission(0, scratch_bytes)
            .map_err(crate::program_search::admission_error)?;
        let search_identity = self.contract.identity().map_err(invalid)?;
        let source_identity = source_identity(&source);
        let operation = OperationGuard::begin(Operation::Decision);
        let mut rows = Vec::with_capacity(self.candidates.len());
        let mut feasible = Vec::new();
        for candidate in self.candidates.iter() {
            cancelled(ctx)?;
            rows.push(program_row(candidate, &self.domain)?);
            if matches!(rows.last().map(|r| &r.feasibility), Some(ProgramFeasibility::Feasible)) {
                feasible.push(candidate.clone());
            }
        }
        let exact = matches!(&source, ProgramSearchSource::Law(law) if law.metadata().calibration==DistributionCalibration::Exact);
        self.evaluate_rows(&source, &feasible, &mut rows, ctx)?;
        cancelled(ctx)?;
        let minimize = matches!(
            self.contract.objective,
            ProgramObjective::Variance(_) | ProgramObjective::Regret(_)
        );
        let best_value = rows
            .iter()
            .filter_map(|row| row.value)
            .reduce(|a, b| if (minimize && b < a) || (!minimize && b > a) { b } else { a });
        let best = rows
            .iter()
            .filter(|row| row.value.is_some() && row.value == best_value)
            .map(|row| row.id.clone())
            .collect();
        operation.complete();
        Ok(FiniteProgramSearchResult {
            rows,
            best,
            candidate_set_identity: self.identity,
            search_identity,
            source_identity,
            exhaustive: true,
            exact_finite_law: exact,
            reliability: "not_measured",
            continuous_gap: None,
            retention,
        })
    }
    fn memory_quote(
        &self,
        source: &ProgramSearchSource<'_>,
    ) -> Result<(u64, u64), ProgramSearchError> {
        let draws = match source {
            ProgramSearchSource::Means(_) => 0,
            ProgramSearchSource::Law(law) => law.n_draws(),
        };
        let overflow = || ProgramSearchError::Resource("quote overflow".into());
        let mut retained = 512_usize;
        let mut scratch = draws
            .checked_mul(self.candidates.len())
            .and_then(|value| value.checked_mul(48))
            .ok_or_else(overflow)?;
        let constraint_bytes = self
            .contract
            .constraints
            .iter()
            .try_fold(0_usize, |sum, constraint| {
                sum.checked_add(constraint.id.len() + std::mem::size_of::<String>())
            })
            .ok_or_else(overflow)?;
        for candidate in self.candidates.iter() {
            let row = std::mem::size_of::<ProgramSearchRow>()
                .checked_add(candidate.controls.len() * 8)
                .and_then(|value| value.checked_add(candidate.id.len().checked_mul(3)?))
                .and_then(|value| value.checked_add(constraint_bytes))
                .ok_or_else(overflow)?;
            retained = retained.checked_add(row).ok_or_else(overflow)?;
            scratch = scratch.checked_add(row).ok_or_else(overflow)?;
            for quantity in &candidate.inputs {
                scratch = scratch.checked_add(quantity_bytes(quantity)?).ok_or_else(overflow)?;
            }
        }
        let coordinates = match source {
            ProgramSearchSource::Means(source) => source.coordinates.len(),
            ProgramSearchSource::Law(source) => source.quantities().len(),
        };
        scratch = scratch
            .checked_add(
                coordinates
                    .checked_mul(std::mem::size_of::<ScientificQuantity>())
                    .ok_or_else(overflow)?,
            )
            .ok_or_else(overflow)?;
        Ok((
            u64::try_from(retained).map_err(|_| overflow())?,
            u64::try_from(scratch).map_err(|_| overflow())?,
        ))
    }
    fn evaluate_rows(
        &self,
        source: &ProgramSearchSource<'_>,
        feasible: &[ProgramCandidate],
        rows: &mut [ProgramSearchRow],
        ctx: &ExecutionContext,
    ) -> Result<(), ProgramSearchError> {
        if feasible.is_empty() {
            return Ok(());
        }
        let available = match source {
            ProgramSearchSource::Means(_) => SourceRepresentation::Mean,
            ProgramSearchSource::Law(law) => match law.metadata().identity.alignment {
                antecedent_io_core::distribution_artifact::DrawAlignment::Joint => {
                    SourceRepresentation::JointDraws
                }
                antecedent_io_core::distribution_artifact::DrawAlignment::IndependentMarginals => {
                    SourceRepresentation::MarginalDraws
                }
            },
        };
        self.contract
            .source_requirement()
            .map_err(invalid)?
            .check(&[available])
            .map_err(invalid)?;
        let decision =
            decision(&self.contract, feasible, &self.population, self.horizon, &self.units)?;
        let outcome: DecisionResult = match source {
            ProgramSearchSource::Means(means) => {
                evaluate_contract_on_means_for_program_search(&decision, means)
            }
            ProgramSearchSource::Law(law) => evaluate_contract_for_program_search(&decision, law),
        }
        .map_err(invalid)?;
        // Actions by id, once: the rows are matched to them one by one below.
        let mut actions: std::collections::HashMap<&str, &crate::decision_eval::ActionOutcome> =
            std::collections::HashMap::with_capacity(outcome.actions.len());
        for action in &outcome.actions {
            actions.entry(action.id.as_str()).or_insert(action);
        }
        for row in rows {
            cancelled(ctx)?;
            if let Some(action) = actions.get(row.id.as_str()).copied() {
                if !action.admissible {
                    row.feasibility = ProgramFeasibility::Risk(
                        action.exclusions.iter().map(|x| x.constraint_id.clone()).collect(),
                    );
                    continue;
                }
                row.value = Some(objective_value(
                    &self.contract.objective,
                    source,
                    &decision,
                    &row.id,
                    action,
                )?);
            }
        }
        Ok(())
    }
}
/// Per-draw utilities of one compiled program on an aligned law, and the draw weights when
/// they are not uniform: the same table the decision engine ranks the program from.
fn program_utility_draws(
    contract: &ProgramSearchContract,
    candidate: &ProgramCandidate,
    scope: &ProgramSearchScope,
    law: &DistributionArtifact,
) -> Result<(Vec<f64>, Option<Vec<f64>>), ProgramSearchError> {
    let decision = decision(
        contract,
        std::slice::from_ref(candidate),
        &scope.population,
        scope.horizon,
        &scope.utility_units,
    )?;
    ActionLaw::of_program_search_action(&decision, &candidate.id, law)
        .map(|action| action.draws())
        .map_err(invalid)
}
fn quantity_bytes(quantity: &ScientificQuantity) -> Result<usize, ProgramSearchError> {
    let fields = [
        &quantity.variable_id,
        &quantity.variable_name,
        &quantity.units,
        &quantity.population_id,
        &quantity.regime_id,
        &quantity.functional_id,
        &quantity.transform_id,
    ];
    let mut bytes = std::mem::size_of::<ScientificQuantity>();
    for field in fields {
        bytes = bytes
            .checked_add(field.len())
            .ok_or_else(|| ProgramSearchError::Resource("quantity width overflow".into()))?;
    }
    for condition in &quantity.conditioning {
        bytes = bytes
            .checked_add(std::mem::size_of_val(condition))
            .and_then(|value| value.checked_add(condition.variable_id.len()))
            .and_then(|value| value.checked_add(condition.value_id.len()))
            .ok_or_else(|| ProgramSearchError::Resource("condition width overflow".into()))?;
    }
    Ok(bytes)
}

fn validate_programs(
    contract: &ProgramSearchContract,
    domain: &FiniteProgramDomain,
    candidates: &[ProgramCandidate],
    scope: &ProgramSearchScope,
) -> Result<(), ProgramSearchError> {
    contract.validate().map_err(invalid)?;
    validate_domain(domain, scope)?;
    if candidates.is_empty() || candidates.len() > scope.max_candidates {
        return Err(invalid("invalid finite candidate count"));
    }
    let mut ids = HashSet::new();
    for candidate in candidates {
        if candidate.id.trim().is_empty()
            || !ids.insert(&candidate.id)
            || candidate.controls.len() != domain.controls.len()
            || candidate.controls.iter().any(|x| !x.is_finite())
            || candidate.inputs.len() != contract.space.variables.len()
        {
            return Err(invalid("invalid program or response binding"));
        }
        // Reuse the decision contract's exact quantity/population/horizon validation.
    }
    decision(contract, candidates, &scope.population, scope.horizon, &scope.utility_units)?
        .validate_for_program_search()
        .map_err(invalid)?;
    Ok(())
}
fn validate_domain(
    domain: &FiniteProgramDomain,
    scope: &ProgramSearchScope,
) -> Result<(), ProgramSearchError> {
    if scope.max_candidates == 0
        || domain.controls.is_empty()
        || domain.budget.is_some_and(|budget| !budget.is_finite() || budget < 0.)
    {
        return Err(invalid("invalid finite domain or consumer limit"));
    }
    let mut coords = HashSet::new();
    for control in &domain.controls {
        if !coords.insert((control.variable, control.offset))
            || !control.lower.is_finite()
            || !control.upper.is_finite()
            || control.lower < 0.
            || control.upper < control.lower
            || !control.unit_cost.is_finite()
            || control.unit_cost < 0.
        {
            return Err(invalid("invalid or duplicate scheduled control"));
        }
    }
    let mut restrictions = HashSet::new();
    for restriction in &domain.restrictions {
        if restriction.id.trim().is_empty()
            || !restrictions.insert(&restriction.id)
            || restriction.coefficients.len() != domain.controls.len()
            || !restriction.bound.is_finite()
            || restriction.coefficients.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("invalid operational restriction"));
        }
    }
    Ok(())
}
fn candidate_set_identity(
    contract: &ProgramSearchContract,
    domain: &FiniteProgramDomain,
    candidates: &[ProgramCandidate],
) -> [u8; 32] {
    // A candidate is ordered by exactly what is written for it: id, controls, then the digest
    // of its encoded inputs. Validation refuses a repeated id, so the id decides the order of
    // every validated set.
    let keyed: Vec<_> = candidates
        .iter()
        .map(|candidate| {
            let mut inputs = CanonicalWriter::new("antecedent.finite_program_set.inputs.v1");
            for input in &candidate.inputs {
                input.write_canonical(&mut inputs);
            }
            let key = (
                candidate.id.clone(),
                candidate
                    .controls
                    .iter()
                    .map(|&value| antecedent_core::canonical_order::TotalReal(value))
                    .collect::<Vec<_>>(),
                inputs.finish(),
            );
            (key, candidate)
        })
        .collect();
    let canonical: Vec<&ProgramCandidate> =
        antecedent_core::canonical_order::multiset_by_key(keyed, |(key, _)| key.clone())
            .into_iter()
            .map(|(_, candidate)| candidate)
            .collect();
    let mut writer = CanonicalWriter::new("antecedent.finite_program_set.v1");
    writer.text(&contract.space.id);
    writer.ordered_items(&domain.controls, |writer, control| {
        writer
            .word(u64::from(control.variable.raw()))
            .bytes(&control.offset.to_le_bytes())
            .real(control.lower)
            .real(control.upper)
            .real(control.unit_cost);
    });
    writer.word(u64::from(domain.budget.is_some()));
    if let Some(budget) = domain.budget {
        writer.real(budget);
    }
    writer.ordered_items(&domain.restrictions, |writer, restriction| {
        writer.text(&restriction.id).real(restriction.bound);
        writer.ordered_items(&restriction.coefficients, |writer, coefficient| {
            writer.real(*coefficient);
        });
    });
    writer.ordered_items(&canonical, |writer, candidate| {
        writer.text(&candidate.id);
        // One value per control, and the count of controls was written with the domain.
        writer.ordered_items_uncounted(&candidate.controls, |writer, value| {
            writer.real(*value);
        });
        // One input per space variable: validation fixes the length, so it carries no count.
        writer.ordered_items_uncounted(&candidate.inputs, |writer, input| {
            input.write_canonical(writer);
        });
    });
    writer.finish()
}
fn source_identity(source: &ProgramSearchSource<'_>) -> String {
    match source {
        ProgramSearchSource::Law(law) => crate::decision_artifact::source_digest(law),
        ProgramSearchSource::Means(means) => {
            let mut writer = CanonicalWriter::new("antecedent.program_search_means.v2");
            means.write_claim(&mut writer);
            antecedent_core::to_hex(&writer.finish())
        }
    }
}
fn program_row(
    candidate: &ProgramCandidate,
    domain: &FiniteProgramDomain,
) -> Result<ProgramSearchRow, ProgramSearchError> {
    let cost = candidate
        .controls
        .iter()
        .zip(&domain.controls)
        .map(|(value, control)| value * control.unit_cost)
        .sum::<f64>();
    if !cost.is_finite() {
        return Err(invalid("non-finite total program cost"));
    }
    let mut reason = if candidate
        .controls
        .iter()
        .zip(&domain.controls)
        .any(|(value, control)| *value < control.lower || *value > control.upper)
    {
        Some(OperationalReason::ControlBounds)
    } else if domain.budget.is_some_and(|budget| cost > budget) {
        Some(OperationalReason::Budget)
    } else {
        None
    };
    for restriction in &domain.restrictions {
        let total = candidate
            .controls
            .iter()
            .zip(&restriction.coefficients)
            .map(|(value, coefficient)| value * coefficient)
            .sum::<f64>();
        if !total.is_finite() {
            return Err(invalid("non-finite operational restriction"));
        }
        if reason.is_none() && total > restriction.bound {
            reason = Some(OperationalReason::Restriction(restriction.id.clone()));
        }
    }
    Ok(ProgramSearchRow {
        id: candidate.id.clone(),
        controls: candidate.controls.clone(),
        cost,
        feasibility: reason.map_or(ProgramFeasibility::Feasible, ProgramFeasibility::Operational),
        value: None,
    })
}
fn objective_value(
    objective: &ProgramObjective,
    source: &ProgramSearchSource<'_>,
    decision: &DecisionContract,
    action_id: &str,
    action: &crate::decision_eval::ActionOutcome,
) -> Result<f64, ProgramSearchError> {
    Ok(match (objective, source) {
        (ProgramObjective::Regret(_), _) => {
            action.max_regret.ok_or_else(|| invalid("regret unavailable"))?
        }
        (ProgramObjective::Variance(_), ProgramSearchSource::Law(law)) => {
            ActionLaw::of_program_search_action(decision, action_id, law)
                .and_then(|law| law.functional(decision, DecisionFunctional::Variance))
                .map_err(invalid)?
                .value
        }
        (ProgramObjective::Threshold { threshold, tail, .. }, ProgramSearchSource::Law(law)) => {
            ActionLaw::of_program_search_action(decision, action_id, law)
                .and_then(|law| {
                    law.functional(
                        decision,
                        DecisionFunctional::Probability { threshold: *threshold, tail: *tail },
                    )
                })
                .map_err(invalid)?
                .value
        }
        (ProgramObjective::Quantile { p, .. }, ProgramSearchSource::Law(law)) => {
            ActionLaw::of_program_search_action(decision, action_id, law)
                .and_then(|law| law.functional(decision, DecisionFunctional::Quantile { p: *p }))
                .map_err(invalid)?
                .value
        }
        (
            ProgramObjective::Variance(_)
            | ProgramObjective::Threshold { .. }
            | ProgramObjective::Quantile { .. },
            _,
        ) => return Err(invalid("objective requires an uncertainty source")),
        _ => action.value,
    })
}

fn decision(
    search: &ProgramSearchContract,
    candidates: &[ProgramCandidate],
    population: &str,
    horizon: u32,
    units: &str,
) -> Result<DecisionContract, ProgramSearchError> {
    let (expr, criterion) = match &search.objective {
        ProgramObjective::ExpectedUtility(expr)
        | ProgramObjective::Variance(expr)
        | ProgramObjective::Threshold { expr, .. }
        | ProgramObjective::Quantile { expr, .. }
        | ProgramObjective::Optimality(expr) => (expr, DecisionCriterion::PosteriorExpectedUtility),
        ProgramObjective::Regret(expr) => (expr, DecisionCriterion::Regret),
        ProgramObjective::Robust => {
            return Err(invalid("robust search requires explicit identified-set/structure source"));
        }
    };
    Ok(DecisionContract {
        actions: candidates
            .iter()
            .map(|candidate| DecisionAction {
                id: candidate.id.clone(),
                kind: ActionKind::Regime,
                inputs: candidate.inputs.clone(),
                utility: expr.clone(),
            })
            .collect(),
        utility_units: units.into(),
        criterion,
        constraints: search.constraints.clone(),
        target_population: population.into(),
        horizon,
        structural_policy: StructuralPolicy::ReportOnly,
    })
}

fn admission_error(error: antecedent_core::execution::AdmissionError) -> ProgramSearchError {
    ProgramSearchError::Resource(error.to_string())
}

#[cfg(test)]
mod tests {
    #[test]
    fn admission_error_preserves_resource_variant_and_text() {
        use antecedent_core::execution::AdmissionError;
        for error in [AdmissionError::Cancelled, AdmissionError::Overflow] {
            let text = error.to_string();
            match super::admission_error(error) {
                super::ProgramSearchError::Resource(message) => assert_eq!(message, text),
                other => panic!("unexpected error: {other:?}"),
            }
        }
    }

    use super::*;
    use crate::decision_contract::{HardConstraint, ProgramSearchSpace, UtilityExpr};
    use antecedent_contract::QuantityRole;
    use antecedent_stats::result_law::LawEvidence;
    fn quantity(id: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: "y".into(),
            variable_name: "y".into(),
            role: QuantityRole::Outcome,
            units: "USD".into(),
            population_id: "observed".into(),
            regime_id: id.into(),
            horizon: 2,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }
    fn fixture() -> (PreparedFiniteProgramSearch, MeanSource) {
        let contract = ProgramSearchContract {
            space: ProgramSearchSpace {
                id: "two-channel schedules".into(),
                variables: vec!["response".into()],
            },
            objective: ProgramObjective::ExpectedUtility(UtilityExpr::Input(0)),
            constraints: vec![],
        };
        let domain = FiniteProgramDomain {
            controls: vec![
                ProgramControl {
                    variable: VariableId::from_raw(0),
                    offset: 0,
                    lower: 0.,
                    upper: 4.,
                    unit_cost: 1.,
                },
                ProgramControl {
                    variable: VariableId::from_raw(1),
                    offset: 1,
                    lower: 0.,
                    upper: 4.,
                    unit_cost: 1.,
                },
            ],
            budget: Some(5.),
            restrictions: vec![],
        };
        let candidates = vec![
            ProgramCandidate {
                id: "reference".into(),
                controls: vec![0., 0.],
                inputs: vec![quantity("reference")],
            },
            ProgramCandidate {
                id: "a".into(),
                controls: vec![4., 0.],
                inputs: vec![quantity("a")],
            },
            ProgramCandidate {
                id: "joint".into(),
                controls: vec![4., 4.],
                inputs: vec![quantity("joint")],
            },
        ];
        let source = MeanSource {
            coordinates: candidates.iter().map(|c| c.inputs[0].clone()).collect(),
            means: vec![0., 3., 8.],
            estimate: crate::decision_eval::MeanEstimate::Frequentist,
            provider_id: "compiled-model".into(),
            snapshot_id: "source".into(),
            causal_contract_id: "target".into(),
            rng_id: "no-sampling".into(),
        };
        (
            PreparedFiniteProgramSearch::compile(
                contract,
                domain,
                candidates,
                ProgramSearchScope {
                    population: "observed".into(),
                    horizon: 2,
                    utility_units: "USD".into(),
                    max_candidates: 32,
                },
                &ExecutionContext::for_tests(19),
            )
            .unwrap(),
            source,
        )
    }
    /// Candidates are a set keyed by their unique id (compile refuses a repeated id): every
    /// listing order gives one identity; dropping a candidate or changing its controls changes it.
    #[test]
    fn candidates_sharing_an_id_have_one_set_identity_in_either_order() {
        let (search, _) = fixture();
        let first = search.candidates[1].clone();
        let mut second = first.clone();
        second.controls = vec![3., 0.];
        let identity = |candidates: &[ProgramCandidate]| {
            candidate_set_identity(&search.contract, &search.domain, candidates)
        };
        assert_eq!(
            identity(&[first.clone(), second.clone()]),
            identity(&[second.clone(), first.clone()])
        );
        assert_ne!(identity(&[first.clone(), second]), identity(&[first]));
    }

    #[test]
    fn site_candidate_set_identity() {
        let (search, _) = fixture();
        let all: Vec<ProgramCandidate> = search.candidates.to_vec();
        let base = candidate_set_identity(&search.contract, &search.domain, &all);
        assert_eq!(base, search.identity);
        for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let listed: Vec<ProgramCandidate> = order.iter().map(|&i| all[i].clone()).collect();
            assert_eq!(candidate_set_identity(&search.contract, &search.domain, &listed), base);
        }
        assert_ne!(candidate_set_identity(&search.contract, &search.domain, &all[1..]), base);
        let mut changed = all.clone();
        changed[1].controls[0] = 3.0;
        assert_ne!(candidate_set_identity(&search.contract, &search.domain, &changed), base);
    }
    #[test]
    fn finite_program_search_checks_budget_and_reuses_outputs_for_utility_changes() {
        let (search, source) = fixture();
        let ctx = ExecutionContext::for_tests(19);
        let first = search.execute(ProgramSearchSource::Means(&source), &ctx).unwrap();
        assert_eq!(first.best, vec!["a"]);
        assert!(first.exhaustive);
        assert!(!first.exact_finite_law);
        assert_eq!(first.continuous_gap, None);
        assert_eq!(first.reliability, "not_measured");
        assert!(
            matches!(&first.rows[2].feasibility,ProgramFeasibility::Operational(reason) if reason=="budget")
        );
        let mut replacement = search.contract.clone();
        replacement.objective =
            ProgramObjective::ExpectedUtility(UtilityExpr::Neg(Box::new(UtilityExpr::Input(0))));
        let second = search
            .with_objective(replacement)
            .unwrap()
            .execute(ProgramSearchSource::Means(&source), &ctx)
            .unwrap();
        assert_eq!(second.best, vec!["reference"]);
        assert_eq!(second.candidate_set_identity, first.candidate_set_identity);
        assert_ne!(second.search_identity, first.search_identity);
        assert_eq!(second.source_identity, first.source_identity);
    }
    #[test]
    fn finite_program_search_refuses_means_for_risk_or_optimality_law() {
        let (search, source) = fixture();
        let mut contract = search.contract.clone();
        contract.objective = ProgramObjective::Optimality(UtilityExpr::Input(0));
        assert!(
            search
                .with_objective(contract)
                .unwrap()
                .execute(ProgramSearchSource::Means(&source), &ExecutionContext::for_tests(19))
                .is_err()
        );
        let mut contract = search.contract.clone();
        contract.constraints.push(HardConstraint {
            id: "risk".into(),
            expr: UtilityExpr::Input(0),
            bound: 4.,
            min_probability: 0.95,
            units: "USD".into(),
            applies_to: vec![],
        });
        assert!(
            search
                .with_objective(contract)
                .unwrap()
                .execute(ProgramSearchSource::Means(&source), &ExecutionContext::for_tests(19))
                .is_err()
        );
    }
    #[test]
    fn finite_program_search_retains_admission_and_refuses_cancelled_work() {
        let (search, source) = fixture();
        let mut ctx = ExecutionContext::for_tests(19);
        ctx.admission = antecedent_core::execution::AdmissionPool::fixed(1, 1 << 20);
        let before = ctx.admission.available().bytes();
        let result = search.execute(ProgramSearchSource::Means(&source), &ctx).unwrap();
        assert!(ctx.admission.available().bytes() < before);
        drop(result);
        assert_eq!(ctx.admission.available().bytes(), before);
        ctx.cancellation.cancel();
        assert!(matches!(
            search.execute(ProgramSearchSource::Means(&source), &ctx),
            Err(ProgramSearchError::Cancelled)
        ));
    }
    fn law(source: &MeanSource) -> DistributionArtifact {
        use antecedent_io_core::distribution_artifact::{
            DistributionIdentity, DistributionMetadata, DistributionProvenance, DistributionTrust,
            DrawAlignment,
        };
        let identity = DistributionIdentity::new(
            antecedent_io_core::quantity_wire::DistributionMeaningWire::CausalFunctionalPosterior,
            &source.coordinates,
            DrawAlignment::Joint,
            DistributionProvenance {
                source_id: "finite-joint-law".into(),
                provider_id: source.provider_id.clone(),
                rng_id: source.rng_id.clone(),
                snapshot_id: source.snapshot_id.clone(),
                causal_contract_id: source.causal_contract_id.clone(),
            },
        )
        .unwrap();
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [2, 3],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::Exact,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            vec![0., 3., 8., 0., 1., 8.],
        )
        .unwrap()
        // The draws are the supplied law. They were not fitted to a ledger source.
        .with_evidence(LawEvidence::none())
    }
    #[test]
    fn finite_program_search_uses_joint_law_for_risk_and_variance_and_preserves_exclusions() {
        let (search, source) = fixture();
        let law = law(&source);
        let ctx = ExecutionContext::for_tests(19);
        let mut contract = search.contract.clone();
        contract.constraints.push(HardConstraint {
            id: "response risk".into(),
            expr: UtilityExpr::Input(0),
            bound: 2.,
            min_probability: 0.75,
            units: "USD".into(),
            applies_to: vec![],
        });
        let result = search
            .with_objective(contract)
            .unwrap()
            .execute(ProgramSearchSource::Law(&law), &ctx)
            .unwrap();
        assert_eq!(result.best, vec!["reference"]);
        assert!(result.exact_finite_law);
        assert!(
            matches!(&result.rows[1].feasibility,ProgramFeasibility::Risk(ids) if ids==&vec!["response risk".to_owned()])
        );
        let mut contract = search.contract.clone();
        contract.objective = ProgramObjective::Variance(UtilityExpr::Input(0));
        let result = search
            .with_objective(contract)
            .unwrap()
            .execute(ProgramSearchSource::Law(&law), &ctx)
            .unwrap();
        assert_eq!(result.rows[1].value, Some(1.));
        assert_eq!(result.best, vec!["reference"]);
    }
    #[test]
    fn finite_program_search_refuses_unsupported_worlds_and_resource_failure_without_certificate() {
        let (search, source) = fixture();
        let source_law = law(&source);
        let mut metadata = source_law.metadata().clone();
        metadata.supported = Some(vec![true, false, true]);
        // A support mask does not change the observations the law rests on.
        let unsupported = DistributionArtifact::new(metadata, vec![0., 3., 8., 0., 1., 8.])
            .unwrap()
            .with_evidence(source_law.evidence().clone());
        assert!(
            search
                .execute(ProgramSearchSource::Law(&unsupported), &ExecutionContext::for_tests(19))
                .is_err()
        );
        let mut ctx = ExecutionContext::for_tests(19);
        ctx.admission = antecedent_core::execution::AdmissionPool::fixed(1, 1);
        match search.execute(ProgramSearchSource::Means(&source), &ctx) {
            Err(ProgramSearchError::Budget { summary, .. }) => {
                assert!(summary.contains("not entered"));
                assert!(summary.contains("search.memory") || summary.contains("search.operations"));
            }
            other => panic!("expected a search receipt, got {other:?}"),
        }
        assert_eq!(ctx.admission.available().bytes(), 1);
    }
    #[test]
    fn finite_program_search_handles_single_candidate_without_changing_decision_contract() {
        let (search, source) = fixture();
        let only = vec![search.candidates[0].clone()];
        let ctx = ExecutionContext::for_tests(19);
        let ordinary =
            decision(&search.contract, &only, &search.population, search.horizon, &search.units)
                .unwrap();
        assert!(ordinary.validate().is_err());
        let singleton = PreparedFiniteProgramSearch::compile(
            search.contract.clone(),
            search.domain.clone(),
            only,
            ProgramSearchScope {
                population: search.population.clone(),
                horizon: search.horizon,
                utility_units: search.units.clone(),
                max_candidates: 8,
            },
            &ctx,
        )
        .unwrap();
        let result = singleton.execute(ProgramSearchSource::Means(&source), &ctx).unwrap();
        assert_eq!(result.best, vec!["reference"]);
        assert!(result.exhaustive);
    }
    #[test]
    fn mean_source_digests_keep_ordered_coordinate_value_pairs() {
        use crate::decision_eval::MeanEstimate;
        use crate::inverse_forward_source::forward_claim_digest;
        use crate::inverse_query::ForwardClaim;
        let (search, base) = fixture();
        let mut cases = Vec::new();
        for mask in 0u8..128 {
            let mut source = base.clone();
            if mask & 1 != 0 {
                source.coordinates.swap(0, 2);
            }
            if mask & 2 != 0 {
                source.means.swap(0, 2);
            }
            if mask & 4 != 0 {
                source.estimate = MeanEstimate::Posterior;
            }
            if mask & 8 != 0 {
                source.provider_id.push('x');
            }
            if mask & 16 != 0 {
                source.snapshot_id.push('x');
            }
            if mask & 32 != 0 {
                source.rng_id.push('x');
            }
            if mask & 64 != 0 {
                source.causal_contract_id.push('x');
            }
            let executed = search
                .execute(ProgramSearchSource::Means(&source), &ExecutionContext::for_tests(19))
                .unwrap();
            let claim = forward_claim_digest(&ForwardClaim::Means(source)).unwrap();
            cases.push((mask, executed.source_identity, claim));
        }
        for (left_key, left_a, left_b) in &cases {
            for (right_key, right_a, right_b) in &cases {
                assert_eq!(left_key == right_key, left_a == right_a, "program mean association");
                assert_eq!(left_key == right_key, left_b == right_b, "forward mean association");
            }
        }
    }
}

/// Deterministic interval certificates for bounded compiled scalar objectives.
pub mod certified;
/// Bounded best-found continuous search using compiled program evaluators.
pub mod continuous;
/// Joint resampling and observational holdout checks for selected program values.
pub mod selection;
