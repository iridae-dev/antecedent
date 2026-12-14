//! Exact observation-recovery law and downstream effect evaluation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent_core::{ExecutionContext, Value, VariableId};
use antecedent_expr::{
    Assignment, CompiledEvaluator, DiscreteAxis, EvalContext, ExactDiscreteLaw, ExactDistribution,
    ExactEvaluationLimits, ExactEvaluationPlan, ExactEvaluationSpec, ExactTransportData, LawOrigin,
    LawTolerance,
};
use antecedent_identify::recovery::MISSING_LEVEL;
use antecedent_identify::recovery::RecoveredEffect;
use antecedent_identify::{RecoveryDerivation, RecoveryDetail, RecoveryError};

use super::RecoveredLaw;

/// Work units charged per cell of the dense observed law.
const CELL_WORK: u128 = 1 << 12;
/// Bytes held per cell of the dense observed law.
const CELL_BYTES: u128 = 64;

fn refuse(detail: RecoveryDetail, message: impl Into<String>) -> RecoveryError {
    RecoveryError::new(detail, message)
}

/// Binary level of a value: exactly 0 or 1 in any numeric encoding.
fn binary_level(value: &Value) -> Option<u8> {
    if matches!(value, Value::Label(_)) {
        return None;
    }
    match value.as_f64() {
        Some(0.0) => Some(0),
        Some(1.0) => Some(1),
        _ => None,
    }
}

fn is_missing(value: &Value) -> bool {
    matches!(value, Value::Label(label) if label.as_ref() == MISSING_LEVEL)
}

/// Per axis: `levels[axis][index]` is `Some(0|1)` or `None` for `?`.
struct Axes {
    levels: Vec<Vec<Option<u8>>>,
    strides: Vec<usize>,
    /// Axis position of every variable.
    at: BTreeMap<VariableId, usize>,
}

impl Axes {
    fn level(&self, cell: usize, axis: usize) -> Option<u8> {
        self.levels[axis][(cell / self.strides[axis]) % self.levels[axis].len()]
    }
    /// Position of a level on an axis.
    fn position(&self, axis: usize, level: Option<u8>) -> usize {
        self.levels[axis].iter().position(|l| *l == level).unwrap_or(0)
    }
}

/// Check the table against the derivation's observed distribution and the
/// deterministic proxy model, and return its decoded axes.
#[allow(
    clippy::too_many_lines,
    reason = "one pass: identity, bounds, axes, levels and the proxy model"
)]
fn check_observed(
    derivation: &RecoveryDerivation,
    observed: &ExactDiscreteLaw,
    ctx: &ExecutionContext,
) -> Result<Axes, RecoveryError> {
    use RecoveryDetail::{BoundsExceeded, EmpiricalNotSupported, InvalidObservedLaw};
    if observed.origin() != LawOrigin::SuppliedExact {
        return Err(refuse(
            EmpiricalNotSupported,
            format!(
                "a {} law is a sampled provider; the recovery route takes exact laws only",
                observed.origin().as_str()
            ),
        ));
    }
    let query = derivation.query();
    let descriptor = derivation.observed();
    // The dense law is bounded by the context: its cells are charged to the fit work limit
    // and held in memory, not capped by a count.
    let cells = observed.probabilities().len() as u128;
    let over_memory = ctx
        .memory_limit_bytes()
        .is_some_and(|hard| cells.saturating_mul(CELL_BYTES) > u128::from(hard));
    if cells.saturating_mul(CELL_WORK) > u128::from(ctx.fit_work_limit()) || over_memory {
        return Err(refuse(
            BoundsExceeded,
            format!(
                "{cells} observed-law cells are over the context fit work limit or memory limit"
            ),
        ));
    }
    if observed.population() != query.population.as_ref()
        || observed.regime() != query.observed_regime
        || !observed.interventions().is_empty()
    {
        return Err(refuse(
            InvalidObservedLaw,
            "the exact table is not the named observed pattern law (population or regime)",
        ));
    }
    if let Some(snapshot) = &descriptor.snapshot
        && observed.snapshot_identity() != snapshot.as_ref()
    {
        return Err(refuse(
            InvalidObservedLaw,
            "the exact table's snapshot is not the one the catalog binds",
        ));
    }
    let proxies: BTreeMap<VariableId, usize> =
        query.partially_observed.iter().enumerate().map(|(i, p)| (p.proxy, i)).collect();
    let mut variables = Vec::new();
    let mut levels = Vec::new();
    for axis in observed.axes() {
        let proxy = proxies.contains_key(&axis.variable);
        let mut decoded = Vec::new();
        for value in axis.values.iter() {
            decoded.push(match (binary_level(value), proxy && is_missing(value)) {
                (Some(level), _) => Some(level),
                (None, true) => None,
                (None, false) => {
                    return Err(refuse(
                        InvalidObservedLaw,
                        format!("{:?} has a level outside its domain", axis.variable),
                    ));
                }
            });
        }
        let mut sorted = decoded.clone();
        sorted.sort_unstable();
        let expected: &[Option<u8>] =
            if proxy { &[None, Some(0), Some(1)] } else { &[Some(0), Some(1)] };
        if sorted != expected {
            return Err(refuse(
                InvalidObservedLaw,
                format!(
                    "{:?} must have exactly the levels {}",
                    axis.variable,
                    if proxy { "{0, 1, ?}" } else { "{0, 1}" }
                ),
            ));
        }
        variables.push(axis.variable);
        levels.push(decoded);
    }
    let mut sorted_variables = variables.clone();
    sorted_variables.sort_unstable();
    if sorted_variables != query.observed() {
        return Err(refuse(
            InvalidObservedLaw,
            "the exact table's axes are not exactly R, X* and O",
        ));
    }
    let mut strides = vec![1usize; variables.len()];
    for i in (0..variables.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * levels[i + 1].len();
    }
    let at = variables.iter().enumerate().map(|(i, v)| (*v, i)).collect();
    let axes = Axes { levels, strides, at };
    for (cell, p) in observed.probabilities().iter().enumerate() {
        if *p == 0.0 {
            continue;
        }
        for pair in query.partially_observed.iter() {
            let r = axes.level(cell, axes.at[&pair.response]);
            let x = axes.level(cell, axes.at[&pair.proxy]);
            if (r == Some(1)) == x.is_none() {
                return Err(refuse(
                    InvalidObservedLaw,
                    "the exact table puts mass on a cell the deterministic proxy excludes",
                ));
            }
        }
    }
    Ok(axes)
}

/// Evaluate the checked recovery formula on the named observed pattern law.
///
/// # Errors
///
/// A sampled provider (`recovery.empirical_not_supported`), a table that is not
/// the named law or violates the proxy model or does not normalize under the
/// m-graph (`recovery.invalid_observed_law`), a complete-case cell with no mass
/// (`recovery.positivity`), or cancellation (`recovery.budget`).
pub fn evaluate_exact_recovery(
    derivation: &RecoveryDerivation,
    observed: &ExactDiscreteLaw,
    ctx: &ExecutionContext,
) -> Result<RecoveredLaw, RecoveryError> {
    RecoveryEvaluation::new(derivation).evaluate(observed, ctx)
}

pub(crate) struct RecoveryEvaluation<'a> {
    derivation: &'a RecoveryDerivation,
    evaluator: Option<CompiledEvaluator>,
    assignment: Assignment,
    coordinates: Vec<(VariableId, VariableId)>,
    responses: Vec<VariableId>,
}

impl<'a> RecoveryEvaluation<'a> {
    pub(crate) fn new(derivation: &'a RecoveryDerivation) -> Self {
        let query = derivation.query();
        let coordinates = query
            .substantive()
            .into_iter()
            .map(|variable| {
                let coordinate = query
                    .partially_observed
                    .iter()
                    .find(|pair| pair.variable == variable)
                    .map_or(variable, |pair| pair.proxy);
                (variable, coordinate)
            })
            .collect();
        Self {
            derivation,
            evaluator: None,
            assignment: Assignment::new(),
            coordinates,
            responses: query.partially_observed.iter().map(|pair| pair.response).collect(),
        }
    }

    pub(crate) fn evaluate(
        &mut self,
        observed: &ExactDiscreteLaw,
        ctx: &ExecutionContext,
    ) -> Result<RecoveredLaw, RecoveryError> {
        let derivation = self.derivation;
        let axes = check_observed(derivation, observed, ctx)?;
        let query = derivation.query();
        let data = ExactTransportData::try_new(
            vec![observed.clone()],
            observed.probabilities().len().max(1),
        )
        .map_err(|e| refuse(RecoveryDetail::InvalidObservedLaw, e.to_string()))?;
        let evaluator = match &mut self.evaluator {
            Some(evaluator) => evaluator,
            slot => slot.insert(
                derivation
                    .arena()
                    .compile(derivation.root())
                    .map_err(|e| refuse(RecoveryDetail::InvalidDerivation, e.to_string()))?,
            ),
        };
        let assignment = &mut self.assignment;
        let value_at = |v: VariableId, level: Option<u8>| {
            let axis = axes.at[&v];
            observed.axes()[axis].values[axes.position(axis, level)].clone()
        };
        let cells = 1usize << self.coordinates.len();
        let mut probabilities = Vec::with_capacity(cells);
        for cell in 0..cells {
            if ctx.cancellation.is_cancelled() {
                return Err(refuse(RecoveryDetail::Budget, "recovery evaluation cancelled"));
            }
            // Last substantive variable varies fastest.
            let level = |i: usize| u8::from((cell >> (self.coordinates.len() - 1 - i)) & 1 == 1);
            let mut complete_case = 0usize;
            for r in &self.responses {
                assignment.set(*r, value_at(*r, Some(1)));
                complete_case += axes.strides[axes.at[r]] * axes.position(axes.at[r], Some(1));
            }
            for (i, &(_, c)) in self.coordinates.iter().enumerate() {
                assignment.set(c, value_at(c, Some(level(i))));
                complete_case +=
                    axes.strides[axes.at[&c]] * axes.position(axes.at[&c], Some(level(i)));
            }
            if observed.probabilities()[complete_case] <= 0.0 {
                return Err(refuse(
                    RecoveryDetail::Positivity,
                    format!("the complete-case cell {cell} of the observed law has no mass"),
                ));
            }
            let p = evaluator
                .evaluate_with(derivation.arena(), &data, &EvalContext::default(), assignment)
                .map_err(|e| refuse(RecoveryDetail::InvalidObservedLaw, e.to_string()))?;
            probabilities.push(p);
        }
        let tolerance = observed.tolerance();
        let total = probabilities.iter().sum::<f64>();
        if probabilities.iter().any(|p| {
            !p.is_finite() || *p < 0.0 || *p > 1.0 + tolerance.absolute + tolerance.relative
        }) || (total - 1.0).abs() > tolerance.absolute + tolerance.relative
        {
            return Err(refuse(
                RecoveryDetail::InvalidObservedLaw,
                format!(
                    "the recovered masses do not form a law (total {total}); the observed law is not the law of any model of the m-graph"
                ),
            ));
        }
        let recovered_axes: Vec<_> = self
            .coordinates
            .iter()
            .map(|&(variable, coordinate)| DiscreteAxis {
                variable,
                values: Arc::from([value_at(coordinate, Some(0)), value_at(coordinate, Some(1))]),
            })
            .collect();
        let derivation_identity = derivation.identity();
        let law = ExactDiscreteLaw::try_new(
            Arc::clone(&query.population),
            query.observed_regime,
            Vec::new(),
            recovered_axes,
            probabilities,
            // Provenance from the derivation, never the observed table's snapshot.
            format!("recovered:{derivation_identity}"),
            tolerance,
        )
        .map_err(|e| refuse(RecoveryDetail::InvalidObservedLaw, e.to_string()))?;
        Ok(RecoveredLaw {
            scientific_derivation: derivation.scientific_identity(),
            law,
            descriptor: derivation.recovered_descriptor(),
            derivation: derivation_identity,
        })
    }
}

/// Evaluate the downstream effect on a recovered law, only after its population,
/// variables, derivation and support match the effect's handoff contract.
///
/// # Errors
///
/// No effect in the derivation (`recovery.invalid_query`), a law recovered by
/// another derivation, of another population, over other variables or without
/// strictly positive support (`recovery.handoff_mismatch`), an invalid request
/// (`recovery.invalid_query`) or cancellation (`recovery.budget`).
pub fn evaluate_recovered_effect(
    derivation: &RecoveryDerivation,
    recovered: &RecoveredLaw,
    request: Assignment,
    limits: ExactEvaluationLimits,
    ctx: &ExecutionContext,
) -> Result<ExactDistribution, RecoveryError> {
    let bound = RecoveredEffectBinding::new(derivation, recovered, ctx)?;
    bound.evaluate(request, limits, ctx)
}

pub(crate) struct RecoveredEffectBinding<'a> {
    effect: &'a RecoveredEffect,
    data: ExactTransportData,
    tolerance: LawTolerance,
}

impl<'a> RecoveredEffectBinding<'a> {
    pub(crate) fn new(
        derivation: &'a RecoveryDerivation,
        recovered: &RecoveredLaw,
        ctx: &ExecutionContext,
    ) -> Result<Self, RecoveryError> {
        use RecoveryDetail::{HandoffMismatch, InvalidQuery};
        let Some(effect) = derivation.effect() else {
            return Err(refuse(InvalidQuery, "the derivation identified no downstream effect"));
        };
        if recovered.derivation != derivation.identity() {
            return Err(refuse(HandoffMismatch, "the law was recovered by another derivation"));
        }
        let law = &recovered.law;
        if law.population() != derivation.query().population.as_ref() {
            return Err(refuse(HandoffMismatch, "the recovered law describes another population"));
        }
        let variables: Vec<VariableId> = law.axes().iter().map(|a| a.variable).collect();
        if variables != derivation.query().substantive() {
            return Err(refuse(HandoffMismatch, "the recovered law's variables are not X and O"));
        }
        if law.probabilities().iter().any(|p| *p <= 0.0) {
            return Err(refuse(
                HandoffMismatch,
                "the recovered law is not strictly positive; the effect's conditionals need support",
            ));
        }
        if ctx.cancellation.is_cancelled() {
            return Err(refuse(RecoveryDetail::Budget, "effect evaluation cancelled"));
        }
        let data = ExactTransportData::try_new(vec![law.clone()], law.probabilities().len().max(1))
            .map_err(|e| refuse(HandoffMismatch, e.to_string()))?
            .with_world_bound_leaves(vec![law.regime()]);
        Ok(Self { effect, data, tolerance: law.tolerance() })
    }

    pub(crate) fn evaluate(
        &self,
        request: Assignment,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<ExactDistribution, RecoveryError> {
        use RecoveryDetail::{Budget, InvalidQuery};
        if ctx.cancellation.is_cancelled() {
            return Err(refuse(Budget, "effect evaluation cancelled"));
        }
        let plan = ExactEvaluationPlan::compile(
            ExactEvaluationSpec {
                arena: self.effect.arena(),
                root: self.effect.root(),
                outcomes: self.effect.outcomes().to_vec().into(),
                request,
                limits,
                tolerance: self.tolerance,
            },
            self.data.clone(),
            ctx,
        )
        .map_err(|e| refuse(InvalidQuery, format!("effect request does not compile: {e}")))?;
        plan.evaluate(ctx).map_err(|e| {
            if ctx.cancellation.is_cancelled() {
                refuse(Budget, "effect evaluation cancelled")
            } else {
                refuse(InvalidQuery, format!("effect evaluation failed: {e}"))
            }
        })
    }
}
