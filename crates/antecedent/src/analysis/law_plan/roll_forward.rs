//! Roll a retained Gaussian initial law forward through a declared state equation.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalWriter, ExecutionContext, SemanticDigest};
use antecedent_model::aggregate::{AggregateOperator, RowKind, RowSpec};
use antecedent_model::error::ModelError;
use antecedent_model::statespace::{
    FilterOptions, LatentLoading, ObservationDesign, Observations, PredictiveScope,
    StateSpaceModel, predictive_law,
};
use antecedent_stats::result_law::{
    ColumnCoordinate, Coordinates, DeclaredLaw, GaussianLaw, LawDeclaration, ObligationRef,
    OperationOrigin, Reading, Regime, ResultLaw, StateIndexedLaw, TableOperation,
};
use serde::{Deserialize, Serialize};

use super::{NowcastRefusal, admit_operation, details, invalid, refusal};
use crate::analysis::supplied_identity::{Declaration, Wire};

/// A linear-Gaussian transition out of a named initial state law.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RollForwardDeclaration {
    /// State coordinates in the same order as the initial law's columns.
    pub state_columns: Vec<String>,
    /// Number of transitions to the requested forecast.
    pub steps: usize,
    /// Row-major state transition matrix.
    pub transition: Vec<f64>,
    /// Row-major covariance of independent Gaussian innovations, shared across transitions.
    pub innovation_covariance: Vec<f64>,
    /// Optional additive intervention at each transition, in the order of the state columns.
    pub schedule: Option<Vec<Vec<f64>>>,
}

impl RollForwardDeclaration {
    pub(super) fn check(&self, names: &[String]) -> Result<(), NowcastRefusal> {
        let n = names.len();
        if self.state_columns != names || n == 0 || self.steps == 0 {
            return Err(invalid(
                "declare the input coordinates in order and at least one transition",
            ));
        }
        let square = n.checked_mul(n).ok_or_else(|| invalid("state dimension overflow"))?;
        if self.transition.len() != square || self.innovation_covariance.len() != square {
            return Err(invalid(
                "transition and innovation covariance must be square on the state columns",
            ));
        }
        if self.schedule.as_ref().is_some_and(|schedule| {
            schedule.len() != self.steps || schedule.iter().any(|row| row.len() != n)
        }) {
            return Err(invalid("supply one intervention vector per transition"));
        }
        Ok(())
    }

    pub(super) fn execute(
        &self,
        base: &DeclaredLaw,
        ctx: &ExecutionContext,
    ) -> Result<DeclaredLaw, NowcastRefusal> {
        self.roll(base, true, ctx)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "keeps the rollout state admission and law construction in evaluation order"
    )]
    fn roll(
        &self,
        base: &DeclaredLaw,
        supplied_state: bool,
        ctx: &ExecutionContext,
    ) -> Result<DeclaredLaw, NowcastRefusal> {
        admit_operation(TableOperation::RollForward, base)?;
        let antecedent_stats::result_law::ResultLaw::Gaussian(gaussian) = base.law() else {
            return Err(refusal(
                antecedent_core::reason_code!("uncertainty_representation_insufficient"),
                details::OPERATION_UNDECLARED,
                "linear-Gaussian rollout needs a Gaussian initial state law",
            ));
        };
        let initial = base.declaration();
        if !matches!(initial.reading(), Reading::Observational | Reading::Interventional) {
            return Err(invalid("a forward state cannot discard a counterfactual coupling"));
        }
        let columns = initial.coordinates();
        let first = columns.column(0).ok_or_else(|| invalid("missing state coordinate"))?;
        let quantity = first.quantity();
        let n = self.state_columns.len();
        for index in 0..n {
            let column =
                columns.column(index).ok_or_else(|| invalid("missing state coordinate"))?;
            let other = column.quantity();
            if (other.population, other.regime, other.horizon)
                != (quantity.population, quantity.regime, quantity.horizon)
            {
                return Err(refusal(
                    antecedent_core::reason_code!("quantity_semantics_mismatch"),
                    details::PARAMETER_INVALID,
                    "the initial state needs one population, regime and clock",
                ));
            }
        }
        let horizon =
            self.steps.checked_add(1).ok_or_else(|| invalid("forecast clock overflow"))?;
        let width = n.checked_mul(horizon).ok_or_else(|| invalid("forecast dimension overflow"))?;
        let work = (horizon as u64).saturating_mul((n as u64).saturating_pow(3));
        if work > ctx.composition_work_limit() {
            return Err(refusal(
                antecedent_core::reason_code!("execution_resource_limit"),
                details::RESOURCE_LIMIT,
                "forecast exceeds the composition work limit",
            ));
        }
        let mut identity = vec![0.0; self.transition.len()];
        for col in 0..n {
            identity[col * n + col] = 1.0;
        }
        let mut model = StateSpaceModel::new(
            n,
            n,
            self.transition.clone(),
            identity,
            self.innovation_covariance.clone(),
            gaussian.mean().to_vec(),
            gaussian.covariance().to_vec(),
        )
        .map_err(|error| model_error(&error))?;
        let mut regime = quantity.regime;
        if let Some(schedule) = &self.schedule {
            model =
                model.with_state_input(schedule.clone()).map_err(|error| model_error(&error))?;
            let digest = Declaration::new("antecedent.law_plan.roll_forward.schedule.v1")
                .field("prior_regime", &regime.identity())
                .field("offsets", &Wire(schedule))
                .finish();
            let next = Regime::with_schedule(SemanticDigest::from_bytes(digest));
            regime = regime.label().map_or(next, |label| next.labelled(*label));
        }
        let design = ObservationDesign::from_rows(&model, horizon, Vec::new())
            .map_err(|error| model_error(&error))?;
        let obs = Observations::all_missing(&design);
        let loading = LatentLoading::selection(n, &(0..n).collect::<Vec<_>>())
            .map_err(|error| model_error(&error))?;
        let output = AggregateOperator::from_rows(
            width,
            self.state_columns
                .iter()
                .enumerate()
                .map(|(index, name)| {
                    RowSpec::new(name, RowKind::Stock, vec![(index * horizon + self.steps, 1.0)])
                })
                .collect(),
        )
        .map_err(|error| model_error(&error))?;
        let result = predictive_law(
            &model,
            &design,
            &obs,
            &loading,
            &output,
            &PredictiveScope {
                population: quantity.population,
                regime,
                units: quantity.units,
                mechanism_version: model.identity(),
                evidence: initial.evidence().identities().to_vec(),
            },
            // Only the terminal law is published by a rollout.
            &FilterOptions::default().with_moments(false),
            ctx,
        )
        .map_err(|error| model_error(&error))?;
        let mut clock = CanonicalWriter::new("antecedent.law_plan.roll_forward.horizon.v1");
        clock.bytes(quantity.horizon.as_bytes()).word(self.steps as u64);
        let new_horizon = SemanticDigest::from_bytes(clock.finish());
        let output_columns = (0..n)
            .map(|index| {
                let column = columns.column(index).expect("input coordinates were checked");
                let mut quantity = *column.quantity();
                quantity.horizon = new_horizon;
                quantity.regime = regime;
                let mut projected =
                    ColumnCoordinate::new(quantity).with_variable(&self.state_columns[index]);
                if let Some(role) = column.role() {
                    projected = projected.with_role(role);
                }
                if let Some(transform) = column.transform() {
                    projected = projected.with_transform(*transform);
                }
                for event in column.conditioning() {
                    projected = projected.with_conditioning(*event);
                }
                projected
            })
            .collect();
        let coordinates =
            Coordinates::per_column(output_columns).map_err(|error| invalid(error.to_string()))?;
        let lineage = SemanticDigest::from_bytes(
            Declaration::new("antecedent.law_plan.roll_forward.v1")
                .field("base", &base.identity())
                .field("dynamics", &Wire(self))
                .finish(),
        );
        let reading =
            if regime.is_observed() { Reading::Observational } else { Reading::Interventional };
        let mut premises = vec![
            ObligationRef::new(lineage, "mechanism_constancy"),
            ObligationRef::new(lineage, "parameter_treatment"),
            ObligationRef::new(lineage, "model_correctness"),
        ];
        if supplied_state {
            premises.push(ObligationRef::new(
                base.identity(),
                antecedent_stats::result_law::INITIAL_STATE_KIND,
            ));
        }
        if self.schedule.is_some() {
            premises.push(ObligationRef::new(lineage, "temporal_structure"));
            premises.push(ObligationRef::new(lineage, "history_or_domain"));
        }
        let declaration =
            LawDeclaration::derived((initial, &base.identity()), &[], &lineage, &premises)
                .with_coordinates_and_reading(coordinates, reading)
                .map_err(|error| invalid(error.to_string()))?
                .with_provider(*result.declaration().provider())
                .with_source(*result.declaration().source());
        DeclaredLaw::new(result.law(), declaration, OperationOrigin::Form)
            .map_err(|error| invalid(error.to_string()))
    }

    /// The forecast when no initial state is supplied: the family `s -> N(c + A s, V)`.
    ///
    /// `template` supplies the coordinates and the Gaussian basis. Its mean and covariance
    /// are not the initial state. Supplying a state law to [`StateIndexedLaw::at`] is what
    /// turns the family into one law.
    ///
    /// # Errors
    /// The declaration is refused, `template` is not a Gaussian of the state dimension, or
    /// the state equation cannot be rolled.
    pub fn without_initial_state(
        &self,
        template: &DeclaredLaw,
        ctx: &ExecutionContext,
    ) -> Result<StateIndexedLaw, NowcastRefusal> {
        let ResultLaw::Gaussian(gaussian) = template.law() else {
            return Err(refusal(
                antecedent_core::reason_code!("uncertainty_representation_insufficient"),
                details::OPERATION_UNDECLARED,
                "a state-indexed forecast needs the Gaussian basis of its coordinates",
            ));
        };
        let n = gaussian.dimension();
        // This public entry bypasses LawPlan::compile. Validate the same
        // declaration before allocating the zero state or indexing matrices.
        let columns = template.declaration().coordinates();
        let names = (0..n)
            .map(|index| {
                columns
                    .column(index)
                    .and_then(|column| column.variable())
                    .map(str::to_owned)
                    .ok_or_else(|| invalid("a state template needs named coordinates"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.check(&names)?;
        let zero = GaussianLaw::new(vec![0.0; n], &vec![0.0; n * n], gaussian.basis())
            .map_err(|error| invalid(error.to_string()))?;
        let origin = DeclaredLaw::new(
            ResultLaw::Gaussian(zero),
            template.declaration().clone(),
            template.origin().clone(),
        )
        .map_err(|error| invalid(error.to_string()))?;
        let residual_law = self.roll(&origin, false, ctx)?;
        let ResultLaw::Gaussian(residual) = residual_law.law().clone() else {
            return Err(invalid("a linear rollout without an initial state is Gaussian"));
        };
        let loading = matrix_power(&self.transition, n, self.steps);
        StateIndexedLaw::new(residual_law.declaration().clone(), residual, loading, n)
            .and_then(|family| family.with_initial_template(template.declaration()))
            .map_err(|error| invalid(error.to_string()))
    }
}

fn matrix_power(matrix: &[f64], n: usize, steps: usize) -> Vec<f64> {
    let mut power = vec![0.0; n * n];
    for index in 0..n {
        power[index * n + index] = 1.0;
    }
    let mut next = vec![0.0; n * n];
    for _ in 0..steps {
        for row in 0..n {
            for col in 0..n {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += power[row * n + k] * matrix[k * n + col];
                }
                next[row * n + col] = sum;
            }
        }
        std::mem::swap(&mut power, &mut next);
    }
    power
}

fn model_error(error: &ModelError) -> NowcastRefusal {
    match error {
        ModelError::Cancelled => refusal(
            antecedent_core::reason_code!("cancelled_no_claim"),
            details::CANCELLED,
            error.to_string(),
        ),
        ModelError::ResourceLimit { .. } | ModelError::WorkLimit { .. } => refusal(
            antecedent_core::reason_code!("execution_resource_limit"),
            details::RESOURCE_LIMIT,
            error.to_string(),
        ),
        _ => invalid(error.to_string()),
    }
}
