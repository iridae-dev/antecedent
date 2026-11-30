//! Feature relevance under interventions.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{
    ComponentId, ExecutionContext, Intervention, ShapleyConfig, StreamDomain, Value, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_model::{CompiledCausalModel, MechanismWorkspace, sample_interventional};

use crate::coalition::Coalition;
use crate::error::AttributionError;
use crate::result::FeatureRelevance;
use crate::shapley::{CoalitionPayoff, estimate_shapley};

/// Shift, sampling and size limits of [`feature_relevance`].
#[derive(Debug, Clone, Copy)]
pub struct FeatureRelevanceOptions {
    /// Shift `δ` applied to each intervened feature, from its empirical mean.
    pub delta: f64,
    /// Monte Carlo samples per coalition value.
    pub n_samples: usize,
    /// Refuse more than this many features (exact Shapley is exponential in the count).
    pub max_features: usize,
}

/// Score interventional relevance of each `feature` for `outcome` via Shapley values.
///
/// For coalition `S`, `v(S) = E[Y | do(Xᵢ = μᵢ + δ ∀ i∈S)]` (features outside `S` free under
/// ancestral sampling). `δ` is the shift from each feature's empirical mean. Shapley values
/// `φᵢ` attribute the change from the empty intervention to intervening on all listed
/// features; the reported score is `|φᵢ|`.
///
/// # Errors
///
/// Sampling / size failures.
pub fn feature_relevance(
    model: &CompiledCausalModel,
    data: &TabularData,
    outcome: VariableId,
    features: &[VariableId],
    options: &FeatureRelevanceOptions,
    ctx: &ExecutionContext,
) -> Result<Vec<FeatureRelevance>, AttributionError> {
    let FeatureRelevanceOptions { delta, n_samples, max_features } = *options;
    if features.len() > max_features {
        return Err(AttributionError::SizeLimit {
            kind: "features",
            requested: features.len(),
            max: max_features,
        });
    }
    // A repeated feature would be two Shapley players that always move together, so each would
    // be credited half of the effect; the outcome cannot be intervened on to explain itself.
    for (i, feature) in features.iter().enumerate() {
        if *feature == outcome {
            return Err(AttributionError::invalid_input(
                "feature relevance cannot attribute the outcome to itself",
            ));
        }
        if features[..i].contains(feature) {
            return Err(AttributionError::invalid_input(
                "feature relevance features must be distinct",
            ));
        }
    }
    let outcome_dense =
        model.dense_of(outcome).ok_or_else(|| AttributionError::missing_var("outcome", outcome))?;

    let mut means = Vec::with_capacity(features.len());
    for &feat in features {
        let col = data.float64_values(feat)?;
        means.push(col.iter().sum::<f64>() / col.len().max(1) as f64);
    }

    let players: Vec<ComponentId> =
        features.iter().copied().map(ComponentId::from_variable).collect();
    let mut payoff = FeaturePayoff {
        model,
        features,
        means: &means,
        delta,
        outcome: outcome_dense,
        n_samples: n_samples.max(1),
        ctx,
        ws: MechanismWorkspace::default(),
        seed: 0xFEA7_u64,
    };
    let shapley = ShapleyConfig::exact();
    let est = estimate_shapley(&players, &shapley, &mut payoff, ctx)?;
    if est.values.iter().any(|v| !v.is_finite()) {
        return Err(AttributionError::invalid_input("feature relevance is not finite"));
    }
    let mut out: Vec<FeatureRelevance> = features
        .iter()
        .zip(est.values.iter())
        .map(|(&feature, &phi)| FeatureRelevance { feature, outcome, score: phi.abs() })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    Ok(out)
}

struct FeaturePayoff<'a> {
    model: &'a CompiledCausalModel,
    features: &'a [VariableId],
    means: &'a [f64],
    delta: f64,
    outcome: antecedent_graph::DenseNodeId,
    n_samples: usize,
    ctx: &'a ExecutionContext,
    ws: MechanismWorkspace,
    seed: u64,
}

impl CoalitionPayoff for FeaturePayoff<'_> {
    fn fork<'a>(&'a self) -> Option<Box<dyn CoalitionPayoff + Send + 'a>> {
        Some(Box::new(FeaturePayoff {
            model: self.model,
            features: self.features,
            means: self.means,
            delta: self.delta,
            outcome: self.outcome,
            n_samples: self.n_samples,
            ctx: self.ctx,
            ws: MechanismWorkspace::default(),
            seed: self.seed,
        }))
    }

    fn value(&mut self, coalition: &Coalition) -> Result<f64, AttributionError> {
        let mut interventions = Vec::new();
        for (i, &feat) in self.features.iter().enumerate() {
            if coalition.contains(i) {
                interventions.push(Intervention::set(feat, Value::f64(self.means[i] + self.delta)));
            }
        }
        // Common random numbers across coalitions (fixed seed).
        let mut rng = self.ctx.rng.stream_for(StreamDomain::Attribution, self.seed);
        let batch = sample_interventional(
            self.model,
            &interventions,
            self.n_samples,
            &mut rng,
            &mut self.ws,
            self.ctx,
        )?;
        let col = batch.column(self.outcome.as_usize())?;
        Ok(col.iter().sum::<f64>() / col.len().max(1) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use antecedent_core::{
        CausalSchemaBuilder, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    };
    use antecedent_data::column::{Float64Column, ValidityBitmap};
    use antecedent_data::{OwnedColumn, OwnedColumnarStorage};
    use antecedent_graph::{Dag, DenseNodeId};
    use antecedent_model::{MechanismRegistry, SelectionPolicy};

    #[test]
    fn shapley_relevance_ranks_causal_parent() {
        let n = 40usize;
        let mut b = CausalSchemaBuilder::new();
        b.add_variable(
            "x",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "z",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let xv: Vec<f64> = (0..n).map(|i| i as f64 * 0.1).collect();
        let zv: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.3).sin()).collect();
        let yv: Vec<f64> = xv.iter().zip(zv.iter()).map(|(x, _)| 3.0 * x).collect();
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(xv), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(1), Arc::from(zv), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(2), Arc::from(yv), validity).unwrap(),
            ),
        ];
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
        let mut g = Dag::with_variables(3);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        let compiled = CompiledCausalModel::compile(g).unwrap();
        let (store, _) = MechanismRegistry::standard()
            .assign_and_fit(&compiled, &data, SelectionPolicy::BestScore)
            .unwrap();
        let model = compiled.with_mechanisms(store);
        let scores = feature_relevance(
            &model,
            &data,
            VariableId::from_raw(2),
            &[VariableId::from_raw(0), VariableId::from_raw(1)],
            &FeatureRelevanceOptions { delta: 1.0, n_samples: 80, max_features: 8 },
            &ExecutionContext::for_tests(2),
        )
        .unwrap();
        // `y = 3x`: shifting the causal parent by δ = 1 moves E[Y] by about 3 (within the
        // sampling error of the fitted root law), while the non-parent `z` cannot move Y at all.
        // The fit of the exact relation `y = 3x` leaves a residual spread near 1e-9 (floating
        // point error of the least-squares solve, which differs by build profile), and the
        // intervention on `z` redraws that noise; the bound sits far below the parent's score.
        assert_eq!(scores[0].feature, VariableId::from_raw(0));
        assert_eq!(scores[1].feature, VariableId::from_raw(1));
        assert!(scores[0].score > 1.5 && scores[0].score < 4.5, "x score {}", scores[0].score);
        assert!(scores[1].score < 1e-6, "non-parent z score {}", scores[1].score);
    }
}
