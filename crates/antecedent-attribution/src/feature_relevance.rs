//! Feature relevance under interventions.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{
    ComponentId, ExecutionContext, Intervention, ShapleyConfig, StreamDomain, Value, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_model::{
    CompiledCausalModel, InterventionOverlay, MechanismSlot, MechanismWorkspace, NodeEvaluation,
    NodeNoise, ParentBatch, ValueBatchMut, evaluate_node, sample_interventional,
};

use crate::coalition::Coalition;
use crate::error::AttributionError;
use crate::result::FeatureRelevance;
use crate::shapley::{CoalitionPayoff, estimate_shapley};

const FEATURE_SEED: u64 = 0xFEA7;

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
    feature_relevance_with_noise(model, data, outcome, features, options, ctx, None)
}

/// Reuse the identical seeded normal stream across feature-relevance mechanism refits.
#[doc(hidden)]
pub struct FeatureRelevanceNoise {
    normals: Vec<f64>,
    seed: u64,
}

impl FeatureRelevanceNoise {
    /// Prepare a bounded cache for a serial, unbounded static Gaussian refit.
    #[must_use]
    pub fn prepare(
        model: &CompiledCausalModel,
        samples: usize,
        ctx: &ExecutionContext,
    ) -> Option<Self> {
        let count = model.n_nodes().checked_mul(samples.max(1))?;
        if count > 1_000_000 || !Self::eligible(model, ctx) {
            return None;
        }
        let mut rng = ctx.rng.stream_for(StreamDomain::Attribution, FEATURE_SEED);
        Some(Self {
            normals: (0..count).map(|_| antecedent_kernels::standard_normal(&mut rng)).collect(),
            seed: ctx.rng.master_seed(),
        })
    }

    fn eligible(model: &CompiledCausalModel, ctx: &ExecutionContext) -> bool {
        ctx.memory_limit_bytes().is_none()
            && ctx.parallelism.max_threads.get() == 1
            && ctx.progress.is_none()
            && model
                .mechanisms
                .slots
                .iter()
                .all(|slot| matches!(slot, MechanismSlot::LinearGaussian { .. }))
    }
}

/// The normal feature-relevance calculation, with an optional exact seeded replay across refits.
/// # Errors
/// Sampling / size failures.
#[doc(hidden)]
pub fn feature_relevance_with_noise(
    model: &CompiledCausalModel,
    data: &TabularData,
    outcome: VariableId,
    features: &[VariableId],
    options: &FeatureRelevanceOptions,
    ctx: &ExecutionContext,
    noise: Option<&FeatureRelevanceNoise>,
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
        normals: noise
            .filter(|noise| {
                noise.seed == ctx.rng.master_seed()
                    && model.n_nodes().checked_mul(n_samples.max(1)) == Some(noise.normals.len())
                    && FeatureRelevanceNoise::eligible(model, ctx)
            })
            .map(|noise| noise.normals.as_slice()),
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
    normals: Option<&'a [f64]>,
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
            normals: self.normals,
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
        if let Some(normals) = self.normals {
            return self.replay_coalition(&interventions, normals);
        }
        let mut rng = self.ctx.rng.stream_for(StreamDomain::Attribution, FEATURE_SEED);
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

impl FeaturePayoff<'_> {
    fn replay_coalition(
        &mut self,
        interventions: &[Intervention],
        normals: &[f64],
    ) -> Result<f64, AttributionError> {
        let model = self.model;
        let rows = self.n_samples;
        let overlay = InterventionOverlay::from_interventions(model, interventions)?;
        let mut buffer = vec![0.0; normals.len()];
        let mut values = ValueBatchMut::new(rows, model.n_nodes(), &mut buffer)?;
        let mut parent_buffer = Vec::new();
        let mut noise = vec![0.0; rows];
        let mut normal_columns = normals.chunks_exact(rows);
        let mut policy_rng = self.ctx.rng.stream_for(StreamDomain::Attribution, FEATURE_SEED);
        for gather in overlay.gathers(model) {
            parent_buffer.resize(gather.n_parents() * rows, 0.0);
            gather.gather(values.values, rows, &mut parent_buffer);
            // Hard sets consume no random values. Every other node consumes one normal per row,
            // in the same execution order as the sampler, even when its fitted sigma is zero.
            if overlay.hard_set[gather.child.as_usize()].is_none() {
                let MechanismSlot::LinearGaussian { sigma, .. } =
                    model.mechanisms.get(gather.child)
                else {
                    return Err(AttributionError::Unsupported {
                        message: "feature relevance reads only fitted Gaussian mechanisms",
                    });
                };
                let column = normal_columns.next().ok_or_else(|| {
                    AttributionError::invalid_input(
                        "the normal draws cover fewer nodes than the model has",
                    )
                })?;
                for (value, normal) in noise.iter_mut().zip(column) {
                    *value = *sigma * *normal;
                }
            }
            evaluate_node(
                NodeEvaluation { model, overlay: &overlay, ctx: Some(self.ctx) },
                gather,
                ParentBatch { n_rows: rows, n_parents: gather.n_parents(), values: &parent_buffer },
                NodeNoise::Column { noise: &noise, policy_rng: &mut policy_rng },
                &mut values,
                &mut self.ws,
            )?;
        }
        let start = self.outcome.as_usize() * rows;
        Ok(values.values[start..start + rows].iter().sum::<f64>() / rows as f64)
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

    fn parent_and_unrelated_feature() -> (CompiledCausalModel, TabularData) {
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
            .assign_and_fit_kernel(&compiled, &data, SelectionPolicy::BestScore)
            .unwrap();
        (compiled.with_mechanisms(store), data)
    }

    #[test]
    fn shapley_relevance_ranks_causal_parent() {
        let (model, data) = parent_and_unrelated_feature();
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

    #[test]
    fn seeded_noise_replays_feature_relevance_across_refits_bit_for_bit() {
        let (model, data) = parent_and_unrelated_feature();
        let ctx = ExecutionContext::for_tests(2);
        let options = FeatureRelevanceOptions { delta: 1.0, n_samples: 80, max_features: 8 };
        let noise = FeatureRelevanceNoise::prepare(&model, options.n_samples, &ctx).unwrap();
        let outcome = VariableId::from_raw(2);
        let features = [VariableId::from_raw(0), VariableId::from_raw(1)];
        let scores = feature_relevance(&model, &data, outcome, &features, &options, &ctx).unwrap();
        let replay = feature_relevance_with_noise(
            &model,
            &data,
            outcome,
            &features,
            &options,
            &ctx,
            Some(&noise),
        )
        .unwrap();
        for (sampled, replayed) in scores.iter().zip(replay) {
            assert_eq!(sampled.feature, replayed.feature);
            assert_eq!(sampled.score.to_bits(), replayed.score.to_bits());
        }
        let new_store = model
            .mechanisms
            .with_replaced(
                DenseNodeId::from_raw(2),
                MechanismSlot::LinearGaussian { intercept: 0.3, coeffs: [2.4].into(), sigma: 0.65 },
            )
            .unwrap();
        let refit = model.with_mechanisms(new_store);
        let expected =
            feature_relevance(&refit, &data, outcome, &features, &options, &ctx).unwrap();
        for ctx in [&ctx, &ExecutionContext::for_tests(9)] {
            let replay = feature_relevance_with_noise(
                &refit,
                &data,
                outcome,
                &features,
                &options,
                ctx,
                Some(&noise),
            )
            .unwrap();
            let fresh =
                feature_relevance(&refit, &data, outcome, &features, &options, ctx).unwrap();
            for (fresh, replayed) in fresh.iter().zip(replay) {
                assert_eq!(fresh.feature, replayed.feature);
                assert_eq!(fresh.score.to_bits(), replayed.score.to_bits());
            }
        }
        assert_ne!(expected[0].score.to_bits(), scores[0].score.to_bits());
    }
}
