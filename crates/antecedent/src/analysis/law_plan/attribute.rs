//! Terminal variance attribution over the joint draw columns retained by a graph.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_attribution::AttributionError;
use antecedent_attribution::variance_budget::{
    AlignedLayer, BudgetError, BudgetInputs, BudgetMode, BudgetOptions, BudgetState, LayerStanding,
    VarianceBudget, variance_budget,
};
use antecedent_core::{
    CanonicalWriter, CausalRng, ExecutionContext, SemanticDigest, reason_details,
};
use antecedent_stats::result_law::{AlignmentKey, DeclaredLaw, DrawsLaw, ResultLawError};
use serde::{Deserialize, Serialize};

use super::runner::{cancelled, reserve_cells, resource_limit};
use super::{NowcastRefusal, invalid, refusal};

/// A named layer and the columns of the joint draw law that represent it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttributionLayer {
    /// Name of the layer in the variance budget.
    pub name: String,
    /// Columns belonging to this layer.
    pub columns: Vec<String>,
}

/// The terminal variance budget over selected factors of the same joint draw law.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttributionDeclaration {
    /// Column whose variance is apportioned.
    pub outcome: String,
    /// Present layers, with their aligned factor columns.
    pub layers: Vec<AttributionLayer>,
    /// Seed for sampled permutations.
    pub seed: u64,
    /// Optional neighbourhood size. The kernel selects a default when absent.
    pub neighbours: Option<usize>,
}

pub(super) struct CompiledAttribution {
    seed: u64,
    outcome: usize,
    layers: Vec<(String, Vec<usize>)>,
    options: BudgetOptions,
}

impl AttributionDeclaration {
    pub(super) fn compile(&self, names: &[String]) -> Result<CompiledAttribution, NowcastRefusal> {
        let find = |name| names.iter().position(|candidate| candidate == name);
        let outcome = find(&self.outcome).ok_or_else(|| invalid("unknown attribution outcome"))?;
        if self.layers.is_empty() {
            return Err(absent_layer("declare at least one aligned factor"));
        }
        let mut layer_names = BTreeSet::new();
        let mut used = BTreeSet::from([outcome]);
        let layers = self
            .layers
            .iter()
            .map(|layer| {
                if layer.name.trim().is_empty() || !layer_names.insert(&layer.name) {
                    return Err(invalid("attribution layers need distinct non-empty names"));
                }
                if layer.columns.is_empty() {
                    return Err(absent_layer("every layer must name its factor columns"));
                }
                let columns = layer
                    .columns
                    .iter()
                    .map(|column| {
                        let index = find(column).ok_or_else(|| {
                            absent_layer(format!("factor column {column} is absent"))
                        })?;
                        if !used.insert(index) {
                            return Err(invalid(
                                "factor columns cannot be repeated or used as the outcome",
                            ));
                        }
                        Ok(index)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((layer.name.clone(), columns))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let options = BudgetOptions::new(self.seed);
        let options = self.neighbours.map_or(options, |count| options.with_neighbours(count));
        Ok(CompiledAttribution { seed: self.seed, outcome, layers, options })
    }
}

impl CompiledAttribution {
    pub(super) fn execute(
        &self,
        base: &DeclaredLaw,
        ctx: &ExecutionContext,
    ) -> Result<VarianceBudget, NowcastRefusal> {
        // A law that keeps no draws is sampled once, jointly, so the outcome and every layer
        // are aligned row by row; the rows follow the execution's composition draw count and
        // the stream follows the declared seed.
        let sampled;
        let joint = if let Some(draws) = base.law().as_draws() {
            draws
        } else {
            let rows = ctx.composition_interval_draws();
            let mut rng = CausalRng::from_seed(self.seed);
            let mut block = CanonicalWriter::new("antecedent.law_plan.attribution.sample.v1");
            block.word(self.seed).word(rows as u64);
            // One sample of the whole law: row i of every selected column is one realisation.
            sampled = base
                .law()
                .sample(rows, &mut rng, ctx)
                .map_err(|error| sampling_error(&error))?
                .with_alignment(AlignmentKey::DeclaredBlock(SemanticDigest::from_bytes(
                    block.finish(),
                )));
            &sampled
        };
        let cells = joint.values().len() as u64;
        let _lease = reserve_cells(ctx, cells, 24)?;
        let select = |columns: &[usize]| {
            let dimension = joint.dimension();
            let values = joint
                .values()
                .chunks_exact(dimension)
                .flat_map(|row| columns.iter().map(|&index| row[index]))
                .collect();
            DrawsLaw::new(
                values,
                columns.len(),
                joint.weights().map(<[f64]>::to_vec),
                *joint.alignment(),
            )
            .map_err(|error| invalid(error.to_string()))
        };
        let output = select(&[self.outcome])?;
        let layers = self
            .layers
            .iter()
            .map(|(name, columns)| Ok(AlignedLayer::new(name, select(columns)?)))
            .collect::<Result<Vec<_>, NowcastRefusal>>()?;
        let inputs = BudgetInputs::from_aligned(&output, &layers, Vec::new())
            .map_err(|error| budget_error(&error))?;
        variance_budget(&inputs, &self.options, ctx).map_err(|error| budget_error(&error))
    }
}

pub(super) fn content(budget: &VarianceBudget) -> SemanticDigest {
    let mut writer = CanonicalWriter::new("antecedent.law_plan.attribution.result.v1");
    writer.reals(&[
        budget.total_variance(),
        budget.output_variance(),
        budget.sum_of_shares(),
        budget.unattributed_variance(),
        budget.closure_residual(),
    ]);
    writer.text(match budget.state() {
        BudgetState::Apportioned => "apportioned",
        BudgetState::ZeroOutputVariance => "zero_output_variance",
        _ => "other",
    });
    let mode = match budget.mode() {
        BudgetMode::Exact => None,
        BudgetMode::Sampled { permutations } => Some(permutations as u64),
        _ => Some(0),
    };
    writer
        .opt_word(mode)
        .word(budget.neighbours() as u64)
        .word(budget.batches() as u64)
        .word(budget.seed());
    writer.ordered_items(budget.layers(), |writer, layer| {
        writer.text(layer.name()).text(match layer.standing() {
            LayerStanding::Apportioned => "apportioned",
            LayerStanding::IndependentAdditive => "independent_additive",
            LayerStanding::Unattributed => "unattributed",
            _ => "other",
        });
        writer.reals(&[layer.share(), layer.mc_stderr()]).opt_real(layer.batch_stderr());
    });
    writer.ordered_items(budget.dropped_columns(), |writer, column| {
        writer.text(&column.layer).word(column.column as u64);
    });
    SemanticDigest::from_bytes(writer.finish())
}

fn absent_layer(message: impl Into<String>) -> NowcastRefusal {
    refusal(
        antecedent_core::reason_code!("uncertainty_representation_insufficient"),
        reason_details::law_plan::LAYER_ABSENT,
        message,
    )
}

fn sampling_error(error: &ResultLawError) -> NowcastRefusal {
    match error {
        ResultLawError::Cancelled => cancelled(error.to_string()),
        ResultLawError::Admission { .. } => resource_limit(error.to_string()),
        _ => absent_layer(format!("the input law cannot be sampled to align draws: {error}")),
    }
}

fn budget_error(error: &BudgetError) -> NowcastRefusal {
    match error {
        BudgetError::Attribution(AttributionError::Cancelled) => cancelled(error.to_string()),
        BudgetError::Attribution(
            AttributionError::Budget { .. } | AttributionError::SizeLimit { .. },
        ) => resource_limit(error.to_string()),
        BudgetError::WeightedDraws { .. } | BudgetError::NotJointlyUsable { .. } => {
            absent_layer(error.to_string())
        }
        _ => invalid(error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_attribution::variance_budget::LayerDraws;
    #[test]
    fn fa7_attribution_layer_and_drop_coordinates() {
        let mut cases = Vec::new();
        for m in 0..16 {
            let output: Vec<_> = (0..128).map(f64::from).collect();
            let mut layers = Vec::new();
            for j in 0..2 {
                let name = if j == (m & 1) { "a" } else { "b" };
                let mut values = Vec::new();
                for i in 0..128 {
                    let mut pair =
                        [if j == ((m >> 1) & 1) { f64::from(i) } else { f64::from(i % 5) }, 0.];
                    if m & (4 << j) != 0 {
                        pair.reverse();
                    }
                    values.extend(pair);
                }
                layers.push(LayerDraws::new(name, 2, values).unwrap());
            }
            let inputs = BudgetInputs::new(output, layers, vec![]).unwrap();
            let b =
                variance_budget(&inputs, &BudgetOptions::new(1), &ExecutionContext::for_tests(1))
                    .unwrap();
            assert_eq!(b.dropped_columns().len(), 2);
            let key = (
                b.layers()
                    .iter()
                    .map(|l| {
                        (
                            l.name().to_owned(),
                            l.share().to_bits(),
                            l.mc_stderr().to_bits(),
                            l.batch_stderr().map(f64::to_bits),
                        )
                    })
                    .collect::<Vec<_>>(),
                b.dropped_columns().iter().map(|c| (c.layer.clone(), c.column)).collect::<Vec<_>>(),
            );
            cases.push((key, content(&b)));
        }
        for (a, x) in &cases {
            for (b, y) in &cases {
                assert_eq!(a == b, x == y);
            }
        }
    }
}
