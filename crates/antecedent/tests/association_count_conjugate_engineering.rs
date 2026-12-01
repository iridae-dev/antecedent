//! Engineering tests of the surface `association_count_conjugate.rs` covers. `association_count_conjugate.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "fixture counts convert exactly and exact constants are compared"
)]

use antecedent::inference::{BetaHyperparameters, GammaHyperparameters, PriorSet, PriorSpec};
use antecedent::{
    AssociationFunctional, AssociationQuery, BayesianConfig, CausalQuery,
    InferenceMode, Study,
};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn ctx(seed: u64) -> ExecutionContext {
    ExecutionContext::for_tests(seed)
}

fn beta(alpha: f64, beta: f64) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::Beta(BetaHyperparameters { alpha, beta }));
    prior
}

fn gamma(shape: f64, rate: f64) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::Gamma(GammaHyperparameters { shape, rate }));
    prior
}

fn study(data: TabularData, query: AssociationQuery, prior: PriorSet) -> Study {
    Study::tabular(data)
        .query(CausalQuery::Association(query))
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().prior(prior)))
        .build()
        .unwrap()
}

/// Two cells (`x = 0`, `x = 1`) of 40 and 60 rows whose outcome exceeds 0.5 in 15 and 45 rows.
fn exceedance_table() -> (TabularData, [(u64, u64); 2]) {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (level, rows, above) in [(0.0, 40, 15), (1.0, 60, 45)] {
        for i in 0..rows {
            x.push(level);
            y.push(if i < above { 0.8 + 0.001 * f64::from(i) } else { 0.1 + 0.001 * f64::from(i) });
        }
    }
    (TabularData::from_f64_columns([("x", &x[..]), ("y", &y[..])]).unwrap(), [(15, 40), (45, 60)])
}

#[test]
fn a_prior_of_the_wrong_family_or_a_continuous_conditional_mean_is_refused_with_the_next_attempt() {
    let (data, _) = exceedance_table();
    // A Gamma prior has no reading of an exceedance probability.
    let exceedance =
        AssociationQuery::new(v(1), [v(0)]).with_functional(AssociationFunctional::exceedance(0.5));
    let refused = study(data.clone(), exceedance, gamma(2.0, 1.0)).run(&ctx(4)).unwrap_err();
    assert!(refused.to_string().contains("Beta prior"), "{refused}");
    // A continuous outcome's conditional mean has no count posterior.
    let mean =
        AssociationQuery::new(v(1), [v(0)]).with_functional(AssociationFunctional::Conditional);
    let refused = study(data, mean, beta(2.0, 3.0)).run(&ctx(4)).unwrap_err();
    assert!(refused.to_string().contains("Next attempt"), "{refused}");
}
