//! Engineering tests of the surface `pooled_structure_and_prior_selection.rs` covers. `pooled_structure_and_prior_selection.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "these tests call the direct discovery functions the compiled route is compared with"
)]
#![allow(clippy::cast_possible_truncation, reason = "small graph node counts")]
#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "integration test with a planted truth and a hand-composed reference"
)]
mod common;

use std::sync::Arc;

use antecedent::discovery::{BayesianDiscoverParams, EdgePriors, GraphPrior};
use antecedent::inference::{AlphaCriterion, AlphaSelectionOptions};
use antecedent::{AverageEffectQuery, DiscoverySpec, OutcomePriorSelection, RefuteSuite, Study};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_prob::{
    ExternalPriorSource, ExternalPriorWeight, GaussianCoefficientPrior, PriorSet, PriorSpec,
};
use common::measurement::{gaussian, uniform};

const ROWS: usize = 2_000;
const TABLES: usize = 4;

fn v(raw: usize) -> VariableId {
    VariableId::from_raw(u32::try_from(raw).unwrap())
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn variables() -> Vec<VariableId> {
    vec![v(0), v(1), v(2)]
}

/// `z -> t -> y` and `z -> y`, with the effect of `t` equal to `1 + 0.5 z`.
fn table(seed: u64) -> TabularData {
    let mut normal = gaussian(seed);
    let mut next = uniform(seed, 1);
    let z: Vec<f64> = (0..ROWS).map(|_| normal()).collect();
    let t: Vec<f64> =
        z.iter().map(|&zi| f64::from(u8::from(next() < 1.0 / (1.0 + (-0.8 * zi).exp())))).collect();
    let y: Vec<f64> =
        (0..ROWS).map(|i| 0.5 * z[i] + t[i] * (1.0 + 0.5 * z[i]) + 0.5 * normal()).collect();
    TabularData::from_f64_columns([("z", z.as_slice()), ("t", t.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

fn tables() -> Vec<TabularData> {
    (0..TABLES as u64).map(|k| table(300 + k)).collect()
}

fn params() -> BayesianDiscoverParams {
    BayesianDiscoverParams {
        prior: GraphPrior::uniform()
            .with_edge_priors(EdgePriors::new(vec![(v(1), v(2), 0.5), (v(2), v(1), 0.02)])),
        ..BayesianDiscoverParams::default()
    }
}

fn dag(edges: &[(usize, usize)]) -> Dag {
    let mut dag = Dag::with_variables(3);
    for &(a, b) in edges {
        dag.insert_directed(DenseNodeId::from_raw(a as u32), DenseNodeId::from_raw(b as u32))
            .unwrap();
    }
    dag
}

// ---- pooled provenance --------------------------------------------------------------------

#[test]
fn a_method_that_lists_no_graphs_does_not_pool() {
    let spec = DiscoverySpec::exact_dag_marginals(params());
    assert!(spec.pooled_posterior(&tables(), &variables(), None, &ctx()).is_err());
}

// ---- alpha selection in the study ---------------------------------------------------------

fn gaussian_prior(mean: Vec<f64>, variance: Vec<f64>) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
        mean: Arc::from(mean),
        variance: Arc::from(variance),
    }));
    prior
}

fn source(id: &str, mean: [f64; 2], variance: [f64; 2]) -> ExternalPriorSource {
    ExternalPriorSource {
        id: Arc::from(id),
        prior: gaussian_prior(mean.to_vec(), variance.to_vec()),
        weight: ExternalPriorWeight::power(1.0).unwrap(),
        ess: None,
    }
}

fn names() -> Vec<Arc<str>> {
    vec![Arc::from("intercept"), Arc::from("coef_z")]
}

fn selection(sources: Vec<ExternalPriorSource>) -> OutcomePriorSelection {
    OutcomePriorSelection::new(
        sources,
        gaussian_prior(vec![0.0; 2], vec![100.0; 2]),
        names(),
        AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes),
    )
    .unwrap()
}

/// The pooled regression of `y` on `(1, z)` has intercept about 0.5 and slope about 0.75.
fn concordant() -> ExternalPriorSource {
    source("concordant", [0.5, 0.75], [0.01, 0.01])
}

fn discrepant() -> ExternalPriorSource {
    source("discrepant", [6.0, -4.0], [0.01, 0.01])
}

#[test]
fn a_discrepant_source_is_discounted_below_a_concordant_one() {
    let data = table(78);
    let kept = selection(vec![concordant()]).resolve_in(&data, v(2), &ctx()).unwrap();
    let dropped = selection(vec![discrepant()]).resolve_in(&data, v(2), &ctx()).unwrap();
    assert!(
        dropped.report.selected_alpha < kept.report.selected_alpha,
        "discrepant {} against concordant {}",
        dropped.report.selected_alpha,
        kept.report.selected_alpha
    );
    // A coefficient that names no column of the table is refused.
    let bad = OutcomePriorSelection::new(
        vec![concordant()],
        gaussian_prior(vec![0.0; 2], vec![100.0; 2]),
        vec![Arc::from("intercept"), Arc::from("coef_missing")],
        AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes),
    )
    .unwrap();
    assert!(bad.resolve_in(&data, v(2), &ctx()).is_err());
}

#[test]
fn a_selection_beside_another_prior_or_estimator_is_refused() {
    let data = table(80);
    let refused = Study::tabular(data)
        .graph(dag(&[(0, 1), (0, 2), (1, 2)]))
        .refute(RefuteSuite::None)
        .outcome_prior_selection(selection(vec![concordant()]))
        .query(AverageEffectQuery::binary_ate(v(1), v(2)))
        .build();
    assert!(refused.is_err(), "no AipwAte or DmlAte estimator carries the selected prior");
}
