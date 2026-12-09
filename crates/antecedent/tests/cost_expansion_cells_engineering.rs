//! Engineering tests of the surface `cost_expansion_cells.rs` covers. `cost_expansion_cells.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{RefuteSuite, Study, estimate_joint_cell_cost};
use antecedent_core::{AverageEffectQuery, CausalRng, ExecutionContext, StreamDomain, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::{DmlAte, DmlScore, FactorizedJointConfig, RidgeTuning};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;

const T1: u32 = 0;
const T2: u32 = 1;
const Y1: u32 = 2;
const Z: u32 = 3;

fn stream(seed: u64) -> CausalRng {
    ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0xD5)
}

/// Two binary treatments, one outcome, one confounder.
fn data_and_graph(n: usize, seed: u64) -> (TabularData, Dag) {
    let mut rng = stream(seed);
    let (mut t1, mut t2, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let zi = standard_normal(&mut rng);
        z[i] = zi;
        t1[i] = f64::from(rng.next_f64() < 1.0 / (1.0 + (0.2 - 0.8 * zi).exp()));
        t2[i] = f64::from(rng.next_f64() < 1.0 / (1.0 + (-0.1 + 0.6 * zi).exp()));
        y[i] = 2.0 * t1[i] + 0.5 * t2[i] + zi + 0.3 * standard_normal(&mut rng);
    }
    let data = TabularData::from_f64_columns([
        ("t1", t1.as_slice()),
        ("t2", t2.as_slice()),
        ("y1", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(4);
    for (from, to) in [(Z, T1), (Z, T2), (Z, Y1), (T1, Y1), (T2, Y1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    (data, graph)
}

fn ate(treatment: u32) -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(VariableId::from_raw(treatment), VariableId::from_raw(Y1))
}

fn study(
    data: &TabularData,
    graph: &Dag,
    estimator: impl Into<antecedent::EstimatorSpec>,
) -> Study {
    Study::tabular(data.clone())
        .graph(graph.clone())
        .query(ate(T1))
        .estimator(estimator)
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
}

fn study_cost(
    data: &TabularData,
    graph: &Dag,
    estimator: impl Into<antecedent::EstimatorSpec>,
) -> antecedent::CostEstimate {
    let ctx = ExecutionContext::for_tests(3);
    study(data, graph, estimator).prepare(&ctx).unwrap().estimate_cost().unwrap()
}

/// The DML score route counts its own folds: 7 folds of the AIPW score fit 7 propensity and 14
/// outcome models, the partially linear score 7 of each, and the executed run records 7 folds.
#[test]
fn dml_cost_uses_the_declared_folds_and_score() {
    let (data, graph) = data_and_graph(400, 5);
    let aipw = study_cost(&data, &graph, DmlAte::new().with_folds(7));
    assert_eq!(aipw.fit_route, "dml(score=aipw)");
    assert_eq!(aipw.crossfit_folds, Some(7));
    assert_eq!((aipw.propensity_fits_per_pass, aipw.outcome_fits_per_pass), (Some(7), Some(14)));
    let plr = study_cost(
        &data,
        &graph,
        DmlAte::new().with_score(DmlScore::PartiallyLinear).with_folds(7),
    );
    assert_eq!((plr.propensity_fits_per_pass, plr.outcome_fits_per_pass), (Some(7), Some(7)));
    assert!(aipw.seconds.is_none() && plr.seconds.is_none());

    let ctx = ExecutionContext::for_tests(5);
    let result = study(&data, &graph, DmlAte::new().with_folds(7)).run(&ctx).unwrap();
    assert_eq!(result.estimate().as_effect().unwrap().crossfit.folds, Some(7));
}

/// A declaration the fit refuses before any fit is refused by the cost too, never costed.
#[test]
fn a_declaration_the_fit_refuses_is_not_costed() {
    let config = FactorizedJointConfig::new(RidgeTuning::default());
    for orderings in [vec![], vec![vec![0, 1], vec![0, 1]], vec![vec![0, 0]]] {
        let error = estimate_joint_cell_cost(&config, 2, &orderings, None).unwrap_err();
        assert_eq!(
            error.reason_detail().as_deref(),
            Some(antecedent_core::reason_details::joint_cells::ORDERING),
            "{error}"
        );
    }
    let bad = FactorizedJointConfig { folds: 1, ..config };
    let error = estimate_joint_cell_cost(&bad, 2, &[vec![0, 1]], None).unwrap_err();
    assert_eq!(
        error.reason_detail().as_deref(),
        Some(antecedent_core::reason_details::joint_cells::CONFIG),
        "{error}"
    );
}
