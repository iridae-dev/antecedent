//! Every estimator-level coverage record describes a construction the facade reports.
//!
//! `crates/antecedent-estimate/src/calibration_coverage.rs` measures estimator
//! configurations directly, without a `Study`. Its records are keyed with the
//! facade construction listed in `common/estimator_level.rs`. This test runs
//! the facade with each of those configurations and checks that the runtime's
//! own calibration key is exactly that construction, so an estimator-level
//! record cannot describe an interval the facade reports differently.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::float_cmp, reason = "fixture values and categorical codes are compared exactly")]
#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use antecedent::{
    PublishedScalarUncertainty, RefuteSuite, Study,
};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::LinearAdjustmentAte;
use antecedent_graph::{Dag, DenseNodeId};

use common::calibration::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n,
    map_replicates, n_sim,
};
use common::calibration_bind::constructions;
use common::estimator_level::case_for;

const LINEAR_CELL_ID: &str = "AverageEffect/Dag/explicit/Frequentist/none";

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn table(columns: &[(&str, &[f64])]) -> TabularData {
    TabularData::from_f64_columns(columns.iter().map(|(name, col)| (*name, *col))).unwrap()
}

fn backdoor_dag() -> Dag {
    let mut dag = Dag::with_variables(3);
    dag.insert_directed(d(2), d(0)).unwrap();
    dag.insert_directed(d(2), d(1)).unwrap();
    dag.insert_directed(d(0), d(1)).unwrap();
    dag
}

fn ate_query() -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(v(0), v(1))
}

fn published_linear_trial(
    rows: usize,
    seed: u64,
) -> ((Construction, ScopeFacts, &'static str), (f64, f64)) {
    let [t, y, z] = common::static_dgp::estimator_level_linear_columns(rows, seed);
    let context = ExecutionContext::for_tests(seed);
    let data = table(&[("t", &t), ("y", &y), ("z", &z)]);
    let study = Study::tabular(data.clone())
        .graph(backdoor_dag())
        .query(ate_query())
        .estimator(LinearAdjustmentAte::default().with_bootstrap_replicates(0))
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let prepared = study.prepare(&context).unwrap();
    let result = prepared.estimate(&data, &context).unwrap();
    let owner = result.unit().expect("the measured interval has a producing unit");
    assert_eq!(owner.kind(), "matrix");
    assert_eq!(owner.record_id(), LINEAR_CELL_ID);
    let mut bases =
        constructions(&prepared.contract_for_result(&result).unwrap(), &result).into_iter();
    let basis = bases.next().expect("the public result reports a calibration basis");
    assert!(bases.next().is_none());
    let expected = case_for("linear_adjustment_analytic_ci_coverage").construction();
    assert_eq!(Construction { unit: None, ..basis.0.clone() }, expected);
    assert_eq!(basis.1.row_count, u64::try_from(rows).unwrap());
    assert_eq!(basis.2, "none");
    let effect = result.estimate().as_effect().unwrap();
    let published = PublishedScalarUncertainty::select(effect);
    assert_eq!(published.method.as_str(), basis.0.interval_method);
    assert_eq!(published.level.to_bits(), basis.0.reported_level.to_bits());
    (basis, published.interval(effect).expect("the published analytic interval"))
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn published_linear_adjustment_analytic_interval_coverage() {
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "published_linear_adjustment_analytic_interval_coverage",
            dgp: "published_linear_trial",
            interval: "analytic_se",
        },
        REPORTED_LEVEL,
    );
    let rows = grid_n(300);
    for ((construction, scope, validation), interval) in
        map_replicates(n_sim(), |rep| published_linear_trial(rows, 1000 + rep))
    {
        tally.bind_validation(&construction, scope, validation);
        tally.record(Some(interval), 2.0);
    }
    tally.assert();
}

