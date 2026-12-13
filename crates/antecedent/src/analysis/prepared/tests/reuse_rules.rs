//! The prepared-study reuse rules the specification states, on the production operations.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint,
    SmallRoleSet, ValueType,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TableView, TabularData, ValidityBitmap,
};
use antecedent_graph::Dag;

use crate::Study;
use crate::analysis::builder::RefuteSuite;
use crate::strategy_table::EstimatorId;

fn table(effect: f64, extra: bool) -> TabularData {
    let n = 40;
    let mut builder = CausalSchemaBuilder::new();
    for (name, hint) in [
        ("t", RoleHint::TreatmentCandidate),
        ("y", RoleHint::OutcomeCandidate),
        ("z", RoleHint::Context),
    ] {
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    if extra {
        builder
            .add_variable(
                "w",
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let mut columns = Vec::new();
    for (name, shift) in [("t", 0.0), ("y", effect), ("z", 0.3)] {
        let values: Vec<f64> = (0..n)
            .map(|i| {
                let ti = f64::from(u32::try_from(i % 2).unwrap());
                let zi = (f64::from(u32::try_from(i * 37 % 101).unwrap()) - 50.0) / 50.0;
                match name {
                    "t" => ti,
                    "y" => shift * ti + zi,
                    _ => zi,
                }
            })
            .collect();
        columns.push(OwnedColumn::Float64(
            Float64Column::new(
                schema.id_of(name).unwrap(),
                Arc::from(values),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ));
    }
    if extra {
        let values = vec![0.0; n];
        columns.push(OwnedColumn::Float64(
            Float64Column::new(
                schema.id_of("w").unwrap(),
                Arc::from(values),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ));
    }
    TabularData::new(OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap())
}

fn prepared(data: &TabularData) -> crate::analysis::prepared::PreparedStudy {
    let graph =
        Dag::from_named_edges(data.schema(), &[("z", "t"), ("z", "y"), ("t", "y")]).unwrap();
    let query = AverageEffectQuery::with_levels(
        data.schema().id_of("t").unwrap(),
        data.schema().id_of("y").unwrap(),
        0.0,
        1.0,
    );
    Study::tabular(data.clone())
        .graph(graph)
        .query(query)
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ExecutionContext::for_tests(7))
        .unwrap()
}

#[test]
fn branch_rebind_and_retarget_follow_the_reuse_rule() {
    let ctx = ExecutionContext::for_tests(7);
    let data = table(2.0, false);
    let prepared = prepared(&data);

    let wrong = prepared.rebind_data(table(2.0, true), &ctx).expect_err("schema");
    assert!(
        wrong
            .to_string()
            .contains(antecedent_core::reason_details::prepared_refresh::SCHEMA_CHANGED),
        "{wrong}"
    );

    let series = antecedent_data::TimeSeriesData::from_f64_columns(
        [("t", &[0.0, 1.0][..]), ("y", &[0.0, 1.0][..])],
        1,
    )
    .unwrap();
    let modality = prepared.rebind_series(series, &ctx).expect_err("modality");
    assert!(
        modality
            .to_string()
            .contains(antecedent_core::reason_details::prepared_refresh::MODALITY_MISMATCH),
        "{modality}"
    );

    let branched = prepared.rebind_data(table(3.0, false), &ctx).expect("same schema");
    assert!(!branched.is_materialized(), "a changed source does not keep the fitted law");

    let same = prepared.rebind_data(data.clone(), &ctx).expect("the same source");
    assert!(
        same.is_materialized() || same.state.retained.is_some(),
        "rebinding the same source keeps the branch's checked operation"
    );

    let treatment = data.schema().id_of("t").unwrap();
    let rows =
        prepared.state.score_table.as_ref().map(|table| table.n_rows).unwrap_or(data.row_count());
    let illegal = prepared
        .retarget(&vec![1.0; rows], &[treatment], &ctx)
        .expect_err("depends_on names the treatment");
    assert!(!illegal.to_string().is_empty());

    let legal = prepared.retarget(&vec![1.0; rows], &[], &ctx);
    assert!(legal.is_ok(), "a legal retarget is a new result, not a refusal: {legal:?}");
}
