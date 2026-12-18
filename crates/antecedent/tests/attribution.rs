//! attribution conformance.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use antecedent::gcm::fit_gcm_in;
use antecedent::gcm::{
    DifferenceMeasure, DistributionChangeOptions, MechanismChangeMethod, StructureChangeOptions,
    attribute_distribution_change, attribute_structure_change, mechanism_change_detection,
    rank_root_causes,
};
use antecedent_core::{
    AllocationMethod, AttributionComponents, CachePolicy, CausalSchemaBuilder,
    ChangeAttributionQuery, ExecutionContext, MeasurementSpec, MechanismChangeQuery,
    PopulationSelector, RoleHint, ShapleyConfig, SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::column::{Float64Column, ValidityBitmap};
use antecedent_data::{OwnedColumn, OwnedColumnarStorage, TabularData};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::CompiledCausalModel;
use serde_json::Value;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/verification/conformance/attribution")
    .join(name)
    .join("expected.json")
}

fn two_period_chain() -> (CompiledCausalModel, TabularData) {
    let n = 80usize;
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
        "y",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    let schema = b.build().unwrap();
    let mut xv = Vec::new();
    let mut yv = Vec::new();
    for i in 0..n {
        let x = (i % 40) as f64 * 0.1;
        xv.push(x);
        yv.push(if i < 40 { 1.0 + 2.0 * x } else { 6.0 + 2.0 * x });
    }
    let validity = ValidityBitmap::all_valid(n);
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(xv), validity.clone()).unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(yv), validity).unwrap(),
        ),
    ];
    let data = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let mut g = Dag::with_variables(2);
    g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let fitted = fit_gcm_in(g, &data, &antecedent_core::ExecutionContext::for_tests(0)).unwrap();
    (fitted.model, data)
}

#[test]
fn distribution_change_y_shift_conformance() {
    let expected: Value =
        serde_json::from_str(&fs::read_to_string(fixture("distribution_change_y_shift")).unwrap())
            .unwrap();
    let (model, data) = two_period_chain();
    let query = ChangeAttributionQuery::new(
        VariableId::from_raw(1),
        PopulationSelector::TimeRange { start: 0, end: 40 },
        PopulationSelector::TimeRange { start: 40, end: 80 },
    )
    .with_components(AttributionComponents::Mechanisms)
    .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
    let mut ctx = ExecutionContext::for_tests(1);
    ctx.cache_policy = CachePolicy::enabled(Some(1_000_000));
    let opts =
        DistributionChangeOptions { measure: DifferenceMeasure::MeanDiff, n_samples: 400, seed: 2 };
    let result = attribute_distribution_change(&model, &data, &query, &opts, &ctx).unwrap();
    let min_change = expected["total_change_min"].as_f64().unwrap();
    assert!(
        result.total_change >= min_change,
        "total_change={} < {}",
        result.total_change,
        min_change
    );
    let y = result
        .contributions
        .iter()
        .find(|c| c.component.variable() == VariableId::from_raw(1))
        .expect("y");
    let x = result
        .contributions
        .iter()
        .find(|c| c.component.variable() == VariableId::from_raw(0))
        .map_or(0.0, |c| c.contribution.abs());
    assert!(y.contribution.abs() > x, "y={} x={}", y.contribution, x);
    // Known generating law: y's intercept shifts 1 -> 6 with x's law unchanged, so the mean
    // change is exactly 5 and belongs wholly to y's mechanism (the lower bound alone would pass
    // a wrong split).
    assert!((result.total_change - 5.0).abs() < 0.1, "total {}", result.total_change);
    assert!((y.contribution - 5.0).abs() < 0.1, "y {}", y.contribution);
    assert!(x < 0.1, "x {x}");
    let ranks = rank_root_causes(&result, &ctx).unwrap();
    assert_eq!(ranks[0].component.variable(), VariableId::from_raw(1));
}

/// The fixture's structural truth is exact: the Y intercept moves 1 -> 6 (slope 2 unchanged) and the
/// X mechanism is identical across periods, so the mean change is 5, all of it allocated to Y by
/// the two-player Shapley value (`assurance/verification/conformance/attribution/distribution_change_y_shift/reference.py`
/// enumerates both player orders). The lower-bound check above would also pass for a wrong 3.1.
#[test]
fn claims_03_distribution_change_y_shift_recovers_the_exact_five() {
    let (model, data) = two_period_chain();
    let query = ChangeAttributionQuery::new(
        VariableId::from_raw(1),
        PopulationSelector::TimeRange { start: 0, end: 40 },
        PopulationSelector::TimeRange { start: 40, end: 80 },
    )
    .with_components(AttributionComponents::Mechanisms)
    .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
    let mut ctx = ExecutionContext::for_tests(1);
    ctx.cache_policy = CachePolicy::enabled(Some(1_000_000));
    let opts =
        DistributionChangeOptions { measure: DifferenceMeasure::MeanDiff, n_samples: 400, seed: 2 };
    let result = attribute_distribution_change(&model, &data, &query, &opts, &ctx).unwrap();
    let contribution = |raw: u32| {
        result
            .contributions
            .iter()
            .find(|c| c.component.variable() == VariableId::from_raw(raw))
            .map_or(0.0, |c| c.contribution)
    };
    assert!((result.total_change - 5.0).abs() < 0.1, "total {}", result.total_change);
    assert!((contribution(1) - 5.0).abs() < 0.1, "y {}", contribution(1));
    assert!(contribution(0).abs() < 0.1, "x {}", contribution(0));
}

#[test]
fn mechanism_change_detect_conformance() {
    let expected: Value =
        serde_json::from_str(&fs::read_to_string(fixture("mechanism_change_detect")).unwrap())
            .unwrap();
    let (model, data) = two_period_chain();
    let q = MechanismChangeQuery::new(
        [VariableId::from_raw(0), VariableId::from_raw(1)],
        PopulationSelector::TimeRange { start: 0, end: 40 },
        PopulationSelector::TimeRange { start: 40, end: 80 },
        expected["significance_level"].as_f64().unwrap(),
        10,
    );
    let dets = mechanism_change_detection(
        &model,
        &data,
        &q,
        MechanismChangeMethod::MeanDiff,
        &ExecutionContext::for_tests(1),
    )
    .unwrap();
    let y = dets.iter().find(|d| d.variable == VariableId::from_raw(1)).unwrap();
    let x = dets.iter().find(|d| d.variable == VariableId::from_raw(0)).unwrap();
    assert!(y.changed, "{y:?}");
    // The x mechanism is identical across the periods, so it is not flagged.
    assert!(!x.changed, "{x:?}");
}

#[test]
fn mechanism_change_kernel_conformance() {
    let expected: Value = serde_json::from_str(
        &fs::read_to_string(fixture("mechanism_change_kernel_shift")).unwrap(),
    )
    .unwrap();
    let (model, data) = two_period_chain();
    let q = MechanismChangeQuery::new(
        [VariableId::from_raw(0), VariableId::from_raw(1)],
        PopulationSelector::TimeRange { start: 0, end: 40 },
        PopulationSelector::TimeRange { start: 40, end: 80 },
        expected["significance_level"].as_f64().unwrap(),
        10,
    );
    let dets = mechanism_change_detection(
        &model,
        &data,
        &q,
        MechanismChangeMethod::KernelTwoSample,
        &ExecutionContext::for_tests(1),
    )
    .unwrap();
    let y = dets.iter().find(|d| d.variable == VariableId::from_raw(1)).unwrap();
    let x = dets.iter().find(|d| d.variable == VariableId::from_raw(0)).unwrap();
    assert!(y.changed, "{y:?}");
    // The x mechanism is identical across the periods, so it is not flagged.
    assert!(!x.changed, "{x:?}");
    assert_eq!(&*y.method, expected["method"].as_str().unwrap());
}

#[test]
fn mechanism_change_change_point_conformance() {
    let expected: Value = serde_json::from_str(
        &fs::read_to_string(fixture("mechanism_change_change_point")).unwrap(),
    )
    .unwrap();
    let (model, data) = two_period_chain();
    let q = MechanismChangeQuery::new(
        [VariableId::from_raw(0), VariableId::from_raw(1)],
        PopulationSelector::TimeRange { start: 0, end: 40 },
        PopulationSelector::TimeRange { start: 40, end: 80 },
        expected["significance_level"].as_f64().unwrap(),
        10,
    );
    let dets = mechanism_change_detection(
        &model,
        &data,
        &q,
        MechanismChangeMethod::ChangePoint,
        &ExecutionContext::for_tests(1),
    )
    .unwrap();
    let y = dets.iter().find(|d| d.variable == VariableId::from_raw(1)).unwrap();
    let x = dets.iter().find(|d| d.variable == VariableId::from_raw(0)).unwrap();
    assert!(y.changed, "{y:?}");
    // The x mechanism is identical across the periods, so it is not flagged.
    assert!(!x.changed, "{x:?}");
    assert_eq!(&*y.method, expected["method"].as_str().unwrap());
}

fn parent_swap_graphs() -> (CompiledCausalModel, CompiledCausalModel, TabularData) {
    let n = 80usize;
    let mut b = CausalSchemaBuilder::new();
    for (name, role) in
        [("x", RoleHint::Context), ("z", RoleHint::Context), ("y", RoleHint::OutcomeCandidate)]
    {
        b.add_variable(
            name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(role),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let mut xv = Vec::new();
    let mut zv = Vec::new();
    let mut yv = Vec::new();
    for i in 0..n {
        let x = (i % 40) as f64 * 0.1;
        let z = ((i + 7) % 40) as f64 * 0.1;
        xv.push(x);
        zv.push(z);
        yv.push(if i < 40 { 1.0 + 2.0 * x } else { 8.0 + 3.0 * z });
    }
    let validity = ValidityBitmap::all_valid(n);
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(xv), validity.clone()).unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(zv), validity.clone()).unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(2), Arc::from(yv), validity).unwrap(),
        ),
    ];
    let data = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let mut g0 = Dag::with_variables(3);
    g0.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    let mut g1 = Dag::with_variables(3);
    g1.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    (CompiledCausalModel::compile(g0).unwrap(), CompiledCausalModel::compile(g1).unwrap(), data)
}

#[test]
fn structure_change_parent_swap_conformance() {
    let expected: Value =
        serde_json::from_str(&fs::read_to_string(fixture("structure_change_parent_swap")).unwrap())
            .unwrap();
    let (baseline, comparison, data) = parent_swap_graphs();
    let query = ChangeAttributionQuery::new(
        VariableId::from_raw(2),
        PopulationSelector::TimeRange { start: 0, end: 40 },
        PopulationSelector::TimeRange { start: 40, end: 80 },
    )
    .with_components(AttributionComponents::Structure)
    .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
    let mut ctx = ExecutionContext::for_tests(1);
    ctx.cache_policy = CachePolicy::enabled(Some(1_000_000));
    let opts =
        StructureChangeOptions { measure: DifferenceMeasure::MeanDiff, n_samples: 600, seed: 5 };
    let result =
        attribute_structure_change(&baseline, &comparison, &data, &query, &opts, &ctx).unwrap();
    let min_change = expected["total_change_min"].as_f64().unwrap();
    // Mean of y under the baseline fit: 1 + 2 * 1.95 = 4.9; under the comparison fit:
    // 8 + 3 * 1.95 = 13.85. The Monte-Carlo total (600 draws, observed 9.09) is within 0.5 of 8.95.
    assert!((result.total_change - 8.95).abs() < 0.5, "total {}", result.total_change);
    assert!(
        result.total_change.abs() >= min_change,
        "total_change={} < {}",
        result.total_change,
        min_change
    );
    let y = result
        .contributions
        .iter()
        .find(|c| c.component.variable() == VariableId::from_raw(2))
        .expect("y");
    assert_eq!(result.contributions.len(), 1);
    assert!(
        (y.contribution - result.total_change).abs() < 1e-6,
        "y={} total={}",
        y.contribution,
        result.total_change
    );
}
