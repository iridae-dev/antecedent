//! conformance pins: load every `assurance/verification/conformance/context/*/expected.json`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::path::PathBuf;
use std::sync::Arc;

use antecedent::discovery::{JpcmciPlus, Rpcmci, two_regime_half_split};
use antecedent::estimate::{
    ConditionalLinearAdjustment, TemporalLinearPredictor, TemporalMediationEstimator,
};
use antecedent_core::{
    CausalSchemaBuilder, ConditionalEffectQuery, ExecutionContext, KernelPolicy, Lag,
    MeasurementSpec, MediationContrast, MediationQuery, RoleHint, SmallRoleSet, Value, ValueType,
    VariableId,
};
use antecedent_data::{
    Float64Column, LaggedColumn, MultiEnvironmentData, OwnedColumn, OwnedColumnarStorage,
    SamplingRegularity, TableView, TabularData, TimeIndex, TimeSeriesData, ValidityBitmap,
};
use antecedent_discovery::{
    DiscoveryConstraints, DiscoveryWorkspace, MultiDatasetConstraints, PcmciPlus, SpaceDummyCiMode,
    TemporalConstraints,
};
use antecedent_expr::{CausalExprArena, IdentifiedEstimand};
use antecedent_test_support::load_expected_json;

fn fixture_dir(name: &str) -> PathBuf {
    let root = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/verification/conformance");
    // J/RPCMCI suites live under discovery/; mediation/conditional/prediction under context/.
    for area in ["context", "discovery"] {
        let cand = root.join(area).join(name);
        if cand.join("expected.json").exists() {
            return cand;
        }
    }
    root.join("context").join(name)
}

fn toy_env(n: usize, seed: f64) -> TimeSeriesData {
    let mut b = CausalSchemaBuilder::new();
    for name in ["x", "y"] {
        b.add_variable(
            name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 1..n {
        x[t] = 0.5 * x[t - 1] + 0.1 * ((t as f64) + seed).sin();
        y[t] = 0.7 * x[t] + 0.2 * y[t - 1] + 0.05 * ((t as f64) + seed).cos();
    }
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(x), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(y), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

/// Homogeneous within each half, opposite contemporaneous sign across the split.
fn two_regime_toy(n: usize) -> TimeSeriesData {
    let mut b = CausalSchemaBuilder::new();
    for name in ["x", "y"] {
        b.add_variable(
            name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mid = n / 2;
    for t in 1..n {
        if t < mid {
            x[t] = 0.6 * x[t - 1] + 0.05 * (t as f64).sin();
            y[t] = 0.5 * x[t] + 0.1 * y[t - 1];
        } else {
            x[t] = 0.2 * x[t - 1] + 0.05 * (t as f64).cos();
            y[t] = -0.4 * x[t] + 0.1 * y[t - 1];
        }
    }
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(x), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(y), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

#[test]
fn jpcmci_plus_two_env_pin() {
    let expected = load_expected_json(&fixture_dir("jpcmci_plus_two_env"));
    let multi =
        MultiEnvironmentData::try_new(Arc::from([toy_env(160, 0.0), toy_env(160, 1.0)])).unwrap();
    assert!(multi.env_count() >= expected["min_envs"].as_u64().unwrap() as usize);
    let vars = [VariableId::from_raw(0), VariableId::from_raw(1)];
    let alg = JpcmciPlus::new().with_fdr(false).with_constraints(DiscoveryConstraints {
        temporal: TemporalConstraints { max_lag: Lag::from_raw(1), min_lag: Lag::CONTEMPORANEOUS },
        alpha: 0.25,
        max_cond_size: 2,
        ..DiscoveryConstraints::default()
    });
    let mut ws = DiscoveryWorkspace::default();
    let result = alg.run_kernel(&multi, &vars, &mut ws, &ExecutionContext::for_tests(1)).unwrap();
    assert_eq!(result.algorithm.id.as_ref(), expected["algorithm_id"].as_str().unwrap());
    assert!(result.evidence.graph.node_count() >= expected["min_nodes"].as_u64().unwrap() as usize);
    assert!(result.diagnostics.iter().any(|d| d.code.as_ref() == "jpcmci_plus.pooled_frame"));
    assert!(
        result.evidence.links.len() >= expected["min_links"].as_u64().unwrap_or(1) as usize,
        "expected at least one retained link, got {}",
        result.evidence.links.len()
    );
    if expected["require_true_edge_subset"].as_bool() == Some(true) {
        let recovered: std::collections::BTreeSet<(u32, u32, u32)> = result
            .evidence
            .links
            .iter()
            .map(|s| (s.link.source.raw(), s.link.source_lag.raw(), s.link.target.raw()))
            .collect();
        for edge in expected["true_links"].as_array().unwrap() {
            let src = edge["source"].as_u64().unwrap() as u32;
            let slag = edge["source_lag"].as_u64().unwrap() as u32;
            let tgt = edge["target"].as_u64().unwrap() as u32;
            let forward = (src, slag, tgt);
            let reverse = (tgt, slag, src);
            let ok = recovered.contains(&forward) || (slag == 0 && recovered.contains(&reverse));
            assert!(ok, "missing true link {forward:?} in {recovered:?}");
        }
    }
}

#[test]
fn jpcmci_plus_space_dummy_mv_pin() {
    let expected = load_expected_json(&fixture_dir("jpcmci_plus_two_env_space_dummy_mv"));
    let multi = MultiEnvironmentData::try_new(Arc::from([
        toy_env(180, 0.0),
        toy_env(180, 1.0),
        toy_env(180, 2.0),
    ]))
    .unwrap();
    assert!(multi.env_count() >= expected["min_envs"].as_u64().unwrap() as usize);
    let vars = [VariableId::from_raw(0), VariableId::from_raw(1)];
    let alg = JpcmciPlus::new().with_fdr(false).with_constraints(DiscoveryConstraints {
        temporal: TemporalConstraints { max_lag: Lag::from_raw(1), min_lag: Lag::CONTEMPORANEOUS },
        alpha: 0.1,
        max_cond_size: 2,
        multi_dataset: MultiDatasetConstraints {
            include_space_dummy: expected["include_space_dummy"].as_bool().unwrap_or(true),
            space_dummy_ci: SpaceDummyCiMode::MultivariateBlock,
            ..MultiDatasetConstraints::default()
        },
        ..DiscoveryConstraints::default()
    });
    let mut ws = DiscoveryWorkspace::default();
    let result = alg.run_kernel(&multi, &vars, &mut ws, &ExecutionContext::for_tests(31)).unwrap();
    assert_eq!(result.algorithm.id.as_ref(), expected["algorithm_id"].as_str().unwrap());
    assert!(result.evidence.graph.node_count() >= expected["min_nodes"].as_u64().unwrap() as usize);
    assert!(
        result.evidence.links.len() >= expected["min_links"].as_u64().unwrap_or(1) as usize,
        "expected at least one retained link, got {}",
        result.evidence.links.len()
    );
    if expected["require_multivariate_diagnostic"].as_bool() == Some(true) {
        assert!(
            result.diagnostics.iter().any(|d| d.code.as_ref() == "jpcmci_plus.pooled_frame"),
            "expected the pooled-frame diagnostic; got {:?}",
            result.diagnostics
        );
        assert!(
            result.algorithm.config.as_ref().contains("space_dummy_ci=MultivariateBlock"),
            "the multivariate block test is recorded in the algorithm configuration"
        );
    }
    let observed_pairs: std::collections::BTreeSet<(u32, u32, u32)> = result
        .evidence
        .links
        .iter()
        .filter(|s| s.link.source.raw() < 2 && s.link.target.raw() < 2)
        .map(|s| (s.link.source.raw(), s.link.source_lag.raw(), s.link.target.raw()))
        .collect();
    // Truth of toy_env: y_t = 0.7 x_t + ..., a contemporaneous x -> y link (either orientation
    // of the contemporaneous pair counts).
    assert!(
        observed_pairs.contains(&(0, 0, 1)) || observed_pairs.contains(&(1, 0, 0)),
        "the true contemporaneous x-y link is missing: {observed_pairs:?}"
    );
    let max_space = expected["max_logical_space_dummy_ids"].as_u64().unwrap_or(1) as usize;
    let space_ids: std::collections::BTreeSet<u32> = result
        .evidence
        .links
        .iter()
        .flat_map(|s| [s.link.source.raw(), s.link.target.raw()])
        .filter(|&id| id >= 2)
        .collect();
    assert!(
        space_ids.len() <= max_space,
        "MV mode must collapse to ≤{max_space} logical space-dummy id(s); got {space_ids:?}"
    );
    assert!(
        result.algorithm.config.as_ref().contains("space_dummy_ci=MultivariateBlock"),
        "config={}",
        result.algorithm.config
    );
}

#[test]
fn rpcmci_two_regime_pin() {
    let expected = load_expected_json(&fixture_dir("rpcmci_two_regime"));
    // Distinct dynamics per half so caller-supplied labels are meaningful; keep
    // alternating off (product contract: explicit regime labels).
    let data = two_regime_toy(200);
    let vars = [VariableId::from_raw(0), VariableId::from_raw(1)];
    let assign = two_regime_half_split(data.row_count());
    let alg = Rpcmci::new().with_min_regime_len(40).with_alternating_iters(0).with_pcmci_plus(
        PcmciPlus::new().with_fdr(false).with_constraints(DiscoveryConstraints {
            temporal: TemporalConstraints {
                max_lag: Lag::from_raw(1),
                min_lag: Lag::CONTEMPORANEOUS,
            },
            alpha: 0.25,
            max_cond_size: 2,
            ..DiscoveryConstraints::default()
        }),
    );
    let mut ws = DiscoveryWorkspace::default();
    let result =
        alg.run_kernel(&data, &vars, &assign, &mut ws, &ExecutionContext::for_tests(2)).unwrap();
    assert_eq!(result.algorithm.id.as_ref(), expected["algorithm_id"].as_str().unwrap());
    assert_eq!(result.graphs.graphs.len(), expected["n_regimes"].as_u64().unwrap() as usize);
    let min_nodes = expected["min_nodes_per_regime"].as_u64().unwrap_or(2) as usize;
    for (i, (_regime, g)) in result.graphs.graphs.iter().enumerate() {
        assert!(g.node_count() >= min_nodes, "regime {i} node_count too small");
    }
    for (i, regime) in result.per_regime.iter().enumerate() {
        let links: Vec<_> = regime
            .evidence
            .links
            .iter()
            .map(|s| (s.link.source.raw(), s.link.source_lag.raw(), s.link.target.raw()))
            .collect();
        // The generator links x to y contemporaneously in both halves (coefficient +0.5 and
        // -0.4), so each regime's graph must retain exactly that link and no lagged one.
        assert!(
            links.contains(&(0, 0, 1)) || links.contains(&(1, 0, 0)),
            "regime {i} lost the contemporaneous x-y link: {links:?}"
        );
        assert!(links.iter().all(|&(_, lag, _)| lag == 0), "regime {i} spurious lag: {links:?}");
    }
}

#[test]
fn temporal_mediation_numeric_pin() {
    let expected = load_expected_json(&fixture_dir("temporal_mediation"));
    let mediated_min = expected["mediated_min"].as_f64().unwrap();
    let decomp_tol = expected["decomposition_tol"].as_f64().unwrap();
    let n = 300usize;
    let mut b = CausalSchemaBuilder::new();
    for name in ["t", "m", "y"] {
        b.add_variable(
            name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let mut t = vec![0.0; n];
    let mut m = vec![0.0; n];
    let mut y = vec![0.0; n];
    for i in 1..n {
        t[i] = 0.3 * t[i - 1] + 0.1 * (i as f64).sin();
        m[i] = 0.8 * t[i - 1] + 0.05 * (i as f64).cos();
        y[i] = 0.5 * m[i] + 0.2 * t[i - 1] + 0.02 * (i as f64).sin();
    }
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(t), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(m), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(2), Arc::from(y), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    let data = TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap();
    let q = MediationQuery::binary(
        VariableId::from_raw(0),
        VariableId::from_raw(2),
        [VariableId::from_raw(1)],
        MediationContrast::Mediated,
    );
    let mut arena = CausalExprArena::new();
    let functional =
        arena.frontdoor_ate(q.treatment, q.outcome, &q.mediators, Value::f64(1.0), Value::f64(0.0));
    let estimand = IdentifiedEstimand::frontdoor(
        "temporal_mediation.mediated",
        Arc::clone(&q.mediators),
        functional,
    );
    let est = TemporalMediationEstimator::new()
        .estimate_kernel(&data, &estimand, &q, &ExecutionContext::for_tests(3))
        .unwrap();
    assert!(est.mediated.unwrap() > mediated_min);
    assert!((est.total.unwrap() - est.direct.unwrap() - est.mediated.unwrap()).abs() < decomp_tol);
}

#[test]
fn conditional_effect_pin() {
    let expected = load_expected_json(&fixture_dir("conditional_effect"));
    let ate_target = expected["ate_target"].as_f64().unwrap();
    let ate_tol = expected["ate_tol"].as_f64().unwrap();
    let n = 200usize;
    let mut b = CausalSchemaBuilder::new();
    for name in ["t", "y", "w"] {
        b.add_variable(
            name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let t: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
    let w: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
    let y: Vec<f64> =
        t.iter().zip(w.iter()).map(|(&ti, &wi)| 1.0 + 2.0 * ti + 0.5 * ti * wi).collect();
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(t), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(y), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(2), Arc::from(w), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    let data = TabularData::new(storage);
    let q = antecedent_core::AverageEffectQuery::binary_ate(
        VariableId::from_raw(0),
        VariableId::from_raw(1),
    )
    .with_effect_modifiers([VariableId::from_raw(2)]);
    let cq = ConditionalEffectQuery::try_new(q).unwrap();
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from([]),
        antecedent_expr::ExprId::from_raw(0),
    );
    let est = ConditionalLinearAdjustment::new()
        .estimate_kernel(&data, &estimand, &cq, &ExecutionContext::for_tests(4))
        .unwrap();
    assert!((est.ate - ate_target).abs() < ate_tol);
    // Noise-free interaction law with modifier mean exactly 2: the marginal contrast is
    // 2 + 0.5 * 2 = 3 up to round-off, so the 0.3 band is not what separates a correct
    // modifier-averaged effect from the main-effect-only answer (2) or an unweighted one.
    assert!((est.ate - (2.0 + 0.5 * 2.0)).abs() < 1e-8, "conditional ATE {}", est.ate);
}

#[test]
fn prediction_smoke_pin() {
    let expected = load_expected_json(&fixture_dir("prediction_smoke"));
    let target = expected["mean_prediction_target"].as_f64().unwrap();
    let tol = expected["tol"].as_f64().unwrap();
    let n = 80usize;
    let mut b = CausalSchemaBuilder::new();
    for name in ["x", "y"] {
        b.add_variable(
            name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 1..n {
        x[t] = 0.5 * x[t - 1] + 0.1;
        y[t] = 2.0 * x[t - 1] + 0.01;
    }
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(x), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(y), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    let data = TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap();
    let policy = KernelPolicy::default_policy();
    let pred = TemporalLinearPredictor::fit_kernel(
        &data,
        VariableId::from_raw(1),
        [LaggedColumn { variable: VariableId::from_raw(0), lag: Lag::from_raw(1) }],
        &policy,
    )
    .unwrap();
    let yhat =
        pred.predict_conditional_kernel(&data, VariableId::from_raw(0), 1.0, &policy).unwrap();
    // The data are noise free, so the least-squares lag-1 line is Y = 0.01 + 2 X exactly and
    // every conditional prediction at X = 1 equals the closed-form 2.01 up to round-off.
    assert!(!yhat.is_empty());
    assert!((target - (0.01 + 2.0 * 1.0)).abs() < 1e-12, "fixture target is the closed form");
    for (row, value) in yhat.iter().enumerate() {
        assert!((value - target).abs() < tol, "row {row}: {value} vs {target}");
    }
}
