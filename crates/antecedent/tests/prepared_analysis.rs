//! Prepared analysis re-estimate conformance (backlog B).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::sync::Arc;

use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, IdentifierId, InferenceMode, RefuteSuite, Study,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, CausalSchemaBuilder, ConditionalEffectQuery, ExecutionContext,
    Intervention, InterventionalDistributionQuery, Lag, MeasurementSpec, MediationContrast,
    MediationQuery, PathSpecificEffectQuery, RoleHint, SmallRoleSet, Value, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TabularData, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_graph::{Admg, Dag, DenseNodeId, TemporalDag, ensure_lagged};

#[path = "fixtures_common/mod.rs"]
mod common;

// The confounded static ATE study five suites run, in one owner.

// -- ConditionalEffect / PathSpecific / InterventionalDistribution staging -----------------

/// Deterministic 3-column continuous fixture (no RNG): `t -> y <- w` interaction table.
fn conditional_effect_fixture() -> (TabularData, Dag, ConditionalEffectQuery) {
    let n = 120usize;
    let mut b = CausalSchemaBuilder::new();
    for name in ["t", "y", "w"] {
        b.add_variable(
            name,
            antecedent_core::ValueType::Continuous,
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
    let data = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let mut g = Dag::with_variables(3);
    g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    let inner = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
        .with_effect_modifiers([VariableId::from_raw(2)]);
    let query = ConditionalEffectQuery::try_new(inner).unwrap();
    (data, g, query)
}

/// Deterministic discrete chain `t -> m -> y` (no direct edge): all-path natural effect.
fn path_specific_fixture() -> (TabularData, Dag, PathSpecificEffectQuery) {
    let mut b = CausalSchemaBuilder::new();
    for name in ["t", "m", "y"] {
        b.add_variable(
            name,
            antecedent_core::ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let mut t_vals = Vec::new();
    let mut m_vals = Vec::new();
    let mut y_vals = Vec::new();
    for (t, m, y, count) in [
        (0.0, 0.0, 0.0, 40),
        (0.0, 0.0, 1.0, 10),
        (0.0, 1.0, 0.0, 10),
        (0.0, 1.0, 1.0, 40),
        (1.0, 0.0, 0.0, 10),
        (1.0, 0.0, 1.0, 10),
        (1.0, 1.0, 0.0, 10),
        (1.0, 1.0, 1.0, 70),
    ] {
        for _ in 0..count {
            t_vals.push(t);
            m_vals.push(m);
            y_vals.push(y);
        }
    }
    let n = t_vals.len();
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(0),
                Arc::from(t_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(1),
                Arc::from(m_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(2),
                Arc::from(y_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
    ];
    let data = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let mut g = Dag::with_variables(3);
    g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    let query = PathSpecificEffectQuery::binary(VariableId::from_raw(0), VariableId::from_raw(2))
        .with_path_nodes([VariableId::from_raw(1)]);
    (data, g, query)
}

/// Deterministic confounded `z -> t -> y <- z` count table (8 cells): interventional
/// distribution `P(y | do(t=1))`.
fn distribution_fixture() -> (TabularData, Dag, InterventionalDistributionQuery) {
    let mut b = CausalSchemaBuilder::new();
    for name in ["t", "y", "z"] {
        b.add_variable(
            name,
            antecedent_core::ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let combos = [
        (0.0, 0.0, 0.0, 21),
        (0.0, 0.0, 1.0, 9),
        (0.0, 1.0, 0.0, 4),
        (0.0, 1.0, 1.0, 16),
        (1.0, 0.0, 0.0, 12),
        (1.0, 0.0, 1.0, 3),
        (1.0, 1.0, 0.0, 14),
        (1.0, 1.0, 1.0, 21),
    ];
    let mut t_vals = Vec::new();
    let mut y_vals = Vec::new();
    let mut z_vals = Vec::new();
    for (z, t, y, count) in combos {
        for _ in 0..count {
            z_vals.push(z);
            t_vals.push(t);
            y_vals.push(y);
        }
    }
    let n = t_vals.len();
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(0),
                Arc::from(t_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(1),
                Arc::from(y_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(2),
                Arc::from(z_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
    ];
    let data = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let mut g = Dag::with_variables(3);
    g.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = InterventionalDistributionQuery::new(
        VariableId::from_raw(1),
        [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))],
    );
    (data, g, query)
}

/// Independent check previously cited by the claim of matrix
/// `TemporalMediationEffect/TemporalDag/accepted/Bayesian/cheap`, matrix
/// `TemporalMediationEffect/TemporalDag/accepted/Bayesian/full`, matrix
/// `TemporalMediationEffect/TemporalDag/accepted/Bayesian/none`, matrix
/// `TemporalMediationEffect/TemporalDag/accepted/Frequentist/cheap`, matrix
/// `TemporalMediationEffect/TemporalDag/accepted/Frequentist/full`, matrix
/// `TemporalMediationEffect/TemporalDag/accepted/Frequentist/none` and 6 more; kept a scientific
/// row after the per-unit citation fields were removed.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for prepared temporal mediation reuses identification"
)]
fn prepared_temporal_mediation_reuses_identification() {
    // Known-truth pin: statsmodels oracle for the exact DGP below (three
    // independently fitted OLS models + Sobel product), n=320. Reproducing
    // the oracle's data-generating process here (not an arbitrary series)
    // is what makes the fixture a genuine known-truth check rather than a
    // name mentioned in an unrelated file.
    let pin = include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_mediation_grid/expected.json"
    );
    let expected: serde_json::Value = serde_json::from_str(pin).unwrap();
    let reference = &expected["reference"];
    let expected_mediated = reference["mediated"].as_f64().unwrap();

    let n = 320usize;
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
    // Matches assurance/verification/conformance/estimate/temporal_mediation_grid/expected.json's
    // "data" block exactly: treatment/mediator/outcome formulas, n=320.
    let mut t = vec![0.0; n];
    let mut m = vec![0.0; n];
    let mut y = vec![0.0; n];
    for (i, slot) in t.iter_mut().enumerate() {
        *slot = (0.071 * i as f64).sin() + 0.35 * (0.137 * i as f64).cos();
    }
    for i in 1..n {
        m[i] = 0.8 * t[i - 1] + 0.12 * (0.43 * i as f64).sin();
        y[i] = 0.25 * t[i - 1] + 0.55 * m[i] + 0.09 * (0.29 * i as f64).cos();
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
    let mut g = TemporalDag::empty();
    let t1 = ensure_lagged(&mut g, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let m0 = ensure_lagged(&mut g, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = ensure_lagged(&mut g, VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(t1, m0).unwrap();
    g.insert_directed(m0, y0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    let q = MediationQuery::binary(
        VariableId::from_raw(0),
        VariableId::from_raw(2),
        [VariableId::from_raw(1)],
        MediationContrast::Mediated,
    );
    let ctx = ExecutionContext::for_tests(7);
    let study = Study::series(data.clone())
        .graph(g.clone())
        .query(CausalQuery::Mediation(q.clone()))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let fresh = study.clone().run(&ctx).unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let click = prepared.estimate_series(&data, &ctx).unwrap();
    assert!(
        click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
        "prepared temporal mediation missing exec.identify.cached"
    );
    assert!(fresh.diagnostics.iter().all(|d| d.code.as_ref() != "exec.identify.cached"));
    assert!(
        (click.estimate().as_effect().unwrap().ate - fresh.estimate().as_effect().unwrap().ate)
            .abs()
            < 1e-12
    );
    // Known-truth check: contrast is Mediated, so `estimate.ate` is the
    // path-product a*b*delta the statsmodels oracle also reports.
    assert!(
        (click.estimate().as_effect().unwrap().ate - expected_mediated).abs() < 1e-6,
        "mediated estimate {} vs statsmodels oracle {}",
        click.estimate().as_effect().unwrap().ate,
        expected_mediated
    );
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let builder = Study::series(data.clone());
            let builder = if accepted {
                builder.graph(AcceptedGraph::temporal_dag(g.clone()))
            } else {
                builder.graph(g.clone())
            };
            let result = builder
                .query(q.clone())
                .refute(suite)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap()
                .estimate_series(&data, &ctx)
                .unwrap();
            assert!((result.estimate().as_effect().unwrap().ate - expected_mediated).abs() < 1e-6);
            let expected_reports = match suite {
                RefuteSuite::Full => 3,
                RefuteSuite::Cheap => 2,
                _ => 0,
            };
            assert_eq!(result.refutations.len(), expected_reports);
            if suite == RefuteSuite::None {
                continue;
            }
            assert!(result.refutations.iter().all(|r| r.refuter.starts_with("mediation.")));
            assert!(
                result
                    .refutations
                    .iter()
                    .any(|r| r.refuter.as_ref() == "mediation.placebo_mediator"
                        && r.refuted_ate.abs() < 0.05)
            );
        }
    }

    let bayes_pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/temporal_mediation/expected.json"
    ))
    .unwrap();
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let builder = Study::series(data.clone());
            let builder = if accepted {
                builder.graph(AcceptedGraph::temporal_dag(g.clone()))
            } else {
                builder.graph(g.clone())
            };
            let result = builder
                .query(q.clone())
                .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(2048)))
                .refute(suite)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap()
                .estimate_series(&data, &ctx)
                .unwrap();
            let post = result.posterior.as_ref().unwrap();
            assert!(
                (result.estimate().as_effect().unwrap().ate
                    - bayes_pin["mediated"].as_f64().unwrap())
                .abs()
                    < bayes_pin["tolerance"].as_f64().unwrap()
            );
            assert_ne!(
                result.estimate().as_effect().unwrap().ate.to_bits(),
                click.estimate().as_effect().unwrap().ate.to_bits()
            );
            for ((total, direct), indirect) in post
                .draws
                .column(1)
                .unwrap()
                .iter()
                .zip(post.draws.column(2).unwrap())
                .zip(post.draws.column(3).unwrap())
            {
                assert!((total - direct - indirect).abs() < 1e-12);
            }
            if suite != RefuteSuite::None {
                assert_eq!(result.predictive_checks.len(), 4);
            }
            if suite == RefuteSuite::Full {
                assert!(post.prior_sensitivity.is_some());
            }
        }
    }
}

/// Prepared-and-estimated results of the frozen path-specific and distribution fixtures for one
/// graph provenance and validation suite.
fn functional_validation_results(
    accepted: bool,
    suite: RefuteSuite,
    ctx: &ExecutionContext,
) -> (antecedent::StudyResult, antecedent::StudyResult) {
    let (data, dag, query) = path_specific_fixture();
    let builder = Study::tabular(data.clone());
    let builder =
        if accepted { builder.graph(AcceptedGraph::dag(dag)) } else { builder.graph(dag) };
    let path = builder
        .query(CausalQuery::PathSpecific(query))
        .refute(suite)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
        .estimate(&data, ctx)
        .unwrap();
    let (data, dag, query) = distribution_fixture();
    let builder = Study::tabular(data.clone());
    let builder =
        if accepted { builder.graph(AcceptedGraph::dag(dag)) } else { builder.graph(dag) };
    let distribution = builder
        .query(CausalQuery::Distribution(query))
        .refute(suite)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
        .estimate(&data, ctx)
        .unwrap();
    (path, distribution)
}

/// Numeric pins only: the staged path effect and intervention mean equal the closed-form table
/// values to the fixture tolerance whatever the graph provenance or validation suite (validation
/// never moves the answer). Report counts are a separate contract below.
#[test]
fn functional_validation_staged_known_truth() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/functional_validation/expected.json"
    ))
    .unwrap();
    let (path_truth, mean_truth, tolerance) = (
        pin["path_effect"].as_f64().unwrap(),
        pin["distribution_mean"].as_f64().unwrap(),
        pin["tolerance"].as_f64().unwrap(),
    );
    let ctx = ExecutionContext::for_tests(1);
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let (path, distribution) = functional_validation_results(accepted, suite, &ctx);
            let ate = path.estimate().as_effect().unwrap().ate;
            assert!(
                (ate - path_truth).abs() < tolerance,
                "path-specific ate={ate} expected={path_truth} suite={suite:?} accepted={accepted}"
            );
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = path.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            let mean = distribution.distribution().unwrap().mean;
            assert!(
                (mean - mean_truth).abs() < tolerance,
                "distribution mean={mean} expected={mean_truth} suite={suite:?} accepted={accepted}"
            );
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = distribution.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
        }
    }
}

/// Independent check previously cited by the claim of matrix
/// `ConditionalEffect/Dag/accepted/Bayesian/cheap`, matrix
/// `ConditionalEffect/Dag/accepted/Bayesian/full`, matrix
/// `ConditionalEffect/Dag/accepted/Bayesian/none`, matrix
/// `ConditionalEffect/Dag/explicit/Bayesian/cheap`, matrix
/// `ConditionalEffect/Dag/explicit/Bayesian/full`, matrix
/// `ConditionalEffect/Dag/explicit/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn bayesian_conditional_staged_known_truth() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/conditional_effect/expected.json"
    ))
    .unwrap();
    let ctx = ExecutionContext::for_tests(12);
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let (data, dag, query) = conditional_effect_fixture();
            let frequentist = Study::tabular(data.clone())
                .graph(dag.clone())
                .query(query.clone())
                .refute(RefuteSuite::None)
                .build()
                .unwrap()
                .run(&ctx)
                .unwrap();
            // The frequentist comparison run is the noise-free interaction regression: it
            // recovers the structural average 2 + 0.5 * mean(W) exactly.
            assert!(
                (frequentist.estimate().as_effect().unwrap().ate - pin["effect"].as_f64().unwrap())
                    .abs()
                    < 1e-8,
                "frequentist conditional effect {}",
                frequentist.estimate().as_effect().unwrap().ate
            );
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = frequentist.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            let builder = Study::tabular(data.clone());
            let builder =
                if accepted { builder.graph(AcceptedGraph::dag(dag)) } else { builder.graph(dag) };
            let result = builder
                .query(query)
                .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(512)))
                .refute(suite)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap()
                .estimate(&data, &ctx)
                .unwrap();
            let deviation = (result.estimate().as_effect().unwrap().ate
                - pin["effect"].as_f64().unwrap())
            .abs();
            assert!(deviation < pin["tolerance"].as_f64().unwrap());
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            // The fixture is noise-free, so only prior shrinkage and draw noise remain (< 0.02).
            assert!(deviation < 0.03, "deviation {deviation}");
            assert_ne!(
                result.estimate().as_effect().unwrap().ate.to_bits(),
                frequentist.estimate().as_effect().unwrap().ate.to_bits()
            );
            assert!(result.posterior.is_some());
            if suite == RefuteSuite::None {
                assert!(result.refutations.is_empty());
                assert!(result.predictive_checks.is_empty());
            } else {
                assert!(
                    result.refutations.iter().any(|r| r.refuter.as_ref() == "sensitivity.evalue"),
                    "cheap/full must run the E-value on the conditional scalar"
                );
                assert!(!result.predictive_checks.is_empty());
            }
            if suite == RefuteSuite::Full {
                assert!(result.posterior.as_ref().unwrap().prior_sensitivity.is_some());
            }
        }
    }
}

/// Unconditional ADMG `InterventionalDistribution` against a known SCM truth.
///
/// `assurance/verification/conformance/estimate/admg_frontdoor_distribution`: binary SCM
/// `U ~ Bern(0.5)`, `P(T=1|U)=0.2/0.8`, `P(M=1|T)=0.25/0.75`,
/// `P(Y=1|M,U)=0.1+0.5M+0.3U`, `U` unobserved, so the observed graph is the
/// front-door ADMG `T -> M -> Y`, `T <-> Y`. Truth from the SCM:
/// `P(Y=1|do(T=t)) = 0.25 + 0.5·P(M=1|t)` = 0.375 (t=0) and 0.625 (t=1). The
/// fixture table is the exact 800-row observed law, so the Frequentist plug-in
/// equals the truth to 1e-12; its bootstrap interval must be finite and bracket
/// the estimate. The Bayesian functional's posterior mean must sit within the
/// fixture tolerance of the truth, with a finite credible interval bracketing
/// it. Explicit and accepted ADMGs, fresh and prepared.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for admg frontdoor distribution known truth"
)]
fn admg_frontdoor_distribution_known_truth() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/admg_frontdoor_distribution/expected.json"
    ))
    .unwrap();
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(columns, ["t", "m", "y"]);
    let index = |name: &str| columns.iter().position(|c| *c == name).unwrap();

    // Recompute the table and the truth from the SCM parameters, so the pinned
    // counts and probabilities are checked rather than trusted.
    let scm = &pin["scm"];
    let prob_u1 = scm["p_u1"].as_f64().unwrap();
    let t_given_u = |u: usize| scm["p_t1_given_u"][u.to_string()].as_f64().unwrap();
    let m_given_t = |t: usize| scm["p_m1_given_t"][t.to_string()].as_f64().unwrap();
    let coef = &scm["p_y1_given_m_u"];
    let y_given_mu = |m: usize, u: usize| {
        coef["intercept"].as_f64().unwrap()
            + coef["m"].as_f64().unwrap() * m as f64
            + coef["u"].as_f64().unwrap() * u as f64
    };
    let bern = |p: f64, x: usize| if x == 1 { p } else { 1.0 - p };
    let p_u = |u: usize| bern(prob_u1, u);
    let rows = pin["rows"].as_f64().unwrap();
    let mut t = Vec::new();
    let mut m = Vec::new();
    let mut y = Vec::new();
    for cell in pin["contingency_table"].as_array().unwrap() {
        let (tv, mv, yv) =
            (cell["t"].as_f64().unwrap(), cell["m"].as_f64().unwrap(), cell["y"].as_f64().unwrap());
        let (ti, mi, yi) = (usize::from(tv > 0.5), usize::from(mv > 0.5), usize::from(yv > 0.5));
        let law: f64 = (0..2)
            .map(|u| {
                p_u(u)
                    * bern(t_given_u(u), ti)
                    * bern(m_given_t(ti), mi)
                    * bern(y_given_mu(mi, u), yi)
            })
            .sum();
        let count = cell["count"].as_u64().unwrap();
        assert!((law * rows - count as f64).abs() < 1e-9, "count for ({ti},{mi},{yi})");
        for _ in 0..count {
            t.push(tv);
            m.push(mv);
            y.push(yv);
        }
    }
    let truth: Vec<(f64, f64)> = pin["truth"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (row["t"].as_f64().unwrap(), row["p_y1"].as_f64().unwrap()))
        .collect();
    for &(tv, pinned) in &truth {
        let ti = usize::from(tv > 0.5);
        let scm_truth: f64 = (0..2)
            .map(|mi| {
                bern(m_given_t(ti), mi) * (0..2).map(|u| p_u(u) * y_given_mu(mi, u)).sum::<f64>()
            })
            .sum();
        assert!((scm_truth - pinned).abs() < 1e-12, "SCM truth for do(T={ti})");
    }

    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let node = |name: &str| DenseNodeId::from_raw(u32::try_from(index(name)).unwrap());
    let mut admg = Admg::with_variables(3);
    for edge in pin["graph"]["directed_edges"].as_array().unwrap() {
        admg.insert_directed(node(edge[0].as_str().unwrap()), node(edge[1].as_str().unwrap()))
            .unwrap();
    }
    for edge in pin["graph"]["bidirected_edges"].as_array().unwrap() {
        admg.insert_bidirected(node(edge[0].as_str().unwrap()), node(edge[1].as_str().unwrap()))
            .unwrap();
    }
    let t_id = VariableId::from_raw(u32::try_from(index("t")).unwrap());
    let y_id = VariableId::from_raw(u32::try_from(index("y")).unwrap());
    let freq = &pin["frequentist"];
    let freq_tolerance = freq["absolute_tolerance"].as_f64().unwrap();
    let replicates = u32::try_from(freq["bootstrap_replicates"].as_u64().unwrap()).unwrap();
    let bayes = &pin["bayesian"];
    let bayes_tolerance = bayes["absolute_tolerance"].as_f64().unwrap();
    let draws = usize::try_from(bayes["n_draws"].as_u64().unwrap()).unwrap();
    let ctx = ExecutionContext::for_tests(17);

    for &(level, p_truth) in &truth {
        let query = InterventionalDistributionQuery::new(
            y_id,
            [Intervention::set(t_id, Value::f64(level))],
        );
        for accepted in [false, true] {
            for bayesian in [false, true] {
                let label = format!(
                    "do(T={level}) {} {}",
                    if accepted { "accepted" } else { "explicit" },
                    if bayesian { "Bayesian" } else { "Frequentist" }
                );
                let builder = Study::tabular(data.clone());
                let builder = if accepted {
                    builder.graph(AcceptedGraph::from(admg.clone()))
                } else {
                    builder.graph(admg.clone())
                };
                let study = builder
                    .query(CausalQuery::Distribution(query.clone()))
                    .identifier(IdentifierId::GeneralId)
                    .estimator(EstimatorId::FunctionalDistribution)
                    .inference(if bayesian {
                        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
                    } else {
                        InferenceMode::Frequentist
                    })
                    .refute(RefuteSuite::None)
                    .bootstrap_replicates(if bayesian { 0 } else { replicates })
                    .build()
                    .unwrap();
                let fresh = study.clone().run(&ctx).unwrap();
                let click = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
                for (stage, result) in [("fresh", &fresh), ("prepared", &click)] {
                    assert_eq!(result.support_status().unwrap().as_str(), "supported", "{label}");
                    assert_eq!(
                        result.identification.status,
                        antecedent_core::IdentificationStatus::NonparametricallyIdentified,
                        "{label} {stage}"
                    );
                    let dist = result.distribution().expect("distribution estimate");
                    let one = dist
                        .atoms
                        .iter()
                        .find(|atom| {
                            atom.outcomes.first().and_then(|(_, v)| v.as_f64()) == Some(1.0)
                        })
                        .expect("P(Y=1) atom")
                        .probability;
                    assert!((dist.mean - one).abs() < 1e-12, "{label} {stage}: mean is P(Y=1)");
                    if bayesian {
                        let posterior = result.posterior.as_ref().expect("functional posterior");
                        let mean = posterior.summaries.mean[0];
                        let (lo, hi) = (posterior.summaries.q025[0], posterior.summaries.q975[0]);
                        assert!(
                            (mean - p_truth).abs() < bayes_tolerance,
                            "{label} {stage}: posterior mean {mean} vs truth {p_truth}"
                        );
                        assert!(
                            lo.is_finite() && hi.is_finite() && lo < mean && mean < hi,
                            "{label} {stage}: credible interval [{lo}, {hi}] around {mean}"
                        );
                        assert!(lo > 0.0 && hi < 1.0, "{label} {stage}: probability bounds");
                    } else {
                        assert!(
                            (dist.mean - p_truth).abs() < freq_tolerance,
                            "{label} {stage}: plug-in {} vs truth {p_truth}",
                            dist.mean
                        );
                        let Some(antecedent_estimate::ProbabilityInterval::Bounded {
                            lower,
                            upper,
                            ..
                        }) = dist.mean_interval
                        else {
                            panic!(
                                "{label} {stage}: bounded interval expected, got {:?}",
                                dist.mean_interval
                            );
                        };
                        assert!(
                            lower.is_finite()
                                && upper.is_finite()
                                && lower < dist.mean
                                && dist.mean < upper,
                            "{label} {stage}: interval [{lower}, {upper}] around {}",
                            dist.mean
                        );
                        let se = result
                            .estimate()
                            .as_effect()
                            .unwrap()
                            .se_bootstrap()
                            .expect("bootstrap SE");
                        assert!(se.is_finite() && se > 0.0, "{label} {stage}: SE {se}");
                    }
                    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                        antecedent::evidence_unit!("matrix", &unit.record_id());
                    }
                }
                if !bayesian {
                    let (a, b) = (fresh.distribution(), click.distribution());
                    assert!((a.as_ref().unwrap().mean - b.as_ref().unwrap().mean).abs() < 1e-12);
                }
            }
        }
    }
}

/// A declared participant binding labels the rows it was declared for; a replacement with
/// another row count is refused before any state changes.
mod participant_binding {}

/// Post-identification projection renumbers the used columns; every id a result, score table
/// or portable model names is the caller's original id. The unused column sits first, so each
/// used column's projected id differs from its own.
mod projected_ids {}
