//! Pin: `TemporalMediation` I(1) ≠ I(2) on a confounded pulse-style DGP.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::sync::Arc;

use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, CausalSchemaBuilder, ExecutionContext, Lag, MeasurementSpec, MediationContrast,
    MediationQuery, RoleHint, SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_graph::{TemporalCpdag, TemporalDag, ensure_lagged};

const N: usize = 241;
const A: f64 = 0.8;
const B: f64 = 0.55;
const C_PRIME: f64 = 0.25;

/// The structural horizon-1 mediation truth of the law above
/// (`assurance/verification/conformance/estimate/temporal_class_mediation_truth`): the natural indirect effect is
/// the path product `a * b`, derived from the structural equations rather than estimated.
/// The fixture's stated coefficients must be this file's data-generating ones.
fn mediation_truth() -> serde_json::Value {
    let truth: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_class_mediation_truth/expected.json"
    ))
    .unwrap();
    assert!((truth["structural"]["a"].as_f64().unwrap() - A).abs() < 1e-12);
    assert!((truth["structural"]["b"].as_f64().unwrap() - B).abs() < 1e-12);
    assert!((truth["structural"]["direct_c"].as_f64().unwrap() - C_PRIME).abs() < 1e-12);
    truth
}

fn structural_mediated() -> f64 {
    let mediated = mediation_truth()["horizon_1"]["mediated"].as_f64().unwrap();
    assert!((mediated - A * B).abs() < 1e-12, "fixture mediated effect must be a * b");
    mediated
}

fn confounded_mediation_series() -> (TimeSeriesData, TemporalDag) {
    let mut builder = CausalSchemaBuilder::new();
    for (name, hint) in [
        ("t", RoleHint::TreatmentCandidate),
        ("m", RoleHint::Context),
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
    let schema = builder.build().unwrap();
    // Same period-4 (Z, U) as temporal_confounded_pulse, plus T→M→Y.
    let confounder: Vec<f64> =
        (0..N).map(|i| if i % 4 == 0 || i % 4 == 1 { 1.0 } else { -1.0 }).collect();
    let treatment: Vec<f64> =
        (0..N).map(|i| confounder[i] + if i % 4 == 0 || i % 4 == 2 { 1.0 } else { -1.0 }).collect();
    let mut mediator = vec![0.0; N];
    let mut outcome = vec![1.0; N];
    for i in 1..N {
        let noise = (i % 5) as f64 - 2.0;
        // Z → M as well as Z → Y: omitting Z@-1 biases the path product, not
        // only the direct/total slopes (M ⊥ Z | T would leave a*b intact).
        mediator[i] = A * treatment[i - 1] + 0.6 * confounder[i - 1] + 0.15 * noise;
        outcome[i] = 1.0 + C_PRIME * treatment[i - 1] + B * mediator[i] + 5.0 * confounder[i - 1];
    }
    let cols = vec![col(0, treatment), col(1, mediator), col(2, outcome), col(3, confounder)];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    let data = TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: N },
    )
    .unwrap();
    let mut graph = TemporalDag::empty();
    let t0 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
    let t1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let m0 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    let z0 = ensure_lagged(&mut graph, VariableId::from_raw(3), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = ensure_lagged(&mut graph, VariableId::from_raw(3), Lag::from_raw(1)).unwrap();
    graph.insert_directed(z0, t0).unwrap();
    graph.insert_directed(z1, y0).unwrap();
    graph.insert_directed(z1, m0).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_directed(t1, m0).unwrap();
    graph.insert_directed(m0, y0).unwrap();
    (data, graph)
}

fn col(id: u32, values: Vec<f64>) -> OwnedColumn {
    OwnedColumn::Float64(
        Float64Column::new(
            VariableId::from_raw(id),
            Arc::from(values),
            ValidityBitmap::all_valid(N),
        )
        .unwrap(),
    )
}

fn query(horizons: &[u32]) -> MediationQuery {
    MediationQuery::binary(
        VariableId::from_raw(0),
        VariableId::from_raw(2),
        [VariableId::from_raw(1)],
        MediationContrast::Mediated,
    )
    .with_horizons(horizons.to_vec())
    .unwrap()
}

/// The confounded mediation law as a `TemporalCpdag` whose every edge is oriented:
/// one completion, so each horizon's identified set is that completion's contrast.
fn oriented_mediation_cpdag() -> TemporalCpdag {
    let mut graph = TemporalCpdag::empty();
    let t0 = graph.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
    let t1 = graph.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let m0 = graph.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    let z0 = graph.add_lagged(VariableId::from_raw(3), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = graph.add_lagged(VariableId::from_raw(3), Lag::from_raw(1)).unwrap();
    graph.insert_directed(z0, t0).unwrap();
    graph.insert_directed(z1, y0).unwrap();
    graph.insert_directed(z1, m0).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_directed(t1, m0).unwrap();
    graph.insert_directed(m0, y0).unwrap();
    graph
}

/// Explicit (`accepted = false`) or accepted `TemporalCpdag` structure.
fn class_mediation_study(data: &TimeSeriesData, accepted: bool) -> antecedent::StudyBuilder {
    let builder = Study::series(data.clone());
    if accepted {
        builder.graph(AcceptedGraph::temporal_cpdag(oriented_mediation_cpdag()).unwrap())
    } else {
        builder.graph(oriented_mediation_cpdag())
    }
}

/// The horizon-1 slice's identified set brackets the structural mediated effect
/// `a·b` of the law to within `tol` at both ends.
fn assert_horizon_one_mediated(result: &antecedent::StudyResult, tol: f64, case: &str) {
    let grid = result.mediation_grid().expect("class mediation grid");
    let slice = grid.slices.iter().find(|slice| slice.horizon == 1).expect("horizon-1 slice");
    let set = slice.identified_set.expect("horizon-1 identified set");
    assert!(
        (set.lower - structural_mediated()).abs() < tol
            && (set.upper - structural_mediated()).abs() < tol,
        "{case}: horizon-1 identified set [{}, {}] vs structural a·b = {}",
        set.lower,
        set.upper,
        structural_mediated()
    );
    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
        antecedent::evidence_unit!("matrix", &unit.record_id());
    }
}

/// Independent check previously cited by the claim of matrix
/// `TemporalMediationEffect/TemporalCpdag/accepted/Frequentist/none`, matrix
/// `TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none`; kept a scientific row after
/// the per-unit citation fields were removed.
#[test]
fn temporal_cpdag_mediation_returns_per_horizon_identified_sets() {
    let (data, _) = confounded_mediation_series();
    for accepted in [false, true] {
        let result = class_mediation_study(&data, accepted)
            .query(CausalQuery::Mediation(query(&[1, 2])))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(27))
            .unwrap();
        let case = format!("Frequentist accepted={accepted} none");
        let grid = result.mediation_grid().expect("class mediation grid");
        assert_eq!(grid.slices.len(), 2, "{case}");
        assert!(grid.slices.iter().all(|slice| {
            slice.identified_set.is_some_and(|set| set.lower.is_finite() && set.lower <= set.upper)
        }));
        assert_horizon_one_mediated(&result, 1e-6, &case);
        assert!(result.refutations.is_empty(), "{case}: none runs no refuter");
        assert!(result.mediation().is_none());
        assert!(result.estimate().as_effect().unwrap().ate.is_nan());
    }
}

/// Independent check previously cited by the claim of matrix
/// `TemporalMediationEffect/TemporalCpdag/accepted/Frequentist/cheap`, matrix
/// `TemporalMediationEffect/TemporalCpdag/accepted/Frequentist/full`, matrix
/// `TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/cheap`, matrix
/// `TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/full`; kept a scientific row after
/// the per-unit citation fields were removed.
#[test]
fn temporal_cpdag_mediation_cheap_and_full_run_per_completion() {
    let (data, _) = confounded_mediation_series();
    for accepted in [false, true] {
        for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
            let result = class_mediation_study(&data, accepted)
                .query(CausalQuery::Mediation(query(&[1])))
                .refute(suite)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .run(&ExecutionContext::for_tests(29))
                .unwrap();
            let case = format!("Frequentist accepted={accepted} {suite:?}");
            assert!(
                !result.refutations.is_empty(),
                "{case}: TemporalCpdag mediation must run per-completion refuters"
            );
            assert!(
                result
                    .refutations
                    .iter()
                    .any(|report| { report.refuter.as_ref().starts_with("horizon.1.completion.") }),
                "{case}"
            );
            // One horizon whose completions all fit the same mediation design: the
            // identified set is that one contrast, and it is published as the
            // scalar estimate beside the set.
            assert_horizon_one_mediated(&result, 1e-6, &case);
            assert!(
                (result.estimate().as_effect().unwrap().ate - structural_mediated()).abs() < 1e-6,
                "{case}: estimate {} vs structural {}",
                result.estimate().as_effect().unwrap().ate,
                structural_mediated()
            );
            assert!(result.mediation().is_some(), "{case}");
            assert!(result.mediation_grid().is_some_and(|grid| {
                grid.slices[0].identified_set.is_some_and(|set| {
                    set.lower == result.estimate().as_effect().unwrap().ate
                        && set.upper == result.estimate().as_effect().unwrap().ate
                })
            }));
        }
    }
}

/// Independent check previously cited by the claim of matrix
/// `TemporalMediationEffect/TemporalCpdag/accepted/Bayesian/none`, matrix
/// `TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn temporal_class_bayesian_mediation_returns_identified_sets() {
    let (data, _) = confounded_mediation_series();
    for accepted in [false, true] {
        let result = class_mediation_study(&data, accepted)
            .query(CausalQuery::Mediation(query(&[1, 2])))
            .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(32)))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(31))
            .unwrap();
        let case = format!("Bayesian accepted={accepted} none");
        let grid = result.mediation_grid().expect("Bayesian class mediation grid");
        assert_eq!(grid.slices.len(), 2, "{case}");
        assert!(grid.slices.iter().all(|slice| {
            slice.identified_set.is_some_and(|set| set.lower.is_finite() && set.lower <= set.upper)
        }));
        // Same tolerance as the Bayesian I(1) pin on the oriented TemporalDag.
        assert_horizon_one_mediated(&result, 0.08, &case);
        assert!(result.refutations.is_empty(), "{case}: none runs no refuter");
        assert!(result.estimate().as_effect().unwrap().ate.is_nan());
    }
}

/// Independent check previously cited by the claim of matrix
/// `TemporalMediationEffect/TemporalCpdag/accepted/Bayesian/cheap`, matrix
/// `TemporalMediationEffect/TemporalCpdag/accepted/Bayesian/full`, matrix
/// `TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/cheap`, matrix
/// `TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/full`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn temporal_class_bayesian_mediation_cheap_and_full_run() {
    let (data, _) = confounded_mediation_series();
    for accepted in [false, true] {
        for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
            let result = class_mediation_study(&data, accepted)
                .query(CausalQuery::Mediation(query(&[1])))
                .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(16)))
                .refute(suite)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .run(&ExecutionContext::for_tests(33))
                .unwrap();
            let case = format!("Bayesian accepted={accepted} {suite:?}");
            assert!(
                !result.refutations.is_empty(),
                "{case}: Bayesian TemporalCpdag mediation must run per-completion refuters"
            );
            assert_horizon_one_mediated(&result, 0.08, &case);
        }
    }
}
