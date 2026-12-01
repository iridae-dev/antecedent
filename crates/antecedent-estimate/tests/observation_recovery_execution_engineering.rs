//! Engineering tests of the surface `observation_recovery_execution.rs` covers. `observation_recovery_execution.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(clippy::cast_possible_truncation, reason = "test indices are small")]

mod support {
    pub mod recovery_scm;
}

use std::sync::Arc;

use antecedent_core::{ExecutionContext, RegimeId, Value};
use antecedent_estimate::posterior_mean::{
    DirichletNamespace, PosteriorRequest, dirichlet_posterior_mean, dirichlet_supported_mean,
};
use antecedent_estimate::{evaluate_exact_recovery, evaluate_recovered_effect};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactEvaluationPlan,
    ExactEvaluationSpec, ExactTransportData, LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, NodeRef};
use antecedent_identify::{
    RecoveredEffectQuery, RecoveryDecision, RecoveryDerivation, RecoveryDetail, RecoveryLimits,
    decide_observation_recovery,
};
use support::recovery_scm::{MModel, POPULATION, Rng, v};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn derive(model: &MModel, effect: Option<&RecoveredEffectQuery>) -> Box<RecoveryDerivation> {
    match decide_observation_recovery(
        &model.graph,
        &model.query(),
        &model.catalog(),
        effect,
        RecoveryLimits::default(),
        &ctx(),
    )
    .unwrap()
    {
        RecoveryDecision::Recovered(d) => d,
        RecoveryDecision::NonRecoverable(_) => panic!("expected recoverable"),
    }
}

fn close(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance)
}

fn effect_graph(model: &MModel, edges: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::empty();
    for n in 0..model.k + model.m {
        graph.add_node(NodeRef::Static(v(n))).unwrap();
    }
    for (a, b) in edges {
        graph.insert_directed(DenseNodeId::from_raw(*a), DenseNodeId::from_raw(*b)).unwrap();
    }
    graph
}

fn at_level(variable: u32, level: f64) -> Assignment {
    Assignment::from_pairs([(v(variable), Value::f64(level))])
}

#[test]
fn the_recovered_law_feeds_a_backdoor_effect_equal_to_the_complete_data_effect() {
    // Treatment X0 and outcome X1 both partially observed, confounder O fully
    // observed: O -> X0, O -> X1, X0 -> X1. The treatment's missingness depends on O,
    // the outcome's on the treatment.
    let edges = [(2, 0), (2, 1), (0, 1)];
    let model = MModel::new(2, 1, &edges, &[vec![2], vec![0]], 17).unwrap();
    let effect = RecoveredEffectQuery {
        graph: effect_graph(&model, &edges),
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
    };
    let derivation = derive(&model, Some(&effect));
    let recovered = evaluate_exact_recovery(&derivation, &model.observed_law(), &ctx()).unwrap();
    let identified = derivation.effect().unwrap();
    for level in [0usize, 1] {
        let point = evaluate_recovered_effect(
            &derivation,
            &recovered,
            at_level(0, level as f64),
            ExactEvaluationLimits::default(),
            &ctx(),
        )
        .unwrap();
        let p1 = point.probabilities
            [point.atoms.iter().position(|a| a[0].as_f64() == Some(1.0)).unwrap()];
        // Equal to the enumerated interventional truth ...
        assert!((p1 - model.interventional(1, 0, level)).abs() < 1e-12, "level {level}");
        // ... and to the same identified formula on the complete-data law.
        let complete = ExactTransportData::try_new(vec![model.complete_law()], 1 << 10)
            .unwrap()
            .with_world_bound_leaves(vec![model.complete_law().regime()]);
        let plan = ExactEvaluationPlan::compile(
            ExactEvaluationSpec {
                arena: identified.arena(),
                root: identified.root(),
                outcomes: vec![v(1)].into(),
                request: at_level(0, level as f64),
                limits: ExactEvaluationLimits::default(),
                tolerance: LawTolerance::default(),
            },
            complete,
            &ctx(),
        )
        .unwrap();
        let reference = plan.evaluate(&ctx()).unwrap();
        assert!(close(&point.probabilities, &reference.probabilities, 1e-12));
    }
    // The fixture discriminates: the confounded conditional P(X1 = 1 | X0 = 1)
    // (axes X0, X1, O) differs from the effect.
    let truth = model.truth();
    let cell = |x0: usize, x1: usize| truth[(x0 * 2 + x1) * 2] + truth[(x0 * 2 + x1) * 2 + 1];
    let conditional = cell(1, 1) / (cell(1, 0) + cell(1, 1));
    assert!((conditional - model.interventional(1, 0, 1)).abs() > 1e-3, "{conditional}");
}

#[test]
fn the_effect_handoff_refuses_a_mismatched_law() {
    let edges = [(2, 0), (2, 1), (0, 1)];
    let model = MModel::new(2, 1, &edges, &[vec![2], vec![0]], 17).unwrap();
    let effect = RecoveredEffectQuery {
        graph: effect_graph(&model, &edges),
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
    };
    let derivation = derive(&model, Some(&effect));
    let recovered = evaluate_exact_recovery(&derivation, &model.observed_law(), &ctx()).unwrap();
    // A law recovered by another derivation (no effect requested): refused.
    let other = derive(&model, None);
    let elsewhere = evaluate_exact_recovery(&other, &model.observed_law(), &ctx()).unwrap();
    let error = evaluate_recovered_effect(
        &derivation,
        &elsewhere,
        at_level(0, 1.0),
        ExactEvaluationLimits::default(),
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(error.detail, RecoveryDetail::HandoffMismatch);
    // A derivation without an effect cannot evaluate one.
    let error = evaluate_recovered_effect(
        &other,
        &elsewhere,
        at_level(0, 1.0),
        ExactEvaluationLimits::default(),
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(error.detail, RecoveryDetail::InvalidQuery);
    // The matching law evaluates.
    evaluate_recovered_effect(
        &derivation,
        &recovered,
        at_level(0, 1.0),
        ExactEvaluationLimits::default(),
        &ctx(),
    )
    .unwrap();
    assert_eq!(RecoveryDetail::HandoffMismatch.reason_code(), "invalid_argument");
}

fn relabel(law: &ExactDiscreteLaw, probabilities: Vec<f64>) -> ExactDiscreteLaw {
    ExactDiscreteLaw::try_new(
        law.population(),
        law.regime(),
        Vec::new(),
        law.axes().to_vec(),
        probabilities,
        law.snapshot_identity(),
        law.tolerance(),
    )
    .unwrap()
}

#[test]
fn observed_laws_outside_the_contract_are_refused() {
    let model = MModel::new(2, 0, &[(0, 1)], &[vec![1], vec![0]], 8).unwrap();
    let derivation = derive(&model, None);
    let law = model.observed_law();
    let refuse = |observed: &ExactDiscreteLaw| {
        evaluate_exact_recovery(&derivation, observed, &ctx()).unwrap_err()
    };
    // Positivity: a complete-case cell with no mass (its mass moved to a
    // missing-pattern cell, so the table stays a law consistent with the proxies).
    let mut probabilities = law.probabilities().to_vec();
    // Axes R0, R1, X*0, X*1 (last fastest): index ((r0 * 2 + r1) * 3 + a) * 3 + b.
    let complete = 3 * 3 * 3; // R0 = R1 = 1, X*0 = X*1 = 0
    let missing = 2 * 3 + 2; // R0 = R1 = 0, X*0 = X*1 = ?
    probabilities[missing] += probabilities[complete];
    probabilities[complete] = 0.0;
    let error = refuse(&relabel(&law, probabilities));
    assert_eq!(error.detail, RecoveryDetail::Positivity);
    assert_eq!(error.reason_code(), "transport_support_failure");
    // Mass on a cell the deterministic proxy excludes (R0 = 1, X*0 = ?).
    let mut probabilities = law.probabilities().to_vec();
    let impossible = (3 * 3 + 2) * 3; // R0 = R1 = 1, X*0 = ?, X*1 = 0
    probabilities[impossible] += probabilities[complete];
    probabilities[complete] = 0.0;
    assert_eq!(refuse(&relabel(&law, probabilities)).detail, RecoveryDetail::InvalidObservedLaw);
    // A counted (empirical) law is a sampled provider: not supported.
    let counts: Vec<u64> = law.probabilities().iter().map(|_| 1).collect();
    let uniform = relabel(&law, vec![1.0 / counts.len() as f64; counts.len()]);
    let empirical = uniform.with_empirical_counts(counts).unwrap();
    let error = refuse(&empirical);
    assert_eq!(error.detail, RecoveryDetail::EmpiricalNotSupported);
    assert_eq!(error.reason_code(), "route_not_supported");
    // Another snapshot than the catalog binds.
    let other = ExactDiscreteLaw::try_new(
        POPULATION,
        law.regime(),
        Vec::new(),
        law.axes().to_vec(),
        law.probabilities().to_vec(),
        "snap-other",
        LawTolerance::default(),
    )
    .unwrap();
    assert_eq!(refuse(&other).detail, RecoveryDetail::InvalidObservedLaw);
    // The missing level spelled differently ("NA"): never aligned.
    let mut axes = law.axes().to_vec();
    axes[2] = DiscreteAxis {
        variable: axes[2].variable,
        values: Arc::from([Value::f64(0.0), Value::f64(1.0), Value::Label(Arc::from("NA"))]),
    };
    let na = ExactDiscreteLaw::try_new(
        POPULATION,
        law.regime(),
        Vec::new(),
        axes,
        law.probabilities().to_vec(),
        law.snapshot_identity(),
        LawTolerance::default(),
    )
    .unwrap();
    assert_eq!(refuse(&na).detail, RecoveryDetail::InvalidObservedLaw);
    // A non-binary substantive axis (a third level on R0's response coordinate
    // would also do): the binary bound is enforced on the table, not only on the
    // declared domain.
    let mut axes = law.axes().to_vec();
    axes[0] = DiscreteAxis {
        variable: axes[0].variable,
        values: Arc::from([Value::f64(0.0), Value::f64(1.0), Value::f64(2.0)]),
    };
    let mut wide = vec![0.0; law.probabilities().len() / 2 * 3];
    // Axes R0 (now 3 levels), R1, X*0, X*1: the old cells keep their mass at R0 in {0, 1}.
    for (i, p) in law.probabilities().iter().enumerate() {
        wide[i] = *p;
    }
    let ternary = ExactDiscreteLaw::try_new(
        POPULATION,
        law.regime(),
        Vec::new(),
        axes,
        wide,
        law.snapshot_identity(),
        LawTolerance::default(),
    )
    .unwrap();
    let error = refuse(&ternary);
    assert_eq!(error.detail, RecoveryDetail::InvalidObservedLaw);
    assert!(error.message.contains("outside its domain"), "{error}");
    // A law consistent with the proxies that is no law of the m-graph: the
    // recovered masses do not normalize.
    let mut rng = Rng::new(99);
    let mut arbitrary = vec![0.0; law.probabilities().len()];
    for (i, p) in law.probabilities().iter().enumerate() {
        if *p > 0.0 {
            arbitrary[i] = rng.prob();
        }
    }
    let total: f64 = arbitrary.iter().sum();
    let arbitrary: Vec<f64> = arbitrary.iter().map(|p| p / total).collect();
    let error = refuse(&relabel(&law, arbitrary));
    assert_eq!(error.detail, RecoveryDetail::InvalidObservedLaw);
    assert!(error.message.contains("not the law of any model of the m-graph"), "{error}");
}

#[test]
fn variable_and_response_permutations_leave_the_recovered_law_unchanged() {
    // The same SCM with X0 and X1 (and their responses and proxies) swapped.
    let model = MModel::new(2, 1, &[(2, 0), (0, 1)], &[vec![2], vec![0]], 31).unwrap();
    let mut swapped = MModel::new(2, 1, &[(2, 1), (1, 0)], &[vec![1], vec![2]], 31).unwrap();
    // Carry the mechanisms across the relabelling 0 <-> 1, 3 <-> 4.
    let map = |n: u32| match n {
        0 => 1,
        1 => 0,
        3 => 4,
        4 => 3,
        other => other,
    };
    for (node, table) in &model.mechanisms {
        swapped.mechanisms.insert(map(*node), table.clone());
    }
    let a = evaluate_exact_recovery(&derive(&model, None), &model.observed_law(), &ctx()).unwrap();
    let b =
        evaluate_exact_recovery(&derive(&swapped, None), &swapped.observed_law(), &ctx()).unwrap();
    // Axes (X0, X1, O): swapping X0 and X1 permutes the cells accordingly.
    for x0 in 0..2 {
        for x1 in 0..2 {
            for o in 0..2 {
                let pa = a.law().probabilities()[(x0 * 2 + x1) * 2 + o];
                let pb = b.law().probabilities()[(x1 * 2 + x0) * 2 + o];
                assert!((pa - pb).abs() < 1e-12);
            }
        }
    }
    assert!(close(a.law().probabilities(), &model.truth(), 1e-12));
}

#[test]
fn binary_posterior_mean_stays_at_the_enumerated_recovery() {
    let model = MModel::new(1, 1, &[(1, 0)], &[vec![1]], 21).unwrap();
    let derivation = derive(&model, None);
    let observed = model.observed_law();
    let free: Vec<f64> = observed.probabilities().iter().copied().filter(|p| *p > 0.0).collect();
    let mean = dirichlet_posterior_mean(
        &free,
        PosteriorRequest::IndependentNormal { scale: 1e-8 },
        DirichletNamespace::BinaryRecovery,
    )
    .unwrap();
    let mut filled = Vec::with_capacity(observed.probabilities().len());
    let mut cursor = 0;
    for probability in observed.probabilities() {
        if *probability > 0.0 {
            filled.push(mean[cursor]);
            cursor += 1;
        } else {
            filled.push(0.0);
        }
    }
    let updated = ExactDiscreteLaw::try_new(
        observed.population(),
        RegimeId::from_raw(7),
        observed.interventions().to_vec(),
        observed.axes().to_vec(),
        filled,
        observed.snapshot_identity(),
        LawTolerance::default(),
    )
    .unwrap();
    let recovered = evaluate_exact_recovery(&derivation, &updated, &ctx()).unwrap();
    let frequentist = evaluate_exact_recovery(&derivation, &observed, &ctx()).unwrap();
    for (got, expected) in
        recovered.law().probabilities().iter().zip(frequentist.law().probabilities())
    {
        assert!((got - expected).abs() < 1e-5, "{got} vs {expected}");
    }
    // Both equal the enumerated truth, not only each other (the weak prior moves it by ~1e-8).
    let truth = model.truth();
    assert!(close(recovered.law().probabilities(), &truth, 1e-6), "{truth:?}");
}

#[test]
fn binary_posterior_refuses_an_external_power_prior() {
    let error = dirichlet_posterior_mean(
        &[0.5, 0.5],
        PosteriorRequest::ExternalPower,
        DirichletNamespace::BinaryRecovery,
    )
    .unwrap_err();
    let antecedent_estimate::EstimationError::Refused { message, .. } = error else {
        panic!("expected a refusal");
    };
    assert!(
        message.contains(
            antecedent_core::reason_details::binary_recovery_posterior::EXTERNAL_POWER_PRIOR
        ),
        "{message}"
    );
}

#[test]
#[allow(
    clippy::float_cmp,
    reason = "a cell outside the observed support is assigned exactly zero, not a rounded value"
)]
fn binary_posterior_consumer_replays_the_pattern_mean() {
    let model = MModel::new(1, 1, &[(1, 0)], &[vec![1]], 21).unwrap();
    let observed = model.observed_law();
    let produced = dirichlet_supported_mean(
        observed.probabilities(),
        PosteriorRequest::IndependentNormal { scale: 0.01 },
        DirichletNamespace::BinaryRecovery,
    )
    .unwrap();
    let positive: Vec<f64> =
        observed.probabilities().iter().copied().filter(|p| *p > 0.0).collect();
    let total = positive.iter().sum::<f64>() + positive.len() as f64 * 0.01;
    let mut cursor = 0;
    for (got, weight) in produced.iter().zip(observed.probabilities()) {
        if *weight == 0.0 {
            assert_eq!(*got, 0.0);
        } else {
            assert!((got - (weight + 0.01) / total).abs() < 1e-12);
            cursor += 1;
        }
    }
    assert_eq!(cursor, positive.len());
}
