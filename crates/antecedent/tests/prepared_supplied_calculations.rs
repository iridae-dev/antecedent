//! Compare owned-input executions to their published Rust reference functions.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::{
    decision_reliability::{BatchPlan, Functional, NoiseDependence, WithinStreamDependence},
    decision_reliability_programs as reliability,
    mechanism_discrepancy::{MechanismMeasurement, MechanismSummary, ParentSpec},
    msm_sensitivity as msm,
    posterior_point::*,
    vector_treatment::VectorCovariance,
};
use antecedent_core::ExecutionContext;

const PRIOR: PosteriorRequest = PosteriorRequest::IndependentNormal { scale: 2. };
fn strata() -> Vec<msm::MsmStratum> {
    let law = |p: f64| msm::MsmOutcomeLaw { values: vec![0., 1.], probabilities: vec![1. - p, p] };
    vec![msm::MsmStratum { mass: 1., propensity: 0.5, treated: law(0.8), control: law(0.4) }]
}

fn bits(values: Vec<f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

macro_rules! compare {
    ($ctx:expr,$reference:expr,$prepared:expr,$signature:expr) => {{
        let expected = ($signature)($reference.unwrap());
        let plan = $prepared.unwrap();
        for _ in 0..2 {
            assert_eq!(expected, ($signature)(plan.run($ctx).unwrap()));
        }
    }};
}

#[test]
fn scalar_and_vector_posteriors_preserve_each_bit() {
    let ctx = &ExecutionContext::for_tests(5);
    let x = vec![-3., 0., 1., 2., 3., 5., 8., 12.];
    let y = vec![2., 4., 3., 7., 6., 8., 11., 14.];
    let s = ScalarNamespace::Refresh;
    let d = DirichletNamespace::Decision;
    let c = ScoreNamespace::Penalized;
    let q = LocalQuadraticNamespace::QuadraticDose;
    compare!(
        ctx,
        normal_mean(&x, PRIOR, s, ctx),
        prepare_normal_mean(x.clone(), PRIOR, s, ctx),
        f64::to_bits
    );
    compare!(
        ctx,
        known_variance(-0., 1., PRIOR, s, ctx),
        prepare_known_variance(-0., 1., PRIOR, s, ctx),
        f64::to_bits
    );
    compare!(
        ctx,
        dirichlet_mean(&y, PRIOR, d, ctx),
        prepare_dirichlet_mean(y.clone(), PRIOR, d, ctx),
        bits
    );
    let mass = vec![0.25, 0., 0.75];
    compare!(
        ctx,
        dirichlet_supported(&mass, PRIOR, d, ctx),
        prepare_dirichlet_supported(mass, PRIOR, d, ctx),
        bits
    );
    compare!(
        ctx,
        covariance_entries(&x, &y, PRIOR, ctx),
        prepare_covariance_entries(x.clone(), y.clone(), PRIOR, ctx),
        bits
    );
    compare!(
        ctx,
        score_contrast(&x, &y, PRIOR, c, ctx),
        prepare_score_contrast(x.clone(), y.clone(), PRIOR, c, ctx),
        f64::to_bits
    );
    compare!(
        ctx,
        learned_continuous(&y, PRIOR, ctx),
        prepare_learned_continuous(y.clone(), PRIOR, ctx),
        f64::to_bits
    );
    compare!(
        ctx,
        local_quadratic(&x, &y, 2., 10., PRIOR, q, ctx),
        prepare_local_quadratic(x.clone(), y.clone(), 2., 10., PRIOR, q, ctx),
        |(a, b): (f64, f64)| (a.to_bits(), b.to_bits())
    );
    let grids = vec![x, y];
    compare!(
        ctx,
        smoothed_dose(&grids, PRIOR, ctx),
        prepare_smoothed_dose(grids, PRIOR, ctx),
        bits
    );
    compare!(
        ctx,
        marginal_structural_model(&strata(), PRIOR, ctx),
        prepare_marginal_structural_model(strata(), PRIOR, ctx),
        f64::to_bits
    );
}

#[test]
fn design_summaries_and_treatments_preserve_order() {
    let ctx = &ExecutionContext::for_tests(3);
    let design = DesignSummary {
        n_rows: 8,
        first_treatment: 1,
        gram: vec![8., 4., 4., 4.],
        xty: vec![12., 8.],
        rss: 4.,
    };
    let second = DesignSummary { xty: vec![8., 1.], ..design.clone() };
    let designs = vec![design.clone(), second.clone()];
    compare!(
        ctx,
        latent_class(&designs, PRIOR, ctx),
        prepare_latent_class(designs, PRIOR, ctx),
        bits
    );
    let mechanism = MechanismSummary {
        label: "study".into(),
        measurement: MechanismMeasurement {
            node: "Y".into(),
            node_unit: "u".into(),
            protocol_id: "v1".into(),
            parents: vec![ParentSpec { name: "X".into(), unit: "u".into() }],
        },
        n: 8,
        xtx: design.gram.clone(),
        xty: design.xty.clone(),
        yty: 24.,
    };
    compare!(
        ctx,
        mechanism_coefficients(&mechanism, PRIOR, ctx),
        prepare_mechanism_coefficients(mechanism, PRIOR, ctx),
        bits
    );
    compare!(
        ctx,
        mediation_coefficients(&design, &second, PRIOR, ctx),
        prepare_mediation_coefficients(design, second, PRIOR, ctx),
        |(a, b)| (bits(a), bits(b))
    );
    let outcome = vec![1., 2., 3., 2., 3., 6., 4., 5.];
    let column = |name: &'static str, values: Vec<f64>| TreatmentColumn {
        name: name.into(),
        values: values.into(),
        row_snapshot: "same".into(),
        adjustment_set: vec![],
    };
    let vector = VectorTreatmentInput {
        outcome: outcome.clone().into(),
        row_snapshot: "same".into(),
        adjustment: vec![],
        treatments: vec![
            column("a", vec![0., 0., 0., 0., 1., 1., 1., 1.]),
            column("b", vec![0., 1., 0., 1., 0., 1., 0., 1.]),
        ],
    };
    compare!(
        ctx,
        vector_treatment(&vector, PRIOR, ctx),
        prepare_vector_treatment(vector, PRIOR, ctx),
        bits
    );
    let categorical = CategoricalTreatmentInput {
        outcome: outcome.into(),
        row_snapshot: "same".into(),
        adjustment: vec![],
        levels: ["a", "a", "a", "a", "b", "b", "b", "b"].map(String::from).to_vec().into(),
    };
    let spec = CategoricalTreatmentSpec {
        declared_levels: vec!["a".into(), "b".into()],
        reference: "a".into(),
        scale: LevelScale::Unordered,
        min_level_rows: 1,
        pairwise: vec![],
        monotonicity: None,
        covariance: VectorCovariance::ModelBased,
    };
    compare!(
        ctx,
        categorical_treatment(&categorical, &spec, PRIOR, ctx),
        prepare_categorical_treatment(categorical, spec, PRIOR, ctx),
        bits
    );
}

#[test]
fn refusal_and_question_identity_follow_the_declaration() {
    let ctx = &ExecutionContext::for_tests(1);
    let ns = ScalarNamespace::Constancy;
    let input = vec![1., 1.];
    let expected = normal_mean(&input, PRIOR, ns, ctx).unwrap_err();
    let plan = prepare_normal_mean(input, PRIOR, ns, ctx).unwrap();
    assert_eq!(format!("{expected:?}"), format!("{:?}", plan.run(ctx).unwrap_err()));
    let other = prepare_normal_mean(vec![1., 2.], PRIOR, ns, ctx).unwrap();
    assert_ne!(plan.lowered().identity(), other.lowered().identity());
}

#[test]
fn sensitivity_and_reliability_preserve_the_complete_report() {
    let ctx = &ExecutionContext::for_tests(2);
    let spec = msm::MsmSensitivitySpec::new(4.);
    let signature = |v: msm::MsmSensitivityResult| format!("{v:?}");
    compare!(
        ctx,
        msm::msm_sensitivity(&strata(), &spec, ctx),
        msm::prepare_msm_sensitivity(strata(), spec, ctx),
        signature
    );
    compare!(
        ctx,
        msm::published_msm_ate_bounds(&strata(), 2., ctx),
        msm::prepare_msm_ate_bounds(strata(), 2., ctx),
        |v: msm::MsmPoint| (v.lambda.to_bits(), v.lower.to_bits(), v.upper.to_bits())
    );
    let values = vec![1., -3., 5., 8., -2., 9.];
    let dependence = WithinStreamDependence::Independent;
    let batches = BatchPlan::SquareRoot;
    let functional = Functional::ExpectedUtility;
    let expected = reliability::sampled_decision_estimate(
        &values,
        None,
        dependence,
        batches,
        &functional,
        ctx,
    )
    .unwrap();
    let plan = reliability::prepare_sampled_decision_estimate(
        values, None, dependence, batches, functional, ctx,
    )
    .unwrap();
    let actual = plan.run(ctx).unwrap();
    assert_eq!(format!("{expected:?}"), format!("{actual:?}"));
    let value = expected.estimate.value;
    let estimates = vec![expected.estimate, actual.estimate];
    let noise = NoiseDependence::IndependentStreams;
    compare!(
        ctx,
        reliability::selection_aware_winners_curse(&estimates, 2, noise, value, ctx),
        reliability::prepare_selection_aware_winners_curse(estimates, 2, noise, value, ctx),
        |v| format!("{v:?}")
    );
}

#[test]
#[ignore = "local benchmark"]
fn posterior_reuse() {
    use std::{hint::black_box, time::Instant};
    let ctx = &ExecutionContext::for_tests(1);
    for n in [100, 10000] {
        let values = (0..n).map(|i| f64::from(i % 37)).collect::<Vec<_>>();
        let ns = ScalarNamespace::Refresh;
        let bind = || prepare_normal_mean(values.clone(), PRIOR, ns, ctx).unwrap();
        let program = bind();
        let direct = || normal_mean(&values, PRIOR, ns, ctx).unwrap();
        assert_eq!(direct().to_bits(), program.run(ctx).unwrap().to_bits());
        let mut times = [[0_u128; 9]; 3];
        for i in 0..9 {
            for j in 0..3 {
                let mode = (i + j) % 3;
                let start = Instant::now();
                for _ in 0..100 {
                    match mode {
                        0 => {
                            black_box(direct());
                        }
                        1 => {
                            black_box(bind());
                        }
                        _ => {
                            black_box(program.run(ctx).unwrap());
                        }
                    }
                }
                times[mode][i] = start.elapsed().as_nanos() / 100;
            }
        }
        println!(
            "{n} rows, direct/bind/run ns {:?}",
            times.map(|mut t| {
                t.sort_unstable();
                t[4]
            })
        );
    }
}
