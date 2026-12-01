//! Engineering tests of the surface `latent_soft_intervention.rs` covers. `latent_soft_intervention.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent::Study;
use antecedent::analysis::latent_soft_intervention::LatentSoftInterventionRequest;
use antecedent::planner::PlanRoute;
use antecedent::prelude::ExecutionContext;
use antecedent_core::CausalRng;

fn standard_normal(rng: &mut CausalRng) -> f64 {
    let radial = (-2.0 * (1.0 - rng.next_f64()).ln()).sqrt();
    radial * (std::f64::consts::TAU * rng.next_f64()).cos()
}

fn fixture(mixture: bool) -> LatentSoftInterventionRequest {
    let mut rng = CausalRng::from_seed(0x4c53_495f_5452_5554);
    let controls = (0..1_200)
        .map(|_| {
            let x = standard_normal(&mut rng);
            let a = 0.4 * x + 0.45 * standard_normal(&mut rng);
            let b = -0.3 * x + 0.45 * standard_normal(&mut rng);
            let y = a + b + 0.6 * standard_normal(&mut rng);
            vec![x, a, b, y]
        })
        .collect();
    let action = (0..1_200)
        .map(|_| {
            let x = standard_normal(&mut rng);
            let route_a = !mixture || rng.next_f64() < 1.0 / (1.0 + (-1.8 * x).exp());
            let a = 0.4 * x + 0.45 * standard_normal(&mut rng) + if route_a { 3.0 } else { 0.0 };
            let b = -0.3 * x + 0.45 * standard_normal(&mut rng) + if route_a { 0.0 } else { 3.0 };
            let y = a + b + 0.6 * standard_normal(&mut rng);
            vec![x, a, b, y]
        })
        .collect();
    LatentSoftInterventionRequest {
        variables: ["x", "path_a", "path_b", "outcome"].map(String::from).to_vec(),
        edges: vec![(0, 1), (0, 2), (1, 3), (2, 3)],
        context: vec![0],
        candidates: vec![1, 2, 3],
        baseline: controls,
        action,
        population: "independent_gaussian_trial".into(),
        randomized: true,
        version_exogenous_given_context: true,
        seed: 73,
        refits: 0,
        search_operations: 41_000,
    }
}

#[test]
fn compiler_rejects_missing_premises_and_post_action_context() {
    let ctx = ExecutionContext::for_tests(0);
    let mut request = fixture(true);
    request.version_exogenous_given_context = false;
    assert!(Study::prepare_latent_soft_intervention(request.clone(), &ctx).is_err());
    request.version_exogenous_given_context = true;
    request.context.push(3);
    request.candidates.pop();
    assert!(Study::prepare_latent_soft_intervention(request, &ctx).is_err());
}

#[test]
fn unearned_release_route_is_inspectable_and_refuses_execution() {
    let ctx = ExecutionContext::for_tests(0);
    let prepared = Study::prepare_latent_soft_intervention(fixture(true), &ctx).unwrap();
    assert_eq!(prepared.plan_view().route(), PlanRoute::LatentSoftIntervention);
    if !prepared.plan_view().support().supported() && antecedent_core::BUILD_FLAVOR == "release" {
        let Err(error) = prepared.execute(&ctx) else {
            panic!("expected the release evidence gate to refuse");
        };
        assert_eq!(error.reason_code(), Some("not_supported"));
    }
}
