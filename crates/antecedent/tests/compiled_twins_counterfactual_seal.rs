//! The direct cross-world seal and the compiled `CrossWorldFiniteExecution` route give the same
//! answer.
//!
//! `Study::compile_cross_world_execution` binds the request's wire form to the
//! `structural.cross_world_finite_execution` unit and seals through the same kernel function
//! as `CrossWorldExecution::seal`, so the value, label, identity and artifact bytes agree bit for
//! bit. The fixture is the mediation model of `cross_world_execution_facade` (natural direct
//! effect 0.25).

#![allow(deprecated, reason = "the deprecated direct seal is the path under comparison")]

use antecedent::Study;
use antecedent::analysis::cross_world_execution::{
    CrossWorldExecution, CrossWorldExecutionArtifactError, ExogenousInference, ExogenousVariable,
    FactualUnit, FiniteExecutionRequest, FiniteQuantity, FiniteScm, FiniteScmExecutor,
    FiniteVariable, FiniteWorld, NoiseCoupling, WorldRoute,
};
use antecedent::analysis::temporal_counterfactual::{
    GeneralFactualUnitWire, GeneralFitWire, GeneralMechanismWire, GeneralTemporalCounterfactual,
    GeneralTemporalRequestWire, GeneralWorldWire,
};
use antecedent::planner::PlanRoute;
use antecedent::prelude::ExecutionContext;
use antecedent::scientific::RequestedReading;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(21)
}

fn mediation() -> FiniteScm {
    FiniteScm {
        population: "trial-population".to_owned(),
        history: "baseline-regime".to_owned(),
        exogenous: vec![
            ExogenousVariable { name: "u_x".to_owned(), pmf: vec![0.5, 0.5] },
            ExogenousVariable { name: "u_m".to_owned(), pmf: vec![0.3, 0.4, 0.1, 0.2] },
            ExogenousVariable { name: "u_y".to_owned(), pmf: vec![0.75, 0.25] },
        ],
        variables: vec![
            FiniteVariable {
                name: "x".to_owned(),
                levels: 2,
                parents: vec![],
                exogenous: 0,
                table: vec![0, 1],
            },
            FiniteVariable {
                name: "m".to_owned(),
                levels: 2,
                parents: vec![0],
                exogenous: 1,
                table: vec![0, 0, 0, 1, 1, 0, 1, 1],
            },
            FiniteVariable {
                name: "y".to_owned(),
                levels: 2,
                parents: vec![0, 1],
                exogenous: 2,
                table: vec![0, 1, 0, 1, 0, 0, 1, 1],
            },
        ],
    }
}

fn request() -> FiniteExecutionRequest {
    let scm = mediation();
    let route = WorldRoute { parent: 1, child: 2, source: 1 };
    FiniteExecutionRequest {
        evidence_history: scm.history.clone(),
        scm,
        units: vec![FactualUnit { unit: "cohort-mean".to_owned(), observed: vec![] }],
        worlds: vec![
            FiniteWorld {
                name: "x1_with_m_of_x0".to_owned(),
                interventions: vec![(0, 1)],
                routes: vec![route],
            },
            FiniteWorld { name: "x0".to_owned(), interventions: vec![(0, 0)], routes: vec![] },
        ],
        quantity: FiniteQuantity::MeanContrast { plus: (0, 2), minus: (1, 2) },
        coupling: NoiseCoupling::SharedAbducedExogenous,
        exogenous: ExogenousInference::ExactEnumeration,
        target_population: None,
        reading: RequestedReading::Point,
    }
}

#[test]
fn the_compiled_seal_reproduces_the_direct_seal() {
    let mut request = request();
    request.reading = RequestedReading::Interval;
    let compiled = Study::compile_cross_world_execution((&request).into(), &ctx()).unwrap();
    let Err(CrossWorldExecutionArtifactError::Refused(refusal)) = compiled.seal(&ctx()) else {
        panic!("an interval without an interval construction must be refused");
    };
    assert_eq!(refusal.code, "uncertainty_representation_insufficient");
    assert_eq!(
        refusal.detail,
        antecedent::reason::reason_details::joint_law_propagation::NO_INTERVAL_CONSTRUCTION
    );

    request.reading = RequestedReading::Point;
    let direct = CrossWorldExecution::seal(&request, &ctx()).unwrap();
    let compiled = Study::compile_cross_world_execution((&request).into(), &ctx()).unwrap();
    assert_eq!(compiled.plan_view().route(), PlanRoute::CrossWorldFiniteExecution);
    let sealed = compiled.seal(&ctx()).unwrap();
    assert_eq!(sealed.result().value.to_bits(), direct.result().value.to_bits());
    assert!((sealed.result().value - 0.25).abs() < 1e-12);
    assert_eq!(sealed.result().label, direct.result().label);
    assert_eq!(sealed.identity(), direct.identity());
    assert_eq!(sealed.to_bytes("twin").unwrap(), direct.to_bytes("twin").unwrap());
}

#[test]
fn the_compiled_envelope_reproduces_the_direct_envelope() {
    // `Y = X` when `u_y = 1`, `Y = M` otherwise, so the natural direct effect is `1 - P(u_y = 0)`:
    // 0.25 under the request's own law and 0.5 under the alternative.
    let mut alternative = mediation();
    alternative.exogenous[2].pmf = vec![0.5, 0.5];
    let alternatives = [alternative];
    let mut envelope = request();
    envelope.reading = RequestedReading::Envelope;
    let compiled = Study::compile_cross_world_envelope(&envelope, &alternatives, &ctx()).unwrap();
    assert_eq!(compiled.plan_view().route(), PlanRoute::CrossWorldFiniteExecution);
    let out = compiled.execute(&ctx()).unwrap();
    assert!((out.lower - 0.25).abs() < 1e-12, "{}", out.lower);
    assert!((out.upper - 0.5).abs() < 1e-12, "{}", out.upper);
    assert_eq!((out.lower_member, out.upper_member), (0, 1));
    let direct =
        FiniteScmExecutor::new().execute_envelope(&envelope, &alternatives, &ctx()).unwrap();
    assert_eq!(out, direct);
    // The alternative parameterisations and the point seal are different programs.
    let mut other = mediation();
    other.exogenous[2].pmf = vec![0.6, 0.4];
    let changed = Study::compile_cross_world_envelope(&envelope, &[other], &ctx()).unwrap();
    assert_ne!(compiled.lowered().identity(), changed.lowered().identity());
    let seal = Study::compile_cross_world_execution((&envelope).into(), &ctx()).unwrap();
    assert_ne!(compiled.lowered().identity(), seal.lowered().identity());
    // A reading other than the envelope is refused with the direct entry's refusal.
    let point = Study::compile_cross_world_envelope(&request(), &alternatives, &ctx()).unwrap();
    let refused = point.execute(&ctx()).unwrap_err();
    assert_eq!(
        refused.refusal().expect("typed").detail,
        antecedent::reason::reason_details::cross_world_execution::ENVELOPE_READING_REQUIRED
    );
}

/// The two-slice chain `L0 -> A0 -> L1 -> A1 -> Y` with `L0 = 1 + U_L0`,
/// `L1 = 0.5 A0 + U_L1` and `Y = L1 + 2 A1 + U_Y`. Unit `u0` was observed at
/// `(1, 0, 0.5, 1, 3)`, so `U_L1 = 0.5` and `U_Y = 0.5`; unit `u1` at `(2, 1, 1, 0, 1)`, so
/// `U_L1 = 0.5` and `U_Y = 0`. Under the actions `(1, 1)` both units have `L1 = 1`, and
/// `Y` is `3.5` and `3`; under `(0, 0)` both have `L1 = 0.5`, and `Y` is `1` and `0.5`. The world
/// means are `3.25` and `0.75`.
fn general_request() -> GeneralTemporalRequestWire {
    let mechanism = |node: u32, intercept: f64, parents: Vec<(u32, f64)>| GeneralMechanismWire {
        node,
        intercept,
        parent_coefficients: parents,
        noise_halfwidth: None,
    };
    let unit = |unit: &str, values: [f64; 5]| GeneralFactualUnitWire {
        unit: unit.to_owned(),
        history: format!("{unit}-history"),
        times: vec![0, 1],
        values: values.to_vec(),
    };
    let units = vec!["u0".to_owned(), "u1".to_owned()];
    let world = |name: &str, actions: [f64; 2]| GeneralWorldWire {
        name: name.to_owned(),
        times: vec![0, 1],
        actions: actions.to_vec(),
        units: units.clone(),
    };
    GeneralTemporalRequestWire {
        horizon: 2,
        latent_confounding: false,
        fit: GeneralFitWire {
            fit_id: "two-slice-chain".to_owned(),
            mechanisms: vec![
                mechanism(0, 1.0, vec![]),
                mechanism(2, 0.0, vec![(1, 0.5)]),
                mechanism(4, 0.0, vec![(2, 1.0), (3, 2.0)]),
            ],
        },
        snapshot: "two-slice-snapshot".to_owned(),
        factual: vec![unit("u0", [1.0, 0.0, 0.5, 1.0, 3.0]), unit("u1", [2.0, 1.0, 1.0, 0.0, 1.0])],
        worlds: vec![world("always", [1.0, 1.0]), world("never", [0.0, 0.0])],
    }
}

#[test]
fn the_compiled_general_temporal_counterfactual_reproduces_the_direct_evaluation() {
    antecedent::evidence_unit!("capability", "temporal.general_temporal_counterfactual");
    let request = general_request();
    let direct = GeneralTemporalCounterfactual::evaluate(&request, &ctx()).unwrap();
    let compiled = Study::compile_general_temporal_counterfactual(request, &ctx()).unwrap();
    assert_eq!(compiled.plan_view().route(), PlanRoute::GeneralTemporalCounterfactual);
    let evaluated = compiled.evaluate(&ctx()).unwrap();
    assert_eq!(evaluated.result().world_means, vec![3.25, 0.75]);
    assert_eq!(evaluated.result().world_means, direct.result().world_means);
    assert_eq!(evaluated.identity(), direct.identity());
    assert_eq!(evaluated.export("twin").unwrap(), direct.export("twin").unwrap());
}
