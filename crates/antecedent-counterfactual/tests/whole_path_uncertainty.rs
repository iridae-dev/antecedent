//! Whole-path uncertainty of the finite Markovian row against hand-computed truth.
//!
//! The response-type model: `X = U_X` with `P(U_X = 1) = 0.4`; `Y = f(X, U_Y)`
//! with `U_Y` over four response types (never, complier, defier, always) with
//! masses `q = [0.2, 0.5, 0.1, 0.2]`; `f(x, never) = 0`, `f(x, complier) = x`,
//! `f(x, defier) = 1 - x`, `f(x, always) = 1`. Worlds: `0` is `do(X = 0)`,
//! `1` is `do(X = 1)`. Every expected value is derived by hand in the comment
//! above it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::RequestedReading;
use antecedent_core::ExecutionContext;
use antecedent_counterfactual::selective::whole_path_uncertainty::{
    SourceTreatment, UncertaintySource, UnitSampling, derive_whole_path_uncertainty,
};
use antecedent_counterfactual::selective::{
    CrossWorldExecutionError, ExogenousInference, ExogenousVariable, FactualUnit,
    FiniteExecutionRequest, FiniteExecutionResult, FiniteQuantity, FiniteScm, FiniteScmExecutor,
    FiniteVariable, FiniteWorld, NoiseCoupling, WorldAtom,
};

const TOL: f64 = 1e-12;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(11)
}

fn response_types(q: [f64; 4]) -> FiniteScm {
    FiniteScm {
        population: "pop-a".to_owned(),
        history: "regime-1".to_owned(),
        exogenous: vec![
            ExogenousVariable { name: "u_x".to_owned(), pmf: vec![0.6, 0.4] },
            ExogenousVariable { name: "u_y".to_owned(), pmf: q.to_vec() },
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
                name: "y".to_owned(),
                levels: 2,
                parents: vec![0],
                exogenous: 1,
                table: vec![0, 0, 0, 1, 1, 0, 1, 1],
            },
        ],
    }
}

fn do_x(name: &str, level: u8) -> FiniteWorld {
    FiniteWorld { name: name.to_owned(), interventions: vec![(0, level)], routes: vec![] }
}

fn unit(id: &str, observed: &[(usize, u8)]) -> FactualUnit {
    FactualUnit { unit: id.to_owned(), observed: observed.to_vec() }
}

fn atom(world: usize, variable: usize, level: u8) -> WorldAtom {
    WorldAtom { world, variable, level }
}

fn request(units: Vec<FactualUnit>, quantity: FiniteQuantity) -> FiniteExecutionRequest {
    let scm = response_types([0.2, 0.5, 0.1, 0.2]);
    FiniteExecutionRequest {
        evidence_history: scm.history.clone(),
        scm,
        units,
        worlds: vec![do_x("x0", 0), do_x("x1", 1)],
        quantity,
        coupling: NoiseCoupling::SharedAbducedExogenous,
        exogenous: ExogenousInference::ExactEnumeration,
        target_population: None,
        reading: RequestedReading::Point,
    }
}

fn execute(request: &FiniteExecutionRequest) -> FiniteExecutionResult {
    FiniteScmExecutor::new().execute(request, &ctx()).expect("executes")
}

fn refusal(result: Result<impl std::fmt::Debug, CrossWorldExecutionError>) -> (String, String) {
    let error = result.expect_err("a typed refusal");
    let refusal = error.refusal().expect("refusal");
    (refusal.code.to_owned(), refusal.detail.clone())
}

// Fixed units: the mean is the estimand of these three units, so there is no
// sampling variance; only the posterior predictive variance is propagated.
#[test]
fn fixed_units_have_no_sampling_variance_and_one_unit_has_no_between_unit_variance() {
    let three = request(
        vec![unit("case", &[(0, 1), (1, 1)]), unit("clean", &[(0, 0), (1, 0)]), unit("open", &[])],
        FiniteQuantity::Probability(atom(0, 1, 0)),
    );
    let out =
        derive_whole_path_uncertainty(&three, &execute(&three), UnitSampling::FixedUnits, &ctx())
            .expect("derives");
    assert_eq!(out.unit_mean_sampling_variance, None);
    assert!(matches!(
        out.source(UncertaintySource::Sampling).unwrap().treatment,
        SourceTreatment::NotApplicable(_)
    ));
    assert!((out.realized_mean_predictive_variance - 2029.0 / 44100.0).abs() < TOL);
    assert_eq!(out.routes, vec!["linear_moments"]);

    // One unit under an independent-sample declaration: the between-unit
    // variance is not determined, and it is reported as unavailable, never as
    // zero.
    let one =
        request(vec![unit("case", &[(0, 1), (1, 1)])], FiniteQuantity::Probability(atom(0, 1, 0)));
    let out = derive_whole_path_uncertainty(
        &one,
        &execute(&one),
        UnitSampling::IndependentSample,
        &ctx(),
    )
    .expect("derives");
    assert_eq!(out.unit_mean_sampling_variance, None);
    assert!(matches!(
        out.source(UncertaintySource::Sampling).unwrap().treatment,
        SourceTreatment::Unavailable(_)
    ));
    assert!((out.realized_mean_predictive_variance - 10.0 / 49.0).abs() < TOL);
}

// A cross-world joint event with no evidence: P(Y_{x1} = 1, Y_{x0} = 0) is the
// complier mass 0.5, an indicator, so v = 0.5 * 0.5 = 0.25. The marginal
// variances 0.7 * 0.3 = 0.21 of the two worlds do not give it.
// The contrast Y_{x1} - Y_{x0} is 0 (never), 1 (complier), -1 (defier), 0
// (always): q = 0.5 - 0.1 = 0.4, E[g^2] = 0.5 + 0.1 = 0.6, v = 0.6 - 0.16 = 0.44;
// the independent-noise value 0.21 + 0.21 = 0.42 is a different joint law.
#[test]
fn a_cross_world_spread_uses_the_shared_exogenous_joint_law() {
    let joint = request(
        vec![unit("open", &[])],
        FiniteQuantity::JointProbability(vec![atom(1, 1, 1), atom(0, 1, 0)]),
    );
    let out =
        derive_whole_path_uncertainty(&joint, &execute(&joint), UnitSampling::FixedUnits, &ctx())
            .expect("derives");
    assert!((out.units[0].value - 0.5).abs() < TOL);
    assert!((out.units[0].predictive_variance - 0.25).abs() < TOL);
    assert_eq!(out.routes, vec!["aligned_joint_law"]);

    let contrast = request(
        vec![unit("open", &[])],
        FiniteQuantity::MeanContrast { plus: (1, 1), minus: (0, 1) },
    );
    let out = derive_whole_path_uncertainty(
        &contrast,
        &execute(&contrast),
        UnitSampling::FixedUnits,
        &ctx(),
    )
    .expect("derives");
    assert!((out.units[0].value - 0.4).abs() < TOL);
    assert!((out.units[0].predictive_variance - 0.44).abs() < TOL);
    assert!((out.units[0].predictive_variance - 0.42).abs() > 1e-3);

    // The mean contrast itself executes under any declared coupling (it is
    // linear), but its spread is a property of the joint law: independent or
    // undeclared world noise is refused for the spread.
    let independent = FiniteExecutionRequest {
        coupling: NoiseCoupling::IndependentWorldNoise,
        ..contrast.clone()
    };
    let result = execute(&independent);
    assert!((result.value - 0.4).abs() < TOL);
    let (code, detail) = refusal(derive_whole_path_uncertainty(
        &independent,
        &result,
        UnitSampling::FixedUnits,
        &ctx(),
    ));
    assert_eq!(code, "joint_law_required");
    assert_eq!(
        detail,
        antecedent_core::reason_details::joint_law_propagation::NONLINEAR_NEEDS_ALIGNED_JOINT_LAW
    );
    let undeclared = FiniteExecutionRequest { coupling: NoiseCoupling::Undeclared, ..contrast };
    let result = execute(&undeclared);
    let (code, detail) = refusal(derive_whole_path_uncertainty(
        &undeclared,
        &result,
        UnitSampling::FixedUnits,
        &ctx(),
    ));
    assert_eq!(code, "joint_law_required");
    assert_eq!(
        detail,
        antecedent_core::reason_details::joint_law_propagation::INDEX_PAIRING_REFUSED
    );
}

