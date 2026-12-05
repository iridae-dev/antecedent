//! Facade truth for the discretized linear-Gaussian SCM, through the compiled routes a user
//! reaches (`Study::compile_discretized_composition` then `Study::compile_discretized_mean_contrast`).
//!
//! Chain `X = 1 + 2 e`, `M = 0.5 + 2 X + e`, `Y = -1 + 0.5 X + 3 M + 0.5 e`:
//! `E[Y | do(X = v)] = 0.5 + 6.5 v`, so a contrast of two cells has the closed form
//! `6.5 (v_hi - v_lo)` at the cells' own values. The reported error is the distance from that
//! hand truth, it stays within the computed bound at 4, 16 and 64 levels, and the bound shrinks.
//!
//! One edge `X = e_X`, `Y = X + e_Y` at two levels: cells `+-2 phi(0) = +-0.79788456`, the
//! discretized table mean `erf(1/sqrt(pi)) * 2/sqrt(pi) = 0.64889` against the closed form
//! `0.79788456`, and the bound equals the error.
//!
//! The contrast is plain data without a unit id, so each test declares the unit it executes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::discretized_composition::{
    BRIDGE_CALIBRATION, BRIDGE_INFERENCE, DiscreteArm, DiscreteContrast, DiscretizationMethod,
    DiscretizationPlan,
};
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource, Study,
    StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compile::MechanismSlot;
use antecedent_model::compose::Domain;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: match variable {
            "X" => QuantityRole::Treatment,
            "M" => QuantityRole::Mediator,
            "Y" => QuantityRole::Outcome,
            _ => QuantityRole::Covariate,
        },
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn linear(variable: &str, intercept: f64, sigma: f64, parents: &[(&str, f64)]) -> MechanismInput {
    let names: Vec<&str> = parents.iter().map(|(parent, _)| *parent).collect();
    let slot = MechanismSlot::LinearGaussian {
        intercept,
        coeffs: Arc::from(parents.iter().map(|(_, coefficient)| *coefficient).collect::<Vec<_>>()),
        sigma,
    };
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable),
            parents: names.iter().copied().map(quantity).collect(),
            conditioning_variable_ids: names.iter().copied().map(str::to_owned).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: format!("fit:{variable}"),
            evidence_id: format!("data:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::from_fitted_slot(&slot, &names).unwrap(),
        output_support: Domain::Real,
        parent_domains: names.iter().copied().map(|name| (name.to_owned(), Domain::Real)).collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn request_of(mechanisms: Vec<MechanismInput>) -> MechanismCompositionRequest {
    let mut edges = Vec::new();
    for mechanism in &mechanisms {
        for parent in &mechanism.declaration.parents {
            edges.push((
                parent.variable_id.clone(),
                mechanism.declaration.output.variable_id.clone(),
            ));
        }
    }
    MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms,
        edges,
        admissions: Vec::new(),
        dependence: DependenceInput::Unknown,
        admit_declared_mechanisms: false,
    }
}

fn chain() -> MechanismCompositionRequest {
    request_of(vec![
        linear("X", 1.0, 2.0, &[]),
        linear("M", 0.5, 1.0, &[("X", 2.0)]),
        linear("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
    ])
}

fn edge() -> MechanismCompositionRequest {
    request_of(vec![linear("X", 0.0, 1.0, &[]), linear("Y", 0.0, 1.0, &[("X", 1.0)])])
}

fn contrast(hi: usize, lo: usize) -> DiscreteContrast {
    DiscreteContrast {
        outcome: "Y".into(),
        arms: vec![
            DiscreteArm { weight: 1.0, interventions: vec![("X".into(), hi)] },
            DiscreteArm { weight: -1.0, interventions: vec![("X".into(), lo)] },
        ],
    }
}

/// Discretize `request` at `levels` through the compiled routes and read `contrast_of(values)`.
fn contrast_at(
    request: MechanismCompositionRequest,
    levels: usize,
    contrast_of: impl FnOnce(&[f64]) -> DiscreteContrast,
) -> (Vec<f64>, antecedent::analysis::discretized_composition::DiscretizedContrast) {
    let prepared = StudyBuilder::mechanism_composition(request, &ctx()).unwrap();
    let plan = DiscretizationPlan::uniform(
        DiscretizationMethod::EqualProbabilityQuantile,
        prepared.variables(),
        levels,
    );
    let bridge = Study::compile_discretized_composition(&prepared, &plan, &ctx())
        .unwrap()
        .execute(&ctx())
        .unwrap();
    let scm = Study::compile_discretized_scm(&prepared, &plan, &ctx())
        .expect("discretized scm")
        .execute(&ctx())
        .expect("discretized scm");
    antecedent::evidence_unit!("capability", "structural.discretized_linear_gaussian_scm");
    assert_eq!(scm.source_plan_identity(), prepared.plan_identity_hex());
    let values = bridge.level_values("X").unwrap().to_vec();
    let wanted = contrast_of(&values);
    let result = Study::compile_discretized_mean_contrast(&bridge, &wanted, &ctx())
        .unwrap()
        .execute(&ctx())
        .unwrap();
    (values, result)
}

#[test]
fn facade_closed_form_agrees_and_the_computed_bound_holds_and_shrinks() {
    antecedent::evidence_unit!("capability", "structural.discretized_linear_gaussian_bridge");
    let mut errors = Vec::new();
    let mut bounds = Vec::new();
    for n in [4_usize, 16, 64] {
        let lo = n / 4;
        let hi = 3 * n / 4 - 1;
        let (x, result) = contrast_at(chain(), n, |_| contrast(hi, lo));
        // Independent closed form: E[Y | do(X = x)] = 0.5 + 6.5 x.
        near(result.closed_form, 6.5 * (x[hi] - x[lo]), 1e-9);
        near(result.arms[0].closed_form_mean, 0.5 + 6.5 * x[hi], 1e-9);
        // The error is the distance of the discretized value from the hand truth.
        let hand_error = (result.value - 6.5 * (x[hi] - x[lo])).abs();
        near(result.absolute_error, hand_error, 1e-9);
        assert!(
            result.absolute_error <= result.error_bound + 1e-9,
            "n={n}: error {} above bound {}",
            result.absolute_error,
            result.error_bound
        );
        assert_eq!(result.inference, BRIDGE_INFERENCE);
        assert_eq!(result.calibration, BRIDGE_CALIBRATION);
        errors.push(result.absolute_error);
        bounds.push(result.error_bound);
    }
    assert!(bounds[2] < bounds[0], "bound did not shrink: {bounds:?}");
    assert!(errors[2] < 0.02, "64 levels left error {} (bounds {bounds:?})", errors[2]);
    assert!(errors[2] < errors[0], "error did not shrink: {errors:?}");
}

#[test]
fn facade_one_edge_two_levels_matches_the_hand_computed_table_mean() {
    antecedent::evidence_unit!("capability", "structural.discretized_linear_gaussian_bridge");
    let (x, result) = contrast_at(edge(), 2, |_| DiscreteContrast {
        outcome: "Y".into(),
        arms: vec![DiscreteArm { weight: 1.0, interventions: vec![("X".into(), 1)] }],
    });
    near(x[0], -0.797_884_560_8, 1e-9);
    near(x[1], 0.797_884_560_8, 1e-9);
    near(result.closed_form, 0.797_884_560_8, 1e-9);
    // erf(1/sqrt(pi)) * 2/sqrt(pi) and its gap to 2 phi(0).
    near(result.value, 0.648_888_563_189, 1e-8);
    near(result.absolute_error, 0.148_995_997_614, 1e-8);
    // One mechanism carries the error on a one-edge path, so the bound is the error itself.
    near(result.error_bound, result.absolute_error, 1e-9);
    assert!(!result.parameter_uncertainty_not_propagated);
}
