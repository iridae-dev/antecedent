//! Discretization of a composed linear-Gaussian model into a finite model,
//! against the closed-form Gaussian value, with the refusals the bridge owes
//! and the paradigm parity table.
//!
//! Hand-computed oracles.
//!
//! One edge, `X = e_X`, `Y = X + e_Y`, two levels each:
//!   X cells are `(-inf, 0)` and `(0, inf)` with values `+-2 phi(0) = +-0.79788456`;
//!   Var Y = 2 so Y cells split at 0 with values `+-sqrt(2) * 0.79788456 = +-1.12837917`;
//!   `Y | X = +0.79788456 ~ N(0.79788456, 1)` puts mass `Phi(0.79788456) = 0.78753`
//!   in the upper cell, so the discretized table mean is
//!   `(2 * 0.78753 - 1) * 1.12837917 = erf(1/sqrt(pi)) * 2/sqrt(pi) = 0.64889`
//!   against the closed-form `0.79788456`: error `0.14899`, and since the only
//!   mechanism with an error is Y's the computed bound equals it.
//!
//! Chain (the composition oracle of the mechanism tests):
//!   X = 1 + 2 `e_X`, M = 0.5 + 2 X + `e_M`, Y = -1 + 0.5 X + 3 M + 0.5 `e_Y`
//!   so `E[Y | do(X = x)] = 0.5 + 6.5 x` and the contrast of two intervention
//!   values is `6.5 (x1 - x0)`.

use antecedent_core::ExecutionContext;
use antecedent_model::compose::{
    ComposedModelSpec, Domain, MechanismContext, MechanismDescriptor, MechanismForm,
    MechanismOrigin, MechanismProvenance, ParentBinding, PosteriorDependence,
};
use antecedent_model::discretized_scm::{
    DiscreteArm, DiscreteContrast, DiscretizationMethod, DiscretizationPlan,
    DiscretizedLinearGaussian,
};

const METHOD: DiscretizationMethod = DiscretizationMethod::EqualProbabilityQuantile;

fn provenance(var: &str) -> MechanismProvenance {
    MechanismProvenance {
        origin: MechanismOrigin::Fitted,
        artifact_id: format!("fit:{var}"),
        evidence_id: format!("data:{var}"),
    }
}

fn binding(var: &str) -> ParentBinding {
    ParentBinding {
        variable: var.into(),
        units: "u".into(),
        transform: "identity".into(),
        domain: Domain::Real,
    }
}

fn lg(var: &str, intercept: f64, sigma: f64, parents: &[(&str, f64)]) -> MechanismDescriptor {
    MechanismDescriptor {
        variable: var.into(),
        form: MechanismForm::LinearGaussian {
            intercept,
            sigma,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        parents: parents.iter().map(|(p, _)| binding(p)).collect(),
        conditioning_set: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
        output_units: "u".into(),
        output_transform: "identity".into(),
        output_support: Domain::Real,
        context: MechanismContext { population: "pop".into(), regime: "observational".into() },
        provenance: provenance(var),
        latents: Vec::new(),
        uncertainty: None,
    }
}

fn spec_of(mechanisms: Vec<MechanismDescriptor>) -> ComposedModelSpec {
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.parents {
            edges.push((p.variable.clone(), m.variable.clone()));
        }
    }
    ComposedModelSpec {
        target: MechanismContext { population: "pop".into(), regime: "observational".into() },
        mechanisms,
        edges,
        invariances: Vec::new(),
        selection_diagrams: Vec::new(),
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: false,
    }
}

fn chain() -> Vec<MechanismDescriptor> {
    vec![
        lg("X", 1.0, 2.0, &[]),
        lg("M", 0.5, 1.0, &[("X", 2.0)]),
        lg("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
    ]
}

fn plan_for(mechanisms: &[MechanismDescriptor], levels: usize) -> DiscretizationPlan {
    DiscretizationPlan {
        method: METHOD,
        levels: mechanisms.iter().map(|m| (m.variable.clone(), levels)).collect(),
    }
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn build(mechanisms: Vec<MechanismDescriptor>, levels: usize) -> DiscretizedLinearGaussian {
    let plan = plan_for(&mechanisms, levels);
    DiscretizedLinearGaussian::from_spec_kernel(&spec_of(mechanisms), &plan, &ctx()).unwrap()
}

fn contrast(outcome: &str, variable: &str, hi: usize, lo: usize) -> DiscreteContrast {
    DiscreteContrast {
        outcome: outcome.into(),
        arms: vec![
            DiscreteArm { weight: 1.0, interventions: vec![(variable.into(), hi)] },
            DiscreteArm { weight: -1.0, interventions: vec![(variable.into(), lo)] },
        ],
    }
}

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

#[test]
fn closed_form_oracle_agrees_and_the_computed_bound_holds_and_shrinks() {
    let mut errors = Vec::new();
    let mut bounds = Vec::new();
    for n in [4_usize, 16, 64] {
        let model = build(chain(), n);
        let lo = n / 4;
        let hi = 3 * n / 4 - 1;
        let x = model.level_values("X").unwrap().to_vec();
        let result = model.mean_contrast_kernel(&contrast("Y", "X", hi, lo), &ctx()).unwrap();
        // Independent closed form: E[Y | do(X = x)] = 0.5 + 6.5 x.
        near(result.closed_form, 6.5 * (x[hi] - x[lo]), 1e-9);
        near(result.arms[0].closed_form_mean, 0.5 + 6.5 * x[hi], 1e-9);
        // The reported error is the distance of the discretized value from the hand truth,
        // not a number read back from the model.
        let hand_error = (result.value - 6.5 * (x[hi] - x[lo])).abs();
        near(result.absolute_error, hand_error, 1e-9);
        // The bound is a guarantee, not a trend.
        assert!(
            result.absolute_error <= result.error_bound + 1e-9,
            "n={n}: error {} above bound {}",
            result.absolute_error,
            result.error_bound
        );
        errors.push(result.absolute_error);
        bounds.push(result.error_bound);
    }
    assert!(bounds[2] < bounds[0], "bound did not shrink: {bounds:?}");
    assert!(errors[2] < 0.02, "64 levels left error {} (bounds {bounds:?})", errors[2]);
    assert!(errors[2] < errors[0], "error did not shrink: {errors:?}");
}

#[test]
fn intervening_on_the_outcome_is_exact_and_has_zero_bound() {
    let model = build(chain(), 8);
    let result = model
        .mean_contrast_kernel(
            &DiscreteContrast {
                outcome: "Y".into(),
                arms: vec![DiscreteArm { weight: 1.0, interventions: vec![("Y".into(), 3)] }],
            },
            &ctx(),
        )
        .unwrap();
    let y = model.level_values("Y").unwrap();
    near(result.value, y[3], 1e-12);
    near(result.closed_form, y[3], 1e-12);
    near(result.error_bound, 0.0, 0.0);
}
