//! Engineering tests of the surface `discretized_scm_reference.rs` covers. `discretized_scm_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent_core::ExecutionContext;
use antecedent_model::compose::{
    ComposedModelSpec, Domain, MechanismContext, MechanismDescriptor, MechanismForm,
    MechanismOrigin, MechanismProvenance, ParentBinding, PosteriorDependence,
};
use antecedent_model::discretized_scm::{
    DiscreteArm, DiscreteContrast, DiscretizationMethod, DiscretizationPlan,
    DiscretizedLinearGaussian,
};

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

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

#[test]
fn three_digit_levels_keep_numeric_mean_and_parent_error_bound() {
    let spec = spec_of(vec![lg("X", 0.0, 1.0, &[]), lg("Y", 0.3, 0.3, &[("X", 2.0)])]);
    let plan = |x, y| DiscretizationPlan {
        method: DiscretizationMethod::EqualProbabilityQuantile,
        levels: [("X".to_owned(), x), ("Y".to_owned(), y)].into_iter().collect(),
    };
    let contrast = |level| DiscreteContrast {
        outcome: "Y".into(),
        arms: vec![DiscreteArm { weight: 1.0, interventions: vec![("X".into(), level)] }],
    };
    let model = DiscretizedLinearGaussian::from_spec_kernel(&spec, &plan(2, 101), &ctx()).unwrap();
    let result = model.mean_contrast_kernel(&contrast(1), &ctx()).unwrap();
    let x_name = &model.level_names("X").unwrap()[1];
    let law = model.finite_model().law(&[("X", x_name.as_str())], &ctx()).unwrap();
    let names = model.level_names("Y").unwrap();
    let values = model.level_values("Y").unwrap();
    let expected: f64 = law
        .marginal("Y")
        .unwrap()
        .iter()
        .map(|(name, p)| p * values[names.iter().position(|candidate| candidate == name).unwrap()])
        .sum();
    assert!((result.value - expected).abs() < 1e-12, "{} vs {expected}", result.value);

    // With X fixed, Y's mechanism error is the entire bound. This checks the
    // parent-configuration index independently of the label ordering.
    let model = DiscretizedLinearGaussian::from_spec_kernel(&spec, &plan(101, 2), &ctx()).unwrap();
    let result = model.mean_contrast_kernel(&contrast(100), &ctx()).unwrap();
    let arm = &result.arms[0];
    let error = (arm.discretized_mean - arm.closed_form_mean).abs();
    assert!(
        (arm.mean_error_bound - error).abs() < 1e-10,
        "bound {} vs {error}",
        arm.mean_error_bound
    );
}
