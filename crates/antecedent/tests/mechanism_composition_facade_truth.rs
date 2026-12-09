//! The acyclic joint model composed from independently declared mechanisms, through
//! `StudyBuilder::mechanism_composition`, against the hand-computed linear-Gaussian SCM of its
//! kernel check.
//!
//! Hand-computed oracle (linear-Gaussian chain), with
//!   X = 1 + 2 `e_X`
//!   M = 0.5 + 2 X + 1 `e_M`
//!   Y = -1 + 0.5 X + 3 M + 0.5 `e_Y`
//! so that Y = 0.5 + 6.5 X + 3 `e_M` + `e_Y`:
//!   E[X]=1, E[M]=2.5, E[Y]=7; Var X=4, Var M=17, Var Y=178.25
//!   Cov(X,M)=8, Cov(X,Y)=26, Cov(M,Y)=55
//!   do(X=2): E[M]=4.5, E[Y]=13.5, Var X=0, Var M=1, Var Y=9.25, Cov(M,Y)=3
//!   do(M=1): E[Y]=2.5, Var Y=1.25, E[X]=1, Cov(X,Y)=2
//!   E[Y|do(X=1)] - E[Y|do(X=0)] = 6.5
//!
//! The prepared composition returns plain laws and numbers without a unit id, so the test
//! declares the unit it executes and asserts about.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource, StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compile::MechanismSlot;
use antecedent_model::compose::{ContrastArm, Domain, MeanContrast, MechanismFamily};

const TOL: f64 = 1e-12;

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= TOL, "{a} vs {b}");
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: match variable {
            "X" => QuantityRole::Treatment,
            "M" => QuantityRole::Mediator,
            _ => QuantityRole::Outcome,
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

/// A fitted linear-Gaussian mechanism (a registry slot) of `variable` on `parents` with its coefficients.
fn linear(variable: &str, intercept: f64, sigma: f64, parents: &[(&str, f64)]) -> MechanismInput {
    let names: Vec<&str> = parents.iter().map(|(p, _)| *p).collect();
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable),
            parents: names.iter().map(|p| quantity(p)).collect(),
            conditioning_variable_ids: names.iter().map(|p| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: format!("fit:{variable}"),
            evidence_id: format!("data:{variable}"),
            latent_causes: Vec::new(),
        },
        // The mapping a fitted registry slot takes: coefficients by position.
        source: MechanismSource::from_fitted_slot(
            &MechanismSlot::LinearGaussian {
                intercept,
                coeffs: Arc::from(parents.iter().map(|(_, c)| *c).collect::<Vec<f64>>()),
                sigma,
            },
            &names,
        )
        .unwrap(),
        output_support: Domain::Real,
        parent_domains: names.iter().map(|p| ((*p).to_owned(), Domain::Real)).collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn chain_request() -> MechanismCompositionRequest {
    let mechanisms = vec![
        linear("X", 1.0, 2.0, &[]),
        linear("M", 0.5, 1.0, &[("X", 2.0)]),
        linear("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
    ];
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.declaration.parents {
            edges.push((p.variable_id.clone(), m.declaration.output.variable_id.clone()));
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

#[test]
fn composed_chain_laws_and_contrast_match_the_hand_computed_gaussian_scm() {
    let prepared =
        StudyBuilder::mechanism_composition(chain_request(), &ExecutionContext::for_tests(1))
            .unwrap();
    assert_eq!(prepared.family(), MechanismFamily::LinearGaussian);

    let obs = prepared.intervention_law_in(&[], &ExecutionContext::for_tests(1)).unwrap();
    antecedent::evidence_unit!(
        "capability",
        "structural.mechanism_composition_acyclic_joint_model"
    );
    near(obs.mean_of("X").unwrap(), 1.0);
    near(obs.mean_of("M").unwrap(), 2.5);
    near(obs.mean_of("Y").unwrap(), 7.0);
    near(obs.variance_of("X").unwrap(), 4.0);
    near(obs.variance_of("M").unwrap(), 17.0);
    near(obs.variance_of("Y").unwrap(), 178.25);
    near(obs.covariance_of("X", "M").unwrap(), 8.0);
    near(obs.covariance_of("X", "Y").unwrap(), 26.0);
    near(obs.covariance_of("M", "Y").unwrap(), 55.0);

    let do_x =
        prepared.intervention_law_in(&[("X", 2.0)], &ExecutionContext::for_tests(1)).unwrap();
    near(do_x.mean_of("M").unwrap(), 4.5);
    near(do_x.mean_of("Y").unwrap(), 13.5);
    near(do_x.variance_of("X").unwrap(), 0.0);
    near(do_x.variance_of("M").unwrap(), 1.0);
    near(do_x.variance_of("Y").unwrap(), 9.25);
    near(do_x.covariance_of("M", "Y").unwrap(), 3.0);

    let do_m =
        prepared.intervention_law_in(&[("M", 1.0)], &ExecutionContext::for_tests(1)).unwrap();
    near(do_m.mean_of("Y").unwrap(), 2.5);
    near(do_m.variance_of("Y").unwrap(), 1.25);
    near(do_m.mean_of("X").unwrap(), 1.0);
    near(do_m.covariance_of("X", "Y").unwrap(), 2.0);

    let ate = MeanContrast {
        outcome: "Y".into(),
        arms: vec![
            ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] },
            ContrastArm { weight: -1.0, interventions: vec![("X".into(), 0.0)] },
        ],
    };
    near(prepared.mean_contrast_in(&ate, &ExecutionContext::for_tests(1)).unwrap(), 6.5);
}
