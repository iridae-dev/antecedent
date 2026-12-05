//! Fitted linear-Gaussian mechanisms carried into a target population's composed model
//! under a declared selection diagram: hand-computed laws of the transported system, the typed
//! receipt and identity, precedence of a native refit, selection-arrow-over-invariance, the
//! scoped parameter variance, the sealed artifact a consumer replays, and the named refusals.
//!
//! Source chain (fitted): `X = 1 + 2 e_X`, `M = 0.5 + 2 X + e_M`, `Y = -1 + 0.5 X + 3 M + 0.5 e_Y`.
//! Target: a selection node `S` points into `M` only. `M` is natively refitted in the target as
//! `M = 1.5 + 0.5 X + 2 e_M`; `X` and `Y` are carried. The transported system is therefore
//! `Y = 3.5 + 2 X + 6 e_M + 0.5 e_Y`, so
//!
//! * `E[X] = 1`, `E[M] = 2`, `E[Y] = 5.5`; `Var X = 4`, `Var M = 5`, `Var Y = 52.25`,
//!   `Cov(X, Y) = 8`;
//! * `do(X = 2)`: `E[M] = 2.5`, `E[Y] = 7.5`, `Var Y = 9 * 4 + 0.25 = 36.25`;
//! * `E[Y | do(X = 1)] - E[Y | do(X = 0)] = 0.5 + 3 * 0.5 = 2`; the source's is `6.5`.
//!
//! With the marginal parameter laws of the source chain and a declared independence, the
//! first-order variance of `E[Y | do(X = 2)]` has gradient `(3, 6, 0, 1, 2, 2.5)` over
//! `(a_M, b_MX, a_X, a_Y, b_YX, b_YM)` and equals `0.36 + 0.09 + 0.04 + 0.015625 = 0.505625`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(deprecated, reason = "the direct facade path is the oracle this file checks")]

use std::sync::Arc;

use antecedent::analysis::mechanism_composition::{
    CompositionQueryWire, CompositionResultWire, consume_mechanism_composition_artifact,
};
use antecedent::analysis::transported_mechanism::MechanismTransportDeclaration;
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismRefit, MechanismSource,
    PreparedMechanismComposition, StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compile::MechanismSlot;
use antecedent_model::compose::{
    ContrastArm, Domain, MeanContrast, MechanismUncertainty, SelectionNodeDeclaration,
};

const TOL: f64 = 1e-9;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= TOL, "{a} vs {b}");
}

fn role(variable: &str) -> QuantityRole {
    match variable {
        "X" => QuantityRole::Treatment,
        "M" => QuantityRole::Mediator,
        "Y" => QuantityRole::Outcome,
        _ => QuantityRole::Covariate,
    }
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role: role(variable),
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn declaration_of(variable: &str, parents: &[&str]) -> MechanismDeclaration {
    MechanismDeclaration {
        output: quantity(variable),
        parents: parents.iter().map(|p| quantity(p)).collect(),
        conditioning_variable_ids: parents.iter().map(|p| (*p).to_owned()).collect(),
        origin: MechanismOriginKind::Fitted,
        artifact_id: format!("fit:{variable}"),
        evidence_id: format!("data:{variable}"),
        latent_causes: Vec::new(),
    }
}

fn linear(
    variable: &str,
    intercept: f64,
    sigma: f64,
    parents: &[(&str, f64)],
    declared: bool,
) -> MechanismInput {
    let names: Vec<&str> = parents.iter().map(|(p, _)| *p).collect();
    let coefficients: Vec<(String, f64)> =
        parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect();
    let source = if declared {
        MechanismSource::DeclaredLinear { intercept, sigma, coefficients }
    } else {
        let slot = MechanismSlot::LinearGaussian {
            intercept,
            coeffs: Arc::from(parents.iter().map(|(_, c)| *c).collect::<Vec<f64>>()),
            sigma,
        };
        MechanismSource::from_fitted_slot(&slot, &names).unwrap()
    };
    MechanismInput {
        declaration: declaration_of(variable, &names),
        source,
        output_support: Domain::Real,
        parent_domains: names.iter().map(|p| ((*p).to_owned(), Domain::Real)).collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn chain(declared: bool) -> Vec<MechanismInput> {
    vec![
        linear("X", 1.0, 2.0, &[], declared),
        linear("M", 0.5, 1.0, &[("X", 2.0)], declared),
        linear("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)], declared),
    ]
}

fn prepare(
    mechanisms: Vec<MechanismInput>,
    dependence: DependenceInput,
    admit_declared: bool,
) -> PreparedMechanismComposition {
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.declaration.parents {
            edges.push((p.variable_id.clone(), m.declaration.output.variable_id.clone()));
        }
    }
    StudyBuilder::mechanism_composition(
        MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            edges,
            admissions: Vec::new(),
            dependence,
            admit_declared_mechanisms: admit_declared,
        },
        &ctx(),
    )
    .unwrap()
}

/// `M` refitted in the target: `M = 1.5 + 0.5 X + 2 e_M`.
fn refit_m(intercept: f64, uncertainty: Option<MechanismUncertainty>) -> MechanismRefit {
    MechanismRefit {
        variable_id: "M".into(),
        source: MechanismSource::FittedLinear {
            intercept,
            sigma: 2.0,
            coefficients: vec![("X".into(), 0.5)],
        },
        artifact_id: "fit:M:target".into(),
        evidence_id: "data:M:target".into(),
        uncertainty,
    }
}

fn transport(into: &[&str], refits: Vec<MechanismRefit>) -> MechanismTransportDeclaration {
    MechanismTransportDeclaration {
        target_population_id: "clinic_b".into(),
        target_regime_id: "observational".into(),
        selection_nodes: vec![SelectionNodeDeclaration {
            name: "S".into(),
            points_into: into.iter().map(|v| (*v).to_owned()).collect(),
        }],
        target_refits: refits,
        invariances: Vec::new(),
        dependence: DependenceInput::Unknown,
    }
}

fn ate() -> MeanContrast {
    MeanContrast {
        outcome: "Y".into(),
        arms: vec![
            ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] },
            ContrastArm { weight: -1.0, interventions: vec![("X".into(), 0.0)] },
        ],
    }
}

#[test]
fn a_refit_replaces_the_carried_mechanism_and_is_never_averaged() {
    antecedent::evidence_unit!("capability", "structural.fitted_mechanism_transport");
    let source = prepare(chain(false), DependenceInput::Unknown, false);
    // No selection arrow at all: everything is carried unless a refit is supplied.
    let carried = source.transport_compiled(&transport(&[], vec![]), &ctx()).unwrap();
    near(carried.mean_contrast(&ate()).unwrap(), 6.5);
    assert_eq!(carried.transported_variables(), vec!["M", "X", "Y"]);
    let replaced =
        source.transport_compiled(&transport(&[], vec![refit_m(1.5, None)]), &ctx()).unwrap();
    near(replaced.mean_contrast(&ate()).unwrap(), 2.0);
    assert_ne!(replaced.identity_hex(), carried.identity_hex());
}

#[test]
fn the_sealed_artifact_is_the_existing_one_and_replays_to_the_same_bits() {
    antecedent::evidence_unit!("capability", "structural.fitted_mechanism_query");
    let source = prepare(chain(false), DependenceInput::Unknown, false);
    let transported =
        source.transport_to(&transport(&["M"], vec![refit_m(1.5, None)]), &ctx()).unwrap();
    let query = CompositionQueryWire::GaussianInterventionLaw {
        interventions: vec![("X".into(), 2.0)],
        outcome: "Y".into(),
    };
    let exported = transported.export(query, &ctx()).unwrap();
    let CompositionResultWire::GaussianLaw { mean_bits, variance_bits, .. } = &exported.result
    else {
        panic!("a Gaussian law was asked for");
    };
    // Under do(X=2), the target M has mean 1.5 + 0.5*2 and variance 2^2.
    // The carried Y uses intercept -1, X coefficient 0.5, M coefficient 3
    // and independent innovation variance 0.5^2.
    near(f64::from_bits(*mean_bits), -1.0 + 0.5 * 2.0 + 3.0 * (1.5 + 0.5 * 2.0));
    near(f64::from_bits(*variance_bits), 9.0 * 4.0 + 0.25);

    let consumed = consume_mechanism_composition_artifact(
        &exported.bytes,
        Some(&exported.premises_digest),
        &ctx(),
    )
    .unwrap();
    let (mean, variance) = consumed.gaussian_law().unwrap();
    assert_eq!(mean.to_bits(), *mean_bits);
    assert_eq!(variance.to_bits(), *variance_bits);
    assert_eq!(consumed.premises_digest, exported.premises_digest);
}
