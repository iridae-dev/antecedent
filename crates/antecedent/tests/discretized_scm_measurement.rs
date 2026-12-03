//! Discretized Gaussian contrast against the truncated-normal cells.
//!
//! `X ~ N(1, 4)`. Four equal-probability cells have conditional means
//! `1 + 8 (phi(edge_j) - phi(edge_{j+1}))`, with the outer densities zero.
//! `E[Y | do(X = v)] = 0.5 + 6.5 v`, so the top-minus-bottom closed form is
//! `6.5` times the gap of those cell means. After `M` is refit as `1 + 3 X`
//! the same gap is scaled by `9.5`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::discretized_composition::{
    DiscreteArm, DiscreteContrast, DiscretizationMethod, DiscretizationPlan,
};
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource, StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compile::MechanismSlot;
use antecedent_model::compose::Domain;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
/// `Phi^{-1}(0.75)`, the only finite interior edge of a four-cell grid besides zero.
const QUARTILE: f64 = 0.674_489_750_196_081_7;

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
        coeffs: Arc::from(parents.iter().map(|(_, coeff)| *coeff).collect::<Vec<f64>>()),
        sigma,
    };
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable),
            parents: names.iter().map(|parent| quantity(parent)).collect(),
            conditioning_variable_ids: names.iter().map(|parent| (*parent).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: format!("fit:{variable}"),
            evidence_id: format!("data:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::from_fitted_slot(&slot, &names).expect("slot"),
        output_support: Domain::Real,
        parent_domains: names.iter().map(|parent| ((*parent).to_owned(), Domain::Real)).collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn chain(m_intercept: f64, m_slope: f64) -> MechanismCompositionRequest {
    let mechanisms = vec![
        linear("X", 1.0, 2.0, &[]),
        linear("M", m_intercept, 1.0, &[("X", m_slope)]),
        linear("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
    ];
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

fn contrast() -> DiscreteContrast {
    DiscreteContrast {
        outcome: "Y".into(),
        arms: vec![
            DiscreteArm { weight: 1.0, interventions: vec![("X".into(), 3)] },
            DiscreteArm { weight: -1.0, interventions: vec![("X".into(), 0)] },
        ],
    }
}

/// Conditional means of the four equal-probability cells of `N(1, 4)`.
fn cell_means() -> [f64; 4] {
    let phi = |z: f64| (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let edge = |k: usize| match k {
        0 | 4 => 0.0,
        1 => phi(-QUARTILE),
        2 => phi(0.0),
        3 => phi(QUARTILE),
        _ => unreachable!(),
    };
    std::array::from_fn(|j| 1.0 + 2.0 * 4.0 * (edge(j) - edge(j + 1)))
}

#[doc = "antecedent-measurement-group 2101 once"]
#[doc = "antecedent-measurement-assay capability:structural.discretized_linear_gaussian_scm model.discretized_linear_gaussian_scm.values.1 cov.discretized_scm.not_applicable.frequentist.none.l95.discretized_contrast_matches_the_cell_means.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn discretized_contrast_matches_the_cell_means() {
    let unit = "structural.discretized_linear_gaussian_scm";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "discretized_contrast_matches_the_cell_means",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("model.discretized_linear_gaussian_scm.values.1");
    let ctx = ExecutionContext::for_tests(1);
    let plan = DiscretizationPlan::uniform(
        DiscretizationMethod::EqualProbabilityQuantile,
        &[String::from("X"), String::from("M"), String::from("Y")],
        4,
    );
    let run = |intercept: f64, slope: f64| {
        let prepared = StudyBuilder::mechanism_composition(chain(intercept, slope), &ctx)
            .expect("composition");
        let bridge = Study::compile_discretized_composition(&prepared, &plan, &ctx)
            .expect("bridge program")
            .execute(&ctx)
            .expect("bridge");
        let cells = bridge.level_values("X").expect("X cells").to_vec();
        let result = Study::compile_discretized_mean_contrast(&bridge, &contrast(), &ctx)
            .expect("contrast program")
            .execute(&ctx)
            .expect("contrast");
        (cells, result)
    };
    let (cells, original) = run(0.5, 2.0);
    let (_, refit) = run(1.0, 3.0);
    let expected_cells = cell_means();
    let gap = expected_cells[3] - expected_cells[0];
    let mut values = cells.clone();
    values.extend([original.closed_form, original.value, refit.closed_form, refit.value]);
    let cells_match = cells.len() == 4
        && cells.iter().zip(expected_cells).all(|(got, want)| (got - want).abs() < 1e-8);
    let forms = (original.closed_form - 6.5 * gap).abs() < 1e-8
        && (refit.closed_form - 9.5 * gap).abs() < 1e-8
        && (original.absolute_error - (original.value - original.closed_form).abs()).abs() < 1e-12
        && original.absolute_error <= original.error_bound + 1e-9
        && refit.absolute_error <= refit.error_bound + 1e-9;
    assert!(cells_match && forms, "{values:?} vs {expected_cells:?}");
    tally.bind_validation(
        &Construction {
            query: "DiscretizedScm".into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: 4,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
