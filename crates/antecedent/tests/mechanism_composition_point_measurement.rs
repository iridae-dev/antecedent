//! Fixed mechanism-composition fixtures.
//!
//! The chain is `X = 1 + 2 e_X`, `M = 0.5 + 2 X + e_M`,
//! `Y = -1 + 0.5 X + 3 M + 0.5 e_Y`. The joint law, the interventions and the
//! contrast 6.5 are that closed form. The delta-method variance 0.648625 is the
//! independent blocks plus `2 * 6 * 4.5 * 0.002` from the declared covariance
//! of `b_MX` and `b_YM`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource, StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compile::MechanismSlot;
use antecedent_model::compose::{
    ContrastArm, CrossCovarianceBlock, Domain, MeanContrast, MechanismUncertainty, ParameterTerm,
    UncertaintyMeaning,
};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn score(
    test: &'static str,
    label: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
) {
    let unit = "structural.mechanism_composition_acyclic_joint_model";
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
        .measures("capability", unit)
        .for_product(product);
    let construction = Construction {
        query: query.into(),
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
    };
    let scope = ScopeFacts {
        row_count: 3,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    {
        let returned = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}

fn quantity(variable: &str) -> ScientificQuantity {
    let role = match variable {
        "X" => QuantityRole::Treatment,
        "M" => QuantityRole::Mediator,
        "Y" => QuantityRole::Outcome,
        _ => QuantityRole::Covariate,
    };
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role,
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
    let names: Vec<&str> = parents.iter().map(|(name, _)| *name).collect();
    let slot = MechanismSlot::LinearGaussian {
        intercept,
        coeffs: Arc::from(parents.iter().map(|(_, coefficient)| *coefficient).collect::<Vec<_>>()),
        sigma,
    };
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable),
            parents: names.iter().copied().map(quantity).collect(),
            conditioning_variable_ids: names.iter().map(|name| (*name).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: format!("fit:{variable}"),
            evidence_id: format!("data:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::from_fitted_slot(&slot, &names).unwrap(),
        output_support: Domain::Real,
        parent_domains: names.iter().map(|name| ((*name).to_owned(), Domain::Real)).collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn chain() -> Vec<MechanismInput> {
    vec![
        linear("X", 1.0, 2.0, &[]),
        linear("M", 0.5, 1.0, &[("X", 2.0)]),
        linear("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
    ]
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

fn contrast(x: f64) -> MeanContrast {
    MeanContrast {
        outcome: "Y".into(),
        arms: vec![ContrastArm { weight: 1.0, interventions: vec![("X".into(), x)] }],
    }
}

fn difference() -> MeanContrast {
    MeanContrast {
        outcome: "Y".into(),
        arms: vec![
            ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] },
            ContrastArm { weight: -1.0, interventions: vec![("X".into(), 0.0)] },
        ],
    }
}

#[doc = "antecedent-measurement-group 2009 once"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_composition_acyclic_joint_model mechanism_composition.acyclic_joint_model.point.1 cov.composed_gaussian.not_applicable.frequentist.none.l95.composed_gaussian_matches_the_fixture.v2_validation_not_applicable.gaussian"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn composed_gaussian_matches_the_fixture() {
    let truth = [
        (1.0, 1e-12),
        (2.5, 1e-12),
        (7.0, 1e-12),
        (4.0, 1e-12),
        (17.0, 1e-12),
        (178.25, 1e-12),
        (8.0, 1e-12),
        (26.0, 1e-12),
        (55.0, 1e-12),
        (4.5, 1e-12),
        (13.5, 1e-12),
        (1.0, 1e-12),
        (9.25, 1e-12),
        (3.0, 1e-12),
        (6.5, 1e-12),
    ];
    score(
        "composed_gaussian_matches_the_fixture",
        "gaussian",
        "mechanism_composition.acyclic_joint_model.point.1",
        "linear_gaussian_chain",
        "ComposedGaussian",
        || {
            let prepared =
                StudyBuilder::mechanism_composition(request_of(chain()), &ctx()).unwrap();
            let observed = prepared.intervention_law_in(&[], &ctx()).unwrap();
            let intervened = prepared.intervention_law_in(&[("X", 2.0)], &ctx()).unwrap();
            let effect = prepared.mean_contrast_in(&difference(), &ctx()).unwrap();
            vec![
                observed.mean_of("X").unwrap(),
                observed.mean_of("M").unwrap(),
                observed.mean_of("Y").unwrap(),
                observed.variance_of("X").unwrap(),
                observed.variance_of("M").unwrap(),
                observed.variance_of("Y").unwrap(),
                observed.covariance_of("X", "M").unwrap(),
                observed.covariance_of("X", "Y").unwrap(),
                observed.covariance_of("M", "Y").unwrap(),
                intervened.mean_of("M").unwrap(),
                intervened.mean_of("Y").unwrap(),
                intervened.variance_of("M").unwrap(),
                intervened.variance_of("Y").unwrap(),
                intervened.covariance_of("M", "Y").unwrap(),
                effect,
            ]
        },
        &truth,
    );
}

fn uncertain_chain() -> Vec<MechanismInput> {
    let mut mechanisms = chain();
    let marginal = |terms: Vec<ParameterTerm>, covariance: Vec<f64>| MechanismUncertainty {
        meaning: UncertaintyMeaning::SamplingDistribution,
        parameters: terms,
        covariance,
    };
    mechanisms[0].uncertainty = Some(marginal(vec![ParameterTerm::Intercept], vec![0.25]));
    mechanisms[1].uncertainty = Some(marginal(
        vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
        vec![0.04, -0.01, -0.01, 0.01],
    ));
    mechanisms[2].uncertainty = Some(marginal(
        vec![
            ParameterTerm::Intercept,
            ParameterTerm::Coefficient("X".into()),
            ParameterTerm::Coefficient("M".into()),
        ],
        vec![0.09, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0025],
    ));
    mechanisms
}

fn cross_blocks() -> Vec<CrossCovarianceBlock> {
    let m_terms = vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())];
    let x_terms = vec![ParameterTerm::Intercept];
    let y_terms = vec![
        ParameterTerm::Intercept,
        ParameterTerm::Coefficient("M".into()),
        ParameterTerm::Coefficient("X".into()),
    ];
    let block = |first: &str,
                 second: &str,
                 first_parameters: &[ParameterTerm],
                 second_parameters: &[ParameterTerm],
                 values: Vec<f64>| {
        CrossCovarianceBlock {
            first: first.into(),
            second: second.into(),
            first_parameters: first_parameters.to_vec(),
            second_parameters: second_parameters.to_vec(),
            values,
        }
    };
    vec![
        block("M", "Y", &m_terms, &y_terms, vec![0.0, 0.0, 0.0, 0.0, 0.002, 0.0]),
        block("M", "X", &m_terms, &x_terms, vec![0.0, 0.0]),
        block("X", "Y", &x_terms, &y_terms, vec![0.0, 0.0, 0.0]),
    ]
}

#[doc = "antecedent-measurement-group 2010 once"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_composition_acyclic_joint_model mechanism_composition.acyclic_joint_model.delta_variance.1 cov.composed_delta.not_applicable.frequentist.none.l95.composed_delta_matches_the_fixture.v2_validation_not_applicable.delta"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn composed_delta_matches_the_fixture() {
    let truth = [(13.5, 1e-12), (0.648_625, 1e-12)];
    score(
        "composed_delta_matches_the_fixture",
        "delta",
        "mechanism_composition.acyclic_joint_model.delta_variance.1",
        "declared_cross_covariance",
        "ComposedDelta",
        || {
            let mut request = request_of(uncertain_chain());
            request.dependence = DependenceInput::CrossCovariance { blocks: cross_blocks() };
            let prepared = StudyBuilder::mechanism_composition(request, &ctx()).unwrap();
            let uncertainty =
                prepared.mean_contrast_uncertainty_in(&contrast(2.0), &ctx()).unwrap();
            vec![uncertainty.point, uncertainty.variance]
        },
        &truth,
    );
}
