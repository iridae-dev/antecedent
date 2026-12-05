//! Intercept-only Gaussian moments of the typed-mechanism publishers.
//!
//! Four rows `[-1, 0, 1, 2]` have mean `0.5`, residual sum of squares `5` and
//! three residual degrees of freedom, so the variance is `5/3` and the mean's
//! sampling variance is `5/12`. Shifting every row by `3` moves the mean to `3.5`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "These fixtures retain behavioral coverage of the public compatibility entry points."
)]
#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::collections::BTreeMap;

use antecedent::analysis::typed_transported_mechanism::{
    FittedMechanism, MeanSpec, MechanismSpec, ParameterDependence, ResponseFamily,
    TypedTransportRequest, fit_typed_mechanism, refit_typed_mechanism_in_target,
    transport_typed_mechanisms,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compose::{
    ContrastArm, MeanContrast, MechanismContext, MechanismOrigin, MechanismProvenance,
    SelectionDiagramDeclaration,
};
use antecedent_model::typed_mechanism_transport::fit_mechanism;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const MEAN: f64 = 0.5;
const VARIANCE: f64 = 5.0 / 3.0;
const MEAN_VARIANCE: f64 = 5.0 / 12.0;

fn score(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &'static str,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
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
    let (values, passed) = check();
    assert!(passed, "{test}: {values:?}");
    tally.bind_validation(
        &construction,
        ScopeFacts {
            row_count: 4,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn columns(shift: f64) -> BTreeMap<String, Vec<f64>> {
    BTreeMap::from([("x".into(), vec![-1.0 + shift, shift, 1.0 + shift, 2.0 + shift])])
}

fn context(population: &str) -> MechanismContext {
    MechanismContext { population: population.into(), regime: "observational".into() }
}

fn provenance(population: &str) -> MechanismProvenance {
    MechanismProvenance {
        origin: MechanismOrigin::Fitted,
        artifact_id: format!("fit:{population}:x"),
        evidence_id: format!("evidence:{population}"),
    }
}

fn spec() -> MechanismSpec {
    MechanismSpec {
        variable: "x".into(),
        parents: vec![],
        mean: MeanSpec::Polynomial { degree: 1, interactions: false },
        family: ResponseFamily::Gaussian,
    }
}

fn moments(fit: &FittedMechanism) -> Vec<f64> {
    vec![fit.parameters()[0], fit.parameters()[1].exp().powi(2), fit.covariance()[0]]
}

fn close(values: &[f64], expected: &[f64]) -> bool {
    values.len() == expected.len()
        && values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-8)
}

fn composition(
    ctx: &ExecutionContext,
) -> antecedent::analysis::typed_transported_mechanism::TypedTransportedComposition {
    let source =
        fit_mechanism(&spec(), &columns(0.0), context("source"), provenance("source"), None)
            .expect("source fit");
    let request = TypedTransportRequest {
        target: context("target"),
        diagram: SelectionDiagramDeclaration {
            source_population: "source".into(),
            target_population: "target".into(),
            selection_nodes: vec![],
        },
        source_mechanisms: vec![source],
        target_mechanisms: vec![],
        invariances: vec![],
        dependence: ParameterDependence::Unknown,
        invariance_level: 0.01,
    };
    transport_typed_mechanisms(&request, ctx).expect("typed composition")
}

fn contrast() -> MeanContrast {
    MeanContrast {
        outcome: "x".into(),
        arms: vec![ContrastArm { weight: 1.0, interventions: vec![] }],
    }
}

#[doc = "antecedent-measurement-group 2093 once"]
#[doc = "antecedent-measurement-assay capability:structural.typed_mechanism_fit transport.typed_mechanism_fit.values.1 cov.typed_fit.not_applicable.frequentist.none.l95.typed_fit_matches_the_sample_moments.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn typed_fit_matches_the_sample_moments() {
    score(
        "structural.typed_mechanism_fit",
        "transport.typed_mechanism_fit.values.1",
        "typed_fit_matches_the_sample_moments",
        "TypedFit",
        || {
            let ctx = ExecutionContext::for_tests(1);
            let Ok(fit) = fit_typed_mechanism(
                &spec(),
                &columns(0.0),
                context("source"),
                provenance("source"),
                None,
                &ctx,
            ) else {
                return (Vec::new(), false);
            };
            let values = moments(&fit);
            (values.clone(), close(&values, &[MEAN, VARIANCE, MEAN_VARIANCE]))
        },
    );
}

#[doc = "antecedent-measurement-group 2094 once"]
#[doc = "antecedent-measurement-assay capability:structural.typed_mechanism_refit transport.typed_mechanism_refit.values.1 cov.typed_refit.not_applicable.frequentist.none.l95.typed_refit_matches_the_shifted_moments.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn typed_refit_matches_the_shifted_moments() {
    score(
        "structural.typed_mechanism_refit",
        "transport.typed_mechanism_refit.values.1",
        "typed_refit_matches_the_shifted_moments",
        "TypedRefit",
        || {
            let ctx = ExecutionContext::for_tests(1);
            let source = fit_mechanism(
                &spec(),
                &columns(0.0),
                context("source"),
                provenance("source"),
                None,
            )
            .expect("source fit");
            let Ok(fit) = refit_typed_mechanism_in_target(
                &source,
                &columns(3.0),
                context("target"),
                provenance("target"),
                &ctx,
            ) else {
                return (Vec::new(), false);
            };
            let values = moments(&fit);
            (values.clone(), close(&values, &[MEAN + 3.0, VARIANCE, MEAN_VARIANCE]))
        },
    );
}

#[doc = "antecedent-measurement-group 2095 once"]
#[doc = "antecedent-measurement-assay capability:structural.typed_transport_contrast transport.typed_mechanism_point.values.1 cov.typed_point.not_applicable.frequentist.none.l95.typed_point_matches_the_sample_mean.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn typed_point_matches_the_sample_mean() {
    score(
        "structural.typed_transport_contrast",
        "transport.typed_mechanism_point.values.1",
        "typed_point_matches_the_sample_mean",
        "TypedPoint",
        || {
            let ctx = ExecutionContext::for_tests(1);
            let carried = composition(&ctx);
            let Ok(point) = carried.mean_contrast(&contrast(), 64, &ctx) else {
                return (Vec::new(), false);
            };
            let values = vec![point.value, point.monte_carlo_se];
            (values.clone(), close(&values, &[MEAN, 0.0]))
        },
    );
}

#[doc = "antecedent-measurement-group 2096 once"]
#[doc = "antecedent-measurement-assay capability:structural.typed_transport_uncertainty transport.typed_mechanism_uncertainty.values.1 cov.typed_uncertainty.not_applicable.frequentist.none.l95.typed_uncertainty_matches_the_mean_variance.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn typed_uncertainty_matches_the_mean_variance() {
    score(
        "structural.typed_transport_uncertainty",
        "transport.typed_mechanism_uncertainty.values.1",
        "typed_uncertainty_matches_the_mean_variance",
        "TypedUncertainty",
        || {
            let ctx = ExecutionContext::for_tests(1);
            let carried = composition(&ctx);
            let Ok(uncertainty) = carried.mean_contrast_uncertainty(&contrast(), 64, &ctx) else {
                return (Vec::new(), false);
            };
            let values = vec![uncertainty.estimate.value, uncertainty.variance];
            (values.clone(), close(&values, &[MEAN, MEAN_VARIANCE]))
        },
    );
}
