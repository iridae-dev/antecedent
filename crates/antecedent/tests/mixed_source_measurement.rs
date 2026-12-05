//! Mixed-source front door against the enumerated structural risks.
//!
//! `X -> Z -> Y` with `X <-> Y`. An observational study measures `{X, Z}` and a
//! trial of `do(Z)` measures `{X, Y}`. `P(Y = 1 | do(X))` is the structural
//! model with `X` set.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

#[path = "common/mod.rs"]
mod calibration_support;
#[path = "../../antecedent-estimate/tests/common/mod.rs"]
mod common;
#[path = "../../antecedent-estimate/tests/common/mixed_fixture.rs"]
mod mixed_fixture;

use antecedent::StudyBuilder;
use antecedent_core::ExecutionContext;
use antecedent_expr::ExactEvaluationLimits;
use antecedent_identify::{
    MIXED_SOURCE_DEFAULT_LIMITS, MixedSourceDecision, bind_mixed_source_catalog,
    decide_mixed_source,
};
use calibration_support::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};
use common::z_scm::risk_of;
use mixed_fixture::{X, Y, build, frontdoor_scm, graph, query, request, study};

const LEVEL: f64 = 0.95;

#[doc = "antecedent-measurement-group 2109 once"]
#[doc = "antecedent-measurement-assay capability:structural.mixed_source_point transport.mixed_source_point.values.1 cov.mixed_source.not_applicable.frequentist.none.l95.mixed_source_matches_the_frontdoor.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn mixed_source_matches_the_frontdoor() {
    let unit = "structural.mixed_source_point";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "mixed_source_matches_the_frontdoor",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("transport.mixed_source_point.values.1");
    let ctx = ExecutionContext::for_tests(7);
    let diagram = graph(3, &[(0, 1), (1, 2)], &[(0, 2)]);
    let (catalog, data) = build(
        &frontdoor_scm(),
        &[study("observational", &[], &[X, Z_COORDS]), study("trial", &[Z_COORDS], &[X, Y])],
    );
    let MixedSourceDecision::Identified { derivation, .. } =
        decide_mixed_source(&diagram, &query(Y, X), &catalog, MIXED_SOURCE_DEFAULT_LIMITS, &ctx)
            .expect("decision")
    else {
        panic!("the complementary catalog identifies");
    };
    let functional = bind_mixed_source_catalog(&diagram, &derivation, &catalog).expect("bound");
    let result = StudyBuilder::mixed_source(
        diagram,
        functional,
        MIXED_SOURCE_DEFAULT_LIMITS,
        data,
        vec![request(X, false), request(X, true)],
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .expect("prepared")
    .estimate(&ctx)
    .expect("estimate");
    let model = frontdoor_scm();
    let values: Vec<f64> = result.distributions().iter().map(risk_of).collect();
    let expected = [model.risk(&[(X, 0)], Y), model.risk(&[(X, 1)], Y)];
    let matched = values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-12);
    assert!(matched, "{values:?} vs {expected:?}");
    tally.bind_validation(
        &Construction {
            query: "MixedSource".into(),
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
            row_count: 8,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

const Z_COORDS: usize = mixed_fixture::Z;
