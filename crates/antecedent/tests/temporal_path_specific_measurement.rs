//! The time-ordered path transport of the covariate-shift mediation model returns
//! the enumerated target probabilities 1/2 and 23/64 and their direct effect 9/64.

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::CounterfactualTransportOptions;
use antecedent::analysis::temporal_path_transport::{
    TemporalPathSpec, compile_temporal_path_transport,
};
use antecedent_core::ExecutionContext;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

#[path = "../../antecedent-identify/tests/support/counterfactual_transport_adapter.rs"]
mod counterfactual_transport_adapter;
#[path = "../../antecedent-identify/tests/support/counterfactual_transport_cases.rs"]
mod counterfactual_transport_cases;
#[path = "../../antecedent-identify/tests/support/finite_scm_oracle.rs"]
mod finite_scm_oracle;

use counterfactual_transport_adapter as adapter;

fn direct_effect() -> Vec<f64> {
    let case = counterfactual_transport_cases::all_cases()
        .into_iter()
        .find(|case| case.name == "nonlinear_mediation_covariate_shift")
        .expect("mediation case");
    let ctx = ExecutionContext::for_tests(21_530);
    let problem = adapter::problem(&case);
    let adapted = adapter::catalog(&case);
    let data = adapter::laws(&case, &adapted);
    let sources = Arc::from(adapter::sources(&case, &adapter::evidence_controllable(&case)));
    let id = |name: &str| adapter::variable_id(&case, name).raw();
    let spec = TemporalPathSpec {
        treatment: id("X"),
        outcome: id("Y"),
        control_bits: 0.0_f64.to_bits(),
        active_bits: 1.0_f64.to_bits(),
        outcome_level_bits: 1.0_f64.to_bits(),
        times: [("Z", 0), ("X", 1), ("M", 2), ("Y", 3)]
            .into_iter()
            .map(|(name, time)| (id(name), time))
            .collect(),
        active_edges: vec![(id("X"), id("Y"))],
    };
    let options = CounterfactualTransportOptions {
        variable_names: case.graph.observed.iter().map(|name| (*name).to_owned()).collect(),
        ..Default::default()
    };
    let plan = compile_temporal_path_transport(
        problem,
        Arc::from("target"),
        sources,
        adapted.catalog,
        data,
        spec,
        options,
        &ctx,
    )
    .expect("the mediation model transports");
    let value = plan.execute(&ctx).expect("the route returns the contrast");
    let active = value.active.probability();
    let baseline = value.baseline.probability();
    let contrast = value.contrast;
    assert!((active - 0.5).abs() < 1e-12, "{active}");
    assert!((baseline - 23.0 / 64.0).abs() < 1e-12, "{baseline}");
    assert!((contrast - 9.0 / 64.0).abs() < 1e-12, "{contrast}");
    vec![active, baseline, contrast]
}

#[doc = "antecedent-measurement-group 2153 once"]
#[doc = "antecedent-measurement-assay capability:temporal.temporal_path_transport transport.temporal_path_specific.direct_effect cov.temporal_path_direct_effect.not_applicable.frequentist.none.l95.direct_effect_matches_the_enumerated_mediation_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn direct_effect_matches_the_enumerated_mediation_law() {
    let got = direct_effect();
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "direct_effect_matches_the_enumerated_mediation_law",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "temporal.temporal_path_transport")
    .for_product("transport.temporal_path_specific.direct_effect");
    tally.bind_validation(
        &Construction {
            query: "TemporalPathDirectEffect".into(),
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
            unit: Some("capability\ttemporal.temporal_path_transport".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
