//! Fixed counterfactual transport.
//!
//! The front-door latent district is enumerated by the independent finite SCM:
//! source covariate weight 0.25, target weight 0.5, selection on the mediator,
//! and a bidirected edge between treatment and outcome. The published
//! probability is that enumeration.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../../antecedent-identify/tests/support/counterfactual_transport_adapter.rs"]
mod counterfactual_transport_adapter;
#[path = "../../antecedent-identify/tests/support/counterfactual_transport_cases.rs"]
mod counterfactual_transport_cases;
#[path = "../../antecedent-identify/tests/support/finite_scm_oracle.rs"]
mod finite_scm_oracle;

mod common;

use antecedent::{
    CounterfactualTransportOptions, CounterfactualTransportPreparation,
    prepare_counterfactual_transport,
};
use antecedent_core::ExecutionContext;
use counterfactual_transport_adapter as adapter;
use counterfactual_transport_cases::transportable_latent_district;

use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;

#[doc = "antecedent-calibration-group 2023 once"]
#[doc = "antecedent-calibration-assay capability:counterfactual.transport_general counterfactual.transport_general.point.1 cov.counterfactual_transport.not_applicable.frequentist.none.l95.front_door_district_matches_the_fixture.v2_validation_not_applicable.enumerated"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn front_door_district_matches_the_fixture() {
    let case = transportable_latent_district();
    let target = &case.targets[0];
    let truth = target.expected_value.expect("the district probability is defined");
    let options = CounterfactualTransportOptions {
        variable_names: case.graph.observed.iter().map(|name| (*name).to_owned()).collect(),
        ..CounterfactualTransportOptions::default()
    };
    let problem = adapter::problem(&case);
    let adapted = adapter::catalog(&case);
    let sources = adapter::sources(&case, &adapter::evidence_controllable(&case));
    let query = adapter::query(&case, &target.query, sources);
    let laws = adapter::laws(&case, &adapted);
    let prepared = match prepare_counterfactual_transport(
        &problem,
        &query,
        &adapted.catalog,
        None,
        &options,
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
    {
        CounterfactualTransportPreparation::Identified(prepared) => *prepared,
        CounterfactualTransportPreparation::ProvenNonTransportable(_) => {
            panic!("the front-door district is identified")
        }
    };
    let test = "front_door_district_matches_the_fixture";
    let unit = "counterfactual.transport_general";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "front_door_latent_district", interval: "none" },
        LEVEL,
    )
    .labelled("enumerated")
    .measures("capability", unit)
    .for_product("counterfactual.transport_general.point.1");
    let construction = Construction {
        query: "CounterfactualTransport".into(),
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
        row_count: 8,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(n_sim(), |_| -> Vec<f64> {
        let result = prepared.evaluate(&laws, &ExecutionContext::for_tests(1)).unwrap();
        vec![result.probability()]
    }) {
        let matched = returned.len() == 1 && (returned[0] - truth).abs() <= 1e-12;
        assert!(matched, "enumerated: {returned:?} vs {truth}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance("within_the_enumerated_tolerance");
}
