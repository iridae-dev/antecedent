//! Closed-form fixture values for the MNAR tipping points and the transport assumption range.
//!
//! Each record is the hand arithmetic those products already register. Neither is a coverage
//! study over a range of populations.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::mnar_sensitivity::mnar_sensitivity_in;
use antecedent::analysis::transport_assumption_program::compile_transport_assumption_range;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::transport_sensitivity::{
    TransportRoute, TransportSensitivitySpec, ViolationFamily,
};
use antecedent_validate::mnar_sensitivity::{
    ArmLoading, MnarConclusionKind, MnarData, MnarDecision, MnarMechanism, MnarModel,
    MnarSensitivitySpec,
};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const TEST: &str = "closed_form_matches_the_fixture";

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score(
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
    criterion: &'static str,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test: TEST, dgp, interval: "none" }, LEVEL)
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
        row_count: 1,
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
    tally.assert_exact_fixture(criterion);
}

fn shift_data() -> (Vec<f64>, Vec<Option<f64>>) {
    let mut treatment = vec![1.0; 10];
    treatment.extend(vec![0.0; 10]);
    let mut outcome: Vec<Option<f64>> = (1..=6).map(|v| Some(f64::from(v))).collect();
    outcome.extend([None; 4]);
    outcome.extend((0..=4).map(|v| Some(f64::from(v))));
    outcome.extend([None; 5]);
    (treatment, outcome)
}

fn quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "effect".into(),
        variable_name: "effect".into(),
        role: QuantityRole::Outcome,
        units: "mmHg".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[allow(
    clippy::float_cmp,
    reason = "This fixture compares exact levels, retained fields, or arithmetic identities."
)]
#[doc = "antecedent-measurement-group 1999 once"]
#[doc = "antecedent-measurement-assay capability:design_based.missing_outcome_departure_sensitivity mnar_sensitivity.1 cov.mnar_tipping.not_applicable.frequentist.none.l95.closed_form_matches_the_fixture.v2_validation_not_applicable.mnar"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.transport_assumption_range transport.assumption_range.values.1 cov.transport_range.not_applicable.frequentist.none.l95.closed_form_matches_the_fixture.v2_validation_not_applicable.range"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn closed_form_matches_the_fixture() {
    let (treatment, outcome) = shift_data();
    let data = MnarData::new(&treatment, &outcome);
    let mut treated = MnarSensitivitySpec::new(
        MnarMechanism {
            model: MnarModel::DeltaPatternMixture,
            loading: ArmLoading::treated_only(),
        },
        -10.0,
        10.0,
    );
    treated.decisions = vec![MnarDecision { name: "treat".into(), threshold: 1.0 }];
    let variance: f64 = 3.5 / 6.0 + 4.0 * 0.24 / 10.0 + 2.5 / 5.0 + 4.0 * 0.25 / 10.0;
    let treated_spec = treated;
    score(
        "mnar",
        "design_based.missing_outcome_departure_sensitivity",
        "mnar_sensitivity.1",
        "shift_table_treated_mean_3_5_control_mean_2",
        "MnarTipping",
        || {
            let treated_result = mnar_sensitivity_in(
                &data,
                &treated_spec,
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap();
            let sign =
                treated_result.tipping.iter().find(|t| t.kind == MnarConclusionKind::Sign).unwrap();
            let common = mnar_sensitivity_in(
                &data,
                &MnarSensitivitySpec::new(
                    MnarMechanism {
                        model: MnarModel::DeltaPatternMixture,
                        loading: ArmLoading::common(),
                    },
                    -20.0,
                    20.0,
                ),
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap();
            let common_sign =
                common.tipping.iter().find(|t| t.kind == MnarConclusionKind::Sign).unwrap();
            let mut interval = MnarSensitivitySpec::new(
                MnarMechanism {
                    model: MnarModel::DeltaPatternMixture,
                    loading: ArmLoading::common(),
                },
                -10.0,
                10.0,
            );
            interval.level = 0.95;
            let interval_result = mnar_sensitivity_in(
                &data,
                &interval,
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap();
            let at_two = interval_result.grid.iter().find(|p| p.parameter == 2.0).unwrap();
            vec![
                treated_result.mar.effect,
                treated_result.mar.treated_mean,
                treated_result.mar.control_mean,
                sign.negative.unwrap().parameter,
                treated_result.decisions[0].tipping.negative.unwrap().parameter,
                common_sign.positive.unwrap().parameter,
                at_two.sampling.unwrap().standard_error,
            ]
        },
        &[
            (1.5, 1e-12),
            (3.5, 1e-12),
            (2.0, 1e-12),
            (-3.75, 1e-9),
            (-1.25, 1e-9),
            (15.0, 1e-9),
            (variance.sqrt(), 1e-12),
        ],
        "mar_means_tipping_points_and_delta_method_standard_error_within_the_fixture_tolerance",
    );

    let range = |route, point_value, family| TransportSensitivitySpec {
        route,
        quantity: quantity(),
        point_value,
        family,
        grid_points: 3,
        source_population: "source".into(),
        target_population: "target".into(),
        query_binding: "derivation:1".into(),
        provider_snapshot: "snapshot:1".into(),
        causal_contract_id: "contract:1".into(),
    };
    score(
        "range",
        "propagation_chain.transport_assumption_range",
        "transport.assumption_range.values.1",
        "additive_bound_2_and_proportional_bound_0_5",
        "TransportRange",
        || {
            let run = |spec| {
                compile_transport_assumption_range(spec, &ctx()).unwrap().execute(&ctx()).unwrap()
            };
            let additive = run(range(
                TransportRoute::CohortDecision,
                3.0,
                ViolationFamily::AdditiveShift { bound: 2.0 },
            ));
            let proportional = run(range(
                TransportRoute::MeasurementTransport,
                -4.0,
                ViolationFamily::ProportionalShift { bound: 0.5 },
            ));
            let reached = run(range(
                TransportRoute::MechanismTransport,
                3.0,
                ViolationFamily::AdditiveShift { bound: 2.0 },
            ));
            assert!(reached.reference_reached_at(0.0).is_none());
            let mut returned = Vec::new();
            returned.extend_from_slice(additive.lower());
            returned.extend_from_slice(additive.upper());
            returned.extend_from_slice(proportional.lower());
            returned.extend_from_slice(proportional.upper());
            returned.push(reached.reference_reached_at(1.5).unwrap());
            returned.push(reached.reference_reached_at(5.0).unwrap());
            returned
        },
        &[
            (3.0, 0.0),
            (2.0, 0.0),
            (1.0, 0.0),
            (3.0, 0.0),
            (4.0, 0.0),
            (5.0, 0.0),
            (-4.0, 0.0),
            (-5.0, 0.0),
            (-6.0, 0.0),
            (-4.0, 0.0),
            (-3.0, 0.0),
            (-2.0, 0.0),
            (1.5, 0.0),
            (2.0, 0.0),
        ],
        "assumption_range_equals_the_closed_form_band",
    );
}
