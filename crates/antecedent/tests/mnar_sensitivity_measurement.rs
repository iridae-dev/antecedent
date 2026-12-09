//! Fixed missing-outcome shift.
//!
//! Treated outcomes `1..=6` are observed and four are missing. Control outcomes
//! `0..=4` are observed and five are missing. The missing-at-random effect is
//! `1.5`. A treated-only pattern-mixture shift has slope `0.4`, so the effect
//! at `delta = 2` is `2.3`, the sign tips at `-3.75`, and a decision to act
//! above `1` tips at `-1.25`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::mnar_sensitivity::{
    ArmLoading, MnarConclusionKind, MnarData, MnarDecision, MnarMechanism, MnarModel,
    MnarSensitivitySpec, mnar_sensitivity_in,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;

fn shift_rows() -> (Vec<f64>, Vec<Option<f64>>) {
    let mut treatment = vec![1.0; 10];
    treatment.extend(vec![0.0; 10]);
    let mut outcome: Vec<Option<f64>> = (1..=6).map(f64::from).map(Some).collect();
    outcome.extend([None; 4]);
    outcome.extend((0..=4).map(f64::from).map(Some));
    outcome.extend([None; 5]);
    (treatment, outcome)
}

#[doc = "antecedent-measurement-group 2025 once"]
#[doc = "antecedent-measurement-assay capability:design_based.missing_outcome_departure_sensitivity mnar_sensitivity.1 cov.mnar_sensitivity.not_applicable.frequentist.none.l95.shift_matches_the_fixture.v2_validation_not_applicable.hand"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn shift_matches_the_fixture() {
    let test = "shift_matches_the_fixture";
    let unit = "design_based.missing_outcome_departure_sensitivity";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "treated_only_shift", interval: "none" },
        LEVEL,
    )
    .labelled("hand")
    .measures("capability", unit)
    .for_product("mnar_sensitivity.1");
    let construction = Construction {
        query: "MnarSensitivity".into(),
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
        row_count: 20,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let (treatment, outcome) = shift_rows();
    let mut spec = MnarSensitivitySpec::new(
        MnarMechanism {
            model: MnarModel::DeltaPatternMixture,
            loading: ArmLoading::treated_only(),
        },
        -10.0,
        10.0,
    );
    spec.decisions = vec![MnarDecision { name: "treat".into(), threshold: 1.0 }];
    for returned in map_replicates(1, |_| -> Vec<f64> {
        let result = mnar_sensitivity_in(
            &MnarData::new(&treatment, &outcome),
            &spec,
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .unwrap();
        let at_two =
            result.grid.iter().find(|point| (point.parameter - 2.0).abs() <= 1e-12).unwrap();
        let sign = result.tipping.iter().find(|tip| tip.kind == MnarConclusionKind::Sign).unwrap();
        vec![
            result.mar.effect,
            result.mar.treated_mean,
            result.mar.control_mean,
            at_two.effect,
            sign.negative.unwrap().parameter,
            result.decisions[0].tipping.negative.unwrap().parameter,
        ]
    }) {
        let expected = [1.5, 3.5, 2.0, 2.3, -3.75, -1.25];
        let tolerance = [1e-12, 1e-12, 1e-12, 1e-12, 1e-9, 1e-9];
        let matched = returned.len() == expected.len()
            && returned
                .iter()
                .zip(expected)
                .zip(tolerance)
                .all(|((got, want), tol)| (got - want).abs() <= tol);
        assert!(matched, "hand shift: {returned:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
