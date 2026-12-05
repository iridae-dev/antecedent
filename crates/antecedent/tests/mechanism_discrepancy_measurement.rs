//! Wald diagnostics of a one-parent mechanism.
//!
//! Source rows `x = [0, 1, 2, 3]`, `y = [1, 3, 2, 4]` have slope variance 0.18.
//! A target shifted by `0.5 x` has Wald statistic `0.25 / 0.36` on one degree of
//! freedom. A target shifted by `0.5 + 0.5 x` has statistic `25 / 6` on two
//! degrees of freedom, and the slope standard error is 0.6.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::mechanism_discrepancy::{
    MeasurementWire, MechanismDiscrepancyRequestWire, ParentWire, PopulationWire,
    published_mechanism_discrepancy,
};
use antecedent_core::ExecutionContext;
use antecedent_kernels::erfc;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const X: [f64; 4] = [0.0, 1.0, 2.0, 3.0];

fn population(label: &str, y: &[f64]) -> PopulationWire {
    let (mut xtx, mut xty, mut yty) = ([0.0; 4], [0.0; 2], 0.0);
    for (x, y) in X.into_iter().zip(y) {
        xtx[0] += 1.0;
        xtx[1] += x;
        xtx[2] += x;
        xtx[3] += x * x;
        xty[0] += y;
        xty[1] += x * y;
        yty += y * y;
    }
    PopulationWire {
        label: label.to_owned(),
        measurement: MeasurementWire {
            node: "V".to_owned(),
            node_unit: "mg".to_owned(),
            parents: vec![ParentWire { name: "x".to_owned(), unit: "cm".to_owned() }],
            protocol_id: "protocol-1".to_owned(),
        },
        n: 4,
        xtx: xtx.to_vec(),
        xty: xty.to_vec(),
        yty,
    }
}

fn request(y: &[f64], compare_intercept: bool) -> MechanismDiscrepancyRequestWire {
    MechanismDiscrepancyRequestWire {
        source: population("source", &[1.0, 3.0, 2.0, 4.0]),
        target: population("target", y),
        compare_intercept,
        alpha: 0.05,
        power: 0.8,
        dependence: "independent".to_owned(),
    }
}

fn diagnostic(y: &[f64], compare_intercept: bool, ctx: &ExecutionContext) -> (f64, f64, f64) {
    let result = published_mechanism_discrepancy(&request(y, compare_intercept), ctx)
        .unwrap()
        .result()
        .clone();
    let slope = result.coefficients.iter().find(|c| c.name == "x").unwrap();
    (result.test.statistic, result.test.p_value, slope.standard_error)
}

#[doc = "antecedent-measurement-group 2149 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.mechanism_discrepancy_diagnostic mechanism_discrepancy_diagnostic.1 cov.mechanism_discrepancy.not_applicable.frequentist.none.l95.wald_statistics_match_the_closed_forms.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn wald_statistics_match_the_closed_forms() {
    let ctx = ExecutionContext::for_tests(3);
    let slope = diagnostic(&[1.0, 3.5, 3.0, 5.5], false, &ctx);
    let both = diagnostic(&[1.5, 4.0, 3.5, 6.0], true, &ctx);
    let w = 0.25 / 0.36;
    let got = vec![slope.0, slope.1, slope.2, both.0, both.1, both.2];
    let want = [w, erfc((w / 2.0_f64).sqrt()), 0.6, 25.0 / 6.0, (-25.0_f64 / 12.0).exp(), 0.6];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?} vs {want:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "wald_statistics_match_the_closed_forms",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "propagation_chain.mechanism_discrepancy_diagnostic")
    .for_product("mechanism_discrepancy_diagnostic.1");
    tally.bind_validation(
        &Construction {
            query: "MechanismDiscrepancy".into(),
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
            unit: Some("capability\tpropagation_chain.mechanism_discrepancy_diagnostic".into()),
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
