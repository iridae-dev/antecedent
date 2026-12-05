//! Sharp marginal-sensitivity bounds of an exact stratified law.
//!
//! Two strata of mass 1/2 have propensities 1/2 and 1/4 and binary rates
//! (0.8, 0.4) and (0.5, 0.3). The identified effect is 0.3. At Lambda 2 the
//! sharp bounds are 0.04375 and 0.4875. One stratum with propensity 1/2 and
//! both laws on {0, 1, 2} with probabilities {1/4, 1/2, 1/4} has bounds
//! [-0.375, 0.375] at Lambda 2 and [-2/3, 2/3] at Lambda 3.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::msm_sensitivity::{MsmOutcomeLaw, MsmStratum, published_msm_ate_bounds};
use antecedent_core::ExecutionContext;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn binary(rate: f64) -> MsmOutcomeLaw {
    MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![1.0 - rate, rate] }
}

fn bounds(strata: &[MsmStratum], lambda: f64, ctx: &ExecutionContext) -> [f64; 2] {
    let point = published_msm_ate_bounds(strata, lambda, ctx).unwrap();
    [point.lower, point.upper]
}

#[doc = "antecedent-measurement-group 2148 once"]
#[doc = "antecedent-measurement-assay capability:design_based.msm_bounds_estimate msm_sensitivity.1 cov.msm_bounds.not_applicable.frequentist.none.l95.sharp_bounds_match_the_hand_derivation.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn sharp_bounds_match_the_hand_derivation() {
    let ctx = ExecutionContext::for_tests(3);
    let two = [
        MsmStratum { mass: 0.5, propensity: 0.5, treated: binary(0.8), control: binary(0.4) },
        MsmStratum { mass: 0.5, propensity: 0.25, treated: binary(0.5), control: binary(0.3) },
    ];
    let law = MsmOutcomeLaw { values: vec![0.0, 1.0, 2.0], probabilities: vec![0.25, 0.5, 0.25] };
    let three = [MsmStratum { mass: 1.0, propensity: 0.5, treated: law.clone(), control: law }];
    let identified = bounds(&two, 1.0, &ctx);
    let wide = bounds(&two, 2.0, &ctx);
    let split = bounds(&three, 2.0, &ctx);
    let wider = bounds(&three, 3.0, &ctx);
    let got = vec![
        identified[0],
        identified[1],
        wide[0],
        wide[1],
        split[0],
        split[1],
        wider[0],
        wider[1],
    ];
    let want = [0.3, 0.3, 0.04375, 0.4875, -0.375, 0.375, -2.0 / 3.0, 2.0 / 3.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?} vs {want:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "sharp_bounds_match_the_hand_derivation",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "design_based.msm_bounds_estimate")
    .for_product("msm_sensitivity.1");
    tally.bind_validation(
        &Construction {
            query: "MsmBounds".into(),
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
            unit: Some("capability\tdesign_based.msm_bounds_estimate".into()),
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
