//! The trial-line discrepancy matches the planted shift and its Wald error.
//!
//! Both scopes are `0.5 + 2 x` plus a constant, so the difference is that
//! constant. The standard error is the sum of the two residual-variance
//! formulas `rss / (n - 2) * (1 / n + (x - xbar)^2 / Sxx)`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::bridge_transport_premise_assessment::BridgeTransportPremiseAssessmentRequest;
use antecedent_contract::bridge::{
    BridgeScope, TransportabilityPremise, TrialEffectPair, TrialLevelValidation,
};
use antecedent_core::ExecutionContext;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const SHIFT: f64 = 0.05;
const GRID: [f64; 3] = [-0.8, 0.0, 0.8];

fn pairs(offset: f64) -> Vec<(f64, f64)> {
    (0..20)
        .map(|i| {
            let x = -1.0 + 2.0 * f64::from(i) / 19.0;
            let noise = if i % 2 == 0 { 0.01 } else { -0.01 };
            (x, 0.5 + 2.0 * x + offset + noise)
        })
        .collect()
}

fn ols(pairs: &[(f64, f64)]) -> (f64, f64, f64, f64, f64) {
    let n = pairs.len() as f64;
    let mx = pairs.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pairs.iter().map(|p| p.1).sum::<f64>() / n;
    let sxx = pairs.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
    let sxy = pairs.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>();
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let rss = pairs.iter().map(|p| (p.1 - intercept - slope * p.0).powi(2)).sum::<f64>();
    (intercept, slope, mx, sxx, rss / (n - 2.0))
}

fn validation(offset: f64) -> TrialLevelValidation {
    TrialLevelValidation {
        trials: pairs(offset)
            .into_iter()
            .map(|(surrogate_effect, terminal_effect)| TrialEffectPair {
                surrogate_effect,
                terminal_effect,
            })
            .collect(),
        min_trials: 3,
        min_r_squared: 0.0,
    }
}

/// The compiled premise assessment publishes, at each surrogate grid point, the difference of the
/// target and source ordinary least-squares lines and the root of the sum of their two Wald
/// variances `rss / (n - 2) * (1 / n + (x - xbar)^2 / Sxx)`, all written out in the test; the
/// planted shift is the constant `0.05` between the two scopes.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_premise_band_is_the_hand_least_squares_difference_and_wald_error() {
    antecedent::evidence_unit!("capability", "structural.bridge_transport_premise_assessment");
    let request = BridgeTransportPremiseAssessmentRequest {
        premise: TransportabilityPremise {
            id: "validation-to-target".into(),
            statement: "the trial-level surrogate relation holds in the target population".into(),
            established_in: BridgeScope {
                population_id: "validation-adults".into(),
                regime_id: "do(t=1)".into(),
            },
            applies_to: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
            evidence: Some("independent-target-validation".into()),
        },
        source: validation(0.0),
        target: validation(SHIFT),
        source_trial_ids: (0..20).map(|i| format!("source-trial-{i}")).collect(),
        target_trial_ids: (0..20).map(|i| format!("target-trial-{i}")).collect(),
        surrogate_grid: GRID.to_vec(),
        equivalence_margin: 0.2,
    };
    let ctx = ExecutionContext::for_tests(73);
    let result =
        antecedent::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(request).unwrap().execute(&ctx).unwrap();
    let source = ols(&pairs(0.0));
    let target = ols(&pairs(SHIFT));
    assert_eq!(result.grid.len(), GRID.len());
    for (point, x) in result.grid.iter().zip(GRID) {
        let difference = (target.0 + target.1 * x) - (source.0 + source.1 * x);
        let variance =
            |fit: (f64, f64, f64, f64, f64)| fit.4 * (1.0 / 20.0 + (x - fit.2).powi(2) / fit.3);
        let se = (variance(source) + variance(target)).sqrt();
        assert!(
            (point.difference - difference).abs() <= 1e-9,
            "x {x}: {} vs {difference}",
            point.difference
        );
        assert!(
            (point.standard_error - se).abs() <= 1e-9,
            "x {x}: {} vs {se}",
            point.standard_error
        );
        assert!((difference - SHIFT).abs() <= 1e-9, "the planted shift is constant in x");
    }
}

#[doc = "antecedent-measurement-group 2141 once"]
#[doc = "antecedent-measurement-assay capability:structural.bridge_transport_premise_assessment transport.bridge_premise_assessment.values.1 cov.premise_band.not_applicable.frequentist.none.l95.premise_band_matches_the_wald_shift.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn premise_band_matches_the_wald_shift() {
    let request = BridgeTransportPremiseAssessmentRequest {
        premise: TransportabilityPremise {
            id: "validation-to-target".into(),
            statement: "the trial-level surrogate relation holds in the target population".into(),
            established_in: BridgeScope {
                population_id: "validation-adults".into(),
                regime_id: "do(t=1)".into(),
            },
            applies_to: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
            evidence: Some("independent-target-validation".into()),
        },
        source: validation(0.0),
        target: validation(SHIFT),
        source_trial_ids: (0..20).map(|i| format!("source-trial-{i}")).collect(),
        target_trial_ids: (0..20).map(|i| format!("target-trial-{i}")).collect(),
        surrogate_grid: GRID.to_vec(),
        equivalence_margin: 0.2,
    };
    let ctx = ExecutionContext::for_tests(73);
    let result =
        antecedent::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(request).unwrap().execute(&ctx).unwrap();
    let source = ols(&pairs(0.0));
    let target = ols(&pairs(SHIFT));
    let want: Vec<f64> = GRID
        .into_iter()
        .flat_map(|x| {
            let difference = (target.0 + target.1 * x) - (source.0 + source.1 * x);
            let variance =
                |fit: (f64, f64, f64, f64, f64)| fit.4 * (1.0 / 20.0 + (x - fit.2).powi(2) / fit.3);
            let se = (variance(source) + variance(target)).sqrt();
            [difference, se]
        })
        .collect();
    let got: Vec<f64> =
        result.grid.iter().flat_map(|point| [point.difference, point.standard_error]).collect();
    assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-9), "{got:?} vs {want:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "premise_band_matches_the_wald_shift",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "structural.bridge_transport_premise_assessment")
    .for_product("transport.bridge_premise_assessment.values.1");
    tally.bind_validation(
        &Construction {
            query: "PremiseBand".into(),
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
            unit: Some("capability\tstructural.bridge_transport_premise_assessment".into()),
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
