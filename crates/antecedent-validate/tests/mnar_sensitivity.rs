//! Missing-not-at-random sensitivity (hand-derived oracles).
//!
//! Shift data: treated arm 10 rows with outcomes 1..=6 observed and 4 missing (mean 3.5,
//! missing fraction f1 = 0.4); control arm 10 rows with outcomes 0..=4 observed and 5 missing
//! (mean 2, f0 = 0.5). The MAR effect is 1.5 and the shift model gives
//! `effect(delta) = 1.5 + delta (l1 f1 - l0 f0)`:
//!
//! * treated-only loading: slope 0.4, the sign tips at `delta = -3.75` and the decision
//!   "act when the effect exceeds 1" at `delta = -1.25`;
//! * common loading: slope -0.1, the sign tips at `delta = 15`.
//!
//! The conditional variance is `s^2 / n_obs + (l delta)^2 f (1 - f) / n` per arm
//! (`s^2` 3.5 and 2.5, `n_obs` 6 and 5): at common `delta = 2` it is
//! `3.5/6 + 4 (0.24)/10 + 2.5/5 + 4 (0.25)/10 = 1.279333...`.
//!
//! Tilt data: treated arm 10 rows, 6 observed (3 ones, 3 zeros) and 4 missing; control arm 8
//! rows all observed (2 ones, 6 zeros, mean 0.25). With the tilt on the treated arm the
//! missing-pattern mean is `expit(theta)` (odds `e^theta` times the observed odds 1), so
//! `effect(theta) = 0.3 + 0.4 expit(theta) - 0.25`, the decision "act when the effect exceeds
//! 0.3" tips at `theta = ln(5/3)` and the sign never tips.

#![allow(clippy::float_cmp, reason = "exact grid endpoints and identical computations")]

use antecedent_validate::mnar_sensitivity::{
    ArmLoading, MnarConclusionKind, MnarData, MnarDecision, MnarMechanism, MnarModel,
    MnarSensitivityError, MnarSensitivitySpec, mnar_sensitivity,
};
use antecedent_validate::mnar_sensitivity::{
    ArmLoading, MnarData, MnarDecision, MnarMechanism, MnarModel, MnarSensitivitySpec,
    mnar_sensitivity,
};

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{actual} vs {expected}");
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

fn shift(loading: ArmLoading, lower: f64, upper: f64) -> MnarSensitivitySpec {
    MnarSensitivitySpec::new(
        MnarMechanism { model: MnarModel::DeltaPatternMixture, loading },
        lower,
        upper,
    )
}

fn run(
    data: &(Vec<f64>, Vec<Option<f64>>),
    spec: &MnarSensitivitySpec,
) -> Result<antecedent_validate::mnar_sensitivity::MnarSensitivityResult, MnarSensitivityError> {
    mnar_sensitivity(&MnarData::new(&data.0, &data.1), spec)
}

#[test]
fn mnar_shift_tipping_points_match_the_closed_form() {
    let data = shift_data();
    let mut spec = shift(ArmLoading::treated_only(), -10.0, 10.0);
    spec.decisions = vec![MnarDecision { name: "treat".into(), threshold: 1.0 }];
    let result = run(&data, &spec).unwrap();
    let sign = result.tipping.iter().find(|t| t.kind == MnarConclusionKind::Sign).unwrap();
    assert_eq!(sign.at_mar, 1);
    let negative = sign.negative.unwrap();
    close(negative.parameter, -3.75, 1e-9);
    assert!(negative.bracket_lower > negative.parameter);
    // The effect is exactly zero at the closed-form tipping point, so bisection may land on
    // the boundary itself (sign 0) or just past it (sign -1); never back on the MAR sign.
    assert!(negative.changes_to <= 0);
    assert!(sign.positive.is_none());

    let treat = &result.decisions[0];
    assert!(treat.acts_at_mar && treat.changes_within_range);
    close(treat.tipping.negative.unwrap().parameter, -1.25, 1e-9);
    assert!(treat.tipping.positive.is_none());

    let spec = shift(ArmLoading::common(), -20.0, 20.0);
    let result = run(&data, &spec).unwrap();
    let sign = result.tipping.iter().find(|t| t.kind == MnarConclusionKind::Sign).unwrap();
    close(sign.positive.unwrap().parameter, 15.0, 1e-9);
    assert!(sign.negative.is_none());
}

/// The analysis agrees with the retained standard-library reference
/// (`assurance/verification/conformance/validate/mnar_sensitivity/reference.py`) on effects, sampling standard errors
/// and tipping points, including the selection model evaluated through its selection mechanism.
#[test]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the fixed reference fixture preserves its exact values and bounded setup"
)]
fn mnar_matches_the_independent_reference() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assurance/verification/conformance/validate/mnar_sensitivity/expected.json");
    let document: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let level = document["level"].as_f64().unwrap();
    for case in document["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let treatment: Vec<f64> = case["data"]["treatment"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let outcome: Vec<Option<f64>> = case["data"]["outcome"]
            .as_array()
            .unwrap()
            .iter()
            .map(serde_json::Value::as_f64)
            .collect();
        let model = match case["model"].as_str().unwrap() {
            "delta" => MnarModel::DeltaPatternMixture,
            _ => MnarModel::ExponentialTiltingSelection,
        };
        let loading = case["loading"].as_array().unwrap();
        let mechanism = MnarMechanism {
            model,
            loading: ArmLoading {
                treated: loading[0].as_f64().unwrap(),
                control: loading[1].as_f64().unwrap(),
            },
        };
        let mut spec = MnarSensitivitySpec::new(
            mechanism,
            case["lower"].as_f64().unwrap(),
            case["upper"].as_f64().unwrap(),
        );
        spec.grid_points = case["grid_points"].as_u64().unwrap() as usize;
        spec.level = level;
        spec.decisions = case["decisions"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, threshold)| MnarDecision {
                name: name.clone(),
                threshold: threshold.as_f64().unwrap(),
            })
            .collect();
        let data = (treatment, outcome);
        let result = run(&data, &spec).unwrap();
        let candidate = antecedent_validate::mnar_sensitivity::mnar_sensitivity(
            &MnarData::new(&data.0, &data.1),
            &spec,
        )
        .unwrap();
        for probe in case["probe"].as_array().unwrap() {
            let parameter = probe["parameter"].as_f64().unwrap();
            let point = result
                .grid
                .iter()
                .find(|p| (p.parameter - parameter).abs() < 1e-9)
                .unwrap_or_else(|| panic!("{name}: no grid point at {parameter}"));
            close(point.effect, probe["effect"].as_f64().unwrap(), 1e-9);
            assert!(point.sampling.is_some());
            {
                let candidate_point = candidate
                    .grid
                    .iter()
                    .find(|p| (p.parameter - parameter).abs() < 1e-9)
                    .expect("candidate contains the same grid point");
                close(
                    candidate_point.sampling.unwrap().standard_error,
                    probe["standard_error"].as_f64().unwrap(),
                    1e-6,
                );
            }
        }
        for tipping in &result.tipping {
            let expected = &case["tipping"][tipping.label.as_str()];
            for (side, key) in [(tipping.negative, "negative"), (tipping.positive, "positive")] {
                match (side, expected[key].as_f64()) {
                    (None, None) => {}
                    (Some(side), Some(reference)) => close(side.parameter, reference, 1e-7),
                    (side, reference) => {
                        panic!("{name} {} {key}: {side:?} vs {reference:?}", tipping.label)
                    }
                }
            }
        }
    }
}
