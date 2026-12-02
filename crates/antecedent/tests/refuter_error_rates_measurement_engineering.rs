//! Engineering tests of the surface `refuter_error_rates_measurement.rs` covers. `refuter_error_rates_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "row indices, counts and window fractions convert exactly at these sizes"
)]

mod common;

use antecedent_validate::target_native::TargetRefuterKind;
use common::measurement::{Construction, CoverageTally, REPORTED_LEVEL};

/// Refits of every replicate-based refuter.
const REFITS: u32 = 40;

// ------------------------------------------------------------------ numerics

// -------------------------------------------------- static frequentist procedure

// -------------------------------------------------- temporal frequentist procedure

// ------------------------------------------------------- Gaussian posterior model

// ------------------------------------------------------------------ scoring

/// What a design measures: its axes, the refuters it scores and its scope facts.
#[allow(
    dead_code,
    reason = "a shape shared with refuter_error_rates_measurement.rs, whose tests use the rest"
)]
struct Scenario {
    test: &'static str,
    dgp: &'static str,
    bayesian: bool,
    temporal: bool,
    kinds: &'static [TargetRefuterKind],
    refits: Option<u32>,
    draws: Option<u32>,
}

impl Scenario {
    fn construction(&self, kind: TargetRefuterKind) -> Construction {
        Construction {
            query: "TargetRefutation".into(),
            graph_class: "TargetNative".into(),
            structure: "design".into(),
            modality: if self.temporal { "time_series" } else { "tabular" }.into(),
            inference: if self.bayesian { "Bayesian" } else { "Frequentist" }.into(),
            estimator: if self.bayesian { "gaussian_conjugate" } else { "linear_adjustment" }
                .into(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: if self.temporal { "block" } else { "iid" }.into(),
            posterior: if self.bayesian { "gaussian_known_error_law" } else { "" }.into(),
            functional: format!(
                "{}+refuter={}",
                if self.temporal { "temporal_effect" } else { "joint_contrast" },
                kind.as_str()
            ),
            identification: "point".into(),
            reported_level: REPORTED_LEVEL,
            unit: None,
        }
    }
}

use TargetRefuterKind as K;

const STATIC_ALL_KINDS: &[K] = &[
    K::PlaceboTreatment,
    K::PlaceboOutcome,
    K::RandomCommonCause,
    K::SubsetStability,
    K::BootstrapStability,
    K::NegativeControlExposure,
    K::NegativeControlOutcome,
];

#[test]
fn refuter_decision_rates_bind_the_refuter_without_an_interval() {
    let scenario = static_scenario("decision_rate_construction", STATIC_ALL_KINDS);
    let placebo = scenario.construction(K::PlaceboTreatment);
    let stability = scenario.construction(K::SubsetStability);
    assert_eq!(placebo.interval_method, "none");
    assert_ne!(placebo.functional, stability.functional);
    let mut detection = CoverageTally::new("unasserted detection", REPORTED_LEVEL);
    detection.record_performance(&false, true);
    detection.record_performance(&true, false);
    detection.skip();
    assert_eq!((detection.covered(), detection.attempts()), (1, 3));
    assert!(detection.mean_length().is_nan());
    assert!(detection.record_id().is_none());
}

fn static_scenario(test: &'static str, kinds: &'static [K]) -> Scenario {
    Scenario {
        test,
        dgp: "static_data",
        bayesian: false,
        temporal: false,
        kinds,
        refits: Some(REFITS),
        draws: None,
    }
}

// ------------------------------------------------------- static frequentist tests
//
// Known null. The procedure is sound: an adjusted regression of two outcomes on the treatment
// and the confounder, whose data satisfy every assumption each refuter tests (the permuted
// treatment or outcome is independent of the rest; a random cause added to the adjustment is
// independent; the control exposure and control outcomes have a true adjusted effect of zero).
// Level: `alpha = 0.05`, rate at most `alpha`.
//
// Known violations. A procedure that adds a spurious effect of 0.4 to every refit (what a
// refuter on zero targets must see), and one that reports an original 0.4 away from what its
// refits reproduce (what a stability refuter must see). Both are 4 to 8 replicate standard
// deviations over the grid.

// ------------------------------------------------------- temporal frequentist tests
//
// Known null. A series whose treatment is serially independent and whose outcome errors are
// AR(1) with coefficient 0.5; the procedure is the distributed-lag regression at lags 0 and 1,
// which is unbiased. Circular shifts of at least one block (10 periods) leave the shifted
// series independent of the rest; a lead of two periods puts the pre-trend regression at lags
// -2 and -1 where the true effect is zero. Refits are circular block resamples (length 10) or
// circular windows of design rows. Anticipation needs a declared onset and the series has none, so it is
// refused and not measured.

// The same null design through the real facade: a `Study` on series data with a temporal
// pulse effect conditional on a binary modifier (`y_t = 0.5 x_{t-1} + AR(1) noise`, `x`
// serially independent, the modifier independent of everything and without interaction, so
// the effect marginal over it is 0.5). A conditional effect is the route that reads no row
// weights, so its subset window is the gathered circular one, and the target-native suite
// (subset stability, pre-trend) is published only for such a conditional study. Its full suite
// refits the compiled program itself. Subset stability and pre-trend are scored as above, from
// the verdicts the study publishes; nothing here is a mock of the refit. The study's own
// default replicate count, block length and pre-trend lead apply. A refuter the route does not
// publish counts as a miss.

// ------------------------------------------------------- Bayesian predictive-check tests
//
// Known null. The model is correct: Gaussian errors (independent rows, or AR(1) with the true
// coefficient) with a known error law and a flat prior, so the draws are exact posterior draws
// and the replicated data are the model's own predictive law. The observed target is what the
// point procedure computes on the data. Tolerance `alpha = 0.05` on the sampled tail fraction;
// the check is documented as a diagnostic whose tail is not a calibrated p-value, and its null
// rate is held to at most `alpha`.
//
// Known violation. The observed target is moved 4 posterior standard deviations (of its first
// coordinate) from what the point procedure computes, so the model's posterior does not
// reproduce the target it is asked about.
