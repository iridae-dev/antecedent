//! End-to-end retained randomized survival and competing-risk execution.
#![allow(clippy::redundant_locals, reason = "a rebinding keeps the fixture readable")]

use antecedent::Study;
use antecedent::prelude::ExecutionContext;
use antecedent_core::CausalQuery;

#[path = "common/retained_graphless.rs"]
mod retained_graphless;

#[path = "common/conditional_survival_fixture.rs"]
mod conditional_survival_fixture;

fn contrast_at(result: &antecedent::StudyResult, time: f64) -> f64 {
    let curve = result.survival().unwrap();
    let at = curve.times.iter().rposition(|&knot| knot <= time).unwrap();
    curve.treated[at] - curve.control[at]
}

// This independent two-jump product limit keeps delayed entry and the population
// mixture but omits the censoring weights.
fn conditional_survival_without_censoring_weights(rows: &[[f64; 6]], delayed: bool) -> f64 {
    let [control, treated] = [0.0_f64, 1.0].map(|arm| {
        [0.0_f64, 1.0]
            .iter()
            .map(|&entry_stratum| {
                let step = |time: f64| {
                    let at_risk = rows.iter().filter(|row| {
                        row[2].to_bits() == arm.to_bits()
                            && row[4].to_bits() == entry_stratum.to_bits()
                            && row[0] >= time
                            && (!delayed || row[3] < time)
                    });
                    let risk = u32::try_from(at_risk.clone().count()).unwrap();
                    let events = u32::try_from(
                        at_risk
                            .filter(|row| {
                                row[0].to_bits() == time.to_bits()
                                    && row[1].to_bits() == 1.0_f64.to_bits()
                            })
                            .count(),
                    )
                    .unwrap();
                    assert!(risk > 0);
                    1.0 - f64::from(events) / f64::from(risk)
                };
                0.5 * step(1.0) * step(2.0)
            })
            .sum::<f64>()
    });
    treated - control
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[test]
fn fitted_conditional_survival_identifies_the_pre_entry_population() {
    use conditional_survival_fixture as fixture;
    const CONDITIONAL_BAND: &str = "survival:binary_entry_and_censoring_strata_two_arm_individual_randomized:arm_stratified_subject_bootstrap_stratified_censoring_refit:simultaneous_95_standardized_survival_difference_band";
    antecedent::evidence_unit!("graphless", CONDITIONAL_BAND);
    const REPEATS: u32 = 32;
    const ARM_SIZE: usize = 2_048;
    let ctx = ExecutionContext::for_tests(9_732);
    let estimate = |rows: &[[f64; 6]], declare_entry| {
        let data = fixture::table(rows);
        Study::tabular(data.clone())
            .query(CausalQuery::Survival(fixture::query(declare_entry)))
            .build()
            .unwrap()
            .prepare(&ctx)
            .unwrap()
            .estimate(&data, &ctx)
            .unwrap()
    };
    let early_truth = fixture::truth(1, 1.0) - fixture::truth(0, 1.0);
    let horizon_truth = fixture::truth(1, fixture::TAU) - fixture::truth(0, fixture::TAU);
    for delayed in [false, true] {
        for censor in [false, true] {
            let rows = fixture::exact(delayed, censor);
            let result = estimate(&rows, delayed);
            let curve = result.survival().unwrap();
            for (position, &time) in curve.times.iter().enumerate() {
                assert!((curve.control[position] - fixture::truth(0, time)).abs() < 1e-12);
                assert!((curve.treated[position] - fixture::truth(1, time)).abs() < 1e-12);
            }
            if delayed && censor {
                // With the band the row requires, the same exact fit runs under its unit.
                let data = fixture::table(&rows);
                let banded = Study::tabular(data.clone())
                    .query(CausalQuery::Survival(fixture::query(true)))
                    .bootstrap_replicates(fixture::DRAWS)
                    .build()
                    .unwrap()
                    .prepare(&ctx)
                    .unwrap()
                    .estimate(&data, &ctx)
                    .unwrap();
                assert_eq!(
                    banded.unit().map(antecedent::support::UnitRef::record_id).as_deref(),
                    Some(CONDITIONAL_BAND)
                );
                let curve = banded.survival().unwrap();
                for (position, &time) in curve.times.iter().enumerate() {
                    assert!((curve.control[position] - fixture::truth(0, time)).abs() < 1e-12);
                    assert!((curve.treated[position] - fixture::truth(1, time)).abs() < 1e-12);
                }
            }
            let entry_omission = contrast_at(&estimate(&rows, false), 1.0) - early_truth;
            let censoring_omission =
                conditional_survival_without_censoring_weights(&rows, delayed) - horizon_truth;
            if delayed {
                assert!(entry_omission > 0.03);
            } else {
                assert!(entry_omission.abs() < 1e-12);
            }
            if censor {
                assert!(censoring_omission < -0.001);
            } else {
                assert!(censoring_omission.abs() < 1e-12);
            }

            // Separate fixed streams for the four observation designs. Each omission is
            // compared with the correctly adjusted fit on the same subjects.
            let mut averages = [0.0; 4];
            for replicate in 0..REPEATS {
                let mut stream = 0xD3E0_0000
                    + 4 * u64::from(replicate)
                    + 2 * u64::from(delayed)
                    + u64::from(censor);
                let sample = fixture::sampled(ARM_SIZE, delayed, censor, || {
                    let bits =
                        u32::try_from(antecedent_core::splitmix64(&mut stream) >> 32).unwrap();
                    f64::from(bits) / 4_294_967_296.0
                });
                let fitted = estimate(&sample, delayed);
                let early = contrast_at(&fitted, 1.0);
                let horizon = contrast_at(&fitted, fixture::TAU);
                let ignore_entry = contrast_at(&estimate(&sample, false), 1.0);
                let ignore_censoring =
                    conditional_survival_without_censoring_weights(&sample, delayed);
                let readings = [early, horizon, ignore_entry - early, ignore_censoring - horizon];
                for (average, reading) in averages.iter_mut().zip(readings) {
                    *average += reading / f64::from(REPEATS);
                }
            }
            let [early, horizon, entry_omission, censoring_omission] = averages;
            assert!((early - early_truth).abs() < 0.015);
            assert!((horizon - horizon_truth).abs() < 0.015);
            if delayed {
                assert!(entry_omission > 0.03);
            } else {
                assert!(entry_omission.abs() < 1e-12);
            }
            if censor {
                assert!(censoring_omission < -0.001);
            } else {
                assert!(censoring_omission.abs() < 1e-12);
            }
        }
    }
}
