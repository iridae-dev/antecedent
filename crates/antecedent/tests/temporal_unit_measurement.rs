//! Frozen whole-unit two-step design, scored on the interval the compiled
//! `TemporalDependentInterval` route publishes (owned by `temporal.temporal_dependent_interval`). Every
//! independent unit has all 16 (state, first action, intermediate state, second action)
//! histories. A shared unit shock and independent history errors induce genuine within-unit
//! dependence. Target initial-state probabilities are supplied, fixed and exact. The designs,
//! seeds and record keys are those of the kernel suite in `antecedent-estimate`; ordinary tests
//! never measure.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "bounded simulated unit/history indices")]

#[path = "../../antecedent-estimate/tests/common/candidate_calibration.rs"]
mod candidate;
#[path = "common/measured_scalar.rs"]
mod measured_scalar;
#[path = "common/measurement.rs"]
mod measurement;

use antecedent::Study;
use antecedent::analysis::IntervalEstimand;
use antecedent::analysis::compiled_temporal_interval::TemporalDependentIntervalRequest;
use antecedent_core::ExecutionContext;
use antecedent_estimate::temporal_dependent_interval::{
    DependentIntervalConfig, IntervalMethod, SequenceHistory, UnitHistories,
};
use antecedent_estimate::temporal_initial_state::{
    InitialStateLaw, InitialStatePopulation, InitialStateSpec,
};
use measurement::{CoverageTally, RecordKey, grid_n, grid_seed, map_replicates, n_sim};

const UNIT: &str = "temporal.temporal_dependent_interval";
const PRODUCT: &str = "dependent_temporal_interval.studentized.measured_scalar";

fn units(n: usize, seed: u64) -> Vec<UnitHistories> {
    let mut rng = candidate::Generator::new(seed);
    let mut units = Vec::with_capacity(n);
    for unit in 0..n {
        let shock = if rng.binary(0.5) == 1 { 0.2 } else { -0.2 };
        let mut histories = Vec::with_capacity(16);
        for s0 in 0..2 {
            for a1 in 0..2 {
                for l2 in 0..2 {
                    for a2 in 0..2 {
                        // Under do(0,0), state means .35 and .55, marginalized to .49.
                        let base = 0.3
                            + 0.1 * f64::from(l2)
                            + 0.1 * f64::from(s0)
                            + 0.2 * f64::from(s0 * l2)
                            + 0.05 * f64::from(a1 + a2);
                        histories.push(SequenceHistory::two_step(
                            u64::try_from(histories.len()).unwrap(),
                            s0,
                            a1,
                            l2,
                            a2,
                            base + shock + 0.1 * rng.normal(),
                        ));
                    }
                }
            }
        }
        units.push(UnitHistories { unit_id: u64::try_from(unit).unwrap(), histories });
    }
    units
}

fn measure(test: &'static str, expected_id: &str) {
    let n = grid_n(100);
    let law = InitialStateLaw::new(
        InitialStatePopulation::Target,
        "fixed_target",
        vec![(0, 0.3), (1, 0.7)],
    )
    .unwrap();
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "independent_units_shared_shock_fixed_target",
            interval: "bootstrap_studentized",
        },
        0.95,
    )
    .measures("capability", UNIT)
    .for_product(PRODUCT);
    let results = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(0x45ab_0000 + rep);
        let request = TemporalDependentIntervalRequest::new(
            &format!("independent-unit-scm-{seed}"),
            Some(units(n, seed)),
            [0, 0],
            IntervalEstimand::Marginalized(InitialStateSpec::Law(law.clone())),
            DependentIntervalConfig {
                replicates: 500,
                seed: seed + 100_000,
                method: IntervalMethod::Studentized,
                ..DependentIntervalConfig::default()
            },
        );
        let run = Study::compile_temporal_dependent_interval(request)
            .ok()?
            .execute(&ExecutionContext::for_tests(seed))
            .ok()?;
        let scalar = run.measured.report().scalars.first()?;
        Some(((scalar.lower, scalar.upper), scalar.calibration.basis.clone()?))
    });
    for result in results {
        match result {
            Some((interval, basis)) => {
                measured_scalar::bind(&mut tally, basis, UNIT);
                tally.record(Some(interval), 0.49);
            }
            None => tally.skip(),
        }
    }
    assert_eq!(
        tally.record_id().as_deref(),
        Some(format!("{expected_id}.v2_validation_not_applicable").as_str())
    );
    tally.assert();
}

#[doc = "antecedent-measurement-group 25 grid"]
#[doc = "antecedent-measurement-assay capability:temporal.temporal_dependent_interval dependent_temporal_interval.studentized.measured_scalar cov.temporal_transport.selection_admg.frequentist.bootstrap_studentized.l95.temporal_two_step_units_studentized_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn temporal_two_step_units_studentized_l95() {
    measure(
        "temporal_two_step_units_studentized_l95",
        "cov.temporal_transport.selection_admg.frequentist.bootstrap_studentized.l95.temporal_two_step_units_studentized_l95",
    );
}
