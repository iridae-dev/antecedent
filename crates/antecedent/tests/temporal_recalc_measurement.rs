//! Whole-method coverage candidates for actual checked temporal adapter execution.
//! Independent units each have every binary S0/A1/L2/A2 history. A shared ±.1
//! latent unit shock induces dependence; outcomes are Bernoulli with means
//! .3+.1L2+.1S0+.2S0L2+.05(A1+A2)+shock. Target P(S0=1)=.7 is fixed.
//! Original checked identification/fit precedes actual whole-unit resample/refit.
//! These ignored measurements score the interval `TemporalSession::dependent_interval` returns, which
//! the unit `recalculation.temporal` publishes; the basic and studentized paired-effect intervals
//! are measured by `recalculation_capability_measurement.rs` through the same route.
//! Response intervals use studentization; percentile/basic remain paired-effect methods.
#![cfg(feature = "measurement-internal")]
#![allow(clippy::cast_precision_loss, reason = "bounded unit/history simulation")]
#[path = "../../antecedent-estimate/tests/common/candidate_calibration.rs"]
mod candidate;
#[path = "common/measured_scalar.rs"]
mod measured_scalar;
#[path = "common/measurement.rs"]
mod measurement;
use antecedent::analysis::recalc_temporal::{
    TemporalFunctional, TemporalHistoryWire, TemporalRequest, TemporalSession, TemporalUnitWire,
    execute_temporal_with_receipt,
};
use antecedent_core::ExecutionContext;
use antecedent_estimate::temporal_dependent_interval::{DependentIntervalConfig, IntervalMethod};
use measurement::{CoverageTally, RecordKey, grid_n, grid_seed, map_replicates, n_sim};

fn request(n: usize, seed: u64, functional: TemporalFunctional) -> TemporalRequest {
    let mut rng = candidate::Generator::new(seed);
    let mut units = Vec::with_capacity(n);
    for unit in 0..n {
        let shock = if rng.binary(0.5) == 1 { 0.1 } else { -0.1 };
        let mut histories = Vec::with_capacity(16);
        for s0 in 0..2 {
            for a1 in 0..2 {
                for l2 in 0..2 {
                    for a2 in 0..2 {
                        let probability = 0.3
                            + 0.1 * f64::from(l2)
                            + 0.1 * f64::from(s0)
                            + 0.2 * f64::from(s0 * l2)
                            + 0.05 * f64::from(a1 + a2)
                            + shock;
                        histories.push(TemporalHistoryWire::two_step(
                            3 * histories.len() as u64,
                            s0,
                            a1,
                            l2,
                            a2,
                            rng.binary(probability) as f64,
                        ));
                    }
                }
            }
        }
        units.push(TemporalUnitWire { unit_id: unit as u64, histories });
    }
    TemporalRequest {
        edges: vec![(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)],
        bidirected: vec![],
        selection_targets: vec![0],
        horizon: 2,
        lag_alignment: vec![0, 1, 2, 2, 2],
        period: (0, 49),
        units,
        snapshot_id: format!("independent_binary_temporal_units:{seed}"),
        initial_state: [0.3, 0.7],
        initial_state_id: "fixed_target_initial_law".into(),
        functional,
        benefit_per_unit: 1.,
        cost: 0.,
    }
}
const UNIT: &str = "recalculation.temporal";

fn measure(
    test: &'static str,
    id: &str,
    functional: &TemporalFunctional,
    method: IntervalMethod,
    truth: f64,
    base: usize,
    measured: [Option<f64>; 3],
) {
    let n = grid_n(base);
    let product = if method == IntervalMethod::Studentized {
        "temporal_recalculation.studentized"
    } else {
        "temporal_recalculation.paired_effect"
    };
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "independent_units_binary_shared_shock_checked_adapter",
            interval: match method {
                IntervalMethod::Percentile => "bootstrap_percentile",
                IntervalMethod::Basic => "bootstrap_basic",
                IntervalMethod::Studentized => "bootstrap_studentized",
            },
        },
        0.95,
    )
    .measures("capability", UNIT)
    .for_product(product);
    let results = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(0x317b_0000 + rep);
        let context = ExecutionContext::for_tests(seed);
        let mut session = TemporalSession::new();
        execute_temporal_with_receipt(
            &mut session,
            &request(n, seed, functional.clone()),
            &context,
        )
        .ok()?;
        let published = session
            .dependent_interval(&DependentIntervalConfig {
                // A percentile endpoint at 500 replicates is too coarse for a 95% claim.
                replicates: if method == IntervalMethod::Percentile { 2000 } else { 500 },
                seed: seed + 100_000,
                method,
                ..DependentIntervalConfig::default()
            })
            .ok()?;
        let scalar = published.report().scalars.first()?;
        Some(((scalar.lower, scalar.upper), scalar.calibration.basis.clone()?))
    });
    for result in results {
        match result {
            Some((interval, basis)) => {
                measured_scalar::bind(&mut tally, basis, UNIT);
                tally.record(Some(interval), truth);
            }
            None => tally.skip(),
        }
    }
    assert_eq!(
        tally.record_id().as_deref(),
        Some(format!("{id}.v2_validation_not_applicable").as_str())
    );
    tally.assert_boundary_at(measured);
}
#[doc = "antecedent-measurement-group 4 grid"]
#[doc = "antecedent-measurement-assay capability:recalculation.temporal temporal_recalculation.paired_effect cov.temporal_transport.selection_admg.frequentist.bootstrap_percentile.l95.temporal_checked_effect_percentile_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn temporal_checked_effect_percentile_l95() {
    measure(
        "temporal_checked_effect_percentile_l95",
        "cov.temporal_transport.selection_admg.frequentist.bootstrap_percentile.l95.temporal_checked_effect_percentile_l95",
        &TemporalFunctional::Effect { active: vec![1, 1], control: vec![0, 0] },
        IntervalMethod::Percentile,
        0.1,
        256,
        // A percentile endpoint of the paired effect sits at 0.940 against the 0.95 level
        // at every size and bootstrap count measured; the basic and studentized methods
        // meet the level.
        [Some(0.940); 3],
    );
}

#[doc = "antecedent-measurement-group 2 grid"]
#[doc = "antecedent-measurement-assay capability:recalculation.temporal temporal_recalculation.studentized cov.temporal_transport.selection_admg.frequentist.bootstrap_studentized.l95.temporal_checked_response_studentized_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn temporal_checked_response_studentized_l95() {
    measure(
        "temporal_checked_response_studentized_l95",
        "cov.temporal_transport.selection_admg.frequentist.bootstrap_studentized.l95.temporal_checked_response_studentized_l95",
        &TemporalFunctional::Response { sequence: vec![0, 0] },
        IntervalMethod::Studentized,
        0.49,
        128,
        [None; 3],
    );
}
