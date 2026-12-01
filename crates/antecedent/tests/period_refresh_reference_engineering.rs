//! Engineering tests of the surface `period_refresh_reference.rs` covers. `period_refresh_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent::period_refresh::{PeriodRefresh, PeriodRefreshSpec};
use antecedent_estimate::temporal_refresh::{
    MechanismStanding, ObservationCadence, ObservationPeriod, TemporalWindowIdentity,
};
use antecedent_state::{ConjugateOlsPrior, StateError};

fn set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

fn window(start: i64, end: i64, snapshot: &str) -> TemporalWindowIdentity {
    TemporalWindowIdentity {
        graph_id: "ar_mechanism".into(),
        horizon: 2,
        lag_alignment: vec![("t".into(), 1)],
        intervention_history: vec!["a1=1".into()],
        selection_targets: set(&["s_t1"]),
        regimes: set(&["observational"]),
        period: ObservationPeriod { start, end },
        unit_ids: set(&["u1", "u2"]),
        snapshot_id: snapshot.into(),
        proof_id: "proof_1".into(),
    }
}

fn cadence() -> ObservationCadence {
    ObservationCadence::new(1).unwrap()
}

/// The prior of the reference: diagonal precision `(1/2 + i/5) * scale`, shape 3, rate 2.
fn prior(p: usize, scale: f64) -> ConjugateOlsPrior {
    let mut precision = vec![0.0; p * p];
    for i in 0..p {
        precision[i * p + i] = (0.5 + i as f64 / 5.0) * scale;
    }
    ConjugateOlsPrior::new(vec![0.0; p], precision, 3.0, 2.0).unwrap()
}

#[test]
fn a_refused_period_leaves_the_state_unchanged() {
    let series: Vec<f64> = (0..12).map(|i| 3.0 + f64::from(i % 5) * 0.25).collect();
    let spec = PeriodRefreshSpec {
        series_id: "t",
        cadence: cadence(),
        initial_law: "law_1",
        standing: MechanismStanding::DeclaredInvariant,
        lags: 1,
    };
    let prior = prior(2, 1.0);
    let mut refresh =
        PeriodRefresh::start(&spec, &window(0, 12, "snap_a"), &prior, &series).unwrap();
    let before_rows = refresh.fit().rows().to_vec();
    let before = refresh.summary().unwrap();
    let events = refresh.events().len();
    // Overlap, a reused snapshot and a wrong-length series are refused, each as an invalid
    // event naming its reason.
    let overlap = "period_refresh.overlap";
    for (win, values, reason) in [
        (window(10, 15, "snap_b"), vec![1.0; 5], overlap),
        (window(12, 15, "snap_a"), vec![1.0; 3], overlap),
        (window(12, 15, "snap_c"), vec![1.0; 2], "one value per time index of the period"),
    ] {
        let refused = refresh
            .refresh(&win, cadence(), "law_1", &values)
            .expect_err("an overlapping, reused or mis-sized period is refused");
        assert!(
            matches!(&refused, StateError::InvalidEvent(message) if message.starts_with(reason)),
            "{reason}: {refused:?}"
        );
        assert_eq!(refresh.events().len(), events);
        assert_eq!(refresh.fit().rows(), before_rows.as_slice());
        let after = refresh.summary().unwrap();
        assert_eq!(after.mean, before.mean);
        assert_eq!(after.rate.to_bits(), before.rate.to_bits());
    }
    // A restart whose new period leaves no row is refused too, and keeps the old fit.
    let spec = PeriodRefreshSpec { standing: MechanismStanding::Undeclared, ..spec };
    let mut restarting =
        PeriodRefresh::start(&spec, &window(0, 12, "snap_a"), &prior, &series).unwrap();
    let refused = restarting
        .refresh(&window(12, 13, "snap_b"), cadence(), "law_1", &[1.0])
        .expect_err("a restart that leaves no row is refused");
    assert!(
        matches!(&refused, StateError::InvalidEvent(message)
            if message.starts_with("block holds no observations")),
        "{refused:?}"
    );
    assert_eq!(restarting.fit().rows(), before_rows.as_slice());
    assert_eq!(restarting.events().len(), 1);
}
