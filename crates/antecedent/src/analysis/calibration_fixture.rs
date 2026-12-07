//! Synthetic coverage records for engineering tests of calibration keying.
//!
//! A route's slot is keyed by its owner id and basis, and its status is set only
//! by the records supplied to the matcher. These helpers build that matcher's
//! inputs from the route's own basis, so no test reads the shipped measurement
//! records: refreshing measurement can never change what they assert.

use antecedent_io_core::calibration::{
    CONSTRUCTION_NOT_MEASURED, CalibrationBasisWire, SAMPLE_SIZE_OUTSIDE_MEASURED_RANGE,
    calibration_slot_from_owned_records,
};
use antecedent_io_core::contract_section::CalibrationStatus;
use antecedent_io_core::coverage_records_data::CoverageRecord;

fn leak(text: &str) -> &'static str {
    Box::leak(text.to_owned().into_boxed_str())
}

/// A synthetic record measuring exactly the basis' construction, level and
/// identification over `rows`.
fn record_for(
    basis: &CalibrationBasisWire,
    stem: &str,
    rows: (u64, u64),
    boundary: bool,
) -> CoverageRecord {
    let key = &basis.key;
    let structure = if matches!(key.structure.as_str(), "accepted" | "graph_posterior") {
        format!(".v2_structure_{}", key.structure)
    } else {
        String::new()
    };
    let id = format!("test.{stem}.v2_validation_{}{structure}", key.validation);
    CoverageRecord {
        id: leak(&id),
        validation_schema: 2,
        validation: leak(&key.validation),
        query: leak(&key.query),
        graph_class: leak(&key.graph_class),
        structure: leak(&key.structure),
        modality: leak(&key.modality),
        inference: leak(&key.inference),
        estimator: leak(&key.estimator),
        interval_method: leak(&key.interval_method),
        se_kind: leak(&key.se_kind),
        dependence: leak(&key.dependence),
        posterior: leak(&key.posterior),
        functional: leak(&key.functional),
        identification: leak(&key.identification),
        nominal: key.level,
        n_min: rows.0,
        n_max: rows.1,
        replicates_min: 0,
        posterior_draws_min: 0,
        unidentified_mass_max: 1.0,
        observed: if boundary { 0.5 } else { 0.95 },
        mcse: 0.005,
        replicates: 1000,
        boundary,
        grid: &[],
        confirmation: &[],
        confirmed_passing_range: None,
        dgp: "synthetic",
        test: "synthetic",
        calibration_sha: "",
    }
}

/// Assert that the slot of `basis` is a function of the supplied records only:
/// keyed by the owner's record ids and the basis, with every status reachable
/// by changing the records and nothing else.
pub(crate) fn assert_slot_is_set_only_by_records(basis: &CalibrationBasisWire) {
    let rows = basis.scope.row_count;
    let covering = record_for(basis, "owned.covering", (rows, rows + 1000), false);
    let outside = record_for(basis, "owned.outside", (rows + 1, rows + 1000), false);
    let below = record_for(basis, "owned.below", (rows, rows + 1000), true);
    let table = [covering, outside, below];
    let slot = |owned: &[&str], basis: &CalibrationBasisWire| {
        let owned: Vec<String> = owned.iter().map(|id| (*id).to_owned()).collect();
        calibration_slot_from_owned_records(basis, &table, &owned, |_| true)
    };

    // The owner's covering record calibrates; re-derivation from the same records
    // reproduces the slot, its status and its record id.
    let calibrated = slot(&[covering.id], basis);
    assert_eq!(calibrated.status, CalibrationStatus::Calibrated);
    assert_eq!(calibrated.record_id.as_deref(), Some(covering.id));
    assert_eq!(calibrated.basis.as_ref(), Some(basis));
    let again = slot(&[covering.id], basis);
    assert_eq!((&again.status, &again.record_id), (&calibrated.status, &calibrated.record_id));
    assert_eq!(again, calibrated);

    // A record that does not cover the rows is outside the measured scope.
    let scoped = slot(&[outside.id], basis);
    assert_eq!(scoped.status, CalibrationStatus::OutsideMeasuredScope);
    assert_eq!(scoped.reason.as_deref(), Some(SAMPLE_SIZE_OUTSIDE_MEASURED_RANGE));
    assert_eq!(scoped.record_id.as_deref(), Some(outside.id));

    // A covering boundary record sets the status, whatever the route's own code does.
    assert_eq!(slot(&[below.id], basis).status, CalibrationStatus::MeasuredBelowNominal);

    // The owner is a key: records it does not own set nothing.
    for owned in [&[][..], &["test.another_owner.v2_validation_none"][..]] {
        let unowned = slot(owned, basis);
        assert_eq!(unowned.status, CalibrationStatus::NotMeasured);
        assert_eq!(unowned.reason.as_deref(), Some(CONSTRUCTION_NOT_MEASURED));
        assert_eq!(unowned.record_id, None);
    }

    // The basis is a key: another construction or level does not borrow the records.
    let mut other_estimator = basis.clone();
    other_estimator.key.estimator.push_str(".other");
    let mut other_level = basis.clone();
    other_level.key.level = if basis.key.level > 0.5 { 0.5 } else { 0.99 };
    for other in [other_estimator, other_level] {
        let borrowed = slot(&[covering.id], &other);
        assert_eq!(borrowed.status, CalibrationStatus::NotMeasured);
        assert_eq!(borrowed.record_id, None);
    }

    // A record that no longer attests the current code is dropped from the owner's set.
    let attested = calibration_slot_from_owned_records(
        basis,
        &table,
        &[covering.id.to_owned()],
        |_| false,
    );
    assert_eq!(attested.status, CalibrationStatus::NotMeasured);
    assert_eq!(attested.record_id, None);
}

/// Assert that records measuring `measured` set no status for `other`.
pub(crate) fn assert_records_do_not_cross_bases(
    measured: &CalibrationBasisWire,
    other: &CalibrationBasisWire,
) {
    let rows = other.scope.row_count;
    let record = record_for(measured, "owned.measured", (0, rows + 1000), false);
    let owned = [record.id.to_owned()];
    let own = calibration_slot_from_owned_records(measured, &[record], &owned, |_| true);
    assert_eq!(own.status, CalibrationStatus::Calibrated);
    let crossed = calibration_slot_from_owned_records(other, &[record], &owned, |_| true);
    assert_ne!(crossed.status, CalibrationStatus::Calibrated);
    assert_eq!(crossed.record_id, None);
}
