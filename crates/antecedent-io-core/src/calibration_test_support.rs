//! Hidden seam for engineering tests of calibration annotation.
//!
//! Measurement refreshes change which constructions the shipped coverage records
//! measure, so an engineering test must never derive a calibration status from them.
//! [`with_calibration_records`] replaces the shipped records, for the current thread,
//! with a fixture table: [`crate::calibration::calibration_slot_for`] (and so every
//! `capability_interval_slot` caller) then matches against exactly those records.
//! Nothing is installed in production, where the shipped records govern unchanged.

use std::cell::RefCell;

use crate::calibration::{CalibrationBasisWire, calibration_slot_with};
use crate::contract_section::{CalibrationSlotWire, CalibrationStatus};
use crate::coverage_records_data::{CoverageGridPoint, CoverageRecord};

thread_local! {
    static FIXTURE_RECORDS: RefCell<Option<Vec<CoverageRecord>>> = const { RefCell::new(None) };
}

struct Restore(Option<Vec<CoverageRecord>>);

impl Drop for Restore {
    fn drop(&mut self) {
        FIXTURE_RECORDS.with(|cell| *cell.borrow_mut() = self.0.take());
    }
}

/// Run `f` with `records` as the only coverage evidence on this thread.
pub fn with_calibration_records<R>(records: Vec<CoverageRecord>, f: impl FnOnce() -> R) -> R {
    let previous = FIXTURE_RECORDS.with(|cell| cell.borrow_mut().replace(records));
    let _restore = Restore(previous);
    f()
}

/// The slot the fixture records give `basis`, when a fixture is installed.
pub(crate) fn fixture_slot(basis: &CalibrationBasisWire) -> Option<CalibrationSlotWire> {
    FIXTURE_RECORDS.with(|cell| {
        cell.borrow().as_ref().map(|records| calibration_slot_with(basis, records, |_| true))
    })
}

fn leak(text: &str) -> &'static str {
    Box::leak(text.to_owned().into_boxed_str())
}

/// A synthetic, attesting, non-boundary record measuring exactly the construction, level
/// and identification of `basis` over `rows` (inclusive). `stem` names the record.
#[must_use]
pub fn synthetic_record(
    basis: &CalibrationBasisWire,
    stem: &str,
    rows: (u64, u64),
) -> CoverageRecord {
    let key = &basis.key;
    let structure = if matches!(key.structure.as_str(), "accepted" | "graph_posterior") {
        format!(".v2_structure_{}", key.structure)
    } else {
        String::new()
    };
    let id = format!("test.{stem}.v2_validation_{}{structure}", key.validation);
    let point = CoverageGridPoint {
        interval_counts: None,
        overlap_refusals: None,
        point: 0,
        n_min: rows.0,
        n_max: rows.1,
        observed: 0.95,
        mcse: 0.005,
        replicates: 1000,
        boundary: false,
    };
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
        observed: 0.95,
        mcse: 0.005,
        replicates: 1000,
        boundary: false,
        grid: Box::leak(vec![point].into_boxed_slice()),
        confirmation: &[],
        confirmed_passing_range: None,
        dgp: "synthetic",
        test: "synthetic",
        calibration_sha: "",
    }
}

/// Assert that a route's calibration status is set by the records and nothing else.
///
/// `on_design` and `off_design` each derive the route's slot (without running the
/// estimator again). Under a fixture record measuring exactly the on-design construction
/// and rows, the on-design slot is `calibrated` bound to that record and the off-design
/// slot is not; with no records, neither is. A construction no basis describes is never
/// calibrated.
///
/// # Panics
/// When the status is not a function of the supplied records.
pub fn assert_status_follows_records(
    on_design: impl Fn() -> CalibrationSlotWire,
    off_design: impl Fn() -> CalibrationSlotWire,
) {
    let Some(basis) = with_calibration_records(Vec::new(), &on_design).basis else {
        // No basis describes the construction, so no record can calibrate it.
        for slot in [on_design(), off_design()] {
            assert_ne!(slot.status, CalibrationStatus::Calibrated, "{slot:?}");
        }
        return;
    };
    let rows = basis.scope.row_count;
    let record = synthetic_record(&basis, "on_design", (rows, rows));
    with_calibration_records(Vec::new(), || {
        assert_ne!(on_design().status, CalibrationStatus::Calibrated, "no records, no calibration");
        assert_ne!(off_design().status, CalibrationStatus::Calibrated);
    });
    with_calibration_records(vec![record], || {
        let on = on_design();
        assert_eq!(on.status, CalibrationStatus::Calibrated, "{on:?}");
        assert_eq!(on.record_id.as_deref(), Some(record.id));
        let off = off_design();
        assert_ne!(off.status, CalibrationStatus::Calibrated, "{off:?}");
    });
}
