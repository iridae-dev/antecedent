//! Bind a scalar a measured route published to a record-keyed coverage tally.
//!
//! The construction is the route's own published calibration basis, so a test cannot record a
//! construction the route does not report; the record is owned by the published `unit`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code, reason = "shared by several test binaries, each of which uses a subset")]

use antecedent_io_core::calibration::CalibrationBasisWire;

use super::measurement::{Construction, CoverageTally, ScopeFacts};

/// Bind one replicate under `basis`, owned by the capability `unit`.
pub fn bind(tally: &mut CoverageTally, basis: CalibrationBasisWire, unit: &str) {
    let key = basis.key;
    tally.bind_validation(
        &Construction {
            query: key.query,
            graph_class: key.graph_class,
            structure: key.structure,
            modality: key.modality,
            inference: key.inference,
            estimator: key.estimator,
            interval_method: key.interval_method,
            se_kind: key.se_kind,
            dependence: key.dependence,
            posterior: key.posterior,
            functional: key.functional,
            identification: key.identification,
            reported_level: key.level,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: basis.scope.row_count,
            replicates_ok: basis.scope.replicates_ok,
            posterior_draws: basis.scope.posterior_draws,
            unidentified_mass: basis.scope.unidentified_mass,
        },
        if key.validation.is_empty() { "unknown" } else { &key.validation },
    );
}
