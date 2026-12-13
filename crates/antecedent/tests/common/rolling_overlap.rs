//! A pair of rolling forecast origins with one deliberately leaked early outcome.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::evidence_ledger::{
    ObservationId, RollingErrorOrigin, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_core::SemanticDigest;

pub(crate) fn sources(
    mut add: impl FnMut(SourceDeclaration) -> SourceId,
) -> (SourceId, SourceId, [SourceId; 2], SourceId) {
    let mut observation_set = |label, rows: &[u8]| {
        add(SourceDeclaration::new(label, SourceKind::ObservationSet).with_observations(
            rows.iter().map(|&row| ObservationId::from_key("rolling evaluation", &[row])),
        ))
    };
    let early_fit = observation_set("early fit", &[0]);
    let early_test = observation_set("early outcome", &[1]);
    let later_fit = observation_set("later fit", &[0, 1]);
    let later_test = observation_set("later outcome", &[2]);
    let mut origins = vec![
        RollingErrorOrigin { training: early_fit, test: early_test },
        RollingErrorOrigin { training: later_fit, test: later_test },
    ];
    let content = SemanticDigest::from_bytes([61; 32]);
    let clean = add(SourceDeclaration::rolling_errors("held-out errors", origins.clone(), content));
    origins[0].training = later_fit;
    let leaked = add(SourceDeclaration::rolling_errors("leaked early outcome", origins, content));
    (clean, leaked, [early_test, later_test], later_fit)
}
