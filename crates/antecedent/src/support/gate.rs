//! The facade's conversion from the shared `not_supported` refusal, and the gate an entry point
//! of a capability unit outside the support matrix passes through.
//!
//! A route listed under a capability record (`assurance/support/capability_records.toml`) has no support
//! status of its own: it runs as an entry point of the unit that owns it. The unit's status is
//! derived from the support model by `scripts/generate_support_matrix_docs.py` into
//! `antecedent-io-core/data/unit_support_status.json`, which this build embeds.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{ExecutionContext, NotSupported};
use antecedent_io_core::unit_support::{
    capability_status, construction_status as named_construction,
};

use crate::error::CausalError;

use super::cell::{CellStatus, SupportRefusal};

impl From<NotSupported> for CausalError {
    fn from(refusal: NotSupported) -> Self {
        Self::Support { id: SupportRefusal::NotSupported, message: refusal.message() }
    }
}

/// Read the support of a construction, independently of the support of its parent cell. The
/// decision's missing evidence is what a release build lacks, which a development build can list
/// for a construction it supports on its admitted compile recipe.
pub(crate) fn construction_status(unit: &super::UnitRef) -> Option<super::unit::UnitDecision> {
    let id = unit.record_id();
    let (admitted, missing_evidence) = named_construction(&id)?;
    let status = if admitted { CellStatus::Supported } else { CellStatus::NotSupported };
    Some(super::unit::UnitDecision { status, unit: unit.clone(), missing_evidence })
}

/// Whether the capability unit `capability` is supported in this build's derived status.
#[must_use]
pub(crate) fn capability_supported(capability: &str) -> bool {
    let supported = capability_status(capability).is_some_and(|(admitted, _)| admitted);
    super::trace::executed_record(
        "capability",
        capability,
        if supported { &CellStatus::Supported } else { &CellStatus::NotSupported },
    );
    supported
}

/// Whether a release build supports the capability unit `capability`: an admitted compile
/// recipe and current records. The same in every build; a development build can support a unit
/// for which this is false.
#[must_use]
pub(crate) fn capability_release_supported(capability: &str) -> bool {
    capability_status(capability).is_some_and(|(_, missing)| missing.is_empty())
}

/// Refuse the entry point `route` of the capability unit `capability` when that unit is not
/// supported.
///
/// Release: [`NotSupported`] naming `route`, with the unit's missing evidence (or the unit
/// itself when it lists none). Development: records what a release build would refuse in the
/// log every clone of `ctx` shares, and the route runs; this includes a unit the development
/// build supports on its admitted compile recipe while its records are owed.
///
/// # Errors
///
/// [`NotSupported`] in a release build when `capability` is not a supported unit.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "no entry point gates on a capability record; the support tests read it"
    )
)]
pub(crate) fn require_capability_route(
    ctx: &ExecutionContext,
    capability: &'static str,
    route: &'static str,
) -> Result<(), NotSupported> {
    capability_route_gate(capability, route, |detail, missing| {
        antecedent_core::support_gate::require_supported(ctx, detail, missing)
    })
}

/// [`require_capability_route`] for an entry point that compiles without an
/// [`ExecutionContext`]. A development build records into the calling thread's log
/// ([`antecedent_core::support_gate::drain_unscoped`]).
///
/// # Errors
///
/// [`NotSupported`] in a release build when `capability` is not a supported unit.
#[allow(dead_code, reason = "no entry point gates on a capability record without a context")]
pub(crate) fn require_capability_route_unscoped(
    capability: &'static str,
    route: &'static str,
) -> Result<(), NotSupported> {
    capability_route_gate(
        capability,
        route,
        antecedent_core::support_gate::require_supported_unscoped,
    )
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "no entry point gates on a capability record; the support tests read it"
    )
)]
fn capability_route_gate(
    capability: &'static str,
    route: &'static str,
    gate: impl FnOnce(&'static str, &[&str]) -> Result<(), NotSupported>,
) -> Result<(), NotSupported> {
    let supported = capability_supported(capability);
    let listed = capability_status(capability).map(|(_, missing)| missing);
    match listed.as_deref() {
        Some([]) if supported => Ok(()),
        Some(missing) if !missing.is_empty() => gate(route, missing),
        _ => gate(route, &[capability]),
    }
}
