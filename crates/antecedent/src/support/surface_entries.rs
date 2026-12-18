//! The units an entry point with fuzz or adversarial records not current reaches.
//!
//! The rows are generated into the build by `scripts/surfaces.py` (`data/surface_entries.rs`)
//! and read only at the facade's release gate, so a refresh of those records recompiles the
//! facade and nothing below it. Nothing here reads a record. A release build refuses a listed
//! unit; a development build runs it and records what a release build would refuse, through the
//! same gate as verification.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// A unit reached by entry points whose surface records are not current: the index of the
/// refusal (in `ENTRY_GROUPS`) naming them.
struct UnitEntries {
    /// `<kind>:<record id>`.
    unit: &'static str,
    /// Index into `ENTRY_GROUPS`.
    group: usize,
}

include!("../../data/surface_entries.rs");

/// The refusal naming the entry points reaching the unit `kind` / `record_id` whose surface
/// records are not current; `None` when none is listed.
fn entry_refusal(kind: &str, record_id: &str) -> Option<&'static str> {
    let key = format!("{kind}:{record_id}");
    let index = UNIT_ENTRIES.binary_search_by(|row| row.unit.cmp(key.as_str())).ok()?;
    ENTRY_GROUPS.get(UNIT_ENTRIES[index].group).copied()
}

/// What a release build lacks, besides verification, to run the unit `kind` / `record_id` (as
/// `assurance/unit_index.json` names it): its missing or flagged measurement record, then the
/// entry points reaching it whose fuzz or adversarial records are not current. Read from
/// constants generated into the build; empty when it lacks neither. What a current measurement
/// says is never listed.
#[doc(hidden)]
#[must_use]
pub fn unit_release_refusals(kind: &str, record_id: &str) -> Vec<&'static str> {
    let mut refusals = antecedent_io_core::unit_support::unit_measurement_refusals(kind, record_id);
    refusals.extend(entry_refusal(kind, record_id));
    refusals
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(unit: &str) -> (&str, &str) {
        unit.split_once(':').expect("kind:id")
    }

    #[test]
    fn the_tables_are_sorted_and_unique_so_a_lookup_finds_its_row() {
        assert!(UNIT_ENTRIES.windows(2).all(|pair| pair[0].unit < pair[1].unit));
        assert!(UNIT_ENTRIES.iter().all(|row| row.group < ENTRY_GROUPS.len()));
    }

    #[test]
    fn a_unit_reached_by_an_unearned_entry_point_names_it() {
        let Some(row) = UNIT_ENTRIES.first() else { return };
        let (kind, id) = split(row.unit);
        assert_eq!(entry_refusal(kind, id), Some(ENTRY_GROUPS[row.group]));
        assert!(unit_release_refusals(kind, id).contains(&ENTRY_GROUPS[row.group]));
        assert_eq!(entry_refusal("capability", "no.such.unit"), None);
    }

    /// The release refusals are the measurement refusal, if any, then the entry refusal, if
    /// any, for a unit with only one, with both, and with neither.
    #[test]
    fn the_refusals_are_the_measurement_then_the_entry_refusal() {
        let listed = UNIT_ENTRIES.iter().map(|row| row.unit);
        for unit in listed.chain(["capability:no.such.unit"]) {
            let (kind, id) = split(unit);
            let measurement = antecedent_io_core::unit_support::unit_measurement_refusals(kind, id);
            let entry = entry_refusal(kind, id);
            let mut expected = measurement.clone();
            expected.extend(entry);
            assert_eq!(unit_release_refusals(kind, id), expected, "{unit}");
            if let (Some(first), Some(entry)) = (measurement.first(), entry) {
                assert_eq!(unit_release_refusals(kind, id), [*first, entry], "{unit}");
            }
        }
        assert!(unit_release_refusals("capability", "no.such.unit").is_empty());
    }
}
