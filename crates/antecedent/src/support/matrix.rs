//! Matrix lookup: classification of a cell against the generated rules and
//! supported rows, refusal reasons, coordinates and supported neighbors.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{PremiseChange, SupportedNeighbor};
use antecedent_core::ExecutionContext;

use crate::error::CausalError;
use crate::strategy_table::EstimatorId;

use super::cell::{
    CellStatus, SupportCell, SupportGraphClass, SupportInference, SupportQuery, SupportRefusal,
    SupportStructure, SupportValidation,
};
use super::matrix_data::{self, CLOSED_RULES, NA_RULES, NaRule, SUPPORTED, SupportedCell};

fn axis_in(allowed: Option<&[&str]>, value: &str) -> bool {
    allowed.is_none_or(|xs| xs.contains(&value))
}

/// Whether every axis of `cell` is admitted by `rule` (an absent axis admits all).
fn rule_matches(rule: &NaRule, cell: SupportCell) -> bool {
    axis_in(rule.queries, cell.query.as_str())
        && axis_in(rule.graph_classes, cell.graph_class.as_str())
        && axis_in(rule.structures, cell.structure.as_str())
        && axis_in(rule.inferences, cell.inference.as_str())
        && axis_in(rule.validations, cell.validation.as_str())
}

/// Classify `cell` against the generated n/a rules and supported set.
///
/// A release build supports a cell whose compile recipe is admitted and whose records are
/// current; a development build supports every cell with an admitted compile recipe
/// (`release_missing_evidence` lists what a release build would still lack).
#[must_use]
pub fn classify(cell: SupportCell) -> CellStatus {
    if let Some(rule) = NA_RULES.iter().find(|rule| rule_matches(rule, cell)) {
        return CellStatus::NotApplicable { reason: rule.reason };
    }
    if supported_row(cell).is_some() {
        return CellStatus::Supported;
    }
    CellStatus::NotSupported
}

/// Whether the declared compile recipe covers this coordinate. Evidence freshness changes the
/// support of a recipe without changing which recipe a default invocation selects.
pub(crate) fn is_declared_candidate(cell: SupportCell) -> bool {
    !NA_RULES.iter().any(|rule| rule_matches(rule, cell))
        && matrix_data::is_candidate([
            cell.query.as_str(),
            cell.graph_class.as_str(),
            cell.structure.as_str(),
            cell.inference.as_str(),
            cell.validation.as_str(),
        ])
}

/// Estimator wire-ids whose evidence ran for this geometric cell.
///
/// Empty when the cell is not supported or no estimator is declared for the cell.
#[must_use]
pub fn supported_estimators(cell: SupportCell) -> &'static [&'static str] {
    supported_row(cell).map_or(&[], |row| row.estimators)
}

/// Compiler-plan estimator for this geometric cell (`assurance/support/supported_routes.toml`).
///
/// This is the default unbound compile path for the admitted cell.
#[must_use]
pub fn supported_route_estimator(cell: SupportCell) -> Option<EstimatorId> {
    let wire = supported_row(cell)?.route_estimator?;
    wire.parse().ok()
}

/// The evidence a release build lacks for `cell`: empty when a release build supports it.
///
/// A release build supports a cell whose compile recipe is admitted and whose records are
/// current. A development build supports every cell with an admitted compile recipe, so a cell
/// [`classify`] reports supported there can still list evidence here; the gate that passes it
/// records the list as the would-refuse entry.
#[must_use]
pub(crate) fn release_missing_evidence(cell: SupportCell) -> &'static [&'static str] {
    matrix_data::missing_evidence([
        cell.query.as_str(),
        cell.graph_class.as_str(),
        cell.structure.as_str(),
        cell.inference.as_str(),
        cell.validation.as_str(),
    ])
}

fn supported_row(cell: SupportCell) -> Option<&'static SupportedCell> {
    matrix_data::supported_cell([
        cell.query.as_str(),
        cell.graph_class.as_str(),
        cell.structure.as_str(),
        cell.inference.as_str(),
        cell.validation.as_str(),
    ])
}

/// Classify `cell` for a concrete estimator.
///
/// [`CellStatus::Supported`] only when the geometric cell is supported and the
/// row's evidence list contains `estimator`. Otherwise [`CellStatus::NotSupported`]
/// (or the geometric n/a status)..
#[must_use]
pub fn classify_estimator(cell: SupportCell, estimator: EstimatorId) -> CellStatus {
    match classify(cell) {
        CellStatus::NotApplicable { reason } => CellStatus::NotApplicable { reason },
        CellStatus::Supported => {
            if supported_estimators(cell).contains(&estimator.as_str()) {
                CellStatus::Supported
            } else {
                CellStatus::NotSupported
            }
        }
        CellStatus::NotSupported => CellStatus::NotSupported,
    }
}

/// Whether a score-table retarget may run on a prepared handle of `status` on `cell`.
///
/// A retarget reweights the scores an estimator already kept and reports the handle's own
/// status; it makes no claim of its own. So it runs wherever the cell itself is supported and
/// where no matrix cell is declared (`status` is `None`), and its result carries what the
/// handle was built under: a supported cell whose estimator or construction has no coverage
/// record (a `NotSupported` status on a supported cell) retargets and reports `not_supported`. It is
/// blocked where the cell is not applicable or itself refused. The operation
/// report and the retarget gate both read this, so they cannot disagree.
#[must_use]
pub(crate) fn retarget_permitted(status: Option<CellStatus>, cell: Option<SupportCell>) -> bool {
    match status {
        None | Some(CellStatus::Supported) => true,
        Some(CellStatus::NotApplicable { .. }) => false,
        Some(CellStatus::NotSupported) => {
            cell.is_some_and(|cell| classify(cell) == CellStatus::Supported)
        }
    }
}

/// Closed-rule or default refusal text for a refused cell.
#[must_use]
pub fn refused_message(cell: SupportCell) -> &'static str {
    refusal_reason(cell).unwrap_or(UNSUPPORTED)
}

pub(super) fn refusal_reason(cell: SupportCell) -> Option<&'static str> {
    CLOSED_RULES.iter().find(|rule| rule_matches(rule, cell)).map(|rule| rule.reason)
}

/// The single static message every unmatched `Refused` cell reports. Cell
/// coordinates vary at runtime — the caller's [`CausalError::Support`] already
/// carries the offending cell in its own context — so this stays a fixed,
/// shared string rather than one formatted per cell.
const UNSUPPORTED: &str =
    "cell is not supported (assurance/support/support_cells.toml) and is not n/a; it is refused.";

/// Format a matrix coordinate as `query:graph:structure:inference:validation`.
#[must_use]
pub fn cell_coordinate(cell: SupportCell) -> String {
    format!(
        "{}:{}:{}:{}:{}",
        cell.query.as_str(),
        cell.graph_class.as_str(),
        cell.structure.as_str(),
        cell.inference.as_str(),
        cell.validation.as_str()
    )
}

/// Reconstruct the typed cell from [`cell_coordinate`], independently of its evidence status.
#[must_use]
pub fn support_cell_from_coordinate(coordinate: &str) -> Option<SupportCell> {
    let mut parts = coordinate.split(':');
    let query = SupportQuery::parse(parts.next()?)?;
    let graph_class = SupportGraphClass::parse(parts.next()?)?;
    let structure = SupportStructure::parse(parts.next()?)?;
    let inference = SupportInference::parse(parts.next()?)?;
    let validation = SupportValidation::parse(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some(SupportCell { query, graph_class, structure, inference, validation })
}

/// Supported alternatives that keep the requested graph class.
///
/// Neighbors are explicit changed-premise suggestions, never automatic
/// fallbacks. Relabeling a class (`Cpdag` → `Dag`) is not a neighbor. An
/// already-supported cell has no neighbors. Every alternative is returned, nearest
/// first (fewest changed premises), in a deterministic order.
#[must_use]
pub fn supported_neighbors(cell: SupportCell) -> Vec<SupportedNeighbor> {
    if matches!(classify(cell), CellStatus::Supported) {
        return Vec::new();
    }
    let mut scored: Vec<(Vec<PremiseChange>, &'static SupportedCell)> = SUPPORTED
        .iter()
        .filter_map(|row| {
            if row.graph_class != cell.graph_class.as_str() {
                return None;
            }
            let changed = neighbor_changes(cell, row);
            (!changed.is_empty()).then_some((changed, row))
        })
        .collect();
    scored.sort_by(|left, right| {
        left.0
            .len()
            .cmp(&right.0.len())
            .then_with(|| left.1.query.cmp(right.1.query))
            .then_with(|| left.1.structure.cmp(right.1.structure))
            .then_with(|| left.1.inference.cmp(right.1.inference))
            .then_with(|| left.1.validation.cmp(right.1.validation))
    });
    scored.dedup_by(|left, right| {
        left.1.query == right.1.query
            && left.1.structure == right.1.structure
            && left.1.inference == right.1.inference
            && left.1.validation == right.1.validation
    });
    scored
        .into_iter()
        .map(|(changed, row)| {
            let required_action = neighbor_action(&changed);
            SupportedNeighbor::new(
                cell_coordinate(support_cell_from_supported(row)),
                changed,
                required_action,
            )
        })
        .collect()
}

/// Every supported support-matrix coordinate.
pub fn supported_cells() -> impl Iterator<Item = SupportCell> {
    SUPPORTED.iter().map(support_cell_from_supported)
}

fn support_cell_from_supported(row: &SupportedCell) -> SupportCell {
    SupportCell {
        query: SupportQuery::parse(row.query).expect("supported query is a support axis"),
        graph_class: SupportGraphClass::parse(row.graph_class)
            .expect("supported graph class is a support axis"),
        structure: SupportStructure::parse(row.structure)
            .expect("supported structure is a support axis"),
        inference: SupportInference::parse(row.inference)
            .expect("supported inference is a support axis"),
        validation: SupportValidation::parse(row.validation)
            .expect("supported validation is a support axis"),
    }
}

fn neighbor_changes(cell: SupportCell, row: &SupportedCell) -> Vec<PremiseChange> {
    [
        ("query", cell.query.as_str(), row.query),
        ("structure", cell.structure.as_str(), row.structure),
        ("inference", cell.inference.as_str(), row.inference),
        ("validation", cell.validation.as_str(), row.validation),
    ]
    .into_iter()
    .filter(|(_, from, to)| from != to)
    .map(|(axis, from, to)| PremiseChange::new(axis, from, to))
    .collect()
}

fn neighbor_action(changed: &[PremiseChange]) -> &'static str {
    match changed {
        [change] if change.axis.as_ref() == "query" => {
            "change the query; do not relabel the graph class"
        }
        [change] if change.axis.as_ref() == "inference" => "change the inference contract",
        [change] if change.axis.as_ref() == "validation" => "change the validation suite",
        [change] if change.axis.as_ref() == "structure" => {
            "change how structure is supplied; this is not a graph-class relabel"
        }
        _ => "change the listed premises; do not relabel the graph class",
    }
}

/// Refuse n/a cells and every unsupported meaningful cell. Supported cells pass.
///
/// This is the context-free form: a development build records what a release build would
/// refuse in the calling thread's log ([`antecedent_core::support_gate::drain_unscoped`]),
/// including for a cell it supports on its admitted compile recipe alone.
/// Prefer [`refuse_if_not_applicable_in`] where an [`ExecutionContext`] exists.
///
/// # Errors
///
/// [`CausalError::Support`] when the cell is n/a (every build) or not supported (a release
/// build; a development build returns `Ok(CellStatus::NotSupported)` and records the entry).
pub fn refuse_if_not_applicable(cell: SupportCell) -> Result<CellStatus, CausalError> {
    refuse_cell(cell, antecedent_core::support_gate::require_supported_unscoped)
}

/// [`refuse_if_not_applicable`] recording a development build's would-refuse entry in `ctx`.
///
/// # Errors
///
/// As [`refuse_if_not_applicable`].
pub fn refuse_if_not_applicable_in(
    cell: SupportCell,
    ctx: &ExecutionContext,
) -> Result<CellStatus, CausalError> {
    refuse_cell(cell, |detail, missing| {
        antecedent_core::support_gate::require_supported(ctx, detail, missing)
    })
}

fn refuse_cell(
    cell: SupportCell,
    gate: impl FnOnce(&'static str, &[&str]) -> Result<(), antecedent_core::NotSupported>,
) -> Result<CellStatus, CausalError> {
    match classify(cell) {
        CellStatus::NotApplicable { reason } => {
            Err(CausalError::Support { id: SupportRefusal::NotApplicable, message: reason })
        }
        CellStatus::NotSupported => {
            let coordinate = format!("support_cell:{}", cell_coordinate(cell));
            gate(refused_message(cell), &[coordinate.as_str()])?;
            Ok(CellStatus::NotSupported)
        }
        CellStatus::Supported => {
            // Empty in a release build; in a development build, what a release build lacks.
            // The cell's missing measurement and surface records refuse a release build too.
            let mut missing = release_missing_evidence(cell).to_vec();
            missing.extend(super::unit::release_record_refusals(&super::UnitRef::Matrix(cell)));
            if !missing.is_empty() {
                gate(refused_message(cell), &missing)?;
            }
            Ok(CellStatus::Supported)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{cell_coordinate, support_cell_from_coordinate};

    #[test]
    fn typed_coordinates_round_trip_without_published_support() {
        let raw = "AverageEffect:Dag:explicit:Frequentist:none";
        assert_eq!(cell_coordinate(support_cell_from_coordinate(raw).unwrap()), raw);
        for malformed in [
            "AverageEffect:Dag:explicit:Frequentist",
            "AverageEffect:Dag:explicit:Frequentist:none:extra",
            "AverageEffect:Dag:explicit:Frequentist:unknown",
        ] {
            assert!(support_cell_from_coordinate(malformed).is_none());
        }
    }
}
