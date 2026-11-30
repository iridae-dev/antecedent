//! Parse the private trace runner's content-bound structural snapshot.

use std::collections::{HashMap, HashSet};
#[cfg(antecedent_trace_attribution)]
use std::sync::OnceLock;

use serde::Deserialize;

use super::{NaRule, SupportedCell};

// Private smoke builds only. The trace runner binds these exact bytes into its receipt.
#[cfg(antecedent_trace_attribution)]
const SNAPSHOT: &str =
    include_str!(concat!(env!("ANTECEDENT_ATTRIBUTION_SNAPSHOT_ROOT"), "/support_matrix.json"));

#[cfg(antecedent_trace_attribution)]
pub(in crate::support) fn na_rules() -> &'static [NaRule] {
    matrix().na_rules
}

#[cfg(antecedent_trace_attribution)]
pub(in crate::support) fn closed_rules() -> &'static [NaRule] {
    matrix().closed_rules
}

#[cfg(antecedent_trace_attribution)]
pub(in crate::support) fn supported() -> &'static [SupportedCell] {
    matrix().supported
}

#[derive(Default)]
struct Matrix {
    na_rules: &'static [NaRule],
    closed_rules: &'static [NaRule],
    supported: &'static [SupportedCell],
    /// Supported rows by full five-axis coordinate (coordinate order), so a
    /// lookup is one hash instead of a scan of every row.
    by_coordinate: HashMap<[&'static str; 5], &'static SupportedCell>,
    /// Coordinates with an admitted compile recipe regardless of their pass currency.
    candidates: HashSet<[&'static str; 5]>,
    /// `missing_evidence` of rows a release build refuses, keyed by coordinate. A development
    /// build can admit a row listed here.
    refused: HashMap<[&'static str; 5], &'static [&'static str]>,
}

/// The supported row at exactly this `[query, graph_class, structure, inference,
/// validation]` coordinate.
#[cfg(antecedent_trace_attribution)]
pub(in crate::support) fn supported_cell(coordinate: [&str; 5]) -> Option<&'static SupportedCell> {
    matrix().by_coordinate.get(&coordinate).copied()
}

#[cfg(antecedent_trace_attribution)]
pub(in crate::support) fn is_candidate(coordinate: [&str; 5]) -> bool {
    matrix().candidates.contains(&coordinate)
}

/// The evidence a release build lacks for a coordinate.
#[cfg(antecedent_trace_attribution)]
pub(in crate::support) fn missing_evidence(coordinate: [&str; 5]) -> &'static [&'static str] {
    matrix().refused.get(&coordinate).copied().unwrap_or(&[])
}

#[cfg(antecedent_trace_attribution)]
fn matrix() -> &'static Matrix {
    static CELL: OnceLock<Matrix> = OnceLock::new();
    CELL.get_or_init(|| build(SNAPSHOT))
}

fn build(snapshot: &str) -> Matrix {
    {
        let Ok(raw) = serde_json::from_str::<RawMatrix>(snapshot) else {
            return Matrix::default();
        };
        let mut seen = HashSet::with_capacity(raw.supported.len());
        if !raw.supported.iter().all(|row| {
            seen.insert([
                row.query.as_str(),
                row.graph_class.as_str(),
                row.structure.as_str(),
                row.inference.as_str(),
                row.validation.as_str(),
            ])
        }) {
            return Matrix::default();
        }
        drop(seen);
        let mut refused = HashMap::new();
        let mut candidates = HashSet::new();
        let mut admitted = Vec::new();
        for mut row in raw.supported {
            let candidate = row.candidate == Some(true);
            let missing = (!row.release_admitted())
                .then(|| leak_strs(std::mem::take(&mut row.missing_evidence)));
            let coordinate = if row.admitted() {
                let cell = SupportedCell::from_raw(row);
                let key =
                    [cell.query, cell.graph_class, cell.structure, cell.inference, cell.validation];
                admitted.push(cell);
                key
            } else {
                [row.query, row.graph_class, row.structure, row.inference, row.validation]
                    .map(leak_str)
            };
            if let Some(missing) = missing {
                refused.insert(coordinate, missing);
            }
            if candidate {
                candidates.insert(coordinate);
            }
        }
        let supported = leak_slice(admitted);
        let by_coordinate = supported
            .iter()
            .map(|row| {
                ([row.query, row.graph_class, row.structure, row.inference, row.validation], row)
            })
            .collect();
        Matrix {
            na_rules: leak_slice(raw.na_rules.into_iter().map(NaRule::from_raw).collect()),
            closed_rules: leak_slice(raw.closed_rules.into_iter().map(NaRule::from_raw).collect()),
            supported,
            by_coordinate,
            candidates,
            refused,
        }
    }
}

#[derive(Deserialize)]
struct RawMatrix {
    na_rules: Vec<RawRule>,
    closed_rules: Vec<RawRule>,
    supported: Vec<RawSupported>,
}

#[derive(Deserialize)]
struct RawRule {
    queries: Option<Vec<String>>,
    graph_classes: Option<Vec<String>>,
    structures: Option<Vec<String>>,
    inferences: Option<Vec<String>>,
    validations: Option<Vec<String>>,
    reason: String,
}

#[derive(Deserialize)]
struct RawSupported {
    candidate: Option<bool>,
    query: String,
    graph_class: String,
    structure: String,
    inference: String,
    validation: String,
    route_estimator: Option<String>,
    estimators: Vec<String>,
    /// Published ledger status. A missing value cannot admit a unit.
    #[serde(default)]
    status: Option<String>,
    /// Why a `not_supported` row was refused. Empty when the snapshot does not say.
    #[serde(default)]
    missing_evidence: Vec<String>,
}

impl NaRule {
    fn from_raw(raw: RawRule) -> Self {
        Self {
            queries: opt_strs(raw.queries),
            graph_classes: opt_strs(raw.graph_classes),
            structures: opt_strs(raw.structures),
            inferences: opt_strs(raw.inferences),
            validations: opt_strs(raw.validations),
            reason: leak_str(raw.reason),
        }
    }
}

impl RawSupported {
    /// Whether this build admits the row.
    fn admitted(&self) -> bool {
        antecedent_io_core::graphless_support::admits_snapshot_row(
            self.status.as_deref().unwrap_or(""),
            self.candidate,
        )
    }

    /// Whether a release build admits the row.
    fn release_admitted(&self) -> bool {
        antecedent_io_core::graphless_support::release_admits_snapshot_row(
            self.status.as_deref().unwrap_or(""),
            self.candidate,
        )
    }
}

impl SupportedCell {
    fn from_raw(raw: RawSupported) -> Self {
        Self {
            query: leak_str(raw.query),
            graph_class: leak_str(raw.graph_class),
            structure: leak_str(raw.structure),
            inference: leak_str(raw.inference),
            validation: leak_str(raw.validation),
            route_estimator: raw.route_estimator.map(leak_str),
            estimators: leak_strs(raw.estimators),
        }
    }
}

fn leak_str(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}

fn leak_slice<T>(items: Vec<T>) -> &'static [T] {
    Box::leak(items.into_boxed_slice())
}

fn leak_strs(items: Vec<String>) -> &'static [&'static str] {
    if items.is_empty() {
        return &[];
    }
    leak_slice(items.into_iter().map(leak_str).collect())
}

fn opt_strs(items: Option<Vec<String>>) -> Option<&'static [&'static str]> {
    items.map(leak_strs)
}

#[cfg(test)]
mod tests {
    use super::build;

    fn cell(query: &str, status: Option<&str>) -> String {
        let status = status.map_or(String::new(), |s| {
            format!(r#","status":"{s}","missing_evidence":["flagged: x"]"#)
        });
        format!(
            r#"{{"query":"{query}","graph_class":"Dag","structure":"explicit","inference":"Frequentist","validation":"none","route_estimator":null,"estimators":[]{status}}}"#
        )
    }

    /// Only an earned, explicit status admits a unit.
    #[test]
    fn a_not_supported_unit_in_the_snapshot_is_not_admitted() {
        let snapshot = format!(
            r#"{{"na_rules":[],"closed_rules":[],"supported":[{},{},{}]}}"#,
            cell("A", Some("not_supported")),
            cell("B", Some("supported"))
                .replace(r#""status":"supported""#, r#""status":"supported","candidate":true"#),
            cell("C", None),
        );
        let matrix = build(&snapshot);
        let key = |q: &'static str| [q, "Dag", "explicit", "Frequentist", "none"];
        assert!(!matrix.by_coordinate.contains_key(&key("A")));
        assert!(matrix.by_coordinate.contains_key(&key("B")));
        assert!(!matrix.by_coordinate.contains_key(&key("C")));
        assert_eq!(matrix.refused[&key("A")], ["flagged: x"]);
        assert!(!matrix.refused.contains_key(&key("B")));
    }

    #[test]
    fn duplicate_coordinates_and_malformed_snapshots_cannot_admit_a_matrix_cell() {
        let row = cell("A", Some("supported"))
            .replace(r#""status":"supported""#, r#""status":"supported","candidate":true"#);
        let conflicting = row.replace(r#""status":"supported""#, r#""status":"not_supported""#);
        let duplicate =
            format!(r#"{{"na_rules":[],"closed_rules":[],"supported":[{row},{conflicting}]}}"#);
        for snapshot in [duplicate.as_str(), "{"] {
            let matrix = build(snapshot);
            assert!(matrix.by_coordinate.is_empty());
            assert!(matrix.candidates.is_empty());
        }
    }

    /// A release build refuses an owed recipe; a development build supports it and still lists
    /// what a release build lacks, which its would-refuse entry names.
    #[test]
    fn an_owed_recipe_is_supported_only_in_a_development_build() {
        let row = cell("A", Some("not_supported"));
        let row = row.trim_end_matches('}');
        let snapshot = format!(
            r#"{{"na_rules":[],"closed_rules":[],"supported":[{row},"candidate":true}}]}}"#,
        );
        let matrix = build(&snapshot);
        let key = ["A", "Dag", "explicit", "Frequentist", "none"];
        assert!(matrix.candidates.contains(&key));
        assert_eq!(matrix.by_coordinate.contains_key(&key), cfg!(feature = "development"));
        assert_eq!(matrix.refused[&key], ["flagged: x"]);
    }

    #[cfg(not(antecedent_trace_attribution))]
    #[test]
    fn compiled_admission_matches_the_json_snapshot() {
        use super::super::compiled;

        let snapshot = include_str!("../../../data/support_matrix.json");
        let raw = serde_json::from_str::<super::RawMatrix>(snapshot).expect("valid matrix JSON");
        let parsed = build(snapshot);
        let rule = |rule: &super::NaRule| {
            (
                rule.queries,
                rule.graph_classes,
                rule.structures,
                rule.inferences,
                rule.validations,
                rule.reason,
            )
        };
        let cell = |cell: &super::SupportedCell| {
            (
                [cell.query, cell.graph_class, cell.structure, cell.inference, cell.validation],
                cell.route_estimator,
                cell.estimators,
            )
        };
        assert!(compiled::na_rules().iter().map(rule).eq(parsed.na_rules.iter().map(rule)));
        assert!(compiled::closed_rules().iter().map(rule).eq(parsed.closed_rules.iter().map(rule)));
        assert!(compiled::supported().iter().map(cell).eq(parsed.supported.iter().map(cell)));
        for row in raw.supported {
            let key = [
                row.query.as_str(),
                row.graph_class.as_str(),
                row.structure.as_str(),
                row.inference.as_str(),
                row.validation.as_str(),
            ];
            assert_eq!(compiled::is_candidate(key), parsed.candidates.contains(&key), "{key:?}");
            assert_eq!(
                compiled::supported_cell(key).map(cell),
                parsed.by_coordinate.get(&key).copied().map(cell),
                "{key:?}",
            );
            assert_eq!(
                compiled::missing_evidence(key),
                parsed.refused.get(&key).copied().unwrap_or(&[]),
                "{key:?}",
            );
        }
        let unknown = ["unknown"; 5];
        assert!(!compiled::is_candidate(unknown));
        assert!(compiled::supported_cell(unknown).is_none());
        assert!(compiled::missing_evidence(unknown).is_empty());
    }
}
