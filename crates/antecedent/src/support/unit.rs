//! One support model over the three places support is decided.
//!
//! A scientific combination is supported by exactly one of: a support-matrix cell
//! ([`classify`]), a graphless design row ([`classify_graphless`]), or a capability unit whose
//! derived status is embedded in the build (`capability_supported`). [`decide`] takes a
//! [`SupportKey`] naming one of the three and answers with the same [`UnitDecision`], so a
//! caller needs no knowledge of which source owns the unit.
//!
//! [`require_program`] is the gate a compiled route passes through before it runs: a release
//! build refuses an unsupported unit with [`NotSupported`], and a development build records
//! what a release build would refuse and runs the route. A support decision never enters a
//! program's identity.
//!
//! A release build supports a unit whose compile recipe is admitted and whose records are
//! current. A development build (cargo feature `development`) supports every unit with an
//! admitted compile recipe, whatever the currency of its records: the decision reads
//! [`CellStatus::Supported`] for every purpose, and its `missing_evidence` still lists what a
//! release build lacks, which the gate records as the would-refuse entry. A unit with no
//! admitted compile recipe is `NotSupported` in both builds.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{ExecutionContext, NotSupported};

use super::cell::{CellStatus, SupportCell};
use super::matrix::classify;
use super::{
    GraphlessAssignmentSupport, GraphlessSupportKey, GraphlessSupportStatus, classify_graphless,
    graphless_missing_evidence,
};
use antecedent_io_core::unit_support::capability_status;

/// The id of a capability unit: the unit a compiled route's lowering-registry row names.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct UnitId(&'static str);

impl UnitId {
    /// The unit with this record id.
    #[must_use]
    pub(crate) const fn new(id: &'static str) -> Self {
        Self(id)
    }

    /// The record id.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

/// What a support decision is about, in the vocabulary of the three sources.
#[derive(Clone, Debug)]
pub enum SupportKey<'a> {
    /// A support-matrix cell.
    Matrix(SupportCell),
    /// A graphless design row, with the assignment support observed for it, boxed so that
    /// the key stays the size of the smaller variants.
    Graphless(Box<(GraphlessSupportKey<'a>, GraphlessAssignmentSupport)>),
    /// A capability unit by its record id.
    Unit(UnitId),
}

/// The unit a decision was made for, owned so that it outlives the borrowed key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UnitRef {
    /// A support-matrix cell.
    Matrix(SupportCell),
    /// A graphless design row.
    Graphless {
        /// Query family.
        family: String,
        /// Assignment design.
        design: String,
        /// Estimator method.
        method: String,
        /// Exact inference claim.
        inference_claim: String,
    },
    /// A capability unit.
    Capability(UnitId),
    /// A construction on a support-matrix cell whose support carries only through its own
    /// executed construction check (`construction_evidence:<key>`).
    Construction {
        /// The cell the construction runs on.
        cell: SupportCell,
        /// The construction key.
        key: &'static str,
    },
}

impl UnitRef {
    /// A readable name of the unit, for refusal messages.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Matrix(cell) => format!("support cell {cell:?}"),
            Self::Graphless { family, design, method, inference_claim } => {
                format!("{family}/{design}/{method}/{inference_claim}")
            }
            Self::Capability(id) => id.as_str().to_owned(),
            Self::Construction { cell, key } => format!("construction {key} on {cell:?}"),
        }
    }

    /// The kind of evidence record that owns the unit: `matrix`, `graphless`, `capability` or
    /// `construction`.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Matrix(_) => "matrix",
            Self::Graphless { .. } => "graphless",
            Self::Capability(_) => "capability",
            Self::Construction { .. } => "construction",
        }
    }

    /// The unit's record id in `assurance/unit_index.json`: the cell coordinate joined by `/`, the
    /// graphless key joined by `:`, the capability record id, or `<cell>#<key>`.
    #[must_use]
    pub fn record_id(&self) -> String {
        match self {
            Self::Matrix(cell) => matrix_record_id(*cell),
            Self::Graphless { family, design, method, inference_claim } => {
                format!("{family}:{design}:{method}:{inference_claim}")
            }
            Self::Capability(id) => id.as_str().to_owned(),
            Self::Construction { cell, key } => format!("{}#{key}", matrix_record_id(*cell)),
        }
    }
}

fn matrix_record_id(cell: SupportCell) -> String {
    format!(
        "{}/{}/{}/{}/{}",
        cell.query.as_str(),
        cell.graph_class.as_str(),
        cell.structure.as_str(),
        cell.inference.as_str(),
        cell.validation.as_str()
    )
}

/// The support status of one unit and the evidence it still lacks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UnitDecision {
    /// [`CellStatus::Supported`], or why not.
    pub status: CellStatus,
    /// The unit the status is about.
    pub unit: UnitRef,
    /// The evidence a release build lacks for the unit: for a matrix cell or a graphless row,
    /// the snapshot's missing evidence; for a capability unit or a construction, its listed
    /// evidence, and at least its own id. Empty when a release build supports the unit. A
    /// development build can support a unit that lists evidence here; its gate records the list
    /// as the would-refuse entry.
    pub missing_evidence: Vec<&'static str>,
}

/// The support status of the unit `key` names, by the decider that owns that kind of unit.
///
/// A capability unit that the embedded status does not list, or a status that does not decode,
/// is not supported, so a gated route refuses rather than runs on a misread status.
#[must_use]
pub fn decide(key: &SupportKey<'_>) -> UnitDecision {
    let decision = decide_untraced(key);
    super::trace::executed(&decision.unit, &decision.status);
    decision
}

fn decide_untraced(key: &SupportKey<'_>) -> UnitDecision {
    match key {
        SupportKey::Matrix(cell) => {
            let status = classify(*cell);
            let missing_evidence = if matches!(status, CellStatus::NotApplicable { .. }) {
                Vec::new()
            } else {
                super::matrix::release_missing_evidence(*cell).to_vec()
            };
            UnitDecision { status, unit: UnitRef::Matrix(*cell), missing_evidence }
        }
        SupportKey::Graphless(graphless) => {
            let (row, observed) = **graphless;
            let supported = matches!(
                classify_graphless(row, observed),
                GraphlessSupportStatus::Supported { .. }
            );
            UnitDecision {
                status: if supported { CellStatus::Supported } else { CellStatus::NotSupported },
                unit: UnitRef::Graphless {
                    family: row.family.to_owned(),
                    design: row.design.to_owned(),
                    method: row.method.to_owned(),
                    inference_claim: row.inference_claim.to_owned(),
                },
                missing_evidence: graphless_missing_evidence(row).to_vec(),
            }
        }
        SupportKey::Unit(id) => {
            let (supported, listed) =
                capability_status(id.as_str()).unwrap_or_else(|| (false, vec![id.as_str()]));
            let missing_evidence = listed;
            UnitDecision {
                status: if supported { CellStatus::Supported } else { CellStatus::NotSupported },
                unit: UnitRef::Capability(*id),
                missing_evidence,
            }
        }
    }
}

/// The evidence a release build lacks for `unit`, as its decision lists it: empty when a
/// release build supports the unit. A development build can support a unit that lists evidence
/// here.
#[cfg_attr(not(feature = "development"), allow(dead_code, reason = "read by development results"))]
pub(crate) fn release_missing_evidence_of(unit: &UnitRef) -> Vec<&'static str> {
    match unit {
        UnitRef::Matrix(cell) => super::matrix::release_missing_evidence(*cell).to_vec(),
        UnitRef::Graphless { family, design, method, inference_claim } => {
            graphless_missing_evidence(GraphlessSupportKey {
                family,
                design,
                method,
                inference_claim,
            })
            .to_vec()
        }
        UnitRef::Capability(id) => {
            capability_status(id.as_str()).map_or_else(|| vec![id.as_str()], |(_, missing)| missing)
        }
        UnitRef::Construction { .. } => super::construction_status(unit)
            .map_or_else(Vec::new, |decision| decision.missing_evidence),
    }
}

/// The support decision of the capability unit the compiled route `route` (its
/// `PlanRoute::as_str` name) runs under; `None` for a support-matrix route and for a route no
/// unit is bound to.
#[must_use]
pub(crate) fn route_decision(route: &str) -> Option<UnitDecision> {
    super::units_generated::unit_of(route).map(|unit| decide(&SupportKey::Unit(unit)))
}

/// Pass the support gate of the program entry point `entry`, which runs under the unit `key`
/// names, with the dispatch-scoped context.
///
/// Release: [`NotSupported`] naming `entry`, with the unit's missing evidence (or the unit
/// itself when it lists none). Development: records what a release build refuses in the log
/// every clone of `ctx` shares, and the entry point runs.
///
/// # Errors
///
/// [`NotSupported`] in a release build when the unit is not supported.
pub(crate) fn require_program(
    ctx: &ExecutionContext,
    key: &SupportKey<'_>,
    entry: &'static str,
) -> Result<(), NotSupported> {
    program_gate(key, |missing| {
        antecedent_core::support_gate::require_supported(ctx, entry, missing)
    })
}

/// [`require_program`] for an entry point that compiles without an [`ExecutionContext`]. A
/// development build records into the calling thread's log
/// ([`antecedent_core::support_gate::drain_unscoped`]).
///
/// # Errors
///
/// [`NotSupported`] in a release build when the unit is not supported.
pub(crate) fn require_program_unscoped(
    key: &SupportKey<'_>,
    entry: &'static str,
) -> Result<(), NotSupported> {
    program_gate(key, |missing| {
        antecedent_core::support_gate::require_supported_unscoped(entry, missing)
    })
}

/// A standalone product's admitted owner, retained until the output is returned.
#[must_use = "record the capability's completed output, or drop an unsuccessful run"]
pub(crate) struct UnitPublication(UnitDecision);

impl UnitPublication {
    /// An endpoint that only returns an externally attested product requires support. A
    /// development build supports a unit on its admitted compile recipe; with no context to
    /// record into, it records what a release build would refuse in the calling thread's log
    /// ([`antecedent_core::support_gate::drain_unscoped`]).
    pub(crate) fn when_supported(key: &SupportKey<'_>) -> Option<Self> {
        let decision = decide(key);
        if decision.status != CellStatus::Supported {
            return None;
        }
        decided_gate(&decision, |missing| {
            antecedent_core::support_gate::require_supported_unscoped(
                "an externally attested product",
                missing,
            )
        })
        .ok()?;
        Some(Self(decision))
    }

    pub(crate) const fn decision(&self) -> &UnitDecision {
        &self.0
    }

    pub(crate) fn returned(self) {
        super::trace::unit_returned(&self.0.unit);
    }

    pub(crate) fn returned_interval(self, method: &str) {
        super::trace::interval_reported(&self.0.unit, method);
        self.returned();
    }

    pub(crate) fn finish<T, E>(self, result: Result<T, E>) -> Result<T, E> {
        result.inspect(|_| self.returned())
    }

    /// [`Self::finish`] for a result that carries no interval: the trace records the interval
    /// method `none`, so the unit's no-interval reason is derived from what it returned.
    pub(crate) fn finish_without_interval<T, E>(self, result: Result<T, E>) -> Result<T, E> {
        result.inspect(|_| self.returned_interval("none"))
    }

    /// [`Self::finish_without_interval`] for a result that carries no scorable product: a
    /// decision, a derivation or a replay receipt with no computed value. The trace marks the
    /// return, so the unit's owing no measurement is derived from what it returned.
    pub(crate) fn finish_without_product<T, E>(self, result: Result<T, E>) -> Result<T, E> {
        result.inspect(|_| {
            super::trace::no_product_reported(&self.0.unit);
            self.returned_interval("none");
        })
    }
}

/// Record that a program gated by [`require_program`] returned a result of `unit` that carries
/// no scorable product (a replay receipt of identities and digests): the same trace a
/// [`UnitPublication::finish_without_product`] leaves, for an entry point that holds no
/// publication.
pub(crate) fn returned_without_product(unit: &UnitRef) {
    super::trace::no_product_reported(unit);
    super::trace::interval_reported(unit, "none");
    super::trace::unit_returned(unit);
}

/// Begin an operation whose scientific output owns the exact support unit passed here.
pub(crate) fn begin_publication(
    ctx: Option<&ExecutionContext>,
    key: &SupportKey<'_>,
    entry: &'static str,
) -> Result<UnitPublication, NotSupported> {
    let decision = decide(key);
    match ctx {
        Some(ctx) => require_decided(ctx, &decision, entry),
        None => decided_gate(&decision, |missing| {
            antecedent_core::support_gate::require_supported_unscoped(entry, missing)
        }),
    }?;
    Ok(UnitPublication(decision))
}

/// [`require_program`] for a unit whose decision the caller already holds: the same release
/// refusal and development record, read from `decision` instead of decided again.
///
/// # Errors
///
/// [`NotSupported`] in a release build when `decision` is not supported.
pub(crate) fn require_decided(
    ctx: &ExecutionContext,
    decision: &UnitDecision,
    entry: &'static str,
) -> Result<(), NotSupported> {
    decided_gate(decision, |missing| {
        antecedent_core::support_gate::require_supported(ctx, entry, missing)
    })
}

/// [`require_decided`] for an entry point that runs without an [`ExecutionContext`]. A
/// development build records into the calling thread's log
/// ([`antecedent_core::support_gate::drain_unscoped`]).
///
/// # Errors
///
/// [`NotSupported`] in a release build when `decision` is not supported.
pub(crate) fn require_decided_unscoped(
    decision: &UnitDecision,
    entry: &'static str,
) -> Result<(), NotSupported> {
    decided_gate(decision, |missing| {
        antecedent_core::support_gate::require_supported_unscoped(entry, missing)
    })
}

fn program_gate(
    key: &SupportKey<'_>,
    gate: impl FnOnce(&[&str]) -> Result<(), NotSupported>,
) -> Result<(), NotSupported> {
    decided_gate(&decide(key), gate)
}

/// What a release build lacks, besides verification, to run `unit`: its missing or flagged
/// measurement record, and the entry points reaching it whose fuzz or adversarial records are
/// not current. Read from constants generated into the build; these never decide support, they
/// only refuse in a release build at the gate.
pub(crate) fn release_record_refusals(unit: &UnitRef) -> Vec<&'static str> {
    antecedent_io_core::unit_support::unit_release_refusals(unit.kind(), &unit.record_id())
}

/// Pass a supported decision whose evidence is complete and whose unit lacks no measurement or
/// surface record. Otherwise the gate refuses (release) or records the would-refuse entry and
/// passes (development). A development build supports a unit on its admitted compile recipe
/// alone, so it passes through the gate whenever a release build would refuse; a release build
/// supports a unit only with no evidence missing, and runs it only with its measurement and
/// surface records current.
fn decided_gate(
    decision: &UnitDecision,
    gate: impl FnOnce(&[&str]) -> Result<(), NotSupported>,
) -> Result<(), NotSupported> {
    decided_gate_with_records(decision, release_record_refusals(&decision.unit), gate)
}

/// [`decided_gate`] with the measurement and surface refusals given, so that the gate is
/// checked against fixed records instead of the ones generated into the build.
fn decided_gate_with_records(
    decision: &UnitDecision,
    records: Vec<&'static str>,
    gate: impl FnOnce(&[&str]) -> Result<(), NotSupported>,
) -> Result<(), NotSupported> {
    if decision.status == CellStatus::Supported
        && decision.missing_evidence.is_empty()
        && records.is_empty()
    {
        return Ok(());
    }
    let label = decision.unit.label();
    let mut missing: Vec<&str> =
        if decision.status == CellStatus::Supported && decision.missing_evidence.is_empty() {
            Vec::new()
        } else if decision.missing_evidence.is_empty() {
            vec![label.as_str()]
        } else {
            decision.missing_evidence.clone()
        };
    missing.extend(records);
    gate(&missing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::units_generated::{self, unit_of};

    /// The status the build embeds for `id`, read directly from the snapshot: whether this build
    /// supports the unit, and whether a release build does.
    fn embedded_status(id: &str) -> Option<(bool, bool)> {
        use antecedent_io_core::graphless_support::{
            admits_snapshot_row, release_admits_snapshot_row,
        };
        let snapshot: serde_json::Value =
            serde_json::from_str(antecedent_io_core::graphless_support::UNIT_STATUS)
                .expect("the embedded unit status decodes");
        snapshot["capabilities"]
            .as_array()
            .expect("capabilities list")
            .iter()
            .find(|unit| unit["id"] == id)
            .map(|unit| {
                let status = unit["status"].as_str().unwrap_or("");
                let candidate = unit["candidate"].as_bool();
                (
                    admits_snapshot_row(status, candidate),
                    release_admits_snapshot_row(status, candidate),
                )
            })
    }

    fn example_cell() -> SupportCell {
        crate::support::support_cell_from_coordinate("AverageEffect:Dag:explicit:Frequentist:none")
            .expect("the typed axes define this cell")
    }

    fn bound_units() -> [UnitId; 11] {
        [
            units_generated::CATEGORICAL_POSTERIOR_CANDIDATE_CATEGORICAL_POSTERIOR_CANDIDATE,
            units_generated::PROPAGATION_CHAIN_BUNDLE_RECOMPUTATION,
            units_generated::CYCLIC_CYCLIC_FAMILY,
            units_generated::PROPAGATION_CHAIN_DECISION_RELIABILITY_ASSESSMENT,
            units_generated::STRUCTURAL_LATENT_SOFT_INTERVENTION,
            units_generated::DESIGN_BASED_OBSERVATIONAL_POLICY,
            units_generated::STRUCTURAL_EVENT_PROCESS,
            units_generated::GRAPH_IMPUTATION_GRAPH_IMPUTATION,
            units_generated::JOINT_PANEL_JOINT_PANEL_RESPONSE,
            units_generated::DESIGN_BASED_MNAR_FIXED_SHIFT,
            units_generated::STRUCTURAL_DECLARED_OBSERVATION,
        ]
    }

    fn supported_decision() -> UnitDecision {
        UnitDecision {
            status: CellStatus::Supported,
            unit: UnitRef::Matrix(example_cell()),
            missing_evidence: Vec::new(),
        }
    }

    #[test]
    fn a_supported_unit_with_current_records_passes_without_consulting_the_gate() {
        let decision = supported_decision();
        let passed = decided_gate_with_records(&decision, Vec::new(), |missing| {
            panic!("the gate was consulted with {missing:?}")
        });
        assert_eq!(passed, Ok(()));
    }

    #[test]
    fn a_supported_unit_with_an_owed_record_hands_exactly_that_record_to_the_gate() {
        let decision = supported_decision();
        let mut seen: Vec<String> = Vec::new();
        let outcome = decided_gate_with_records(&decision, vec!["measurement:owed"], |missing| {
            seen = missing.iter().map(|entry| (*entry).to_owned()).collect();
            Ok(())
        });
        assert_eq!(outcome, Ok(()));
        assert_eq!(seen, vec!["measurement:owed".to_owned()]);
    }

    #[test]
    fn a_capability_unit_decides_as_the_embedded_status_records() {
        for unit in bound_units() {
            let (recorded, release) = embedded_status(unit.as_str())
                .unwrap_or_else(|| panic!("{} is not in the embedded status", unit.as_str()));
            let decision = decide(&SupportKey::Unit(unit));
            assert_eq!(decision.unit, UnitRef::Capability(unit));
            assert_eq!(decision.status == CellStatus::Supported, recorded, "{}", unit.as_str());
            assert_eq!(decision.missing_evidence.is_empty(), release, "{}", unit.as_str());
        }
    }

    #[test]
    fn a_fixed_shift_unit_decides_as_the_embedded_status_records() {
        let unit = unit_of("MnarFixedShift").expect("the fixed-shift route is bound");
        assert_eq!(unit.as_str(), "design_based.mnar_fixed_shift");
        let (recorded, _) =
            embedded_status(unit.as_str()).expect("the unit has an embedded status");
        let decision = decide(&SupportKey::Unit(unit));
        assert_eq!(decision.status == CellStatus::Supported, recorded);
        assert_eq!(crate::support::capability_supported(unit.as_str()), recorded);
    }

    #[test]
    fn an_unlisted_unit_is_not_supported_and_names_itself() {
        let decision = decide(&SupportKey::Unit(UnitId::new("no.such.unit")));
        assert_eq!(decision.status, CellStatus::NotSupported);
        assert_eq!(decision.missing_evidence, vec!["no.such.unit"]);
        assert!(
            UnitPublication::when_supported(&SupportKey::Unit(UnitId::new("no.such.unit")))
                .is_none()
        );
    }

    #[test]
    fn a_matrix_cell_decides_as_classify_does() {
        let cell = example_cell();
        let decision = decide(&SupportKey::Matrix(cell));
        assert_eq!(decision.status, classify(cell));
        assert_eq!(decision.unit, UnitRef::Matrix(cell));
    }

    #[test]
    fn a_graphless_row_decides_as_classify_graphless_does() {
        let key = GraphlessSupportKey {
            family: "no_such_family",
            design: "no_such_design",
            method: "no_such_method",
            inference_claim: "no_such_claim",
        };
        let observed = GraphlessAssignmentSupport::default();
        let decision = decide(&SupportKey::Graphless(Box::new((key, observed))));
        assert_eq!(decision.status, CellStatus::NotSupported);
        assert!(matches!(classify_graphless(key, observed), GraphlessSupportStatus::Refused));
        assert_eq!(
            decision.unit.label(),
            "no_such_family/no_such_design/no_such_method/no_such_claim"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn graphless_program_gate_preserves_assignment_and_interval_requirements() {
        let row = GraphlessSupportKey {
            family: "randomized_effect",
            design: "complete",
            method: "neyman_difference_in_means",
            inference_claim: "pointwise_95_normal_interval",
        };
        let build = |treated, control, interval, unit| {
            SupportKey::Graphless(Box::new((
                row,
                GraphlessAssignmentSupport {
                    assignment_unit: unit,
                    treated,
                    control,
                    interval_95_published: interval,
                    reported_intervals: 1,
                    ..Default::default()
                },
            )))
        };
        // Read the embedded evidence directly, not the classifier under test.
        let snapshot: serde_json::Value =
            serde_json::from_str(antecedent_io_core::graphless_support::UNIT_STATUS).unwrap();
        let evidence = snapshot["graphless"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| {
                r["family"] == row.family
                    && r["design"] == row.design
                    && r["method"] == row.method
                    && r["inference_claim"] == row.inference_claim
            })
            .expect("compiled graphless row");
        let status = evidence["status"].as_str().unwrap();
        let candidate = evidence["candidate"].as_bool() == Some(true);
        let live = candidate
            && if cfg!(feature = "development") {
                matches!(status, "supported" | "not_supported")
            } else {
                status == "supported"
            };
        for treated in [29, 30, 31] {
            for control in [29, 30, 31] {
                for published in [false, true] {
                    for unit in ["unit", "cluster"] {
                        let key = build(treated, control, published, unit);
                        let eligible =
                            treated >= 30 && control >= 30 && published && unit == "unit";
                        let decision = decide(&key);
                        assert_eq!(
                            decision.status == CellStatus::Supported,
                            eligible && live,
                            "graphless_gate_support: {treated} {control} {published} {unit}"
                        );
                        assert_eq!(
                            decision.unit.record_id(),
                            "randomized_effect:complete:neyman_difference_in_means:pointwise_95_normal_interval",
                            "graphless_gate_coordinate"
                        );
                        let ctx = ExecutionContext::for_tests(1);
                        let outcome = require_program(&ctx, &key, "test.graphless_grid");
                        let records = release_record_refusals(&decision.unit);
                        let release_live = candidate && status == "supported";
                        let evidence_empty = release_live
                            || evidence["missing_evidence"].as_array().unwrap().is_empty();
                        assert_eq!(
                            decision.missing_evidence.is_empty(),
                            evidence_empty,
                            "graphless_gate_embedded_evidence"
                        );
                        let gate_clean = eligible && live && evidence_empty && records.is_empty();
                        if gate_clean {
                            assert!(outcome.is_ok(), "graphless_gate_clean_success");
                            assert!(
                                ctx.would_refuse().is_empty(),
                                "graphless_gate_clean_no_refusal"
                            );
                        } else {
                            #[cfg(not(feature = "development"))]
                            {
                                let refusal = outcome.expect_err("unsupported graphless unit");
                                assert_eq!(
                                    refusal.detail, "test.graphless_grid",
                                    "graphless_gate_refusal"
                                );
                                assert!(
                                    !refusal.missing.is_empty(),
                                    "graphless_gate_refusal_evidence"
                                );
                            }
                            #[cfg(feature = "development")]
                            {
                                outcome.expect("development records the refusal");
                                let records = ctx.would_refuse();
                                assert_eq!(records.len(), 1, "graphless_gate_would_refuse");
                                assert_eq!(records[0].detail, "test.graphless_grid");
                                assert!(
                                    !records[0].missing.is_empty(),
                                    "graphless_gate_would_refuse_evidence"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn each_unit_kind_has_the_record_id_of_its_claim_source() {
        let cell = example_cell();
        let coordinate = crate::support::cell_coordinate(cell).replace(':', "/");
        assert_eq!(UnitRef::Matrix(cell).record_id(), coordinate);
        assert_eq!(UnitRef::Construction { cell, key: "k" }.record_id(), format!("{coordinate}#k"));
        assert_eq!(UnitRef::Capability(UnitId::new("a.b")).record_id(), "a.b");
        let row = UnitRef::Graphless {
            family: "f".into(),
            design: "d".into(),
            method: "m".into(),
            inference_claim: "c".into(),
        };
        assert_eq!((row.kind(), row.record_id().as_str()), ("graphless", "f:d:m:c"));
    }

    #[test]
    fn the_generated_table_binds_routes_by_name() {
        assert_eq!(
            unit_of("LatentSoftIntervention"),
            Some(units_generated::STRUCTURAL_LATENT_SOFT_INTERVENTION)
        );
        assert_eq!(unit_of("EventProcess"), Some(units_generated::STRUCTURAL_EVENT_PROCESS));
        assert_eq!(unit_of("NoSuchRoute"), None);
    }

    /// A release build refuses a unit whose records are owed. A development build supports a
    /// unit on its admitted compile recipe for every purpose, and the gate records the entry a
    /// release build would refuse with, naming the evidence it lacks.
    #[test]
    fn an_owed_unit_with_an_admitted_recipe_is_supported_only_in_development() {
        let owed = UnitDecision {
            status: if cfg!(feature = "development") {
                CellStatus::Supported
            } else {
                CellStatus::NotSupported
            },
            unit: UnitRef::Capability(UnitId::new("fixture.owed")),
            missing_evidence: vec!["flagged: fixture.oracle"],
        };
        let ctx = ExecutionContext::for_tests(3);
        let outcome = require_decided(&ctx, &owed, "test.owed");
        #[cfg(not(feature = "development"))]
        assert_eq!(outcome.unwrap_err().missing, ["flagged: fixture.oracle"]);
        #[cfg(feature = "development")]
        {
            outcome.expect("a development build runs the owed unit");
            let recorded = ctx.would_refuse();
            assert_eq!(recorded.len(), 1);
            assert_eq!(recorded[0].detail, "test.owed");
            assert_eq!(recorded[0].missing, ["flagged: fixture.oracle".to_owned()]);
        }
        let current =
            UnitDecision { status: CellStatus::Supported, missing_evidence: Vec::new(), ..owed };
        let ctx = ExecutionContext::for_tests(3);
        require_decided(&ctx, &current, "test.current").expect("a current unit passes");
        assert!(ctx.would_refuse().is_empty());
    }

    /// Every bound unit with an owed record follows the rule above through [`decide`].
    #[test]
    fn a_bound_unit_decides_by_its_recipe_in_development_and_its_records_in_release() {
        for unit in bound_units() {
            let Some((_, release)) = embedded_status(unit.as_str()) else { continue };
            let decision = decide(&SupportKey::Unit(unit));
            if decision.status != CellStatus::Supported {
                continue;
            }
            let ctx = ExecutionContext::for_tests(4);
            assert!(require_program(&ctx, &SupportKey::Unit(unit), "test.bound").is_ok());
            // The gate also refuses, in a release build, a unit whose measurement or surface
            // records are not current; those never decide support.
            let records = release_record_refusals(&UnitRef::Capability(unit));
            assert_eq!(
                ctx.would_refuse().is_empty(),
                release && records.is_empty(),
                "{}",
                unit.as_str()
            );
            assert!(release || cfg!(feature = "development"), "{}", unit.as_str());
        }
    }

    #[test]
    fn the_program_gate_passes_a_supported_unit_and_gates_an_unsupported_one() {
        let supported = SupportKey::Unit(units_generated::PROPAGATION_CHAIN_BUNDLE_RECOMPUTATION);
        let decision = decide(&supported);
        let records = release_record_refusals(&decision.unit);
        let mut invoked = false;
        let passed = program_gate(&supported, |missing| {
            invoked = true;
            if decision.status == CellStatus::Supported && decision.missing_evidence.is_empty() {
                assert!(
                    missing.iter().all(|item| {
                        item.starts_with("measurement ") || item.starts_with("surface records ")
                    }),
                    "record gaps are not another unit's support: {missing:?}"
                );
            }
            Ok(())
        });
        assert!(passed.is_ok());
        let established = decision.status == CellStatus::Supported
            && decision.missing_evidence.is_empty()
            && records.is_empty();
        assert_eq!(invoked, !established);
        let unlisted = SupportKey::Unit(UnitId::new("no.such.unit"));
        let mut refused_missing = Vec::new();
        let accepted = program_gate(&unlisted, |missing| {
            assert_eq!(missing, ["no.such.unit"]);
            refused_missing.extend(missing.iter().map(|item| (*item).to_owned()));
            Ok(())
        });
        assert!(accepted.is_ok());
        assert_eq!(refused_missing, ["no.such.unit"]);
        let supported = SupportKey::Unit(units_generated::PROPAGATION_CHAIN_BUNDLE_RECOMPUTATION);
        if decide(&supported).status == CellStatus::Supported {
            assert!(require_program_unscoped(&supported, "test.entry").is_ok());
        }
        let unlisted = SupportKey::Unit(UnitId::new("no.such.unit"));
        let _ = antecedent_core::support_gate::drain_unscoped();
        let outcome = require_program_unscoped(&unlisted, "test.entry");
        #[cfg(not(feature = "development"))]
        assert!(outcome.is_err(), "a release build refuses an unsupported unit");
        #[cfg(feature = "development")]
        {
            assert!(outcome.is_ok(), "a development build runs the route");
            let recorded = antecedent_core::support_gate::drain_unscoped();
            assert_eq!(recorded.len(), 1);
            assert_eq!(recorded[0].detail, "test.entry");
            assert_eq!(recorded[0].missing, vec!["no.such.unit".to_owned()]);
        }
    }
}
