//! Fixed-population temporal counterfactual artifact (`temporal_counterfactual_v1`).
//!
//! A bounded, checksummed, sectioned container holding one temporal counterfactual answer:
//!
//! * `temporal_counterfactual.meta` (CBOR): version, feature marker, mechanism class, the
//!   point-only claim, the snapshot, the temporal graph, the mechanism fit, the unit and
//!   history ids with their observation times, both named action histories, the
//!   shared-abduction receipt (snapshot, graph, fit, factual and per-world digests, one
//!   exogenous-draw digest per unit), the identity digests and the stored means;
//! * `temporal_counterfactual.values` (little-endian `f64`): for each unit in unit-id order,
//!   the five factual values `[L0, A0, L1, A1, Y]`, then the unit's final outcome under the
//!   plus history and under the minus history.
//!
//! A consumer trusts none of the stored outcomes. It rebuilds the request, abduces each unit's
//! exogenous history again, replays **both** worlds against that same history with the core
//! evaluator, and refuses unless every per-unit outcome, both means, the contrast and the whole
//! receipt are bit-identical. The identity digests are recomputed from the same inputs: a
//! changed action time, unit history, snapshot, mechanism fit or graph is refused even when the
//! artifact was resealed consistently, provided the consumer passes the identity it retained.
//!
//! What this does **not** say: the claim is a point for one fixed population under a
//! linear-Gaussian additive-noise two-slice SCM; no interval is published, a transported
//! counterfactual is not identified, and the Markov and model-adequacy premises are named, not
//! checked. Unknown major versions refuse.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::canonical_order::TotalReal;
use antecedent_core::{CanonicalWriter, ExecutionContext, canonical_order};
use antecedent_counterfactual::temporal_cross_world::staged::{
    TemporalExecution, TemporalExecutor,
};
use antecedent_counterfactual::temporal_cross_world::{
    FactualUnitHistory, HistoryId, MECHANISM_CLASS, NamedActionHistory, NodeMechanism,
    RefusingWitness, SharedAbductionReceipt, SnapshotId, TemporalCounterfactualError,
    TemporalCounterfactualResult, TemporalCounterfactualSpec, TemporalGraph, TemporalMechanismFit,
    TemporalNode, UnitId, evaluate_temporal_counterfactual,
};
use serde::{Deserialize, Serialize};

/// The artifact major version this reader writes and accepts.
pub const TEMPORAL_COUNTERFACTUAL_ARTIFACT_VERSION: u16 = 1;
/// The feature marker of the accepted format.
pub const TEMPORAL_COUNTERFACTUAL_ARTIFACT_FEATURE: &str = "temporal_counterfactual_v1";
/// The only claim of this route.
pub const TEMPORAL_COUNTERFACTUAL_INFERENCE_CLAIM: &str = "point_only";
/// The default most bytes an artifact may occupy when it is consumed by the default reader;
/// [`TemporalCounterfactualArtifact::from_bytes_in`] takes the ceiling from the execution
/// context's memory limit instead, and the caller can raise it through it. Export applies no
/// fixed ceiling.
#[deprecated(
    since = "3.1.0",
    note = "the default readers are bounded by the ambient memory limit; removed in 4.0"
)]
pub const MAX_TEMPORAL_COUNTERFACTUAL_ARTIFACT_BYTES: usize = 128 * 1024 * 1024;

const ARTIFACT_KIND: &str = crate::artifact_kinds::TEMPORAL_COUNTERFACTUAL;
const META_SECTION: &str = "temporal_counterfactual_meta";
const VALUES_SECTION: &str = "temporal_counterfactual_values";
/// Reals stored per unit: five factual values and the two counterfactual outcomes.
const REALS_PER_UNIT: usize = 7;

/// The refusal a consumer or producer returns, in the shared structured shape.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalCounterfactualRefusalWire {
    /// Registered reason code.
    pub code: String,
    /// Refusing stage.
    pub stage: String,
    /// Namespaced detail, `family.slot`.
    pub detail: String,
    /// Offending unit, node or field, when there is one.
    pub offending: Option<String>,
    /// What the caller can change to proceed, when known.
    pub remedy: Option<String>,
    /// The refuting witness, when the core retained one.
    pub witness: Option<WitnessWire>,
}

/// Historical Rust name for [`TemporalCounterfactualRefusalWire`].
///
/// CBOR and JSON field names are unchanged. The alias keeps existing imports compiling.
pub type RefusalWire = TemporalCounterfactualRefusalWire;

/// What a refusal retains about the offending unit or history.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WitnessWire {
    /// Offending unit.
    pub unit: Option<String>,
    /// Offending factual history.
    pub history: Option<String>,
    /// Action-history name concerned.
    pub world: Option<String>,
    /// Node whose abduction failed.
    pub node: Option<String>,
    /// Abduced residual.
    pub residual: Option<f64>,
    /// Declared noise half-width it violated.
    pub bound: Option<f64>,
}

impl WitnessWire {
    fn from_witness(witness: &RefusingWitness) -> Self {
        Self {
            unit: witness.unit.as_ref().map(|u| u.as_str().to_owned()),
            history: witness.history.as_ref().map(|h| h.as_str().to_owned()),
            world: witness.world.clone(),
            node: witness.node.map(|n| n.name().to_owned()),
            residual: witness.residual,
            bound: witness.bound,
        }
    }
}

crate::sectioned_artifact_enum! {
    /// Why a temporal counterfactual artifact was refused or could not be produced.
    #[derive(Clone, Debug, PartialEq)]
    TemporalCounterfactualArtifactError {
        noun: "temporal counterfactual",
        identity: antecedent_core::reason_details::temporal_counterfactual::ARTIFACT_CHANGED,
        variants {
            /// A stored outcome, mean or receipt differs from the recomputed one.
            ResultMismatch(&'static str),
            /// Cooperative cancellation was observed.
            Cancelled,
            /// The core evaluator refused.
            Refused(Box<RefusalWire>),
        }
        display(f) {
            Self::ResultMismatch(what) => {
                write!(f, "stored temporal counterfactual does not replay: {what}")
            }
            Self::Cancelled => f.write_str("cancelled during temporal counterfactual evaluation"),
            Self::Refused(wire) => {
                write!(f, "temporal counterfactual refused: {}", wire.detail)
            }
        }
    }
}

impl TemporalCounterfactualArtifactError {
    /// The structured refusal this error carries, for a core refusal and a changed identity.
    #[must_use]
    pub fn refusal(&self) -> Option<RefusalWire> {
        match self {
            Self::Refused(wire) => Some((**wire).clone()),
            Self::IdentityMismatch { field } => Some(TemporalCounterfactualRefusalWire {
                code: antecedent_core::reason_code!("route_not_supported").to_owned(),
                stage: "consume".to_owned(),
                detail: antecedent_core::reason_details::temporal_counterfactual::ARTIFACT_CHANGED
                    .to_owned(),
                offending: Some((*field).to_owned()),
                remedy: Some(
                    "consume the artifact the producer exported, or retain the identity of the \
                     inputs you intend"
                        .to_owned(),
                ),
                witness: None,
            }),
            _ => None,
        }
    }
}

fn from_core(error: TemporalCounterfactualError) -> TemporalCounterfactualArtifactError {
    match error {
        TemporalCounterfactualError::Cancelled => TemporalCounterfactualArtifactError::Cancelled,
        TemporalCounterfactualError::Refused(refused) => {
            TemporalCounterfactualArtifactError::Refused(Box::new(
                TemporalCounterfactualRefusalWire {
                    code: refused.refusal.code.to_owned(),
                    stage: refused.refusal.stage.to_owned(),
                    detail: refused.refusal.detail.clone(),
                    offending: refused.refusal.offending.clone(),
                    remedy: refused.refusal.remedy.map(str::to_owned),
                    witness: refused.witness.as_ref().map(WitnessWire::from_witness),
                },
            ))
        }
        other => TemporalCounterfactualArtifactError::Malformed(other.to_string()),
    }
}

fn invalid(detail: &str, offending: &str) -> TemporalCounterfactualArtifactError {
    TemporalCounterfactualArtifactError::Refused(Box::new(TemporalCounterfactualRefusalWire {
        code: antecedent_core::reason_code!("invalid_argument").to_owned(),
        stage: "evaluate".to_owned(),
        detail: detail.to_owned(),
        offending: Some(offending.to_owned()),
        remedy: None,
        witness: None,
    }))
}

/// The fixed temporal graph on the wire (node names are `covariate_0`, `action_0`,
/// `covariate_1`, `action_1`, `outcome`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CounterfactualTemporalGraphWire {
    /// Number of slices.
    pub horizon: u32,
    /// Directed edges `(parent, child)` by node name.
    pub edges: Vec<(String, String)>,
    /// Whether the graph has latent confounding.
    pub latent_confounding: bool,
}

/// Historical Rust name for [`CounterfactualTemporalGraphWire`].
///
/// CBOR and JSON field names are unchanged. The alias keeps existing imports compiling.
pub type TemporalGraphWire = CounterfactualTemporalGraphWire;

/// One node's linear additive-noise mechanism on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalCounterfactualMechanismWire {
    /// The node it generates.
    pub node: String,
    /// Intercept.
    pub intercept: f64,
    /// Parent coefficients by node name.
    pub parent_coefficients: Vec<(String, f64)>,
    /// Optional half-width of the noise support.
    pub noise_halfwidth: Option<f64>,
}

/// Historical Rust name for [`TemporalCounterfactualMechanismWire`].
///
/// CBOR and JSON field names are unchanged. The alias keeps existing imports compiling.
pub type MechanismWire = TemporalCounterfactualMechanismWire;

/// The mechanism fit on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitWire {
    /// Stable identity of the fit.
    pub fit_id: String,
    /// The mechanisms of `covariate_0`, `covariate_1` and `outcome`.
    pub mechanisms: Vec<MechanismWire>,
}

/// One unit's factual trajectory on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactualUnitWire {
    /// The unit.
    pub unit: String,
    /// The unit's factual history id.
    pub history: String,
    /// Observation times of the two slices.
    pub times: [u32; 2],
    /// Observed `[L0, A0, L1, A1, Y]`.
    pub values: [f64; 5],
}

/// A named two-slice action history on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionHistoryWire {
    /// Name of the history.
    pub name: String,
    /// Time of each slice's action.
    pub times: [u32; 2],
    /// The actions `[A0, A1]`.
    pub actions: [f64; 2],
    /// The units the world is evaluated for.
    pub units: Vec<String>,
}

/// A complete temporal counterfactual request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalCounterfactualRequestWire {
    /// The fixed temporal graph.
    pub graph: TemporalGraphWire,
    /// The mechanism fit.
    pub fit: FitWire,
    /// Snapshot the factual histories were read from.
    pub snapshot: String,
    /// Factual histories, one per unit.
    pub factual: Vec<FactualUnitWire>,
    /// The added action history.
    pub plus: ActionHistoryWire,
    /// The subtracted action history.
    pub minus: ActionHistoryWire,
}

/// One unit's exogenous-draw digest on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitDrawWire {
    /// The unit.
    pub unit: String,
    /// The unit's factual history.
    pub history: String,
    /// Digest of the unit's abduced exogenous draw.
    pub digest: String,
}

/// The shared-abduction receipt on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptWire {
    /// Snapshot identity.
    pub snapshot: String,
    /// Digest of the temporal graph.
    pub graph_digest: String,
    /// Digest of the mechanism fit.
    pub fit_digest: String,
    /// Digest of the factual histories.
    pub factual_digest: String,
    /// Digest of the plus action history.
    pub plus_digest: String,
    /// Digest of the minus action history.
    pub minus_digest: String,
    /// Per-unit exogenous-draw digests, sorted by unit id.
    pub unit_draws: Vec<UnitDrawWire>,
    /// Digest over all unit draws.
    pub exogenous_digest: String,
    /// Number of units.
    pub n_units: u32,
    /// Number of worlds.
    pub n_worlds: u32,
    /// Horizon.
    pub horizon: u32,
    /// Both worlds read the same draw for every unit.
    pub shared_by_both_worlds: bool,
    /// Overall receipt digest.
    pub digest: String,
}

impl ReceiptWire {
    fn from_receipt(
        receipt: &SharedAbductionReceipt,
    ) -> Result<Self, TemporalCounterfactualArtifactError> {
        let small = |n: usize| {
            u32::try_from(n)
                .map_err(|_| TemporalCounterfactualArtifactError::LimitsExceeded("count"))
        };
        Ok(Self {
            snapshot: receipt.snapshot.as_str().to_owned(),
            graph_digest: receipt.graph_digest.clone(),
            fit_digest: receipt.fit_digest.clone(),
            factual_digest: receipt.factual_digest.clone(),
            plus_digest: receipt.plus_digest.clone(),
            minus_digest: receipt.minus_digest.clone(),
            unit_draws: receipt
                .unit_draws
                .iter()
                .map(|d| UnitDrawWire {
                    unit: d.unit.as_str().to_owned(),
                    history: d.history.as_str().to_owned(),
                    digest: d.digest.clone(),
                })
                .collect(),
            exogenous_digest: receipt.exogenous_digest.clone(),
            n_units: small(receipt.n_units)?,
            n_worlds: small(receipt.n_worlds)?,
            horizon: small(receipt.horizon)?,
            shared_by_both_worlds: receipt.shared_by_both_worlds,
            digest: receipt.digest.clone(),
        })
    }
}

/// Identity digests of one temporal counterfactual: the receipt's component digests plus a
/// BLAKE3 digest over the canonical request.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalCounterfactualIdentity {
    /// Snapshot id.
    pub snapshot: String,
    /// Temporal graph digest.
    pub graph_digest: String,
    /// Mechanism fit digest.
    pub fit_digest: String,
    /// Unit-history digest (ids, histories, times and observed values).
    pub factual_digest: String,
    /// Plus action history digest (name, times, actions, units).
    pub plus_digest: String,
    /// Minus action history digest.
    pub minus_digest: String,
    /// Digest over every unit's exogenous draw.
    pub exogenous_digest: String,
    /// Overall receipt digest.
    pub receipt_digest: String,
    /// BLAKE3 over the canonical request.
    pub spec_id: String,
}

/// One unit's identifiers and observation times (the values are in the values section).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitMeta {
    /// The unit.
    pub unit: String,
    /// The unit's factual history id.
    pub history: String,
    /// Observation times of the two slices.
    pub times: [u32; 2],
}

/// The CBOR metadata section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalCounterfactualMeta {
    /// Major version.
    pub version: u16,
    /// Feature marker.
    pub feature: String,
    /// Mechanism class of the route.
    pub mechanism_class: String,
    /// Always `point_only`.
    pub inference_claim: String,
    /// The temporal graph.
    pub graph: TemporalGraphWire,
    /// The mechanism fit.
    pub fit: FitWire,
    /// Snapshot id.
    pub snapshot: String,
    /// Units in unit-id order.
    pub units: Vec<UnitMeta>,
    /// The plus action history.
    pub plus: ActionHistoryWire,
    /// The minus action history.
    pub minus: ActionHistoryWire,
    /// The shared-abduction receipt.
    pub receipt: ReceiptWire,
    /// Identity digests.
    pub identity: TemporalCounterfactualIdentity,
    /// Mean final outcome under the plus history.
    pub mean_plus: f64,
    /// Mean final outcome under the minus history.
    pub mean_minus: f64,
    /// Sample mean contrast.
    pub mean_contrast: f64,
}

/// One unit's counterfactual outcomes on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitOutcomeWire {
    /// The unit.
    pub unit: String,
    /// The unit's factual history.
    pub history: String,
    /// The factual final outcome.
    pub factual_outcome: f64,
    /// Final outcome under the plus history.
    pub plus_outcome: f64,
    /// Final outcome under the minus history.
    pub minus_outcome: f64,
}

/// The full, self-describing report handed to host languages.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalCounterfactualReportWire {
    /// Major version.
    pub version: u16,
    /// Feature marker.
    pub feature: String,
    /// Mechanism class.
    pub mechanism_class: String,
    /// Always `point_only`.
    pub inference_claim: String,
    /// Snapshot id.
    pub snapshot: String,
    /// Name of the plus action history.
    pub plus_name: String,
    /// Name of the minus action history.
    pub minus_name: String,
    /// Per-unit outcomes, sorted by unit id.
    pub units: Vec<UnitOutcomeWire>,
    /// Mean final outcome under the plus history.
    pub mean_plus: f64,
    /// Mean final outcome under the minus history.
    pub mean_minus: f64,
    /// Sample mean contrast.
    pub mean_contrast: f64,
    /// The shared-abduction receipt.
    pub receipt: ReceiptWire,
    /// Identity digests.
    pub identity: TemporalCounterfactualIdentity,
}

fn node_of(name: &str) -> Result<TemporalNode, TemporalCounterfactualArtifactError> {
    TemporalNode::ALL.iter().copied().find(|node| node.name() == name).ok_or_else(|| {
        invalid(antecedent_core::reason_details::temporal_counterfactual::INVALID_GRAPH, name)
    })
}

fn spec_of(
    request: &TemporalCounterfactualRequestWire,
) -> Result<TemporalCounterfactualSpec, TemporalCounterfactualArtifactError> {
    type Checked<T> = Result<T, TemporalCounterfactualArtifactError>;
    let edges = request
        .graph
        .edges
        .iter()
        .map(|(p, c)| -> Checked<(TemporalNode, TemporalNode)> { Ok((node_of(p)?, node_of(c)?)) })
        .collect::<Checked<Vec<_>>>()?;
    let mechanisms = request
        .fit
        .mechanisms
        .iter()
        .map(|m| -> Checked<NodeMechanism> {
            Ok(NodeMechanism {
                node: node_of(&m.node)?,
                intercept: m.intercept,
                parent_coefficients: m
                    .parent_coefficients
                    .iter()
                    .map(|(p, c)| -> Checked<(TemporalNode, f64)> { Ok((node_of(p)?, *c)) })
                    .collect::<Checked<Vec<_>>>()?,
                noise_halfwidth: m.noise_halfwidth,
            })
        })
        .collect::<Checked<Vec<_>>>()?;
    let world = |w: &ActionHistoryWire| NamedActionHistory {
        name: w.name.clone(),
        times: w.times,
        actions: w.actions,
        units: w.units.iter().map(UnitId::new).collect(),
    };
    Ok(TemporalCounterfactualSpec {
        graph: TemporalGraph {
            horizon: usize::try_from(request.graph.horizon).unwrap_or(usize::MAX),
            edges,
            latent_confounding: request.graph.latent_confounding,
        },
        fit: TemporalMechanismFit { fit_id: request.fit.fit_id.clone(), mechanisms },
        snapshot: SnapshotId::new(request.snapshot.as_str()),
        factual: request
            .factual
            .iter()
            .map(|f| FactualUnitHistory {
                unit: UnitId::new(f.unit.as_str()),
                history: HistoryId::new(f.history.as_str()),
                times: f.times,
                values: f.values,
            })
            .collect(),
        plus: world(&request.plus),
        minus: world(&request.minus),
    })
}

/// One mechanism as it is written: node, intercept, parent coefficients and noise half-width.
type MechanismRow<'a> = (&'a str, TotalReal, Vec<(&'a str, TotalReal)>, Option<TotalReal>);

/// The mechanisms as written rows, in the canonical multiset order of their whole content, so
/// a repeated node is ordered by what is written and never by its position.
fn mechanism_rows(mechanisms: &[MechanismWire]) -> Vec<MechanismRow<'_>> {
    canonical_order::multiset(
        mechanisms
            .iter()
            .map(|m| {
                let coefficients = canonical_order::multiset(
                    m.parent_coefficients
                        .iter()
                        .map(|(p, v)| (p.as_str(), TotalReal(*v)))
                        .collect(),
                );
                (
                    m.node.as_str(),
                    TotalReal(m.intercept),
                    coefficients,
                    m.noise_halfwidth.map(TotalReal),
                )
            })
            .collect(),
    )
}

/// The factual units in the canonical multiset order of their whole content (unit first), so a
/// unit listed twice is ordered by what is written and never by its position.
fn ordered_factual(units: Vec<FactualUnitWire>) -> Vec<FactualUnitWire> {
    canonical_order::multiset(
        units
            .into_iter()
            .map(|f| (f.unit, f.history, f.times, f.values.map(TotalReal)))
            .collect::<Vec<_>>(),
    )
    .into_iter()
    .map(|(unit, history, times, values)| FactualUnitWire {
        unit,
        history,
        times,
        values: values.map(|v| v.0),
    })
    .collect()
}

/// The request identity (scheme v2): every list is written with its length, so no two
/// requests share a stream by moving an element across a list boundary. The v1 scheme
/// ([`spec_id_v1`]) wrote the edge, coefficient and world-unit lists without lengths.
fn spec_id(request: &TemporalCounterfactualRequestWire) -> String {
    let mut c = CanonicalWriter::new("temporal_counterfactual_v2.spec");
    c.text(&request.snapshot);
    c.word(u64::from(request.graph.horizon));
    c.word(u64::from(request.graph.latent_confounding));
    // Repeats stay visible in every list: the evaluator refuses a repeated edge, node, parent
    // or unit, so none reaches a sealed identity.
    c.sorted_multiset(request.graph.edges.clone(), |c, (p, ch)| {
        c.text(p);
        c.text(ch);
    });
    c.text(&request.fit.fit_id);
    c.sorted_multiset(
        mechanism_rows(&request.fit.mechanisms),
        |c, (node, intercept, coefficients, noise_halfwidth)| {
            c.text(node);
            c.real(intercept.0);
            c.sorted_multiset(coefficients.clone(), |c, (parent, value)| {
                c.text(parent);
                c.real(value.0);
            });
            c.opt_real(noise_halfwidth.map(|h| h.0));
        },
    );
    let factual = ordered_factual(request.factual.clone());
    c.ordered_items(&factual, |c, f| {
        c.text(&f.unit);
        c.text(&f.history);
        c.word(u64::from(f.times[0]));
        c.word(u64::from(f.times[1]));
        // Five values: the length is fixed by the array type.
        c.ordered_items_uncounted(&f.values, |c, v| {
            c.real(*v);
        });
    });
    for w in [&request.plus, &request.minus] {
        c.text(&w.name);
        c.word(u64::from(w.times[0]));
        c.word(u64::from(w.times[1]));
        c.real(w.actions[0]);
        c.real(w.actions[1]);
        c.text_multiset(&w.units);
    }
    c.finish_hex()
}

/// The request identity of earlier releases, kept to verify artifacts sealed under it.
fn spec_id_v1(request: &TemporalCounterfactualRequestWire) -> String {
    let mut c = CanonicalWriter::new("temporal_counterfactual_v1.spec");
    c.text(&request.snapshot);
    c.word(u64::from(request.graph.horizon));
    c.word(u64::from(request.graph.latent_confounding));
    for (p, ch) in &canonical_order::multiset(request.graph.edges.clone()) {
        c.text(p);
        c.text(ch);
    }
    c.text(&request.fit.fit_id);
    for (node, intercept, coefficients, noise_halfwidth) in
        &canonical_order::multiset(mechanism_rows(&request.fit.mechanisms))
    {
        c.text(node);
        c.real(intercept.0);
        for (parent, value) in coefficients {
            c.text(parent);
            c.real(value.0);
        }
        match noise_halfwidth {
            Some(h) => {
                c.word(1);
                c.real(h.0);
            }
            None => {
                c.word(0);
            }
        }
    }
    let factual = ordered_factual(request.factual.clone());
    c.ordered_items(&factual, |c, f| {
        c.text(&f.unit);
        c.text(&f.history);
        c.word(u64::from(f.times[0]));
        c.word(u64::from(f.times[1]));
        for v in f.values {
            c.real(v);
        }
    });
    for w in [&request.plus, &request.minus] {
        c.text(&w.name);
        c.word(u64::from(w.times[0]));
        c.word(u64::from(w.times[1]));
        c.real(w.actions[0]);
        c.real(w.actions[1]);
        for u in &canonical_order::multiset(w.units.clone()) {
            c.text(u);
        }
    }
    c.finish_hex()
}

fn identity_of(
    request: &TemporalCounterfactualRequestWire,
    receipt: &SharedAbductionReceipt,
) -> TemporalCounterfactualIdentity {
    TemporalCounterfactualIdentity {
        snapshot: receipt.snapshot.as_str().to_owned(),
        graph_digest: receipt.graph_digest.clone(),
        fit_digest: receipt.fit_digest.clone(),
        factual_digest: receipt.factual_digest.clone(),
        plus_digest: receipt.plus_digest.clone(),
        minus_digest: receipt.minus_digest.clone(),
        exogenous_digest: receipt.exogenous_digest.clone(),
        receipt_digest: receipt.digest.clone(),
        spec_id: spec_id(request),
    }
}

/// The first identity field that differs, in the order the contract names them.
///
/// `legacy_spec_id` is the request's v1 identity ([`spec_id_v1`]); a stored identity carrying
/// it is accepted, so artifacts sealed before the v2 request identity still verify.
fn identity_diff(
    stored: &TemporalCounterfactualIdentity,
    other: &TemporalCounterfactualIdentity,
    legacy_spec_id: &str,
) -> Option<&'static str> {
    if stored.snapshot != other.snapshot {
        Some("snapshot")
    } else if stored.graph_digest != other.graph_digest {
        Some("graph")
    } else if stored.fit_digest != other.fit_digest {
        Some("mechanism_fit")
    } else if stored.factual_digest != other.factual_digest {
        Some("unit_history")
    } else if stored.plus_digest != other.plus_digest || stored.minus_digest != other.minus_digest {
        Some("action_history")
    } else if stored.exogenous_digest != other.exogenous_digest {
        Some("shared_abduction")
    } else if stored.receipt_digest != other.receipt_digest {
        Some("receipt")
    } else if stored.spec_id != other.spec_id && stored.spec_id != legacy_spec_id {
        Some("request")
    } else {
        None
    }
}

fn values_of(
    request: &TemporalCounterfactualRequestWire,
    result: &TemporalCounterfactualResult,
) -> Vec<u8> {
    request
        .factual
        .iter()
        .zip(&result.units)
        .map(|(factual, outcome)| {
            let [a, b, c, d, e] = factual.values;
            [a, b, c, d, e, outcome.plus_outcome, outcome.minus_outcome].map(f64::to_le_bytes)
        })
        .collect::<Vec<_>>()
        .into_flattened()
        .into_flattened()
}

fn reals_of(bytes: &[u8]) -> Vec<f64> {
    crate::artifact_codec::f64s_from_le_bytes(bytes)
}

const _: () = assert!(5 + 2 == REALS_PER_UNIT);

/// One unit's seven words: five factual values, then the plus and minus outcomes.
fn next_unit(reals: &mut &[f64]) -> ([f64; 5], f64, f64) {
    let row = crate::artifact_codec::split_reals(reals, 5);
    let factual = [row[0], row[1], row[2], row[3], row[4]];
    let plus = crate::artifact_codec::split_reals(reals, 1)[0];
    let minus = crate::artifact_codec::split_reals(reals, 1)[0];
    (factual, plus, minus)
}

/// Encode a metadata section and a values section as a checksummed container.
///
/// Hidden: the producer path is [`TemporalCounterfactualArtifact::to_bytes`]; tests use this
/// to build deliberately inconsistent or resealed artifacts.
///
/// # Errors
/// An empty id, an encoding failure or an oversized payload.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub fn encode_parts(
    meta: &TemporalCounterfactualMeta,
    values: &[u8],
    artifact_id: &str,
) -> Result<Vec<u8>, TemporalCounterfactualArtifactError> {
    encode_parts_impl(meta, values, artifact_id)
}

fn encode_parts_impl(
    meta: &TemporalCounterfactualMeta,
    values: &[u8],
    artifact_id: &str,
) -> Result<Vec<u8>, TemporalCounterfactualArtifactError> {
    crate::artifact_codec::encode_sectioned(
        &crate::ArtifactContainer {
            kind: ARTIFACT_KIND,
            note: "temporal_counterfactual_shared_abduction_point_only",
            max_bytes: None,
            artifact_id,
            library_version: env!("CARGO_PKG_VERSION"),
        },
        META_SECTION,
        meta,
        &[crate::OutSection {
            id: VALUES_SECTION,
            content_type: crate::CONTENT_BYTES,
            bytes: values,
        }],
    )
}

/// Decode the two sections of a container, refusing another version before the metadata is
/// interpreted.
///
/// Hidden: see [`encode_parts`].
///
/// # Errors
/// Oversized, truncated, corrupt, differently laid out or other-version artifacts.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub fn decode_parts(
    bytes: &[u8],
) -> Result<(TemporalCounterfactualMeta, Vec<u8>), TemporalCounterfactualArtifactError> {
    decode_parts_impl(bytes, crate::artifact_admission::artifact_byte_ceiling_ambient())
}

fn decode_parts_impl(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<(TemporalCounterfactualMeta, Vec<u8>), TemporalCounterfactualArtifactError> {
    let (meta, parts) = crate::artifact_codec::decode_sectioned::<
        TemporalCounterfactualArtifactError,
        TemporalCounterfactualMeta,
    >(
        ARTIFACT_KIND,
        max_bytes,
        META_SECTION,
        &[VALUES_SECTION],
        TEMPORAL_COUNTERFACTUAL_ARTIFACT_VERSION,
        bytes,
    )?;
    let Ok([payload]) = <[Vec<u8>; 1]>::try_from(parts) else {
        return Err(TemporalCounterfactualArtifactError::Malformed(
            "unsupported container layout".into(),
        ));
    };
    Ok((meta, payload))
}

fn request_of(
    meta: &TemporalCounterfactualMeta,
    values: &[u8],
) -> Result<TemporalCounterfactualRequestWire, TemporalCounterfactualArtifactError> {
    // The unit count is bounded by the bytes of the metadata the reader's byte ceiling admitted;
    // the arithmetic saturates so an inconsistent count is a length mismatch, never an overflow.
    let n = meta.units.len();
    if Some(values.len()) != n.checked_mul(REALS_PER_UNIT * 8) {
        return Err(TemporalCounterfactualArtifactError::Malformed("values section length".into()));
    }
    let reals = reals_of(values);
    let mut rest = reals.as_slice();
    let factual = meta
        .units
        .iter()
        .map(|u| {
            let (values, _plus, _minus) = next_unit(&mut rest);
            FactualUnitWire {
                unit: u.unit.clone(),
                history: u.history.clone(),
                times: u.times,
                values,
            }
        })
        .collect();
    Ok(TemporalCounterfactualRequestWire {
        graph: meta.graph.clone(),
        fit: meta.fit.clone(),
        snapshot: meta.snapshot.clone(),
        factual,
        plus: meta.plus.clone(),
        minus: meta.minus.clone(),
    })
}

/// A produced or consumed temporal counterfactual artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalCounterfactualArtifact {
    meta: TemporalCounterfactualMeta,
    request: TemporalCounterfactualRequestWire,
    result: TemporalCounterfactualResult,
}

impl TemporalCounterfactualArtifact {
    /// Evaluate `request` with the core evaluator and seal the answer with its receipt.
    ///
    /// The request is canonicalized to unit-id order.
    ///
    /// # Errors
    /// The core evaluator's refusals (`temporal_counterfactual.unpaired_histories`,
    /// `.time_misaligned`, `.refuting_history`, `execution_resource_limit` with
    /// `.execution_budget_exceeded`, ...) and cancellation. The number of units has no fixed limit: the
    /// execution context's work and memory limits govern it.
    pub fn seal(
        request: &TemporalCounterfactualRequestWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, TemporalCounterfactualArtifactError> {
        let mut request = request.clone();
        request.factual = ordered_factual(request.factual);
        let spec = spec_of(&request)?;
        let result = evaluate_temporal_counterfactual(&spec, ctx).map_err(from_core)?;
        let meta = TemporalCounterfactualMeta {
            version: TEMPORAL_COUNTERFACTUAL_ARTIFACT_VERSION,
            feature: TEMPORAL_COUNTERFACTUAL_ARTIFACT_FEATURE.to_owned(),
            mechanism_class: MECHANISM_CLASS.to_owned(),
            inference_claim: TEMPORAL_COUNTERFACTUAL_INFERENCE_CLAIM.to_owned(),
            graph: request.graph.clone(),
            fit: request.fit.clone(),
            snapshot: request.snapshot.clone(),
            units: request
                .factual
                .iter()
                .map(|f| UnitMeta {
                    unit: f.unit.clone(),
                    history: f.history.clone(),
                    times: f.times,
                })
                .collect(),
            plus: request.plus.clone(),
            minus: request.minus.clone(),
            receipt: ReceiptWire::from_receipt(&result.receipt)?,
            identity: identity_of(&request, &result.receipt),
            mean_plus: result.mean_plus,
            mean_minus: result.mean_minus,
            mean_contrast: result.mean_contrast,
        };
        Ok(Self { meta, request, result })
    }

    /// The metadata section.
    #[must_use]
    pub fn meta(&self) -> &TemporalCounterfactualMeta {
        &self.meta
    }

    /// The canonical (unit-id ordered) request.
    #[must_use]
    pub fn request(&self) -> &TemporalCounterfactualRequestWire {
        &self.request
    }

    /// The core result.
    #[must_use]
    pub fn result(&self) -> &TemporalCounterfactualResult {
        &self.result
    }

    /// The identity digests.
    #[must_use]
    pub fn identity(&self) -> &TemporalCounterfactualIdentity {
        &self.meta.identity
    }

    /// The self-describing report for host languages.
    #[must_use]
    pub fn report(&self) -> TemporalCounterfactualReportWire {
        TemporalCounterfactualReportWire {
            version: self.meta.version,
            feature: self.meta.feature.clone(),
            mechanism_class: self.meta.mechanism_class.clone(),
            inference_claim: self.meta.inference_claim.clone(),
            snapshot: self.meta.snapshot.clone(),
            plus_name: self.meta.plus.name.clone(),
            minus_name: self.meta.minus.name.clone(),
            units: self
                .result
                .units
                .iter()
                .map(|u| UnitOutcomeWire {
                    unit: u.unit.as_str().to_owned(),
                    history: u.history.as_str().to_owned(),
                    factual_outcome: u.factual_outcome,
                    plus_outcome: u.plus_outcome,
                    minus_outcome: u.minus_outcome,
                })
                .collect(),
            mean_plus: self.meta.mean_plus,
            mean_minus: self.meta.mean_minus,
            mean_contrast: self.meta.mean_contrast,
            receipt: self.meta.receipt.clone(),
            identity: self.meta.identity.clone(),
        }
    }

    /// Serialize through the checksummed sectioned container.
    ///
    /// # Errors
    /// An empty id or an encoding failure.
    pub fn to_bytes(
        &self,
        artifact_id: &str,
    ) -> Result<Vec<u8>, TemporalCounterfactualArtifactError> {
        encode_parts_impl(&self.meta, &values_of(&self.request, &self.result), artifact_id)
    }

    /// Consume an artifact by recomputing both worlds.
    ///
    /// `expected` is an identity the consumer retained independently; when given, every field
    /// must match it, so a resealed change of action time, unit history, snapshot, mechanism fit
    /// or graph is refused.
    ///
    /// # Errors
    /// Corruption, another major version, unsupported semantics, a changed identity, a stored
    /// outcome or receipt that does not replay, cancellation, or a core refusal.
    ///
    /// The byte ceiling is the ambient memory limit (the active workflow's, or the untrusted-bytes default outside one); a caller that wants the context's memory limit
    /// as the ceiling reads through [`Self::from_bytes_in`].
    pub fn from_bytes(
        bytes: &[u8],
        expected: Option<&TemporalCounterfactualIdentity>,
        ctx: &ExecutionContext,
    ) -> Result<Self, TemporalCounterfactualArtifactError> {
        Self::from_bytes_within(
            bytes,
            expected,
            ctx,
            crate::artifact_admission::artifact_byte_ceiling_ambient(),
        )
    }

    /// [`Self::from_bytes`] under the context's memory limit: the byte ceiling is the limit
    /// instead of the ambient memory limit, and the bytes are admitted against it for the decode.
    ///
    /// # Errors
    /// As [`Self::from_bytes`]; `LimitsExceeded` when the context's memory limit cannot hold the
    /// bytes, and `Cancelled` when the context is cancelled.
    pub fn from_bytes_in(
        bytes: &[u8],
        expected: Option<&TemporalCounterfactualIdentity>,
        ctx: &ExecutionContext,
    ) -> Result<Self, TemporalCounterfactualArtifactError> {
        let _lease =
            crate::artifact_admission::admit_artifact(ctx, bytes).map_err(|error| match error {
                crate::IoError::Admission(
                    antecedent_core::execution::AdmissionError::Cancelled,
                ) => TemporalCounterfactualArtifactError::Cancelled,
                _ => {
                    TemporalCounterfactualArtifactError::LimitsExceeded("execution context memory")
                }
            })?;
        Self::from_bytes_within(
            bytes,
            expected,
            ctx,
            crate::artifact_admission::artifact_byte_ceiling(ctx),
        )
    }

    /// [`Self::from_bytes_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_bytes_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting_in(
        bytes: &[u8],
        expected: Option<&TemporalCounterfactualIdentity>,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
        ctx: &ExecutionContext,
    ) -> Result<Self, TemporalCounterfactualArtifactError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_in(bytes, expected, ctx)
        })
    }

    /// As [`Self::from_bytes`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_expecting(
        bytes: &[u8],
        expected: Option<&TemporalCounterfactualIdentity>,
        ctx: &ExecutionContext,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, TemporalCounterfactualArtifactError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes(bytes, expected, ctx)
        })
    }

    /// [`Self::from_bytes`] under the caller's byte bound instead of the ambient memory limit.
    ///
    /// # Errors
    /// As [`Self::from_bytes`]; a file over `max_bytes` is `LimitsExceeded`.
    pub fn from_bytes_within(
        bytes: &[u8],
        expected: Option<&TemporalCounterfactualIdentity>,
        ctx: &ExecutionContext,
        max_bytes: usize,
    ) -> Result<Self, TemporalCounterfactualArtifactError> {
        let (meta, values) = decode_parts_impl(bytes, max_bytes)?;
        if meta.feature != TEMPORAL_COUNTERFACTUAL_ARTIFACT_FEATURE {
            return Err(TemporalCounterfactualArtifactError::UnsupportedSemantics(
                "feature marker",
            ));
        }
        if meta.mechanism_class != MECHANISM_CLASS {
            return Err(TemporalCounterfactualArtifactError::UnsupportedSemantics(
                "mechanism class",
            ));
        }
        if meta.inference_claim != TEMPORAL_COUNTERFACTUAL_INFERENCE_CLAIM {
            return Err(TemporalCounterfactualArtifactError::UnsupportedSemantics(
                "inference claim",
            ));
        }
        let request = request_of(&meta, &values)?;
        let spec = spec_of(&request)?;
        let result = evaluate_temporal_counterfactual(&spec, ctx).map_err(from_core)?;
        let recomputed = identity_of(&request, &result.receipt);
        let legacy_spec_id = spec_id_v1(&request);
        if let Some(field) = identity_diff(&meta.identity, &recomputed, &legacy_spec_id) {
            return Err(TemporalCounterfactualArtifactError::IdentityMismatch { field });
        }
        if meta.receipt != ReceiptWire::from_receipt(&result.receipt)? {
            return Err(TemporalCounterfactualArtifactError::ResultMismatch(
                "shared-abduction receipt",
            ));
        }
        let stored = reals_of(&values);
        let mut rest = stored.as_slice();
        let outcomes_replay = result.units.iter().all(|unit| {
            let (_factual, plus, minus) = next_unit(&mut rest);
            plus.to_bits() == unit.plus_outcome.to_bits()
                && minus.to_bits() == unit.minus_outcome.to_bits()
        });
        if !outcomes_replay || result.units.len() != meta.units.len() {
            return Err(TemporalCounterfactualArtifactError::ResultMismatch("per-unit outcomes"));
        }
        let means_replay = meta.mean_plus.to_bits() == result.mean_plus.to_bits()
            && meta.mean_minus.to_bits() == result.mean_minus.to_bits()
            && meta.mean_contrast.to_bits() == result.mean_contrast.to_bits();
        if !means_replay {
            return Err(TemporalCounterfactualArtifactError::ResultMismatch("means"));
        }
        if let Some(expected) = expected
            && let Some(field) = identity_diff(expected, &recomputed, &legacy_spec_id)
        {
            return Err(TemporalCounterfactualArtifactError::IdentityMismatch { field });
        }
        Ok(Self { meta, request, result })
    }

    /// As [`Self::from_bytes_within`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes_within`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_within_expecting(
        bytes: &[u8],
        expected: Option<&TemporalCounterfactualIdentity>,
        ctx: &ExecutionContext,
        max_bytes: usize,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, TemporalCounterfactualArtifactError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_within(bytes, expected, ctx, max_bytes)
        })
    }

    /// Why this artifact is not converted to a declared law.
    ///
    /// The result is the factual outcome and the outcome under each named action history for the
    /// same unit, with a receipt that both histories were evaluated at one exogenous draw. The
    /// draw is stored as a digest, and the claim is a point for that fixed population. A declared
    /// law needs the draw values to be a sample, and treating the unit outcomes as that sample
    /// drops the paired histories and the shared-draw receipt the contrast is identified by.
    #[must_use]
    pub const fn declared_law_reason() -> &'static str {
        "a temporal counterfactual seals paired point outcomes under named action histories and \
         a receipt that both histories used one exogenous draw, stored as a digest"
    }
}

/// One selective execution of the fixed-population row: the report an artifact of the same
/// request would carry, with the stage receipts and the work observed by this execution.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectiveTemporalReport {
    /// The self-describing report, bit-identical to the one-shot evaluator's.
    pub report: TemporalCounterfactualReportWire,
    /// Stage identities, how each was obtained (declared, computed or reused) and the work.
    pub execution: TemporalExecution,
}

impl SelectiveTemporalReport {
    /// Why this report is not converted to a declared law.
    ///
    /// The outcomes are the same paired points as [`TemporalCounterfactualArtifact`], and the
    /// execution records which stages reused the abduction. That stage receipt is not a
    /// coordinate of a law.
    #[must_use]
    pub const fn declared_law_reason() -> &'static str {
        "a selective temporal report keeps the paired point outcomes and the stage receipt that \
         says which abduction was reused"
    }
}

/// Execute `request` on a selective executor that retains abductions across calls.
///
/// A request whose graph, mechanism fit, snapshot and factual histories are unchanged reuses the
/// retained abduction and replays only the named action histories; a change of any of those four
/// is a different abduction identity and abduces again. The answer is bit-identical to
/// [`TemporalCounterfactualArtifact::seal`] on the same request.
///
/// # Errors
/// The one-shot evaluator's refusals (including the execution context's work and memory
/// limits on the number of units) and cancellation.
pub fn execute_selective(
    executor: &mut TemporalExecutor,
    request: &TemporalCounterfactualRequestWire,
    ctx: &ExecutionContext,
) -> Result<SelectiveTemporalReport, TemporalCounterfactualArtifactError> {
    let mut request = request.clone();
    request.factual = ordered_factual(request.factual);
    let spec = spec_of(&request)?;
    let execution = executor.execute_kernel(&spec, ctx).map_err(from_core)?;
    let result = &execution.result;
    let report = TemporalCounterfactualReportWire {
        version: TEMPORAL_COUNTERFACTUAL_ARTIFACT_VERSION,
        feature: TEMPORAL_COUNTERFACTUAL_ARTIFACT_FEATURE.to_owned(),
        mechanism_class: MECHANISM_CLASS.to_owned(),
        inference_claim: TEMPORAL_COUNTERFACTUAL_INFERENCE_CLAIM.to_owned(),
        snapshot: request.snapshot.clone(),
        plus_name: request.plus.name.clone(),
        minus_name: request.minus.name.clone(),
        units: result
            .units
            .iter()
            .map(|u| UnitOutcomeWire {
                unit: u.unit.as_str().to_owned(),
                history: u.history.as_str().to_owned(),
                factual_outcome: u.factual_outcome,
                plus_outcome: u.plus_outcome,
                minus_outcome: u.minus_outcome,
            })
            .collect(),
        mean_plus: result.mean_plus,
        mean_minus: result.mean_minus,
        mean_contrast: result.mean_contrast,
        receipt: ReceiptWire::from_receipt(&result.receipt)?,
        identity: identity_of(&request, &result.receipt),
    };
    Ok(SelectiveTemporalReport { report, execution })
}

#[cfg(test)]
mod error_text_tests {
    use super::TemporalCounterfactualArtifactError as Error;

    /// The texts the hand-written enum produced before it shared the generator.
    #[test]
    fn the_variants_keep_their_historical_texts() {
        assert_eq!(
            Error::IdentityMismatch { field: "f" }.to_string(),
            "temporal_counterfactual.artifact_changed: f changed"
        );
        assert_eq!(
            Error::Cancelled.to_string(),
            "cancelled during temporal counterfactual evaluation"
        );
        assert_eq!(
            Error::ResultMismatch("mean").to_string(),
            "stored temporal counterfactual does not replay: mean"
        );
        assert_eq!(super::TEMPORAL_COUNTERFACTUAL_INFERENCE_CLAIM, "point_only");
        assert!(
            super::TemporalCounterfactualArtifact::declared_law_reason().contains("exogenous draw")
        );
        assert!(super::SelectiveTemporalReport::declared_law_reason().contains("stage receipt"));
    }

    #[test]
    fn unit_words_round_trip_keeps_signed_zero_and_nan() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0001);
        let values = [-0.0, 1.0, -1.0, 2.0, nan, -0.0, 3.0, 4.0, 5.0, 6.0, 7.0, nan, 0.0, -0.0];
        let bytes = crate::artifact_codec::f64s_to_le_bytes(&values);
        let direct: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
        assert_eq!(bytes, direct);
        let decoded = super::reals_of(&bytes);
        let mut rest = decoded.as_slice();
        let mut rebuilt = Vec::new();
        for _ in 0..2 {
            let (factual, plus, minus) = super::next_unit(&mut rest);
            rebuilt.extend_from_slice(&factual);
            rebuilt.push(plus);
            rebuilt.push(minus);
        }
        assert!(rest.is_empty());
        let bits = |sample: &[f64]| sample.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&rebuilt), bits(&values));
        assert_eq!(crate::artifact_codec::f64s_to_le_bytes(&rebuilt), bytes);
    }
}

#[cfg(test)]
mod identity_site_tests {
    use super::*;

    fn simulate(noise: [f64; 3], a: [f64; 2]) -> [f64; 5] {
        let l0 = 1.0 + noise[0];
        let l1 = 0.5 + 0.8 * l0 + 1.5 * a[0] + noise[1];
        let y = -1.0 + 0.5 * l0 + 0.7 * a[0] + 2.0 * l1 + 1.2 * a[1] + noise[2];
        [l0, a[0], l1, a[1], y]
    }

    const NOISE: [[f64; 3]; 3] = [[0.3, -0.2, 0.5], [-0.4, 0.6, -0.1], [0.0, 0.1, 0.9]];
    const ACTIONS: [[f64; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];

    fn edges() -> Vec<(String, String)> {
        [
            ("covariate_0", "covariate_1"),
            ("action_0", "covariate_1"),
            ("covariate_0", "outcome"),
            ("action_0", "outcome"),
            ("covariate_1", "outcome"),
            ("action_1", "outcome"),
        ]
        .iter()
        .map(|(p, c)| ((*p).to_owned(), (*c).to_owned()))
        .collect()
    }

    fn mechanism(node: &str, intercept: f64, parents: &[(&str, f64)]) -> MechanismWire {
        MechanismWire {
            node: node.into(),
            intercept,
            parent_coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
            noise_halfwidth: None,
        }
    }

    fn factual(index: usize) -> FactualUnitWire {
        FactualUnitWire {
            unit: format!("unit-{index}"),
            history: format!("hist-{index}"),
            times: [0, 1],
            values: simulate(NOISE[index], ACTIONS[index]),
        }
    }

    fn request() -> TemporalCounterfactualRequestWire {
        let units: Vec<String> = (0..3).map(|i| format!("unit-{i}")).collect();
        TemporalCounterfactualRequestWire {
            graph: TemporalGraphWire { horizon: 2, edges: edges(), latent_confounding: false },
            fit: FitWire {
                fit_id: "fit-known-coefficients".into(),
                mechanisms: vec![
                    mechanism("covariate_0", 1.0, &[]),
                    mechanism("covariate_1", 0.5, &[("covariate_0", 0.8), ("action_0", 1.5)]),
                    mechanism(
                        "outcome",
                        -1.0,
                        &[
                            ("covariate_0", 0.5),
                            ("action_0", 0.7),
                            ("covariate_1", 2.0),
                            ("action_1", 1.2),
                        ],
                    ),
                ],
            },
            snapshot: "snapshot-1".into(),
            factual: (0..3).map(factual).collect(),
            plus: ActionHistoryWire {
                name: "always_treat".into(),
                times: [0, 1],
                actions: [1.0, 1.0],
                units: units.clone(),
            },
            minus: ActionHistoryWire {
                name: "never_treat".into(),
                times: [0, 1],
                actions: [0.0, 0.0],
                units,
            },
        }
    }

    /// No count is fixed by the format: an artifact above the former unit ceiling round-trips
    /// under the default context, is refused when the context's byte ceiling is below its size,
    /// and its units' work is refused by a small work limit.
    #[test]
    fn an_artifact_above_the_former_unit_ceiling_is_bounded_only_by_the_context() {
        let n = 100_001;
        let mut big = request();
        big.factual = (0..n)
            .map(|i| FactualUnitWire {
                unit: format!("unit-{i}"),
                history: format!("hist-{i}"),
                times: [0, 1],
                values: simulate(NOISE[i % 3], ACTIONS[i % 3]),
            })
            .collect();
        let units: Vec<String> = (0..n).map(|i| format!("unit-{i}")).collect();
        big.plus.units = units.clone();
        big.minus.units = units;
        let ctx = ExecutionContext::for_tests(7);
        let bytes = TemporalCounterfactualArtifact::seal(&big, &ctx)
            .and_then(|artifact| artifact.to_bytes("large"))
            .expect("the artifact is sealed and exported without a fixed ceiling");
        let read = TemporalCounterfactualArtifact::from_bytes_in(&bytes, None, &ctx)
            .expect("the default context reads it back");
        assert_eq!(read.result().units.len(), n);
        let small = ExecutionContext::for_tests(7)
            .with_memory_limit(Some(u64::try_from(bytes.len() / 2).unwrap_or(u64::MAX)));
        assert!(TemporalCounterfactualArtifact::from_bytes_in(&bytes, None, &small).is_err());
        assert!(
            TemporalCounterfactualArtifact::seal(&big, &ctx.with_composition_work_limit(1000))
                .is_err()
        );
    }

    fn sealed(
        request: &TemporalCounterfactualRequestWire,
    ) -> Option<TemporalCounterfactualIdentity> {
        TemporalCounterfactualArtifact::seal(request, &ExecutionContext::for_tests(7))
            .ok()
            .map(|artifact| artifact.identity().clone())
    }

    /// Site `io_core.temporal_counterfactual_artifact.TemporalCounterfactualArtifact.seal`:
    /// the factual histories are a set of units (a repeated unit is refused by the evaluator).
    #[test]
    fn site_temporal_seal_factual_units_are_a_set() {
        let units: Vec<FactualUnitWire> = (0..3).map(factual).collect();
        crate::identity_site_laws::set_laws_restricted(&units, |items| {
            let mut request = request();
            request.factual = items.to_vec();
            sealed(&request)
        });
        let mut changed = request();
        changed.factual[0].history = "other-history".into();
        assert_ne!(
            sealed(&request()).unwrap().factual_digest,
            sealed(&changed).unwrap().factual_digest
        );
    }

    /// Site `io_core.temporal_counterfactual_artifact.spec_id`: graph edges and world units are
    /// sets (repeats are refused by the evaluator), and the v2 request identity frames every
    /// list, where v1 let an edge move across the edge-list boundary into the fit id.
    #[test]
    fn site_temporal_spec_id_sets_and_framing() {
        let all_edges = edges();
        let base_identity = sealed(&request()).unwrap().spec_id;
        // Six edges exceed the pairwise comparison bound; still check every
        // ordering of the whole graph, including crossings between the groups.
        for ordering in crate::identity_site_laws::permutations(&all_edges) {
            let mut varied = request();
            varied.graph.edges = ordering;
            assert_eq!(sealed(&varied).unwrap().spec_id, base_identity);
        }
        for (start, end) in [(0, 3), (3, 6)] {
            crate::identity_site_laws::set_laws_restricted(&all_edges[start..end], |items| {
                let mut request = request();
                request.graph.edges = all_edges[..start]
                    .iter()
                    .cloned()
                    .chain(items.iter().cloned())
                    .chain(all_edges[end..].iter().cloned())
                    .collect();
                sealed(&request).map(|identity| identity.spec_id)
            });
        }
        let units: Vec<String> = (0..3).map(|i| format!("unit-{i}")).collect();
        crate::identity_site_laws::set_laws_restricted(&units, |items| {
            let mut request = request();
            request.plus.units = items.to_vec();
            sealed(&request).map(|identity| identity.spec_id)
        });
        // A world-unit change is valid when the referenced factual unit and both
        // action histories are updated together.
        let mut added = request();
        let mut new_unit = factual(0);
        new_unit.unit = "unit-3".into();
        new_unit.history = "hist-3".into();
        added.factual.push(new_unit);
        added.plus.units.push("unit-3".into());
        added.minus.units.push("unit-3".into());
        assert_ne!(sealed(&request()).unwrap().spec_id, sealed(&added).unwrap().spec_id);
        // v1 wrote the edge, coefficient and world-unit lists with no length, so where one
        // list ends was not in the stream; v2 writes every length.
        let base = request();
        let mut fewer = base.clone();
        fewer.graph.edges.pop();
        assert_ne!(spec_id(&base), spec_id(&fewer));
        assert_ne!(spec_id(&base), spec_id_v1(&base), "v2 is a new identity scheme");
        // A stored v1 identity still verifies.
        let identity = sealed(&base).unwrap();
        let mut legacy = identity.clone();
        legacy.spec_id = spec_id_v1(&base);
        assert_eq!(identity_diff(&legacy, &identity, &spec_id_v1(&base)), None);
        assert_eq!(identity_diff(&legacy, &identity, "other"), Some("request"));
    }

    /// Site `io_core.temporal_counterfactual_artifact.execute_selective`: the selective
    /// executor reads the factual histories as a set of units.
    #[test]
    fn site_temporal_execute_selective_factual_units_are_a_set() {
        let units: Vec<FactualUnitWire> = (0..3).map(factual).collect();
        crate::identity_site_laws::set_laws_restricted(&units, |items| {
            let mut request = request();
            request.factual = items.to_vec();
            let mut executor = TemporalExecutor::new();
            execute_selective(&mut executor, &request, &ExecutionContext::for_tests(7))
                .ok()
                .map(|selective| selective.report.identity)
        });
        let mut changed = request();
        changed.factual[0].history = "other-history".into();
        let identity = |request: &TemporalCounterfactualRequestWire| {
            execute_selective(
                &mut TemporalExecutor::new(),
                request,
                &ExecutionContext::for_tests(7),
            )
            .unwrap()
            .report
            .identity
            .factual_digest
        };
        assert_ne!(identity(&request()), identity(&changed));
    }

    /// A node or unit listed twice (the evaluator refuses both) is ordered by what is written,
    /// so no listing order of tied items reaches either request identity.
    #[test]
    fn tied_mechanisms_and_units_have_one_request_identity() {
        use crate::identity_site_laws::permutations;
        let mut tied_mechanisms = request().fit.mechanisms;
        tied_mechanisms.push(mechanism("outcome", -2.0, &[("covariate_0", 0.1)]));
        let mut other = factual(0);
        other.history = "hist-other".into();
        let mut tied_units = request().factual;
        tied_units.push(other);
        let identities = |mechanisms: &[MechanismWire], units: &[FactualUnitWire]| {
            let mut tied = request();
            tied.fit.mechanisms = mechanisms.to_vec();
            tied.factual = units.to_vec();
            (spec_id(&tied), spec_id_v1(&tied))
        };
        let reference = identities(&tied_mechanisms, &tied_units);
        for mechanisms in permutations(&tied_mechanisms) {
            for units in permutations(&tied_units) {
                assert_eq!(identities(&mechanisms, &units), reference);
            }
        }
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn temporal_counterfactual_artifact_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // TemporalCounterfactualArtifact::from_bytes_expecting
        assert_eq!(
            format!(
                "{:?}",
                TemporalCounterfactualArtifact::from_bytes_expecting(bytes, None, &ctx, &retained)
                    .err()
            ),
            format!("{:?}", TemporalCounterfactualArtifact::from_bytes(bytes, None, &ctx).err()),
        );
        let refused = format!(
            "{:?}",
            TemporalCounterfactualArtifact::from_bytes_expecting(bytes, None, &ctx, &other).err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // TemporalCounterfactualArtifact::from_bytes_within_expecting
        assert_eq!(
            format!(
                "{:?}",
                TemporalCounterfactualArtifact::from_bytes_within_expecting(
                    bytes,
                    None,
                    &ctx,
                    1 << 20,
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                TemporalCounterfactualArtifact::from_bytes_within(bytes, None, &ctx, 1 << 20).err()
            ),
        );
        let refused = format!(
            "{:?}",
            TemporalCounterfactualArtifact::from_bytes_within_expecting(
                bytes,
                None,
                &ctx,
                1 << 20,
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn temporal_counterfactual_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes()
     {
        let bytes: &[u8] = b"not an artifact";
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let _retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let refused =
            TemporalCounterfactualArtifact::from_bytes_expecting_in(bytes, None, &other, &ctx)
                .err()
                .map(|error| format!("{error:?}"));
        let refused = refused.expect("other bytes are refused");
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}

#[cfg(test)]
mod memory_limit_tests {
    use super::*;

    #[test]
    fn a_small_memory_limit_refuses_an_oversized_artifact() {
        let ctx = ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        assert!(TemporalCounterfactualArtifact::from_bytes_in(&[0_u8; 4096], None, &ctx).is_err());
    }
}
