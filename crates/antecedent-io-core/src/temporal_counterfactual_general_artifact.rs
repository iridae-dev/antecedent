//! Fixed-population temporal counterfactual artifact for any horizon and any number of worlds
//! (`temporal_counterfactual_general_v1`).
//!
//! The two-slice, two-world artifact of [`crate::temporal_counterfactual_artifact`] keeps its
//! stable layout. This artifact carries the same answer for the general executor
//! ([`antecedent_counterfactual::temporal_cross_world::general`]): one factual trajectory of
//! `2 * horizon + 1` nodes per unit, any number of named action histories, and a receipt with
//! one digest per history.
//!
//! * `temporal_counterfactual_general_meta` (CBOR): version, feature marker, mechanism class,
//!   the point-only claim, snapshot, horizon, mechanism fit, unit and history ids with their
//!   observation times, every named action history, the receipt, the identity digests and the
//!   stored world means;
//! * `temporal_counterfactual_general_values` (little-endian `f64`): for each unit in unit-id
//!   order, its `2 * horizon + 1` factual values and then its final outcome under each world.
//!
//! A consumer trusts none of the stored outcomes: it rebuilds the request, replays every world
//! with the general evaluator and refuses unless every per-unit outcome, every mean and the whole
//! receipt are bit-identical. The size of a request is bounded by the evaluator's work budget and
//! the container's byte budget, not by a count of slices or worlds.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::canonical_order::{self, TotalReal};
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_counterfactual::temporal_cross_world::general::{
    GeneralAbductionReceipt, GeneralActionHistory, GeneralFactualHistory, GeneralMechanismFit,
    GeneralNodeMechanism, GeneralTemporalResult, GeneralTemporalSpec,
    evaluate_general_temporal_counterfactual, node_count,
};
use antecedent_counterfactual::temporal_cross_world::{
    HistoryId, MECHANISM_CLASS, SnapshotId, TemporalCounterfactualError, UnitId,
};
use serde::{Deserialize, Serialize};

use crate::temporal_counterfactual_artifact::{
    RefusalWire, TemporalCounterfactualRefusalWire, UnitDrawWire, WitnessWire,
};

/// The artifact major version this reader writes and accepts.
pub const GENERAL_TEMPORAL_COUNTERFACTUAL_ARTIFACT_VERSION: u16 = 1;
/// The feature marker of the accepted format.
pub const GENERAL_TEMPORAL_COUNTERFACTUAL_ARTIFACT_FEATURE: &str =
    "temporal_counterfactual_general_v1";
/// The only claim of this route.
pub const GENERAL_TEMPORAL_COUNTERFACTUAL_INFERENCE_CLAIM: &str = "point_only";
/// The default most bytes an artifact may occupy when it is consumed by the default reader;
/// [`GeneralTemporalCounterfactualArtifact::from_bytes_in`] takes the ceiling from the
/// execution context's memory limit instead. Export applies no fixed ceiling.
#[deprecated(
    since = "3.1.0",
    note = "the default readers are bounded by the ambient memory limit; removed in 4.0"
)]
pub const MAX_GENERAL_TEMPORAL_COUNTERFACTUAL_ARTIFACT_BYTES: usize = 128 * 1024 * 1024;

const ARTIFACT_KIND: &str = crate::artifact_kinds::GENERAL_TEMPORAL_COUNTERFACTUAL;
const META_SECTION: &str = "temporal_counterfactual_general_meta";
const VALUES_SECTION: &str = "temporal_counterfactual_general_values";

crate::sectioned_artifact_enum! {
    /// Why a general temporal counterfactual artifact was refused or could not be produced.
    #[derive(Clone, Debug, PartialEq)]
    GeneralTemporalCounterfactualArtifactError {
        noun: "general temporal counterfactual",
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
                write!(f, "stored general temporal counterfactual does not replay: {what}")
            }
            Self::Cancelled => {
                f.write_str("cancelled during general temporal counterfactual evaluation")
            }
            Self::Refused(wire) => {
                write!(f, "general temporal counterfactual refused: {}", wire.detail)
            }
        }
    }
}

type Error = GeneralTemporalCounterfactualArtifactError;

impl GeneralTemporalCounterfactualArtifactError {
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

fn from_core(error: TemporalCounterfactualError) -> Error {
    match error {
        TemporalCounterfactualError::Cancelled => Error::Cancelled,
        TemporalCounterfactualError::Refused(refused) => {
            Error::Refused(Box::new(TemporalCounterfactualRefusalWire {
                code: refused.refusal.code.to_owned(),
                stage: refused.refusal.stage.to_owned(),
                detail: refused.refusal.detail.clone(),
                offending: refused.refusal.offending.clone(),
                remedy: refused.refusal.remedy.map(str::to_owned),
                witness: refused.witness.as_ref().map(|w| WitnessWire {
                    unit: w.unit.as_ref().map(|u| u.as_str().to_owned()),
                    history: w.history.as_ref().map(|h| h.as_str().to_owned()),
                    world: w.world.clone(),
                    node: w.node.map(|n| n.name().to_owned()),
                    residual: w.residual,
                    bound: w.bound,
                }),
            }))
        }
        other => Error::Malformed(other.to_string()),
    }
}

/// One node's linear additive-noise mechanism on the wire (nodes by index).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralMechanismWire {
    /// Node index it generates (`2 * slice` for a covariate, `2 * horizon` for the outcome).
    pub node: u32,
    /// Intercept.
    pub intercept: f64,
    /// Parent coefficients by node index.
    pub parent_coefficients: Vec<(u32, f64)>,
    /// Optional half-width of the noise support.
    pub noise_halfwidth: Option<f64>,
}

/// The mechanism fit on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralFitWire {
    /// Stable identity of the fit.
    pub fit_id: String,
    /// One mechanism per covariate and the outcome.
    pub mechanisms: Vec<GeneralMechanismWire>,
}

/// One unit's factual trajectory on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralFactualUnitWire {
    /// The unit.
    pub unit: String,
    /// The unit's factual history id.
    pub history: String,
    /// Observation time of each slice.
    pub times: Vec<u32>,
    /// Observed values of all `2 * horizon + 1` nodes, in node order.
    pub values: Vec<f64>,
}

/// A named action history on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralWorldWire {
    /// Name of the history (the world).
    pub name: String,
    /// Time of each slice's action.
    pub times: Vec<u32>,
    /// The action of each slice.
    pub actions: Vec<f64>,
    /// The units the world is evaluated for.
    pub units: Vec<String>,
}

/// A complete general temporal counterfactual request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralTemporalRequestWire {
    /// Number of slices.
    pub horizon: u32,
    /// Whether the graph has latent confounding (refused).
    pub latent_confounding: bool,
    /// The mechanism fit.
    pub fit: GeneralFitWire,
    /// Snapshot the factual histories were read from.
    pub snapshot: String,
    /// Factual histories, one per unit.
    pub factual: Vec<GeneralFactualUnitWire>,
    /// The named action histories.
    pub worlds: Vec<GeneralWorldWire>,
}

/// The shared-abduction receipt on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralReceiptWire {
    /// Snapshot identity.
    pub snapshot: String,
    /// Digest of the horizon and mechanism fit.
    pub fit_digest: String,
    /// Digest of the factual histories.
    pub factual_digest: String,
    /// Digest of each action history, in request order.
    pub world_digests: Vec<String>,
    /// Per-unit exogenous-draw digests, sorted by unit id.
    pub unit_draws: Vec<UnitDrawWire>,
    /// Digest over all unit draws.
    pub exogenous_digest: String,
    /// Number of units.
    pub n_units: u64,
    /// Number of worlds.
    pub n_worlds: u64,
    /// Horizon.
    pub horizon: u64,
    /// Every world read the same draw for every unit.
    pub shared_by_all_worlds: bool,
    /// Overall receipt digest.
    pub digest: String,
}

impl GeneralReceiptWire {
    fn from_receipt(receipt: &GeneralAbductionReceipt) -> Self {
        Self {
            snapshot: receipt.snapshot.as_str().to_owned(),
            fit_digest: receipt.fit_digest.clone(),
            factual_digest: receipt.factual_digest.clone(),
            world_digests: receipt.world_digests.clone(),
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
            n_units: receipt.n_units as u64,
            n_worlds: receipt.n_worlds as u64,
            horizon: receipt.horizon as u64,
            shared_by_all_worlds: receipt.shared_by_all_worlds,
            digest: receipt.digest.clone(),
        }
    }
}

/// Identity digests of one general temporal counterfactual.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralTemporalIdentity {
    /// Snapshot id.
    pub snapshot: String,
    /// Horizon and mechanism fit digest.
    pub fit_digest: String,
    /// Unit-history digest.
    pub factual_digest: String,
    /// Digest of each action history, in request order.
    pub world_digests: Vec<String>,
    /// Digest over every unit's exogenous draw.
    pub exogenous_digest: String,
    /// Overall receipt digest.
    pub receipt_digest: String,
    /// Digest over the canonical request.
    pub spec_id: String,
}

/// One unit's identifiers and observation times (the values are in the values section).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralUnitMeta {
    /// The unit.
    pub unit: String,
    /// The unit's factual history id.
    pub history: String,
    /// Observation time of each slice.
    pub times: Vec<u32>,
}

/// The CBOR metadata section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralTemporalCounterfactualMeta {
    /// Major version.
    pub version: u16,
    /// Feature marker.
    pub feature: String,
    /// Mechanism class of the route.
    pub mechanism_class: String,
    /// Always `point_only`.
    pub inference_claim: String,
    /// Number of slices.
    pub horizon: u32,
    /// Whether the graph declares latent confounding.
    pub latent_confounding: bool,
    /// The mechanism fit.
    pub fit: GeneralFitWire,
    /// Snapshot id.
    pub snapshot: String,
    /// Units in unit-id order.
    pub units: Vec<GeneralUnitMeta>,
    /// The named action histories.
    pub worlds: Vec<GeneralWorldWire>,
    /// The shared-abduction receipt.
    pub receipt: GeneralReceiptWire,
    /// Identity digests.
    pub identity: GeneralTemporalIdentity,
    /// Mean final outcome under each world, in request order.
    pub world_means: Vec<f64>,
}

/// One unit's counterfactual outcomes on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralUnitOutcomeWire {
    /// The unit.
    pub unit: String,
    /// The unit's factual history.
    pub history: String,
    /// The factual final outcome.
    pub factual_outcome: f64,
    /// Final outcome under each world, in request order.
    pub outcomes: Vec<f64>,
}

/// The full, self-describing report handed to host languages.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralTemporalReportWire {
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
    /// Number of slices.
    pub horizon: u32,
    /// World names, in request order.
    pub world_names: Vec<String>,
    /// Per-unit outcomes, sorted by unit id.
    pub units: Vec<GeneralUnitOutcomeWire>,
    /// Mean final outcome under each world.
    pub world_means: Vec<f64>,
    /// The shared-abduction receipt.
    pub receipt: GeneralReceiptWire,
    /// Identity digests.
    pub identity: GeneralTemporalIdentity,
}

fn spec_of(request: &GeneralTemporalRequestWire) -> GeneralTemporalSpec {
    let index = |n: u32| usize::try_from(n).unwrap_or(usize::MAX);
    GeneralTemporalSpec {
        horizon: index(request.horizon),
        latent_confounding: request.latent_confounding,
        fit: GeneralMechanismFit {
            fit_id: request.fit.fit_id.clone(),
            mechanisms: request
                .fit
                .mechanisms
                .iter()
                .map(|m| GeneralNodeMechanism {
                    node: index(m.node),
                    intercept: m.intercept,
                    parent_coefficients: m
                        .parent_coefficients
                        .iter()
                        .map(|&(p, c)| (index(p), c))
                        .collect(),
                    noise_halfwidth: m.noise_halfwidth,
                })
                .collect(),
        },
        snapshot: SnapshotId::new(request.snapshot.as_str()),
        factual: request
            .factual
            .iter()
            .map(|f| GeneralFactualHistory {
                unit: UnitId::new(f.unit.as_str()),
                history: HistoryId::new(f.history.as_str()),
                times: f.times.clone(),
                values: f.values.clone(),
            })
            .collect(),
        worlds: request
            .worlds
            .iter()
            .map(|w| GeneralActionHistory {
                name: w.name.clone(),
                times: w.times.clone(),
                actions: w.actions.clone(),
                units: w.units.iter().map(UnitId::new).collect(),
            })
            .collect(),
    }
}

/// One mechanism as it is written: node, intercept, parent coefficients and noise half-width.
type MechanismRow = (u32, TotalReal, Vec<(u32, TotalReal)>, Option<TotalReal>);

/// The mechanisms as written rows, in the canonical multiset order of their whole content, so
/// a repeated node is ordered by what is written and never by its position.
fn mechanism_rows(mechanisms: &[GeneralMechanismWire]) -> Vec<MechanismRow> {
    canonical_order::multiset(
        mechanisms
            .iter()
            .map(|m| {
                let coefficients = canonical_order::multiset(
                    m.parent_coefficients.iter().map(|&(p, v)| (p, TotalReal(v))).collect(),
                );
                (m.node, TotalReal(m.intercept), coefficients, m.noise_halfwidth.map(TotalReal))
            })
            .collect(),
    )
}

/// The factual units in the canonical multiset order of their whole content (unit first), so a
/// unit listed twice is ordered by what is written and never by its position.
fn ordered_factual(units: Vec<GeneralFactualUnitWire>) -> Vec<GeneralFactualUnitWire> {
    canonical_order::multiset(
        units
            .into_iter()
            .map(|f| {
                (
                    f.unit,
                    f.history,
                    f.times,
                    f.values.into_iter().map(TotalReal).collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>(),
    )
    .into_iter()
    .map(|(unit, history, times, values)| GeneralFactualUnitWire {
        unit,
        history,
        times,
        values: values.into_iter().map(|v| v.0).collect(),
    })
    .collect()
}

fn spec_id(request: &GeneralTemporalRequestWire) -> String {
    let mut c = CanonicalWriter::new("temporal_counterfactual_general_v1.spec");
    c.text(&request.snapshot);
    c.word(u64::from(request.horizon));
    c.word(u64::from(request.latent_confounding));
    c.text(&request.fit.fit_id);
    // Repeats stay visible in every list: compile_fit refuses a repeated node or parent and the
    // evaluator a repeated unit, so none reaches a sealed identity.
    c.sorted_multiset(
        mechanism_rows(&request.fit.mechanisms),
        |c, (node, intercept, coefficients, noise_halfwidth)| {
            c.word(u64::from(*node));
            c.real(intercept.0);
            c.sorted_multiset(coefficients.clone(), |c, (parent, value)| {
                c.word(u64::from(*parent));
                c.real(value.0);
            });
            match noise_halfwidth {
                Some(h) => {
                    c.word(1);
                    c.real(h.0);
                }
                None => {
                    c.word(0);
                }
            }
        },
    );
    let factual = ordered_factual(request.factual.clone());
    c.ordered_items(&factual, |c, f| {
        c.text(&f.unit);
        c.text(&f.history);
        c.word(f.times.len() as u64);
        for &t in &f.times {
            c.word(u64::from(t));
        }
        c.reals(&f.values);
    });
    c.word(request.worlds.len() as u64);
    for w in &request.worlds {
        c.text(&w.name);
        c.word(w.times.len() as u64);
        for &t in &w.times {
            c.word(u64::from(t));
        }
        c.reals(&w.actions);
        c.text_multiset(&w.units);
    }
    c.finish_hex()
}

fn identity_of(
    request: &GeneralTemporalRequestWire,
    receipt: &GeneralAbductionReceipt,
) -> GeneralTemporalIdentity {
    GeneralTemporalIdentity {
        snapshot: receipt.snapshot.as_str().to_owned(),
        fit_digest: receipt.fit_digest.clone(),
        factual_digest: receipt.factual_digest.clone(),
        world_digests: receipt.world_digests.clone(),
        exogenous_digest: receipt.exogenous_digest.clone(),
        receipt_digest: receipt.digest.clone(),
        spec_id: spec_id(request),
    }
}

/// The first identity field that differs, in the order the contract names them.
fn identity_diff(
    stored: &GeneralTemporalIdentity,
    other: &GeneralTemporalIdentity,
) -> Option<&'static str> {
    crate::first_identity_difference!(stored, other, {
        snapshot => "snapshot",
        fit_digest => "mechanism_fit",
        factual_digest => "unit_history",
        world_digests => "action_history",
        exogenous_digest => "shared_abduction",
        receipt_digest => "receipt",
        spec_id => "request",
    })
}

/// Reals stored per unit: the factual nodes, then one outcome per world.
fn reals_per_unit(horizon: u32, n_worlds: usize) -> Option<usize> {
    node_count(usize::try_from(horizon).ok()?).checked_add(n_worlds)
}

fn values_of(request: &GeneralTemporalRequestWire, result: &GeneralTemporalResult) -> Vec<u8> {
    let mut reals = Vec::new();
    for (factual, outcome) in request.factual.iter().zip(&result.units) {
        reals.extend_from_slice(&factual.values);
        reals.extend_from_slice(&outcome.outcomes);
    }
    crate::artifact_codec::f64s_to_le_bytes(&reals)
}

fn encode_parts_impl(
    meta: &GeneralTemporalCounterfactualMeta,
    values: &[u8],
    artifact_id: &str,
) -> Result<Vec<u8>, Error> {
    crate::artifact_codec::encode_sectioned(
        &crate::ArtifactContainer {
            kind: ARTIFACT_KIND,
            note: "temporal_counterfactual_general_shared_abduction_point_only",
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

/// Encode a metadata section and a values section as a checksummed container.
///
/// Hidden: the producer path is [`GeneralTemporalCounterfactualArtifact::to_bytes`]; tests use
/// this to build deliberately inconsistent or resealed artifacts.
///
/// # Errors
/// An empty id, an encoding failure or an oversized payload.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub fn encode_parts(
    meta: &GeneralTemporalCounterfactualMeta,
    values: &[u8],
    artifact_id: &str,
) -> Result<Vec<u8>, GeneralTemporalCounterfactualArtifactError> {
    encode_parts_impl(meta, values, artifact_id)
}

fn decode_parts_impl(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<(GeneralTemporalCounterfactualMeta, Vec<u8>), Error> {
    let (meta, mut parts) = crate::artifact_codec::decode_sectioned::<Error, _>(
        ARTIFACT_KIND,
        max_bytes,
        META_SECTION,
        &[VALUES_SECTION],
        GENERAL_TEMPORAL_COUNTERFACTUAL_ARTIFACT_VERSION,
        bytes,
    )?;
    let payload = parts.remove(0);
    Ok((meta, payload))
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
) -> Result<(GeneralTemporalCounterfactualMeta, Vec<u8>), GeneralTemporalCounterfactualArtifactError>
{
    decode_parts_impl(bytes, crate::artifact_admission::artifact_byte_ceiling_ambient())
}

fn request_of(
    meta: &GeneralTemporalCounterfactualMeta,
    values: &[u8],
) -> Result<GeneralTemporalRequestWire, Error> {
    let per_unit =
        reals_per_unit(meta.horizon, meta.worlds.len()).ok_or(Error::LimitsExceeded("horizon"))?;
    let expected = meta
        .units
        .len()
        .checked_mul(per_unit)
        .and_then(|n| n.checked_mul(8))
        .ok_or(Error::LimitsExceeded("units"))?;
    if values.len() != expected {
        return Err(Error::Malformed("values section length".into()));
    }
    let nodes = per_unit - meta.worlds.len();
    let reals = crate::artifact_codec::f64s_from_le_bytes(values);
    let factual = meta
        .units
        .iter()
        .zip(reals.chunks_exact(per_unit.max(1)))
        .map(|(u, row)| GeneralFactualUnitWire {
            unit: u.unit.clone(),
            history: u.history.clone(),
            times: u.times.clone(),
            values: row[..nodes].to_vec(),
        })
        .collect();
    Ok(GeneralTemporalRequestWire {
        horizon: meta.horizon,
        latent_confounding: meta.latent_confounding,
        fit: meta.fit.clone(),
        snapshot: meta.snapshot.clone(),
        factual,
        worlds: meta.worlds.clone(),
    })
}

/// A produced or consumed general temporal counterfactual artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneralTemporalCounterfactualArtifact {
    meta: GeneralTemporalCounterfactualMeta,
    request: GeneralTemporalRequestWire,
    result: GeneralTemporalResult,
}

impl GeneralTemporalCounterfactualArtifact {
    /// Evaluate `request` with the general evaluator and seal the answer with its receipt.
    ///
    /// The request is canonicalized to unit-id order.
    ///
    /// # Errors
    /// The evaluator's refusals, cancellation and the container's byte budget.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled GeneralTemporalCounterfactual route, which runs this kernel function with the same inputs"
    )]
    pub fn seal(
        request: &GeneralTemporalRequestWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, Error> {
        Self::seal_kernel(request, ctx)
    }

    #[doc(hidden)]
    pub fn seal_kernel(
        request: &GeneralTemporalRequestWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, Error> {
        let mut request = request.clone();
        request.factual = ordered_factual(request.factual);
        let result =
            evaluate_general_temporal_counterfactual(&spec_of(&request), ctx).map_err(from_core)?;
        let meta = GeneralTemporalCounterfactualMeta {
            version: GENERAL_TEMPORAL_COUNTERFACTUAL_ARTIFACT_VERSION,
            feature: GENERAL_TEMPORAL_COUNTERFACTUAL_ARTIFACT_FEATURE.to_owned(),
            mechanism_class: MECHANISM_CLASS.to_owned(),
            inference_claim: GENERAL_TEMPORAL_COUNTERFACTUAL_INFERENCE_CLAIM.to_owned(),
            horizon: request.horizon,
            latent_confounding: request.latent_confounding,
            fit: request.fit.clone(),
            snapshot: request.snapshot.clone(),
            units: request
                .factual
                .iter()
                .map(|f| GeneralUnitMeta {
                    unit: f.unit.clone(),
                    history: f.history.clone(),
                    times: f.times.clone(),
                })
                .collect(),
            worlds: request.worlds.clone(),
            receipt: GeneralReceiptWire::from_receipt(&result.receipt),
            identity: identity_of(&request, &result.receipt),
            world_means: result.world_means.clone(),
        };
        Ok(Self { meta, request, result })
    }

    /// The metadata section.
    #[must_use]
    pub fn meta(&self) -> &GeneralTemporalCounterfactualMeta {
        &self.meta
    }

    /// The canonical (unit-id ordered) request.
    #[must_use]
    pub fn request(&self) -> &GeneralTemporalRequestWire {
        &self.request
    }

    /// The core result.
    #[must_use]
    pub fn result(&self) -> &GeneralTemporalResult {
        &self.result
    }

    /// The identity digests.
    #[must_use]
    pub fn identity(&self) -> &GeneralTemporalIdentity {
        &self.meta.identity
    }

    /// The self-describing report for host languages.
    #[must_use]
    pub fn report(&self) -> GeneralTemporalReportWire {
        GeneralTemporalReportWire {
            version: self.meta.version,
            feature: self.meta.feature.clone(),
            mechanism_class: self.meta.mechanism_class.clone(),
            inference_claim: self.meta.inference_claim.clone(),
            snapshot: self.meta.snapshot.clone(),
            horizon: self.meta.horizon,
            world_names: self.result.world_names.clone(),
            units: self
                .result
                .units
                .iter()
                .map(|u| GeneralUnitOutcomeWire {
                    unit: u.unit.as_str().to_owned(),
                    history: u.history.as_str().to_owned(),
                    factual_outcome: u.factual_outcome,
                    outcomes: u.outcomes.clone(),
                })
                .collect(),
            world_means: self.meta.world_means.clone(),
            receipt: self.meta.receipt.clone(),
            identity: self.meta.identity.clone(),
        }
    }

    /// Serialize through the checksummed sectioned container.
    ///
    /// # Errors
    /// An empty id or an encoding failure.
    pub fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, Error> {
        encode_parts_impl(&self.meta, &values_of(&self.request, &self.result), artifact_id)
    }

    /// Consume an artifact by recomputing every world.
    ///
    /// `expected` is an identity the consumer retained independently; when given, every field
    /// must match it, so a resealed change of action history, unit history, snapshot or
    /// mechanism fit is refused.
    ///
    /// # Errors
    /// Corruption, another major version, unsupported semantics, a changed identity, a stored
    /// outcome or receipt that does not replay, cancellation, or a core refusal.
    ///
    /// The byte ceiling is the ambient memory limit (the active workflow's, or the untrusted-bytes default outside one); a caller that wants the context's memory limit
    /// as the ceiling reads through [`Self::from_bytes_in`].
    pub fn from_bytes(
        bytes: &[u8],
        expected: Option<&GeneralTemporalIdentity>,
        ctx: &ExecutionContext,
    ) -> Result<Self, Error> {
        Self::from_bytes_within_ceiling(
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
        expected: Option<&GeneralTemporalIdentity>,
        ctx: &ExecutionContext,
    ) -> Result<Self, Error> {
        let _lease =
            crate::artifact_admission::admit_artifact(ctx, bytes).map_err(|error| match error {
                crate::IoError::Admission(
                    antecedent_core::execution::AdmissionError::Cancelled,
                ) => Error::Cancelled,
                _ => Error::LimitsExceeded("execution context memory"),
            })?;
        Self::from_bytes_within_ceiling(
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
        expected: Option<&GeneralTemporalIdentity>,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
        ctx: &ExecutionContext,
    ) -> Result<Self, Error> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_in(bytes, expected, ctx)
        })
    }

    fn from_bytes_within_ceiling(
        bytes: &[u8],
        expected: Option<&GeneralTemporalIdentity>,
        ctx: &ExecutionContext,
        max_bytes: usize,
    ) -> Result<Self, Error> {
        let (meta, values) = decode_parts_impl(bytes, max_bytes)?;
        if meta.feature != GENERAL_TEMPORAL_COUNTERFACTUAL_ARTIFACT_FEATURE {
            return Err(Error::UnsupportedSemantics("feature marker"));
        }
        if meta.mechanism_class != MECHANISM_CLASS {
            return Err(Error::UnsupportedSemantics("mechanism class"));
        }
        if meta.inference_claim != GENERAL_TEMPORAL_COUNTERFACTUAL_INFERENCE_CLAIM {
            return Err(Error::UnsupportedSemantics("inference claim"));
        }
        let request = request_of(&meta, &values)?;
        let result =
            evaluate_general_temporal_counterfactual(&spec_of(&request), ctx).map_err(from_core)?;
        let recomputed = identity_of(&request, &result.receipt);
        if let Some(field) = identity_diff(&meta.identity, &recomputed) {
            return Err(Error::IdentityMismatch { field });
        }
        if meta.receipt != GeneralReceiptWire::from_receipt(&result.receipt) {
            return Err(Error::ResultMismatch("shared-abduction receipt"));
        }
        if result.units.len() != meta.units.len() {
            return Err(Error::ResultMismatch("per-unit outcomes"));
        }
        let per_unit = reals_per_unit(meta.horizon, meta.worlds.len())
            .ok_or(Error::LimitsExceeded("horizon"))?;
        let nodes = per_unit - meta.worlds.len();
        let stored = crate::artifact_codec::f64s_from_le_bytes(&values);
        let outcomes_replay =
            stored.chunks_exact(per_unit.max(1)).zip(&result.units).all(|(row, unit)| {
                row[nodes..]
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(unit.outcomes.iter().map(|v| v.to_bits()))
            });
        if !outcomes_replay {
            return Err(Error::ResultMismatch("per-unit outcomes"));
        }
        let means_replay = meta.world_means.len() == result.world_means.len()
            && meta
                .world_means
                .iter()
                .zip(&result.world_means)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if !means_replay {
            return Err(Error::ResultMismatch("means"));
        }
        if let Some(expected) = expected
            && let Some(field) = identity_diff(expected, &recomputed)
        {
            return Err(Error::IdentityMismatch { field });
        }
        Ok(Self { meta, request, result })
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
        expected: Option<&GeneralTemporalIdentity>,
        ctx: &ExecutionContext,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, Error> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes(bytes, expected, ctx)
        })
    }

    /// Why this artifact is not converted to a declared law.
    ///
    /// The result is each unit's factual trajectory and its final outcome under every named
    /// action history, with one exogenous-draw digest shared across those histories, and the mean
    /// under each history. The claim is a point. The horizon, the latent-confounding declaration,
    /// and the named histories are what replay checks. A declared law of the final outcomes drops
    /// the trajectory, the per-history digest, and the pairing of one draw across every history.
    #[must_use]
    pub const fn declared_law_reason() -> &'static str {
        "a general temporal counterfactual seals each unit's trajectory and its point outcome \
         under every named history, with one shared exogenous-draw digest"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(horizon: u32, n_worlds: usize) -> GeneralTemporalRequestWire {
        let nodes = 2 * horizon as usize + 1;
        let mut mechanisms = Vec::new();
        for slice in 0..horizon {
            let node = 2 * slice;
            mechanisms.push(GeneralMechanismWire {
                node,
                intercept: 1.0,
                parent_coefficients: if node == 0 { vec![] } else { vec![(node - 1, 0.5)] },
                noise_halfwidth: None,
            });
        }
        mechanisms.push(GeneralMechanismWire {
            node: 2 * horizon,
            intercept: 0.0,
            parent_coefficients: vec![(2 * horizon - 1, 2.0)],
            noise_halfwidth: None,
        });
        let units: Vec<String> = (0..3).map(|i| format!("u{i}")).collect();
        GeneralTemporalRequestWire {
            horizon,
            latent_confounding: false,
            fit: GeneralFitWire { fit_id: "fit".into(), mechanisms },
            snapshot: "snap".into(),
            factual: units
                .iter()
                .enumerate()
                .map(|(i, u)| GeneralFactualUnitWire {
                    unit: u.clone(),
                    history: format!("h{i}"),
                    times: (0..horizon).collect(),
                    values: (0..nodes).map(|k| ((i + 2) * (k + 1)) as f64 * 0.125).collect(),
                })
                .collect(),
            worlds: (0..n_worlds)
                .map(|w| GeneralWorldWire {
                    name: format!("w{w}"),
                    times: (0..horizon).collect(),
                    actions: (0..horizon).map(|t| ((w + t as usize) % 2) as f64).collect(),
                    units: units.clone(),
                })
                .collect(),
        }
    }

    #[test]
    fn a_long_horizon_with_many_worlds_seals_and_replays_bit_for_bit() {
        let ctx = ExecutionContext::for_tests(1);
        let sealed =
            GeneralTemporalCounterfactualArtifact::seal_kernel(&request(6, 5), &ctx).unwrap();
        assert_eq!(sealed.result().world_means.len(), 5);
        let bytes = sealed.to_bytes("general").unwrap();
        let consumed = GeneralTemporalCounterfactualArtifact::from_bytes(
            &bytes,
            Some(sealed.identity()),
            &ctx,
        )
        .unwrap();
        assert_eq!(consumed.report(), sealed.report());
        assert_eq!(consumed.identity(), sealed.identity());
        assert_eq!(consumed.meta().horizon, 6);
    }

    /// No count is fixed by the format: a long horizon over more units than the fixed route
    /// admitted round-trips under the default context; a context with a smaller byte ceiling or
    /// work limit refuses it.
    #[test]
    fn an_artifact_above_the_former_unit_ceiling_is_bounded_only_by_the_context() {
        let n = 100_001_usize;
        let mut big = request(3, 2);
        let template = big.factual[0].clone();
        big.factual = (0..n)
            .map(|i| GeneralFactualUnitWire {
                unit: format!("u{i}"),
                history: format!("h{i}"),
                ..template.clone()
            })
            .collect();
        let units: Vec<String> = (0..n).map(|i| format!("u{i}")).collect();
        for world in &mut big.worlds {
            world.units = units.clone();
        }
        let ctx = ExecutionContext::for_tests(1);
        let bytes = GeneralTemporalCounterfactualArtifact::seal_kernel(&big, &ctx)
            .and_then(|artifact| artifact.to_bytes("large"))
            .expect("sealed and exported without a fixed ceiling");
        let read = GeneralTemporalCounterfactualArtifact::from_bytes_in(&bytes, None, &ctx)
            .expect("the default context reads it back");
        assert_eq!(read.result().units.len(), n);
        let small = ExecutionContext::for_tests(1)
            .with_memory_limit(Some(u64::try_from(bytes.len() / 2).unwrap_or(u64::MAX)));
        assert!(
            GeneralTemporalCounterfactualArtifact::from_bytes_in(&bytes, None, &small).is_err()
        );
        assert!(
            GeneralTemporalCounterfactualArtifact::seal_kernel(
                &big,
                &ctx.with_composition_work_limit(1000)
            )
            .is_err()
        );
    }

    #[test]
    fn a_retained_identity_refuses_a_changed_world() {
        let ctx = ExecutionContext::for_tests(1);
        let a = GeneralTemporalCounterfactualArtifact::seal_kernel(&request(3, 2), &ctx).unwrap();
        let mut other = request(3, 2);
        other.worlds[1].actions[0] = 7.0;
        let b = GeneralTemporalCounterfactualArtifact::seal_kernel(&other, &ctx).unwrap();
        let bytes = b.to_bytes("general").unwrap();
        let error =
            GeneralTemporalCounterfactualArtifact::from_bytes(&bytes, Some(a.identity()), &ctx)
                .unwrap_err();
        assert!(matches!(error, Error::IdentityMismatch { field: "action_history" }));
    }

    #[test]
    fn a_core_refusal_is_a_typed_refusal() {
        let mut bad = request(2, 2);
        bad.worlds[0].units.pop();
        let error = GeneralTemporalCounterfactualArtifact::seal_kernel(
            &bad,
            &ExecutionContext::for_tests(1),
        )
        .unwrap_err();
        let refusal = error.refusal().expect("a structured refusal");
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::temporal_counterfactual::UNPAIRED_HISTORIES
        );
        assert_eq!(GENERAL_TEMPORAL_COUNTERFACTUAL_INFERENCE_CLAIM, "point_only");
        assert!(
            GeneralTemporalCounterfactualArtifact::declared_law_reason().contains("named history")
        );
    }
}

#[cfg(test)]
mod identity_site_tests {
    use super::*;
    use crate::identity_site_laws::{ordered_laws, set_laws};

    /// The horizon-2 chain: covariates and the outcome read the previous node and node 0.
    fn mechanisms() -> Vec<GeneralMechanismWire> {
        let mechanism = |node: u32, parents: Vec<(u32, f64)>| GeneralMechanismWire {
            node,
            intercept: 0.5,
            parent_coefficients: parents,
            noise_halfwidth: None,
        };
        vec![
            mechanism(0, vec![]),
            mechanism(2, vec![(1, 0.3), (0, 0.25)]),
            mechanism(4, vec![(3, 0.3), (0, 0.25)]),
        ]
    }

    fn factual(index: u32) -> GeneralFactualUnitWire {
        let offset = f64::from(index) * 0.1;
        GeneralFactualUnitWire {
            unit: format!("unit-{index}"),
            history: format!("h{index}"),
            times: vec![0, 1],
            values: vec![0.6 + offset, f64::from(index % 2), 0.9 - offset, 1.0, 1.4 + offset],
        }
    }

    fn world(name: &str, actions: [f64; 2]) -> GeneralWorldWire {
        GeneralWorldWire {
            name: name.into(),
            times: vec![0, 1],
            actions: actions.to_vec(),
            units: (0..3).map(|i| format!("unit-{i}")).collect(),
        }
    }

    fn request() -> GeneralTemporalRequestWire {
        GeneralTemporalRequestWire {
            horizon: 2,
            latent_confounding: false,
            fit: GeneralFitWire { fit_id: "fit".into(), mechanisms: mechanisms() },
            snapshot: "snap".into(),
            factual: (0..3).map(factual).collect(),
            worlds: vec![world("treat", [1.0, 1.0]), world("control", [0.0, 0.0])],
        }
    }

    fn sealed(request: &GeneralTemporalRequestWire) -> Option<GeneralTemporalIdentity> {
        GeneralTemporalCounterfactualArtifact::seal_kernel(request, &ExecutionContext::for_tests(7))
            .ok()
            .map(|artifact| artifact.identity().clone())
    }

    /// Site `io_core.temporal_counterfactual_general_artifact.GeneralTemporalCounterfactualArtifact.seal`:
    /// the factual histories are a set of units (a repeated unit is refused).
    #[test]
    fn fa10_general_seal_preserves_unit_associations_and_replays() {
        let ctx = ExecutionContext::for_tests(7);
        let original = request();
        let base = GeneralTemporalCounterfactualArtifact::seal_kernel(&original, &ctx).unwrap();
        for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
            let mut input = original.clone();
            input.factual = order.map(|i| original.factual[i].clone()).to_vec();
            let artifact =
                GeneralTemporalCounterfactualArtifact::seal_kernel(&input, &ctx).unwrap();
            assert_eq!(artifact.identity(), base.identity());
            assert_eq!(
                artifact.request().factual.iter().map(|u| u.unit.as_str()).collect::<Vec<_>>(),
                vec!["unit-0", "unit-1", "unit-2"]
            );
            let bytes = artifact.to_bytes("general").unwrap();
            let restored = GeneralTemporalCounterfactualArtifact::from_bytes(
                &bytes,
                Some(base.identity()),
                &ctx,
            )
            .unwrap();
            assert_eq!(restored.report(), base.report());
        }
        let mut changed = original.clone();
        changed.factual[0].values[0] += 0.125;
        changed.factual[1].history = "changed".into();
        let other = GeneralTemporalCounterfactualArtifact::seal_kernel(&changed, &ctx).unwrap();
        assert_ne!(other.identity().factual_digest, base.identity().factual_digest);
        let mut repeated = original;
        repeated.factual[1].unit = repeated.factual[0].unit.clone();
        assert!(GeneralTemporalCounterfactualArtifact::seal_kernel(&repeated, &ctx).is_err());
    }

    #[test]
    fn site_general_seal_factual_units_are_a_set() {
        let units: Vec<GeneralFactualUnitWire> = (0..3).map(factual).collect();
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

    /// Site `io_core.temporal_counterfactual_general_artifact.spec_id`: mechanisms, parent
    /// coefficients and world units are sets (repeats are refused by the evaluator); the
    /// worlds are ordered (the action order).
    #[test]
    fn site_general_spec_id_sets_and_ordered_worlds() {
        crate::identity_site_laws::set_laws_restricted(&mechanisms(), |items| {
            let mut request = request();
            request.fit.mechanisms = items.to_vec();
            sealed(&request).map(|identity| identity.spec_id)
        });
        let mut changed = request();
        changed.fit.mechanisms[0].intercept += 0.25;
        assert_ne!(sealed(&request()).unwrap().spec_id, sealed(&changed).unwrap().spec_id);
        let parents = vec![(3u32, 0.3), (0, 0.25), (1, 0.5)];
        set_laws(&parents, |items| {
            let mut request = request();
            request.fit.mechanisms[2].parent_coefficients = items.to_vec();
            sealed(&request).map(|identity| identity.spec_id)
        });
        let units: Vec<String> = (0..3).map(|i| format!("unit-{i}")).collect();
        crate::identity_site_laws::set_laws_restricted(&units, |items| {
            let mut request = request();
            request.worlds[0].units = items.to_vec();
            sealed(&request).map(|identity| identity.spec_id)
        });
        let mut added = request();
        let mut new_unit = factual(0);
        new_unit.unit = "unit-3".into();
        new_unit.history = "h3".into();
        added.factual.push(new_unit);
        for world in &mut added.worlds {
            world.units.push("unit-3".into());
        }
        assert_ne!(sealed(&request()).unwrap().spec_id, sealed(&added).unwrap().spec_id);
        let worlds = request().worlds;
        ordered_laws(&worlds, |items| {
            let mut request = request();
            request.worlds = items.to_vec();
            sealed(&request).map(|identity| identity.spec_id)
        });
    }

    /// A node or unit listed twice (the evaluator refuses both) is ordered by what is written,
    /// so no listing order of tied items reaches the request identity.
    #[test]
    fn tied_mechanisms_and_units_have_one_request_identity() {
        use crate::identity_site_laws::permutations;
        let mut tied_mechanisms = mechanisms();
        tied_mechanisms.push(GeneralMechanismWire {
            node: 4,
            intercept: -2.0,
            parent_coefficients: vec![(0, 0.1)],
            noise_halfwidth: None,
        });
        let mut other = factual(0);
        other.history = "h-other".into();
        let mut tied_units: Vec<_> = (0..3).map(factual).collect();
        tied_units.push(other);
        let identity = |mechanisms: &[GeneralMechanismWire], units: &[GeneralFactualUnitWire]| {
            let mut tied = request();
            tied.fit.mechanisms = mechanisms.to_vec();
            tied.factual = units.to_vec();
            spec_id(&tied)
        };
        let reference = identity(&tied_mechanisms, &tied_units);
        for mechanisms in permutations(&tied_mechanisms) {
            for units in permutations(&tied_units) {
                assert_eq!(identity(&mechanisms, &units), reference);
            }
        }
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn temporal_counterfactual_general_artifact_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // GeneralTemporalCounterfactualArtifact::from_bytes_expecting
        assert_eq!(
            format!(
                "{:?}",
                GeneralTemporalCounterfactualArtifact::from_bytes_expecting(
                    bytes, None, &ctx, &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                GeneralTemporalCounterfactualArtifact::from_bytes(bytes, None, &ctx).err()
            ),
        );
        let refused = format!(
            "{:?}",
            GeneralTemporalCounterfactualArtifact::from_bytes_expecting(bytes, None, &ctx, &other)
                .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn temporal_counterfactual_general_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes()
     {
        let bytes: &[u8] = b"not an artifact";
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let _retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let refused = GeneralTemporalCounterfactualArtifact::from_bytes_expecting_in(
            bytes, None, &other, &ctx,
        )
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
        assert!(
            GeneralTemporalCounterfactualArtifact::from_bytes_in(&[0_u8; 4096], None, &ctx)
                .is_err()
        );
    }
}
