//! Source-bound empirical history recalculation artifact.
//!
//! The two-step layout is format version 1 and its bytes are the original ones. A
//! recalculation over any other number of steps is format version 2 under its own
//! feature marker; the two layouts share every type, and version 1 stays the only
//! accepted layout of a two-step request.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::IoError;
use crate::expr_wire::ExprArenaWire;
use crate::transport_point_wire::MzTransportPointWire;
use antecedent_core::{IdentityDomain, canonical_order};
use serde::{Deserialize, Serialize};

/// Empirical history points, not supplied-exact laws or calibrated intervals.
pub const TEMPORAL_RECALC_FEATURE: &str = "temporal_observational_initial_shift_v1";
/// The feature marker of a recalculation over a number of steps other than two.
pub const TEMPORAL_RECALC_HORIZON_FEATURE: &str = "temporal_observational_initial_shift_v2";
/// The format version of a two-step recalculation.
pub const TEMPORAL_RECALC_VERSION: u32 = 1;
/// The format version of a recalculation over a number of steps other than two.
pub const TEMPORAL_RECALC_HORIZON_VERSION: u32 = 2;
/// The number of steps of the original layout.
const ORIGINAL_HORIZON: usize = 2;
/// Published inference scope.
pub const TEMPORAL_RECALC_INFERENCE: &str = "empirical_point_only";

/// A complete history of one repeated unit.
///
/// A two-step history is written as the fields `s0, a1, l2, a2, y` (the original
/// layout); any other number of steps is written with the `actions` and
/// `covariates` lists.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(try_from = "HistoryLayout", into = "HistoryLayout")]
pub struct TemporalHistoryWire {
    /// Start of this window.
    pub time_id: u64,
    /// Binary pre-action state.
    pub s0: u32,
    /// Binary action of each step, in order.
    pub actions: Vec<u32>,
    /// Binary covariate before the action of each step after the first.
    pub covariates: Vec<u32>,
    /// Binary outcome after the last action.
    pub y: f64,
}

impl TemporalHistoryWire {
    /// A two-step history.
    #[must_use]
    pub fn two_step(time_id: u64, s0: u32, a1: u32, l2: u32, a2: u32, y: f64) -> Self {
        Self { time_id, s0, actions: vec![a1, a2], covariates: vec![l2], y }
    }

    /// Whether the history has one action per step and one covariate per later step.
    #[must_use]
    pub fn is_well_formed(&self, horizon: usize) -> bool {
        self.actions.len() == horizon && self.covariates.len() + 1 == horizon
    }
}

/// The serialized fields of a history: the original two-step fields, or the lists.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HistoryLayout {
    time_id: u64,
    s0: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    a1: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    l2: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    a2: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    actions: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    covariates: Vec<u32>,
    y: f64,
}

impl From<TemporalHistoryWire> for HistoryLayout {
    fn from(h: TemporalHistoryWire) -> Self {
        let original = h.actions.len() == ORIGINAL_HORIZON && h.covariates.len() == 1;
        let (a1, l2, a2) = if original {
            (Some(h.actions[0]), Some(h.covariates[0]), Some(h.actions[1]))
        } else {
            (None, None, None)
        };
        let (actions, covariates) =
            if original { (Vec::new(), Vec::new()) } else { (h.actions, h.covariates) };
        Self { time_id: h.time_id, s0: h.s0, a1, l2, a2, actions, covariates, y: h.y }
    }
}

impl TryFrom<HistoryLayout> for TemporalHistoryWire {
    type Error = String;

    fn try_from(l: HistoryLayout) -> Result<Self, String> {
        match (l.a1, l.l2, l.a2) {
            (Some(a1), Some(l2), Some(a2)) if l.actions.is_empty() && l.covariates.is_empty() => {
                Ok(Self::two_step(l.time_id, l.s0, a1, l2, a2, l.y))
            }
            (None, None, None) if !l.actions.is_empty() => {
                if l.actions.len() == ORIGINAL_HORIZON && l.covariates.len() == 1 {
                    return Err("a two-step history is written as the fields s0, a1, l2, a2".into());
                }
                Ok(Self {
                    time_id: l.time_id,
                    s0: l.s0,
                    actions: l.actions,
                    covariates: l.covariates,
                    y: l.y,
                })
            }
            _ => {
                Err("a history is either the two-step fields or the actions and covariates".into())
            }
        }
    }
}
/// Histories remain owned by their repeated unit, including in resampling.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TemporalUnitWire {
    /// Stable repeated-unit id.
    pub unit_id: u64,
    /// Complete histories, in ascending time order.
    pub histories: Vec<TemporalHistoryWire>,
}
/// The named functional; a mean is never relabeled as an effect.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TemporalFunctionalWire {
    /// Mean response to one supported whole action sequence.
    Response {
        /// The ordered actions, one per step.
        sequence: Vec<u32>,
    },
    /// Difference of two supported sequence response means.
    Effect {
        /// Active ordered actions.
        active: Vec<u32>,
        /// Control ordered actions.
        control: Vec<u32>,
    },
}
impl TemporalFunctionalWire {
    /// Required whole-sequence means, in publication order.
    #[must_use]
    pub fn sequences(&self) -> Vec<Vec<u32>> {
        match self {
            Self::Response { sequence } => vec![sequence.clone()],
            Self::Effect { active, control } => vec![active.clone(), control.clone()],
        }
    }
}
/// All actual data and premises required by a fresh checked consumer.
/// Coordinates are numbered in time order: s0=0, a1=1, then each later step's covariate
/// and action, and the outcome last (with two steps: l2=2, a2=3, y=4).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TemporalRecalcRequestWire {
    /// Directed unrolled causal edges.
    pub edges: Vec<(u32, u32)>,
    /// Latent-confounding edges; identification must actually certify these.
    pub bidirected: Vec<(u32, u32)>,
    /// Only the root initial state may differ between populations.
    pub selection_targets: Vec<u32>,
    /// The number of steps; two is format version 1, any other number version 2.
    pub horizon: usize,
    /// Coordinate-to-slice alignment, in variable-id order: with two steps 0,1,2,2,2.
    pub lag_alignment: Vec<u8>,
    /// Declared half-open observation period containing every complete history window.
    pub period: (u64, u64),
    /// Raw complete histories with their stable repeated-unit ownership.
    pub units: Vec<TemporalUnitWire>,
    /// Identity of these actual source histories.
    pub snapshot_id: String,
    /// Caller-supplied target initial-state law: mass of states zero and one.
    pub initial_state: [f64; 2],
    /// Identity of the target initial-state law.
    pub initial_state_id: String,
    /// Explicit mean response or effect of whole sequences.
    pub functional: TemporalFunctionalWire,
    /// Benefit per response/effect unit.
    pub benefit_per_unit: f64,
    /// Decision cost.
    pub cost: f64,
}
/// Actual source DAG identification and the explicit initial-shift theorem projection.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalInitialShiftReportWire {
    /// Frozen DAG/root-selection sufficient-rule coordinate.
    pub rule: String,
    /// Ordered whole-sequence action assignment.
    pub sequence: Vec<u32>,
    /// Actual checked SID joint-source proof, bound to measured observational data.
    pub source_proof: TemporalSourceIdProofWire,
    /// Executed joint source distribution over S0 and Y under both actions.
    pub source_joint: MzTransportPointWire,
    /// Positive-supported conditional means for source initial states zero and one.
    pub conditional_means: [f64; 2],
    /// Initial-law standardized target response.
    pub mean: f64,
}
/// Replayed native general-ID source program and its real observational provider binding.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalSourceIdProofWire {
    /// Actual source DAG on which this native observational ID program was checked.
    pub source_graph: crate::AdmgWire,
    /// Native source identification method, always `general_id`.
    pub method: String,
    /// Actual source population, with no auxiliary experimental population.
    pub population: String,
    /// Original source-ID expression, before provider names are bound.
    pub source_expression: ExprArenaWire,
    /// Original joint distribution root.
    pub source_root: u32,
    /// The same algebra bound to source regime0 observational providers.
    pub executable_expression: ExprArenaWire,
    /// Executable joint distribution root.
    pub executable_root: u32,
    /// Actual native general-ID rule trace, independently regenerated on consumption.
    pub derivation: Vec<(String, String)>,
}
/// A readable, source-bound artifact. Acceptance requires a fresh checked execution.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalRecalcArtifactWire {
    /// Format version.
    pub version: u32,
    /// Required empirical-point semantics.
    pub required_features: Vec<String>,
    /// Complete raw history ownership and declared causal/temporal premises.
    pub request: TemporalRecalcRequestWire,
    /// Producing master seed; dependent resampling uses whole-unit identities.
    pub seed: u64,
    /// Full checked whole-sequence proof, support and response for each requested mean.
    pub reports: Vec<TemporalInitialShiftReportWire>,
    /// Named response or effect point, as declared in the request.
    pub value: f64,
    /// Always empirical point only; no portable interval claim is manufactured.
    pub inference: String,
    /// Canonical graph/window/history-functional premise identity.
    pub premises_digest: String,
    /// Canonical complete source data and target-law identity.
    pub data_digest: String,
}
/// The format version and feature marker a request over `horizon` steps is written under.
fn layout(horizon: usize) -> (u32, &'static str) {
    if horizon == ORIGINAL_HORIZON {
        (TEMPORAL_RECALC_VERSION, TEMPORAL_RECALC_FEATURE)
    } else {
        (TEMPORAL_RECALC_HORIZON_VERSION, TEMPORAL_RECALC_HORIZON_FEATURE)
    }
}

/// The refusal of an artifact larger than the byte ceiling of the reading context.
fn artifact_over_ceiling(len: usize, ceiling: usize) -> IoError {
    IoError::Refused {
        code: antecedent_core::reason_code!("execution_resource_limit"),
        message: format!(
            "{}: the artifact of {len} bytes exceeds the byte ceiling {ceiling} of the execution \
             context; next attempt: raise the memory limit",
            antecedent_core::reason_details::recalc::MEMORY_BUDGET_EXCEEDED
        ),
    }
}

/// Coordinates of a history over `horizon` steps: the state, each step's action and each later
/// step's covariate, and the outcome. Saturates rather than wrapping.
fn coordinates(horizon: usize) -> usize {
    horizon.saturating_mul(2).saturating_add(1)
}

impl TemporalRecalcArtifactWire {
    /// Seal a checked producer's full reports and raw source inputs.
    /// # Errors
    /// Encoding failure or malformed bounded shape.
    pub fn seal(
        request: TemporalRecalcRequestWire,
        seed: u64,
        reports: Vec<TemporalInitialShiftReportWire>,
        value: f64,
    ) -> Result<Self, IoError> {
        let (version, feature) = layout(request.horizon);
        let mut wire = Self {
            version,
            required_features: vec![feature.into()],
            request,
            seed,
            reports,
            value,
            inference: TEMPORAL_RECALC_INFERENCE.into(),
            premises_digest: String::new(),
            data_digest: String::new(),
        };
        wire.premises_digest = wire.expected_premises_digest()?;
        wire.data_digest = wire.expected_data_digest()?;
        wire.validate()?;
        Ok(wire)
    }
    /// Rehash the declared structural and temporal premises (identity scheme v2).
    ///
    /// Directed edges are a set; bidirected edges are unordered pairs (`(a, b)` and `(b, a)`
    /// are one latent confounder, which the graph builder refuses to insert twice), oriented to
    /// `a <= b`; selection targets are a set. The v1 digest of earlier releases
    /// ([`Self::premises_digest_v1`]) wrote the pairs as supplied and the targets in caller
    /// order; a stored v1 digest still verifies.
    /// # Errors
    /// Encoding failure.
    pub fn expected_premises_digest(&self) -> Result<String, IoError> {
        let r = &self.request;
        let edges = canonical_order::set(r.edges.clone());
        let bidirected = canonical_order::set(
            r.bidirected.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect::<Vec<(u32, u32)>>(),
        );
        let selection_targets = canonical_order::set(r.selection_targets.clone());
        crate::digest_hex(
            IdentityDomain::TransportCertificate,
            &(
                "temporal_recalc.premises.v2",
                layout(r.horizon).1,
                self.seed,
                edges,
                bidirected,
                selection_targets,
                r.horizon,
                &canonical_order::ordered(r.lag_alignment.clone()),
                r.period,
                &r.functional,
                r.benefit_per_unit.to_bits(),
                r.cost.to_bits(),
            ),
        )
    }
    /// The premises digest of earlier releases, kept to verify artifacts sealed under it.
    /// # Errors
    /// Encoding failure.
    #[doc(hidden)]
    pub fn premises_digest_v1(&self) -> Result<String, IoError> {
        let r = &self.request;
        let edges = canonical_order::set(r.edges.clone());
        let bidirected = canonical_order::set(r.bidirected.clone());
        crate::digest_hex(
            IdentityDomain::TransportCertificate,
            &(
                layout(r.horizon).1,
                self.seed,
                edges,
                bidirected,
                &r.selection_targets,
                r.horizon,
                &r.lag_alignment,
                r.period,
                &r.functional,
                r.benefit_per_unit.to_bits(),
                r.cost.to_bits(),
            ),
        )
    }
    /// Whether the stored premises digest is this request's v2 digest or, for an artifact
    /// sealed by an earlier release, its v1 digest.
    /// # Errors
    /// Encoding failure.
    pub fn premises_digest_verifies(&self) -> Result<bool, IoError> {
        Ok(self.premises_digest == self.expected_premises_digest()?
            || self.premises_digest == self.premises_digest_v1()?)
    }
    /// Rehash every history's actual unit/time ownership and the target law.
    /// # Errors
    /// Encoding failure.
    pub fn expected_data_digest(&self) -> Result<String, IoError> {
        let r = &self.request;
        crate::digest_hex(
            IdentityDomain::DataSnapshot,
            &(&r.snapshot_id, &r.units, &r.initial_state_id, r.initial_state.map(f64::to_bits)),
        )
    }
    fn validate(&self) -> Result<(), IoError> {
        let invalid_temporal_artifact = |s: &str| IoError::Refused {
            code: antecedent_core::reason_code!("invalid_argument"),
            message: format!("temporal_recalc.artifact_invalid: {s}"),
        };
        let horizon = self.request.horizon;
        // The shape is checked for consistency, not against a fixed size: every count here is a
        // count of values the artifact's bytes hold, and the reader's byte ceiling (the
        // execution context's memory limit) bounds those bytes before they are decoded.
        if horizon == 0 {
            return Err(invalid_temporal_artifact(
                "unsupported or unbounded empirical point shape",
            ));
        }
        let (version, feature) = layout(horizon);
        if self.version != version {
            return Err(IoError::UnsupportedVersion { version: self.version });
        }
        if self.required_features != [feature]
            || self.inference != TEMPORAL_RECALC_INFERENCE
            || !self.value.is_finite()
            || self.reports.len() != self.request.functional.sequences().len()
            || self.request.lag_alignment.len() != coordinates(horizon)
            || self
                .request
                .units
                .iter()
                .flat_map(|u| &u.histories)
                .any(|h| !h.is_well_formed(horizon))
            || self
                .request
                .functional
                .sequences()
                .iter()
                .chain(self.reports.iter().map(|r| &r.sequence))
                .any(|sequence| sequence.len() != horizon)
        {
            return Err(invalid_temporal_artifact(
                "unsupported or unbounded empirical point shape",
            ));
        }
        if !self.premises_digest_verifies()? {
            return Err(invalid_temporal_artifact("premise/data identity mismatch"));
        }
        crate::require_digest(
            &self.data_digest,
            self.expected_data_digest(),
            std::convert::identity,
            || invalid_temporal_artifact("premise/data identity mismatch"),
        )?;
        Ok(())
    }
    /// Encode; this does not by itself grant scientific acceptance.
    /// # Errors
    /// Encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        self.validate()?;
        crate::to_cbor(self).and_then(|bytes| {
            crate::compiled_study::export_family_artifact(
                FAMILY_KIND,
                &[&self.premises_digest, &self.data_digest],
                &bytes,
            )
        })
    }
    /// Decode and verify bounded shape and identities, before a real source-backed replay.
    /// # Errors
    /// Malformed/unsupported bytes or stale data/premise identity.
    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> {
        Self::decode_within(bytes, crate::artifact_admission::artifact_byte_ceiling_ambient())
    }

    /// As [`Self::decode`] under the execution context: the byte ceiling is the context's memory
    /// limit (the untrusted-bytes default when it sets none) and the bytes are admitted against
    /// that limit while they are decoded. No count of units, histories, edges or steps is fixed;
    /// each is bounded by the bytes that hold it.
    ///
    /// # Errors
    /// As [`Self::decode`]; an admission refusal when the context cannot hold the bytes.
    pub fn decode_in(
        bytes: &[u8],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        let ceiling = crate::artifact_admission::artifact_byte_ceiling(ctx);
        if bytes.len() > ceiling {
            return Err(artifact_over_ceiling(bytes.len(), ceiling));
        }
        let _lease =
            crate::artifact_admission::admit_artifact(ctx, bytes).map_err(|error| match error {
                IoError::Admission(antecedent_core::execution::AdmissionError::Cancelled) => {
                    IoError::Refused {
                        code: antecedent_core::reason_code!("transport_budget_cancel"),
                        message: format!(
                            "{}: cancelled before the artifact was admitted",
                            antecedent_core::reason_details::recalc::CANCELLED
                        ),
                    }
                }
                other => IoError::Refused {
                    code: antecedent_core::reason_code!("execution_resource_limit"),
                    message: format!(
                        "{}: the execution context cannot hold the artifact while it decodes \
                         ({other}); next attempt: raise the memory limit",
                        antecedent_core::reason_details::recalc::MEMORY_BUDGET_EXCEEDED
                    ),
                },
            })?;
        let family = crate::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let wire: Self = crate::from_cbor(bytes)?;
        wire.validate()?;
        Ok(wire)
    }

    fn decode_within(bytes: &[u8], max_bytes: usize) -> Result<Self, IoError> {
        if bytes.len() > max_bytes {
            return Err(artifact_over_ceiling(bytes.len(), max_bytes));
        }
        let family = crate::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let wire: Self = crate::from_cbor(bytes)?;
        wire.validate()?;
        Ok(wire)
    }

    /// As [`Self::decode`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::decode`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn decode_expecting(
        bytes: &[u8],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::compiled_study::load_family_expecting(bytes, retained, Self::decode)
    }

    /// [`Self::decode_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::decode_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn decode_expecting_in(
        bytes: &[u8],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        crate::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::decode_in(bytes, ctx)
        })
    }
    /// Full report equality through canonical wire encoding, including NaN semantics.
    /// # Errors
    /// Encoding failure.
    pub fn matches_reports(
        &self,
        reports: &[TemporalInitialShiftReportWire],
        value: f64,
    ) -> Result<bool, IoError> {
        Ok(crate::to_cbor(&self.reports)? == crate::to_cbor(&reports)?
            && self.value.to_bits() == value.to_bits())
    }
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "temporal_recalc";

#[cfg(test)]
mod identity_site_tests {
    use super::*;
    use crate::identity_site_laws::{ordered_laws, set_laws};

    fn wire() -> TemporalRecalcArtifactWire {
        TemporalRecalcArtifactWire {
            version: TEMPORAL_RECALC_VERSION,
            required_features: vec![TEMPORAL_RECALC_FEATURE.into()],
            request: TemporalRecalcRequestWire {
                edges: vec![(0, 1), (1, 2), (0, 2)],
                bidirected: vec![(0, 2)],
                selection_targets: vec![0],
                horizon: 1,
                lag_alignment: vec![0, 1, 2],
                period: (0, 1),
                units: Vec::new(),
                snapshot_id: "snap".into(),
                initial_state: [0.5, 0.5],
                initial_state_id: "init".into(),
                functional: TemporalFunctionalWire::Response { sequence: vec![1] },
                benefit_per_unit: 1.0,
                cost: 0.0,
            },
            seed: 7,
            reports: Vec::new(),
            value: 0.0,
            inference: TEMPORAL_RECALC_INFERENCE.into(),
            premises_digest: String::new(),
            data_digest: String::new(),
        }
    }

    fn premises(edit: impl FnOnce(&mut TemporalRecalcRequestWire)) -> Option<String> {
        let mut wire = wire();
        edit(&mut wire.request);
        wire.expected_premises_digest().ok()
    }

    /// Site `io_core.temporal_recalc_artifact.TemporalRecalcArtifactWire.expected_premises_digest`
    /// (identity scheme v2): directed edges, bidirected pairs (unordered) and selection
    /// targets are sets; the lag alignment is ordered.
    #[test]
    fn site_temporal_recalc_premises_sets() {
        set_laws(&[(0u32, 1u32), (1, 2), (0, 2)], |items| {
            premises(|request| request.edges = items.to_vec())
        });
        set_laws(&[(0u32, 2u32), (1, 3), (2, 4)], |items| {
            premises(|request| request.bidirected = items.to_vec())
        });
        set_laws(&[0u32, 2, 4], |items| {
            premises(|request| request.selection_targets = items.to_vec())
        });
        ordered_laws(&[0u8, 1, 2], |items| {
            premises(|request| request.lag_alignment = items.to_vec())
        });
        // One latent confounder however its pair is oriented.
        assert_eq!(
            premises(|request| request.bidirected = vec![(0, 2)]),
            premises(|request| request.bidirected = vec![(2, 0)])
        );
    }

    /// A premises digest sealed under v1 still verifies; a digest of other premises does not.
    #[test]
    fn v1_premises_digest_still_verifies() {
        let mut wire = wire();
        wire.request.selection_targets = vec![2, 0];
        wire.request.bidirected = vec![(2, 0)];
        let v1 = wire.premises_digest_v1().unwrap();
        assert_ne!(v1, wire.expected_premises_digest().unwrap());
        wire.premises_digest = v1;
        assert!(wire.premises_digest_verifies().unwrap());
        wire.premises_digest = wire.expected_premises_digest().unwrap();
        assert!(wire.premises_digest_verifies().unwrap());
        wire.premises_digest = "0".repeat(64);
        assert!(!wire.premises_digest_verifies().unwrap());
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn temporal_recalc_artifact_expecting_binds_the_retained_bytes() {
        let (fixture, retained) = crate::compiled_study::retained_fixture();
        let bytes: &[u8] = &fixture;

        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // TemporalRecalcArtifactWire::decode_expecting
        assert_eq!(
            format!("{:?}", TemporalRecalcArtifactWire::decode_expecting(bytes, &retained).err()),
            format!("{:?}", TemporalRecalcArtifactWire::decode(bytes).err()),
        );
        let refused =
            format!("{:?}", TemporalRecalcArtifactWire::decode_expecting(bytes, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn temporal_recalc_artifact_expecting_in_refuses_other_bytes() {
        let (fixture, retained) = crate::compiled_study::retained_fixture();
        let bytes: &[u8] = &fixture;

        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        // The retained bytes reach the decoder, which refuses them as it would unbound.
        assert_eq!(
            format!(
                "{:?}",
                TemporalRecalcArtifactWire::decode_expecting_in(bytes, &retained, &ctx).err()
            ),
            format!("{:?}", TemporalRecalcArtifactWire::decode_in(bytes, &ctx).err()),
        );
        let refused = TemporalRecalcArtifactWire::decode_expecting_in(bytes, &other, &ctx)
            .err()
            .map(|error| format!("{error:?}"))
            .expect("other bytes are refused");
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}
