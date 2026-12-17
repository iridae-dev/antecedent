//! Checkpoints of a compiled operation made of independent work units.
//!
//! An operation may be checkpointed only when its lowered program declares three guarantees:
//! its work divides into units addressed by a stable index, each unit draws from a random
//! stream that depends on that unit alone, and the reduction that publishes the result reads
//! the units in their original order. [`CheckpointEligibility::admit`] refuses an operation
//! that declares otherwise.
//!
//! A [`UnitCheckpoint`] retains the payload of every completed unit under its unit index. It is
//! bound to the lowered program, the input snapshot, the executable implementation, the random
//! stream scheme and the declared unit count, so state from another program, input, build or
//! stream scheme is refused. A unit delivered twice contributes once when its payloads agree
//! and is refused when they differ. The reduction runs only when every unit is present and
//! reads the payloads in unit order, so interrupting and resuming any number of times changes
//! no published number. A checkpoint carries computation state and no claim standing: it holds
//! no estimate, interval or decision.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use super::ExecutionContext;
use crate::identity::CanonicalWriter;

/// Identity domain of checkpoint bytes and bindings.
pub const UNIT_CHECKPOINT_TAG: &str = "antecedent.execution.unit_checkpoint.v1";

/// Detail of an operation that does not declare the guarantees a checkpoint needs.
pub const DETAIL_NOT_ELIGIBLE: &str = crate::reason_details::unit_checkpoint::NOT_ELIGIBLE;
/// Detail of state that is not the retained checkpoint of this operation.
pub const DETAIL_BINDING_MISMATCH: &str = crate::reason_details::unit_checkpoint::BINDING_MISMATCH;
/// Detail of state that does not decode.
pub const DETAIL_MALFORMED: &str = crate::reason_details::unit_checkpoint::MALFORMED;
/// Detail of two deliveries of one unit that disagree.
pub const DETAIL_CONFLICTING_DELIVERY: &str =
    crate::reason_details::unit_checkpoint::CONFLICTING_DELIVERY;
/// Detail of a request for no work, or for work an unfinished checkpoint cannot publish.
pub const DETAIL_INVALID_WORK: &str = crate::reason_details::unit_checkpoint::INVALID_WORK;

/// Whether the operation's work divides into independently reproducible units.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkUnitGuarantee {
    /// Work divides into units addressed by a stable index; one unit's payload depends on the
    /// operation's declaration and that index alone.
    Indexed,
    /// The operation walks one structure that cannot be resumed at a unit boundary.
    Undivided,
}

/// Where a unit's random numbers come from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamGuarantee {
    /// Each unit derives its own stream from the declared seed and its index.
    PerUnit,
    /// Units draw from one stream in sequence, so a unit's draws depend on the units before it.
    Shared,
}

/// The order in which the publishing reduction reads the units.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReductionGuarantee {
    /// The reduction reads every unit in index order, whatever order the units completed in.
    OriginalUnitOrder,
    /// The reduction depends on the order units completed in, or stops early on a result.
    CompletionOrder,
}

/// The work-unit, random-stream and reduction guarantees of one lowered operation, and the
/// scientific stages it reports.
#[derive(Clone, Copy, Debug)]
pub struct CheckpointEligibility {
    /// Name of the operation.
    pub operation: &'static str,
    /// What one work unit is.
    pub work_unit: &'static str,
    /// Whether work divides into indexed units.
    pub units: WorkUnitGuarantee,
    /// Where a unit's random numbers come from.
    pub streams: StreamGuarantee,
    /// The order of the publishing reduction.
    pub reduction: ReductionGuarantee,
    /// The stage labels the operation reports, in order. The unit stage reports completed
    /// units over total units; the reduction stage reports completion.
    pub stages: &'static [&'static str],
}

/// A checkpoint refused, with the registered detail that names the reason.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointRefusal {
    /// Registered refusal detail.
    pub detail: &'static str,
    /// What was refused.
    pub message: String,
}

impl std::fmt::Display for CheckpointRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.detail, self.message)
    }
}

impl std::error::Error for CheckpointRefusal {}

fn refuse(detail: &'static str, message: impl Into<String>) -> CheckpointRefusal {
    CheckpointRefusal { detail, message: message.into() }
}

impl CheckpointEligibility {
    /// Admit the operation for checkpointing.
    ///
    /// # Errors
    /// `unit_checkpoint.not_eligible` when the work is not divided into indexed units, a unit
    /// draws from a stream shared with other units, or the reduction depends on completion
    /// order.
    pub fn admit(&self) -> Result<(), CheckpointRefusal> {
        let reason = if self.units != WorkUnitGuarantee::Indexed {
            "its work does not divide into independently reproducible units"
        } else if self.streams != StreamGuarantee::PerUnit {
            "its random streams are not derived per unit"
        } else if self.reduction != ReductionGuarantee::OriginalUnitOrder {
            "its reduction depends on completion order"
        } else {
            return Ok(());
        };
        Err(refuse(
            DETAIL_NOT_ELIGIBLE,
            format!("{} cannot be checkpointed: {reason}", self.operation),
        ))
    }

    /// The reduction stage label (the last declared stage).
    #[must_use]
    pub fn reduction_stage(&self) -> &'static str {
        self.stages.last().copied().unwrap_or("reduce")
    }

    /// The label of the stage that completes units (the stage before the reduction).
    #[must_use]
    pub fn unit_stage(&self) -> &'static str {
        self.stages
            .len()
            .checked_sub(2)
            .and_then(|i| self.stages.get(i))
            .copied()
            .unwrap_or("units")
    }

    /// Report that `completed` of `total` units are done in the unit stage.
    pub fn report_units(&self, ctx: &ExecutionContext, completed: u64, total: u64) {
        if let Some(progress) = &ctx.progress {
            progress.report(fraction(completed, total), self.unit_stage());
        }
    }

    /// Report that the reduction has run.
    pub fn report_reduced(&self, ctx: &ExecutionContext) {
        if let Some(progress) = &ctx.progress {
            progress.report(1.0, self.reduction_stage());
        }
    }
}

#[allow(clippy::cast_precision_loss, reason = "a progress fraction")]
fn fraction(completed: u64, total: u64) -> f64 {
    if total == 0 { 1.0 } else { completed as f64 / total as f64 }
}

/// What a checkpoint is bound to: the lowered program, the input snapshot, the executable
/// implementation, the random stream scheme and the number of units.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CheckpointBinding {
    digest: [u8; 32],
    total: u64,
}

impl CheckpointBinding {
    /// Bind `operation` over `total` units to its lowered `program` identity, `input` identity,
    /// executable `implementation` and `stream_scheme`.
    #[must_use]
    pub fn new(
        operation: &str,
        program: &[u8; 32],
        input: &[u8; 32],
        implementation: &[u8; 32],
        stream_scheme: &str,
        total: u64,
    ) -> Self {
        let digest = CanonicalWriter::new(UNIT_CHECKPOINT_TAG)
            .text(operation)
            .bytes(program)
            .bytes(input)
            .bytes(implementation)
            .text(stream_scheme)
            .word(total)
            .finish();
        Self { digest, total }
    }

    /// Number of units the bound operation has.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.total
    }
}

/// Whether a unit delivery added work or repeated work already held.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Delivery {
    /// The unit was not held; it now is.
    Recorded,
    /// The unit was held with an identical payload; nothing changed.
    Duplicate,
}

const HEADER_BYTES: usize = 32 + 8 + 8;

/// Completed units of one operation, by unit index.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UnitCheckpoint {
    binding: CheckpointBinding,
    units: BTreeMap<u64, Vec<u8>>,
}

fn word(bytes: &[u8], at: usize) -> Option<u64> {
    let end = at.checked_add(8)?;
    Some(u64::from_le_bytes(bytes.get(at..end)?.try_into().ok()?))
}

impl UnitCheckpoint {
    /// A checkpoint of `binding` with no completed unit.
    #[must_use]
    pub const fn new(binding: CheckpointBinding) -> Self {
        Self { binding, units: BTreeMap::new() }
    }

    /// Decode retained state under its independently retained `identity`.
    ///
    /// # Errors
    /// `unit_checkpoint.binding_mismatch` when the bytes are not the retained state or are bound
    /// to another program, input, implementation, stream scheme or unit count;
    /// `unit_checkpoint.malformed` when they do not decode, repeat or reorder a unit, hold a
    /// unit outside the operation or hold a payload over `max_payload`.
    pub fn decode(
        bytes: &[u8],
        identity: &str,
        binding: CheckpointBinding,
        max_payload: usize,
    ) -> Result<Self, CheckpointRefusal> {
        let mismatch = || {
            refuse(DETAIL_BINDING_MISMATCH, "the checkpoint does not match the retained operation")
        };
        if CanonicalWriter::digest_bytes_hex(UNIT_CHECKPOINT_TAG, bytes) != identity
            || bytes.get(..32) != Some(binding.digest.as_slice())
            || word(bytes, 32) != Some(binding.total)
        {
            return Err(mismatch());
        }
        let malformed = |message: &str| refuse(DETAIL_MALFORMED, message.to_owned());
        let count = word(bytes, 40).ok_or_else(|| malformed("the checkpoint header is short"))?;
        if count > binding.total {
            return Err(malformed("the checkpoint holds more units than the operation has"));
        }
        let mut units = BTreeMap::new();
        let mut at = HEADER_BYTES;
        let mut previous: Option<u64> = None;
        for _ in 0..count {
            let unit = word(bytes, at).ok_or_else(|| malformed("a unit record is short"))?;
            let length = word(bytes, at + 8).ok_or_else(|| malformed("a unit record is short"))?;
            let length = usize::try_from(length)
                .ok()
                .filter(|length| *length <= max_payload)
                .ok_or_else(|| malformed("a unit payload exceeds its bound"))?;
            let start = at + 16;
            let payload = start
                .checked_add(length)
                .and_then(|end| bytes.get(start..end))
                .ok_or_else(|| malformed("a unit payload is short"))?;
            if unit >= binding.total || previous.is_some_and(|last| unit <= last) {
                return Err(malformed("a unit is outside the operation, repeated or out of order"));
            }
            previous = Some(unit);
            units.insert(unit, payload.to_vec());
            at = start + length;
        }
        if at != bytes.len() {
            return Err(malformed("the checkpoint has trailing bytes"));
        }
        Ok(Self { binding, units })
    }

    /// The bytes and the identity to retain apart from them.
    ///
    // Identity site antecedent.unit_checkpoint.UnitCheckpoint.encode (assurance/identity/identity_sites.toml).
    #[must_use]
    pub fn encode(&self) -> (Vec<u8>, String) {
        let mut bytes = Vec::with_capacity(HEADER_BYTES);
        bytes.extend_from_slice(&self.binding.digest);
        bytes.extend_from_slice(&self.binding.total.to_le_bytes());
        bytes.extend_from_slice(&(self.units.len() as u64).to_le_bytes());
        let held = crate::canonical_order::set(self.units.iter().collect::<Vec<_>>());
        for (unit, payload) in held {
            bytes.extend_from_slice(&unit.to_le_bytes());
            bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            bytes.extend_from_slice(payload);
        }
        let identity = CanonicalWriter::digest_bytes_hex(UNIT_CHECKPOINT_TAG, &bytes);
        (bytes, identity)
    }

    /// Hold `payload` as the result of `unit`.
    ///
    /// # Errors
    /// `unit_checkpoint.malformed` for a unit outside the operation;
    /// `unit_checkpoint.conflicting_delivery` when the unit is held with another payload.
    pub fn record(&mut self, unit: u64, payload: Vec<u8>) -> Result<Delivery, CheckpointRefusal> {
        if unit >= self.binding.total {
            return Err(refuse(DETAIL_MALFORMED, "the unit is outside the operation"));
        }
        match self.units.get(&unit) {
            Some(held) if *held == payload => Ok(Delivery::Duplicate),
            Some(_) => Err(refuse(
                DETAIL_CONFLICTING_DELIVERY,
                format!("unit {unit} was delivered twice with different payloads"),
            )),
            None => {
                self.units.insert(unit, payload);
                Ok(Delivery::Recorded)
            }
        }
    }

    /// Merge the units another checkpoint of the same operation completed. A unit both hold
    /// contributes once when the payloads agree.
    ///
    /// # Errors
    /// `unit_checkpoint.binding_mismatch` for a checkpoint of another operation;
    /// `unit_checkpoint.conflicting_delivery` when a unit's payloads differ. Nothing is merged
    /// on error.
    pub fn merge(&mut self, other: &Self) -> Result<u64, CheckpointRefusal> {
        if self.binding != other.binding {
            return Err(refuse(
                DETAIL_BINDING_MISMATCH,
                "the delivered checkpoint is bound to another operation",
            ));
        }
        for (unit, payload) in &other.units {
            if self.units.get(unit).is_some_and(|held| held != payload) {
                return Err(refuse(
                    DETAIL_CONFLICTING_DELIVERY,
                    format!("unit {unit} was delivered twice with different payloads"),
                ));
            }
        }
        let mut added = 0;
        for (unit, payload) in &other.units {
            if !self.units.contains_key(unit) {
                self.units.insert(*unit, payload.clone());
                added += 1;
            }
        }
        Ok(added)
    }

    /// Number of completed units.
    #[must_use]
    pub fn completed(&self) -> u64 {
        self.units.len() as u64
    }

    /// Number of units the operation has.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.binding.total
    }

    /// Whether every unit is held.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.completed() == self.binding.total
    }

    /// The first `limit` units not yet held, in index order.
    #[must_use]
    pub fn pending(&self, limit: u64) -> Vec<u64> {
        (0..self.binding.total)
            .filter(|unit| !self.units.contains_key(unit))
            .take(usize::try_from(limit).unwrap_or(usize::MAX))
            .collect()
    }

    /// Every unit's payload in unit order, once every unit is held.
    #[must_use]
    pub fn ordered_payloads(&self) -> Option<Vec<&[u8]>> {
        self.is_complete().then(|| self.units.values().map(Vec::as_slice).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binding(total: u64) -> CheckpointBinding {
        CheckpointBinding::new("test", &[1; 32], &[2; 32], &[3; 32], "scheme", total)
    }

    fn held(units: &[(u64, u8)]) -> UnitCheckpoint {
        let mut checkpoint = UnitCheckpoint::new(binding(4));
        for (unit, byte) in units {
            checkpoint.record(*unit, vec![*byte; 3]).unwrap();
        }
        checkpoint
    }

    #[test]
    fn a_checkpoint_round_trips_under_its_identity_and_refuses_everything_else() {
        let checkpoint = held(&[(0, 9), (2, 7)]);
        let (bytes, identity) = checkpoint.encode();
        let decoded = UnitCheckpoint::decode(&bytes, &identity, binding(4), 64).unwrap();
        assert_eq!(decoded, checkpoint);
        let other =
            |total| CheckpointBinding::new("test", &[1; 32], &[2; 32], &[4; 32], "scheme", total);
        for refused in [
            UnitCheckpoint::decode(&bytes, &identity, binding(5), 64),
            UnitCheckpoint::decode(&bytes, &identity, other(4), 64),
            UnitCheckpoint::decode(&bytes, &"0".repeat(64), binding(4), 64),
        ] {
            assert_eq!(refused.unwrap_err().detail, DETAIL_BINDING_MISMATCH);
        }
        let mut tampered = bytes.clone();
        *tampered.last_mut().unwrap() ^= 1;
        let resealed = CanonicalWriter::digest_bytes_hex(UNIT_CHECKPOINT_TAG, &tampered);
        let forged = UnitCheckpoint::decode(&tampered, &resealed, binding(4), 64).unwrap();
        assert_ne!(forged, checkpoint, "a consistently resealed edit is a different state");
        assert_eq!(
            UnitCheckpoint::decode(&bytes, &identity, binding(4), 2).unwrap_err().detail,
            DETAIL_MALFORMED
        );
    }

    #[test]
    fn duplicate_delivery_contributes_once_and_a_conflict_is_refused() {
        let mut checkpoint = held(&[(0, 9)]);
        assert_eq!(checkpoint.record(0, vec![9; 3]), Ok(Delivery::Duplicate));
        assert_eq!(
            checkpoint.record(0, vec![8; 3]).unwrap_err().detail,
            DETAIL_CONFLICTING_DELIVERY
        );
        assert_eq!(checkpoint.completed(), 1);
        let other = held(&[(0, 9), (1, 5)]);
        assert_eq!(checkpoint.merge(&other), Ok(1));
        assert_eq!(checkpoint.merge(&other), Ok(0));
        assert_eq!(checkpoint.completed(), 2);
        let conflicting = held(&[(1, 6)]);
        assert_eq!(checkpoint.merge(&conflicting).unwrap_err().detail, DETAIL_CONFLICTING_DELIVERY);
        assert_eq!(checkpoint.completed(), 2);
    }

    #[test]
    fn units_reduce_in_index_order_whatever_order_they_completed_in() {
        let mut checkpoint = UnitCheckpoint::new(binding(3));
        assert_eq!(checkpoint.pending(2), vec![0, 1]);
        for unit in [2, 0, 1] {
            checkpoint.record(unit, vec![u8::try_from(unit).unwrap()]).unwrap();
        }
        let payloads = checkpoint.ordered_payloads().unwrap();
        assert_eq!(payloads, vec![[0_u8].as_slice(), [1].as_slice(), [2].as_slice()]);
        assert!(held(&[(0, 1)]).ordered_payloads().is_none());
    }

    #[test]
    fn eligibility_refuses_shared_streams_completion_order_and_undivided_work() {
        let eligible = CheckpointEligibility {
            operation: "operation",
            work_unit: "unit",
            units: WorkUnitGuarantee::Indexed,
            streams: StreamGuarantee::PerUnit,
            reduction: ReductionGuarantee::OriginalUnitOrder,
            stages: &["restore", "units", "reduce"],
        };
        assert!(eligible.admit().is_ok());
        for refused in [
            CheckpointEligibility { streams: StreamGuarantee::Shared, ..eligible },
            CheckpointEligibility { reduction: ReductionGuarantee::CompletionOrder, ..eligible },
            CheckpointEligibility { units: WorkUnitGuarantee::Undivided, ..eligible },
        ] {
            assert_eq!(refused.admit().unwrap_err().detail, DETAIL_NOT_ELIGIBLE);
        }
    }
}
