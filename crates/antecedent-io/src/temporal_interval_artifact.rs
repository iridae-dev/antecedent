//! Internal replay artifact for the dependence-preserving temporal interval
//! (`dependent_temporal_interval`).
//!
//! Format version 1 (two steps; version 2 for any other number of steps, under its own
//! feature marker). **Internal**: the public interval route is not supported while the
//! interval's calibration is `not_measured`, so no public producer writes this artifact;
//! it exists so the interval's whole resampling is reproducible and checkable. The
//! artifact embeds the unit panel (snapshot id, unit ids, time ids and values), the
//! estimator, the resampling design, and the interval with every replicate: its
//! whole-unit replicate id, its unit-selection digest and its re-estimated point.
//! The calibration is recorded as `not_measured`; no coverage claim is made. A
//! consumer rebuilds the panel, re-runs the whole resampling and the whole
//! estimator on every replicate, and accepts only an interval identical to the
//! stored one, so a changed unit, time id, value or snapshot is refused even when
//! the artifact is resealed. An optional refresh receipt links the interval to the
//! refresh that produced its panel.

use crate::IoError;
use crate::temporal_initial_state_artifact::{InitialStateLawWire, hex64, mismatch};
use crate::temporal_refresh_artifact::ReceiptWire;
use antecedent_core::{ExecutionContext, IdentityDomain};
use antecedent_estimate::temporal_dependent_interval::{
    DependentInterval, DependentIntervalConfig, INTERVAL_CLAIM, IntervalMethod,
    ObservedStateSequence, SequenceHistory, TemporalEstimator, TemporalUnitPanel, UnitHistories,
    dependent_unit_interval,
};
use antecedent_estimate::temporal_initial_state::{
    FixedStateEffect, FixedStateQuery, InitialStateSpec, MarginalizedEffect, MarginalizedQuery,
};
use antecedent_estimate::temporal_refresh::RefreshReceipt;
use antecedent_io_core::unit_calibration::{LEGACY_WIRE_STATUS, is_v1_wire_status};
use serde::{Deserialize, Serialize};

/// The artifact format of a two-step panel.
pub const TEMPORAL_INTERVAL_ARTIFACT_VERSION: u32 = 1;
/// The feature marker of the two-step format.
pub const TEMPORAL_INTERVAL_ARTIFACT_FEATURE: &str = "temporal_dependent_interval_v1";
/// The artifact format of a panel with any other number of steps.
pub const TEMPORAL_INTERVAL_HORIZON_ARTIFACT_VERSION: u32 = 2;
/// The feature marker of that format.
pub const TEMPORAL_INTERVAL_HORIZON_ARTIFACT_FEATURE: &str = "temporal_dependent_interval_v2";
/// The artifact kind; a different kind is a different artifact.
pub const TEMPORAL_INTERVAL_ARTIFACT_KIND: &str =
    crate::artifact_kinds::TEMPORAL_DEPENDENT_INTERVAL;

const PREFIX: &str = "temporal_interval_artifact";

/// The format version and feature marker of a panel with `horizon` steps (`None` for a panel
/// without histories, which has the original layout).
fn layout(horizon: Option<usize>) -> (u32, &'static str) {
    if horizon.is_none_or(|steps| steps == 2) {
        (TEMPORAL_INTERVAL_ARTIFACT_VERSION, TEMPORAL_INTERVAL_ARTIFACT_FEATURE)
    } else {
        (TEMPORAL_INTERVAL_HORIZON_ARTIFACT_VERSION, TEMPORAL_INTERVAL_HORIZON_ARTIFACT_FEATURE)
    }
}

/// Bounds a consumer imposes. Nothing the artifact stores raises them. The default sets no count
/// of its own: the bytes the reading context admits bound the panel, and its fit work limit
/// bounds the replay.
#[derive(Clone, Copy, Debug)]
pub struct TemporalIntervalConsumeLimits {
    /// Most units a panel may carry.
    pub max_units: usize,
    /// Most complete histories over all units.
    pub max_histories: usize,
    /// Most replicates the replay will run.
    pub max_replicates: usize,
}

impl Default for TemporalIntervalConsumeLimits {
    fn default() -> Self {
        Self { max_units: usize::MAX, max_histories: usize::MAX, max_replicates: usize::MAX }
    }
}

/// One complete history on the wire: the two-step fields `s0, a1, l2, a2, y`, or the
/// `actions` and `covariates` lists of any other number of steps.
pub use antecedent_io_core::temporal_recalc_artifact::TemporalHistoryWire as HistoryWire;

/// One repeated unit on the wire.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct UnitWire {
    /// Stable unit id.
    pub unit_id: u64,
    /// The unit's histories, strictly increasing in time.
    pub histories: Vec<HistoryWire>,
}

/// The unit panel on the wire.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct UnitPanelWire {
    /// Snapshot id.
    pub snapshot_id: String,
    /// The units in declared order.
    pub units: Vec<UnitWire>,
}

impl UnitPanelWire {
    /// Encode a panel.
    #[must_use]
    pub fn from_panel(panel: &TemporalUnitPanel) -> Self {
        Self {
            snapshot_id: panel.snapshot_id().into(),
            units: panel
                .units()
                .iter()
                .map(|unit| UnitWire {
                    unit_id: unit.unit_id,
                    histories: unit
                        .histories
                        .iter()
                        .map(|h| HistoryWire {
                            time_id: h.time_id,
                            s0: h.s0,
                            actions: h.actions.clone(),
                            covariates: h.covariates.clone(),
                            y: h.y,
                        })
                        .collect(),
                })
                .collect(),
        }
    }

    /// Rebuild the panel through the core's own validation.
    ///
    /// # Errors
    /// The core's `temporal_interval.unknown_units` refusals.
    pub fn to_panel(&self) -> Result<TemporalUnitPanel, IoError> {
        let units = self
            .units
            .iter()
            .map(|unit| UnitHistories {
                unit_id: unit.unit_id,
                histories: unit
                    .histories
                    .iter()
                    .map(|h| SequenceHistory {
                        time_id: h.time_id,
                        s0: h.s0,
                        actions: h.actions.clone(),
                        covariates: h.covariates.clone(),
                        y: h.y,
                    })
                    .collect(),
            })
            .collect();
        Ok(TemporalUnitPanel::new(self.snapshot_id.clone(), Some(units))?)
    }
}

/// The estimator the interval re-runs on every replicate.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct IntervalEstimatorWire {
    /// `observed_initial_state`, `fixed_initial_state` or `marginalized_initial_state`.
    pub kind: String,
    /// The action of each step.
    pub sequence: Vec<u32>,
    /// The fixed state (kind `fixed_initial_state` only).
    pub state: Option<u32>,
    /// The target law (kind `marginalized_initial_state` only).
    pub law: Option<InitialStateLawWire>,
}

impl IntervalEstimatorWire {
    /// The estimator over the panel's observed initial-state law.
    #[must_use]
    pub fn observed(sequence: impl Into<Vec<u32>>) -> Self {
        Self {
            kind: ObservedStateSequence::LABEL.into(),
            sequence: sequence.into(),
            state: None,
            law: None,
        }
    }

    /// The fixed-state estimator.
    #[must_use]
    pub fn fixed(query: &FixedStateQuery) -> Self {
        Self {
            kind: FixedStateEffect::LABEL.into(),
            sequence: query.sequence.clone(),
            state: Some(query.s0),
            law: None,
        }
    }

    /// The target-marginal estimator.
    #[must_use]
    pub fn marginalized(sequence: impl Into<Vec<u32>>, query: &MarginalizedQuery) -> Self {
        Self {
            kind: MarginalizedEffect::LABEL.into(),
            sequence: sequence.into(),
            state: None,
            law: Some(InitialStateLawWire::from_law(query.law())),
        }
    }

    /// Rebuild the estimator, refusing a kind with the wrong companion fields.
    ///
    /// # Errors
    /// A foreign kind, a missing or extra field, or a source-labelled law.
    pub fn to_estimator(&self) -> Result<Box<dyn TemporalEstimator>, IoError> {
        match (self.kind.as_str(), self.state, &self.law) {
            (ObservedStateSequence::LABEL, None, None) => {
                Ok(Box::new(antecedent_estimate::temporal_dependent_interval::BalancedTemporalEstimator::Observed(ObservedStateSequence { sequence: self.sequence.clone() })))
            }
            (FixedStateEffect::LABEL, Some(s0), None) => {
                Ok(Box::new(antecedent_estimate::temporal_dependent_interval::BalancedTemporalEstimator::Fixed(FixedStateQuery { sequence: self.sequence.clone(), s0 })))
            }
            (MarginalizedEffect::LABEL, None, Some(law)) => {
                let query = MarginalizedQuery::new(
                    self.sequence.clone(),
                    InitialStateSpec::Law(law.to_law_unchecked()?),
                )?;
                law.check_digest(query.law())?;
                Ok(Box::new(antecedent_estimate::temporal_dependent_interval::BalancedTemporalEstimator::Marginalized(query)))
            }
            _ => Err(mismatch(PREFIX, "estimator")),
        }
    }
}

/// The resampling design on the wire.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct IntervalConfigWire {
    /// Replicates.
    pub replicates: u64,
    /// Seed of the replicate stream.
    pub seed: u64,
    /// Two-sided level.
    pub level: f64,
    /// `studentized` for direct intervals; checked paired effects also use
    /// `percentile` or `basic` through their separate source-bound receipt.
    pub method: String,
    /// Fewest units.
    pub min_units: u64,
    /// Largest tolerated fraction of failed replicates.
    pub max_failed_fraction: f64,
}

fn method_label(method: IntervalMethod) -> &'static str {
    match method {
        IntervalMethod::Percentile => "percentile",
        IntervalMethod::Basic => "basic",
        IntervalMethod::Studentized => "studentized",
    }
}

impl IntervalConfigWire {
    /// Encode a design.
    #[must_use]
    pub fn from_config(config: &DependentIntervalConfig) -> Self {
        Self {
            replicates: config.replicates as u64,
            seed: config.seed,
            level: config.level,
            method: method_label(config.method).into(),
            min_units: config.min_units as u64,
            max_failed_fraction: config.max_failed_fraction,
        }
    }

    /// Decode a design.
    ///
    /// # Errors
    /// A foreign method label or a count that does not fit.
    pub fn to_config(&self) -> Result<DependentIntervalConfig, IoError> {
        let method = match self.method.as_str() {
            "percentile" => IntervalMethod::Percentile,
            "basic" => IntervalMethod::Basic,
            "studentized" => IntervalMethod::Studentized,
            _ => return Err(mismatch(PREFIX, "config")),
        };
        let (Ok(replicates), Ok(min_units)) =
            (usize::try_from(self.replicates), usize::try_from(self.min_units))
        else {
            return Err(mismatch(PREFIX, "config"));
        };
        Ok(DependentIntervalConfig {
            replicates,
            seed: self.seed,
            level: self.level,
            method,
            min_units,
            max_failed_fraction: self.max_failed_fraction,
        })
    }
}

/// One replicate on the wire.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ReplicateWire {
    /// Replicate index.
    pub index: u64,
    /// Whole-unit replicate id.
    pub replicate_id: u64,
    /// Digest of the drawn unit ids, in draw order.
    pub selection_digest: u64,
    /// The re-estimated point; `None` when the replicate failed.
    pub point: Option<f64>,
}

/// Original and per-resample variance receipt of the balanced bootstrap-t method.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StudentizationWire {
    /// Original standard error.
    pub standard_error: f64,
    /// Original unit scores.
    pub unit_scores: Vec<f64>,
    /// Aligned resample standard errors.
    pub replicate_standard_errors: Vec<Option<f64>>,
    /// Aligned centered studentized pivots.
    pub pivots: Vec<Option<f64>>,
}

/// The stored interval.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct IntervalResultWire {
    /// Estimand label of the estimator.
    pub estimand: String,
    /// Point estimate on the original panel.
    pub point: f64,
    /// Lower bound.
    pub lower: f64,
    /// Upper bound.
    pub upper: f64,
    /// Nominal level.
    pub level: f64,
    /// Construction.
    pub method: String,
    /// The checked paired-effect receipt omits this field for percentile/basic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub studentization: Option<StudentizationWire>,
    /// Every replicate, in order.
    pub replicates: Vec<ReplicateWire>,
    /// Replicates dropped as failed.
    pub failed: u64,
    /// Units of the panel.
    pub units: u64,
    /// Snapshot id of the panel.
    pub snapshot_id: String,
    /// Identity of the panel (hex).
    pub panel_digest: String,
    /// Seed.
    pub seed: u64,
    /// Always the engine's claim: dependence preserved, calibration `not_measured`.
    pub claim: String,
    /// Historical calibration annotation carried by the v1 artifact.
    pub calibration: String,
    /// Digest over every replicate id, selection digest and point (hex).
    pub replicate_digest: String,
}

impl IntervalResultWire {
    /// Encode an interval.
    #[must_use]
    pub fn from_interval(interval: &DependentInterval) -> Self {
        Self {
            estimand: interval.estimand.into(),
            point: interval.point,
            lower: interval.lower,
            upper: interval.upper,
            level: interval.level,
            method: method_label(interval.method).into(),
            studentization: interval.studentization.as_ref().map(|receipt| StudentizationWire {
                standard_error: receipt.standard_error,
                unit_scores: receipt.unit_scores.clone(),
                replicate_standard_errors: receipt.replicate_standard_errors.clone(),
                pivots: receipt.pivots.clone(),
            }),
            replicates: interval
                .replicates
                .iter()
                .map(|r| ReplicateWire {
                    index: r.index as u64,
                    replicate_id: r.replicate_id,
                    selection_digest: r.selection_digest,
                    point: r.point,
                })
                .collect(),
            failed: interval.failed as u64,
            units: interval.units as u64,
            snapshot_id: interval.snapshot_id.clone(),
            panel_digest: hex64(interval.panel_digest),
            seed: interval.seed,
            claim: interval.claim.into(),
            calibration: LEGACY_WIRE_STATUS.into(),
            replicate_digest: hex64(interval.replicate_digest()),
        }
    }
}

/// The versioned internal interval artifact.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TemporalIntervalArtifactWire {
    /// Format version.
    pub version: u32,
    /// Required feature marker.
    pub required_features: Vec<String>,
    /// Artifact kind.
    pub kind: String,
    /// The estimator.
    pub estimator: IntervalEstimatorWire,
    /// The unit panel.
    pub panel: UnitPanelWire,
    /// The resampling design.
    pub config: IntervalConfigWire,
    /// The interval and every replicate.
    pub result: IntervalResultWire,
    /// The refresh that produced the panel, when there was one.
    pub refresh_receipt: Option<ReceiptWire>,
    /// Seal over every field above.
    pub seal: String,
}

impl TemporalIntervalArtifactWire {
    /// Build the artifact of an interval computed on `panel`, and replay it once.
    ///
    /// # Errors
    /// An interval that is not this panel's, a bad link, or an encoding failure.
    pub fn checked(
        panel: &TemporalUnitPanel,
        estimator: IntervalEstimatorWire,
        config: &DependentIntervalConfig,
        interval: &DependentInterval,
        refresh_receipt: Option<&RefreshReceipt>,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        if config.method != IntervalMethod::Studentized
            || interval.method != IntervalMethod::Studentized
        {
            return Err(mismatch(PREFIX, "retired_method"));
        }
        if interval.panel_digest != panel.digest() || interval.snapshot_id != panel.snapshot_id() {
            return Err(mismatch(PREFIX, "foreign_interval"));
        }
        let (version, feature) = layout(panel.horizon());
        let mut wire = Self {
            version,
            required_features: vec![feature.into()],
            kind: TEMPORAL_INTERVAL_ARTIFACT_KIND.into(),
            estimator,
            panel: UnitPanelWire::from_panel(panel),
            config: IntervalConfigWire::from_config(config),
            result: IntervalResultWire::from_interval(interval),
            refresh_receipt: refresh_receipt.map(ReceiptWire::from_receipt),
            seal: String::new(),
        };
        wire.seal = wire.compute_seal()?;
        wire.verify(&TemporalIntervalConsumeLimits::default(), ctx)?;
        Ok(wire)
    }

    /// The seal these fields imply. A consumer never trusts it.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn compute_seal(&self) -> Result<String, IoError> {
        let mut body = self.clone();
        body.seal = String::new();
        crate::digest_hex(
            IdentityDomain::TransportCertificate,
            &("temporal_interval_seal_v1", body),
        )
    }

    /// Encode as CBOR.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        crate::to_cbor(self).and_then(|bytes| {
            antecedent_io_core::compiled_study::export_family_artifact(
                FAMILY_KIND,
                &[&self.seal],
                &bytes,
            )
        })
    }

    /// Decode, refusing any other version, feature or kind first.
    ///
    /// # Errors
    /// An unsupported version, a decoding failure, or a foreign feature or kind.
    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> {
        let family = antecedent_io_core::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let wire: Self = crate::decode_with_version(bytes, |version| {
            if version == TEMPORAL_INTERVAL_ARTIFACT_VERSION
                || version == TEMPORAL_INTERVAL_HORIZON_ARTIFACT_VERSION
            {
                Ok(())
            } else {
                Err(IoError::UnsupportedVersion { version })
            }
        })?;
        let feature = if wire.version == TEMPORAL_INTERVAL_ARTIFACT_VERSION {
            TEMPORAL_INTERVAL_ARTIFACT_FEATURE
        } else {
            TEMPORAL_INTERVAL_HORIZON_ARTIFACT_FEATURE
        };
        if wire.required_features != [feature] || wire.kind != TEMPORAL_INTERVAL_ARTIFACT_KIND {
            return Err(mismatch(PREFIX, "unsupported_semantics"));
        }
        Ok(wire)
    }

    /// [`Self::decode`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::decode`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn decode_expecting(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, Self::decode)
    }

    fn check_limits(&self, limits: &TemporalIntervalConsumeLimits) -> Result<(), IoError> {
        let histories: usize = self.panel.units.iter().map(|u| u.histories.len()).sum();
        let replicates = usize::try_from(self.config.replicates).unwrap_or(usize::MAX);
        if self.panel.units.len() > limits.max_units
            || histories > limits.max_histories
            || replicates > limits.max_replicates
        {
            return Err(mismatch(PREFIX, "limits_exceeded"));
        }
        Ok(())
    }

    /// Re-run the whole resampling from the embedded panel and compare.
    ///
    /// # Errors
    /// A changed seal, a foreign calibration or claim, a refresh receipt that is not
    /// the panel's, the core's refusals on the rebuilt panel or design, or an interval
    /// the replay does not reproduce bit for bit.
    pub fn verify(
        &self,
        limits: &TemporalIntervalConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<DependentInterval, IoError> {
        if self.compute_seal()? != self.seal {
            return Err(mismatch(PREFIX, "seal"));
        }
        self.check_limits(limits)?;
        if !is_v1_wire_status(&self.result.calibration) || self.result.claim != INTERVAL_CLAIM {
            return Err(mismatch(PREFIX, "calibration"));
        }
        let panel = self.panel.to_panel()?;
        if layout(panel.horizon()).0 != self.version {
            return Err(mismatch(PREFIX, "version"));
        }
        if let Some(receipt) = &self.refresh_receipt {
            let receipt = receipt.to_receipt()?;
            receipt.verify()?;
            if receipt.new_snapshot_id != panel.snapshot_id() {
                return Err(mismatch(PREFIX, "refresh_link"));
            }
        }
        let estimator = self.estimator.to_estimator()?;
        let config = self.config.to_config()?;
        if config.method != IntervalMethod::Studentized {
            return Err(mismatch(PREFIX, "retired_method"));
        }
        let replayed = dependent_unit_interval(&panel, &*estimator, &config, ctx)?;
        let mut replayed_wire = IntervalResultWire::from_interval(&replayed);
        replayed_wire.calibration.clone_from(&self.result.calibration);
        if crate::to_cbor(&replayed_wire)? != crate::to_cbor(&self.result)? {
            return Err(mismatch(PREFIX, "interval_replay"));
        }
        Ok(replayed)
    }

    /// Decode and replay.
    ///
    /// # Errors
    /// As [`Self::decode`] and [`Self::verify`], and `execution_resource_limit` when the bytes
    /// exceed the byte ceiling or the memory limit of `ctx`.
    pub fn consume(
        bytes: &[u8],
        limits: &TemporalIntervalConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(Self, DependentInterval), IoError> {
        // Every stored count is bounded by the bytes that hold it, so the byte ceiling of the
        // context is checked before anything is decoded and the memory the decode needs is
        // admitted before it is allocated.
        let over = |message: String| IoError::Refused {
            code: antecedent_core::reason_code!("execution_resource_limit"),
            message: format!(
                "{}: {message}; next attempt: raise the memory limit",
                antecedent_core::reason_details::temporal_interval::EXECUTION_BUDGET_EXCEEDED
            ),
        };
        let ceiling = antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx);
        if bytes.len() > ceiling {
            return Err(over(format!(
                "the artifact of {} bytes exceeds the byte ceiling {ceiling} of the execution \
                 context",
                bytes.len()
            )));
        }
        let _admitted = antecedent_io_core::artifact_admission::admit_artifact(ctx, bytes)
            .map_err(|error| match error {
                cancelled @ IoError::Admission(
                    antecedent_core::execution::AdmissionError::Cancelled,
                ) => cancelled,
                other => over(format!("the execution context cannot hold the artifact ({other})")),
            })?;
        let wire = Self::decode(bytes)?;
        let replayed = wire.verify(limits, ctx)?;
        Ok((wire, replayed))
    }

    /// [`Self::consume`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn consume_expecting(
        bytes: &[u8],
        limits: &TemporalIntervalConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<(Self, DependentInterval), IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume(bytes, limits, ctx)
        })
    }
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "temporal_interval";

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn temporal_interval_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            TemporalIntervalArtifactWire::consume(
                support::bytes(),
                &TemporalIntervalConsumeLimits::default(),
                &ctx,
            ),
            TemporalIntervalArtifactWire::consume_expecting(
                support::bytes(),
                &TemporalIntervalConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            TemporalIntervalArtifactWire::consume_expecting(
                support::bytes(),
                &TemporalIntervalConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            TemporalIntervalArtifactWire::decode(support::bytes()),
            TemporalIntervalArtifactWire::decode_expecting(
                support::bytes(),
                &support::matching_container(),
            ),
            TemporalIntervalArtifactWire::decode_expecting(support::bytes(), &support::other()),
        );
    }
}
