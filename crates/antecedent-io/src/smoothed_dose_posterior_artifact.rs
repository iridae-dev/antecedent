//! Independent artifact for the unsupported Bayesian smoothed dose-response transport grid.
//!
//! Format version 1 (`bayesian_smoothed_dose_v1`). The artifact stores the selection diagram,
//! the smoothed-dose query, the transport certificate the posterior ran under, the rows, and
//! the declared outcome model (dose-by-covariate basis, coefficient prior scales, residual
//! prior, window floor, draws and seed). The stored result is the joint posterior of
//! `psi_h(a)` over the grid: posterior mean and equal-tailed 95% credible interval of every
//! grid dose, the joint covariance across the grid, and the exact Gaussian moments when the
//! residual variance is known. It is a posterior for an outcome-model likelihood with
//! calibration `not_measured`; it is not supported.
//!
//! A consumer trusts nothing in the result. It re-derives the transport certificate from the
//! stored graph and query and requires the stored certificate record to match, then
//! recomputes the posterior from the stored rows and seed and accepts only a result that is
//! identical, bit for bit, to the stored one. Premises and data digests guard the stored
//! values against unsealed edits; a re-sealed edit is caught by the replay.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::bayesian_posterior_row_artifact::{
    POSTERIOR_ROW_ARTIFACT_VERSION, POSTERIOR_ROW_UNCERTAINTY, PosteriorRowArtifactError,
    PosteriorRowConsumeLimits, PosteriorRowResultWire, ResidualPriorWire, from_estimation,
};
use crate::learned_continuous_artifact::CertificateRecord;
use crate::smoothed_dose_artifact::SmoothedDoseQueryWire;
use crate::{IoError, admg_from_wire, admg_to_wire, wire::AdmgWire};
use antecedent_core::execution::{AdmissionError, AdmissionLease};
use antecedent_core::{IdentityDomain, SmoothedDoseTransportQuery, VariableId};
use antecedent_estimate::SmoothedDoseInput;
use antecedent_estimate::smoothed_dose::DoseBasis;
use antecedent_estimate::smoothed_dose_posterior::{
    SmoothedDosePosteriorModel, smoothed_dose_posterior,
};
use antecedent_identify::{TransportIdentification, TransportIdentifier};
use antecedent_io_core::unit_calibration::is_v1_wire_status;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The artifact format this reader writes and accepts.
pub const SMOOTHED_DOSE_POSTERIOR_ARTIFACT_VERSION: u32 = POSTERIOR_ROW_ARTIFACT_VERSION;
/// The feature marker of the accepted format.
pub const SMOOTHED_DOSE_POSTERIOR_ARTIFACT_FEATURE: &str = "bayesian_smoothed_dose_v1";
/// Estimator id of the smoothed dose-response posterior.
pub const SMOOTHED_DOSE_POSTERIOR_ESTIMATOR: &str = "bayesian.smoothed_dose";

/// The declared outcome model and posterior sample of the smoothed dose posterior.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SmoothedDosePosteriorModelWire {
    /// Dose-by-covariate basis of `mu(t, x)`.
    pub basis: DoseBasis,
    /// Prior scale of the intercept.
    pub intercept_scale: f64,
    /// Prior scale of every other coefficient.
    pub coefficient_scale: f64,
    /// Residual-variance prior.
    pub residual: ResidualPriorWire,
    /// Fewest source rows inside every grid window.
    pub min_local_rows: usize,
    /// Posterior draws.
    pub draws: usize,
    /// Seed of the draws.
    pub seed: u64,
}

/// Everything a public producer stores: premises, rows, the model and the posterior.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SmoothedDosePosteriorArtifactWire {
    /// [`SMOOTHED_DOSE_POSTERIOR_ARTIFACT_VERSION`].
    pub version: u32,
    /// Required semantics.
    pub required_features: Vec<String>,
    /// Original static graph coordinates.
    pub graph: AdmgWire,
    /// Variables whose mechanisms differ.
    pub selections: Vec<u32>,
    /// The smoothed-dose query.
    pub query: SmoothedDoseQueryWire,
    /// Name of every graph coordinate, bound into the digests.
    pub variable_names: Vec<String>,
    /// The certificate the posterior ran under.
    pub certificate: CertificateRecord,
    /// Rows and the sampling design.
    pub input: SmoothedDoseInput,
    /// The declared outcome model.
    pub model: SmoothedDosePosteriorModelWire,
    /// The joint posterior over the grid.
    pub result: PosteriorRowResultWire,
    /// Digest of the canonical premises.
    pub premises_digest: String,
    /// Digest of the rows.
    pub data_digest: String,
    /// Admission funding the retained rows and result; released with the last clone.
    #[serde(skip)]
    retention: Option<Arc<AdmissionLease>>,
}

/// Everything a public producer hands to [`SmoothedDosePosteriorArtifactWire::checked`].
pub struct SmoothedDosePosteriorArtifactInput<'a> {
    /// The static graph.
    pub graph: &'a antecedent_graph::Admg,
    /// Selection targets of the diagram.
    pub selections: Vec<u32>,
    /// The smoothed-dose query.
    pub query: &'a SmoothedDoseTransportQuery,
    /// Name of every graph coordinate; empty when the caller binds none.
    pub variable_names: &'a [String],
    /// The identification the posterior runs under.
    pub identification: &'a TransportIdentification,
    /// Rows and sampling design.
    pub input: &'a SmoothedDoseInput,
    /// The declared outcome model.
    pub model: SmoothedDosePosteriorModelWire,
}

#[derive(Serialize)]
struct PremisesView<'a> {
    tag: &'static str,
    graph: AdmgWire,
    selections: &'a [u32],
    query: &'a SmoothedDoseQueryWire,
    certificate: &'a CertificateRecord,
    model: &'a SmoothedDosePosteriorModelWire,
    features: &'a [u32],
    variable_names: &'a [String],
}

#[derive(Serialize)]
struct DataView<'a> {
    tag: &'static str,
    covariates: &'a [Vec<f64>],
    outcome: &'a [f64],
    dose: &'a [f64],
    source: &'a [bool],
}

type Refusal = PosteriorRowArtifactError;

fn invalid(detail: &str, message: impl Into<String>) -> Refusal {
    Refusal::Refused {
        code: antecedent_core::reason_code!("invalid_argument"),
        detail: detail.to_owned(),
        message: message.into(),
    }
}

fn render(
    query: &SmoothedDoseTransportQuery,
    model: &SmoothedDosePosteriorModelWire,
    posterior: &antecedent_estimate::smoothed_dose_posterior::SmoothedDosePosterior,
) -> PosteriorRowResultWire {
    let coordinates = query.grid.iter().map(|dose| format!("psi_h({dose})")).collect();
    let mut result = PosteriorRowResultWire::new(
        SMOOTHED_DOSE_POSTERIOR_ESTIMATOR,
        "smoothed_dose_response_transport_grid".to_owned(),
        coordinates,
        posterior.n_draws,
    )
    .with_intervals(posterior.mean.clone(), &posterior.interval_95);
    result.covariance = Some(posterior.covariance.clone());
    result.exact_mean.clone_from(&posterior.exact_mean);
    result.exact_covariance.clone_from(&posterior.exact_covariance);
    result.vectors.insert("grid".to_owned(), posterior.grid.clone());
    for (name, value) in [
        ("source_rows", posterior.source_rows),
        ("target_rows", posterior.target_rows),
        ("minimum_local_rows", posterior.minimum_local_rows),
    ] {
        result.extras.insert(name.to_owned(), f64::from(u32::try_from(value).unwrap_or(u32::MAX)));
    }
    result.extras.insert("bandwidth".to_owned(), query.bandwidth);
    result.extras.insert(
        "draws_requested".to_owned(),
        f64::from(u32::try_from(model.draws).unwrap_or(u32::MAX)),
    );
    result
}

/// Run the posterior on checked premises and render its result.
fn evaluate(
    identification: &TransportIdentification,
    query: &SmoothedDoseTransportQuery,
    input: &SmoothedDoseInput,
    model: &SmoothedDosePosteriorModelWire,
) -> Result<PosteriorRowResultWire, Refusal> {
    let declared = SmoothedDosePosteriorModel {
        basis: &model.basis,
        intercept_scale: model.intercept_scale,
        coefficient_scale: model.coefficient_scale,
        residual: model.residual.into(),
        min_local_rows: model.min_local_rows,
        draws: model.draws,
        seed: model.seed,
    };
    let posterior = smoothed_dose_posterior(identification, query, input, &declared)
        .map_err(|error| from_estimation(error, "smoothed_dose_posterior"))?;
    let result = render(query, model, &posterior);
    if !result.all_finite() {
        return Err(Refusal::Refused {
            code: antecedent_core::reason_code!("transport_numerical_failure"),
            detail: "bayesian_row.non_finite_result".to_owned(),
            message: "the posterior produced a non-finite value".to_owned(),
        });
    }
    Ok(result)
}

fn cancelled() -> Refusal {
    Refusal::Refused {
        code: antecedent_core::reason_code!("transport_budget_cancel"),
        detail: antecedent_core::reason_details::smoothed_dose_posterior::CANCELLED.into(),
        message: "posterior artifact execution cancelled".into(),
    }
}

/// Conservative bytes the retained wire holds after the posterior is dropped: the cloned
/// rows, the stored grid result (per-dose summaries and two grid-squared covariances) and
/// the variable names. `None` when the count does not fit in a `u64`.
fn retained_wire_bytes(input: &SmoothedDoseInput, grid: usize, names: &[String]) -> Option<u64> {
    let columns = input.covariates.len().checked_add(5)?;
    let rows = input.source.len().checked_mul(columns.checked_mul(8)?.checked_add(1)?)?;
    let summaries = grid.checked_mul(96)?;
    let covariances = grid.checked_mul(grid)?.checked_mul(16)?;
    let names = names.iter().try_fold(0usize, |sum, name| sum.checked_add(name.len() + 24))?;
    let total = rows
        .checked_add(summaries)?
        .checked_add(covariances)?
        .checked_add(names)?
        .checked_add(4096)?;
    u64::try_from(total).ok()
}

/// Quote and retain one posterior wire under the caller's admission pool.
fn retain_wire(
    input: &SmoothedDoseInput,
    grid: usize,
    names: &[String],
    ctx: &antecedent_core::ExecutionContext,
) -> Result<Arc<AdmissionLease>, Refusal> {
    let bytes = retained_wire_bytes(input, grid, names).ok_or_else(|| exhausted(None))?;
    Ok(Arc::new(ctx.acquire_admission(0, bytes).map_err(|e| exhausted(Some(e)))?))
}

/// A refusal for retained-result admission; operational exhaustion, never a causal verdict.
fn exhausted(error: Option<AdmissionError>) -> Refusal {
    match error {
        Some(AdmissionError::Cancelled) => cancelled(),
        other => Refusal::Refused {
            code: antecedent_core::reason_code!("transport_budget_cancel"),
            detail: antecedent_core::reason_details::smoothed_dose_posterior::RESOURCE_LIMIT
                .to_owned(),
            message: format!(
                "the retained posterior artifact is not funded by the admission pool{}. Next \
                 attempt: fewer rows or grid doses, or a larger memory limit",
                other.map_or_else(String::new, |error| format!(" ({error})"))
            ),
        },
    }
}

impl SmoothedDosePosteriorArtifactWire {
    /// Build an artifact from checked premises, run the posterior and verify the result.
    ///
    /// # Errors
    /// The premises do not encode, or the posterior refuses its inputs (an uncertified
    /// identification, a window outside the declared support, thin local support, an
    /// invalid prior or draw count).
    pub fn checked(input: SmoothedDosePosteriorArtifactInput<'_>) -> Result<Self, Refusal> {
        Self::build(input, None)
    }

    fn build(
        input: SmoothedDosePosteriorArtifactInput<'_>,
        retention: Option<Arc<AdmissionLease>>,
    ) -> Result<Self, Refusal> {
        let undecodable = |e: IoError| Refusal::Undecodable(e.to_string());
        let certificate =
            CertificateRecord::from_identification(input.identification).map_err(|message| {
                invalid(
                    antecedent_core::reason_details::smoothed_dose_posterior::NOT_CERTIFIED,
                    message,
                )
            })?;
        let result = evaluate(input.identification, input.query, input.input, &input.model)?;
        let mut wire = Self {
            version: SMOOTHED_DOSE_POSTERIOR_ARTIFACT_VERSION,
            required_features: vec![SMOOTHED_DOSE_POSTERIOR_ARTIFACT_FEATURE.to_owned()],
            graph: admg_to_wire(input.graph).map_err(undecodable)?,
            selections: input.selections,
            query: SmoothedDoseQueryWire::from_query(input.query),
            variable_names: input.variable_names.to_vec(),
            certificate,
            input: input.input.clone(),
            model: input.model,
            result,
            premises_digest: String::new(),
            data_digest: String::new(),
            retention,
        };
        wire.premises_digest = wire.expected_premises_digest().map_err(undecodable)?;
        wire.data_digest = wire.expected_data_digest().map_err(undecodable)?;
        wire.validate_shape()?;
        Ok(wire)
    }

    /// Build under the caller's numerical admission and cancellation authority.
    ///
    /// # Errors
    /// The same refusals as [`Self::checked`], including cancelled or unfunded work.
    pub fn checked_with_context(
        input: SmoothedDosePosteriorArtifactInput<'_>,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, Refusal> {
        if ctx.cancellation.is_cancelled() {
            return Err(cancelled());
        }
        let retention =
            retain_wire(input.input, input.query.grid.len(), input.variable_names, ctx)?;
        antecedent_core::numerical_admission::with_context(ctx, || {
            Self::build(input, Some(retention))
        })
    }

    /// The premises digest this artifact's stored premises hash to.
    ///
    /// # Errors
    /// Canonical encoding failure.
    pub fn expected_premises_digest(&self) -> Result<String, IoError> {
        let mut graph = self.graph.clone();
        graph.directed =
            antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.directed));
        graph.bidirected =
            antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.bidirected));
        crate::digest_hex(
            IdentityDomain::TransportCertificate,
            &PremisesView {
                tag: "bayesian_smoothed_dose_premises_v1",
                graph,
                selections: &self.selections,
                query: &self.query,
                certificate: &self.certificate,
                model: &self.model,
                features: &self.input.features,
                variable_names: &self.variable_names,
            },
        )
    }

    /// The data digest the stored rows hash to.
    ///
    /// # Errors
    /// Canonical encoding failure.
    pub fn expected_data_digest(&self) -> Result<String, IoError> {
        crate::digest_hex(
            IdentityDomain::TransportCertificate,
            &DataView {
                tag: "bayesian_smoothed_dose_data_v1",
                covariates: &self.input.covariates,
                outcome: &self.input.outcome,
                dose: &self.input.dose,
                source: &self.input.source,
            },
        )
    }

    fn validate_shape(&self) -> Result<(), Refusal> {
        let unsupported = Refusal::UnsupportedSemantics;
        if self.required_features != [SMOOTHED_DOSE_POSTERIOR_ARTIFACT_FEATURE] {
            return Err(unsupported("required features"));
        }
        let result = &self.result;
        let width = result.coordinates.len();
        if result.estimator != SMOOTHED_DOSE_POSTERIOR_ESTIMATOR
            || result.uncertainty != POSTERIOR_ROW_UNCERTAINTY
            || !is_v1_wire_status(&result.calibration)
            || result.supported
        {
            return Err(unsupported("this row publishes an unsupported posterior"));
        }
        let square =
            |values: &Option<Vec<f64>>| values.as_ref().is_none_or(|v| v.len() == width * width);
        if width != self.query.grid.len()
            || result.mean.len() != width
            || result.lower.len() != width
            || result.upper.len() != width
            || !square(&result.covariance)
            || !square(&result.exact_covariance)
            || result.exact_mean.as_ref().is_some_and(|v| v.len() != width)
        {
            return Err(unsupported("result shape"));
        }
        Ok(())
    }

    /// Encode as CBOR.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        crate::to_cbor(self).and_then(|bytes| {
            antecedent_io_core::compiled_study::export_family_artifact(
                FAMILY_KIND,
                &[&self.premises_digest, &self.data_digest],
                &bytes,
            )
        })
    }

    /// Decode, refusing any other version before the payload is interpreted.
    ///
    /// # Errors
    /// [`IoError::UnsupportedVersion`], or a decoding or shape failure.
    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> {
        let family = antecedent_io_core::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let wire: Self = crate::decode_with_version(bytes, |version| {
            if version == SMOOTHED_DOSE_POSTERIOR_ARTIFACT_VERSION {
                Ok(())
            } else {
                Err(IoError::UnsupportedVersion { version })
            }
        })?;
        wire.validate_shape()?;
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

    fn check_limits(&self, limits: &PosteriorRowConsumeLimits) -> Result<(), Refusal> {
        if limits.max_rows.is_some_and(|max| self.input.source.len() > max) {
            return Err(Refusal::LimitsExceeded("rows"));
        }
        if limits
            .max_points
            .is_some_and(|max| self.query.grid.len() > max || self.input.features.len() > max)
        {
            return Err(Refusal::LimitsExceeded("grid doses or covariates"));
        }
        Ok(())
    }

    /// Re-derive the certificate from the stored graph and query, then recompute the
    /// posterior from the stored rows.
    fn replay(&self) -> Result<(PosteriorRowResultWire, TransportIdentification), Refusal> {
        let undecodable = |e: IoError| Refusal::Undecodable(e.to_string());
        let graph = admg_from_wire(&self.graph).map_err(undecodable)?;
        let diagram = antecedent_graph::SelectionDiagram::try_new(
            graph,
            self.selections.iter().map(|v| VariableId::from_raw(*v)).collect::<Vec<_>>(),
        )
        .map_err(|e| {
            invalid(
                antecedent_core::reason_details::smoothed_dose_posterior::INVALID_GRAPH,
                e.to_string(),
            )
        })?;
        let query = self
            .query
            .to_query()
            .map_err(|error| from_estimation(error, "smoothed_dose_posterior"))?;
        let id = TransportIdentifier::new().identify(&diagram, &query.transport_query()).map_err(
            |e| {
                invalid(
                    antecedent_core::reason_details::smoothed_dose_posterior::NOT_CERTIFIED,
                    e.to_string(),
                )
            },
        )?;
        match CertificateRecord::from_identification(&id) {
            Ok(record) if record == self.certificate => {}
            Ok(_) => {
                return Err(invalid(
                    antecedent_core::reason_details::smoothed_dose_posterior::CERTIFICATE_MISMATCH,
                    "the stored certificate differs from the one the graph and query derive",
                ));
            }
            Err(message) => {
                return Err(invalid(
                    antecedent_core::reason_details::smoothed_dose_posterior::NOT_CERTIFIED,
                    message,
                ));
            }
        }
        let result = evaluate(&id, &query, &self.input, &self.model)?;
        Ok((result, id))
    }

    /// Consume under the caller's numerical admission and cancellation authority.
    ///
    /// # Errors
    /// The same refusals as [`Self::consume_typed`], including cancelled or unfunded work.
    pub fn consume_typed_with_context(
        bytes: &[u8],
        limits: PosteriorRowConsumeLimits,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, Refusal> {
        if ctx.cancellation.is_cancelled() {
            return Err(cancelled());
        }
        antecedent_core::numerical_admission::with_context(ctx, || {
            Self::consume(bytes, limits, Some(ctx))
        })
    }

    /// [`Self::consume_typed_with_context`], admitting only the artifact the consumer retained: the
    /// bytes bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are
    /// read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume_typed_with_context`], and `external_binding_mismatch` when the bytes are
    /// not the retained artifact.
    pub fn consume_typed_with_context_expecting(
        bytes: &[u8],
        limits: PosteriorRowConsumeLimits,
        ctx: &antecedent_core::ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, Refusal> {
        antecedent_io_core::compiled_study::bind_family_container(bytes, retained)
            .map_err(|error| Refusal::Undecodable(error.to_string()))?;
        Self::consume_typed_with_context(bytes, limits, ctx)
    }

    /// Decode and recompute everything under the consumer's limits; accept only a result
    /// identical to the stored one.
    ///
    /// # Errors
    /// Any reconstruction failure, with the reason code and `bayesian_row.*` detail.
    pub fn consume_typed(bytes: &[u8], limits: PosteriorRowConsumeLimits) -> Result<Self, Refusal> {
        Self::consume(bytes, limits, None)
    }

    /// [`Self::consume_typed`], admitting only the artifact the consumer retained: the bytes bind
    /// to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume_typed`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_typed_expecting(
        bytes: &[u8],
        limits: PosteriorRowConsumeLimits,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, Refusal> {
        antecedent_io_core::compiled_study::bind_family_container(bytes, retained)
            .map_err(|error| Refusal::Undecodable(error.to_string()))?;
        Self::consume_typed(bytes, limits)
    }

    fn consume(
        bytes: &[u8],
        limits: PosteriorRowConsumeLimits,
        ctx: Option<&antecedent_core::ExecutionContext>,
    ) -> Result<Self, Refusal> {
        // The caller's memory limit funds the bytes before the container is opened.
        let _admitted = ctx
            .map(|ctx| {
                antecedent_io_core::artifact_admission::admit_artifact(ctx, bytes).map_err(
                    |error| match error {
                        IoError::Admission(error) => exhausted(Some(error)),
                        other => Refusal::Undecodable(other.to_string()),
                    },
                )
            })
            .transpose()?;
        let mut wire = Self::decode(bytes).map_err(|e| match e {
            IoError::Refused { .. } => Refusal::UnsupportedSemantics("shape"),
            other => Refusal::Undecodable(other.to_string()),
        })?;
        wire.check_limits(&limits)?;
        if let Some(ctx) = ctx {
            wire.retention =
                Some(retain_wire(&wire.input, wire.query.grid.len(), &wire.variable_names, ctx)?);
        }
        let undecodable = |e: IoError| Refusal::Undecodable(e.to_string());
        crate::require_digest(
            &wire.premises_digest,
            wire.expected_premises_digest(),
            undecodable,
            || Refusal::PremisesMismatch,
        )?;
        crate::require_digest(&wire.data_digest, wire.expected_data_digest(), undecodable, || {
            Refusal::DataMismatch
        })?;
        let (mut fresh, _) = wire.replay()?;
        fresh.calibration.clone_from(&wire.result.calibration);
        let stored = crate::to_cbor(&wire.result).map_err(undecodable)?;
        let recomputed = crate::to_cbor(&fresh).map_err(undecodable)?;
        if stored != recomputed {
            return Err(Refusal::ResultMismatch);
        }
        Ok(wire)
    }
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "smoothed_dose_posterior";

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn smoothed_dose_posterior_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            SmoothedDosePosteriorArtifactWire::consume_typed(
                support::bytes(),
                PosteriorRowConsumeLimits::default(),
            ),
            SmoothedDosePosteriorArtifactWire::consume_typed_expecting(
                support::bytes(),
                PosteriorRowConsumeLimits::default(),
                &support::matching_container(),
            ),
            SmoothedDosePosteriorArtifactWire::consume_typed_expecting(
                support::bytes(),
                PosteriorRowConsumeLimits::default(),
                &support::other(),
            ),
        );
        support::assert_binds(
            SmoothedDosePosteriorArtifactWire::consume_typed_with_context(
                support::bytes(),
                PosteriorRowConsumeLimits::default(),
                &ctx,
            ),
            SmoothedDosePosteriorArtifactWire::consume_typed_with_context_expecting(
                support::bytes(),
                PosteriorRowConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            SmoothedDosePosteriorArtifactWire::consume_typed_with_context_expecting(
                support::bytes(),
                PosteriorRowConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            SmoothedDosePosteriorArtifactWire::decode(support::bytes()),
            SmoothedDosePosteriorArtifactWire::decode_expecting(
                support::bytes(),
                &support::matching_container(),
            ),
            SmoothedDosePosteriorArtifactWire::decode_expecting(
                support::bytes(),
                &support::other(),
            ),
        );
    }
}
