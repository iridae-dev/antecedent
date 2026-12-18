//! Independently replayed, measurement-internal continuous Verma posterior candidate.
//!
//! The original point artifact supplies graph/count/checked general-ID binding.
//! This additive envelope binds the raw-coordinate truncated Beta-kernel prior,
//! bounded seed/request, all joint draws, credible quantiles, covariance and modern
//! diagnostics. Scope additionally requires the original checked point pilot to
//! converge to an interior fit: this reuse binds its identification authority and
//! is an explicit pilot eligibility restriction, not a condition for existence of
//! a Bayesian posterior. The posterior is fitted from counts, never the MLE.
//! A consumer reconstructs every numerical output from bound premises.
//! Digests bind declarations, not the authenticity of supplied observations.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    IoError,
    nested_markov_artifact::{
        NestedMarkovArtifactWire, NestedMarkovConsumeLimits, NestedMarkovExpectation,
    },
};
use antecedent_core::{ExecutionContext, IdentityDomain};
use antecedent_estimate::nested_markov_binary::{FitOptions, NestedMarkovInput};
use antecedent_io_core::unit_calibration::{LEGACY_WIRE_STATUS, is_v1_wire_status};
use antecedent_learn::nested_markov_bayesian::{self, BayesianRefusal, Options, Posterior, Prior};
use serde::{Deserialize, Serialize};

/// Frozen Bayesian envelope version (separate from the original point artifact).
pub const VERSION: u32 = 1;
/// Internal posterior artifact marker, never supported public inference.
pub const FEATURE: &str = "binary_verma_continuous_beta_slice_posterior_internal_v1";
/// Exact declared sampling model.
pub const SAMPLING: &str = "iid_multinomial_integer_counts_correctly_specified_verma_nested_markov";
/// The calibration state of the binary nested-Markov unit this posterior candidate belongs to.
#[deprecated(since = "3.1.0", note = "use measurement()")]
#[must_use]
pub fn calibration() -> &'static str {
    antecedent_io_core::unit_calibration::capability("structural.nested_markov_posterior")
}

/// Consumer-owned bounds; the artifact cannot raise any of these. A bound of `usize::MAX`
/// leaves that count to the byte ceiling of the reading context
/// ([`antecedent_io_core::artifact_admission::artifact_byte_ceiling`]): every stored count is a
/// count of values held in the artifact's bytes, so the ceiling bounds it before any of it is
/// read, and the replay then runs under the work and memory limits of the context.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Encoded bytes, including retained posterior draws; the byte ceiling of the reading
    /// context applies as well.
    pub bytes: usize,
    /// Number of retained chains.
    pub chains: usize,
    /// Warmup sweeps per chain.
    pub warmup: usize,
    /// Retained draws per chain.
    pub draws: usize,
    /// Whole sampler proposal count.
    pub proposals: usize,
    /// Original point-replay bounds.
    pub point: NestedMarkovConsumeLimits,
}
impl Default for Limits {
    /// No fixed count caps: the byte ceiling of the reading context bounds the artifact, and
    /// its work and memory limits bound the replay.
    fn default() -> Self {
        Self {
            bytes: usize::MAX,
            chains: usize::MAX,
            warmup: usize::MAX,
            draws: usize::MAX,
            proposals: usize::MAX,
            point: NestedMarkovConsumeLimits::default(),
        }
    }
}
/// Consumer identity expectation for the full Bayesian premises, plus original data.
#[derive(Clone, Debug, Default)]
pub struct Expectation {
    /// Expected Bayesian premises digest.
    pub premises_digest: Option<String>,
    /// Expected original graph/count identity.
    pub point: NestedMarkovExpectation,
}
/// Posterior candidate envelope. Every standing field is checked on independent replay.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    /// Envelope version.
    pub version: u32,
    /// Required marker.
    pub feature: String,
    /// Frozen numerical method identity.
    pub method: String,
    /// Frozen random stream and chain derivation identity.
    pub rng: String,
    /// Exact eleven-parameter/three-estimand column order.
    pub coordinates: Vec<String>,
    /// Declared sampling assumption.
    pub sampling: String,
    /// The original candidate's unit calibration state ([`calibration`]); a distinct outer
    /// envelope resolves scalar authority.
    pub calibration: String,
    /// Inferential standing, distinct from nonparametric identification.
    pub inference: String,
    /// Original graph, checked ID, counts and point receipt.
    pub point: NestedMarkovArtifactWire,
    /// Original-coordinate prior, not independent conditional-width priors.
    pub prior: Prior,
    /// Frozen bounded sampler request.
    pub options: Options,
    /// Joint posterior candidate receipt.
    pub posterior: Posterior,
    /// Full Bayesian premises digest (also binds original point/data digests).
    pub premises_digest: String,
}
#[derive(Serialize)]
struct Premises<'a> {
    feature: &'static str,
    method: &'static str,
    rng: &'static str,
    coordinates: &'static [&'static str],
    sampling: &'static str,
    point_premises_digest: &'a str,
    point_data: &'a str,
    prior: &'a Prior,
    options: &'a Options,
}
/// The artifact refusal of a sampler refusal.
#[doc(hidden)]
#[must_use]
pub fn sampler_refusal(e: &BayesianRefusal) -> IoError {
    refusal(e)
}
fn refusal(e: &BayesianRefusal) -> IoError {
    let code = match e {
        BayesianRefusal::Invalid(_) => antecedent_core::reason_code!("invalid_argument"),
        BayesianRefusal::Budget(_) => antecedent_core::reason_code!("transport_budget_cancel"),
        BayesianRefusal::ResourceLimit(_) => {
            antecedent_core::reason_code!("execution_resource_limit")
        }
        BayesianRefusal::Numerical(_) | BayesianRefusal::Nonconvergence => {
            antecedent_core::reason_code!("transport_numerical_failure")
        }
    };
    let detail = if matches!(e, BayesianRefusal::ResourceLimit(_)) {
        antecedent_core::reason_details::nested_markov::BAYESIAN_RESOURCE_LIMIT
    } else {
        antecedent_core::reason_details::nested_markov::BAYESIAN
    };
    IoError::Refused { code, message: format!("{detail}: {e}") }
}
fn invalid(message: &str) -> IoError {
    IoError::Refused {
        code: antecedent_core::reason_code!("invalid_argument"),
        message: format!("nested_markov.bayesian_artifact: {message}"),
    }
}
fn integer_counts(point: &NestedMarkovArtifactWire) -> Result<[u64; 16], IoError> {
    if point.regimes.len() != 1 || point.regimes[0].cells.len() != 16 {
        return Err(invalid("one sixteen-cell observational regime required"));
    }
    let mut out = [0; 16];
    for (i, n) in point.regimes[0].cells.iter().enumerate() {
        // 2^53 is the largest integer an `f64` holds exactly; the sampler refuses a table whose
        // total passes it.
        if !n.is_finite() || *n <= 0.0 || *n > 9_007_199_254_740_992.0 || n.fract() != 0.0 {
            return Err(invalid("positive integer multinomial counts required"));
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "finite positive integer at most 2^53 checked above"
        )]
        {
            out[i] = *n as u64;
        }
    }
    Ok(out)
}
/// Actual identified effect to bind to later measurement; no public activation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BayesianFunctional {
    /// Mean of X4 under do(X2=0).
    Mean0,
    /// Mean of X4 under do(X2=1).
    Mean1,
    /// Difference mean1 minus mean0.
    Contrast,
}

impl Artifact {
    /// Actual candidate construction for its own later calibration suite.
    /// Prior families and frozen numerical settings are read from this receipt;
    /// `not_measured` variants cannot borrow a different prior/settings record.
    #[must_use]
    pub fn calibration_basis(
        &self,
        functional: BayesianFunctional,
    ) -> antecedent_core::CalibrationBasis {
        use std::sync::Arc;
        let (query, target) = match functional {
            BayesianFunctional::Mean0 => ("InterventionResponse", "verma.do_x2_0.mean_x4"),
            BayesianFunctional::Mean1 => ("InterventionResponse", "verma.do_x2_1.mean_x4"),
            BayesianFunctional::Contrast => ("AverageEffect", "verma.do_x2_1_minus_0.mean_x4"),
        };
        let fixed = self.options.chains == 4
            && self.options.warmup == 2048
            && self.options.draws == 4096
            && self.options.max_proposals == 5_000_000
            && self.options.credible_mass.to_bits() == 0.95_f64.to_bits();
        let all_shapes = |shape: f64| {
            self.prior.alpha.iter().chain(&self.prior.beta).all(|v| v.to_bits() == shape.to_bits())
        };
        let posterior = if fixed && all_shapes(1.0) {
            "continuous_truncated_beta_mobius_beta1"
        } else if fixed && all_shapes(2.0) {
            "continuous_truncated_beta_mobius_beta2"
        } else {
            "continuous_truncated_beta_mobius_declared_not_measured"
        };
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "actual producer/consumer validated positive integer counts totalling at most 2^53"
        )]
        let count = self.point.regimes.iter().flat_map(|r| &r.cells).sum::<f64>() as u64;
        antecedent_core::CalibrationBasis::new(
            [
                query,
                "Admg",
                "fixed",
                "tabular",
                "Bayesian",
                "nested_markov_bayesian",
                "posterior_eti",
                "coordinate_slice",
                "iid_multinomial",
                posterior,
                target,
            ]
            .map(Arc::from),
            0.95,
            Arc::from("point"),
            count,
            None,
            u32::try_from(self.posterior.samples.len()).ok(),
            0.0,
        )
        .with_validation("not_applicable")
    }

    /// Bind a checked point pilot and fit the independent continuous posterior.
    /// # Errors
    /// Original graph/ID/fit refusal or Bayesian declaration/budget/diagnostic refusal.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled NestedMarkovPosterior route, which runs this kernel function with the same inputs"
    )]
    pub fn build(
        input: &NestedMarkovInput,
        fit_options: &FitOptions,
        prior: Prior,
        options: Options,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        Self::build_kernel(input, fit_options, prior, options, ctx)
    }

    #[doc(hidden)]
    pub fn build_kernel(
        input: &NestedMarkovInput,
        fit_options: &FitOptions,
        prior: Prior,
        options: Options,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        let (point, counts) = Self::pilot(input, fit_options, ctx)?;
        let posterior =
            nested_markov_bayesian::fit(&counts, &prior, &options, ctx).map_err(|e| refusal(&e))?;
        Self::from_posterior(point, prior, options, posterior)
    }

    /// The checked point pilot and the integer counts the posterior is fitted from.
    /// # Errors
    /// Original graph/ID/fit refusal, or counts that are not one positive integer table.
    #[doc(hidden)]
    pub fn pilot(
        input: &NestedMarkovInput,
        fit_options: &FitOptions,
        ctx: &ExecutionContext,
    ) -> Result<(NestedMarkovArtifactWire, [u64; 16]), IoError> {
        let (point, _) = NestedMarkovArtifactWire::build(input, fit_options, ctx)?;
        let counts = integer_counts(&point)?;
        Ok((point, counts))
    }

    /// Bind a posterior fitted from the counts of `point` into the candidate envelope.
    /// # Errors
    /// Encoding failure.
    #[doc(hidden)]
    pub fn from_posterior(
        point: NestedMarkovArtifactWire,
        prior: Prior,
        options: Options,
        posterior: Posterior,
    ) -> Result<Self, IoError> {
        let mut artifact = Self {
            version: VERSION,
            feature: FEATURE.into(),
            method: nested_markov_bayesian::METHOD.into(),
            rng: nested_markov_bayesian::RNG.into(),
            coordinates: nested_markov_bayesian::COORDINATES.iter().map(|s| (*s).into()).collect(),
            sampling: SAMPLING.into(),
            calibration: LEGACY_WIRE_STATUS.into(),
            inference: "posterior_candidate_withheld_calibration_not_measured".into(),
            point,
            prior,
            options,
            posterior,
            premises_digest: String::new(),
        };
        artifact.premises_digest = artifact.expected_premises_digest()?;
        Ok(artifact)
    }
    /// Recompute premises identity; this does not certify any declaration.
    /// # Errors
    /// Encoding failure.
    pub fn expected_premises_digest(&self) -> Result<String, IoError> {
        let premises = Premises {
            feature: FEATURE,
            method: nested_markov_bayesian::METHOD,
            rng: nested_markov_bayesian::RNG,
            coordinates: &nested_markov_bayesian::COORDINATES,
            sampling: SAMPLING,
            point_premises_digest: &self.point.premises_digest,
            point_data: &self.point.data_digest,
            prior: &self.prior,
            options: &self.options,
        };
        crate::digest_hex(IdentityDomain::TransportCertificate, &premises)
    }
    /// Export internal candidate evidence, never a public interval result.
    /// # Errors
    /// Encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        crate::to_cbor(self).and_then(|bytes| {
            antecedent_io_core::compiled_study::export_family_artifact(
                FAMILY_KIND,
                &[&self.premises_digest],
                &bytes,
            )
        })
    }
    /// Independently replay checked identification/fit and the ENTIRE posterior.
    ///
    /// The bytes are admitted against the memory limit of `ctx` and bounded by its byte ceiling
    /// before they are decoded, so every stored count is bounded by the bytes that hold it; the
    /// replay then runs under the work and memory limits of `ctx`.
    ///
    /// # Errors
    /// Consumer limit, identity, semantic standing or receipt mismatch; engine refusal;
    /// `execution_resource_limit` when the context does not admit the bytes or the replay.
    pub fn consume(
        bytes: &[u8],
        expected: &Expectation,
        limits: Limits,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        let wire: Self = {
            let (ceiling, _lease) = crate::artifact_budget::admit_artifact_read(ctx, bytes)?;
            if bytes.len() > limits.bytes.min(ceiling) {
                return Err(invalid("consumer byte limit"));
            }
            let family =
                antecedent_io_core::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
            crate::from_cbor(&family.bytes)?
        };
        if wire.version != VERSION
            || wire.feature != FEATURE
            || wire.method != nested_markov_bayesian::METHOD
            || wire.rng != nested_markov_bayesian::RNG
            || wire.coordinates != nested_markov_bayesian::COORDINATES
            || wire.sampling != SAMPLING
            || !is_v1_wire_status(&wire.calibration)
            || wire.inference != "posterior_candidate_withheld_calibration_not_measured"
        {
            return Err(invalid("unsupported format or inferential standing"));
        }
        let o = &wire.options;
        if o.chains > limits.chains
            || o.warmup > limits.warmup
            || o.draws > limits.draws
            || o.max_proposals > limits.proposals
            || wire.posterior.samples.len() != o.chains.saturating_mul(o.draws)
            || wire.posterior.covariance.len() != 196
            || wire.posterior.diagnostics.len() != 14
        {
            return Err(invalid("consumer sampler or receipt shape limit"));
        }
        crate::require_digest(
            &wire.premises_digest,
            wire.expected_premises_digest(),
            std::convert::identity,
            || invalid("Bayesian premises identity mismatch"),
        )?;
        if expected.premises_digest.as_ref().is_some_and(|d| *d != wire.premises_digest) {
            return Err(invalid("Bayesian premises identity mismatch"));
        }
        let (point, _) = NestedMarkovArtifactWire::consume_expecting(
            &wire.point.export()?,
            &expected.point,
            limits.point,
            ctx,
        )?;
        let replay =
            nested_markov_bayesian::fit(&integer_counts(&point)?, &wire.prior, &wire.options, ctx)
                .map_err(|e| refusal(&e))?;
        if crate::to_cbor(&replay)? != crate::to_cbor(&wire.posterior)? {
            return Err(invalid("posterior receipt does not replay"));
        }
        Ok(wire)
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
        expected: &Expectation,
        limits: Limits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume(bytes, expected, limits, ctx)
        })
    }
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "nested_markov_bayesian";

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn nested_markov_bayesian_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            Artifact::consume(support::bytes(), &Expectation::default(), Limits::default(), &ctx),
            Artifact::consume_expecting(
                support::bytes(),
                &Expectation::default(),
                Limits::default(),
                &ctx,
                &support::matching_container(),
            ),
            Artifact::consume_expecting(
                support::bytes(),
                &Expectation::default(),
                Limits::default(),
                &ctx,
                &support::other(),
            ),
        );
    }
}
