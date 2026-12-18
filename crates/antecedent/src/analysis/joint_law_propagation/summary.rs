//! Fixed distribution readings with admission and publication checked on each execution.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_io::IoError;
use antecedent_io::distribution_artifact::{DistributionArtifact, DistributionIdentity};
use antecedent_io_core::RetainedArtifactIdentity;

use super::{bytes_question, distribution_publication_refusal, draws_question};
use crate::analysis::supplied_terminal::PreparedFamily;
use crate::planner::lowered::ProgramCell;

pub(super) fn moments(artifact: &DistributionArtifact) -> Result<[f64; 4], IoError> {
    Ok([
        artifact.mean(0)?,
        artifact.mean(1)?,
        artifact.covariance(0, 1)?,
        artifact.joint_expectation(0, 1, |x, y| x * y)?,
    ])
}

pub(super) fn aligned(
    artifact: &DistributionArtifact,
    exceedance: (usize, f64),
) -> Result<[f64; 5], IoError> {
    let [x, y, covariance, product] = moments(artifact)?;
    Ok([
        x,
        y,
        covariance,
        product,
        artifact.interventional_probability_above(exceedance.0, exceedance.1)?,
    ])
}

type Read<T> = dyn Fn(&DistributionArtifact) -> Result<T, IoError> + Send + Sync;

/// A fixed numerical reading over an owned joint law. A loaded law is decoded once
/// against the caller's expected identity and its original resource quote is retained.
pub struct PreparedDistributionSummary<T> {
    family: PreparedFamily,
    artifact: DistributionArtifact,
    read: Box<Read<T>>,
    loaded_bytes: Option<u64>,
}

impl<T> PreparedDistributionSummary<T> {
    fn bind(
        artifact: DistributionArtifact,
        cell: ProgramCell,
        evaluator: &'static str,
        question: [u8; 32],
        read: impl Fn(&DistributionArtifact) -> Result<T, IoError> + Send + Sync + 'static,
    ) -> Result<Self, IoError> {
        let family =
            PreparedFamily::new(cell, evaluator, question).map_err(|error| IoError::Refused {
                code: antecedent_core::reason_code!("invalid_argument"),
                message: error.to_string(),
            })?;
        Ok(Self { family, artifact, read: Box::new(read), loaded_bytes: None })
    }

    /// Recheck publication and caller resources, then compute the requested summary.
    ///
    /// # Errors
    /// The original publication, alignment, semantics, coordinate or admission refusal.
    pub fn run(&self, ctx: &ExecutionContext) -> Result<T, IoError> {
        let (scoped, publication) =
            self.family.enter(ctx).map_err(distribution_publication_refusal)?;
        if let Some(bytes) = self.loaded_bytes {
            // The decoder released its lease before the moment calculation on the fresh path.
            drop(scoped.acquire_admission(0, bytes)?);
        }
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            (self.read)(&self.artifact)
        }))
    }
}

impl PreparedDistributionSummary<[f64; 4]> {
    /// Bind means, covariance and product expectation of columns zero and one.
    ///
    /// # Errors
    /// The requested program cannot be lowered.
    pub fn joint_moments(artifact: DistributionArtifact) -> Result<Self, IoError> {
        let question = draws_question("antecedent.joint_distribution_moments.v2", &artifact, &[]);
        Self::bind(
            artifact,
            ProgramCell::JointDistributionMoments,
            "joint_moments",
            question,
            moments,
        )
    }

    /// Bind the same moments over an independently identified artifact.
    /// When provided, the retained digest is checked before decoding.
    ///
    /// # Errors
    /// A binding mismatch, corrupt or oversized artifact, or compiler refusal.
    pub fn loaded_joint_moments(
        bytes: &[u8],
        expected: &DistributionIdentity,
        retained: Option<&RetainedArtifactIdentity>,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        let artifact = match retained {
            Some(identity) => {
                DistributionArtifact::from_bytes_expecting_in(bytes, expected, identity, ctx)?
            }
            None => DistributionArtifact::from_bytes_in(bytes, expected, ctx)?,
        };
        let question = bytes_question("antecedent.loaded_joint_moments.v2", bytes, expected);
        let mut prepared = Self::bind(
            artifact,
            ProgramCell::LoadedJointMoments,
            "loaded_joint_moments",
            question,
            moments,
        )?;
        prepared.loaded_bytes =
            Some(antecedent_io_core::artifact_admission::admission_bytes(bytes));
        Ok(prepared)
    }

    /// As [`Self::loaded_joint_moments`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained` before they are decoded.
    ///
    /// # Errors
    /// As [`Self::loaded_joint_moments`], and `external_binding_mismatch` when the bytes are
    /// not the retained artifact.
    pub fn loaded_joint_moments_expecting(
        bytes: &[u8],
        expected: &DistributionIdentity,
        retained: &RetainedArtifactIdentity,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        antecedent_io_core::bind_retained_artifact(bytes, retained)?;
        Self::loaded_joint_moments(bytes, expected, None, ctx)
    }
}

impl PreparedDistributionSummary<[f64; 5]> {
    /// Bind aligned moments and the requested interventional exceedance.
    ///
    /// # Errors
    /// The requested program cannot be lowered.
    pub fn aligned_draw_moments(
        artifact: DistributionArtifact,
        exceedance: (usize, f64),
    ) -> Result<Self, IoError> {
        let question = draws_question(
            "antecedent.aligned_draw_moments.v2",
            &artifact,
            &[("column", &exceedance.0), ("threshold", &exceedance.1)],
        );
        Self::bind(
            artifact,
            ProgramCell::AlignedDrawMoments,
            "aligned_draw_moments",
            question,
            move |law| aligned(law, exceedance),
        )
    }
}

impl PreparedDistributionSummary<f64> {
    /// Bind a probability under an interventional predictive law.
    ///
    /// # Errors
    /// The requested program cannot be lowered.
    pub fn interventional_probability_above(
        artifact: DistributionArtifact,
        column: usize,
        threshold: f64,
    ) -> Result<Self, IoError> {
        let question = draws_question(
            "antecedent.interventional_probability_above.v2",
            &artifact,
            &[("column", &column), ("threshold", &threshold)],
        );
        Self::bind(
            artifact,
            ProgramCell::InterventionalProbabilityAbove,
            "interventional_probability_above",
            question,
            move |law| law.interventional_probability_above(column, threshold),
        )
    }
}

impl PreparedDistributionSummary<(f64, f64)> {
    /// Bind a posterior draw interval, preserving the original meaning-specific route.
    ///
    /// # Errors
    /// The requested program cannot be lowered.
    pub fn posterior_interval(
        artifact: DistributionArtifact,
        column: usize,
        mass: f64,
    ) -> Result<Self, IoError> {
        let (cell, tag) = if artifact.metadata().identity.semantic
            == antecedent_io::quantity_wire::DistributionMeaningWire::CausalFunctionalPosterior
        {
            (
                ProgramCell::PosteriorIntervalAlignedDraws,
                "antecedent.posterior_interval_aligned_draws.v2",
            )
        } else {
            (ProgramCell::PosteriorIntervalMeaning, "antecedent.posterior_interval_meaning.v2")
        };
        let question = draws_question(tag, &artifact, &[("column", &column), ("mass", &mass)]);
        Self::bind(artifact, cell, "posterior_equal_tailed_interval", question, move |law| {
            law.posterior_equal_tailed_interval(column, mass)
        })
    }
}
