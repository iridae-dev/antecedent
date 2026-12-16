//! Terminal model-based prediction intervals.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalWriter, ExecutionContext, SemanticDigest};
use antecedent_stats::result_law::{
    CertifiedQuantile, DeclaredLaw, LinearFunctional, TableOperation, admit_group,
};
use serde::{Deserialize, Serialize};

use super::{NowcastRefusal, details, invalid, refusal};

/// Request an equal-tailed model-based interval for one column.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelIntervalDeclaration {
    /// Name of the law's column.
    pub column: String,
    /// Central probability mass, strictly between zero and one.
    pub level: f64,
    /// Maximum width of each numerical quantile bracket.
    pub tolerance: f64,
}

pub(super) struct CompiledModelInterval {
    column: usize,
    declaration: ModelIntervalDeclaration,
}

/// Two certified quantile brackets of the declared law. These bounds are conditional on the
/// supplied model and carry no empirical coverage claim.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelIntervalBounds {
    lower: CertifiedQuantile,
    upper: CertifiedQuantile,
    level: f64,
    column: String,
}

impl ModelIntervalBounds {
    /// The lower quantile bracket.
    #[must_use]
    pub const fn lower(&self) -> CertifiedQuantile {
        self.lower
    }

    /// The upper quantile bracket.
    #[must_use]
    pub const fn upper(&self) -> CertifiedQuantile {
        self.upper
    }

    /// The requested central probability mass.
    #[must_use]
    pub const fn level(&self) -> f64 {
        self.level
    }

    /// The law column whose interval was evaluated.
    #[must_use]
    pub fn column(&self) -> &str {
        &self.column
    }

    pub(super) fn content(&self) -> SemanticDigest {
        let mut digest = CanonicalWriter::new("antecedent.law_plan.model_interval.result.v1");
        digest.text(&self.column).reals(&[
            self.level,
            self.lower.lower(),
            self.lower.upper(),
            self.lower.tolerance(),
            self.upper.lower(),
            self.upper.upper(),
            self.upper.tolerance(),
        ]);
        SemanticDigest::from_bytes(digest.finish())
    }
}

impl ModelIntervalDeclaration {
    pub(super) fn compile(
        &self,
        names: &[String],
    ) -> Result<CompiledModelInterval, NowcastRefusal> {
        let column = names
            .iter()
            .position(|name| *name == self.column)
            .ok_or_else(|| invalid("unknown interval column"))?;
        let tail = (1.0 - self.level) * 0.5;
        if !(0.0 < self.level
            && self.level < 1.0
            && tail < 1.0 - tail
            && 1.0 - tail < 1.0
            && self.tolerance.is_finite()
            && self.tolerance > 0.0)
        {
            return Err(invalid(
                "model interval requires two representable interior quantiles and a positive finite tolerance",
            ));
        }
        Ok(CompiledModelInterval { column, declaration: self.clone() })
    }
}

impl CompiledModelInterval {
    pub(super) fn execute(
        &self,
        base: &DeclaredLaw,
        ctx: &ExecutionContext,
    ) -> Result<ModelIntervalBounds, NowcastRefusal> {
        admit_group(TableOperation::Interval, "model_based", base).map_err(|unmet| {
            refusal(
                antecedent_core::reason_code!("uncertainty_representation_insufficient"),
                antecedent_core::reason_details::law_plan::QUANTILE_OR_CDF,
                unmet.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
            )
        })?;
        if ctx.cancellation.is_cancelled() {
            return Err(refusal(
                antecedent_core::reason_code!("cancelled_no_claim"),
                details::CANCELLED,
                "model interval was cancelled",
            ));
        }
        let functional = LinearFunctional::coordinate(base.law().dimension(), self.column)
            .map_err(|error| invalid(error.to_string()))?;
        let tail = (1.0 - self.declaration.level) * 0.5;
        let quantile = |probability| {
            base.law()
                .quantile(&functional, probability, self.declaration.tolerance, ctx)
                .map_err(|error| invalid(error.to_string()))
        };
        Ok(ModelIntervalBounds {
            lower: quantile(tail)?,
            upper: quantile(1.0 - tail)?,
            level: self.declaration.level,
            column: self.declaration.column.clone(),
        })
    }
}
