//! Reusable publication of an existing supplied-input calculation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::supplied_terminal::{PreparedFamily, admit_compile};
use crate::planner::lowered::{LoweredProgram, ProgramCell};
use antecedent_core::{ExecutionContext, NotSupported};

type Evaluator<T, E> = dyn Fn(&ExecutionContext) -> Result<T, E> + Send + Sync;

/// A lowered program and its immutable inputs. Only the owning scientific
/// route can construct one. Each run enters the current publication gate.
pub struct PreparedCalculation<T, E> {
    family: PreparedFamily,
    evaluate: Box<Evaluator<T, E>>,
    refused: fn(NotSupported) -> E,
}

impl<T, E> PreparedCalculation<T, E> {
    pub(crate) fn bind(
        ctx: &ExecutionContext,
        cell: ProgramCell,
        entry: &'static str,
        question: [u8; 32],
        refused: fn(NotSupported) -> E,
        evaluate: impl Fn(&ExecutionContext) -> Result<T, E> + Send + Sync + 'static,
    ) -> Result<Self, crate::CausalError> {
        admit_compile(ctx)?;
        let family = PreparedFamily::new(cell, entry, question)?;
        Ok(Self { family, evaluate: Box::new(evaluate), refused })
    }

    /// Inspect the checked program without running the estimator.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.family.lowered()
    }

    /// Recompute the result under the caller's current budget and support policy.
    ///
    /// # Errors
    /// The original calculation's publication or numerical refusals.
    pub fn run(&self, ctx: &ExecutionContext) -> Result<T, E> {
        let (scoped, publication) = self.family.enter(ctx).map_err(self.refused)?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            (self.evaluate)(&scoped)
        }))
    }
}
