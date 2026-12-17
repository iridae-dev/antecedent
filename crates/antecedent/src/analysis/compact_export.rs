//! Compact runtime export: a coefficient vector, its full covariance, the finite basis, the
//! declared support of every input and a refusal mask, sealed under one identity and consumable
//! by an independent verifier that rejects out-of-support and masked queries and tampered
//! identities.
//!
//! Scope. The export evaluates a point prediction `f(x) = b' phi(x)` inside the declared support
//! and outside the refusal mask, and nothing else. The only uncertainty it reports is the
//! model-based standard error `sqrt(phi' V phi)` from the stored covariance, labelled
//! `model_based_sqrt_phi_v_phi` with calibration **`not_measured`**: it is not an interval, not a
//! coverage claim, and carries no extrapolation or misspecification uncertainty.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_io::compact_export::{
    CALIBRATION_STATUS, COMPACT_EXPORT_ARTIFACT_KIND, COMPACT_EXPORT_VERSION, CompactExport,
    ExportInput, ExportLimits, ExportQuery, ExportRefusal, ExportScope, ExportSpec, InputSupport,
    MAX_POLYNOMIAL_DEGREE, MaskCondition, MaskRegion, POINT_SCOPE, PointWithSe, QueryValue,
    SE_BASIS, TermSpec, UNCERTAINTY_SCOPE,
};

use antecedent_core::ExecutionContext;

use crate::error::CausalError;

/// A query, as the identity of a question: every input's value, in the (sorted) input order.
struct QueryIdentity<'a>(&'a ExportQuery);

impl crate::analysis::supplied_identity::Canonical for QueryIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        // A set keyed by input: a map holds each input once.
        match antecedent_core::canonical_order::by_unique_key(
            self.0.values.iter().collect::<Vec<_>>(),
            |(input, _)| (**input).clone(),
        ) {
            Ok(values) => {
                out.ordered_items(&values, |out, (input, value)| {
                    out.text(input);
                    match value {
                        QueryValue::Number(number) => {
                            out.text("number").real(*number);
                        }
                        QueryValue::Level(level) => {
                            out.text("level").text(level);
                        }
                    }
                });
            }
            Err(_) => {
                crate::analysis::supplied_identity::unencodable(out, "query repeating an input");
            }
        }
    }
}

fn export_question(query: &ExportQuery) -> [u8; 32] {
    let mut declaration = crate::analysis::supplied_identity::Declaration::new(
        "antecedent.compact_export.evaluate_export.v2",
    );
    declaration.field("query", &QueryIdentity(query));
    declaration.finish()
}

/// Enter the compact-export family: under the caller's context when it holds one, otherwise
/// under the default context.
fn enter_export_family(
    ctx: Option<&ExecutionContext>,
    query: &ExportQuery,
) -> Result<
    (ExecutionContext, crate::analysis::supplied_terminal::FamilyPublication),
    antecedent_core::NotSupported,
> {
    let cell = crate::planner::lowered::ProgramCell::CompactExportEvaluation;
    let evaluator = "antecedent.compact_export.evaluate_export";
    let question = export_question(query);
    match ctx {
        Some(ctx) => {
            crate::analysis::supplied_terminal::enter_family(ctx, cell, evaluator, question)
        }
        None => crate::analysis::supplied_terminal::enter_family_ambient(cell, evaluator, question),
    }
}

/// Evaluate `query` against `export`, publishing the compact-export unit.
///
/// Returns the point prediction and its model-based standard error inside the declared support
/// and outside the refusal mask; a query outside either is refused. `ctx` records the support
/// decision when the caller holds one.
///
/// # Errors
///
/// A release build refuses an unsupported unit; the export's own refusal (out of support,
/// masked, malformed query) is returned as a compile error carrying its message.
pub fn evaluate_export(
    export: &CompactExport,
    query: &ExportQuery,
    ctx: Option<&ExecutionContext>,
) -> Result<PointWithSe, CausalError> {
    let (scoped, publication) = enter_export_family(ctx, query)?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        export.evaluate(query).map_err(CausalError::from)
    }))
}

/// [`evaluate_export`], keeping the export's typed refusal: a release build's support refusal
/// comes back as an [`ExportRefusal`] with its reason code and detail, the unit as subject.
///
/// # Errors
///
/// As [`evaluate_export`], typed.
pub fn evaluate_export_with_refusal(
    export: &CompactExport,
    query: &ExportQuery,
    ctx: Option<&ExecutionContext>,
) -> Result<PointWithSe, ExportRefusal> {
    let (scoped, publication) = enter_export_family(ctx, query).map_err(|error| ExportRefusal {
        code: error.code(),
        detail: error.detail,
        subject: "design_based.compact_export_evaluation".to_owned(),
    })?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        export.evaluate(query)
    }))
}

impl From<ExportRefusal> for CausalError {
    fn from(error: ExportRefusal) -> Self {
        CausalError::Compile { message: error.to_string() }
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    #[test]
    fn an_export_question_binds_every_query_value() {
        let query = |x: f64| ExportQuery::new().with_number("x", x).with_level("g", "a");
        assert_eq!(export_question(&query(1.0)), export_question(&query(1.0)));
        assert_ne!(export_question(&query(1.0)), export_question(&query(2.0)));
        assert_ne!(
            export_question(&query(1.0)),
            export_question(&ExportQuery::new().with_number("x", 1.0).with_level("g", "b"))
        );
    }

    #[test]
    fn fa7_query_inputs_are_keyed_typed_values_with_last_insert_wins() {
        use std::collections::BTreeMap;
        #[derive(Clone, Copy)]
        enum Entry {
            Number(&'static str, f64),
            Level(&'static str, &'static str),
        }
        let cases = [
            vec![Entry::Number("x", 1.0), Entry::Level("g", "a")],
            vec![Entry::Level("g", "a"), Entry::Number("x", 1.0)],
            vec![Entry::Number("x", 2.0), Entry::Level("g", "a")],
            vec![Entry::Number("g", 1.0), Entry::Level("x", "a")],
            vec![Entry::Level("x", "1"), Entry::Level("g", "a")],
            vec![Entry::Number("x", 2.0), Entry::Number("x", 1.0), Entry::Level("g", "a")],
            vec![Entry::Number("x", 1.0), Entry::Number("x", 2.0), Entry::Level("g", "a")],
        ];
        let key = |entries: &[Entry]| {
            let mut out = BTreeMap::new();
            for entry in entries {
                match entry {
                    Entry::Number(name, value) => {
                        out.insert(*name, (0_u8, value.to_bits(), ""));
                    }
                    Entry::Level(name, value) => {
                        out.insert(*name, (1_u8, 0, *value));
                    }
                }
            }
            out
        };
        let question = |entries: &[Entry]| {
            let mut query = ExportQuery::new();
            for entry in entries {
                query = match entry {
                    Entry::Number(name, value) => query.with_number(name, *value),
                    Entry::Level(name, value) => query.with_level(name, value),
                };
            }
            export_question(&query)
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), question(a) == question(b));
            }
        }
    }
}
