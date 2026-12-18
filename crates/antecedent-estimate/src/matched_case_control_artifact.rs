//! The saved form of a matched case-control conditional odds ratio.
//!
//! Kind `matched_case_control_v1`: a JSON body of the declared sampling and estimand, the
//! set-shape sufficient statistic `(members, cases, exposed, exposed cases, sets)` per
//! distinct shape, the set counts, the log odds ratio and the odds ratio, with a digest of
//! the content, inside a one-family study container. A consumer opens the container, checks
//! the digest and the retained identity, rebuilds one representative set per shape under a
//! row budget, recomputes the conditional odds ratio and every count, and accepts only the
//! identical stored values.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_core::ExecutionContext;
use antecedent_io_core::artifact_admission::artifact_byte_ceiling;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::EstimationError;
use crate::matched_case_control::{
    ConditionalOddsRatio, MATCHED_ESTIMAND, MATCHED_SAMPLING, conditional_odds_ratio,
    parse_matched_estimand, parse_matched_sampling,
};
use crate::saved_descriptive_artifact::{SavedDescriptiveError, open_body, seal_body};

/// The artifact kind and the body's `format` marker.
pub const MATCHED_CASE_CONTROL_KIND: &str = "matched_case_control_v1";
const DOMAIN: &str = "antecedent.matched.result.v2";
const CLAIM: &str = "point_only";

/// Planned bytes one rebuilt row occupies: its label, its two values and the vector slots.
const EXPANDED_ROW_BYTES: usize = 72;

/// What every matched set contributed, as stored.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatchedCountsRecord {
    /// Distinct matched sets.
    pub total: usize,
    /// Sets that inform the likelihood.
    pub informative: usize,
    /// Sets whose members all share one exposure.
    pub exposure_concordant: usize,
    /// Sets with no case or no control.
    pub outcome_degenerate: usize,
    /// Sets of one member.
    pub singleton: usize,
}

/// The stored body of a matched case-control result, field for field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatchedCaseControlRecord {
    /// The artifact format marker.
    pub format: String,
    /// The declared sampling design.
    pub sampling: String,
    /// The declared estimand.
    pub estimand: String,
    /// The claim (always `point_only`).
    pub claim: String,
    /// One `[members, cases, exposed, exposed cases, sets]` row per distinct set shape, sorted.
    pub set_types: Vec<[u64; 5]>,
    /// The set counts.
    pub counts: MatchedCountsRecord,
    /// The conditional log odds ratio.
    pub log_odds_ratio: f64,
    /// The conditional odds ratio.
    pub odds_ratio: f64,
}

impl MatchedCaseControlRecord {
    /// The record of a result whose set shapes, counts and estimate are given.
    #[must_use]
    pub fn new(
        sampling: &str,
        estimand: &str,
        claim: &str,
        set_types: Vec<[u64; 5]>,
        counts: MatchedCountsRecord,
        log_odds_ratio: f64,
        odds_ratio: f64,
    ) -> Self {
        Self {
            format: MATCHED_CASE_CONTROL_KIND.to_owned(),
            sampling: sampling.to_owned(),
            estimand: estimand.to_owned(),
            claim: claim.to_owned(),
            set_types,
            counts,
            log_odds_ratio,
            odds_ratio,
        }
    }

    /// Seal the record into a study container; returns the container and its content digest.
    ///
    /// # Errors
    /// A non-finite estimate, which JSON cannot carry, or a container refusal.
    pub fn export(&self) -> Result<(Vec<u8>, String), SavedDescriptiveError> {
        if !(self.log_odds_ratio.is_finite() && self.odds_ratio.is_finite()) {
            return Err(SavedDescriptiveError::malformed("a stored number must be finite"));
        }
        let body = serde_json::to_value(self)
            .map_err(|error| SavedDescriptiveError::malformed(error.to_string()))?;
        seal_body(MATCHED_CASE_CONTROL_KIND, DOMAIN, body)
    }

    /// Open a saved result and replay it with the conditional odds ratio kernel.
    ///
    /// # Errors
    /// As [`Self::consume_with`].
    pub fn consume(
        bytes: &[u8],
        expected_identity: Option<&str>,
        max_rows: Option<usize>,
        ctx: &ExecutionContext,
    ) -> Result<Self, SavedDescriptiveError> {
        Self::consume_with(bytes, expected_identity, max_rows, ctx, |stratum, case, exposed| {
            conditional_odds_ratio(stratum, case, exposed, ctx)
        })
    }

    /// Open a saved result and replay it with `compute`, which receives the rebuilt
    /// `(stratum, case, exposed)` rows and returns the conditional odds ratio of them.
    ///
    /// `bytes` must be the study container `export` wrote; `expected_identity` is the digest
    /// the consumer retained. The rebuilt rows are bounded by `max_rows` and by the row budget
    /// of the execution's artifact ceiling, whichever is smaller.
    ///
    /// # Errors
    /// [`SavedDescriptiveError::Container`] for bare bytes (`compiled_study.retired_format`),
    /// another family or a damaged container; `Malformed` for a tampered or ill formed body;
    /// `Resource` when the rebuilt rows exceed the budget; `Replay` when the declaration or the
    /// kernel refuses; `ResultMismatch` when the stored result does not reproduce.
    pub fn consume_with<F>(
        bytes: &[u8],
        expected_identity: Option<&str>,
        max_rows: Option<usize>,
        ctx: &ExecutionContext,
        compute: F,
    ) -> Result<Self, SavedDescriptiveError>
    where
        F: FnOnce(&[String], &[f64], &[f64]) -> Result<ConditionalOddsRatio, EstimationError>,
    {
        let (body, _) =
            open_body(bytes, MATCHED_CASE_CONTROL_KIND, DOMAIN, expected_identity, ctx)?;
        let shapes_ok = body.get("set_types").is_none_or(|shapes| {
            shapes.as_array().is_some_and(|rows| {
                rows.iter().all(|row| {
                    row.as_array()
                        .is_some_and(|row| row.len() == 5 && row.iter().all(Value::is_u64))
                })
            })
        });
        if !shapes_ok {
            return Err(SavedDescriptiveError::malformed(
                "a set type must be five non-negative integers",
            ));
        }
        let record: Self = serde_json::from_value(Value::Object(body))
            .map_err(|_| SavedDescriptiveError::malformed("unexpected fields or claim"))?;
        if record.claim != CLAIM {
            return Err(SavedDescriptiveError::malformed("unexpected fields or claim"));
        }
        parse_matched_sampling(&record.sampling).map_err(SavedDescriptiveError::Replay)?;
        parse_matched_estimand(&record.estimand).map_err(SavedDescriptiveError::Replay)?;
        let budget = artifact_byte_ceiling(ctx) / EXPANDED_ROW_BYTES;
        let limit = max_rows.map_or(budget, |rows| rows.min(budget));
        let (stratum, case, exposed) = expanded_rows(&record.set_types, limit)?;
        let fitted = compute(&stratum, &case, &exposed).map_err(SavedDescriptiveError::Replay)?;
        let c = fitted.counts;
        let counts = MatchedCountsRecord {
            total: c.total,
            informative: c.informative,
            exposure_concordant: c.exposure_concordant,
            outcome_degenerate: c.outcome_degenerate,
            singleton: c.singleton,
        };
        if fitted.log_odds_ratio != record.log_odds_ratio
            || fitted.odds_ratio != record.odds_ratio
            || counts != record.counts
            || set_types_of(&stratum, &case, &exposed) != record.set_types
        {
            return Err(SavedDescriptiveError::ResultMismatch(
                "the stored result does not reproduce from its sufficient statistic".to_owned(),
            ));
        }
        Ok(record)
    }
}

/// Distinct set shapes `(members, cases, exposed, exposed cases)` with their multiplicity,
/// sorted by shape.
#[must_use]
pub fn set_types_of(stratum: &[String], case: &[f64], exposed: &[f64]) -> Vec<[u64; 5]> {
    let mut tallies: BTreeMap<&str, [u64; 4]> = BTreeMap::new();
    for ((label, y), x) in stratum.iter().zip(case).zip(exposed) {
        let tally = tallies.entry(label.as_str()).or_insert([0; 4]);
        tally[0] += 1;
        tally[1] += u64::from(*y != 0.0);
        tally[2] += u64::from(*x != 0.0);
        tally[3] += u64::from(*y != 0.0 && *x != 0.0);
    }
    let mut shapes: BTreeMap<[u64; 4], u64> = BTreeMap::new();
    for tally in tallies.into_values() {
        *shapes.entry(tally).or_insert(0) += 1;
    }
    shapes.into_iter().map(|([n, k, t, a], sets)| [n, k, t, a, sets]).collect()
}

/// One representative row list from the stored shapes, refused before any row is built when
/// it would pass `max_rows`.
fn expanded_rows(
    set_types: &[[u64; 5]],
    max_rows: usize,
) -> Result<(Vec<String>, Vec<f64>, Vec<f64>), SavedDescriptiveError> {
    let mut planned: u128 = 0;
    for &[n, k, t, a, sets] in set_types {
        if !(k <= n && n >= 1 && sets >= 1 && a <= k.min(t) && t - a <= n - k) {
            return Err(SavedDescriptiveError::malformed(
                "a set type is not a possible matched set",
            ));
        }
        planned += u128::from(n) * u128::from(sets);
        if planned > max_rows as u128 {
            return Err(SavedDescriptiveError::Resource(format!(
                "matched case-control artifact expands past max_rows={max_rows}"
            )));
        }
    }
    let rows = usize::try_from(planned).unwrap_or_default();
    let mut stratum = Vec::with_capacity(rows);
    let mut case = Vec::with_capacity(rows);
    let mut exposed = Vec::with_capacity(rows);
    for &[n, k, t, a, sets] in set_types {
        let mut members: Vec<(f64, f64)> =
            Vec::with_capacity(usize::try_from(n).unwrap_or_default());
        members.extend((0..a).map(|_| (1.0, 1.0)));
        members.extend((0..k - a).map(|_| (1.0, 0.0)));
        members.extend((0..t - a).map(|_| (0.0, 1.0)));
        members.extend((0..n - k - (t - a)).map(|_| (0.0, 0.0)));
        for _ in 0..sets {
            let label = stratum.len().to_string();
            for &(y, x) in &members {
                stratum.push(label.clone());
                case.push(y);
                exposed.push(x);
            }
        }
    }
    Ok((stratum, case, exposed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(ctx: &ExecutionContext) -> MatchedCaseControlRecord {
        // Three 1:1 pairs with the case exposed, one with the control exposed.
        let set_types = vec![[2, 1, 1, 1, 3], [2, 1, 1, 0, 1]];
        let (stratum, case, exposed) = expanded_rows(&set_types, 1000).expect("expands");
        let fitted = conditional_odds_ratio(&stratum, &case, &exposed, ctx).expect("fits");
        let c = fitted.counts;
        MatchedCaseControlRecord::new(
            MATCHED_SAMPLING,
            MATCHED_ESTIMAND,
            CLAIM,
            set_types_of(&stratum, &case, &exposed),
            MatchedCountsRecord {
                total: c.total,
                informative: c.informative,
                exposure_concordant: c.exposure_concordant,
                outcome_degenerate: c.outcome_degenerate,
                singleton: c.singleton,
            },
            fitted.log_odds_ratio,
            fitted.odds_ratio,
        )
    }

    #[test]
    fn export_then_consume_gives_the_same_result() {
        let ctx = ExecutionContext::for_tests(1);
        let stored = record(&ctx);
        let (container, digest) = stored.export().expect("exports");
        let back =
            MatchedCaseControlRecord::consume(&container, Some(&digest), None, &ctx).expect("ok");
        assert_eq!(back, stored);
        assert!((stored.odds_ratio - 3.0).abs() < 1e-9);
    }

    #[test]
    fn a_tampered_body_refuses() {
        let ctx = ExecutionContext::for_tests(1);
        let mut stored = record(&ctx);
        stored.odds_ratio += 1.0;
        let (container, _) = stored.export().expect("exports");
        let refused = MatchedCaseControlRecord::consume(&container, None, None, &ctx);
        assert!(matches!(refused, Err(SavedDescriptiveError::ResultMismatch(_))));
        let (good, digest) = record(&ctx).export().expect("exports");
        let family = antecedent_io_core::compiled_study::open_family_artifact(
            &good,
            MATCHED_CASE_CONTROL_KIND,
        )
        .expect("opens");
        let edited =
            String::from_utf8(family.bytes).expect("utf-8").replacen("point_only", "point_onlx", 1);
        let rewrapped = antecedent_io_core::compiled_study::export_family_artifact(
            MATCHED_CASE_CONTROL_KIND,
            &[digest.as_str()],
            edited,
        )
        .expect("wraps");
        let refused = MatchedCaseControlRecord::consume(&rewrapped, None, None, &ctx);
        assert!(matches!(refused, Err(SavedDescriptiveError::Malformed(_))));
    }

    #[test]
    fn a_row_budget_refuses_before_expansion() {
        let ctx = ExecutionContext::for_tests(1);
        let (container, _) = record(&ctx).export().expect("exports");
        let refused = MatchedCaseControlRecord::consume(&container, None, Some(3), &ctx);
        assert!(matches!(refused, Err(SavedDescriptiveError::Resource(_))));
    }

    #[test]
    fn bare_bytes_refuse_as_the_retired_format() {
        let ctx = ExecutionContext::for_tests(1);
        let refused = MatchedCaseControlRecord::consume(b"{\"format\":\"x\"}", None, None, &ctx)
            .expect_err("bare bytes refuse");
        assert!(refused.to_string().contains("compiled_study.retired_format"));
    }
}
