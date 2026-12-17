//! Declared row weights refuse what their documentation says they refuse.
//!
//! Sampling weights count population units: a negative, non-finite or all-zero declaration, a
//! declaration of another length than the table, and a retained-row mask that keeps a
//! zero-weight row or no row are refused with the typed reason. A weighted target refuses
//! effects and weights of different lengths, and a weighting whose support is thin: fewer than
//! the absolute Kish floor of twenty effective rows, or an effective fraction under the declared
//! floor. Each expected value is derived from the stated rule and a hand count.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::inference::{ProbError, WeightedTarget};
use antecedent_estimate::SamplingWeights;

const OVERLAP_CODE: &str = "transport_target_overlap_failed";
const SAMPLING_CODE: &str = "sampling_weights_invalid";

fn refused_sampling<T: std::fmt::Debug>(
    result: Result<T, antecedent_estimate::EstimationError>,
    what: &str,
) {
    let error = result.err();
    let refusal = error
        .as_ref()
        .and_then(|e| e.coded_refusal())
        .map(|(code, message)| (code, message.detail()));
    assert_eq!(
        refusal,
        Some((SAMPLING_CODE, Some(antecedent_core::reason_details::sampling_weights::INVALID))),
        "{what}: {error:?}"
    );
    assert!(error.unwrap().to_string().starts_with("reason=sampling_weights_invalid:"));
}

fn refused_overlap<T: std::fmt::Debug>(result: Result<T, ProbError>, what: &str) {
    let code = match &result {
        Err(ProbError::Refused { code, .. }) => Some(*code),
        _ => None,
    };
    assert_eq!(code, Some(OVERLAP_CODE), "{what}: {result:?}");
}

#[test]
fn sampling_weights_retained_refuses_misaligned_and_non_positive_rows() {
    // Declarations that no population has are refused before any row is retained.
    for (what, weights) in [
        ("negative", vec![1.0, -0.5, 2.0]),
        ("not a number", vec![1.0, f64::NAN]),
        ("infinite", vec![f64::INFINITY, 1.0]),
        ("all zero", vec![0.0, 0.0, 0.0]),
        ("empty", vec![]),
    ] {
        refused_sampling(SamplingWeights::new(weights), what);
    }

    let declared = SamplingWeights::new(vec![1.0, 0.0, 3.0]).expect("a valid declaration");
    // A declaration covers exactly the table's rows: fewer or more rows are refused.
    refused_sampling(declared.require_rows(2), "a table shorter than the declaration");
    refused_sampling(declared.require_rows(4), "a table longer than the declaration");
    declared.require_rows(3).expect("a table of the declared rows");
    // A mask of another length than the declaration.
    refused_sampling(declared.retained(&[true, true], 0), "mask shorter than the declaration");
    refused_sampling(
        declared.retained(&[true, true, true, true], 0),
        "mask longer than the declaration",
    );
    refused_sampling(declared.retained(&[], 0), "empty mask");
    // A mask that keeps the zero-weight row, and one that keeps no row.
    refused_sampling(declared.retained(&[true, true, true], 0), "a zero-weight row retained");
    refused_sampling(declared.retained(&[false, false, false], 1), "no row retained");
    refused_sampling(declared.retained(&[false, true, false], 1), "only the zero-weight row");

    // Control: the same declaration retains its positive rows, normalized to mean one
    // (weights 1 and 3 over two rows scale by 2 / 4).
    let kept = declared.retained(&[true, false, true], 1).expect("positive rows are retained");
    assert_eq!(kept.record.rows_used, 2);
    assert_eq!(kept.record.zero_weight_rows, 1);
    assert!((kept.weights[0] - 0.5).abs() < 1e-12 && (kept.weights[1] - 1.5).abs() < 1e-12);
}

#[test]
fn weighted_target_check_overlap_refuses_thin_support_and_mismatched_rows() {
    // Effects and weights of different lengths, a negative or non-finite weight, and a zero
    // total mass are refused at declaration.
    assert!(WeightedTarget::from_row_weights(vec![0.0; 3], vec![1.0; 4]).is_err());
    assert!(WeightedTarget::from_row_weights(vec![0.0; 3], vec![1.0, -1.0, 1.0]).is_err());
    assert!(WeightedTarget::from_row_weights(vec![0.0; 3], vec![1.0, f64::NAN, 1.0]).is_err());
    assert!(WeightedTarget::from_row_weights(vec![0.0; 3], vec![0.0; 3]).is_err());
    assert!(WeightedTarget::from_row_weights(Vec::<f64>::new(), Vec::<f64>::new()).is_err());

    // Forty rows of equal weight overlap fully: Kish ESS 40, fraction 1.
    let full = WeightedTarget::from_row_weights(vec![0.0; 40], vec![1.0; 40]).unwrap();
    let overlap = full.check_overlap().expect("equal weights over forty rows overlap");
    assert!((overlap.kish_ess - 40.0).abs() < 1e-9);

    // All the mass on one row: Kish ESS 1, under the absolute floor of twenty rows.
    let mut single = vec![0.0; 40];
    single[0] = 1.0;
    let single = WeightedTarget::from_row_weights(vec![0.0; 40], single).unwrap();
    refused_overlap(single.check_overlap(), "one effective row");

    // Ten rows can never reach twenty effective rows, even with equal weights.
    let short = WeightedTarget::from_row_weights(vec![0.0; 10], vec![1.0; 10]).unwrap();
    refused_overlap(short.check_overlap(), "ten rows");

    // Twenty-five of one hundred rows carry the weight: Kish ESS 25 clears the absolute floor,
    // fraction 0.25 clears the default floor and fails a declared floor of one half.
    let mut quarter = vec![0.0; 100];
    quarter[..25].fill(1.0);
    let quarter = WeightedTarget::from_row_weights(vec![0.0; 100], quarter).unwrap();
    quarter.check_overlap().expect("fraction 0.25 clears the default floor");
    let strict = quarter.with_min_ess_fraction(0.5).unwrap();
    refused_overlap(strict.check_overlap(), "fraction under the declared floor");
    assert!(strict.clone().with_min_ess_fraction(1.5).is_err());
}

#[test]
fn weighted_target_overlap_reports_the_support_of_the_weights_not_the_effects() {
    // Ten of forty rows carry weight; the effects are non-zero on every row, so a report that
    // read the effects would count forty supported rows.
    let mut weights = vec![0.0; 40];
    weights[..10].fill(2.0);
    let target = WeightedTarget::from_row_weights(vec![1.5; 40], weights).unwrap();
    let overlap = target.overlap();
    assert_eq!(overlap.n_rows, 40);
    assert_eq!(overlap.n_support, 10);
    assert!((overlap.support_fraction - 0.25).abs() < 1e-12);
    assert!((overlap.kish_ess - 10.0).abs() < 1e-9);
    assert!((overlap.ess_fraction - 0.25).abs() < 1e-9);
    assert!((overlap.max_weight_share - 0.1).abs() < 1e-12);
    // Ten effective rows are under the floor of twenty: the report is the evidence of the refusal.
    refused_overlap(target.check_overlap(), "ten effective rows");

    // A mismatch between effects and weights is refused before any report exists.
    assert!(WeightedTarget::from_row_weights(vec![1.5; 39], vec![1.0; 40]).is_err());
}
