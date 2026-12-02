//! Twin equality of the randomized-design direct kernels and their compiled routes.
//!
//! Each test runs a direct facade kernel and the `RandomizedEffect` study that replaces it on
//! the same rows, and asserts bit-identical point estimate, standard error and interval bounds.
//! The compiled routes call the same kernel with the same inputs, so any difference is a bug.
//! The probability-weighted exact test, same-sample CUPED, ANCOVA, stratified and switchback
//! doors are bit twins; the independent-Bernoulli 2x2 factorial door is not (the compiled
//! route is the four-cell multi-arm route, which sums in a different order), and its test
//! states the tolerance it holds the two to.
//!
//! Seeds: none of these kernels draws randomness, so the direct path and the compiled route
//! share no seed to pin; the compiled route's context seed (`ExecutionContext::for_tests`) does
//! not reach them.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(deprecated, reason = "the direct facade doors are the paths under comparison")]

#[path = "common/retained_graphless.rs"]
mod retained_graphless;

use std::sync::Arc;

use antecedent::analysis::RetainedOperation;
use antecedent::analysis::randomized_adjustment::RandomizedAdjustment;
use antecedent::prelude::ExecutionContext;
use antecedent::{RandomizedEffectQuery, Study};
use antecedent_contract::SlotAvailability;
use antecedent_core::{CausalQuery, VariableId};
use antecedent_data::TabularData;

fn labels(prefix: &str, n: usize) -> Vec<Arc<str>> {
    (0..n).map(|i| Arc::<str>::from(format!("{prefix}-{i}"))).collect()
}

fn bernoulli(n: usize, assigned: Vec<bool>, probabilities: Vec<f64>) -> RandomizedEffectQuery {
    RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        assigned,
        probabilities,
        labels("unit", n),
        labels("row", n),
        ("control", "treated"),
    )
}

fn same_interval(left: Option<[f64; 2]>, right: Option<[f64; 2]>) {
    match (left, right) {
        (Some(a), Some(b)) => {
            assert_eq!(a[0].to_bits(), b[0].to_bits(), "lower bound");
            assert_eq!(a[1].to_bits(), b[1].to_bits(), "upper bound");
        }
        (None, None) => {}
        other => panic!("interval presence differs: {other:?}"),
    }
}

/// The structured fields of every estimated-slope CUPED diagnostic of a portable result.
fn stated_covariates(wire: &antecedent_io::AnalysisResultWire) -> Vec<Vec<(String, String)>> {
    wire.diagnostics
        .iter()
        .filter(|diagnostic| {
            diagnostic.code == antecedent_io::graphless_support::ESTIMATED_CUPED_DIAGNOSTIC
        })
        .map(|diagnostic| diagnostic.fields.clone())
        .collect()
}

/// The same-sample CUPED adjustment of the covariate in column 1.
const ESTIMATED_CUPED: RandomizedAdjustment =
    RandomizedAdjustment::EstimatedCuped { covariate: VariableId::from_raw(1) };

/// Same-sample CUPED: the study declares the adjustment beside an unadjusted Bernoulli query,
/// and the compiled route is `estimated_cuped_contrast`, which wraps `cuped_ht_effect`; the
/// effect, the pooled slope's standard error and the interval agree. The result binds the
/// graphless coordinate the support row's coverage is recorded under.
#[test]
fn estimated_slope_cuped_matches_the_direct_kernel() {
    antecedent::evidence_unit!(
        "graphless",
        "randomized_effect:bernoulli:estimated_cuped_ht_score:pointwise_95_normal_interval"
    );
    let n = 400;
    let x = (0..n).map(|i| (0.17 * i as f64).sin() + 0.01 * i as f64).collect::<Vec<_>>();
    let assigned = (0..n).map(|i| (i * 7 + i / 5) % 2 == 0).collect::<Vec<_>>();
    let y = (0..n)
        .map(|i| 2.0 + 1.3 * x[i] + 0.4 * (0.29 * i as f64).sin() + 1.4 * f64::from(assigned[i]))
        .collect::<Vec<_>>();
    let data =
        TabularData::from_f64_columns([("outcome", y.as_slice()), ("baseline", x.as_slice())])
            .unwrap();
    let probabilities = vec![0.5; n];
    let direct =
        antecedent::estimate::randomized_scores::cuped_ht_effect(&y, &x, &assigned, &probabilities)
            .unwrap();
    let query = bernoulli(n, assigned.clone(), probabilities.clone());
    let ctx = ExecutionContext::for_tests(0x7717_0A);
    let prepared = Study::tabular(data.clone())
        .query(query.clone())
        .randomized_adjustment(ESTIMATED_CUPED)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    // The query keeps its own meaning: the adjustment is the study's, not the query's.
    assert_eq!(prepared.query(), &CausalQuery::RandomizedEffect(query));
    assert_eq!(
        prepared.plan().logical.record.estimator.as_deref(),
        Some("randomized.estimated_cuped_ht_itt")
    );
    assert!(matches!(prepared.retained_operation(), RetainedOperation::Randomized));
    let program = prepared.plan_view().unwrap().identity();
    let result = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(result.lowered_program_identity(), Some(program));
    retained_graphless::assert_retained_graphless_program(
        "estimated-slope-cuped",
        &prepared,
        &result,
        &ctx,
    );
    let contract = prepared.contract_for_result(&result).unwrap();
    assert_eq!(contract.resolved_estimator.as_deref(), Some("randomized.estimated_cuped_ht_itt"));
    match &contract.reasoning.support {
        SlotAvailability::Available(slot) => assert_eq!(
            slot.matrix_coordinate.as_deref(),
            Some(
                "graphless:randomized_effect/bernoulli/estimated_cuped_ht_score/\
                 pointwise_95_normal_interval"
            )
        ),
        other => panic!("unavailable support: {other:?}"),
    }
    // The result states its pre-assignment covariate as structured data, and the portable
    // result carrying it passes the artifact verifier.
    let wire = result.analysis_result_wire(prepared.query()).unwrap();
    assert_eq!(stated_covariates(&wire), vec![vec![("covariate".to_owned(), "1".to_owned())]]);
    let names = vec!["outcome".to_owned(), "baseline".to_owned()];
    antecedent_io::encode_analysis_result_artifact(&wire, names.clone(), "stated").unwrap();
    // A result labelled estimated-slope CUPED that states no covariate, or states the outcome,
    // is refused.
    for fields in [vec![], vec![("covariate".to_owned(), "0".to_owned())]] {
        let mut forged = wire.clone();
        for diagnostic in &mut forged.diagnostics {
            if diagnostic.code == antecedent_io::graphless_support::ESTIMATED_CUPED_DIAGNOSTIC {
                diagnostic.fields.clone_from(&fields);
            }
        }
        let refusal = antecedent_io::encode_analysis_result_artifact(&forged, names.clone(), "x")
            .expect_err("a result that states no pre-assignment covariate is refused")
            .to_string();
        assert!(refusal.contains("states no pre-assignment covariate"), "{fields:?}: {refusal}");
    }
    let published = wire
        .randomized_effect
        .as_ref()
        .expect("the randomized section")
        .adjustment_coefficient
        .map(f64::to_bits);
    assert_eq!(published, Some(direct.beta.to_bits()));
    let fit = result.into_randomized_effect().unwrap();
    assert_eq!(fit.adjustment_coefficient.map(f64::to_bits), Some(direct.beta.to_bits()));
    assert_eq!(&*fit.uncertainty, "bernoulli_estimated_cuped_ht_score_normal_interval");
    assert_eq!(fit.effect.to_bits(), direct.effect.to_bits());
    assert_eq!(
        fit.variance_upper_bound.to_bits(),
        (direct.standard_error * direct.standard_error).to_bits()
    );
    let standard_error = fit.standard_error.expect("a supported design publishes its interval");
    assert_eq!(standard_error.to_bits(), direct.standard_error.to_bits());
    let reference = antecedent_estimate::randomized_scores::estimated_cuped_contrast(
        &y,
        &x,
        &assigned,
        &probabilities,
    )
    .unwrap();
    assert_eq!(reference.beta.to_bits(), direct.beta.to_bits());
    assert!(reference.interval_95.is_some());
    same_interval(fit.interval_95, reference.interval_95);
    assert_eq!(fit.treatment_units, assigned.iter().filter(|a| **a).count());
    assert_eq!(fit.control_units, n - fit.treatment_units);
}
