//! Sequentially randomized unit-period designs and regime survival through the public study
//! flow, against simulated truths.
//!
//! Every fixture draws a panel from a known law: the excursion effects, the dose response, the
//! quantile shift and the regime survival contrast are known, and the routes must recover them
//! within their own reported uncertainty. The routes carry no matrix support status, a
//! `calibration = "not_measured"` section, and a refusal for every option they do not read; a
//! fit that matches a row of the graphless support table states the row in a coded diagnostic.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "small counts convert exactly")]

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::support::UnitRef;
use antecedent::{BayesianConfig, InferenceMode, Study, TemporalDesignEstimate};
use antecedent_core::{
    CausalQuery, TemporalAssignment, TemporalDesignFunctional, TemporalDesignQuery, VariableId,
};
use antecedent_data::TabularData;

#[path = "common/retained_graphless.rs"]
mod retained_graphless;

fn labels(values: &[String]) -> Arc<[Arc<str>]> {
    values.iter().map(|value| Arc::<str>::from(value.as_str())).collect::<Vec<_>>().into()
}

fn table(columns: &[(&str, &[f64])]) -> TabularData {
    TabularData::from_f64_columns(columns.iter().copied()).unwrap()
}

fn bayesian(draws: usize) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
}

fn run(
    data: &TabularData,
    query: TemporalDesignQuery,
    inference: InferenceMode,
    replicates: u32,
    ctx: &ExecutionContext,
) -> antecedent::StudyResult {
    let mut builder =
        Study::tabular(data.clone()).query(CausalQuery::TemporalDesign(query)).inference(inference);
    if replicates > 0 {
        builder = builder.bootstrap_replicates(replicates);
    }
    builder.build().unwrap().run(ctx).unwrap()
}

fn section(result: &antecedent::StudyResult) -> &TemporalDesignEstimate {
    result.temporal_design().expect("a temporal design section")
}

// ------------------------------------------------------------ support rows

fn misclassified_query(
    names: &[String],
    periods: &[i64],
    assignment: &[bool],
    validation: [u64; 4],
) -> TemporalDesignQuery {
    TemporalDesignQuery {
        outcome: VariableId::from_raw(0),
        units: labels(names),
        periods: periods.into(),
        lag: 0,
        assignment: TemporalAssignment::TwoArm {
            assignment: assignment.into(),
            probability: vec![0.5; names.len()].into(),
        },
        functional: TemporalDesignFunctional::Mean,
        min_probability: 0.05,
        outcome_misclassification: Some(antecedent_core::OutcomeMisclassification {
            true_positive: validation[0],
            false_negative: validation[1],
            true_negative: validation[2],
            false_positive: validation[3],
        }),
    }
}

fn coordinate_of(fit: &TemporalDesignEstimate, name: &str) -> usize {
    fit.coordinates.iter().position(|c| &**c == name).unwrap_or_else(|| panic!("no {name}"))
}

/// The corrected two-arm means against the inverted misclassification algebra, by hand.
///
/// Frequentist. 128 units of six periods at assignment probability 0.5: 64 units are treated at
/// every period (384 decisions, 216 recorded positives) and 64 are control (384 decisions, 144
/// recorded positives). An arm mean is the Horvitz-Thompson sum of `Y / 0.5` over the arm's
/// decisions divided by all 768 decisions, `2 * 216 / 768 = 9/16` and `2 * 144 / 768 = 3/8`; it
/// is the arm's sample mean only because the arms are balanced.
/// With 90 of 100 true positives and 85 of 100 true negatives recorded correctly, sensitivity
/// 0.9 and specificity 0.85 give the corrected control mean `(0.375 + 0.85 - 1) / 0.75 = 0.3`,
/// the corrected treated mean `(0.5625 - 0.15) / 0.75 = 0.55` and the contrast 0.25.
///
/// Bayesian. 100 identical units (treated four times with outcomes 1, 1, 0, 0; control four
/// times with outcomes 1, 0, 0, 0; balanced, so the Horvitz-Thompson means `2 * 2 / 8` and
/// `2 * 1 / 8` are the arm sample means): every cluster weighting leaves them at 0.5 and 0.25,
/// so the posterior varies only through the validation draws, and a validation sample of a
/// million per margin at sensitivity and specificity 0.9 pins them. The corrected control mean
/// is `(0.25 - 0.1) / 0.8 = 0.1875` and the contrast `0.25 / 0.8 = 0.3125`.
#[test]
fn the_misclassification_corrected_two_arm_means_equal_the_inverted_error_algebra() {
    let ctx = ExecutionContext::for_tests(41);
    let (mut names, mut periods, mut assignment, mut recorded) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for unit in 0..128 {
        for period in 0..6_i64 {
            let decision = unit * 6 + usize::try_from(period).unwrap();
            let treated = unit < 64;
            // Decisions 0..384 are treated (positives at 0..216); 384..768 control (positives at
            // 384..528).
            let positive = if treated { decision < 216 } else { decision < 528 };
            names.push(format!("u{unit}"));
            periods.push(period);
            assignment.push(treated);
            recorded.push(f64::from(u8::from(positive)));
        }
    }
    let query = misclassified_query(&names, &periods, &assignment, [90, 10, 85, 15]);
    let result =
        run(&table(&[("y", recorded.as_slice())]), query, InferenceMode::Frequentist, 0, &ctx);
    let fit = section(&result);
    assert_eq!(&*fit.uncertainty, "cluster_robust_ratio_normal_with_validation_delta");
    assert_eq!((fit.clusters, fit.pairs), (128, 768));
    assert!(result.states_section_row());
    assert_eq!(
        result.unit().map(UnitRef::record_id).as_deref(),
        Some(
            "temporal_design:two_arm:cluster_robust_ratio_normal_with_validation_delta:\
             pointwise_95_normal_interval"
        )
    );
    let (effect, control) =
        (coordinate_of(fit, "excursion_effect"), coordinate_of(fit, "control_mean"));
    assert!((fit.estimate[effect] - 0.25).abs() < 1e-9, "{}", fit.estimate[effect]);
    assert!((fit.estimate[control] - 0.3).abs() < 1e-9, "{}", fit.estimate[control]);
    // The uncorrected recorded contrast is 9/16 - 3/8 = 0.1875: the correction is not a no-op.
    assert!((fit.estimate[effect] - 0.1875).abs() > 0.05);

    let (mut names, mut periods, mut assignment, mut recorded) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for unit in 0..100 {
        for (period, (treated, positive)) in [
            (true, true),
            (true, true),
            (true, false),
            (true, false),
            (false, true),
            (false, false),
            (false, false),
            (false, false),
        ]
        .into_iter()
        .enumerate()
        {
            names.push(format!("u{unit}"));
            periods.push(i64::try_from(period).unwrap());
            assignment.push(treated);
            recorded.push(f64::from(u8::from(positive)));
        }
    }
    let query =
        misclassified_query(&names, &periods, &assignment, [900_000, 100_000, 900_000, 100_000]);
    let result = run(&table(&[("y", recorded.as_slice())]), query, bayesian(1000), 0, &ctx);
    let fit = section(&result);
    assert_eq!(&*fit.uncertainty, "bayesian_bootstrap_with_beta_validation_draws");
    assert_eq!((fit.clusters, fit.pairs), (100, 800));
    assert!(result.states_section_row());
    assert_eq!(
        result.unit().map(UnitRef::record_id).as_deref(),
        Some(
            "temporal_design:two_arm:bayesian_bootstrap_with_beta_validation_draws:\
             pointwise_95_posterior_quantiles"
        )
    );
    for (name, truth) in [("excursion_effect", 0.3125), ("control_mean", 0.1875)] {
        let index = coordinate_of(fit, name);
        assert!((fit.estimate[index] - truth).abs() < 2e-3, "{name}: {}", fit.estimate[index]);
        assert!(fit.lower[index] <= truth && truth <= fit.upper[index], "{name}");
        assert!(fit.upper[index] - fit.lower[index] < 0.01, "{name}");
    }
}

