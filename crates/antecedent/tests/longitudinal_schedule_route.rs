//! Compiled fixed schedule comparison and honestly learned longitudinal policies.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::composition::{BundleBuilder, SuppliedSources, consume, export_bundle};
use antecedent_core::{
    CausalQuery, ExecutionContext, LongitudinalCalibrationDesign, LongitudinalRegimeMethod,
    LongitudinalRegimeQuery, LongitudinalScheduleFamily, LongitudinalScheduleTarget, StreamDomain,
    VariableId,
};
use antecedent_data::TabularData;

const SUBJECTS: usize = 800;
const DRAWS: u32 = 199;

fn fixture(
    means: [f64; 4],
    target: LongitudinalScheduleTarget,
) -> (TabularData, LongitudinalRegimeQuery, Vec<f64>) {
    let learned = matches!(target, LongitudinalScheduleTarget::Learn { .. });
    let original_rows: Vec<_> = (0..SUBJECTS)
        .map(|row| if learned { row / 8 * 8 + (row % 2) * 4 + row / 2 % 4 } else { row })
        .collect();
    let outcomes: Vec<_> = original_rows
        .iter()
        .map(|&row| means[row % 4] + 0.125 * ((row / 8 % 3) as f64 - 1.0))
        .collect();
    let q = LongitudinalRegimeQuery {
        calibration_design: None,
        outcome: VariableId::from_raw(0),
        method: LongitudinalRegimeMethod::ScheduleFamily(LongitudinalScheduleFamily {
            schedules: 0b1111,
            target,
            draws: DRAWS,
        }),
        period_outcome_predictions: None,
        known_fixed_outcome_predictions: false,
        stabilizing_numerator_probabilities: None,
        q_predictions: None,
        observation_history: None,
        prediction_fold_ids: None,
        periods: 2,
        treatment_history: original_rows
            .iter()
            .flat_map(|&row| [row & 2 != 0, row & 1 != 0])
            .collect(),
        regime_actions: vec![false; SUBJECTS * 2].into(),
        treatment_probabilities: vec![0.5; SUBJECTS * 2].into(),
        censoring_probabilities: vec![1.0; SUBJECTS * 2].into(),
        outcome_observed: vec![true; SUBJECTS].into(),
        subject_ids: (0..SUBJECTS).map(|i| Arc::from(format!("schedule-{i}"))).collect(),
        fold_ids: (0..SUBJECTS)
            .map(|row| u32::try_from(if learned { row % 2 } else { row / 4 % 2 }).unwrap())
            .collect(),
        excluded_fold_predictions: false,
        probabilities_known_by_design: true,
        minimum_probability: 0.01,
        rule_id: None,
        rule_version: None,
        rule_provenance: None,
    };
    let table = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
    (table, q, outcomes)
}

fn compiled(
    table: &TabularData,
    q: LongitudinalRegimeQuery,
    ctx: &ExecutionContext,
) -> antecedent::PreparedStudy {
    Study::tabular(table.clone())
        .query(CausalQuery::LongitudinalRegime(q))
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
}

/// The reference expands each paired subject score and explicitly recomputes the maximum-t
/// distribution and endpoints on common multipliers. Removing a candidate changes the program
/// identity. The bundled interval replays against the original endpoint table.
#[test]
fn simultaneous_schedule_intervals_use_paired_subject_scores_and_bound_the_contrast_family() {
    antecedent::evidence_unit!(
        "graphless",
        "longitudinal_regime:fixed_h2_four_schedules_vs_never_treat_gaussian_v1:paired_schedule_score_max_t:simultaneous_95_fixed_schedule_contrasts"
    );
    let target = LongitudinalScheduleTarget::Contrasts { reference: 0, contrasts: 0b1110 };
    let (table, mut q, outcomes) = fixture([1.0, 2.0, 3.0, 10.0], target);
    q.calibration_design = Some(LongitudinalCalibrationDesign::FixedScheduleFamily);
    let ctx = ExecutionContext::for_tests(408);
    let first = compiled(&table, q.clone(), &ctx);
    let result = first.estimate(&table, &ctx).unwrap();
    let bases = result.calibration_bases(&first.contract_for_result(&result).unwrap()).unwrap();
    assert_eq!(bases.len(), 1);
    assert_eq!(bases[0].key.functional, "fixed_h2_four_schedules_vs_never_treat_gaussian_v1");
    let family = result.longitudinal_regime().unwrap().schedule_family.as_ref().unwrap();
    let contrasts: [Vec<f64>; 3] = [1, 2, 3].map(|candidate| {
        outcomes
            .iter()
            .enumerate()
            .map(|(i, &y)| 4.0 * y * (f64::from(i % 4 == candidate) - f64::from(i % 4 == 0)))
            .collect()
    });
    let means = contrasts.each_ref().map(|rows| rows.iter().sum::<f64>() / SUBJECTS as f64);
    let norms = [0, 1, 2]
        .map(|i| contrasts[i].iter().map(|row| (row - means[i]).powi(2)).sum::<f64>().sqrt());
    let mut maxima: Vec<_> = (0..DRAWS)
        .map(|draw| {
            let mut rng =
                ctx.rng.stream_for(StreamDomain::Resample, 0x5319_0000_0000_0000 | u64::from(draw));
            let noise: Vec<_> =
                (0..SUBJECTS).map(|_| antecedent_kernels::standard_normal(&mut rng)).collect();
            let stats = [0, 1, 2].map(|candidate| {
                let centered: f64 = contrasts[candidate]
                    .iter()
                    .zip(&noise)
                    .map(|(&score, &multiplier)| (score - means[candidate]) * multiplier)
                    .sum();
                (centered / norms[candidate]).abs()
            });
            stats.into_iter().fold(0.0_f64, f64::max)
        })
        .collect();
    maxima.sort_by(f64::total_cmp);
    let critical = maxima[189]; // the 190th of 199 at one-based rank 0.95 × 200
    assert!((critical - family.critical_value).abs() < 1e-12);
    for (i, contrast) in family.contrasts.iter().enumerate() {
        let se = norms[i] / ((SUBJECTS * (SUBJECTS - 1)) as f64).sqrt();
        assert!((contrast.difference - means[i]).abs() < 1e-12);
        assert!((contrast.interval[0] - (means[i] - critical * se)).abs() < 1e-12);
        assert!((contrast.interval[1] - (means[i] + critical * se)).abs() < 1e-12);
    }
    q.calibration_design = None;
    q.method = LongitudinalRegimeMethod::ScheduleFamily(LongitudinalScheduleFamily {
        schedules: 0b1011,
        target: LongitudinalScheduleTarget::Contrasts { reference: 0, contrasts: 0b1010 },
        draws: DRAWS,
    });
    let revised = compiled(&table, q, &ctx);
    assert_ne!(first.plan_view().unwrap().identity(), revised.plan_view().unwrap().identity());
    let sourced = first
        .encode_contracted_result_with_source(&result, &table, "fixed-schedules", &ctx)
        .unwrap();
    let mut builder = BundleBuilder::new();
    builder.add_detected_artifact(Some("comparison"), &sourced).unwrap();
    let bundle = builder.build().unwrap();
    let bytes = export_bundle(&bundle, "fixed-schedule-bundle").unwrap();
    let replayed = consume(&bytes, bundle.identity(), &SuppliedSources::default()).unwrap();
    assert!(replayed.all_verified());
    assert_eq!(
        replayed.value("comparison", "schedule.3.versus.0.upper_95"),
        Some(family.contrasts[2].interval[1])
    );
}

/// Balanced two-decision data have either a unique best schedule or a known optimal tie. The honest
/// training rule selects the smaller tied schedule code and the complete-class confidence set
/// contains both tied optima. Known support failure refuses, and source replay reproduces the
/// training, evaluation, and bootstrap selection counts.
#[test]
fn learned_schedule_replays_unique_and_tied_optima_and_refuses_missing_trajectory_support() {
    antecedent::evidence_unit!(
        "graphless",
        "longitudinal_regime:learned_h2_four_schedules_unique_gaussian_v1:held_out_schedule_value_and_paired_score_max_t:pointwise_95_selected_value_and_simultaneous_95_optimum_set"
    );
    antecedent::evidence_unit!(
        "graphless",
        "longitudinal_regime:learned_h2_four_schedules_tied_gaussian_v1:held_out_schedule_value_and_paired_score_max_t:pointwise_95_selected_value_and_simultaneous_95_optimum_set"
    );
    let target = LongitudinalScheduleTarget::Learn { training_fold: 0 };
    let ctx = ExecutionContext::for_tests(409);
    for (means, want, set) in
        [([1.0, 2.0, 3.0, 10.0], 3, vec![3]), ([1.0, 2.0, 10.0, 10.0], 2, vec![2, 3])]
    {
        let (table, mut query, outcomes) = fixture(means, target);
        let (design, suffix) = if set.len() == 1 {
            (LongitudinalCalibrationDesign::LearnedScheduleUniqueOptimum, "unique")
        } else {
            (LongitudinalCalibrationDesign::LearnedScheduleTiedOptima, "tied")
        };
        query.calibration_design = Some(design);
        let training = query.fold_ids.clone();
        let realized = query.treatment_history.clone();
        let prepared = compiled(&table, query, &ctx);
        let result = prepared.estimate(&table, &ctx).unwrap();
        let scopes =
            result.calibration_bases(&prepared.contract_for_result(&result).unwrap()).unwrap();
        assert_eq!(scopes.len(), 2);
        assert_eq!(
            scopes[0].key.functional,
            format!("learned_h2_four_schedules_selected_value_{suffix}_gaussian_v1")
        );
        assert_eq!(
            scopes[1].key.functional,
            format!("learned_h2_four_schedules_all_true_optima_{suffix}_gaussian_v1")
        );

        let fit = result.longitudinal_regime().unwrap();
        let learned = fit.schedule_family.as_ref().unwrap().learning.as_ref().unwrap();
        assert_eq!(learned.selected_schedule, want);
        assert_eq!(learned.optimum_set, set);
        let bounds = fit.value_interval_95.unwrap();
        assert!(bounds[0] <= 10.0 && 10.0 <= bounds[1]);
        assert_eq!(learned.refit_selections.iter().map(|(_, n)| *n).sum::<usize>(), DRAWS as usize);
        let sourced = prepared
            .encode_contracted_result_with_source(&result, &table, "learned-schedule", &ctx)
            .unwrap();
        let replay = antecedent_io::replay_analysis_result(&sourced).unwrap();
        assert!(replay.acceptance.accepts_as_claim(), "{:?}", replay.acceptance.unresolved);
        assert_eq!(
            replay.body.longitudinal_regime.as_ref().unwrap().schedule_family.as_ref(),
            fit.schedule_family.as_ref()
        );
        if want == 3 {
            let revised: Vec<_> = outcomes
                .iter()
                .enumerate()
                .map(|(i, &y)| {
                    if training[i] == 0 && realized[i * 2..i * 2 + 2] == [false, false] {
                        y + 30.0
                    } else {
                        y
                    }
                })
                .collect();
            let revised = TabularData::from_f64_columns([("outcome", revised.as_slice())]).unwrap();
            assert!(
                prepared
                    .encode_contracted_result_with_source(&result, &revised, "swapped", &ctx)
                    .is_err()
            );
            let revised_stage =
                prepared.rebind_data(revised, &ctx).unwrap().materialize(&ctx).unwrap();
            let revised_result = revised_stage.estimate_retained(&ctx).unwrap();
            let revised = revised_result.longitudinal_regime().unwrap();
            let learning = revised.schedule_family.as_ref().unwrap().learning.as_ref().unwrap();
            assert_eq!(learning.selected_schedule, 0);
            assert_eq!(learning.optimum_set.as_slice(), &[3]);
            assert!((revised.value - 1.0).abs() < 0.01);
        }
    }
    let (table, mut query, _) = fixture([1.0, 2.0, 3.0, 10.0], target);
    let rows = Arc::make_mut(&mut query.treatment_history);
    for actions in rows.chunks_exact_mut(2) {
        if actions == [true, true] {
            actions[1] = false;
        }
    }
    let error = compiled(&table, query, &ctx).estimate(&table, &ctx).unwrap_err();
    assert!(matches!(
        error.peeled(),
        antecedent::CausalError::Estimate(antecedent_estimate::EstimationError::Stats(
            antecedent_stats::StatsError::Unsupported { .. }
        ))
    ));
}
