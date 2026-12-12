//! End-to-end subject-owned sequential randomized regime value.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "integration test builds fixtures from small nonnegative counts"
)]

use antecedent::Study;
use antecedent::prelude::ExecutionContext;
use antecedent_core::{CausalQuery, LongitudinalRegimeQuery, VariableId};
use antecedent_data::TabularData;
use std::sync::Arc;

#[path = "common/retained_graphless.rs"]
mod retained_graphless;

/// The bits of an optional interval, so equality is bit equality.
fn interval_bits(interval: Option<[f64; 2]>) -> Option<[u64; 2]> {
    interval.map(|bounds| bounds.map(f64::to_bits))
}

/// The bits of an optional value, so equality is bit equality.
fn value_bits(value: Option<f64>) -> Option<u64> {
    value.map(f64::to_bits)
}

fn query() -> LongitudinalRegimeQuery {
    LongitudinalRegimeQuery {
        calibration_design: None,
        outcome: VariableId::from_raw(0),
        method: antecedent_core::LongitudinalRegimeMethod::Ipw,
        period_outcome_predictions: None,
        known_fixed_outcome_predictions: false,
        stabilizing_numerator_probabilities: None,
        q_predictions: None,
        observation_history: None,
        prediction_fold_ids: None,
        periods: 2,
        treatment_history: Arc::from([true, true, true, false, false, true, false, false]),
        regime_actions: Arc::from([true; 8]),
        treatment_probabilities: Arc::from([0.5; 8]),
        censoring_probabilities: Arc::from([1.0; 8]),
        outcome_observed: Arc::from([true; 4]),
        subject_ids: Arc::from(["a", "b", "c", "d"].map(Arc::<str>::from)),
        fold_ids: Arc::from([0; 4]),
        excluded_fold_predictions: false,
        probabilities_known_by_design: true,
        minimum_probability: 0.01,
        rule_id: None,
        rule_version: None,
        rule_provenance: None,
    }
}

/// Two-sided 95% normal quantile.
const Z95: f64 = 1.959_963_984_540_054;

fn assert_close(got: f64, want: f64, relative: f64, what: &str) {
    assert!(
        (got - want).abs() <= relative * want.abs().max(1e-12),
        "{what}: got {got}, want {want}"
    );
}

/// Independent check previously cited by the claim of graphless
/// `longitudinal_regime:known_sequential_randomized_four_period:subject_excluded_q_sequential_dr_scores:conditional_q_pointwise_95_normal_interval`;
/// kept a scientific row after the per-unit citation fields were removed.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one fixture follows the score through support, replay and revision"
)]
fn four_period_sequential_dr_interval_matches_the_forward_score_and_replays() {
    use antecedent::analysis::composition::{
        BundleBuilder, SuppliedSources, consume, export_bundle,
    };
    use antecedent_estimate::longitudinal_regime::{
        SequentialDrInputs, SubjectHistories, evaluate_sequential_dr_value_with_subject_scores,
    };
    antecedent::evidence_unit!(
        "graphless",
        "longitudinal_regime:known_sequential_randomized_four_period:subject_excluded_q_sequential_dr_scores:conditional_q_pointwise_95_normal_interval"
    );

    let n = 2_400;
    let mut q = query();
    q.method = antecedent_core::LongitudinalRegimeMethod::SequentialDoublyRobust;
    q.periods = 4;
    q.treatment_history = (0..n).flat_map(|i| (0..4).map(move |t| i & (1 << t) != 0)).collect();
    q.regime_actions = vec![true; n * 4].into();
    q.treatment_probabilities = vec![0.5; n * 4].into();
    q.censoring_probabilities = vec![0.95; n * 4].into();
    let observation: Arc<[bool]> =
        (0..n).flat_map(|i| (0..4).map(move |t| i / 16 % 25 >= 4 || t < i / 16 % 25)).collect();
    q.outcome_observed = observation.chunks_exact(4).map(|row| row[3]).collect();
    q.observation_history = Some(observation.clone());
    let predictions: Arc<[f64]> = (0..n)
        .flat_map(|i| {
            [-3.0 / 64.0, -1.0 / 64.0, 1.0 / 64.0, 3.0 / 64.0]
                .map(|offset| 6.0 + ((i % 5) as f64 - 2.0) / 16.0 + offset)
        })
        .collect();
    q.q_predictions = Some(predictions.clone());
    q.subject_ids = (0..n).map(|i| Arc::<str>::from(format!("four-{i}"))).collect();
    q.fold_ids = (0..n).map(|i| (i % 5) as u32).collect();
    q.prediction_fold_ids = Some(q.fold_ids.clone());
    q.excluded_fold_predictions = true;
    let outcomes: Vec<_> = q
        .treatment_history
        .chunks_exact(4)
        .enumerate()
        .map(|(i, row)| {
            2.0 + row.iter().filter(|&&treated| treated).count() as f64 + (i % 11) as f64 / 8.0
                - 0.625
        })
        .collect();

    // Expand the recursion as Q₁ plus a sum of weighted increments along
    // the matching, still-observed prefix. This uses no backwards recursion.
    let expected_scores: Vec<_> = outcomes
        .iter()
        .enumerate()
        .map(|(i, &outcome)| {
            let start = i * 4;
            let mut score = predictions[start];
            for (t, weight) in [1_i32, 2, 3, 4].map(|t| 0.475_f64.powi(-t)).into_iter().enumerate()
            {
                let j = start + t;
                if !(q.treatment_history[j] && observation[j]) {
                    break;
                }
                let next = if t == 3 { outcome } else { predictions[j + 1] };
                score += weight * (next - predictions[j]);
            }
            score
        })
        .collect();
    let (_, scores) = evaluate_sequential_dr_value_with_subject_scores(
        &outcomes,
        &SubjectHistories {
            treatment: &q.treatment_history,
            treatment_probability: &q.treatment_probabilities,
            outcome_observed: &q.outcome_observed,
            censoring_probability: &q.censoring_probabilities,
            periods: 4,
            minimum_probability: q.minimum_probability,
        },
        &SequentialDrInputs {
            actions: &q.regime_actions,
            observation_history: &observation,
            q_predictions: &predictions,
        },
    )
    .unwrap();
    for (&actual, &expected) in scores.iter().zip(&expected_scores) {
        assert_close(actual, expected, 1e-12, "independent forward score");
    }
    let mean = expected_scores.iter().sum::<f64>() / n as f64;
    let sample_variance =
        expected_scores.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    let se = (sample_variance / n as f64).sqrt();
    let ctx = ExecutionContext::for_tests(194);
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::LongitudinalRegime(q.clone()))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let fit = result.longitudinal_regime().unwrap();
    let contract = prepared.contract_for_result(&result).unwrap();
    let bases = result.calibration_bases(&contract).unwrap();
    assert!(bases.is_empty(), "the oracle has no measured-law declaration");
    let unit = antecedent_io::graphless_support::sequential_dr_key(4).unwrap();
    let row_earned = antecedent_io::graphless_support::graphless_admits(
        unit,
        antecedent_io::graphless_support::GraphlessAssignmentSupport {
            assignment_unit: "unit",
            rows: n,
            interval_95_published: true,
            reported_intervals: 1,
            min_probability: 0.5,
            disjoint_nuisance_training: true,
            ..Default::default()
        },
    );
    assert_eq!(
        fit.graphless_support_status,
        row_earned.then_some(antecedent::support::CellStatus::Supported)
    );
    assert_close(fit.value, mean, 1e-12, "value");
    assert_close(fit.value_standard_error.unwrap(), se, 1e-12, "standard error");
    let interval = fit.value_interval_95.unwrap();
    assert_close(interval[0], mean - Z95 * se, 1e-12, "lower endpoint");
    assert_close(interval[1], mean + Z95 * se, 1e-12, "upper endpoint");
    retained_graphless::assert_retained_graphless_program(
        "four-period-dr",
        &prepared,
        &result,
        &ctx,
    );
    let bytes = prepared.encode_contracted_result(&result, "four-period-dr", &ctx).unwrap();
    let compact = antecedent_io::replay_analysis_result(&bytes).unwrap();
    assert!(
        compact.acceptance.unresolved.iter().any(|reason| {
            reason.as_ref() == "dependencies.checked_longitudinal_regime_operation"
        })
    );
    let sourced = prepared
        .encode_contracted_result_with_source(&result, &data, "four-period-dr-source", &ctx)
        .unwrap();
    let consumed = antecedent_io::replay_analysis_result(&sourced).unwrap();
    assert_eq!(
        interval_bits(consumed.body.longitudinal_regime.as_ref().unwrap().value_interval_95),
        interval_bits(Some(interval))
    );
    assert!(
        !consumed.acceptance.unresolved.iter().any(|reason| {
            reason.as_ref() == "dependencies.checked_longitudinal_regime_operation"
        })
    );
    assert_eq!(
        consumed.contract.as_ref().unwrap().identities,
        compact.contract.as_ref().unwrap().identities
    );
    let rebuild_bundle = |source: &[u8]| {
        let mut builder = BundleBuilder::new();
        builder.add_detected_artifact(Some("regime"), source).unwrap();
        let bundle = builder.build().unwrap();
        let bytes = export_bundle(&bundle, "longitudinal-bundle").unwrap();
        (bundle.identity().to_owned(), bytes)
    };
    let (bundle_identity, bundle_bytes) = rebuild_bundle(&sourced);
    let bundle_replay =
        consume(&bundle_bytes, &bundle_identity, &SuppliedSources::default()).unwrap();
    assert!(bundle_replay.all_verified());
    assert_eq!(
        value_bits(bundle_replay.value("regime", "regime_value")),
        value_bits(Some(fit.value))
    );
    assert_eq!(
        value_bits(bundle_replay.value("regime", "lower_95")),
        value_bits(Some(interval[0]))
    );
    let mut compact_bundle = BundleBuilder::new();
    assert!(compact_bundle.add_detected_artifact(Some("regime"), &bytes).is_err());
    let (_, header, mut body) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    assert_eq!(
        interval_bits(body.longitudinal_regime.as_ref().unwrap().value_interval_95),
        interval_bits(Some(interval))
    );
    body.longitudinal_regime.as_mut().unwrap().value_interval_95 = Some([0.0, 0.0]);
    assert!(
        antecedent_io::encode_analysis_result_artifact(
            &body,
            header.variable_names,
            "forged-four-period-dr"
        )
        .is_err()
    );

    let revised_placeholders: Vec<_> = outcomes
        .iter()
        .zip(&*q.outcome_observed)
        .map(|(&y, &observed)| if observed { y } else { y + 1_000_000.0 })
        .collect();
    let placeholder_table =
        TabularData::from_f64_columns([("outcome", revised_placeholders.as_slice())]).unwrap();
    assert!(
        prepared
            .encode_contracted_result_with_source(
                &result,
                &placeholder_table,
                "swapped-source",
                &ctx
            )
            .is_err()
    );
    let (mut swapped, _, _) = antecedent_io::decode_analysis_result_artifact(&sourced).unwrap();
    let replacement =
        antecedent_io_core::SourceWitnessWire::from_storage(placeholder_table.storage()).unwrap();
    let source_id = antecedent_io_core::SOURCE_WITNESS_SECTION;
    let (descriptor, section) = antecedent_io_core::pack_section_shared(
        source_id,
        "application/cbor",
        antecedent_io_core::to_cbor(&replacement).unwrap().into(),
        antecedent_io_core::CompressPolicy::Auto,
    );
    let index = swapped.sections.iter().position(|section| section.id == source_id).unwrap();
    swapped.manifest.sections[index] = descriptor;
    swapped.sections[index] = section;
    let mut swapped_bytes = Vec::new();
    swapped.write_to(&mut swapped_bytes).unwrap();
    let refused = antecedent_io::replay_analysis_result(&swapped_bytes).unwrap();
    assert!(
        refused
            .acceptance
            .unresolved
            .iter()
            .any(|reason| reason.as_ref() == "longitudinal_regime_replay.source")
    );
    let mut prepared = prepared;
    let placeholder_fit = rebind_estimate(&mut prepared, placeholder_table, &ctx).unwrap();
    antecedent_test_support::assert_bits_eq(
        placeholder_fit.longitudinal_regime().unwrap().value,
        fit.value,
    );
    assert_eq!(
        interval_bits(placeholder_fit.longitudinal_regime().unwrap().value_interval_95),
        interval_bits(Some(interval))
    );

    let revised: Vec<_> = outcomes.iter().map(|y| y + 1.0).collect();
    let data_revised = TabularData::from_f64_columns([("outcome", revised.as_slice())]).unwrap();
    let revised_fit = rebind_estimate(&mut prepared, data_revised.clone(), &ctx).unwrap();
    assert!(revised_fit.longitudinal_regime().unwrap().value > mean);
    assert!(prepared.encode_contracted_result(&result, "old-parent", &ctx).is_err());
    let revised_sourced = prepared
        .encode_contracted_result_with_source(&revised_fit, &data_revised, "revised-source", &ctx)
        .unwrap();
    let (revised_identity, revised_bundle_bytes) = rebuild_bundle(&revised_sourced);
    assert_ne!(revised_identity, bundle_identity);
    assert!(consume(&revised_bundle_bytes, &bundle_identity, &SuppliedSources::default()).is_err());
    let replay =
        consume(&revised_bundle_bytes, &revised_identity, &SuppliedSources::default()).unwrap();
    assert!(replay.all_verified());
    assert_eq!(
        value_bits(replay.value("regime", "regime_value")),
        value_bits(Some(revised_fit.longitudinal_regime().unwrap().value))
    );

    // A different supplied Q law still publishes at adequate support, but does not
    // inherit the registered frozen-Q calibration construction.
    let mut other_q = q.clone();
    Arc::make_mut(other_q.q_predictions.as_mut().unwrap())[0] += 0.125;
    let other = Study::tabular(data.clone())
        .query(CausalQuery::LongitudinalRegime(other_q))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let executed = other.estimate(&data, &ctx).unwrap();
    assert!(executed.longitudinal_regime().unwrap().value_interval_95.is_some());
    assert!(
        executed
            .calibration_bases(&other.contract_for_result(&executed).unwrap())
            .unwrap()
            .is_empty()
    );

    // Each case crosses a separate support boundary while retaining a point value.
    let mut low_overlap = q.clone();
    Arc::make_mut(&mut low_overlap.treatment_probabilities)[0] = 0.44;
    let mut heavy_censoring = q.clone();
    Arc::make_mut(&mut heavy_censoring.censoring_probabilities)[0] = 0.94;
    let mut few_matches = q.clone();
    for i in (15..n).step_by(16).take(100) {
        Arc::make_mut(&mut few_matches.treatment_history)[i * 4 + 3] = false;
    }
    Arc::make_mut(&mut q.regime_actions)[0] = false;
    for outside in [low_overlap, heavy_censoring, few_matches, q] {
        let result = Study::tabular(data.clone())
            .query(CausalQuery::LongitudinalRegime(outside))
            .build()
            .unwrap()
            .prepare(&ctx)
            .unwrap()
            .estimate(&data, &ctx)
            .unwrap();
        let fit = result.longitudinal_regime().unwrap();
        assert!(fit.value.is_finite());
        assert!(fit.value_interval_95.is_none());
        assert_eq!(fit.graphless_support_status, None);
        assert_eq!(
            fit.interval_reason.as_deref(),
            Some(
                "insufficient_calibrated_horizon_or_trajectory_support_for_sequential_dr_interval"
            )
        );
    }
}

/// An independent two-period reference expands whole-subject draws within fixed folds, fits
/// conditional means by direct scanning, and standardizes on held-out subjects. It checks both
/// percentile endpoints for internal cross-fitting and independent external training, separates
/// fitted uncertainty from conditional frozen-Q uncertainty, and replays the source artifact.
#[test]
#[allow(clippy::too_many_lines, reason = "one shared fixture")]
fn fitted_two_period_q_repeats_training_and_evaluation_in_both_subject_bootstraps() {
    use antecedent::analysis::composition::{
        BundleBuilder, SuppliedSources, consume, export_bundle,
    };
    use antecedent_core::{
        FittedRegimeQ, LongitudinalCalibrationDesign, LongitudinalRegimeMethod, StreamDomain,
    };
    antecedent::evidence_unit!(
        "graphless",
        "longitudinal_regime:fitted_q_binary_baseline_h2_external_split_gaussian_v1:fold_owned_subject_refit_percentile:fixed_regime_value_pointwise_95_percentile_interval"
    );
    antecedent::evidence_unit!(
        "graphless",
        "longitudinal_regime:fitted_q_binary_baseline_h2_internal_crossfit_gaussian_v1:fold_owned_subject_refit_percentile:fixed_regime_value_pointwise_95_percentile_interval"
    );

    let n = 800;
    let replicates = 199;
    let original_index: Vec<_> =
        (0..n).map(|i| (i / 16) * 16 + (i % 2) * 8 + (i / 2 % 8)).collect();
    let baseline: Vec<_> = original_index.iter().map(|&i| ((i / 4) % 2) as f64).collect();
    let outcomes: Vec<_> = original_index
        .iter()
        .zip(&baseline)
        .map(|(&i, &baseline)| {
            1.0 + (i & 1) as f64
                + 2.0 * f64::from(i & 2 != 0)
                + 3.0 * baseline
                + 2.0 * ((i / 16 % 11) as f64 - 5.0)
        })
        .collect();
    let data = TabularData::from_f64_columns([
        ("outcome", outcomes.as_slice()),
        ("baseline", baseline.as_slice()),
    ])
    .unwrap();
    let mut q = query();
    q.treatment_history = original_index.iter().flat_map(|&i| [i & 1 != 0, i & 2 != 0]).collect();
    q.regime_actions = vec![true; n * 2].into();
    q.treatment_probabilities = vec![0.5; n * 2].into();
    q.censoring_probabilities = vec![1.0; n * 2].into();
    q.outcome_observed = vec![true; n].into();
    q.subject_ids = (0..n).map(|i| Arc::<str>::from(format!("fitted-{i}"))).collect();
    q.fold_ids = (0..n).map(|i| (i % 2) as u32).collect();
    let members: [Vec<_>; 2] =
        std::array::from_fn(|fold| (0..n).filter(|&i| q.fold_ids[i] == fold as u32).collect());
    let ctx = ExecutionContext::for_tests(195);

    let reference = |groups: &[Vec<usize>; 2], external: bool| {
        let mut predictions = Vec::new();
        for eval_fold in if external { 1..2 } else { 0..2 } {
            let training = &groups[1 - eval_fold];
            for &i in &groups[eval_fold] {
                let matching = training.iter().copied().filter(|&j| {
                    original_index[j] % 4 == 3
                        && antecedent_test_support::within(baseline[j], baseline[i], 0.0)
                });
                let (sum, count) =
                    matching.fold((0.0, 0), |(sum, count), j| (sum + outcomes[j], count + 1));
                assert!(count > 0);
                predictions.push(sum / f64::from(count));
            }
        }
        predictions.iter().sum::<f64>() / predictions.len() as f64
    };
    let quantile = |values: &[f64], probability: f64| {
        let rank = probability * (values.len() - 1) as f64;
        let lower = values[rank.floor() as usize];
        let upper = values[rank.ceil() as usize];
        lower + rank.fract() * (upper - lower)
    };
    let mut fit_widths = Vec::new();
    for external in [false, true] {
        let (design, functional) = if external {
            (
                LongitudinalCalibrationDesign::FittedQExternalSplit,
                "fitted_q_binary_baseline_h2_external_split_gaussian_v1",
            )
        } else {
            (
                LongitudinalCalibrationDesign::FittedQInternalCrossfit,
                "fitted_q_binary_baseline_h2_internal_crossfit_gaussian_v1",
            )
        };
        q.calibration_design = Some(design);
        q.method = LongitudinalRegimeMethod::FittedGFormula(FittedRegimeQ {
            baseline: VariableId::from_raw(1),
            external_training_fold: external.then_some(0),
            bootstrap_replicates: replicates,
        });
        let prepared = Study::tabular(data.clone())
            .query(CausalQuery::LongitudinalRegime(q.clone()))
            .build()
            .unwrap()
            .prepare(&ctx)
            .unwrap();
        let result = prepared.estimate(&data, &ctx).unwrap();
        let bases =
            result.calibration_bases(&prepared.contract_for_result(&result).unwrap()).unwrap();
        assert_eq!(bases.len(), 1);
        assert_eq!(bases[0].key.functional, functional);
        assert_eq!(bases[0].scope.replicates_ok, Some(replicates));
        let fit = result.longitudinal_regime().unwrap();
        assert_close(fit.value, reference(&members, external), 1e-12, "full-refit point");
        assert_eq!(fit.fitted_q_bootstrap_replicates_ok, Some(replicates as usize));
        let mut draws: Vec<_> = (0..replicates)
            .map(|replicate| {
                let mut rng = ctx.rng.stream_for(
                    StreamDomain::Resample,
                    0x5126_7740_0000_0000 | u64::from(replicate),
                );
                let selected = members.each_ref().map(|original| {
                    (0..original.len())
                        .map(|_| {
                            original[antecedent_kernels::unbiased_index(&mut rng, original.len())]
                        })
                        .collect()
                });
                reference(&selected, external)
            })
            .collect();
        draws.sort_by(f64::total_cmp);
        let interval = fit.value_interval_95.unwrap();
        assert_close(interval[0], quantile(&draws, 0.025), 1e-12, "full-refit lower percentile");
        assert_close(interval[1], quantile(&draws, 0.975), 1e-12, "full-refit upper percentile");
        fit_widths.push(interval[1] - interval[0]);
        let sourced = prepared
            .encode_contracted_result_with_source(&result, &data, "fitted-q", &ctx)
            .unwrap();
        let consumed = antecedent_io::replay_analysis_result(&sourced).unwrap();
        assert!(consumed.acceptance.accepts_as_claim(), "{:?}", consumed.acceptance.unresolved);
        assert_eq!(
            interval_bits(consumed.body.longitudinal_regime.unwrap().value_interval_95),
            interval_bits(Some(interval))
        );
        let mut builder = BundleBuilder::new();
        builder.add_detected_artifact(Some("fit"), &sourced).unwrap();
        let bundle = builder.build().unwrap();
        let bytes = export_bundle(&bundle, "fitted-q-bundle").unwrap();
        let replayed = consume(&bytes, bundle.identity(), &SuppliedSources::default()).unwrap();
        assert_eq!(value_bits(replayed.value("fit", "upper_95")), value_bits(Some(interval[1])));
    }

    q.calibration_design = None;
    q.method = LongitudinalRegimeMethod::GFormula;
    q.known_fixed_outcome_predictions = true;
    q.period_outcome_predictions =
        Some(baseline.iter().flat_map(|x| [0.0, 4.0 + 3.0 * x]).collect());
    let result = Study::tabular(data.clone())
        .query(CausalQuery::LongitudinalRegime(q))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    let fixed = result.longitudinal_regime().unwrap().value_interval_95.unwrap();
    assert!(fit_widths.iter().all(|width| *width > 3.0 * (fixed[1] - fixed[0])));
}

/// Bind `data` on a new branch, materialize and estimate it, then adopt the branch as the handle.
/// A failure leaves the handle unchanged, as the immutable lifecycle does.
fn rebind_estimate(
    prepared: &mut antecedent::PreparedStudy,
    data: antecedent_data::TabularData,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent::StudyResult, antecedent::CausalError> {
    let branch = prepared.rebind_data(data, ctx)?.materialize(ctx)?;
    let result = branch.estimate_retained(ctx)?;
    *prepared = branch;
    Ok(result)
}
