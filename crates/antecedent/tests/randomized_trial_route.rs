//! Focused coverage for graphless randomized ITT routing.
#![allow(
    clippy::cast_lossless,
    clippy::too_many_lines,
    reason = "integration test asserts exact deterministic estimates and widens small integer fixtures to f64"
)]

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::{RandomizedEffectQuery, Study};
use antecedent_core::VariableId;
use antecedent_data::TabularData;

#[path = "common/retained_graphless.rs"]
mod retained_graphless;

#[test]
fn calibrated_randomized_intervals_round_trip_and_reject_tampering() {
    use antecedent_core::RandomizationDesign;

    /// Difference of the arithmetic means of `outcomes` over the `treated` and the rest.
    fn diff_means(outcomes: &[f64], treated: &[bool]) -> f64 {
        let (mut st, mut nt, mut sc, mut nc) = (0.0, 0.0, 0.0, 0.0);
        for (y, &t) in outcomes.iter().zip(treated) {
            if t {
                st += y;
                nt += 1.0;
            } else {
                sc += y;
                nc += 1.0;
            }
        }
        st / nt - sc / nc
    }

    /// `sqrt(s1^2 / n1 + s0^2 / n0)` with unbiased sample variances.
    fn neyman_se(outcomes: &[f64], treated: &[bool]) -> f64 {
        let part = |want: bool| {
            let ys: Vec<f64> = outcomes
                .iter()
                .zip(treated)
                .filter(|&(_, &t)| t == want)
                .map(|(&y, _)| y)
                .collect();
            let n = ys.len() as f64;
            let mean = ys.iter().sum::<f64>() / n;
            ys.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / (n - 1.0) / n
        };
        (part(true) + part(false)).sqrt()
    }

    fn run_case(
        query: RandomizedEffectQuery,
        outcomes: &[f64],
        design: &str,
        expected_effect: f64,
        neyman: Option<f64>,
    ) {
        let data = TabularData::from_f64_columns([("outcome", outcomes)]).unwrap();
        let ctx = ExecutionContext::for_tests(0xCA11_BA7E);
        let prepared =
            Study::tabular(data.clone()).query(query).build().unwrap().prepare(&ctx).unwrap();
        let result = prepared.estimate(&data, &ctx).unwrap();
        retained_graphless::assert_retained_graphless_program(
            "calibrated_randomized_intervals_round_tr",
            &prepared,
            &result,
            &ctx,
        );
        let fit = result.randomized_effect().unwrap();
        let [lower, upper] = fit.interval_95.expect("supported randomized design interval");
        assert_eq!(fit.assignment_design.as_ref(), design);
        assert_eq!(result.support_status(), Some(antecedent::support::CellStatus::Supported));
        // The effect is the difference of arm means, computed here from the outcomes.
        assert!(
            (fit.effect - expected_effect).abs() < 1e-9,
            "{design}: {} vs {expected_effect}",
            fit.effect
        );
        assert!(lower <= fit.effect && fit.effect <= upper);
        if let Some(se) = neyman {
            assert!(
                (fit.standard_error.unwrap() - se).abs() < 1e-9,
                "{design}: se {:?} vs {se}",
                fit.standard_error
            );
            let half = 1.959_963_984_540_054 * se;
            assert!((lower - (fit.effect - half)).abs() < 1e-9, "{lower} vs {}", fit.effect - half);
            assert!((upper - (fit.effect + half)).abs() < 1e-9, "{upper} vs {}", fit.effect + half);
        }
        assert!(fit.standard_error.unwrap() > 0.0);
        assert_eq!(
            result.interval().as_ref().unwrap().method,
            antecedent_core::IntervalMethod::AnalyticSe
        );
        let executed_contract = prepared.contract_for_result(&result).unwrap();
        assert_eq!(executed_contract.support_status, result.support_status());
        let support = executed_contract.reasoning.support.as_ref().unwrap();
        assert_eq!(support.matrix_status.as_ref(), "supported");
        assert!(support.matrix_coordinate.is_some());
        let bytes =
            prepared.encode_contracted_result(&result, "randomized-interval", &ctx).unwrap();
        let (encoded, header, artifact) =
            antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
        assert_eq!(artifact.randomized_effect.as_ref().unwrap().interval_95, Some([lower, upper]));
        assert_eq!(
            artifact.randomized_effect.as_ref().unwrap().graphless_support_status.as_deref(),
            Some("supported")
        );
        let mut forged_support = artifact.clone();
        forged_support.randomized_effect.as_mut().unwrap().graphless_support_status =
            Some("not_supported".into());
        assert!(
            antecedent_io::encode_analysis_result_artifact(
                &forged_support,
                header.variable_names.clone(),
                "forged-support"
            )
            .is_err()
        );
        if design == "factorial_2x2" {
            let mut missing_contrast = artifact.clone();
            missing_contrast
                .randomized_effect
                .as_mut()
                .unwrap()
                .factorial_interaction_interval_95 = None;
            assert!(
                antecedent_io::encode_analysis_result_artifact(
                    &missing_contrast,
                    header.variable_names.clone(),
                    "missing-factorial-interval"
                )
                .is_err()
            );
        }
        if design == "multi_arm" {
            let mut missing_action = artifact.clone();
            missing_action.randomized_effect.as_mut().unwrap().multi_arm_intervals_95[2] = None;
            assert!(
                antecedent_io::encode_analysis_result_artifact(
                    &missing_action,
                    header.variable_names.clone(),
                    "missing-action-interval"
                )
                .is_err()
            );
        }
        {
            // A pre-matrix artifact has no support-status field. It remains
            // readable as a legacy off-axis result, but a new encoder must
            // restamp the exact supported status before issuing an artifact.
            let mut legacy_body = artifact.clone();
            legacy_body.randomized_effect.as_mut().unwrap().graphless_support_status = None;
            assert!(
                antecedent_io::encode_analysis_result_artifact(
                    &legacy_body,
                    header.variable_names.clone(),
                    "legacy-new-encode"
                )
                .is_err()
            );
            let mut legacy_container = encoded.clone();
            let body_index = legacy_container
                .sections
                .iter()
                .position(|section| section.id == "analysis_result.body")
                .unwrap();
            let body_bytes = antecedent_io::to_cbor(&legacy_body).unwrap();
            let (descriptor, section) = antecedent_io::pack_section_shared(
                "analysis_result.body",
                "application/cbor",
                body_bytes.into(),
                antecedent_io::CompressPolicy::Auto,
            );
            legacy_container.sections[body_index] = section;
            legacy_container.manifest.sections[body_index] = descriptor;
            let mut old_bytes = Vec::new();
            legacy_container.write_to(&mut old_bytes).unwrap();
            let (_, _, old_body) =
                antecedent_io::decode_analysis_result_artifact(&old_bytes).unwrap();
            assert!(old_body.randomized_effect.unwrap().graphless_support_status.is_none());
        }
        let mut tampered = artifact.clone();
        tampered.randomized_effect.as_mut().unwrap().interval_95.as_mut().unwrap()[1] += 0.5;
        assert!(
            antecedent_io::encode_analysis_result_artifact(
                &tampered,
                header.variable_names.clone(),
                "forged-interval"
            )
            .is_err()
        );
        let mut tampered = artifact;
        tampered.standard_error = Some(0.1);
        assert!(
            antecedent_io::encode_analysis_result_artifact(
                &tampered,
                header.variable_names,
                "forged-se"
            )
            .is_err()
        );
    }

    let units =
        |n: usize| (0..n).map(|i| Arc::<str>::from(format!("unit-{i}"))).collect::<Vec<_>>();
    let n = 60;
    let assignment = (0..n).map(|i| i < 30).collect::<Vec<_>>();
    let complete_mask = assignment.clone();
    let outcomes = (0..n)
        .map(|i| 1.0 + 2.0 * f64::from(assignment[i]) + 0.5 * (i as f64 * 0.3).sin())
        .collect::<Vec<_>>();
    run_case(
        RandomizedEffectQuery::with_design(
            RandomizationDesign::Complete { treated_units: 30 },
            VariableId::from_raw(0),
            assignment,
            vec![0.5; n],
            units(n),
            units(n),
            ("control", "treated"),
        ),
        &outcomes,
        "complete",
        diff_means(&outcomes, &complete_mask),
        Some(neyman_se(&outcomes, &complete_mask)),
    );

    let n = 400;
    let assignment = (0..n).map(|i| i % 2 == 0).collect::<Vec<_>>();
    let outcomes = (0..n)
        .map(|i| 1.0 + 2.0 * f64::from(assignment[i]) + 0.5 * (i as f64 * 0.3).sin())
        .collect::<Vec<_>>();
    let bernoulli_mask = assignment.clone();
    run_case(
        RandomizedEffectQuery::bernoulli_itt(
            VariableId::from_raw(0),
            assignment,
            vec![0.5; n],
            units(n),
            units(n),
            ("control", "treated"),
        ),
        &outcomes,
        "bernoulli",
        diff_means(&outcomes, &bernoulli_mask),
        None,
    );

    let arms = (0..n).map(|i| i % 4).collect::<Vec<_>>();
    let outcomes =
        (0..n).map(|i| 1.0 + arms[i] as f64 + 0.5 * (i as f64 * 0.3).sin()).collect::<Vec<_>>();
    let fit = RandomizedEffectQuery::with_design(
        RandomizationDesign::MultiArm {
            assignment: Arc::from(arms.clone()),
            probabilities: vec![vec![0.25; 4]; n].into(),
            arms: ["control", "a", "b", "c"].map(Arc::<str>::from).into(),
        },
        VariableId::from_raw(0),
        arms.iter().map(|arm| *arm != 0).collect::<Vec<_>>(),
        vec![0.25; n],
        units(n),
        units(n),
        ("control", "a"),
    );
    let (mut a0, mut n0, mut a1, mut n1) = (0.0, 0.0, 0.0, 0.0);
    for (y, arm) in outcomes.iter().zip(&arms) {
        match arm {
            0 => (a0, n0) = (a0 + y, n0 + 1.0),
            1 => (a1, n1) = (a1 + y, n1 + 1.0),
            _ => {}
        }
    }
    run_case(fit, &outcomes, "multi_arm", a1 / n1 - a0 / n0, None);

    let n = 120;
    let assignment = (0..n).map(|i| i / 2 < 30).collect::<Vec<_>>();
    let cluster_mask = assignment.clone();
    let outcomes = (0..n)
        .map(|i| 1.0 + 2.0 * f64::from(assignment[i]) + 0.5 * (i as f64 * 0.3).sin())
        .collect::<Vec<_>>();
    let clusters =
        (0..n).map(|i| Arc::<str>::from(format!("cluster-{}", i / 2))).collect::<Vec<_>>();
    run_case(
        RandomizedEffectQuery::with_design(
            RandomizationDesign::Cluster { treated_clusters: 30 },
            VariableId::from_raw(0),
            assignment,
            vec![0.5; n],
            clusters,
            units(n),
            ("control", "treated"),
        ),
        &outcomes,
        "cluster",
        diff_means(&outcomes, &cluster_mask),
        None,
    );

    let assignment = (0..n).map(|i| i % 30 < 15).collect::<Vec<_>>();
    let stratified_mask = assignment.clone();
    let outcomes = (0..n)
        .map(|i| 1.0 + 2.0 * f64::from(assignment[i]) + 0.5 * (i as f64 * 0.3).sin())
        .collect::<Vec<_>>();
    let blocks = (0..n).map(|i| Arc::<str>::from(format!("block-{}", i / 30))).collect::<Vec<_>>();
    run_case(
        RandomizedEffectQuery::with_design(
            RandomizationDesign::Stratified {
                blocks: Arc::from(blocks),
                treated_per_row: Arc::from([15; 120]),
            },
            VariableId::from_raw(0),
            assignment,
            vec![0.5; n],
            units(n),
            units(n),
            ("control", "treated"),
        ),
        &outcomes,
        "stratified",
        diff_means(&outcomes, &stratified_mask),
        None,
    );

    let first = (0..n).map(|i| i / 30 % 2 == 1).collect::<Vec<_>>();
    let second = (0..n).map(|i| i / 30 >= 2).collect::<Vec<_>>();
    let outcomes = (0..n)
        .map(|i| {
            1.0 + 2.0 * f64::from(first[i])
                + f64::from(second[i])
                + 0.5 * f64::from(first[i] && second[i])
                + 0.5 * (i as f64 * 0.3).sin()
        })
        .collect::<Vec<_>>();
    let factorial_effect = diff_means(&outcomes, &first);
    run_case(
        RandomizedEffectQuery::with_design(
            RandomizationDesign::Factorial2x2 {
                second_factor_assignment: Arc::from(second),
                cell_counts: [30; 4],
                second_factor_arms: ("b0".into(), "b1".into()),
            },
            VariableId::from_raw(0),
            first,
            vec![0.5; n],
            units(n),
            units(n),
            ("control", "treated"),
        ),
        &outcomes,
        "factorial_2x2",
        factorial_effect,
        None,
    );
}

#[test]
fn graphless_interval_support_refuses_zero_variance_despite_assignment_support() {
    use antecedent_core::RandomizationDesign;

    let n = 60;
    let assignments = (0..n).map(|i| i < 30).collect::<Vec<_>>();
    let units = (0..n).map(|i| Arc::<str>::from(format!("unit-{i}"))).collect::<Vec<_>>();
    let outcomes = (0..n).map(|i| if i < 30 { 3.0 } else { 1.0 }).collect::<Vec<_>>();
    for design in [
        RandomizationDesign::Complete { treated_units: 30 },
        RandomizationDesign::Cluster { treated_clusters: 30 },
    ] {
        let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
        let query = RandomizedEffectQuery::with_design(
            design,
            VariableId::from_raw(0),
            assignments.clone(),
            vec![0.5; n],
            units.clone(),
            units.clone(),
            ("control", "treated"),
        );
        let ctx = ExecutionContext::for_tests(0xD364_E123);
        let result = Study::tabular(data).query(query).build().unwrap().run(&ctx).unwrap();
        assert_eq!(result.randomized_effect().unwrap().interval_95, None);
        assert_eq!(result.support_status(), None);
    }
}

#[test]
fn multi_arm_retained_study_reports_all_contrasts_and_refuses_missing_support() {
    let outcomes = [0.0, 2.0, 5.0, 0.0, 2.0, 5.0];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let assignment: Arc<[usize]> = [0, 1, 2, 0, 1, 2].into();
    let query = RandomizedEffectQuery::with_design(
        antecedent_core::RandomizationDesign::MultiArm {
            assignment: assignment.clone(),
            probabilities: {
                let mut rows = vec![vec![1.0 / 3.0; 3]; 6];
                rows[0] = vec![0.5, 0.1, 0.4];
                rows.into()
            },
            arms: ["control", "low", "high"].map(Arc::<str>::from).into(),
        },
        VariableId::from_raw(0),
        assignment.iter().map(|&arm| arm != 0).collect::<Vec<_>>(),
        [0.5, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        (0..6).map(|i| Arc::<str>::from(format!("unit-{i}"))).collect::<Vec<_>>(),
        (0..6).map(|i| Arc::<str>::from(format!("row-{i}"))).collect::<Vec<_>>(),
        ("control", "low"),
    );
    let ctx = ExecutionContext::for_tests(73);
    let prepared =
        Study::tabular(data.clone()).query(query.clone()).build().unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let fit = result.randomized_effect().unwrap();
    assert_eq!(fit.effect.to_bits(), 2.0_f64.to_bits());
    assert_eq!(fit.estimand.as_ref(), "multi_arm_itt");
    assert_eq!(fit.assignment_design.as_ref(), "multi_arm");
    assert!((fit.minimum_assignment_probability - 0.1).abs() < 1e-12);
    assert_eq!(fit.uncertainty.as_ref(), "multi_arm_covariance_free_variance_bound_no_interval");
    assert_eq!(
        fit.multi_arm_values.iter().map(|(_, mean, _, _)| *mean).collect::<Vec<_>>(),
        [0.0, 2.0, 5.0]
    );
    assert_eq!(
        fit.multi_arm_values.iter().map(|(_, _, _, support)| *support).collect::<Vec<_>>(),
        [2, 2, 2]
    );
    assert_eq!(result.interval().as_ref().unwrap().method, antecedent_core::IntervalMethod::None);
    assert_eq!(result.support_status(), None);
    assert!(result.identification.required_assumptions.entries.iter().any(|record| matches!(
        &record.assumption, antecedent_core::Assumption::Custom { id, .. } if id.as_ref() == "known_random_assignment"
    )));
    assert_eq!(prepared.estimate(&data, &ctx).unwrap().randomized_effect().unwrap(), fit);
    let bytes = prepared.encode_contracted_result(&result, "multi-arm", &ctx).unwrap();
    let (_, header, artifact) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    assert_eq!(
        artifact.randomized_effect.as_ref().unwrap().multi_arm_values[2].1.to_bits(),
        5.0_f64.to_bits()
    );
    assert!(
        (artifact.randomized_effect.as_ref().unwrap().minimum_assignment_probability - 0.1).abs()
            < 1e-12
    );
    let mut wrong_support = artifact.clone();
    wrong_support.randomized_effect.as_mut().unwrap().minimum_assignment_probability = 1.0 / 3.0;
    assert!(
        antecedent_io::encode_analysis_result_artifact(
            &wrong_support,
            header.variable_names.clone(),
            "wrong-support"
        )
        .is_err()
    );
    let mut wrong_arm = artifact.clone();
    // The serialized result must retain a coherent primary contrast.
    wrong_arm.randomized_effect.as_mut().unwrap().multi_arm_values[1].1 = 6.0;
    assert!(
        antecedent_io::encode_analysis_result_artifact(
            &wrong_arm,
            header.variable_names.clone(),
            "wrong-arm"
        )
        .is_err()
    );
    let mut fabricated = artifact;
    fabricated.standard_error = Some(0.5);
    assert!(
        antecedent_io::encode_analysis_result_artifact(
            &fabricated,
            header.variable_names,
            "fabricated-multi-arm"
        )
        .is_err()
    );
    let mut missing = query;
    missing.design = antecedent_core::RandomizationDesign::MultiArm {
        assignment: [0, 1, 1, 0, 1, 1].into(),
        probabilities: vec![vec![1.0 / 3.0; 3]; 6].into(),
        arms: ["control", "low", "high"].map(Arc::<str>::from).into(),
    };
    assert!(missing.validate().is_err());
}

#[test]
fn graphless_bernoulli_itt_runs_and_retains_design_units() {
    let outcomes = [3.0, 0.0, 4.0, 1.0];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let query = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        [true, false, true, false],
        [0.5; 4],
        ["a", "b", "c", "d"].map(Arc::<str>::from),
        ["r0", "r1", "r2", "r3"].map(Arc::<str>::from),
        ("control", "treated"),
    );
    let study = Study::tabular(data.clone()).query(query.clone()).build().unwrap();
    let ctx = ExecutionContext::for_tests(3);
    let result = study.run(&ctx).unwrap();

    let estimate = result.randomized_effect().unwrap();
    assert_eq!(estimate.effect.to_bits(), 3.0_f64.to_bits());
    // For p = 1/2 the observed-arm conservative estimator is 4 Σy² / n².
    let expected_bound = outcomes.iter().map(|y| y * y).sum::<f64>() / 4.0;
    assert_eq!(estimate.variance_upper_bound.to_bits(), expected_bound.to_bits());
    assert_eq!(result.interval().as_ref().unwrap().method, antecedent_core::IntervalMethod::None);
    assert_eq!(
        estimate.assignment_units.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
        ["a", "b", "c", "d"]
    );
    assert_eq!(
        estimate.outcome_units.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
        ["r0", "r1", "r2", "r3"]
    );
    assert_eq!(result.treatment, None);
    assert_eq!(result.support_status(), None);

    let prepared =
        Study::tabular(data.clone()).query(query).build().unwrap().prepare(&ctx).unwrap();
    let prepared_result = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(prepared_result.randomized_effect().unwrap().effect.to_bits(), 3.0_f64.to_bits());
    assert_eq!(
        prepared_result.randomized_effect().unwrap().variance_upper_bound.to_bits(),
        expected_bound.to_bits()
    );
    let bytes = prepared
        .encode_contracted_result(&prepared_result, "bernoulli-conservative-bound", &ctx)
        .unwrap();
    let (mut container, header, current) =
        antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    assert_eq!(
        current.randomized_effect.as_ref().unwrap().uncertainty,
        "bernoulli_ht_conservative_variance_no_interval"
    );
    assert_eq!(
        current.randomized_effect.as_ref().unwrap().variance.to_bits(),
        expected_bound.to_bits()
    );
    // An old point-only record remains inspectable with its old label and value,
    // but the same stale record cannot be emitted by the current encoder.
    let mut legacy = current;
    let old_fit = legacy.randomized_effect.as_mut().unwrap();
    old_fit.uncertainty = "bernoulli_ht_design_variance_no_interval".into();
    old_fit.variance = 3.25;
    assert!(
        antecedent_io::encode_analysis_result_artifact(
            &legacy,
            header.variable_names.clone(),
            "old-bound-new-export"
        )
        .is_err()
    );
    let body_index =
        container.sections.iter().position(|s| s.id == "analysis_result.body").unwrap();
    let (descriptor, section) = antecedent_io::pack_section_shared(
        "analysis_result.body",
        "application/cbor",
        antecedent_io::to_cbor(&legacy).unwrap().into(),
        antecedent_io::CompressPolicy::Auto,
    );
    container.sections[body_index] = section;
    container.manifest.sections[body_index] = descriptor;
    let mut old_bytes = Vec::new();
    container.write_to(&mut old_bytes).unwrap();
    let (_, _, old_body) = antecedent_io::decode_analysis_result_artifact(&old_bytes).unwrap();
    let old_fit = old_body.randomized_effect.unwrap();
    assert_eq!(old_fit.uncertainty, "bernoulli_ht_design_variance_no_interval");
    assert_eq!(old_fit.variance.to_bits(), 3.25_f64.to_bits());

    let refreshed = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(refreshed.randomized_effect().unwrap().effect.to_bits(), 3.0_f64.to_bits());
    assert_eq!(refreshed.treatment, None);
}

#[test]
fn fixed_cuped_bernoulli_itt_adjusts_in_native_retained_execution() {
    let baseline = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
    let outcomes = [2.0, 0.0, 6.0, 4.0, 10.0, 8.0, 14.0, 12.0];
    let data =
        TabularData::from_f64_columns([("outcome", &outcomes[..]), ("baseline", &baseline[..])])
            .unwrap();
    let query = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        [true, false, true, false, true, false, true, false],
        [0.5; 8],
        (0..8).map(|i| Arc::<str>::from(format!("u{i}"))).collect::<Vec<_>>(),
        (0..8).map(|i| Arc::<str>::from(format!("y{i}"))).collect::<Vec<_>>(),
        ("control", "treated"),
    )
    .with_fixed_cuped(VariableId::from_raw(1), 4.0);
    let result = Study::tabular(data.clone())
        .query(query.clone())
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(47))
        .unwrap();
    let adjusted = result.randomized_effect().unwrap();
    assert_eq!(adjusted.effect.to_bits(), 2.0_f64.to_bits());
    assert_eq!(adjusted.variance_upper_bound.to_bits(), 1.0_f64.to_bits());
    assert_eq!(
        adjusted.uncertainty.as_ref(),
        "bernoulli_fixed_cuped_ht_conservative_variance_no_interval"
    );
    assert_eq!(result.interval().as_ref().unwrap().method, antecedent_core::IntervalMethod::None);
    assert!(result.identification.required_assumptions.entries.iter().any(|record| matches!(
        &record.assumption, antecedent_core::Assumption::Custom { id, .. }
        if id.as_ref() == "fixed_pre_assignment_cuped"
    )));
    let cupac = Study::tabular(data.clone())
        .query(query.with_cupac())
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(47))
        .unwrap();
    let declared = cupac.randomized_effect().unwrap();
    assert_eq!(declared.effect.to_bits(), adjusted.effect.to_bits());
    assert_eq!(declared.variance_upper_bound.to_bits(), adjusted.variance_upper_bound.to_bits());
    let has = |result: &antecedent::StudyResult, needle: &str| {
        result.identification.required_assumptions.entries.iter().any(|record| {
            matches!(
                &record.assumption,
                antecedent_core::Assumption::Custom { id, .. } if id.as_ref() == needle
            )
        })
    };
    assert!(has(&cupac, "pre_assignment_prediction"));
    assert!(!has(&cupac, "fixed_pre_assignment_cuped"));
    let bare = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        [true, false, true, false, true, false, true, false],
        [0.5; 8],
        (0..8).map(|i| Arc::<str>::from(format!("u{i}"))).collect::<Vec<_>>(),
        (0..8).map(|i| Arc::<str>::from(format!("y{i}"))).collect::<Vec<_>>(),
        ("control", "treated"),
    )
    .with_cupac();
    assert!(bare.validate().is_err(), "CUPAC without a coefficient is not a query flag");
}

#[test]
fn bernoulli_cupac_reuses_the_estimated_cuped_kernel() {
    use antecedent::analysis::randomized_adjustment::RandomizedAdjustment;

    let baseline = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
    let outcomes = [2.0, 0.0, 6.0, 4.0, 10.0, 8.0, 14.0, 12.0];
    let data =
        TabularData::from_f64_columns([("outcome", &outcomes[..]), ("baseline", &baseline[..])])
            .unwrap();
    let query = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        [true, false, true, false, true, false, true, false],
        [0.5; 8],
        (0..8).map(|i| Arc::<str>::from(format!("u{i}"))).collect::<Vec<_>>(),
        (0..8).map(|i| Arc::<str>::from(format!("y{i}"))).collect::<Vec<_>>(),
        ("control", "treated"),
    );
    let run = |adjustment| {
        Study::tabular(data.clone())
            .query(query.clone())
            .randomized_adjustment(adjustment)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(48))
            .unwrap()
    };
    let cuped = run(RandomizedAdjustment::EstimatedCuped { covariate: VariableId::from_raw(1) });
    let cupac = run(RandomizedAdjustment::EstimatedCupac { covariate: VariableId::from_raw(1) });
    let (measured, predicted) =
        (cuped.randomized_effect().unwrap(), cupac.randomized_effect().unwrap());
    assert_eq!(predicted.effect.to_bits(), measured.effect.to_bits());
    assert_eq!(predicted.variance_upper_bound.to_bits(), measured.variance_upper_bound.to_bits());
    assert_eq!(predicted.uncertainty, measured.uncertainty);
    let has = |result: &antecedent::StudyResult, needle: &str| {
        result.identification.required_assumptions.entries.iter().any(|record| {
            matches!(
                &record.assumption,
                antecedent_core::Assumption::Custom { id, .. } if id.as_ref() == needle
            )
        })
    };
    assert!(has(&cuped, "estimated_pre_assignment_cuped"));
    assert!(has(&cupac, "pre_assignment_prediction"));
    assert!(!has(&cupac, "estimated_pre_assignment_cuped"));
}

#[test]
fn multi_covariate_ancova_runs_in_retained_study_and_artifact() {
    let assignment = [false, true, false, true, true, false, true, false];
    let x1 = [0., 1., 2., 3., 4., 5., 6., 7.];
    let x2 = [1., 0., 1., 0., 1., 0., 1., 0.];
    let y =
        (0..8).map(|i| 3. + 2. * f64::from(assignment[i]) + 4. * x1[i] - x2[i]).collect::<Vec<_>>();
    let data = TabularData::from_f64_columns([
        ("outcome", y.as_slice()),
        ("baseline_a", &x1),
        ("baseline_b", &x2),
    ])
    .unwrap();
    let base = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        assignment,
        [0.5; 8],
        (0..8).map(|i| Arc::<str>::from(format!("u{i}"))).collect::<Vec<_>>(),
        (0..8).map(|i| Arc::<str>::from(format!("y{i}"))).collect::<Vec<_>>(),
        ("control", "treated"),
    );
    let query = base.clone().with_ancova(vec![VariableId::from_raw(1), VariableId::from_raw(2)]);
    let ctx = ExecutionContext::for_tests(67);
    let prepared =
        Study::tabular(data.clone()).query(query).build().unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let adjusted = result.randomized_effect().unwrap();
    assert!((adjusted.effect - 2.).abs() < 1e-10);
    assert!(adjusted.variance_upper_bound < 1e-20);
    assert_eq!(adjusted.uncertainty.as_ref(), "bernoulli_ancova_hc0_variance_no_interval");
    assert_eq!(result.interval().as_ref().unwrap().method, antecedent_core::IntervalMethod::None);
    assert!(result.identification.required_assumptions.entries.iter().any(|record| matches!(
        &record.assumption, antecedent_core::Assumption::Custom { id, .. }
        if id.as_ref() == "ancova_pre_assignment_covariates"
    )));
    let bytes = prepared.encode_contracted_result(&result, "ancova", &ctx).unwrap();
    let (_, header, artifact) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    assert_eq!(
        artifact.randomized_effect.as_ref().unwrap().uncertainty,
        "bernoulli_ancova_hc0_variance_no_interval"
    );
    let mut forged = artifact;
    forged.standard_error = Some(0.1);
    assert!(
        antecedent_io::encode_analysis_result_artifact(
            &forged,
            header.variable_names,
            "forged-ancova"
        )
        .is_err()
    );
    assert!(
        base.clone()
            .with_ancova(vec![VariableId::from_raw(1), VariableId::from_raw(1)])
            .validate()
            .is_err()
    );
    assert!(
        base.with_fixed_cuped(VariableId::from_raw(1), 4.)
            .with_ancova(vec![VariableId::from_raw(2)])
            .validate()
            .is_err()
    );
}

#[test]
fn bernoulli_encouragement_retains_wald_cace_and_refuses_fabricated_interval() {
    let outcomes = [5.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let base = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        [true, false, true, false, true, false, true, false],
        [0.5; 8],
        (0..8).map(|i| Arc::<str>::from(format!("u{i}"))).collect::<Vec<_>>(),
        (0..8).map(|i| Arc::<str>::from(format!("y{i}"))).collect::<Vec<_>>(),
        ("control", "encouraged"),
    );
    let query = base
        .clone()
        .with_received_treatment([true, false, true, false, false, false, false, false]);
    let ctx = ExecutionContext::for_tests(57);
    let prepared =
        Study::tabular(data.clone()).query(query).build().unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let effect = result.randomized_effect().unwrap();
    assert_eq!(effect.effect.to_bits(), 4.0_f64.to_bits());
    assert_eq!(effect.intention_to_treat_effect, Some(2.0));
    assert_eq!(effect.first_stage_effect, Some(0.5));
    assert!((effect.variance_upper_bound - 16.0 / 7.0).abs() < 1e-12);
    assert_eq!(effect.estimand.as_ref(), "cace_late");
    assert_eq!(effect.uncertainty.as_ref(), "bernoulli_wald_cace_influence_variance_no_interval");
    assert_eq!(result.interval().as_ref().unwrap().method, antecedent_core::IntervalMethod::None);
    assert!(result.identification.required_assumptions.entries.iter().any(|record| matches!(
        &record.assumption, antecedent_core::Assumption::Custom { id, .. }
        if id.as_ref() == "exclusion_restriction"
    )));
    let bytes = prepared.encode_contracted_result(&result, "cace", &ctx).unwrap();
    let (_, header, artifact) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    assert_eq!(artifact.randomized_effect.as_ref().unwrap().first_stage_effect, Some(0.5));
    let mut fabricated = artifact;
    fabricated.standard_error = Some(1.0);
    assert!(
        antecedent_io::encode_analysis_result_artifact(
            &fabricated,
            header.variable_names,
            "fabricated-cace"
        )
        .is_err()
    );
    let zero_stage = base.with_received_treatment([false; 8]);
    assert!(Study::tabular(data).query(zero_stage).build().unwrap().run(&ctx).is_err());
}

#[test]
fn one_sided_treatment_on_treated_is_distinct_and_refuses_two_sided_receipt() {
    // Only encouraged recipients have a +4 treatment response. Under one-sided
    // noncompliance and exclusion, the recipient ATT equals the Wald ratio.
    let outcomes = [5.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let base = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        [true, false, true, false, true, false, true, false],
        [0.5; 8],
        (0..8).map(|i| Arc::<str>::from(format!("u{i}"))).collect::<Vec<_>>(),
        (0..8).map(|i| Arc::<str>::from(format!("y{i}"))).collect::<Vec<_>>(),
        ("control", "encouraged"),
    );
    let query = base
        .clone()
        .with_treatment_on_treated([true, false, true, false, false, false, false, false]);
    let ctx = ExecutionContext::for_tests(63);
    let prepared =
        Study::tabular(data.clone()).query(query).build().unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let section = result.randomized_effect().unwrap();
    assert_eq!(section.estimand.as_ref(), "treatment_on_treated");
    assert_eq!(section.effect.to_bits(), 4.0_f64.to_bits());
    assert_eq!(section.intention_to_treat_effect, Some(2.0));
    assert_eq!(section.first_stage_effect, Some(0.5));
    assert!(section.interval_95.is_none());
    assert!(result.identification.required_assumptions.entries.iter().any(|record| matches!(
        &record.assumption, antecedent_core::Assumption::Custom { id, .. }
        if id.as_ref() == "one_sided_noncompliance"
    )));
    let bytes = prepared.encode_contracted_result(&result, "tot", &ctx).unwrap();
    let (_, header, mut artifact) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    assert_eq!(artifact.randomized_effect.as_ref().unwrap().estimand, "treatment_on_treated");
    artifact.randomized_effect.as_mut().unwrap().estimand = "cace_late".into();
    assert!(
        antecedent_io::encode_analysis_result_artifact(
            &artifact,
            header.variable_names,
            "forged-tot"
        )
        .is_err()
    );
    let two_sided =
        base.with_treatment_on_treated([true, true, true, false, false, false, false, false]);
    assert!(two_sided.validate().is_err());
}

#[test]
fn complete_randomization_enumerates_fisher_sharp_null_without_interval() {
    let outcomes = [1.0, 2.0, 3.0, 4.0];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let base = RandomizedEffectQuery::with_design(
        antecedent_core::RandomizationDesign::Complete { treated_units: 2 },
        VariableId::from_raw(0),
        [true, true, false, false],
        [0.5; 4],
        ["u0", "u1", "u2", "u3"].map(Arc::<str>::from),
        ["y0", "y1", "y2", "y3"].map(Arc::<str>::from),
        ("control", "treated"),
    );
    let ctx = ExecutionContext::for_tests(61);
    let prepared = Study::tabular(data.clone())
        .query(base.clone().with_exact_randomization_test())
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let effect = result.randomized_effect().unwrap();
    assert_eq!(effect.effect.to_bits(), (-2.0_f64).to_bits());
    assert_eq!(effect.randomization_allocations, Some(6));
    assert!((effect.randomization_p_value.unwrap() - 1.0 / 3.0).abs() < 1e-12);
    assert_eq!(
        prepared
            .estimate(&data, &ctx)
            .unwrap()
            .randomized_effect()
            .as_ref()
            .unwrap()
            .randomization_p_value,
        effect.randomization_p_value
    );
    assert_eq!(result.interval().as_ref().unwrap().method, antecedent_core::IntervalMethod::None);
    assert!(result.identification.required_assumptions.entries.iter().any(|record| matches!(
        &record.assumption, antecedent_core::Assumption::Custom { id, .. }
        if id.as_ref() == "fisher_sharp_null_two_sided"
    )));
    let bytes = prepared.encode_contracted_result(&result, "fisher", &ctx).unwrap();
    let (_, header, artifact) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    assert_eq!(artifact.randomized_effect.as_ref().unwrap().randomization_allocations, Some(6));
    let mut fabricated = artifact;
    fabricated.randomized_effect.as_mut().unwrap().randomization_p_value = Some(0.0);
    assert!(
        antecedent_io::encode_analysis_result_artifact(
            &fabricated,
            header.variable_names,
            "fabricated-fisher"
        )
        .is_err()
    );
    // A Bernoulli design is tested exactly while its probability-weighted assignments can be
    // enumerated: at most twenty rows.
    let bernoulli = |n: usize| {
        RandomizedEffectQuery::bernoulli_itt(
            VariableId::from_raw(0),
            (0..n).map(|i| i % 2 == 0).collect::<Vec<_>>(),
            vec![0.5; n],
            (0..n).map(|i| Arc::<str>::from(format!("u{i}"))).collect::<Vec<_>>(),
            (0..n).map(|i| Arc::<str>::from(format!("y{i}"))).collect::<Vec<_>>(),
            ("control", "treated"),
        )
        .with_exact_randomization_test()
    };
    assert!(bernoulli(4).validate().is_ok());
    assert!(bernoulli(20).validate().is_ok());
    assert!(bernoulli(21).validate().is_err());
}

#[test]
fn fixed_cell_factorial_reports_both_main_effects_and_interaction_without_interval() {
    let outcomes = [0.0, 2.0, 2.0, 4.0, 1.0, 3.0, 5.0, 7.0];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let second = [false, false, false, false, true, true, true, true];
    let primary = [false, false, true, true, false, false, true, true];
    let query = RandomizedEffectQuery::with_design(
        antecedent_core::RandomizationDesign::Factorial2x2 {
            second_factor_assignment: second.into(),
            cell_counts: [2; 4],
            second_factor_arms: (Arc::from("off"), Arc::from("on")),
        },
        VariableId::from_raw(0),
        primary,
        [0.5; 8],
        (0..8).map(|i| Arc::<str>::from(format!("u{i}"))).collect::<Vec<_>>(),
        (0..8).map(|i| Arc::<str>::from(format!("y{i}"))).collect::<Vec<_>>(),
        ("control", "treated"),
    );
    let ctx = ExecutionContext::for_tests(67);
    let prepared =
        Study::tabular(data.clone()).query(query.clone()).build().unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let factorial = result.randomized_effect().unwrap();
    assert_eq!(factorial.effect.to_bits(), 3.0_f64.to_bits());
    assert_eq!(factorial.second_factor_effect, Some(2.0));
    assert_eq!(factorial.factorial_interaction, Some(2.0));
    assert_eq!(factorial.variance_upper_bound.to_bits(), 1.0_f64.to_bits());
    assert_eq!(factorial.second_factor_variance, Some(1.0));
    assert_eq!(factorial.factorial_interaction_variance, Some(4.0));
    assert_eq!(factorial.estimand.as_ref(), "factorial_primary_main_effect");
    assert_eq!(result.interval().as_ref().unwrap().method, antecedent_core::IntervalMethod::None);
    assert_eq!(result.support_status(), None);
    assert!(result.identification.required_assumptions.entries.iter().any(|record| matches!(
        &record.assumption, antecedent_core::Assumption::Custom { id, .. }
        if id.as_ref() == "known_random_assignment"
    )));
    let bytes = prepared.encode_contracted_result(&result, "factorial", &ctx).unwrap();
    let (_, header, artifact) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    assert_eq!(artifact.randomized_effect.as_ref().unwrap().factorial_interaction, Some(2.0));
    let mut fabricated = artifact;
    fabricated.randomized_effect.as_mut().unwrap().factorial_interaction_variance = Some(0.0);
    assert!(
        antecedent_io::encode_analysis_result_artifact(
            &fabricated,
            header.variable_names,
            "fabricated-factorial"
        )
        .is_err()
    );
    let mut unsupported = query;
    unsupported.assignment_probabilities = [0.25; 8].into();
    assert!(unsupported.validate().is_err());
}

#[test]
fn switchback_itt_retains_periods_and_sequence_variance() {
    let assignment = [true, false, false, true].repeat(4);
    let outcomes = (0..4)
        .flat_map(|sequence| {
            [true, false, false, true].into_iter().map(move |treated| {
                10.0 * sequence as f64 + if treated { sequence as f64 + 1.0 } else { 0.0 }
            })
        })
        .collect::<Vec<_>>();
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
    let sequences = (0..4)
        .flat_map(|sequence| (0..4).map(move |_| Arc::<str>::from(format!("s{sequence}"))))
        .collect::<Vec<_>>();
    let periods = (0..4)
        .flat_map(|_| (0..4).map(|period| Arc::<str>::from(format!("p{period}"))))
        .collect::<Vec<_>>();
    let query = RandomizedEffectQuery::with_design(
        antecedent_core::RandomizationDesign::Switchback { periods: periods.clone().into() },
        VariableId::from_raw(0),
        assignment,
        [0.5; 16],
        sequences,
        (0..16).map(|i| Arc::<str>::from(format!("row-{i}"))).collect::<Vec<_>>(),
        ("off", "on"),
    );
    let context = ExecutionContext::for_tests(48);
    let prepared =
        Study::tabular(data.clone()).query(query).build().unwrap().prepare(&context).unwrap();
    let result = prepared.estimate(&data, &context).unwrap();
    let estimate = result.randomized_effect().unwrap();
    assert_eq!(estimate.effect.to_bits(), 2.5_f64.to_bits());
    assert!((estimate.variance_upper_bound - 5.0 / 12.0).abs() < 1e-12);
    assert_eq!(estimate.assignment_design.as_ref(), "switchback");
    assert_eq!(estimate.periods.as_ref(), periods.as_slice());
    assert_eq!(
        estimate.uncertainty.as_ref(),
        "switchback_independent_sequence_sandwich_variance_no_interval"
    );
    assert_eq!(result.interval().as_ref().unwrap().method, antecedent_core::IntervalMethod::None);
    assert!(result.identification.required_assumptions.entries.iter().any(|record| matches!(
        &record.assumption, antecedent_core::Assumption::Custom { id, .. }
        if id.as_ref() == "switchback_no_carryover"
    )));
    let bytes = prepared.encode_contracted_result(&result, "switchback", &context).unwrap();
    let (_, header, artifact) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    assert_eq!(artifact.estimate, Some(2.5));
    assert_eq!(artifact.standard_error, None);
    assert_eq!(artifact.interval_lower, None);
    assert_eq!(artifact.interval_upper, None);
    assert!((artifact.randomized_effect.as_ref().unwrap().variance - 5.0 / 12.0).abs() < 1e-12);
    assert_eq!(
        artifact.randomized_effect.as_ref().unwrap().periods,
        ["p0", "p1", "p2", "p3"].repeat(4)
    );
    let mut fabricated = artifact.clone();
    fabricated.standard_error = Some(0.1);
    assert!(
        antecedent_io::encode_analysis_result_artifact(
            &fabricated,
            header.variable_names,
            "fabricated-switchback"
        )
        .is_err()
    );
    let antecedent_io::CausalQueryWire::RandomizedEffect(wire) = artifact.query else {
        panic!("switchback artifact must retain randomized query");
    };
    assert_eq!(wire.periods, ["p0", "p1", "p2", "p3"].repeat(4));
}

#[test]
fn graphless_complete_and_stratified_itt_use_neyman_variance() {
    let context = ExecutionContext::for_tests(4);
    let outcomes = [2.0, 0.0, 4.0, 2.0, 6.0, 4.0, 8.0, 6.0];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let units = (0..8).map(|i| Arc::<str>::from(format!("unit-{i}"))).collect::<Vec<_>>();
    let assignment = [true, false, true, false, true, false, true, false];

    let complete = RandomizedEffectQuery::with_design(
        antecedent_core::RandomizationDesign::Complete { treated_units: 4 },
        VariableId::from_raw(0),
        assignment,
        [0.5; 8],
        units.clone(),
        units.clone(),
        ("control", "treated"),
    );
    let complete_result =
        Study::tabular(data.clone()).query(complete).build().unwrap().run(&context).unwrap();
    let complete_effect = complete_result.randomized_effect().unwrap();
    assert_eq!(complete_effect.effect.to_bits(), 2.0_f64.to_bits());
    assert!((complete_effect.variance_upper_bound - 10.0 / 3.0).abs() < 1e-12);
    assert_eq!(complete_effect.assignment_design.as_ref(), "complete");
    assert_eq!(complete_effect.control_units, 4);
    assert_eq!(complete_effect.treatment_units, 4);
    assert_eq!(
        complete_effect.uncertainty.as_ref(),
        "complete_neyman_variance_upper_bound_no_interval"
    );

    let blocks = ["north", "north", "north", "north", "south", "south", "south", "south"]
        .map(Arc::<str>::from);
    let stratified = RandomizedEffectQuery::with_design(
        antecedent_core::RandomizationDesign::Stratified {
            blocks: Arc::from(blocks),
            treated_per_row: Arc::from([2; 8]),
        },
        VariableId::from_raw(0),
        assignment,
        [0.5; 8],
        units.clone(),
        units,
        ("control", "treated"),
    );
    let stratified_study = Study::tabular(data.clone()).query(stratified).build().unwrap();
    let prepared = stratified_study.prepare(&context).unwrap();
    let stratified_effect =
        prepared.estimate(&data, &context).unwrap().into_randomized_effect().unwrap();
    assert_eq!(stratified_effect.effect.to_bits(), 2.0_f64.to_bits());
    assert!((stratified_effect.variance_upper_bound - 1.0).abs() < 1e-12);
    assert_eq!(stratified_effect.assignment_design.as_ref(), "stratified");
    assert_eq!(stratified_effect.blocks.len(), 8);
    assert_eq!(
        stratified_effect.uncertainty.as_ref(),
        "stratified_neyman_variance_upper_bound_no_interval"
    );
}

#[test]
fn cluster_randomized_itt_uses_cluster_totals_and_assignment_units() {
    let outcomes = [6.0, 8.0, 4.0, 1.0, 3.0, 2.0];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let query = RandomizedEffectQuery::with_design(
        antecedent_core::RandomizationDesign::Cluster { treated_clusters: 2 },
        VariableId::from_raw(0),
        [true, true, true, false, false, false],
        [0.5; 6],
        ["a", "a", "b", "c", "c", "d"].map(Arc::<str>::from),
        ["r0", "r1", "r2", "r3", "r4", "r5"].map(Arc::<str>::from),
        ("control", "treated"),
    );
    let context = ExecutionContext::for_tests(37);
    let result =
        Study::tabular(data.clone()).query(query.clone()).build().unwrap().run(&context).unwrap();
    let estimate = result.randomized_effect().unwrap();
    assert_eq!(estimate.effect.to_bits(), 4.0_f64.to_bits());
    assert!((estimate.variance_upper_bound - 104.0 / 9.0).abs() < 1e-12);
    assert_eq!(estimate.control_units, 2);
    assert_eq!(estimate.treatment_units, 2);
    assert_eq!(estimate.assignment_design.as_ref(), "cluster");
    assert_eq!(estimate.uncertainty.as_ref(), "cluster_neyman_variance_upper_bound_no_interval");
    assert!(result.identification.required_assumptions.entries.iter().any(|record| matches!(
        &record.assumption, antecedent_core::Assumption::Custom { id, .. }
        if id.as_ref() == "no_between_cluster_interference"
    )));
    assert_eq!(result.support_status(), None);
    let prepared =
        Study::tabular(data.clone()).query(query).build().unwrap().prepare(&context).unwrap();
    assert_eq!(
        prepared.estimate(&data, &context).unwrap().randomized_effect(),
        result.randomized_effect()
    );
}

#[test]
fn cluster_randomized_itt_refuses_inconsistent_assignment_or_sparse_arms() {
    let outcomes = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let make = |assignment: Vec<bool>, treated_clusters: usize| {
        RandomizedEffectQuery::with_design(
            antecedent_core::RandomizationDesign::Cluster { treated_clusters },
            VariableId::from_raw(0),
            assignment,
            [0.5; 6],
            ["a", "a", "b", "c", "c", "d"].map(Arc::<str>::from),
            ["r0", "r1", "r2", "r3", "r4", "r5"].map(Arc::<str>::from),
            ("control", "treated"),
        )
    };
    let context = ExecutionContext::for_tests(38);
    assert!(
        Study::tabular(data.clone())
            .query(make(vec![true, false, true, false, false, false], 2))
            .build()
            .unwrap()
            .run(&context)
            .is_err()
    );
    assert!(
        Study::tabular(data)
            .query(make(vec![true, true, false, false, false, false], 1))
            .build()
            .unwrap()
            .run(&context)
            .is_err()
    );
}

#[test]
fn complete_randomization_keeps_its_own_neyman_construction_at_300_rows() {
    use antecedent_core::RandomizationDesign;

    let n = 300;
    let assignment = (0..n).map(|i| i % 2 == 0).collect::<Vec<_>>();
    let outcomes = (0..n)
        .map(|i| 1.0 + 0.3 * f64::from(assignment[i]) + 0.8 * (i as f64 * 0.3).sin())
        .collect::<Vec<_>>();
    let units = (0..n).map(|i| Arc::<str>::from(format!("unit-{i}"))).collect::<Vec<_>>();
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
    let query = RandomizedEffectQuery::with_design(
        RandomizationDesign::Complete { treated_units: 150 },
        VariableId::from_raw(0),
        assignment.clone(),
        vec![0.5; n],
        units.clone(),
        units,
        ("control", "treated"),
    );
    let result = Study::tabular(data)
        .query(query)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(0x300_C0DE))
        .unwrap();
    let fit = result.randomized_effect().unwrap();
    assert_eq!(fit.assignment_design.as_ref(), "complete");
    assert_eq!(fit.uncertainty.as_ref(), "complete_neyman_normal_interval");
    let [lower, upper] = fit.interval_95.expect("complete randomization publishes its interval");
    // Neyman: difference of arm means, sqrt(s1^2/n1 + s0^2/n0), normal 95% interval.
    let moments = |want: bool| {
        let ys: Vec<f64> = (0..n).filter(|&i| assignment[i] == want).map(|i| outcomes[i]).collect();
        let m = ys.len() as f64;
        let mean = ys.iter().sum::<f64>() / m;
        (mean, ys.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / (m - 1.0) / m)
    };
    let ((mt, vt), (mc, vc)) = (moments(true), moments(false));
    let (effect, se) = (mt - mc, (vt + vc).sqrt());
    assert!((fit.effect - effect).abs() < 1e-9, "{} vs {effect}", fit.effect);
    assert!((fit.standard_error.unwrap() - se).abs() < 1e-9, "{:?} vs {se}", fit.standard_error);
    assert!((lower - (effect - 1.959_963_984_540_054 * se)).abs() < 1e-9, "{lower}");
    assert!((upper - (effect + 1.959_963_984_540_054 * se)).abs() < 1e-9, "{upper}");
    assert_eq!(result.support_status(), Some(antecedent::support::CellStatus::Supported));
}

#[test]
fn fisher_large_scale_includes_the_observed_allocation() {
    let outcomes = [
        -7.199_619_291_182_174,
        -6.495_018_842_300_632,
        -9.402_742_742_215_064,
        -7_413_320_277_575_814.0,
        -0.430_139_582_939_972_45,
    ];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let query = RandomizedEffectQuery::with_design(
        antecedent_core::RandomizationDesign::Complete { treated_units: 2 },
        VariableId::from_raw(0),
        [false, false, true, true, false],
        [0.4; 5],
        ["u0", "u1", "u2", "u3", "u4"].map(Arc::<str>::from),
        ["y0", "y1", "y2", "y3", "y4"].map(Arc::<str>::from),
        ("control", "treated"),
    )
    .with_exact_randomization_test();
    let ctx = ExecutionContext::for_tests(61);
    let result = Study::tabular(data.clone())
        .query(query)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    let effect = result.randomized_effect().unwrap();
    assert_eq!(effect.randomization_allocations, Some(10));
    assert!(effect.randomization_p_value.unwrap() >= 0.1);
}

#[test]
fn multi_arm_authority_binds_assignment_and_outcome_unit_roles() {
    use antecedent::analysis::decision_result::{
        MultiArmDecisionAuthority, project_multi_arm_means,
    };
    let outcomes = [0.0, 2.0, 5.0, 0.0, 2.0, 5.0];
    let data = TabularData::from_f64_columns([("outcome", &outcomes[..])]).unwrap();
    let assignment: Arc<[usize]> = [0, 1, 2, 0, 1, 2].into();
    let ctx = ExecutionContext::for_tests(73);
    let mut cases = Vec::new();
    for swap_assignment in [false, true] {
        for swap_outcome in [false, true] {
            let mut assignment_units: Vec<Arc<str>> =
                (0..6).map(|i| format!("unit-{i}").into()).collect();
            let mut outcome_units: Vec<Arc<str>> =
                (0..6).map(|i| format!("row-{i}").into()).collect();
            if swap_assignment {
                assignment_units.swap(0, 1);
            }
            if swap_outcome {
                outcome_units.swap(0, 1);
            }
            let query = RandomizedEffectQuery::with_design(
                antecedent_core::RandomizationDesign::MultiArm {
                    assignment: assignment.clone(),
                    probabilities: vec![vec![1.0 / 3.0; 3]; 6].into(),
                    arms: ["control", "low", "high"].map(Arc::<str>::from).into(),
                },
                VariableId::from_raw(0),
                assignment.iter().map(|&arm| arm != 0).collect::<Vec<_>>(),
                vec![1.0 / 3.0; 6],
                assignment_units,
                outcome_units,
                ("control", "low"),
            );
            let result =
                Study::tabular(data.clone()).query(query).build().unwrap().run(&ctx).unwrap();
            let authority = MultiArmDecisionAuthority::from_result(&result).unwrap();
            let regimes = [("control", "r0"), ("low", "r1"), ("high", "r2")];
            let projected =
                project_multi_arm_means(Some(&authority), "target", "units", &regimes, "outcome")
                    .unwrap();
            assert_eq!(projected.labels, ["control", "low", "high"]);
            assert_eq!(projected.means, [0.0, 2.0, 5.0]);
            assert_eq!(
                projected.coordinates.iter().map(|q| q.regime_id.as_str()).collect::<Vec<_>>(),
                ["r0", "r1", "r2"]
            );
            let reordered = project_multi_arm_means(
                Some(&authority),
                "target",
                "units",
                &[regimes[2], regimes[0], regimes[1]],
                "outcome",
            )
            .unwrap();
            assert_eq!(projected.coordinates, reordered.coordinates);
            assert_eq!(projected.design_id, reordered.design_id);
            let bad = project_multi_arm_means(
                Some(&authority),
                "target",
                "units",
                &[("control", "r0"), ("low", "r1"), ("high", "r1")],
                "outcome",
            )
            .unwrap_err();
            assert_eq!(
                bad.refusal().unwrap().detail,
                antecedent_core::reason_details::decision_adapters::INVALID_CLAIMS
            );
            let missing =
                project_multi_arm_means(None, "target", "units", &regimes, "outcome").unwrap_err();
            assert_eq!(
                missing.refusal().unwrap().detail,
                antecedent_core::reason_details::decision_adapters::INVALID_CLAIMS
            );
            cases.push(((swap_assignment, swap_outcome), projected.design_id));
        }
    }
    for (left_key, left) in &cases {
        for (right_key, right) in &cases {
            assert_eq!(left == right, left_key == right_key);
        }
    }
}
