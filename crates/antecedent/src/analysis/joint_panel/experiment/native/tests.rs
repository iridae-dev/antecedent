mod acceptance_record {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assurance/verification/conformance/response/joint_panel/acceptance_record.rs"
    ));
}
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use antecedent_contract::bridge::*;
use antecedent_contract::evidence_ledger::{ObservationId, SourceDeclaration, SourceKind};
use antecedent_design::DesignError;
use antecedent_design::decision::{DecisionProblem, Utility};
use antecedent_design::decision_contract::*;

#[derive(Clone)]
struct LinearGain {
    coefficients: Vec<f64>,
    threshold: f64,
}
impl Utility<usize, PanelExperimentDecisionState> for LinearGain {
    fn evaluate_batch(
        &self,
        actions: &[usize],
        states: &[PanelExperimentDecisionState],
        out: &mut [f64],
    ) -> Result<(), DesignError> {
        for (i, a) in actions.iter().enumerate() {
            for (j, state) in states.iter().enumerate() {
                out[i * states.len() + j] = if *a == 0 {
                    0.0
                } else {
                    state.responses.iter().zip(&self.coefficients).map(|(v, c)| v * c).sum::<f64>()
                        - self.threshold
                };
            }
        }
        Ok(())
    }
}
fn bridge(
    quantity: &ScientificQuantity,
    mean: f64,
    variance: f64,
    covariance: f64,
    translation: usize,
) -> BridgeContract {
    let mut source = quantity.clone();
    source.functional_id = "declared_experimental_mean".into();
    let setting = ExposureSetting {
        population_id: quantity.population_id.clone(),
        time_start: "native_summary:0".into(),
        time_end: "native_summary:0".into(),
        dose: 1.0,
        dose_units: "native_projection".into(),
        duration: 1.0,
        duration_units: "native_summary_window".into(),
        exposure_regime: quantity.regime_id.clone(),
    };
    let mut result = BridgeContract {
        kind: BridgeKind::ParameterInterventionResponse,
        source: BridgeEndpoint { quantity: source, class: QuantityClass::ModelParameter },
        target: BridgeEndpoint {
            quantity: quantity.clone(),
            class: QuantityClass::InterventionResponse,
        },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope {
            population_id: quantity.population_id.clone(),
            regime_id: quantity.regime_id.clone(),
        },
        mapping: BridgeMapping::Affine { intercept: 0.0, slope: mean },
        assumptions: vec![BridgeAssumption {
            id: "explicit_native_translation".into(),
            kind: AssumptionKind::ParameterInterpretation,
            statement: format!(
                "The supplied paired affine experimental map answers this exact {} without converting it to a population effect",
                quantity.functional_id
            ),
            evidence: Some("separately_supplied_mapping_model".into()),
        }],
        transport: None,
        mapping_uncertainty: Some(MappingUncertainty {
            id: "paired_finite_map".into(),
            intercept_variance: 0.0,
            slope_variance: variance,
            intercept_slope_covariance: 0.0,
        }),
        source_dependence: Some(SourceMappingDependence::SlopeCovariance {
            covariance,
            evidence: "retained_joint_parameter_and_mapping_slots".into(),
        }),
        estimand_bridge: Some(EstimandBridge {
            id: "native_estimand_translation".into(),
            experiment_id: "independent_experiment".into(),
            experiment: setting.clone(),
            target: setting,
            recency_delta: 0.0,
            recency_units: "native_summary_window".into(),
            spend_delta: 0.0,
            spend_units: "native_projection".into(),
        }),
    };
    match translation {
        0 => {}
        1 => {
            result.source.quantity.population_id = "external_experimental_population".into();
            result.evidence_scope.population_id = result.source.quantity.population_id.clone();
            result.estimand_bridge.as_mut().unwrap().experiment.population_id =
                result.source.quantity.population_id.clone();
        }
        2 => {
            result.source.quantity.horizon = 2;
            let e = result.estimand_bridge.as_mut().unwrap();
            e.experiment.time_start = "historical_period:0".into();
            e.experiment.time_end = "historical_period:1".into();
            e.experiment.duration = 2.0;
            e.recency_delta = 10.0;
        }
        3 => {
            let e = result.estimand_bridge.as_mut().unwrap();
            e.experiment.dose = 0.5;
            e.spend_delta = 0.5;
        }
        4 => {
            result.source.quantity.horizon = 2;
            let e = result.estimand_bridge.as_mut().unwrap();
            e.experiment.duration = 2.0;
        }
        _ => unreachable!(),
    }
    if [1, 2, 4].contains(&translation) {
        result.transport=Some(TransportabilityPremise {id:"explicit_native_transport".into(),statement:"This stated target-specific translation applies across the declared experimental and target population/time/duration settings".into(),established_in:result.evidence_scope.clone(),applies_to:BridgeScope {population_id:quantity.population_id.clone(),regime_id:quantity.regime_id.clone()},evidence:Some("declared_transport_evidence".into())});
    }
    result.check_support().unwrap();
    result
}
fn zero() -> UtilityExpr {
    UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Input(0))
}
#[test]
fn all_native_target_kinds_execute_full_experiment_matrix_against_independent_references() {
    let ctx = ExecutionContext::for_tests(445);
    let mut fixtures = super::super::super::designs::native_experiment_fixtures();
    fixtures.push(local_chain_fixture());
    assert_eq!(fixtures.len(), 7);
    let mut rows = 0;
    for (index, ((recipe, inference, coefficients), known_truth)) in
        fixtures.into_iter().zip([4.0, 9.0, 4.0, 4.0, 5.4, 3.0, 3.0]).enumerate()
    {
        let frequentist_inference = if index == 4 {
            antecedent_estimate::joint_design::compiled::JointDesignInference::GaussianLongitudinalBootstrap {replicates: 20, seed: 559}
        } else {
            antecedent_estimate::joint_design::compiled::JointDesignInference::Frequentist
        };
        let prepared =
            super::super::super::designs::PreparedNativeJointDesign::compile(recipe, &ctx).unwrap();
        let frequentist = prepared.execute(frequentist_inference, &ctx).unwrap();
        let result = prepared.execute(inference, &ctx).unwrap();
        let binding = NativeExperimentBinding {
            coefficients,
            outcome_units: "original_response_unit".into(),
            local_ratio_regularization: if index == 6 {
                Some(LocalRatioGaussianRegularization {max_abs_intercept: 1.0, min_abs_slope: 0.5, max_abs_slope: 2.0, assumption: "The complete paired mapping law is intercept zero and slope1+0.05tanh(R-center), globally within[0.95,1.05] regardless of the ratio tail".into()})
            } else {
                None
            },
        };
        let family = [
            "switchback",
            "instrumented_dose",
            "difference_in_differences",
            "synthetic_control",
            "sequential_observational",
            "geo_experiment",
            "instrumented_dose",
        ][index];
        if index == 6 {
            assert!(
                matches!(native_prior(&result, &binding), Err(JointPanelError::Unsupported(m))
                    if m.contains("cannot become a Bayesian experimental prior")),
                "unconditioned local ratio moments are not asserted"
            );
        }
        let original_law = reference_prior(&result, &binding);
        let projected = original_law
            .draws()
            .chunks_exact(binding.coefficients.len())
            .map(|r| r.iter().zip(&binding.coefficients).map(|(v, c)| v * c).sum::<f64>())
            .sum::<f64>()
            / original_law.n_draws() as f64;
        // Observed deviations of the projected prior mean from the separately derived truth are
        // [-0.0038, -0.0012, 0.0228, -0.0020, -0.0032, 0.0075, -0.0048]; each tolerance is about
        // four times its fixture's deviation, far under the 0.3 that admitted a wrong functional.
        let tolerance = [0.015, 0.006, 0.09, 0.008, 0.013, 0.03, 0.02][index];
        assert!(
            (projected - known_truth).abs() < tolerance,
            "native target functional must recover the separately derived fixture truth {known_truth}: {projected}"
        );
        let case = [
            "switchback",
            "instrumented_dose",
            "difference_in_differences",
            "synthetic_control",
            "native_gaussian_longitudinal",
            "native_weighted_geo",
            "native_local_complier",
        ][index];
        for uncertain in [false, true] {
            for translation in 0..5 {
                sampling_law_refusal(&frequentist, &binding, &ctx);
                acceptance_record::record(
                    &format!("{family}::frequentist"),
                    uncertain,
                    translation,
                    case,
                    &frequentist.dependency_identity().to_hex(),
                    serde_json::json!({"scientific_target":frequentist.prepared().identification(),"sampling_law_prior_guard":"expected_scoped_refusal","downstream_stages":"not_applicable_sampling_law_is_not_a_prior"}),
                );
                exercise(&result, &binding, uncertain, translation, family, case, &ctx);
                rows += 3;
            }
        }
    }
    assert_eq!(
        rows, 210,
        "all seven native scientific procedures × two mappings × five translations × three decision cases"
    );
}
#[allow(
    clippy::too_many_lines,
    reason = "one reference fixture checks the complete experiment and its exact values"
)]
fn exercise(
    original: &NativeJointDesignResult,
    binding: &NativeExperimentBinding,
    uncertain: bool,
    translation: usize,
    family: &str,
    case: &str,
    ctx: &ExecutionContext,
) {
    let prior = reference_prior(original, binding);
    let width = binding.coefficients.len();
    let values = prior
        .draws()
        .chunks_exact(width)
        .map(|row| row.iter().zip(&binding.coefficients).map(|(v, c)| v * c).sum::<f64>())
        .collect::<Vec<_>>();
    let n = values.len();
    let center = values.iter().sum::<f64>() / n as f64;
    let slopes = values
        .iter()
        .map(|v| if uncertain { 1.0 + 0.05 * (v - center).tanh() } else { 1.0 })
        .collect::<Vec<_>>();
    let mean = slopes.iter().sum::<f64>() / n as f64;
    let variance = slopes.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / n as f64;
    let covariance =
        slopes.iter().zip(&values).map(|(s, v)| (s - mean) * (v - center)).sum::<f64>() / n as f64;
    let quantity = original.experiment_quantity(binding).unwrap();
    assert!(quantity.functional_id.starts_with(&original.prepared().identification().target_kind));
    let mut ledger = EvidenceLedger::new();
    let model = ledger
        .add_source(
            SourceDeclaration::new(
                original.dependency_identity().to_hex(),
                SourceKind::FittedModel,
            )
            .with_observations([ObservationId::from_key("original-native-data", b"sample")]),
        )
        .unwrap();
    let experiment = ledger
        .add_source(
            SourceDeclaration::new("independent_experiment", SourceKind::Experiment)
                .with_observations([ObservationId::from_key(
                    "new-independent-experiment",
                    b"sample",
                )]),
        )
        .unwrap();
    let mapping = ledger
        .add_source(
            SourceDeclaration::new("native_target_mapping", SourceKind::FittedModel)
                .with_observations([ObservationId::from_key("external-mapping", b"sample")]),
        )
        .unwrap();
    let observed = center + 0.2;
    let request = JointLawExperimentRequest {
        bridge: bridge(&quantity, mean, variance, covariance, translation),
        observed_mean: observed,
        observation_variance: 0.3,
        sample_size: 8,
        mapping: PanelExperimentMapping {
            dependency: original.dependency_identity(),
            intercepts: vec![0.0; n],
            slopes: slopes.clone(),
        },
        evidence: PanelExperimentEvidence { model, experiment, mapping, prior_origins: vec![] },
    };
    assert_ne!(
        original.dependency_identity(),
        original.prepared().dependency(),
        "exact posterior slots must bind prior/seed/law in addition to original data"
    );
    let mut stale = request.clone();
    stale.mapping.dependency = original.prepared().dependency();
    assert!(
        matches!(original.condition_native_experiment(binding.clone(), stale, &ledger, ctx),
            Err(JointPanelError::Unsupported(m)) if m.contains("another fitted source or numerical dependency")),
        "a source-data identity alone cannot authorize posterior mapping slots"
    );
    let mut unsupported = request.clone();
    unsupported.bridge.target.quantity.functional_id = "population_ate".into();
    assert!(
        matches!(original.condition_native_experiment(binding.clone(), unsupported, &ledger, ctx),
            Err(JointPanelError::Compile(m)) if m.contains("exact method-native functional, population and units")),
        "a native structural/cohort/donor target cannot silently acquire another population-effect meaning"
    );
    if binding.local_ratio_regularization.is_some() {
        let mut missing = binding.clone();
        missing.local_ratio_regularization = None;
        let mut bad_request = request.clone();
        bad_request.bridge.target.quantity = original.experiment_quantity(&missing).unwrap();
        assert!(
            matches!(original.condition_native_experiment(missing, bad_request, &ledger, ctx),
                Err(JointPanelError::Compile(m)) if m.contains("bridge_binding_mismatch")),
            "undefined ratio moments need a complete posterior regularization premise"
        );
        let mut invalid = binding.clone();
        invalid.local_ratio_regularization.as_mut().unwrap().max_abs_slope = 0.75;
        let mut bad_request = request.clone();
        bad_request.bridge.target.quantity = original.experiment_quantity(&invalid).unwrap();
        assert!(
            matches!(original.condition_native_experiment(invalid, bad_request, &ledger, ctx),
                Err(JointPanelError::Compile(m)) if m.contains("bridge_binding_mismatch")),
            "realizations outside claimed global support must refuse"
        );
    }
    let updated = original
        .condition_native_experiment(binding.clone(), request.clone(), &ledger, ctx)
        .unwrap();
    assert_eq!(updated.identification(), original.prepared().identification());
    let law = updated.numerical_law_source(&ledger).unwrap();
    let weights = law.metadata().weights.as_ref().unwrap();
    let mapped = values.iter().zip(&slopes).map(|(v, s)| v / s).collect::<Vec<_>>();
    let anchor = *mapped
        .iter()
        .min_by(|a, b| (observed - **a).abs().total_cmp(&(observed - **b).abs()))
        .unwrap();
    let likelihood = mapped
        .iter()
        .map(|m| ((m - anchor) * (2.0 * observed - m - anchor) / (2.0 * 0.3 / 8.0)).exp())
        .collect::<Vec<_>>();
    let mass = likelihood.iter().sum::<f64>();
    for (actual, reference) in weights.iter().zip(&likelihood) {
        assert!((actual - reference / mass).abs() < 1e-10);
    }
    for j in 0..width {
        let reference = prior
            .draws()
            .chunks_exact(width)
            .zip(&likelihood)
            .map(|(row, l)| row[j] * l / mass)
            .sum::<f64>();
        assert!((law.mean(j).unwrap() - reference).abs() < 1e-8);
    }
    let current = values.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>();
    let coords = original.experiment_quantities(binding).unwrap();
    let expr =
        binding.coefficients.iter().enumerate().fold(UtilityExpr::Const(-current), |e, (i, c)| {
            UtilityExpr::sum(e, UtilityExpr::product(UtilityExpr::Const(*c), UtilityExpr::Input(i)))
        });
    let contract = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "hold".into(),
                kind: ActionKind::Policy,
                inputs: coords.clone(),
                utility: zero(),
            },
            DecisionAction {
                id: "act".into(),
                kind: ActionKind::Policy,
                inputs: coords,
                utility: expr,
            },
        ],
        utility_units: quantity.units.clone(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: quantity.population_id.clone(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let tie = updated.decide(&contract, &ledger).unwrap();
    assert!(tie.result.actions.iter().all(|a| a.expected_utility.abs() < 1e-8));
    assert_eq!(tie.identification.target_kind, original.prepared().identification().target_kind);
    let perfect = values.iter().zip(weights).map(|(v, w)| w * (v - current).max(0.0)).sum::<f64>();
    assert!((tie.result.evpi.unwrap() - perfect).abs() < 1e-8);
    let mut constrained = contract.clone();
    constrained.constraints.push(HardConstraint {
        id: "binding_operational_capacity".into(),
        expr: UtilityExpr::sum(zero(), UtilityExpr::Const(1.0)),
        bound: 0.0,
        min_probability: 1.0,
        units: "operational_capacity".into(),
        applies_to: vec!["act".into()],
    });
    let restricted = updated.decide(&constrained, &ledger).unwrap();
    assert!(!restricted.result.actions[1].admissible);
    for gain in [-1e-6, 1e-6] {
        let mut weak = contract.clone();
        weak.actions[1].utility =
            UtilityExpr::sum(weak.actions[1].utility.clone(), UtilityExpr::Const(gain));
        let d = updated.decide(&weak, &ledger).unwrap();
        assert!((d.result.actions[1].expected_utility - gain).abs() < 1e-8);
    }
    let problem = DecisionProblem::new(
        vec![0, 1],
        Arc::new(LinearGain { coefficients: binding.coefficients.clone(), threshold: current }),
        vec![],
    );
    let candidates = [
        PanelFutureSample {
            id: "low_cost".into(),
            sample_size: 4,
            observation_variance: 1.0,
            cost_utility: Some(0.01),
        },
        PanelFutureSample {
            id: "high_cost".into(),
            sample_size: 4,
            observation_variance: 1.0,
            cost_utility: Some(0.1),
        },
    ];
    let ranking = updated.rank_next_samples(&problem, &candidates, 64, &ledger, ctx).unwrap();
    assert_eq!(ranking[0].id, "low_cost");
    assert_eq!(
        ranking[0].gross_evsi.partial_cmp(&ranking[1].gross_evsi),
        Some(std::cmp::Ordering::Equal)
    );
    let feasible_actions = restricted
        .result
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| a.admissible.then_some(i))
        .collect::<Vec<_>>();
    assert_eq!(feasible_actions, vec![0]);
    let constrained_problem = DecisionProblem::new(
        feasible_actions,
        Arc::new(LinearGain { coefficients: binding.coefficients.clone(), threshold: current }),
        vec![],
    );
    let constrained_ranking =
        updated.rank_next_samples(&constrained_problem, &candidates, 8, &ledger, ctx).unwrap();
    assert_ne!(
        constrained_ranking[0].admissible_action_identity,
        ranking[0].admissible_action_identity
    );
    assert!(
        ranking[0].gross_evsi > constrained_ranking[0].gross_evsi + 1e-12,
        "changing operational feasibility must change future information value"
    );
    for row in &constrained_ranking {
        assert!(row.gross_evsi.abs() < 1e-12);
        let cost = if row.id == "low_cost" { 0.01 } else { 0.1 };
        assert!((row.net_value.unwrap() + cost).abs() < 1e-12);
    }
    let (reference, error) = reference_evsi(&values, weights, &mapped, current);
    for row in &ranking {
        assert!(
            (row.gross_evsi - reference).abs() <= error + 6.0 * row.standard_error + 1e-9,
            "{}: {} vs reference{reference} +/-{}",
            original.prepared().identification().method,
            row.gross_evsi,
            error + 6.0 * row.standard_error
        );
    }
    let artifact = updated.export(&ledger, ctx).unwrap();
    fresh_replay(&artifact, law);
    let replay = NativeJointExperimentResult::replay(&artifact, ctx).unwrap();
    assert!(!replay.grants_current_authority());
    assert_eq!(replay.numerical_law().metadata(), law.metadata());
    assert_eq!(replay.numerical_law().draws(), law.draws());
    updated.consume_current(&artifact, &ledger, ctx).unwrap();
    // Another outcome does not inherit these weights or artifact authority.
    let mut different = request;
    different.observed_mean -= 0.4;
    let changed =
        original.condition_native_experiment(binding.clone(), different, &ledger, ctx).unwrap();
    assert!(matches!(changed.consume_current(&artifact, &ledger, ctx),
        Err(JointPanelError::Compile(m)) if m.contains("replay differs from caller-current")));
    let other = changed.numerical_law_source(&ledger).unwrap();
    assert!(
        other
            .metadata()
            .weights
            .as_ref()
            .unwrap()
            .iter()
            .zip(weights)
            .any(|(a, b)| (a - b).abs() > 1e-12)
    );
    ledger.withdraw_source(experiment, "withdrawn external evidence").unwrap();
    assert!(matches!(updated.consume_current(&artifact, &ledger, ctx),
        Err(JointPanelError::Unsupported(m)) if m.contains("missing, withdrawn or superseded")));
    let max_weight_error =
        weights.iter().zip(&likelihood).map(|(w, l)| (w - l / mass).abs()).fold(0.0_f64, f64::max);
    acceptance_record::record(
        &format!("{family}::bayesian"),
        uncertain,
        translation,
        case,
        &original.dependency_identity().to_hex(),
        serde_json::json!({"scientific_target":original.prepared().identification(),"local_ratio_regularization":binding.local_ratio_regularization,"constrained_next_study":{"evsi_reference":0.0,"evsi_absolute_error":constrained_ranking[0].gross_evsi.abs(),"quadrature_error_bound":0.0,"evsi_mcse":constrained_ranking[0].standard_error,"admissible_action_identity":constrained_ranking[0].admissible_action_identity.to_hex(),"operational_action_ids":[0],"net_value":constrained_ranking[0].net_value},"admissible_action_identity":ranking[0].admissible_action_identity.to_hex(),"original_target_truth":"checked","posterior_weight_max_error":max_weight_error,"posterior_coordinate_mean_tolerance":1e-8,"utility_and_evpi_tolerance":1e-8,"operational_exclusion":"checked","ties_and_near_ties":"checked","evsi_reference":reference,"quadrature_error_bound":error,"evsi_absolute_error":(ranking[0].gross_evsi-reference).abs(),"evsi_mcse":ranking[0].standard_error,"historical_replay":"fresh_process_checked","current_replay_and_withdrawal":"checked","changed_evidence":"changes_weights"}),
    );
}
fn reference_evsi(values: &[f64], weights: &[f64], means: &[f64], threshold: f64) -> (f64, f64) {
    let sigma = 0.5;
    let lower = means.iter().copied().fold(f64::INFINITY, f64::min) - 8.0 * sigma;
    let upper = means.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 8.0 * sigma;
    let step = (upper - lower) / 1024.0;
    let gains = values.iter().zip(weights).map(|(v, w)| w * (v - threshold)).collect::<Vec<_>>();
    let scale = 1.0 / (sigma * (2.0 * std::f64::consts::PI).sqrt());
    let mut future = 0.0;
    for cell in 0..1024 {
        let y = lower + (f64::from(cell) + 0.5) * step;
        future += step
            * means
                .iter()
                .zip(&gains)
                .map(|(m, g)| g * scale * (-0.5 * ((y - m) / sigma).powi(2)).exp())
                .sum::<f64>()
                .max(0.0);
    }
    let current = gains.iter().sum::<f64>().max(0.0);
    let absolute = gains.iter().map(|g| g.abs()).sum::<f64>();
    let error = step * 0.5 * absolute * (2.0 / std::f64::consts::PI).sqrt() / sigma
        + absolute * 2.0 * (-32.0_f64).exp() / (8.0 * (2.0 * std::f64::consts::PI).sqrt());
    (future - current, error)
}

fn sampling_law_refusal(
    original: &NativeJointDesignResult,
    binding: &NativeExperimentBinding,
    ctx: &ExecutionContext,
) {
    let quantity = original.experiment_quantity(binding).unwrap();
    let mut ledger = EvidenceLedger::new();
    let model = ledger
        .add_source(
            SourceDeclaration::new(
                original.dependency_identity().to_hex(),
                SourceKind::FittedModel,
            )
            .with_observations([ObservationId::from_key("f-model", b"sample")]),
        )
        .unwrap();
    let experiment = ledger
        .add_source(
            SourceDeclaration::new("new", SourceKind::Experiment)
                .with_observations([ObservationId::from_key("f-new", b"sample")]),
        )
        .unwrap();
    let mapping = ledger
        .add_source(
            SourceDeclaration::new("mapping", SourceKind::FittedModel)
                .with_observations([ObservationId::from_key("f-map", b"sample")]),
        )
        .unwrap();
    let request = JointLawExperimentRequest {
        bridge: bridge(&quantity, 1.0, 0.0, 0.0, 0),
        observed_mean: 0.0,
        observation_variance: 1.0,
        sample_size: 1,
        mapping: PanelExperimentMapping {
            dependency: original.dependency_identity(),
            intercepts: vec![0.0],
            slopes: vec![1.0],
        },
        evidence: PanelExperimentEvidence { model, experiment, mapping, prior_origins: vec![] },
    };
    assert!(matches!(
        original.condition_native_experiment(binding.clone(), request, &ledger, ctx),
        Err(JointPanelError::Unsupported(_))
    ));
}

fn fresh_replay(bytes: &[u8], law: &DistributionArtifact) {
    static SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let directory = std::env::temp_dir()
        .join(format!("antecedent-native-target-experiment-{}-{sequence}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(directory.join("execution.bin"), bytes).unwrap();
    let expected = (
        law.draws().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        law.metadata().weights.as_ref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
    std::fs::write(directory.join("expected.json"), serde_json::to_vec(&expected).unwrap())
        .unwrap();
    // The child must select this very test; its libtest name carries the module path.
    let prefix =
        module_path!().split_once("::").map_or(String::new(), |(_, rest)| format!("{rest}::"));
    let test_name = format!("{prefix}fresh_native_experiment_consumer");
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &test_name, "--nocapture"])
        .env("ANTECEDENT_NATIVE_TARGET_EXPERIMENT_REPLAY", &directory)
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "fresh native target replay: {}",
        String::from_utf8_lossy(&child.stderr)
    );
    assert!(
        String::from_utf8_lossy(&child.stdout).contains("running 1 test"),
        "the child selected no test: {}",
        String::from_utf8_lossy(&child.stdout)
    );
    assert!(directory.join("consumer-ran").exists());
    std::fs::remove_dir_all(directory).unwrap();
}
#[test]
fn fresh_native_experiment_consumer() {
    let Some(directory) = std::env::var_os("ANTECEDENT_NATIVE_TARGET_EXPERIMENT_REPLAY") else {
        return;
    };
    let directory = std::path::PathBuf::from(directory);
    let artifact = std::fs::read(directory.join("execution.bin")).unwrap();
    let expected: (Vec<u64>, Vec<u64>) =
        serde_json::from_slice(&std::fs::read(directory.join("expected.json")).unwrap()).unwrap();
    let replay =
        NativeJointExperimentResult::replay(&artifact, &ExecutionContext::for_tests(77)).unwrap();
    assert!(!replay.grants_current_authority());
    let law = replay.numerical_law();
    assert_eq!(law.draws().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.0);
    assert_eq!(
        law.metadata().weights.as_ref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.1
    );
    std::fs::write(directory.join("consumer-ran"), b"verified").unwrap();
}

fn reference_prior(
    original: &NativeJointDesignResult,
    binding: &NativeExperimentBinding,
) -> DistributionArtifact {
    if let JointNativeDesignLaw::LocalComplier(local) = original.law() {
        let rows = local
            .posterior
            .as_ref()
            .expect("actual original local posterior")
            .iter()
            .map(|row| vec![row[0]])
            .collect::<Vec<_>>();
        native_draw_artifact(original, binding, &rows).unwrap()
    } else {
        native_prior(original, binding).unwrap()
    }
}
fn local_chain_fixture() -> (
    antecedent_estimate::joint_design::compiled::JointDesignRecipe,
    antecedent_estimate::joint_design::compiled::JointDesignInference,
    Vec<f64>,
) {
    use antecedent_estimate::joint_design::{
        compiled::{JointDesignInference, JointDesignRecipe},
        local_instrument::{LocalInstrumentDesign, LocalInstrumentUnit},
    };
    let design = LocalInstrumentDesign {
        key: "completeprogram encouragement compliers".into(),
        population: "original encouragement population".into(),
        exclusion: "encouragement has no direct outcome effect".into(),
        monotonicity: "no defiers".into(),
        consistency_and_isolation:
            "consistent complete program and independent encouragement units".into(),
    };
    let units = (0..400)
        .map(|i| {
            let assigned = i % 2 == 0;
            let received = assigned && (i / 2) % 2 == 0;
            LocalInstrumentUnit {
                id: format!("local{i}"),
                assigned,
                received,
                probability: 0.5,
                outcome: if received { if (i / 4) % 2 == 0 { 2.0 } else { 4.0 } } else { 0.0 },
            }
        })
        .collect();
    (
        JointDesignRecipe::InstrumentedLocal { design, units },
        JointDesignInference::LocalComplierBayesian { draws: 512, seed: 445 },
        vec![1.0],
    )
}

fn check_period_weights(
    update: impl Fn(&[f64], super::super::super::JointPanelResponseFunctional) -> PanelExperimentUpdate,
) {
    use super::super::super::JointPanelResponseFunctional;
    // One coefficient per period; the experiment identity must preserve the
    // same indexing as the independently computed response functional.
    let mut cases = Vec::new();
    let period_values = [2.0_f64, 5.0, 9.0];
    for coefficients in [vec![1.0, 2.0, 0.0], vec![2.0, 1.0, 0.0], vec![1.0, 2.0, 0.0]] {
        let functional =
            JointPanelResponseFunctional::WeightedSum { coefficients: coefficients.clone() };
        let weights = super::super::super::ports::functional_weights(3, &functional).unwrap();
        let actual: f64 = weights.iter().zip(period_values).map(|(w, x)| w * x).sum();
        let expected = coefficients[0] * 2.0 + coefficients[1] * 5.0 + coefficients[2] * 9.0;
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "experiment_period_coefficient_association"
        );
        let key = coefficients.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        cases.push((key, update(&[0.0], functional).evidence_identity()));
    }
    for (key, identity) in &cases {
        for (other_key, other_identity) in &cases {
            assert_eq!(
                key == other_key,
                identity == other_identity,
                "experiment_period_weight_identity"
            );
        }
    }
    let change = JointPanelResponseFunctional::WindowChange { before: (0, 0), after: (1, 2) };
    assert_eq!(
        super::super::super::ports::functional_weights(3, &change).unwrap(),
        vec![-1.0, 0.5, 0.5]
    );
    assert_ne!(
        update(&[0.0], change).evidence_identity(),
        update(&[0.0], JointPanelResponseFunctional::WindowAverage { from: 1, until: 2 })
            .evidence_identity()
    );
    assert!(
        super::super::super::ports::functional_weights(
            3,
            &JointPanelResponseFunctional::WeightedSum { coefficients: vec![1.0, 2.0] }
        )
        .is_err()
    );
    assert!(
        super::super::super::ports::functional_weights(
            3,
            &JointPanelResponseFunctional::WindowChange { before: (0, 1), after: (1, 2) }
        )
        .is_err()
    );
}

#[test]
fn site_joint_panel_experiment_origins_and_evidence_are_ordered_and_exact() {
    use super::super::super::JointPanelResponseFunctional;
    use super::super::PanelExperimentModularPolicy;
    use crate::identity_laws::{all_distinct, bit_exact, ordered_laws};
    let id = |byte: u8| SourceId::from_digest(SemanticDigest::from_bytes([byte; 32]));
    let evidence = |priors: &[SourceId]| PanelExperimentEvidence {
        model: id(1),
        prior_origins: priors.to_vec(),
        experiment: id(2),
        mapping: id(3),
    };
    // Prior origins are reported in the update's artifact metadata and bound into its persisted
    // identity in declared order, so the program identity reads them in that order too.
    ordered_laws(&[id(4), id(5), id(6)], |priors| Some(evidence(priors).origins_identity()));
    let mut swapped = evidence(&[]);
    std::mem::swap(&mut swapped.model, &mut swapped.mapping);
    all_distinct(&[
        evidence(&[]).origins_identity(),
        evidence(&[id(4)]).origins_identity(),
        swapped.origins_identity(),
    ]);
    let quantity = ScientificQuantity {
        variable_id: "native:site:0".into(),
        variable_name: "response".into(),
        role: QuantityRole::Outcome,
        units: "response".into(),
        population_id: "site_population".into(),
        regime_id: "native:site:response".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let update =
        |intercepts: &[f64], functional: JointPanelResponseFunctional| PanelExperimentUpdate {
            bridge: bridge(&quantity, 1.0, 0.1, 0.0, 0),
            functional,
            observed_mean: 0.5,
            observation_variance: 1.0,
            sample_size: 10,
            modular_policy: PanelExperimentModularPolicy::FrozenJointImportance,
            mapping: PanelExperimentMapping {
                dependency: SemanticDigest::from_bytes([7; 32]),
                intercepts: intercepts.to_vec(),
                slopes: vec![1.0; intercepts.len()],
            },
            evidence: evidence(&[id(4)]),
        };
    // Mapping realizations are paired with the source's parameter draw slots by position.
    ordered_laws(&[0.0, 1.0, 2.0], |intercepts| {
        Some(update(intercepts, JointPanelResponseFunctional::TerminalMean).evidence_identity())
    });
    bit_exact(|mean| {
        let mut declared = update(&[0.0], JointPanelResponseFunctional::TerminalMean);
        declared.observed_mean = mean;
        Some(declared.evidence_identity())
    });
    let mut other_origins = update(&[0.0], JointPanelResponseFunctional::TerminalMean);
    other_origins.evidence = evidence(&[]);
    let mut larger = update(&[0.0], JointPanelResponseFunctional::TerminalMean);
    larger.sample_size = 11;
    all_distinct(&[
        update(&[0.0], JointPanelResponseFunctional::TerminalMean).evidence_identity(),
        update(&[0.0], JointPanelResponseFunctional::WindowAverage { from: 0, until: 0 })
            .evidence_identity(),
        update(&[0.0], JointPanelResponseFunctional::WeightedSum { coefficients: vec![1.0] })
            .evidence_identity(),
        other_origins.evidence_identity(),
        larger.evidence_identity(),
    ]);
    check_period_weights(update);
    // A joint update's components are ordered: the observed means and the sampling covariance
    // are indexed by component position.
    let component = |slope: f64| super::super::PanelJointExperimentComponent {
        bridge: bridge(&quantity, slope, 0.1, 0.0, 0),
        functional: JointPanelResponseFunctional::TerminalMean,
        mapping: PanelExperimentMapping {
            dependency: SemanticDigest::from_bytes([7; 32]),
            intercepts: vec![0.0],
            slopes: vec![slope],
        },
    };
    let joint = |slopes: &[f64], bounds: Option<Vec<f64>>| {
        super::super::PanelJointExperimentUpdate {
            components: slopes.iter().map(|&slope| component(slope)).collect(),
            observed_means: vec![0.5; slopes.len()],
            sampling_covariance: vec![1.0; slopes.len() * slopes.len()],
            sample_size: 10,
            modular_policy: PanelExperimentModularPolicy::FrozenJointImportance,
            evidence: evidence(&[]),
            contrast_bias_bounds: bounds,
        }
        .evidence_identity()
    };
    ordered_laws(&[1.0, 2.0, 3.0], |slopes| Some(joint(slopes, None)));
    all_distinct(&[
        joint(&[1.0, 2.0], None),
        joint(&[1.0, 2.0], Some(vec![0.0, 0.0])),
        joint(&[1.0, 2.0], Some(vec![0.0, 0.1])),
        component(1.0).evidence_identity(),
        component(2.0).evidence_identity(),
    ]);
}

#[test]
fn site_joint_panel_native_experiment_target_frames_the_binding_by_bits() {
    use crate::identity_laws::{all_distinct, bit_exact, ordered_laws};
    let dependency = SemanticDigest::from_bytes([3; 32]);
    let bounds = |intercept: f64, assumption: String| LocalRatioGaussianRegularization {
        max_abs_intercept: intercept,
        min_abs_slope: 0.5,
        max_abs_slope: 2.0,
        assumption,
    };
    let binding = |coefficients: &[f64],
                   regularization: Option<LocalRatioGaussianRegularization>| {
        NativeExperimentBinding {
            coefficients: coefficients.to_vec(),
            outcome_units: "unit".into(),
            local_ratio_regularization: regularization,
        }
    };
    let current = |b: &NativeExperimentBinding| {
        target_projection(dependency, b, TargetEncoding::Current).unwrap()
    };
    let released = |b: &NativeExperimentBinding| {
        target_projection(dependency, b, TargetEncoding::Released).unwrap()
    };
    // Coefficient `k` weighs native target `k`.
    ordered_laws(&[1.0, 2.0, 3.0], |coefficients| Some(current(&binding(coefficients, None))));
    // The regularization bounds are written by their bits, never through text.
    bit_exact(|x| Some(current(&binding(&[1.0], Some(bounds(x, "bounded".into()))))));
    all_distinct(&[
        current(&binding(&[1.0], None)),
        current(&binding(&[1.0, 0.0], None)),
        current(&binding(&[1.0], Some(bounds(1.0, "bounded".into())))),
        current(&binding(&[1.0], Some(bounds(2.0, "bounded".into())))),
        target_projection(
            SemanticDigest::from_bytes([4; 32]),
            &binding(&[1.0], None),
            TargetEncoding::Current,
        )
        .unwrap(),
        released(&binding(&[1.0], None)),
    ]);
    // The released encoding wrote the coefficients without a count and the regularization as
    // bare JSON text, so a binding with one more coefficient whose bits spell the text's length
    // prefix and bytes collided with it. The current encoding separates them.
    let mut assumption = String::from("b");
    let text = loop {
        let text = serde_json::to_string(&bounds(1.0, assumption.clone())).unwrap();
        if text.len() % 8 == 0 {
            break text;
        }
        assumption.push('b');
    };
    let regularized = binding(&[1.0], Some(bounds(1.0, assumption)));
    let mut spelled = vec![1.0, f64::from_bits(text.len() as u64)];
    spelled.extend(
        text.as_bytes()
            .chunks_exact(8)
            .map(|chunk| f64::from_bits(u64::from_le_bytes(chunk.try_into().unwrap()))),
    );
    let spelled = binding(&spelled, None);
    assert_eq!(released(&regularized), released(&spelled), "the released framing collides");
    assert_ne!(current(&regularized), current(&spelled));
}

#[test]
fn site_joint_panel_native_experiment_released_target_still_verifies() {
    let ctx = ExecutionContext::for_tests(445);
    let (recipe, _, coefficients) =
        super::super::super::designs::native_experiment_fixtures().remove(0);
    let prepared =
        super::super::super::designs::PreparedNativeJointDesign::compile(recipe, &ctx).unwrap();
    let result = prepared
        .execute(
            antecedent_estimate::joint_design::compiled::JointDesignInference::Frequentist,
            &ctx,
        )
        .unwrap();
    let binding = NativeExperimentBinding {
        coefficients,
        outcome_units: "original_response_unit".into(),
        local_ratio_regularization: None,
    };
    let current = result.experiment_quantity(&binding).unwrap();
    let released = result.experiment_quantity_as(&binding, TargetEncoding::Released).unwrap();
    assert_ne!(current, released, "the projection is versioned");
    // A bridge retained under either encoding names this binding's target.
    assert!(result.names_experiment_target(&binding, &current).unwrap());
    assert!(result.names_experiment_target(&binding, &released).unwrap());
    let other = NativeExperimentBinding { outcome_units: "another_unit".into(), ..binding.clone() };
    let foreign = result.experiment_quantity(&other).unwrap();
    assert!(!result.names_experiment_target(&binding, &foreign).unwrap());
    let foreign = result.experiment_quantity_as(&other, TargetEncoding::Released).unwrap();
    assert!(!result.names_experiment_target(&binding, &foreign).unwrap());
}

/// A joint update over components whose mappings hold `slots` realizations each.
fn site_joint_update(slots: &[usize]) -> super::super::PanelJointExperimentUpdate {
    let id = |byte: u8| SourceId::from_digest(SemanticDigest::from_bytes([byte; 32]));
    let quantity = ScientificQuantity {
        variable_id: "native:site:0".into(),
        variable_name: "response".into(),
        role: QuantityRole::Outcome,
        units: "response".into(),
        population_id: "site_population".into(),
        regime_id: "native:site:response".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    super::super::PanelJointExperimentUpdate {
        components: slots
            .iter()
            .map(|&n| super::super::PanelJointExperimentComponent {
                bridge: bridge(&quantity, 1.0, 0.1, 0.0, 0),
                functional: super::super::super::JointPanelResponseFunctional::TerminalMean,
                mapping: PanelExperimentMapping {
                    dependency: SemanticDigest::from_bytes([7; 32]),
                    intercepts: vec![0.5; n],
                    slopes: vec![1.0; n],
                },
            })
            .collect(),
        observed_means: vec![0.5; slots.len()],
        sampling_covariance: vec![1.0; slots.len() * slots.len()],
        sample_size: 10,
        modular_policy: super::super::PanelExperimentModularPolicy::FrozenJointImportance,
        evidence: PanelExperimentEvidence {
            model: id(1),
            prior_origins: vec![],
            experiment: id(2),
            mapping: id(3),
        },
        contrast_bias_bounds: None,
    }
}

#[test]
fn site_joint_panel_joint_dependency_counts_each_component_mapping() {
    use crate::identity_laws::{all_distinct, bit_exact};
    let source = SemanticDigest::from_bytes([9; 32]);
    let dependency = |update: &super::super::PanelJointExperimentUpdate| {
        super::super::joint::joint_dependency(source, "contract", update, &[0.5, 0.5])
    };
    // Each component's mapping is count-prefixed. Without the count, a last component with one
    // more (intercept, slope) pair whose reals spell the covariance's count and first entry
    // shared the bytes of a longer covariance: the released encoding's collision.
    let mut longer_covariance = site_joint_update(&[1, 1]);
    longer_covariance.sampling_covariance = vec![1.0, f64::from_bits(1), 1.0];
    let mut longer_mapping = site_joint_update(&[1, 1]);
    longer_mapping.components[1].mapping.intercepts = vec![0.5, f64::from_bits(3)];
    longer_mapping.components[1].mapping.slopes = vec![1.0, 1.0];
    longer_mapping.sampling_covariance = vec![1.0];
    let base = site_joint_update(&[1, 1]);
    all_distinct(&[
        dependency(&longer_covariance),
        dependency(&longer_mapping),
        dependency(&base),
        dependency(&site_joint_update(&[2, 2])),
        super::super::joint::joint_dependency(source, "other", &base, &[0.5, 0.5]),
        super::super::joint::joint_dependency(
            SemanticDigest::from_bytes([8; 32]),
            "contract",
            &base,
            &[0.5, 0.5],
        ),
    ]);
    // Realization `s` pairs with draw slot `s`.
    crate::identity_laws::ordered_array_laws(&[0.0, 1.0, 2.0], |intercepts| {
        let mut update = site_joint_update(&[3]);
        update.components[0].mapping.intercepts = intercepts.to_vec();
        Some(dependency(&update))
    });
    bit_exact(|x| {
        let mut update = site_joint_update(&[1]);
        update.observed_means[0] = x;
        Some(dependency(&update))
    });
    let mut bounded = site_joint_update(&[1, 1]);
    bounded.contrast_bias_bounds = Some(vec![0.1, 0.2]);
    let mut swapped = site_joint_update(&[1, 1]);
    swapped.contrast_bias_bounds = Some(vec![0.2, 0.1]);
    all_distinct(&[
        dependency(&site_joint_update(&[1, 1])),
        dependency(&bounded),
        dependency(&swapped),
    ]);
}

#[test]
fn site_joint_panel_future_regime_orders_weights_and_mapping() {
    use super::super::future_regime::{
        PanelFutureRegime, PanelFutureStudy, future_regime_digest, future_study_outcome_digest,
    };
    use crate::identity_laws::{all_distinct, bit_exact, ordered_laws};
    let quantity = ScientificQuantity {
        variable_id: "native:site:0".into(),
        variable_name: "response".into(),
        role: QuantityRole::Outcome,
        units: "response".into(),
        population_id: "site_population".into(),
        regime_id: "native:site:response".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let regime = |intercepts: &[f64]| PanelFutureRegime {
        functional: super::super::super::JointPanelResponseFunctional::TerminalMean,
        bridge: bridge(&quantity, 1.0, 0.1, 0.0, 0),
        mapping: PanelExperimentMapping {
            dependency: SemanticDigest::from_bytes([7; 32]),
            intercepts: intercepts.to_vec(),
            slopes: vec![1.0; intercepts.len()],
        },
        mapping_evidence: SourceId::from_digest(SemanticDigest::from_bytes([5; 32])),
    };
    let dependency = SemanticDigest::from_bytes([6; 32]);
    let weights = vec![vec![0.5, 0.5], vec![0.0, 1.0]];
    // Weight `t` of world `w` weighs period `t`; realization `s` pairs with draw slot `s`.
    ordered_laws(&[0.0, 1.0, 2.0], |intercepts| {
        Some(future_regime_digest(&regime(intercepts), dependency, &weights))
    });
    ordered_laws(&[0.25, 0.5, 0.75], |row| {
        Some(future_regime_digest(&regime(&[0.0]), dependency, &[row.to_vec()]))
    });
    bit_exact(|x| Some(future_regime_digest(&regime(&[x]), dependency, &weights)));
    all_distinct(&[
        future_regime_digest(&regime(&[0.0]), dependency, &weights),
        future_regime_digest(&regime(&[0.0]), SemanticDigest::from_bytes([2; 32]), &weights),
        future_regime_digest(&regime(&[0.0]), dependency, &[vec![0.5, 0.5]]),
        regime(&[0.0]).declaration_identity("study-a"),
        regime(&[0.0]).declaration_identity("study-b"),
        regime(&[1.0]).declaration_identity("study-a"),
    ]);
    let study = |regime: Option<PanelFutureRegime>| PanelFutureStudy {
        sample: super::super::PanelFutureSample {
            id: "study-a".into(),
            sample_size: 10,
            observation_variance: 1.0,
            cost_utility: None,
        },
        regime,
    };
    bit_exact(|x| Some(future_study_outcome_digest(dependency, &study(None), x)));
    all_distinct(&[
        future_study_outcome_digest(dependency, &study(None), 0.5),
        future_study_outcome_digest(dependency, &study(Some(regime(&[0.0]))), 0.5),
        future_study_outcome_digest(dependency, &study(Some(regime(&[1.0]))), 0.5),
        future_study_outcome_digest(SemanticDigest::from_bytes([2; 32]), &study(None), 0.5),
    ]);
}

#[test]
fn site_joint_panel_native_condition_and_component_law_bind_their_parts() {
    use crate::identity_laws::{injective, ordered_laws};
    let evidence = SemanticDigest::from_bytes([1; 32]);
    ordered_laws(&[1.0, 2.0, 3.0], |coefficients| {
        let binding = NativeExperimentBinding {
            coefficients: coefficients.to_vec(),
            outcome_units: "unit".into(),
            local_ratio_regularization: None,
        };
        Some(native_experiment_digest(&binding, evidence))
    });
    let framed = [("unit", 1_u8), ("unit", 1), ("other", 1), ("unit", 2)];
    injective(
        &framed,
        |parts| *parts,
        |parts| {
            let binding = NativeExperimentBinding {
                coefficients: vec![1.0, 2.0],
                outcome_units: parts.0.into(),
                local_ratio_regularization: None,
            };
            Some(native_experiment_digest(&binding, SemanticDigest::from_bytes([parts.1; 32])))
        },
    );
    let components = [(3_u8, 0_usize), (3, 0), (3, 1), (4, 0)];
    injective(
        &components,
        |parts| *parts,
        |parts| {
            Some(super::super::joint::component_law_digest(
                SemanticDigest::from_bytes([parts.0; 32]),
                parts.1,
            ))
        },
    );
}

/// An experiment whose bridge names the released (unframed) projection of its binding is
/// accepted, exported, replayed and consumed: artifacts retained before the projection was
/// framed keep verifying under the dual accept.
#[test]
fn site_joint_panel_native_experiment_old_format_artifact_exports_and_replays() {
    let ctx = ExecutionContext::for_tests(445);
    let (recipe, inference, coefficients) =
        super::super::super::designs::native_experiment_fixtures().remove(0);
    let prepared =
        super::super::super::designs::PreparedNativeJointDesign::compile(recipe, &ctx).unwrap();
    let original = prepared.execute(inference, &ctx).unwrap();
    let binding = NativeExperimentBinding {
        coefficients,
        outcome_units: "original_response_unit".into(),
        local_ratio_regularization: None,
    };
    let current = original.experiment_quantity(&binding).unwrap();
    let released = original.experiment_quantity_as(&binding, TargetEncoding::Released).unwrap();
    assert_ne!(current, released, "the projection is versioned");

    // Each coefficient weighs the target at the same index in the retained posterior.
    let targets = &original.prepared().identification().targets;
    assert_eq!(targets.len(), binding.coefficients.len());
    assert_ne!(targets[0], targets[1]);
    assert_ne!(binding.coefficients[0].to_bits(), binding.coefficients[1].to_bits());
    let coordinates = original.experiment_quantities(&binding).unwrap();
    assert_eq!(
        coordinates.iter().map(|q| &q.variable_name).collect::<Vec<_>>(),
        targets.iter().collect::<Vec<_>>()
    );
    let mut reassigned = binding.clone();
    reassigned.coefficients.swap(0, 1);
    let reassigned_quantity = original.experiment_quantity(&reassigned).unwrap();
    assert_ne!(current, reassigned_quantity, "reassigning target weights changes the functional");
    assert!(!original.names_experiment_target(&reassigned, &current).unwrap());
    assert!(!original.names_experiment_target(&reassigned, &released).unwrap());
    let mut malformed = binding.clone();
    malformed.coefficients.pop();
    assert!(original.experiment_quantity(&malformed).is_err());
    malformed.coefficients = vec![0.0; targets.len()];
    assert!(original.experiment_quantity(&malformed).is_err());
    malformed.coefficients[0] = f64::NAN;
    assert!(original.experiment_quantity(&malformed).is_err());
    malformed = binding.clone();
    malformed.outcome_units = "  ".into();
    assert!(original.experiment_quantity(&malformed).is_err());

    let prior = reference_prior(&original, &binding);
    let width = binding.coefficients.len();
    let values = prior
        .draws()
        .chunks_exact(width)
        .map(|row| row.iter().zip(&binding.coefficients).map(|(v, c)| v * c).sum::<f64>())
        .collect::<Vec<_>>();
    let n = values.len();
    let center = values.iter().sum::<f64>() / n as f64;
    let slopes = vec![1.0; n];
    let mut ledger = EvidenceLedger::new();
    let model = ledger
        .add_source(
            SourceDeclaration::new(
                original.dependency_identity().to_hex(),
                SourceKind::FittedModel,
            )
            .with_observations([ObservationId::from_key("original-native-data", b"sample")]),
        )
        .unwrap();
    let experiment = ledger
        .add_source(
            SourceDeclaration::new("independent_experiment", SourceKind::Experiment)
                .with_observations([ObservationId::from_key(
                    "new-independent-experiment",
                    b"sample",
                )]),
        )
        .unwrap();
    let mapping = ledger
        .add_source(
            SourceDeclaration::new("native_target_mapping", SourceKind::FittedModel)
                .with_observations([ObservationId::from_key("external-mapping", b"sample")]),
        )
        .unwrap();
    let request = JointLawExperimentRequest {
        bridge: bridge(&released, 1.0, 0.0, 0.0, 0),
        observed_mean: center + 0.2,
        observation_variance: 0.3,
        sample_size: 8,
        mapping: PanelExperimentMapping {
            dependency: original.dependency_identity(),
            intercepts: vec![0.0; n],
            slopes,
        },
        evidence: PanelExperimentEvidence { model, experiment, mapping, prior_origins: vec![] },
    };
    let updated = original.condition_native_experiment(binding, request, &ledger, &ctx).unwrap();
    let artifact = updated.export(&ledger, &ctx).unwrap();
    let replay = NativeJointExperimentResult::replay(&artifact, &ctx).unwrap();
    assert!(!replay.grants_current_authority());
    assert_eq!(replay.result.binding, updated.binding);
    assert_eq!(
        replay.result.original.experiment_quantity(&replay.result.binding).unwrap(),
        current
    );
    assert!(!replay.result.original.names_experiment_target(&reassigned, &released).unwrap());
    let law = updated.numerical_law_source(&ledger).unwrap();
    assert_eq!(replay.numerical_law().draws(), law.draws());
    assert_eq!(replay.numerical_law().metadata(), law.metadata());
    updated.consume_current(&artifact, &ledger, &ctx).unwrap();
}
