//! Measurement producers for the fixed-frame predictive world routes of graph imputation, each
//! owned by its own unit. The DGP, route and scoring are those of the whole-route predictive
//! study: every replicate fits new MAR source rows and an independent binary target frame; a
//! Gaussian interval is scored against one future target individual drawn from that frame, and
//! a Bernoulli interval (Rubin pooled on the logit) against the frame mean of the known unit
//! success probabilities, the quantity a 0/1 outcome's interval predicts.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::graph_imputation::{CompiledGraphImputation, GraphImputationSpec};
use antecedent::analysis::graph_imputation_effect_decision::{
    GaussianPredictivePolicy, compile_graph_imputation_bernoulli_predictive_world_decision,
    compile_graph_imputation_gaussian_target_predictive_world_decision,
};
use antecedent::analysis::graph_imputation_transport_decision::compile_graph_imputation_confounded_transport_decision;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::graph_imputation_contract::GraphSupport;
use antecedent_core::{CalibrationBasis, ExecutionContext, SemanticDigest, VariableId};
use antecedent_data::{ImputationSpec, TabularData};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::Verdict;
use antecedent_io::measured_inference::graph_candidate::TransportStandardization;
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, gaussian, grid_n,
    grid_seed, map_replicates, n_sim, uniform,
};
use std::sync::Arc;

fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

type Observation = ((f64, f64), f64, CalibrationBasis, SemanticDigest, bool);

#[allow(clippy::too_many_lines, reason = "one replicate builds the whole simulated study")]
fn replicate(seed: u64, n: usize, binary: bool, world: usize) -> Option<Observation> {
    let mut source = uniform(seed, 0xA51C_0001);
    let mut target_rng = uniform(seed, 0xA51C_0002);
    let mut future_rng = uniform(seed, 0xA51C_0003);
    let mut normal = gaussian(seed ^ 0xA51C_0004);
    let mut treatment = Vec::with_capacity(n);
    let mut outcome = Vec::with_capacity(n);
    let mut covariate = Vec::with_capacity(n);
    for _ in 0..n {
        let x = f64::from(u8::from(source() < 0.35));
        let a = f64::from(u8::from(source() < 0.5));
        let y = if binary {
            f64::from(u8::from(source() < logistic(-1.0 + 0.4 * x + a * (1.0 + 0.4 * x))))
        } else {
            0.2 * x + a * (0.5 + 0.5 * x) + 0.3 * normal()
        };
        treatment.push(a);
        outcome.push(if source() < 0.06 + 0.06 * a { f64::NAN } else { y });
        covariate.push(x);
    }
    let target_x: Vec<f64> = (0..n).map(|_| f64::from(u8::from(target_rng() < 0.75))).collect();
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "uniform draw in [0, 1) times a bounded row count is a non-negative index"
    )]
    let index = ((future_rng() * n as f64) as usize).min(n - 1);
    let x = target_x[index];
    let a = world as f64;
    let truth = if binary {
        target_x.iter().map(|&x| logistic(-1.0 + 0.4 * x + a * (1.0 + 0.4 * x))).sum::<f64>()
            / n as f64
    } else {
        0.2 * x + a * (0.5 + 0.5 * x) + 0.3 * normal()
    };
    let table = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("x", covariate.as_slice()),
    ])
    .ok()?;
    let ctx = ExecutionContext::for_tests(grid_seed(seed));
    let producer = CompiledGraphImputation::compile(
        table,
        &GraphImputationSpec {
            treatment: VariableId::from_raw(0),
            outcome: VariableId::from_raw(1),
            support: GraphSupport::TreatmentRootPreTreatmentCovariates,
            imputation: ImputationSpec::new()
                .with_imputations(2)
                .with_iterations(2)
                .with_seed(grid_seed(seed ^ 0xA51C_0005)),
            domains: Arc::from(vec![1, u8::from(binary), 1]),
            posterior_draws: 100,
            prior_scale: 1.0,
            execution_seed: grid_seed(seed ^ 0xA51C_0006),
        },
        &ctx,
    )
    .ok()?;
    let target = TransportStandardization {
        columns: vec![(2, target_x)],
        selection_targets: vec![2],
        source_population: "source".into(),
        target_population: "target".into(),
        source_sample: producer.source_identity().to_hex(),
        target_sample: format!("target-{seed}"),
        source_unit_ids: (0..n).map(|row| format!("source-{row}")).collect(),
        target_unit_ids: (0..n).map(|row| format!("target-{row}")).collect(),
    };
    let quantities = [0, 1].map(|arm| ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "individual outcome".into(),
        role: QuantityRole::Outcome,
        units: "score".into(),
        population_id: "target".into(),
        regime_id: format!("do(t={arm})"),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    });
    let decision = DecisionContract {
        actions: quantities
            .iter()
            .enumerate()
            .map(|(arm, q)| DecisionAction {
                id: format!("action-{arm}"),
                kind: ActionKind::Intervention,
                inputs: vec![q.clone()],
                utility: UtilityExpr::Input(0),
            })
            .collect(),
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let plan = if binary {
        compile_graph_imputation_bernoulli_predictive_world_decision(
            producer, target, quantities, decision,
        )
        .ok()?
    } else {
        compile_graph_imputation_gaussian_target_predictive_world_decision(
            producer,
            target,
            quantities,
            decision,
            GaussianPredictivePolicy {
                residual_variance: 0.09,
                cross_world_correlation: 0.0,
                seed: 91,
            },
        )
        .ok()?
    };
    let candidate = plan.predictive_calibration_candidate(&ctx).ok()?;
    assert_eq!(candidate.result.calibration, "not_measured");
    let basis = candidate.coverage_bases[world].clone();
    assert_eq!(
        basis.estimator.as_ref(),
        if binary {
            "graph_imputation_bernoulli_logit_target_predictive_world_decision_v1"
        } else {
            "graph_imputation_gaussian_target_predictive_world_decision_v1"
        }
    );
    let correct = matches!(&candidate.result.decision.decision.verdict,
        Verdict::UniquelyOptimal(id) if id == "action-1");
    Some((candidate.world_intervals[world], truth, basis, candidate.action_choice_basis, correct))
}

fn run_grid(unit: &str, test: &'static str, binary: bool, world: usize) {
    let n = grid_n(120);
    let interval = if binary {
        "predictive_binary_success_probability_rubin_logit"
    } else {
        "predictive_gaussian_worlds"
    };
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: if binary {
                "mar_logit_binary_target_frame_success_probability"
            } else {
                "mar_gaussian_binary_target_future"
            },
            interval,
        },
        REPORTED_LEVEL,
    );
    let mut action_scope = None;
    let (mut choices, mut correct) = (0_u32, 0_u32);
    for result in map_replicates(n_sim(), |rep| replicate(0xA51C_9001 + rep, n, binary, world)) {
        if let Some((interval, truth, basis, scope, optimal)) = result {
            if let Some(previous) = action_scope {
                assert_eq!(previous, scope);
            } else {
                action_scope = Some(scope);
            }
            choices += 1;
            correct += u32::from(optimal);
            let construction = Construction {
                query: basis.query.to_string(),
                graph_class: basis.graph_class.to_string(),
                structure: basis.structure.to_string(),
                modality: basis.modality.to_string(),
                inference: basis.inference.to_string(),
                estimator: basis.estimator.to_string(),
                interval_method: basis.interval_method.to_string(),
                se_kind: basis.se_kind.to_string(),
                dependence: basis.dependence.to_string(),
                posterior: basis.posterior.to_string(),
                functional: basis.functional.to_string(),
                identification: basis.identification.to_string(),
                reported_level: basis.level,
                unit: Some(format!("capability\t{unit}")),
            };
            tally.bind_validation(
                &construction,
                ScopeFacts {
                    row_count: basis.row_count,
                    replicates_ok: basis.replicates_ok,
                    posterior_draws: basis.posterior_draws,
                    unidentified_mass: basis.unidentified_mass,
                },
                &basis.validation,
            );
            tally.record(Some(interval), truth);
        } else {
            tally.skip();
        }
    }
    eprintln!("prospective action choices: {correct}/{choices} correct; no decision record earned");
    tally.assert();
}

#[doc = "antecedent-measurement-group 2520 grid whole"]
#[doc = "antecedent-measurement-assay capability:graph_imputation.graph_imputation_bernoulli_predictive_world_decision binary_target_predictive_worlds:construction=886db1302be25bee2ec2f1dec17d933cadf67ca92dcd0257d2ccdc688421074b:world=1 cov.predictive_outcome.dag.bayesian.predictive_binary_success_probability_rubin_logit.l95.graph_imputation_bernoulli_predictive_world_active_l95.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn graph_imputation_bernoulli_predictive_world_active_l95() {
    antecedent::evidence_unit!(
        "capability",
        "graph_imputation.graph_imputation_bernoulli_predictive_world_decision"
    );
    run_grid(
        "graph_imputation.graph_imputation_bernoulli_predictive_world_decision",
        "graph_imputation_bernoulli_predictive_world_active_l95",
        true,
        1,
    );
}

#[doc = "antecedent-measurement-group 2522 grid whole"]
#[doc = "antecedent-measurement-assay capability:graph_imputation.graph_imputation_gaussian_target_predictive_world_decision gaussian_target_predictive_worlds:construction=43f4a666ad25a9077786b0f4561bf60dd36f27a6c9ea46d8f93226bcf02cc3bc:world=1 cov.predictive_outcome.dag.bayesian.predictive_gaussian_worlds.l95.graph_imputation_gaussian_predictive_world_active_l95.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn graph_imputation_gaussian_predictive_world_active_l95() {
    antecedent::evidence_unit!(
        "capability",
        "graph_imputation.graph_imputation_gaussian_target_predictive_world_decision"
    );
    run_grid(
        "graph_imputation.graph_imputation_gaussian_target_predictive_world_decision",
        "graph_imputation_gaussian_predictive_world_active_l95",
        false,
        1,
    );
}

const CONFOUNDED_UNIT: &str = "graph_imputation.graph_imputation_confounded_transport_decision";
const CONFOUNDED_TEST: &str = "graph_imputation_confounded_transport_target_frame_l95";
const CONFOUNDED_INTERVAL: &str = "rubin_barnard_t_95";

fn effect_quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "target-frame effect".into(),
        role: QuantityRole::Outcome,
        units: "score".into(),
        population_id: "target-frame".into(),
        regime_id: "do(t=1)-do(t=0)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn effect_decision(effect: &ScientificQuantity) -> DecisionContract {
    DecisionContract {
        actions: vec![
            DecisionAction {
                id: "treat".into(),
                kind: ActionKind::External,
                inputs: vec![effect.clone()],
                utility: UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(0.7)),
            },
            DecisionAction {
                id: "hold".into(),
                kind: ActionKind::External,
                inputs: vec![effect.clone()],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
            },
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "target-frame".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    }
}

#[allow(
    clippy::type_complexity,
    reason = "The fixture records the independent reference inputs and answers together."
)]
/// One replicate of the confounded route: treatment depends on the pre-treatment covariate, the
/// outcome is missing at random given treatment, and truth is the effect over that replicate's
/// empirical target frame.
fn confounded_replicate(
    seed: u64,
    n: usize,
) -> Option<((f64, f64), f64, CalibrationBasis, Option<String>)> {
    let mut source_random = uniform(seed, 0xA01C_E001);
    let mut target_random = uniform(seed, 0xA01C_E002);
    let mut noise = gaussian(seed ^ 0xA01C_E003);
    let (mut treatment, mut outcome, mut covariate) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let x = f64::from(u8::from(source_random() < 0.35));
        let a = f64::from(u8::from(source_random() < 0.3 + 0.4 * x));
        let y = 0.2 * x + a * (0.5 + 0.5 * x) + 0.3 * noise();
        let missing = source_random() < 0.06 + 0.06 * a;
        treatment.push(a);
        outcome.push(if missing { f64::NAN } else { y });
        covariate.push(x);
    }
    let target_x: Vec<f64> = (0..n).map(|_| f64::from(u8::from(target_random() < 0.75))).collect();
    let truth = 0.5 + 0.5 * target_x.iter().sum::<f64>() / n as f64;
    let source = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("x", covariate.as_slice()),
    ])
    .ok()?;
    let ctx = ExecutionContext::for_tests(grid_seed(seed));
    let producer = CompiledGraphImputation::compile(
        source,
        &GraphImputationSpec {
            treatment: VariableId::from_raw(0),
            outcome: VariableId::from_raw(1),
            support: GraphSupport::PreTreatmentCovariates,
            imputation: ImputationSpec::new()
                .with_imputations(2)
                .with_iterations(2)
                .with_seed(grid_seed(seed ^ 0xA01C_E004)),
            domains: Arc::<[u8]>::from(vec![1, 0, 1]),
            posterior_draws: 100,
            prior_scale: 3.0,
            execution_seed: grid_seed(seed ^ 0xA01C_E005),
        },
        &ctx,
    )
    .ok()?;
    let target = TransportStandardization {
        columns: vec![(2, target_x)],
        selection_targets: vec![2],
        source_population: "source".into(),
        target_population: "target-frame".into(),
        source_sample: producer.source_identity().to_hex(),
        target_sample: format!("target-frame-{seed}"),
        source_unit_ids: (0..n).map(|row| format!("source-{row}")).collect(),
        target_unit_ids: (0..n).map(|row| format!("target-{row}")).collect(),
    };
    let effect = effect_quantity();
    let plan = compile_graph_imputation_confounded_transport_decision(
        producer,
        target,
        effect.clone(),
        effect_decision(&effect),
    )
    .ok()?;
    let candidate = plan.calibration_candidate(&ctx).ok()?;
    assert_eq!(candidate.basis.interval_method.as_ref(), CONFOUNDED_INTERVAL);
    assert_eq!(candidate.unit().kind(), "capability");
    assert_eq!(candidate.unit().record_id(), CONFOUNDED_UNIT);
    let unit =
        candidate.admitted_unit().map(|unit| format!("{}\t{}", unit.kind(), unit.record_id()));
    Some((candidate.interval, truth, candidate.basis, unit))
}

#[doc = "antecedent-measurement-group 2521 grid whole"]
#[doc = "antecedent-measurement-assay capability:graph_imputation.graph_imputation_confounded_transport_decision ~target_average_effect%3Agraph_support%3Dpre_treatment_covariates%3Agraphs%3D4%3Avariables%3D3%3Adomains%3D101%3Aselected%3D%5B2%5D%3Am%3D2%3Asweeps%3D2%3Adraws%3D100%3Aprior_bits%3D4008000000000000%3Atarget_columns%3D1%3As_admissibility%3Dv2 cov.average_effect.dag.bayesian.rubin_barnard_t_95.l95.graph_imputation_confounded_transport_target_frame_l95.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn graph_imputation_confounded_transport_target_frame_l95() {
    antecedent::evidence_unit!(
        "capability",
        "graph_imputation.graph_imputation_confounded_transport_decision"
    );
    let n = grid_n(120);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: CONFOUNDED_TEST,
            dgp: "confounded_binary_modifier_mar_target_shift",
            interval: CONFOUNDED_INTERVAL,
        },
        REPORTED_LEVEL,
    );
    for result in map_replicates(n_sim(), |rep| confounded_replicate(0xD0C0_5001 + rep, n)) {
        if let Some((interval, truth, basis, unit)) = result {
            let construction = Construction {
                query: basis.query.to_string(),
                graph_class: basis.graph_class.to_string(),
                structure: basis.structure.to_string(),
                modality: basis.modality.to_string(),
                inference: basis.inference.to_string(),
                estimator: basis.estimator.to_string(),
                interval_method: basis.interval_method.to_string(),
                se_kind: basis.se_kind.to_string(),
                dependence: basis.dependence.to_string(),
                posterior: basis.posterior.to_string(),
                functional: basis.functional.to_string(),
                identification: basis.identification.to_string(),
                reported_level: basis.level,
                unit,
            };
            tally.bind_validation(
                &construction,
                ScopeFacts {
                    row_count: basis.row_count,
                    replicates_ok: basis.replicates_ok,
                    posterior_draws: basis.posterior_draws,
                    unidentified_mass: basis.unidentified_mass,
                },
                &basis.validation,
            );
            tally.record(Some(interval), truth);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}
