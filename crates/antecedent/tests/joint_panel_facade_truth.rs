//! Joint-panel capabilities through their compiled public routes, against independent truths.
//!
//! * `joint_panel.joint_panel_experiment`: the frozen-joint importance update of a Bayesian
//!   panel by a Gaussian experimental sample mean equals the update written out here from the
//!   retained posterior draws: each draw's interaction contrast is weighted by the Gaussian
//!   likelihood of the observed mean, and the weighted world means are formed by hand.
//! * `joint_panel.joint_panel_program_search`: every candidate's cost, feasibility and value is
//!   enumerated by hand from the declared schedules, unit costs, budget and the fitted terminal
//!   means, and the best program is the hand argmax over the feasible ones.
//! * `joint_panel.joint_panel_program_selection`: a balanced randomized design with planted
//!   outcomes, whose training utilities, feasibility, selected program, held-out value and
//!   held-out sandwich standard error are arm means and a sandwich variance written out here.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "test file: fixtures unwrap, hand computations index small designs"
)]

#[path = "../../../examples/rust/joint_panel_fixture.rs"]
mod fixture;

use antecedent::Study;
use antecedent::analysis::joint_panel::selection::{
    PreparedRandomizedSelection, RandomizedCandidateGeneration, RandomizedSelectionPolicy,
};
use antecedent::analysis::joint_panel::{
    JointPanelResponseFunctional, JointPanelResult, JointPanelScientificScope,
    JointPanelSearchRequest, JointPanelSearchUncertainty, JointPanelWorld, PanelExperimentEvidence,
    PanelExperimentMapping, PanelExperimentModularPolicy, PanelExperimentUpdate,
};
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, EstimandBridge, ExposureSetting, MappingUncertainty, QuantityClass,
    SourceMappingDependence, ValueKind,
};
use antecedent_contract::evidence_ledger::{
    EvidenceLedger, ObservationId, SourceDeclaration, SourceKind,
};
use antecedent_core::ExecutionContext;
use antecedent_core::execution::CachePolicy;
use antecedent_design::decision_contract::{
    ProgramObjective, ProgramSearchContract, ProgramSearchSpace, UtilityExpr,
};
use antecedent_design::program_search::{
    FiniteProgramDomain, OperationalReason, ProgramControl, ProgramFeasibility,
};
use antecedent_estimate::joint_design::randomized::{JointRandomizedDesign, JointRandomizedUnit};
use antecedent_estimate::joint_panel::{PanelInference, PanelPrior, PanelSamplingOptions};

/// A cache-enabled context, so a second estimate of one prepared panel reuses its fit.
fn context(seed: u64) -> ExecutionContext {
    let mut ctx = ExecutionContext::for_tests(seed);
    ctx.cache_policy = CachePolicy::enabled(None);
    ctx
}

/// The interaction contrast `joint - a - b + reference` in the fixture's world order
/// (reference, a, b, joint), as the request's interaction target declares it.
const INTERACTION: [f64; 4] = [1.0, -1.0, -1.0, 1.0];

fn assert_world_order(worlds: &[JointPanelWorld]) {
    let ids: Vec<&str> = worlds.iter().map(|world| world.program.id.as_str()).collect();
    assert_eq!(ids, ["reference", "a", "b", "joint"]);
}

// --- joint_panel_program_selection ------------------------------------------------------------

/// Planted outcomes of the three arms, four units per arm in each stage.
const TRAINING: [[f64; 4]; 3] = [[0.9, 1.1, 1.0, 1.0], [1.8, 2.2, 2.1, 1.9], [4.0, 5.0, 6.0, 5.0]];
const VALIDATION: [[f64; 4]; 3] =
    [[1.2, 0.8, 1.0, 1.4], [2.4, 2.6, 2.5, 2.9], [5.5, 4.5, 5.0, 5.0]];
const BENEFIT: f64 = 2.0;
const UTILITY_COSTS: [f64; 3] = [0.0, 0.5, 0.0];
const RESOURCE_COSTS: [f64; 3] = [1.0, 1.0, 3.0];
const BUDGET: f64 = 2.0;

fn stage_units(stage: &str, outcomes: &[[f64; 4]; 3]) -> Vec<JointRandomizedUnit> {
    (0..4)
        .flat_map(|i| {
            (0..3).map(move |arm| JointRandomizedUnit {
                id: format!("{stage}:{arm}:{i}"),
                arm,
                probabilities: vec![1.0 / 3.0; 3],
                outcome: outcomes[arm][i],
                population_weight: 1.0,
            })
        })
        .collect()
}

/// A randomized design with planted outcomes: every arm is assigned with probability 1/3 and
/// each stage is balanced (four units per arm), so the Horvitz-Thompson arm mean
/// `sum(y / p) / n` is the arithmetic arm mean. The training utilities `2 * mean - cost` are
/// a: 2.0, b: 3.5, c: 10.0; c needs 3 resource units against a budget of 2, so the hand argmax
/// over the feasible arms is b with runner-up gap 1.5. The held-out value is
/// `2 * mean_b(validation) - 0.5` and its standard error is `2 * sqrt(V_bb)` with the
/// independent-unit sandwich `V_bb = n / (n - 1) * sum_i (s_i - m_b)^2 / n^2`,
/// `s_i = y_i / p` on b units and 0 elsewhere, all written out here. Tolerance 1e-12: the
/// library divides by the float 1/3 where the hand form multiplies by 3.
#[test]
fn randomized_selection_selects_the_hand_argmax_and_reports_its_heldout_value() {
    let ctx = context(20_261_204);
    let prepared = PreparedRandomizedSelection::compile(
        JointRandomizedDesign {
            worlds: vec!["a".into(), "b".into(), "c".into()],
            sampling_unit: "independently sampled randomized cluster".into(),
            population: "common sampling frame".into(),
            consistency: "exact complete program and common outcome measure".into(),
            between_unit_isolation: "no interference across sampled clusters".into(),
        },
        stage_units("train", &TRAINING),
        stage_units("validation", &VALIDATION),
        RandomizedSelectionPolicy {
            independent_sampling_frame: "IID clusters from the same predeclared frame".into(),
            utility_units: "outcome units".into(),
            benefit_multiplier: BENEFIT,
            utility_costs: UTILITY_COSTS.to_vec(),
            resource_costs: RESOURCE_COSTS.to_vec(),
            budget: BUDGET,
            generation: RandomizedCandidateGeneration::All,
        },
    )
    .unwrap();
    let result = prepared.execute(4, 0.01, &ctx).unwrap();
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_program_selection");
    assert_eq!(result.program_identity(), prepared.program_identity());

    let mean = |values: &[f64; 4]| values.iter().sum::<f64>() / 4.0;
    let utility: Vec<f64> =
        (0..3).map(|arm| BENEFIT * mean(&TRAINING[arm]) - UTILITY_COSTS[arm]).collect();
    let mut feasible: Vec<usize> = (0..3).filter(|&arm| RESOURCE_COSTS[arm] <= BUDGET).collect();
    feasible.sort_by(|a, b| utility[*b].total_cmp(&utility[*a]));
    let (best, runner_up) = (feasible[0], feasible[1]);
    assert_eq!(best, 1, "the hand argmax over the feasible arms");

    let observed = &result.procedure().observed;
    assert_eq!(observed.action, best);
    assert_eq!(observed.selected_id, "b");
    assert!((observed.training_value - utility[best]).abs() < 1e-12);
    assert!((observed.training_value - 3.5).abs() < 1e-12);
    let gap = observed.runner_up_gap.expect("two feasible programs");
    assert!((gap - (utility[best] - utility[runner_up])).abs() < 1e-12);
    assert!((gap - 1.5).abs() < 1e-12);

    let n = 12.0;
    let m_b = mean(&VALIDATION[best]);
    let mut sum = 0.0;
    for arm in 0..3 {
        for &y in &VALIDATION[arm] {
            let score = if arm == best { 3.0 * y } else { 0.0 };
            sum += (score - m_b).powi(2);
        }
    }
    let v_bb = n / (n - 1.0) * sum / (n * n);
    let value = BENEFIT * m_b - UTILITY_COSTS[best];
    assert!((value - 4.7).abs() < 1e-12);
    assert!((observed.heldout.value - value).abs() < 1e-12, "{}", observed.heldout.value);
    assert!(
        (observed.heldout.standard_error - BENEFIT * v_bb.sqrt()).abs() < 1e-12,
        "{} against {}",
        observed.heldout.standard_error,
        BENEFIT * v_bb.sqrt()
    );
}

// --- joint_panel_program_search ---------------------------------------------------------------

/// Unit costs of channel 0 and channel 1 per scheduled period and dose unit.
const UNIT_COSTS: [f64; 2] = [0.25, 0.5];
const SEARCH_BUDGET: f64 = 50.0;

/// The finite program search over the reference panel enumerates every declared program by
/// hand: its cost is `sum_t (0.25 a_t + 0.5 b_t)` over the 24 scheduled periods (0, 24, 48
/// and 72 for reference, a, b and joint), a program over the budget of 50 is excluded with the
/// budget reason and no value, every other program's value is its fitted terminal mean (the
/// objective is the terminal-mean input itself), and the best program is the hand argmax of
/// those values. Tolerance 1e-12: the costs are dyadic and the value is the projected mean.
#[test]
fn finite_search_rows_equal_the_hand_enumeration_of_every_program() {
    let ctx = context(20_261_119);
    let data = fixture::source(false);
    let request = fixture::request(&data, false, PanelInference::Frequentist { draws: 0 });
    let prepared = Study::prepare_joint_panel(data, request, &ctx).unwrap();
    let result = prepared.estimate(&ctx).unwrap();
    let worlds = result.request().worlds.clone();
    assert_world_order(&worlds);
    let horizon = worlds[0].horizon();
    let channels = result.request().columns.channels.clone();
    let controls = (0..horizon)
        .flat_map(|offset| {
            channels.iter().enumerate().map(move |(k, &channel)| ProgramControl {
                variable: channel,
                offset: i32::try_from(offset).unwrap(),
                lower: 0.0,
                upper: 4.0,
                unit_cost: UNIT_COSTS[k],
            })
        })
        .collect();
    let search_request = JointPanelSearchRequest {
        scope: JointPanelScientificScope::ModelConditional,
        functional: JointPanelResponseFunctional::TerminalMean,
        uncertainty: JointPanelSearchUncertainty::PointMeans,
        contract: ProgramSearchContract {
            space: ProgramSearchSpace {
                id: "panel_response".into(),
                variables: vec!["response".into()],
            },
            objective: ProgramObjective::ExpectedUtility(UtilityExpr::Input(0)),
            constraints: vec![],
        },
        domain: FiniteProgramDomain { controls, budget: Some(SEARCH_BUDGET), restrictions: vec![] },
        utility_units: "response".into(),
        max_candidates: 8,
    };
    let search = result.compile_search(&search_request, &ctx).unwrap();
    let routed = search.execute(&ctx).unwrap();
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_program_search");
    assert!(routed.result.exhaustive);
    assert_eq!(routed.result.rows.len(), 4);

    let doses = [(0.0, 0.0), (4.0, 0.0), (0.0, 4.0), (4.0, 4.0)];
    let mut best: Option<(usize, f64)> = None;
    for (index, world) in worlds.iter().enumerate() {
        let (a, b) = doses[index];
        let cost = horizon as f64 * (UNIT_COSTS[0] * a + UNIT_COSTS[1] * b);
        let row = routed
            .result
            .rows
            .iter()
            .find(|row| row.id == world.program.id)
            .expect("every declared program is a row");
        assert!((row.cost - cost).abs() < 1e-12, "{}: cost {} against {cost}", row.id, row.cost);
        if cost > SEARCH_BUDGET {
            assert!(
                matches!(
                    &row.feasibility,
                    ProgramFeasibility::Operational(OperationalReason::Budget)
                ),
                "{}: {:?}",
                row.id,
                row.feasibility
            );
            assert_eq!(row.value, None);
            continue;
        }
        assert_eq!(row.feasibility, ProgramFeasibility::Feasible, "{}", row.id);
        let terminal = result.point[index].means[horizon - 1];
        let value = row.value.expect("a feasible program has a value");
        assert!((value - terminal).abs() < 1e-12, "{}: {value} against {terminal}", row.id);
        if best.is_none_or(|(_, top)| terminal > top) {
            best = Some((index, terminal));
        }
    }
    assert_eq!(doses.iter().filter(|(a, b)| 24.0 * (0.25 * a + 0.5 * b) > 50.0).count(), 1);
    let (best, _) = best.expect("a feasible program");
    assert_eq!(routed.result.best, vec![worlds[best].program.id.clone()]);
}

// --- joint_panel_experiment -------------------------------------------------------------------

/// The bridge, ledger and update of a Gaussian experiment on the panel's terminal interaction
/// contrast with the identity mapping in every one of `slots` posterior slots.
fn experiment_update(
    original: &JointPanelResult,
    slots: usize,
    observed_mean: f64,
    observation_variance: f64,
) -> (PanelExperimentUpdate, EvidenceLedger) {
    let functional = JointPanelResponseFunctional::TerminalMean;
    let target = original.experiment_quantity(&functional).unwrap();
    let mut source = target.clone();
    source.functional_id = "experimental_sample_mean".into();
    let setting = ExposureSetting {
        population_id: target.population_id.clone(),
        time_start: "program_period:23".into(),
        time_end: "program_period:23".into(),
        dose: 1.0,
        dose_units: "declared_joint_program".into(),
        duration: 1.0,
        duration_units: "panel_period".into(),
        exposure_regime: target.regime_id.clone(),
    };
    let bridge = BridgeContract {
        kind: BridgeKind::ParameterInterventionResponse,
        source: BridgeEndpoint { quantity: source, class: QuantityClass::ModelParameter },
        target: BridgeEndpoint {
            quantity: target.clone(),
            class: QuantityClass::InterventionResponse,
        },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope {
            population_id: target.population_id.clone(),
            regime_id: target.regime_id.clone(),
        },
        mapping: BridgeMapping::Affine { intercept: 0.0, slope: 1.0 },
        assumptions: vec![BridgeAssumption {
            id: "declared_experiment_likelihood".into(),
            kind: AssumptionKind::ParameterInterpretation,
            statement: "The experimental Gaussian mean maps to this exact joint-response contrast"
                .into(),
            evidence: Some("geo_experiment".into()),
        }],
        transport: None,
        mapping_uncertainty: Some(MappingUncertainty {
            id: "paired_mapping".into(),
            intercept_variance: 0.0,
            slope_variance: 0.0,
            intercept_slope_covariance: 0.0,
        }),
        source_dependence: Some(SourceMappingDependence::SlopeCovariance {
            covariance: 0.0,
            evidence: "retained_joint_slots".into(),
        }),
        estimand_bridge: Some(EstimandBridge {
            id: "exact_program_translation".into(),
            experiment_id: "geo_experiment".into(),
            experiment: setting.clone(),
            target: setting,
            recency_delta: 0.0,
            recency_units: "panel_period".into(),
            spend_delta: 0.0,
            spend_units: "declared_joint_program".into(),
        }),
    };
    bridge.check_support().unwrap();
    let mut ledger = EvidenceLedger::new();
    let source_of = |ledger: &mut EvidenceLedger, id: String, kind, key: &str| {
        ledger
            .add_source(
                SourceDeclaration::new(id, kind)
                    .with_observations([ObservationId::from_key(key, b"source")]),
            )
            .unwrap()
    };
    let model = source_of(
        &mut ledger,
        original.dependency_identity().to_hex(),
        SourceKind::FittedModel,
        "panel",
    );
    let mapping = source_of(&mut ledger, "mapping".into(), SourceKind::FittedModel, "mapping");
    let experiment = source_of(&mut ledger, "geo_experiment".into(), SourceKind::Experiment, "geo");
    let update = PanelExperimentUpdate {
        bridge,
        functional,
        observed_mean,
        observation_variance,
        sample_size: 100,
        modular_policy: PanelExperimentModularPolicy::FrozenJointImportance,
        mapping: PanelExperimentMapping {
            dependency: original.dependency_identity(),
            intercepts: vec![0.0; slots],
            slopes: vec![1.0; slots],
        },
        evidence: PanelExperimentEvidence { model, prior_origins: vec![], experiment, mapping },
    };
    (update, ledger)
}

/// The compiled experiment program conditions the Bayesian lag-zero panel on a Gaussian
/// experimental sample mean of its terminal interaction contrast. Written out here from the
/// retained posterior draws `x_dw` (terminal mean of world `w` in draw `d`): the contrast
/// `theta_d = x_d,joint - x_d,a - x_d,b + x_d,reference`, the likelihood
/// `L_d = exp(-(ybar - theta_d)^2 / (2 sigma^2 / n))` under the identity mapping, the
/// self-normalized weights `L_d / sum L`, and the updated world means `sum_d w_d x_dw`; the
/// prior means are the equal-weight means of the draws. The observed mean is placed a quarter
/// of the draws' range above their centre, with a sample-mean standard error of a sixth of the
/// range, so the update moves the law without collapsing it. Tolerance 1e-10 relative
/// (summation order over the retained slots).
#[test]
fn experiment_update_is_the_hand_importance_conditioning_of_the_posterior_draws() {
    let ctx = context(20_261_029);
    let data = fixture::source_lag_zero();
    let sampler = PanelSamplingOptions {
        chains: 2,
        warmup: 20,
        draws: 128,
        max_rhat: 1.0e6,
        min_ess: 1.0,
        ..PanelSamplingOptions::default()
    };
    let request = fixture::request_lag_zero(
        &data,
        PanelInference::Bayesian { prior: PanelPrior::default(), sampler },
    );
    let prepared = Study::prepare_joint_panel(data, request, &ctx).unwrap();
    let first = prepared.estimate(&ctx).unwrap();
    assert_world_order(&first.request().worlds);
    let slots = first.draws.len();
    assert!(first.draws.iter().all(Option::is_some), "every posterior slot is retained");
    let terminal = |result: &JointPanelResult| -> Vec<[f64; 4]> {
        result
            .draws
            .iter()
            .flatten()
            .map(|rows| std::array::from_fn(|w| rows[w].means[rows[w].means.len() - 1]))
            .collect()
    };
    let contrast = |x: &[f64; 4]| x.iter().zip(INTERACTION).map(|(v, c)| v * c).sum::<f64>();
    let states: Vec<f64> = terminal(&first).iter().map(contrast).collect();
    let high = states.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let low = states.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(high > low, "the posterior retains uncertainty in the contrast");
    let center = states.iter().sum::<f64>() / states.len() as f64;
    let observed = center + (high - low) / 4.0;
    let observation_variance = 100.0 * ((high - low) / 6.0).powi(2);
    let (update, ledger) = experiment_update(&first, slots, observed, observation_variance);

    let program = prepared.with_experiment(update, &ledger).unwrap();
    let updated = program.estimate(&ledger, &ctx).unwrap();
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_experiment");
    assert_eq!(updated.program_identity(), program.program_identity());

    let draws = terminal(updated.original());
    assert_eq!(draws.len(), slots);
    let variance = observation_variance / 100.0;
    let log_likelihood: Vec<f64> =
        draws.iter().map(|x| -0.5 * (observed - contrast(x)).powi(2) / variance).collect();
    let top = log_likelihood.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let raw: Vec<f64> = log_likelihood.iter().map(|l| (l - top).exp()).collect();
    let mass = raw.iter().sum::<f64>();
    let mut prior = [0.0; 4];
    let mut posterior = [0.0; 4];
    for (x, weight) in draws.iter().zip(&raw) {
        for w in 0..4 {
            prior[w] += x[w] / slots as f64;
            posterior[w] += weight / mass * x[w];
        }
    }
    let (prior_means, posterior_means) = updated.response_means(&ledger).unwrap();
    assert_eq!(prior_means.len(), 4);
    assert_eq!(posterior_means.len(), 4);
    for w in 0..4 {
        let tolerance = 1e-10 * (1.0 + prior[w].abs());
        assert!((prior_means[w] - prior[w]).abs() < tolerance, "prior {w}");
        assert!(
            (posterior_means[w] - posterior[w]).abs() < tolerance,
            "posterior {w}: {} against {}",
            posterior_means[w],
            posterior[w]
        );
    }
    // The update is informative: the hand-updated contrast moved toward the observation.
    let moved = contrast(&posterior) - contrast(&prior);
    assert!(moved.abs() > 0.0);
}
