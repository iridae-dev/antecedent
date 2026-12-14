//! Compiled cyclic decisions with paired-world oracles and execution seed checks.
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(not(test), no_main)]

use antecedent::analysis::cyclic_component_composition::{
    CompiledJointComponentPosteriorDecision, ComponentFeedbackRequest, ComponentFeedbackWorld,
    ComponentJointPosteriorSchedule, FeedbackConnection, JointComponentPosteriorError,
    ScalarFeedbackComponent, compile_joint_component_posterior_decision,
};
use antecedent::analysis::cyclic_posterior_action_decision::{
    CompiledCyclicPosteriorDecision, CyclicPosteriorDecisionError, CyclicPosteriorDecisionRequest,
    compile_cyclic_posterior_action_decision,
};
use antecedent::analysis::cyclic_target_feedback_decision::{
    CompiledCyclicTargetFeedbackDecision, CyclicTargetFeedbackError, CyclicTargetFeedbackRequest,
    TargetFeedbackFrame, compile_cyclic_target_feedback_decision,
};
use antecedent_contract::interface_contract::{
    ComponentConnection, ConsumedPort, ContractOperation, InterfaceContract, ProducedPort,
    SupportDomain,
};
use antecedent_estimate::cyclic_likelihood::CyclicParameter;

use antecedent::analysis::CyclicExecutionRequest;
use antecedent::analysis::cyclic_action_world_decision::{
    CompiledCyclicActionDecision, CyclicActionDecisionError, CyclicDecisionOutput,
    compile_cyclic_action_world_decision,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::Verdict;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_model::nonlinear_equilibrium::{
    Activation, Clamp, Equation, EquilibriumModel, RegimeRow, SolvePolicy,
};

const NOISE: [[f64; 3]; 5] =
    [[-0.6, 0.1, 0.7], [-0.2, -0.3, -0.9], [0.2, 0.4, 0.2], [0.6, -0.4, 0.1], [0.9, 0.1, -0.7]];
const WORLDS: [(&str, f64); 2] = [("quiet", -0.4), ("active", 0.8)];

fn market_quantity(regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "demand".into(),
        variable_name: "demand".into(),
        role: QuantityRole::Outcome,
        units: "count".into(),
        population_id: "market".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn equation(id: &str, intercept: f64, weights: &[f64]) -> Equation {
    Equation {
        id: id.into(),
        intercept,
        weights: weights.to_vec(),
        activation: Activation::Identity,
        expression: None,
        parameters: Vec::new(),
    }
}

fn action_worlds(seed: u64, noise_offset: f64, duplicate: bool) {
    let noise =
        NOISE.map(|[demand, inventory, campaign]| [demand + noise_offset, inventory, campaign]);
    let request = CyclicExecutionRequest {
        model: EquilibriumModel {
            equations: vec![
                equation("demand", 0.35, &[0.10, 0.25, 0.45]),
                equation("inventory", -0.10, &[0.20, 0.15, -0.15]),
                equation("campaign", 1.00, &[0.05, 0.10, 0.15]),
            ],
            noise_covariance: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        },
        fit: None,
        worlds: WORLDS.map(|(_, value)| vec![Clamp { variable: 2, value }]).to_vec(),
        noise: noise.iter().map(|row| row.to_vec()).collect(),
        initial: vec![0.0; 3],
        policy: SolvePolicy::default(),
        factual: None,
    };
    let centered = UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(0.6));
    let utility = UtilityExpr::product(
        UtilityExpr::Const(-1.0),
        UtilityExpr::product(centered.clone(), centered),
    );
    let contract = DecisionContract {
        actions: WORLDS
            .map(|(id, _)| DecisionAction {
                id: id.into(),
                kind: ActionKind::Intervention,
                inputs: vec![market_quantity(id)],
                utility: utility.clone(),
            })
            .to_vec(),
        utility_units: "score".into(),
        criterion: DecisionCriterion::ExpectedRegret,
        constraints: Vec::new(),
        target_population: "market".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let outputs: Vec<_> = WORLDS
        .iter()
        .enumerate()
        .map(|(world, (id, _))| CyclicDecisionOutput {
            world,
            equation: 0,
            quantity: ScientificQuantityWire::from(&market_quantity(id)),
        })
        .collect();
    let ctx = ExecutionContext::production(seed, 1);
    if duplicate {
        let mut repeated = outputs.clone();
        repeated[1].world = repeated[0].world;
        assert!(matches!(
            compile_cyclic_action_world_decision(request.clone(), repeated, contract.clone(), &ctx),
            Err(CyclicActionDecisionError::Invalid(_))
        ));
    }
    let plan = compile_cyclic_action_world_decision(request, outputs, contract, &ctx).unwrap();
    let result = CompiledCyclicActionDecision::execute(&plan, &ctx).unwrap();
    assert_eq!(result.lowered_program_identity, plan.lowered().identity());
    assert_eq!(
        plan.plan_view().unit_support().unwrap().unit(),
        "cyclic.cyclic_action_world_decision"
    );

    // With c clamped, the coefficient matrix of the free coordinates is
    // [[.9, -.25], [-.2, .85]], with determinant .715. The nonzero disturbance
    // and the structural equation for c must both disappear under intervention.
    let mut utilities = [[0.0; NOISE.len()]; WORLDS.len()];
    assert_eq!(result.cyclic.worlds.len(), WORLDS.len());
    for (world, ((_, clamp), draws)) in WORLDS.iter().zip(&result.cyclic.worlds).enumerate() {
        assert_eq!(draws.len(), NOISE.len());
        for (row, (draw, [demand_noise, inventory_noise, _])) in draws.iter().zip(noise).enumerate()
        {
            let rhs_demand = 0.35 + 0.45 * clamp + demand_noise;
            let rhs_inventory = -0.10 - 0.15 * clamp + inventory_noise;
            let demand = (0.85 * rhs_demand + 0.25 * rhs_inventory) / 0.715;
            let inventory = (0.9 * rhs_inventory + 0.2 * rhs_demand) / 0.715;
            for (actual, expected) in draw.values.iter().zip([demand, inventory, *clamp]) {
                assert!((actual - expected).abs() < 1e-8, "world {world}, row {row}");
            }
            utilities[world][row] = -(demand - 0.6).powi(2);
        }
    }

    let [quiet, active] = utilities;
    let best = std::array::from_fn::<_, { NOISE.len() }, _>(|i| quiet[i].max(active[i]));
    let decision = &result.decision.decision;
    assert_eq!(decision.n_draws, NOISE.len());
    for ((id, _), utility) in WORLDS.iter().zip(utilities) {
        let action = decision.actions.iter().find(|action| action.id == *id).unwrap();
        let expected_utility = utility.iter().sum::<f64>() / 5.0;
        let expected_regret = best.iter().zip(utility).map(|(best, u)| best - u).sum::<f64>() / 5.0;
        assert!((action.expected_utility - expected_utility).abs() < 1e-8, "{id}");
        assert!((action.expected_regret.unwrap() - expected_regret).abs() < 1e-8, "{id}");
    }
    if noise_offset == 0.0 {
        assert_eq!(decision.verdict, Verdict::UniquelyOptimal("quiet".into()));
    }
}

fn fitted_quantity(regime: &str) -> ScientificQuantity {
    let mut quantity = market_quantity(regime);
    quantity.variable_id = "wishlists".into();
    quantity.variable_name = "wishlists".into();
    quantity.population_id = "game".into();
    quantity
}

fn fitted_actions(
    quantities: [ScientificQuantity; 2],
    equation: usize,
) -> (Vec<CyclicDecisionOutput>, DecisionContract) {
    let outputs = quantities
        .iter()
        .enumerate()
        .map(|(world, quantity)| CyclicDecisionOutput {
            world,
            equation,
            quantity: ScientificQuantityWire::from(quantity),
        })
        .collect();
    let contract = DecisionContract {
        utility_units: "count".into(),
        criterion: DecisionCriterion::ExpectedRegret,
        constraints: Vec::new(),
        target_population: quantities[0].population_id.clone(),
        horizon: quantities[0].horizon,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
        actions: quantities
            .into_iter()
            .map(|quantity| DecisionAction {
                id: quantity.regime_id.clone(),
                kind: ActionKind::Intervention,
                inputs: vec![quantity],
                utility: UtilityExpr::Input(0),
            })
            .collect(),
    };
    (outputs, contract)
}

fn source(with_baseline: bool) -> CyclicPosteriorDecisionRequest {
    let mut wishlist_weights = vec![0.0, 0.3, 0.2];
    let mut traffic_weights = vec![0.2, 0.0, 0.0];
    let dimension = if with_baseline { 4 } else { 3 };
    if with_baseline {
        wishlist_weights.push(0.4);
        traffic_weights.push(0.0);
    }
    let mut equations = vec![
        equation("wishlists", 0.0, &wishlist_weights),
        equation("traffic", 0.0, &traffic_weights),
        equation("ads", 0.0, &vec![0.0; dimension]),
    ];
    if with_baseline {
        equations.push(equation("baseline", 0.0, &[0.0; 4]));
    }
    let mut covariance = vec![0.0; dimension * dimension];
    for index in 0..dimension {
        covariance[index * dimension + index] = 0.04;
    }
    let training = (0..260)
        .map(|i| {
            let ad = f64::from(i % 5) * 0.4;
            let baseline = f64::from(i % 9) * 0.2;
            let ew = (f64::from(i) * 0.19).sin() * 0.2;
            let et = (f64::from(i) * 0.23).cos() * 0.2;
            let shift = if with_baseline { 0.4 * baseline } else { 0.0 };
            let wishlists = (0.2 * ad + shift + ew + 0.3 * et) / (1.0 - 0.06);
            let mut values = vec![wishlists, 0.2 * wishlists + et, ad];
            let mut clamps = vec![Clamp { variable: 2, value: ad }];
            if with_baseline {
                values.push(baseline);
                clamps.push(Clamp { variable: 3, value: baseline });
            }
            RegimeRow { values, clamps }
        })
        .collect();
    CyclicPosteriorDecisionRequest {
        model: EquilibriumModel { equations, noise_covariance: covariance },
        parameters: vec![CyclicParameter::Weight { equation: 0, parent: 1 }],
        training,
        prior_sd: 1.0,
        chains: 4,
        warmup: 500,
        draws_per_chain: 1500,
        proposal_scale: if with_baseline { 0.16 } else { 0.18 },
        worlds: vec![
            vec![Clamp { variable: 2, value: 0.0 }],
            vec![Clamp { variable: 2, value: 1.0 }],
        ],
        initial: vec![0.0; dimension],
        solve_policy: SolvePolicy::default(),
    }
}

fn assert_paired_effect(
    left: &[u64],
    right: &[u64],
    samples: &[Vec<f64>],
    change: impl Fn(f64) -> f64,
) {
    assert!(!samples.is_empty());
    assert_eq!(left.len(), samples.len());
    assert_eq!(right.len(), samples.len());
    for ((left, right), parameters) in left.iter().zip(right).zip(samples) {
        let effect = f64::from_bits(*right) - f64::from_bits(*left);
        assert!((effect - change(parameters[0])).abs() < 1e-7);
    }
}

fn posterior_action(execution_seed: u64) {
    let ctx = ExecutionContext::for_tests(47);
    let (outputs, contract) = fitted_actions(["ordinary", "promoted"].map(fitted_quantity), 0);
    let plan =
        compile_cyclic_posterior_action_decision(source(false), outputs, contract, &ctx).unwrap();
    let execution = ExecutionContext::for_tests(execution_seed);
    let result = CompiledCyclicPosteriorDecision::execute(&plan, &execution);
    if execution_seed == 47 {
        let result = result.unwrap();
        assert!(result.posterior.diagnostics_pass);
        let [left, right] = result.decision.chain.record().sources.as_slice() else {
            panic!("two paired action sources");
        };
        assert_paired_effect(&left.values, &right.values, &result.posterior.samples, |weight| {
            0.2 / (1.0 - 0.2 * weight)
        });
    } else {
        assert!(matches!(
            result,
            Err(CyclicPosteriorDecisionError::Invalid("posterior execution seed changed"))
        ));
    }
}

fn target_feedback(execution_seed: u64) {
    let ctx = ExecutionContext::for_tests(47);
    let (outputs, contract) = fitted_actions(["ordinary", "promoted"].map(fitted_quantity), 0);
    let target = TargetFeedbackFrame {
        source_sample: "trial".into(),
        target_sample: "target-frame".into(),
        target_population: "game".into(),
        baseline_indices: vec![3],
        unit_ids: vec!["t0".into(), "t1".into()],
        rows: vec![vec![0.2], vec![1.4]],
    };
    let request = CyclicTargetFeedbackRequest { source: source(true), target, outputs };
    let plan = compile_cyclic_target_feedback_decision(request, contract, &ctx).unwrap();
    let execution = ExecutionContext::for_tests(execution_seed);
    let result = CompiledCyclicTargetFeedbackDecision::execute(&plan, &execution);
    if execution_seed == 47 {
        let result = result.unwrap();
        assert!(result.posterior.diagnostics_pass);
        let [left, right] = result.decision.chain.record().sources.as_slice() else {
            panic!("two target-standardized action sources");
        };
        assert_paired_effect(&left.values, &right.values, &result.posterior.samples, |weight| {
            0.2 / (1.0 - 0.2 * weight)
        });
    } else {
        assert!(matches!(
            result,
            Err(CyclicTargetFeedbackError::Invalid("execution seed changed"))
        ));
    }
}

fn component_quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "game:wishlists".into(),
        variable_name: "wishlists".into(),
        role: QuantityRole::Outcome,
        units: "count".into(),
        population_id: "game-a".into(),
        regime_id: "specified-equilibrium".into(),
        horizon: 1,
        functional_id: "equilibrium_value".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn component(name: &str, self_weight: f64) -> ScalarFeedbackComponent {
    ScalarFeedbackComponent {
        interface: InterfaceContract {
            component: name.into(),
            produces: vec![ProducedPort::new(
                "out",
                component_quantity(),
                "model:specified",
                SupportDomain::Real,
                [ContractOperation::Mean],
            )],
            consumes: vec![ConsumedPort::new(
                "in",
                component_quantity(),
                "model:specified",
                SupportDomain::Real,
                [ContractOperation::Mean],
            )],
        },
        equation: Equation {
            id: format!("{name}.mechanism"),
            intercept: 1.0,
            weights: vec![self_weight],
            activation: Activation::Identity,
            expression: None,
            parameters: Vec::new(),
        },
    }
}

fn connected_program() -> (ComponentFeedbackRequest, ComponentJointPosteriorSchedule) {
    let components = ComponentFeedbackRequest {
        components: vec![component("wishlists", 0.2), component("traffic", 0.1)],
        connections: vec![
            FeedbackConnection {
                ports: ComponentConnection::new("traffic", "out", "wishlists", "in"),
                coefficient: 0.3,
            },
            FeedbackConnection {
                ports: ComponentConnection::new("wishlists", "out", "traffic", "in"),
                coefficient: 0.2,
            },
        ],
        noise_covariance: vec![0.04, 0.0, 0.0, 0.04],
        noise: vec![vec![0.0, 0.0]],
        initial: vec![0.0, 0.0],
        worlds: vec![
            ComponentFeedbackWorld { clamps: vec![("traffic".into(), 0.0)] },
            ComponentFeedbackWorld { clamps: vec![("traffic".into(), 1.0)] },
        ],
        policy: SolvePolicy::default(),
        factual: None,
    };
    let schedule = ComponentJointPosteriorSchedule {
        parameters: vec![CyclicParameter::Weight { equation: 1, parent: 0 }],
        training: (0..260)
            .map(|i| {
                let traffic = f64::from(i % 5) * 0.4;
                let noise = (f64::from(i) * 0.19).sin() * 0.2;
                RegimeRow {
                    values: vec![traffic, (1.0 + 0.3 * traffic + noise) / 0.8],
                    clamps: vec![Clamp { variable: 0, value: traffic }],
                }
            })
            .collect(),
        prior_sd: 1.0,
        chains: 4,
        warmup: 500,
        draws_per_chain: 1500,
        proposal_scale: 0.03,
    };
    (components, schedule)
}

fn connected_feedback(execution_seed: u64) {
    let ctx = ExecutionContext::for_tests(47);
    let (components, schedule) = connected_program();
    let (outputs, contract) = fitted_actions(
        ["ordinary", "promoted"].map(|regime| {
            let mut quantity = component_quantity();
            quantity.regime_id = regime.into();
            quantity
        }),
        1,
    );
    let plan =
        compile_joint_component_posterior_decision(components, schedule, outputs, contract, &ctx)
            .unwrap();
    let execution = ExecutionContext::for_tests(execution_seed);
    let result = CompiledJointComponentPosteriorDecision::execute(&plan, &execution);
    if execution_seed == 47 {
        let result = result.unwrap();
        let [left, right] = result.child.decision.chain.record().sources.as_slice() else {
            panic!("two connected action sources");
        };
        assert_paired_effect(
            &left.values,
            &right.values,
            &result.child.posterior.samples,
            |weight| weight / 0.8,
        );
    } else {
        assert!(matches!(
            result,
            Err(JointComponentPosteriorError::Posterior(CyclicPosteriorDecisionError::Invalid(
                "posterior execution seed changed"
            )))
        ));
    }
}

#[test]
fn cyclic_action_world_decision_refuses_two_actions_bound_to_one_world() {
    action_worlds(2718, 0.0, true);
}

#[test]
fn cyclic_posterior_action_decision_refuses_a_changed_execution_seed() {
    posterior_action(48);
    posterior_action(47);
}

#[test]
fn cyclic_target_feedback_decision_refuses_a_changed_execution_seed() {
    target_feedback(48);
    target_feedback(47);
}

#[test]
fn joint_component_posterior_decision_propagates_the_child_seed_refusal() {
    connected_feedback(48);
    connected_feedback(47);
}

#[cfg(not(test))]
libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    let &[lane, value, ..] = data else { return };
    let seed = u64::from(value);
    match lane % 4 {
        0 => action_worlds(seed, f64::from(value) / 255.0 - 0.5, lane & 4 != 0),
        1 => posterior_action(seed),
        2 => target_feedback(seed),
        _ => connected_feedback(seed),
    }
});
