//! Independent Cramer's-rule oracle for paired action decisions in a cyclic system.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::CyclicExecutionRequest;
use antecedent::analysis::cyclic_action_world_decision::{
    CyclicDecisionOutput, compile_cyclic_action_world_decision,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::Verdict;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_model::nonlinear_equilibrium::{
    Activation, Clamp, Equation, EquilibriumModel, SolvePolicy,
};

const NOISE: [[f64; 3]; 5] =
    [[-0.6, 0.1, 0.7], [-0.2, -0.3, -0.9], [0.2, 0.4, 0.2], [0.6, -0.4, 0.1], [0.9, 0.1, -0.7]];
const WORLDS: [(&str, f64); 2] = [("quiet", -0.4), ("active", 0.8)];

fn quantity(regime: &str) -> ScientificQuantity {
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

fn equation(id: &str, intercept: f64, weights: [f64; 3]) -> Equation {
    Equation {
        id: id.into(),
        intercept,
        weights: weights.to_vec(),
        activation: Activation::Identity,
        expression: None,
        parameters: Vec::new(),
    }
}

#[test]
fn coupled_action_worlds_match_the_closed_form_equilibria_and_paired_regrets() {
    antecedent::evidence_unit!("capability", "cyclic.cyclic_action_world_decision");
    let request = CyclicExecutionRequest {
        model: EquilibriumModel {
            equations: vec![
                equation("demand", 0.35, [0.10, 0.25, 0.45]),
                equation("inventory", -0.10, [0.20, 0.15, -0.15]),
                equation("campaign", 1.00, [0.05, 0.10, 0.15]),
            ],
            noise_covariance: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        },
        fit: None,
        worlds: WORLDS.map(|(_, value)| vec![Clamp { variable: 2, value }]).to_vec(),
        noise: NOISE.iter().map(|row| row.to_vec()).collect(),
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
                inputs: vec![quantity(id)],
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
    let outputs = WORLDS
        .iter()
        .enumerate()
        .map(|(world, (id, _))| CyclicDecisionOutput {
            world,
            equation: 0,
            quantity: ScientificQuantityWire::from(&quantity(id)),
        })
        .collect();
    let ctx = ExecutionContext::for_tests(2718);
    let plan = compile_cyclic_action_world_decision(request, outputs, contract, &ctx).unwrap();
    let result = plan.execute(&ctx).unwrap();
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
        for (row, (draw, [demand_noise, inventory_noise, _])) in draws.iter().zip(NOISE).enumerate()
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
    assert!(quiet.iter().zip(active).any(|(a, b)| *a < b));
    assert!(quiet.iter().zip(active).any(|(a, b)| *a > b));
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
    assert_eq!(decision.verdict, Verdict::UniquelyOptimal("quiet".into()));
}
