//! Measurement producers for the cyclic routes that publish without an assay of their own.
//!
//! * The specified linear feedback family, the paired action worlds of a coupled system and an
//!   externally fitted feedback equilibrium are exact routes: each compares the published
//!   equilibria and decision values with closed forms written in the test (Cramer's rule, the
//!   scalar fixed point, the least-squares slope).
//! * The target-feedback decision is a sampling route: every replicate redraws source rows and
//!   the target frame, refits the cyclic posterior, and scores the nearest-rank 95% interval of
//!   the published target-standardised outcome of the promoted world against a fresh target
//!   unit drawn from the known structural model.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::CyclicExecutionRequest;
use antecedent::analysis::cyclic_action_world_decision::{
    CyclicDecisionOutput, compile_cyclic_action_world_decision,
};
use antecedent::analysis::cyclic_posterior_action_decision::CyclicPosteriorDecisionRequest;
use antecedent::analysis::cyclic_target_feedback_decision::{
    CyclicTargetFeedbackRequest, TargetFeedbackFrame, compile_cyclic_target_feedback_decision,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::Verdict;
use antecedent_estimate::cyclic_likelihood::CyclicParameter;
use antecedent_estimate::external_cyclic_fit::ExternalFitPolicy;
use antecedent_io::cyclic_family_artifact::{CyclicFamilyAnswer, CyclicFamilyRequest};
use antecedent_io::external_cyclic_artifact::{ExternalCyclicRequest, ExternalFitRequest};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_model::cyclic_actions::{EquilibriumAction, EquilibriumActionWorld};
use antecedent_model::external_mechanism::{
    DerivativeDeclaration, ExternalFeedbackSystem, ExternalFitParameter,
    ExternalMechanismImplementation, ExternalMechanismSpec, MechanismRegistry, SystemEquation,
    TrustedMechanismResolver,
};
use antecedent_model::nonlinear_equilibrium::{
    Activation, Clamp, Equation, EquilibriumError, EquilibriumModel, EquilibriumOutcome, RegimeRow,
    SolvePolicy,
};
use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, gaussian, grid_n, grid_seed,
    map_replicates, n_sim, uniform,
};

const LEVEL: f64 = 0.95;

/// Score one exact fixture: the route's published values against hand values, as one comparison.
fn score_exact(
    unit: &str,
    test: &'static str,
    product: &'static str,
    query: &str,
    values: &Vec<f64>,
    passed: bool,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(values, passed);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn solved(outcome: &EquilibriumOutcome) -> Vec<f64> {
    match outcome {
        EquilibriumOutcome::Solved(result) => {
            assert!(result.globally_unique);
            result.values.clone()
        }
        EquilibriumOutcome::Failed(failure) => panic!("unsolved equilibrium: {failure:?}"),
    }
}

fn within(got: &[f64], want: &[f64], tolerance: f64) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() <= tolerance)
}

// ---------------------------------------------------------------------------
// The linear feedback family.
// ---------------------------------------------------------------------------

fn family_equation(id: &str, weights: [f64; 2]) -> Equation {
    Equation {
        id: id.into(),
        intercept: 0.0,
        weights: weights.to_vec(),
        activation: Activation::Identity,
        expression: None,
        parameters: vec![],
    }
}

/// The equilibrium of `a = 0.4 b + ua`, `b = 0.5 a + ub`, by substitution, with `a` optionally
/// clamped: free, `a = (ua + 0.4 ub) / (1 - 0.4 * 0.5)` and `b = 0.5 a + ub`; clamped to `c`,
/// `a = c` and `b = 0.5 c + ub`.
fn linear_equilibrium(ua: f64, ub: f64, clamp_a: Option<f64>) -> [f64; 2] {
    let a = clamp_a.unwrap_or((ua + 0.4 * ub) / (1.0 - 0.4 * 0.5));
    [a, 0.5 * a + ub]
}

#[doc = "antecedent-measurement-group 2505 once"]
#[doc = "antecedent-measurement-assay capability:cyclic.cyclic_family cyclic_family.equilibrium_actions.values.1 cov.cyclic_family_equilibria.not_applicable.frequentist.none.l95.cyclic_family_matches_the_linear_fixed_point.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cyclic_family_matches_the_linear_fixed_point() {
    antecedent::evidence_unit!("capability", "cyclic.cyclic_family");
    let ctx = ExecutionContext::for_tests(1);
    let request = CyclicFamilyRequest::EquilibriumActions {
        model: EquilibriumModel {
            equations: vec![family_equation("a", [0.0, 0.4]), family_equation("b", [0.5, 0.0])],
            noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
        },
        worlds: vec![
            EquilibriumActionWorld { id: "factual".into(), actions: vec![] },
            EquilibriumActionWorld {
                id: "clamp_a".into(),
                actions: vec![EquilibriumAction::Clamp { mechanism: "a".into(), value: 2.0 }],
            },
        ],
        noise: vec![vec![1.0, 0.0]],
        initial: vec![0.0; 2],
        factual: Some(vec![1.25, 0.625]),
        policy: SolvePolicy::default(),
    };
    let prepared = Study::prepare_cyclic_family(&request, &ctx).unwrap();
    let (report, _bytes) = prepared.export(&ctx).unwrap();
    let CyclicFamilyAnswer::EquilibriumActions(worlds) = &report.answer else {
        panic!("an action-world answer: {:?}", report.answer)
    };
    assert_eq!(worlds.len(), 2);
    let (factual, clamp) = (&worlds[0], &worlds[1]);
    let mut got = Vec::new();
    got.extend(solved(&factual.rows[0]));
    got.extend(solved(&clamp.rows[0]));
    got.extend(solved(factual.counterfactual.as_ref().expect("a factual state was supplied")));
    got.extend(solved(clamp.counterfactual.as_ref().expect("a factual state was supplied")));
    // Hand values. Abduction from the factual state (1.25, 0.625) recovers
    // u = (a - 0.4 b, b - 0.5 a) = (1, 0), which the shared-noise counterfactuals reuse.
    let (ua, ub) = (1.25 - 0.4 * 0.625, 0.625 - 0.5 * 1.25);
    let mut want = Vec::new();
    want.extend(linear_equilibrium(1.0, 0.0, None));
    want.extend(linear_equilibrium(1.0, 0.0, Some(2.0)));
    want.extend(linear_equilibrium(ua, ub, None));
    want.extend(linear_equilibrium(ua, ub, Some(2.0)));
    let passed = within(&got, &want, 1e-9) && clamp.blocks == vec![vec![1]];
    score_exact(
        "cyclic.cyclic_family",
        "cyclic_family_matches_the_linear_fixed_point",
        "cyclic_family.equilibrium_actions.values.1",
        "CyclicFamilyEquilibria",
        &got,
        passed,
    );
}

// ---------------------------------------------------------------------------
// Paired action worlds of a coupled system (Cramer's rule).
// ---------------------------------------------------------------------------

const NOISE: [[f64; 3]; 5] =
    [[-0.6, 0.1, 0.7], [-0.2, -0.3, -0.9], [0.2, 0.4, 0.2], [0.6, -0.4, 0.1], [0.9, 0.1, -0.7]];
const WORLDS: [(&str, f64); 2] = [("quiet", -0.4), ("active", 0.8)];

fn demand_quantity(regime: &str) -> ScientificQuantity {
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

fn coupled_equation(id: &str, intercept: f64, weights: [f64; 3]) -> Equation {
    Equation {
        id: id.into(),
        intercept,
        weights: weights.to_vec(),
        activation: Activation::Identity,
        expression: None,
        parameters: Vec::new(),
    }
}

#[doc = "antecedent-measurement-group 2504 once"]
#[doc = "antecedent-measurement-assay capability:cyclic.cyclic_action_world_decision cyclic_decision.action_world.values.1 cov.cyclic_action_world_values.not_applicable.frequentist.none.l95.cyclic_action_worlds_match_cramers_rule.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cyclic_action_worlds_match_cramers_rule() {
    antecedent::evidence_unit!("capability", "cyclic.cyclic_action_world_decision");
    let request = CyclicExecutionRequest {
        model: EquilibriumModel {
            equations: vec![
                coupled_equation("demand", 0.35, [0.10, 0.25, 0.45]),
                coupled_equation("inventory", -0.10, [0.20, 0.15, -0.15]),
                coupled_equation("campaign", 1.00, [0.05, 0.10, 0.15]),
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
                inputs: vec![demand_quantity(id)],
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
            quantity: ScientificQuantityWire::from(&demand_quantity(id)),
        })
        .collect();
    let ctx = ExecutionContext::for_tests(2718);
    let result = compile_cyclic_action_world_decision(request, outputs, contract, &ctx)
        .unwrap()
        .execute(&ctx)
        .unwrap();

    // With c clamped the free block is [[.9, -.25], [-.2, .85]], determinant .715.
    let mut got = Vec::new();
    let mut want = Vec::new();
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
            got.extend(draw.values.iter().copied());
            want.extend([demand, inventory, *clamp]);
            utilities[world][row] = -(demand - 0.6).powi(2);
        }
    }
    let [quiet, active] = utilities;
    let best = std::array::from_fn::<_, { NOISE.len() }, _>(|i| quiet[i].max(active[i]));
    let decision = &result.decision.decision;
    assert_eq!(decision.n_draws, NOISE.len());
    for ((id, _), utility) in WORLDS.iter().zip(utilities) {
        let action = decision.actions.iter().find(|action| action.id == *id).unwrap();
        got.push(action.expected_utility);
        got.push(action.expected_regret.unwrap());
        want.push(utility.iter().sum::<f64>() / 5.0);
        want.push(best.iter().zip(utility).map(|(best, u)| best - u).sum::<f64>() / 5.0);
    }
    let passed =
        within(&got, &want, 1e-8) && decision.verdict == Verdict::UniquelyOptimal("quiet".into());
    score_exact(
        "cyclic.cyclic_action_world_decision",
        "cyclic_action_worlds_match_cramers_rule",
        "cyclic_decision.action_world.values.1",
        "CyclicActionWorldValues",
        &got,
        passed,
    );
}

// ---------------------------------------------------------------------------
// The external feedback equilibrium.
// ---------------------------------------------------------------------------

const CONTENT: &[u8] = b"lab/saturating v1: p0 * tanh(x)";

struct Saturating {
    spec: ExternalMechanismSpec,
}

impl Saturating {
    fn new() -> Arc<Self> {
        let mut spec = ExternalMechanismSpec::for_content(
            "lab/saturating",
            "1",
            CONTENT,
            vec![1],
            vec!["gain".into()],
            DerivativeDeclaration::Analytic,
        );
        spec.input_lipschitz = Some(vec![0.9]);
        Arc::new(Self { spec })
    }
}

impl ExternalMechanismImplementation for Saturating {
    fn spec(&self) -> ExternalMechanismSpec {
        self.spec.clone()
    }
    fn content(&self) -> &[u8] {
        CONTENT
    }
    fn value(&self, inputs: &[f64], parameters: &[f64]) -> Result<f64, EquilibriumError> {
        Ok(parameters[0] * inputs[0].tanh())
    }
    fn input_gradient(
        &self,
        inputs: &[f64],
        parameters: &[f64],
    ) -> Result<Option<Vec<f64>>, EquilibriumError> {
        Ok(Some(vec![parameters[0] * (1.0 - inputs[0].tanh().powi(2))]))
    }
    fn parameter_gradient(
        &self,
        inputs: &[f64],
        _parameters: &[f64],
    ) -> Result<Option<Vec<f64>>, EquilibriumError> {
        Ok(Some(vec![inputs[0].tanh()]))
    }
}

fn external_rows() -> Vec<RegimeRow> {
    [-2.0_f64, -1.0, 0.5, 1.0, 2.0]
        .into_iter()
        .flat_map(|x| {
            [-0.1, 0.1].map(|noise| RegimeRow {
                values: vec![0.7 * x.tanh() + noise, x],
                clamps: vec![Clamp { variable: 1, value: x }],
            })
        })
        .collect()
}

const EXTERNAL_WORLDS: [f64; 2] = [1.0, -0.5];
const EXTERNAL_NOISE: [[f64; 2]; 2] = [[0.1, 0.2], [-0.1, -0.2]];

#[doc = "antecedent-measurement-group 2507 once"]
#[doc = "antecedent-measurement-assay capability:cyclic.external_feedback_equilibrium cyclic.external_equilibrium.worlds.1 cov.external_feedback_worlds.not_applicable.frequentist.none.l95.external_equilibrium_matches_the_clamped_closed_form.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn external_equilibrium_matches_the_clamped_closed_form() {
    antecedent::evidence_unit!("capability", "cyclic.external_feedback_equilibrium");
    let implementation = Saturating::new();
    let rows = external_rows();
    // Least squares through the origin of x0 on tanh(x1), by hand: the planted gain 0.7.
    let closed = {
        let xs: Vec<f64> = rows.iter().map(|row| row.values[1].tanh()).collect();
        let ys: Vec<f64> = rows.iter().map(|row| row.values[0]).collect();
        xs.iter().zip(&ys).map(|(x, y)| x * y).sum::<f64>() / xs.iter().map(|x| x * x).sum::<f64>()
    };
    assert!((closed - 0.7).abs() < 1e-12, "{closed}");
    let mut registry = MechanismRegistry::new();
    registry.register(implementation.clone()).unwrap();
    let system = ExternalFeedbackSystem {
        equations: vec![
            SystemEquation::External {
                id: "response".into(),
                intercept: 0.0,
                parameters: vec![0.0],
                mechanism: implementation.spec(),
            },
            SystemEquation::Builtin {
                equation: Equation {
                    id: "feedback".into(),
                    intercept: 0.0,
                    weights: vec![0.2, 0.0],
                    activation: Activation::Tanh,
                    expression: None,
                    parameters: vec![],
                },
            },
        ],
        noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
    };
    let request = ExternalCyclicRequest {
        system,
        fit: Some(ExternalFitRequest {
            parameters: vec![ExternalFitParameter::Parameter { equation: 0, parameter: 0 }],
            rows,
            policy: ExternalFitPolicy::default(),
        }),
        worlds: EXTERNAL_WORLDS.map(|value| vec![Clamp { variable: 1, value }]).to_vec(),
        noise: EXTERNAL_NOISE.iter().map(|row| row.to_vec()).collect(),
        initial: vec![0.0; 2],
        policy: SolvePolicy::default(),
        factual: None,
    };
    let ctx = ExecutionContext::for_tests(11);
    let resolver: Option<&dyn TrustedMechanismResolver> = Some(&registry);
    let report =
        Study::compile_external_feedback(request, &ctx).unwrap().evaluate(resolver, &ctx).unwrap();
    let SystemEquation::External { parameters, .. } = &report.system.equations[0] else {
        panic!("external equation");
    };
    let fitted = parameters[0];
    // A clamped x1 = c removes the feedback equation, leaving x0 = g tanh(c) + u0 and x1 = c.
    let mut got = vec![fitted];
    let mut want = vec![closed];
    let mut world_got = Vec::new();
    let mut world_want = Vec::new();
    assert_eq!(report.worlds.len(), EXTERNAL_WORLDS.len());
    for (draws, c) in report.worlds.iter().zip(EXTERNAL_WORLDS) {
        assert_eq!(draws.len(), EXTERNAL_NOISE.len());
        for (draw, [u0, _]) in draws.iter().zip(EXTERNAL_NOISE) {
            world_got.extend(draw.values.iter().copied());
            world_want.extend([fitted * c.tanh() + u0, c]);
        }
    }
    got.extend(&world_got);
    want.extend(&world_want);
    let passed = (fitted - closed).abs() < 1e-6 && within(&world_got, &world_want, 1e-9);
    score_exact(
        "cyclic.external_feedback_equilibrium",
        "external_equilibrium_matches_the_clamped_closed_form",
        "cyclic.external_equilibrium.worlds.1",
        "ExternalFeedbackWorlds",
        &got,
        passed,
    );
}

// ---------------------------------------------------------------------------
// Target-feedback decision: coverage of the target-standardised outcome.
// ---------------------------------------------------------------------------

const FEEDBACK_UNIT: &str = "cyclic.cyclic_target_feedback_decision";
const FEEDBACK_TEST: &str = "cyclic_target_feedback_population_outcome_l95";
const FEEDBACK_INTERVAL: &str = "nearest_rank_95";

fn game_quantity(regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "wishlists".into(),
        variable_name: "wishlists".into(),
        role: QuantityRole::Outcome,
        units: "count".into(),
        population_id: "game".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn feedback_equation(id: &str, weights: [f64; 4]) -> Equation {
    Equation {
        id: id.into(),
        intercept: 0.0,
        weights: weights.to_vec(),
        activation: Activation::Identity,
        expression: None,
        parameters: Vec::new(),
    }
}

/// One replicate: new source rows and target frame, the whole compiled route, and the interval
/// of the promoted world's target-standardised draws with a fresh target unit's outcome.
#[allow(clippy::too_many_lines, reason = "one replicate builds the whole simulated study")]
fn feedback_replicate(seed: u64, n: usize) -> Option<((f64, f64), f64, u32)> {
    let mut baseline_rng = uniform(seed, 0xC1C1_A100);
    let mut target_rng = uniform(seed, 0xC1C1_A101);
    let mut ew = gaussian(seed ^ 0xC1C1_A102);
    let mut et = gaussian(seed ^ 0xC1C1_A103);
    let training = (0..n)
        .map(|i| {
            let ad = (i % 2) as f64;
            let baseline = if i == 0 {
                0.0
            } else if i == 1 {
                1.0
            } else {
                baseline_rng()
            };
            let w_noise = 0.2 * ew();
            let t_noise = 0.2 * et();
            let wishlist = (0.2 * ad + 0.4 * baseline + w_noise + 0.3 * t_noise) / 0.94;
            RegimeRow {
                values: vec![wishlist, 0.2 * wishlist + t_noise, ad, baseline],
                clamps: vec![
                    Clamp { variable: 2, value: ad },
                    Clamp { variable: 3, value: baseline },
                ],
            }
        })
        .collect();
    let source = CyclicPosteriorDecisionRequest {
        model: EquilibriumModel {
            equations: vec![
                feedback_equation("wishlists", [0.0, 0.3, 0.2, 0.4]),
                feedback_equation("traffic", [0.2, 0.0, 0.0, 0.0]),
                feedback_equation("ads", [0.0; 4]),
                feedback_equation("baseline", [0.0; 4]),
            ],
            noise_covariance: vec![
                0.04, 0.0, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.0, 0.04,
            ],
        },
        parameters: vec![CyclicParameter::Weight { equation: 0, parent: 1 }],
        training,
        prior_sd: 1.0,
        chains: 4,
        warmup: 500,
        draws_per_chain: 1_500,
        proposal_scale: 0.14,
        worlds: vec![
            vec![Clamp { variable: 2, value: 0.0 }],
            vec![Clamp { variable: 2, value: 1.0 }],
        ],
        initial: vec![0.0; 4],
        solve_policy: SolvePolicy::default(),
    };
    let outputs = ["ordinary", "promoted"]
        .iter()
        .enumerate()
        .map(|(world, regime)| CyclicDecisionOutput {
            world,
            equation: 0,
            quantity: ScientificQuantityWire::from(&game_quantity(regime)),
        })
        .collect();
    let contract = DecisionContract {
        actions: ["ordinary", "promoted"]
            .iter()
            .map(|regime| DecisionAction {
                id: (*regime).into(),
                kind: ActionKind::Intervention,
                inputs: vec![game_quantity(regime)],
                utility: UtilityExpr::Input(0),
            })
            .collect(),
        utility_units: "wishlist_count".into(),
        criterion: DecisionCriterion::ExpectedRegret,
        constraints: Vec::new(),
        target_population: "game".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let target = TargetFeedbackFrame {
        source_sample: "trial".into(),
        target_sample: "target".into(),
        target_population: "game".into(),
        baseline_indices: vec![3],
        unit_ids: (0..n).map(|i| format!("target-{i}")).collect(),
        rows: (0..n).map(|_| vec![0.2 + 0.6 * target_rng()]).collect(),
    };
    // A fresh target unit under the promoted world (advertising 1): its baseline is drawn from
    // the target law and its disturbances from the structural model.
    let future_baseline = 0.2 + 0.6 * target_rng();
    let future = (0.2 + 0.4 * future_baseline + 0.2 * ew() + 0.3 * 0.2 * et()) / 0.94;
    let ctx = ExecutionContext::for_tests(grid_seed(seed));
    let plan = compile_cyclic_target_feedback_decision(
        CyclicTargetFeedbackRequest { source, target, outputs },
        contract,
        &ctx,
    )
    .ok()?;
    let result = plan.execute(&ctx).ok()?;
    if !result.posterior.diagnostics_pass {
        return None;
    }
    let promoted = result.decision.chain.record().sources.get(1)?;
    let mut ordered: Vec<f64> = promoted.values.iter().copied().map(f64::from_bits).collect();
    if ordered.len() < 200 || ordered.iter().any(|value| !value.is_finite()) {
        return None;
    }
    ordered.sort_by(f64::total_cmp);
    let rank = |numerator: usize| (ordered.len() * numerator).div_ceil(1000).saturating_sub(1);
    let interval = (ordered[rank(25)], ordered[rank(975)]);
    Some((interval, future, u32::try_from(ordered.len()).ok()?))
}

#[doc = "antecedent-measurement-group 2506 grid whole"]
#[doc = "antecedent-measurement-assay capability:cyclic.cyclic_target_feedback_decision cyclic_decision.target_feedback.population_outcome.1 cov.outcome_prediction.cyclic.bayesian.nearest_rank_95.l95.cyclic_target_feedback_population_outcome_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cyclic_target_feedback_population_outcome_l95() {
    antecedent::evidence_unit!("capability", "cyclic.cyclic_target_feedback_decision");
    let n = grid_n(240);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: FEEDBACK_TEST,
            dgp: "two_equation_gaussian_feedback_target_baseline_shift",
            interval: FEEDBACK_INTERVAL,
        },
        LEVEL,
    )
    .measures("capability", FEEDBACK_UNIT)
    .for_product("cyclic_decision.target_feedback.population_outcome.1");
    for result in map_replicates(n_sim(), |rep| feedback_replicate(0xC1C1_8001 + rep, n)) {
        if let Some((interval, truth, draws)) = result {
            tally.bind_validation(
                &Construction {
                    query: "OutcomePrediction".into(),
                    graph_class: "Cyclic".into(),
                    structure: "fixed".into(),
                    modality: "multi_env".into(),
                    inference: "Bayesian".into(),
                    estimator: "cyclic_target_feedback_decision_v1".into(),
                    interval_method: FEEDBACK_INTERVAL.into(),
                    se_kind: String::new(),
                    dependence: "independent_training_future_units".into(),
                    posterior: "joint_cyclic_metropolis_gaussian_disturbance_v1".into(),
                    functional: "target_population_outcome:world=1".into(),
                    identification: "model_conditional".into(),
                    reported_level: LEVEL,
                    unit: Some(format!("capability\t{FEEDBACK_UNIT}")),
                },
                ScopeFacts {
                    row_count: 2 * n as u64,
                    replicates_ok: None,
                    posterior_draws: Some(draws),
                    unidentified_mass: 0.0,
                },
                "none",
            );
            tally.record(Some(interval), truth);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}
