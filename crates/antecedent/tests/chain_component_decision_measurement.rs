//! The component feedback decisions fitted on common training rows, against a planted
//! closed form.
//!
//! The wishlists equation reads traffic with the planted coupling `0.3`: wishlists
//! `= 1 + b traffic + 0.2 wishlists + e`. With traffic clamped at 0 and at 1 the shared
//! disturbances cancel and the change in wishlists between the two worlds is `b / 0.8` for the
//! sampled coupling `b` of each posterior draw. The posterior mean coupling lies within `0.1` of
//! the planted `0.3`, and the promoted action is uniquely optimal. The bounded decision maps
//! every real-valued fitted draw through the logistic, so each bounded draw is
//! `1 / (1 + exp(-x))` of the real draw in the same row and lies in `[0, 1]`.
//!
//! Each producer runs one fit of four chains of 1500 draws on 260 rows; this is a recovery of
//! the planted coupling on one fixed training set, not a repeated-sampling study.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::cyclic_action_world_decision::CyclicDecisionOutput;
use antecedent::analysis::cyclic_component_composition::{
    ComponentJointPosteriorSchedule, JointComponentPosteriorDecisionResult,
    compile_bounded_component_posterior_decision, compile_joint_component_posterior_decision,
    compile_joint_vector_component_posterior_decision,
};
use antecedent::analysis::{
    ComponentFeedbackRequest, ComponentFeedbackWorld, FeedbackConnection, ScalarFeedbackComponent,
    VectorFeedbackComponent, VectorFeedbackConnection, VectorFeedbackOutput, VectorFeedbackRequest,
};
use antecedent_contract::interface_contract::{
    ComponentConnection, ConsumedPort, ContractOperation, InterfaceContract, ProducedPort,
    SupportDomain,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_estimate::cyclic_likelihood::CyclicParameter;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_model::nonlinear_equilibrium::{
    Activation, Clamp, Equation, RegimeRow, SolvePolicy,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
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
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn quantity() -> ScientificQuantity {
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
                quantity(),
                "model:specified",
                SupportDomain::Real,
                [ContractOperation::Mean],
            )],
            consumes: vec![ConsumedPort::new(
                "in",
                quantity(),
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

fn request() -> ComponentFeedbackRequest {
    ComponentFeedbackRequest {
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
        noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
        noise: vec![vec![0.0, 0.0]],
        initial: vec![0.0, 0.0],
        worlds: vec![ComponentFeedbackWorld { clamps: Vec::new() }],
        policy: SolvePolicy::default(),
        factual: None,
    }
}

/// The planted effect of every posterior draw: the paired draws differ by `b / 0.8`.
fn planted_effect_values(result: &JointComponentPosteriorDecisionResult) -> Vec<f64> {
    let columns = &result.child.decision.chain.record().sources;
    assert_eq!(columns.len(), 2);
    let mut mean_weight = 0.0;
    for ((left, right), parameters) in
        columns[0].values.iter().zip(&columns[1].values).zip(&result.child.posterior.samples)
    {
        let effect = f64::from_bits(*right) - f64::from_bits(*left);
        assert!((effect - parameters[0] / 0.8).abs() < 1e-7);
        mean_weight += parameters[0];
    }
    mean_weight /= result.child.posterior.samples.len() as f64;
    assert!((mean_weight - 0.3).abs() < 0.1, "posterior mean coupling {mean_weight}");
    assert!(matches!(
        &result.child.decision.decision.verdict,
        antecedent_design::decision_eval::Verdict::UniquelyOptimal(action) if action == "promoted"
    ));
    vec![mean_weight, 0.3]
}

fn schedule() -> ComponentJointPosteriorSchedule {
    let training = (0..260)
        .map(|i| {
            let traffic = f64::from(i % 5) * 0.4;
            let disturbance = (f64::from(i) * 0.19).sin() * 0.2;
            RegimeRow {
                values: vec![traffic, (1.0 + 0.3 * traffic + disturbance) / 0.8],
                clamps: vec![Clamp { variable: 0, value: traffic }],
            }
        })
        .collect();
    ComponentJointPosteriorSchedule {
        parameters: vec![CyclicParameter::Weight { equation: 1, parent: 0 }],
        training,
        prior_sd: 1.0,
        // The random-walk step is about 2.4 posterior standard deviations (0.0125 here); four
        // chains of 1500 draws meet the R-hat and ESS gate.
        chains: 4,
        warmup: 500,
        draws_per_chain: 1500,
        proposal_scale: 0.03,
    }
}

/// The two action worlds, their output coordinates and the action contract.
fn worlds(
    transform: &dyn Fn(&mut ScientificQuantity),
    units: &str,
) -> (Vec<ScientificQuantity>, Vec<CyclicDecisionOutput>, DecisionContract) {
    let quantities: Vec<_> = ["ordinary", "promoted"]
        .iter()
        .map(|regime| {
            let mut q = quantity();
            q.regime_id = (*regime).into();
            transform(&mut q);
            q
        })
        .collect();
    let outputs = quantities
        .iter()
        .enumerate()
        .map(|(world, quantity)| CyclicDecisionOutput {
            world,
            equation: 1,
            quantity: ScientificQuantityWire::from(quantity),
        })
        .collect();
    let contract = DecisionContract {
        actions: quantities
            .iter()
            .enumerate()
            .map(|(i, q)| DecisionAction {
                id: ["ordinary", "promoted"][i].into(),
                kind: ActionKind::Intervention,
                inputs: vec![q.clone()],
                utility: UtilityExpr::Input(0),
            })
            .collect(),
        utility_units: units.into(),
        criterion: DecisionCriterion::ExpectedRegret,
        constraints: vec![],
        target_population: quantities[0].population_id.clone(),
        horizon: quantities[0].horizon,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    (quantities, outputs, contract)
}

#[doc = "antecedent-measurement-group 2538 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_component_posterior_decision chain_measurement.joint_component_posterior_decision.1 cov.joint_component_posterior_decision.not_applicable.frequentist.none.l95.joint_component_posterior_decision_recovers_the_planted_coupling.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_component_posterior_decision_recovers_the_planted_coupling() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.joint_component_posterior_decision"
    );
    let mut components = request();
    components.noise_covariance = vec![0.04, 0.0, 0.0, 0.04];
    components.worlds = vec![
        ComponentFeedbackWorld { clamps: vec![("traffic".into(), 0.0)] },
        ComponentFeedbackWorld { clamps: vec![("traffic".into(), 1.0)] },
    ];
    let (_, outputs, contract) = worlds(&|_| {}, "count");
    let ctx = ExecutionContext::for_tests(47);
    let plan =
        compile_joint_component_posterior_decision(components, schedule(), outputs, contract, &ctx)
            .unwrap();
    let result = plan.execute(&ctx).unwrap();
    let values = planted_effect_values(&result);
    score(
        "propagation_chain.joint_component_posterior_decision",
        "joint_component_posterior_decision_recovers_the_planted_coupling",
        "chain_measurement.joint_component_posterior_decision.1",
        "JointComponentPosteriorDecision",
        &values,
    );
}

/// The two scalar components joined as one vector component with two outputs.
fn vector_request() -> VectorFeedbackRequest {
    let original = request();
    let mut traffic = original.components[1].clone();
    traffic.interface.produces[0].name = "traffic".into();
    traffic.interface.produces[0].quantity.variable_id = "game:traffic".into();
    traffic.interface.produces[0].quantity.variable_name = "traffic".into();
    traffic.interface.consumes[0].name = "from_wishlists".into();
    let mut wishlists = original.components[0].clone();
    wishlists.interface.produces[0].name = "wishlists".into();
    wishlists.interface.consumes[0].name = "from_traffic".into();
    wishlists.interface.consumes[0].quantity.variable_id = "game:traffic".into();
    wishlists.interface.consumes[0].quantity.variable_name = "traffic".into();
    let mut vector = VectorFeedbackRequest {
        components: vec![VectorFeedbackComponent {
            interface: InterfaceContract {
                component: "game".into(),
                produces: vec![
                    traffic.interface.produces[0].clone(),
                    wishlists.interface.produces[0].clone(),
                ],
                consumes: vec![
                    traffic.interface.consumes[0].clone(),
                    wishlists.interface.consumes[0].clone(),
                ],
            },
            outputs: vec![
                VectorFeedbackOutput {
                    produced_port: "traffic".into(),
                    equation: traffic.equation,
                    consumed_ports: vec!["from_wishlists".into()],
                },
                VectorFeedbackOutput {
                    produced_port: "wishlists".into(),
                    equation: wishlists.equation,
                    consumed_ports: vec!["from_traffic".into()],
                },
            ],
        }],
        connections: vec![
            VectorFeedbackConnection {
                ports: ComponentConnection::new("game", "traffic", "game", "from_traffic"),
                consumer_output: "wishlists".into(),
                coefficient: 0.3,
            },
            VectorFeedbackConnection {
                ports: ComponentConnection::new("game", "wishlists", "game", "from_wishlists"),
                consumer_output: "traffic".into(),
                coefficient: 0.2,
            },
        ],
        noise_covariance: original.noise_covariance,
        noise: original.noise,
        initial: original.initial,
        worlds: original.worlds,
        policy: original.policy,
        factual: original.factual,
    };
    vector.noise_covariance = vec![0.04, 0.0, 0.0, 0.04];
    vector.worlds = vec![
        ComponentFeedbackWorld { clamps: vec![("game::traffic".into(), 0.0)] },
        ComponentFeedbackWorld { clamps: vec![("game::traffic".into(), 1.0)] },
    ];
    vector
}

#[doc = "antecedent-measurement-group 2532 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.bounded_component_posterior_decision chain_measurement.bounded_component_posterior_decision.1 cov.bounded_component_posterior_decision.not_applicable.frequentist.none.l95.bounded_component_posterior_decision_is_the_logistic_of_the_fitted_draws.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bounded_component_posterior_decision_is_the_logistic_of_the_fitted_draws() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.bounded_component_posterior_decision"
    );
    let ctx = ExecutionContext::for_tests(47);
    let (_, outputs, contract) = worlds(&|_| {}, "count");
    let plan = compile_joint_vector_component_posterior_decision(
        vector_request(),
        schedule(),
        outputs,
        contract,
        &ctx,
    )
    .unwrap();
    let (bounded_quantities, _, bounded_contract) = worlds(
        &|q| {
            q.units = "dimensionless".into();
            q.transform_id = "logistic".into();
        },
        "dimensionless",
    );
    let bounded =
        compile_bounded_component_posterior_decision(plan, bounded_quantities, bounded_contract)
            .unwrap();
    let result = bounded.execute(&ctx).unwrap();
    let (columns, _) = result.decision.chain.joint_output_law().unwrap();
    assert!(columns.iter().flatten().all(|bits| (0.0..=1.0).contains(&f64::from_bits(*bits))));
    // Each bounded draw is the logistic of the real-valued fitted draw in the same row.
    let raw = &result.inner.child.decision.chain.record().sources;
    assert_eq!(columns.len(), raw.len());
    let mut values = planted_effect_values(&result.inner);
    for (bounded_column, raw_column) in columns.iter().zip(raw) {
        assert_eq!(bounded_column.len(), raw_column.values.len());
        for (bounded, real) in bounded_column.iter().zip(&raw_column.values) {
            let truth = 1.0 / (1.0 + (-f64::from_bits(*real)).exp());
            assert!((f64::from_bits(*bounded) - truth).abs() < 1e-12);
        }
        values.push(f64::from_bits(bounded_column[0]));
    }
    assert_eq!(result.calibration, "not_measured");
    score(
        "propagation_chain.bounded_component_posterior_decision",
        "bounded_component_posterior_decision_is_the_logistic_of_the_fitted_draws",
        "chain_measurement.bounded_component_posterior_decision.1",
        "BoundedComponentPosteriorDecision",
        &values,
    );
}
