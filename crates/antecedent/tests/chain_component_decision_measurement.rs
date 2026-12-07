//! Repeated-sampling coverage of the connected component posterior decisions.
//!
//! The wishlists equation reads traffic with the planted coupling `0.3`: wishlists
//! `= 1 + b traffic + 0.2 wishlists + e` with `e` Gaussian of standard deviation `0.2` and
//! traffic clamped in every training row. With traffic clamped at 0 and at 1 in the two action
//! worlds the shared disturbances cancel, so the change in wishlists between the worlds is
//! `b / 0.8` for the coupling `b` of each posterior draw, and the planted change is
//! `0.3 / 0.8`.
//!
//! Every replicate redraws the 260 training rows and reruns the complete compiled route (fit,
//! the two worlds of every posterior draw, the decision chain). The scored interval is the
//! equal-tailed 95% interval of the published paired draws, against the planted change. The
//! bounded decision publishes the logistic of each real-valued draw, so its scored interval is
//! the interval of the paired change of the published bounded draws against
//! `logistic(1.625) - logistic(1.25)`, the planted change on the bounded scale.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::cyclic_action_world_decision::CyclicDecisionOutput;
use antecedent::analysis::cyclic_component_composition::{
    ComponentJointPosteriorSchedule, compile_bounded_component_posterior_decision,
    compile_joint_component_posterior_decision, compile_joint_vector_component_posterior_decision,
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
use antecedent_core::{CalibrationBasis, ExecutionContext};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_estimate::cyclic_likelihood::CyclicParameter;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_model::nonlinear_equilibrium::{
    Activation, Clamp, Equation, RegimeRow, SolvePolicy,
};

use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, gaussian, grid_n,
    grid_seed, map_replicates, n_sim,
};

/// The coupling the training rows are drawn with.
const PLANTED: f64 = 0.3;
/// Standard deviation of the wishlists disturbance.
const NOISE_SD: f64 = 0.2;

type Scored = Option<((f64, f64), f64, CalibrationBasis)>;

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

#[allow(
    clippy::cast_possible_truncation,
    reason = "The reference indexes and counts are bounded by the generated fixture."
)]
#[allow(
    clippy::cast_sign_loss,
    reason = "The reference indexes and counts are nonnegative in the generated fixture."
)]
/// The type-7 quantile of `sorted` at probability `p`.
fn type_7(sorted: &[f64], p: f64) -> f64 {
    let position = (sorted.len() - 1) as f64 * p;
    let index = position.floor() as usize;
    let fraction = position - position.floor();
    if index + 1 < sorted.len() {
        sorted[index] + fraction * (sorted[index + 1] - sorted[index])
    } else {
        sorted[index]
    }
}

/// The equal-tailed interval of the paired change of two published columns.
fn paired_change_interval(left: &[f64], right: &[f64]) -> (f64, f64) {
    let mut change: Vec<f64> = left.iter().zip(right).map(|(l, r)| r - l).collect();
    change.sort_by(f64::total_cmp);
    let tail = (1.0 - REPORTED_LEVEL) / 2.0;
    (type_7(&change, tail), type_7(&change, 1.0 - tail))
}

/// Training rows redrawn for one replicate: traffic is the fixed design and the wishlists
/// disturbance is the only randomness.
fn schedule(seed: u64, n: usize) -> ComponentJointPosteriorSchedule {
    let mut noise = gaussian(seed ^ 0xC0DE_C001);
    let training = (0..n)
        .map(|i| {
            let traffic = f64::from(u32::try_from(i % 5).expect("small")) * 0.4;
            let disturbance = NOISE_SD * noise();
            RegimeRow {
                values: vec![traffic, (1.0 + PLANTED * traffic + disturbance) / 0.8],
                clamps: vec![Clamp { variable: 0, value: traffic }],
            }
        })
        .collect();
    ComponentJointPosteriorSchedule {
        parameters: vec![CyclicParameter::Weight { equation: 1, parent: 0 }],
        training,
        prior_sd: 1.0,
        // The coupling is conditionally linear with its parent clamped in every row, so the
        // sampler draws it from its exact conditional normal: independent draws.
        chains: 4,
        warmup: 100,
        draws_per_chain: 500,
        proposal_scale: 0.03,
    }
}

fn joint_components() -> ComponentFeedbackRequest {
    let mut components = request();
    components.noise_covariance = vec![NOISE_SD * NOISE_SD, 0.0, 0.0, NOISE_SD * NOISE_SD];
    components.worlds = vec![
        ComponentFeedbackWorld { clamps: vec![("traffic".into(), 0.0)] },
        ComponentFeedbackWorld { clamps: vec![("traffic".into(), 1.0)] },
    ];
    components
}

fn joint_replicate(seed: u64, n: usize) -> Scored {
    let ctx = ExecutionContext::for_tests(grid_seed(seed));
    let (_, outputs, contract) = worlds(&|_| {}, "count");
    let plan = compile_joint_component_posterior_decision(
        joint_components(),
        schedule(seed, n),
        outputs,
        contract,
        &ctx,
    )
    .ok()?;
    let candidate = plan.calibration_candidate(REPORTED_LEVEL, &ctx).ok()?;
    let (result, basis) = (candidate.result, candidate.basis);
    if !result.child.posterior.diagnostics_pass {
        return None;
    }
    let columns = &result.child.decision.chain.record().sources;
    if columns.len() != 2 {
        return None;
    }
    let draws = |column: usize| -> Vec<f64> {
        columns[column].values.iter().map(|bits| f64::from_bits(*bits)).collect()
    };
    Some((paired_change_interval(&draws(0), &draws(1)), PLANTED / 0.8, basis))
}

fn bounded_replicate(seed: u64, n: usize) -> Scored {
    let ctx = ExecutionContext::for_tests(grid_seed(seed));
    let (_, outputs, contract) = worlds(&|_| {}, "count");
    let plan = compile_joint_vector_component_posterior_decision(
        vector_request(),
        schedule(seed, n),
        outputs,
        contract,
        &ctx,
    )
    .ok()?;
    let (bounded_quantities, _, bounded_contract) = worlds(
        &|q| {
            q.units = "dimensionless".into();
            q.transform_id = "logistic".into();
        },
        "dimensionless",
    );
    let bounded =
        compile_bounded_component_posterior_decision(plan, bounded_quantities, bounded_contract)
            .ok()?;
    let candidate = bounded.calibration_candidate(REPORTED_LEVEL, &ctx).ok()?;
    let (result, basis) = (candidate.result, candidate.basis);
    if !result.inner.child.posterior.diagnostics_pass {
        return None;
    }
    let (columns, _) = result.decision.chain.joint_output_law()?;
    if columns.len() != 2 {
        return None;
    }
    let draws = |column: usize| -> Vec<f64> {
        columns[column].iter().map(|bits| f64::from_bits(*bits)).collect()
    };
    let logistic = |x: f64| 1.0 / (1.0 + (-x).exp());
    // The returned joint law predicts a new population disturbance, shared
    // across the two worlds. Unlike the linear change, the nonlinear
    // transformed change depends on that disturbance. Draw the synthetic
    // target independently of the training sample and posterior simulation.
    let mut future_noise = gaussian(seed ^ 0x9E37_79B9_7F4A_7C15);
    let disturbance = NOISE_SD * future_noise();
    let truth = logistic((1.0 + PLANTED + disturbance) / 0.8) - logistic((1.0 + disturbance) / 0.8);
    Some((paired_change_interval(&draws(0), &draws(1)), truth, basis))
}

#[allow(clippy::too_many_arguments, reason = "one record's identity and its replicate")]
fn measure(
    unit: &'static str,
    test: &'static str,
    dgp: &'static str,
    product: &'static str,
    cov: &str,
    replicate: impl Fn(u64) -> Scored + Sync,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: "posterior_quantile" },
        REPORTED_LEVEL,
    )
    .measures("capability", unit)
    .for_product(product);
    for result in map_replicates(n_sim(), replicate) {
        if let Some((interval, truth, basis)) = result {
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
    if let Some(id) = tally.record_id() {
        assert_eq!(id, cov);
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 2538 grid whole"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_component_posterior_decision chain_measurement.joint_component_posterior_decision.1 cov.joint_component_posterior_decision.cyclic.bayesian.posterior_quantile.l95.joint_component_posterior_decision_paired_change_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_component_posterior_decision_paired_change_l95() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.joint_component_posterior_decision"
    );
    let n = grid_n(260);
    measure(
        "propagation_chain.joint_component_posterior_decision",
        "joint_component_posterior_decision_paired_change_l95",
        "planted_coupling_0_3_gaussian_wishlists_noise_sd_0_2_traffic_clamped",
        "chain_measurement.joint_component_posterior_decision.1",
        "cov.joint_component_posterior_decision.cyclic.bayesian.posterior_quantile.l95.joint_component_posterior_decision_paired_change_l95.v2_validation_not_applicable",
        |rep| joint_replicate(0xC0DE_7001 + rep, n),
    );
}

#[doc = "antecedent-measurement-group 2532 grid whole"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.bounded_component_posterior_decision chain_measurement.bounded_component_posterior_decision.1 cov.bounded_component_posterior_decision.cyclic.bayesian.posterior_quantile.l95.bounded_component_posterior_decision_paired_change_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bounded_component_posterior_decision_paired_change_l95() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.bounded_component_posterior_decision"
    );
    let n = grid_n(260);
    measure(
        "propagation_chain.bounded_component_posterior_decision",
        "bounded_component_posterior_decision_paired_change_l95",
        "planted_coupling_0_3_gaussian_wishlists_noise_sd_0_2_logistic_predictive_change",
        "chain_measurement.bounded_component_posterior_decision.1",
        "cov.bounded_component_posterior_decision.cyclic.bayesian.posterior_quantile.l95.bounded_component_posterior_decision_paired_change_l95.v2_validation_not_applicable",
        |rep| bounded_replicate(0xC0DE_7101 + rep, n),
    );
}
