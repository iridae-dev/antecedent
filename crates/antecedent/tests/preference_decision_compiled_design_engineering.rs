//! Engineering tests of the surface `preference_decision_compiled_design.rs` covers. `preference_decision_compiled_design.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::joint_panel::designs::PreparedNativeJointDesign;
use antecedent::analysis::native_claims::NativeDecisionSource;
use antecedent::analysis::preference_decision::{
    AcceptedPreferences, ActionInput, ActionKind, Attribute, DecisionCriterion, DesignBootstrap,
    HardConstraint, PreferenceAction, PreferenceContract, PreferenceContractParts,
    PreferenceEvaluationOptions, PreferenceExpr, PreferenceParameter, PreferencePolicy,
    PreferenceSet, StructuralPolicy, ValueModel, shape,
};
use antecedent::design::decision_contract::{SourceRepresentation, UtilityExpr};
use antecedent::planner::lowered::CarrierDemand;
use antecedent::reason::reason_details::{decision_evaluation, preference_compile};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_estimate::joint_design::cluster_decision::JointClusterRecipe;
use antecedent_estimate::joint_design::compiled::{
    JointDesignInference, JointDesignRecipe, JointNativeDesignLaw,
};
use antecedent_estimate::joint_design::excursion::ExcursionOutcome;
use antecedent_estimate::joint_design::experiment::{
    ExperimentExposure, ExperimentalDesign, JointExperimentalRecipe,
};
use antecedent_estimate::joint_design::static_regime::JointStaticRegimeRecipe;

#[allow(dead_code, reason = "each test file uses only some of the hand computations")]
#[path = "common/preference_kernels.rs"]
mod kernels;

const CLUSTERS: usize = 20;
const SIZE: usize = 10;

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "actual={actual}, expected={expected}"
    );
}

fn options() -> PreferenceEvaluationOptions {
    PreferenceEvaluationOptions::default()
}

fn arm(variable: &str, units: &str, regime: &str, horizon: u32) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "patients".into(),
        regime_id: regime.into(),
        horizon,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

/// `benefit - harm_rate * harm`, optionally with a kinked excess-harm charge.
fn model(range: (f64, f64), kink: Option<f64>) -> ValueModel {
    let mut parameters = vec![PreferenceParameter {
        id: "harm_rate".into(),
        units: "points/events".into(),
        lower: range.0,
        upper: range.1,
        assumption_id: "assumption.price_of_harm".into(),
    }];
    let mut value = PreferenceExpr::difference(
        PreferenceExpr::Attribute(0),
        PreferenceExpr::product(PreferenceExpr::Parameter(0), PreferenceExpr::Attribute(1)),
    );
    if let Some(cap) = kink {
        parameters.push(PreferenceParameter {
            id: "excess_weight".into(),
            units: "points/events".into(),
            lower: 0.0,
            upper: 2.0,
            assumption_id: "assumption.weight_of_excess_harm".into(),
        });
        value = PreferenceExpr::difference(
            value,
            PreferenceExpr::product(PreferenceExpr::Parameter(1), shape::excess(1, cap)),
        );
    }
    ValueModel {
        attributes: vec![
            Attribute { id: "benefit".into(), units: "points".into() },
            Attribute { id: "harm".into(), units: "events".into() },
        ],
        preferences: PreferenceSet::new(parameters, vec![]),
        value,
        utility_units: "points".into(),
    }
}

fn contract(model: ValueModel, horizon: u32) -> PreferenceContract {
    contract_with(model, horizon, vec![])
}

fn contract_with(
    model: ValueModel,
    horizon: u32,
    constraints: Vec<HardConstraint>,
) -> PreferenceContract {
    let action = |id: &str, regime: &str| PreferenceAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![
            ActionInput::Quantity(arm("y", "points", regime, horizon)),
            ActionInput::Quantity(arm("z", "events", regime, horizon)),
        ],
    };
    AcceptedPreferences::declared(model).unwrap().contract(PreferenceContractParts {
        actions: vec![action("high", "on"), action("low", "off")],
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints,
        target_population: "patients".into(),
        horizon,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
        preference_policy: PreferencePolicy::RequireInvariantBestAction,
    })
}

fn outcome(name: &str, units: &str, values: Vec<f64>) -> ExcursionOutcome {
    ExcursionOutcome {
        component_name: name.into(),
        variable_id: name.into(),
        units: units.into(),
        values,
    }
}

fn static_regime_design(ctx: &ExecutionContext) -> PreparedNativeJointDesign {
    let n = 120_usize;
    let assigned: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let x: Vec<f64> = (0..n).map(|i| (f64::from(u32::try_from(i).unwrap()) * 0.29).sin()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let noise = f64::from(u32::try_from(i * 7 % 13).unwrap());
            2.0 + x[i] + if assigned[i] { 0.7 } else { 0.0 } + 0.1 * noise
        })
        .collect();
    let z: Vec<f64> = y.iter().map(|v| 2.0 * v).collect();
    let recipe = JointStaticRegimeRecipe {
        population: "patients".into(),
        treated_regime_id: "on".into(),
        control_regime_id: "off".into(),
        unit_ids: (0..n).map(|i| format!("u{i}")).collect(),
        periods: vec![0; n],
        assignments: assigned,
        confounder_ids: vec!["x".into()],
        confounders: vec![x],
        outcomes: vec![outcome("y", "points", y), outcome("z", "events", z)],
        active_path: vec![true],
        reference_path: vec![false],
        method: "g_formula".into(),
        min_probability: 0.05,
        positivity: "positivity".into(),
        exchangeability: "exchangeability".into(),
        consistency: "consistency".into(),
        followup: "followup".into(),
        model_assumption: "specified-model".into(),
        isolation: "isolation".into(),
    };
    PreparedNativeJointDesign::compile(JointDesignRecipe::StaticRegime { recipe }, ctx).unwrap()
}

/// Cluster totals of `y` (rows times the per-row mean) and of `z = 2 y`, alternately
/// assigned, with each assigned pair sharing its baseline.
fn cluster_totals() -> (Vec<bool>, Vec<f64>, Vec<f64>) {
    let assigned: Vec<bool> = (0..CLUSTERS).map(|c| c % 2 == 0).collect();
    let size = f64::from(u32::try_from(SIZE).unwrap());
    let y: Vec<f64> = (0..CLUSTERS)
        .map(|c| {
            let baseline = 2.0 + 0.1 * f64::from(u32::try_from((c / 2) % 5).unwrap());
            size * (baseline + if assigned[c] { 0.7 } else { 0.0 })
        })
        .collect();
    let z = y.iter().map(|v| 2.0 * v).collect();
    (assigned, y, z)
}

fn cluster_design(
    exposure: ExperimentExposure,
    ctx: &ExecutionContext,
) -> PreparedNativeJointDesign {
    let (assignments, y, z) = cluster_totals();
    let recipe = JointClusterRecipe {
        population: "patients".into(),
        treated_regime_id: "on".into(),
        control_regime_id: "off".into(),
        horizon: 2,
        cluster_ids: (0..CLUSTERS).map(|c| format!("c{c}")).collect(),
        cluster_sizes: vec![SIZE; CLUSTERS],
        assignment_law: "complete randomization of half the clusters".into(),
        treated_clusters: CLUSTERS / 2,
        consistency: "consistency".into(),
        assignments,
        outcomes: vec![outcome("y", "points", y), outcome("z", "events", z)],
        adjustments: vec![],
        exposure,
    };
    PreparedNativeJointDesign::compile(JointDesignRecipe::DecisionCluster { recipe }, ctx).unwrap()
}

fn no_interference() -> ExperimentExposure {
    ExperimentExposure::NoInterference { assumption: "no spillover between clusters".into() }
}

fn matched_pair_design(ctx: &ExecutionContext) -> PreparedNativeJointDesign {
    let (assignments, y, z) = cluster_totals();
    let recipe = JointExperimentalRecipe {
        population: "patients".into(),
        treated_regime_id: "on".into(),
        control_regime_id: "off".into(),
        horizon: 2,
        consistency: "consistency".into(),
        exposure: no_interference(),
        design: ExperimentalDesign::MatchedPairs {
            cluster_ids: (0..CLUSTERS).map(|c| format!("c{c}")).collect(),
            pairs: (0..CLUSTERS / 2).map(|p| (2 * p, 2 * p + 1)).collect(),
            matching_variables: vec!["baseline".into()],
            treatment_probabilities: vec![0.5; CLUSTERS],
            cluster_sizes: vec![SIZE; CLUSTERS],
            preassignment: "pairs fixed before assignment".into(),
            independent_pairs: "pairs assigned independently".into(),
        },
        assignments,
        outcomes: vec![outcome("y", "points", y), outcome("z", "events", z)],
    };
    PreparedNativeJointDesign::compile(JointDesignRecipe::DecisionExperiment { recipe }, ctx)
        .unwrap()
}

/// Clusters of the designs the independent-unit bootstrap reads: 32 in each arm, 32 pairs.
const SAMPLED: usize = 64;

/// A bounded cluster-level wobble in `[-1, 1]`.
fn wobble(c: usize) -> f64 {
    f64::from(u32::try_from(c * 7919 % 101).unwrap()) / 50.0 - 1.0
}

/// Cluster totals of `y` and `z = 2 y` over [`SAMPLED`] alternately assigned clusters: each
/// assigned pair shares its baseline, each cluster carries its own wobble, and the treatment
/// raises the per-row mean of `y` by 0.7.
fn sampled_totals() -> (Vec<bool>, Vec<f64>, Vec<f64>) {
    let assigned: Vec<bool> = (0..SAMPLED).map(|c| c % 2 == 0).collect();
    let size = f64::from(u32::try_from(SIZE).unwrap());
    let y: Vec<f64> = (0..SAMPLED)
        .map(|c| {
            let baseline = 2.0 + 0.1 * f64::from(u32::try_from((c / 2) % 5).unwrap());
            size * (baseline + 0.05 * wobble(c) + if assigned[c] { 0.7 } else { 0.0 })
        })
        .collect();
    let z = y.iter().map(|v| 2.0 * v).collect();
    (assigned, y, z)
}

fn sampled_cluster_design(ctx: &ExecutionContext) -> PreparedNativeJointDesign {
    let (assignments, y, z) = sampled_totals();
    let recipe = JointClusterRecipe {
        population: "patients".into(),
        treated_regime_id: "on".into(),
        control_regime_id: "off".into(),
        horizon: 2,
        cluster_ids: (0..SAMPLED).map(|c| format!("c{c}")).collect(),
        cluster_sizes: vec![SIZE; SAMPLED],
        assignment_law: "complete randomization of half the clusters".into(),
        treated_clusters: SAMPLED / 2,
        consistency: "consistency".into(),
        assignments,
        outcomes: vec![outcome("y", "points", y), outcome("z", "events", z)],
        adjustments: vec![],
        exposure: no_interference(),
    };
    PreparedNativeJointDesign::compile(JointDesignRecipe::DecisionCluster { recipe }, ctx).unwrap()
}

fn sampled_pair_design(ctx: &ExecutionContext) -> PreparedNativeJointDesign {
    let (assignments, y, z) = sampled_totals();
    let recipe = JointExperimentalRecipe {
        population: "patients".into(),
        treated_regime_id: "on".into(),
        control_regime_id: "off".into(),
        horizon: 2,
        consistency: "consistency".into(),
        exposure: no_interference(),
        design: ExperimentalDesign::MatchedPairs {
            cluster_ids: (0..SAMPLED).map(|c| format!("c{c}")).collect(),
            pairs: (0..SAMPLED / 2).map(|p| (2 * p, 2 * p + 1)).collect(),
            matching_variables: vec!["baseline".into()],
            treatment_probabilities: vec![0.5; SAMPLED],
            cluster_sizes: vec![SIZE; SAMPLED],
            preassignment: "pairs fixed before assignment".into(),
            independent_pairs: "pairs assigned independently".into(),
        },
        assignments,
        outcomes: vec![outcome("y", "points", y), outcome("z", "events", z)],
    };
    PreparedNativeJointDesign::compile(JointDesignRecipe::DecisionExperiment { recipe }, ctx)
        .unwrap()
}

/// Refits under the declared premise that the independent units were sampled.
fn sampled_refits(replicates: usize, seed: u64) -> DesignBootstrap {
    DesignBootstrap {
        replicates,
        seed,
        sampling: Some("assumption.units_sampled_from_a_larger_population".into()),
    }
}

#[test]
fn the_design_plan_carries_the_decision_and_its_carrier_is_checked_at_compile() {
    use antecedent::planner::lowered::UtilityForm;
    let digest = |pairs: &[(f64, f64)]| {
        let mut writer = CanonicalWriter::new("counted.utility");
        UtilityForm::Affine(std::sync::Arc::from(pairs)).write(&mut writer);
        writer.finish()
    };
    let base = [(0.0, 1.0), (1.0, -1.0), (0.5, 0.25)];
    assert_eq!(digest(&base), digest(&[(0.0, 1.0), (1.0, -1.0), (0.5, 0.25)]));
    assert_ne!(digest(&base), digest(&[(1.0, -1.0), (0.0, 1.0), (0.5, 0.25)]));
    assert_ne!(digest(&base), digest(&[(0.0, 1.0), (1.0, -1.0)]));
    assert_ne!(digest(&[(0.0, 1.0)]), digest(&[(1.0, 0.0)]));
    assert_ne!(digest(&[(0.0, 1.0)]), digest(&[(-0.0, 1.0)]));
    let mut opaque = CanonicalWriter::new("counted.utility");
    UtilityForm::Opaque.write(&mut opaque);
    assert_ne!(digest(&base), opaque.finish());
    let ctx = ExecutionContext::for_tests(7);
    let design = static_regime_design(&ctx);
    let probe = design
        .compile_for_preference_decision(&contract(model((0.1, 0.2), None), 1), None, &ctx)
        .unwrap();
    assert_eq!(probe.demand().carrier, Some(CarrierDemand::Mean));
    let views = probe.plan_views();
    assert_eq!(views.len(), 1);
    let view = &views[0];
    let decision = view.evidence().decision().expect("the decision is in layer four");
    assert_eq!(decision.carrier(), CarrierDemand::Mean);
    assert!(decision.utility().means_suffice());
    assert_eq!(decision.contract_identity(), Some(probe.bound_identity()));
    assert_eq!(decision.utility().quantities().len(), 4);
    assert_ne!(view.identity(), design.program_identity(), "the decision changes layer four");
    assert!(design.lowered().evidence().decision().is_none(), "the design's own program is kept");
    let json = view.to_json();
    let stated = &json["evidence"]["decision"]["preference"]["quantities"];
    assert_eq!(stated.as_array().unwrap().len(), 4);
    assert!(stated[0]["variable"].is_null(), "a design names no schema variable");
    assert_eq!(stated[0]["regime"], "on");
    assert_eq!(stated[0]["horizon"], 1);

    // The execution enters the decision-bearing program.
    let executed = probe.execute(None, options(), &ctx).unwrap();
    assert_eq!(executed.receipt.programs, [view.identity()]);
    // The executed entry is what the design's result reported, checked against the plan.
    assert_eq!(executed.receipt.executed, [Some(view.identity())]);

    // A kinked value reads the whole-subject refits: aligned draws demanded of the design.
    let cap = 6.0;
    let refits =
        |replicates: usize, seed: u64| DesignBootstrap { replicates, seed, sampling: None };
    let kinked_with = |bootstrap: DesignBootstrap| {
        design
            .compile_for_preference_decision(
                &contract(model((0.1, 0.2), Some(cap)), 1),
                Some(bootstrap),
                &ctx,
            )
            .unwrap()
    };
    let kinked = kinked_with(refits(99, 123));
    assert_eq!(kinked.demand().carrier, Some(CarrierDemand::DecisionDraws));
    let view = &kinked.plan_views()[0];
    let decision = view.evidence().decision().cloned().unwrap();
    assert_eq!(decision.carrier(), CarrierDemand::DecisionDraws);
    assert!(!decision.utility().is_affine());

    // The plan states the whole-subject refits, and their count and seed enter the identity.
    let law = decision.utility().preference_facts().unwrap().design_law().unwrap();
    assert_eq!((law.kind(), law.unit()), ("static_regime_refits", "subject"));
    assert_eq!((law.replicates(), law.seed(), law.sampling()), (99, 123, None));
    assert!(json["evidence"]["decision"]["preference"]["design_law"].is_null(), "means only");
    let stated = &view.to_json()["evidence"]["decision"]["preference"]["design_law"];
    assert_eq!(stated["kind"], "static_regime_refits");
    assert_eq!(stated["replicates"], 99);
    assert_eq!(view.identity(), kinked_with(refits(99, 123)).plan_views()[0].identity());
    assert_ne!(view.identity(), kinked_with(refits(99, 124)).plan_views()[0].identity());
    assert_ne!(view.identity(), kinked_with(refits(100, 123)).plan_views()[0].identity());
}

#[test]
fn a_joint_law_of_a_randomized_design_needs_a_declared_sampling_premise() {
    let ctx = ExecutionContext::for_tests(17);
    let kinked = contract(model((0.1, 0.2), Some(6.0)), 2);
    for design in [sampled_cluster_design(&ctx), sampled_pair_design(&ctx)] {
        let undeclared = [
            None,
            Some(DesignBootstrap { replicates: 99, seed: 1, sampling: None }),
            Some(DesignBootstrap { replicates: 99, seed: 1, sampling: Some("  ".into()) }),
        ];
        for bootstrap in undeclared {
            let refused =
                design.compile_for_preference_decision(&kinked, bootstrap, &ctx).unwrap_err();
            let refusal = refused.refusal().expect("a compile refusal");
            assert_eq!(refusal.code, "joint_law_required");
            assert_eq!(refusal.stage, "compile");
            assert_eq!(refusal.detail, preference_compile::DESIGN_SAMPLING_UNDECLARED);
            assert_eq!(refusal.offending.as_deref(), Some(design.identification().method.as_str()));
        }
        let few = design
            .compile_for_preference_decision(&kinked, Some(sampled_refits(98, 1)), &ctx)
            .unwrap_err();
        let refusal = few.refusal().expect("a compile refusal");
        assert_eq!(refusal.code, "joint_law_required");
        assert_eq!(refusal.detail, decision_evaluation::JOINT_LAW_REQUIRED);
    }

    // Ten clusters in each arm, or ten pairs, are below the bootstrap's floor of thirty.
    for design in [cluster_design(no_interference(), &ctx), matched_pair_design(&ctx)] {
        let refused = design
            .compile_for_preference_decision(&kinked, Some(sampled_refits(99, 1)), &ctx)
            .unwrap_err();
        let refusal = refused.refusal().expect("a compile refusal");
        assert_eq!(refusal.code, "too_few_clusters");
        assert_eq!(refusal.stage, "compile");
        assert_eq!(refusal.detail, preference_compile::DESIGN_UNITS_TOO_FEW);
        assert_eq!(refusal.supplied.as_deref().map(|s| s.starts_with("10 ")), Some(true));
    }

    let bounded = cluster_design(
        ExperimentExposure::ArmBounds {
            assumption: "spillover bounded".into(),
            treated: vec![0.1, 0.2],
            control: vec![0.1, 0.2],
        },
        &ctx,
    );
    let refused = bounded
        .compile_for_preference_decision(&contract(model((0.1, 0.2), None), 2), None, &ctx)
        .unwrap_err();
    let refusal = refused.refusal().expect("a compile refusal");
    assert_eq!(refusal.code, "effect_not_identified");
    assert_eq!(refusal.stage, "compile");
    assert_eq!(refusal.detail, preference_compile::DESIGN_EXPOSURE_BOUNDED);
}

#[test]
fn a_declared_sampling_premise_reads_the_independent_unit_bootstrap_of_a_cluster_design() {
    let ctx = ExecutionContext::for_tests(19);
    let design = sampled_cluster_design(&ctx);
    let kinked = contract(model((0.1, 0.2), Some(5.8)), 2);
    let compile = |bootstrap: DesignBootstrap| {
        design.compile_for_preference_decision(&kinked, Some(bootstrap), &ctx).unwrap()
    };
    let compiled = compile(sampled_refits(99, 5));
    assert_eq!(compiled.demand().representation, SourceRepresentation::JointDraws);
    assert_eq!(compiled.demand().carrier, Some(CarrierDemand::DecisionDraws));
    let view = &compiled.plan_views()[0];
    let decision = view.evidence().decision().unwrap();
    assert_eq!(decision.carrier(), CarrierDemand::DecisionDraws);
    let law = decision.utility().preference_facts().unwrap().design_law().unwrap();
    assert_eq!((law.kind(), law.unit()), ("independent_unit_bootstrap", "cluster"));
    assert_eq!(law.sampling(), Some("assumption.units_sampled_from_a_larger_population"));
    let stated = &view.to_json()["evidence"]["decision"]["preference"]["design_law"];
    assert_eq!(stated["kind"], "independent_unit_bootstrap");
    assert_eq!(stated["unit"], "cluster");
    assert_eq!(stated["replicates"], 99);
    assert_eq!(stated["seed"], 5);
    assert_eq!(stated["sampling"], "assumption.units_sampled_from_a_larger_population");

    // The refits, the seed and the premise enter the decision program's identity; the
    // design's own program is untouched.
    assert_eq!(view.identity(), compile(sampled_refits(99, 5)).plan_views()[0].identity());
    assert_ne!(view.identity(), compile(sampled_refits(99, 6)).plan_views()[0].identity());
    assert_ne!(view.identity(), compile(sampled_refits(120, 5)).plan_views()[0].identity());
    let other = DesignBootstrap {
        replicates: 99,
        seed: 5,
        sampling: Some("assumption.sites_drawn_at_random".into()),
    };
    assert_ne!(view.identity(), compile(other).plan_views()[0].identity());
    assert!(design.lowered().evidence().decision().is_none());

    let executed = compiled.execute(None, options(), &ctx).unwrap();
    assert_eq!(executed.receipt.programs, [view.identity()]);
    let Some(NativeDecisionSource::JointLaw(law)) = &executed.source else {
        panic!("the independent-unit refits");
    };
    assert_eq!(law.shape(), [99, 4]);
    let identity = &law.metadata().identity;
    assert_eq!(identity.rng_id, independent_unit_recipe("cluster", 99, 5));
    assert_eq!(identity.provider_id, "antecedent.native_joint_design");
    // The refits resample the clusters of each arm, so every refit's per-row benefit gap sits
    // within six standard errors of the design's own gap, where the standard error is the exact
    // bootstrap one of two arm means, `sqrt(var_t / n_t + var_c / n_c)` over the cluster means
    // (population variances). This is a check of the resampler's law against its closed form
    // on this fixed table, not a claim about an estimator on sampled data. The harm is exactly
    // twice the benefit in every refit.
    let (assigned, totals, _) = sampled_totals();
    let per_row = |treated: bool| -> Vec<f64> {
        assigned
            .iter()
            .zip(&totals)
            .filter(|(a, _)| **a == treated)
            .map(|(_, total)| total / SIZE as f64)
            .collect()
    };
    let (treated, control) = (per_row(true), per_row(false));
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let spread = |v: &[f64]| v.iter().map(|x| (x - mean(v)).powi(2)).sum::<f64>() / v.len() as f64;
    let design_gap = mean(&treated) - mean(&control);
    let bootstrap_se =
        (spread(&treated) / treated.len() as f64 + spread(&control) / control.len() as f64).sqrt();
    let rows = law.draws().chunks(4);
    for row in rows {
        assert!((row[0] - row[2] - design_gap).abs() < 6.0 * bootstrap_se, "{row:?}");
        close(row[1], 2.0 * row[0], 1e-12);
        close(row[3], 2.0 * row[2], 1e-12);
    }
    let evaluation = executed.evaluation.single().unwrap();
    assert_eq!(evaluation.chosen_action(), Some("high"));
    assert!(
        evaluation
            .assumptions()
            .iter()
            .any(|a| a == "assumption.units_sampled_from_a_larger_population")
    );
}

#[test]
fn a_kinked_value_and_a_probability_limit_run_on_a_matched_pair_bootstrap() {
    let ctx = ExecutionContext::for_tests(23);
    let design = sampled_pair_design(&ctx);
    let premise = "assumption.units_sampled_from_a_larger_population";
    let run = |contract: PreferenceContract| {
        let compiled = design
            .compile_for_preference_decision(&contract, Some(sampled_refits(199, 9)), &ctx)
            .unwrap();
        assert_eq!(compiled.demand().carrier, Some(CarrierDemand::DecisionDraws));
        let law = compiled.plan_views()[0]
            .evidence()
            .decision()
            .unwrap()
            .utility()
            .preference_facts()
            .unwrap()
            .design_law()
            .cloned()
            .unwrap();
        assert_eq!(law.unit(), "pair");
        let executed = compiled.execute(None, options(), &ctx).unwrap();
        let Some(NativeDecisionSource::JointLaw(draws)) = &executed.source else {
            panic!("the independent-unit refits");
        };
        assert_eq!(draws.shape(), [199, 4]);
        assert_eq!(draws.metadata().identity.rng_id, independent_unit_recipe("pair", 199, 9));
        let evaluation = executed.evaluation.single().unwrap().clone();
        assert!(evaluation.assumptions().iter().any(|a| a == premise), "the premise is stated");
        evaluation
    };

    // A kinked charge on harm above the treated arm's harm, worth at most a small share of
    // the 0.42-point benefit margin at the highest harm rate.
    let kinked = run(contract(model((0.1, 0.2), Some(5.8)), 2));
    assert_eq!(kinked.chosen_action(), Some("high"));

    // A probability limit on the treated arm's harm: met with near certainty one event above
    // its mean, and never one event below it.
    let harm_cap = |bound: f64| HardConstraint {
        id: "harm_cap".into(),
        expr: UtilityExpr::Input(1),
        bound,
        min_probability: 0.9,
        units: "events".into(),
        applies_to: vec!["high".into()],
    };
    let treated_harm = {
        let law = design.execute(JointDesignInference::Frequentist, &ctx).unwrap();
        let JointNativeDesignLaw::DecisionExperiment(arms) = law.law() else {
            panic!("an experiment law");
        };
        arms.means[1]
    };
    let met = run(contract_with(model((0.1, 0.2), None), 2, vec![harm_cap(treated_harm + 1.0)]));
    assert_eq!(met.chosen_action(), Some("high"));
    let breached =
        run(contract_with(model((0.1, 0.2), None), 2, vec![harm_cap(treated_harm - 1.0)]));
    assert_eq!(breached.chosen_action(), Some("low"));
}

/// The `rng_id` an independent-unit refit law names: the recipe kind and the canonical digest of
/// the kind, the resampled unit, the refits and the seed.
fn independent_unit_recipe(unit: &str, replicates: u64, seed: u64) -> String {
    let mut writer = CanonicalWriter::new("antecedent.preference_route.design_resampling.v1");
    writer.text("independent_unit_bootstrap").word(1).text(unit).word(replicates).word(seed);
    format!("independent_unit_bootstrap:{}", writer.finish_hex())
}
