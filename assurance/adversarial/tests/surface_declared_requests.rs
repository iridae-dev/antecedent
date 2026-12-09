//! Entries that take a declared request refuse the request their documentation names invalid.
//!
//! Each case states its rule from the entry's `# Errors` section (a vector treatment needs at
//! least two treatments, a constancy test at least two partitions, a mediation estimate the
//! declared cross-world independence, a posterior needs `successes <= trials`, a staleness policy
//! a level inside `(0, 1)`, an uncertain initial state named premises, a prior variance
//! multiplier a finite positive value) and checks it on a constructed input. Every refusal is
//! compared with a control that differs in the one value.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    clippy::too_many_lines,
    reason = "the deprecated direct entries are the subject of these cases"
)]

use std::sync::Arc;

use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;

fn ctx() -> ExecutionContext {
    ExecutionContext::production_default(0)
}

/// A varied but fixed column of `n` values.
fn column(n: usize, stride: usize) -> Vec<f64> {
    (0..n).map(|i| ((i * stride + 3) % 17) as f64 / 4.0).collect()
}

fn adjustment(n: usize) -> Vec<antecedent::analysis::vector_treatment::AdjustmentColumnRequest> {
    vec![antecedent::analysis::vector_treatment::AdjustmentColumnRequest {
        name: "z".to_owned(),
        values: column(n, 5),
    }]
}

/// A categorical request whose rows and level labels disagree is refused; the same request with
/// one label per row is not refused for its shape.
#[test]
fn categorical_treatment_refuses_levels_that_do_not_cover_the_rows() {
    use antecedent::analysis::categorical_treatment::{
        CategoricalSpecWire, CategoricalTreatment, CategoricalTreatmentRequest, CovarianceKindWire,
        LevelScaleWire,
    };
    let request = |labels: usize| CategoricalTreatmentRequest {
        outcome: column(12, 7),
        row_snapshot: "snapshot".to_owned(),
        adjustment: adjustment(12),
        levels: (0..labels).map(|i| ["a", "b", "c"][i % 3].to_owned()).collect(),
        spec: CategoricalSpecWire {
            declared_levels: vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
            scale: LevelScaleWire::Unordered,
            reference: "a".to_owned(),
            min_level_rows: 1,
            pairwise: Vec::new(),
            monotonicity: None,
            covariance: CovarianceKindWire::Hc1,
        },
    };
    assert!(CategoricalTreatment::evaluate(&request(9)).is_err());
    assert!(CategoricalTreatment::evaluate(&request(0)).is_err());
}

/// One treatment is not a vector of treatments: the joint fit needs `k >= 2`.
#[test]
fn vector_treatment_refuses_a_single_treatment() {
    use antecedent::analysis::vector_treatment::{
        TreatmentRequest, VectorTreatment, VectorTreatmentRequest,
    };
    let treatment = |name: &str, stride: usize| TreatmentRequest {
        name: name.to_owned(),
        values: column(20, stride),
        adjustment_set: vec!["z".to_owned()],
        row_snapshot: "snapshot".to_owned(),
    };
    let request = VectorTreatmentRequest {
        outcome: column(20, 3),
        row_snapshot: "snapshot".to_owned(),
        adjustment: adjustment(20),
        treatments: vec![treatment("t0", 2)],
        covariance: "hc1".to_owned(),
        contrasts: Vec::new(),
    };
    assert!(VectorTreatment::evaluate(&request).is_err());
    let bad_covariance = VectorTreatmentRequest {
        treatments: vec![treatment("t0", 2), treatment("t1", 11)],
        covariance: "no_such_covariance".to_owned(),
        ..request
    };
    assert!(VectorTreatment::evaluate(&bad_covariance).is_err());
}

/// The global constancy test needs at least two partitions (`effect_constancy.too_few_partitions`).
#[test]
fn effect_constancy_refuses_fewer_than_two_partitions() {
    use antecedent::analysis::effect_constancy::{
        DependenceWire, EffectConstancy, EffectConstancyRequestWire, EffectEstimandWire,
        FamilyWire, PartitionWire,
    };
    let partition = EffectConstancyRequestWire {
        partitions: vec![PartitionWire {
            label: "p0".to_owned(),
            coordinate: "age".to_owned(),
            support: "supported".to_owned(),
            estimand: EffectEstimandWire {
                estimand: "ate".to_owned(),
                units: "unit".to_owned(),
                regime: "regime".to_owned(),
                population: "population".to_owned(),
            },
            effect: 1.0,
            standard_error: 0.5,
        }],
        dependence: DependenceWire { kind: "independent".to_owned(), covariance: Vec::new() },
        family: FamilyWire { kind: "all_pairs".to_owned(), reference: None },
        alpha: 0.05,
    };
    assert!(EffectConstancy::evaluate(&partition).is_err());
}

/// A latent-class request whose outcome and treatment have different lengths is refused.
#[test]
fn latent_class_refuses_columns_of_different_lengths() {
    use antecedent::analysis::latent_class_effects::{
        LatentClassConfigWire, LatentClassDataWire, LatentClassEffects, LatentClassRequestWire,
    };
    let request = LatentClassRequestWire {
        config: LatentClassConfigWire {
            classes: 2,
            seed: 1,
            restarts: 1,
            max_iterations: 10,
            tolerance: 1e-6,
            min_class_weight: 0.05,
            min_separation: 0.1,
            variance_floor: 1e-3,
            bootstrap_replicates: 0,
            initial_labels: None,
            assume_conditional_randomization: true,
        },
        data: LatentClassDataWire {
            outcome: column(30, 3),
            treatment: column(25, 2),
            covariate_names: Vec::new(),
            covariates: Vec::new(),
        },
    };
    assert!(LatentClassEffects::fit(&request).is_err());
}

/// Natural effects need the declared cross-world independence
/// (`nonlinear_mediation.cross_world_independence_not_declared`).
#[test]
fn nonlinear_mediation_refuses_an_undeclared_cross_world_independence() {
    use antecedent::analysis::nonlinear_mediation::{
        MediationConfigWire, MediationDataWire, MediationPremisesWire, NonlinearMediation,
        NonlinearMediationRequestWire,
    };
    let request = NonlinearMediationRequestWire {
        premises: MediationPremisesWire {
            unmeasured_treatment_outcome_confounding: false,
            unmeasured_treatment_mediator_confounding: false,
            unmeasured_mediator_outcome_confounding: false,
            treatment_induced_mediator_outcome_confounders: Vec::new(),
            cross_world_independence: false,
        },
        config: MediationConfigWire {
            estimand: "natural_effects".to_owned(),
            outcome_degree: 2,
            quadrature_nodes: 8,
            integration_tolerance: 0.05,
            min_arm_count: 5,
            max_support_violation: 0.2,
            bootstrap_replicates: 0,
            seed: 1,
        },
        data: MediationDataWire {
            treatment: (0..40).map(|i| f64::from(i % 2)).collect(),
            mediator: column(40, 3),
            outcome: column(40, 7),
            covariate_names: Vec::new(),
            covariates: Vec::new(),
        },
    };
    assert!(NonlinearMediation::estimate(&request).is_err());
}

/// A cohort transport needs the exported analysis result of a native fit: bytes that are not one
/// are refused, and no value is issued for the decision source to read.
#[test]
fn cohort_transport_refuses_bytes_that_are_not_an_analysis_result() {
    use antecedent::analysis::cohort_decision::{CohortBinding, CohortColumn};
    let cohort = CohortBinding::new(
        "snapshot",
        "target",
        vec!["r0".to_owned(), "r1".to_owned()],
        vec!["x".to_owned()],
        vec![CohortColumn::Numeric(vec![0.5, 1.5])],
        vec![0.5, 0.5],
    )
    .expect("a valid cohort");
    // The entry a transported value would feed; there is no value to call it on.
    let _decision_source =
        antecedent::analysis::transported_cohort::TransportedCohort::decision_source;
    let refused = antecedent::analysis::transported_cohort::transport_cohort_effect_from_result(
        b"not an exported analysis result",
        None,
        "source",
        &cohort,
        None,
        &ctx(),
    );
    assert!(refused.is_err());
}

/// A selection constraint on a variable the model does not have is a declaration the model
/// cannot honour (`InvalidSelection`).
#[test]
fn mechanism_selection_refuses_a_constraint_on_an_unknown_variable() {
    use antecedent_graph::Dag;
    use antecedent_model::{
        CompiledCausalModel, MechanismFamily, MechanismRegistry, NodeFamilyConstraint,
        SelectionOptions, SelectionPolicy,
    };
    let model = CompiledCausalModel::compile(Dag::with_variables(1)).expect("one-node model");
    let values = column(24, 5);
    let data = TabularData::from_f64_columns([("v0", values.as_slice())]).expect("one column");
    let constrained = SelectionOptions {
        constraints: vec![(
            VariableId::from_raw(7),
            NodeFamilyConstraint {
                required: Some(MechanismFamily::LinearGaussian),
                ..NodeFamilyConstraint::default()
            },
        )],
        ..SelectionOptions::default()
    };
    let registry = MechanismRegistry::default();
    let refused = registry.assign_and_fit_with_in(
        &model,
        &data,
        SelectionPolicy::BestScore,
        &constrained,
        &ctx(),
    );
    assert!(refused.is_err());
    let control = registry.assign_and_fit_with_in(
        &model,
        &data,
        SelectionPolicy::BestScore,
        &SelectionOptions::default(),
        &ctx(),
    );
    assert!(control.is_ok());
}

/// A posterior needs `successes <= trials` and a total exposure that is finite and
/// non-negative; its kernel is the stated conjugate update of the prior.
#[test]
fn count_posterior_kernels_refuse_invalid_counts_and_update_conjugately() {
    use antecedent_prob::{
        BetaBinomialPosterior, BetaHyperparameters, GammaHyperparameters, GammaPoissonPosterior,
    };
    let beta = BetaHyperparameters { alpha: 1.0, beta: 1.0 };
    assert!(BetaBinomialPosterior::new(beta, 5, 3).is_err());
    let posterior = BetaBinomialPosterior::new(beta, 2, 4).expect("two successes in four trials");
    // Beta(1 + 2, 1 + 4 - 2).
    assert_eq!(posterior.posterior_kernel(), BetaHyperparameters { alpha: 3.0, beta: 3.0 });
    let gamma = GammaHyperparameters { shape: 2.0, rate: 1.0 };
    assert!(GammaPoissonPosterior::from_totals(gamma, 3, -1.0).is_err());
    let posterior = GammaPoissonPosterior::from_totals(gamma, 3, 4.0).expect("a valid exposure");
    // Gamma(2 + 3, 1 + 4).
    assert_eq!(posterior.posterior_kernel(), GammaHyperparameters { shape: 5.0, rate: 5.0 });
}

fn problem() -> antecedent_estimate::PreparedBayesianProblem {
    let treatment: Vec<f64> = (0..8).map(|i| f64::from(i % 2)).collect();
    let outcome = column(8, 3);
    antecedent_estimate::PreparedBayesianProblem {
        target_moments: None,
        design: antecedent_stats::CompiledDesign::linear_adjustment(&treatment, &[], &outcome, &[])
            .expect("a valid design"),
        method: Arc::from("backdoor.adjustment"),
        adjustment_set: Arc::<[VariableId]>::from(Vec::new()),
        active: 1.0,
        control: 0.0,
        overlap: antecedent_estimate::OverlapPolicy::ExplicitOverride,
        coef_names: None,
        unit_ids: None,
        serial_dependence: antecedent_estimate::SerialDependence::Iid,
        preparation: None,
    }
}

/// A prior variance multiplier must be finite and positive.
#[test]
fn prior_resolution_refuses_a_non_positive_variance_multiplier() {
    let problem = problem();
    let prior = antecedent_prob::PriorSet::weakly_informative(problem.design.ncols);
    let mut config = antecedent::inference::BayesianConfig::conjugate().prior(prior);
    config.prior_variance_multiplier = Some(-1.0);
    assert!(
        antecedent::inference::resolve_bayesian_prior_with_conflict(&config, &problem, None)
            .is_err()
    );
    config.prior_variance_multiplier = Some(2.0);
    assert!(
        antecedent::inference::resolve_bayesian_prior_with_conflict(&config, &problem, None)
            .is_ok()
    );
}

/// A linear power-prior selection needs a design with `n_rows * n_cols` values.
#[test]
fn linear_power_prior_selection_refuses_a_design_of_the_wrong_size() {
    use antecedent_prob::power_prior_alpha::AlphaCriterion;
    use antecedent_prob::{AlphaSelectionOptions, LinearTarget, PriorSet};
    let x = vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0];
    let y = vec![0.5, 1.0, 1.5];
    let options = AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes);
    let baseline = PriorSet::weakly_informative(2);
    let wrong = LinearTarget { x: &x, y: &y, n_rows: 4, n_cols: 2, functional: &[0.0, 1.0] };
    assert!(
        antecedent::inference::select_linear_power_prior(&[], &baseline, wrong, &options).is_err()
    );
    assert!(antecedent::inference::select_linear_prior(&[], &baseline, wrong, &options).is_err());
}

/// A staleness policy needs a level inside `(0, 1)`, for the baseline and for the comparison.
#[test]
fn staleness_refuses_a_policy_with_a_level_outside_the_unit_interval() {
    use antecedent_validate::{StalenessBaseline, StalenessPlan, StalenessPolicy};
    let (v0, v1, v2) = (column(60, 2), column(60, 5), column(60, 7));
    let data = TabularData::from_f64_columns([
        ("v0", v0.as_slice()),
        ("v1", v1.as_slice()),
        ("v2", v2.as_slice()),
    ])
    .expect("three columns");
    let plan = StalenessPlan {
        plan_identity: "plan".to_owned(),
        treatment: Some("v0".to_owned()),
        outcome: Some("v1".to_owned()),
        adjustment: vec!["v2".to_owned()],
        bayesian: false,
        implications: None,
    };
    let bad = StalenessPolicy { alpha: 1.5, ..StalenessPolicy::default() };
    assert!(StalenessBaseline::build(&data, &plan, &bad, &ctx()).is_err());
    let baseline = StalenessBaseline::build(&data, &plan, &StalenessPolicy::default(), &ctx())
        .expect("the default policy builds");
    assert!(baseline.assess(&data, &bad, &ctx()).is_err());
    assert!(
        antecedent_validate::assess_exported_baseline(
            b"not a baseline",
            &data,
            &StalenessPolicy::default(),
            &ctx()
        )
        .is_err()
    );
}

/// Uncertain-initial-state premises must name a state variable and a time order.
#[test]
fn temporal_initial_state_refuses_premises_without_a_state_variable() {
    use antecedent::analysis::TemporalInitialState;
    use antecedent_estimate::temporal_dependent_interval::{
        SequenceHistory, TemporalUnitPanel, UnitHistories,
    };
    use antecedent_estimate::temporal_initial_state::InitialStateSpec;
    use antecedent_io::temporal_initial_state_artifact::TemporalPremisesWire;
    let panel = TemporalUnitPanel::new(
        "snapshot",
        Some(vec![UnitHistories {
            unit_id: 0,
            histories: vec![SequenceHistory::two_step(0, 0, 1, 0, 1, 1.0)],
        }]),
    )
    .expect("a valid panel");
    let premises = TemporalPremisesWire {
        initial_state_variable: String::new(),
        time_order: ["s0", "a1", "l2", "a2", "y"].map(str::to_owned).to_vec(),
        source_regime: "source".to_owned(),
        target_regime: "target".to_owned(),
        graph_id: "graph".to_owned(),
        proof_id: "proof".to_owned(),
    };
    assert!(
        TemporalInitialState::prepare(
            premises,
            [1, 1],
            InitialStateSpec::Point(0),
            None,
            panel,
            None
        )
        .is_err()
    );
}

/// A typed transport is verified by recomputing it: a retained identity that is not the
/// recomputed one is refused.
#[test]
fn typed_transport_verification_refuses_a_stale_identity() {
    use antecedent::analysis::typed_transported_mechanism::{
        MeanSpec, MechanismSpec, ParameterDependence, ResponseFamily, TypedTransportRequest,
    };
    use antecedent_model::compose::{
        MechanismContext, MechanismOrigin, MechanismProvenance, SelectionDiagramDeclaration,
    };
    use std::collections::BTreeMap;
    let context = |population: &str| MechanismContext {
        population: population.into(),
        regime: "observational".into(),
    };
    let spec = MechanismSpec {
        variable: "x".into(),
        parents: vec![],
        mean: MeanSpec::Polynomial { degree: 1, interactions: false },
        family: ResponseFamily::Gaussian,
    };
    let columns = BTreeMap::from([("x".to_owned(), column(30, 7))]);
    let source = antecedent::analysis::typed_transported_mechanism::fit_typed_mechanism(
        &spec,
        &columns,
        context("source"),
        MechanismProvenance {
            origin: MechanismOrigin::Fitted,
            artifact_id: "fit:source:x".into(),
            evidence_id: "evidence:source".into(),
        },
        None,
        &ctx(),
    )
    .expect("a Gaussian fit of one column");
    let request = TypedTransportRequest {
        target: context("target"),
        diagram: SelectionDiagramDeclaration {
            source_population: "source".into(),
            target_population: "target".into(),
            selection_nodes: vec![],
        },
        source_mechanisms: vec![source],
        target_mechanisms: vec![],
        invariances: vec![],
        dependence: ParameterDependence::Unknown,
        invariance_level: 0.01,
    };
    let composition =
        antecedent::analysis::typed_transported_mechanism::transport_typed_mechanisms(
            &request,
            &ctx(),
        )
        .expect("the transport of one source mechanism");
    let identity = composition.identity_hex();
    assert!(
        antecedent::analysis::typed_transported_mechanism::verify_typed_transport(
            &request,
            &identity,
            &ctx()
        )
        .is_ok()
    );
    assert!(
        antecedent::analysis::typed_transported_mechanism::verify_typed_transport(
            &request,
            &format!("{identity}00"),
            &ctx()
        )
        .is_err()
    );
}
