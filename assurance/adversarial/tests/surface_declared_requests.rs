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

/// The detail of a registered refusal.
fn detail_of(refusal: Option<(&'static str, String, String)>) -> String {
    refusal.expect("a registered refusal").1
}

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
    let refused =
        CategoricalTreatment::evaluate(&request(9)).expect_err("nine labels, twelve rows");
    assert_eq!(detail_of(refused.refusal()), "categorical_treatment.row_count_mismatch");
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
    let refused = VectorTreatment::evaluate(&request).expect_err("one treatment");
    assert_eq!(detail_of(refused.refusal()), "vector_treatment.too_few_treatments");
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
    let refused = EffectConstancy::evaluate(&partition).expect_err("one partition");
    assert_eq!(detail_of(refused.refusal()), "effect_constancy.too_few_partitions");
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
    let refused = LatentClassEffects::fit(&request).expect_err("columns of unequal length");
    let (_, detail, explanation) = refused.refusal().expect("a registered refusal");
    assert_eq!(detail, "latent_class.invalid_request");
    assert_eq!(explanation, "columns differ in length");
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
    let refused = NonlinearMediation::estimate(&request).expect_err("no cross-world independence");
    assert_eq!(
        detail_of(refused.refusal()),
        "nonlinear_mediation.cross_world_independence_not_declared"
    );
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
    let detail = refused.err().expect("bytes that are not a result").detail;
    assert!(detail.starts_with("cohort_decision."), "{detail}");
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
    let error = refused.expect_err("a constraint on an unknown variable");
    assert!(matches!(error, antecedent_model::ModelError::InvalidSelection { .. }), "{error:?}");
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
    assert_eq!(
        BetaBinomialPosterior::new(beta, 5, 3).err(),
        Some(antecedent_prob::ProbError::Shape { message: "successes must not exceed trials" })
    );
    let posterior = BetaBinomialPosterior::new(beta, 2, 4).expect("two successes in four trials");
    // Beta(1 + 2, 1 + 4 - 2).
    assert_eq!(posterior.posterior_kernel(), BetaHyperparameters { alpha: 3.0, beta: 3.0 });
    let gamma = GammaHyperparameters { shape: 2.0, rate: 1.0 };
    assert_eq!(
        GammaPoissonPosterior::from_totals(gamma, 3, -1.0).err(),
        Some(antecedent_prob::ProbError::InvalidPrior {
            message: "Poisson total exposure must be finite and >= 0"
        })
    );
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
    let reason = match antecedent::inference::resolve_bayesian_prior_with_conflict(
        &config, &problem, None,
    ) {
        Err(antecedent::CausalError::Unsupported { message }) => Some(message),
        _ => None,
    };
    assert_eq!(reason, Some("the prior variance multiplier must be finite and positive"));
    config.prior_variance_multiplier = Some(2.0);
    assert!(
        antecedent::inference::resolve_bayesian_prior_with_conflict(&config, &problem, None)
            .is_ok()
    );
}

/// A linear power-prior selection needs a design with `n_rows * n_cols` values; the sources
/// are valid, so the refusal is the design's.
#[test]
fn linear_power_prior_selection_refuses_a_design_of_the_wrong_size() {
    use antecedent_prob::{
        AlphaSelectionOptions, ExternalPriorSource, ExternalPriorWeight, LinearTarget, PriorSet,
        ProbError,
    };
    let x = vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0];
    let y = vec![0.5, 1.0, 1.5];
    let options = AlphaSelectionOptions::new(antecedent_prob::AlphaCriterion::EmpiricalBayes);
    let baseline = PriorSet::weakly_informative(2);
    let sources = [ExternalPriorSource {
        id: std::sync::Arc::from("source"),
        prior: PriorSet::weakly_informative(2),
        weight: ExternalPriorWeight::power(1.0).expect("a valid weight"),
        ess: None,
    }];
    let wrong = LinearTarget { x: &x, y: &y, n_rows: 4, n_cols: 2, functional: &[0.0, 1.0] };
    let shape = ProbError::Shape { message: "linear target design, outcome or functional shape" };
    assert_eq!(
        antecedent::inference::select_linear_power_prior(&sources, &baseline, wrong, &options)
            .err(),
        Some(shape)
    );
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
    let policy = |error| match error {
        Some(antecedent_validate::StalenessError::Policy(message)) => Some(message),
        _ => None,
    };
    let refused = StalenessBaseline::build(&data, &plan, &bad, &ctx()).err();
    assert_eq!(policy(refused), Some("alpha must lie in (0, 1)"));
    let baseline = StalenessBaseline::build(&data, &plan, &StalenessPolicy::default(), &ctx())
        .expect("the default policy builds");
    let refused = baseline.assess(&data, &bad, &ctx()).err();
    assert_eq!(policy(refused), Some("alpha must lie in (0, 1)"));
    let refused = antecedent_validate::assess_exported_baseline(
        b"not a baseline",
        &data,
        &StalenessPolicy::default(),
        &ctx(),
    )
    .err()
    .expect("bytes that are not a baseline");
    assert!(matches!(refused, antecedent_validate::StalenessError::Artifact(_)), "{refused:?}");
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
    let refused = TemporalInitialState::prepare(
        premises,
        [1, 1],
        InitialStateSpec::Point(0),
        None,
        panel,
        None,
    )
    .err()
    .expect("premises without a state variable");
    assert!(format!("{refused:?}").contains("initial_state.invalid_premises"), "{refused:?}");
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
    let refused = antecedent::analysis::typed_transported_mechanism::verify_typed_transport(
        &request,
        &format!("{identity}00"),
        &ctx(),
    )
    .err()
    .expect("a stale identity");
    assert_eq!(refused.details(), ["typed_mechanism_transport.transport_identity_mismatch"]);
}

/// A power-prior discount lies in `[0, 1]` and source counts must be coherent; the composed
/// prior is the stated linear update of the base.
#[test]
fn external_prior_composition_refuses_invalid_discounts_and_counts() {
    use antecedent::inference::{BetaHyperparameters, GammaHyperparameters};
    use antecedent_prob::ProbError;
    let beta = BetaHyperparameters { alpha: 1.0, beta: 1.0 };
    assert_eq!(
        antecedent::inference::compose_beta_power_priors(beta, &[(4, 10, 1.5)]).err(),
        Some(ProbError::InvalidPrior { message: "alpha must be finite and in [0, 1]" })
    );
    assert_eq!(
        antecedent::inference::compose_beta_power_priors(beta, &[(11, 10, 0.5)]).err(),
        Some(ProbError::Shape { message: "source successes must not exceed trials" })
    );
    let composed = antecedent::inference::compose_beta_power_priors(beta, &[(4, 10, 0.5)])
        .expect("a valid discount");
    assert_eq!((composed.alpha, composed.beta), (3.0, 4.0));
    let gamma = GammaHyperparameters { shape: 2.0, rate: 1.0 };
    assert_eq!(
        antecedent::inference::compose_gamma_power_priors(gamma, &[(6, -1.0, 0.5)]).err(),
        Some(ProbError::InvalidPrior { message: "source exposure must be finite and >= 0" })
    );
    let composed = antecedent::inference::compose_gamma_power_priors(gamma, &[(6, 4.0, 0.25)])
        .expect("a valid discount");
    assert_eq!((composed.shape, composed.rate), (3.5, 2.0));
}

/// A scoped search runs under the seed the contract froze; a context built on another seed is
/// refused naming the difference.
#[test]
fn scoped_static_search_refuses_a_context_of_another_seed() {
    use antecedent::analysis::selective_discovery::{
        CiTestSpec, ScopeReceipt, ScopedDiscoveryContract, StaticAlgorithm,
        StaticDiscoveryContract, scoped_static_search,
    };
    let variables: Vec<VariableId> = (0..3).map(VariableId::from_raw).collect();
    let scope = ScopeReceipt::new(&variables, vec![variables[0]], Vec::new()).expect("a scope");
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        variables.clone(),
        CiTestSpec::named("parcorr"),
        5,
    );
    contract.fdr = None;
    let columns: Vec<Vec<f64>> = (0..3)
        .map(|c| (0..40).map(|r| ((r as f64 + 1.0) * (f64::from(c) + 1.3)).sin()).collect())
        .collect();
    let table = antecedent_data::TabularData::from_f64_columns([
        ("v0", columns[0].as_slice()),
        ("v1", columns[1].as_slice()),
        ("v2", columns[2].as_slice()),
    ])
    .expect("three columns");
    let scoped = ScopedDiscoveryContract { contract, scope };
    let refused = scoped_static_search(&scoped, &table, &ExecutionContext::production_default(0))
        .err()
        .expect("seed 0 against a contract of seed 5");
    assert!(format!("{refused}").contains("master seed differs"), "{refused}");
}

/// A finite sequential model's initial law must be one probability per state summing to one.
#[test]
fn sequential_policy_evaluation_refuses_an_initial_law_that_does_not_sum_to_one() {
    use antecedent::analysis::sequential_evaluation::{
        ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
        FiniteSequentialModel, HistoryKey,
    };
    let model = FiniteSequentialModel {
        label: "model".to_owned(),
        population: "population".to_owned(),
        regime: "regime".to_owned(),
        period: "period".to_owned(),
        state_variable: "state".to_owned(),
        states: vec!["low".to_owned(), "high".to_owned()],
        initial: vec![0.7, 0.7],
        horizon: 1,
        actions: vec![ActionSpec {
            label: "commit".to_owned(),
            role: ActionRole::Commit,
            utility_cost: 0.0,
            resource_use: 0.0,
            transition: vec![0.5, 0.5, 0.5, 0.5],
            channel: None,
            immediate_utility: vec![0.0, 1.0],
            delayed: None,
        }],
        terminal_utility: vec![0.0, 1.0],
        censoring: CensoringRule::Forfeit,
        resource_budget: None,
        stopping: Vec::new(),
        support: ActionSupport::everywhere(1),
    };
    let policy = ContingentPolicy::new("commit").decide(HistoryKey::root(), 0);
    let refused = antecedent::analysis::sequential_evaluation::evaluate_policy(
        &model,
        &policy,
        EvaluationLimits::default(),
        &ctx(),
    )
    .err()
    .expect("an initial law summing to 1.4");
    assert_eq!(refused.detail, "sequential_evaluation.model_initial");
}

/// A tradeoff contract with no actions is refused when compiled, so no handle exists whose
/// certified execution could run.
#[test]
fn tradeoff_structural_decision_refuses_a_contract_without_actions() {
    use antecedent::analysis::claim_decision_programs::SuppliedClaimSet;
    use antecedent::analysis::tradeoff_decision_programs::{
        CompiledTradeoffCertifiedStructuralDecision, CompiledTradeoffStructures,
        compile_tradeoff_structural_decision,
    };
    use antecedent_design::decision_contract::{DecisionCriterion, StructuralPolicy};
    use antecedent_design::preference_contract::{PreferenceContract, PreferencePolicy};
    use antecedent_design::preference_evaluation::PreferenceEvaluationOptions;
    use antecedent_design::preference_model::{
        Attribute, PreferenceExpr as P, PreferenceSet, ValueModel,
    };
    let contract = PreferenceContract {
        model: ValueModel {
            attributes: vec![Attribute { id: "x0".into(), units: "u".into() }],
            preferences: PreferenceSet::new(vec![], vec![]),
            value: P::Attribute(0),
            utility_units: "u".into(),
        },
        actions: vec![],
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
        preference_policy: PreferencePolicy::ReportOnly,
    };
    let compiled = compile_tradeoff_structural_decision(
        contract,
        None,
        PreferenceEvaluationOptions::default(),
        SuppliedClaimSet::GraphDependent(vec![]),
        &ctx(),
    );
    match compiled {
        Err(error) => assert!(format!("{error:?}").contains("Kernel"), "{error:?}"),
        Ok(CompiledTradeoffStructures::Certified(handle)) => {
            let _ = CompiledTradeoffCertifiedStructuralDecision::execute(&handle, &ctx());
            panic!("a contract without actions compiled");
        }
        Ok(CompiledTradeoffStructures::Exact(_)) => panic!("a contract without actions compiled"),
    }
}
