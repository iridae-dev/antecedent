//! Exercise the facade's compiled entry points through the same bounded input
//! constructors in libFuzzer and the deterministic adversarial campaign.
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(not(test), no_main)]

use antecedent::analysis::adaptive_arrival_adapter::{AlignedArms, aligned_arrival_posterior};
use antecedent::analysis::adaptive_choice_arrival::{
    AdaptiveChoicePlan, ChoiceGridPrior, ChoiceProfile, ChoiceSelectionKind, ChoiceSelectionRule,
    ChoiceStopping, adaptive_choice_posterior,
};
use antecedent::analysis::adaptive_participant_procedure::ParticipantProcedure;
use antecedent::analysis::recalc_bayesian::PosteriorSummarySpec;
use antecedent::analysis::recalc_joint_bayesian::{JointBayesianRequest, JointBayesianSession};
use antecedent::analysis::recalc_receipt::UtilitySpec;
use antecedent::analysis::recalc_update::{
    UpdateGlmFamily, UpdateModel, UpdateObservations, UpdateRequest, UpdateSession, UpdateStep,
    execute_update_with_receipt,
};
use antecedent::analysis::rpcmci_portable::LearnedRpcmciRequest;
use antecedent::analysis::sample_split_analysis::SplitRule;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    TransportQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::selective::{CiTestSpec, StaticAlgorithm, StaticDiscoveryContract};
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointPriors, JointTransportModel, JointTransportOptions,
    PriorProvenance, SourceData, SourceDependence, SourceSharing, TargetData, TransportGraphClass,
    VaryingBlock,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_stats::adaptive_inference::{
    AnytimeSettings, ArmPrior, BetaPrior, BorrowingPlan, DecisionRules, ParticipantDeclaration,
    ParticipantSpec,
};

fn participant(malformed: bool, seed: u64) {
    let declaration = ParticipantDeclaration {
        arms: 2,
        responses: Some(3),
        correlation: Some(0.25),
        correlation_prior: None,
        borrowing: Some(BorrowingPlan {
            arms: vec![ArmPrior::without_history(BetaPrior::UNIFORM); 2],
        }),
        enrolment: Some(vec![12; 3]),
        lag_looks: 0,
        min_exploration: Some(0.15),
        decisions: Some(DecisionRules {
            loss_threshold: 1e-12,
            futility: None,
            participant_cap: None,
        }),
        anytime: Some(AnytimeSettings { alpha: 0.05, tuning_samples: 30.0 }),
    };
    let procedure = ParticipantProcedure::declare(declaration).expect("complete declaration");
    let means = if malformed { &[0.4][..] } else { &[0.4, 0.6][..] };
    let observed = procedure.run(means, None, seed, &ExecutionContext::production(seed, 1));
    if malformed {
        assert!(observed.is_err(), "truth must name every arm");
    } else {
        assert!(observed.expect("bounded valid run").run.complete);
    }
}

fn choice_plan(looks: Vec<u32>, leader_margin: Option<f64>) -> AdaptiveChoicePlan {
    let quantity = |profile: &str| {
        ScientificQuantityWire::from(&ScientificQuantity {
            variable_id: "choice_weight".into(),
            variable_name: "choice_weight".into(),
            role: QuantityRole::Outcome,
            units: "probability".into(),
            population_id: "respondents".into(),
            regime_id: format!("profile:{profile}"),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        })
    };
    AdaptiveChoicePlan {
        label: "pricing".into(),
        population: "respondents".into(),
        participant_namespace: "responses".into(),
        attributes: vec!["price".into()],
        profiles: vec![
            ChoiceProfile { id: "a".into(), levels: vec!["low".into()] },
            ChoiceProfile { id: "b".into(), levels: vec!["high".into()] },
        ],
        tasks: vec![vec![0, 1]],
        tasks_per_participant: 1,
        selection: ChoiceSelectionRule { kind: ChoiceSelectionKind::Balanced, exploration: 0.0 },
        stopping: ChoiceStopping { looks, leader_margin },
        prior: ChoiceGridPrior { resolution: 4, concentration: vec![1.0, 1.0] },
        quantities: vec![quantity("a"), quantity("b")],
    }
}

fn adaptive_choice_log(malformed: bool, seed: u64) {
    let plan = choice_plan(vec![2], None);
    // The malformed log presents a task the declaration never offered.
    let task = if malformed { 7 } else { 0 };
    let chosen = u32::from(seed & 1 == 1);
    let log = format!(
        r#"{{"participants":["p0","p1"],"rows":[{{"participant":"p0","position":0,"task":{task},"chosen":0}},{{"participant":"p1","position":0,"task":0,"chosen":{chosen}}}]}}"#
    );
    let bytes = log.into_bytes();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let result =
        adaptive_choice_posterior(&bytes, &retained, &plan, &ExecutionContext::production(seed, 1));
    if malformed {
        let refused = result.err().expect("an inadmissible task must be refused");
        assert_eq!(
            refused.detail(),
            antecedent_core::reason_details::adaptive_choice::INADMISSIBLE_TASK
        );
    } else {
        let posterior = result.expect("a rule-following log authenticates");
        assert!((posterior.weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
}

/// A stopping rule that fires at the first look makes a second participant a late stop; the
/// same log is honoured when the rule has a margin the first response cannot reach.
fn adaptive_choice_late_stop(late: bool, seed: u64) {
    let margin = if late { 0.1 } else { 0.9 };
    let plan = choice_plan(vec![1, 2], Some(margin));
    let log = r#"{"participants":["p0","p1"],"rows":[{"participant":"p0","position":0,"task":0,"chosen":0},{"participant":"p1","position":0,"task":0,"chosen":0}]}"#;
    let bytes = log.as_bytes();
    let retained = RetainedArtifactIdentity::of_bytes(bytes);
    let result =
        adaptive_choice_posterior(bytes, &retained, &plan, &ExecutionContext::production(seed, 1));
    if late {
        let refused = result.err().expect("enrolment past the stopping look must be refused");
        assert_eq!(refused.detail(), antecedent_core::reason_details::adaptive_choice::LATE_STOP);
    } else {
        let posterior = result.expect("the cap is reached without the rule firing");
        assert_eq!(posterior.participants, 2);
    }
}

fn aligned_arms(malformed: bool, seed: u64) {
    let spec = ParticipantSpec::new(ParticipantDeclaration {
        arms: 2,
        responses: Some(2),
        correlation: Some(0.0),
        correlation_prior: None,
        borrowing: Some(BorrowingPlan::uniform(2, BetaPrior::UNIFORM)),
        enrolment: Some(vec![2, 2]),
        lag_looks: 0,
        min_exploration: Some(0.1),
        decisions: Some(DecisionRules {
            loss_threshold: 1e-12,
            futility: None,
            participant_cap: None,
        }),
        anytime: Some(AnytimeSettings { alpha: 0.05, tuning_samples: 100.0 }),
    })
    .expect("complete declaration");
    // A participant cannot succeed more often than the responses it gave.
    let top = if malformed { 3 } else { 2 };
    let outcomes = [(0, 1), (0, 2), (1, top), (1, 1)];
    let arms = AlignedArms {
        active: 1,
        control: 0,
        coordinates: 3,
        with_arm_rates: true,
        with_contrast: true,
    };
    let result =
        aligned_arrival_posterior(&spec, &outcomes, arms, &ExecutionContext::production(seed, 1));
    assert_eq!(result.is_err(), malformed);
}

fn learned_regimes(malformed: bool, seed: u64) {
    let x = (0_u32..48).map(|row| f64::from((row * 17) % 31)).collect::<Vec<_>>();
    let y = x.iter().enumerate().map(|(row, x)| if row < 24 { *x } else { -*x }).collect();
    let request = LearnedRpcmciRequest {
        names: vec!["x".into(), "y".into()],
        columns: vec![x, y],
        interval_ns: if malformed { 0 } else { 1 },
        count: 2,
        select_count: false,
        starts: 1,
        max_iterations: 3,
        switch_penalty: 2.0,
        min_regime_len: Some(8),
        max_lag: 1,
        alpha: 0.05,
        fdr: false,
        max_cond_size: 1,
    };
    let result = request.run(&ExecutionContext::production(seed, 1));
    if malformed {
        assert!(result.is_err(), "a regular sample interval must be positive");
    } else {
        let result = result.expect("the bounded regular panel is admissible");
        assert_eq!(result.report().assignments.len(), 48);
    }
}

fn split_discovery(malformed: bool, seed: u64) {
    let x = (0_u32..64).map(|row| f64::from((row * 17) % 31)).collect::<Vec<_>>();
    let y = x
        .iter()
        .zip(0_u32..)
        .map(|(x, row)| 0.4 * x + f64::from((row * 31 + 1) % 23))
        .collect::<Vec<_>>();
    let table = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())])
        .expect("complete table");
    let contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        (0..2).map(VariableId::from_raw).collect(),
        CiTestSpec::named("parcorr"),
        seed,
    );
    let rule = SplitRule::SeededPermutation {
        seed,
        discovery_fraction: if malformed { 1.0 } else { 0.5 },
    };
    let result = antecedent::analysis::sample_split_analysis::discover_on_split(
        &contract,
        &table,
        rule,
        &ExecutionContext::production(seed, 1),
    );
    assert_eq!(result.is_err(), malformed);
}

fn joint_recalculation(malformed: bool, seed: u64) {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(vec![0.0, 1.0].into()),
            ),
        }),
        "source",
        "target",
        vec![VariableId::from_raw(0)],
    );
    let sources = ["a", "b"]
        .into_iter()
        .map(|id| {
            let treatment = (0..32).map(|row| row % 2 == 1).collect::<Vec<_>>();
            let outcome =
                treatment.iter().map(|treated| if *treated { 3.0 } else { 1.0 }).collect();
            SourceData {
                id: id.into(),
                identity: DataIdentity {
                    snapshot_digest: format!("snapshot-{id}"),
                    datum_ids: (0..32).map(|row| format!("{id}-{row}")).collect(),
                },
                treatment,
                outcome,
                covariates: vec![],
                noise_variance: if malformed { 0.0 } else { 1.0 },
            }
        })
        .collect();
    let request = JointBayesianRequest {
        diagram: SelectionDiagram::try_new(graph, vec![]).unwrap(),
        query,
        model: JointTransportModel {
            graph: TransportGraphClass::FixedDag,
            features: vec![],
            varying: VaryingBlock::Intercept,
            sharing: SourceSharing::SharedVaryingBlock,
            dependence: SourceDependence::IndependentSamples,
            priors: JointPriors {
                invariant: GaussianPrior::isotropic(1, 0.0, 100.0, PriorProvenance::Declared),
                varying: GaussianPrior::isotropic(1, 0.0, 4.0, PriorProvenance::Declared),
            },
            max_unsupported_mass: 0.0,
            conflict_z_threshold: 3.0,
        },
        sources,
        target: TargetData {
            identity: DataIdentity {
                snapshot_digest: "target".into(),
                datum_ids: (0..16).map(|row| format!("target-{row}")).collect(),
            },
            rows: 16,
            covariates: vec![],
        },
        options: JointTransportOptions { draws: 32, seed },
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    };
    let result = antecedent::analysis::recalc_joint_bayesian::execute_joint_bayesian_with_receipt(
        &mut JointBayesianSession::new(),
        &request,
        &ExecutionContext::production(seed, 1),
    );
    assert_eq!(result.is_err(), malformed);
}

fn update_request(step: UpdateStep, ids: Vec<u64>, values: Vec<f64>, tau: f64) -> UpdateRequest {
    let groups = ids.iter().map(|id| if id % 2 == 0 { "a" } else { "b" }.to_owned()).collect();
    UpdateRequest {
        model: UpdateModel::HierarchicalNormal {
            within_variance: 1.0,
            grand_mean_prior: None,
            tau_support: vec![tau],
            tau_probabilities: vec![1.0],
            target: None,
        },
        lineage: "cohort".into(),
        step,
        observations: UpdateObservations::Grouped { ids, groups, values },
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

fn glm_update_request(step: UpdateStep, ids: Vec<u64>, outcomes: Vec<f64>) -> UpdateRequest {
    let design = ids
        .iter()
        .map(|id| vec![1.0, f64::from(u32::try_from(*id).unwrap_or(0)) * 0.3 - 0.6])
        .collect();
    UpdateRequest {
        model: UpdateModel::ReweightedGlm {
            family: UpdateGlmFamily::Logistic,
            prior_mean: vec![0.0, 0.0],
            prior_variance: vec![4.0, 4.0],
            n_draws: 500,
            min_ess_fraction: 0.01,
            target: 1,
        },
        lineage: "trial".into(),
        step,
        observations: UpdateObservations::Glm { ids, design, outcomes },
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

/// A reweighted regression state refuses an outcome outside the likelihood's support and a
/// reused identity, and keeps its observations.
fn retained_glm_update(malformed: bool, seed: u64) {
    let context = ExecutionContext::production(seed, 1);
    let mut session = UpdateSession::new();
    let start = glm_update_request(
        UpdateStep::Start,
        vec![0, 1, 2, 3, 4, 5],
        vec![0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
    );
    execute_update_with_receipt(&mut session, &start, &context).expect("a valid start");
    let outcome = if malformed { 2.0 } else { 1.0 };
    let append = glm_update_request(UpdateStep::Append, vec![6], vec![outcome]);
    let result = execute_update_with_receipt(&mut session, &append, &context);
    assert_eq!(result.is_err(), malformed);
    if malformed {
        assert_eq!(session.observation_ids().expect("the state is kept"), vec![0, 1, 2, 3, 4, 5]);
        let reused = glm_update_request(UpdateStep::Append, vec![5], vec![1.0]);
        assert!(execute_update_with_receipt(&mut session, &reused, &context).is_err());
    }
}

fn retained_update(malformed: bool, seed: u64) {
    retained_glm_update(malformed, seed);
    let context = ExecutionContext::production(seed, 1);
    let mut session = UpdateSession::new();
    let start = update_request(UpdateStep::Start, vec![0, 1], vec![2.0, 0.0], 1.0);
    execute_update_with_receipt(&mut session, &start, &context).expect("a valid start");
    // A reused identity (malformed) or a new one (well formed) on an append.
    let id = if malformed { 1 } else { 2 };
    let append = update_request(UpdateStep::Append, vec![id], vec![4.0], 1.0);
    let result = execute_update_with_receipt(&mut session, &append, &context);
    assert_eq!(result.is_err(), malformed);
    if malformed {
        assert_eq!(session.observation_ids().expect("the state is kept"), vec![0, 1]);
    }
}

#[cfg(test)]
#[test]
fn compiled_participant_run_rejects_missing_arm_truth() {
    participant(false, 33);
    participant(true, 33);
}

#[cfg(test)]
#[test]
fn compiled_regime_discovery_refuses_zero_sample_interval() {
    learned_regimes(false, 27);
    learned_regimes(true, 27);
}

#[cfg(test)]
#[test]
fn compiled_sample_split_refuses_an_empty_analysis_partition() {
    split_discovery(false, 73);
    split_discovery(true, 73);
}

#[cfg(test)]
#[test]
fn compiled_joint_recalculation_refuses_zero_noise_variance() {
    joint_recalculation(false, 19);
    joint_recalculation(true, 19);
}

#[cfg(test)]
#[test]
fn compiled_retained_update_refuses_a_reused_observation_identity() {
    retained_update(false, 23);
    retained_update(true, 23);
}

fn cpdag_completions(cancel: bool, seed: u64) {
    use std::sync::Arc;

    use antecedent::{CpdagEvaluation, PreparedCpdagCompletionScenarios, StudyBuilder};
    use antecedent_core::{
        DistributionAvailability, EvidenceCatalog, EvidenceKind, EvidenceRegime, ExecutionContext,
        RegimeId, RegimeKind, SearchLimits, Value, VariableDomain, VariableId,
    };
    use antecedent_expr::{
        Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
        LawTolerance,
    };
    use antecedent_graph::{Cpdag, DenseNodeId};
    use antecedent_identify::ClassicalTransportQuery;
    use antecedent_identify::sid::cpdag_completion::{CpdagCompletionInput, CpdagEvidence};
    use antecedent_identify::sid::scenarios::ScenarioCoordinate;

    let v = VariableId::from_raw;
    let p = |one: bool, p_one: f64| if one { p_one } else { 1.0 - p_one };
    let joint = |a: usize, b: usize, c: usize| {
        p(a == 1, 0.4) * p(b == 1, [0.2, 0.7][a]) * p(c == 1, [0.1, 0.8][b])
    };
    let mut table = [0.0; 8];
    for a in 0..2 {
        for b in 0..2 {
            for c in 0..2 {
                table[a * 4 + b * 2 + c] = joint(a, b, c);
            }
        }
    }
    let axis = |variable: u32| DiscreteAxis {
        variable: v(variable),
        values: Arc::from([Value::f64(0.0), Value::f64(1.0)]),
    };
    let law = ExactDiscreteLaw::try_new(
        "target",
        RegimeId::from_raw(0),
        [],
        [axis(0), axis(1), axis(2)],
        table,
        "target",
        LawTolerance::default(),
    )
    .unwrap();
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Observational,
        EvidenceKind::Available,
        Vec::<VariableId>::new(),
        [],
        [0, 1, 2].map(v).to_vec(),
        "target",
        DistributionAvailability::Joint,
    )
    .unwrap();
    let ctx = ExecutionContext::production(seed, 1);
    let mut graph = Cpdag::with_variables(3);
    graph.insert_undirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_undirected(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    let coordinates = (0..3)
        .map(|i| ScenarioCoordinate {
            variable: v(i),
            name: Arc::from(format!("v{i}")),
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect::<Arc<_>>();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(2)]),
        treatments: Arc::from([v(1)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let evidence = CpdagEvidence::Shared {
        evidence_identity: Arc::from("target-law"),
        catalog: EvidenceCatalog::try_new([], vec![regime], [], None).unwrap(),
    };
    let prepared: PreparedCpdagCompletionScenarios = StudyBuilder::cpdag_completion_scenarios(
        CpdagCompletionInput::new(graph),
        coordinates,
        query,
        evidence,
        SearchLimits { operations: 100_000, depth: 256 },
        CpdagEvaluation {
            data: ExactTransportData::try_new(vec![law], 1000).unwrap(),
            request: Assignment::from_pairs([(v(1), Value::f64(1.0))]),
            limits: ExactEvaluationLimits::default(),
        },
        &ctx,
    )
    .unwrap();
    if cancel {
        ctx.cancellation.cancel();
    }
    let result = prepared.estimate(&ctx);
    if cancel {
        assert!(matches!(
            result,
            Err(antecedent_io_core::IoError::Refused { code: "transport_budget_cancel", .. })
        ));
    } else {
        let report = result.unwrap();
        assert!(report.receipt.is_none());
        let mean = &report.report.unwrap().envelope.unwrap().means[0];
        assert!((0.0..=1.0).contains(&mean.lower));
        assert!((mean.lower..=1.0).contains(&mean.upper));
    }
}

fn compiled_bundle(cancel: bool, seed: u64) {
    use antecedent::analysis::composition::{
        BundleBuilder, CompiledChainBundleRecomputation, NodeKind,
        compile_chain_bundle_recomputation,
    };
    use antecedent::analysis::propagation_chain::{PropagationChain, compile_propagation_chain};
    use antecedent_contract::propagation_chain::{
        ChainReading, LawMeaning, StageKind, TableConstruction,
    };
    use antecedent_io::propagation_chain_record::{
        ChainCoefficientWire, ChainOpWire, ChainSourceWire, ChainStageWire,
    };

    let ctx = ExecutionContext::production(seed, 1);
    let draft = PropagationChain::draft(
        TableConstruction::JointDraws,
        ChainReading::Spread,
        "output",
        vec![ChainSourceWire::draws(
            "source",
            LawMeaning::Sampling,
            "aligned-bundle",
            &[1.0, 2.0, 3.0],
        )],
        vec![ChainStageWire::new(
            "output",
            StageKind::DerivedQuantity,
            &["source"],
            ChainOpWire::affine(
                ChainCoefficientWire::fixed(1.0 + f64::from((seed % 16) as u8) / 8.0),
                ChainCoefficientWire::fixed(0.0),
            ),
        )],
    );
    let chain = compile_propagation_chain(draft, &ctx).unwrap();
    let sealed = chain.execute(&ctx).unwrap();
    let mut builder = BundleBuilder::new();
    builder
        .add_artifact(Some("terminal"), NodeKind::PropagationChain, &sealed.export().unwrap())
        .unwrap();
    let bundle = builder.build().unwrap();
    let plan: CompiledChainBundleRecomputation =
        compile_chain_bundle_recomputation(bundle, "terminal", &chain).unwrap();
    if cancel {
        ctx.cancellation.cancel();
    }
    let result = plan.execute(&ctx);
    if cancel {
        assert!(result.is_err(), "a cancelled compiler cannot certify a live replay");
    } else {
        let receipt = result.unwrap();
        assert_eq!(receipt.dependencies.len(), 1);
        assert_eq!(receipt.terminal_identity, sealed.identity());
    }
}

fn transported_mechanism(malformed: bool, seed: u64) {
    use antecedent::analysis::transported_mechanism::MechanismTransportDeclaration;
    use antecedent::{
        DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismRefit,
        MechanismSource, PreparedMechanismComposition, StudyBuilder,
    };
    use antecedent_contract::{
        MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
    };
    use antecedent_model::compose::{ContrastArm, Domain, MeanContrast};

    let quantity = |variable: &str, role| ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role,
        units: "u".into(),
        population_id: "source".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    };
    let x = quantity("x", QuantityRole::Treatment);
    let y = quantity("y", QuantityRole::Outcome);
    let make = |output: ScientificQuantity, parent: Option<ScientificQuantity>| {
        let id = output.variable_id.to_string();
        let names = parent.iter().map(|p| p.variable_id.to_string()).collect::<Vec<_>>();
        let coefficient = 1.0 + f64::from((seed % 16) as u8) / 8.0;
        MechanismInput {
            declaration: MechanismDeclaration {
                output,
                parents: parent.into_iter().collect(),
                conditioning_variable_ids: names.clone(),
                origin: MechanismOriginKind::Fitted,
                artifact_id: format!("fit:{id}"),
                evidence_id: format!("data:{id}"),
                latent_causes: Vec::new(),
            },
            source: MechanismSource::FittedLinear {
                intercept: 0.0,
                sigma: 1.0,
                coefficients: names.iter().map(|p| (p.clone(), coefficient)).collect(),
            },
            output_support: Domain::Real,
            parent_domains: names.into_iter().map(|p| (p, Domain::Real)).collect(),
            uncertainty: None,
            latent_loadings: Vec::new(),
        }
    };
    let ctx = ExecutionContext::production(seed, 1);
    let source: PreparedMechanismComposition = StudyBuilder::mechanism_composition(
        MechanismCompositionRequest {
            target_population_id: "source".into(),
            target_regime_id: "observational".into(),
            mechanisms: vec![make(x.clone(), None), make(y, Some(x))],
            edges: vec![("x".into(), "y".into())],
            admissions: Vec::new(),
            dependence: DependenceInput::Unknown,
            admit_declared_mechanisms: false,
        },
        &ctx,
    )
    .unwrap();
    let bad_refit = MechanismRefit {
        variable_id: "unknown".into(),
        source: MechanismSource::FittedLinear { intercept: 0.0, sigma: 1.0, coefficients: vec![] },
        artifact_id: "fit:unknown".into(),
        evidence_id: "data:unknown".into(),
        uncertainty: None,
    };
    let declaration = MechanismTransportDeclaration {
        target_population_id: "target".into(),
        target_regime_id: "observational".into(),
        selection_nodes: vec![],
        target_refits: if malformed { vec![bad_refit] } else { vec![] },
        invariances: vec![],
        dependence: DependenceInput::Unknown,
    };
    let result = source.transport_compiled(&declaration, &ctx);
    if malformed {
        assert!(result.is_err(), "a target refit must name a source mechanism");
    } else {
        let contrast = MeanContrast {
            outcome: "y".into(),
            arms: vec![
                ContrastArm { weight: 1.0, interventions: vec![("x".into(), 1.0)] },
                ContrastArm { weight: -1.0, interventions: vec![("x".into(), 0.0)] },
            ],
        };
        let observed = result.unwrap().mean_contrast(&contrast).unwrap();
        assert!((observed - (1.0 + f64::from((seed % 16) as u8) / 8.0)).abs() < 1e-12);
    }
}

#[cfg(test)]
#[test]
fn compiled_cpdag_evaluation_stops_on_cancellation() {
    cpdag_completions(false, 30);
    cpdag_completions(true, 30);
}

#[cfg(test)]
#[test]
fn compiled_bundle_replay_refuses_a_cancelled_context() {
    compiled_bundle(false, 23);
    compiled_bundle(true, 23);
}

#[cfg(test)]
#[test]
fn compiled_mechanism_transport_refuses_an_unknown_target_refit() {
    transported_mechanism(false, 36);
    transported_mechanism(true, 36);
}

fn measured_structure(malformed: bool, seed: u64) {
    use antecedent::estimate::measurement::{
        ExposureErrorDeclaration, ExposureMeasurement, RatePair,
    };
    use antecedent::measured_exposure::{
        MeasuredColumns, MeasuredExposureRequest, PreparedMeasuredExposure,
    };
    use antecedent::{DiscoverySpec, StudyBuilder};

    let recorded = (0_u32..48).map(|row| row % 2 == 1).collect::<Vec<_>>();
    let x = recorded.iter().copied().map(u8::from).map(f64::from).collect::<Vec<_>>();
    let z = (0_u32..48).map(|row| f64::from((row * 11) % 29) / 10.0).collect::<Vec<_>>();
    let y = x.iter().zip(&z).map(|(x, z)| 1.0 + 0.5 * x + 0.2 * z).collect::<Vec<_>>();
    let declaration = ExposureMeasurement::Misclassified {
        recorded,
        error: ExposureErrorDeclaration::Shared(RatePair::validated(54, 6, 54, 6).unwrap()),
        min_youden: 0.1,
    };
    let ctx = ExecutionContext::production(seed, 1);
    let columns =
        MeasuredColumns::new(vec!["z".into(), "x".into(), "y".into()], vec![z, x, y]).unwrap();
    let prepared: PreparedMeasuredExposure = StudyBuilder::measured_exposure(
        &declaration,
        columns,
        MeasuredExposureRequest {
            exposure: "x".into(),
            outcome: "y".into(),
            covariates: vec!["z".into()],
            draws: 2,
            seed,
        },
        &ctx,
    )
    .unwrap();
    let columns = [0, 1, if malformed { u32::MAX } else { 2 }].map(VariableId::from_raw);
    let posterior = prepared.structure_posterior(
        &DiscoverySpec::exact_dag_posterior(Default::default()),
        &columns,
        &ctx,
    );
    if malformed {
        assert!(posterior.is_err(), "a posterior needs declared coordinates");
    } else {
        let weights = posterior.unwrap().posterior().weights().iter().sum::<f64>();
        assert!((weights - 1.0).abs() < 1e-9);
    }
}

#[cfg(test)]
#[test]
fn compiled_measured_structure_refuses_an_unknown_coordinate() {
    measured_structure(false, 67);
    measured_structure(true, 67);
}

mod statistical {
    use std::{collections::BTreeMap, sync::Arc};

    use antecedent::analysis::StatisticalPreparedState;
    use antecedent::{PreparedStudy, StudyBuilder};
    use antecedent_core::{
        DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
        EvidenceRegime, ExecutionContext, RegimeBinding, RegimeId, RegimeKind, SamplingDesign,
        TargetSampling, Value, VariableCoordinate, VariableDomain, VariableId,
    };
    use antecedent_estimate::{EmpiricalTableOptions, RegimeSample, StatisticalTransportInput};
    use antecedent_expr::{Assignment, ExactEvaluationLimits};
    use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
    use antecedent_identify::{ClassicalTransportQuery, SidLimits};

    fn v(i: u32) -> VariableId {
        VariableId::from_raw(i)
    }

    fn sample(snapshot: &str, counts: [usize; 4]) -> RegimeSample {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for (xv, yv, n) in [
            (0.0, 0.0, counts[0]),
            (0.0, 1.0, counts[1]),
            (1.0, 0.0, counts[2]),
            (1.0, 1.0, counts[3]),
        ] {
            x.extend(std::iter::repeat_n(Some(xv), n));
            y.extend(std::iter::repeat_n(Some(yv), n));
        }
        RegimeSample {
            population: Arc::from("target"),
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from(snapshot),
            interventions: Arc::from([]),
            columns: BTreeMap::from([(v(0), x), (v(1), y)]),
        }
    }

    fn prepared(
        snapshot: &str,
        counts: [usize; 4],
        dependence: DependenceGroup,
        options: EmpiricalTableOptions,
    ) -> PreparedStudy<StatisticalPreparedState> {
        let mut graph = Admg::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [v(1)]).unwrap();
        let query = ClassicalTransportQuery {
            outcomes: Arc::from([v(1)]),
            treatments: Arc::from([v(0)]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        };
        let ctx = ExecutionContext::for_tests(7);
        let antecedent_identify::ClassicalTransportResult::Identified(proof) =
            antecedent_identify::identify_classical_transport(
                &diagram,
                &query,
                SidLimits::default(),
                &ctx,
            )
            .unwrap()
        else {
            panic!("identified");
        };
        let catalog = EvidenceCatalog::try_new(
            [Environment::try_new(
                "target",
                [
                    VariableCoordinate {
                        variable: v(0),
                        domain: VariableDomain::Binary,
                        unit: None,
                    },
                    VariableCoordinate {
                        variable: v(1),
                        domain: VariableDomain::Binary,
                        unit: None,
                    },
                ],
                [],
            )
            .unwrap()],
            [EvidenceRegime::try_new(
                RegimeId::from_raw(0),
                RegimeKind::Observational,
                EvidenceKind::Available,
                [],
                [],
                [v(0), v(1)],
                "target",
                DistributionAvailability::Joint,
            )
            .unwrap()],
            [RegimeBinding {
                dataset_identity: None,
                regime: RegimeId::from_raw(0),
                snapshot_identity: Arc::from(snapshot),
                schema_names: Arc::from([]),
                sampling: SamplingDesign::Independent,
                weights: None,
                dependence,
            }],
            Some(TargetSampling::RepresentativeSample),
        )
        .unwrap();
        StudyBuilder::statistical_transport(
            diagram,
            proof.bind_catalog(&catalog).unwrap(),
            StatisticalTransportInput {
                supplied: Vec::new(),
                samples: vec![sample(snapshot, counts)],
            },
            Assignment::from_pairs([(v(0), Value::Int64(1))]),
            ExactEvaluationLimits::default(),
            options,
            &ctx,
        )
        .unwrap()
    }

    pub(super) fn estimate_statistical_retained(cancel: bool, seed: u64) {
        let prepared = prepared(
            "audited-entry",
            [9, 3, 3, 9 + (seed % 7) as usize],
            DependenceGroup::IndependentStudies,
            EmpiricalTableOptions { bootstrap_replicates: 0, ..EmpiricalTableOptions::default() },
        );
        let ctx = ExecutionContext::production(seed, 1);
        if cancel {
            ctx.cancellation.cancel();
        }
        let result = prepared.estimate_retained(&ctx);
        assert_eq!(result.is_err(), cancel);
    }
}

#[cfg(test)]
#[test]
fn compiled_statistical_estimate_refuses_a_cancelled_context() {
    statistical::estimate_statistical_retained(false, 81);
    statistical::estimate_statistical_retained(true, 81);
}

mod ranking {
    use std::sync::Arc;

    use antecedent::design::{
        DesignEvaluationContext, DesignObjective, DesignRankConfig, DesignRanker,
        StudyDeclarations, StudyKind, generate_candidates,
    };
    use antecedent::{RefuteSuite, Study};
    use antecedent_core::{
        AverageEffectQuery, ExecutionContext, QueryId, SearchLimits, VariableId,
    };
    use antecedent_data::TabularData;
    use antecedent_design::{
        BackdoorRepairFamily, DurableStudyCandidate, RepairFamily, RepairLimits, RepairObjective,
        StudyCostDeclaration, UnitRules, repair,
    };
    use antecedent_graph::{Admg, Dag, DenseNodeId};
    use antecedent_prob::{GraphIdentFlag, WeightedGraphSamples};

    fn v(raw: u32) -> VariableId {
        VariableId::from_raw(raw)
    }

    fn noise(i: usize) -> f64 {
        ((i as f64 * 12.9898).sin() * 43758.5453).fract().abs() - 0.5
    }

    /// An identified `x -> y` study: its prepared contract is supported and carries the
    /// identification product the ranker requires.
    fn prepared_contract(ctx: &ExecutionContext) -> antecedent::analysis::CausalContract {
        let n = 160;
        let x: Vec<f64> = (0..n).map(|i| f64::from(u8::from(noise(i) > 0.0))).collect();
        let y: Vec<f64> = (0..n).map(|i| 1.0 + 2.0 * x[i] + noise(i + 900)).collect();
        let z: Vec<f64> = (0..n).map(|i| noise(i + 40)).collect();
        let data =
            TabularData::from_f64_columns([("z", &z[..]), ("x", &x[..]), ("y", &y[..])]).unwrap();
        let mut graph = Admg::with_variables(3);
        graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        Study::tabular(data)
            .graph(graph)
            .query(AverageEffectQuery::binary_ate(v(1), v(2)))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .prepare(ctx)
            .unwrap()
            .contract()
            .unwrap()
    }

    fn declarations(cost: u64) -> StudyDeclarations {
        StudyDeclarations {
            label: None,
            sample_size: 200,
            recruitment: Arc::from("census"),
            timing: Arc::from("one wave"),
            unit_rules: UnitRules {
                unit: Arc::from("patient"),
                cluster: None,
                whole_cluster_sampling: false,
            },
            cost: StudyCostDeclaration {
                units: cost,
                unit_label: Arc::from("usd"),
                sample_budget: 200,
            },
            feasible: true,
            feasibility_notes: Arc::from([]),
            external_provider: None,
        }
    }

    fn tiny_ranker() -> DesignRanker {
        DesignRanker::new().with_config(DesignRankConfig {
            min_batches: 1,
            max_batches: 2,
            batch_size: 2,
            rank_uncertainty_threshold: 0.5,
        })
    }

    /// `c -> t`, `c -> y`, `t -> y` with `c` unmeasured today: measuring `c` closes the back door.
    fn family() -> BackdoorRepairFamily {
        let mut dag = Dag::with_variables(3);
        for (a, b) in [(0, 1), (2, 0), (2, 1)] {
            dag.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
        }
        BackdoorRepairFamily::try_new(dag, v(0), v(1), "pop", [v(0), v(1)], &[]).unwrap()
    }

    fn limits() -> RepairLimits {
        RepairLimits {
            search: SearchLimits { operations: 1000, depth: 2 },
            memory_limit_bytes: 16 * 1024 * 1024,
        }
    }

    /// Half the posterior mass has the confounder (identified once measured), half does not.
    fn posterior() -> WeightedGraphSamples {
        WeightedGraphSamples::new(
            vec![0.5, 0.5],
            vec![GraphIdentFlag::Identified, GraphIdentFlag::Unidentified],
            vec![1, 2],
        )
        .unwrap()
    }

    pub(super) fn rank_unverified(seed: u64) {
        let ctx = ExecutionContext::production(seed, 1);
        let contract = prepared_contract(&ctx);
        let family = family();
        let generation = generate_candidates(&family.unresolved_obligations());
        let good = generation.templates[0].complete(declarations(1 + seed % 32)).unwrap();
        // Measures the right column but not jointly with treatment and outcome.
        let marginal = DurableStudyCandidate {
            label: Arc::from("separate survey"),
            joint_measurement: false,
            expected_evidence: Arc::from([]),
            ..good
        };
        let more_rows = DurableStudyCandidate {
            label: Arc::from("more rows"),
            kind: StudyKind::SampleIncrease,
            ..marginal.clone()
        };
        let studies = vec![marginal, more_rows];
        let report =
            repair(&family, &studies, RepairObjective::MinimizeCost, limits(), &ctx).unwrap();
        let graphs = posterior();
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let query = QueryId::from_raw(0);
        let objective = DesignObjective::IncreaseIdentificationProbability { query };
        let designs = antecedent::design::rank_designs_bound(
            &contract,
            &tiny_ranker(),
            &objective,
            &[],
            &eval,
            &ctx,
            None,
        )
        .unwrap();
        assert!(designs.ranked.is_empty());
        let ranked = antecedent::design::rank_studies_bound(
            &contract,
            &tiny_ranker(),
            &DesignObjective::IncreaseIdentificationProbability { query },
            &studies,
            &report,
            &[v(0), v(1)],
            query,
            &eval,
            &ctx,
            None,
        )
        .unwrap();
        assert!(ranked.verified.is_empty());
        assert!(ranked.unlock.is_empty());
        assert!(ranked.ranking.ranked.is_empty());
        assert_eq!(ranked.unverified.len(), 2);
    }
}

#[test]
fn compiled_adaptive_choice_posterior_refuses_an_inadmissible_task() {
    adaptive_choice_log(false, 12);
    adaptive_choice_log(true, 12);
}

#[test]
fn compiled_adaptive_choice_posterior_refuses_enrolment_past_the_stopping_look() {
    adaptive_choice_late_stop(false, 12);
    adaptive_choice_late_stop(true, 12);
}

#[test]
fn compiled_aligned_arrival_posterior_refuses_more_successes_than_responses() {
    aligned_arms(false, 14);
    aligned_arms(true, 14);
}

#[cfg(test)]
#[test]
fn compiled_rankers_do_not_invent_missing_designs_or_verified_studies() {
    ranking::rank_unverified(3);
}

#[cfg(not(test))]
libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    let Some((&lane, payload)) = data.split_first() else { return };
    let seed = payload.iter().take(8).fold(0_u64, |acc, byte| (acc << 8) | u64::from(*byte));
    let unusual = payload.first().is_some_and(|byte| byte & 1 != 0);
    match lane % 14 {
        0 => participant(unusual, seed),
        1 => learned_regimes(unusual, seed),
        2 => split_discovery(unusual, seed),
        3 => joint_recalculation(unusual, seed),
        4 => cpdag_completions(unusual, seed),
        5 => compiled_bundle(unusual, seed),
        6 => transported_mechanism(unusual, seed),
        7 => measured_structure(unusual, seed),
        8 => statistical::estimate_statistical_retained(unusual, seed),
        9 => ranking::rank_unverified(seed),
        10 => retained_update(unusual, seed),
        11 => adaptive_choice_log(unusual, seed),
        12 => aligned_arms(unusual, seed),
        13 => adaptive_choice_late_stop(unusual, seed),
        _ => unreachable!(),
    }
});
