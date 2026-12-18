//! Identity-site laws of the lowered program (`assurance/identity/identity_sites.toml`): the scientific
//! problem, the identification layer, the non-graphical identification of a feedback program,
//! every program builder's `finish`, and the decision-free identity.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::DataClassification;
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CanonicalWriter, CausalSchemaBuilder, Conditioning,
    ExecutionContext, GraphFamily, InferenceSelection, Intervention, InterventionWorld,
    ModelAssumptions, ObservationUnit, OutcomeQuantity, QuantityUnits, ScientificTarget,
    ScientificWorldId, SemanticDigest, TargetForm, TargetPopulation, TimeFrame, Value, VariableId,
    WorldAction, WorldBinding,
};
use antecedent_data::TabularData;
use antecedent_io::cyclic_family_artifact::{
    ExperimentRegimeWire, RegimeClampWire, design_unresolved,
};

use super::{
    CarrierDemand, CategoricalPosteriorLoweredParts, ChainLoweredParts, ClaimDemand, Composition,
    CyclicLoweredParts, DecisionProgram, DesignShape, DiscoveryValidationLoweredParts,
    EventProcessLoweredParts, EventProcessRoute, EvidenceDecisionProgram, FunctionalKind,
    GraphFalsificationLoweredParts, GraphImputationLoweredParts, IdentificationLayer,
    JointPanelLoweredParts, JointPanelRoute, LatentSoftInterventionLoweredParts,
    LocalCyclicCallbackLoweredParts, LoweredParts, LoweredProgram, LoweringDepth,
    MnarFixedShiftLoweredParts, ModelOperationLoweredParts, NonGraphicalIdentification,
    PhysicalLayer, PlanningLoweredParts, ProblemTarget, ProgramCell, ProgramIdentityScope,
    RetainedIdentification, ScientificProblem, StandaloneCompositionLoweredParts,
    TransportedPathSpecificLoweredParts, UncertaintyReading,
};
use crate::analysis::lowering::RouteCell;
use crate::analysis::{CachedTemporalIdentification, IdentificationCache};
use crate::identity_laws::{ADVERSARIAL_TEXT, all_distinct, injective, ordered_laws, set_laws};
use crate::planner::statistical::{DeclaredProgram, StatisticalProgram};
use crate::{Dag, InferenceMode, RefuteSuite, Study};

fn digest(write: impl FnOnce(&mut CanonicalWriter)) -> [u8; 32] {
    let mut writer = CanonicalWriter::new("site");
    write(&mut writer);
    writer.finish()
}

/// The world `do(v0 = level)` read on the mean of `v1`.
fn world_target(level: f64) -> ScientificTarget {
    let binding = WorldBinding::new(
        TargetPopulation::AllObserved,
        ObservationUnit::new("row").expect("unit"),
        OutcomeQuantity::mean(VariableId::from_raw(1), QuantityUnits::dimensionless())
            .expect("quantity"),
        Conditioning::unconditional(),
    )
    .expect("binding");
    let action =
        WorldAction::at_decision([Intervention::set(VariableId::from_raw(0), Value::f64(level))])
            .expect("action");
    let world = InterventionWorld::new(
        ScientificWorldId::from_raw(0),
        action,
        true,
        binding,
        TimeFrame::static_decision(),
    )
    .expect("world");
    ScientificTarget::new(
        TargetForm::World(world),
        ModelAssumptions::new(GraphFamily::Dag, AssumptionSet::new()),
        InferenceSelection::Unspecified,
    )
}

fn problem(target: ProblemTarget, variables: &[u32]) -> ScientificProblem {
    ScientificProblem {
        target,
        identity_scope: ProgramIdentityScope::Semantic,
        runtime_query: None,
        plan_id: Arc::from("site"),
        data: DataClassification::Tabular,
        graph_class: "dag",
        query_variables: variables.iter().copied().map(VariableId::from_raw).collect(),
        source_digest: None,
        support_coordinate: None,
        supported: true,
        support_status: None,
    }
}

fn problem_digest(problem: &ScientificProblem) -> [u8; 32] {
    digest(|writer| problem.write(writer))
}

#[test]
fn site_lowered_scientific_problem_keeps_target_and_variable_order() {
    // A per-horizon family answers its targets in request order.
    ordered_laws(&[0.0, 1.0, 2.0], |levels: &[f64]| {
        let targets = levels.iter().map(|&level| world_target(level)).collect();
        Some(problem_digest(&problem(ProblemTarget::Targets(targets), &[0, 1])))
    });
    // The query variables are the route record's role-ordered list.
    ordered_laws(&[0_u32, 1, 2], |variables: &[u32]| {
        Some(problem_digest(&problem(ProblemTarget::Target(world_target(1.0)), variables)))
    });
    // One target and a one-target family, and a repeated horizon, are different questions.
    let one = world_target(1.0);
    all_distinct(&[
        problem_digest(&problem(ProblemTarget::Target(one.clone()), &[0, 1])),
        problem_digest(&problem(ProblemTarget::Targets(Arc::from(vec![one.clone()])), &[0, 1])),
        problem_digest(&problem(
            ProblemTarget::Targets(Arc::from(vec![one.clone(), one])),
            &[0, 1],
        )),
        problem_digest(&problem(ProblemTarget::Targets(Arc::from(Vec::new())), &[0, 1])),
    ]);
}

#[test]
fn site_lowered_scientific_problem_frames_its_texts_and_options() {
    injective(
        &ADVERSARIAL_TEXT,
        |parts| *parts,
        |(plan, coordinate)| {
            let mut problem = problem(ProblemTarget::Target(world_target(1.0)), &[0, 1]);
            problem.plan_id = Arc::from(*plan);
            problem.support_coordinate = Some(Arc::from(*coordinate));
            Some(problem_digest(&problem))
        },
    );
    let functional = |kind, outcome: Option<u32>, query: u8| {
        problem_digest(&problem(
            ProblemTarget::QueryFunctional {
                kind,
                outcome: outcome.map(VariableId::from_raw),
                query: [query; 32],
            },
            &[0, 1],
        ))
    };
    let mut with_source = problem(ProblemTarget::Target(world_target(1.0)), &[0, 1]);
    with_source.source_digest = Some([0; 32]);
    let mut unsupported = problem(ProblemTarget::Target(world_target(1.0)), &[0, 1]);
    unsupported.supported = false;
    all_distinct(&[
        functional(FunctionalKind::Association, None, 0),
        functional(FunctionalKind::Association, Some(0), 0),
        functional(FunctionalKind::Association, Some(1), 0),
        functional(FunctionalKind::Association, None, 1),
        functional(FunctionalKind::Simulation, None, 0),
        problem_digest(&problem(ProblemTarget::Target(world_target(1.0)), &[0, 1])),
        problem_digest(&with_source),
        problem_digest(&unsupported),
    ]);
}

/// The unresolved directions a clamp design leaves, one regime clamping each of `clamped`, on
/// units `0, 1, 2`, as the cyclic lowering carries them into layer two.
fn recovery(clamped: &[u32]) -> NonGraphicalIdentification {
    let regimes: Vec<ExperimentRegimeWire> = clamped
        .iter()
        .map(|&unit| ExperimentRegimeWire {
            clamps: vec![RegimeClampWire { unit, value: 1.0 }],
            units: vec![0, 1, 2],
            population: 0,
            dependent: false,
            source: u64::from(unit) + 1,
        })
        .collect();
    NonGraphicalIdentification::ExperimentalRecovery {
        design: [0; 32],
        unresolved: design_unresolved(&regimes, &[])
            .into_iter()
            .map(|direction| {
                (
                    VariableId::from_raw(direction.target),
                    direction
                        .missing_clamps
                        .into_iter()
                        .map(VariableId::from_raw)
                        .collect::<Arc<[VariableId]>>(),
                )
            })
            .collect(),
    }
}

fn identification_digest(identification: &NonGraphicalIdentification) -> [u8; 32] {
    digest(|writer| identification.write(writer))
}

#[test]
fn site_lowered_unresolved_directions_are_a_set() {
    // Which directions a design leaves unresolved does not depend on the order or repetition
    // of its regimes; dropping the only regime that clamps a source changes it.
    set_laws(&[0_u32, 1], |clamped: &[u32]| Some(identification_digest(&recovery(clamped))));
}

#[test]
fn site_lowered_non_graphical_identification_tags_and_counts() {
    let unresolved = |rows: &[(u32, Vec<u32>)]| {
        identification_digest(&NonGraphicalIdentification::ExperimentalRecovery {
            design: [0; 32],
            unresolved: rows
                .iter()
                .map(|(target, missing)| {
                    (
                        VariableId::from_raw(*target),
                        missing
                            .iter()
                            .copied()
                            .map(VariableId::from_raw)
                            .collect::<Arc<[VariableId]>>(),
                    )
                })
                .collect(),
        })
    };
    all_distinct(&[
        unresolved(&[]),
        unresolved(&[(0, vec![1, 2])]),
        unresolved(&[(0, vec![1]), (2, vec![])]),
        unresolved(&[(0, vec![]), (1, vec![2])]),
        unresolved(&[(0, vec![1]), (2, vec![1])]),
        identification_digest(&NonGraphicalIdentification::SpecifiedModelConditional {
            model: [0; 32],
        }),
        identification_digest(&NonGraphicalIdentification::CyclicIoScm { source: [0; 32] }),
        identification_digest(&NonGraphicalIdentification::SharedEvidenceContract {
            contract: [0; 32],
        }),
        identification_digest(&NonGraphicalIdentification::DeclaredPolicyEvaluation {
            request: [0; 32],
        }),
        identification_digest(&NonGraphicalIdentification::GraphCheckedPolicyEvaluation {
            request: [0; 32],
        }),
    ]);
}

/// The static identification compile retains for `t -> y`.
fn static_cache() -> IdentificationCache {
    let plan = compile_static_plan();
    let retained = plan
        .lowered()
        .and_then(LoweredProgram::retained_identification)
        .expect("compile retains the static identification");
    retained.caches()[0].clone()
}

fn compile_static_plan() -> crate::planner::plan::PhysicalExecutionPlan {
    let schema = CausalSchemaBuilder::new()
        .continuous("t")
        .treatment()
        .continuous("y")
        .outcome()
        .build()
        .unwrap();
    let treatment = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let outcome = [1.0, 3.1, 0.9, 2.9, 1.0, 3.0];
    let columns: [(&str, &[f64]); 2] = [("t", &treatment), ("y", &outcome)];
    let data = TabularData::try_from_schema_f64(schema.clone(), columns).unwrap();
    let graph = Dag::from_named_edges(&schema, &[("t", "y")]).unwrap();
    let query =
        AverageEffectQuery::binary_ate(schema.id_of("t").unwrap(), schema.id_of("y").unwrap());
    let study = Study::tabular(data)
        .graph(graph)
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    study.compile(&ExecutionContext::for_tests(1)).unwrap()
}

#[test]
fn target_bound_identification_refuses_another_scientific_question() {
    let plan = compile_static_plan();
    let mut program = plan.lowered().unwrap().clone();
    assert!(
        program
            .retained_identification()
            .and_then(|retained| retained.product.as_ref())
            .and_then(antecedent_identify::CompiledIdentificationProduct::target_identity)
            .is_some()
    );
    program.validate_identification_target().unwrap();
    program.scientific.target = ProblemTarget::Target(world_target(0.5));
    let error = program.validate_identification_target().unwrap_err();
    assert_eq!(error.reason_code(), Some("quantity_semantics_mismatch"));
}

#[test]
fn target_match_does_not_authorize_an_identification_without_the_consumed_factors() {
    let plan = compile_static_plan();
    let linear = plan.linear.as_ref().unwrap();
    let proof = linear.program.identification();
    let incompatible = without_factors(&plan);
    let program = plan.lowered().unwrap();
    incompatible.validate_target(linear.program.target()).unwrap();
    assert_eq!(
        program.require_consumed_identification(&incompatible).unwrap_err().reason_code(),
        Some("quantity_semantics_mismatch"),
    );
    program.require_consumed_identification(proof).unwrap();
}

fn without_factors(
    plan: &crate::planner::plan::PhysicalExecutionPlan,
) -> antecedent_identify::CompiledIdentificationProduct {
    let linear = plan.linear.as_ref().unwrap();
    let proof = linear.program.identification();
    let mut parts =
        antecedent_identify::CompiledProductParts::new(proof.outcome(), proof.claim_class());
    parts.world_obligations = proof.world_obligations().to_vec();
    parts.assembled = proof.assembled_obligation().cloned();
    assert!(!proof.required_factors().is_empty());
    antecedent_identify::CompiledIdentificationProduct::retain_for_target(
        &linear.identification.identification,
        parts,
        linear.program.target(),
    )
    .unwrap()
}

#[test]
fn static_linear_layers_agree_with_the_sealed_operation() {
    let plan = compile_static_plan();
    let linear = plan.linear.as_ref().unwrap();
    let sealed = &linear.program;
    let program = plan.lowered().unwrap();
    assert_eq!(program.depth(), LoweringDepth::Complete);
    let ProblemTarget::Target(target) = program.scientific().target() else {
        panic!("the static linear route requires one target");
    };
    assert_eq!(target, sealed.target());
    assert_eq!(target.inference(), InferenceSelection::Frequentist);
    let TargetForm::Contrast(contrast) = target.form() else {
        panic!("binary ATE requires a contrast");
    };
    let worlds = contrast.worlds().worlds();
    assert_eq!(worlds.len(), 2);
    for (world, level) in worlds.iter().zip([0.0, 1.0]) {
        assert_eq!(world.binding().population(), &TargetPopulation::AllObserved);
        assert_eq!(world.binding().outcome().outcome(), VariableId::from_raw(1));
        assert_eq!(world.time(), &TimeFrame::static_decision());
        let action = Intervention::set(VariableId::from_raw(0), Value::f64(level));
        assert_eq!(world.action(), &WorldAction::at_decision([action]).unwrap());
    }
    assert_eq!(program.scientific().source_digest(), Some(sealed.source_digest()));
    let product = program.retained_identification().unwrap().product.as_ref().unwrap();
    assert_eq!(product, sealed.identification());
    assert_eq!(product.assumptions(), &linear.identification.identification.required_assumptions);
    assert_eq!(product.world_obligations().len(), 2);
    assert!(product.assembled_is_identified_claim());
    assert!(product.is_identified_claim());
    let statistical = program.statistical();
    assert_eq!(statistical.operators(), sealed.operators());
    assert_eq!(
        statistical.identifier().unwrap().as_str(),
        plan.logical.record.identifier.as_deref().unwrap()
    );
    assert_eq!(
        statistical.estimator().unwrap().as_str(),
        plan.logical.record.estimator.as_deref().unwrap()
    );
    assert_eq!(program.evidence().composition(), Composition::Single);
    let [source] = program.evidence().sources() else {
        panic!("a supplied DAG and this table have one source");
    };
    assert_eq!(source.digest(), Some(sealed.source_digest()));
    assert_eq!(program.physical().design(), statistical.design());
    // install appends the projection and scan after the sealed physical operators.
    let [select, scan] = program
        .physical()
        .operators()
        .strip_prefix(sealed.physical_operators())
        .expect("sealed physical operators")
    else {
        panic!("expected projection and scan");
    };
    assert_eq!(select.effect(), antecedent_core::PhysicalEffect::Select);
    assert_eq!(scan.effect(), antecedent_core::PhysicalEffect::Scan);
}

#[test]
fn static_linear_handoff_replays_lean_cases() {
    let plan = compile_static_plan();
    let sealed = plan.compiled_linear_program().unwrap().identification();
    let incomplete = without_factors(&plan);
    let changed_query =
        AverageEffectQuery::with_levels(VariableId::from_raw(0), VariableId::from_raw(1), 0.0, 2.0);
    let changed_target = crate::planner::linear_gaussian_scientific_problem_in_units(
        &changed_query,
        false,
        "unspecified",
    )
    .unwrap();
    let cases = include_str!("handoff_cases.txt");
    assert_eq!(cases.lines().count(), 21);
    for row in cases.lines().skip(8) {
        replay_adjusted_case(row);
    }
    for row in cases.lines().take(8) {
        let flags: Vec<bool> = row.split_whitespace().map(|s| s.parse().unwrap()).collect();
        let &[missing, changed, dropped, accepted] = flags.as_slice() else {
            panic!("invalid Lean handoff case {row}");
        };
        let mut program = plan.lowered().unwrap().clone();
        if missing {
            let IdentificationLayer::Retained(retained) = &mut program.identification else {
                panic!("expected retained linear identification");
            };
            Arc::make_mut(retained).product = None;
        }
        if changed {
            program.scientific.target = ProblemTarget::Target(changed_target.clone());
        }
        let consumed = if dropped { &incomplete } else { sealed };
        let result = program.require_consumed_identification(consumed);
        assert_eq!(result.is_ok(), accepted, "{row}");
        if let Err(error) = result {
            assert_eq!(error.reason_code(), Some("quantity_semantics_mismatch"), "{row}");
        }
    }
}

fn adjusted_case_study() -> (Study, VariableId) {
    let schema = CausalSchemaBuilder::new()
        .continuous("t")
        .treatment()
        .continuous("y")
        .outcome()
        .continuous("z")
        .build()
        .unwrap();
    let t = [0., 1., 0., 1., 0., 1., 0., 1.];
    let z = [0., 0., 1., 1., 2., 2., 3., 3.];
    let y = [0.1, 2., 1., 3.1, 1.9, 4., 3., 4.9];
    let columns: [(&str, &[f64]); 3] = [("t", &t), ("y", &y), ("z", &z)];
    let data = TabularData::try_from_schema_f64(schema.clone(), columns).unwrap();
    let graph = Dag::from_named_edges(&schema, &[("z", "t"), ("z", "y"), ("t", "y")]).unwrap();
    let query =
        AverageEffectQuery::binary_ate(schema.id_of("t").unwrap(), schema.id_of("y").unwrap());
    let study = Study::tabular(data)
        .graph(graph)
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    (study, schema.id_of("z").unwrap())
}

fn replay_adjusted_case(row: &str) {
    use antecedent_identify::{
        CompiledIdentificationProduct, CompiledProductParts, IdentificationClaimClass,
    };
    let (case, expected) = row.split_once(' ').unwrap();
    let (study, adjustment) = adjusted_case_study();
    let ctx = ExecutionContext::for_tests(1);
    let mut plan = study.compile(&ctx).unwrap();
    if case == "restricted" {
        let execution = Arc::make_mut(plan.linear.as_mut().unwrap());
        Arc::make_mut(&mut execution.identification).identification.status =
            antecedent_core::IdentificationStatus::IdentifiedUnderParametricRestrictions;
    }
    let linear = plan.linear.as_ref().unwrap();
    let proof = linear.program.identification();
    let target = linear.program.target();
    let mut source = linear.identification.identification.clone();
    assert!(proof.required_factors().iter().any(|f| f.variables().contains(&adjustment)));
    assert!(
        source
            .required_assumptions
            .entries
            .iter()
            .any(|r| matches!(r.assumption, antecedent_core::Assumption::CausalMarkov))
    );
    let mut parts = CompiledProductParts::new(proof.outcome(), proof.claim_class());
    parts.required_factors = proof.required_factors().to_vec();
    parts.world_obligations = proof.world_obligations().to_vec();
    parts.assembled = proof.assembled_obligation().cloned();
    parts.unresolved_obligations = proof.unresolved_obligations().to_vec();
    match case {
        "adjusted" => {
            study.execute(&plan, &ctx).unwrap();
        }
        "control" | "active" => {
            parts.world_obligations.remove(usize::from(case == "active"));
        }
        "reordered" => parts.world_obligations.reverse(),
        "duplicate" => parts.world_obligations.push(parts.world_obligations[0].clone()),
        "foreign" => {
            let first = &parts.world_obligations[0];
            parts.world_obligations[0] = antecedent_identify::IdentificationObligation::for_world(
                ScientificWorldId::from_raw(9),
                first.outcome(),
                first.claim_class(),
                first.unresolved().to_vec(),
                first.numerical_value(),
            );
        }
        "inference" | "unbound" => {}
        "contrast" => parts.assembled = None,
        "markov" => source
            .required_assumptions
            .entries
            .retain(|r| !matches!(r.assumption, antecedent_core::Assumption::CausalMarkov)),
        "factors" => parts.required_factors.clear(),
        "restricted" => {
            let restricted =
                crate::analysis::compiled_linear::retain_from_structure(&source, target).unwrap();
            assert_eq!(restricted.claim_class(), IdentificationClaimClass::ModelConditional);
            parts.claim_class = restricted.claim_class();
            parts.world_obligations = restricted.world_obligations().to_vec();
            parts.assembled = restricted.assembled_obligation().cloned();
        }
        "estimator" => plan.logical.record.estimator = None,
        _ => panic!("unknown case {row}"),
    }
    let raw = CompiledIdentificationProduct::retain(&source, parts).unwrap();
    let Some(product) = bind_adjusted_product(raw, target, case, expected, row) else {
        return;
    };
    let mut lowered = plan.lowered().unwrap().clone();
    let IdentificationLayer::Retained(retained) = &mut lowered.identification else {
        panic!("no retained product")
    };
    Arc::make_mut(retained).product = Some(product.clone());
    if case == "inference" {
        use crate::planner::statistical::Realization;
        use antecedent_core::{LikelihoodModel, OrdinaryBayesianLikelihood, Prior};
        assert!(matches!(lowered.statistical.realization(), Realization::Frequentist(_)));
        Arc::make_mut(&mut lowered.statistical).realization =
            Realization::Bayesian(OrdinaryBayesianLikelihood::new(
                LikelihoodModel::new("linear").unwrap(),
                Prior::new("normal").unwrap(),
            ));
    }
    match lowered.require_linear_admission(&plan, &product) {
        Ok(()) => assert_eq!(expected, "accepted", "{row}"),
        Err(e) => {
            assert_eq!(e.reason_code(), Some("quantity_semantics_mismatch"));
            assert!(
                e.to_string().contains(&format!("linear admission mismatch: {expected}")),
                "{row}: {e}"
            );
        }
    }
}

fn bind_adjusted_product(
    raw: antecedent_identify::CompiledIdentificationProduct,
    target: &ScientificTarget,
    case: &str,
    expected: &str,
    row: &str,
) -> Option<antecedent_identify::CompiledIdentificationProduct> {
    use antecedent_identify::compiled_product::ProductRefusal;
    if case == "unbound" {
        return Some(raw);
    }
    match raw.bind_target(target) {
        Ok(product) => Some(product),
        Err(
            ProductRefusal::MissingWorldObligation { .. }
            | ProductRefusal::DuplicateWorldObligation { .. }
            | ProductRefusal::UnexpectedWorldObligation { .. },
        ) => {
            assert_eq!(expected, "world");
            None
        }
        Err(ProductRefusal::MissingAssembledObligation) => {
            assert_eq!(expected, "assembled");
            None
        }
        Err(error) => panic!("{row}: {error}"),
    }
}

fn layer_digest(layer: &IdentificationLayer) -> [u8; 32] {
    digest(|writer| layer.write(writer))
}

fn retained(caches: Vec<IdentificationCache>) -> IdentificationLayer {
    IdentificationLayer::Retained(Arc::new(RetainedIdentification {
        product: None,
        caches: Arc::from(caches),
        key: None,
        seals: Arc::from(Vec::new()),
        execution: None,
    }))
}

#[test]
fn site_lowered_identification_layer_orders_caches_and_tags_variants() {
    let pool = [
        static_cache(),
        IdentificationCache::Temporal(Arc::new(CachedTemporalIdentification {
            by_horizon: Arc::from(Vec::new()),
        })),
    ];
    assert_ne!(pool[0].kind(), pool[1].kind());
    // Preparation installs the retained products in order.
    ordered_laws(&[0_usize, 1], |picked: &[usize]| {
        Some(layer_digest(&retained(picked.iter().map(|&index| pool[index].clone()).collect())))
    });
    all_distinct(&[
        layer_digest(&retained(Vec::new())),
        layer_digest(&retained(vec![pool[0].clone()])),
        layer_digest(&retained(vec![pool[0].clone(), pool[0].clone()])),
        layer_digest(&IdentificationLayer::Deferred { reason: "site", failure: None }),
        layer_digest(&IdentificationLayer::PerExecution { reason: "site" }),
        layer_digest(&IdentificationLayer::NotClaimed { refusal: None }),
        layer_digest(&IdentificationLayer::NotClaimed { refusal: Some(Arc::from("site")) }),
        layer_digest(&IdentificationLayer::NonGraphical(Arc::new(
            NonGraphicalIdentification::SpecifiedModelConditional { model: [0; 32] },
        ))),
    ]);
}

/// Every layer but the cell, from a scientific problem with plan id `plan`.
struct Layers {
    scientific: ScientificProblem,
    identification: IdentificationLayer,
    statistical: StatisticalProgram,
    evidence: EvidenceDecisionProgram,
    physical: PhysicalLayer,
    claim: ClaimDemand,
}

fn layers(plan: &str, supported: bool) -> Layers {
    let mut scientific = problem(ProblemTarget::Target(world_target(1.0)), &[0, 1]);
    scientific.plan_id = Arc::from(plan);
    scientific.supported = supported;
    Layers {
        scientific,
        identification: IdentificationLayer::PerExecution { reason: "site" },
        statistical: StatisticalProgram::declared(DeclaredProgram {
            identifier: None,
            estimator: None,
            inference: &InferenceMode::Frequentist,
            bootstrap_replicates: 0,
            sampling_design: None,
            design: DesignShape::not_design_based("site"),
            operators: Vec::new(),
        })
        .expect("declared program"),
        evidence: EvidenceDecisionProgram {
            sources: Arc::from(Vec::new()),
            composition: Composition::Single,
            decision: None,
            planning: None,
            chain: None,
        },
        physical: PhysicalLayer {
            operators: Arc::from(Vec::new()),
            design: DesignShape::not_design_based("site"),
        },
        claim: ClaimDemand { uncertainty: UncertaintyReading::None, kind: None },
    }
}

/// Seal `layers(plan, supported)` with a builder and its own fields.
macro_rules! sealed {
    ($plan:expr, $supported:expr, $parts:ident { $($field:ident: $value:expr),* }) => {{
        let Layers { scientific, identification, statistical, evidence, physical, claim } =
            layers($plan, $supported);
        $parts { $($field: $value,)* scientific, identification, statistical, evidence, physical, claim }
            .finish()
    }};
}

const EVENT_ROUTES: [EventProcessRoute; 4] = [
    EventProcessRoute::Forecast,
    EventProcessRoute::Marked,
    EventProcessRoute::Excitation,
    EventProcessRoute::ParameterBridge,
];

/// One program from every builder, each with its own cell, family, design or reading.
fn programs(plan: &str, supported: bool) -> Vec<LoweredProgram> {
    let mut programs = vec![
        sealed!(
            plan,
            supported,
            LoweredParts { cell: RouteCell::StaticAteDag, depth: LoweringDepth::Complete }
        ),
        sealed!(
            plan,
            supported,
            LoweredParts {
                cell: RouteCell::StaticAteDag,
                depth: LoweringDepth::AtomOperationsDeferred { operations: "atoms" }
            }
        ),
        sealed!(
            plan,
            supported,
            LoweredParts { cell: RouteCell::GcmTemporal, depth: LoweringDepth::Complete }
        ),
        sealed!(plan, supported, CyclicLoweredParts { family: "linear" }),
        sealed!(plan, supported, CyclicLoweredParts { family: "dynamic" }),
        sealed!(plan, supported, PlanningLoweredParts { design: "parallel" }),
        sealed!(plan, supported, PlanningLoweredParts { design: "crossover" }),
        sealed!(plan, supported, ChainLoweredParts { reading: "spread" }),
        sealed!(plan, supported, ChainLoweredParts { reading: "enclosure" }),
        sealed!(
            plan,
            supported,
            StandaloneCompositionLoweredParts { cell: ProgramCell::DoseGridBiasAware }
        ),
        sealed!(
            plan,
            supported,
            StandaloneCompositionLoweredParts { cell: ProgramCell::ObservationalPolicy }
        ),
        sealed!(plan, supported, GraphImputationLoweredParts {}),
        sealed!(plan, supported, CategoricalPosteriorLoweredParts {}),
        sealed!(plan, supported, GraphFalsificationLoweredParts {}),
        sealed!(plan, supported, TransportedPathSpecificLoweredParts {}),
        sealed!(plan, supported, ModelOperationLoweredParts { attribution: true }),
        sealed!(plan, supported, ModelOperationLoweredParts { attribution: false }),
        sealed!(plan, supported, LocalCyclicCallbackLoweredParts {}),
        sealed!(plan, supported, MnarFixedShiftLoweredParts {}),
        sealed!(plan, supported, DiscoveryValidationLoweredParts {}),
        sealed!(plan, supported, LatentSoftInterventionLoweredParts {}),
    ];
    for event in EVENT_ROUTES {
        programs.push(sealed!(plan, supported, EventProcessLoweredParts { route: event }));
    }
    for panel in JointPanelRoute::ALL {
        programs.push(sealed!(plan, supported, JointPanelLoweredParts { route: panel }));
    }
    programs
}

#[test]
fn site_lowered_every_builder_binds_its_cell_and_layers() {
    // Every builder names its cell (and family, design, reading or depth) and binds the
    // scientific plan id. Rebuilding a cell agrees. A different claim reading on the same
    // cell is a different program, so a builder that dropped the claim would collide.
    let supported = programs("a", true);
    let other_plan = programs("b", true);
    let linear = supported
        .iter()
        .position(|program| matches!(program.cell(), ProgramCell::CyclicFamily("linear")))
        .expect("cyclic linear");
    let mut parts: Vec<((&str, usize, &'static str), SemanticDigest)> = Vec::new();
    for (index, program) in supported.iter().enumerate() {
        parts.push((("a", index, "none"), program.identity()));
    }
    for (index, program) in other_plan.iter().enumerate() {
        parts.push((("b", index, "none"), program.identity()));
    }
    parts.push((("a", 0, "none"), programs("a", true)[0].identity()));
    let Layers { scientific, identification, statistical, evidence, physical, mut claim } =
        layers("a", true);
    claim.uncertainty = UncertaintyReading::Sampling;
    let claimed = CyclicLoweredParts {
        family: "linear",
        scientific,
        identification,
        statistical,
        evidence,
        physical,
        claim,
    }
    .finish();
    parts.push((("a", linear, "sampling"), claimed.identity()));
    injective(&parts, |part| part.0, |part| Some(part.1));
}

#[test]
fn site_lowered_annotating_builders_ignore_support_promotion() {
    // A latent soft-intervention, event-process or joint-panel program is the same scientific
    // program whether or not its capability is promoted; every other builder binds the support.
    let supported = programs("a", true);
    let unsupported = programs("a", false);
    for (left, right) in supported.iter().zip(&unsupported) {
        let annotates = matches!(left.cell(), ProgramCell::LatentSoftIntervention)
            || JointPanelRoute::ALL.iter().any(|route| route.cell() == left.cell())
            || EVENT_ROUTES.iter().any(|route| route.cell() == left.cell());
        assert_eq!(annotates, left.identity() == right.identity(), "{}", left.route());
    }
}

#[test]
fn site_lowered_decision_free_identity_names_the_cell_payload() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Attached {
        imputation: bool,
        actions: usize,
    }

    // A named cell's name leaves out its family, design or reading; the decision-free identity
    // writes each after a presence word. The plan id is part of the same digest.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Named {
        Cyclic(&'static str),
        Planning(&'static str),
        Chain(&'static str),
        Imputation,
    }
    let program = |plan: &str, kind: Named| match kind {
        Named::Cyclic(family) => sealed!(plan, true, CyclicLoweredParts { family: family }),
        Named::Planning(design) => sealed!(plan, true, PlanningLoweredParts { design: design }),
        Named::Chain(reading) => sealed!(plan, true, ChainLoweredParts { reading: reading }),
        Named::Imputation => sealed!(plan, true, GraphImputationLoweredParts {}),
    };
    let kinds = [
        Named::Cyclic("linear"),
        Named::Cyclic("dynamic"),
        Named::Planning("linear"),
        Named::Chain("linear"),
        Named::Imputation,
    ];
    let mut free = Vec::new();
    for kind in kinds {
        free.push((("a", kind), program("a", kind).identity_without_decision()));
    }
    free.push((
        ("b", Named::Cyclic("linear")),
        program("b", Named::Cyclic("linear")).identity_without_decision(),
    ));
    free.push((
        ("a", Named::Cyclic("linear")),
        program("a", Named::Cyclic("linear")).identity_without_decision(),
    ));
    injective(&free, |item| item.0, |item| Some(item.1));

    // Attaching a decision changes the identity by the decision and the program it attaches to.
    let decision = || DecisionProgram {
        carrier: CarrierDemand::Mean,
        utility: DecisionProgram::utility_form(None),
        actions: 2,
        constraints: 0,
        chance_threshold: 0.95,
        utility_unit: None,
        contract_identity: None,
        information_value: None,
        scenario_source: None,
    };
    let estimate = program("a", Named::Imputation);
    let chain = program("a", Named::Chain("linear"));
    let attached = [
        Attached { imputation: true, actions: 2 },
        Attached { imputation: true, actions: 2 },
        Attached { imputation: true, actions: 3 },
        Attached { imputation: false, actions: 2 },
    ];
    injective(
        &attached,
        |item| *item,
        |item| {
            let mut decision = decision();
            decision.actions = item.actions;
            let base = if item.imputation { &estimate } else { &chain };
            base.with_decision(decision).map(|program| program.identity())
        },
    );
    let decided = estimate.with_decision(decision()).expect("no decision yet");
    assert_eq!(decided.identity_without_decision(), estimate.identity_without_decision());
    assert!(decided.decides_over(&estimate));
    assert!(decided.with_decision(decision()).is_none());
    assert!(!chain.with_decision(decision()).expect("no decision yet").decides_over(&estimate));
}

/// The tag `antecedent.lowered_program`, with no further suffix, is passed to
/// `CanonicalWriter` only from `encode_invariant`. Suffixed tags
/// (`antecedent.lowered_program.statistical.v3` and the rest) stay with their writers.
#[test]
fn lowered_program_tag_reaches_canonical_writer_only_from_encode_invariant() {
    let root = std::path::Path::new(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("src");
    let lowered = std::fs::read_to_string(root.join("planner/lowered.rs")).expect("lowered.rs");
    assert!(
        lowered.contains("const LOWERED_PROGRAM_TAG: &str = \"antecedent.lowered_program\";"),
        "LOWERED_PROGRAM_TAG is the bare program tag"
    );
    let mut files = Vec::new();
    collect_rust_sources(&root, &mut files);
    let mut callers = Vec::new();
    for path in &files {
        let source = std::fs::read_to_string(path).expect("rust source");
        for function in bare_lowered_program_tag_calls(&source) {
            callers.push((path.display().to_string(), function));
        }
    }
    assert_eq!(
        callers.len(),
        1,
        "bare tag reaches CanonicalWriter only from encode_invariant; found {callers:?}"
    );
    assert!(callers[0].0.ends_with("planner/lowered.rs"), "{}", callers[0].0);
    assert_eq!(callers[0].1, "encode_invariant");
}

fn collect_rust_sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let entries =
        std::fs::read_dir(dir).unwrap_or_else(|error| panic!("read {}: {error}", dir.display()));
    for entry in entries {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            collect_rust_sources(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

/// Functions that pass the bare tag, or the constant that holds it, to `CanonicalWriter::new`.
fn bare_lowered_program_tag_calls(source: &str) -> Vec<String> {
    let needle = "CanonicalWriter::new";
    let mut from = 0;
    let mut found = Vec::new();
    while let Some(relative) = source[from..].find(needle) {
        let at = from + relative;
        from = at + needle.len();
        if line_comment_covers(source, at) {
            continue;
        }
        let rest = source[at + needle.len()..].trim_start();
        if !rest.starts_with('(') {
            continue;
        }
        let Some(argument) = first_call_argument(rest) else { continue };
        if is_bare_lowered_program_tag(argument) {
            found.push(enclosing_function(source, at).to_string());
        }
    }
    found
}

fn is_bare_lowered_program_tag(argument: &str) -> bool {
    let argument = argument.trim();
    if argument == "LOWERED_PROGRAM_TAG" || argument == "&LOWERED_PROGRAM_TAG" {
        return true;
    }
    let Some(text) = argument.strip_prefix('"').and_then(|rest| rest.strip_suffix('"')) else {
        return false;
    };
    !text.contains('\\') && text == "antecedent.lowered_program"
}

fn first_call_argument(call: &str) -> Option<&str> {
    let inside = call.strip_prefix('(')?;
    let mut depth = 0_i32;
    let mut in_string = false;
    let mut escape = false;
    for (index, ch) in inside.char_indices() {
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '(' => depth += 1,
            ')' | ',' if depth == 0 => return Some(inside[..index].trim()),
            ')' => depth -= 1,
            _ => {}
        }
    }
    None
}

fn enclosing_function(source: &str, index: usize) -> &str {
    let mut name = "<outside a function>";
    let mut rest = &source[..index];
    while let Some(at) = rest.find("fn ") {
        let absolute = source[..index].len() - rest.len() + at;
        let boundary = absolute == 0 || {
            let previous = source.as_bytes()[absolute - 1];
            !previous.is_ascii_alphanumeric() && previous != b'_'
        };
        if boundary && !line_comment_covers(source, absolute) {
            let after = &source[absolute + 3..];
            let end = after
                .find(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
                .unwrap_or(after.len());
            if end > 0 {
                name = &after[..end];
            }
        }
        rest = &rest[at + 3..];
    }
    name
}

fn line_comment_covers(source: &str, index: usize) -> bool {
    let line_start = source[..index].rfind('\n').map_or(0, |newline| newline + 1);
    let line = &source[line_start..index];
    let bytes = line.as_bytes();
    let mut in_string = false;
    let mut escape = false;
    let mut cursor = 0;
    while cursor + 1 < bytes.len() {
        if in_string {
            if escape {
                escape = false;
            } else if bytes[cursor] == b'\\' {
                escape = true;
            } else if bytes[cursor] == b'"' {
                in_string = false;
            }
        } else if bytes[cursor] == b'"' {
            in_string = true;
        } else if bytes[cursor] == b'/' && bytes[cursor + 1] == b'/' {
            return true;
        }
        cursor += 1;
    }
    false
}
