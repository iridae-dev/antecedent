//! Entries refuse what their documentation rules out and accept the control that differs in that
//! one value: a bridge derives only from a claim of its declared source quantity and a usable
//! standard error.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "fixtures are written out in full"
)]

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::PreparedScientificBridge;
use antecedent::analysis::claim_decision_programs::{ContractSource, compile_contract_decision};
use antecedent::analysis::{PreparedStudy, StatisticalPreparedState, StudyBuilder};
use antecedent::prelude::*;
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, BridgeSource, QuantityClass, ValueKind,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, QuantityRole, ReasoningView,
    ScientificQuantity, SlotAvailability,
};
use antecedent_core::{
    ContractIdentities, DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog,
    EvidenceKind, EvidenceRegime, RegimeBinding, RegimeId, RegimeKind, SamplingDesign,
    SemanticDigest, TargetSampling, VariableCoordinate, VariableDomain,
};
use antecedent_design::decision_eval::{MeanEstimate, MeanSource};
use antecedent_design::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_estimate::{EmpiricalTableOptions, RegimeSample, StatisticalTransportInput};
use antecedent_expr::{Assignment, ExactEvaluationLimits, InterventionAssignment};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    CatalogTransportResult, ClassicalTransportQuery, SidLimits, identify_catalog_transport,
};

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "probability".into(),
        population_id: "panel".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "uptake".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

#[test]
fn gaussian_reconciliation_checks_names_and_preserves_coherence() {
    use antecedent::analysis::declared_law::reconcile_gaussian;
    use antecedent::analysis::nowcast::{
        ErrorCovarianceDeclaration, ReconciliationDeclaration, StructureRow,
    };
    use antecedent_io_core::quantity_wire::ScientificQuantityWire;

    let quantities: Vec<_> = ["total", "a", "b"]
        .into_iter()
        .map(|name| ScientificQuantityWire::from(&quantity(name)))
        .collect();
    let law = serde_json::json!({
        "quantities": quantities, "mean": [4.0, 1.0, 2.0],
        "covariance": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "reading": "observational", "subject": "outcome", "basis": "predictive",
    })
    .to_string();
    let mut plan = ReconciliationDeclaration {
        bottom: vec!["a".into(), "b".into()],
        aggregates: vec![StructureRow::sum_of("total", &["a", "b"])],
        covariance: ErrorCovarianceDeclaration::Identity,
        draws: 16,
        seed: 7,
    };
    let ctx = ExecutionContext::for_tests(0);
    let result = reconcile_gaussian(&law, &plan, &ctx).unwrap();
    assert_eq!(result.draws().len(), 16);
    for row in result.draws().values().chunks_exact(3) {
        assert!((row[0] - (row[1] + row[2])).abs() < 1e-9, "{row:?}");
    }
    plan.bottom[1] = "unknown".into();
    assert!(reconcile_gaussian(&law, &plan, &ctx).is_err());
}

fn claim(value: f64) -> ClaimEnvelope {
    ClaimEnvelope::new(
        digest(1),
        ContractIdentities::new(
            digest(10),
            digest(11),
            Some(digest(12)),
            Some(digest(13)),
            digest(14),
            digest(15),
            digest(16),
        ),
        ClaimKind::Point,
        Some(value),
        Some(Arc::from("probability")),
        ReasoningView::new(
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
        ),
        ClaimDomains::new(
            DomainStatus::Identified,
            DomainStatus::Supported,
            DomainStatus::Evaluated,
        ),
        None,
        [Arc::<str>::from("prior:p0")],
    )
}

fn affine_contract() -> BridgeContract {
    BridgeContract {
        kind: BridgeKind::PreferenceRealizedBehavior,
        source: BridgeEndpoint {
            quantity: quantity("survey:intent"),
            class: QuantityClass::StatedPreference,
        },
        target: BridgeEndpoint {
            quantity: quantity("behavior:uptake"),
            class: QuantityClass::RealizedBehavior,
        },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope {
            population_id: "panel".into(),
            regime_id: "observational".into(),
        },
        mapping: BridgeMapping::Affine { intercept: 0.1, slope: 0.6 },
        assumptions: vec![BridgeAssumption {
            id: "linkage".into(),
            kind: AssumptionKind::BehavioralLinkage,
            statement: "stated intent maps to uptake by the declared line".into(),
            evidence: Some("linkage-study:2023".into()),
        }],
        transport: None,
        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    }
}

/// A bridge derives from a claim of its own source quantity: an affine line of intercept 0.1 and
/// slope 0.6 maps 0.5 to 0.4. A claim of another quantity, or a negative or non-finite standard
/// error, is refused; the control differs only in that value.
#[test]
fn s9_a_bridge_refuses_a_foreign_source_quantity_and_an_unusable_standard_error() {
    let contract = affine_contract();
    let bridge = PreparedScientificBridge::prepare(contract.clone()).expect("a supported bridge");
    let envelope = claim(0.5);
    let own = BridgeSource { claim: &envelope, quantity: &contract.source.quantity };
    let derived = bridge.derive_with_standard_error(&own, Some(0.05)).expect("the control derives");
    assert!((derived.bridged().value - 0.4).abs() < 1e-12);

    let other = quantity("survey:other");
    let foreign = BridgeSource { claim: &envelope, quantity: &other };
    assert!(bridge.derive_with_standard_error(&foreign, Some(0.05)).is_err());
    assert!(bridge.derive_with_standard_error(&own, Some(-0.05)).is_err());
    assert!(bridge.derive_with_standard_error(&own, Some(f64::NAN)).is_err());
}

fn v(id: u32) -> VariableId {
    VariableId::from_raw(id)
}

fn coordinates() -> [VariableCoordinate; 2] {
    [0, 1].map(|n| VariableCoordinate {
        variable: v(n),
        domain: VariableDomain::Binary,
        unit: None,
    })
}

fn sample(x: i64, y0: usize, y1: usize) -> RegimeSample {
    let y = std::iter::repeat_n(Some(0.0), y0).chain(std::iter::repeat_n(Some(1.0), y1)).collect();
    RegimeSample {
        population: Arc::from("source"),
        regime: RegimeId::from_raw(0),
        snapshot_identity: Arc::from("v1"),
        interventions: Arc::from([InterventionAssignment {
            variable: v(0),
            value: Value::Int64(x),
        }]),
        columns: BTreeMap::from([(v(1), y)]),
    }
}

fn prepared_transport(ctx: &ExecutionContext) -> PreparedStudy<StatisticalPreparedState> {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, []).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let catalog = EvidenceCatalog::try_new(
        [
            Environment::try_new("source", coordinates(), []).unwrap(),
            Environment::try_new("target", coordinates(), []).unwrap(),
        ],
        [EvidenceRegime::try_new(
            RegimeId::from_raw(0),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [v(0)],
            [],
            [v(1)],
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap()],
        [RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from("v1"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        Some(TargetSampling::RepresentativeSample),
    )
    .unwrap();
    let CatalogTransportResult::Identified(functional) =
        identify_catalog_transport(&diagram, &query, &catalog, SidLimits::default(), ctx).unwrap()
    else {
        panic!("a catalog-bound statistical transport");
    };
    StudyBuilder::statistical_transport(
        diagram,
        *functional,
        StatisticalTransportInput {
            supplied: Vec::new(),
            samples: vec![sample(0, 25, 25), sample(1, 20, 80)],
        },
        Assignment::from_pairs([(v(0), Value::Int64(1))]),
        ExactEvaluationLimits::default(),
        EmpiricalTableOptions { bootstrap_replicates: 40, ..EmpiricalTableOptions::default() },
        ctx,
    )
    .unwrap()
}

/// A statistical transport estimates only under the execution identity it was prepared with: an
/// identity that is not the frozen one is refused as stale, and the control with the frozen
/// identity returns the plug-in 80 successes in 100 rows, 0.8.
#[test]
fn s9_a_statistical_transport_refuses_a_stale_execution_identity_and_answers_the_frozen_one() {
    let ctx = ExecutionContext::for_tests(7);
    let study = prepared_transport(&ctx);
    let frozen = study.inspect().identities.execution;
    assert!(study.estimate_checked("not-the-frozen-execution-identity", &ctx).is_err());
    let result = study.estimate_checked(&frozen, &ctx).expect("the frozen identity estimates");
    let mean = result.distribution().mean(v(1)).expect("P(Y=1)");
    assert!((mean - 0.8).abs() < 1e-12, "{mean}");
}

fn mean_quantity(index: usize) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: format!("m{index}"),
        variable_name: format!("m{index}"),
        role: QuantityRole::Utility,
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn mean_contract() -> (DecisionContract, MeanSource) {
    let action = |index: usize| DecisionAction {
        id: format!("a{index}"),
        kind: ActionKind::Intervention,
        inputs: vec![mean_quantity(index)],
        utility: UtilityExpr::Input(0),
    };
    let contract = DecisionContract {
        actions: vec![action(0), action(1)],
        utility_units: "u".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "pop".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let source = MeanSource {
        coordinates: vec![mean_quantity(0), mean_quantity(1)],
        means: vec![1.0, 2.0],
        estimate: MeanEstimate::Posterior,
        provider_id: "provider".into(),
        snapshot_id: "snapshot".into(),
        causal_contract_id: "contract".into(),
        rng_id: "none".into(),
    };
    (contract, source)
}

/// A contract decision evaluates its contract on a mean source that supplies every coordinate an
/// action reads: means 1 and 2 under a posterior-expected-utility criterion choose the second
/// action. A source that supplies only the first coordinate cannot answer and is refused.
#[test]
fn s9_a_contract_decision_refuses_a_mean_source_missing_an_action_coordinate() {
    arrival::a_point_only_arrival_refuses_a_law_demand();
    let (contract, source) = mean_contract();
    let ctx = ExecutionContext::for_tests(3);
    let compiled =
        compile_contract_decision(contract.clone(), ContractSource::Means(source.clone()), &ctx)
            .expect("the control compiles");
    let control = compiled.execute(&ctx).expect("the control evaluates");
    assert_eq!(control.actions.len(), 2);

    let mut short = source;
    short.coordinates.truncate(1);
    short.means.truncate(1);
    let refused = match compile_contract_decision(contract, ContractSource::Means(short), &ctx) {
        Err(_) => true,
        Ok(compiled) => compiled.execute(&ctx).is_err(),
    };
    assert!(refused);
}

/// The mechanism-revision entries read fitted linear mechanisms in one population: a pooled
/// set's joint law needs more draws than it has columns, and a stack draws at least one row.
mod revision {
    use antecedent::analysis::mechanism_revision::{
        JointBetweenSpec, JointMemberSpec, JointPoolingSpec, JointWithinSpec,
    };
    use antecedent::{
        DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
        MechanismPoolingRequest, MechanismRevisionSession, MechanismSource, PoolingMemberSpec,
        RevisionOptions, StackCandidate, StackValidation, StackingConfig, StudyBuilder,
    };
    use antecedent_contract::evidence_ledger::{
        ObservationId, SourceDeclaration, SourceId, SourceKind,
    };
    use antecedent_contract::mechanism_revision::{
        EvidenceMembership, EvidenceRole, RevisionContext,
    };
    use antecedent_contract::{
        MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
    };
    use antecedent_core::ExecutionContext;
    use antecedent_model::compose::pooling::{ContinuityHandling, Exchangeability, TauTreatment};
    use antecedent_model::compose::{
        Domain, MechanismUncertainty, ParameterTerm, SampleTable, UncertaintyMeaning,
    };

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(5)
    }

    fn quantity(variable: &str, population: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: variable.into(),
            role: if variable == "X" { QuantityRole::Treatment } else { QuantityRole::Outcome },
            units: "u".into(),
            population_id: population.into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "realization".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    fn linear(
        variable: &str,
        population: &str,
        intercept: f64,
        parents: &[(&str, f64)],
        artifact: &str,
        evidence: SourceId,
        uncertainty: Option<MechanismUncertainty>,
    ) -> MechanismInput {
        MechanismInput {
            declaration: MechanismDeclaration {
                output: quantity(variable, population),
                parents: parents.iter().map(|(p, _)| quantity(p, population)).collect(),
                conditioning_variable_ids: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
                origin: MechanismOriginKind::Fitted,
                artifact_id: artifact.into(),
                evidence_id: evidence.to_hex(),
                latent_causes: Vec::new(),
            },
            source: MechanismSource::FittedLinear {
                intercept,
                sigma: 1.0,
                coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
            },
            output_support: Domain::Real,
            parent_domains: parents.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
            uncertainty,
            latent_loadings: Vec::new(),
        }
    }

    fn law(variance: f64) -> MechanismUncertainty {
        MechanismUncertainty {
            meaning: UncertaintyMeaning::SamplingDistribution,
            parameters: vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
            covariance: vec![variance, 0.0, 0.0, variance],
        }
    }

    fn request(mechanisms: Vec<MechanismInput>) -> MechanismCompositionRequest {
        let edges = mechanisms
            .iter()
            .flat_map(|m| {
                m.declaration
                    .parents
                    .iter()
                    .map(|p| (p.variable_id.clone(), m.declaration.output.variable_id.clone()))
            })
            .collect();
        MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            edges,
            admissions: Vec::new(),
            dependence: DependenceInput::IndependentByDesign {
                justification: "estimated from disjoint evidence".into(),
            },
            admit_declared_mechanisms: false,
        }
    }

    fn source(
        ledger: &mut EvidenceLedgerSession,
        label: &str,
        rows: std::ops::Range<u64>,
    ) -> SourceId {
        ledger
            .add_source(
                SourceDeclaration::new(label, SourceKind::ObservationSet).with_observations(
                    rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes())),
                ),
            )
            .unwrap()
    }

    struct Sources {
        ledger: EvidenceLedgerSession,
        root: SourceId,
        first: SourceId,
        second: SourceId,
        valid: SourceId,
    }

    fn sources() -> Sources {
        let mut ledger = StudyBuilder::evidence_ledger();
        let first = source(&mut ledger, "first fit", 0..100);
        let second = source(&mut ledger, "second fit", 100..200);
        let valid = source(&mut ledger, "held-out", 200..300);
        let root = source(&mut ledger, "root fit", 400..500);
        Sources { ledger, root, first, second, valid }
    }

    /// A joint partial pooling of one outcome mechanism and a specialization of it.
    #[test]
    fn s9_a_pooled_joint_law_refuses_a_draw_count_not_above_its_columns() {
        let fx = sources();
        let covariance = [0.01, 0.0, 0.0, 0.04];
        let parent = linear(
            "Y",
            "pop",
            0.5,
            &[("X", 0.2)],
            "fit:Y",
            fx.first,
            Some(MechanismUncertainty {
                meaning: UncertaintyMeaning::SamplingDistribution,
                parameters: vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
                covariance: covariance.to_vec(),
            }),
        );
        let composition = StudyBuilder::mechanism_composition(
            request(vec![linear("X", "pop", 0.0, &[], "fit:X", fx.root, None), parent]),
            &ctx(),
        )
        .unwrap();
        let mut session = MechanismRevisionSession::introduce(composition).unwrap();
        let first = session.version_of("Y").unwrap();
        let child = linear(
            "Y",
            "pop_1",
            0.9,
            &[("X", 0.6)],
            "fit:Y:1",
            fx.second,
            Some(MechanismUncertainty {
                meaning: UncertaintyMeaning::SamplingDistribution,
                parameters: vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
                covariance: covariance.to_vec(),
            }),
        );
        let second = session
            .specialize(
                "Y",
                RevisionContext {
                    population_id: "pop_1".into(),
                    regime_id: "observational".into(),
                },
                child,
                &RevisionOptions::default(),
            )
            .unwrap()
            .versions()[0];
        let member = |version, evidence| PoolingMemberSpec {
            version,
            evidence: vec![evidence],
            row_counts: Vec::new(),
            log_sigma_standard_error: None,
        };
        let joint_member = || JointMemberSpec {
            more_versions: Vec::new(),
            within: JointWithinSpec::Supplied(covariance.to_vec()),
            evidence_dependence: None,
        };
        let pooled: antecedent::PooledMechanismSet = session
            .pool(
                &MechanismPoolingRequest {
                    parent: member(first, fx.first),
                    children: vec![member(second, fx.second)],
                    exchangeability: Exchangeability::ParentAndChildren,
                    assumption_id: Some("exchangeable".into()),
                    tau: TauTreatment::Reml,
                    continuity: ContinuityHandling::Refuse,
                    joint: Some(JointPoolingSpec {
                        coordinates: None,
                        between: JointBetweenSpec::Fixed(vec![0.02, 0.0, 0.0, 0.04]),
                        covariance_id: "between".into(),
                        members: vec![joint_member(), joint_member()],
                    }),
                },
                &fx.ledger,
                &ctx(),
            )
            .unwrap();
        // Two members of two coordinates are four columns: more rows than that are drawn, no
        // more than that are refused.
        let law = pooled.joint_law(&[0, 1], 3000, &ctx()).expect("the control draws");
        assert_eq!(law.shape(), [3000, 4]);
        assert!(pooled.joint_law(&[0, 1], 4, &ctx()).is_err());
        assert!(pooled.joint_law(&[0, 1], 3, &ctx()).is_err());
    }

    /// A stack draws at least one row from its mixture of alternatives.
    #[test]
    fn s9_a_stacked_composition_refuses_a_sample_of_no_rows() {
        let fx = sources();
        let build = |slope: f64, artifact: &str, evidence| {
            linear("Y", "pop", 0.0, &[("X", slope)], artifact, evidence, Some(law(0.01)))
        };
        let composition = StudyBuilder::mechanism_composition(
            request(vec![
                linear("X", "pop", 0.0, &[], "fit:X", fx.root, None),
                build(1.0, "fit:Y", fx.first),
            ]),
            &ctx(),
        )
        .unwrap();
        let mut session = MechanismRevisionSession::introduce(composition).unwrap();
        let alternative = session
            .add_alternative("Y", build(2.0, "fit:Y:alt", fx.second), &RevisionOptions::default())
            .unwrap()
            .versions()[0];
        let current = session.version_of("Y").unwrap();
        let first = session.composition().unwrap().clone();
        let second = session.composition_with(&[alternative], &ctx()).unwrap();
        let stacked: antecedent::StackedMechanismComposition = session
            .stack(
                vec![
                    StackCandidate {
                        label: "first".into(),
                        composition: first,
                        version: Some(current),
                    },
                    StackCandidate {
                        label: "second".into(),
                        composition: second,
                        version: Some(alternative),
                    },
                ],
                StackValidation::Gaussian(SampleTable {
                    variables: vec!["X".into(), "Y".into()],
                    columns: vec![vec![1.0, 1.0], vec![1.0, 2.0]],
                }),
                vec![
                    EvidenceMembership::new(EvidenceRole::Fit, [fx.first, fx.second]),
                    EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
                ],
                &fx.ledger,
                StackingConfig::new(60, 3),
                &ctx(),
            )
            .unwrap();
        let table = stacked.sample(&[("X", 1.0)], 64, &ctx()).expect("the control draws");
        assert_eq!(table.columns[0].len(), 64);
        assert!(stacked.sample(&[("X", 1.0)], 0, &ctx()).is_err());
    }
}

/// An independently replayed arrival of a fixed trial: its evidence compiles under the decision
/// contract it was ranked for, and a point-only source cannot satisfy a contract that demands a
/// law.
mod arrival {
    use std::sync::Arc;

    use antecedent::analysis::checked_arrival_decision::{
        ArrivalCurrentness, CheckedArrivalEvidence, checked_fixed_trial_arrival_expecting,
    };
    use antecedent::analysis::design_ranking::{DesignRankingRequestWire, evaluate};
    use antecedent::analysis::proposal_arrival::{ArrivalArtifact, ArrivalRequest};
    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_core::{
        DependenceGroup, Environment, EvidenceCatalog, EvidenceKind, ExecutionContext,
        RegimeBinding, SamplingDesign, VariableCoordinate, VariableDomain, VariableId,
    };
    use antecedent_design::RepairFamily;
    use antecedent_design::decision_contract::{
        ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
        UtilityExpr,
    };
    use antecedent_design::decision_eval::Verdict;
    use antecedent_design::{
        DurableStudyCandidate, ExpectedEvidence, RepairFamilyRef, RepairLimits, RepairObjective,
        RepairReportArtifact, StudyCostDeclaration, StudyKind, UnitRules, repair,
    };
    use antecedent_expr::{DiscreteAxis, ExactDiscreteLaw, LawTolerance};
    use antecedent_graph::{Admg, DenseNodeId};
    use antecedent_io::RetainedArtifactIdentity;
    use antecedent_io::exact_law_wire::ExactLawWire;
    use antecedent_io::query_wire::ValueWire;
    use antecedent_io::transport_catalog_wire::EvidenceCatalogWire;
    use serde_json::json;

    fn v(i: u32) -> VariableId {
        VariableId::from_raw(i)
    }

    fn candidate() -> DurableStudyCandidate {
        DurableStudyCandidate {
            label: "arrive-experiment".into(),
            kind: StudyKind::Experiment,
            population: "source".into(),
            interventions: Arc::from([v(0)]),
            measured: Arc::from([v(1)]),
            joint_measurement: true,
            sample_size: 200,
            recruitment: "independent patients".into(),
            timing: "baseline".into(),
            unit_rules: UnitRules {
                unit: "patient".into(),
                cluster: None,
                whole_cluster_sampling: false,
            },
            cost: StudyCostDeclaration {
                units: 1,
                unit_label: "utility".into(),
                sample_budget: 200,
            },
            feasible: true,
            feasibility_notes: Arc::from([Arc::from(
                "antecedent.experiment_assignment.v1:independent_fixed",
            )]),
            expected_evidence: Arc::from([ExpectedEvidence {
                population: "source".into(),
                interventions: Arc::from([v(0)]),
                intervention_values: Arc::from([]),
                conditioned_on: Arc::from([]),
                measured: Arc::from([v(1)]),
                distribution: antecedent_core::DistributionAvailability::Joint,
            }]),
            external_provider: None,
        }
    }

    fn law(rid: antecedent_core::RegimeId, active: bool) -> ExactLawWire {
        let counts: Vec<u64> = if active { vec![20, 80] } else { vec![80, 20] };
        ExactLawWire::from_law(
            &ExactDiscreteLaw::try_empirical(
                "source",
                rid,
                vec![antecedent_expr::InterventionAssignment {
                    variable: v(0),
                    value: antecedent_core::Value::Int64(i64::from(active)),
                }],
                vec![DiscreteAxis {
                    variable: v(1),
                    values: Arc::from([
                        antecedent_core::Value::Int64(0),
                        antecedent_core::Value::Int64(1),
                    ]),
                }],
                counts.iter().map(|x| *x as f64 / 100.).collect::<Vec<_>>(),
                "arrived-1",
                LawTolerance::default(),
            )
            .unwrap()
            .with_empirical_counts(counts)
            .unwrap(),
        )
    }

    fn contract(criterion: DecisionCriterion) -> DecisionContract {
        let state = ScientificQuantity {
            variable_id: "y".into(),
            variable_name: "y".into(),
            role: QuantityRole::Outcome,
            units: "rate".into(),
            population_id: "source".into(),
            regime_id: "contrast:do(x=1)-do(x=0)".into(),
            horizon: 0,
            functional_id: "mean_difference".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        };
        DecisionContract {
            actions: vec![
                DecisionAction {
                    id: "wait".into(),
                    kind: ActionKind::Intervention,
                    inputs: vec![state.clone()],
                    utility: UtilityExpr::product(UtilityExpr::Const(0.0), UtilityExpr::Input(0)),
                },
                DecisionAction {
                    id: "act".into(),
                    kind: ActionKind::Intervention,
                    inputs: vec![state],
                    utility: UtilityExpr::Input(0),
                },
            ],
            utility_units: "utility".into(),
            criterion,
            constraints: vec![],
            target_population: "source".into(),
            horizon: 0,
            structural_policy: StructuralPolicy::ReportOnly,
        }
    }

    fn fixture(contract: &DecisionContract, ctx: &ExecutionContext) -> (Vec<u8>, Vec<u8>, String) {
        let mut graph = Admg::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let family = antecedent_design::HedgeRepairFamily::try_new(
            graph,
            v(0),
            v(1),
            "source",
            [v(0), v(1)],
        )
        .unwrap();
        let study = candidate();
        let report = repair(
            &family,
            std::slice::from_ref(&study),
            RepairObjective::MinimizeCost,
            RepairLimits::default(),
            ctx,
        )
        .unwrap();
        let repair_artifact = RepairReportArtifact::build(
            RepairFamilyRef::Hedge(&family),
            std::slice::from_ref(&study),
            &report,
        )
        .unwrap()
        .with_variable_names(vec!["x".into(), "y".into()])
        .unwrap();
        let id = study.semantic_id().to_string();
        let state = antecedent_io::quantity_wire::ScientificQuantityWire::from(
            &contract.actions[0].inputs[0],
        );
        let declaration: DesignRankingRequestWire = serde_json::from_value(json!({
            "decision":{"contract_identity":contract.identity().unwrap(),"state_quantity":state,
              "utility_unit":"utility","action_ids":["wait","act"],"intercepts":[0.,0.],
              "slopes":[0.,1.],"prior":{"kind":"draws","states":[0.25,0.75]}},
            "candidates":[{"semantic_id":id,"sample_size":200,"cost":{"amount":1.,"unit":"utility"},
              "signal":{"prior_id":"decision-prior","state_quantity":state,"observation_quantity":state,
                "rng_seed":3,"evidence_lineage":["prior-study"],"conditional_independence":"iid_given_state"},
              "provider":{"kind":"binomial"}}],"rng_seed":3
        }))
        .unwrap();
        let ranking = evaluate(declaration, ctx).unwrap().export("rank").unwrap();
        let mut regimes = family.hypothetical_regimes(&[&study]).unwrap();
        regimes[0].evidence_kind = EvidenceKind::Available;
        let rid = regimes[0].id;
        let coord = |i| VariableCoordinate {
            variable: v(i),
            domain: VariableDomain::Binary,
            unit: Some("rate".into()),
        };
        let catalog = EvidenceCatalog::try_new(
            [Environment::try_new("source", [coord(0), coord(1)], []).unwrap()],
            regimes,
            [RegimeBinding {
                dataset_identity: Some("arrived-data".into()),
                regime: rid,
                snapshot_identity: "arrived-1".into(),
                schema_names: Arc::from(["y".into()]),
                sampling: SamplingDesign::Independent,
                weights: None,
                dependence: DependenceGroup::IndependentStudies,
            }],
            None,
        )
        .unwrap();
        let mut request = ArrivalRequest {
            repair_artifact: repair_artifact.to_bytes("repair").unwrap(),
            ranking_artifact: ranking,
            candidate_id: id,
            catalog: EvidenceCatalogWire::from_catalog(&catalog),
            base_laws: vec![],
            arrived_laws: vec![law(rid, false), law(rid, true)],
            assignment: vec![(0, ValueWire::Int64(1))],
            operations: 100_000,
            depth: 128,
            support_rows: 1024,
            independent_fixed_assignment: true,
        };
        let active = ArrivalArtifact::produce(request.clone(), ctx).unwrap();
        request.assignment[0].1 = ValueWire::Int64(0);
        let control = ArrivalArtifact::produce(request, ctx).unwrap();
        (active.to_bytes().unwrap(), control.to_bytes().unwrap(), active.result.proposal_identity)
    }

    fn carrier(contract: &DecisionContract, ctx: &ExecutionContext) -> CheckedArrivalEvidence {
        let (active, control, proposal) = fixture(contract, ctx);
        checked_fixed_trial_arrival_expecting(
            &active,
            &control,
            &RetainedArtifactIdentity::of_bytes(&active),
            &RetainedArtifactIdentity::of_bytes(&control),
            &proposal,
            ctx,
        )
        .unwrap()
    }

    /// A posterior-expected-utility contract compiles from the replayed arrival and chooses the
    /// action; a threshold-probability contract demands a law the arrival's point does not supply.
    pub fn a_point_only_arrival_refuses_a_law_demand() {
        let ctx = ExecutionContext::for_tests(3);
        let linear = contract(DecisionCriterion::PosteriorExpectedUtility);
        let compiled = carrier(&linear, &ctx).compile(linear, &ctx).expect("the control compiles");
        assert_eq!(compiled.currentness(), ArrivalCurrentness::NotChecked);
        let direct = compiled.program().execute(&ctx).unwrap();
        assert!(matches!(direct.verdict, Verdict::UniquelyOptimal(ref action) if action == "act"));
        let nonlinear = contract(DecisionCriterion::ThresholdProbability { threshold: 0.1 });
        assert!(carrier(&nonlinear, &ctx).compile(nonlinear, &ctx).is_err());
    }
}

/// Selecting the claim of an identification takes the estimand the identification lists: an
/// identification that lists none is refused, and one that lists a single estimand selects it;
/// the control differs only in whether an estimand is listed.
#[test]
fn s9_select_claim_refuses_an_identification_with_no_estimand_and_selects_the_listed_one() {
    let query = antecedent_core::AverageEffectQuery::binary_ate(
        antecedent_core::VariableId::from_raw(0),
        antecedent_core::VariableId::from_raw(1),
    );
    let failed = antecedent_identify::IdentificationResult::not_identified(
        antecedent_core::CausalQuery::average_effect(query.clone()),
        antecedent_identify::DerivationTrace::default(),
        antecedent_core::AssumptionSet::new(),
        antecedent_identify::IdentificationPerformanceRecord::default(),
    );
    let refused = antecedent::strategy_table::select_claim(
        failed,
        antecedent::EstimatorId::LinearAdjustmentAte,
    )
    .expect_err("an identification with no estimand selects no claim");
    assert!(format!("{refused:?}").contains("no estimand"), "{refused:?}");

    let mut graph = antecedent_graph::Admg::with_variables(2);
    graph
        .insert_directed(
            antecedent_graph::DenseNodeId::from_raw(0),
            antecedent_graph::DenseNodeId::from_raw(1),
        )
        .expect("a directed edge");
    let prepared = antecedent_identify::IdIdentifier::new().prepare(&graph).expect("prepared");
    let mut workspace = antecedent_identify::IdentificationWorkspace::default();
    let identified = antecedent_identify::IdIdentifier::new()
        .identify_ate(&prepared, &query, &mut workspace)
        .expect("a single directed edge is identified");
    assert_eq!(identified.estimands.len(), 1);
    let (claim, estimand) = antecedent::strategy_table::select_claim(
        identified,
        antecedent::EstimatorId::LinearAdjustmentAte,
    )
    .expect("the listed estimand is selected");
    assert_eq!(claim.estimands.len(), 1);
    drop(estimand);
}

fn measurement_bridge_contract() -> BridgeContract {
    let mut contract = affine_contract();
    contract.source.quantity = quantity("latent:prevalence");
    contract
}

/// The measurement-prevalence bridge producer takes a retained measurement artifact: bytes that
/// are not the retained artifact's own and bytes that are no measurement model are each refused,
/// and nothing is derived.
#[test]
#[allow(deprecated, reason = "the direct entry is the surface under test")]
fn s9_a_measurement_bridge_refuses_bytes_that_are_no_retained_measurement_artifact() {
    use antecedent::analysis::MeasurementAnalysisBinding;
    use antecedent::analysis::scientific_bridge_measurement::derive_measurement_bridge_expecting;
    use antecedent_core::measurement_model::{MeasurementModel, RepresentationVersion};
    use antecedent_io::RetainedArtifactIdentity;

    let contract = measurement_bridge_contract();
    let bridge = PreparedScientificBridge::prepare(contract.clone()).expect("a supported bridge");
    let binding = MeasurementAnalysisBinding::for_construct(
        &contract.source.quantity,
        None,
        RepresentationVersion { coordinate_system_id: "sensor".into(), version: 1 },
    );
    let models: &[MeasurementModel] = &[];
    let expected = "0".repeat(64);
    let bytes = b"not a measurement artifact".to_vec();
    let own = RetainedArtifactIdentity::of_bytes(&bytes);
    let foreign = RetainedArtifactIdentity::of_bytes(b"another artifact");
    for retained in [&own, &foreign] {
        let refused = derive_measurement_bridge_expecting(
            &bridge, &bytes, retained, &expected, models, None, &binding, &expected,
        );
        assert!(refused.is_err(), "bytes that are no measurement artifact derived a bridge");
    }
    let empty = derive_measurement_bridge_expecting(
        &bridge,
        &[],
        &RetainedArtifactIdentity::of_bytes(&[]),
        &expected,
        models,
        None,
        &binding,
        &expected,
    );
    assert!(empty.is_err(), "empty bytes derived a bridge");
}

fn draw_quantity(variable: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "adults".into(),
        regime_id: "do(t=1)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn draw_contract() -> BridgeContract {
    BridgeContract {
        kind: BridgeKind::SurrogateTerminalOutcome,
        source: BridgeEndpoint {
            quantity: draw_quantity("trial:biomarker", "mmol_per_l"),
            class: QuantityClass::SurrogateEndpoint,
        },
        target: BridgeEndpoint {
            quantity: draw_quantity("trial:survival", "log_hazard"),
            class: QuantityClass::TerminalOutcome,
        },
        source_value: ValueKind::Posterior,
        target_value: ValueKind::Posterior,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping: BridgeMapping::Affine { intercept: 0.5, slope: 2.0 },
        assumptions: vec![BridgeAssumption {
            id: "validation".into(),
            kind: AssumptionKind::SurrogateValidation,
            statement: "the surrogate is validated at the trial level".into(),
            evidence: Some("meta-analysis:ckd-2024".into()),
        }],
        transport: None,
        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    }
}

fn draw_table() -> antecedent_io::distribution_artifact::DistributionArtifact {
    use antecedent_io::distribution_artifact::{
        DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
        DistributionProvenance, DistributionTrust, DrawAlignment,
    };
    use antecedent_io::quantity_wire::DistributionMeaningWire;

    let rows = 200_usize;
    let source: Vec<f64> =
        (0..rows).map(|i| 1.0 + 0.6 * ((i as f64 + 0.5) / rows as f64 - 0.5)).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::CausalFunctionalPosterior,
        &[draw_quantity("trial:biomarker", "mmol_per_l"), draw_quantity("trial:cost", "usd")],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study-1".into(),
            provider_id: "posterior.provider".into(),
            rng_id: "seed:11".into(),
            snapshot_id: "snapshot-1".into(),
            causal_contract_id: "contract-1".into(),
        },
    )
    .expect("identity");
    let mut draws = Vec::with_capacity(rows * 2);
    for (i, value) in source.iter().enumerate() {
        draws.push(*value);
        draws.push(source[(i * 7) % rows]);
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .expect("table")
}

fn bridged_draws(
    contract: BridgeContract,
) -> antecedent::analysis::ScientificBridgeDistributionResult {
    antecedent::analysis::PreparedScientificBridgeDistribution::prepare(contract)
        .expect("a supported bridge of draws")
        .derive_in(&draw_table(), None, 21, &antecedent_core::ExecutionContext::for_tests(0))
        .expect("the draws bridge")
}

/// The interval of a bridge of posterior draws is published for an exact affine mapping at a level
/// inside (0, 1); a level outside it, a mapping with uncertain coefficients and a declared
/// source-mapping covariance are refused as outside the measured scope.
#[test]
#[allow(deprecated, reason = "the direct entry is the surface under test")]
fn s9_a_bridged_draws_interval_refuses_a_level_outside_the_unit_interval_and_an_unmeasured_mapping()
{
    let exact = bridged_draws(draw_contract());
    let interval = exact.bridged_interval(0.95).expect("the control publishes its interval");
    assert!(interval.lower < interval.upper);
    for level in [f64::NAN, 0.0, 1.0, -0.5, 1.5] {
        assert!(exact.bridged_interval(level).is_err(), "level {level} published an interval");
    }

    let mut uncertain = draw_contract();
    uncertain.mapping_uncertainty = Some(antecedent_contract::bridge::MappingUncertainty {
        id: "calibration-fit".into(),
        intercept_variance: 0.01,
        slope_variance: 0.04,
        intercept_slope_covariance: -0.005,
    });
    uncertain.source_dependence =
        Some(antecedent_contract::bridge::SourceMappingDependence::Independent {
            evidence: "the calibration fit and the draws share no sample".into(),
        });
    let refused = bridged_draws(uncertain)
        .bridged_interval(0.95)
        .expect_err("uncertain coefficients are outside the measured scope");
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::scientific_bridge::INTERVAL_SCOPE_OUTSIDE_MEASURED
    );

    let mut covaried = draw_contract();
    covaried.mapping_uncertainty = Some(antecedent_contract::bridge::MappingUncertainty {
        id: "calibration-fit".into(),
        intercept_variance: 0.01,
        slope_variance: 0.04,
        intercept_slope_covariance: -0.005,
    });
    covaried.source_dependence =
        Some(antecedent_contract::bridge::SourceMappingDependence::SlopeCovariance {
            covariance: 0.02,
            evidence: "shared-sample".into(),
        });
    let refused = bridged_draws(covaried)
        .bridged_interval(0.95)
        .expect_err("a declared covariance is outside the measured scope");
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::scientific_bridge::INTERVAL_SCOPE_OUTSIDE_MEASURED
    );
}
