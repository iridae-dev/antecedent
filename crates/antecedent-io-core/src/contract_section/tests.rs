//! Contract-section tests.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::ContractReason;
use super::consume::contract_seal_of;
use super::replay::{
    apply_moment_inverse, invert_linear_moments, replay_functional_response_grid,
    verify_nested_counterfactual_result,
};
use crate::identity::{
    ClaimIdentityWire, claim_digest, digest_wire, payload_digest, program_digest,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, CausalSchemaBuilder, IDENTITY_FORMAT, IdentityDomain,
    MeasurementSpec, RoleHint, SmallRoleSet, ValueType, VariableId,
};

use super::*;

use crate::expr_wire::ExprArenaWire;
use crate::query_wire::causal_query_to_wire;
use crate::{
    CausalQueryWire, IdentificationResultWire, RefutationReportWire,
    encode_analysis_result_artifact, encode_analysis_result_artifact_with_contract, schema_to_wire,
    to_cbor,
};

#[test]
fn cbor_eq_follows_encoded_bits_not_partial_eq() {
    assert_eq!(0.0, -0.0);
    assert!(!super::consume::cbor_eq(&0.0_f64, &-0.0_f64));
    let nan = f64::from_bits(0x7ff8_0000_0000_0001);
    assert_ne!(nan, nan);
    assert!(super::consume::cbor_eq(&nan, &nan));
}

#[test]
fn acceptance_ops_keep_historical_cbor_text() {
    for op in [
        super::consume::AcceptanceOp::Store,
        super::consume::AcceptanceOp::Forward,
        super::consume::AcceptanceOp::ReadBody,
        super::consume::AcceptanceOp::VerifyContract,
        super::consume::AcceptanceOp::InspectClaim,
        super::consume::AcceptanceOp::Bytes,
        super::consume::AcceptanceOp::AcceptAsClaim,
    ] {
        crate::convert::assert_cbor_text_code(op.as_str(), &op);
    }
}

#[test]
fn checked_response_grid_rejects_reordered_member_values() {
    use crate::{
        CheckedFunctionalResponseGridWire, CheckedFunctionalResponseMemberWire,
        FunctionalProgramWire, IdentificationProductWire, ResponseIdentificationWire,
        ResponseValueWire,
    };
    use antecedent_core::{ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery};

    let query = CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![0.0, 1.0].into()),
        ),
    }));
    let target = causal_query_to_wire(&query).unwrap();
    let empty_arena = ExprArenaWire {
        derivations: Vec::new(),
        var_sets: Vec::new(),
        interventions: Vec::new(),
        lists: Vec::new(),
        nodes: Vec::new(),
    };
    let member = CheckedFunctionalResponseMemberWire {
        grid_value_bits: 1.0f64.to_bits(), // Tampered order: this should be 0.0.
        query: CausalQueryWire::Response(
            crate::response_query_to_wire(&ResponseQuery::new(
                ResponseFunctional::InterventionResponse {
                    outcome: VariableId::from_raw(1),
                    interventions: vec![antecedent_core::Intervention::set(
                        VariableId::from_raw(0),
                        antecedent_core::Value::f64(0.0),
                    )]
                    .into(),
                },
            ))
            .unwrap(),
        ),
        identification: IdentificationProductWire {
            format: IDENTITY_FORMAT,
            status: "identified".into(),
            estimands: Vec::new(),
            arena: empty_arena.clone(),
            derivation_rules: Vec::new(),
            required_assumptions: Vec::new(),
            hedge: false,
            search_capped: false,
            envelope: None,
        },
        program: FunctionalProgramWire {
            arena: empty_arena,
            source: 0,
            executable: 0,
            variables: Vec::new(),
        },
    };
    let family = CheckedFunctionalResponseGridWire {
        format: 1,
        treatment: 0,
        outcome: 1,
        members: vec![member.clone(), member],
    };
    let reported = ResponseIdentificationWire::PointIdentified(ResponseValueWire::Surface {
        grid: vec![0.0, 1.0],
        dimension: 1,
        mean: vec![0.2, 0.8],
    });
    let laws = crate::DistributionFactorLawsWire {
        format: 1,
        provider: "empirical_table".into(),
        source_rows: 2,
        complete_case_rows: 2,
        missing_row_policy: "joint_complete_case".into(),
        domains: Vec::new(),
        requirements: Vec::new(),
        factors: Vec::new(),
    };
    assert_eq!(
        replay_functional_response_grid(
            &target,
            &family,
            &reported,
            &laws,
            &crate::distribution_replay::ReplayLimits::default()
        ),
        Err(ContractReason::ProgramFunctionalEffectResponseGridMemberValue)
    );
}

#[test]
fn an_explicit_response_grid_past_the_point_bound_is_refused_before_any_member_replays() {
    use crate::{CheckedFunctionalResponseGridWire, ResponseIdentificationWire, ResponseValueWire};
    use antecedent_core::{ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery};

    let bound = super::replay::MAX_RESPONSE_GRID_POINTS;
    let target_for = |points: usize| {
        let grid: Vec<f64> = (0..points).map(|index| index as f64).collect();
        let query = CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(grid.into()),
            ),
        }));
        causal_query_to_wire(&query).unwrap()
    };
    let family = CheckedFunctionalResponseGridWire {
        format: 1,
        treatment: 0,
        outcome: 1,
        members: Vec::new(),
    };
    let reported = ResponseIdentificationWire::PointIdentified(ResponseValueWire::Surface {
        grid: Vec::new(),
        dimension: 1,
        mean: Vec::new(),
    });
    let laws = crate::DistributionFactorLawsWire {
        format: 1,
        provider: "empirical_table".into(),
        source_rows: 2,
        complete_case_rows: 2,
        missing_row_policy: "joint_complete_case".into(),
        domains: Vec::new(),
        requirements: Vec::new(),
        factors: Vec::new(),
    };
    let limits = crate::distribution_replay::ReplayLimits::default();
    let replay = |points| {
        replay_functional_response_grid(&target_for(points), &family, &reported, &laws, &limits)
    };
    // One past the bound is a resource refusal; the bound itself reaches the member count.
    assert_eq!(replay(bound + 1), Err(ContractReason::FunctionalEffectResponseGridResourceLimit));
    assert_eq!(replay(bound), Err(ContractReason::ProgramFunctionalEffectResponseGridMemberCount));
}

/// Treatment and outcome candidates first, then any further continuous variables.
fn schema_and_query_for(names: &[&str]) -> (antecedent_core::CausalSchema, CausalQuery) {
    let mut builder = CausalSchemaBuilder::new();
    for (index, name) in names.iter().enumerate() {
        let role = match index {
            0 => SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
            1 => SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            _ => SmallRoleSet::empty(),
        };
        builder
            .add_variable(
                *name,
                ValueType::Continuous,
                role,
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let query = CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(
        VariableId::from_raw(0),
        VariableId::from_raw(1),
    ));
    (schema, query)
}

#[test]
fn regime_digests_follow_ciborium_at_column_boundaries() {
    use crate::identity::{sealed_body_digest, target_digest};
    use crate::query_wire::LongitudinalRegimeQueryWire;

    let (mut body, mut target, _) = fixture_body();
    for n in [23, 24, 255, 256, 257, 16_000, 65_535, 65_536] {
        let flags: Vec<_> = (0..n).map(|i| i % 3 == 0).collect();
        let values = [
            0.0,
            -0.0,
            1.0,
            0.8,
            f64::from_bits(1),
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::from(f32::from_bits(1)),
            f64::from(f32::MAX),
            65504.0,
            65505.0,
            f64::from_bits(0x3ff0_0000_0000_0001),
        ];
        target.query = CausalQueryWire::LongitudinalRegime(LongitudinalRegimeQueryWire {
            outcome: 1,
            method: "sequential_dr".into(),
            fitted_q: None,
            schedule_family: None,
            calibration_design: None,
            period_outcome_predictions: vec![],
            known_fixed_outcome_predictions: false,
            stabilizing_numerator_probabilities: vec![],
            q_predictions: values.into_iter().cycle().take(n).collect(),
            observation_history: flags.clone(),
            prediction_fold_ids: vec![0, 1],
            periods: n,
            treatment_history: flags.clone(),
            regime_actions: flags,
            treatment_probabilities: vec![0.8; n],
            censoring_probabilities: vec![1.0; n],
            outcome_observed: vec![true, false],
            subject_ids: vec!["λ".into(), "subject".repeat(40)],
            fold_ids: vec![0, 1],
            excluded_fold_predictions: true,
            probabilities_known_by_design: true,
            minimum_probability: 0.01,
            rule_id: None,
            rule_version: None,
            rule_provenance: None,
        });
        body.query = target.query.clone();
        body.identification.query = target.query.clone();
        let check = |body: &AnalysisResultWire, target: &TargetIdentityWire| {
            assert_eq!(crate::identity::regime_bytes(target), to_cbor(target).unwrap());
            assert_eq!(crate::identity::regime_bytes(body), to_cbor(body).unwrap());
            assert_eq!(
                target_digest(target).unwrap(),
                digest_wire(IdentityDomain::Target, target).unwrap()
            );
            assert_eq!(sealed_body_digest(body).unwrap(), crate::result_digest(body).unwrap());
        };
        check(&body, &target);
        let CausalQueryWire::LongitudinalRegime(q) = &mut target.query else { unreachable!() };
        q.q_predictions.clear();
        q.observation_history.clear();
        q.period_outcome_predictions =
            vec![-0.0, f64::INFINITY, f64::from_bits(0x7ff8_0000_0000_4321)];
        q.stabilizing_numerator_probabilities = vec![0.2];
        q.rule_id = Some("π".into());
        body.query = target.query.clone();
        body.identification.query = target.query.clone();
        check(&body, &target);
    }
    let CausalQueryWire::LongitudinalRegime(q) = &mut body.query else { unreachable!() };
    q.period_outcome_predictions = vec![-0.0];
    body.identification.query = body.query.clone();
    let CausalQueryWire::LongitudinalRegime(q) = &mut body.identification.query else {
        unreachable!()
    };
    q.period_outcome_predictions[0] = 0.0;
    assert_eq!(body.query, body.identification.query);
    assert_eq!(sealed_body_digest(&body).unwrap(), crate::result_digest(&body).unwrap());
}

fn fixture_body() -> (AnalysisResultWire, TargetIdentityWire, Vec<String>) {
    fixture_body_for(&["t", "y"])
}

fn fixture_body_for(names: &[&str]) -> (AnalysisResultWire, TargetIdentityWire, Vec<String>) {
    let (schema, query) = schema_and_query_for(names);
    let query_wire = causal_query_to_wire(&query).unwrap();
    let body = AnalysisResultWire {
        native_execution: None,
        query: query_wire.clone(),
        identification: IdentificationResultWire {
            status: "nonparametrically_identified".into(),
            query: query_wire.clone(),
            estimands: Vec::new(),
            arena: ExprArenaWire {
                derivations: Vec::new(),
                var_sets: Vec::new(),
                interventions: Vec::new(),
                lists: Vec::new(),
                nodes: Vec::new(),
            },
            derivation: Vec::new(),
            required_assumptions: Vec::new(),
            diagnostics: Vec::new(),
            candidates_examined: 0,
            sets_returned: 0,
            hedge: None,
        },
        identification_variables: None,
        temporal_identification: Vec::new(),
        estimate: Some(2.0),
        policy_value: None,
        continuous_dose_response: None,
        panel_did: None,
        synthetic_control: None,
        synthetic_did: None,
        local_polynomial_ratio: None,
        randomized_effect: None,
        survival: None,
        posterior_row: None,
        longitudinal_regime: None,
        sequential_contrast: None,
        history_match: None,
        iv_bounds: None,
        association: None,
        quasi_rollout: None,
        temporal_design: None,
        interference_inference: None,
        interventional_distribution: None,
        standard_error: Some(0.1),
        joint_covariance: None,
        simultaneous_interval: None,
        adjusted_p_values: None,
        family_contrast: None,
        family_contrast_interval: None,
        interval_lower: None,
        interval_upper: None,
        assumptions: Vec::new(),
        diagnostics: Vec::new(),
        refutations: Vec::new(),
        response: None,
        posterior_artifact: None,
        mediation_grid: None,
        structural_response: None,
        unit_effects: None,
        counterfactual_contrasts: None,
        cate: None,
        fitted_effect: None,
        cate_se: None,
        cate_leaf_dispersion: None,
        outcome_oof_r2: None,
        treatment_oof_logloss: None,
        crossfit_folds: None,
        crossfit_seed: None,
        learner_provenance: Vec::new(),
    };
    let target = TargetIdentityWire {
        format: IDENTITY_FORMAT,
        schema: schema_to_wire(&schema),
        query: query_wire,
    };
    (body, target, schema.variables().iter().map(|v| v.name.to_string()).collect())
}

#[test]
fn distribution_consumer_names_missing_factor_laws_as_replay_dependency() {
    let (body, target, names) = fixture_body();
    let mut contract = contract_for(target, &body);
    contract.estimator = Some("functional.distribution".into());
    let unresolved = verify_contract_against_body(
        &AnalysisResultHeader { variable_names: names },
        &body,
        &contract,
    );
    assert!(
        unresolved
            .iter()
            .any(|reason| { reason.as_ref() == "dependencies.distribution_factor_laws" })
    );
}

/// A stored set-valued payload in another order (or with a repeat) hashes to a second identity
/// for the same science. Even with its digest re-advertised, it is refused under the identity
/// reason of the facet whose payload it is, while the canonical payload keeps its digest and is
/// not refused.
#[test]
fn decoded_payloads_outside_canonical_form_are_refused_at_verification() {
    use crate::identity::{
        ClassPriorIdentityWire, GraphIdentityWire, TransportIdentityWire, identification_digest,
    };
    use antecedent_graph::{Dag, DenseNodeId};
    const OBSERVATION: &str = "identities.observation";
    const IDENTIFICATION: &str = "identities.identification";
    let (body, target, names) = fixture_body_for(&["t", "y", "z"]);
    let header = AnalysisResultHeader { variable_names: names };
    let mut dag = Dag::with_variables(3);
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    dag.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    let refused_as = |contract: &AnalysisResultContractWire, wanted: &str| {
        verify_contract_against_body(&header, &body, contract)
            .iter()
            .any(|reason| reason.as_ref() == wanted)
    };
    let base = contract_for_dag(target.clone(), &body, &dag);
    assert!(!refused_as(&base, OBSERVATION));
    assert!(!refused_as(&base, IDENTIFICATION));

    // Observation tags.
    let tags = |tags: &[&str]| {
        let mut wire = base.observation.clone().unwrap();
        wire.observation = tags.iter().map(|tag| (*tag).to_owned()).collect();
        wire
    };
    for stored in [tags(&["a", "b"]), tags(&["b", "a"]), tags(&["a", "a", "b"])] {
        let mut contract = base.clone();
        contract.identities.observation =
            *digest_wire(IdentityDomain::Observation, &stored).unwrap().as_bytes();
        let canonical = stored.is_canonical();
        contract.observation = Some(stored);
        assert_eq!(refused_as(&contract, OBSERVATION), !canonical);
    }

    // Identification: graph edges, class-prior pairs and transport targets.
    let readvertised = |edit: &dyn Fn(&mut IdentificationIdentityWire)| {
        let mut contract = base.clone();
        let identification = contract.identification.as_mut().unwrap();
        edit(identification);
        contract.identities.identification =
            *identification_digest(identification).unwrap().as_bytes();
        contract
    };
    let refused = |contract: &AnalysisResultContractWire| refused_as(contract, IDENTIFICATION);
    let canonical_digest = base.identities.identification;
    let kept = readvertised(&|_| {});
    assert_eq!(kept.identities.identification, canonical_digest);
    assert!(!refused(&kept));
    let GraphIdentityWire::Dag(graph) = &base.identification.as_ref().unwrap().graph else {
        panic!("the fixture carries a DAG");
    };
    assert_eq!(graph.edges, vec![(0, 1), (2, 1)]);
    let reordered = readvertised(&|identification| {
        identification.graph = GraphIdentityWire::Dag(crate::wire::DagWire {
            node_count: 3,
            edges: vec![(2, 1), (0, 1)],
        });
    });
    assert_ne!(reordered.identities.identification, canonical_digest);
    assert!(refused(&reordered));
    assert!(refused(&readvertised(&|identification| {
        identification.class_prior = Some(ClassPriorIdentityWire::Pairs(vec![(2, 1), (1, 1)]));
    })));
    assert!(!refused(&readvertised(&|identification| {
        identification.class_prior = Some(ClassPriorIdentityWire::Pairs(vec![(1, 1), (2, 1)]));
    })));
    let transport = |selection_targets: Vec<u32>| TransportIdentityWire {
        selection_graph: None,
        selection_nodes: None,
        selection_targets,
        trial: None,
        selection_probability: None,
        treatment_probability: None,
    };
    assert!(refused(&readvertised(&|identification| {
        identification.transport = Some(transport(vec![1, 0]));
    })));
    assert!(!refused(&readvertised(&|identification| {
        identification.transport = Some(transport(vec![0, 1]));
    })));
}

#[allow(
    clippy::too_many_lines,
    reason = "one fixture exercised end to end; later assertions read locals built above them"
)]
fn contract_for(
    target: TargetIdentityWire,
    body: &AnalysisResultWire,
) -> AnalysisResultContractWire {
    use antecedent_graph::{Dag, DenseNodeId};
    let mut dag = Dag::with_variables(2);
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    contract_for_dag(target, body, &dag)
}

/// [`contract_for`] with the carried identification graph chosen by the caller.
#[allow(
    clippy::too_many_lines,
    reason = "one fixture exercised end to end; later assertions read locals built above them"
)]
fn contract_for_dag(
    target: TargetIdentityWire,
    body: &AnalysisResultWire,
    dag: &antecedent_graph::Dag,
) -> AnalysisResultContractWire {
    use crate::identity::{
        InferentialCommitmentsWire, ObservationIdentityWire, ObservationOptionsWire, dag_identity,
        data_snapshot_digest, execution_digest, identification_digest,
        identification_product_digest_wire, inference_binding_digest, program_digest,
    };

    let target_digest = digest_wire(IdentityDomain::Target, &target).unwrap();
    let question_digest = digest_wire(IdentityDomain::Target, &target.question()).unwrap();
    let observation = ObservationIdentityWire {
        format: IDENTITY_FORMAT,
        schema: target.schema.clone(),
        observation: Vec::new(),
    };
    let observation_digest = digest_wire(IdentityDomain::Observation, &observation).unwrap();
    let identification = IdentificationIdentityWire {
        format: IDENTITY_FORMAT,
        target_question: *question_digest.as_bytes(),
        population_depends_on: Vec::new(),
        rd_config: None,
        class_prior: None,
        transport: None,
        graph_class: "Dag".into(),
        structure_source: "explicit".into(),
        accepted_version: 0,
        algorithm_id: None,
        schema_names: Some(target.schema.variable_names()),
        graph: dag_identity(dag).unwrap(),
        observation: *observation_digest.as_bytes(),
    };
    let identification_digest = identification_digest(&identification).unwrap();
    let identification_product = IdentificationProductWire {
        format: IDENTITY_FORMAT,
        status: body.identification.status.clone(),
        estimands: body.identification.estimands.clone(),
        arena: body.identification.arena.clone(),
        derivation_rules: body
            .identification
            .derivation
            .iter()
            .map(|step| step.rule.clone())
            .collect(),
        required_assumptions: body.identification.required_assumptions.clone(),
        hedge: false,
        search_capped: false,
        envelope: None,
    };
    let product_digest = identification_product_digest_wire(&identification_product).unwrap();
    let commitments = InferentialCommitmentsWire {
        format: IDENTITY_FORMAT,
        estimator: Some("g_computation".into()),
        resolved_estimator: Some("g_computation".into()),
        identifier: Some("backdoor".into()),
        inference: "frequentist".into(),
        validation_suite: None,
        interval_method: "analytic_se".into(),
        se_kind: Some("hc1".into()),
        prior_required: false,
    };
    let program = ProgramIdentityWire {
        format: IDENTITY_FORMAT,
        target: *target_digest.as_bytes(),
        identification: *identification_digest.as_bytes(),
        identification_product: Some(*product_digest.as_bytes()),
        completion_budget: None,
        commitments,
        temporal_attribution_rows: None,
        functional_program: None,
        checked_aipw_lowering: None,
        checked_frontdoor_lowering: None,
        checked_iv_lowering: None,
        checked_linear_adjustment_lowering: None,
        checked_functional_response_grid: None,
        checked_nested_counterfactual: None,
        checked_dr_lowering: None,
        graph_posterior_programs: None,
        structure_provenance: None,
    };
    let legacy_bytes = to_cbor(&program).unwrap();
    assert!(
        !legacy_bytes
            .windows(b"temporal_attribution_rows".len())
            .any(|w| w == b"temporal_attribution_rows")
    );
    let decoded: ProgramIdentityWire = crate::from_cbor(&legacy_bytes).unwrap();
    assert_eq!(decoded.temporal_attribution_rows, None);
    let mut complete = program.clone();
    complete.temporal_attribution_rows =
        Some(crate::identity::TemporalAttributionRowsWire::CompleteObservedDerivedRunBlocksV2);
    assert_ne!(program_digest(&program).unwrap(), program_digest(&complete).unwrap());
    let mut future = to_cbor(&complete).unwrap();
    let name = b"complete_observed_derived_run_blocks_v2";
    let offset = future.windows(name.len()).position(|w| w == name).unwrap();
    future[offset] = b'x';
    assert!(crate::from_cbor::<ProgramIdentityWire>(&future).is_err());
    let program_digest = program_digest(&program).unwrap();
    let inference_binding = InferenceBindingWire {
        format: IDENTITY_FORMAT,
        inference: "frequentist".into(),
        bootstrap_replicates: 0,
        bayesian: None,
        validation_suite: None,
        overlap_policy: None,
        estimator_spec: None,
        response_options: None,
        observation_options: ObservationOptionsWire {
            selected_correction: "aipw".into(),
            observation_probability_floor_bits: 0.01f64.to_bits(),
            censoring_survival_floor_bits: 0.01f64.to_bits(),
            crossfit_folds: 5,
        },
        split: None,
        joint_horizons: false,
    };
    let inference_digest = inference_binding_digest(&inference_binding).unwrap();
    let data_snapshot = DataSnapshotIdentityWire {
        format: IDENTITY_FORMAT,
        observation: *observation_digest.as_bytes(),
        modality: "tabular".into(),
        regularity: None,
        row_count: 8,
        unit_count: None,
        partitions: Vec::new(),
        interference: None,
        distribution_factor_laws: None,
        preparation: None,
        participants: None,
        missing: None,
        sampling_design: None,
        nested_counterfactual_fit: None,
        linear_fit_moments: None,
        cross_product_moments: None,
    };
    let snapshot_digest = data_snapshot_digest(&data_snapshot).unwrap();
    let execution =
        crate::execution_identity_from_context(&antecedent_core::ExecutionContext::for_tests(1));
    let execution_digest = execution_digest(&execution).unwrap();
    let identities = ContractIdentitiesWire {
        target: *target_digest.as_bytes(),
        identification: *identification_digest.as_bytes(),
        identification_product: Some(*product_digest.as_bytes()),
        program: *program_digest.as_bytes(),
        inference_binding: *inference_digest.as_bytes(),
        observation: *observation_digest.as_bytes(),
        data_snapshot: *snapshot_digest.as_bytes(),
        execution: Some(*execution_digest.as_bytes()),
        score_reuse: None,
        target_weights: None,
        checked_aipw_rows: None,
    };
    let mut contract = AnalysisResultContractWire {
        format: CONTRACT_SECTION_FORMAT,
        identities,
        seal: [0; 32],
        target,
        reasoning: ReasoningSectionWire {
            identification: SlotSectionWire {
                value: Some(IdentificationSlotWire {
                    status: "nonparametrically_identified".into(),
                    identified_mass: 1.0,
                    unidentified_mass: 0.0,
                    unevaluable_mass: 0.0,
                    incomplete_search_mass: 0.0,
                    full_mass_scope: true,
                    search_capped: false,
                    weight_basis: None,
                }),
                unavailable: None,
            },
            support: SlotSectionWire {
                value: Some(SupportSlotWire {
                    matrix_status: "supported".into(),
                    matrix_coordinate: Some("AverageEffect:Dag:explicit:Frequentist:none".into()),
                    empirical: "unavailable:not_evaluated".into(),
                }),
                unavailable: None,
            },
            uncertainty: SlotSectionWire {
                value: None,
                unavailable: Some("execution_specific".into()),
            },
            assumptions: SlotSectionWire {
                value: Some(AssumptionSlotWire { obligations: Vec::new() }),
                unavailable: None,
            },
        },
        graph_class: "Dag".into(),
        structure_source: "explicit".into(),
        identifier: Some("backdoor".into()),
        estimator: Some("g_computation".into()),
        claim: None,
        identification: Some(identification),
        identification_product: Some(identification_product),
        program: Some(program),
        inference_binding: Some(inference_binding),
        observation: Some(observation),
        data_snapshot: Some(data_snapshot),
        execution: Some(execution),
        score_reuse: None,
        adjusted_fit_reuse: None,
        target_weights: None,
        checked_aipw_rows: None,
    };
    let claim = ClaimSectionWire {
        claim_id: [0; 32],
        kind: "point".into(),
        value_bits: body.estimate.map(f64::to_bits),
        execution: Some(*execution_digest.as_bytes()),
        identification_domain: "identified".into(),
        support_domain: "unknown".into(),
        evaluated_domain: "evaluated".into(),
        calibration: crate::calibration::calibration_slots(&[
            crate::calibration::CalibrationBasisWire {
                key: crate::calibration::CalibrationKeyWire {
                    validation: "none".into(),
                    query: "AverageEffect".into(),
                    graph_class: "Dag".into(),
                    structure: "fixed".into(),
                    modality: "tabular".into(),
                    inference: "Frequentist".into(),
                    estimator: "g_computation".into(),
                    interval_method: "analytic_se".into(),
                    se_kind: "hc1".into(),
                    dependence: "iid".into(),
                    posterior: String::new(),
                    functional: "all_observed.mean".into(),
                    level: 0.95,
                    identification: "point".into(),
                },
                scope: crate::calibration::CalibrationScopeWire {
                    row_count: 8,
                    replicates_ok: None,
                    posterior_draws: None,
                    unidentified_mass: 0.0,
                },
            },
        ]),
        attested: Vec::new(),
    };
    contract.claim = Some(claim);
    seal_claim(&mut contract, body);
    contract
}

/// Recompute the seal and claim id after a deliberate fixture edit.
/// The claim identity a consumer retained for `contract`: its sealed claim id, or none.
fn retained(contract: &AnalysisResultContractWire) -> RetainedClaimIdentity {
    RetainedClaimIdentity::new(antecedent_core::SemanticDigest::from_bytes(
        contract.claim.as_ref().map_or([0u8; 32], |claim| claim.claim_id),
    ))
}

fn seal_claim(contract: &mut AnalysisResultContractWire, body: &AnalysisResultWire) {
    contract.seal = contract_seal_of(contract).unwrap();
    let Some(claim) = contract.claim.clone() else {
        return;
    };
    let result = result_digest(body).unwrap();
    let claim_id =
        *claim_digest(&ClaimIdentityWire::new(contract.seal, &claim, result)).unwrap().as_bytes();
    if let Some(claim) = contract.claim.as_mut() {
        claim.claim_id = claim_id;
    }
}

fn to_bytes(
    body: &AnalysisResultWire,
    names: Vec<String>,
    contract: Option<&AnalysisResultContractWire>,
) -> Vec<u8> {
    let artifact =
        encode_analysis_result_artifact_with_contract(body, names, "ate", contract).unwrap();
    let mut bytes = Vec::new();
    artifact.write_to(&mut bytes).unwrap();
    bytes
}

#[test]
fn compiled_study_checks_the_sealed_claim_against_the_retained_invariant() {
    use crate::catalog_role::FROZEN_SCORES;
    use crate::compiled_study::{StudyBody, StudyInvariant, StudyParts, open, write};
    use crate::identity::data_snapshot_digest;

    let (body, target, names) = fixture_body();
    let contract = contract_for(target, &body);
    let invariant = StudyInvariant {
        program: contract.identities.program,
        data_snapshot: contract.identities.data_snapshot,
        continuation: Vec::new(),
        plan_schema: 0,
    }
    .encode()
    .unwrap();
    let accepted = to_bytes(&body, names.clone(), Some(&contract));
    let mut other_program = contract.clone();
    let program = other_program.program.as_mut().unwrap();
    program.completion_budget = Some(10);
    other_program.identities.program = *program_digest(program).unwrap().as_bytes();
    seal_claim(&mut other_program, &body);
    let other_program = to_bytes(&body, names.clone(), Some(&other_program));
    let mut other_snapshot = contract;
    let snapshot = other_snapshot.data_snapshot.as_mut().unwrap();
    snapshot.row_count += 1;
    other_snapshot.identities.data_snapshot = *data_snapshot_digest(snapshot).unwrap().as_bytes();
    seal_claim(&mut other_snapshot, &body);
    let other_snapshot = to_bytes(&body, names, Some(&other_snapshot));

    let role = StudyBody {
        role: FROZEN_SCORES.into(),
        bytes: b"scores".to_vec(),
        external_uri: Some("memory://scores".into()),
        required: true,
        summary_only: false,
        names: Vec::new(),
    };
    let write_with_claim = |claim| {
        write(StudyParts {
            invariant: &invariant,
            bodies: std::slice::from_ref(&role),
            claim: Some(claim),
        })
        .unwrap()
    };
    for supplied in [None, Some(role.bytes.clone())] {
        let resolve = |_: &str| supplied.clone();
        let written = write_with_claim(&accepted);
        let opened = open(&written.bytes, &written.expected_identity, &resolve, false).unwrap();
        assert!(opened.claim.unwrap().is_intact());
        assert_eq!(opened.unresolved.len(), usize::from(supplied.is_none()));

        for (foreign, expected_mismatch) in
            [(&other_program, "sealed claim program"), (&other_snapshot, "sealed claim snapshot")]
        {
            assert!(crate::load_analysis_result(foreign).unwrap().is_intact());
            let substituted = write_with_claim(foreign);
            let error =
                open(&substituted.bytes, &written.expected_identity, &resolve, false).unwrap_err();
            assert!(error.to_string().contains(expected_mismatch), "{error}");
        }
    }
}

fn replace_contract_section(
    body: &AnalysisResultWire,
    names: Vec<String>,
    contract: &AnalysisResultContractWire,
) -> Vec<u8> {
    let mut artifact = encode_analysis_result_artifact(body, names, "mutated").unwrap();
    let (descriptor, section) = crate::pack_section_shared(
        CONTRACT_SECTION,
        "application/cbor",
        to_cbor(contract).unwrap().into(),
        crate::CompressPolicy::Auto,
    );
    artifact.manifest.sections.push(descriptor);
    artifact.sections.push(section);
    let mut bytes = Vec::new();
    artifact.write_to(&mut bytes).unwrap();
    bytes
}

#[test]
fn old_artifact_remains_readable_but_is_not_verified() {
    let (body, _, names) = fixture_body();
    let artifact = encode_analysis_result_artifact(&body, names, "legacy").unwrap();
    let mut bytes = Vec::new();
    artifact.write_to(&mut bytes).unwrap();
    let (_, _, decoded) = crate::decode_analysis_result_artifact(&bytes).unwrap();
    assert_eq!(decoded, body);
    let consumed = replay_analysis_result(&bytes).unwrap();
    assert!(consumed.contract.is_none());
    assert!(!consumed.acceptance.accepts_as_replayed_program());
    assert_eq!(consumed.acceptance.restriction.as_deref(), Some("missing_contract_section"));
    assert!(consumed.acceptance.supported_operations.iter().any(|op| &**op == "read_body"));
}

#[test]
fn contracted_artifact_without_checked_estimator_is_readable_from_bytes_alone() {
    let (body, target, names) = fixture_body();
    let contract = contract_for(target, &body);
    let consumed = replay_analysis_result(&to_bytes(&body, names, Some(&contract))).unwrap();
    assert!(!consumed.acceptance.accepts_as_replayed_program());
    assert_eq!(consumed.contract.as_ref().map(|c| c.graph_class.as_str()), Some("Dag"));
    assert_eq!(consumed.body.estimate, Some(2.0));
}

/// Every finding of the legacy one-pass consumption, as one set.
fn legacy_findings(bytes: &[u8]) -> std::collections::BTreeSet<String> {
    replay_analysis_result(bytes)
        .unwrap()
        .acceptance
        .unresolved
        .iter()
        .map(ToString::to_string)
        .collect()
}

fn replay_findings(report: &crate::ReplayReport) -> std::collections::BTreeSet<String> {
    [&report.integrity, &report.not_replayable, &report.mismatches]
        .into_iter()
        .flatten()
        .map(ToString::to_string)
        .collect()
}

#[test]
fn loading_checks_integrity_and_replay_adds_the_rest() {
    let options = crate::ReplayOptions::default();
    // No contract section: nothing to replay, and the load says why.
    let (body, target, names) = fixture_body();
    let artifact = encode_analysis_result_artifact(&body, names.clone(), "legacy").unwrap();
    let mut legacy = Vec::new();
    artifact.write_to(&mut legacy).unwrap();
    let load = crate::load_analysis_result(&legacy).unwrap();
    assert!(load.contract.is_none() && !load.is_intact());
    assert_eq!(load.replay(&options).integrity, load.integrity);
    assert!(load.replay(&options).not_replayable.is_empty());
    // An intact contract loads clean; replay finds what the legacy pass finds, split in kinds.
    let contract = contract_for(target.clone(), &body);
    let bytes = to_bytes(&body, names.clone(), Some(&contract));
    let load = crate::load_analysis_result(&bytes).unwrap();
    assert!(load.is_intact(), "{:?}", load.integrity);
    let report = load.replay(&options);
    assert!(!report.replayed());
    assert!(report.integrity.is_empty());
    assert_eq!(replay_findings(&report), legacy_findings(&bytes));
    assert!(report.not_replayable.iter().all(|reason| reason.starts_with("dependencies.")));
    assert!(report.mismatches.iter().all(|reason| !reason.starts_with("dependencies.")));
    // A stored payload that disagrees with its digest is an integrity finding at load time.
    let mut tampered = contract_for(target, &body);
    tampered.identification.as_mut().expect("identification").target_question = [0u8; 32];
    let bytes = replace_contract_section(&body, names, &tampered);
    let load = crate::load_analysis_result(&bytes).unwrap();
    assert!(load.integrity.iter().any(|item| &**item == "identities.identification"));
    assert_eq!(replay_findings(&load.replay(&options)), legacy_findings(&bytes));
}

#[test]
#[allow(clippy::type_complexity, reason = "a table-driven case list or fixture-heavy check")]
fn a_contract_edited_in_one_field_is_unresolved_not_promoted() {
    type Edit = fn(&mut AnalysisResultWire, &mut AnalysisResultContractWire);
    let cases: [(&str, Edit, fn(&str) -> bool); 5] = [
        (
            "nested identification target differs from the advertised target",
            |_, contract| {
                contract.identification.as_mut().expect("identification").target_question =
                    [0u8; 32];
            },
            |key| key == "identities.identification",
        ),
        (
            "tampered target identity",
            |_, contract| contract.identities.target[0] ^= 0xff,
            |key| key == "identities.target",
        ),
        (
            "body query differs from the contract target",
            |body, _| {
                // Keep the changed query valid so the contract-target check runs after decoding.
                let changed = CausalQuery::AverageEffect(AverageEffectQuery::with_levels(
                    VariableId::from_raw(0),
                    VariableId::from_raw(1),
                    0.0,
                    2.0,
                ));
                body.query = causal_query_to_wire(&changed).unwrap();
                body.identification.query = body.query.clone();
            },
            |key| key == "body.query",
        ),
        (
            "attested digests without payloads",
            |_, contract| {
                contract.identification = None;
                contract.identification_product = None;
                contract.program = None;
                contract.inference_binding = None;
                contract.observation = None;
                contract.data_snapshot = None;
                contract.execution = None;
            },
            |key| key.starts_with("identities."),
        ),
        (
            "tampered identification product",
            |_, contract| {
                if let Some(digest) = contract.identities.identification_product.as_mut() {
                    digest[0] ^= 0xff;
                }
            },
            |key| key == "identities.identification_product",
        ),
    ];
    for (case, edit, expected) in cases {
        let (mut body, target, names) = fixture_body();
        let mut contract = contract_for(target, &body);
        edit(&mut body, &mut contract);
        let consumed =
            replay_analysis_result(&replace_contract_section(&body, names, &contract)).unwrap();
        assert!(!consumed.acceptance.accepts_as_replayed_program(), "{case}");
        assert!(
            consumed.acceptance.unresolved.iter().any(|item| expected(item)),
            "{case}: {:?}",
            consumed.acceptance.unresolved
        );
    }
}

#[test]
fn invented_reasoning_masses_are_not_verified() {
    let (body, target, names) = fixture_body();
    let mut contract = contract_for(target, &body);
    let slot = contract.reasoning.identification.value.as_mut().expect("slot");
    slot.identified_mass = 1.0;
    slot.unidentified_mass = 0.3;
    let consumed =
        replay_analysis_result(&replace_contract_section(&body, names, &contract)).unwrap();
    assert!(!consumed.acceptance.accepts_as_replayed_program());
    assert!(
        consumed
            .acceptance
            .unresolved
            .iter()
            .any(|item| &**item == "reasoning.identification.masses"),
        "{:?}",
        consumed.acceptance.unresolved
    );
}

#[test]
fn unknown_contract_format_needs_a_newer_reader() {
    let (body, target, names) = fixture_body();
    let mut contract = contract_for(target, &body);
    contract.format = 99;
    let refused = validate_contract_section(&contract).unwrap_err();
    assert!(matches!(refused, crate::IoError::Convert(_)), "{refused:?}");
    let consumed =
        replay_analysis_result(&replace_contract_section(&body, names, &contract)).unwrap();
    assert!(!consumed.acceptance.recognized);
    assert_eq!(consumed.acceptance.restriction.as_deref(), Some("unknown_contract_format"));
}

#[test]
fn loaded_resealed_false_domains_never_restore_claim_standing() {
    let (body, target, names) = fixture_body();
    let original = contract_for(target, &body);
    for axis in 0..3 {
        for forged in [
            "identified",
            "supported",
            "evaluated",
            "outside_scope",
            "contradicted",
            "unknown",
            "limited",
            "not_claimed",
        ] {
            let mut contract = original.clone();
            let claim = contract.claim.as_mut().unwrap();
            let field = match axis {
                0 => &mut claim.identification_domain,
                1 => &mut claim.support_domain,
                _ => &mut claim.evaluated_domain,
            };
            if field == forged {
                continue;
            }
            *field = forged.into();
            seal_claim(&mut contract, &body);
            let mut consumed =
                replay_analysis_result(&replace_contract_section(&body, names.clone(), &contract))
                    .unwrap();
            assert!(!consumed.acceptance.accepts_as_claim(), "axis {axis}, {forged}");
            assert!(
                consumed.acceptance.unresolved.iter().any(|v| v.as_ref() == "claim.domains"),
                "axis {axis}, {forged}: {:?}",
                consumed.acceptance.unresolved
            );
            let projection = project_claim_host(&consumed);
            assert_eq!(projection.identification_domain, serde_json::Value::Null);
            assert_eq!(projection.support_domain, serde_json::Value::Null);
            assert_eq!(projection.evaluated_domain, serde_json::Value::Null);
            let id = antecedent_core::SemanticDigest::from_bytes(
                contract.claim.as_ref().unwrap().claim_id,
            );
            bind_retained_claim(&mut consumed, &RetainedClaimIdentity::new(id));
            assert!(!consumed.acceptance.accepts_as_bound_claim());
            let (lossy, _) = project_lossy_scalar(&consumed);
            assert!(!lossy.accepts_as_claim);
        }
    }
}

#[test]
fn claim_host_projection_keeps_null_zero_unknown_distinct() {
    let (mut body, target, names) = fixture_body();
    body.estimate = Some(0.0);
    let mut zero = contract_for(target.clone(), &body);
    if let Some(claim) = zero.claim.as_mut() {
        claim.value_bits = Some(0.0f64.to_bits());
    }
    seal_claim(&mut zero, &body);
    let consumed_zero =
        replay_analysis_result(&to_bytes(&body, names.clone(), Some(&zero))).unwrap();
    let proj_zero = project_claim_host(&consumed_zero);
    assert_eq!(proj_zero.value, serde_json::Value::from(0.0));
    assert_ne!(proj_zero.value, serde_json::Value::Null);
    assert_ne!(proj_zero.value, serde_json::Value::String("unknown".into()));

    body.estimate = None;
    body.standard_error = None;
    let mut absent = contract_for(target.clone(), &body);
    if let Some(claim) = absent.claim.as_mut() {
        claim.value_bits = None;
    }
    seal_claim(&mut absent, &body);
    let consumed_absent =
        replay_analysis_result(&to_bytes(&body, names.clone(), Some(&absent))).unwrap();
    let proj_absent = project_claim_host(&consumed_absent);
    assert_eq!(proj_absent.value, serde_json::Value::Null);

    let consumed_old = replay_analysis_result(&{
        let artifact = encode_analysis_result_artifact(&body, names, "legacy").unwrap();
        let mut bytes = Vec::new();
        artifact.write_to(&mut bytes).unwrap();
        bytes
    })
    .unwrap();
    let proj_old = project_claim_host(&consumed_old);
    assert_eq!(proj_old.value, serde_json::Value::String("unsupported".into()));
    assert_ne!(proj_old.value, serde_json::Value::Null);
    assert_ne!(proj_old.value, serde_json::Value::from(0.0));

    let (lossy, receipt) = project_lossy_scalar(&consumed_zero);
    assert_eq!(lossy.value, serde_json::Value::from(0.0));
    assert_eq!(lossy.identification_domain, serde_json::Value::Null);
    assert_eq!(lossy.support_domain, serde_json::Value::Null);
    assert_eq!(lossy.evaluated_domain, serde_json::Value::Null);
    assert!(!lossy.accepts_as_claim);
    assert!(!receipt.equivalent_claim());
    assert!(receipt.omitted.iter().any(|field| &**field == "unidentified_mass"));
    assert!(receipt.unavailable_operations.iter().any(|field| &**field == "accept_as_claim"));
    let restored =
        receipt.chain(&antecedent_contract::HandoffReceipt::lossless(receipt.input, "later"));
    assert!(restored.omitted.iter().any(|field| &**field == "domains"));
    assert!(!restored.equivalent_claim());

    let presented = consumed_zero
        .contract
        .as_ref()
        .and_then(|contract| contract.claim.as_ref())
        .expect("replayed point")
        .claim_id;
    let expected =
        RetainedClaimIdentity::new(antecedent_core::SemanticDigest::from_bytes(presented));
    let mut ready = consumed_zero.clone();
    ready.acceptance.recognized = true;
    ready.acceptance.replayed_references = true;
    ready.acceptance.unresolved = std::sync::Arc::from([]);
    ready.acceptance.claim_present = true;
    ready.acceptance.claim_bound = false;
    let mut bound = ready.clone();
    bind_retained_claim(&mut bound, &expected);
    assert!(bound.acceptance.accepts_as_bound_claim());
    let mut mismatched = ready;
    let wrong = RetainedClaimIdentity::new(antecedent_core::SemanticDigest::from_bytes([9; 32]));
    bind_retained_claim(&mut mismatched, &wrong);
    assert!(!mismatched.acceptance.accepts_as_bound_claim());
    assert_eq!(mismatched.acceptance.restriction.as_deref(), Some("claim_identity_mismatch"));
    let before = consumed_old.acceptance.clone();
    let mut skipped = consumed_old.clone();
    bind_retained_claim(&mut skipped, &expected);
    assert_eq!(skipped.acceptance, before);
}

#[test]
fn unchecked_program_without_claim_is_not_an_accepted_claim() {
    let (body, target, names) = fixture_body();
    let mut contract = contract_for(target, &body);
    contract.claim = None;
    contract.execution = None;
    contract.identities.execution = None;
    seal_claim(&mut contract, &body);
    let header = AnalysisResultHeader { variable_names: names.clone() };
    let limits = crate::distribution_replay::ReplayLimits::default();
    let direct = super::consume::accept_contract(&header, &body, Some(&contract), &limits, None);
    assert!(!direct.accepts_as_claim());
    assert!(!direct.claim_present);
    let missing = super::consume::accept_contract(&header, &body, None, &limits, None);
    assert!(!missing.accepts_as_claim());
    assert!(!missing.accepts_as_replayed_program());
    let bytes = to_bytes(&body, names, Some(&contract));
    let consumed = replay_analysis_result(&bytes).unwrap();
    assert!(!consumed.acceptance.accepts_as_replayed_program());
    assert!(!consumed.acceptance.accepts_as_claim());
    assert!(!consumed.acceptance.supported_operations.iter().any(|op| &**op == "inspect_claim"));
    let (accepted, receipt) = accept_claim_expecting(
        &bytes,
        &antecedent_contract::ConsumerProfile::full(),
        &retained(&contract),
    )
    .unwrap();
    assert!(!accepted.acceptance.accepts_as_claim());
    assert_ne!(receipt.input.as_bytes(), &[0u8; 32]);
    assert_eq!(receipt.input.as_bytes(), &payload_digest("analysis_result.bytes", &bytes));
    assert_eq!(&*receipt.rule, "restricted_accept");
    assert!(receipt.omitted.iter().any(|field| &**field == "claim"));
    assert!(!receipt.equivalent_claim());
    let host = project_claim_host(&accepted);
    assert!(host.claim_id.is_none());
    assert!(!host.accepts_as_claim);
}

#[test]
fn accept_claim_unknown_feature_is_storage_not_acceptance() {
    let (body, target, names) = fixture_body();
    let mut contract = contract_for(target, &body);
    // A posterior-weighted mixture: the kind follows from the weight basis.
    if let Some(slot) = contract.reasoning.identification.value.as_mut() {
        slot.weight_basis = Some("posterior_probability".into());
    }
    if let Some(claim) = contract.claim.as_mut() {
        claim.kind = "mixture".into();
        claim.value_bits = None;
    }
    seal_claim(&mut contract, &body);
    let bytes = to_bytes(&body, names, Some(&contract));
    let (full, lossless) = accept_claim_expecting(
        &bytes,
        &antecedent_contract::ConsumerProfile::full(),
        &retained(&contract),
    )
    .unwrap();
    assert!(!full.acceptance.accepts_as_claim());
    assert!(!lossless.equivalent_claim());
    let (restricted, receipt) = accept_claim_expecting(
        &bytes,
        &antecedent_contract::ConsumerProfile::restricted(),
        &retained(&contract),
    )
    .unwrap();
    assert!(!restricted.acceptance.accepts_as_claim());
    assert_eq!(restricted.acceptance.restriction.as_deref(), Some("unknown_required_feature"));
    assert!(restricted.acceptance.supported_operations.iter().any(|op| &**op == "forward"));
    assert!(!receipt.equivalent_claim());
    let (_forward, forwarded) = accept_claim_expecting(
        &bytes,
        &antecedent_contract::ConsumerProfile::forwarding(),
        &retained(&contract),
    )
    .unwrap();
    let chained = receipt.chain(&forwarded);
    assert!(!chained.equivalent_claim());
    assert!(chained.omitted.iter().any(|field| &**field == "required_semantics"));
}

fn unresolved_after(
    body: &AnalysisResultWire,
    names: &[String],
    contract: &AnalysisResultContractWire,
) -> Vec<String> {
    let consumed =
        replay_analysis_result(&replace_contract_section(body, names.to_vec(), contract)).unwrap();
    assert!(!consumed.acceptance.accepts_as_claim(), "tampered artifact was accepted");
    consumed.acceptance.unresolved.iter().map(ToString::to_string).collect()
}

fn refutation(refuter: &str, passed: bool) -> RefutationReportWire {
    RefutationReportWire {
        refuter: refuter.into(),
        original_ate: 2.0,
        refuted_ate: 2.0,
        comparison: 0.0,
        informative: true,
        passed,
        failure_condition: None,
        replicates: 0,
        scope: None,
    }
}

#[test]
#[allow(clippy::type_complexity, reason = "a table-driven case list or fixture-heavy check")]
fn a_contract_without_a_resolved_checked_estimator_is_unverified() {
    let (mut body, target, names) = fixture_body();
    body.estimate = Some(9.0);
    // `None` keeps the fixture's own declaration; a pair is resealed over it.
    let cases: [(&str, Option<(Option<&str>, Option<&str>)>); 4] = [
        ("fixture without a checked estimator", None),
        ("no estimator", Some((None, None))),
        ("unknown estimator", Some((Some("zzz"), Some("zzz")))),
        ("conflicting estimator", Some((Some("zzz"), Some("linear.adjustment.ate")))),
    ];
    for (case, declared) in cases {
        let mut contract = contract_for(target.clone(), &body);
        if let Some((requested, resolved)) = declared {
            contract.estimator = requested.map(str::to_owned);
            let program = contract.program.as_mut().unwrap();
            program.commitments.estimator = requested.map(str::to_owned);
            program.commitments.resolved_estimator = resolved.map(str::to_owned);
            contract.identities.program = *program_digest(program).unwrap().as_bytes();
        }
        seal_claim(&mut contract, &body);
        let bytes = replace_contract_section(&body, names.clone(), &contract);
        let consumed = replay_analysis_result(&bytes).unwrap();
        assert_eq!(consumed.body.estimate, Some(9.0), "{case}");
        assert!(!consumed.acceptance.accepts_as_claim(), "{case}");
        assert!(
            consumed
                .acceptance
                .unresolved
                .iter()
                .any(|reason| { reason.as_ref() == "dependencies.checked_estimator_operation" }),
            "{case}"
        );
        let (accepted, _) = accept_claim_expecting(
            &bytes,
            &antecedent_contract::ConsumerProfile::full(),
            &retained(&contract),
        )
        .unwrap();
        assert!(!accepted.acceptance.accepts_as_claim(), "{case}");
    }
}

#[test]
fn a_rehashed_contract_with_misplaced_checked_execution_products_is_refused() {
    let cases = [
        ("two checked execution products", true, "program.checked_payload_conflict"),
        (
            "one checked product for the wrong target",
            false,
            "program.checked_nested_counterfactual.target",
        ),
    ];
    for (case, with_response_grid, expected) in cases {
        let (body, target, names) = fixture_body();
        let mut contract = contract_for(target, &body);
        let program = contract.program.as_mut().unwrap();
        if with_response_grid {
            program.checked_functional_response_grid =
                Some(crate::CheckedFunctionalResponseGridWire {
                    format: 1,
                    treatment: 0,
                    outcome: 1,
                    members: Vec::new(),
                });
        }
        program.checked_nested_counterfactual = Some(crate::CheckedNestedCounterfactualWire {
            format: 1,
            treatment: 0,
            mediator: 1,
            outcome: 2,
            control_bits: 0.0f64.to_bits(),
            active_bits: 1.0f64.to_bits(),
            model: "linear_gaussian".into(),
            procedure: "shared_exogenous".into(),
        });
        contract.identities.program =
            *program_digest(contract.program.as_ref().unwrap()).unwrap().as_bytes();
        seal_claim(&mut contract, &body);

        let consumed =
            replay_analysis_result(&replace_contract_section(&body, names, &contract)).unwrap();
        assert!(
            consumed.acceptance.unresolved.iter().any(|reason| reason.as_ref() == expected),
            "{case}: {:?}",
            consumed.acceptance.unresolved
        );
    }
}

#[test]
fn a_legacy_estimator_without_its_checked_lowering_is_readable_but_unresolved() {
    // (case, requested estimator, resolved estimator, keeps its claim, encodes, unresolved keys)
    #[allow(clippy::type_complexity, reason = "the table enumerates typed legacy declarations")]
    let cases: [(&str, Option<&str>, Option<&str>, bool, bool, &[&str]); 4] = [
        (
            "legacy aipw",
            Some("aipw"),
            Some("aipw"),
            false,
            true,
            &["program.checked_aipw_lowering", "checked_aipw.row_binding"],
        ),
        (
            "resolved-only aipw",
            None,
            Some("aipw"),
            false,
            true,
            &["program.checked_aipw_lowering", "checked_aipw.row_binding"],
        ),
        (
            "legacy iv",
            Some("iv.wald"),
            Some("iv.wald"),
            false,
            true,
            &["program.checked_iv_lowering"],
        ),
        (
            "older linear front door",
            Some("frontdoor.linear_two_stage"),
            Some("frontdoor.linear_two_stage"),
            true,
            false,
            &["program.checked_frontdoor_lowering"],
        ),
    ];
    for (case, requested, resolved, keeps_claim, encodes, expected) in cases {
        let (body, target, names) = fixture_body();
        let mut contract = contract_for(target, &body);
        contract.estimator = requested.map(str::to_owned);
        let program = contract.program.as_mut().unwrap();
        program.commitments.estimator = requested.map(str::to_owned);
        program.commitments.resolved_estimator = resolved.map(str::to_owned);
        program.checked_frontdoor_lowering = None;
        if !keeps_claim {
            contract.claim = None;
            contract.execution = None;
            contract.identities.execution = None;
        }
        contract.identities.program =
            *program_digest(contract.program.as_ref().unwrap()).unwrap().as_bytes();
        seal_claim(&mut contract, &body);

        let bytes = if encodes {
            to_bytes(&body, names, Some(&contract))
        } else {
            replace_contract_section(&body, names, &contract)
        };
        let consumed = replay_analysis_result(&bytes).unwrap();
        assert_eq!(consumed.body, body, "{case}");
        assert!(!consumed.acceptance.accepts_as_replayed_program(), "{case}");
        for key in expected {
            assert!(
                consumed.acceptance.unresolved.iter().any(|reason| reason.as_ref() == *key),
                "{case}: {key} missing from {:?}",
                consumed.acceptance.unresolved
            );
        }
    }
}

#[test]
fn rehashed_checked_aipw_with_invalid_fold_count_is_refused() {
    let (body, target, names) = fixture_body();
    let mut contract = contract_for(target, &body);
    contract.estimator = Some("aipw".into());
    let program = contract.program.as_mut().unwrap();
    program.commitments.estimator = Some("aipw".into());
    program.commitments.resolved_estimator = Some("aipw".into());
    program.checked_aipw_lowering = Some(CheckedAipwLoweringWire {
        format: 1,
        functional: 0,
        treatment: 0,
        outcome: 1,
        adjustment: Vec::new(),
        population: "all_observed".into(),
        procedure: "cross_fitted_logistic_ols".into(),
        folds: 0,
        se_kind: "hc1".into(),
        se_lag: None,
        bootstrap_replicates: 0,
        trim_bits: None,
    });
    contract.identities.program =
        *program_digest(contract.program.as_ref().unwrap()).unwrap().as_bytes();
    seal_claim(&mut contract, &body);

    let refused = encode_analysis_result_artifact_with_contract(
        &body,
        names.clone(),
        "tampered-aipw-lowering",
        Some(&contract),
    )
    .unwrap_err();
    assert!(
        matches!(
            &refused,
            crate::IoError::Convert(message)
                if message.contains("program.checked_aipw_lowering")
        ),
        "{refused:?}"
    );
    let consumed =
        replay_analysis_result(&replace_contract_section(&body, names, &contract)).unwrap();
    assert!(
        consumed
            .acceptance
            .unresolved
            .iter()
            .any(|key| { key.as_ref() == "program.checked_aipw_lowering" })
    );
}

/// The trim rule selects the procedure: a trimmed lowering must run no
/// cross-fit folds and carry its trim, and the cross-fitted one neither.
#[test]
fn checked_aipw_lowering_procedure_must_agree_with_its_folds_and_trim() {
    let cases = [
        ("trimmed_logistic_ols", 0, Some(0.02f64.to_bits()), true),
        ("trimmed_logistic_ols", 5, Some(0.02f64.to_bits()), false),
        ("trimmed_logistic_ols", 0, None, false),
        ("cross_fitted_logistic_ols", 5, None, true),
        ("cross_fitted_logistic_ols", 5, Some(0.02f64.to_bits()), false),
        ("cross_fitted_logistic_ols", 0, None, false),
        ("full_sample_logistic_ols", 0, None, false),
    ];
    for (procedure, folds, trim_bits, consistent) in cases {
        let (body, target, names) = fixture_body();
        let mut contract = contract_for(target, &body);
        contract.estimator = Some("aipw".into());
        let program = contract.program.as_mut().unwrap();
        program.commitments.estimator = Some("aipw".into());
        program.commitments.resolved_estimator = Some("aipw".into());
        program.checked_aipw_lowering = Some(CheckedAipwLoweringWire {
            format: 1,
            functional: 0,
            treatment: 0,
            outcome: 1,
            adjustment: Vec::new(),
            population: "all_observed".into(),
            procedure: procedure.into(),
            folds,
            se_kind: "hc1".into(),
            se_lag: None,
            bootstrap_replicates: 0,
            trim_bits,
        });
        contract.identities.program =
            *program_digest(contract.program.as_ref().unwrap()).unwrap().as_bytes();
        seal_claim(&mut contract, &body);
        let consumed =
            replay_analysis_result(&replace_contract_section(&body, names.clone(), &contract))
                .unwrap();
        assert_eq!(
            consumed
                .acceptance
                .unresolved
                .iter()
                .any(|key| key.as_ref() == "program.checked_aipw_lowering"),
            !consistent,
            "{procedure} folds={folds} trim={trim_bits:?}: {:?}",
            consumed.acceptance.unresolved
        );
    }
}

#[test]
fn checked_aipw_rows_require_the_sealed_snapshot_digest() {
    let (body, target, names) = fixture_body();
    let mut contract = contract_for(target, &body);
    contract.estimator = Some("aipw".into());
    let program = contract.program.as_mut().unwrap();
    program.commitments.estimator = Some("aipw".into());
    program.commitments.resolved_estimator = Some("aipw".into());
    program.checked_aipw_lowering = Some(CheckedAipwLoweringWire {
        format: 1,
        functional: 0,
        treatment: 0,
        outcome: 1,
        adjustment: Vec::new(),
        population: "all_observed".into(),
        procedure: "cross_fitted_logistic_ols".into(),
        folds: 5,
        se_kind: "hc1".into(),
        se_lag: None,
        bootstrap_replicates: 0,
        trim_bits: None,
    });
    contract.identities.program =
        *program_digest(contract.program.as_ref().unwrap()).unwrap().as_bytes();
    let row_binding = CheckedAipwRowsWire {
        format: 1,
        rows: vec![0, 2, 4, 6],
        data_snapshot: contract.identities.data_snapshot,
    };
    contract.checked_aipw_rows = Some(row_binding);
    contract.identities.checked_aipw_rows = Some([0; 32]);
    seal_claim(&mut contract, &body);

    let refused = encode_analysis_result_artifact_with_contract(
        &body,
        names.clone(),
        "tampered-aipw-rows",
        Some(&contract),
    )
    .unwrap_err();
    assert!(
        matches!(
            &refused,
            crate::IoError::Convert(message)
                if message.contains("checked_aipw.row_binding")
        ),
        "{refused:?}"
    );
    let consumed =
        replay_analysis_result(&replace_contract_section(&body, names, &contract)).unwrap();
    assert!(
        consumed
            .acceptance
            .unresolved
            .iter()
            .any(|key| { key.as_ref() == "checked_aipw.row_binding" })
    );
}

#[test]
fn prior_requirement_is_bound_to_bayesian_inference_dependencies() {
    let (body, target, names) = fixture_body();
    let mut contract = contract_for(target, &body);
    contract.program.as_mut().unwrap().commitments.prior_required = true;
    seal_claim(&mut contract, &body);

    let unresolved = unresolved_after(&body, &names, &contract);
    assert!(
        unresolved.iter().any(|item| item == "program.commitments.prior_required"),
        "{unresolved:?}"
    );
}

#[test]
fn tampered_claim_fields_fail_the_claim_id() {
    let (body, target, names) = fixture_body();
    let original = contract_for(target, &body);
    let edits: [fn(&mut ClaimSectionWire); 5] = [
        |claim| claim.support_domain = "supported".into(),
        |claim| claim.identification_domain = "unknown".into(),
        |claim| claim.calibration = CalibrationSlotWire::not_measured("forged"),
        |claim| claim.value_bits = Some(3.0f64.to_bits()),
        |claim| claim.execution = Some([5; 32]),
    ];
    for edit in edits {
        let mut contract = original.clone();
        edit(contract.claim.as_mut().unwrap());
        let unresolved = unresolved_after(&body, &names, &contract);
        assert!(unresolved.iter().any(|item| item == "claim.id"), "{unresolved:?}");
    }
}

#[test]
fn calibration_basis_validation_must_match_the_support_coordinate() {
    let (body, target, _) = fixture_body();
    let contract = contract_for(target, &body);
    let basis = contract.claim.as_ref().unwrap().calibration.basis.as_ref().unwrap();
    assert!(super::verify::calibration_basis_matches_contract(&contract, basis));
    let mut mismatched = basis.clone();
    mismatched.key.validation = "cheap".into();
    assert!(!super::verify::calibration_basis_matches_contract(&contract, &mismatched));
    // Legacy metadata stays readable and never claims a validation coordinate.
    mismatched.key.validation.clear();
    assert!(super::verify::calibration_basis_matches_contract(&contract, &mismatched));
}

#[test]
fn tampered_audit_fields_and_slots_fail_the_seal() {
    let (body, target, names) = fixture_body();
    let original = contract_for(target, &body);
    let edits: [fn(&mut AnalysisResultContractWire); 7] = [
        |contract| contract.graph_class = "Pag".into(),
        |contract| contract.structure_source = "accepted".into(),
        |contract| contract.estimator = Some("propensity_weighting".into()),
        |contract| contract.identifier = Some("frontdoor".into()),
        |contract| {
            contract.reasoning.support.value.as_mut().unwrap().empirical = "supported".into();
        },
        |contract| {
            contract.reasoning.assumptions.value.as_mut().unwrap().obligations.push(
                ObligationSectionWire {
                    id: "assumption.0".into(),
                    scope: "program".into(),
                    coordinate: None,
                    kind: "user_assertion".into(),
                    status: "declared".into(),
                },
            );
        },
        |contract| {
            contract.reasoning.uncertainty = SlotSectionWire {
                value: Some(UncertaintySlotWire { components: Vec::new() }),
                unavailable: None,
            };
        },
    ];
    for edit in edits {
        let mut contract = original.clone();
        edit(&mut contract);
        let unresolved = unresolved_after(&body, &names, &contract);
        assert!(unresolved.iter().any(|item| item == "contract.seal"), "{unresolved:?}");
    }
}

#[test]
fn tampered_body_fails_the_claim_id() {
    let (body, target, names) = fixture_body();
    let contract = contract_for(target, &body);
    let edits: [fn(&mut AnalysisResultWire); 4] = [
        |body| body.standard_error = body.standard_error.map(|se| se / 100.0),
        |body| body.refutations.push(refutation("placebo.treatment.permute", true)),
        |body| {
            body.diagnostics.push(crate::DiagnosticWire {
                code: "forged".into(),
                kind: "execution".into(),
                severity: "info".into(),
                message: "forged".into(),
                artifact_id: None,
                fields: Vec::new(),
            });
        },
        |body| body.identification.candidates_examined += 1,
    ];
    for edit in edits {
        let mut tampered = body.clone();
        edit(&mut tampered);
        let unresolved = unresolved_after(&tampered, &names, &contract);
        assert!(unresolved.iter().any(|item| item == "claim.id"), "{unresolved:?}");
    }
}

#[test]
fn forged_premises_with_a_rehashed_chain_are_unresolved() {
    use crate::identity::{identification_digest, program_digest};
    let (body, target, names) = fixture_body();
    let mut contract = contract_for(target, &body);
    let identification = contract.identification.as_mut().unwrap();
    identification.target_question = [7; 32];
    identification.observation = [9; 32];
    let digest = *identification_digest(identification).unwrap().as_bytes();
    contract.identities.identification = digest;
    let program = contract.program.as_mut().unwrap();
    program.identification = digest;
    contract.identities.program = *program_digest(program).unwrap().as_bytes();
    seal_claim(&mut contract, &body);
    let unresolved = unresolved_after(&body, &names, &contract);
    for link in ["identification.target_question", "identification.observation"] {
        assert!(unresolved.iter().any(|item| item == link), "{link}: {unresolved:?}");
    }
}

#[test]
fn resealed_domains_kind_and_support_are_rederived() {
    let (mut body, target, names) = fixture_body();
    body.refutations.push(refutation("overlap.assessment", false));
    let mut contract = contract_for(target, &body);
    contract.reasoning.support.value.as_mut().unwrap().empirical = "supported".into();
    let claim = contract.claim.as_mut().unwrap();
    claim.support_domain = "supported".into();
    claim.kind = "bounds".into();
    claim.value_bits = None;
    seal_claim(&mut contract, &body);
    // Resealing hides nothing: the support label and the claim kind are
    // re-derived from the body the artifact carries.
    let unresolved = unresolved_after(&body, &names, &contract);
    for item in ["reasoning.support.empirical", "claim.kind"] {
        assert!(unresolved.iter().any(|entry| entry == item), "{item}: {unresolved:?}");
    }

    // Domains alone, with the slots left honest, are re-derived too.
    let (body, target, names) = fixture_body();
    let mut contract = contract_for(target, &body);
    contract.claim.as_mut().unwrap().support_domain = "supported".into();
    seal_claim(&mut contract, &body);
    let unresolved = unresolved_after(&body, &names, &contract);
    assert!(unresolved.iter().any(|entry| entry == "claim.domains"), "{unresolved:?}");
}

#[test]
fn legacy_refutation_cbor_and_digest_remain_unchanged() {
    // Independent historical shape and original field order, without the new scope field.
    #[derive(serde::Serialize)]
    struct LegacyReport {
        refuter: String,
        original_ate: f64,
        refuted_ate: f64,
        comparison: f64,
        informative: bool,
        passed: bool,
        failure_condition: Option<String>,
        replicates: u32,
    }
    let legacy = LegacyReport {
        refuter: "overlap.assessment".into(),
        original_ate: 2.0,
        refuted_ate: 2.0,
        comparison: 0.0,
        informative: true,
        passed: true,
        failure_condition: None,
        replicates: 0,
    };
    let old = crate::to_cbor(&legacy).unwrap();
    let current = refutation("overlap.assessment", true);
    let new = crate::to_cbor(&current).unwrap();
    assert_eq!(old, new);
    assert_eq!(blake3::hash(&old), blake3::hash(&new));
    let decoded: RefutationReportWire = crate::from_cbor(&old).unwrap();
    assert_eq!(decoded, current);
    assert!(decoded.scope.is_none());
}

#[test]
fn scoped_report_requires_independent_replay_even_without_empirical_support() {
    use crate::analysis_wire::{RefutationScopeWire, RefutationTargetWire};
    let labels = vec!["value".to_owned()];
    let source = [1; 32];
    let mut writer =
        antecedent_core::identity::CanonicalWriter::new("antecedent.refutation_target");
    writer.text("temporal_effect").text("temporal.frequentist").texts(&labels).bytes(&source);
    let whole_target = RefutationScopeWire::WholeTarget {
        target: RefutationTargetWire {
            version: 1,
            family: "temporal_effect".into(),
            temporal: true,
            bayesian: false,
            labels,
            source,
            identity: writer.finish(),
        },
    };
    // A descriptive route summary is bound to its producer but is no more a replay.
    let route_summary = RefutationScopeWire::RouteSummary { produced_by: [3; 32] };
    for (case, scope) in [("whole target", whole_target), ("route summary", route_summary)] {
        let (mut body, target, names) = fixture_body();
        let mut report = refutation("overlap.assessment", true);
        report.scope = Some(scope);
        body.refutations.push(report);
        assert_eq!(support_empirical(&body.refutations, &[]), None, "{case}");
        let contract = contract_for(target, &body);
        let unresolved = unresolved_after(&body, &names, &contract);
        assert!(
            unresolved.iter().any(|reason| reason == "dependencies.scoped_refutation_replay"),
            "{case}: {unresolved:?}"
        );
    }
}

#[test]
fn support_empirical_distinguishes_pass_failure_limit_and_absence() {
    // A serialized scope is descriptive; it does not assert whole-result support.
    let mut scoped = refutation("overlap.assessment", true);
    scoped.scope = Some(crate::analysis_wire::RefutationScopeWire::WholeTarget {
        target: crate::analysis_wire::RefutationTargetWire {
            version: 1,
            family: "temporal_effect".into(),
            temporal: true,
            bayesian: false,
            labels: vec!["value".into()],
            source: [1; 32],
            identity: [2; 32],
        },
    });
    assert_eq!(support_empirical(&[scoped.clone()], &[]), None);
    assert_eq!(support_empirical(&[refutation("overlap.assessment", true), scoped], &[]), None);
    assert_eq!(support_empirical(&[refutation("placebo.treatment.permute", true)], &[]), None);
    assert_eq!(
        support_empirical(&[refutation("overlap.assessment", true)], &[]).as_deref(),
        Some("supported")
    );
    let failed = [refutation("overlap.assessment", true), refutation("overlap.rule", false)];
    assert_eq!(support_empirical(&failed, &[]).as_deref(), Some("failed:overlap.rule"));
    let limited = [crate::DiagnosticWire {
        code: crate::OVERLAP_LIMITED_DIAGNOSTIC.into(),
        kind: "support".into(),
        severity: "warning".into(),
        message: "the overlap policy changed the answer".into(),
        artifact_id: None,
        fields: Vec::new(),
    }];
    // A binding overlap policy limits support with or without a passing check, and a failed
    // check still wins.
    assert_eq!(support_empirical(&[], &limited).as_deref(), Some("limited:overlap"));
    assert_eq!(
        support_empirical(&[refutation("overlap.assessment", true)], &limited).as_deref(),
        Some("limited:overlap")
    );
    assert_eq!(support_empirical(&failed, &limited).as_deref(), Some("failed:overlap.rule"));
    // Any body diagnostic whose code ends in `.limited` limits support; the label is the code
    // without the suffix and without a leading `estimate.`.
    let limited_code = |code: &str| {
        [crate::DiagnosticWire {
            code: code.into(),
            kind: "scientific".into(),
            severity: "warning".into(),
            message: "weakly supported".into(),
            artifact_id: None,
            fields: Vec::new(),
        }]
    };
    for (code, label) in [
        (crate::BOOTSTRAP_LIMITED_DIAGNOSTIC, "limited:bootstrap"),
        (crate::MCMC_LIMITED_DIAGNOSTIC, "limited:mcmc"),
        ("cyclic.fit.limited", "limited:cyclic.fit"),
    ] {
        assert_eq!(support_empirical(&[], &limited_code(code)).as_deref(), Some(label));
    }
    // A code that merely mentions `limited`, or is only the suffix, does not limit support.
    assert_eq!(support_empirical(&[], &limited_code("estimate.overlap.limited_note")), None);
    assert_eq!(support_empirical(&[], &limited_code(".limited")), None);
    // A failed non-support refuter limits support under its own id, never contradicts it.
    let placebo_failed = [refutation("placebo.treatment.permute", false)];
    assert_eq!(
        support_empirical(&placebo_failed, &[]).as_deref(),
        Some("limited:refuter.placebo.treatment.permute")
    );
    let rcc_failed =
        [refutation("placebo.treatment.permute", true), refutation("random_common_cause", false)];
    assert_eq!(
        support_empirical(&rcc_failed, &[]).as_deref(),
        Some("limited:refuter.random_common_cause")
    );
    // Precedence: failed support check > limited diagnostic > failed other refuter > supported.
    let mixed = [refutation("overlap.rule", false), refutation("placebo.treatment.permute", false)];
    assert_eq!(
        support_empirical(&mixed, &limited_code(crate::BOOTSTRAP_LIMITED_DIAGNOSTIC)).as_deref(),
        Some("failed:overlap.rule")
    );
    assert_eq!(
        support_empirical(&placebo_failed, &limited_code(crate::BOOTSTRAP_LIMITED_DIAGNOSTIC))
            .as_deref(),
        Some("limited:bootstrap")
    );
    let passing_support_failed_other =
        [refutation("overlap.assessment", true), refutation("placebo.treatment.permute", false)];
    assert_eq!(
        support_empirical(&passing_support_failed_other, &[]).as_deref(),
        Some("limited:refuter.placebo.treatment.permute")
    );
    let support = |empirical: &str| SupportSlotWire {
        matrix_status: "supported".into(),
        matrix_coordinate: None,
        empirical: empirical.into(),
    };
    assert_eq!(claim_domains(Some(&support("supported")), None).support, "supported");
    assert_eq!(claim_domains(Some(&support("failed:overlap.rule")), None).support, "contradicted");
    for label in
        ["limited:overlap", "limited:bootstrap", "limited:refuter.placebo.treatment.permute"]
    {
        assert_eq!(claim_domains(Some(&support(label)), None).support, "limited", "{label}");
    }
    assert_eq!(claim_domains(Some(&support("unavailable:not_evaluated")), None).support, "unknown");
}

#[test]
fn partially_identified_single_atom_is_bounds() {
    let (body, _, _) = fixture_body();
    let slot = IdentificationSlotWire {
        status: "partially_identified".into(),
        identified_mass: 1.0,
        unidentified_mass: 0.0,
        unevaluable_mass: 0.0,
        incomplete_search_mass: 0.0,
        full_mass_scope: true,
        search_capped: false,
        weight_basis: None,
    };
    assert_eq!(claim_kind_name(&body, Some(&slot)), "bounds");
}

#[test]
fn structural_masses_and_calibration_projection_are_checked_separately() {
    use crate::{StructuralResponseMixtureWire, StructuralWeightBasisWire};
    let (mut body, target, names) = fixture_body();
    let mut contract = contract_for(target, &body);
    let header = AnalysisResultHeader { variable_names: names };
    body.structural_response = Some(StructuralResponseMixtureWire {
        weight_basis: StructuralWeightBasisWire::PosteriorProbability,
        atoms: vec![],
        identified_mass: 0.4,
        unidentified_mass: 0.3,
        unevaluable_mass: 0.2,
        subsampled_out_mass: 0.1,
        identified_set: None,
        identified_set_interval: None,
        conditional_on_identified: None,
        full_mass_scope: true,
        truncated_atoms: 0,
    });
    let slot = contract.reasoning.identification.value.as_mut().unwrap();
    slot.identified_mass = 0.4;
    slot.unidentified_mass = 0.3;
    slot.unevaluable_mass = 0.2;
    slot.incomplete_search_mass = 0.1;
    slot.weight_basis = Some("posterior_probability".into());
    let mut reasons = Vec::new();
    super::verify::note_published_claim(&header, &body, &contract, &mut reasons);
    assert!(!reasons.contains(&ContractReason::ReasoningIdentificationMasses));
    assert!(!reasons.contains(&ContractReason::ReasoningIdentificationWeightBasis));
    for field in 0..4 {
        let mut changed = body.clone();
        let mixture = changed.structural_response.as_mut().unwrap();
        match field {
            0 => mixture.identified_mass += 0.1,
            1 => mixture.unidentified_mass += 0.1,
            2 => mixture.unevaluable_mass += 0.1,
            _ => mixture.subsampled_out_mass += 0.1,
        }
        let mut found = Vec::new();
        super::verify::note_published_claim(&header, &changed, &contract, &mut found);
        assert_eq!(
            found
                .iter()
                .filter(|reason| **reason == ContractReason::ReasoningIdentificationMasses)
                .count(),
            1,
            "structural mass mismatch: {field}"
        );
    }
    let mut wrong_basis = contract.clone();
    wrong_basis.reasoning.identification.value.as_mut().unwrap().weight_basis = None;
    let mut found = Vec::new();
    super::verify::note_published_claim(&header, &body, &wrong_basis, &mut found);
    assert!(found.contains(&ContractReason::ReasoningIdentificationWeightBasis));

    let mut claim = contract.claim.clone().unwrap();
    let basis = claim.calibration.basis.as_mut().unwrap();
    basis.scope.unidentified_mass = 0.6;
    let mut reasons = Vec::new();
    super::verify::verify_claim_calibration(&contract, &claim, true, &mut reasons);
    assert!(!reasons.contains(&ContractReason::ClaimCalibrationBasis));
    claim.calibration.basis.as_mut().unwrap().scope.unidentified_mass = 0.3;
    let mut reasons = Vec::new();
    super::verify::verify_claim_calibration(&contract, &claim, true, &mut reasons);
    assert!(reasons.contains(&ContractReason::ClaimCalibrationBasis));
    claim.calibration.basis.as_mut().unwrap().scope.unidentified_mass = 0.6;
    let mut missing_program = contract.clone();
    missing_program.program = None;
    let mut reasons = Vec::new();
    super::verify::verify_claim_calibration(&missing_program, &claim, true, &mut reasons);
    assert!(reasons.contains(&ContractReason::ClaimCalibrationBasis));
}

#[test]
fn claim_kind_is_never_point_short_of_full_identified_mass_or_for_unknown_status() {
    let (body, _, _) = fixture_body();
    let slot =
        |status: &str, identified: f64, unevaluable: f64, incomplete: f64| IdentificationSlotWire {
            status: status.into(),
            identified_mass: identified,
            unidentified_mass: 0.0,
            unevaluable_mass: unevaluable,
            incomplete_search_mass: incomplete,
            full_mass_scope: true,
            search_capped: false,
            weight_basis: None,
        };
    let identified = "nonparametrically_identified";
    assert_eq!(claim_kind_name(&body, Some(&slot(identified, 1.0, 0.0, 0.0))), "point");
    assert_eq!(claim_kind_name(&body, Some(&slot(identified, 0.6, 0.0, 0.4))), "mixture");
    assert_eq!(claim_kind_name(&body, Some(&slot(identified, 0.75, 0.25, 0.0))), "mixture");
    for status in ["not_certified", "proven_non_transportable", "surprise"] {
        assert_eq!(claim_kind_name(&body, Some(&slot(status, 1.0, 0.0, 0.0))), "incomplete");
    }
}

fn not_claimed_section() -> SlotSectionWire<IdentificationSlotWire> {
    SlotSectionWire { value: None, unavailable: Some("not_claimed".into()) }
}

#[test]
fn identification_not_claimed_implies_an_associational_claim_with_its_own_domains() {
    let (body, _, _) = fixture_body();
    let section = not_claimed_section();
    assert!(identification_not_claimed(&section));
    assert_eq!(claim_kind_name_of_section(&body, &section), "associational");
    let domains = claim_domains_of_section(None, &section);
    assert_eq!(domains.identification, "not_claimed");
    assert_eq!(domains.evaluated, "evaluated");
    assert_eq!(domains.support, "unknown");

    // Another unavailable reason establishes nothing about identification: the claim is
    // incomplete, never a point, and its identification domain is unknown.
    let other = SlotSectionWire { value: None, unavailable: Some("not_prepared".into()) };
    assert!(!identification_not_claimed(&other));
    assert_eq!(claim_kind_name_of_section(&body, &other), "incomplete");
    assert_eq!(claim_kind_name(&body, None), "incomplete");
    assert_eq!(claim_domains_of_section(None, &other).identification, "unknown");

    // A present slot reads exactly as before.
    let slot = IdentificationSlotWire {
        status: "nonparametrically_identified".into(),
        identified_mass: 1.0,
        unidentified_mass: 0.0,
        unevaluable_mass: 0.0,
        incomplete_search_mass: 0.0,
        full_mass_scope: true,
        search_capped: false,
        weight_basis: None,
    };
    let present = SlotSectionWire { value: Some(slot.clone()), unavailable: None };
    assert!(!identification_not_claimed(&present));
    assert_eq!(claim_kind_name_of_section(&body, &present), claim_kind_name(&body, Some(&slot)));
    assert_eq!(claim_kind_of_section(&body, &present).as_str(), "point");
    assert_eq!(claim_domains_of_section(None, &present), claim_domains(None, Some(&slot)));

    let mut partial = slot.clone();
    partial.identified_mass = 0.6;
    partial.unidentified_mass = 0.4;
    let partial_section = SlotSectionWire { value: Some(partial), unavailable: None };
    assert_eq!(claim_kind_of_section(&body, &partial_section).as_str(), "mixture");
    assert_ne!(claim_kind_of_section(&body, &partial_section).as_str(), "point");

    for (identified, remainder) in [(0.0, 0.0), (0.6, 0.0), (1.0, 0.4), (1.5, -0.5), (-0.5, 1.5)] {
        let invalid = IdentificationSlotWire {
            identified_mass: identified,
            unidentified_mass: remainder,
            ..slot.clone()
        };
        assert_eq!(claim_kind_name(&body, Some(&invalid)), "incomplete");
        assert_eq!(claim_domains(None, Some(&invalid)).identification, "unknown");
    }
    let mut non_finite = slot;
    non_finite.identified_mass = f64::NAN;
    let non_finite_section = SlotSectionWire { value: Some(non_finite.clone()), unavailable: None };
    assert_eq!(claim_kind_of_section(&body, &non_finite_section).as_str(), "incomplete");
    assert_ne!(claim_kind_of_section(&body, &non_finite_section).as_str(), "point");
    assert_ne!(
        claim_domain_statuses(None, Some(&non_finite)).identification,
        antecedent_contract::DomainStatus::Identified
    );
    let mut infinite = non_finite.clone();
    infinite.identified_mass = 1.0;
    infinite.unidentified_mass = f64::INFINITY;
    let infinite_section = SlotSectionWire { value: Some(infinite.clone()), unavailable: None };
    assert_eq!(claim_kind_of_section(&body, &infinite_section).as_str(), "incomplete");
    assert_ne!(
        claim_domain_statuses(None, Some(&infinite)).identification,
        antecedent_contract::DomainStatus::Identified
    );
    infinite.unidentified_mass = f64::NEG_INFINITY;
    let negative_section = SlotSectionWire { value: Some(infinite.clone()), unavailable: None };
    assert_eq!(claim_kind_of_section(&body, &negative_section).as_str(), "incomplete");
    assert_ne!(
        claim_domain_statuses(None, Some(&infinite)).identification,
        antecedent_contract::DomainStatus::Identified
    );
}

#[test]
fn the_consumer_rederives_an_associational_claim_and_refuses_a_forged_one() {
    let (body, target, names) = fixture_body();
    let associational = |mutate: &dyn Fn(&mut AnalysisResultContractWire)| {
        let mut contract = contract_for(target.clone(), &body);
        contract.reasoning.identification = not_claimed_section();
        let claim = contract.claim.as_mut().unwrap();
        claim.kind = "associational".into();
        claim.value_bits = None;
        claim.identification_domain = "not_claimed".into();
        claim.evaluated_domain = "evaluated".into();
        mutate(&mut contract);
        seal_claim(&mut contract, &body);
        replay_analysis_result(&replace_contract_section(&body, names.clone(), &contract))
            .unwrap()
            .acceptance
            .unresolved
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
    };

    // The claim identity, kind, value and domains all re-derive from the body and the slot.
    let honest = associational(&|_| {});
    for reason in ["claim.id", "claim.kind", "claim.value", "claim.domains"] {
        assert!(!honest.iter().any(|entry| entry == reason), "{reason}: {honest:?}");
    }

    // A point claim cannot sit over a slot that says identification is not claimed.
    let forged_kind = associational(&|contract| {
        let claim = contract.claim.as_mut().unwrap();
        claim.kind = "point".into();
        claim.value_bits = body.estimate.map(f64::to_bits);
    });
    assert!(forged_kind.iter().any(|entry| entry == "claim.kind"), "{forged_kind:?}");

    // Nor can an associational claim assert an identified domain.
    let forged_domain = associational(&|contract| {
        contract.claim.as_mut().unwrap().identification_domain = "identified".into();
    });
    assert!(forged_domain.iter().any(|entry| entry == "claim.domains"), "{forged_domain:?}");

    // An associational claim carries no scalar value.
    let forged_value = associational(&|contract| {
        contract.claim.as_mut().unwrap().value_bits = body.estimate.map(f64::to_bits);
    });
    assert!(forged_value.iter().any(|entry| entry == "claim.value"), "{forged_value:?}");
}

#[test]
fn an_associational_claim_changes_no_identity_of_an_existing_kind() {
    let (body, target, _) = fixture_body();
    let point = contract_for(target.clone(), &body);
    let mut associational = point.clone();
    associational.claim.as_mut().unwrap().kind = "associational".into();
    seal_claim(&mut associational, &body);
    let point_id = point.claim.as_ref().unwrap().claim_id;
    let associational_id = associational.claim.as_ref().unwrap().claim_id;
    assert_ne!(point_id, associational_id, "the kind is part of the claim identity");
    // A point claim sealed again is the claim it was: the new kind adds no tag to old ones.
    let mut again = point.clone();
    seal_claim(&mut again, &body);
    assert_eq!(again.claim.as_ref().unwrap().claim_id, point_id);
}

fn orthogonal_direct_fit() -> crate::NestedCounterfactualFitWire {
    crate::NestedCounterfactualFitWire {
        format: 1,
        complete_case_rows: 4,
        gram: [4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0],
        outcome_cross: [0.0, 8.0, 0.0],
    }
}

fn nested_query_wire() -> CausalQueryWire {
    causal_query_to_wire(&CausalQuery::NestedCounterfactual(
        antecedent_core::NestedCounterfactualQuery::with_levels(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            VariableId::from_raw(2),
            0.0,
            1.0,
        )
        .unwrap(),
    ))
    .unwrap()
}

#[test]
fn bayesian_nested_point_must_match_the_solved_natural_direct_effect() {
    let bind = |estimate: f64| {
        let (mut body, target, _) = fixture_body();
        body.estimate = Some(estimate);
        body.standard_error = None;
        body.interval_lower = None;
        body.interval_upper = None;
        body.posterior_artifact = None;
        let query = nested_query_wire();
        body.query = query.clone();
        body.identification.query = query.clone();
        body.identification.estimands = vec![crate::IdentifiedEstimandWire {
            method: "path_specific.natural".into(),
            adjustment_set: Vec::new(),
            instruments: Vec::new(),
            mediators: vec![1],
            functional: 0,
            rd_design: None,
        }];
        let mut contract = contract_for(target, &body);
        contract.identifier = Some("path_specific.natural".into());
        contract.estimator = Some("mediation.linear".into());
        contract.target.query = query;
        contract.inference_binding.as_mut().unwrap().inference = "bayesian".into();
        let program = contract.program.as_mut().unwrap();
        program.commitments.resolved_estimator = Some("mediation.linear".into());
        program.commitments.inference = "bayesian".into();
        program.checked_nested_counterfactual = Some(crate::CheckedNestedCounterfactualWire {
            format: 1,
            treatment: 0,
            mediator: 1,
            outcome: 2,
            control_bits: 0.0f64.to_bits(),
            active_bits: 1.0f64.to_bits(),
            model: "linear_gaussian".into(),
            procedure: "natural_direct_shared_exogenous".into(),
        });
        if let crate::GraphIdentityWire::Dag(dag) =
            &mut contract.identification.as_mut().unwrap().graph
        {
            dag.node_count = 3;
            dag.edges = vec![(0, 1), (0, 2), (1, 2)];
        }
        contract.data_snapshot.as_mut().unwrap().nested_counterfactual_fit =
            Some(orthogonal_direct_fit());
        (body, contract)
    };
    let (matched, contract) = bind(2.0);
    assert_eq!(verify_nested_counterfactual_result(&contract, &matched), Ok(()));
    let (wrong, contract) = bind(99.0);
    assert_eq!(
        verify_nested_counterfactual_result(&contract, &wrong),
        Err(ContractReason::BodyNestedCounterfactualEstimate)
    );
}

#[test]
fn temporal_nested_point_must_match_the_solved_natural_direct_effect() {
    let (mut body, target, names) = fixture_body();
    body.standard_error = None;
    body.interval_lower = None;
    body.interval_upper = None;
    body.posterior_artifact = None;
    body.estimate = Some(99.0);
    let query = nested_query_wire();
    body.query = query.clone();
    let mut contract = contract_for(target, &body);
    contract.graph_class = "TemporalDag".into();
    contract.target.query = query;
    contract.estimator = Some("temporal.linear.adjustment".into());
    let program = contract.program.as_mut().unwrap();
    program.commitments.estimator = contract.estimator.clone();
    program.commitments.resolved_estimator = contract.estimator.clone();
    contract.data_snapshot.as_mut().unwrap().nested_counterfactual_fit =
        Some(orthogonal_direct_fit());
    let header = AnalysisResultHeader { variable_names: names };
    let wrong = verify_contract_against_body(&header, &body, &contract);
    assert!(
        wrong.iter().any(|reason| reason.as_ref() == "body.temporal_nested_point"),
        "{wrong:?}"
    );
    body.estimate = Some(2.0);
    let matched = verify_contract_against_body(&header, &body, &contract);
    assert!(
        !matched.iter().any(|reason| reason.as_ref() == "dependencies.checked_estimator_operation"),
        "{matched:?}"
    );
    assert!(
        !matched.iter().any(|reason| reason.as_ref() == "body.temporal_nested_point"),
        "{matched:?}"
    );
    contract.data_snapshot.as_mut().unwrap().nested_counterfactual_fit = None;
    let unbound = verify_contract_against_body(&header, &body, &contract);
    assert!(
        unbound.iter().any(|reason| reason.as_ref() == "dependencies.checked_estimator_operation")
    );
    assert!(
        unbound
            .iter()
            .any(|reason| reason.as_ref() == "dependencies.nested_counterfactual_fit_moments"),
        "{unbound:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines, reason = "a table-driven case list or fixture-heavy check")]
#[allow(clippy::items_after_statements, reason = "a table-driven case list or fixture-heavy check")]
fn temporal_nested_result_carries_the_uncertainty_of_its_inference_mode() {
    let (mut body, target, names) = fixture_body();
    let query = nested_query_wire();
    body.query = query.clone();
    // The plug-in natural direct effect of `orthogonal_direct_fit` is 2.0.
    body.estimate = Some(2.0);
    body.posterior_artifact = None;
    let mut contract = contract_for(target, &body);
    contract.graph_class = "TemporalDag".into();
    contract.target.query = query;
    contract.data_snapshot.as_mut().unwrap().nested_counterfactual_fit =
        Some(orthogonal_direct_fit());
    let header = AnalysisResultHeader { variable_names: names };

    type Edit = fn(&mut AnalysisResultWire);
    // Frequentist: the shared-block SE and its interval around the plug-in.
    let frequentist: Edit = |body| {
        body.standard_error = Some(0.1);
        body.interval_lower = Some(1.8);
        body.interval_upper = Some(2.2);
    };
    // Bayesian: the slope-posterior summary and its artifact beside the plug-in.
    let bayesian: Edit = |body| {
        body.standard_error = Some(0.1);
        body.interval_lower = Some(1.85);
        body.interval_upper = Some(2.25);
        body.posterior_artifact = Some(vec![1u8]);
    };
    let bare_point: Edit = |body| {
        body.standard_error = None;
        body.interval_lower = None;
        body.interval_upper = None;
        body.posterior_artifact = None;
    };
    let unchanged: Edit = |_| {};
    // (case, inference mode, accepted summary, forgery applied to it, flagged)
    let cases: [(&str, &str, Edit, Edit, bool); 14] = [
        ("accepted frequentist interval", "frequentist", frequentist, unchanged, false),
        (
            "frequentist estimate off the moments",
            "frequentist",
            frequentist,
            |body| {
                body.estimate = Some(2.5);
                body.interval_upper = Some(2.7);
            },
            true,
        ),
        (
            "inverted interval",
            "frequentist",
            frequentist,
            |body| {
                body.interval_lower = Some(2.2);
                body.interval_upper = Some(1.8);
            },
            true,
        ),
        ("one endpoint", "frequentist", frequentist, |body| body.interval_upper = None, true),
        (
            "interval excludes the estimate",
            "frequentist",
            frequentist,
            |body| {
                body.interval_lower = Some(2.1);
                body.interval_upper = Some(2.3);
            },
            true,
        ),
        (
            "posterior under frequentist inference",
            "frequentist",
            frequentist,
            |body| body.posterior_artifact = Some(vec![1u8]),
            true,
        ),
        ("accepted Bayesian posterior summary", "bayesian", bayesian, unchanged, false),
        (
            "inverted credible interval",
            "bayesian",
            bayesian,
            |body| {
                body.interval_lower = Some(2.25);
                body.interval_upper = Some(1.85);
            },
            true,
        ),
        (
            "Bayesian estimate off the moments",
            "bayesian",
            bayesian,
            |body| body.estimate = Some(3.0),
            true,
        ),
        (
            "negative posterior standard deviation",
            "bayesian",
            bayesian,
            |body| body.standard_error = Some(-0.1),
            true,
        ),
        ("bare point under frequentist inference", "frequentist", bare_point, unchanged, false),
        ("bare point under Bayesian inference", "bayesian", bare_point, unchanged, false),
        ("bare point after a frequentist summary", "frequentist", frequentist, bare_point, false),
        ("bare point after a Bayesian summary", "bayesian", bayesian, bare_point, false),
    ];
    for (case, inference, accepted, forgery, flagged) in cases {
        let mut body = body.clone();
        let mut contract = contract.clone();
        contract.inference_binding.as_mut().unwrap().inference = inference.into();
        accepted(&mut body);
        forgery(&mut body);
        let reported = verify_contract_against_body(&header, &body, &contract)
            .iter()
            .any(|reason| reason.as_ref() == "body.temporal_nested_point");
        assert_eq!(reported, flagged, "{case}");
    }
}

#[test]
fn mixture_masses_must_sum_to_one() {
    validate_mixture_masses(0.5, 0.3, 0.2, 0.0).unwrap();
    let refused =
        |result: Result<(), crate::IoError>| matches!(result, Err(crate::IoError::Convert(_)));
    // A sum short of one, then masses outside [0, 1] or not finite.
    assert!(refused(validate_mixture_masses(0.5, 0.3, 0.1, 0.0)), "sum below one");
    assert!(refused(validate_mixture_masses(1.2, 0.0, 0.0, 0.0)), "mass above one");
    assert!(refused(validate_mixture_masses(f64::NAN, 0.0, 0.0, 0.0)), "non-finite mass");
    assert!(refused(validate_mixture_masses(-0.1, 1.1, 0.0, 0.0)), "negative mass");
    // The sum tolerance is 1e-12: a sum off by 5e-13 passes, one off by 5e-12 does not.
    validate_mixture_masses(0.5, 0.3, 0.2 + 5e-13, 0.0).unwrap();
    assert!(refused(validate_mixture_masses(0.5, 0.3, 0.2 + 5e-12, 0.0)), "sum off by 5e-12");
}

#[test]
fn moment_replay_inverse_is_scale_free_and_refuses_collinear_moments() {
    // The former `pivot <= 1e-12 * max|entry|` rule called a design with one column in
    // units of 1e6 singular (the small pivot is 1e-12 of the largest entry); the
    // equilibrated inverse recovers it, and a genuinely collinear Gram is still refused.
    let gram = [4.0, 0.0, 0.0, 0.0, 1e-12, 0.0, 0.0, 0.0, 9.0e12];
    let inverse = invert_linear_moments(&gram, 3).expect("a scaled diagonal is invertible");
    let beta = apply_moment_inverse(&inverse, &[4.0, 2e-12, 9.0e12], 3).unwrap();
    for (got, want) in beta.iter().zip([1.0, 2.0, 1.0]) {
        assert!((got - want).abs() < 1e-9, "{beta:?}");
    }
    let collinear = [1.0, 2.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 1.0];
    assert!(invert_linear_moments(&collinear, 3).is_none());
    assert!(invert_linear_moments(&[0.0; 9], 3).is_none());
    let mut non_finite = gram;
    non_finite[0] = f64::NAN;
    assert!(invert_linear_moments(&non_finite, 3).is_none());
}

#[test]
fn portable_family_evidence_is_sealed_and_an_estimators_own_covariance_is_not_family_evidence() {
    for (case, simultaneous) in [
        ("an estimator's own summary covariance", None),
        ("portable family evidence", Some((1.6, 2.4, 0.95))),
    ] {
        let (mut body, target, names) = fixture_body();
        body.joint_covariance = Some(crate::JointCovarianceWire { dim: 1, values: vec![0.04] });
        body.simultaneous_interval = simultaneous;
        let contract = contract_for(target, &body);
        let encoded = to_bytes(&body, names.clone(), Some(&contract));
        let consumed = replay_analysis_result(&encoded).unwrap();
        assert_eq!(consumed.body.joint_covariance, body.joint_covariance, "{case}");
        assert_eq!(consumed.body.simultaneous_interval, body.simultaneous_interval, "{case}");
        let needs_family_replay = consumed
            .acceptance
            .unresolved
            .iter()
            .any(|reason| reason.as_ref() == "dependencies.checked_batch_family_operation");
        assert_eq!(needs_family_replay, simultaneous.is_some(), "{case}");
        if simultaneous.is_none() {
            continue;
        }
        assert!(!consumed.acceptance.accepts_as_replayed_program(), "{case}");
        assert_eq!(
            consumed.acceptance.unresolved.as_ref(),
            &[std::sync::Arc::<str>::from("dependencies.checked_batch_family_operation")]
        );
        let before = result_digest(&body).unwrap();
        body.joint_covariance.as_mut().unwrap().values[0] = 0.09;
        assert_ne!(result_digest(&body).unwrap(), before);
        let refused = encode_analysis_result_artifact_with_contract(
            &body,
            names,
            "tampered-family",
            Some(&contract),
        )
        .unwrap_err();
        assert!(
            matches!(&refused, crate::IoError::Convert(message) if message.contains("claim.id")),
            "{refused:?}"
        );
    }
}

#[test]
fn graphless_calibration_validation_is_bound_to_checked_route_and_no_suite() {
    use antecedent_core::{PanelDidQuery, RandomizedEffectQuery};
    use std::sync::Arc;
    let (body, target, _) = fixture_body();
    let panel = PanelDidQuery::new(
        VariableId::from_raw(1),
        [true, true, false, false],
        [false, true, false, true],
        ["a", "a", "b", "b"].map(Arc::<str>::from),
        ["x", "x", "y", "y"].map(Arc::<str>::from),
    );
    let trial = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(1),
        vec![false, true],
        vec![0.5, 0.5],
        ["a", "b"].map(Arc::<str>::from),
        ["a", "b"].map(Arc::<str>::from),
        ("control", "treated"),
    );
    let cases = [
        (
            CausalQuery::PanelDid(panel),
            "graphless:difference_in_differences/two_period_panel/cluster/normal",
            "frequentist",
            "analytic_se",
            "cluster",
        ),
        (
            CausalQuery::RandomizedEffect(trial),
            "graphless:randomized_effect/bernoulli/gaussian_ipow_modular_posterior/conditional_pseudo_posterior_pointwise_95_quantiles",
            "bayesian",
            "posterior_quantile",
            "iid",
        ),
    ];
    for (query, coordinate, inference, interval, dependence) in cases {
        let mut contract = contract_for(target.clone(), &body);
        contract.target.query = causal_query_to_wire(&query).unwrap();
        contract.graph_class = "RandomizedTrial".into();
        contract.structure_source = "randomized_trial".into();
        let support = contract.reasoning.support.value.as_mut().unwrap();
        support.matrix_status = "supported".into();
        support.matrix_coordinate = Some(coordinate.into());
        contract.program.as_mut().unwrap().commitments.inference = inference.into();
        contract.program.as_mut().unwrap().commitments.validation_suite = None;
        contract.inference_binding.as_mut().unwrap().validation_suite = None;
        contract.inference_binding.as_mut().unwrap().inference = inference.into();
        let mut basis = contract.claim.as_ref().unwrap().calibration.basis.clone().unwrap();
        basis.key.query =
            if interval == "analytic_se" { "PanelDid" } else { "RandomizedEffect" }.into();
        basis.key.graph_class = "RandomizedTrial".into();
        basis.key.structure = "design".into();
        basis.key.inference = inference.into();
        basis.key.interval_method = interval.into();
        basis.key.dependence = dependence.into();
        basis.key.validation = "not_applicable".into();
        assert!(super::verify::calibration_basis_matches_contract(&contract, &basis));
        for forged in ["none", "cheap", "full", "unrecognized"] {
            basis.key.validation = forged.into();
            assert!(
                !super::verify::calibration_basis_matches_contract(&contract, &basis),
                "{forged}"
            );
        }
        basis.key.validation = "not_applicable".into();
        let mut forged_axis = basis.clone();
        forged_axis.key.query = "Unknown".into();
        forged_axis.key.structure = "fixed".into();
        assert!(!super::verify::calibration_basis_matches_contract(&contract, &forged_axis));
        contract.program.as_mut().unwrap().commitments.validation_suite =
            Some("validation.full".into());
        assert!(!super::verify::calibration_basis_matches_contract(&contract, &basis));
        contract.program.as_mut().unwrap().commitments.validation_suite = None;
        contract.inference_binding.as_mut().unwrap().validation_suite =
            Some("validation.full".into());
        assert!(!super::verify::calibration_basis_matches_contract(&contract, &basis));
        contract.inference_binding = None;
        assert!(!super::verify::calibration_basis_matches_contract(&contract, &basis));
        // Old artifacts remain readable but the calibration matcher rejects
        // an empty validation key for any positive record match.
        basis.key.validation.clear();
        basis.key.query = "Unknown".into();
        basis.key.structure = "fixed".into();
        assert!(super::verify::calibration_basis_matches_contract(&contract, &basis));
    }
}

/// Replay of a declared cross-fitted doubly-robust fit from a full-source witness.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "the tables are small synthetic columns built from small indices"
)]
mod dr_replay {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use antecedent_core::{CancellationToken, ExecutionContext};
    use antecedent_learn::dr_replay::{DrOverlap, DrReplayInput, DrReplaySpec, replay_dr_ate};
    use antecedent_learn::{
        ElasticNetSpec, LearnerSpec, LinearSpec, LogisticSpec, PredictionMap, RidgeSpec,
    };

    use super::super::dr_replay::{DrReplayRefusal, SourceReplayBounds, verify_checked_dr_replay};
    use super::super::verify::{
        verify_contract_against_body_with_source, verify_contract_for_encoding_with_source,
    };
    use super::*;
    use crate::contract_wire::{
        CHECKED_DR_LOWERING_FORMAT, CHECKED_DR_PROCEDURE, CheckedDrLoweringWire, CheckedLearnerWire,
    };
    use crate::identity::{DataPartitionIdentityWire, data_snapshot_digest};
    use crate::source_witness::{
        SOURCE_WITNESS_FORMAT, SourceColumnWire, SourceWitnessError, SourceWitnessLimits,
        SourceWitnessWire,
    };

    const SEED: u64 = 11;
    const ROWS: usize = 60;
    const MISMATCH: &str = "dependencies.checked_dr_replay_mismatch";
    const SOURCE: &str = "dependencies.checked_dr_replay_source";
    const UNSUPPORTED: &str = "dependencies.checked_dr_replay_unsupported";
    const RESOURCE: &str = "dependencies.checked_dr_replay_resource";
    const OPERATION: &str = "dependencies.checked_estimator_operation";

    const LINEAR: LearnerSpec = LearnerSpec::Linear(LinearSpec {});
    const LOGISTIC: LearnerSpec = LearnerSpec::Logistic(LogisticSpec { ridge_lambda: 0.0 });

    /// What a case is built from: columns in dense id order (treatment 0, outcome 1, then
    /// the rest), and the adjustment ids among them.
    struct CaseSpec {
        names: Vec<&'static str>,
        columns: Vec<Vec<f64>>,
        adjustment: Vec<u32>,
        outcome: LearnerSpec,
        folds: usize,
    }

    /// A consistent doubly-robust contract, its body and its witness.
    #[derive(Clone)]
    struct Case {
        header: AnalysisResultHeader,
        body: AnalysisResultWire,
        contract: AnalysisResultContractWire,
        witness: SourceWitnessWire,
    }

    fn arm(i: usize) -> f64 {
        f64::from(u8::from(i.is_multiple_of(2)))
    }

    fn covariate(i: usize) -> f64 {
        ((i * 7) % 13) as f64 / 13.0
    }

    /// `y = 1.5 + 2 t - 0.75 z`, exactly linear with a constant propensity design, so the
    /// average effect is exactly 2 whatever the folds. With `scatter` a deterministic
    /// residual is added, so the fit depends on the folds.
    fn linear_table(scatter: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let t: Vec<f64> = (0..ROWS).map(arm).collect();
        let z: Vec<f64> = (0..ROWS).map(covariate).collect();
        let y: Vec<f64> = (0..ROWS)
            .map(|i| {
                let residual = if scatter { ((i * i) % 7) as f64 * 0.1 } else { 0.0 };
                1.5 + 2.0 * t[i] - 0.75 * z[i] + residual
            })
            .collect();
        (t, y, z)
    }

    fn witness_of(columns: &[Vec<f64>]) -> SourceWitnessWire {
        SourceWitnessWire {
            format: SOURCE_WITNESS_FORMAT,
            row_count: columns[0].len() as u64,
            columns: columns
                .iter()
                .enumerate()
                .map(|(index, values)| SourceColumnWire {
                    variable: u32::try_from(index).unwrap(),
                    values: values.clone(),
                })
                .collect(),
        }
    }

    fn names_of(spec: &[&str]) -> Vec<String> {
        spec.iter().map(|name| (*name).to_owned()).collect()
    }

    fn content_of(witness: &SourceWitnessWire, names: &[String]) -> [u8; 32] {
        witness.to_storage(names, &SourceWitnessLimits::default()).unwrap().content_digest()
    }

    fn lowering_of(spec: &CaseSpec) -> CheckedDrLoweringWire {
        CheckedDrLoweringWire {
            format: CHECKED_DR_LOWERING_FORMAT,
            treatment: 0,
            outcome: 1,
            adjustment: spec.adjustment.clone(),
            population: "all_observed".into(),
            procedure: CHECKED_DR_PROCEDURE.into(),
            folds: spec.folds as u64,
            outcome_learner: CheckedLearnerWire::from_spec(spec.outcome).unwrap(),
            treatment_learner: CheckedLearnerWire::from_spec(LOGISTIC).unwrap(),
            final_learner: CheckedLearnerWire::from_spec(LINEAR).unwrap(),
            overlap_clip_bits: Some(0.01_f64.to_bits()),
            overlap_trim_bits: None,
            overlap_declared: false,
            active_level_above_control: true,
            intercept: true,
        }
    }

    /// Recompute every digest a forger can compute: the program and the snapshot identity, the
    /// seal and the claim.
    fn reseal(contract: &mut AnalysisResultContractWire, body: &AnalysisResultWire) {
        contract.identities.program =
            *program_digest(contract.program.as_ref().unwrap()).unwrap().as_bytes();
        contract.identities.data_snapshot =
            *data_snapshot_digest(contract.data_snapshot.as_ref().unwrap()).unwrap().as_bytes();
        if let Some(claim) = contract.claim.as_mut() {
            claim.value_bits = body.estimate.map(f64::to_bits);
        }
        seal_claim(contract, body);
    }

    /// Bind `witness` as the snapshot's table and reseal.
    fn bind_snapshot(case: &mut Case, witness: &SourceWitnessWire) {
        let content = content_of(witness, &case.header.variable_names);
        let snapshot = case.contract.data_snapshot.as_mut().unwrap();
        snapshot.row_count = witness.row_count;
        snapshot.partitions = vec![DataPartitionIdentityWire {
            content,
            row_count: witness.row_count,
            unit_id: None,
            regularity: None,
        }];
        reseal(&mut case.contract, &case.body);
    }

    fn build(spec: &CaseSpec) -> Case {
        let names = names_of(&spec.names);
        let witness = witness_of(&spec.columns);
        let lowering = lowering_of(spec);
        let covariates: Vec<&[f64]> =
            spec.adjustment.iter().map(|&id| spec.columns[id as usize].as_slice()).collect();
        let row_ids: Vec<u64> = (0..ROWS as u64).collect();
        // The producer stand-in: the same replay, run once, publishes what a body reports.
        let replay = replay_dr_ate(
            DrReplayInput {
                treatment: &spec.columns[0],
                outcome: &spec.columns[1],
                covariates: &covariates,
                row_ids: &row_ids,
                intercept: true,
            },
            DrReplaySpec {
                folds: spec.folds,
                seed: SEED,
                outcome: spec.outcome,
                treatment: LOGISTIC,
                final_learner: LINEAR,
                overlap: DrOverlap { clip: Some(0.01), trim: None, declared: false },
                active_level_above_control: true,
            },
            &ExecutionContext::for_tests(SEED),
        )
        .unwrap();
        let (mut body, target, _) = fixture_body_for(&spec.names);
        body.estimate = Some(replay.ate);
        body.outcome_oof_r2 = replay.outcome_oof_r2;
        body.treatment_oof_logloss = replay.treatment_oof_logloss;
        body.standard_error = Some(replay.standard_error).filter(|se| se.is_finite() && *se > 0.0);
        body.cate_se = replay.cate_se.clone().map(Arc::from);
        body.cate = Some(Arc::from(replay.cate.clone()));
        body.fitted_effect = replay.fitted_effect(spec.adjustment.clone()).unwrap().map(Arc::new);
        body.crossfit_folds = Some(spec.folds);
        body.crossfit_seed = Some(SEED);
        body.identification.estimands.push(crate::IdentifiedEstimandWire {
            method: "backdoor.adjustment".into(),
            adjustment_set: spec.adjustment.clone(),
            instruments: Vec::new(),
            mediators: Vec::new(),
            functional: 0,
            rd_design: None,
        });
        let mut contract = contract_for_dag(
            target,
            &body,
            &adjustment_dag(&spec.adjustment, 0, 1, spec.names.len()),
        );
        contract.estimator = Some("dr.learner".into());
        let program = contract.program.as_mut().unwrap();
        program.commitments.estimator = Some("dr.learner".into());
        program.commitments.resolved_estimator = Some("dr.learner".into());
        program.checked_dr_lowering = Some(lowering);
        let mut case = Case {
            header: AnalysisResultHeader { variable_names: names },
            body,
            contract,
            witness: witness.clone(),
        };
        bind_snapshot(&mut case, &witness);
        case
    }

    /// `treatment -> outcome`, with every adjustment variable a common cause of both.
    fn adjustment_dag(
        adjustment: &[u32],
        treatment: u32,
        outcome: u32,
        nodes: usize,
    ) -> antecedent_graph::Dag {
        use antecedent_graph::{Dag, DenseNodeId};
        let node = DenseNodeId::from_raw;
        let mut dag = Dag::with_variables(u32::try_from(nodes).unwrap());
        dag.insert_directed(node(treatment), node(outcome)).unwrap();
        for &z in adjustment {
            dag.insert_directed(node(z), node(treatment)).unwrap();
            dag.insert_directed(node(z), node(outcome)).unwrap();
        }
        dag
    }

    fn standard() -> Case {
        let (t, y, z) = linear_table(true);
        build(&CaseSpec {
            names: vec!["t", "y", "z"],
            columns: vec![t, y, z],
            adjustment: vec![2],
            outcome: LINEAR,
            folds: 4,
        })
    }

    fn lowering(case: &mut Case) -> &mut CheckedDrLoweringWire {
        case.contract.program.as_mut().unwrap().checked_dr_lowering.as_mut().unwrap()
    }

    fn replay(case: &Case) -> Result<(), DrReplayRefusal> {
        verify_checked_dr_replay(
            &case.header,
            &case.body,
            &case.contract,
            &case.witness,
            &SourceReplayBounds::default(),
        )
    }

    #[allow(
        clippy::redundant_closure_for_method_calls,
        reason = "the fixture converts the reported reasons"
    )]
    fn reasons(case: &Case, source: Option<&SourceWitnessWire>) -> BTreeSet<String> {
        verify_contract_against_body_with_source(
            &case.header,
            &case.body,
            &case.contract,
            source,
            &SourceReplayBounds::default(),
        )
        .iter()
        .map(|reason| reason.to_string())
        .collect()
    }

    fn set(items: &[&str]) -> BTreeSet<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    /// Reasons a tampered case adds over the untouched one, with its own witness.
    fn added(baseline: &Case, tampered: &Case) -> BTreeSet<String> {
        let before = reasons(baseline, Some(&baseline.witness));
        reasons(tampered, Some(&tampered.witness)).difference(&before).cloned().collect()
    }

    fn bump(value: f64) -> f64 {
        f64::from_bits(value.to_bits() + 1)
    }

    #[test]
    fn carried_estimands_are_rederived_from_the_carried_graph() {
        const ESTIMANDS: &str = "identification_product.estimands";
        let case = standard();
        assert!(!reasons(&case, Some(&case.witness)).contains(ESTIMANDS));
        assert_eq!(
            case.contract.identification_product.as_ref().unwrap().estimands[0].method,
            "backdoor.adjustment"
        );
        // A resealed product that names a confounder-free empty set for a confounded graph.
        let mut empty = case.clone();
        empty.contract.identification_product.as_mut().unwrap().estimands[0].adjustment_set =
            Vec::new();
        assert!(reasons(&empty, Some(&empty.witness)).contains(ESTIMANDS));
        // The confounder is not an instrument (it reaches the outcome) nor a front-door mediator.
        for (method, instruments, mediators) in
            [("iv", vec![2], Vec::new()), ("frontdoor", Vec::new(), vec![2])]
        {
            let mut forged = case.clone();
            let slot = &mut forged.contract.identification_product.as_mut().unwrap().estimands[0];
            slot.method = method.into();
            slot.adjustment_set = Vec::new();
            slot.instruments = instruments;
            slot.mediators = mediators;
            assert!(reasons(&forged, Some(&forged.witness)).contains(ESTIMANDS), "{method}");
        }
    }

    #[test]
    #[allow(clippy::type_complexity, reason = "a table-driven case list or fixture-heavy check")]
    fn an_estimand_the_replay_cannot_evaluate_is_unresolved_not_passed() {
        const UNCHECKED: &str = "dependencies.identification_estimand_criterion";
        let case = standard();
        let verify = crate::contract_section::replay::verify_carried_estimands;
        assert_eq!(verify(&case.contract), Ok(()));
        assert!(!reasons(&case, Some(&case.witness)).contains(UNCHECKED));
        let unchecked = Err(crate::ContractReason::DependenciesIdentificationEstimandCriterion);

        // Effect modifiers make the target conditional, which neither the criterion check nor
        // the general-ID derivation covers.
        let modifiers: fn(&mut Case) = |case| {
            let crate::CausalQueryWire::AverageEffect { effect_modifiers, .. } =
                &mut case.contract.target.query
            else {
                panic!("the fixture targets an average effect");
            };
            effect_modifiers.push(2);
        };
        // A graph other than a DAG, or no carried graph, is not evaluated either.
        let no_graph: fn(&mut Case) = |case| case.contract.identification = None;
        let not_a_dag: fn(&mut Case) = |case| {
            case.contract.identification.as_mut().unwrap().graph =
                crate::identity::GraphIdentityWire::RandomizedTrial;
        };
        // (case, base fixture, edit, whether the reported reason is also checked)
        let cases: [(&str, fn() -> Case, fn(&mut Case), bool); 5] = [
            ("criterion estimand with effect modifiers", standard, modifiers, true),
            ("criterion estimand without a carried graph", standard, no_graph, false),
            ("general-ID estimand with effect modifiers", general_id_case, modifiers, false),
            (
                "general-ID estimand on a graph class it does not read",
                general_id_case,
                not_a_dag,
                false,
            ),
            ("general-ID estimand without a carried graph", general_id_case, no_graph, false),
        ];
        for (name, base, edit, checks_reason) in cases {
            let mut edited = base();
            edit(&mut edited);
            assert_eq!(verify(&edited.contract), unchecked, "{name}");
            if checks_reason {
                assert!(reasons(&edited, Some(&edited.witness)).contains(UNCHECKED), "{name}");
            }
        }

        // An estimand of a method with another criterion is not a graph-criterion estimand, but
        // a general-ID estimand is re-derived from the carried graph, so without one it is
        // not replayable rather than passed as recomputed.
        let mut other = case.clone();
        no_graph(&mut other);
        for estimand in &mut other.contract.identification_product.as_mut().unwrap().estimands {
            estimand.method = "other.method".into();
        }
        assert_eq!(verify(&other.contract), Ok(()));
        for estimand in &mut other.contract.identification_product.as_mut().unwrap().estimands {
            estimand.method = "general.id".into();
        }
        assert_eq!(verify(&other.contract), unchecked);
        // The unresolved reason is exported by a producer and refused by acceptance.
        assert!(
            crate::ContractReason::DependenciesIdentificationEstimandCriterion
                .omitted_when_encoding()
        );
    }

    /// The standard case with its identification product replaced by the general-ID product
    /// of the carried graph for the carried target query.
    fn general_id_case() -> Case {
        use antecedent_identify::{IdIdentifier, IdentificationWorkspace};
        let mut case = standard();
        let crate::identity::GraphIdentityWire::Dag(graph) =
            &case.contract.identification.as_ref().unwrap().graph
        else {
            panic!("the fixture carries a DAG");
        };
        let dag = crate::dag_from_wire(graph).unwrap();
        let query = crate::causal_query_from_wire(&case.contract.target.query).unwrap();
        let id = IdIdentifier::new();
        let prepared = id.prepare_dag(&dag).unwrap();
        let result = id.identify(&prepared, &query, &mut IdentificationWorkspace::default());
        let derived = crate::identity::identification_product_wire(&result.unwrap(), false);
        let derived = derived.unwrap();
        assert_eq!(derived.estimands[0].method, "general.id");
        let product = case.contract.identification_product.as_mut().unwrap();
        product.estimands = derived.estimands;
        product.arena = derived.arena;
        case
    }

    #[test]
    fn a_carried_general_id_functional_is_rederived_from_the_carried_graph() {
        const ESTIMANDS: &str = "identification_product.estimands";
        let verify = crate::contract_section::replay::verify_carried_estimands;
        let genuine = general_id_case();
        assert_eq!(verify(&genuine.contract), Ok(()));
        assert!(!reasons(&genuine, Some(&genuine.witness)).contains(ESTIMANDS));
        // A resealed product carrying the naive conditional E[Y | T] as its general-ID
        // functional: self-consistent, but not what the identification derives.
        let mut naive = genuine.clone();
        let mut arena = antecedent_expr::CausalExprArena::new();
        let outcome = antecedent_core::VariableId::from_raw(1);
        let y = arena.intern_var_set([outcome]);
        let t = arena.intern_var_set([antecedent_core::VariableId::from_raw(0)]);
        let no_intervention = arena.empty_intervention_set();
        let law = arena.intern_distribution(
            y,
            t,
            no_intervention,
            antecedent_expr::DomainRef::Observational,
        );
        let mean = arena.intern(antecedent_expr::ExprNode::Expectation {
            function: antecedent_expr::OutcomeExprId::identity(outcome),
            distribution: law,
        });
        let product = naive.contract.identification_product.as_mut().unwrap();
        product.arena = crate::expr_arena_to_wire(&arena).unwrap();
        product.estimands[0].functional = mean.raw();
        assert_eq!(
            verify(&naive.contract),
            Err(crate::ContractReason::IdentificationProductEstimands)
        );
        assert!(reasons(&naive, Some(&naive.witness)).contains(ESTIMANDS));
    }

    #[test]
    fn a_budget_failure_is_not_a_wrong_estimand() {
        use antecedent_core::VariableId;
        use antecedent_identify::{IdentificationBudget, IdentificationError};
        let wrong = Err(crate::ContractReason::IdentificationProductEstimands);
        let unfinished = Err(crate::ContractReason::DependenciesIdentificationReplayBudget);
        assert_eq!(crate::contract_section::replay::estimand_verdict(Ok(true)), Ok(()));
        assert_eq!(crate::contract_section::replay::estimand_verdict(Ok(false)), wrong);
        let unknown = IdentificationError::UnknownVariable { id: VariableId::from_raw(9) };
        assert_eq!(crate::contract_section::replay::estimand_verdict(Err(unknown)), wrong);
        let invalid = IdentificationError::InvalidQuery { message: String::new() };
        assert_eq!(crate::contract_section::replay::estimand_verdict(Err(invalid)), wrong);
        let budget = IdentificationError::Budget { budget: IdentificationBudget::Steps };
        assert_eq!(crate::contract_section::replay::estimand_verdict(Err(budget)), unfinished);
        assert_eq!(
            crate::contract_section::replay::estimand_verdict(Err(IdentificationError::Cancelled)),
            unfinished
        );
    }

    #[test]
    fn a_carried_adjustment_set_must_be_a_backdoor_set_of_the_carried_graph() {
        use antecedent_graph::{Dag, DenseNodeId};
        let case = standard();
        assert_eq!(replay(&case), Ok(()));
        // The declared adjustment variable is caused by the treatment: adjusting for it blocks
        // part of the effect, and a resealed product could still repeat the set.
        let node = DenseNodeId::from_raw;
        let mut dag = Dag::with_variables(3);
        dag.insert_directed(node(0), node(1)).unwrap();
        dag.insert_directed(node(0), node(2)).unwrap();
        dag.insert_directed(node(2), node(1)).unwrap();
        let mut descendant = case.clone();
        descendant.contract.identification.as_mut().unwrap().graph =
            crate::identity::dag_identity(&dag).unwrap();
        assert!(matches!(replay(&descendant), Err(DrReplayRefusal::Binding(_))));
        // The same variable as a collider of treatment and outcome opens a backdoor path.
        let mut collider = Dag::with_variables(3);
        collider.insert_directed(node(0), node(1)).unwrap();
        collider.insert_directed(node(0), node(2)).unwrap();
        collider.insert_directed(node(1), node(2)).unwrap();
        let mut collided = case;
        collided.contract.identification.as_mut().unwrap().graph =
            crate::identity::dag_identity(&collider).unwrap();
        assert!(matches!(replay(&collided), Err(DrReplayRefusal::Binding(_))));
    }

    #[test]
    fn the_published_nuisance_diagnostics_are_replayed_with_the_fit() {
        let case = standard();
        assert!(case.body.outcome_oof_r2.is_some() && case.body.treatment_oof_logloss.is_some());
        assert_eq!(replay(&case), Ok(()));
        let mut r2 = case.clone();
        r2.body.outcome_oof_r2 = r2.body.outcome_oof_r2.map(bump);
        assert_eq!(
            replay(&r2),
            Err(DrReplayRefusal::Mismatch("the outcome out-of-fold R-squared"))
        );
        let mut logloss = case.clone();
        logloss.body.treatment_oof_logloss = logloss.body.treatment_oof_logloss.map(bump);
        assert_eq!(
            replay(&logloss),
            Err(DrReplayRefusal::Mismatch("the treatment out-of-fold log loss"))
        );
        let mut withheld = case;
        withheld.body.outcome_oof_r2 = None;
        assert_eq!(
            replay(&withheld),
            Err(DrReplayRefusal::Mismatch("the outcome out-of-fold R-squared"))
        );
    }

    #[test]
    fn the_witness_is_bound_to_the_observation_schema_the_contract_declares() {
        let case = standard();
        let mut renamed = case.clone();
        renamed.contract.observation.as_mut().unwrap().schema.variables[2].name = "w".into();
        assert_eq!(
            replay(&renamed),
            Err(DrReplayRefusal::Source(SourceWitnessError::Mismatch(
                "observation schema variable name"
            )))
        );
        let mut dropped = case.clone();
        dropped.contract.observation.as_mut().unwrap().schema.variables.pop();
        assert_eq!(
            replay(&dropped),
            Err(DrReplayRefusal::Source(SourceWitnessError::Mismatch(
                "observation schema column count"
            )))
        );
        let mut unbound = case;
        unbound.contract.observation = None;
        assert!(matches!(replay(&unbound), Err(DrReplayRefusal::Binding(_))));
    }

    #[test]
    fn a_replay_that_reproduces_the_body_clears_the_estimator_operation_and_nothing_else() {
        let case = standard();
        assert_eq!(replay(&case), Ok(()));
        let compact = reasons(&case, None);
        assert!(compact.contains(OPERATION), "{compact:?}");
        let replayed = reasons(&case, Some(&case.witness));
        assert!(!replayed.contains(OPERATION), "{replayed:?}");
        let cleared: BTreeSet<String> = compact.difference(&replayed).cloned().collect();
        assert_eq!(cleared, set(&[OPERATION]));
        assert!(replayed.is_subset(&compact), "{replayed:?}");
        for reason in [MISMATCH, SOURCE, UNSUPPORTED, RESOURCE] {
            assert!(!replayed.contains(reason), "{reason}");
        }
    }

    #[test]
    #[allow(
        clippy::redundant_closure_for_method_calls,
        reason = "the fixture converts the reported reasons"
    )]
    fn without_a_source_a_declared_lowering_changes_nothing() {
        let case = standard();
        let mut undeclared = case.clone();
        undeclared.contract.program.as_mut().unwrap().checked_dr_lowering = None;
        reseal(&mut undeclared.contract, &undeclared.body);
        assert!(reasons(&undeclared, None).contains(OPERATION));
        // Same reasons from the legacy entry point, whatever the lowering says.
        let header = &case.header;
        let legacy: BTreeSet<String> =
            verify_contract_against_body(header, &case.body, &case.contract)
                .iter()
                .map(|reason| reason.to_string())
                .collect();
        assert_eq!(legacy, reasons(&case, None));
        // A source is ignored when the contract declares nothing to replay with it.
        assert_eq!(reasons(&undeclared, Some(&undeclared.witness)), reasons(&undeclared, None));
    }

    #[test]
    fn an_exactly_linear_table_gives_the_effect_the_reference_computes_and_a_wrong_value_is_refused()
     {
        let case = build(&CaseSpec {
            names: vec!["t", "y", "z"],
            columns: {
                let (t, y, z) = linear_table(false);
                vec![t, y, z]
            },
            adjustment: vec![2],
            outcome: LINEAR,
            folds: 4,
        });
        // Independent reference: the outcome is exactly linear in (t, z), so every
        // doubly-robust score equals 2, and the final-stage least-squares line through
        // identical scores is the constant 2 whatever the folds and the propensity are.
        let published = case.body.estimate.unwrap();
        assert!((published - 2.0).abs() <= 1e-9, "{published}");
        let (t, y, z) = linear_table(false);
        let sum_z: f64 = z.iter().sum();
        let sum_zz: f64 = z.iter().map(|v| v * v).sum();
        let n = ROWS as f64;
        assert_eq!((y.len(), t.len()), (ROWS, ROWS));
        let scores = vec![2.0; ROWS];
        let sum_s: f64 = scores.iter().sum();
        let sum_zs: f64 = z.iter().zip(&scores).map(|(a, b)| a * b).sum();
        let slope = (n * sum_zs - sum_z * sum_s) / (n * sum_zz - sum_z * sum_z);
        let intercept = (sum_s - slope * sum_z) / n;
        for (index, value) in case.body.cate.as_ref().unwrap().iter().enumerate() {
            let line = intercept + slope * z[index];
            assert!((value - line).abs() <= 1e-9, "row {index}: {value} vs {line}");
        }
        assert_eq!(replay(&case), Ok(()));
        // A verifier that always agreed would accept these.
        let mut wrong = case.clone();
        wrong.body.estimate = Some(published + 1e-7);
        assert_eq!(replay(&wrong), Err(DrReplayRefusal::Mismatch("the point estimate")));
        let mut wrong = case;
        wrong.body.estimate = Some(2.0 + 1e-3);
        assert_eq!(replay(&wrong), Err(DrReplayRefusal::Mismatch("the point estimate")));
    }

    #[test]
    fn an_intercept_only_design_matches_the_fold_means_computed_by_hand() {
        let n = 60;
        let t: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 5 < 2))).collect();
        let y: Vec<f64> =
            (0..n).map(|i| ((i * i) % 7) as f64 + 2.0 * t[i] + 0.25 * (i % 3) as f64).collect();
        let case = build(&CaseSpec {
            names: vec!["t", "y"],
            columns: vec![t.clone(), y.clone()],
            adjustment: Vec::new(),
            outcome: LINEAR,
            folds: 3,
        });
        assert_eq!(replay(&case), Ok(()));
        // The fold assignment is the planner's; everything after it is computed here from
        // the witnessed columns with plain means.
        let row_ids: Vec<u64> = (0..n as u64).collect();
        let none: [&[f64]; 0] = [];
        let folds = replay_dr_ate(
            DrReplayInput {
                treatment: &t,
                outcome: &y,
                covariates: &none,
                row_ids: &row_ids,
                intercept: true,
            },
            DrReplaySpec {
                folds: 3,
                seed: SEED,
                outcome: LINEAR,
                treatment: LOGISTIC,
                final_learner: LINEAR,
                overlap: DrOverlap { clip: Some(0.01), trim: None, declared: false },
                active_level_above_control: true,
            },
            &ExecutionContext::for_tests(SEED),
        )
        .unwrap()
        .fold_ids;
        let mean = |keep: &dyn Fn(usize) -> bool, values: &[f64]| {
            let picked: Vec<f64> = (0..n).filter(|&j| keep(j)).map(|j| values[j]).collect();
            picked.iter().sum::<f64>() / picked.len() as f64
        };
        let mut scores = Vec::new();
        for i in 0..n {
            let train = |j: usize| folds[j] != folds[i];
            let m0 = mean(&|j| train(j) && t[j] < 0.5, &y);
            let m1 = mean(&|j| train(j) && t[j] > 0.5, &y);
            let e = mean(&train, &t);
            scores
                .push((m1 - m0) + t[i] * (y[i] - m1) / e - (1.0 - t[i]) * (y[i] - m0) / (1.0 - e));
        }
        let reference = scores.iter().sum::<f64>() / n as f64;
        // Independent standard error: the influence of the mean is `(phi - mean) n / n`, and its
        // iid standard error is the sample standard deviation over the square root of n.
        let influence: Vec<f64> =
            scores.iter().map(|s| (s - reference) * n as f64 / n as f64).collect();
        let centre = influence.iter().sum::<f64>() / n as f64;
        let variance =
            influence.iter().map(|v| (v - centre) * (v - centre)).sum::<f64>() / (n as f64 - 1.0);
        let reference_error = (variance / n as f64).sqrt();
        let reported_error = case.body.standard_error.unwrap();
        assert!(
            (reported_error - reference_error).abs() <= 1e-6 * reference_error,
            "{reported_error} vs {reference_error}"
        );
        let published = case.body.estimate.unwrap();
        // The unpenalized logistic MLE of an intercept is the treated fraction to ~1e-8.
        assert!((published - reference).abs() <= 1e-6, "{published} vs {reference}");
        let mut wrong = case;
        wrong.body.estimate = Some(reference + 1e-3);
        assert_eq!(replay(&wrong), Err(DrReplayRefusal::Mismatch("the point estimate")));
    }

    /// Edit the witnessed columns three ways: left unsealed, the snapshot no longer binds the
    /// table; with the snapshot digest recomputed, the table binds but the body no longer
    /// follows from it.
    fn edited_source(edit: impl Fn(&mut Vec<Vec<f64>>)) -> (Case, Case) {
        let base = standard();
        let mut columns: Vec<Vec<f64>> =
            base.witness.columns.iter().map(|column| column.values.clone()).collect();
        edit(&mut columns);
        let edited = witness_of(&columns);
        let mut unsealed = base.clone();
        unsealed.witness = edited.clone();
        let mut sealed = base;
        bind_snapshot(&mut sealed, &edited);
        sealed.witness = edited;
        (unsealed, sealed)
    }

    fn assert_edit_is_refused(case: &str, edit: impl Fn(&mut Vec<Vec<f64>>)) {
        let baseline = standard();
        let (unsealed, sealed) = edited_source(edit);
        assert_eq!(
            replay(&unsealed),
            Err(DrReplayRefusal::Source(SourceWitnessError::Mismatch("content digest"))),
            "{case}"
        );
        assert_eq!(added(&baseline, &unsealed), set(&[SOURCE, OPERATION]), "{case}");
        assert!(
            matches!(replay(&sealed), Err(DrReplayRefusal::Mismatch(_))),
            "{case}: {:?}",
            replay(&sealed)
        );
        assert_eq!(added(&baseline, &sealed), set(&[MISMATCH, OPERATION]), "{case}");
    }

    #[test]
    fn the_published_standard_error_is_the_iid_error_of_the_score_influence() {
        let case = standard();
        // Independent formula, written out: scores from the replay, influence
        // `(phi - mean) n / kept` with every row kept, sample standard deviation / sqrt(n).
        let (t, y, z) = linear_table(true);
        let row_ids: Vec<u64> = (0..ROWS as u64).collect();
        let phi = replay_dr_ate(
            DrReplayInput {
                treatment: &t,
                outcome: &y,
                covariates: &[z.as_slice()],
                row_ids: &row_ids,
                intercept: true,
            },
            DrReplaySpec {
                folds: 4,
                seed: SEED,
                outcome: LINEAR,
                treatment: LOGISTIC,
                final_learner: LINEAR,
                overlap: DrOverlap { clip: Some(0.01), trim: None, declared: false },
                active_level_above_control: true,
            },
            &ExecutionContext::for_tests(SEED),
        )
        .unwrap()
        .phi;
        let n = ROWS as f64;
        let mean = phi.iter().sum::<f64>() / n;
        let influence: Vec<f64> = phi.iter().map(|p| (p - mean) * n / n).collect();
        let centre = influence.iter().sum::<f64>() / n;
        let variance =
            influence.iter().map(|v| (v - centre) * (v - centre)).sum::<f64>() / (n - 1.0);
        let reference = (variance / n).sqrt();
        let published = case.body.standard_error.unwrap();
        assert!(reference > 0.0 && (published - reference).abs() <= 1e-9 * reference);
        assert_eq!(replay(&case), Ok(()));
    }

    #[test]
    #[allow(clippy::too_many_lines, reason = "a table-driven case list or fixture-heavy check")]
    fn a_tampered_replayed_field_is_refused_after_every_digest_is_recomputed() {
        fn linear_model(model: &mut antecedent_learn::FittedEffect) -> &mut Vec<f64> {
            let PredictionMap::Linear { coefficients, .. } = &mut model.predictor.model else {
                panic!("the final stage is linear");
            };
            coefficients
        }
        fn model(case: &mut Case) -> &mut antecedent_learn::FittedEffect {
            Arc::make_mut(case.body.fitted_effect.as_mut().unwrap())
        }
        const FITTED_MODEL: Option<&str> = Some("the fitted effect model");
        const POINTWISE: Option<&str> = Some("the pointwise CATE standard errors");
        type Edit = fn(&mut Case);
        // (case, edit, the refusal label the replay reports, whether the reported reasons are
        // exactly the mismatch and the operation)
        #[allow(clippy::type_complexity, reason = "the table enumerates typed tampering")]
        let cases: [(&str, Edit, Option<&str>, bool); 15] = [
            (
                "tampered standard error",
                |case| case.body.standard_error = Some(bump(case.body.standard_error.unwrap())),
                Some("the standard error"),
                true,
            ),
            (
                "missing standard error",
                |case| case.body.standard_error = None,
                Some("the standard error"),
                false,
            ),
            (
                // Pointwise errors the replay produces must be published unchanged.
                "stripped pointwise CATE standard errors",
                |case| case.body.cate_se = None,
                POINTWISE,
                false,
            ),
            (
                "tampered pointwise CATE standard error",
                |case| {
                    let mut errors = case.body.cate_se.as_ref().unwrap().to_vec();
                    errors[2] = bump(errors[2]);
                    case.body.cate_se = Some(Arc::from(errors));
                },
                POINTWISE,
                true,
            ),
            (
                "tampered point estimate",
                |case| case.body.estimate = Some(bump(case.body.estimate.unwrap())),
                Some("the point estimate"),
                true,
            ),
            (
                "tampered CATE vector",
                |case| {
                    let mut cate = case.body.cate.as_ref().unwrap().to_vec();
                    cate[7] = bump(cate[7]);
                    case.body.cate = Some(Arc::from(cate));
                },
                Some("the CATE vector"),
                true,
            ),
            (
                "tampered predictor coefficient",
                |case| {
                    let coefficients = linear_model(model(case));
                    coefficients[1] = bump(coefficients[1]);
                },
                FITTED_MODEL,
                true,
            ),
            (
                "tampered intercept coefficient",
                |case| linear_model(model(case))[0] += 1e-6,
                FITTED_MODEL,
                true,
            ),
            ("tampered feature schema", |case| model(case).features = vec![0], FITTED_MODEL, true),
            (
                // The same model with no intercept column, kept internally consistent.
                "feature schema without the intercept column",
                |case| {
                    let model = model(case);
                    model.intercept = false;
                    model.predictor.columns -= 1;
                    if let PredictionMap::Linear { coefficients, .. } = &mut model.predictor.model {
                        coefficients.remove(0);
                    }
                },
                FITTED_MODEL,
                true,
            ),
            (
                "tampered support box range",
                |case| model(case).support.as_mut().unwrap().ranges[0].lo -= 1.0,
                FITTED_MODEL,
                true,
            ),
            (
                "tampered support box row count",
                |case| model(case).support.as_mut().unwrap().rows -= 1,
                None,
                true,
            ),
            ("tampered recorded seed", |case| case.body.crossfit_seed = Some(SEED + 1), None, true),
            (
                "declared fold count that the record disagrees with",
                |case| lowering(case).folds = 3,
                Some("the body's cross-fit record differs from the declared fold count"),
                false,
            ),
            (
                // A forger who also rewrites the record still faces the replay.
                "declared fold count with the record rewritten to agree",
                |case| {
                    lowering(case).folds = 3;
                    case.body.crossfit_folds = Some(3);
                },
                Some("the point estimate"),
                true,
            ),
        ];
        for (name, edit, label, exact_reasons) in cases {
            let baseline = standard();
            let mut tampered = baseline.clone();
            edit(&mut tampered);
            reseal(&mut tampered.contract, &tampered.body);
            match label {
                Some(label) => {
                    assert_eq!(replay(&tampered), Err(DrReplayRefusal::Mismatch(label)), "{name}");
                }
                None => assert!(
                    matches!(replay(&tampered), Err(DrReplayRefusal::Mismatch(_))),
                    "{name}: {:?}",
                    replay(&tampered)
                ),
            }
            if exact_reasons {
                assert_eq!(added(&baseline, &tampered), set(&[MISMATCH, OPERATION]), "{name}");
            }
        }
    }

    #[test]
    fn a_body_publishing_an_interval_or_covariance_is_not_cleared() {
        let baseline = standard();
        // The route publishes a standard error only; an interval has no replay here.
        let mut interval = baseline.clone();
        interval.body.interval_lower = Some(1.0);
        interval.body.interval_upper = Some(3.0);
        reseal(&mut interval.contract, &interval.body);
        assert!(matches!(replay(&interval), Err(DrReplayRefusal::Unsupported(_))));
        let published = reasons(&interval, Some(&interval.witness));
        assert!(published.contains(UNSUPPORTED) && published.contains(OPERATION), "{published:?}");
        let mut covariance = baseline;
        covariance.body.joint_covariance =
            Some(crate::JointCovarianceWire { dim: 1, values: vec![0.5] });
        reseal(&mut covariance.contract, &covariance.body);
        assert!(matches!(replay(&covariance), Err(DrReplayRefusal::Unsupported(_))));
    }

    #[test]
    fn a_changed_source_value_or_row_order_is_refused() {
        type Edit = fn(&mut Vec<Vec<f64>>);
        let cases: [(&str, Edit); 4] = [
            ("one changed outcome value", |columns| columns[1][17] += 0.5),
            ("one changed treatment value", |columns| columns[0][4] = 1.0 - columns[0][4]),
            ("one changed covariate value", |columns| columns[2][9] += 0.25),
            ("swapped rows", |columns| {
                for column in columns.iter_mut() {
                    column.swap(3, 40);
                }
            }),
        ];
        for (case, edit) in cases {
            assert_edit_is_refused(case, edit);
        }
    }

    #[test]
    fn a_non_binary_treatment_value_is_unsupported_not_a_mismatch() {
        let baseline = standard();
        let (_, mut sealed) = edited_source(|columns| columns[0][4] = 2.0);
        assert_eq!(
            replay(&sealed),
            Err(DrReplayRefusal::Unsupported("the witnessed treatment is not exactly 0 or 1"))
        );
        assert_eq!(added(&baseline, &sealed), set(&[UNSUPPORTED, OPERATION]));
        sealed.witness.columns[0].values[4] = 0.5;
        assert!(matches!(replay(&sealed), Err(DrReplayRefusal::Source(_))));
    }

    #[test]
    fn an_unused_extra_column_is_carried_and_a_dropped_column_is_refused() {
        let (t, y, z) = linear_table(true);
        let spare: Vec<f64> = (0..ROWS).map(|i| (i % 5) as f64).collect();
        let case = build(&CaseSpec {
            names: vec!["t", "y", "z", "spare"],
            columns: vec![t, y, z, spare],
            adjustment: vec![2],
            outcome: LINEAR,
            folds: 4,
        });
        assert_eq!(replay(&case), Ok(()));
        let replayed = reasons(&case, Some(&case.witness));
        assert!(!replayed.contains(OPERATION), "{replayed:?}");
        // The same table without its last column: fewer columns than variable names.
        let mut dropped = case.clone();
        dropped.witness.columns.pop();
        assert!(matches!(
            replay(&dropped),
            Err(DrReplayRefusal::Source(SourceWitnessError::Mismatch(
                "observation schema column count"
            )))
        ));
        // Even renamed to fit, the narrower table is not the observation's schema.
        dropped.header.variable_names.pop();
        assert_eq!(
            replay(&dropped),
            Err(DrReplayRefusal::Source(SourceWitnessError::Mismatch(
                "observation schema column count"
            )))
        );
        // The header was edited to fit, so it now also disagrees with the observation.
        assert_eq!(added(&case, &dropped), set(&[SOURCE, OPERATION, "header.variable_names"]));
    }

    #[test]
    fn a_wrong_learner_in_the_declaration_is_refused() {
        let baseline = standard();
        for wrong in [
            LearnerSpec::Ridge(RidgeSpec { lambda: 3.0 }),
            LearnerSpec::ElasticNet(ElasticNetSpec { l1_ratio: 0.5, lambda: 0.25 }),
        ] {
            let mut tampered = baseline.clone();
            lowering(&mut tampered).outcome_learner = CheckedLearnerWire::from_spec(wrong).unwrap();
            reseal(&mut tampered.contract, &tampered.body);
            assert!(matches!(replay(&tampered), Err(DrReplayRefusal::Mismatch(_))), "{wrong:?}");
            assert_eq!(added(&baseline, &tampered), set(&[MISMATCH, OPERATION]));
        }
        let mut tampered = baseline.clone();
        lowering(&mut tampered).final_learner = CheckedLearnerWire::from_spec(LOGISTIC).unwrap();
        reseal(&mut tampered.contract, &tampered.body);
        assert!(replay(&tampered).is_err());
    }

    #[test]
    fn a_changed_overlap_or_role_in_the_declaration_is_refused() {
        let baseline = standard();
        let mut tampered = baseline.clone();
        // The standard fixture's propensities all lie inside any admissible trim band, so a
        // declared trim changes no number: the replay is numerical and reproduces the claim.
        lowering(&mut tampered).overlap_trim_bits = Some(0.2_f64.to_bits());
        reseal(&mut tampered.contract, &tampered.body);
        assert!(replay(&tampered).is_ok());
        // A clip outside (0, 0.5) is a malformed declaration.
        let mut tampered = baseline.clone();
        lowering(&mut tampered).overlap_clip_bits = Some(0.75_f64.to_bits());
        reseal(&mut tampered.contract, &tampered.body);
        assert!(matches!(replay(&tampered), Err(DrReplayRefusal::Lowering(_))));
        assert_eq!(added(&baseline, &tampered), set(&["program.checked_dr_lowering", OPERATION]));
        // A role that is not the contract's query is a binding fault.
        let mut tampered = baseline.clone();
        lowering(&mut tampered).outcome = 5;
        reseal(&mut tampered.contract, &tampered.body);
        assert!(matches!(replay(&tampered), Err(DrReplayRefusal::Binding(_))));
        assert_eq!(added(&baseline, &tampered), set(&["program.checked_dr_binding", OPERATION]));
    }

    #[test]
    #[allow(clippy::type_complexity, reason = "the fixture enumerates typed contract mutations")]
    fn a_declaration_outside_the_supported_operation_is_not_replayed() {
        let baseline = standard();
        let mut tampered = baseline.clone();
        lowering(&mut tampered).intercept = false;
        reseal(&mut tampered.contract, &tampered.body);
        assert!(matches!(replay(&tampered), Err(DrReplayRefusal::Unsupported(_))));
        assert_eq!(added(&baseline, &tampered), set(&[UNSUPPORTED, OPERATION]));
        // A snapshot that is not a plain table is outside the operation as well.
        let mut tampered = baseline.clone();
        tampered.contract.data_snapshot.as_mut().unwrap().sampling_design =
            Some("stratified".into());
        reseal(&mut tampered.contract, &tampered.body);
        assert!(matches!(replay(&tampered), Err(DrReplayRefusal::Unsupported(_))));
        let faults: Vec<Box<dyn Fn(&mut CheckedDrLoweringWire)>> = vec![
            Box::new(|declared: &mut CheckedDrLoweringWire| declared.folds = 1),
            Box::new(|declared: &mut CheckedDrLoweringWire| declared.procedure = "other".into()),
            Box::new(|declared: &mut CheckedDrLoweringWire| {
                declared.outcome_learner.kind = "forest".into();
            }),
            Box::new(|declared: &mut CheckedDrLoweringWire| declared.adjustment = vec![2, 2]),
        ];
        for fault in &faults {
            let mut tampered = baseline.clone();
            fault(lowering(&mut tampered));
            reseal(&mut tampered.contract, &tampered.body);
            assert!(matches!(replay(&tampered), Err(DrReplayRefusal::Lowering(_))));
        }
    }

    #[test]
    fn an_oversize_witness_is_refused_before_any_fit() {
        let case = standard();
        let bounds = SourceReplayBounds {
            witness: SourceWitnessLimits { max_bytes: 64, ..SourceWitnessLimits::default() },
            ..SourceReplayBounds::default()
        };
        let outcome = verify_checked_dr_replay(
            &case.header,
            &case.body,
            &case.contract,
            &case.witness,
            &bounds,
        );
        assert_eq!(outcome, Err(DrReplayRefusal::Source(SourceWitnessError::TooLarge)));
        let (_, fits) = antecedent_learn::fit_counts::count_resolved_fits(|| {
            verify_checked_dr_replay(
                &case.header,
                &case.body,
                &case.contract,
                &case.witness,
                &bounds,
            )
        });
        assert_eq!(fits, 0);
        let published = verify_contract_against_body_with_source(
            &case.header,
            &case.body,
            &case.contract,
            Some(&case.witness),
            &bounds,
        );
        assert!(published.iter().any(|reason| reason.as_ref() == SOURCE));
        assert!(published.iter().any(|reason| reason.as_ref() == OPERATION));
    }

    #[test]
    fn a_cancelled_replay_is_cancelled_and_never_success_or_mismatch() {
        let case = standard();
        let token = CancellationToken::new();
        token.cancel();
        let bounds = SourceReplayBounds { cancellation: token, ..SourceReplayBounds::default() };
        let run = |bounds: &SourceReplayBounds| {
            verify_checked_dr_replay(
                &case.header,
                &case.body,
                &case.contract,
                &case.witness,
                bounds,
            )
        };
        assert_eq!(run(&bounds), Err(DrReplayRefusal::Cancelled));
        let published = verify_contract_against_body_with_source(
            &case.header,
            &case.body,
            &case.contract,
            Some(&case.witness),
            &bounds,
        );
        assert!(published.iter().any(|reason| reason.as_ref() == RESOURCE));
        assert!(published.iter().any(|reason| reason.as_ref() == OPERATION));
        assert!(!published.iter().any(|reason| reason.as_ref() == MISMATCH));
        // Cancelled while the fits run: the replay's own cancellation is not a mismatch.
        let mid_run = SourceReplayBounds {
            cancellation: CancellationToken::cancel_after_checks(1),
            ..SourceReplayBounds::default()
        };
        assert_eq!(run(&mid_run), Err(DrReplayRefusal::Cancelled));
    }

    #[test]
    fn a_refused_working_memory_bound_is_a_resource_refusal() {
        let case = standard();
        let bounds = SourceReplayBounds { memory_bytes: 1024, ..SourceReplayBounds::default() };
        let outcome = verify_checked_dr_replay(
            &case.header,
            &case.body,
            &case.contract,
            &case.witness,
            &bounds,
        );
        assert!(matches!(outcome, Err(DrReplayRefusal::Resource(_))), "{outcome:?}");
        let published = verify_contract_against_body_with_source(
            &case.header,
            &case.body,
            &case.contract,
            Some(&case.witness),
            &bounds,
        );
        assert!(published.iter().any(|reason| reason.as_ref() == RESOURCE));
        assert!(!published.iter().any(|reason| reason.as_ref() == MISMATCH));
    }

    #[test]
    #[allow(
        clippy::redundant_closure_for_method_calls,
        reason = "the fixture converts the reported reasons"
    )]
    fn the_encoder_applies_the_same_replay_to_the_source_it_embeds() {
        let case = standard();
        let encoded = |case: &Case, source: Option<&SourceWitnessWire>| -> Vec<String> {
            verify_contract_for_encoding_with_source(
                &case.header,
                &case.body,
                &case.contract,
                source,
            )
            .iter()
            .map(|reason| reason.to_string())
            .collect()
        };
        assert!(!encoded(&case, Some(&case.witness)).iter().any(|r| r == MISMATCH || r == SOURCE));
        // A producer-side export of a body its source does not produce is refused.
        let mut tampered = case.clone();
        tampered.body.estimate = Some(bump(case.body.estimate.unwrap()));
        reseal(&mut tampered.contract, &tampered.body);
        assert!(encoded(&tampered, Some(&tampered.witness)).iter().any(|r| r == MISMATCH));
        // Without a source the producer encodes exactly as it always did: the same verdict as
        // the untouched case.
        assert_eq!(encoded(&tampered, None), encoded(&case, None));
    }

    #[test]
    fn the_learner_wire_form_round_trips_and_covers_only_deterministic_learners() {
        for spec in [
            LINEAR,
            LOGISTIC,
            LearnerSpec::Logistic(LogisticSpec { ridge_lambda: 0.125 }),
            LearnerSpec::Ridge(RidgeSpec { lambda: 1.0 }),
            LearnerSpec::ElasticNet(ElasticNetSpec { l1_ratio: 0.25, lambda: 2.0 }),
        ] {
            let wire = CheckedLearnerWire::from_spec(spec).unwrap();
            assert_eq!(wire.to_spec(), Some(spec));
            assert_eq!(to_cbor(&wire).unwrap(), to_cbor(&wire.clone()).unwrap());
        }
        assert_eq!(CheckedLearnerWire::from_spec(LearnerSpec::Auto), None);
        let ridge =
            CheckedLearnerWire::from_spec(LearnerSpec::Ridge(RidgeSpec::default())).unwrap();
        for malformed in [
            CheckedLearnerWire { kind: "ridge".into(), parameters: Vec::new() },
            CheckedLearnerWire { kind: "linear".into(), parameters: vec![1] },
            CheckedLearnerWire { kind: "forest".into(), parameters: ridge.parameters.clone() },
        ] {
            assert_eq!(malformed.to_spec(), None);
        }
    }

    #[test]
    #[allow(
        clippy::items_after_statements,
        reason = "the local helper is scoped to the validation"
    )]
    fn every_declared_setting_is_part_of_the_program_identity() {
        let case = standard();
        let program = case.contract.program.as_ref().unwrap();
        let original = program_digest(program).unwrap();
        type Edit = Box<dyn Fn(&mut CheckedDrLoweringWire)>;
        let edits: Vec<Edit> = vec![
            Box::new(|l: &mut CheckedDrLoweringWire| l.treatment += 5),
            Box::new(|l: &mut CheckedDrLoweringWire| l.outcome += 5),
            Box::new(|l: &mut CheckedDrLoweringWire| l.adjustment.push(9)),
            Box::new(|l: &mut CheckedDrLoweringWire| l.population = "treated".into()),
            Box::new(|l: &mut CheckedDrLoweringWire| l.procedure = "other".into()),
            Box::new(|l: &mut CheckedDrLoweringWire| l.folds += 1),
            Box::new(|l: &mut CheckedDrLoweringWire| l.outcome_learner.parameters.push(1)),
            Box::new(|l: &mut CheckedDrLoweringWire| l.treatment_learner.kind = "ridge".into()),
            Box::new(|l: &mut CheckedDrLoweringWire| l.final_learner.kind = "ridge".into()),
            Box::new(|l: &mut CheckedDrLoweringWire| l.overlap_clip_bits = None),
            Box::new(|l: &mut CheckedDrLoweringWire| {
                l.overlap_trim_bits = Some(0.1_f64.to_bits());
            }),
            Box::new(|l: &mut CheckedDrLoweringWire| l.overlap_declared = true),
            Box::new(|l: &mut CheckedDrLoweringWire| l.active_level_above_control = false),
            Box::new(|l: &mut CheckedDrLoweringWire| l.intercept = false),
        ];
        for (index, edit) in edits.iter().enumerate() {
            let mut changed = program.clone();
            edit(changed.checked_dr_lowering.as_mut().unwrap());
            assert_ne!(program_digest(&changed).unwrap(), original, "edit {index}");
        }
        // A program without a declaration serializes exactly as it always did.
        let mut legacy = program.clone();
        legacy.checked_dr_lowering = None;
        let bytes = to_cbor(&legacy).unwrap();
        assert!(!bytes.windows(b"checked_dr_lowering".len()).any(|w| w == b"checked_dr_lowering"));
        let decoded: ProgramIdentityWire = crate::from_cbor(&bytes).unwrap();
        assert_eq!(decoded.checked_dr_lowering, None);
        let declared = to_cbor(program).unwrap();
        let round: ProgramIdentityWire = crate::from_cbor(&declared).unwrap();
        assert_eq!(round.checked_dr_lowering, program.checked_dr_lowering);
        // Unknown fields of the declaration are refused.
        let mut text = to_cbor(program.checked_dr_lowering.as_ref().unwrap()).unwrap();
        let at = text.windows(b"intercept".len()).position(|w| w == b"intercept").unwrap();
        text[at] = b'x';
        assert!(crate::from_cbor::<CheckedDrLoweringWire>(&text).is_err());
    }

    #[test]
    fn the_new_reason_spellings_are_registered() {
        for (reason, spelling) in [
            (ContractReason::DependenciesCheckedDrReplayMismatch, MISMATCH),
            (ContractReason::DependenciesCheckedDrReplaySource, SOURCE),
            (ContractReason::DependenciesCheckedDrReplayUnsupported, UNSUPPORTED),
            (ContractReason::DependenciesCheckedDrReplayResource, RESOURCE),
            (ContractReason::ProgramCheckedDrLowering, "program.checked_dr_lowering"),
            (ContractReason::ProgramCheckedDrBinding, "program.checked_dr_binding"),
        ] {
            assert_eq!(reason.as_str(), spelling);
            assert!(!reason.omitted_when_encoding(), "{spelling}");
        }
        assert_eq!(
            DrReplayRefusal::Cancelled.reason(),
            ContractReason::DependenciesCheckedDrReplayResource
        );
    }
}

#[test]
fn old_scope_decoder_rejects_descriptive_route_summary() {
    #[allow(dead_code)]
    #[derive(serde::Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    enum OldScope {
        WholeTarget { target: crate::analysis_wire::RefutationTargetWire },
        TemporalClassCompletion { outer_atom: u64 },
        StaticClassCompletion { outer_atom: u64 },
    }
    let scope = crate::analysis_wire::RefutationScopeWire::RouteSummary { produced_by: [3; 32] };
    let encoded = crate::to_cbor(&scope).unwrap();
    assert!(crate::from_cbor::<OldScope>(&encoded).is_err());
    let decoded = crate::from_cbor::<crate::analysis_wire::RefutationScopeWire>(&encoded).unwrap();
    assert_eq!(scope, decoded);
}

#[test]
fn descriptive_scope_rejects_nested_wrappers() {
    let nested = serde_json::json!({"kind":"scoped_report", "produced_by":vec![0u8; 32], "scope":{"kind":"route_summary", "produced_by":vec![0u8; 32]}});
    assert!(serde_json::from_value::<crate::analysis_wire::RefutationScopeWire>(nested).is_err());
}

#[test]
fn whole_target_diagnostic_preserves_vectors_and_requires_replay() {
    use crate::analysis_wire::{
        RefutationScopeWire, RefutationTargetWire, WholeTargetDiagnosticWire,
    };
    let (mut body, target, names) = fixture_body();
    let labels = vec!["x".to_owned(), "y".to_owned()];
    let source = [7; 32];
    let mut writer =
        antecedent_core::identity::CanonicalWriter::new("antecedent.refutation_target");
    writer.text("response_derivative").text("static.frequentist").texts(&labels).bytes(&source);
    let diagnostic = WholeTargetDiagnosticWire {
        target: RefutationTargetWire {
            version: 1,
            family: "response_derivative".into(),
            temporal: false,
            bayesian: false,
            labels,
            source,
            identity: writer.finish(),
        },
        refuter: "placebo".into(),
        original: vec![1f64.to_bits(), 2f64.to_bits()],
        refuted: vec![3f64.to_bits(), 4f64.to_bits()],
        statistic_kind: "posterior_shift".into(),
        statistic_value: 5f64.to_bits(),
        statistic_df: 2,
        statistic_p_value: None,
        standardised_bias: vec![],
        standardised_bias_norm: None,
        passed: false,
        informative: true,
        replicates: 3,
        failure: Some("difference".into()),
    };
    let scope = RefutationScopeWire::WholeTargetDiagnostic {
        produced_by: source,
        report: Box::new(diagnostic),
    };
    crate::analysis_wire::validate_refutation_scope(&scope).unwrap();
    let mut contrast = scope.clone();
    if let RefutationScopeWire::WholeTargetDiagnostic { report, .. } = &mut contrast {
        report.target.family = "world_valued".into();
        let mut writer =
            antecedent_core::identity::CanonicalWriter::new("antecedent.refutation_target");
        writer
            .text("world_valued")
            .text("static.frequentist")
            .texts(&report.target.labels)
            .bytes(&report.target.source);
        report.target.identity = writer.finish();
        report.standardised_bias = vec![f64::INFINITY.to_bits()];
    }
    crate::analysis_wire::validate_refutation_scope(&contrast).unwrap();
    if let RefutationScopeWire::WholeTargetDiagnostic { report, .. } = &mut contrast {
        report.standardised_bias[0] = f64::NAN.to_bits();
    }
    assert!(crate::analysis_wire::validate_refutation_scope(&contrast).is_err());
    let encoded = crate::to_cbor(&scope).unwrap();
    assert_eq!(crate::from_cbor::<RefutationScopeWire>(&encoded).unwrap(), scope);
    let mut report = refutation("placebo", false);
    report.scope = Some(scope);
    body.refutations.push(report);
    assert_eq!(support_empirical(&body.refutations, &[]), None);
    let contract = contract_for(target, &body);
    assert!(
        unresolved_after(&body, &names, &contract)
            .iter()
            .any(|reason| reason == "dependencies.scoped_refutation_replay")
    );
}

#[test]
fn site_one_point_identified_rule_reads_every_status() {
    use antecedent_core::IdentificationStatus;
    for status in IdentificationStatus::ALL {
        let identifies = super::status_identifies_a_point(status);
        assert_eq!(super::status_name_identifies_a_point(status.as_str()), identifies);
        assert_eq!(
            identifies,
            matches!(
                status,
                IdentificationStatus::NonparametricallyIdentified
                    | IdentificationStatus::IdentifiedUnderParametricRestrictions
            ),
            "{status:?}"
        );
        // The identification domain is established exactly by the shared rule.
        let slot = IdentificationSlotWire {
            status: status.as_str().into(),
            identified_mass: 1.0,
            unidentified_mass: 0.0,
            unevaluable_mass: 0.0,
            incomplete_search_mass: 0.0,
            full_mass_scope: true,
            search_capped: false,
            weight_basis: None,
        };
        assert_eq!(
            claim_domain_statuses(None, Some(&slot)).identification
                == antecedent_contract::DomainStatus::Identified,
            identifies
        );
    }
    assert!(!super::status_name_identifies_a_point("an_unknown_spelling"));
}

#[test]
fn site_slot_claim_kind_is_a_point_only_for_a_full_unweighted_identifying_slot() {
    use super::slot_claim_kind;
    use antecedent_core::IdentificationStatus;
    for status in IdentificationStatus::ALL {
        for invalid in [-0.5, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for weighted in [false, true] {
                assert_eq!(
                    slot_claim_kind(Some(status), invalid, weighted),
                    antecedent_contract::ClaimKind::Incomplete
                );
            }
        }
        for (mass, weighted) in [(1.0, false), (1.0, true), (0.5, false)] {
            let kind = slot_claim_kind(Some(status), mass, weighted);
            if kind == antecedent_contract::ClaimKind::Point {
                assert!(mass >= 1.0 && !weighted, "{status:?}");
                assert!(!matches!(
                    status,
                    IdentificationStatus::PartiallyIdentified | IdentificationStatus::NotIdentified
                ));
            }
        }
    }
    assert_eq!(slot_claim_kind(None, 1.0, false), antecedent_contract::ClaimKind::Incomplete);
    assert_eq!(
        slot_claim_kind(Some(IdentificationStatus::PartiallyIdentified), 1.0, false),
        antecedent_contract::ClaimKind::Bounds
    );
}
