//! Design-side entries refuse malformed input with the typed refusal their contracts state.
//!
//! Each test feeds one entry a crafted hostile input and asserts the specific error variant or
//! reason detail the entry's documentation and validation order name, then feeds the control
//! input that differs only in the offending value and asserts it is accepted. Expected values are
//! derived by hand from the stated rule; none comes from an earlier output.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated)]

use std::sync::Arc;

use antecedent_core::{ExecutionContext, SupportStatus, VariableId};
use antecedent_graph::{Admg, DenseNodeId};

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn admg(nodes: u32, directed: &[(u32, u32)], bidirected: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::with_variables(nodes);
    for (a, b) in directed {
        graph.insert_directed(DenseNodeId::from_raw(*a), DenseNodeId::from_raw(*b)).unwrap();
    }
    for (a, b) in bidirected {
        graph.insert_bidirected(DenseNodeId::from_raw(*a), DenseNodeId::from_raw(*b)).unwrap();
    }
    graph
}

// ---------------------------------------------------------------- structure identification

#[test]
fn s4_structure_identification_refuses_invalid_posteriors() {
    use antecedent_design::GraphPosteriorSample;
    use antecedent_prob::GraphIdentFlag;

    let sample = |weight: f64, key: u64, bidirected: bool| GraphPosteriorSample {
        weight,
        key,
        graph: admg(2, &[(0, 1)], if bidirected { &[(0, 1)] } else { &[] }),
    };

    // Control: with latent confounding of T and Y the effect is not identified; without it, it is.
    let control = [sample(0.3, 10, true), sample(0.7, 11, false)];
    let posterior = antecedent::design::structure_posterior(&control, v(0), v(1)).unwrap();
    assert_eq!(&*posterior.identified, &[GraphIdentFlag::Unidentified, GraphIdentFlag::Identified]);
    assert_eq!(&*posterior.graph_keys, &[10, 11]);

    // An empty posterior, a non-finite weight and a negative weight are the invalid request.
    for samples in [
        Vec::new(),
        vec![sample(f64::NAN, 1, false), sample(1.0, 2, false)],
        vec![sample(-0.5, 1, false), sample(1.0, 2, false)],
    ] {
        let error = antecedent::design::structure_posterior(&samples, v(0), v(1)).unwrap_err();
        assert_eq!(error.code, "invalid_argument");
        assert_eq!(error.detail, "structure_identification.invalid_request");
    }

    // An intervention target that is not a variable of the graph is the same refusal.
    let flags =
        antecedent::design::identified_under_intervention(&control, v(0), v(1), &[]).unwrap();
    assert_eq!(flags.len(), 2);
    let error = antecedent::design::identified_under_intervention(&control, v(0), v(1), &[v(9)])
        .unwrap_err();
    assert_eq!(error.code, "invalid_argument");
    assert_eq!(error.detail, "structure_identification.invalid_request");
}

// ---------------------------------------------------------------- supplied claims

fn scientific(regime: &str, functional: &str) -> antecedent_contract::ScientificQuantity {
    antecedent_contract::ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: antecedent_contract::QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

#[test]
fn s4_supplied_claims_refuse_malformed_claim_sets() {
    use antecedent::design::decision_adapters::{ClaimProbability, SuppliedClaim};
    use antecedent_design::decision_adapters::{AdapterError, ClaimKind};
    use antecedent_design::decision_contract::StructuralPolicy;
    use antecedent_design::decision_robustness::AtomSupport;
    use antecedent_design::decision_structural::AtomEvidence;

    let claim = |id: &str, probability: ClaimProbability| SuppliedClaim {
        id: id.to_owned(),
        probability,
        evidence: AtomEvidence::Unidentified,
        support: AtomSupport::supported(),
    };
    let unspecified = |id: &str| claim(id, ClaimProbability::Unspecified);
    let distinct = "claim identities are distinct and non-blank";

    // Control: two distinct claims without probabilities are a finite scenario set.
    let adapted = antecedent::design::decision_adapters::adapt_finite_scenarios(
        vec![unspecified("s1"), unspecified("s2")],
        StructuralPolicy::ReportOnly,
    )
    .unwrap();
    assert_eq!(adapted.kind, ClaimKind::FiniteScenarios);
    assert_eq!(adapted.atoms.len(), 2);

    // No claim at all, a repeated identity and a blank identity are refused.
    let refused = |claims: Vec<SuppliedClaim>| {
        antecedent::design::decision_adapters::adapt_finite_scenarios(
            claims,
            StructuralPolicy::ReportOnly,
        )
        .unwrap_err()
    };
    assert_eq!(refused(vec![]), AdapterError::InvalidClaims("at least one claim is required"));
    assert_eq!(
        refused(vec![unspecified("s1"), unspecified("s1")]),
        AdapterError::InvalidClaims(distinct)
    );
    assert_eq!(refused(vec![unspecified("  ")]), AdapterError::InvalidClaims(distinct));

    // Probabilities for some claims only are refused; so is a missing probability under Bayes.
    assert_eq!(
        refused(vec![claim("s1", ClaimProbability::Genuine(0.5)), unspecified("s2")]),
        AdapterError::InvalidClaims("probabilities are given for every claim or for none")
    );
    let bayes = antecedent::design::decision_adapters::adapt_weighted_graph_atoms(
        vec![unspecified("s1"), unspecified("s2")],
        StructuralPolicy::BayesOverStructures,
    )
    .unwrap_err();
    assert_eq!(bayes, AdapterError::ProbabilitiesRequired);

    // A completion count is never a probability.
    let counted = antecedent::design::decision_adapters::adapt_weighted_graph_atoms(
        vec![claim("s1", ClaimProbability::CompletionCount(3))],
        StructuralPolicy::BayesOverStructures,
    )
    .unwrap_err();
    assert_eq!(counted, AdapterError::CompletionCountNotProbability("s1".to_owned()));

    // A graph-dependent claim carries no probability.
    let graph = antecedent::design::decision_adapters::adapt_graph_dependent_claims(
        vec![claim("g1", ClaimProbability::Genuine(1.0))],
        StructuralPolicy::ReportOnly,
    )
    .unwrap_err();
    assert_eq!(graph, AdapterError::GraphClaimsCarryNoProbability("g1".to_owned()));

    // A point claim is one claim: a blank identity is refused, a named one is accepted.
    let blank = antecedent::design::decision_adapters::adapt_point_claim(
        " ",
        AtomEvidence::Unidentified,
        AtomSupport::supported(),
        StructuralPolicy::ReportOnly,
    )
    .unwrap_err();
    assert_eq!(blank, AdapterError::InvalidClaims(distinct));
    let point = antecedent::design::decision_adapters::adapt_point_claim(
        "point",
        AtomEvidence::Unidentified,
        AtomSupport::supported(),
        StructuralPolicy::ReportOnly,
    )
    .unwrap();
    assert_eq!(point.kind, ClaimKind::Point);
}

// ---------------------------------------------------------------- supported inputs

#[test]
fn s4_supported_input_decision_refuses_malformed_inputs() {
    use antecedent::design::composition_boundary::{
        ActionStatus, BoundaryError, DecisionInput, SupportPolicy, TrustEvidence, TrustRequirement,
    };
    use antecedent_design::DecisionContractError;
    use antecedent_design::decision_contract::{
        ActionKind, DecisionAction, DecisionContract, DecisionCriterion, DecisionFunctional,
        StructuralPolicy, UtilityExpr,
    };
    use antecedent_design::decision_eval::{DecisionEvalError, MeanEstimate, MeanSource};

    let action = |id: &str, regime: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![scientific(regime, "mean")],
        utility: UtilityExpr::Input(0),
    };
    let contract = DecisionContract {
        actions: vec![action("wait", "do(a=0)"), action("treat", "do(a=1)")],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let source = || MeanSource {
        coordinates: vec![scientific("do(a=0)", "mean"), scientific("do(a=1)", "mean")],
        means: vec![1.0, 3.0],
        provider_id: "lab".into(),
        snapshot_id: "snap-x".into(),
        causal_contract_id: "checked-contract".into(),
        rng_id: "none:mean_grid".into(),
        estimate: MeanEstimate::Frequentist,
    };
    let supported = [SupportStatus::Supported, SupportStatus::Supported];
    let input = |id: &str, statuses: &[SupportStatus]| {
        DecisionInput::from_mean_source(
            id,
            source(),
            statuses,
            &TrustEvidence::None,
            TrustRequirement::Unrestricted,
        )
    };

    // A blank identity and a support list of the wrong length are refused when the input is built.
    assert_eq!(input(" ", &supported).unwrap_err(), BoundaryError::InvalidInput("input id"));
    assert_eq!(
        input("grid", &supported[..1]).unwrap_err(),
        BoundaryError::InvalidInput("one support status per coordinate")
    );

    // Control: the well-formed input evaluates both actions.
    let grid = input("grid", &supported).unwrap();
    let policy = SupportPolicy::compare_supported();
    let decision = antecedent::design::composition_boundary::evaluate_with_support(
        &contract,
        std::slice::from_ref(&grid),
        &policy,
    )
    .unwrap();
    assert_eq!(decision.dispositions.len(), 2);
    assert!(decision.dispositions.iter().all(|d| d.status == ActionStatus::Evaluated));

    // No input, and two inputs with one identity, are refused.
    let none =
        antecedent::design::composition_boundary::evaluate_with_support(&contract, &[], &policy)
            .unwrap_err();
    assert_eq!(none, BoundaryError::InvalidInput("at least one input"));
    let twice = antecedent::design::composition_boundary::evaluate_with_support(
        &contract,
        &[grid.clone(), grid.clone()],
        &policy,
    )
    .unwrap_err();
    assert_eq!(twice, BoundaryError::InvalidInput("duplicate input id"));

    // The functional of an action the contract does not declare is an unknown action; the
    // declared one has the utility of the mean, here 3.
    let unknown = antecedent::design::composition_boundary::evaluate_functional_on_input(
        &contract,
        "missing",
        DecisionFunctional::Expectation,
        &grid,
        SupportStatus::Supported,
    )
    .unwrap_err();
    assert_eq!(
        unknown,
        BoundaryError::Eval(DecisionEvalError::Contract(DecisionContractError::UnknownAction(
            "missing".to_owned()
        )))
    );
    let value = antecedent::design::composition_boundary::evaluate_functional_on_input(
        &contract,
        "treat",
        DecisionFunctional::Expectation,
        &grid,
        SupportStatus::Supported,
    )
    .unwrap();
    assert!((value.value - 3.0).abs() < 1e-12);
}

// ---------------------------------------------------------------- sensitivity decision

#[test]
fn s4_sensitivity_decision_refuses_foreign_contracts_and_unsupported_coordinates() {
    use antecedent::analysis::sensitivity_decision::{
        ActionUtility, AssumptionCoordinate, AssumptionRangeStatement, PointSupport,
        SamplingStatus, SensitivityArtifact, SensitivityDecisionSpec, SensitivityOutcome,
        SensitivityParts, SensitivityProvenance, SurfaceQuantity, UncertaintyRelationship,
        UtilityTerm, contract_from_artifact,
    };
    use antecedent_design::decision_contract::{DecisionCriterion, StructuralPolicy};
    use antecedent_io_core::quantity_wire::ScientificQuantityWire;

    let point = |name: &str, values: &[f64]| SurfaceQuantity {
        quantity: ScientificQuantityWire::from(&antecedent_contract::ScientificQuantity {
            variable_id: name.into(),
            variable_name: name.into(),
            role: antecedent_contract::QuantityRole::Outcome,
            units: "utils".into(),
            population_id: "target".into(),
            regime_id: "do(a=1)".into(),
            horizon: 0,
            functional_id: "sensitivity_surface".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }),
        lower: values.to_vec(),
        upper: values.to_vec(),
    };
    let act = |id: &str, quantity: &str| ActionUtility {
        id: id.into(),
        utility: UtilityTerm::quantity(quantity),
    };
    let parts = |support: Vec<PointSupport>| SensitivityParts {
        coordinate: AssumptionCoordinate {
            id: "gamma".into(),
            scale: "sensitivity_parameter".into(),
            units: "dimensionless".into(),
            minimum: 0.0,
            maximum: 2.0,
        },
        grid: vec![0.0, 1.0, 2.0],
        support,
        quantities: vec![point("ua", &[5.0, 4.0, 3.0]), point("ub", &[1.0, 1.0, 1.0])],
        actions: vec![act("A", "ua"), act("B", "ub")],
        uncertainty: UncertaintyRelationship {
            assumption_range: AssumptionRangeStatement {
                kind: "assumption_range".into(),
                interpretation: "assumption range; not a probability".into(),
            },
            identified_bound: None,
            sampling: SamplingStatus::Withheld {
                reason_code: "uncertainty_representation_insufficient".into(),
                detail: antecedent_core::reason_details::joint_sensitivity::NO_INTERVAL_METHOD
                    .into(),
            },
        },
        provenance: SensitivityProvenance {
            source_kind: "supplied_surface".into(),
            query_binding: "sensitivity-test".into(),
            provider_snapshot: "snapshot-1".into(),
            source_regime: "regime:1".into(),
            method: "hand-derived surface".into(),
            causal_contract_id: "checked-contract".into(),
            decision_threshold: None,
            source_tipping: vec![],
        },
    };
    let spec = SensitivityDecisionSpec::default();
    let wrong = antecedent_core::reason_details::sensitivity_decision_composition::WRONG_CONTRACT;

    // Control: A is 5 - gamma against B = 1, so A leads at every grid point.
    let artifact = SensitivityArtifact::new(parts(vec![PointSupport::Supported; 3])).unwrap();
    let base =
        contract_from_artifact(&artifact, StructuralPolicy::RequireInvariantBestAction).unwrap();
    let result = antecedent::analysis::sensitivity_decision::evaluate_sensitivity_decision(
        &base, &artifact, &spec,
    )
    .unwrap();
    assert_eq!(result.outcome, SensitivityOutcome::InvariantAction { action: "A".into() });

    // A contract with other utility units, and one with a criterion the surface cannot define.
    let mut units = base.clone();
    units.utility_units = "qaly".into();
    let mut criterion = base.clone();
    criterion.criterion = DecisionCriterion::Quantile { p: 0.5 };
    for contract in [units, criterion] {
        let error = antecedent::analysis::sensitivity_decision::evaluate_sensitivity_decision(
            &contract, &artifact, &spec,
        )
        .unwrap_err();
        assert_eq!(error.reason_code(), "decision_contract_unsatisfied");
        assert_eq!(error.detail(), wrong);
    }

    // A grid point whose support is withheld is an unsupported coordinate.
    let frozen = SensitivityArtifact::new(parts(vec![
        PointSupport::Supported,
        PointSupport::Unsupported,
        PointSupport::Supported,
    ]))
    .unwrap();
    let contract =
        contract_from_artifact(&frozen, StructuralPolicy::RequireInvariantBestAction).unwrap();
    let error = antecedent::analysis::sensitivity_decision::evaluate_sensitivity_decision(
        &contract, &frozen, &spec,
    )
    .unwrap_err();
    assert_eq!(error.reason_code(), "quantity_semantics_mismatch");
    assert_eq!(
        error.detail(),
        antecedent_core::reason_details::sensitivity_decision_composition::UNSUPPORTED_COORDINATE
    );
}

// ---------------------------------------------------------------- transported sources

fn transport_declaration() -> antecedent::analysis::TransportDeclaration {
    antecedent::analysis::TransportDeclaration {
        route: antecedent::analysis::TransportedRoute::Declared,
        source_identity: "src".into(),
        source_populations: vec!["source".into()],
        target_population: "target".into(),
        transport_identities: vec!["diag-1".into()],
        assumptions: vec!["invariance".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: None,
        provider_id: "lab".into(),
        snapshot_id: "snap".into(),
        causal_contract_id: "checked-contract".into(),
    }
}

/// Two actions `a0`, `a1` whose utilities are the transported means 1 and 2 themselves.
fn identity_contract() -> antecedent_design::decision_contract::DecisionContract {
    use antecedent_design::decision_contract::{
        ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
        UtilityExpr,
    };
    let action = |id: &str, regime: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![scientific(regime, "mean")],
        utility: UtilityExpr::Input(0),
    };
    DecisionContract {
        actions: vec![action("a0", "do(t=0)"), action("a1", "do(t=1)")],
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn transported_point() -> antecedent::analysis::TransportedResponse {
    antecedent::analysis::TransportedResponse::declared_point(
        vec![scientific("do(t=0)", "mean"), scientific("do(t=1)", "mean")],
        vec![1.0, 2.0],
        &transport_declaration(),
    )
    .unwrap()
}

#[test]
fn s4_transported_source_decision_refuses_what_a_point_cannot_answer() {
    use antecedent::analysis::{TransportedDemand, TransportedRefusal, TransportedResponse};
    use antecedent_design::composition_boundary::SupportPolicy;

    let contract = identity_contract();
    let response = transported_point();
    let admitting = SupportPolicy {
        weakest_support: SupportStatus::Extrapolative,
        ..SupportPolicy::compare_supported()
    };

    // Control: a policy that admits the extrapolative label decides on the point, point only.
    let decision = antecedent::analysis::evaluate_transported_decision(
        &contract,
        &response,
        TransportedDemand::ExpectedUtility,
        &admitting,
    )
    .unwrap();
    assert_eq!(decision.inference, "point_only");
    assert_eq!(decision.decision.dispositions.len(), 2);

    // An interval is refused for every transported value; a law is not supplied by a point.
    let interval = antecedent::analysis::evaluate_transported_decision(
        &contract,
        &response,
        TransportedDemand::Interval,
        &admitting,
    )
    .unwrap_err();
    assert_eq!(interval, TransportedRefusal::IntervalNotSupported);
    let law = antecedent::analysis::evaluate_transported_decision(
        &contract,
        &response,
        TransportedDemand::Law,
        &admitting,
    )
    .unwrap_err();
    assert_eq!(law, TransportedRefusal::LawNotSupplied { needed: "law_request" });

    // A policy that requires supported coordinates refuses the extrapolative label.
    let below = antecedent::analysis::evaluate_transported_decision(
        &contract,
        &response,
        TransportedDemand::ExpectedUtility,
        &SupportPolicy::compare_supported(),
    )
    .unwrap_err();
    assert_eq!(
        below,
        TransportedRefusal::SupportBelowPolicy {
            supplied: SupportStatus::Extrapolative,
            required: SupportStatus::Supported,
        }
    );

    // A point with a mean for only one of two coordinates, or a non-finite mean, is not built.
    for means in [vec![1.0], vec![1.0, f64::NAN]] {
        let error = TransportedResponse::declared_point(
            vec![scientific("do(t=0)", "mean"), scientific("do(t=1)", "mean")],
            means,
            &transport_declaration(),
        )
        .unwrap_err();
        assert_eq!(error, TransportedRefusal::InvalidValue("one finite mean per coordinate"));
    }
}

#[test]
fn s4_transported_source_inverse_refuses_intervals_laws_and_unaccepted_sources() {
    use antecedent::analysis::inverse_sources::{
        ForwardSourceKind, ForwardSourceRefusal, InverseDemand, TransportedInputPolicy,
    };
    use antecedent_design::inverse_query::{
        Comparison, GridScope, InverseConstraint, InverseQuery, SelectionRule,
    };

    let query = |constraint: InverseConstraint| InverseQuery {
        contract: identity_contract(),
        grid_order: vec!["a0".into(), "a1".into()],
        grid_scope: GridScope::FiniteEnumeration,
        constraints: vec![constraint],
        selection: SelectionRule::FirstInGridOrder,
        tolerance: 1e-12,
        max_evaluations: None,
    };
    let at_least_mean =
        || InverseConstraint::TargetMean { target: 1.5, comparison: Comparison::AtLeast };
    let response = transported_point();

    // A source that accepts only native target data refuses a transported response.
    let native_only = antecedent::analysis::inverse_sources::transported_source(
        &response,
        TransportedInputPolicy::NativeTargetOnly,
    )
    .err()
    .unwrap();
    assert_eq!(native_only, ForwardSourceRefusal::TransportedNotAccepted);

    let source = antecedent::analysis::inverse_sources::transported_source(
        &response,
        TransportedInputPolicy::AcceptsTransported,
    )
    .unwrap();

    // Control: the means 1 and 2 against "at least 1.5" leave only a1 feasible.
    let result = antecedent::analysis::inverse_sources::evaluate(
        &query(at_least_mean()),
        &source,
        InverseDemand::default(),
    )
    .unwrap();
    assert_eq!(result.result.feasible_actions, vec!["a1".to_owned()]);
    assert_eq!(result.result.selected, Some("a1".to_owned()));

    // An interval region is refused for every source, however the query is evaluated or sealed.
    let interval = InverseDemand { interval_region: true };
    let expected =
        ForwardSourceRefusal::IntervalNotSupported(ForwardSourceKind::TransportedResponse);
    let evaluated =
        antecedent::analysis::inverse_sources::evaluate(&query(at_least_mean()), &source, interval)
            .err()
            .unwrap();
    assert_eq!(evaluated, expected);
    let sealed =
        antecedent::analysis::inverse_sources::seal(query(at_least_mean()), &source, interval)
            .err()
            .unwrap();
    assert_eq!(sealed, expected);
    let per_action = antecedent::analysis::inverse_sources::seal_per_action(
        &query(at_least_mean()),
        &source,
        interval,
    )
    .err()
    .unwrap();
    assert_eq!(per_action, expected);

    // A quantile is a law, which a point does not supply.
    let quantile =
        InverseConstraint::TargetQuantile { p: 0.5, target: 1.0, comparison: Comparison::AtLeast };
    let refused = antecedent::analysis::inverse_sources::evaluate(
        &query(quantile),
        &source,
        InverseDemand::default(),
    )
    .err()
    .unwrap();
    assert_eq!(
        refused,
        ForwardSourceRefusal::PointOnlyLawRequested {
            kind: ForwardSourceKind::TransportedResponse,
            needed: "quantile",
        }
    );
}

// ---------------------------------------------------------------- study and evidence planning

#[test]
fn s4_study_addition_planning_refuses_more_candidates_than_the_budget_enters() {
    use antecedent_core::{EvidenceCatalog, SearchLimits};
    use antecedent_design::{StudyCandidate, StudyCost};
    use antecedent_identify::{MzTransportQuery, StudyPlanLimits, StudyPlanRoute};

    let candidate = |index: usize| StudyCandidate {
        id: Arc::from(format!("study-{index:02}")),
        population: Arc::from("pop"),
        interventions: Arc::from([]),
        levels: None,
        measured: Arc::from([]),
        recruitment: Arc::from("consecutive recruitment"),
        cost: StudyCost { units: 1, sample_budget: 1 },
        requires: Arc::from([]),
        conflicts: Arc::from([]),
        feasibility_constraints: Arc::from([]),
    };
    let route = StudyPlanRoute::Mz(MzTransportQuery {
        outcomes: Arc::from([]),
        treatments: Arc::from([]),
        target: Arc::from("target"),
        sources: Arc::from([]),
    });
    // One operation enters no more than the minimum universe of sixteen candidates.
    let limits = StudyPlanLimits {
        search: SearchLimits { operations: 1, depth: 24 },
        ..StudyPlanLimits::default()
    };
    let graph = admg(2, &[(0, 1)], &[]);
    let catalog = EvidenceCatalog::empty();
    let ctx = ExecutionContext::for_tests(41);
    let plan = |count: usize| {
        let candidates: Vec<StudyCandidate> = (0..count).map(candidate).collect();
        antecedent::design::plan_studies(&graph, &route, &catalog, &candidates, limits, &ctx)
    };

    // Seventeen candidates exceed the bound before any candidate is compiled.
    let error = plan(17).err().unwrap();
    assert_eq!(error.code, "route_not_supported");
    assert_eq!(error.detail, antecedent_core::reason_details::study_plan::BOUNDS_EXCEEDED);

    // Control: sixteen candidates pass the bound; the declaration is then checked, and a study
    // that measures nothing is an invalid candidate rather than a bound refusal.
    let error = plan(16).err().unwrap();
    assert_eq!(error.code, "invalid_argument");
    assert_eq!(error.detail, antecedent_core::reason_details::study_plan::INVALID_CANDIDATE);
}

#[test]
fn s4_z_transport_evidence_planning_refuses_malformed_queries_and_specs() {
    use antecedent_core::EvidenceCatalog;
    use antecedent_design::{ZTransportFailureStatus, ZTransportPlanSpec, ZTransportPlanningError};
    use antecedent_graph::SelectionDiagram;
    use antecedent_identify::{IdentificationError, SidLimits, ZTransportQuery};

    let diagram = SelectionDiagram::try_new(admg(2, &[(0, 1)], &[]), [v(0)]).unwrap();
    let catalog = EvidenceCatalog::empty();
    let ctx = ExecutionContext::for_tests(42);
    let query = |outcomes: &[u32], controllable: &[u32]| ZTransportQuery {
        outcomes: outcomes.iter().map(|raw| v(*raw)).collect(),
        treatments: Arc::from([v(0)]),
        controllable: controllable.iter().map(|raw| v(*raw)).collect(),
        experiment_assignment: Arc::from([]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };

    // A query with no controllable variable is outside the supported input and is snapshotted
    // as such, not refused.
    let snapshot = antecedent::design::snapshot_z_transport_failure(
        &diagram,
        &query(&[1], &[]),
        &catalog,
        SidLimits::default(),
        &ctx,
    )
    .unwrap();
    assert_eq!(snapshot.status(), &ZTransportFailureStatus::UnsupportedInput);

    // A query with no outcome is an invalid query, and so is one naming an unknown variable.
    for malformed in [query(&[], &[1]), query(&[9], &[1])] {
        let error = antecedent::design::snapshot_z_transport_failure(
            &diagram,
            &malformed,
            &catalog,
            SidLimits::default(),
            &ctx,
        )
        .err()
        .unwrap();
        assert!(
            matches!(
                &error,
                ZTransportPlanningError::Identification(IdentificationError::InvalidInput { message })
                    if message.starts_with("z_transport.")
            ),
            "{error:?}"
        );
    }

    // A plan that may evaluate no candidate is an invalid specification; one that may evaluate
    // one, over an empty universe, plans nothing.
    let snapshot = Arc::new(snapshot);
    let spec = |max_evaluated: usize| ZTransportPlanSpec {
        candidates: Vec::new(),
        max_evaluated,
        identification_limits: SidLimits::default(),
    };
    let error =
        antecedent::design::plan_z_transport_evidence(&snapshot, &spec(0), &ctx).err().unwrap();
    assert!(matches!(
        error,
        ZTransportPlanningError::InvalidSpec("max_evaluated must be greater than zero")
    ));
    let plan = antecedent::design::plan_z_transport_evidence(&snapshot, &spec(1), &ctx).unwrap();
    assert_eq!(plan.candidate_universe_size, 0);
    assert_eq!(plan.search_limit, 1);
    assert!(plan.ranked_sufficient.is_empty());
}

// ---------------------------------------------------------------- observational scenarios

#[test]
fn s4_observational_scenario_inverse_refuses_malformed_questions_and_laws() {
    use antecedent::analysis::inverse_sources::{
        ObservationalScenarioError, ObservationalScenarioQuery, OutcomeEvent, ScenarioCell,
        ScenarioCondition,
    };
    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_io_core::distribution_artifact::{
        DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
        DistributionProvenance, DistributionTrust, DrawAlignment,
    };
    use antecedent_io_core::quantity_wire::DistributionMeaningWire;

    let coordinate = |name: &str, role: QuantityRole| ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let outcome = coordinate("y", QuantityRole::Outcome);
    let covariate = coordinate("x", QuantityRole::Outcome);

    // Four equally weighted joint rows (y, x): (1,0), (1,1), (0,0), (0,1).
    let law = |meaning: DistributionMeaningWire, alignment: DrawAlignment| {
        let identity = DistributionIdentity::new(
            meaning,
            &[outcome.clone(), covariate.clone()],
            alignment,
            DistributionProvenance {
                source_id: "study".into(),
                provider_id: "lab".into(),
                rng_id: "deterministic_exact".into(),
                snapshot_id: "snap-1".into(),
                causal_contract_id: "checked-contract".into(),
            },
        )
        .unwrap();
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [4, 2],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::Exact,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            vec![1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap()
    };
    let observational = law(DistributionMeaningWire::PosteriorPredictive, DrawAlignment::Joint);

    let scenario =
        |id: &str, conditions: Vec<ScenarioCondition>| ScenarioCell { id: id.into(), conditions };
    let on_x =
        |lower: f64, upper: f64| ScenarioCondition { coordinate: covariate.clone(), lower, upper };
    let query = |event: OutcomeEvent, scenarios: Vec<ScenarioCell>| ObservationalScenarioQuery {
        outcome: outcome.clone(),
        event,
        scenarios,
    };
    let ask = |query: &ObservationalScenarioQuery, law: &DistributionArtifact| {
        antecedent::analysis::inverse_sources::evaluate_observational(query, law)
    };
    let valid =
        || query(OutcomeEvent::AtLeast(1.0), vec![scenario("high_x", vec![on_x(1.0, 1.0)])]);

    // Control: P(E) = 2/4, P(S) = 2/4, P(S and E) = 1/4, so P(E | S) = P(S | E) = 1/2.
    let result = ask(&valid(), &observational).unwrap();
    let near = |a: f64, b: f64| (a - b).abs() < 1e-12;
    assert!(near(result.event_mass, 0.5));
    let report = &result.scenarios[0];
    assert!(near(report.mass, 0.5));
    assert!(near(report.joint_mass, 0.25));
    assert!(near(report.event_given_scenario.unwrap(), 0.5));
    assert!(near(report.scenario_given_event, 0.5));

    // Malformed questions are refused before the law is read.
    let refused =
        |question: ObservationalScenarioQuery| ask(&question, &observational).unwrap_err();
    assert_eq!(
        refused(query(OutcomeEvent::AtLeast(1.0), vec![])),
        ObservationalScenarioError::InvalidScenarios("at least one scenario")
    );
    assert_eq!(
        refused(query(OutcomeEvent::AtLeast(f64::NAN), vec![scenario("s", vec![on_x(1.0, 1.0)])])),
        ObservationalScenarioError::InvalidParameter("event threshold is finite")
    );
    assert_eq!(
        refused(query(
            OutcomeEvent::AtLeast(1.0),
            vec![scenario("s", vec![on_x(1.0, 1.0)]), scenario("s", vec![on_x(0.0, 0.0)])]
        )),
        ObservationalScenarioError::InvalidScenarios(
            "scenario identities are distinct and non-blank"
        )
    );
    assert_eq!(
        refused(query(OutcomeEvent::AtLeast(1.0), vec![scenario("s", vec![])])),
        ObservationalScenarioError::InvalidScenarios("a scenario has at least one condition")
    );
    assert_eq!(
        refused(query(OutcomeEvent::AtLeast(1.0), vec![scenario("s", vec![on_x(1.0, 0.0)])])),
        ObservationalScenarioError::InvalidParameter("condition bounds are finite and ordered")
    );
    let on_outcome = ScenarioCondition { coordinate: outcome.clone(), lower: 0.0, upper: 1.0 };
    assert_eq!(
        refused(query(OutcomeEvent::AtLeast(1.0), vec![scenario("s", vec![on_outcome])])),
        ObservationalScenarioError::ConditionsOnOutcome("y".to_owned())
    );

    // The law must be a joint observational law, and the event must have mass in it.
    let marginals =
        law(DistributionMeaningWire::PosteriorPredictive, DrawAlignment::IndependentMarginals);
    assert_eq!(
        ask(&valid(), &marginals).unwrap_err(),
        ObservationalScenarioError::JointLawRequired("independent_marginals")
    );
    let interventional =
        law(DistributionMeaningWire::InterventionalPredictive, DrawAlignment::Joint);
    assert_eq!(
        ask(&valid(), &interventional).unwrap_err(),
        ObservationalScenarioError::MeaningNotObservational("interventional_predictive")
    );
    let impossible = query(OutcomeEvent::AtLeast(5.0), vec![scenario("s", vec![on_x(1.0, 1.0)])]);
    assert_eq!(
        ask(&impossible, &observational).unwrap_err(),
        ObservationalScenarioError::EventHasNoMass
    );
}

// ---------------------------------------------------------------- prior signal adaptation

#[test]
fn s4_prior_signal_adaptation_refuses_unusable_sources_and_requests() {
    use antecedent::design::prior_signal::{
        CandidateSignalSource, NativeSignalFamily, PriorSignalRequest, PriorSourceInput,
        SourceToTarget,
    };
    use antecedent_design::preposterior::DecisionPrior;
    use antecedent_design::prior_signal::PriorSignalError;
    use antecedent_io_core::{
        DesignVariableRole, DesignVariableSummary, EstimandFingerprint, PriorCatalog,
        PriorSourceMeta, PriorSourceRef, TargetDesign,
    };

    let meta = |id: &str| {
        PriorSourceMeta::new(
            id,
            EstimandFingerprint::new("ate", "t", "y"),
            "NonparametricallyIdentified",
        )
        .with_design(vec![
            DesignVariableSummary::new("t", DesignVariableRole::Treatment),
            DesignVariableSummary::new("y", DesignVariableRole::Outcome),
        ])
    };
    let catalog = PriorCatalog::from_sources(vec![
        PriorSourceRef::from_meta(meta("A")),
        PriorSourceRef::from_meta(meta("B")),
    ]);
    let target = TargetDesign::new(EstimandFingerprint::new("ate", "t", "y"), ["t", "y"]);
    let source = |id: &str, draws: &[f64], observations: &[&str]| PriorSourceInput {
        artifact_id: id.into(),
        source_population: "target".into(),
        draws: draws.to_vec(),
        weight: 1.0,
        prior_strength: 1.0,
        conflict_shrinkage: 0.0,
        lineage: vec![format!("lineage:{id}")],
        observation_ids: observations.iter().map(|s| (*s).to_owned()).collect(),
        source_to_target: SourceToTarget::Identity,
    };
    let two_sources = || {
        vec![source("A", &[0.2, 0.4], &["obs-a1", "obs-a2"]), source("B", &[0.6, 0.8], &["obs-b1"])]
    };
    let request = |sources: Vec<PriorSourceInput>, resolution: usize| PriorSignalRequest {
        prior_id: "prior-1".into(),
        sources,
        signal: CandidateSignalSource::Native(NativeSignalFamily::Binomial),
        target_population: "target".into(),
        transport: None,
        candidate_observation_ids: vec!["future-1".into()],
        resolution,
    };
    let adapt = |request: &PriorSignalRequest| {
        antecedent::design::prior_signal::adapt_prior_to_signal(&catalog, &target, request)
    };

    // Control: equal-weight sources of two draws each, resolution four, pool to their own draws.
    let result = adapt(&request(two_sources(), 4)).unwrap();
    let DecisionPrior::Draws(draws) = &result.prior else {
        panic!("expected a draw prior");
    };
    assert_eq!(draws.len(), 4);
    assert!(draws.iter().zip([0.2, 0.4, 0.6, 0.8]).all(|(a, b)| (a - b).abs() < 1e-12));
    assert_eq!(result.diagnostics.source_ids, vec!["A".to_owned(), "B".to_owned()]);
    assert_eq!(result.diagnostics.draws_allocated, vec![2, 2]);

    // A coefficient prior alone is not a signal.
    let mut coefficient = request(two_sources(), 4);
    coefficient.signal = CandidateSignalSource::CoefficientPriorOnly;
    assert_eq!(adapt(&coefficient).unwrap_err(), PriorSignalError::CoefficientPriorNotSignal);

    // No source, a repeated source and a resolution of zero are refused.
    assert_eq!(adapt(&request(Vec::new(), 4)).unwrap_err(), PriorSignalError::NoSources);
    let repeated = vec![source("A", &[0.2], &["o1"]), source("A", &[0.3], &["o2"])];
    assert_eq!(
        adapt(&request(repeated, 4)).unwrap_err(),
        PriorSignalError::DuplicateSource("A".into())
    );
    assert_eq!(adapt(&request(two_sources(), 0)).unwrap_err(), PriorSignalError::ResolutionInvalid);

    // A negative source weight is an invalid parameter.
    let mut negative = two_sources();
    negative[0].weight = -1.0;
    assert_eq!(
        adapt(&request(negative, 4)).unwrap_err(),
        PriorSignalError::InvalidParameter("weight")
    );

    // A candidate that would reuse an observation a source was fit on is refused.
    let mut reuse = request(two_sources(), 4);
    reuse.candidate_observation_ids = vec!["future-1".into(), "obs-a2".into()];
    assert_eq!(
        adapt(&reuse).unwrap_err(),
        PriorSignalError::ObservationReuse(vec!["obs-a2".into()])
    );
}

// ---------------------------------------------------------------- preference-attached decision

#[test]
fn s4_preference_attached_decision_refuses_a_measure_for_an_ordinary_contract() {
    use antecedent::analysis::preference_decision::{
        CompiledPreferenceDecision, MeasureOrigin, PreferenceEvaluationOptions, PreferenceMeasure,
    };
    use antecedent::{InferenceMode, RefuteSuite, Study};
    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_core::{
        CausalQuery, ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery,
    };
    use antecedent_data::TabularData;
    use antecedent_design::decision_contract::{
        ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
        UtilityExpr,
    };
    use antecedent_design::decision_eval::Verdict;
    use antecedent_graph::{Dag, DenseNodeId};

    // A dose table y = 0.5 + 1.5 t + bounded wobble on t in [0, 2], and the graph t -> y.
    let n = 240_u32;
    let t: Vec<f64> = (0..n).map(|i| 2.0 * f64::from(i) / f64::from(n - 1)).collect();
    let y: Vec<f64> = (0..n)
        .zip(&t)
        .map(|(i, dose)| 0.5 + 1.5 * dose + 0.8 * (f64::from(i) * 1.7).sin())
        .collect();
    let data = TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice())]).unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: v(1),
        treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.5, 1.5]))),
    }));
    let study = Study::tabular(data)
        .graph(graph)
        .query(query)
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();

    // The actions read the mean benefit at each dose, less a known cost of 0.5 and 1.5.
    let action = |id: &str, dose: &str, cost: f64| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![ScientificQuantity {
            variable_id: "y".into(),
            variable_name: "y".into(),
            role: QuantityRole::Outcome,
            units: "points".into(),
            population_id: "target".into(),
            regime_id: format!("do(t={dose})"),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }],
        utility: UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(cost)),
    };
    let contract = DecisionContract {
        actions: vec![action("low", "0.5", 0.5), action("high", "1.5", 1.5)],
        utility_units: "points".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let ctx = ExecutionContext::for_tests(11);
    let compiled: CompiledPreferenceDecision =
        study.compile_for_contract_decision(&contract, &ctx).unwrap();

    // Control: with no measure the contract is evaluated on the means. The doses' benefits are
    // about 0.5 + 1.5 * 0.5 and 0.5 + 1.5 * 1.5 points, so "high" nets about 1.25 against 0.75.
    let executed = compiled.execute(None, PreferenceEvaluationOptions::default(), &ctx).unwrap();
    let ordinary = executed.evaluation.ordinary().expect("the contract's own evaluation");
    assert_eq!(ordinary.verdict, Verdict::UniquelyOptimal("high".into()));

    // A measure over preferences has no preference to read in a contract that states none.
    let measure = PreferenceMeasure {
        points: vec![Vec::new()],
        weights: None,
        labels: None,
        origin: MeasureOrigin::Declared { assumption_id: "assumption.viewpoint".into() },
        unresolved: Vec::new(),
    };
    let refused =
        compiled.execute(Some(&measure), PreferenceEvaluationOptions::default(), &ctx).unwrap_err();
    let refusal = refused.refusal().expect("a route refusal");
    assert_eq!(refusal.code, "option_not_applicable");
    assert_eq!(
        refusal.detail,
        antecedent::reason::reason_details::preference_compile::ORDINARY_MEASURE_NOT_READ
    );
}

// ---------------------------------------------------------------- preference learning

/// `x0 + t * x1` with the trade-off `t` declared in `[-4, 4]`.
fn rate_model() -> antecedent_design::preference_model::ValueModel {
    use antecedent_design::preference_model::{
        Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel,
    };
    ValueModel {
        attributes: vec![
            Attribute { id: "x0".into(), units: "unit_0".into() },
            Attribute { id: "x1".into(), units: "unit_1".into() },
        ],
        preferences: PreferenceSet::new(
            vec![PreferenceParameter {
                id: "t0".into(),
                units: "utility/unit".into(),
                lower: -4.0,
                upper: 4.0,
                assumption_id: "declared_t0".into(),
            }],
            vec![],
        ),
        value: P::sum(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1))),
        utility_units: "utility".into(),
    }
}

/// Three records of one decider, each choosing `a` (x1 = 1) over `b` (x0 = `low`): `a` is
/// chosen when `t >= low`, so the records imply `t >= 1`, `t >= 3` and `t >= 2`.
fn choice_records() -> antecedent_design::choice_record::ChoiceRecordSet {
    use antecedent_design::choice_record::{
        BeliefSource, ChoiceOption, ChoiceRecord, ChoiceRecordSet, OptionBelief, Pooling,
    };
    let record = |id: &str, low: f64| ChoiceRecord {
        id: id.into(),
        decider: "d".into(),
        options: vec![
            ChoiceOption { id: "a".into(), belief: OptionBelief::Means(vec![0.0, 1.0]) },
            ChoiceOption { id: "b".into(), belief: OptionBelief::Means(vec![low, 0.0]) },
        ],
        chosen: "a".into(),
        belief_source: BeliefSource::RecordedForecast { source_id: "forecast".into() },
        observation_rows: vec![format!("{id}#row")],
    };
    ChoiceRecordSet {
        attributes: rate_model().attributes,
        population: "decision makers".into(),
        records: vec![record("r1", 1.0), record("r2", 3.0), record("r3", 2.0)],
        pooling: Pooling::PerDecider,
    }
}

#[test]
fn s4_preference_compatible_set_refuses_a_negative_tolerance() {
    use antecedent::analysis::preference_learning_programs::{
        CompiledPreferenceCompatibleSet, TerminalError, compile_compatible_set,
    };
    use antecedent_design::preference_set_learning::{SetLearningError, SetLearningOptions};

    let ctx = ExecutionContext::for_tests(23);

    // Control: the default options learn the set of one decider.
    let compiled: CompiledPreferenceCompatibleSet =
        compile_compatible_set(rate_model(), choice_records(), SetLearningOptions::default(), &ctx)
            .expect("the records compile");
    let learned = compiled.execute(&ctx).expect("the default options are valid");
    assert_eq!(learned.per_decider.len(), 1);

    // A negative tolerance is not slack; the kernel refuses it when the program runs.
    let hostile = SetLearningOptions { tolerance: -1.0, ..SetLearningOptions::default() };
    let compiled: CompiledPreferenceCompatibleSet =
        compile_compatible_set(rate_model(), choice_records(), hostile, &ctx)
            .expect("options are checked when the program runs");
    let refused = compiled.execute(&ctx).expect_err("a negative tolerance is refused");
    assert!(matches!(
        refused,
        TerminalError::Kernel(SetLearningError::ToleranceNegative { tolerance }) if tolerance == -1.0
    ));
}

#[test]
fn s4_preference_choice_model_refuses_an_out_of_range_level() {
    use antecedent::analysis::preference_learning_programs::{
        CompiledPreferenceChoiceModel, compile_choice_model,
    };
    use antecedent_design::preference_choice_model::{ChoiceModelError, ChoiceModelOptions};

    let ctx = ExecutionContext::for_tests(23);
    let compile = |options: ChoiceModelOptions| -> CompiledPreferenceChoiceModel {
        compile_choice_model(rate_model(), choice_records(), options, &ctx)
            .expect("options are checked when the program runs")
    };

    // A level of 1.5 is not strictly between 0 and 1, and no draw is no measure to estimate.
    let level = compile(ChoiceModelOptions { level: 1.5, ..ChoiceModelOptions::default() });
    let refused = level.execute(&ctx).expect_err("the level is refused");
    assert!(matches!(
        refused.kernel(),
        Some(ChoiceModelError::LevelInvalid { level }) if *level == 1.5
    ));
    let draws = compile(ChoiceModelOptions { n_draws: 0, ..ChoiceModelOptions::default() });
    let refused = draws.execute(&ctx).expect_err("zero draws are refused");
    assert!(matches!(refused.kernel(), Some(ChoiceModelError::DrawsMissing)));

    // Control: the default options pass the option checks and the records are fitted.
    let control = compile(ChoiceModelOptions::default());
    assert!(
        control.execute(&ctx).is_ok(),
        "the default options and the records are fitted without refusal"
    );
}

// ---------------------------------------------------------------- trade-off decisions

/// `benefit - w * cost` with the weight `w` declared in `[0, 3]`, over actions `A` and `B`.
fn tradeoff_contract(
    criterion: antecedent_design::decision_contract::DecisionCriterion,
) -> antecedent_design::preference_contract::PreferenceContract {
    use antecedent_design::decision_contract::{ActionKind, StructuralPolicy};
    use antecedent_design::preference_contract::{
        ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
    };
    use antecedent_design::preference_model::{
        Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel, shape,
    };

    let attributes = || {
        vec![
            Attribute { id: "benefit".into(), units: "events".into() },
            Attribute { id: "cost".into(), units: "usd".into() },
        ]
    };
    let model = ValueModel {
        attributes: attributes(),
        preferences: PreferenceSet::new(
            vec![PreferenceParameter {
                id: "w".into(),
                units: "events/usd".into(),
                lower: 0.0,
                upper: 3.0,
                assumption_id: "w-judgment".into(),
            }],
            vec![],
        ),
        value: P::difference(shape::rate(0), P::product(P::Parameter(0), shape::rate(1))),
        utility_units: "events".into(),
    };
    let actions = ["A", "B"]
        .iter()
        .enumerate()
        .map(|(a, id)| PreferenceAction {
            id: (*id).into(),
            kind: ActionKind::Intervention,
            inputs: attributes()
                .iter()
                .map(|attribute| {
                    let mut input = scientific(&format!("do(a={a})"), "mean");
                    input.variable_id = attribute.id.clone();
                    input.variable_name = attribute.id.clone();
                    input.units = attribute.units.clone();
                    ActionInput::Quantity(input)
                })
                .collect(),
        })
        .collect();
    PreferenceContract {
        model,
        actions,
        criterion,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
        preference_policy: PreferencePolicy::RequireInvariantBestAction,
    }
}

/// Mean benefit and cost of `A` (10, 4) and `B` (5.5, 1), in the contract's input order.
fn tradeoff_means() -> antecedent::analysis::claim_decision_programs::ContractSource {
    use antecedent_design::decision_eval::{MeanEstimate, MeanSource};
    let mut coordinates = Vec::new();
    for a in 0..2 {
        for (name, units) in [("benefit", "events"), ("cost", "usd")] {
            let mut coordinate = scientific(&format!("do(a={a})"), "mean");
            coordinate.variable_id = name.into();
            coordinate.variable_name = name.into();
            coordinate.units = units.into();
            coordinates.push(coordinate);
        }
    }
    antecedent::analysis::claim_decision_programs::ContractSource::Means(MeanSource {
        coordinates,
        means: vec![10.0, 4.0, 5.5, 1.0],
        estimate: MeanEstimate::Posterior,
        provider_id: "lab".into(),
        snapshot_id: "snap-1".into(),
        causal_contract_id: "checked-contract".into(),
        rng_id: "none:mean_grid".into(),
    })
}

#[test]
fn s4_tradeoff_certified_law_decision_refuses_a_grid_of_means() {
    use antecedent::analysis::preference_decision::{
        PreferenceEvaluationError, PreferenceEvaluationOptions, PreferenceRoute,
        ROUTE_CRITERION_NOT_AFFINE,
    };
    use antecedent::analysis::tradeoff_decision_programs::{
        CompiledTradeoffCertifiedLawDecision, CompiledTradeoffDecision, TerminalError,
        compile_tradeoff_decision,
    };
    use antecedent_design::decision_contract::DecisionCriterion;

    let ctx = ExecutionContext::for_tests(5);
    let options = PreferenceEvaluationOptions::default();

    // Control: the expected utility is affine, so the exact route answers a grid of means.
    let exact = compile_tradeoff_decision(
        tradeoff_contract(DecisionCriterion::PosteriorExpectedUtility),
        None,
        options,
        tradeoff_means(),
        &ctx,
    )
    .expect("the contract compiles");
    let CompiledTradeoffDecision::Exact(program) = exact else {
        panic!("an affine expectation is answered by the exact route");
    };
    let evaluation = program.execute(&ctx).expect("the exact route reads means");
    assert_eq!(evaluation.route(), PreferenceRoute::Exact);

    // A quantile is not affine: the certified route needs the joint draws, and a grid of means
    // has none.
    let certified = compile_tradeoff_decision(
        tradeoff_contract(DecisionCriterion::Quantile { p: 0.5 }),
        None,
        options,
        tradeoff_means(),
        &ctx,
    )
    .expect("the contract compiles");
    let CompiledTradeoffDecision::Certified(program) = certified else {
        panic!("a quantile is answered by the certified route");
    };
    let program: CompiledTradeoffCertifiedLawDecision = program;
    let refused = program.execute(&ctx).expect_err("a grid of means is refused");
    assert!(matches!(
        refused,
        TerminalError::Kernel(PreferenceEvaluationError::JointDrawsRequired { reason })
            if reason == ROUTE_CRITERION_NOT_AFFINE
    ));
}

#[test]
fn s4_tradeoff_structural_decision_refuses_repeated_claim_identities() {
    use antecedent::analysis::claim_decision_programs::SuppliedClaimSet;
    use antecedent::analysis::preference_decision::PreferenceEvaluationOptions;
    use antecedent::analysis::tradeoff_decision_programs::{
        CompiledTradeoffStructures, TerminalError, TradeoffStructuralError,
        compile_tradeoff_structural_decision,
    };
    use antecedent_design::decision_adapters::{AdapterError, ClaimProbability, SuppliedClaim};
    use antecedent_design::decision_contract::{DecisionCriterion, StructuralPolicy};
    use antecedent_design::decision_robustness::AtomSupport;
    use antecedent_design::decision_structural::AtomEvidence;

    let ctx = ExecutionContext::for_tests(5);
    let claim = |id: &str| SuppliedClaim {
        id: id.into(),
        probability: ClaimProbability::Unspecified,
        evidence: AtomEvidence::Unidentified,
        support: AtomSupport::supported(),
    };
    let compile = |ids: &[&str]| -> CompiledTradeoffStructures {
        compile_tradeoff_structural_decision(
            tradeoff_contract(DecisionCriterion::PosteriorExpectedUtility),
            None,
            PreferenceEvaluationOptions::default(),
            SuppliedClaimSet::FiniteScenarios(ids.iter().map(|id| claim(id)).collect()),
            &ctx,
        )
        .expect("the contract compiles")
    };

    // Control: distinct scenario identities adapt under the contract's own policy.
    let adapted = SuppliedClaimSet::FiniteScenarios(vec![claim("s1"), claim("s2")])
        .adapt(StructuralPolicy::ReportOnly)
        .unwrap();
    assert_eq!(adapted.atoms.len(), 2);
    let distinct = compile(&["s1", "s2"]);
    assert!(distinct.execute(&ctx).is_ok(), "distinct scenario identities are decided");

    // Two scenarios under one identity are refused when the program runs.
    let repeated = compile(&["s1", "s1"]);
    let refused = repeated.execute(&ctx).expect_err("a repeated identity is refused");
    assert!(matches!(
        refused,
        TerminalError::Kernel(TradeoffStructuralError::Adapter(AdapterError::InvalidClaims(
            "claim identities are distinct and non-blank"
        )))
    ));
}

// ---------------------------------------------------------------- proposal arrival

/// A repair of a four-variable back-door contract by ranked candidate studies, as the proposal
/// bundle binds them: `cheap` measures (T, Y, Z1) and stays insufficient; `wide` measures
/// (T, Y, Z1, Z2) jointly and repairs the contract.
mod proposal_fixture {
    use super::{Arc, ExecutionContext, VariableId};
    use antecedent_contract::{
        ExternalCapability, ExternalScientificObject, ExternalTrustState, ProviderObjectIdentity,
        QuantityRole, ScientificQuantity, SignalProviderContract,
    };
    use antecedent_core::{CancellationToken, DistributionAvailability};
    use antecedent_design::design_ranking_artifact::{DesignRankingArtifactWire, SealInputs, seal};
    use antecedent_design::evsi::{
        CostToUtilityMap, EvsiCandidate, EvsiRequest, StudyCostSpec, evaluate_evsi,
    };
    use antecedent_design::proposal_receipt::ProposalBundle;
    use antecedent_design::signal::{
        ExternalLaw, ExternalSignal, ExternalSignalBody, SignalLimits, SignalProvider,
        SignalRequest,
    };
    use antecedent_design::{
        AffineUtility, BackdoorRepairFamily, CandidateDesign, DecisionPrior, DecisionProblem,
        DesignCost, DesignRankConfig, DurableStudyCandidate, ExpectedEvidence, RepairFamilyRef,
        RepairLimits, RepairObjective, RepairReportArtifact, SamplingPlan, StudyCostDeclaration,
        StudyKind, UnitRules, repair,
    };
    use antecedent_graph::{Dag, DenseNodeId};

    pub const T: u32 = 0;
    pub const Y: u32 = 1;
    pub const Z1: u32 = 2;
    pub const Z2: u32 = 3;
    pub const SAMPLES: u64 = 200;

    fn v(raw: u32) -> VariableId {
        VariableId::from_raw(raw)
    }

    pub fn vars(raw: &[u32]) -> Arc<[VariableId]> {
        raw.iter().copied().map(v).collect::<Vec<_>>().into()
    }

    pub fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(1)
    }

    fn dag4() -> Dag {
        let mut graph = Dag::with_variables(4);
        for (from, to) in [(Z1, T), (Z1, Y), (Z2, T), (Z2, Y), (T, Y)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        graph
    }

    pub fn backdoor_family() -> BackdoorRepairFamily {
        BackdoorRepairFamily::try_new(dag4(), v(T), v(Y), "pop", [v(T), v(Y)], &[]).unwrap()
    }

    pub fn observation(label: &str, measured: &[u32], units: u64) -> DurableStudyCandidate {
        DurableStudyCandidate {
            label: Arc::from(label),
            kind: StudyKind::Observation,
            population: Arc::from("pop"),
            interventions: vars(&[]),
            measured: vars(measured),
            joint_measurement: true,
            sample_size: SAMPLES,
            recruitment: Arc::from("consecutive recruitment"),
            timing: Arc::from("baseline"),
            unit_rules: UnitRules {
                unit: Arc::from("patient"),
                cluster: None,
                whole_cluster_sampling: false,
            },
            cost: StudyCostDeclaration {
                units,
                unit_label: Arc::from("USD"),
                sample_budget: SAMPLES,
            },
            feasible: true,
            feasibility_notes: Arc::from([]),
            expected_evidence: Arc::from([ExpectedEvidence {
                population: Arc::from("pop"),
                interventions: vars(&[]),
                intervention_values: Arc::from([]),
                conditioned_on: Arc::from([]),
                measured: vars(measured),
                distribution: DistributionAvailability::Joint,
            }]),
            external_provider: None,
        }
    }

    fn quantity(id: &str, functional: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: id.into(),
            variable_name: id.into(),
            role: QuantityRole::Outcome,
            units: "dimensionless".into(),
            population_id: "target".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: functional.into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }

    fn signal_request(candidate: &str, n: u64) -> SignalRequest {
        SignalRequest {
            candidate_id: candidate.into(),
            prior_id: "prior-1".into(),
            state_quantity: quantity("schema:state", "state"),
            observation_quantity: quantity("schema:signal", "state"),
            sample_size: n,
            rng_seed: 3,
            evidence_lineage: vec!["snapshot:a".into()],
            conditional_independence: "iid_given_state".into(),
            limits: SignalLimits::default(),
        }
    }

    fn external(req: &SignalRequest, accuracy: f64) -> Arc<dyn SignalProvider> {
        let object = ExternalScientificObject::Signal(SignalProviderContract {
            identity: ProviderObjectIdentity {
                provider_id: "lab".into(),
                object_id: format!("signal-{}", req.candidate_id),
                version_id: "v1".into(),
                snapshot_id: "snap".into(),
                request_id: req.fingerprint(),
            },
            candidate_id: req.candidate_id.clone(),
            prior_id: req.prior_id.clone(),
            observation: req.observation_quantity.clone(),
            capabilities: vec![ExternalCapability::Sample, ExternalCapability::Update],
        });
        let trust = ExternalTrustState::attest(&object, "lab-qa").unwrap();
        let body = ExternalSignalBody {
            sample_size: req.sample_size,
            state_quantity: req.state_quantity.clone(),
            observation_quantity: req.observation_quantity.clone(),
            law: ExternalLaw::Posterior {
                states: vec![0.0, 1.0],
                statistics: vec![0.0, 1.0],
                predictive: vec![0.5, 0.5],
                posterior: vec![vec![accuracy, 1.0 - accuracy], vec![1.0 - accuracy, accuracy]],
            },
        };
        Arc::new(ExternalSignal::new(object, trust, body).unwrap())
    }

    fn ranked(study: &DurableStudyCandidate, accuracy: f64) -> EvsiCandidate {
        let id = study.semantic_id().to_string();
        let req = signal_request(&id, study.sample_size);
        EvsiCandidate {
            semantic_id: id,
            design: CandidateDesign::IncreaseSamplingRate(SamplingPlan {
                additional_samples: study.sample_size,
                cost: DesignCost::zero(),
                tag: 0,
            }),
            signal_request: req.clone(),
            provider: external(&req, accuracy),
            cost: StudyCostSpec {
                amount: f64::from(u32::try_from(study.cost.units).unwrap()),
                unit: study.cost.unit_label.to_string(),
            },
            reused_observation_ids: vec!["obs-future".into()],
        }
    }

    fn seal_ranking(candidates: Vec<EvsiCandidate>) -> DesignRankingArtifactWire {
        let utility = AffineUtility::new(vec![1.0, 0.0], vec![-1.0, 1.0]).unwrap();
        let problem: DecisionProblem<usize, f64> =
            DecisionProblem::new(vec![0, 1], Arc::new(utility), vec![]);
        let prior = DecisionPrior::Draws(vec![0.0, 1.0]);
        let req = EvsiRequest {
            decision_contract_identity: "contract-1".into(),
            utility_unit: "utility".into(),
            action_ids: vec!["guess0".into(), "guess1".into()],
            candidates,
            cost_map: Some(CostToUtilityMap {
                cost_unit: "USD".into(),
                utility_unit: "utility".into(),
                utility_per_cost: 0.01,
            }),
            require_net_value: false,
            prior_observation_ids: vec!["obs-prior".into()],
            rank_config: DesignRankConfig {
                min_batches: 4,
                max_batches: 4,
                batch_size: 4,
                rank_uncertainty_threshold: 0.0,
            },
            rng_seed: 5,
            mc_error_tolerance: 1e-3,
            tie_tolerance: 1e-12,
            max_candidates: 16,
        };
        let report = evaluate_evsi(&problem, &prior, &req, &CancellationToken::new()).unwrap();
        seal(&SealInputs {
            problem: &problem,
            prior: &prior,
            request: &req,
            report: &report,
            source_digests: &["digest-b".to_owned(), "digest-a".to_owned()],
        })
        .unwrap()
    }

    pub struct Backdoor {
        pub family: BackdoorRepairFamily,
        pub cheap: DurableStudyCandidate,
        pub wide: DurableStudyCandidate,
        pub bundle: ProposalBundle,
    }

    pub fn backdoor() -> Backdoor {
        let family = backdoor_family();
        let cheap = observation("cheap", &[T, Y, Z1], 5);
        let wide = observation("wide", &[T, Y, Z1, Z2], 20);
        let candidates = [cheap.clone(), wide.clone()];
        let report = repair(
            &family,
            &candidates,
            RepairObjective::MinimizeCost,
            RepairLimits::default(),
            &ctx(),
        )
        .unwrap();
        let repair_artifact =
            RepairReportArtifact::build(RepairFamilyRef::Backdoor(&family), &candidates, &report)
                .unwrap();
        let ranking = seal_ranking(vec![ranked(&cheap, 0.625), ranked(&wide, 0.75)]);
        let bundle = ProposalBundle::build(&repair_artifact, &ranking).unwrap();
        Backdoor { family, cheap, wide, bundle }
    }
}

#[test]
fn s4_proposal_arrival_refuses_evidence_that_does_not_match_the_receipt() {
    use antecedent::design::proposal_receipt::{
        Arrival, ArrivalVerdict, ArrivedEvidence, ObservedLaw,
    };
    use antecedent_design::RepairFamilyRef;
    use proposal_fixture::{SAMPLES, T, Y, Z1, Z2, backdoor, ctx, vars};

    let fx = backdoor();
    let wide_id = fx.wide.semantic_id().to_string();
    let cheap_id = fx.cheap.semantic_id().to_string();
    let receipt = fx.bundle.proposal(&wide_id).expect("the bundle holds the wide study");
    let other = fx.bundle.proposal(&cheap_id).expect("the bundle holds the cheap study");
    let family = RepairFamilyRef::Backdoor(&fx.family);
    let arrival = |snapshot: &str, sample_size: u64| Arrival {
        snapshot_id: snapshot.into(),
        sample_size,
        evidence: ArrivedEvidence::ObservedLaw(ObservedLaw {
            population: Arc::from("pop"),
            measured: vars(&[T, Y, Z1, Z2]).to_vec(),
            joint: true,
        }),
    };
    let reasons = antecedent_core::reason_details::proposal_receipt::ARRIVAL_SAMPLE_MISMATCH;

    // Control: the exact proposed law, delivered in the proposed sample, is verified by the
    // family's back-door checker.
    let verdict = antecedent::design::proposal_receipt::on_arrival(
        receipt,
        family,
        &fx.wide,
        &arrival("snapshot:delivered", SAMPLES),
        &ctx(),
    )
    .unwrap();
    assert!(matches!(
        verdict,
        ArrivalVerdict::Verified { ref checker, exact: true, ref snapshot_id, .. }
            if checker == "backdoor.adjustment" && snapshot_id == "snapshot:delivered"
    ));

    // A sample size other than the proposed one, a blank snapshot identity and an empty catalog
    // delta are each refused with their own detail.
    let run = |arrival: &Arrival| {
        antecedent::design::proposal_receipt::on_arrival(receipt, family, &fx.wide, arrival, &ctx())
            .unwrap_err()
    };
    assert_eq!(run(&arrival("snapshot:delivered", SAMPLES - 1)).detail, reasons);
    assert_eq!(
        run(&arrival("  ", SAMPLES)).detail,
        antecedent_core::reason_details::proposal_receipt::ARRIVAL_INVALID
    );
    let empty = Arrival {
        snapshot_id: "snapshot:none".into(),
        sample_size: SAMPLES,
        evidence: ArrivedEvidence::CatalogDelta(vec![]),
    };
    assert_eq!(
        run(&empty).detail,
        antecedent_core::reason_details::proposal_receipt::ARRIVAL_EMPTY
    );

    // A receipt answers only the candidate it was issued for.
    let mismatch = antecedent_core::reason_details::proposal_receipt::CANDIDATE_MISMATCH;
    let delivered = arrival("snapshot:delivered", SAMPLES);
    let wrong_candidate = antecedent::design::proposal_receipt::on_arrival(
        receipt,
        family,
        &fx.cheap,
        &delivered,
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(wrong_candidate.detail, mismatch);
    let wrong_receipt = antecedent::design::proposal_receipt::on_arrival(
        other,
        family,
        &fx.wide,
        &delivered,
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(wrong_receipt.detail, mismatch);
}

#[test]
fn s4_dependent_policy_refuses_a_network_that_leaves_its_cluster() {
    use antecedent::analysis::dependent_policy::{
        Dependence, Exposure, Neighborhood, Policy, Request, Resampling, ResponseModel, evaluate,
    };
    let quantity = antecedent_contract::ScientificQuantity {
        variable_id: "all".into(),
        variable_name: "all".into(),
        role: antecedent_contract::QuantityRole::Outcome,
        units: "u".into(),
        population_id: "p".into(),
        regime_id: "policy".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    // Four clusters of two units; each cluster treats its first unit in the first two clusters.
    let request = |neighborhood: Neighborhood| Request {
        population: "p".into(),
        outcome_units: "u".into(),
        outcome: vec![1.0, 2.0, 1.5, 2.5, 1.0, 2.0, 1.5, 2.5],
        treatment: vec![true, false, true, false, true, false, true, false],
        clusters: Some(vec![0, 0, 1, 1, 2, 2, 3, 3]),
        neighborhood: Some(neighborhood),
        exposure: Exposure::NeighborCount,
        dependence: Dependence::NetworkDependent,
        response_model: ResponseModel::ExposureCells,
        ignorability_assumption: "declared".into(),
        resampling: Resampling::Cluster,
        min_cell_units: 1,
        resamples: 20,
        seed: 1,
        policies: vec![Policy {
            id: "all".into(),
            treatment_probability: vec![0.0; 8],
            quantity: antecedent_io::quantity_wire::ScientificQuantityWire::from(&quantity),
        }],
    };
    let ctx = ExecutionContext::for_tests(0);
    // Control: the same declaration inside the clusters is evaluated.
    evaluate(&request(Neighborhood::Edges(vec![[0, 1], [1, 0]])), &ctx)
        .expect("a within-cluster edge list is accepted");
    let refused = evaluate(&request(Neighborhood::Edges(vec![[0, 1], [1, 2]])), &ctx)
        .err()
        .expect("an edge that leaves its cluster must refuse");
    assert_eq!(refused.code(), "dependent_policy.edge_crosses_clusters");
}

/// A valid dependent-policy receipt with its bytes, retained identity and structure identity.
fn dependent_policy_receipt_fixture() -> (Vec<u8>, String) {
    use antecedent::analysis::dependent_policy::{
        DecisionReceipt, Dependence, Exposure, Neighborhood, Policy, Request, Resampling,
        ResponseModel,
    };
    use antecedent_design::decision_contract::{
        ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
        UtilityExpr,
    };
    let quantity = antecedent_contract::ScientificQuantity {
        variable_id: "all".into(),
        variable_name: "all".into(),
        role: antecedent_contract::QuantityRole::Outcome,
        units: "u".into(),
        population_id: "p".into(),
        regime_id: "policy".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let observed = antecedent_contract::ScientificQuantity {
        variable_id: "observed".into(),
        variable_name: "observed".into(),
        ..quantity.clone()
    };
    let request = Request {
        population: "p".into(),
        outcome_units: "u".into(),
        outcome: vec![1.0, 2.0, 1.5, 2.5, 1.0, 2.0, 1.5, 2.5],
        treatment: vec![true, false, true, false, true, false, true, false],
        clusters: Some(vec![0, 0, 1, 1, 2, 2, 3, 3]),
        neighborhood: Some(Neighborhood::Edges(vec![[0, 1], [1, 0]])),
        exposure: Exposure::NeighborCount,
        dependence: Dependence::NetworkDependent,
        response_model: ResponseModel::ExposureCells,
        ignorability_assumption: "declared".into(),
        resampling: Resampling::Cluster,
        min_cell_units: 1,
        resamples: 20,
        seed: 1,
        policies: vec![
            Policy {
                id: "all".into(),
                treatment_probability: vec![0.0; 8],
                quantity: antecedent_io::quantity_wire::ScientificQuantityWire::from(&quantity),
            },
            Policy {
                id: "observed".into(),
                treatment_probability: vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                quantity: antecedent_io::quantity_wire::ScientificQuantityWire::from(&observed),
            },
        ],
    };
    // A decision compares at least two actions: the second policy treats the units the rows treat.
    let contract = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "all".into(),
                kind: ActionKind::External,
                inputs: vec![quantity],
                utility: UtilityExpr::Input(0),
            },
            DecisionAction {
                id: "observed".into(),
                kind: ActionKind::External,
                inputs: vec![observed],
                utility: UtilityExpr::Input(0),
            },
        ],
        utility_units: "u".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "p".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::Maximin,
    };
    let ctx = ExecutionContext::for_tests(0);
    let (receipt, _, _) =
        DecisionReceipt::produce(request, contract, &ctx).expect("a supported receipt");
    (receipt.to_bytes().expect("receipt bytes"), receipt.structure_identity().to_owned())
}

#[test]
fn s4_dependent_policy_receipt_refuses_altered_and_mismatched_bytes() {
    use antecedent::analysis::dependent_policy::DecisionReceipt;
    let ctx = ExecutionContext::for_tests(0);
    let (bytes, structure) = dependent_policy_receipt_fixture();
    let retained = antecedent_io::RetainedArtifactIdentity::of_bytes(&bytes);
    DecisionReceipt::consume_expecting(&bytes, &retained, Some(&structure), &ctx)
        .expect("the untouched receipt replays");
    // A flipped byte no longer matches the independently retained identity.
    let mut flipped = bytes.clone();
    let middle = flipped.len() / 2;
    flipped[middle] ^= 0x01;
    assert!(DecisionReceipt::consume_expecting(&flipped, &retained, None, &ctx).is_err());
    // A different retained identity refuses the genuine bytes.
    let other = antecedent_io::RetainedArtifactIdentity::of_bytes(b"another artifact");
    assert!(DecisionReceipt::consume_expecting(&bytes, &other, None, &ctx).is_err());
    // A declaration that changed since the structure was retained.
    assert!(DecisionReceipt::consume_expecting(&bytes, &retained, Some("other"), &ctx).is_err());
    // Truncated bytes, even with their own retained identity, do not decode.
    let truncated = &bytes[..bytes.len() / 2];
    let truncated_identity = antecedent_io::RetainedArtifactIdentity::of_bytes(truncated);
    assert!(
        DecisionReceipt::consume_expecting(truncated, &truncated_identity, None, &ctx).is_err()
    );
}

#[test]
fn s4_dependent_policy_refuses_a_cluster_larger_than_the_neighbour_bound() {
    use antecedent::analysis::dependent_policy::{
        Dependence, Exposure, Neighborhood, Policy, Request, Resampling, ResponseModel, evaluate,
    };
    let quantity = antecedent_contract::ScientificQuantity {
        variable_id: "all".into(),
        variable_name: "all".into(),
        role: antecedent_contract::QuantityRole::Outcome,
        units: "u".into(),
        population_id: "p".into(),
        regime_id: "policy".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    // One cluster far past the neighbour bound and a second tiny one: refused before any
    // neighbour list is built.
    let big = 300_usize;
    let n = big + 2;
    let request = Request {
        population: "p".into(),
        outcome_units: "u".into(),
        outcome: vec![1.0; n],
        treatment: (0..n).map(|i| i % 2 == 0).collect(),
        clusters: Some((0..n).map(|i| u32::from(i >= big)).collect()),
        neighborhood: Some(Neighborhood::WithinCluster),
        exposure: Exposure::NeighborCount,
        dependence: Dependence::NetworkDependent,
        response_model: ResponseModel::ExposureCells,
        ignorability_assumption: "declared".into(),
        resampling: Resampling::Cluster,
        min_cell_units: 1,
        resamples: 20,
        seed: 1,
        policies: vec![Policy {
            id: "all".into(),
            treatment_probability: vec![0.5; n],
            quantity: antecedent_io::quantity_wire::ScientificQuantityWire::from(&quantity),
        }],
    };
    // The neighbour entries the declaration implies are charged to the execution's work ceiling.
    let bounded = ExecutionContext::for_tests(0).with_composition_work_limit(1_000);
    let refused =
        evaluate(&request, &bounded).err().expect("a cluster past the neighbour bound must refuse");
    assert_eq!(refused.code(), "dependent_policy.invalid_declaration");
}
