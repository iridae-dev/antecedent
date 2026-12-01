//! Engineering tests of the surface `transport_obstruction_agreement.rs` covers. `transport_obstruction_agreement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

mod transport_fixture;

use std::sync::Arc;

use antecedent_core::{
    CounterfactualEvent, CounterfactualEventQuery, DistributionAvailability, Environment,
    EvidenceCatalog, EvidenceKind, EvidenceRegime, ExecutionContext, ExogenousCoupling,
    InterventionAssignment, RegimeBinding, RegimeId, RegimeKind, VariableId, WorldId, WorldSpec,
};
use antecedent_identify::{
    COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS, CounterfactualTransportDecision,
    CounterfactualTransportProblem, CounterfactualTransportQuery, CounterfactualTransportSource,
    identify_counterfactual_transport,
};
use antecedent_model::compose::{
    ComposedLinearGaussian, ComposedModelSpec, CompositionError, PosteriorDependence,
    SelectionDiagramDeclaration, SelectionNodeDeclaration,
};
use antecedent_model::mechanism_transport::{
    DETAIL_SELECTION_INTO_LATENT, DETAIL_SELECTION_INTO_MECHANISM, MechanismTransportRequest,
    selection_targets, transport_linear_gaussian,
};
use transport_fixture::{
    SOURCE, Selection, TARGET, VARIABLES, diagram, edges, outcome_invariance, source_x, source_y,
    target_context, target_x, variable_id,
};

fn v(id: u32) -> VariableId {
    VariableId::from_raw(id)
}

fn regime(id: u32, population: &str, interventions: &[u32], measured: &[u32]) -> EvidenceRegime {
    let kind =
        if interventions.is_empty() { RegimeKind::Observational } else { RegimeKind::Experimental };
    EvidenceRegime::try_new(
        RegimeId::from_raw(id),
        kind,
        EvidenceKind::Available,
        interventions.iter().map(|&i| v(i)).collect::<Vec<_>>(),
        Vec::<InterventionAssignment>::new(),
        measured.iter().map(|&i| v(i)).collect::<Vec<_>>(),
        population,
        DistributionAvailability::Joint,
    )
    .unwrap()
}

/// The finite derivation's decision for `E[y | do(x = 1)]` in the target, from
/// the target observational law, a source experiment on `x` and the source
/// observational law, under the same selection diagram as the composition.
fn finite_decision(selection: Selection) -> CounterfactualTransportDecision {
    let x = variable_id("x");
    let y = variable_id("y");
    let problem = CounterfactualTransportProblem::new(
        &VARIABLES.iter().map(|(_, id)| (v(*id), vec![0.0, 1.0])).collect::<Vec<_>>(),
        &[(v(x), v(y))],
        &[(v(x), v(y))],
    )
    .unwrap();
    let catalog = EvidenceCatalog::try_new(
        Vec::<Environment>::new(),
        vec![
            regime(0, TARGET, &[], &[x, y]),
            regime(1, SOURCE, &[x], &[y]),
            regime(2, SOURCE, &[], &[x, y]),
        ],
        Vec::<RegimeBinding>::new(),
        None,
    )
    .unwrap();
    // The same diagram drives the finite side's selection targets.
    let selection_ids: Vec<VariableId> =
        selection_targets(&diagram(selection)).iter().map(|name| v(variable_id(name))).collect();
    let event = CounterfactualEventQuery::new(
        vec![WorldSpec::new([(v(x), 1.0)], []).unwrap()],
        ExogenousCoupling::SharedLatentExogenous,
        [CounterfactualEvent::new(WorldId::new(0), v(y), 1.0).unwrap()],
        [],
    )
    .unwrap();
    let query = CounterfactualTransportQuery {
        event,
        target: Arc::from(TARGET),
        sources: vec![CounterfactualTransportSource {
            population: Arc::from(SOURCE),
            selection_targets: selection_ids.into(),
            controllable: vec![v(x)].into(),
        }]
        .into(),
    };
    let ctx = ExecutionContext::for_tests(1);
    identify_counterfactual_transport(
        &problem,
        &query,
        &catalog,
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
        &ctx,
    )
    .unwrap()
}

fn composition_request(selection: Selection) -> MechanismTransportRequest {
    MechanismTransportRequest {
        target: target_context(),
        diagram: diagram(selection),
        source_mechanisms: vec![source_x(), source_y()],
        // The treatment mechanism is refitted in the target in both
        // configurations: the finite derivation reads the target law of x.
        target_mechanisms: vec![target_x()],
        edges: edges(),
        invariances: vec![outcome_invariance()],
        dependence: PosteriorDependence::Unknown,
    }
}

#[test]
fn a_selection_arrow_into_the_treatment_only_carries_the_mechanism_and_identifies_the_effect() {
    let selection = Selection::TreatmentSelected;

    let carried = transport_linear_gaussian(&composition_request(selection)).unwrap();
    assert_eq!(carried.transported_variables(), vec!["y"]);

    let decision = finite_decision(selection);
    assert!(decision.derivation().is_some(), "{decision:?}");
}

#[test]
fn both_views_depend_on_the_diagram_alone_not_on_the_label_of_the_selected_variable() {
    // Swapping which variable carries the selection node swaps both verdicts
    // together; there is no configuration on which they disagree.
    for selection in Selection::ALL {
        let composition_refuses =
            transport_linear_gaussian(&composition_request(selection)).is_err();
        let finite_obstructed = matches!(
            finite_decision(selection),
            CounterfactualTransportDecision::ProvenNonTransportable(_)
        );
        assert_eq!(composition_refuses, finite_obstructed, "{selection:?}");
    }
}

fn compile_spec(selection_diagram: SelectionDiagramDeclaration) -> ComposedModelSpec {
    ComposedModelSpec {
        target: target_context(),
        mechanisms: vec![target_x(), source_y()],
        edges: edges(),
        invariances: vec![outcome_invariance()],
        selection_diagrams: vec![selection_diagram],
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: false,
    }
}

fn details(error: &CompositionError) -> Vec<&'static str> {
    error.findings().iter().map(|f| f.detail).collect()
}

fn diagram_into(variable: &str) -> SelectionDiagramDeclaration {
    SelectionDiagramDeclaration {
        source_population: SOURCE.into(),
        target_population: TARGET.into(),
        selection_nodes: vec![SelectionNodeDeclaration {
            name: "S".into(),
            points_into: vec![variable.into()],
        }],
    }
}

#[test]
fn the_compile_entry_point_agrees_with_the_transport_entry_point_and_the_finite_obstruction() {
    for selection in Selection::ALL {
        let compiled = ComposedLinearGaussian::compile(&compile_spec(diagram(selection)));
        let transported = transport_linear_gaussian(&composition_request(selection));
        let obstructed = matches!(
            finite_decision(selection),
            CounterfactualTransportDecision::ProvenNonTransportable(_)
        );
        assert_eq!(compiled.is_err(), obstructed, "compile {selection:?}");
        assert_eq!(transported.is_err(), obstructed, "transport {selection:?}");
        if let (Err(a), Err(b)) = (&compiled, &transported) {
            assert_eq!(details(a), vec![DETAIL_SELECTION_INTO_MECHANISM], "{selection:?}");
            assert_eq!(details(a), details(b), "{selection:?}");
        }
    }
}

#[test]
fn a_selection_arrow_into_the_shared_latent_is_refused_by_both_entry_points() {
    // The finite problem cannot express a selection node into a latent cause,
    // so the oracle here is the stated rule: the latent's law differs in the
    // target, and the mechanism that loads on it cannot be carried.
    let latent = diagram_into("u");
    let compiled = ComposedLinearGaussian::compile(&compile_spec(latent.clone())).unwrap_err();
    assert_eq!(details(&compiled), vec![DETAIL_SELECTION_INTO_LATENT]);
    assert_eq!(compiled.findings()[0].subject, "u:y");

    let mut request = composition_request(Selection::TreatmentSelected);
    request.diagram = latent;
    let transported = transport_linear_gaussian(&request).unwrap_err();
    assert_eq!(details(&transported), vec![DETAIL_SELECTION_INTO_LATENT]);
}

#[test]
fn a_diagram_with_no_selection_node_carries_and_two_nodes_into_different_variables_refuse() {
    // Vacuous diagram: nothing selected, the declared invariance covers the latent.
    let mut vacuous = diagram(Selection::TreatmentSelected);
    vacuous.selection_nodes.clear();
    assert!(ComposedLinearGaussian::compile(&compile_spec(vacuous)).is_ok());

    // Nodes into both x and y: x is refitted natively, y cannot be carried.
    let mut both = diagram(Selection::TreatmentSelected);
    both.selection_nodes
        .push(SelectionNodeDeclaration { name: "S2".into(), points_into: vec!["y".into()] });
    let err = ComposedLinearGaussian::compile(&compile_spec(both)).unwrap_err();
    assert_eq!(details(&err), vec![DETAIL_SELECTION_INTO_MECHANISM]);
    assert_eq!(err.findings()[0].subject, "y");
}

#[test]
fn the_two_refusals_carry_the_documented_reason_codes() {
    let selection = Selection::OutcomeSelected;
    let refusal = transport_linear_gaussian(&composition_request(selection)).unwrap_err();
    assert_eq!(refusal.findings()[0].kind.reason_code(), "quantity_semantics_mismatch");
    assert_eq!(
        finite_decision(selection).reason_code(),
        Some("transport_proven_non_transportable")
    );
}
