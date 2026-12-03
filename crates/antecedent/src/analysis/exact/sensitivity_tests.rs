// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{ExactPreparedState, PreparedStudy, StudyBuilder};
use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, RegimeBinding, RegimeId, RegimeKind, SamplingDesign,
    TargetSampling, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment, LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    CatalogTransportResult, ClassicalTransportQuery, SidLimits, identify_catalog_transport,
};
use antecedent_validate::{
    FixedGraphMechanismSensitivitySpec, SourceOutcomeKernelRow, SourceParentLawRow,
    TargetParentLawRow,
};
use std::sync::Arc;

#[allow(clippy::too_many_lines, reason = "a table-driven case list or fixture-heavy check")]
fn fixture(
    dependent_parent: bool,
    threshold: f64,
) -> (PreparedStudy<ExactPreparedState>, FixedGraphMechanismSensitivitySpec) {
    let v = VariableId::from_raw;
    let x = v(1);
    let y = v(if dependent_parent { 3 } else { 2 });
    let other_parents = if dependent_parent { vec![v(0), v(2)] } else { vec![v(0)] };
    let coordinate =
        |variable| VariableCoordinate { variable, domain: VariableDomain::Binary, unit: None };
    let source = Environment::try_new(
        "source",
        (0..=y.raw()).map(|i| coordinate(v(i))).collect::<Vec<_>>(),
        [x],
    )
    .unwrap();
    let target = Environment::try_new(
        "target",
        other_parents.iter().copied().map(coordinate).collect::<Vec<_>>(),
        [],
    )
    .unwrap();
    let source_id = RegimeId::from_raw(1);
    let target_id = RegimeId::from_raw(2);
    let mut source_variables = other_parents.clone();
    source_variables.push(y);
    let source_regime = EvidenceRegime::try_new(
        source_id,
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [x],
        [],
        source_variables.clone(),
        "source",
        DistributionAvailability::Joint,
    )
    .unwrap();
    let target_regime = EvidenceRegime::try_new(
        target_id,
        RegimeKind::Observational,
        EvidenceKind::Available,
        [],
        [],
        other_parents.clone(),
        "target",
        DistributionAvailability::Joint,
    )
    .unwrap();
    let binding = |regime, snapshot: &str| RegimeBinding {
        dataset_identity: None,
        regime,
        snapshot_identity: Arc::from(snapshot),
        schema_names: Arc::from([]),
        sampling: SamplingDesign::Independent,
        weights: None,
        dependence: DependenceGroup::UnknownDependence,
    };
    let catalog = EvidenceCatalog::try_new(
        [source, target],
        [source_regime, target_regime],
        [binding(source_id, "source-snapshot"), binding(target_id, "target-snapshot")],
        Some(TargetSampling::RepresentativeSample),
    )
    .unwrap();
    let mut graph = Admg::with_variables(y.raw() + 1);
    let dense = DenseNodeId::from_raw;
    for (from, to) in [(0, 1), (0, y.raw()), (1, y.raw())] {
        graph.insert_directed(dense(from), dense(to)).unwrap();
    }
    if dependent_parent {
        graph.insert_directed(dense(0), dense(2)).unwrap();
        graph.insert_directed(dense(2), dense(3)).unwrap();
    }
    let diagram = SelectionDiagram::try_new(graph, [x]).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([y]),
        treatments: Arc::from([x]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ctx = ExecutionContext::for_tests(1);
    let CatalogTransportResult::Identified(functional) =
        identify_catalog_transport(&diagram, &query, &catalog, SidLimits::default(), &ctx).unwrap()
    else {
        panic!("source intervention identifies the target response")
    };

    let target_mass: &[f64] =
        if dependent_parent { &[0.6, 0.15, 0.05, 0.2] } else { &[0.75, 0.25] };
    let success: &[f64] = if dependent_parent {
        &[0.1, 0.2, 0.3, 0.6, 0.15, 0.25, 0.4, 0.7]
    } else {
        &[0.2, 0.8, 0.3, 0.7]
    };
    let mut source_kernel = Vec::new();
    let mut source_parent_law = Vec::new();
    let mut target_parent_law = Vec::new();
    let mut laws = Vec::new();
    let axis =
        |variable| DiscreteAxis { variable, values: Arc::from([Value::Int64(0), Value::Int64(1)]) };
    for treatment in 0..2 {
        let mut joint = Vec::new();
        for (stratum, &mass) in target_mass.iter().enumerate() {
            let mut parents =
                if dependent_parent { vec![stratum / 2, stratum % 2] } else { vec![stratum] };
            if treatment == 0 {
                source_parent_law
                    .push(SourceParentLawRow { parent_levels: parents.clone(), probability: mass });
            }
            target_parent_law.push(TargetParentLawRow {
                treatment_level: treatment,
                parent_levels: parents.clone(),
                probability: mass,
            });
            let index = if dependent_parent {
                4 * (stratum / 2) + 2 * treatment + stratum % 2
            } else {
                2 * stratum + treatment
            };
            let p = success[index];
            parents.insert(1, treatment);
            source_kernel.push(SourceOutcomeKernelRow {
                parent_levels: parents,
                outcome_probabilities: vec![1.0 - p, p],
            });
            joint.extend([mass * (1.0 - p), mass * p]);
        }
        laws.push(
            ExactDiscreteLaw::try_new(
                "source",
                source_id,
                [InterventionAssignment::concrete(
                    x,
                    Value::Int64(i64::try_from(treatment).unwrap()),
                )],
                source_variables.iter().copied().map(axis).collect::<Vec<_>>(),
                joint,
                "source-snapshot",
                LawTolerance::default(),
            )
            .unwrap(),
        );
    }
    laws.push(
        ExactDiscreteLaw::try_new(
            "target",
            target_id,
            [],
            other_parents.iter().copied().map(axis).collect::<Vec<_>>(),
            target_mass,
            "target-snapshot",
            LawTolerance::default(),
        )
        .unwrap(),
    );
    let data = ExactTransportData::try_new(laws, 1024).unwrap();
    let plan = StudyBuilder::exact_transport(
        diagram,
        *functional,
        data,
        Assignment::from_pairs([(x, Value::Int64(1))]),
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .unwrap();
    let spec = FixedGraphMechanismSensitivitySpec {
        outcome_values: vec![0.0, 1.0],
        parent_cardinalities: vec![2; other_parents.len() + 1],
        treatment_levels: [0, 1],
        max_fraction: 0.2,
        decision_threshold: Some(threshold),
        source_kernel_regime: source_id,
        source_kernel_snapshot: "source-snapshot".into(),
        target_parent_regime: target_id,
        target_parent_snapshot: "target-snapshot".into(),
        source_kernel,
        source_parent_law,
        target_parent_law,
    };
    (plan, spec)
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-12, "{actual} vs {expected}");
}

#[test]
#[ignore = "verification assertion"]
fn shared_outcome_kernel_matches_the_finite_contamination_extrema() {
    crate::evidence_unit!("capability", "design_based.fixed_graph_outcome_kernel_sensitivity");
    let (plan, spec) = fixture(false, 0.3);
    let range =
        plan.mechanism_sensitivity(&spec, &ExecutionContext::for_tests(1)).unwrap().response;
    close(range.baseline, 0.55);
    close(range.minimum, 0.24);
    close(range.maximum, 0.64);
    close(range.tipping_fraction.unwrap(), 0.25 / 1.55);
}

#[test]
#[ignore = "verification assertion"]
fn treatment_level_kernel_keeps_the_control_arm_fixed() {
    crate::evidence_unit!(
        "capability",
        "design_based.fixed_graph_treatment_level_kernel_sensitivity"
    );
    let (plan, spec) = fixture(false, 0.5);
    let range = plan
        .mechanism_sensitivity_at_treatment_level(&spec, 1, &ExecutionContext::for_tests(1))
        .unwrap()
        .response;
    close(range.baseline, 0.55);
    close(range.minimum, 0.395);
    close(range.maximum, 0.595);
    close(range.tipping_fraction.unwrap(), 0.05 / 0.775);
}

#[test]
#[ignore = "verification assertion"]
fn root_mechanism_changes_only_the_target_marginal() {
    crate::evidence_unit!("capability", "design_based.fixed_graph_root_mechanism_sensitivity");
    let (plan, spec) = fixture(false, 0.53);
    let range = plan
        .mechanism_sensitivity_root_mechanism(
            &spec,
            VariableId::from_raw(0),
            &ExecutionContext::for_tests(1),
        )
        .unwrap();
    close(range.baseline, 0.55);
    close(range.minimum, 0.52);
    close(range.maximum, 0.56);
    close(range.tipping_fraction.unwrap(), 0.02 / 0.15);
}

#[test]
#[ignore = "verification assertion"]
fn conditional_mechanism_perturbs_the_nonroot_factor_by_parent_stratum() {
    crate::evidence_unit!(
        "capability",
        "design_based.fixed_graph_conditional_mechanism_sensitivity"
    );
    let (plan, spec) = fixture(true, 0.27);
    let range = plan
        .mechanism_sensitivity_conditional_mechanism(
            &spec,
            VariableId::from_raw(2),
            &ExecutionContext::for_tests(1),
        )
        .unwrap();
    close(range.baseline, 0.2825);
    close(range.minimum, 0.2685);
    close(range.maximum, 0.3085);
    close(range.tipping_fraction.unwrap(), 0.0125 / 0.07);
}
