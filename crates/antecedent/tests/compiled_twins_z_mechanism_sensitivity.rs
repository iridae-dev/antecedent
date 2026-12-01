//! The compiled outcome-kernel contamination range of a checked z-transport formula against the
//! direct kernel call, the joint route with only the kernel factor, and the closed form.
//!
//! `compile_z_transport_mechanism_sensitivity` calls `z_transport_mechanism_sensitivity` on the
//! same diagram, functional and data, so the twin asserts equality of the whole result and the
//! bits of the baseline, the range and the tipping fraction. The joint route with only the outcome
//! kernel factor is bit-equal to the one-factor route (the record's existing fixture); here the
//! compiled one-factor program is compared with it too. The closed form: with the outcome kernel of
//! every `(w, x)` stratum contaminated up to `eps`, the contrast
//! `psi = sum_w P(w) [m(w, 1) - m(w, 0)]` of a 0/1 outcome ranges over
//! `[(1 - eps) psi - eps, (1 - eps) psi + eps]`, and the upper end reaches a threshold `t` at
//! `eps = (t - psi) / (1 - psi)`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::float_cmp, reason = "the bits are compared exactly")]

use std::sync::Arc;

use antecedent::analysis::z_transport_sensitivity_program::{
    TerminalError, compile_z_transport_mechanism_sensitivity,
};
use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, InterventionAssignment, RegimeBinding, RegimeId, RegimeKind,
    SamplingDesign, SemanticDigest, TargetSampling, Value, VariableCoordinate, VariableDomain,
    VariableId,
};
use antecedent_expr::{
    DiscreteAxis, ExactDiscreteLaw, ExactTransportData, InterventionAssignment as LawIntervention,
    LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    BoundZTransportFunctional, CatalogTransportResult, ClassicalTransportQuery, SidLimits,
    ZTransportQuery, ZTransportResult, bind_z_transport_catalog, identify_catalog_transport,
    identify_z_transport,
};
use antecedent_validate::{
    FixedGraphMechanismSensitivitySpec, JointDeviationSpec, JointFactor, JointFactorBound,
    SourceOutcomeKernelRow, SourceParentLawRow, TargetParentLawRow,
    z_transport_joint_mechanism_sensitivity, z_transport_mechanism_sensitivity,
};

const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn diagram() -> SelectionDiagram {
    let mut graph = Admg::with_variables(4);
    for (from, to) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    for (a, b) in [(0, 3), (1, 3), (1, 2)] {
        graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap()
}

fn query() -> ZTransportQuery {
    ZTransportQuery {
        outcomes: Arc::from([Y]),
        treatments: Arc::from([X]),
        controllable: Arc::from([Z]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: Z,
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    }
}

fn catalog() -> EvidenceCatalog {
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [Z],
        [InterventionAssignment { variable: Z, value: Value::Bool(false) }],
        [W, X, Y],
        "source",
        DistributionAvailability::Joint,
    )
    .unwrap();
    EvidenceCatalog::try_new(
        [Environment::try_new(
            "source",
            [W, Z, X, Y]
                .into_iter()
                .map(|variable| VariableCoordinate {
                    variable,
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>(),
            [],
        )
        .unwrap()],
        [regime],
        [RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from("snapshot-0"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        None,
    )
    .unwrap()
}

/// `P(Y = 1 | w, x)` of the source law, `shift` added at `(w, x) = (0, 1)`.
fn outcome_mean(w: bool, x: bool, shift: f64) -> f64 {
    match (w, x) {
        (false, false) => 0.2,
        (false, true) => 0.5 + shift,
        (true, false) => 0.3,
        (true, true) => 0.8,
    }
}

const P_W1: f64 = 0.35;

/// `P(W) P(X | W) P(Y | W, X)` under `do(Z = 0)`, W-major, last axis fastest.
fn data(shift: f64) -> ExactTransportData {
    let mut probabilities = Vec::with_capacity(8);
    for w in [false, true] {
        for x in [false, true] {
            for y in [false, true] {
                let p_w = if w { P_W1 } else { 1.0 - P_W1 };
                let p_x = if x { 0.4 } else { 0.6 };
                let p_y1 = outcome_mean(w, x, shift);
                probabilities.push(p_w * p_x * if y { p_y1 } else { 1.0 - p_y1 });
            }
        }
    }
    let binary = |variable| DiscreteAxis {
        variable,
        values: Arc::from([Value::Bool(false), Value::Bool(true)]),
    };
    let law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [binary(W), binary(X), binary(Y)],
        probabilities,
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap();
    ExactTransportData::try_new([law], 64).unwrap()
}

fn functional() -> BoundZTransportFunctional {
    let ZTransportResult::Identified(proof) =
        identify_z_transport(&diagram(), &query(), SidLimits::default(), &ctx()).unwrap()
    else {
        panic!("the registered surrogate formula identifies");
    };
    bind_z_transport_catalog(&diagram(), &query(), &proof, &catalog()).unwrap()
}

#[test]
fn the_compiled_range_equals_the_direct_kernel_call() {
    for (fraction, threshold) in [(0.2, None), (0.2, Some(0.45)), (0.05, Some(0.3)), (0.5, None)] {
        let program = compile_z_transport_mechanism_sensitivity(
            diagram(),
            functional(),
            data(0.0),
            fraction,
            threshold,
            &ctx(),
        )
        .unwrap();
        assert_eq!(program.lowered().route(), "ZTransportMechanismSensitivity");
        let compiled = program.execute(&ctx()).unwrap();
        let direct = z_transport_mechanism_sensitivity(
            &diagram(),
            &functional(),
            &data(0.0),
            fraction,
            threshold,
            &ctx(),
        )
        .unwrap();
        assert_eq!(compiled, direct);
        assert_eq!(compiled.response.baseline.to_bits(), direct.response.baseline.to_bits());
        assert_eq!(compiled.response.minimum.to_bits(), direct.response.minimum.to_bits());
        assert_eq!(compiled.response.maximum.to_bits(), direct.response.maximum.to_bits());
        assert_eq!(
            compiled.response.tipping_fraction.map(f64::to_bits),
            direct.response.tipping_fraction.map(f64::to_bits)
        );
    }
    // A kernel refusal is the same refusal on both paths.
    let program = compile_z_transport_mechanism_sensitivity(
        diagram(),
        functional(),
        data(0.0),
        1.5,
        None,
        &ctx(),
    )
    .unwrap();
    let Err(TerminalError::Kernel(compiled)) = program.execute(&ctx()) else {
        panic!("a fraction above one is the kernel's refusal");
    };
    let direct =
        z_transport_mechanism_sensitivity(&diagram(), &functional(), &data(0.0), 1.5, None, &ctx())
            .unwrap_err();
    assert_eq!(compiled, direct);
    // Inside another program's lowered dispatch the compiler refuses.
    let scoped = ctx().enter_lowered_dispatch(SemanticDigest::from_bytes([9_u8; 32]));
    let refusal = compile_z_transport_mechanism_sensitivity(
        diagram(),
        functional(),
        data(0.0),
        0.2,
        None,
        &scoped,
    )
    .unwrap_err();
    assert!(refusal.to_string().contains("public_builder_reentry"));
}

#[test]
fn the_compiled_one_factor_range_is_the_joint_route_with_only_the_kernel_factor() {
    let program = compile_z_transport_mechanism_sensitivity(
        diagram(),
        functional(),
        data(0.0),
        0.2,
        Some(0.45),
        &ctx(),
    )
    .unwrap();
    let compiled = program.execute(&ctx()).unwrap();
    let mut kernel_only = JointDeviationSpec::new(vec![JointFactorBound {
        factor: JointFactor::OutcomeKernel,
        max_fraction: 0.2,
    }]);
    kernel_only.decision_threshold = Some(0.45);
    let joint = z_transport_joint_mechanism_sensitivity(
        &diagram(),
        &functional(),
        &data(0.0),
        &kernel_only,
        &ctx(),
    )
    .unwrap();
    assert_eq!(joint.baseline.to_bits(), compiled.response.baseline.to_bits());
    assert_eq!(joint.range.minimum.to_bits(), compiled.response.minimum.to_bits());
    assert_eq!(joint.range.maximum.to_bits(), compiled.response.maximum.to_bits());
    assert_eq!(
        joint.axis_tipping[0].analytic.map(f64::to_bits),
        compiled.response.tipping_fraction.map(f64::to_bits)
    );
    // The closed form of the contaminated contrast of a 0/1 outcome.
    let psi = (1.0 - P_W1) * (outcome_mean(false, true, 0.0) - outcome_mean(false, false, 0.0))
        + P_W1 * (outcome_mean(true, true, 0.0) - outcome_mean(true, false, 0.0));
    let eps = 0.2;
    assert!((compiled.response.baseline - psi).abs() < 1e-12);
    assert!((compiled.response.maximum - ((1.0 - eps) * psi + eps)).abs() < 1e-12);
    assert!((compiled.response.minimum - ((1.0 - eps) * psi - eps)).abs() < 1e-12);
    let tipping = compiled.response.tipping_fraction.unwrap();
    assert!((tipping - (0.45 - psi) / (1.0 - psi)).abs() < 1e-6, "{tipping}");
}

#[test]
fn the_z_mechanism_program_identity_is_its_declared_inputs() {
    let identity = |shift: f64, fraction: f64, threshold: Option<f64>| {
        compile_z_transport_mechanism_sensitivity(
            diagram(),
            functional(),
            data(shift),
            fraction,
            threshold,
            &ctx(),
        )
        .unwrap()
        .identity()
    };
    let base = identity(0.0, 0.2, Some(0.45));
    assert_eq!(base, identity(0.0, 0.2, Some(0.45)));
    assert_ne!(base, identity(0.0, 0.25, Some(0.45)));
    assert_ne!(base, identity(0.0, 0.2, None));
    assert_ne!(base, identity(0.0, 0.2, Some(0.4)));
    // Another source law is another program.
    assert_ne!(base, identity(0.05, 0.2, Some(0.45)));
}

#[cfg(feature = "calibration-internal")]
#[path = "common/calibration.rs"]
mod calibration;

/// The fixed-graph contamination law from `sensitivity_tests.rs::fixture`, prepared through
/// the public exact-transport stage whose `mechanism_sensitivity*` methods publish the units.
#[cfg(feature = "calibration-internal")]
struct FixedGraphInputs {
    plan: antecedent::PreparedStudy<antecedent::analysis::ExactPreparedState>,
    spec: FixedGraphMechanismSensitivitySpec,
}

#[cfg(feature = "calibration-internal")]
fn fixed_graph_plan(dependent_parent: bool, threshold: f64) -> FixedGraphInputs {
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
    let context = ctx();
    let CatalogTransportResult::Identified(functional) =
        identify_catalog_transport(&diagram, &query, &catalog, SidLimits::default(), &context)
            .unwrap()
    else {
        panic!("source intervention identifies the target response");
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
                [LawIntervention::concrete(x, Value::Int64(i64::try_from(treatment).unwrap()))],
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
    let plan = antecedent::StudyBuilder::exact_transport(
        diagram,
        *functional,
        data,
        antecedent_expr::Assignment::from_pairs([(x, Value::Int64(1))]),
        antecedent_expr::ExactEvaluationLimits::default(),
        &context,
    )
    .unwrap();
    FixedGraphInputs { plan, spec }
}

#[cfg(feature = "calibration-internal")]
struct AssumptionRow {
    label: &'static str,
    unit: &'static str,
    product: Option<&'static str>,
    /// Baseline the fixture states, which the published `[minimum, maximum]` contains.
    truth: f64,
    /// Closed-form contamination extrema `[minimum, maximum]` at fraction 0.2.
    extrema: (f64, f64),
    run: fn() -> (f64, f64),
}

/// The compiled one-factor program, the published route of `sensitivity.joint_mechanism`.
#[cfg(feature = "calibration-internal")]
fn joint_mechanism_range() -> (f64, f64) {
    let compiled = compile_z_transport_mechanism_sensitivity(
        diagram(),
        functional(),
        data(0.0),
        0.2,
        Some(0.45),
        &ctx(),
    )
    .unwrap()
    .execute(&ctx())
    .unwrap();
    (compiled.response.minimum, compiled.response.maximum)
}

#[cfg(feature = "calibration-internal")]
fn outcome_kernel_range() -> (f64, f64) {
    let inputs = fixed_graph_plan(false, 0.3);
    let range = inputs.plan.mechanism_sensitivity(&inputs.spec, &ctx()).unwrap().response;
    (range.minimum, range.maximum)
}

#[cfg(feature = "calibration-internal")]
fn treatment_level_range() -> (f64, f64) {
    let inputs = fixed_graph_plan(false, 0.5);
    let range = inputs
        .plan
        .mechanism_sensitivity_at_treatment_level(&inputs.spec, 1, &ctx())
        .unwrap()
        .response;
    (range.minimum, range.maximum)
}

#[cfg(feature = "calibration-internal")]
fn root_mechanism_range() -> (f64, f64) {
    let inputs = fixed_graph_plan(false, 0.53);
    let range = inputs
        .plan
        .mechanism_sensitivity_root_mechanism(&inputs.spec, VariableId::from_raw(0), &ctx())
        .unwrap();
    (range.minimum, range.maximum)
}

#[cfg(feature = "calibration-internal")]
fn conditional_mechanism_range() -> (f64, f64) {
    let inputs = fixed_graph_plan(true, 0.27);
    let range = inputs
        .plan
        .mechanism_sensitivity_conditional_mechanism(&inputs.spec, VariableId::from_raw(2), &ctx())
        .unwrap();
    (range.minimum, range.maximum)
}

#[cfg(feature = "calibration-internal")]
fn score_assumption_range(row: &AssumptionRow) {
    use calibration::{CoverageSide, CoverageTally, RecordKey, map_replicates, n_sim};
    let mut tally = CoverageTally::for_record(
        RecordKey { test: "assumption_range_table", dgp: row.label, interval: "identified_set" },
        calibration::REPORTED_LEVEL,
    )
    .labelled(row.label);
    if let Some(product) = row.product {
        tally = tally.for_product(product);
    }
    let run = row.run;
    let truth = row.truth;
    let (label, extrema) = (row.label, row.extrema);
    for (lower, upper) in map_replicates(n_sim(), move |_| run()) {
        // The published endpoints are the closed-form contamination extrema.
        assert!(
            (lower - extrema.0).abs() <= 1e-12 && (upper - extrema.1).abs() <= 1e-12,
            "{label}: [{lower}, {upper}] vs {extrema:?}"
        );
        let (construction, scope) = (
            calibration::Construction {
                query: "ClassicalTransport".to_owned(),
                graph_class: "Admg".to_owned(),
                structure: "fixed".to_owned(),
                modality: "exact".to_owned(),
                inference: "Frequentist".to_owned(),
                estimator: "mechanism.contamination".to_owned(),
                interval_method: "identified_set".to_owned(),
                se_kind: String::new(),
                dependence: "iid".to_owned(),
                posterior: String::new(),
                functional: String::new(),
                identification: "point".to_owned(),
                reported_level: calibration::REPORTED_LEVEL,
                unit: Some(format!("capability\t{}", row.unit)),
            },
            calibration::ScopeFacts {
                row_count: 1,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
        );
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record(Some((lower, upper)), truth);
    }
    tally.assert_one_sided(CoverageSide::Lower, "fixture baseline inside the published range");
}

#[cfg(feature = "calibration-internal")]
#[doc = "antecedent-calibration-group 1966 grid"]
#[doc = "antecedent-calibration-assay capability:sensitivity.joint_mechanism ~ cov.classical_transport.admg.frequentist.identified_set.l95.assumption_range_table.v2_validation_not_applicable.joint_mechanism"]
#[doc = "antecedent-calibration-assay capability:sensitivity.fixed_graph.outcome_kernel sensitivity.fixed_graph.outcome_kernel.assumption_range cov.classical_transport.admg.frequentist.identified_set.l95.assumption_range_table.v2_validation_not_applicable.outcome_kernel"]
#[doc = "antecedent-calibration-assay capability:sensitivity.fixed_graph.treatment_level_kernel sensitivity.fixed_graph.treatment_level_kernel.assumption_range cov.classical_transport.admg.frequentist.identified_set.l95.assumption_range_table.v2_validation_not_applicable.treatment_level_kernel"]
#[doc = "antecedent-calibration-assay capability:sensitivity.fixed_graph.root_mechanism sensitivity.fixed_graph.root_mechanism.assumption_range cov.classical_transport.admg.frequentist.identified_set.l95.assumption_range_table.v2_validation_not_applicable.root_mechanism"]
#[doc = "antecedent-calibration-assay capability:sensitivity.fixed_graph.conditional_mechanism sensitivity.fixed_graph.conditional_mechanism.assumption_range cov.classical_transport.admg.frequentist.identified_set.l95.assumption_range_table.v2_validation_not_applicable.conditional_mechanism"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn assumption_range_table() {
    const ROWS: [AssumptionRow; 5] = [
        // psi = 0.65 (0.5 - 0.2) + 0.35 (0.8 - 0.3) = 0.37; (1 - eps) psi -/+ eps.
        AssumptionRow {
            label: "joint_mechanism",
            unit: "sensitivity.joint_mechanism",
            product: None,
            truth: 0.37,
            extrema: (0.096, 0.496),
            run: joint_mechanism_range,
        },
        // Strata 0.75 / 0.25 with arm differences 0.6 / 0.4: psi = 0.55, (1 - eps) psi -/+ eps.
        AssumptionRow {
            label: "outcome_kernel",
            unit: "sensitivity.fixed_graph.outcome_kernel",
            product: Some("sensitivity.fixed_graph.outcome_kernel.assumption_range"),
            truth: 0.55,
            extrema: (0.24, 0.64),
            run: outcome_kernel_range,
        },
        // Only the active arm mean 0.775 moves, to [0.8 * 0.775, 0.8 * 0.775 + 0.2]; control 0.225.
        AssumptionRow {
            label: "treatment_level_kernel",
            unit: "sensitivity.fixed_graph.treatment_level_kernel",
            product: Some("sensitivity.fixed_graph.treatment_level_kernel.assumption_range"),
            truth: 0.55,
            extrema: (0.395, 0.595),
            run: treatment_level_range,
        },
        // The root marginal moves toward a point mass: 0.8 psi + 0.2 * {0.4, 0.6}.
        AssumptionRow {
            label: "root_mechanism",
            unit: "sensitivity.fixed_graph.root_mechanism",
            product: Some("sensitivity.fixed_graph.root_mechanism.assumption_range"),
            truth: 0.55,
            extrema: (0.52, 0.56),
            run: root_mechanism_range,
        },
        // Per parent stratum the conditional moves toward a point mass:
        // 0.75 [0.232, 0.272] + 0.25 [0.378, 0.418].
        AssumptionRow {
            label: "conditional_mechanism",
            unit: "sensitivity.fixed_graph.conditional_mechanism",
            product: Some("sensitivity.fixed_graph.conditional_mechanism.assumption_range"),
            truth: 0.2825,
            extrema: (0.2685, 0.3085),
            run: conditional_mechanism_range,
        },
    ];
    for row in &ROWS {
        score_assumption_range(row);
    }
}
