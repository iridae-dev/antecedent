//! Engineering tests of the surface `joint_sensitivity_lifecycle.rs` covers. `joint_sensitivity_lifecycle.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::type_complexity,
    reason = "mutation tables of boxed closures; bit-exact replay is the property under test"
)]
#![allow(deprecated, reason = "exercises the deprecated direct facade path")]

use antecedent::{JointSensitivityArtifactWire, PreparedZTransport, StudyBuilder};
use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, InterventionAssignment, RegimeBinding, RegimeId, RegimeKind,
    SamplingDesign, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    SidLimits, ZTransportQuery, ZTransportResult, bind_z_transport_catalog, identify_z_transport,
};
use antecedent_io::IoError;
use antecedent_validate::{JointDeviationSpec, JointFactor, JointFactorBound};
use std::sync::Arc;

const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);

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

/// `P(W) P(X | W) P(Y | W, X)` under `do(Z = 0)`, W-major, last axis fastest.
fn probabilities(shift: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(8);
    for w in [false, true] {
        for x in [false, true] {
            for y in [false, true] {
                let p_w = if w { 0.35 } else { 0.65 };
                let p_x = if x { 0.4 } else { 0.6 };
                let p_y1 = match (w, x) {
                    (false, false) => 0.2,
                    (false, true) => 0.5 + shift,
                    (true, false) => 0.3,
                    (true, true) => 0.8,
                };
                out.push(p_w * p_x * if y { p_y1 } else { 1.0 - p_y1 });
            }
        }
    }
    out
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a probability in [0, 1] scaled by n = 80 and rounded is a small non-negative count"
)]
fn empirical_counts() -> ExactTransportData {
    let n = 80u64;
    let mut counts: Vec<u64> =
        probabilities(0.0).iter().map(|p| (*p * n as f64).round() as u64).collect();
    let sum: u64 = counts.iter().sum();
    match sum.cmp(&n) {
        std::cmp::Ordering::Less => *counts.last_mut().unwrap() += n - sum,
        std::cmp::Ordering::Greater => counts[0] -= sum - n,
        std::cmp::Ordering::Equal => {}
    }
    let total = counts.iter().sum::<u64>() as f64;
    let binary = |variable| DiscreteAxis {
        variable,
        values: Arc::from([Value::Bool(false), Value::Bool(true)]),
    };
    let law = ExactDiscreteLaw::try_empirical(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [binary(W), binary(X), binary(Y)],
        counts.iter().map(|c| *c as f64 / total).collect::<Vec<_>>(),
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap()
    .with_empirical_counts(counts)
    .unwrap();
    ExactTransportData::try_new([law], 64).unwrap()
}

fn data(shift: f64) -> ExactTransportData {
    let binary = |variable| DiscreteAxis {
        variable,
        values: Arc::from([Value::Bool(false), Value::Bool(true)]),
    };
    let law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [binary(W), binary(X), binary(Y)],
        probabilities(shift),
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap();
    ExactTransportData::try_new([law], 64).unwrap()
}

struct Builder {
    diagram: SelectionDiagram,
    functional: antecedent_identify::BoundZTransportFunctional,
    data: ExactTransportData,
}

fn builder() -> Builder {
    let ZTransportResult::Identified(proof) = identify_z_transport(
        &diagram(),
        &query(),
        SidLimits::default(),
        &ExecutionContext::for_tests(0),
    )
    .unwrap() else {
        panic!("the registered surrogate formula identifies");
    };
    let functional = bind_z_transport_catalog(&diagram(), &query(), &proof, &catalog()).unwrap();
    Builder { diagram: diagram(), functional, data: data(0.0) }
}

fn prepare(builder: &Builder) -> PreparedZTransport {
    StudyBuilder::z_transport(
        builder.diagram.clone(),
        builder.functional.clone(),
        builder.data.clone(),
        Assignment::from_pairs([(X, Value::Bool(true))]),
        ExactEvaluationLimits::default(),
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
}

fn spec() -> JointDeviationSpec {
    let mut spec = JointDeviationSpec::new(vec![
        JointFactorBound { factor: JointFactor::SharedParentMarginal, max_fraction: 0.3 },
        JointFactorBound { factor: JointFactor::OutcomeKernel, max_fraction: 0.2 },
    ]);
    spec.decision_threshold = Some(0.5);
    spec.frontier_points = 9;
    spec
}

fn baseline_bytes(prepared: &PreparedZTransport) -> Vec<u8> {
    let ctx = ExecutionContext::for_tests(1);
    prepared.estimate(&ctx).unwrap().export(prepared).unwrap()
}

fn artifact() -> JointSensitivityArtifactWire {
    let built = builder();
    let prepared = prepare(&built);
    drop(built);
    JointSensitivityArtifactWire::checked(
        baseline_bytes(&prepared),
        &spec(),
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
}

fn refused(error: &IoError) -> (&'static str, String) {
    match error {
        IoError::Refused { code, message } => {
            (code, message.split(':').next().unwrap_or_default().to_owned())
        }
        other => panic!("expected a reason-coded refusal, got {other:?}"),
    }
}

/// The source-backed envelope byte bound refuses one byte past it and admits the bound itself.
///
/// Reference: `SourceLimits::max_bytes` is compared against the exact byte length of the
/// original source (checked), of the sealed envelope (export) and of the envelope on intake
/// (consume). The oracle is that integer comparison: length `n` under `max_bytes = n` succeeds
/// and under `max_bytes = n - 1` refuses with `sensitivity_source.limits_exceeded`. Tolerance
/// is zero; no floating point is involved. The default bound is the ambient memory-limit ceiling.
#[test]
fn source_backed_sensitivity_byte_bound_refuses_one_past_and_admits_the_bound() {
    use antecedent::analysis::sensitivity_source::{SourceBackedSensitivity, SourceLimits};
    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_io::sensitivity_artifact::{ActionUtility, SensitivityArtifact, UtilityTerm};
    assert_eq!(
        SourceLimits::default().max_bytes,
        antecedent_io_core::artifact_admission::artifact_byte_ceiling_ambient()
    );
    let original = artifact();
    let prepared = prepare(&builder());
    let context = ExecutionContext::for_tests(91);
    let result = prepared.joint_mechanism_sensitivity(&spec(), &context).unwrap();
    let effect = ScientificQuantity {
        variable_id: "effect".into(),
        variable_name: "Y".into(),
        role: QuantityRole::Outcome,
        units: "outcome_units".into(),
        population_id: "target".into(),
        regime_id: "do(x=1)".into(),
        horizon: 0,
        functional_id: "sensitivity_surface".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let surface = SensitivityArtifact::from_joint_result(
        &result,
        &effect,
        2,
        vec![
            ActionUtility { id: "adopt".into(), utility: UtilityTerm::quantity("effect") },
            ActionUtility { id: "wait".into(), utility: UtilityTerm::Const(0.) },
        ],
        "checked-contract",
    )
    .unwrap();
    let source = original.export().unwrap();
    let limits_exceeded = antecedent_core::reason_details::sensitivity_source::LIMITS_EXCEEDED;
    let expect_refused = |error: &IoError| {
        let (code, detail) = refused(error);
        assert_eq!(code, "invalid_argument");
        assert_eq!(detail, limits_exceeded);
    };

    // Source bound: exactly the source length passes, one byte less refuses.
    let at = SourceLimits { max_bytes: source.len() };
    let checked =
        SourceBackedSensitivity::checked_with_limits(&source, &surface, &context, at).unwrap();
    let below = SourceLimits { max_bytes: source.len() - 1 };
    expect_refused(
        &SourceBackedSensitivity::checked_with_limits(&source, &surface, &context, below)
            .unwrap_err(),
    );

    // Envelope bound on export and on intake.
    let envelope = checked.export().unwrap();
    let at = SourceLimits { max_bytes: envelope.len() };
    let below = SourceLimits { max_bytes: envelope.len() - 1 };
    assert_eq!(checked.export_with_limits(at).unwrap(), envelope);
    expect_refused(&checked.export_with_limits(below).unwrap_err());
    SourceBackedSensitivity::consume_with_limits(&envelope, &context, at).unwrap();
    expect_refused(
        &SourceBackedSensitivity::consume_with_limits(&envelope, &context, below).unwrap_err(),
    );
}

/// Synthetic two-draw serialization checks; no coverage measurement or scientific lane.
#[test]
fn interval_artifact_roundtrip_retains_seed_and_rejects_resealed_numeric_edits() {
    use antecedent::{JointIntervalConsumeLimits, JointSensitivityIntervalArtifact};
    let mut built = builder();
    built.data = empirical_counts();
    let prepared = prepare(&built);
    let ctx = ExecutionContext::for_tests(91);
    let wire = JointSensitivityIntervalArtifact::checked(
        baseline_bytes(&prepared),
        &spec(),
        7,
        2,
        0.9,
        &ctx,
    )
    .unwrap();
    let encoded = wire.export().unwrap();
    let other = ExecutionContext::for_tests(123_456);
    let consumed = JointSensitivityIntervalArtifact::consume(&encoded, &other).unwrap();
    assert_eq!(consumed.artifact, wire);
    assert_eq!(consumed.artifact.seed, 7);
    assert_eq!(consumed.artifact.numerical.counts[0], 2);
    // The current annotation is set by supplied records alone: none calibrates nothing, and a
    // record that measured this construction and row count calibrates it.
    let consume_slot =
        || JointSensitivityIntervalArtifact::consume(&encoded, &other).unwrap().calibration;
    let basis = consumed.calibration.basis.clone().expect("the interval reports its construction");
    let rows = basis.scope.row_count;
    let record = antecedent_io_core::calibration_test_support::synthetic_record(
        &basis,
        "joint_interval",
        (rows, rows),
    );
    antecedent_io_core::calibration_test_support::with_calibration_records(Vec::new(), || {
        assert_ne!(
            consume_slot().status,
            antecedent_io_core::contract_section::CalibrationStatus::Calibrated
        );
    });
    antecedent_io_core::calibration_test_support::with_calibration_records(vec![record], || {
        let slot = consume_slot();
        assert_eq!(
            slot.status,
            antecedent_io_core::contract_section::CalibrationStatus::Calibrated
        );
        assert_eq!(slot.record_id.as_deref(), Some(record.id));
    });
    assert!(JointSensitivityArtifactWire::consume(&encoded, &ctx).is_err());
    assert!(
        JointSensitivityIntervalArtifact::consume(&wire.range.export().unwrap(), &ctx).is_err()
    );
    for field in 0..6 {
        let mut altered = wire.clone();
        match field {
            0 => altered.numerical.endpoints[0] -= 0.01,
            1 => altered.numerical.counts[1] += 1,
            2 => altered.numerical.minima[0] += 0.01,
            3 => altered.procedure = "unsupported".into(),
            4 => altered.seed += 1,
            _ => altered.version += 1,
        }
        altered.digest = altered.computed_digest().unwrap();
        assert!(
            JointSensitivityIntervalArtifact::consume(&altered.export().unwrap(), &ctx).is_err(),
            "field {field}"
        );
    }
    let mut historical = wire.clone();
    historical.recorded_calibration.status =
        antecedent_io_core::contract_section::CalibrationStatus::Calibrated;
    historical.digest = historical.computed_digest().unwrap();
    let read =
        antecedent_io_core::calibration_test_support::with_calibration_records(Vec::new(), || {
            JointSensitivityIntervalArtifact::consume(&historical.export().unwrap(), &ctx).unwrap()
        });
    assert_ne!(
        read.calibration.status,
        antecedent_io_core::contract_section::CalibrationStatus::Calibrated,
        "stored historical annotation is never current coverage authority"
    );
    for limits in [
        JointIntervalConsumeLimits { max_replicates: 1, ..Default::default() },
        JointIntervalConsumeLimits { max_bytes: 8, ..Default::default() },
    ] {
        assert!(
            JointSensitivityIntervalArtifact::consume_with_limits(&encoded, limits, &ctx).is_err()
        );
    }
    let tiny = ExecutionContext::for_tests(0).with_memory_limit(Some(1));
    assert!(JointSensitivityIntervalArtifact::consume(&encoded, &tiny).is_err());
    let cancelled = ExecutionContext::for_tests(0);
    cancelled.cancellation.cancel();
    assert!(JointSensitivityIntervalArtifact::consume(&encoded, &cancelled).is_err());
}
