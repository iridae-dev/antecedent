//! Coverage of `joint_sensitivity_endpoint_interval.1`.
//!
//! The public producer is `PreparedZTransport::joint_mechanism_sensitivity_interval`:
//! the conservative endpoint percentile bootstrap of the joint mechanism range.
//! The cited joint is `P(W) P(X) P(Y | W, X)` under `do(Z = 0)`, with
//! `W ~ Bernoulli(0.35)`, `X ~ Bernoulli(0.4)` and
//! `P(Y = 1 | W, X) = (0.2, 0.5, 0.3, 0.8)`. The scored truth is `psi` at the
//! maximizing vertex of the declared box. The public range evaluator returns
//! that vertex as `range.maximum`. At fraction 0 the vertex is the baseline
//! `0.37`. At fraction `0.05` it is the upper end `U`.
//!
//! The published calibration basis is `ClassicalTransport` / `Admg` /
//! `Frequentist` / `percentile_bootstrap` at level 0.95, validation
//! `not_applicable`, structure `fixed`, and no label. Each assay id is
//! `CoverageTally::record_id` for that basis and the test name.
//!
//! Ignored tests run via `assurance/measurement.sh` (release build).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::{PreparedZTransport, StudyBuilder};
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
    BoundZTransportFunctional, SidLimits, ZTransportQuery, ZTransportResult,
    bind_z_transport_catalog, identify_z_transport,
};
use antecedent_validate::{
    JointDeviationSpec, JointFactor, JointFactorBound, JointSensitivityInterval,
};

use common::calibration::{
    Construction, CoverageSide, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n,
    grid_seed, map_replicates, n_sim, stream_seed, unit_uniform,
};

const REPLICATES: u32 = 199;
const POSITIVE_FRACTION: f64 = 0.05;
const INTERVAL: &str = "percentile_bootstrap";
const UNIT: &str = "capability\tsensitivity.joint_uncertainty";
const PRODUCT: &str = "joint_sensitivity_endpoint_interval.1";
const UPPER_TARGET: &str = "true upper extremal bound U of joint_sensitivity_endpoint_interval.1 \
     (psi at the maximizing vertex) covered by the conservative upper endpoint";

const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);

fn p_y1(w: bool, x: bool) -> f64 {
    match (w, x) {
        (false, false) => 0.2,
        (false, true) => 0.5,
        (true, false) => 0.3,
        (true, true) => 0.8,
    }
}

fn probabilities() -> Vec<f64> {
    let mut out = Vec::with_capacity(8);
    for w in [false, true] {
        for x in [false, true] {
            for y in [false, true] {
                let p_w = if w { 0.35 } else { 0.65 };
                let p_x = if x { 0.4 } else { 0.6 };
                let p_y = if y { p_y1(w, x) } else { 1.0 - p_y1(w, x) };
                out.push(p_w * p_x * p_y);
            }
        }
    }
    out
}

/// `psi` at the maximizing vertex of a box whose two fractions equal `fraction`.
///
/// The kernel replacement puts all mass on `y = 1` in the active arm and on
/// `y = 0` in the control arm. The parent replacement puts all mass on `w = 1`.
/// At `fraction = 0` this is the generating-law contrast.
fn truth(fraction: f64) -> f64 {
    let q_y1 = |w: bool, x: bool| (1.0 - fraction) * p_y1(w, x) + fraction * f64::from(u8::from(x));
    let q_w1 = (1.0 - fraction) * 0.35 + fraction;
    let effect = |w: bool| q_y1(w, true) - q_y1(w, false);
    (1.0 - q_w1) * effect(false) + q_w1 * effect(true)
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

fn functional() -> BoundZTransportFunctional {
    let query = ZTransportQuery {
        outcomes: Arc::from([Y]),
        treatments: Arc::from([X]),
        controllable: Arc::from([Z]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: Z,
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let diagram = diagram();
    let ZTransportResult::Identified(proof) = identify_z_transport(
        &diagram,
        &query,
        SidLimits::default(),
        &ExecutionContext::for_tests(0),
    )
    .unwrap() else {
        panic!("registered surrogate");
    };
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
    let catalog = EvidenceCatalog::try_new(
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
    .unwrap();
    bind_z_transport_catalog(&diagram, &query, &proof, &catalog).unwrap()
}

fn binary(variable: VariableId) -> DiscreteAxis {
    DiscreteAxis { variable, values: Arc::from([Value::Bool(false), Value::Bool(true)]) }
}

fn law(probabilities: Vec<f64>, counts: Option<Vec<u64>>) -> ExactTransportData {
    let mut law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [binary(W), binary(X), binary(Y)],
        probabilities,
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap();
    if let Some(counts) = counts {
        law = law.with_empirical_counts(counts).unwrap();
    }
    ExactTransportData::try_new([law], 64).unwrap()
}

/// IID count table of the generating joint.
fn surrogate_counts(n: usize, seed: u64) -> ExactTransportData {
    let probabilities = probabilities();
    let mut counts = vec![0u64; probabilities.len()];
    for row in 0..n {
        let mut threshold = unit_uniform(stream_seed(seed, u64::try_from(row).expect("row")));
        let mut chosen = probabilities.len() - 1;
        for (index, probability) in probabilities.iter().enumerate() {
            if threshold < *probability {
                chosen = index;
                break;
            }
            threshold -= probability;
        }
        counts[chosen] += 1;
    }
    let scale = counts.iter().sum::<u64>() as f64;
    let plugged = counts.iter().map(|count| *count as f64 / scale).collect();
    law(plugged, Some(counts))
}

fn stage(data: ExactTransportData) -> PreparedZTransport {
    StudyBuilder::z_transport(
        diagram(),
        functional(),
        data,
        Assignment::from_pairs([(X, Value::Bool(true))]),
        ExactEvaluationLimits::default(),
        &ExecutionContext::for_tests(1),
    )
    .expect("registered surrogate prepares")
}

fn box_spec(fraction: f64) -> JointDeviationSpec {
    JointDeviationSpec::new(vec![
        JointFactorBound { factor: JointFactor::OutcomeKernel, max_fraction: fraction },
        JointFactorBound { factor: JointFactor::SharedParentMarginal, max_fraction: fraction },
    ])
}

fn tally(test: &'static str) -> CoverageTally {
    CoverageTally::for_record(
        RecordKey { test, dgp: "surrogate_counts", interval: INTERVAL },
        REPORTED_LEVEL,
    )
    .measures("capability", "sensitivity.joint_uncertainty")
    .for_product(PRODUCT)
}

fn bind_published(tally: &mut CoverageTally, interval: &JointSensitivityInterval) {
    let basis = interval.calibration.basis.as_ref().expect("the interval publishes its basis");
    let key = &basis.key;
    assert_eq!(key.validation, "not_applicable");
    assert_eq!(key.query, "ClassicalTransport");
    assert_eq!(key.graph_class, "Admg");
    assert_eq!(key.structure, "fixed");
    assert_eq!(key.modality, "tabular");
    assert_eq!(key.inference, "Frequentist");
    assert_eq!(key.estimator, "transport.z_joint_sensitivity_endpoint_bootstrap");
    assert_eq!(key.interval_method, INTERVAL);
    assert_eq!(key.se_kind, "percentile");
    assert_eq!(key.dependence, "iid");
    assert_eq!(key.posterior, "");
    assert_eq!(key.functional, "target_interventional_mean");
    assert_eq!(key.identification, "point");
    assert!((key.level - REPORTED_LEVEL).abs() <= 1e-12);
    assert!((interval.level - REPORTED_LEVEL).abs() <= 1e-12);
    assert_eq!(interval.method, "conservative_endpoint_percentile_bootstrap");
    assert_eq!(interval.replicates_requested, REPLICATES);
    tally.bind_validation(
        &Construction {
            query: key.query.clone(),
            graph_class: key.graph_class.clone(),
            structure: key.structure.clone(),
            modality: key.modality.clone(),
            inference: key.inference.clone(),
            estimator: key.estimator.clone(),
            interval_method: key.interval_method.clone(),
            se_kind: key.se_kind.clone(),
            dependence: key.dependence.clone(),
            posterior: key.posterior.clone(),
            functional: key.functional.clone(),
            identification: key.identification.clone(),
            reported_level: key.level,
            unit: Some(UNIT.to_owned()),
        },
        ScopeFacts {
            row_count: basis.scope.row_count,
            replicates_ok: basis.scope.replicates_ok,
            posterior_draws: basis.scope.posterior_draws,
            unidentified_mass: basis.scope.unidentified_mass,
        },
        &key.validation,
    );
}

fn endpoint_interval(fraction: f64, n: usize, rep: u64) -> Option<JointSensitivityInterval> {
    let seed = grid_seed(rep.wrapping_mul(1_000_037));
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = stage(surrogate_counts(n, seed));
    let interval = prepared
        .joint_mechanism_sensitivity_interval(&box_spec(fraction), REPLICATES, REPORTED_LEVEL, &ctx)
        .ok()?;
    (interval.replicates_ok >= 2 && interval.lower.is_finite() && interval.upper.is_finite())
        .then_some(interval)
}

fn score(tally: &mut CoverageTally, fraction: f64) {
    let n = grid_n(400);
    let rows = map_replicates(n_sim(), |rep| endpoint_interval(fraction, n, rep));
    let target = truth(fraction);
    for row in rows {
        match row {
            Some(interval) => {
                bind_published(tally, &interval);
                tally.record(Some((interval.lower, interval.upper)), target);
            }
            None => tally.skip(),
        }
    }
}

/// The public range maximum is the closed-form maximizing vertex, including the
/// baseline `0.37` at the zero box.
#[test]
fn the_public_range_maximum_is_the_extremal_vertex() {
    let ctx = ExecutionContext::for_tests(1);
    let prepared = stage(law(probabilities(), None));
    assert!((truth(0.0) - 0.37).abs() <= 1e-12);
    for fraction in [0.0, POSITIVE_FRACTION] {
        let result = prepared.joint_mechanism_sensitivity(&box_spec(fraction), &ctx).unwrap();
        assert!((result.range.maximum - truth(fraction)).abs() <= 1e-12, "fraction {fraction}");
        if fraction > 0.0 {
            assert_eq!(result.range.maximizing_parent_level, Some(1));
            assert!(truth(fraction) > result.baseline);
        } else {
            assert_eq!(result.range.maximum.to_bits(), result.baseline.to_bits());
            assert_eq!(result.range.maximizing_parent_level, None);
        }
    }
}

#[doc = "antecedent-calibration-group 2187 grid"]
#[doc = "antecedent-calibration-assay capability:sensitivity.joint_uncertainty joint_sensitivity_endpoint_interval.1 cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.joint_uncertainty_zero_box_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_uncertainty_zero_box_l95() {
    let mut tally = tally("joint_uncertainty_zero_box_l95");
    score(&mut tally, 0.0);
    tally.assert();
}

#[doc = "antecedent-calibration-group 2188 grid"]
#[doc = "antecedent-calibration-assay capability:sensitivity.joint_uncertainty joint_sensitivity_endpoint_interval.1 cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.joint_uncertainty_positive_box_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_uncertainty_positive_box_l95() {
    let mut tally = tally("joint_uncertainty_positive_box_l95");
    score(&mut tally, POSITIVE_FRACTION);
    tally.assert_one_sided(CoverageSide::Upper, UPPER_TARGET);
}
