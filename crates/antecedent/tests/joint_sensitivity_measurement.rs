//! Coverage of the conservative endpoint percentile bootstrap of the joint mechanism
//! sensitivity range (record `structural.joint_z_transport_sensitivity_interval`).
//!
//! The registered surrogate formula's cited joint is `P(W) P(X) P(Y | W, X)`
//! under `do(Z = 0)` with a W-dependent effect. The truth is `psi(delta0)` at
//! the EXTREMAL deviation of the declared box: the vertex that attains the
//! upper end `U` of the exact range on the true law (the tight side of the
//! one-sided target; an interior point such as `delta0 = 0` is the easiest
//! point and would not test it). At the zero box that vertex is `delta0 = 0`.
//!
//! * `z_joint_sensitivity_zero_box`: the zero box, where the composition is
//!   exactly the ordinary percentile bootstrap; a two-sided gated record.
//! * `z_joint_sensitivity_positive_box`: a positive box, where the target is
//!   one-sided: coverage of the true upper extremal bound `U` at least nominal,
//!   bound by the conservative upper endpoint `q_{(1+a)/2}(U*)`. It is a
//!   `one_sided` record (`CoverageTally::assert_one_sided`, side `upper`): a
//!   floor at the level with no upper band or ceiling, so the interval's
//!   designed over-coverage passes.
//!
//! Both are source-declared measurement groups over the sample-size grid. Each
//! replicate scores the interval the public producer
//! `PreparedZTransport::joint_mechanism_sensitivity_interval` publishes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::StudyBuilder;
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
use antecedent_validate::{JointDeviationSpec, JointFactor, JointFactorBound};
use common::measurement::{
    Construction, CoverageSide, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n,
    map_replicates, n_sim, stream_seed, unit_uniform,
};

const INTERVAL: &str = "percentile_bootstrap";
/// The capability that publishes the scored interval, and the product it publishes.
const UNIT: &str = "structural.joint_z_transport_sensitivity_interval";
const PRODUCT: &str = "joint_sensitivity_endpoint_interval.1";
const REPLICATES: u32 = 199;
/// The positive-box record's one-sided target.
const UPPER_TARGET: &str = "true upper extremal bound U (psi at the maximizing vertex of the true \
                            law) covered by the conservative upper endpoint q_{(1+a)/2}(U*)";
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
                out.push(p_w * p_x * if y { p_y1(w, x) } else { 1.0 - p_y1(w, x) });
            }
        }
    }
    out
}

/// `psi(delta0)` at the maximizing vertex of the box with both fractions
/// `fraction`, built from the generating model as an explicit contaminated
/// target: the kernel replacement puts all mass on `y = 1` in the active arm
/// and on `y = 0` in the control arm, and the parent replacement puts all mass
/// on `argmax_w D+(w)` (here `w = 1`, whose effect is larger). At `fraction = 0`
/// this is `psi(0) = sum_w P(w) [P(y | w, 1) - P(y | w, 0)]`.
fn truth(fraction: f64) -> f64 {
    let e = fraction;
    let q_y1 = |w: bool, x: bool| (1.0 - e) * p_y1(w, x) + e * if x { 1.0 } else { 0.0 };
    let p_w1 = 0.35;
    let q_w1 = (1.0 - e) * p_w1 + e;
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
    let ZTransportResult::Identified(proof) = identify_z_transport(
        &diagram(),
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
    bind_z_transport_catalog(&diagram(), &query, &proof, &catalog).unwrap()
}

fn z_joint_surrogate_counts(n: usize, seed: u64) -> ExactTransportData {
    let probabilities = probabilities();
    let mut counts = vec![0u64; probabilities.len()];
    for row in 0..n {
        let mut threshold = unit_uniform(stream_seed(seed, row as u64));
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
    let binary = |variable| DiscreteAxis {
        variable,
        values: Arc::from([Value::Bool(false), Value::Bool(true)]),
    };
    let law = ExactDiscreteLaw::try_empirical(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [binary(W), binary(X), binary(Y)],
        counts.iter().map(|c| *c as f64 / n as f64).collect::<Vec<_>>(),
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap()
    .with_empirical_counts(counts)
    .unwrap();
    ExactTransportData::try_new([law], 64).unwrap()
}

fn construction() -> Construction {
    Construction {
        query: "ClassicalTransport".into(),
        graph_class: "Admg".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "transport.z_joint_sensitivity_endpoint_bootstrap".into(),
        interval_method: INTERVAL.into(),
        se_kind: "percentile".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "target_interventional_mean".into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: Some(format!("capability\t{UNIT}")),
    }
}

fn box_spec(fraction: f64) -> JointDeviationSpec {
    JointDeviationSpec::new(vec![
        JointFactorBound { factor: JointFactor::OutcomeKernel, max_fraction: fraction },
        JointFactorBound { factor: JointFactor::SharedParentMarginal, max_fraction: fraction },
    ])
}

fn measure(tally: &mut CoverageTally, fraction: f64, n: usize) {
    let functional = functional();
    let diagram = diagram();
    let spec = box_spec(fraction);
    let rows = map_replicates(n_sim(), |rep| {
        let data = z_joint_surrogate_counts(n, rep.wrapping_mul(1_000_037));
        let ctx = ExecutionContext::for_tests(rep);
        // The interval `PreparedZTransport::joint_mechanism_sensitivity_interval` publishes.
        let prepared = StudyBuilder::z_transport(
            diagram.clone(),
            functional.clone(),
            data,
            Assignment::from_pairs([(X, Value::Bool(true))]),
            ExactEvaluationLimits::default(),
            &ExecutionContext::for_tests(1),
        )
        .ok()?;
        prepared
            .joint_mechanism_sensitivity_interval(&spec, REPLICATES, REPORTED_LEVEL, &ctx)
            .ok()
            .map(|interval| (interval.replicates_ok, (interval.lower, interval.upper)))
    });
    for row in rows {
        match row {
            Some((replicates_ok, band)) => {
                tally.bind_validation(
                    &construction(),
                    ScopeFacts {
                        row_count: n as u64,
                        replicates_ok: Some(replicates_ok),
                        posterior_draws: None,
                        unidentified_mass: 0.0,
                    },
                    "not_applicable",
                );
                tally.record(Some(band), truth(fraction));
            }
            None => tally.skip(),
        }
    }
}

#[doc = "antecedent-measurement-group 710 grid"]
#[doc = "antecedent-measurement-assay capability:structural.joint_z_transport_sensitivity_interval joint_sensitivity_endpoint_interval.1 cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.z_joint_sensitivity_zero_box.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn z_joint_sensitivity_zero_box() {
    let n = grid_n(400);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "z_joint_sensitivity_zero_box",
            dgp: "z_joint_surrogate_counts",
            interval: INTERVAL,
        },
        REPORTED_LEVEL,
    )
    .measures("capability", UNIT)
    .for_product(PRODUCT);
    measure(&mut tally, 0.0, n);
    tally.assert();
}

#[doc = "antecedent-measurement-group 711 grid"]
#[doc = "antecedent-measurement-assay capability:structural.joint_z_transport_sensitivity_interval joint_sensitivity_endpoint_interval.1 cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.z_joint_sensitivity_positive_box.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn z_joint_sensitivity_positive_box() {
    let n = grid_n(400);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "z_joint_sensitivity_positive_box",
            dgp: "z_joint_surrogate_counts",
            interval: INTERVAL,
        },
        REPORTED_LEVEL,
    )
    .measures("capability", UNIT)
    .for_product(PRODUCT);
    measure(&mut tally, 0.05, n);
    tally.assert_one_sided(CoverageSide::Upper, UPPER_TARGET);
}
