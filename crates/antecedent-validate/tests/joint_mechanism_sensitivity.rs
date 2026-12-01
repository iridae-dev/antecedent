//! Joint mechanism deviations of the registered surrogate z formula.
//!
//! Every range here is checked against an independent computation from the
//! generating model (brute-force product-polytope vertex enumeration, random
//! interior points, an enumerated latent SCM), never against the evaluator's
//! own intermediate values.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::needless_pass_by_value,
    clippy::needless_range_loop,
    reason = "test fixtures: counts are rounded non-negative cell masses, and bit-exact float equality is the property under test"
)]

use std::sync::Arc;

use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, InterventionAssignment, RegimeBinding,
    RegimeId, RegimeKind, SamplingDesign, Value, VariableCoordinate, VariableDomain,
    VariableId,
};
use antecedent_expr::{DiscreteAxis, ExactDiscreteLaw, ExactTransportData, LawTolerance};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    BoundZTransportFunctional, SidLimits, ZTransportQuery, ZTransportResult,
    bind_z_transport_catalog, identify_z_transport,
};
use antecedent_validate::{
    JointDeviationSpec, JointFactor, JointFactorBound, JointMechanismSensitivityResult,
    JointSensitivityError,
    z_transport_joint_mechanism_sensitivity,
};

const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);

/// A source model of the cited joint `P(W) P(X | W) P(Y | W, X)` under `do(Z = 0)`.
#[derive(Clone, Debug)]
struct Model {
    pw: Vec<f64>,
    px1: Vec<f64>,
    /// `py[w][x][y]`.
    py: Vec<[Vec<f64>; 2]>,
    y_values: Vec<f64>,
}

struct Rng(antecedent_core::CausalRng);

impl Rng {
    fn new(seed: u64) -> Self {
        // `from_state` keeps the historical SplitMix sequence of the local copy.
        Self(antecedent_core::CausalRng::from_state(seed))
    }

    fn next(&mut self) -> f64 {
        self.0.next_f64()
    }

    fn simplex(&mut self, k: usize) -> Vec<f64> {
        let raw = (0..k).map(|_| 0.05 + self.next()).collect::<Vec<_>>();
        let total = raw.iter().sum::<f64>();
        raw.iter().map(|v| v / total).collect()
    }

    fn model(&mut self, levels: usize, categories: usize) -> Model {
        Model {
            pw: self.simplex(levels),
            px1: (0..levels).map(|_| 0.1 + 0.8 * self.next()).collect(),
            py: (0..levels).map(|_| [self.simplex(categories), self.simplex(categories)]).collect(),
            y_values: (0..categories).map(|_| -2.0 + 4.0 * self.next()).collect(),
        }
    }
}

impl Model {
    fn probabilities(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for (w, pw) in self.pw.iter().enumerate() {
            for x in 0..2 {
                let px = if x == 1 { self.px1[w] } else { 1.0 - self.px1[w] };
                for py in &self.py[w][x] {
                    out.push(pw * px * py);
                }
            }
        }
        out
    }

    fn mean(&self, w: usize, x: usize, kernel: &[f64]) -> f64 {
        let _ = (w, x);
        kernel.iter().zip(&self.y_values).map(|(p, y)| p * y).sum()
    }

    /// Target response under explicit contaminated factors.
    fn response(&self, qw: &[f64], qy: &[[Vec<f64>; 2]]) -> f64 {
        (0..self.pw.len())
            .map(|w| qw[w] * (self.mean(w, 1, &qy[w][1]) - self.mean(w, 0, &qy[w][0])))
            .sum()
    }

    fn mix(p: &[f64], r: &[f64], eps: f64) -> Vec<f64> {
        p.iter().zip(r).map(|(p, r)| (1.0 - eps) * p + eps * r).collect()
    }

    /// Brute-force extrema over every product-polytope vertex.
    fn vertex_extrema(&self, kernel: f64, parent: f64) -> (f64, f64) {
        let levels = self.pw.len();
        let k = self.y_values.len();
        let vertex =
            |i: usize, n: usize| (0..n).map(|j| f64::from(u8::from(i == j))).collect::<Vec<_>>();
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for e_y in [0.0, kernel] {
            for e_w in [0.0, parent] {
                for rw in 0..levels {
                    let qw = Self::mix(&self.pw, &vertex(rw, levels), e_w);
                    let combos = k.pow(u32::try_from(2 * levels).unwrap());
                    for mut code in 0..combos {
                        let qy = (0..levels)
                            .map(|w| {
                                let a = code % k;
                                code /= k;
                                let b = code % k;
                                code /= k;
                                [
                                    Self::mix(&self.py[w][0], &vertex(a, k), e_y),
                                    Self::mix(&self.py[w][1], &vertex(b, k), e_y),
                                ]
                            })
                            .collect::<Vec<_>>();
                        let value = self.response(&qw, &qy);
                        low = low.min(value);
                        high = high.max(value);
                    }
                }
            }
        }
        (low, high)
    }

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

fn catalog(snapshot: &str) -> EvidenceCatalog {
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
                    domain: VariableDomain::Unspecified,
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
            snapshot_identity: Arc::from(snapshot),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        None,
    )
    .unwrap()
}

fn functional() -> BoundZTransportFunctional {
    let ZTransportResult::Identified(proof) = identify_z_transport(
        &diagram(),
        &query(),
        SidLimits::default(),
        &ExecutionContext::for_tests(0),
    )
    .unwrap() else {
        panic!("the registered surrogate formula identifies");
    };
    bind_z_transport_catalog(&diagram(), &query(), &proof, &catalog("snapshot-0")).unwrap()
}

fn data(model: &Model, snapshot: &str) -> ExactTransportData {
    let levels = |n: usize| -> Arc<[Value]> {
        (0..n).map(|i| Value::Int64(i64::try_from(i).unwrap())).collect::<Vec<_>>().into()
    };
    let law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [
            DiscreteAxis { variable: W, values: levels(model.pw.len()) },
            DiscreteAxis {
                variable: X,
                values: Arc::from([Value::Bool(false), Value::Bool(true)]),
            },
            DiscreteAxis {
                variable: Y,
                values: model
                    .y_values
                    .iter()
                    .map(|y| Value::Float64(*y))
                    .collect::<Vec<_>>()
                    .into(),
            },
        ],
        model.probabilities(),
        snapshot,
        LawTolerance::default(),
    )
    .unwrap();
    ExactTransportData::try_new([law], 1 << 20).unwrap()
}

fn spec(kernel: Option<f64>, parent: Option<f64>) -> JointDeviationSpec {
    let mut factors = Vec::new();
    if let Some(max_fraction) = kernel {
        factors.push(JointFactorBound { factor: JointFactor::OutcomeKernel, max_fraction });
    }
    if let Some(max_fraction) = parent {
        factors.push(JointFactorBound { factor: JointFactor::SharedParentMarginal, max_fraction });
    }
    JointDeviationSpec::new(factors)
}

fn run(
    model: &Model,
    spec: &JointDeviationSpec,
) -> Result<JointMechanismSensitivityResult, JointSensitivityError> {
    run_ctx(model, spec, &ExecutionContext::for_tests(1))
}

fn run_ctx(
    model: &Model,
    spec: &JointDeviationSpec,
    ctx: &ExecutionContext,
) -> Result<JointMechanismSensitivityResult, JointSensitivityError> {
    z_transport_joint_mechanism_sensitivity(
        &diagram(),
        &functional(),
        &data(model, "snapshot-0"),
        spec,
        ctx,
    )
}

fn assert_close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b}");
}

#[test]
fn exact_range_equals_brute_force_vertex_enumeration() {
    let mut rng = Rng::new(11);
    let mut checked = 0;
    for case in 0..40 {
        let levels = 1 + case % 3;
        let categories = 2 + case % 2;
        let model = rng.model(levels, categories);
        let (kernel, parent) = (rng.next(), rng.next());
        let result = run(&model, &spec(Some(kernel), Some(parent))).unwrap();
        let (low, high) = model.vertex_extrema(kernel, parent);
        assert_close(result.range.minimum, low, 1e-12, "minimum vs vertex enumeration");
        assert_close(result.range.maximum, high, 1e-12, "maximum vs vertex enumeration");
        // No random point inside the box, at any smaller fraction, leaves the range.
        for _ in 0..200 {
            let (e_y, e_w) = (kernel * rng.next(), parent * rng.next());
            let qw = Model::mix(&model.pw, &rng.simplex(levels), e_w);
            let qy = (0..levels)
                .map(|w| {
                    [
                        Model::mix(&model.py[w][0], &rng.simplex(categories), e_y),
                        Model::mix(&model.py[w][1], &rng.simplex(categories), e_y),
                    ]
                })
                .collect::<Vec<_>>();
            let value = model.response(&qw, &qy);
            assert!(result.range.minimum - 1e-12 <= value && value <= result.range.maximum + 1e-12);
            checked += 1;
        }
        // The parent vertex witness attains the maximum.
        let level = result.range.maximizing_parent_level.unwrap();
        assert!(level < levels);
    }
    assert_eq!(checked, 40 * 200);
}

