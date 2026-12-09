//! The natural-effect decomposition of a stationary temporal template on a `TemporalDag` and a
//! `TemporalCpdag`.
//!
//! * `TemporalDag`, supplied or accepted: the mediation family of
//!   `assurance/verification/conformance/bayesian/posterior_moments` (`t@1 -> m`, `t@1 -> y`,
//!   `m -> y`), whose posterior mean of the mediated effect is derived from matrix equations
//!   alone; the placebo mediator refutes to zero and the random common cause leaves the estimate
//!   in place. From `bayesian_temporal_mediation_validation_targets.rs`.
//! * `TemporalCpdag`, supplied or accepted: the confounded law `m_t = 0.8 t_(t-1) + 0.6
//!   z_(t-1) + e`, `y_t = 0.25 t_(t-1) + 0.55 m_t + 5 z_(t-1)` whose mediated effect is the path
//!   product `0.8 * 0.55 = 0.44`
//!   (`assurance/verification/conformance/estimate/temporal_class_mediation_truth`), on an
//!   oriented class with one completion. From `temporal_mediation_horizons.rs`.
//! * a graph posterior over atoms of either class: the mediated path product `0.8 * 0.55 = 0.44`
//!   of `assurance/verification/conformance/bayesian/known_truth_mixtures` with the
//!   autoregressive atom's mass unidentified at 0.3. From `temporal_class_posterior_known_truth.rs`
//!   and `manufacturing_temporal.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "test scaffolding builds deterministic series and compares closed-form constants"
)]

use std::sync::Arc;

use antecedent::support::SupportGraphClass as G;
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, RefuteSuite,
    StructuralAggregationPolicy, Study, StudyBuilder, StudyResult,
};
use antecedent_core::{
    CausalQuery, CausalSchemaBuilder, Lag, MeasurementSpec, MediationContrast, MediationQuery,
    RoleHint, SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_graph::{TemporalCpdag, TemporalDag, ensure_lagged};
use antecedent_prob::InferenceDiagnostics;

use crate::matrix_harness::{Case, Run};

fn var(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

/// The decomposition cases of a class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    let right_estimator = if case.bayesian() {
        case.estimator == EstimatorId::BayesianTemporalMediation
    } else {
        case.estimator == EstimatorId::TemporalMediation
    };
    if !right_estimator {
        return Err(case.no_design());
    }
    match (case.graph_class(), case.graph_posterior()) {
        (G::TemporalDag | G::TemporalCpdag, true) => posterior(case),
        (G::TemporalDag, false) => pinned_moments(case),
        (G::TemporalCpdag, false) => oriented_class(case),
        _ => Err(case.no_design()),
    }
}

fn report<'a>(
    result: &'a StudyResult,
    id: &str,
) -> Option<&'a antecedent_validate::RefutationReport> {
    result.refutations.iter().find(|r| r.refuter.as_ref() == id)
}

// ---------------------------------------------------------------------------
// TemporalDag: the pinned posterior moments.
// ---------------------------------------------------------------------------

/// Tolerance of the estimate against the pinned posterior mean.
const ATE_TOLERANCE: f64 = 0.02;
/// The placebo mediator carries no mediated effect.
const PLACEBO_TOLERANCE: f64 = 0.05;
/// The random common cause leaves the estimate unchanged.
const RCC_TOLERANCE: f64 = 0.02;

fn moments_fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/bayesian/posterior_moments/expected.json"
    ))
    .unwrap()
}

fn column(fixture: &serde_json::Value, name: &str) -> Vec<f64> {
    fixture["data"][name].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn pinned_moments(case: &Case) -> Result<Run, String> {
    let fixture = moments_fixture();
    let data = TimeSeriesData::from_f64_columns(
        [
            ("t", column(&fixture, "t").as_slice()),
            ("m", &column(&fixture, "m")),
            ("y", &column(&fixture, "o")),
        ],
        1,
    )
    .unwrap();
    let mut graph = TemporalDag::empty();
    let t1 = ensure_lagged(&mut graph, var(0), Lag::from_raw(1)).unwrap();
    let m0 = ensure_lagged(&mut graph, var(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = ensure_lagged(&mut graph, var(2), Lag::CONTEMPORANEOUS).unwrap();
    for (from, to) in [(t1, m0), (t1, y0), (m0, y0)] {
        graph.insert_directed(from, to).unwrap();
    }
    let base = Study::series(data);
    let base = if case.accepted() {
        base.graph(AcceptedGraph::temporal_dag(graph))
    } else {
        base.graph(graph)
    };
    let builder = base.query(CausalQuery::Mediation(
        MediationQuery::binary(var(0), var(2), [var(1)], MediationContrast::Mediated)
            .with_horizons(vec![1])
            .unwrap(),
    ));
    let builder = if case.bayesian() {
        builder.inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(8192).prior_scale(10.0),
        ))
    } else {
        builder
    };
    let builder = builder.bootstrap_replicates(0);
    Ok(Run::new(builder, 1201, |case, result| {
        let pinned = moments_fixture()["posterior"]["10.0"]["mediation"][0].as_f64().unwrap();
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!(
            (ate - pinned).abs() < ATE_TOLERANCE,
            "ate {ate} vs pinned posterior mean {pinned}"
        );
        if case.suite() == RefuteSuite::None {
            return;
        }
        let placebo = report(result, "mediation.placebo_mediator")
            .unwrap_or_else(|| panic!("placebo mediator report missing"));
        assert!(placebo.refuted_ate.abs() < PLACEBO_TOLERANCE, "placebo {}", placebo.refuted_ate);
        let rcc = report(result, "mediation.random_common_cause")
            .unwrap_or_else(|| panic!("random common cause report missing"));
        assert!(
            (rcc.refuted_ate - ate).abs() < RCC_TOLERANCE,
            "random common cause {} vs ate {ate}",
            rcc.refuted_ate
        );
        if case.suite() == RefuteSuite::Full {
            assert!(report(result, "mediation.contiguous_window").is_some());
            if case.bayesian() {
                let post = result.posterior.as_ref().expect("Bayesian posterior");
                assert!(post.prior_sensitivity.is_some(), "prior sensitivity missing");
            }
        } else {
            assert!(
                report(result, "mediation.contiguous_window").is_none(),
                "contiguous window outside the full suite"
            );
        }
    }))
}

// ---------------------------------------------------------------------------
// TemporalCpdag: the confounded mediation law on an oriented class.
// ---------------------------------------------------------------------------

const N: usize = 241;
const A: f64 = 0.8;
const B: f64 = 0.55;
const C_PRIME: f64 = 0.25;

fn class_truth() -> serde_json::Value {
    let truth: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/temporal_class_mediation_truth/expected.json"
    ))
    .unwrap();
    assert!((truth["structural"]["a"].as_f64().unwrap() - A).abs() < 1e-12);
    assert!((truth["structural"]["b"].as_f64().unwrap() - B).abs() < 1e-12);
    assert!((truth["structural"]["direct_c"].as_f64().unwrap() - C_PRIME).abs() < 1e-12);
    truth
}

/// The structural horizon-1 mediated effect, the path product `a * b`.
fn structural_mediated() -> f64 {
    let mediated = class_truth()["horizon_1"]["mediated"].as_f64().unwrap();
    assert!((mediated - A * B).abs() < 1e-12, "fixture mediated effect must be a * b");
    mediated
}

fn col(id: u32, values: Vec<f64>) -> OwnedColumn {
    OwnedColumn::Float64(
        Float64Column::new(
            VariableId::from_raw(id),
            Arc::from(values),
            ValidityBitmap::all_valid(N),
        )
        .unwrap(),
    )
}

fn confounded_mediation_series() -> TimeSeriesData {
    let mut builder = CausalSchemaBuilder::new();
    for (name, hint) in [
        ("t", RoleHint::TreatmentCandidate),
        ("m", RoleHint::Context),
        ("y", RoleHint::OutcomeCandidate),
        ("z", RoleHint::Context),
    ] {
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let confounder: Vec<f64> =
        (0..N).map(|i| if i % 4 == 0 || i % 4 == 1 { 1.0 } else { -1.0 }).collect();
    let treatment: Vec<f64> =
        (0..N).map(|i| confounder[i] + if i % 4 == 0 || i % 4 == 2 { 1.0 } else { -1.0 }).collect();
    let mut mediator = vec![0.0; N];
    let mut outcome = vec![1.0; N];
    for i in 1..N {
        let noise = (i % 5) as f64 - 2.0;
        // Z -> M as well as Z -> Y: omitting Z@-1 biases the path product, not only the
        // direct and total slopes.
        mediator[i] = A * treatment[i - 1] + 0.6 * confounder[i - 1] + 0.15 * noise;
        outcome[i] = 1.0 + C_PRIME * treatment[i - 1] + B * mediator[i] + 5.0 * confounder[i - 1];
    }
    let cols = vec![col(0, treatment), col(1, mediator), col(2, outcome), col(3, confounder)];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: N },
    )
    .unwrap()
}

/// The confounded mediation law as a `TemporalCpdag` whose every edge is oriented: one
/// completion, so each horizon's identified set is that completion's contrast.
fn oriented_mediation_cpdag() -> TemporalCpdag {
    let mut graph = TemporalCpdag::empty();
    let t0 = graph.add_lagged(var(0), Lag::CONTEMPORANEOUS).unwrap();
    let t1 = graph.add_lagged(var(0), Lag::from_raw(1)).unwrap();
    let m0 = graph.add_lagged(var(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(var(2), Lag::CONTEMPORANEOUS).unwrap();
    let z0 = graph.add_lagged(var(3), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = graph.add_lagged(var(3), Lag::from_raw(1)).unwrap();
    graph.insert_directed(z0, t0).unwrap();
    graph.insert_directed(z1, y0).unwrap();
    graph.insert_directed(z1, m0).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_directed(t1, m0).unwrap();
    graph.insert_directed(m0, y0).unwrap();
    graph
}

fn horizon_query(horizons: &[u32]) -> MediationQuery {
    MediationQuery::binary(var(0), var(2), [var(1)], MediationContrast::Mediated)
        .with_horizons(horizons.to_vec())
        .unwrap()
}

/// The horizon-1 slice's identified set brackets the structural mediated effect `a * b` to
/// within `tol` at both ends.
fn assert_horizon_one_mediated(result: &StudyResult, tol: f64) {
    let grid = result.mediation_grid().expect("class mediation grid");
    let slice = grid.slices.iter().find(|slice| slice.horizon == 1).expect("horizon-1 slice");
    let set = slice.identified_set.expect("horizon-1 identified set");
    assert!(
        (set.lower - structural_mediated()).abs() < tol
            && (set.upper - structural_mediated()).abs() < tol,
        "horizon-1 identified set [{}, {}] vs structural a * b = {}",
        set.lower,
        set.upper,
        structural_mediated()
    );
}

fn oriented_class(case: &Case) -> Result<Run, String> {
    // The unvalidated tier reads two horizons; a validated tier runs the per-completion
    // refuters at the first.
    let none = case.suite() == RefuteSuite::None;
    let horizons: &[u32] = if none { &[1, 2] } else { &[1] };
    let base = Study::series(confounded_mediation_series());
    let base = if case.accepted() {
        base.graph(AcceptedGraph::temporal_cpdag(oriented_mediation_cpdag()).unwrap())
    } else {
        base.graph(oriented_mediation_cpdag())
    };
    let bayesian = case.bayesian();
    let (inference, seed) = match (bayesian, none) {
        (false, true) => (InferenceMode::Frequentist, 27),
        (false, false) => (InferenceMode::Frequentist, 29),
        (true, true) => (InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(32)), 31),
        (true, false) => (InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(16)), 33),
    };
    let builder = base
        .query(CausalQuery::Mediation(horizon_query(horizons)))
        .inference(inference)
        .bootstrap_replicates(0);
    Ok(Run::new(builder, seed, move |case, result| {
        let tol = if bayesian { 0.08 } else { 1e-6 };
        assert_horizon_one_mediated(result, tol);
        let grid = result.mediation_grid().expect("class mediation grid");
        if case.suite() == RefuteSuite::None {
            assert_eq!(grid.slices.len(), 2);
            assert!(grid.slices.iter().all(|slice| {
                slice
                    .identified_set
                    .is_some_and(|set| set.lower.is_finite() && set.lower <= set.upper)
            }));
            assert!(result.estimate().as_effect().unwrap().ate.is_nan());
            if !bayesian {
                assert!(result.mediation().is_none());
            }
            return;
        }
        assert!(
            result
                .refutations
                .iter()
                .any(|report| report.refuter.as_ref().starts_with("horizon.1.completion.")),
            "per-completion refuters must run"
        );
        if !bayesian {
            // One horizon whose completions all fit the same mediation design: the identified
            // set is that one contrast, and it is published as the scalar estimate beside it.
            let ate = result.estimate().as_effect().unwrap().ate;
            assert!((ate - structural_mediated()).abs() < 1e-6, "estimate {ate}");
            assert!(result.mediation().is_some());
            assert!(
                grid.slices[0]
                    .identified_set
                    .is_some_and(|set| set.lower.to_bits() == ate.to_bits()
                        && set.upper.to_bits() == ate.to_bits())
            );
        }
    }))
}

// ---------------------------------------------------------------------------
// A graph posterior over atoms of the class.
// ---------------------------------------------------------------------------

fn known_truth() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ))
    .unwrap()
}

fn floats(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

/// `T` (sinusoid) -> `M_t = 0.8 T_{t-1}`, `Y_t = 0.25 T_{t-1} + 0.55 M_t`.
fn mediation_series(n: usize) -> TimeSeriesData {
    let (mut t, mut m, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for (i, slot) in t.iter_mut().enumerate() {
        *slot = (0.071 * i as f64).sin() + 0.35 * (0.137 * i as f64).cos();
    }
    for i in 1..n {
        m[i] = 0.8 * t[i - 1] + 0.12 * (0.43 * i as f64).sin();
        y[i] = 0.25 * t[i - 1] + 0.55 * m[i] + 0.09 * (0.29 * i as f64).cos();
    }
    TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())],
        1,
    )
    .unwrap()
}

/// Atoms read from the fixture's masks: the identified lag-one graph and the autoregressive
/// graph that stays unidentified (`NotCertified`).
fn fixture_posterior(
    kind: Option<GraphPosteriorAtomKind>,
    pin: &serde_json::Value,
    variables: usize,
) -> GraphPosterior {
    let weights = floats(&pin["posterior_weights"]);
    let contemporaneous = [
        pin["identified_atom"]["contemporaneous_mask"].as_u64().unwrap(),
        pin["unidentified_atom"]["contemporaneous_mask"].as_u64().unwrap(),
    ];
    let lags = [
        pin["identified_atom"]["lag_mask"].as_u64().unwrap(),
        pin["unidentified_atom"]["lag_mask"].as_u64().unwrap(),
    ];
    let cells = variables * variables;
    let mut posterior = GraphPosterior::from_atoms(
        variables,
        weights.clone(),
        contemporaneous.to_vec(),
        vec![0.0; cells],
        vec![0.0; cells],
        SamplingSummary {
            ess: 1.0 / weights.iter().map(|w| w * w).sum::<f64>(),
            diagnostics: InferenceDiagnostics::analytic("temporal_class_posterior_known_truth"),
            rejected_invalid: 0,
        },
    )
    .unwrap();
    if let Some(kind) = kind {
        posterior = posterior.with_atom_kind(kind);
    }
    posterior
        .with_lagged_marginals(1, floats(&pin["lagged_edge_marginals"]))
        .unwrap()
        .with_lag_masks(lags.to_vec())
        .unwrap()
}

fn has_structural_aggregation_policy(result: &StudyResult) -> bool {
    result.diagnostics.iter().any(|diagnostic| {
        diagnostic.code.as_ref() == "estimate.graph_posterior.structural_aggregation"
            && diagnostic.fields.iter().any(|(key, value)| {
                key.as_ref() == "policy"
                    && value.as_ref()
                        == StructuralAggregationPolicy::SameEstimandWeightedMean.as_str()
            })
    })
}

#[allow(
    clippy::if_not_else,
    reason = "The order follows the independent fixture cases, with their matching oracle first."
)]
fn posterior(case: &Case) -> Result<Run, String> {
    let fixture = known_truth();
    let pin = &fixture["temporal_mediation"];
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let dag = case.graph_class() == G::TemporalDag;
    let kind = if dag { None } else { Some(GraphPosteriorAtomKind::Cpdag) };
    let (inference, seed): (InferenceMode, u64) = match (case.bayesian(), dag) {
        (false, _) => (InferenceMode::Frequentist, if dag { 43 } else { 91 }),
        (true, false) => (
            InferenceMode::Bayesian(
                BayesianConfig::conjugate().n_draws(256).prior_scale(1_000_000.0),
            ),
            91,
        ),
        (true, true) => (
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(2048).prior_scale(10.0)),
            pin["seed"].as_u64().unwrap(),
        ),
    };
    let query = MediationQuery::binary(var(0), var(2), [var(1)], MediationContrast::Mediated);
    let builder: StudyBuilder = Study::series(mediation_series(n))
        .graph_posterior(fixture_posterior(kind, pin, 3))
        .query(CausalQuery::Mediation(query))
        .inference(inference)
        .bootstrap_replicates(0);
    Ok(Run::new(builder, seed, move |case, result| {
        let fixture = known_truth();
        let pin = &fixture["temporal_mediation"];
        let effect_truth = pin["expected_effect_given_identified"].as_f64().unwrap();
        let unidentified_truth = pin["expected_unidentified_mass"].as_f64().unwrap();
        let band = pin["effect_abs_tolerance"].as_f64().unwrap();
        // The mediated path product 0.8 * 0.55 = 0.44.
        let tolerance = if !dag {
            band
        } else if case.bayesian() {
            band.min(0.012)
        } else {
            band.min(0.015)
        };
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!((ate - effect_truth).abs() < tolerance, "mediated {ate} vs {effect_truth}");
        // A Bayesian DBN mediation publishes its mixed posterior, which carries the unidentified
        // mass (checked below); the frequentist result carries the structured mixture.
        let Some(mixture) = result.structural_response.as_ref() else {
            assert!(case.bayesian() && dag, "structured posterior mass");
            let post = result.posterior.as_ref().expect("DBN mediation mixture posterior");
            assert!((post.unidentified_mass - unidentified_truth).abs() < 1e-12);
            return;
        };
        assert!(
            (mixture.unidentified_mass - unidentified_truth).abs() < 1e-12,
            "unidentified mass"
        );
        if !dag {
            return;
        }
        // The one identified atom carries the mediated effect; the autoregressive atom is
        // unidentified and its mass is a structured field.
        assert!((mixture.identified_mass - pin["identified_mass"].as_f64().unwrap()).abs() < 1e-12);
        assert!(mixture.unevaluable_mass.abs() < 1e-15);
        assert_eq!(mixture.atoms.len(), 2);
        assert_eq!(mixture.atoms.iter().filter(|atom| atom.value.is_some()).count(), 1);
        if case.bayesian() || case.suite() == RefuteSuite::None {
            assert!(
                has_structural_aggregation_policy(result),
                "the aggregation policy is disclosed"
            );
        }
        let components = result.mediation().expect("mediation envelope");
        assert!((components.effect.ate - ate).abs() < 1e-12);
        if !case.bayesian() {
            // Ordinary least squares product-of-coefficients identity on the shared regressors.
            let (total, direct, mediated) = (
                components.total.unwrap(),
                components.direct.unwrap(),
                components.mediated.unwrap(),
            );
            assert!((total - (direct + mediated)).abs() < 1e-9, "{total} vs {direct} + {mediated}");
            assert!((mediated - ate).abs() < 1e-12);
        } else {
            let post = result.posterior.as_ref().expect("DBN mediation mixture posterior");
            assert!((post.unidentified_mass - unidentified_truth).abs() < 1e-12);
        }
        if case.suite() == RefuteSuite::None {
            return;
        }
        assert!(
            result.diagnostics.iter().any(|d| d.code.as_ref() == "refute.envelope.effect_mixture"),
            "mediation refuters mix across the contributing atoms"
        );
        if case.bayesian() {
            assert!(!result.predictive_checks.is_empty());
            if case.suite() == RefuteSuite::Full {
                assert!(result.posterior.as_ref().unwrap().prior_sensitivity.is_some());
            }
        } else {
            assert!(report(result, "mediation.placebo_mediator").is_some(), "placebo-mediator");
            assert!(report(result, "mediation.random_common_cause").is_some(), "RCC");
            assert_eq!(
                report(result, "mediation.contiguous_window").is_some(),
                case.suite() == RefuteSuite::Full
            );
        }
    }))
}
