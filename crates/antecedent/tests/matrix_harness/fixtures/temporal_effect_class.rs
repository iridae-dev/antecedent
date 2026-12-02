//! Pulse and single-step sustained effects on a supplied or accepted `TemporalCpdag` and
//! `TemporalPag`: a stationary class whose completions are enumerated, each identified completion
//! estimated, and the effect the mixture of the identified ones.
//!
//! * `TemporalCpdag`, frequentist: the two-completion law of
//!   `assurance/verification/conformance/estimate/temporal_class_envelope` (the pinned mixture),
//!   from `temporal_class_envelope_numeric_pins.rs`.
//! * `TemporalCpdag`, Bayesian: the noise-free law of
//!   `assurance/verification/conformance/bayesian/temporal_class_envelope`, whose completions mix
//!   under the caller's class prior to the pinned effect, from `temporal_class_bayesian_envelope.rs`.
//! * `TemporalPag`, frequentist: the seven-completion identified PAG of
//!   `assurance/verification/conformance/estimate/temporal_class_envelope/identified_pag.json`
//!   (six identified completions at two lag-one effects), from
//!   `temporal_class_envelope_numeric_pins.rs`.
//! * `TemporalPag`, Bayesian: the mixed-identification PAG of the same Bayesian pin
//!   (`temporal_pag_mixed_identification`), whose unidentified completion keeps its prior mass,
//!   from `temporal_class_bayesian_envelope.rs`.
//!
//! The pulse and the sustained window at one lag name the same estimand, so the sources that
//! pin both queries on one design share one truth. The Bayesian PAG truth is the committed pin;
//! the source's per-completion hand derivation of that pin is not repeated.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::sync::Arc;

use antecedent::support::{SupportGraphClass as G, SupportQuery as Q};
use antecedent::{
    AcceptedGraph, BayesianConfig, ClassPrior, EstimatorId, InferenceMode, RefuteSuite, Study,
};
use antecedent_core::{
    CausalQuery, CausalSchemaBuilder, Lag, MeasurementSpec, RoleHint, SmallRoleSet,
    TemporalEffectQuery, TemporalPolicy, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_graph::{Endpoint, MarkedEdge, MiddleMark, TemporalCpdag, TemporalPag};

use crate::matrix_harness::{Case, Run};

fn continuous_schema(names: &[&str]) -> antecedent_core::CausalSchema {
    let mut builder = CausalSchemaBuilder::new();
    for name in names {
        builder
            .add_variable(
                *name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    builder.build().unwrap()
}

fn regular_series(names: &[&str], columns: Vec<Vec<f64>>) -> TimeSeriesData {
    let n = columns[0].len();
    let schema = continuous_schema(names);
    let columns = columns
        .into_iter()
        .enumerate()
        .map(|(k, values)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(u32::try_from(k).unwrap()),
                    Arc::from(values),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

/// The pulse at lag one or the single-step sustained window at lag one, at one horizon.
fn class_query(case: &Case, horizon: u32) -> Result<CausalQuery, String> {
    let (treatment, outcome) = (VariableId::from_raw(0), VariableId::from_raw(1));
    let mut query = match case.query() {
        Q::PulseEffect => {
            let mut q = TemporalEffectQuery::pulse(treatment, outcome, 1.0);
            q.policy = TemporalPolicy::pulse(-1);
            q
        }
        Q::SustainedEffect => {
            let mut q = TemporalEffectQuery::sustained(treatment, outcome, 0, 1.0);
            q.policy = TemporalPolicy::sustained(-1, -1);
            q
        }
        _ => return Err(case.no_design()),
    };
    query.horizon_steps = horizon;
    Ok(CausalQuery::TemporalEffect(query))
}

/// The explicit or accepted `TemporalCpdag` and `TemporalPag` cases of a pulse or sustained
/// query.
pub fn prepare(case: &Case) -> Result<Run, String> {
    match (case.graph_class(), case.bayesian(), case.estimator) {
        (G::TemporalCpdag, false, EstimatorId::TemporalLinearAdjustment) => cpdag_frequentist(case),
        (G::TemporalCpdag, true, EstimatorId::BayesianTemporalGcomp) => cpdag_bayesian(case),
        (G::TemporalPag, false, EstimatorId::TemporalLinearAdjustment) => pag_frequentist(case),
        (G::TemporalPag, true, EstimatorId::BayesianTemporalGcomp) => pag_bayesian(case),
        _ => Err(case.no_design()),
    }
}

fn has_diagnostic(result: &antecedent::StudyResult, code: &str) -> bool {
    result.diagnostics.iter().any(|d| d.code.as_ref() == code)
}

// ---------------------------------------------------------------------------
// TemporalCpdag, frequentist.
// ---------------------------------------------------------------------------

fn frequentist_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/temporal_class_envelope/expected.json"
    ))
    .unwrap()
}

fn frequentist_series(pin: &serde_json::Value) -> TimeSeriesData {
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    for i in 0..n {
        z[i] = if i % 2 == 0 { 0.0 } else { 1.0 };
        t[i] = 0.3 + 0.4 * z[i] + 0.05 * ((i as f64) * 0.017).sin();
        if i > 0 {
            y[i] = 1.0 + 2.0 * t[i - 1] + 0.5 * z[i - 1];
        }
    }
    regular_series(&["t", "y", "z"], vec![t, y, z])
}

/// `z@-1 — t@-1` with both → `y@0`: one completion adjusts for `z`, the other treats `z` as a
/// mediator.
fn two_completion_cpdag() -> TemporalCpdag {
    let mut g = TemporalCpdag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = g.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    g.insert_directed(z1, y0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g.insert_undirected(z1, t1).unwrap();
    g
}

fn cpdag_frequentist(case: &Case) -> Result<Run, String> {
    let pin = frequentist_pin();
    let horizon = u32::try_from(pin["query"]["horizon_steps"].as_u64().unwrap()).unwrap();
    let query = class_query(case, horizon)?;
    let base = Study::series(frequentist_series(&pin));
    let builder = if case.accepted() {
        base.graph(AcceptedGraph::from(two_completion_cpdag()))
    } else {
        base.graph(two_completion_cpdag())
    };
    let builder = builder.query(query).bootstrap_replicates(0);
    Ok(Run::new(builder, 1, |case, result| {
        let pin = frequentist_pin();
        let section = &pin["cpdag"];
        let expected = section["pulse"]["ate"].as_f64().unwrap();
        let tol = section["pulse"]["absolute_tolerance"].as_f64().unwrap();
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!((ate - expected).abs() < tol, "ate {ate} vs {expected}");
        if case.suite() != RefuteSuite::None {
            // The refuters run on each completion and mix.
            assert!(
                has_diagnostic(result, "refute.envelope.effect_mixture"),
                "refuters must be mixed across completions"
            );
        }
    }))
}

// ---------------------------------------------------------------------------
// TemporalCpdag, Bayesian.
// ---------------------------------------------------------------------------

fn bayesian_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/bayesian/temporal_class_envelope/expected.json"
    ))
    .unwrap()
}

fn bayesian_law_series(n: usize) -> TimeSeriesData {
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    for i in 0..n {
        z[i] = if i % 2 == 0 { 0.0 } else { 1.0 };
        t[i] = 0.3 + 0.4 * z[i] + 0.05 * ((i as f64) * 0.017).sin();
        if i > 0 {
            y[i] = 1.0 + 2.0 * t[i - 1] + 0.5 * z[i.saturating_sub(1)];
        }
    }
    regular_series(&["t", "y", "z"], vec![t, y, z])
}

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64))
}

fn cpdag_bayesian(case: &Case) -> Result<Run, String> {
    let pin = bayesian_pin();
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let ordered: Vec<f64> = pin["class_prior_ordered"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m.as_f64().unwrap())
        .collect();
    let query = class_query(case, 1)?;
    let base = Study::series(bayesian_law_series(n));
    let builder = if case.accepted() {
        base.graph(AcceptedGraph::temporal_cpdag(two_completion_cpdag()).unwrap())
    } else {
        base.graph(two_completion_cpdag())
    };
    let builder = builder
        .query(query)
        .inference(bayes())
        .class_prior(ClassPrior::from_ordered(ordered).unwrap())
        .bootstrap_replicates(0);
    Ok(Run::new(builder, 7, |_, result| {
        let pin = bayesian_pin();
        let truth = &pin["assertions"]["with_class_prior"];
        let effect = truth["pulse_effect"].as_f64().unwrap();
        let tol = truth["pulse_effect_tolerance"].as_f64().unwrap();
        assert!(result.posterior.is_some());
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!((ate - effect).abs() < tol, "mixed effect {ate} vs known truth {effect}");
        let structural = result.structural_response.as_ref().expect("structural envelope");
        assert_eq!(
            structural.weight_basis,
            antecedent::result::StructuralWeightBasis::CallerSuppliedClassPrior
        );
        assert!(structural.unidentified_mass.abs() < 1e-9);
    }))
}

// ---------------------------------------------------------------------------
// TemporalPag, frequentist: the identified multi-completion PAG.
// ---------------------------------------------------------------------------

fn identified_pag_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/temporal_class_envelope/identified_pag.json"
    ))
    .unwrap()
}

/// The deterministic series of `identified_pag.json` (`law`).
fn identified_pag_series(pin: &serde_json::Value) -> TimeSeriesData {
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let names: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let mut cols = vec![vec![0.0; n]; names.len()];
    let [t, y, z, m, v] = [0, 1, 2, 3, 4];
    for i in 0..n {
        let x = i as f64;
        cols[z][i] = (0.37 * x).sin() + 0.5 * (1.3 * x).cos();
        cols[t][i] = 0.6 * cols[z][i] + 0.8 * (0.23 * x + 0.4).sin();
        cols[v][i] = 0.5 * cols[t][i] + (0.41 * x).cos();
        cols[m][i] = 0.7 * cols[z][i] + 0.6 * (0.29 * x + 0.2).cos();
        if i > 0 {
            cols[y][i] = 1.0 + 2.0 * cols[t][i - 1] + 1.5 * cols[m][i - 1] + 0.3 * (0.53 * x).sin();
        }
    }
    regular_series(&names, cols)
}

/// The `TemporalPag` a numeric pin describes, built from its `marked_edges`.
fn identified_pag(pin: &serde_json::Value) -> TemporalPag {
    let names: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let mark = |m: &str| match m {
        "tail" => Endpoint::Tail,
        "arrow" => Endpoint::Arrow,
        "circle" => Endpoint::Circle,
        other => panic!("unknown endpoint {other}"),
    };
    let node = |g: &mut TemporalPag, name: &str, lag: &serde_json::Value| {
        let var = u32::try_from(names.iter().position(|c| *c == name).unwrap()).unwrap();
        let lag = Lag::from_raw(u32::try_from(lag.as_u64().unwrap()).unwrap());
        g.add_lagged(VariableId::from_raw(var), lag).unwrap()
    };
    let mut graph = TemporalPag::empty();
    for edge in pin["marked_edges"].as_array().unwrap() {
        let a = node(&mut graph, edge[0].as_str().unwrap(), &edge[1]);
        let b = node(&mut graph, edge[2].as_str().unwrap(), &edge[3]);
        graph
            .insert_marked(MarkedEdge {
                a,
                b,
                at_a: mark(edge[4].as_str().unwrap()),
                at_b: mark(edge[5].as_str().unwrap()),
                middle: MiddleMark::Empty,
            })
            .unwrap();
    }
    graph
}

fn pag_frequentist(case: &Case) -> Result<Run, String> {
    let pin = identified_pag_pin();
    let horizon = u32::try_from(pin["query"]["horizon_steps"].as_u64().unwrap()).unwrap();
    let query = class_query(case, horizon)?;
    let base = Study::series(identified_pag_series(&pin));
    let builder = if case.accepted() {
        base.graph(AcceptedGraph::from(identified_pag(&pin)))
    } else {
        base.graph(identified_pag(&pin))
    };
    let builder = builder.query(query).bootstrap_replicates(0);
    Ok(Run::new(builder, 1, |case, result| {
        let pin = identified_pag_pin();
        let expected = pin["pulse_ate"].as_f64().unwrap();
        let tol = pin["absolute_tolerance"].as_f64().unwrap();
        let id = &pin["identification"];
        let masses = format!(
            "identified_mass={}, unidentified_mass={}",
            id["identified_mass"].as_f64().unwrap(),
            id["unidentified_mass"].as_f64().unwrap()
        );
        assert_eq!(format!("{:?}", result.identification.status), id["status"].as_str().unwrap());
        assert!(
            result.diagnostics.iter().any(|d| {
                d.code.as_ref() == "identify.temporal_pag.envelope" && d.message.contains(&masses)
            }),
            "envelope masses {masses}: {:?}",
            result.diagnostics
        );
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!((ate - expected).abs() < tol, "mixture {ate} vs numpy reference {expected}");
        // Without replicates the mixture's standard error is withheld and says so.
        assert!(
            has_diagnostic(result, "estimate.envelope.se_omits_between_atom_variance"),
            "zero replicates must disclose the missing SE"
        );
        if case.suite() != RefuteSuite::None {
            assert!(
                has_diagnostic(result, "refute.envelope.effect_mixture"),
                "refuters mix across completions"
            );
        }
    }))
}

// ---------------------------------------------------------------------------
// TemporalPag, Bayesian: the mixed-identification PAG.
// ---------------------------------------------------------------------------

/// Shielded `z o-o t` with `r@-1 -> {z, t}@-1` and both -> `y@0`: the `z -> t` and `z <-> t`
/// completions identify by adjusting `z@-1`; the `t -> z` completion does not (its causal path
/// starts with an invisible edge), so its class-prior mass stays unidentified.
fn mixed_id_pag() -> TemporalPag {
    let mut g = TemporalPag::empty();
    let t1 = g.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = g.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = g.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    let r1 = g.add_lagged(VariableId::from_raw(3), Lag::from_raw(1)).unwrap();
    g.insert_directed(r1, z1).unwrap();
    g.insert_directed(r1, t1).unwrap();
    g.insert_circle_circle_with_middle(z1, t1, MiddleMark::Empty).unwrap();
    g.insert_directed(z1, y0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g
}

/// Raw `[t, y, z, r]` columns of the noise-free mixed-identification law.
fn mixed_id_series(n: usize) -> TimeSeriesData {
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut r = vec![0.0; n];
    for i in 0..n {
        r[i] = ((i as f64) * 0.29).sin();
        z[i] = 0.4 * r[i] + ((i as f64) * 0.13).cos();
        t[i] = 0.3 + 0.5 * r[i] + 0.2 * z[i];
        if i > 0 {
            y[i] = 1.0 + 2.0 * t[i - 1] + 0.6 * z[i - 1];
        }
    }
    TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice()), ("r", r.as_slice())],
        1,
    )
    .unwrap()
}

fn pag_bayesian(case: &Case) -> Result<Run, String> {
    let pin = bayesian_pin();
    let truth = &pin["temporal_pag_mixed_identification"];
    let n = usize::try_from(truth["n"].as_u64().unwrap()).unwrap();
    let seed = truth["seed"].as_u64().unwrap();
    let masses: Vec<f64> = truth["class_prior_ordered"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m.as_f64().unwrap())
        .collect();
    let query = class_query(case, 1)?;
    let base = Study::series(mixed_id_series(n));
    let builder = if case.accepted() {
        base.graph(AcceptedGraph::temporal_pag(mixed_id_pag()))
    } else {
        base.graph(mixed_id_pag())
    };
    let builder = builder
        .query(query)
        .inference(bayes())
        .class_prior(ClassPrior::from_ordered(masses).unwrap())
        .bootstrap_replicates(0);
    Ok(Run::new(builder, seed, |case, result| {
        let pin = bayesian_pin();
        let truth = &pin["temporal_pag_mixed_identification"];
        let tol = truth["absolute_tolerance"].as_f64().unwrap();
        let identified_mass = truth["identified_mass"].as_f64().unwrap();
        let unidentified_mass = truth["unidentified_mass"].as_f64().unwrap();
        // A unit pulse (or single-step sustained shift) of t at lag 1 moves y by 2.
        let effect = if case.query() == Q::SustainedEffect {
            truth["sustained_single_step_effect"].as_f64().unwrap()
        } else {
            truth["pulse_effect"].as_f64().unwrap()
        };
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!((ate - effect).abs() < tol, "effect {ate} vs known truth {effect}");
        let structural = result.structural_response.as_ref().expect("structural envelope");
        assert!((structural.identified_mass - identified_mass).abs() < 1e-9);
        assert!((structural.unidentified_mass - unidentified_mass).abs() < 1e-9);
        let unidentified_atoms = structural
            .atoms
            .iter()
            .filter(|atom| atom.status == antecedent_core::IdentificationStatus::NotIdentified)
            .count() as u64;
        assert_eq!(unidentified_atoms, truth["unidentified_completions"].as_u64().unwrap());
        let mixed = result.posterior.as_ref().expect("mixed posterior");
        assert!(
            (mixed.unidentified_mass - unidentified_mass).abs() < 1e-9,
            "mass must not be renormalized"
        );
    }))
}
