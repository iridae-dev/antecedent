//! The conditional effect of a binary treatment on a DAG, against laws whose modifier-specific
//! effects are stated in closed form. Four designs, by structure and estimator:
//!
//! * an explicit or accepted DAG with the frequentist conditional adjustment, factored from
//!   `supported_static_cells.rs`: `Y = 1 + 2T + 0.5 T W` with `W = i mod 5` over 200 rows (mean
//!   exactly 2), so the modifier-averaged effect is 3
//!   (`assurance/verification/conformance/context/conditional_effect`); the interaction fit
//!   reproduces it to round-off;
//! * an explicit or accepted DAG with the Bayesian conditional estimator, factored from
//!   `prepared_analysis.rs`: the same law over 120 rows (mean `W` exactly 2), pinned in
//!   `assurance/verification/conformance/bayesian/conditional_effect`; the noise-free table
//!   leaves only prior shrinkage and draw noise, and the posterior mean must differ from the
//!   frequentist fit it is compared with;
//! * the Bayesian quadratic-basis g-computation, factored from `bayesian_static_known_truth.rs`:
//!   the noise-free law `y = 2 t + z + t z` on the confounded static design, whose effect at the
//!   modifier value `z` is `2 + z`, read row by row;
//! * a graph posterior over `[t, y, z]`, factored from `supported_static_cells.rs`: a direct atom
//!   (`t -> y`), an adjusted atom (`z -> t`, `z -> y`, `t -> y`) and an unidentified atom
//!   (`y -> t`), weighted 0.5, 0.3 and 0.2 on the design of
//!   `assurance/verification/conformance/bayesian/known_truth_mixtures` (`Y = 2T + 2Z`, the
//!   modifier enters every atom's interaction model, so both identified atoms recover the
//!   structural slope 2 and the reversed atom's mass stays unidentified).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, EstimatorSpec, InferenceMode, RefuteSuite, Study,
    StudyBuilder, StudyResult,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, CausalSchemaBuilder, ConditionalEffectQuery, ExecutionContext,
    IdentificationStatus, MeasurementSpec, ResponseValue, RoleHint, SmallRoleSet, ValueType,
    VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_discovery::{GraphPosterior, SamplingSummary, set_edge};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_prob::InferenceDiagnostics;
use antecedent_validate::RefutationReport;

use crate::matrix_harness::{Case, Run};

#[allow(
    clippy::duplicate_mod,
    reason = "The two fixture families use the same known-truth cells in separate namespaces."
)]
#[path = "../../known_truth_cells/mod.rs"]
mod cells;

fn json(text: &str) -> serde_json::Value {
    serde_json::from_str(text).unwrap()
}

fn dag(n: u32, edges: &[(u32, u32)]) -> Dag {
    let mut dag = Dag::with_variables(n);
    for &(s, t) in edges {
        dag.insert_directed(DenseNodeId::from_raw(s), DenseNodeId::from_raw(t)).unwrap();
    }
    dag
}

/// The explicit or accepted DAG the case names, bound to the builder.
fn bind(builder: StudyBuilder, graph: Dag, case: &Case) -> StudyBuilder {
    if case.accepted() { builder.graph(AcceptedGraph::from(graph)) } else { builder.graph(graph) }
}

fn conditional_query() -> ConditionalEffectQuery {
    ConditionalEffectQuery::try_new(
        AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
            .with_effect_modifiers([VariableId::from_raw(2)]),
    )
    .unwrap()
}

fn report<'a>(result: &'a StudyResult, name: &str) -> &'a RefutationReport {
    result.refutations.iter().find(|r| r.refuter.as_ref() == name).unwrap_or_else(|| {
        panic!(
            "{name} must run; got {:?}",
            result.refutations.iter().map(|r| r.refuter.as_ref()).collect::<Vec<_>>()
        )
    })
}

fn bayes(n_draws: usize, prior_scale: f64) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(n_draws).prior_scale(prior_scale))
}

/// The conditional cases of a DAG.
pub fn prepare(case: &Case) -> Result<Run, String> {
    match (case.graph_posterior(), case.bayesian(), case.estimator) {
        (false, false, EstimatorId::ConditionalLinearAdjustment) => Ok(linear(case)),
        (false, true, EstimatorId::BayesianConditional) => Ok(bayesian_conditional(case)),
        (false, true, EstimatorId::BayesianBasisGcomp) => Ok(basis_gcomp(case)),
        (true, false, EstimatorId::ConditionalLinearAdjustment)
        | (true, true, EstimatorId::BayesianConditional) => Ok(mixture(case)),
        _ => Err(case.no_design()),
    }
}

// ---------------------------------------------------------------------------
// Frequentist conditional adjustment on an explicit or accepted DAG.
// ---------------------------------------------------------------------------

/// Cheap runs overlap and the E-value; full refits the interaction model under the effect
/// refuters.
fn linear(case: &Case) -> Run {
    let expected = json(include_str!(
        "../../../../../assurance/verification/conformance/context/conditional_effect/expected.json"
    ));
    let target = expected["ate_target"].as_f64().unwrap();
    let tolerance = expected["ate_tol"].as_f64().unwrap();
    let n = 200;
    let t: Vec<f64> = (0..n).map(|i| f64::from(i % 2)).collect();
    let w: Vec<f64> = (0..n).map(|i| f64::from(i % 5)).collect();
    let y: Vec<f64> = t.iter().zip(&w).map(|(t, w)| 1.0 + 2.0 * t + 0.5 * t * w).collect();
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("w", w.as_slice()),
    ])
    .unwrap();
    let builder = bind(Study::tabular(data), dag(3, &[(0, 1), (2, 1)]), case)
        .query(CausalQuery::ConditionalEffect(conditional_query()))
        .inference(InferenceMode::Frequentist)
        .bootstrap_replicates(0);
    Run::new(builder, 4, move |case, result| {
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!((ate - target).abs() < tolerance, "{ate}");
        // The design is exactly linear (mean modifier exactly 2), so the interaction fit
        // reproduces the analytic effect to round-off, far inside the fixture's band.
        assert!((ate - target).abs() < 1e-8, "exact linear design drifted from {target}: {ate}");
        match case.suite() {
            RefuteSuite::None => assert!(result.refutations.is_empty()),
            RefuteSuite::Cheap => {
                report(result, "sensitivity.evalue");
                assert!(
                    result.refutations.iter().any(|r| r.refuter.as_ref().starts_with("overlap")),
                    "cheap must assess overlap"
                );
            }
            _ => {
                report(result, "sensitivity.evalue");
                let rcc = report(result, "random.common_cause");
                assert!(
                    (rcc.original_ate - ate).abs() < 1e-9,
                    "full must refit the interaction scalar that was supported"
                );
                assert!(
                    (rcc.refuted_ate - rcc.original_ate).abs() < tolerance,
                    "an irrelevant common cause moved the effect to {}",
                    rcc.refuted_ate
                );
                report(result, "placebo.treatment");
            }
        }
    })
}

// ---------------------------------------------------------------------------
// Bayesian conditional estimator on an explicit or accepted DAG.
// ---------------------------------------------------------------------------

/// The deterministic three-column table of the law `Y = 1 + 2T + 0.5 T W`, `W = i mod 5`.
fn interaction_table() -> TabularData {
    let n = 120usize;
    let mut b = CausalSchemaBuilder::new();
    for name in ["t", "y", "w"] {
        b.add_variable(
            name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let t: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
    let w: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
    let y: Vec<f64> =
        t.iter().zip(w.iter()).map(|(&ti, &wi)| 1.0 + 2.0 * ti + 0.5 * ti * wi).collect();
    let column = |id: u32, values: Vec<f64>| {
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(id),
                Arc::from(values),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        )
    };
    let cols = vec![column(0, t), column(1, y), column(2, w)];
    TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap())
}

fn bayesian_conditional(case: &Case) -> Run {
    let pin = json(include_str!(
        "../../../../../assurance/verification/conformance/bayesian/conditional_effect/expected.json"
    ));
    let data = interaction_table();
    let graph = || dag(3, &[(0, 1), (2, 1)]);
    let builder = if case.accepted() {
        Study::tabular(data.clone()).graph(AcceptedGraph::dag(graph()))
    } else {
        Study::tabular(data.clone()).graph(graph())
    }
    .query(CausalQuery::ConditionalEffect(conditional_query()))
    .estimator(EstimatorSpec::Default(EstimatorId::BayesianConditional))
    .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(512)));
    Run::new(builder, 12, move |case, result| {
        // The frequentist comparison run is the noise-free interaction regression: it recovers
        // the structural average 2 + 0.5 * mean(W) exactly.
        let ctx = ExecutionContext::for_tests(12);
        let frequentist = Study::tabular(data.clone())
            .graph(graph())
            .query(CausalQuery::ConditionalEffect(conditional_query()))
            .refute(RefuteSuite::None)
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap();
        let effect = pin["effect"].as_f64().unwrap();
        let frequentist_ate = frequentist.estimate().as_effect().unwrap().ate;
        assert!((frequentist_ate - effect).abs() < 1e-8, "frequentist {frequentist_ate}");
        let ate = result.estimate().as_effect().unwrap().ate;
        let deviation = (ate - effect).abs();
        assert!(deviation < pin["tolerance"].as_f64().unwrap());
        // The fixture is noise-free, so only prior shrinkage and draw noise remain (< 0.02).
        assert!(deviation < 0.03, "deviation {deviation}");
        assert_ne!(ate.to_bits(), frequentist_ate.to_bits());
        assert!(result.posterior.is_some());
        if case.suite() == RefuteSuite::None {
            assert!(result.refutations.is_empty());
            assert!(result.predictive_checks.is_empty());
        } else {
            assert!(
                result.refutations.iter().any(|r| r.refuter.as_ref() == "sensitivity.evalue"),
                "cheap/full must run the E-value on the conditional scalar"
            );
            assert!(!result.predictive_checks.is_empty());
        }
        if case.suite() == RefuteSuite::Full {
            assert!(result.posterior.as_ref().unwrap().prior_sensitivity.is_some());
        }
    })
}

// ---------------------------------------------------------------------------
// Bayesian quadratic-basis g-computation on an explicit or accepted DAG.
// ---------------------------------------------------------------------------

/// Mean of at least 2 000 posterior draws of a posterior with sd at most 1e-2, six standard
/// errors, plus the prior-shrinkage bound.
const DRAW_MEAN_TOLERANCE: f64 = 6.0 * 1e-2 / 44.721_359_549_995_79 + 1e-6;

/// `y = 2 t + z + t z`: the effect of `t` at modifier value `z` is `2 + z`.
fn interaction_law(t: f64, z: f64) -> f64 {
    2.0 * t + z + t * z
}

/// The prior scale 1000 shrinks the coefficients by less than 1e-6 relative to the Gram
/// diagonal and the residual prior floors the posterior sd far below 1e-2, so every row's
/// conditional effect sits within [`DRAW_MEAN_TOLERANCE`] of `2 + z`.
fn basis_gcomp(case: &Case) -> Run {
    let design =
        cells::Design { main: cells::table_with(interaction_law), ..cells::Design::confounded() };
    let graph = cells::dag_of(design.n_vars, &design.atom_a);
    let builder = bind(Study::tabular(design.main.clone()), graph, case)
        .query(CausalQuery::ConditionalEffect(conditional_query()))
        .estimator(EstimatorSpec::Default(EstimatorId::BayesianBasisGcomp))
        .inference(bayes(4_000, 1_000.0));
    Run::new(builder, 47, move |_, result| {
        // tau(z) = 2 + z, and the modifier is balanced (60 rows at each of -1 and 1), so the
        // modifier-averaged conditional effect is 2.
        let table_rows = cells::rows();
        let averaged =
            table_rows.iter().map(|row| 2.0 + row.z).sum::<f64>() / table_rows.len() as f64;
        assert!((averaged - 2.0).abs() < 1e-12);
        let effect = result.estimate().as_effect().unwrap();
        let cate = effect.heterogeneity.cate.as_ref().expect("row conditional effects");
        assert_eq!(cate.len(), table_rows.len());
        for (value, row) in cate.iter().zip(&table_rows) {
            assert!(
                (value - (2.0 + row.z)).abs() < DRAW_MEAN_TOLERANCE,
                "cate {value} at z = {}",
                row.z
            );
        }
    })
}

// ---------------------------------------------------------------------------
// Graph posterior.
// ---------------------------------------------------------------------------

/// `Y = 2T + 2Z +/- 0.2` on a `(z, t)` design with counts 6/2/2/6.
fn mixture_data(n: usize) -> TabularData {
    let mut treatment = Vec::with_capacity(n);
    let mut outcome = Vec::with_capacity(n);
    let mut confounder = Vec::with_capacity(n);
    for _ in 0..(n / 16) {
        for (z, t, count) in [(0.0, 0.0, 6), (0.0, 1.0, 2), (1.0, 0.0, 2), (1.0, 1.0, 6)] {
            for row in 0..count {
                let epsilon = if row % 2 == 0 { -0.2 } else { 0.2 };
                treatment.push(t);
                confounder.push(z);
                outcome.push(2.0 * t + 2.0 * z + epsilon);
            }
        }
    }
    TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", confounder.as_slice()),
    ])
    .unwrap()
}

/// A direct atom (`t -> y`), an adjusted atom (`z -> t`, `z -> y`, `t -> y`) and an unidentified
/// atom (`y -> t`), weighted 0.5 / 0.3 / 0.2.
fn mixture_graph_posterior() -> GraphPosterior {
    let weights = [0.5, 0.3, 0.2];
    let direct = set_edge(0, 3, 0, 1, true);
    let adjusted = set_edge(set_edge(set_edge(0, 3, 0, 1, true), 3, 2, 0, true), 3, 2, 1, true);
    let unidentified = set_edge(0, 3, 1, 0, true);
    let mut marginals = vec![0.0; 9];
    marginals[1] = weights[0] + weights[1];
    marginals[3] = weights[2];
    marginals[6] = weights[1];
    marginals[7] = weights[1];
    GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        vec![direct, adjusted, unidentified],
        marginals.clone(),
        marginals,
        SamplingSummary {
            ess: 1.0 / weights.iter().map(|w| w * w).sum::<f64>(),
            diagnostics: InferenceDiagnostics::analytic("known_truth_mixtures"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

/// Both identified atoms recover the structural slope 2 of `Y = 2T + 2Z`; the reversed atom's
/// mass stays unidentified and is not renormalized away. Distinct adjustment certificates keep
/// the result graph-dependent even when the numerical atom effects agree. Cheap and full retain
/// each contributing atom's refutations without a scalar mix.
fn mixture(case: &Case) -> Run {
    let pin = json(include_str!(
        "../../../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ));
    let unidentified = pin["static_average_effect"]["expected_unidentified_mass"].as_f64().unwrap();
    let tolerance = pin["static_average_effect"]["effect_abs_tolerance"].as_f64().unwrap();
    let inference = if case.bayesian() { bayes(256, 1_000.0) } else { InferenceMode::Frequentist };
    let builder = Study::tabular(mixture_data(160))
        .graph_posterior(mixture_graph_posterior())
        .query(CausalQuery::ConditionalEffect(conditional_query()))
        .inference(inference)
        .bootstrap_replicates(0);
    Run::new(builder, 18, move |case, result| {
        assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
        assert!(
            result.estimate().as_effect().unwrap().ate.is_nan(),
            "scalar aggregate must be withheld"
        );
        let structural = result.structural_response.as_ref().expect("structural atoms");
        assert!(structural.conditional_on_identified.is_none());
        assert!((structural.unidentified_mass - unidentified).abs() < 1e-9);
        let values: Vec<_> = structural
            .atoms
            .iter()
            .filter_map(|atom| match atom.value {
                Some(ResponseValue::Scalar(value)) => Some(value),
                _ => None,
            })
            .collect();
        assert_eq!(values.len(), 2);
        for value in values {
            assert!((value - 2.0).abs() < tolerance.min(0.01), "atom effect {value}");
        }
        if case.bayesian() {
            let posterior = result.posterior.as_ref().expect("Bayesian mixture posterior");
            assert!((posterior.unidentified_mass - unidentified).abs() < 1e-9);
        } else {
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.message.contains(&format!("unidentified_mass={unidentified}"))),
                "the Frequentist mixture must publish the unidentified mass"
            );
        }
        let mixed =
            result.diagnostics.iter().any(|d| d.code.as_ref() == "refute.envelope.effect_mixture");
        if case.suite() == RefuteSuite::None {
            assert!(result.refutations.is_empty());
        } else {
            assert!(!result.refutations.is_empty(), "refuters must run");
        }
        assert!(!mixed, "graph-dependent refuters must remain per-atom");
    })
}
