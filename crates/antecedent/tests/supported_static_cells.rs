//! Known-truth evidence for supported static cells, one table-driven test per
//! family.
//!
//! Each test walks its family's structure × validation (and, where both are
//! supported, inference) coordinates through the staged `Study` handle
//! (`prepare` → `estimate`), compares the supported number with a frozen
//! conformance fixture, and checks that the requested validation suite actually
//! ran (`none` runs nothing; `cheap` / `full` attach the reports the cell's
//! limitations name).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test scaffolding indexes with small literals"
)]

use std::sync::Arc;

use antecedent::validate::PredictiveCheckKind;
use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ConditionalEffectQuery, ExecutionContext,
    IdentificationStatus, Intervention, InterventionalDistributionQuery, MediationContrast,
    MediationQuery, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};

#[path = "fixtures_common/mod.rs"]
mod common;

// The three-atom static graph posterior, in one owner.
use common::fixtures::mixture_graph_posterior;

const SUITES: [RefuteSuite; 3] = [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full];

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

fn bayes(n_draws: usize, prior_scale: f64) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(n_draws).prior_scale(prior_scale))
}

/// Staged run on an explicit or accepted DAG: `prepare` then one `estimate`
/// click, which must reuse the frozen identification.
fn staged(
    data: &TabularData,
    graph: &Dag,
    accepted: bool,
    query: impl Into<CausalQuery>,
    inference: InferenceMode,
    suite: RefuteSuite,
    seed: u64,
) -> StudyResult {
    let builder = Study::tabular(data.clone());
    let builder = if accepted {
        builder.graph(AcceptedGraph::from(graph.clone()))
    } else {
        builder.graph(graph.clone())
    };
    let study = builder
        .query(query)
        .inference(inference)
        .refute(suite)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    assert_eq!(study.structure_source().as_str(), if accepted { "accepted" } else { "explicit" });
    let ctx = ExecutionContext::for_tests(seed);
    let result = study.prepare(&ctx).unwrap().estimate(data, &ctx).unwrap();
    assert_eq!(result.support_status().unwrap().as_str(), "supported");
    assert!(
        result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
        "the prepared click must reuse identification"
    );
    result
}

fn refuter_names(result: &StudyResult) -> Vec<&str> {
    result.refutations.iter().map(|r| r.refuter.as_ref()).collect()
}

fn report<'a>(result: &'a StudyResult, name: &str) -> &'a antecedent_validate::RefutationReport {
    result
        .refutations
        .iter()
        .find(|r| r.refuter.as_ref() == name)
        .unwrap_or_else(|| panic!("{name} must run; got {:?}", refuter_names(result)))
}

/// The typed E-value pair must reproduce the `sensitivity.evalue` verdict without
/// reading report prose: `evalue` mirrors the report's own number and
/// `evalue_threshold` is the value that report judged it against. Both stay `None`
/// when the refuter did not run.
fn assert_evalue_fields(result: &StudyResult, ran: bool, label: &str) {
    if !ran {
        assert_eq!(result.estimate().as_effect().unwrap().diagnostics.evalue, None, "{label}");
        assert_eq!(
            result.estimate().as_effect().unwrap().diagnostics.evalue_threshold,
            None,
            "{label}"
        );
        return;
    }
    let report = report(result, "sensitivity.evalue");
    assert_eq!(
        result.estimate().as_effect().unwrap().diagnostics.evalue,
        Some(report.comparison),
        "{label}"
    );
    let threshold = result
        .estimate()
        .as_effect()
        .unwrap()
        .diagnostics
        .evalue_threshold
        .expect("threshold must accompany the evalue");
    assert_eq!(
        threshold.to_bits(),
        antecedent_validate::DEFAULT_EVALUE_THRESHOLD.to_bits(),
        "{label}"
    );
    assert_eq!(
        report.passed,
        report.comparison >= threshold,
        "{label}: the typed pair must reproduce the report verdict"
    );
}

/// Bayesian cheap/full attach prior and posterior predictive checks; full also
/// runs prior sensitivity. `none` runs no report of any kind.
fn assert_bayesian_validation(result: &StudyResult, suite: RefuteSuite, label: &str) {
    let has = |kind| result.predictive_checks.iter().any(|c| c.kind == kind);
    let sensitivity = result.posterior.as_ref().and_then(|p| p.prior_sensitivity.as_ref());
    if suite == RefuteSuite::None {
        assert!(result.refutations.is_empty(), "{label}: none runs no refuter");
        assert!(result.predictive_checks.is_empty(), "{label}: none runs no PPC");
        assert!(sensitivity.is_none(), "{label}: none runs no prior sensitivity");
    } else {
        assert!(!result.refutations.is_empty(), "{label}: refuters must run");
        assert!(has(PredictiveCheckKind::Prior), "{label}: prior PPC must run");
        assert!(has(PredictiveCheckKind::Posterior), "{label}: posterior PPC must run");
        assert_eq!(
            sensitivity.is_some(),
            suite == RefuteSuite::Full,
            "{label}: prior sensitivity runs under full only"
        );
    }
}

// ---------------------------------------------------------------- AverageEffect

/// `assurance/verification/conformance/estimate/linear_gaussian_ate`: `y = 1 + 2t + 3z`,
/// `t = 1{z > 0.5}`, `z = i/n`, so the adjusted ATE is exactly 2.
fn linear_gaussian_ate() -> (TabularData, Dag, AverageEffectQuery, serde_json::Value) {
    let expected = json(include_str!(
        "../../../assurance/verification/conformance/estimate/linear_gaussian_ate/expected.json"
    ));
    let csv = include_str!(
        "../../../assurance/verification/conformance/estimate/linear_gaussian_ate/data.csv"
    );
    let mut columns: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for line in csv.lines().skip(1) {
        for (column, cell) in columns.iter_mut().zip(line.split(',')) {
            column.push(cell.parse().unwrap());
        }
    }
    assert_eq!(columns[0].len() as u64, expected["n"].as_u64().unwrap());
    let data = TabularData::from_f64_columns([
        ("t", columns[0].as_slice()),
        ("y", columns[1].as_slice()),
        ("z", columns[2].as_slice()),
    ])
    .unwrap();
    let graph = dag(3, &[(2, 0), (2, 1), (0, 1)]);
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    (data, graph, query, expected)
}

/// Frequentist `AverageEffect × Dag` on explicit and accepted structure under
/// every validation level. The linear-adjustment ATE must equal the fixture's
/// analytic truth; cheap must run overlap and the E-value; full must also run
/// the placebo and random-common-cause refuters inside the bands pinned by
/// `assurance/verification/conformance/validate/refuters` (same SCM).
#[test]
fn average_effect_dag_frequentist_known_truth_all_structures_and_suites() {
    let (data, graph, query, expected) = linear_gaussian_ate();
    let truth = expected["true_ate"].as_f64().unwrap();
    let refuters = json(include_str!(
        "../../../assurance/verification/conformance/validate/refuters/expected.json"
    ));
    let bands = &refuters["expected"];
    assert_eq!(bands["original_ate"].as_f64().unwrap().to_bits(), truth.to_bits());
    for accepted in [false, true] {
        for suite in SUITES {
            let label = format!("accepted={accepted} suite={suite:?}");
            let result = staged(
                &data,
                &graph,
                accepted,
                query.clone(),
                InferenceMode::Frequentist,
                suite,
                7,
            );
            assert!(result.posterior.is_none(), "{label}: Frequentist publishes no posterior");
            assert!(
                (result.estimate().as_effect().unwrap().ate - truth).abs() < 1e-8,
                "{label}: {}",
                result.estimate().as_effect().unwrap().ate
            );
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            assert_evalue_fields(&result, suite != RefuteSuite::None, &label);
            match suite {
                RefuteSuite::None => assert!(result.refutations.is_empty(), "{label}"),
                RefuteSuite::Cheap => {
                    let mut names = refuter_names(&result);
                    names.sort_unstable();
                    assert_eq!(names, ["overlap.assessment", "sensitivity.evalue"], "{label}");
                }
                _ => {
                    report(&result, "overlap.assessment");
                    report(&result, "sensitivity.evalue");
                    let placebo = report(&result, "placebo.treatment");
                    assert!(
                        placebo.refuted_ate.abs() < bands["placebo_abs_max"].as_f64().unwrap(),
                        "{label}: placebo effect {}",
                        placebo.refuted_ate
                    );
                    let rcc = report(&result, "random.common_cause");
                    assert!(
                        (rcc.refuted_ate - rcc.original_ate).abs()
                            < bands["random_common_cause_abs_delta_max"].as_f64().unwrap(),
                        "{label}: random common cause moved the ATE to {}",
                        rcc.refuted_ate
                    );
                }
            }
        }
    }
}

/// Bayesian `AverageEffect × Dag` (`bayesian.gcomp`) on explicit and accepted
/// structure under every validation level: `assurance/verification/conformance/bayesian/shared_functional_ate`
/// (`Y = 2T + 0.5Z`) pins the posterior mean to the structural ATE; cheap/full
/// attach refuters and predictive checks, full adds prior sensitivity.
#[test]
fn average_effect_dag_bayesian_known_truth_all_structures_and_suites() {
    let expected = json(include_str!(
        "../../../assurance/verification/conformance/bayesian/shared_functional_ate/expected.json"
    ));
    let truth = expected["true_ate"].as_f64().unwrap();
    let tolerance = expected["tolerance"].as_f64().unwrap();
    let n = 80;
    let z: Vec<f64> = (0..n).map(|i| f64::from(i) * 0.1).collect();
    let t: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    let y: Vec<f64> = t.iter().zip(&z).map(|(t, z)| truth * t + 0.5 * z).collect();
    let data = TabularData::from_f64_columns([
        ("z", z.as_slice()),
        ("t", t.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let graph = dag(3, &[(0, 1), (0, 2), (1, 2)]);
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(1), VariableId::from_raw(2));
    for accepted in [false, true] {
        for suite in SUITES {
            let label = format!("accepted={accepted} suite={suite:?}");
            let result =
                staged(&data, &graph, accepted, query.clone(), bayes(400, 100.0), suite, 5);
            assert_eq!(result.logical_plan.estimator.as_deref(), Some("bayesian.gcomp"), "{label}");
            let posterior = result.posterior.as_ref().expect("Bayesian posterior");
            let mean = posterior.summaries.mean[posterior.effect_column().unwrap()];
            assert!((mean - truth).abs() < tolerance.min(1e-3), "{label}: posterior mean {mean}");
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            assert!((result.estimate().as_effect().unwrap().ate - mean).abs() < 1e-12, "{label}");
            assert_bayesian_validation(&result, suite, &label);
        }
    }
}

// ------------------------------------------------------------ ConditionalEffect

/// Frequentist `ConditionalEffect × Dag` on explicit and accepted structure
/// under every validation level. `assurance/verification/conformance/context/conditional_effect`:
/// `Y = 1 + 2T + 0.5 T·W` with mean W = 2, so the modifier-averaged effect is 3.
/// Cheap runs overlap and the E-value; full refits the interaction model under
/// the effect refuters.
#[test]
fn conditional_effect_dag_frequentist_known_truth_all_structures_and_suites() {
    let expected = json(include_str!(
        "../../../assurance/verification/conformance/context/conditional_effect/expected.json"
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
    let graph = dag(3, &[(0, 1), (2, 1)]);
    let query = ConditionalEffectQuery::try_new(
        AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
            .with_effect_modifiers([VariableId::from_raw(2)]),
    )
    .unwrap();
    for accepted in [false, true] {
        for suite in SUITES {
            let label = format!("accepted={accepted} suite={suite:?}");
            let result = staged(
                &data,
                &graph,
                accepted,
                CausalQuery::ConditionalEffect(query.clone()),
                InferenceMode::Frequentist,
                suite,
                4,
            );
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some("conditional.linear.adjustment"),
                "{label}"
            );
            assert!(
                (result.estimate().as_effect().unwrap().ate - target).abs() < tolerance,
                "{label}: {}",
                result.estimate().as_effect().unwrap().ate
            );
            // The design is exactly linear (mean modifier exactly 2), so the interaction fit
            // reproduces the analytic effect to round-off, far inside the fixture's band.
            assert!(
                (result.estimate().as_effect().unwrap().ate - target).abs() < 1e-8,
                "{label}: exact linear design drifted from {target}: {}",
                result.estimate().as_effect().unwrap().ate
            );
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            match suite {
                RefuteSuite::None => assert!(result.refutations.is_empty(), "{label}"),
                RefuteSuite::Cheap => {
                    report(&result, "sensitivity.evalue");
                    assert!(
                        refuter_names(&result).iter().any(|n| n.starts_with("overlap")),
                        "{label}: cheap must assess overlap; got {:?}",
                        refuter_names(&result)
                    );
                }
                _ => {
                    report(&result, "sensitivity.evalue");
                    let rcc = report(&result, "random.common_cause");
                    assert!(
                        (rcc.original_ate - result.estimate().as_effect().unwrap().ate).abs()
                            < 1e-9,
                        "{label}: full must refit the interaction scalar that was supported"
                    );
                    assert!(
                        (rcc.refuted_ate - rcc.original_ate).abs() < tolerance,
                        "{label}: an irrelevant common cause moved the effect to {}",
                        rcc.refuted_ate
                    );
                    report(&result, "placebo.treatment");
                }
            }
        }
    }
}

/// `Y = 2T + 2Z ± 0.2` on a balanced `(z, t)` design.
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

/// `ConditionalEffect × Dag × graph_posterior` for both inferences under every
/// validation level. Both identified atoms recover the structural slope 2 of
/// `Y = 2T + 2Z` (the modifier `z` enters every atom's interaction model); the
/// reversed atom's mass stays unidentified at
/// `assurance/verification/conformance/bayesian/known_truth_mixtures` `expected_unidentified_mass`
/// and is not renormalized away. Distinct adjustment certificates keep the
/// results graph-dependent even when these numerical atom effects agree.
/// Cheap/full retain each contributing atom's refutations without a scalar mix.
#[test]
fn conditional_effect_graph_posterior_known_truth_all_inferences_and_suites() {
    let pin = json(include_str!(
        "../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ));
    let unidentified = pin["static_average_effect"]["expected_unidentified_mass"].as_f64().unwrap();
    let tolerance = pin["static_average_effect"]["effect_abs_tolerance"].as_f64().unwrap();
    let data = mixture_data(160);
    let query = ConditionalEffectQuery::try_new(
        AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
            .with_effect_modifiers([VariableId::from_raw(2)]),
    )
    .unwrap();
    for bayesian in [false, true] {
        for suite in SUITES {
            let label = format!("bayesian={bayesian} suite={suite:?}");
            let inference = if bayesian { bayes(256, 1_000.0) } else { InferenceMode::Frequentist };
            let study = Study::tabular(data.clone())
                .graph_posterior(mixture_graph_posterior())
                .query(CausalQuery::ConditionalEffect(query.clone()))
                .inference(inference)
                .refute(suite)
                .bootstrap_replicates(0)
                .build()
                .unwrap();
            let ctx = ExecutionContext::for_tests(18);
            let result = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
            assert_eq!(result.support_status().unwrap().as_str(), "supported", "{label}");
            assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some(if bayesian {
                    "conditional.bayesian"
                } else {
                    "conditional.linear.adjustment"
                }),
                "{label}"
            );
            assert!(
                result.estimate().as_effect().unwrap().ate.is_nan(),
                "{label}: scalar aggregate must be withheld"
            );
            let structural = result.structural_response.as_ref().expect("structural atoms");
            assert!(structural.conditional_on_identified.is_none(), "{label}");
            assert!((structural.unidentified_mass - unidentified).abs() < 1e-9, "{label}");
            let values: Vec<_> = structural
                .atoms
                .iter()
                .filter_map(|atom| match atom.value {
                    Some(antecedent_core::ResponseValue::Scalar(value)) => Some(value),
                    _ => None,
                })
                .collect();
            assert_eq!(values.len(), 2, "{label}");
            for value in values {
                assert!((value - 2.0).abs() < tolerance.min(0.01), "{label}: atom effect {value}");
            }
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            if bayesian {
                let posterior = result.posterior.as_ref().expect("Bayesian mixture posterior");
                assert!((posterior.unidentified_mass - unidentified).abs() < 1e-9, "{label}");
            } else {
                assert!(
                    result
                        .diagnostics
                        .iter()
                        .any(|d| d.message.contains(&format!("unidentified_mass={unidentified}"))),
                    "{label}: the Frequentist mixture must publish the unidentified mass"
                );
            }
            let mixed = result
                .diagnostics
                .iter()
                .any(|d| d.code.as_ref() == "refute.envelope.effect_mixture");
            if suite == RefuteSuite::None {
                assert!(result.refutations.is_empty(), "{label}");
                assert!(!mixed, "{label}");
            } else {
                assert!(!result.refutations.is_empty(), "{label}: refuters must run");
                assert!(!mixed, "{label}: graph-dependent refuters must remain per-atom");
            }
        }
    }
}

// -------------------------------------------------------------- MediationEffect

/// `assurance/verification/conformance/estimate/staged_static_kinds`: `A = sin(.71 i)`,
/// `M = 2A + cos(1.13 i)`, `Y = 3A + 4M + .1 sin(.31 i)`.
fn mediation_scm() -> (TabularData, Dag) {
    let a: Vec<_> = (0..500).map(|i| (f64::from(i) * 0.71).sin()).collect();
    let m: Vec<_> = a.iter().enumerate().map(|(i, a)| 2.0 * a + (i as f64 * 1.13).cos()).collect();
    let y: Vec<_> = a
        .iter()
        .zip(&m)
        .enumerate()
        .map(|(i, (a, m))| 3.0 * a + 4.0 * m + 0.1 * (i as f64 * 0.31).sin())
        .collect();
    let data = TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    (data, dag(3, &[(0, 1), (0, 2), (1, 2)]))
}

/// Bayesian `MediationEffect × Dag` (`mediation.linear`) on explicit and
/// accepted structure under every validation level. The posterior mean natural
/// direct / indirect / total effects must sit on the `staged_static_kinds` truth
/// (NDE 1.8, NIE 4.8, total 6.6) and the 90% credible interval must contain it;
/// cheap/full run the mediation-native refuters (placebo mediator, random
/// common cause; full adds the data subset).
#[test]
fn mediation_bayesian_known_truth_all_structures_and_suites() {
    let pin = json(include_str!(
        "../../../assurance/verification/conformance/estimate/staged_static_kinds/expected.json"
    ));
    let (data, graph) = mediation_scm();
    let control = pin["control"].as_f64().unwrap();
    let active = pin["active"].as_f64().unwrap();
    for (key, contrast) in [
        ("direct", MediationContrast::NaturalDirect),
        ("indirect", MediationContrast::NaturalIndirect),
        ("total", MediationContrast::Total),
    ] {
        let truth = pin[key].as_f64().unwrap();
        let mut query = MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            Arc::from([VariableId::from_raw(1)]),
            contrast,
        );
        query.control = Intervention::set(query.treatment, Value::f64(control));
        query.active = Intervention::set(query.treatment, Value::f64(active));
        for accepted in [false, true] {
            for suite in SUITES {
                let label = format!("{key} accepted={accepted} suite={suite:?}");
                let result = staged(
                    &data,
                    &graph,
                    accepted,
                    CausalQuery::Mediation(query.clone()),
                    bayes(256, 1_000.0),
                    suite,
                    13,
                );
                assert_eq!(
                    result.logical_plan.estimator.as_deref(),
                    Some("mediation.linear"),
                    "{label}"
                );
                let posterior = result.posterior.as_ref().expect("Bayesian mediation posterior");
                assert!(
                    (result.estimate().as_effect().unwrap().ate - truth).abs()
                        < pin["tolerance"].as_f64().unwrap().min(0.01),
                    "{label}: posterior mean {}",
                    result.estimate().as_effect().unwrap().ate
                );
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                let mut draws =
                    posterior.draws.column(posterior.effect_column().unwrap()).unwrap().to_vec();
                draws.sort_by(f64::total_cmp);
                let at = |q: f64| draws[((draws.len() - 1) as f64 * q).round() as usize];
                assert!(at(0.05) <= truth && truth <= at(0.95), "{label}: 90% interval");
                match suite {
                    RefuteSuite::None => assert!(result.refutations.is_empty(), "{label}"),
                    RefuteSuite::Cheap => assert_eq!(result.refutations.len(), 2, "{label}"),
                    _ => assert_eq!(result.refutations.len(), 3, "{label}"),
                }
            }
        }
    }
}

// --------------------------------------------------- InterventionalDistribution

/// Confounded `z -> t -> y <- z` binary count table from
/// `assurance/verification/conformance/estimate/functional_validation`: `P(y = 1 | do(t = 1)) = 0.7`.
fn distribution_table() -> TabularData {
    let mut t = Vec::new();
    let mut y = Vec::new();
    let mut z = Vec::new();
    for (zv, tv, yv, count) in [
        (0.0, 0.0, 0.0, 21),
        (0.0, 0.0, 1.0, 9),
        (0.0, 1.0, 0.0, 4),
        (0.0, 1.0, 1.0, 16),
        (1.0, 0.0, 0.0, 12),
        (1.0, 0.0, 1.0, 3),
        (1.0, 1.0, 0.0, 14),
        (1.0, 1.0, 1.0, 21),
    ] {
        t.extend(std::iter::repeat_n(tv, count));
        y.extend(std::iter::repeat_n(yv, count));
        z.extend(std::iter::repeat_n(zv, count));
    }
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

/// Bayesian `InterventionalDistribution × Dag` (`functional.distribution`) on
/// explicit and accepted structure under every validation level. The
/// Dirichlet-posterior mean of `P(y | do(t = 1))` must sit on the
/// `functional_validation` truth 0.7, its atoms must form a coherent law, and
/// cheap/full must run the distribution subset-stability suite with the
/// fixture's report counts.
#[test]
fn distribution_bayesian_known_truth_all_structures_and_suites() {
    let pin = json(include_str!(
        "../../../assurance/verification/conformance/estimate/functional_validation/expected.json"
    ));
    let truth = pin["distribution_mean"].as_f64().unwrap();
    let data = distribution_table();
    let graph = dag(3, &[(2, 0), (0, 1), (2, 1)]);
    let query = InterventionalDistributionQuery::new(
        VariableId::from_raw(1),
        [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))],
    );
    for accepted in [false, true] {
        for suite in SUITES {
            let label = format!("accepted={accepted} suite={suite:?}");
            let result = staged(
                &data,
                &graph,
                accepted,
                CausalQuery::Distribution(query.clone()),
                bayes(128, 1_000.0),
                suite,
                18,
            );
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some("functional.distribution"),
                "{label}"
            );
            assert!(result.posterior.is_some(), "{label}: Bayesian atoms carry draws");
            let dist = result.distribution().unwrap();
            assert!((dist.mean - truth).abs() < 0.01, "{label}: posterior mean {}", dist.mean);
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
            let mass: f64 = dist.atoms.iter().map(|a| a.probability).sum();
            assert!((mass - 1.0).abs() < 1e-9, "{label}: atoms must be a law, mass={mass}");
            let expected_reports = match suite {
                RefuteSuite::None => 0,
                RefuteSuite::Cheap => pin["cheap_distribution_reports"].as_u64().unwrap(),
                _ => pin["full_distribution_reports"].as_u64().unwrap(),
            };
            assert_eq!(result.refutations.len() as u64, expected_reports, "{label}");
            assert!(
                result.refutations.iter().all(|r| r.refuter.starts_with("distribution.")),
                "{label}: {:?}",
                refuter_names(&result)
            );
        }
    }
}

// --------------------------------------------------------------- Counterfactual
