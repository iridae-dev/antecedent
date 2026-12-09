//! Fitted-model products through their published routes against the independent truths their
//! kernel checks use.
//!
//! * `structural.intrinsic_influence_attribution`: the five structural models of
//!   `antecedent-attribution/tests/oracle_data/intrinsic_influence_reference.json` (exact Shapley
//!   values of the variance game `v(S) = Var(E[Y | U_S])`, in rational arithmetic) are declared as
//!   the study's mechanisms (a wrapped prefit, so the route never refits them) and attributed
//!   through a `Study` with an `IntrinsicInfluence` target, at the kernel check's simulation
//!   sizes, seeds and five-standard-error band on the mean of 30 independent estimates.
//! * `structural.graph_falsification`: the twelve designs of
//!   `antecedent-model/tests/oracle_data/graph_falsification_reference.json` through
//!   `PreparedStudy::falsify_graph`, every count, p-value, statistic and verdict against the
//!   60-digit reference.
//! * `structural.gcm_mechanism_selection`: the three known-truth children of the kernel check (a
//!   product, an additive smooth and a linear truth, same seeds and sizes) through
//!   `antecedent::gcm::fit_gcm_with` with the heterogeneity registry; each selects the family that
//!   suits its truth, and a nonlinear truth beats the linear family by 0.1 held-out score.
//! * `structural.fitted_model_simulation`: the five confounded regimes of
//!   `antecedent-model/tests/oracle_data/gcm_sampling_reference.json` (50-digit Silverman
//!   bandwidth, capped kernel/density weights, Kish ESS and weighted mean) through
//!   `PreparedStudy::model_operation` with the weighting do-sampler, the treatment mechanism set to
//!   the reference parameters as a wrapped prefit.
//!
//! The intrinsic-influence result names its unit; the falsification report, the fitted model and
//! the do-sample carry none, so those tests declare the unit their published route decided.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "design dimensions are small"
)]

use std::sync::Arc;

use antecedent::analysis::model_operation::ModelOperationAnswer;
use antecedent::gcm::{
    CompiledCausalModel, CompiledMechanismStore, FittedGcm, GraphFalsificationConfig,
    GraphFalsificationOutcome, GraphFalsificationReport, GraphUninformativeReason,
    MechanismAssignment, MechanismFamily, MechanismRegistry, MechanismSlot, SelectionOptions,
    WeightingDoSampler, fit_gcm_with_in,
};
use antecedent::{
    AttributionOutcome, CompiledExecution, InferenceMode, MechanismProgram, RefuteSuite,
    SimulationOutcome, Study,
};
use antecedent_core::{
    ArrowStrengthsTarget, AttributeQuery, AttributeTarget, AverageEffectQuery, CausalQuery,
    CausalRng, DoSamplerMethod, DoSamplerTarget, ExecutionContext, InfluenceAllocation,
    Intervention, IntrinsicInfluenceTarget, ModelOperation, NoiseDeclaration, SimulateQuery,
    SimulationTarget, TargetPopulation, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;
use antecedent_model::{BasisTerm, ParentBasis};
use serde_json::Value as Json;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn node(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn floats(value: &Json) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn dag(n: u32, edges: &[(u32, u32)]) -> Dag {
    let mut graph = Dag::with_variables(n);
    for &(from, to) in edges {
        graph.insert_directed(node(from), node(to)).unwrap();
    }
    graph
}

fn linear_slot(intercept: f64, coeffs: &[f64], sigma: f64) -> MechanismSlot {
    MechanismSlot::LinearGaussian { intercept, coeffs: Arc::from(coeffs.to_vec()), sigma }
}

fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(32 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

/// A table of `names` columns with finite, varied values. The declared mechanisms below are
/// never refitted, so these rows only carry the study's variables.
fn carrier_table(names: &[String], rows: usize) -> TabularData {
    let columns: Vec<Vec<f64>> = (0..names.len())
        .map(|j| (0..rows).map(|i| ((i * (j + 3)) % 7) as f64 * 0.5 + 0.1 * j as f64).collect())
        .collect();
    TabularData::from_f64_columns(
        names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)),
    )
    .unwrap()
}

/// The mechanism program that runs `model` on `rows` without refitting: every variable's
/// mechanism is the declared one.
fn declared_program(
    model: CompiledCausalModel,
    rows: &TabularData,
    names: &[String],
) -> MechanismProgram {
    let fitted = Arc::new(FittedGcm { model, assignments: Vec::new() });
    let wrapped: Vec<&str> = names.iter().map(String::as_str).collect();
    MechanismProgram::standard().with_wrapped_prefit(fitted, rows, &wrapped)
}

// ---------------------------------------------------------------------------
// Intrinsic influence
// ---------------------------------------------------------------------------

fn linear_influence_model(case: &Json) -> (CompiledCausalModel, Dag) {
    let n = case["n"].as_u64().unwrap() as u32;
    let edges: Vec<(u32, u32)> = case["edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| (e[0].as_u64().unwrap() as u32, e[1].as_u64().unwrap() as u32))
        .collect();
    let graph = dag(n, &edges);
    let base = CompiledCausalModel::compile(graph.clone()).unwrap();
    let slots: Vec<MechanismSlot> = (0..n)
        .map(|i| {
            let coeffs: Vec<f64> = base
                .gather_for(node(i))
                .unwrap()
                .parents
                .iter()
                .map(|p| case["coef"][i as usize][p.as_usize().to_string()].as_f64().unwrap())
                .collect();
            linear_slot(
                case["intercept"][i as usize].as_f64().unwrap(),
                &coeffs,
                case["sigma"][i as usize].as_f64().unwrap(),
            )
        })
        .collect();
    (base.with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) }), graph)
}

fn product_influence_model(case: &Json) -> (CompiledCausalModel, Dag) {
    let f = |k: &str| case[k].as_f64().unwrap();
    let basis = ParentBasis::new(
        2,
        Arc::from(vec![0.0, 0.0]),
        Arc::from(vec![1.0, 1.0]),
        Arc::from(vec![
            Arc::<[f64]>::from(Vec::<f64>::new()),
            Arc::<[f64]>::from(Vec::<f64>::new()),
        ]),
        Arc::from(vec![
            BasisTerm::Power { parent: 0, degree: 1 },
            BasisTerm::Power { parent: 1, degree: 1 },
            BasisTerm::Product { left: 0, right: 1 },
        ]),
    )
    .unwrap();
    let graph = dag(3, &[(0, 2), (1, 2)]);
    let base = CompiledCausalModel::compile(graph.clone()).unwrap();
    let slots = vec![
        linear_slot(f("ma"), &[], f("sa")),
        linear_slot(f("mb"), &[], f("sb")),
        MechanismSlot::LinearBasis {
            intercept: f("b"),
            basis,
            coeffs: Arc::from(vec![0.0, 0.0, 1.0]),
            sigma: f("se"),
        },
    ];
    (base.with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) }), graph)
}

#[test]
fn published_intrinsic_influence_matches_exact_shapley_values_of_the_variance_game() {
    antecedent::evidence_unit!("capability", "structural.intrinsic_influence_attribution");
    on_large_stack(|| {
        let cases: Json = serde_json::from_str(include_str!(
            "../../antecedent-attribution/tests/oracle_data/intrinsic_influence_reference.json"
        ))
        .unwrap();
        let ctx = ExecutionContext::for_tests(11);
        let seeds = 30_u64;
        for case in cases.as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let linear = case["kind"] == "linear";
            let ((model, graph), target, n) = if linear {
                (
                    linear_influence_model(case),
                    case["target"].as_u64().unwrap() as u32,
                    case["n"].as_u64().unwrap() as u32,
                )
            } else {
                (product_influence_model(case), 2, 3)
            };
            let label = |raw: u32| {
                if linear { raw.to_string() } else { ["A", "B", "E"][raw as usize].to_owned() }
            };
            let names: Vec<String> = (0..n).map(|i| format!("v{i}")).collect();
            let rows = carrier_table(&names, 40);
            let program = declared_program(model, &rows, &names);
            let truth = case["truth"].as_object().unwrap();
            let total = case["total_variance"].as_f64().unwrap();
            let mut draws: std::collections::BTreeMap<String, Vec<f64>> =
                truth.keys().map(|k| (k.clone(), Vec::new())).collect();
            let mut totals = Vec::new();
            for seed in 0..seeds {
                let query = CausalQuery::Attribute(AttributeQuery::new(
                    AttributeTarget::IntrinsicInfluence(IntrinsicInfluenceTarget {
                        target: v(target),
                        allocation: InfluenceAllocation::Exact,
                        outer_draws: 500,
                        inner_draws: 20,
                        replicates: 4,
                        fit_bootstrap_replicates: 0,
                        level: 0.95,
                        max_sources: 64,
                        seed,
                        noise: NoiseDeclaration::Independent,
                    }),
                ));
                let study = Study::tabular(rows.clone())
                    .graph(graph.clone())
                    .query(query)
                    .mechanisms(program.clone())
                    .inference(InferenceMode::Frequentist)
                    .refute(RefuteSuite::None)
                    .bootstrap_replicates(0)
                    .build()
                    .unwrap();
                let execution = CompiledExecution::run(&study, &ctx).unwrap();
                let result = execution.result();
                assert_eq!(
                    result.unit().map(antecedent::support::UnitRef::record_id).as_deref(),
                    Some("structural.intrinsic_influence_attribution"),
                    "{name}: the result names its unit"
                );
                let influence = match result.attribution().map(|p| p.outcome.clone()) {
                    Some(AttributionOutcome::IntrinsicInfluence(influence)) => influence,
                    other => {
                        panic!("{name}: intrinsic influence returns its attribution: {other:?}")
                    }
                };
                assert_eq!(influence.sources.len(), truth.len(), "{name}");
                for s in influence.sources.iter() {
                    draws.get_mut(&label(s.source.variable().raw())).unwrap().push(s.contribution);
                }
                totals.push(influence.total_variance);
            }
            // As in the kernel check: the mean of independent estimates within five standard
            // errors of that mean, with a floor of 1e-6 of the total variance for sources whose
            // truth is zero.
            let check = |what: &str, xs: &[f64], want: f64| {
                let k = xs.len() as f64;
                let mean = xs.iter().sum::<f64>() / k;
                let sd = (xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (k - 1.0)).sqrt();
                let tol = 5.0 * sd / k.sqrt() + 1e-6 * total;
                assert!(
                    (mean - want).abs() <= tol,
                    "{name} {what}: mean {mean} vs {want} (sd {sd}, tol {tol})"
                );
            };
            for (key, xs) in &draws {
                check(&format!("source {key}"), xs, truth[key].as_f64().unwrap());
            }
            check("total variance", &totals, total);
        }
    });
}

// ---------------------------------------------------------------------------
// Graph falsification
// ---------------------------------------------------------------------------

fn falsified(
    graph: Dag,
    data: &TabularData,
    effect: (u32, u32),
    config: &GraphFalsificationConfig,
    ctx: &ExecutionContext,
) -> GraphFalsificationReport {
    let (t, y) = (v(effect.0), v(effect.1));
    let query = AverageEffectQuery::new(
        t,
        y,
        Arc::<[VariableId]>::from([]),
        Intervention::set(t, Value::f64(0.0)),
        Intervention::set(t, Value::f64(1.0)),
        TargetPopulation::AllObserved,
    );
    let compiled = Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::AverageEffect(query))
        .refute(RefuteSuite::None)
        .build()
        .expect("falsification study")
        .prepare(ctx)
        .expect("prepared study")
        .falsify_graph(config, ctx)
        .expect("falsification");
    assert_eq!(compiled.lowered().route(), "GraphFalsification");
    compiled.into_report()
}

/// Every per-test evidence row of `report` against the 60-digit reference design `d`.
fn assert_evidence_matches(report: &GraphFalsificationReport, d: &Json, name: &str) {
    let wanted = d["evidence"].as_array().unwrap();
    assert_eq!(report.evidence.len(), wanted.len(), "{name}");
    for (ev, want) in report.evidence.iter().zip(wanted) {
        assert_eq!(u64::from(ev.node.raw()), want["node"].as_u64().unwrap(), "{name}");
        assert_eq!(u64::from(ev.other.raw()), want["other"].as_u64().unwrap(), "{name}");
        let z: Vec<u64> = ev.conditioning.iter().map(|c| u64::from(c.raw())).collect();
        let wz: Vec<u64> =
            want["conditioning"].as_array().unwrap().iter().map(|c| c.as_u64().unwrap()).collect();
        assert_eq!(z, wz, "{name}");
        // 60-digit reference against a double-precision Student-t tail: relative 1e-6 with
        // an absolute floor for underflow, the kernel check's tolerance.
        let wp = want["p_value"].as_f64().unwrap();
        assert!((ev.p_value - wp).abs() <= 1e-6 * wp + 1e-300, "{name}: p {} vs {wp}", ev.p_value);
        let ws = want["statistic"].as_f64().unwrap();
        assert!((ev.statistic - ws).abs() <= 1e-8, "{name}: r {} vs {ws}", ev.statistic);
        assert_eq!(ev.violated, wp < 0.05, "{name}");
    }
}

#[test]
fn published_graph_falsification_matches_the_exact_reference() {
    let designs: Json = serde_json::from_str(include_str!(
        "../../antecedent-model/tests/oracle_data/graph_falsification_reference.json"
    ))
    .unwrap();
    let ctx = ExecutionContext::for_tests(3);
    let mut verdicts = std::collections::BTreeSet::new();
    for d in designs.as_array().unwrap() {
        let name = d["name"].as_str().unwrap();
        let n = d["n"].as_u64().unwrap() as u32;
        let edges: Vec<(u32, u32)> = d["edges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (e[0].as_u64().unwrap() as u32, e[1].as_u64().unwrap() as u32))
            .collect();
        let columns: Vec<Vec<f64>> = d["columns"].as_array().unwrap().iter().map(floats).collect();
        let names: Vec<String> = (0..columns.len()).map(|i| format!("v{i}")).collect();
        let data = TabularData::from_f64_columns(
            names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)),
        )
        .unwrap();
        let config = GraphFalsificationConfig {
            max_equivalent_share: d["max_equivalent_share"].as_f64(),
            seed: Some(17),
            ..GraphFalsificationConfig::default()
        };
        let report = falsified(dag(n, &edges), &data, edges[0], &config, &ctx);
        antecedent::evidence_unit!("capability", "structural.graph_falsification");
        assert_eq!(report.n_implications as u64, d["n_implications"].as_u64().unwrap(), "{name}");
        let outcome = d["outcome"].as_str().unwrap();
        verdicts.insert(outcome.to_owned());
        if outcome == "uninformative" {
            assert_eq!(report.outcome, GraphFalsificationOutcome::Uninformative, "{name}");
            let reason = match d["reason"].as_str().unwrap() {
                "no_testable_implication" => GraphUninformativeReason::NoTestableImplication,
                _ => GraphUninformativeReason::EquivalenceClassShare,
            };
            assert_eq!(report.uninformative_reason, Some(reason), "{name}");
            if let Some(share) = d["share"].as_f64() {
                assert!((report.equivalent_share - share).abs() < 1e-15, "{name}");
            }
            continue;
        }
        let want = if outcome == "rejected" {
            GraphFalsificationOutcome::Rejected
        } else {
            GraphFalsificationOutcome::NotRejected
        };
        assert_eq!(report.outcome, want, "{name}");
        assert!(report.exhaustive, "{name}");
        assert_eq!(
            report.permutations_completed as u64,
            d["permutations"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            report.equivalent_permutations as u64,
            d["equivalent"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            report.n_violations.unwrap() as u64,
            d["observed_violations"].as_u64().unwrap(),
            "{name}"
        );
        let mut got: Vec<u32> = report.permutation_violations.to_vec();
        got.sort_unstable();
        let want_counts: Vec<u32> = d["permutation_violations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(got, want_counts, "{name}");
        assert_eq!(
            report.p_value.unwrap().to_bits(),
            d["p_value"].as_f64().unwrap().to_bits(),
            "{name}"
        );
        assert_evidence_matches(&report, d, name);
    }
    assert_eq!(verdicts.len(), 3, "{verdicts:?}");
}

// ---------------------------------------------------------------------------
// Mechanism selection
// ---------------------------------------------------------------------------

/// A known-truth child `y` of its parents: the data and the graph, `y` the last column.
struct Truth {
    data: TabularData,
    graph: Dag,
    y_node: u32,
}

fn truth(parents: &[(&str, Vec<f64>)], y: &[f64]) -> Truth {
    let mut columns: Vec<(&str, &[f64])> =
        parents.iter().map(|(n, values)| (*n, values.as_slice())).collect();
    columns.push(("y", y));
    let data = TabularData::from_f64_columns(columns).unwrap();
    let child = u32::try_from(parents.len()).unwrap();
    let edges: Vec<(u32, u32)> = (0..child).map(|p| (p, child)).collect();
    Truth { data, graph: dag(child + 1, &edges), y_node: child }
}

fn gaussian_noise(rng: &mut CausalRng, n: usize, sd: f64) -> Vec<f64> {
    (0..n).map(|_| sd * standard_normal(rng)).collect()
}

fn uniform(rng: &mut CausalRng, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * rng.next_f64()
}

/// `y = x1 x2 + e`, the kernel check's product truth (seed 13).
fn interaction(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(13);
    let x1: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let x2: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> = x1.iter().zip(&x2).zip(&e).map(|((a, b), e)| a * b + e).collect();
    truth(&[("x1", x1), ("x2", x2)], &y)
}

/// `y = x1^2 + sin(2 x2) + e`, the kernel check's additive smooth truth (seed 17).
fn additive_smooth(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(17);
    let x1: Vec<f64> = (0..n).map(|_| uniform(&mut rng, -2.0, 2.0)).collect();
    let x2: Vec<f64> = (0..n).map(|_| uniform(&mut rng, -2.0, 2.0)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> =
        x1.iter().zip(&x2).zip(&e).map(|((a, b), e)| a * a + (2.0 * b).sin() + e).collect();
    truth(&[("x1", x1), ("x2", x2)], &y)
}

/// `y = 1 + 2 x1 - x2 + e`, the kernel check's linear truth (seed 18).
fn linear_two_parents(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(18);
    let x1: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let x2: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> = x1.iter().zip(&x2).zip(&e).map(|((a, b), e)| 1.0 + 2.0 * a - b + e).collect();
    truth(&[("x1", x1), ("x2", x2)], &y)
}

fn child(assignments: &[MechanismAssignment], raw: u32) -> &MechanismAssignment {
    assignments.iter().find(|a| a.node == node(raw)).unwrap()
}

fn score(assignment: &MechanismAssignment, family: MechanismFamily) -> f64 {
    assignment.candidates.iter().find(|c| c.family == family).unwrap().score
}

#[test]
fn published_mechanism_selection_recovers_the_family_that_suits_each_known_truth() {
    let registry = MechanismRegistry::with_heterogeneity_families();
    let cases: [(&str, Truth, MechanismFamily); 3] = [
        ("product", interaction(900), MechanismFamily::LinearInteractions),
        ("additive smooth", additive_smooth(1500), MechanismFamily::LinearSpline),
        ("linear", linear_two_parents(1500), MechanismFamily::LinearGaussian),
    ];
    for (name, truth, expected) in cases {
        let fitted = fit_gcm_with_in(
            truth.graph.clone(),
            &truth.data,
            &registry,
            &SelectionOptions::default(),
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .unwrap();
        antecedent::evidence_unit!("capability", "structural.gcm_mechanism_selection");
        let selected = child(&fitted.assignments, truth.y_node);
        assert_eq!(selected.selected, expected, "{name}: {:?}", selected.candidates);
        if expected != MechanismFamily::LinearGaussian {
            // The nonlinear truth is worth the extra parameters: it beats the linear family.
            assert!(
                score(selected, expected) > score(selected, MechanismFamily::LinearGaussian) + 0.1,
                "{name}: {:?}",
                selected.candidates
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Fitted-model simulation: the weighting do-sampler
// ---------------------------------------------------------------------------

fn near(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * want.abs().max(1e-300), "{what}: {got} vs {want}");
}

#[test]
fn published_weighting_do_sample_matches_the_definition_reference() {
    on_large_stack(|| {
        let reference: Json = serde_json::from_str(include_str!(
            "../../antecedent-model/tests/oracle_data/gcm_sampling_reference.json"
        ))
        .unwrap();
        let ctx = ExecutionContext::for_tests(1);
        let names: Vec<String> = ["z", "t", "y"].iter().map(|s| (*s).to_owned()).collect();
        let edges = [(0, 1), (0, 2), (1, 2)];
        for case in reference["confounded"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let (z, t, y) = (floats(&case["z"]), floats(&case["t"]), floats(&case["y"]));
            let model = CompiledCausalModel::compile(dag(3, &edges)).unwrap().with_mechanisms(
                CompiledMechanismStore {
                    slots: Arc::from(vec![
                        linear_slot(0.0, &[], 1.0),
                        linear_slot(
                            case["intercept"].as_f64().unwrap(),
                            &[case["coef"].as_f64().unwrap()],
                            case["sigma"].as_f64().unwrap(),
                        ),
                        linear_slot(0.0, &[0.0, 0.0], 1.0),
                    ]),
                },
            );
            let data = TabularData::from_f64_columns([
                ("z", z.as_slice()),
                ("t", t.as_slice()),
                ("y", y.as_slice()),
            ])
            .unwrap();
            let program = declared_program(model, &data, &names);
            // The study's own question is not read by the operation.
            let carrier =
                CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::InterventionalSample {
                    interventions: Arc::from([]),
                    draws: 1,
                    seed: 0,
                }));
            let prepared = Study::tabular(data.clone())
                .graph(dag(3, &edges))
                .query(carrier)
                .mechanisms(program)
                .inference(InferenceMode::Frequentist)
                .refute(RefuteSuite::None)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap();
            let t0 = case["t0"].as_f64().unwrap();
            let compiled = prepared
                .model_operation(
                    &ModelOperation::DoSample(DoSamplerTarget {
                        method: DoSamplerMethod::Weighting { root_match_tolerance: None },
                        outcome: v(2),
                        interventions: Arc::from([Intervention::set(v(1), Value::f64(t0))]),
                        draws: 1,
                        seed: 0,
                    }),
                    &ctx,
                )
                .unwrap();
            assert_eq!(compiled.lowered().route(), "FittedModelSimulation", "{name}");
            antecedent::evidence_unit!("capability", "structural.fitted_model_simulation");
            let ModelOperationAnswer::DoSample(got) = compiled.into_answer() else {
                panic!("{name}: a do-sampler operation returns its sample");
            };
            near(got.bandwidth.unwrap(), case["bandwidth"].as_f64().unwrap(), 1e-12, name);
            let want_weights = floats(&case["weights"]);
            assert_eq!(got.weights.len(), want_weights.len(), "{name}");
            for (g, w) in got.weights.iter().zip(want_weights) {
                near(*g, w, 1e-9, name);
            }
            near(got.ess.unwrap(), case["ess"].as_f64().unwrap(), 1e-9, name);
            near(
                WeightingDoSampler::weighted_mean(&got),
                case["mean"].as_f64().unwrap(),
                1e-9,
                name,
            );
            assert_eq!(
                got.notes.iter().any(|n| n.contains("degenerate weighting")),
                case["degenerate"].as_bool().unwrap(),
                "{name}"
            );
            antecedent_test_support::assert_all_bits_eq(&got.values, &y);
        }
    });
}

// ---------------------------------------------------------------------------
// Fitted-model attribution along paths
// ---------------------------------------------------------------------------

/// `structural.gcm_attribute_dag`: the path decomposition of a declared linear model through a
/// `Study` with an `AttributeTarget::Paths` target. With `x1 = 2 x0 + e`, `x2 = 0.5 x0 + 3 x1 +
/// e` the paths from `x0` to `x2` are the direct edge (product 0.5) and the chain through `x1`
/// (product 2 * 3 = 6), summing to the total effect 6.5; the one path from `x1` is 3.
#[test]
fn published_path_decomposition_is_the_product_of_the_declared_edge_coefficients() {
    antecedent::evidence_unit!("capability", "structural.gcm_attribute_dag");
    on_large_stack(|| {
        let graph = dag(3, &[(0, 1), (1, 2), (0, 2)]);
        let base = CompiledCausalModel::compile(graph.clone()).unwrap();
        let into_outcome: Vec<f64> = base
            .gather_for(node(2))
            .unwrap()
            .parents
            .iter()
            .map(|parent| if parent.as_usize() == 0 { 0.5 } else { 3.0 })
            .collect();
        let slots = vec![
            linear_slot(0.0, &[], 1.0),
            linear_slot(0.0, &[2.0], 0.1),
            linear_slot(0.0, &into_outcome, 0.1),
        ];
        let model = base.with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) });
        let names: Vec<String> = (0..3).map(|i| format!("v{i}")).collect();
        let rows = carrier_table(&names, 40);
        let program = declared_program(model, &rows, &names);
        let ctx = ExecutionContext::for_tests(11);
        let decompose = |source: u32| {
            let query = CausalQuery::Attribute(AttributeQuery::new(AttributeTarget::Paths {
                sources: Arc::from(vec![v(source)]),
                outcome: v(2),
                max_paths: 8,
                max_len: 4,
                through: Arc::from(Vec::<VariableId>::new()),
            }));
            let study = Study::tabular(rows.clone())
                .graph(graph.clone())
                .query(query)
                .mechanisms(program.clone())
                .inference(InferenceMode::Frequentist)
                .refute(RefuteSuite::None)
                .bootstrap_replicates(0)
                .build()
                .unwrap();
            let execution = CompiledExecution::run(&study, &ctx).unwrap();
            let payload = execution.result().attribution().expect("a path attribution");
            match &payload.outcome {
                AttributionOutcome::Change(change) => change.clone(),
                other => panic!("paths return a change attribution: {other:?}"),
            }
        };
        let from_root = decompose(0);
        assert_eq!(from_root.path_breakdown.len(), 2);
        for path in from_root.path_breakdown.iter() {
            let want = if path.path.len() == 2 { 0.5 } else { 6.0 };
            assert!(
                (path.contribution - want).abs() < 1e-12,
                "path {:?}: {} vs {want}",
                path.path,
                path.contribution
            );
        }
        assert!((from_root.total_change - 6.5).abs() < 1e-12, "{}", from_root.total_change);
        let from_middle = decompose(1);
        assert_eq!(from_middle.path_breakdown.len(), 1);
        assert!((from_middle.path_breakdown[0].contribution - 3.0).abs() < 1e-12);
        assert!((from_middle.total_change - 3.0).abs() < 1e-12);
    });
}

/// `design_based.prepared_policy_value`: a variable set by a prepared policy reports the set value with
/// no simulation error, and a policy on its cause reaches the downstream mean. With
/// `demand = 50 - 0.8 price` plus a deterministic noise pattern of mean zero, `do(price = 10)`
/// has `E[demand] = 42` (the observational mean 41.2 misses it by more than the tolerance).
#[test]
fn published_prepared_policy_value_equals_the_hand_value_of_a_set_outcome() {
    antecedent::evidence_unit!("capability", "design_based.prepared_policy_value");
    on_large_stack(|| {
        let price: Vec<f64> =
            (0..600_u32).map(|i| 11.0 + (f64::from((i * 37) % 101) - 50.0) * 0.04).collect();
        let demand: Vec<f64> = (0..600_u32)
            .zip(&price)
            .map(|(i, p)| 50.0 - 0.8 * p + (f64::from((i * 13) % 23) - 11.0) * 0.05)
            .collect();
        let data = TabularData::from_f64_columns([
            ("price", price.as_slice()),
            ("demand", demand.as_slice()),
        ])
        .unwrap();
        let fitted = antecedent::gcm::fit_gcm_in(
            dag(2, &[(0, 1)]),
            &data,
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .unwrap();
        let price = v(0);
        let ctx = ExecutionContext::for_tests(9);
        let set = antecedent::gcm::PreparedPolicy::prepare(
            &fitted.model,
            vec![Intervention::set(price, Value::f64(3.5))],
        )
        .unwrap()
        .value(&fitted.model, price, 8, &ctx)
        .unwrap();
        assert!((set.policy_mean - 3.5).abs() < f64::EPSILON, "{}", set.policy_mean);
        assert!(set.policy_simulation_stderr < f64::EPSILON);
        let downstream = antecedent::gcm::PreparedPolicy::prepare(
            &fitted.model,
            vec![Intervention::set(price, Value::f64(10.0))],
        )
        .unwrap()
        .value(&fitted.model, v(1), 2_000, &ctx)
        .unwrap();
        assert!(
            (downstream.policy_mean - 42.0).abs() <= 0.25,
            "downstream mean {}",
            downstream.policy_mean
        );
    });
}

// ---------------------------------------------------------------------------
// Arrow strengths of a declared linear-Gaussian model
// ---------------------------------------------------------------------------

/// `x0 -> x1 -> x2`, `x0 -> x2`, linear Gaussian with the declared coefficients and noise scales:
/// `x0 = e0` (`sigma 1`), `x1 = 1 + 2 x0 + e1` (`sigma 0.5`), `x2 = -0.5 + 0.5 x0 + 3 x1 + e2`
/// (`sigma_2`). Variables and dense nodes are `0, 1, 2`.
fn declared_chain(sigma_2: f64) -> (CompiledCausalModel, Dag) {
    let graph = dag(3, &[(0, 1), (1, 2), (0, 2)]);
    let base = CompiledCausalModel::compile(graph.clone()).unwrap();
    let into_x2: Vec<f64> = base
        .gather_for(node(2))
        .unwrap()
        .parents
        .iter()
        .map(|parent| if parent.as_usize() == 0 { 0.5 } else { 3.0 })
        .collect();
    let slots = vec![
        linear_slot(0.0, &[], 1.0),
        linear_slot(1.0, &[2.0], 0.5),
        linear_slot(-0.5, &into_x2, sigma_2),
    ];
    (base.with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) }), graph)
}

/// `structural.fitted_model_attribution`: the arrow strengths published by
/// `PreparedStudy::model_operation(ArrowStrengths)` on a declared (never refitted) linear-Gaussian
/// SCM equal the closed form of the cut-edge divergence. With `x0 = e0` (`Var 1`),
/// `x1 = 1 + 2 x0 + e1` (`sigma^2 = 0.25`, so `Var(x1) = 4 + 0.25 = 4.25`) and
/// `x2 = -0.5 + 0.5 x0 + 3 x1 + e2` (`sigma^2 = 1`), each edge contributes
/// `beta^2 Var(parent)` to its child: `x0 -> x1` gives `4`, `x0 -> x2` gives `0.25`,
/// `x1 -> x2` gives `9 * 4.25 = 38.25`; the strength is `1/2 ln(1 + beta^2 Var(parent) /
/// sigma_child^2)`, i.e. `ln(17) / 2`, `ln(1.25) / 2` and `ln(39.25) / 2`, and the published
/// coefficient is the declared `beta`. Every value is dyadic or one logarithm, so the tolerance is
/// `1e-12`.
#[test]
fn published_arrow_strengths_equal_the_closed_form_cut_edge_divergence() {
    on_large_stack(|| {
        let (model, graph) = declared_chain(1.0);
        let names: Vec<String> = (0..3).map(|i| format!("v{i}")).collect();
        let rows = carrier_table(&names, 40);
        let program = declared_program(model, &rows, &names);
        let ctx = ExecutionContext::for_tests(17);
        // The study's own question is not read by the operation.
        let carrier =
            CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::InterventionalSample {
                interventions: Arc::from([]),
                draws: 1,
                seed: 0,
            }));
        let prepared = Study::tabular(rows.clone())
            .graph(graph)
            .query(carrier)
            .mechanisms(program)
            .inference(InferenceMode::Frequentist)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .prepare(&ctx)
            .unwrap();
        let compiled = prepared
            .model_operation(&ModelOperation::ArrowStrengths(ArrowStrengthsTarget), &ctx)
            .unwrap();
        assert_eq!(compiled.lowered().route(), "FittedModelAttribution");
        antecedent::evidence_unit!("capability", "structural.fitted_model_attribution");
        let ModelOperationAnswer::ArrowStrengths(strengths) = compiled.into_answer() else {
            panic!("an arrow-strengths operation returns the strengths");
        };
        assert_eq!(strengths.len(), 3, "one strength per edge");
        // (parent, child, beta, beta^2 Var(parent), sigma_child^2)
        let truth: [(u32, u32, f64, f64, f64); 3] =
            [(0, 1, 2.0, 4.0, 0.25), (0, 2, 0.5, 0.25, 1.0), (1, 2, 3.0, 38.25, 1.0)];
        for (parent, child, beta, contribution, noise) in truth {
            let edge = strengths
                .iter()
                .find(|s| s.parent == v(parent) && s.child == v(child))
                .unwrap_or_else(|| panic!("edge {parent} -> {child} is published"));
            let strength = 0.5 * (1.0 + contribution / noise).ln();
            assert!((edge.coefficient - beta).abs() < 1e-12, "{parent}->{child}: {edge:?}");
            assert!(
                (edge.variance_contribution - contribution).abs() < 1e-12,
                "{parent}->{child}: {edge:?}"
            );
            assert!(
                (edge.strength - strength).abs() < 1e-12,
                "{parent}->{child}: {} vs {strength}",
                edge.strength
            );
        }
    });
}

// ---------------------------------------------------------------------------
// Interventional sampling of a declared model
// ---------------------------------------------------------------------------

/// `structural.gcm_simulate_dag`: the interventional sample published by a compiled `Study` with a
/// `Simulate` `InterventionalSample` target on a declared SCM obeys the planted structural
/// equations under the intervention. In `declared_chain(0)` the outcome `x2 = -0.5 + 0.5 x0 + 3
/// x1` carries no noise, so under `do(x1 = 0.25)` every draw has `x1 = 0.25` exactly (the arrow
/// `x0 -> x1` is cut) and `x2 = -0.5 + 0.5 x0 + 0.75 = 0.25 + 0.5 x0` up to rounding (tolerance
/// `1e-12 (1 + |x0|)`, a few ulps of the three-term sum). The root keeps its law `N(0, 1)`: over
/// 2000 draws its mean lies within `5 / sqrt(2000)` of `0` and its variance within `0.2` of `1`
/// (five standard errors of the sample variance, `sqrt(2 / 2000) ~ 0.032`).
#[test]
fn published_interventional_sample_obeys_the_planted_structural_equations() {
    on_large_stack(|| {
        const DRAWS: usize = 2000;
        let (model, graph) = declared_chain(0.0);
        let names: Vec<String> = (0..3).map(|i| format!("v{i}")).collect();
        let rows = carrier_table(&names, 40);
        let program = declared_program(model, &rows, &names);
        let ctx = ExecutionContext::for_tests(23);
        let query =
            CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::InterventionalSample {
                interventions: Arc::from([Intervention::set(v(1), Value::f64(0.25))]),
                draws: DRAWS,
                seed: 29,
            }));
        let study = Study::tabular(rows.clone())
            .graph(graph)
            .query(query)
            .mechanisms(program)
            .inference(InferenceMode::Frequentist)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        let execution = CompiledExecution::run(&study, &ctx).unwrap();
        antecedent::evidence_unit!("capability", "structural.gcm_simulate_dag");
        let payload = execution.result().simulation().expect("a simulation payload");
        let SimulationOutcome::Sample(batch) = &payload.outcome else {
            panic!("an interventional sample returns its draws: {:?}", payload.outcome);
        };
        assert_eq!(batch.n_rows, DRAWS);
        let (x0, x1, x2) =
            (batch.column(0).unwrap(), batch.column(1).unwrap(), batch.column(2).unwrap());
        for r in 0..DRAWS {
            assert_eq!(
                x1[r].to_bits(),
                0.25_f64.to_bits(),
                "draw {r}: the intervened node holds its set value"
            );
            let want = 0.25 + 0.5 * x0[r];
            assert!(
                (x2[r] - want).abs() <= 1e-12 * (1.0 + x0[r].abs()),
                "draw {r}: x2 {} vs {want}",
                x2[r]
            );
        }
        let n = DRAWS as f64;
        let mean = x0.iter().sum::<f64>() / n;
        let var = x0.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
        assert!(mean.abs() < 5.0 / n.sqrt(), "root mean {mean}");
        assert!((var - 1.0).abs() < 0.2, "root variance {var}");
    });
}
