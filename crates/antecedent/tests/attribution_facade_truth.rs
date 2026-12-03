//! Attribution capabilities through their public `Study` routes, against the independent truths
//! their kernel checks use.
//!
//! * `structural.mechanism_change_detection`: the three cases of
//!   `antecedent-attribution/tests/oracle_data/mechanism_change_detection_reference.json` (exact
//!   rational residuals; Welch mean difference, likelihood-ratio, change-point and kernel
//!   statistics at 50 digits, with their p-values) are submitted as the rows of a tabular study
//!   with an `Attribute` mechanism-change target for each of the four tests. Every statistic,
//!   every p-value the reference fixes and the Benjamini-Hochberg adjusted p-values of the family
//!   (written here from the definition) are checked at the kernel check's tolerances.
//! * `structural.unit_change_attribution`: the additive linear game (each parent's value is its slope times
//!   the unit's deviation from the parent mean) and the interacting game (the average marginal
//!   contribution over all six orders of three parents, with efficiency), with the outcome
//!   mechanisms declared as a wrapped prefit so the route never refits them, through a study
//!   with an `Attribute` query whose target is a `UnitChange` (the attribution route runs the
//!   declared mechanism program; the standalone `UnitChange` query refits the standard one).
//!
//! Each result names the unit it publishes.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "the fixtures check exact values; design dimensions are small"
)]

use std::sync::Arc;

use antecedent::gcm::{CompiledCausalModel, CompiledMechanismStore, FittedGcm, MechanismSlot};
use antecedent::{
    AttributionOutcome, CompiledExecution, InferenceMode, MechanismProgram, RefuteSuite, Study,
};
use antecedent_core::{
    AllocationMethod, AttributeQuery, AttributeTarget, CausalQuery, ExecutionContext,
    MechanismChangeQuery, MechanismChangeTest, PopulationSelector, ShapleyConfig, UnitChangeQuery,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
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

fn close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol * expected.abs().max(1e-300),
        "{what}: {actual} vs {expected}"
    );
}

fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(32 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

fn unit_of(result: &antecedent::StudyResult) -> Option<String> {
    result.unit().map(antecedent::support::UnitRef::record_id)
}

/// Benjamini-Hochberg step-up adjusted p-values, written from the definition.
fn bh(p: &[f64]) -> Vec<f64> {
    let m = p.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let mut adjusted = vec![0.0; m];
    let mut running = 1.0_f64;
    for rank in (1..=m).rev() {
        let i = order[rank - 1];
        running = running.min(p[i] * m as f64 / rank as f64);
        adjusted[i] = running;
    }
    adjusted
}

// ---------------------------------------------------------------------------
// Mechanism-change detection
// ---------------------------------------------------------------------------

#[test]
fn mechanism_change_detection_statistics_and_family_correction_match_the_reference() {
    antecedent::evidence_unit!("capability", "structural.mechanism_change_detection");
    on_large_stack(|| {
        let reference: Json = serde_json::from_str(include_str!(
            "../../antecedent-attribution/tests/oracle_data/mechanism_change_detection_reference.json"
        ))
        .unwrap();
        let ctx = ExecutionContext::for_tests(3);
        let mut graph = Dag::with_variables(3);
        graph.insert_directed(node(0), node(1)).unwrap();
        graph.insert_directed(node(0), node(2)).unwrap();
        for case in reference["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let n_base = case["n_base"].as_u64().unwrap() as usize;
            let n_comp = case["n_comp"].as_u64().unwrap() as usize;
            let n = n_base + n_comp;
            let (x, y, z) = (floats(&case["x"]), floats(&case["y"]), floats(&case["z"]));
            let data = TabularData::from_f64_columns([
                ("x", x.as_slice()),
                ("y", y.as_slice()),
                ("z", z.as_slice()),
            ])
            .unwrap();
            let large = n_base.min(n_comp) >= 30;
            for (test, key) in [
                (MechanismChangeTest::MeanDifference, "mean_diff"),
                (MechanismChangeTest::LikelihoodRatio, "likelihood_ratio"),
                (MechanismChangeTest::ChangePoint, "change_point"),
                (MechanismChangeTest::KernelTwoSample, "kernel"),
            ] {
                let query = MechanismChangeQuery::new(
                    [v(1), v(2)],
                    PopulationSelector::TimeRange { start: 0, end: n_base },
                    PopulationSelector::TimeRange { start: n_base, end: n },
                    0.05,
                    10,
                );
                let study = Study::tabular(data.clone())
                    .graph(graph.clone())
                    .query(CausalQuery::Attribute(AttributeQuery::new(
                        AttributeTarget::MechanismChange { query, test },
                    )))
                    .inference(InferenceMode::Frequentist)
                    .refute(RefuteSuite::None)
                    .bootstrap_replicates(0)
                    .build()
                    .unwrap();
                let execution = CompiledExecution::run(&study, &ctx)
                    .unwrap_or_else(|error| panic!("{name} {key}: {error}"));
                let result = execution.result();
                assert_eq!(
                    unit_of(result).as_deref(),
                    Some("structural.mechanism_change_detection"),
                    "{name} {key}: the result names its unit"
                );
                let found = match result.attribution().map(|payload| payload.outcome.clone()) {
                    Some(AttributionOutcome::MechanismChange(found)) => found,
                    other => panic!("{name} {key}: a mechanism-change target returns {other:?}"),
                };
                assert_eq!(found.len(), 2, "{name} {key}");
                let raw: Vec<f64> = found.iter().map(|d| d.p_value).collect();
                let adjusted = bh(&raw);
                for (detection, target) in found.iter().zip(["y", "z"]) {
                    let want = &case["targets"][target][key];
                    let at = format!("{name} {key} {target}");
                    close(detection.statistic, want["statistic"].as_f64().unwrap(), 1e-7, &at);
                    if let Some(p) = want.get("p_value").and_then(Json::as_f64)
                        && (key == "mean_diff" || large)
                    {
                        close(detection.p_value, p, 1e-5, &format!("{at} p"));
                    }
                    if key == "kernel" {
                        assert_eq!(detection.n_permutations, Some(999), "{at}");
                        assert!(detection.p_value >= 0.001 - 1e-15 && detection.p_value <= 1.0);
                    }
                }
                // The family correction is Benjamini-Hochberg over the raw per-target p-values.
                for (detection, want) in found.iter().zip(&adjusted) {
                    close(
                        detection.adjusted_p_value.unwrap(),
                        *want,
                        1e-12,
                        &format!("{name} {key} adjusted"),
                    );
                    assert_eq!(detection.changed, *want < 0.05, "{name} {key} verdict");
                }
                if key == "mean_diff" {
                    let want = floats(&case["mean_diff_adjusted"]);
                    for (detection, w) in found.iter().zip(&want) {
                        close(detection.adjusted_p_value.unwrap(), *w, 1e-5, &format!("{name} BH"));
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Unit change
// ---------------------------------------------------------------------------

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn root_slots(count: usize) -> Vec<MechanismSlot> {
    (0..count)
        .map(|_| MechanismSlot::LinearGaussian {
            intercept: 0.0,
            coeffs: Arc::from([]),
            sigma: 1.0,
        })
        .collect()
}

/// A table of the roots `x0, x1, ...` and the outcome `y`, the graph with an edge from every root
/// to the outcome, and the program that runs `outcome_slot` on them without refitting.
fn unit_study_inputs(
    parents: &[Vec<f64>],
    y: &[f64],
    outcome_slot: MechanismSlot,
) -> (TabularData, Dag, MechanismProgram) {
    let k = parents.len();
    let names: Vec<String> = (0..k).map(|j| format!("x{j}")).collect();
    let columns: Vec<(&str, &[f64])> = names
        .iter()
        .map(String::as_str)
        .zip(parents.iter().map(Vec::as_slice))
        .chain(std::iter::once(("y", y)))
        .collect();
    let data = TabularData::from_f64_columns(columns).unwrap();
    let mut graph = Dag::with_variables(k as u32 + 1);
    for j in 0..k as u32 {
        graph.insert_directed(node(j), node(k as u32)).unwrap();
    }
    let compiled = CompiledCausalModel::compile(graph.clone()).unwrap();
    let mut slots = root_slots(k);
    slots.push(outcome_slot);
    let model = compiled.with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) });
    let fitted = Arc::new(FittedGcm { model, assignments: Vec::new() });
    let mut wrapped: Vec<&str> = names.iter().map(String::as_str).collect();
    wrapped.push("y");
    let program = MechanismProgram::standard().with_wrapped_prefit(fitted, &data, &wrapped);
    (data, graph, program)
}

/// Run a standalone unit-change study and return its contributions, checking the unit it names.
fn unit_contributions(
    data: TabularData,
    graph: Dag,
    program: MechanismProgram,
    query: UnitChangeQuery,
    what: &str,
) -> (usize, Vec<f64>, Vec<f64>, Option<Vec<f64>>) {
    let ctx = ExecutionContext::for_tests(2);
    let study = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::Attribute(AttributeQuery::new(AttributeTarget::UnitChange(query))))
        .mechanisms(program)
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let execution =
        CompiledExecution::run(&study, &ctx).unwrap_or_else(|error| panic!("{what}: {error}"));
    let result = execution.result();
    assert_eq!(
        unit_of(result).as_deref(),
        Some("structural.unit_change_attribution"),
        "{what}: the result names its unit"
    );
    let unit = match result.attribution().map(|payload| payload.outcome.clone()) {
        Some(AttributionOutcome::UnitChange(unit)) => unit,
        other => panic!("{what}: a unit-change target returns {other:?}"),
    };
    (
        unit.components.len(),
        unit.contributions.to_vec(),
        unit.mean_contributions.to_vec(),
        unit.component_mc_stderr.as_ref().map(|se| se.to_vec()),
    )
}

#[test]
fn unit_change_contributions_are_slope_times_deviation_from_the_parent_mean() {
    antecedent::evidence_unit!("capability", "structural.unit_change_attribution");
    on_large_stack(|| {
        let n = 12usize;
        let x1: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin() * 3.0 + 10.0).collect();
        let x2: Vec<f64> = (0..n).map(|i| (i as f64 * 1.3).cos() * 2.0 - 4.0).collect();
        let y: Vec<f64> =
            (0..n).map(|i| 1.0 + 2.0 * x1[i] - 0.5 * x2[i] + 0.1 * i as f64).collect();
        let (m1, m2) = (mean(&x1), mean(&x2));
        for approximation in [ShapleyConfig::exact(), ShapleyConfig::monte_carlo(7).with_seed(5)] {
            let (data, graph, program) = unit_study_inputs(
                &[x1.clone(), x2.clone()],
                &y,
                MechanismSlot::LinearGaussian {
                    intercept: 1.0,
                    coeffs: Arc::from([2.0, -0.5]),
                    sigma: 0.3,
                },
            );
            let query = UnitChangeQuery::new(v(2), 100)
                .with_allocation(AllocationMethod::Shapley { approximation });
            let (components, contributions, means, stderr) =
                unit_contributions(data, graph, program, query, "linear unit game");
            assert_eq!(components, 2);
            assert_eq!(contributions.len(), 2 * n);
            for i in 0..n {
                let want = [2.0 * (x1[i] - m1), -0.5 * (x2[i] - m2)];
                for j in 0..2 {
                    let got = contributions[i * 2 + j];
                    assert!(
                        (got - want[j]).abs() <= 1e-12 * (1.0 + want[j].abs()),
                        "unit {i} parent {j}: {got} vs {}",
                        want[j]
                    );
                }
            }
            assert!(means.iter().all(|m| m.abs() < 1e-12));
            if let Some(se) = stderr {
                assert!(
                    se.iter().all(|s| *s <= 1e-12),
                    "additive game has no permutation variance"
                );
            }
        }
    });
}

#[test]
fn unit_change_interacting_parents_receive_the_permutation_average_marginal_contribution() {
    antecedent::evidence_unit!("capability", "structural.unit_change_attribution");
    on_large_stack(|| {
        let n = 9usize;
        let x: Vec<Vec<f64>> = (0..3)
            .map(|k| {
                (0..n)
                    .map(|i| ((i * (k + 2)) as f64 * 0.61 + k as f64).sin() * 2.0 + k as f64)
                    .collect()
            })
            .collect();
        let (centers, scales) = ([1.0_f64, -0.5, 0.25], [2.0_f64, 1.5, 0.5]);
        // z0, z1, z2, z0 * z1, z1 * z2 on standardized parents
        let terms = vec![
            BasisTerm::Power { parent: 0, degree: 1 },
            BasisTerm::Power { parent: 1, degree: 1 },
            BasisTerm::Power { parent: 2, degree: 1 },
            BasisTerm::Product { left: 0, right: 1 },
            BasisTerm::Product { left: 1, right: 2 },
        ];
        let coeffs = [0.8_f64, -1.1, 0.4, 1.7, -2.3];
        let intercept = 0.6;
        let basis = ParentBasis::new(
            3,
            Arc::from(centers),
            Arc::from(scales),
            Arc::from(vec![Arc::<[f64]>::from([]); 3]),
            Arc::from(terms),
        )
        .unwrap();
        let f = |p: [f64; 3]| {
            let z: Vec<f64> = (0..3).map(|k| (p[k] - centers[k]) / scales[k]).collect();
            intercept
                + coeffs[0] * z[0]
                + coeffs[1] * z[1]
                + coeffs[2] * z[2]
                + coeffs[3] * z[0] * z[1]
                + coeffs[4] * z[1] * z[2]
        };
        let y: Vec<f64> =
            (0..n).map(|i| f([x[0][i], x[1][i], x[2][i]]) + 0.05 * i as f64).collect();
        let (data, graph, program) = unit_study_inputs(
            &x,
            &y,
            MechanismSlot::LinearBasis { intercept, basis, coeffs: Arc::from(coeffs), sigma: 0.2 },
        );
        let reference = [mean(&x[0]), mean(&x[1]), mean(&x[2])];
        let orders: [[usize; 3]; 6] =
            [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        let query = UnitChangeQuery::new(v(3), 100)
            .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
        let (components, contributions, _, _) =
            unit_contributions(data, graph, program, query, "interacting unit game");
        assert_eq!(components, 3);
        assert_eq!(contributions.len(), 3 * n);
        let mut interacting = 0.0_f64;
        for i in 0..n {
            let factual = [x[0][i], x[1][i], x[2][i]];
            let mut want = [0.0_f64; 3];
            for order in orders {
                let mut point = reference;
                let mut previous = f(point);
                for &j in &order {
                    point[j] = factual[j];
                    let value = f(point);
                    want[j] += (value - previous) / 6.0;
                    previous = value;
                }
            }
            // The game is not additive: parent 0 alone moves the outcome by a different amount
            // than it contributes on average.
            let mut alone = reference;
            alone[0] = factual[0];
            interacting = interacting.max((f(alone) - f(reference) - want[0]).abs());
            let total: f64 = (0..3).map(|j| contributions[i * 3 + j]).sum();
            assert!((total - (f(factual) - f(reference))).abs() <= 1e-11, "efficiency, unit {i}");
            for j in 0..3 {
                let got = contributions[i * 3 + j];
                assert!(
                    (got - want[j]).abs() <= 1e-11 * (1.0 + want[j].abs()),
                    "unit {i} parent {j}: {got} vs {}",
                    want[j]
                );
            }
        }
        assert!(interacting > 0.05, "fixture must have interactions, saw {interacting}");
    });
}
