//! Cross-world edge contrast on a fixed Markovian DAG: exact SCM
//! truth for every edge set, the natural direct effect regression, per-unit
//! shared abduction (mediator and outcome noise) under linear and non-separable
//! mechanisms, nonidentification, out-of-contract and refusal boundaries,
//! cancellation, and the deterministic-replay artifact consumer.
//!
//! `consistency` is a named premise that holds by construction (abduction defines
//! each exogenous term as the residual that regenerates the observed value), so
//! no test claims to detect its violation; what is tested is well-posed
//! abduction (invertibility) and everything else the operation enforces.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![expect(
    deprecated,
    reason = "exercise the direct cross-world evaluator and its original mechanism fitting API until removal"
)]

use antecedent::cross_world::{CrossWorldOptions, evaluate_cross_world_effect};
use antecedent::gcm::{NestedOutcomeMechanism, counterfactual_ite, fit_gcm_in};
use antecedent_core::{CrossWorldQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};

const X: u32 = 0;
const M: u32 = 1;
const Y: u32 = 2;
const EDGES: [(u32, u32); 3] = [(X, M), (X, Y), (M, Y)];

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn dag(n: u32, edges: &[(u32, u32)]) -> Dag {
    let mut g = Dag::with_variables(n);
    for &(a, b) in edges {
        g.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    g
}

fn mediation_dag() -> Dag {
    dag(3, &EDGES)
}

/// The part of `raw` orthogonal to the constant and every column of `basis`
/// (Gram-Schmidt), scaled to unit standard deviation, so an ordinary least
/// squares fit on those columns recovers its coefficients exactly.
fn orthogonal_noise(raw: &[f64], basis: &[&[f64]]) -> Vec<f64> {
    let n = raw.len();
    let mut axes: Vec<Vec<f64>> = vec![vec![1.0 / (n as f64).sqrt(); n]];
    for column in basis {
        let mut axis = column.to_vec();
        for prior in &axes {
            let dot: f64 = axis.iter().zip(prior).map(|(a, b)| a * b).sum();
            axis.iter_mut().zip(prior).for_each(|(a, b)| *a -= dot * b);
        }
        let norm = axis.iter().map(|a| a * a).sum::<f64>().sqrt();
        axes.push(axis.iter().map(|a| a / norm).collect());
    }
    let mut out = raw.to_vec();
    for axis in &axes {
        let dot: f64 = out.iter().zip(axis).map(|(a, b)| a * b).sum();
        out.iter_mut().zip(axis).for_each(|(a, b)| *a -= dot * b);
    }
    let sd = (out.iter().map(|a| a * a).sum::<f64>() / n as f64).sqrt();
    out.iter().map(|a| a / sd).collect()
}

/// `M = 0.8 X + U_M`, `Y = 1.7 X + 4 M + U_Y` with both disturbances of unit
/// standard deviation and orthogonal to their regressors, so every coefficient is
/// recovered exactly while the outcome carries its own per-unit noise.
struct NoisyLinear {
    x: Vec<f64>,
    m: Vec<f64>,
    y: Vec<f64>,
    um: Vec<f64>,
    uy: Vec<f64>,
}

impl NoisyLinear {
    fn new(n: usize) -> Self {
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
        let raw_m: Vec<f64> = (0..n).map(|i| (i as f64 * 0.91).cos()).collect();
        let um = orthogonal_noise(&raw_m, &[&x]);
        let m: Vec<f64> = x.iter().zip(&um).map(|(x, u)| 0.8 * x + u).collect();
        let raw_y: Vec<f64> = (0..n).map(|i| (i as f64 * 1.7 + 0.3).sin()).collect();
        let uy = orthogonal_noise(&raw_y, &[&x, &m]);
        let y: Vec<f64> =
            x.iter().zip(&m).zip(&uy).map(|((x, m), u)| 1.7 * x + 4.0 * m + u).collect();
        Self { x, m, y, um, uy }
    }

    fn table(&self) -> TabularData {
        TabularData::from_f64_columns([
            ("x", self.x.as_slice()),
            ("m", self.m.as_slice()),
            ("y", self.y.as_slice()),
        ])
        .unwrap()
    }
}

fn effect(query: &CrossWorldQuery, data: &TabularData, options: CrossWorldOptions) -> f64 {
    evaluate_cross_world_effect(
        mediation_dag(),
        data,
        query,
        options,
        &ExecutionContext::for_tests(11),
    )
    .unwrap()
    .point
}

fn edge_query(control: f64, active: f64, intervened: &[(u32, u32)]) -> CrossWorldQuery {
    let all = EDGES.map(|(a, b)| (v(a), v(b)));
    let chosen: Vec<_> = intervened.iter().map(|&(a, b)| (v(a), v(b))).collect();
    CrossWorldQuery::path_specific(v(X), v(Y), control, active, &all, &chosen).unwrap()
}

struct NonSeparable {
    x: Vec<f64>,
    m: Vec<f64>,
    u: Vec<f64>,
    /// Outcome disturbance (all zero for the noiseless fixture).
    uy: Vec<f64>,
    y: Vec<f64>,
}

impl NonSeparable {
    /// `M = 0.8 X + U_M`, `Y = 1.7 X + 0.5 M + 0.9 X M^2`: convex in the mediator
    /// and interacting with the treatment, so a unit's abduced mediator
    /// disturbance reaches the answer.
    fn new(n: usize) -> Self {
        Self::with_outcome_noise(n, 0.0)
    }

    /// The same SCM plus an outcome disturbance `U_Y = scale * sin(1.7 i + 0.3)`.
    fn with_outcome_noise(n: usize, scale: f64) -> Self {
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() * 3.0).collect();
        let u: Vec<f64> = (0..n).map(|i| (i as f64 * 0.91).cos()).collect();
        let uy: Vec<f64> = (0..n).map(|i| scale * (i as f64 * 1.7 + 0.3).sin()).collect();
        let m: Vec<f64> = x.iter().zip(&u).map(|(x, u)| 0.8 * x + u).collect();
        let y: Vec<f64> = x
            .iter()
            .zip(&m)
            .zip(&uy)
            .map(|((x, m), uy)| 1.7 * x + 0.5 * m + 0.9 * x * m * m + uy)
            .collect();
        Self { x, m, u, uy, y }
    }

    fn table(&self) -> TabularData {
        TabularData::from_f64_columns([
            ("x", self.x.as_slice()),
            ("m", self.m.as_slice()),
            ("y", self.y.as_slice()),
        ])
        .unwrap()
    }

    fn outcome(x: f64, m: f64) -> f64 {
        1.7 * x + 0.5 * m + 0.9 * x * m * m
    }
}

/// Under a non-separable outcome the per-unit shared abduction is observable:
/// the answer reads each unit's abduced disturbance, matching the per-unit truth
/// of the structural model and differing decisively from the disturbance-free
/// (conditional-mean) plug-in that separable mechanisms could not tell apart.
#[test]
fn per_unit_shared_abduction_is_observable_under_a_non_separable_mechanism() {
    antecedent::evidence_unit!("capability", "structural.cross_world_edge_contrast");
    let fixture = NonSeparable::new(600);
    let data = fixture.table();
    let (control, active) = (-1.0, 2.0);
    let options = CrossWorldOptions {
        mechanism: NestedOutcomeMechanism::NonSeparableBasis,
        interval_requested: false,
    };
    let direct = CrossWorldQuery::natural_direct(v(X), v(M), v(Y), control, active).unwrap();
    let got = effect(&direct, &data, options);

    let n = fixture.x.len() as f64;
    // Structural per-unit truth: the unit keeps its own mediator disturbance.
    let m0: Vec<f64> = fixture.u.iter().map(|u| 0.8 * control + u).collect();
    let shared_truth = m0
        .iter()
        .map(|m| NonSeparable::outcome(active, *m) - NonSeparable::outcome(control, *m))
        .sum::<f64>()
        / n;
    // Plug-in: the mediator frozen at its mean, no per-unit disturbance.
    let mbar = m0.iter().sum::<f64>() / n;
    let plug_in = NonSeparable::outcome(active, mbar) - NonSeparable::outcome(control, mbar);
    assert!((shared_truth - plug_in).abs() > 1.0, "fixture cannot tell them apart");
    assert!((got - shared_truth).abs() < 0.25, "{got} vs per-unit truth {shared_truth}");
    assert!((got - plug_in).abs() > 1.0, "{got} coincides with the plug-in {plug_in}");
    // Both answers differ from the separable fit of the same data, which cannot
    // read the outcome's interaction at all.
    let separable = effect(&direct, &data, CrossWorldOptions::default());
    assert!((separable - shared_truth).abs() > 1.0, "{separable}");
}

/// The edge-level answer is compared with the node-level counterfactual total
/// `E[Y | do(X = active)] - E[Y | do(X = control)]`. Where the edge set is every
/// edge the two coincide; where it omits a path the gap is exactly that path's
/// effect; and under an interaction the natural effects do not add to the total.
#[test]
fn edge_answer_differs_from_the_node_level_intervention() {
    antecedent::evidence_unit!("capability", "structural.cross_world_edge_contrast");
    let (control, active) = (-1.0, 2.0);
    let delta = active - control;
    let default = CrossWorldOptions::default();

    // Linear SCM with noisy mediator and noisy outcome. The node-level total comes
    // from the existing counterfactual engine (`counterfactual_ite`), fitted
    // independently of the cross-world route.
    let fixture = NoisyLinear::new(300);
    let data = fixture.table();
    let node_total = counterfactual_ite(
        fit_gcm_in(mediation_dag(), &data, &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap()
            .model,
        &data,
        v(X),
        v(Y),
        active,
        control,
        &ExecutionContext::for_tests(3),
    )
    .unwrap()
    .mean_ite;
    let all_edges = effect(&edge_query(control, active, &EDGES), &data, default);
    assert!((node_total - (1.7 + 4.0 * 0.8) * delta).abs() < 1e-6, "node-level total {node_total}");
    assert!(
        (all_edges - node_total).abs() < 1e-6,
        "every edge intervened is the node-level total: {all_edges} vs {node_total}"
    );
    // An edge set that omits a path differs from the total by exactly the omitted
    // path's effect, a stated margin of 4 * 0.8 * delta = 9.6 (direct only) and
    // 1.7 * delta = 5.1 (indirect only), far above the fit's 1e-6 accuracy.
    let direct = effect(&edge_query(control, active, &[(X, Y)]), &data, default);
    let indirect = effect(&edge_query(control, active, &[(X, M), (M, Y)]), &data, default);
    assert!((node_total - direct - 4.0 * 0.8 * delta).abs() < 1e-6, "{direct} vs {node_total}");
    assert!((node_total - indirect - 1.7 * delta).abs() < 1e-6, "{indirect} vs {node_total}");
    assert!((node_total - direct).abs() > 9.0 && (node_total - indirect).abs() > 5.0);
    // Additive model: the natural effects add to the total.
    assert!((direct + indirect - node_total).abs() < 1e-6);
    // An edge set carrying only X -> M changes nothing when the outcome reads the
    // baseline mediator, so it is not the effect of intervening on the mediator.
    let half = effect(&edge_query(control, active, &[(X, M)]), &data, default);
    assert!(half.abs() < 1e-9, "{half}");

    // Non-separable SCM with a noisy outcome: the node-level total is the
    // structural per-unit truth of do(X); the natural effects are neither it nor
    // additive.
    let fixture = NonSeparable::with_outcome_noise(600, 1.0);
    let data = fixture.table();
    let options = CrossWorldOptions {
        mechanism: NestedOutcomeMechanism::NonSeparableBasis,
        interval_requested: false,
    };
    let n = fixture.u.len() as f64;
    let total_truth = fixture
        .u
        .iter()
        .map(|u| {
            NonSeparable::outcome(active, 0.8 * active + u)
                - NonSeparable::outcome(control, 0.8 * control + u)
        })
        .sum::<f64>()
        / n;
    let all_edges = effect(&edge_query(control, active, &EDGES), &data, options);
    let nde = effect(&edge_query(control, active, &[(X, Y)]), &data, options);
    let nie = effect(&edge_query(control, active, &[(X, M), (M, Y)]), &data, options);
    assert!((all_edges - total_truth).abs() < 0.12, "{all_edges} vs total {total_truth}");
    assert!((nde - total_truth).abs() > 1.0, "NDE {nde} vs total {total_truth}");
    assert!((nie - total_truth).abs() > 1.0, "NIE {nie} vs total {total_truth}");
    assert!((nde + nie - all_edges).abs() > 0.5, "NDE {nde} + NIE {nie} vs total {all_edges}");
}

/// The outcome's own disturbance is one exogenous term per unit shared by both
/// worlds. Each world's outcome for a unit contains that unit's `U_Y`, so the
/// counterfactual outcomes (not only their difference) match the structural
/// values built from the unit's own `U_M` and `U_Y`; a world that read another
/// unit's outcome disturbance would break both outcomes and the contrast.
#[test]
fn the_outcome_noise_is_shared_per_unit_across_worlds() {
    let fixture = NoisyLinear::new(200);
    assert!(fixture.uy.iter().map(|u| u * u).sum::<f64>() / 200.0 > 0.9, "outcome noise is real");
    let data = fixture.table();
    let engine = engine_with(
        &data,
        antecedent_model::SelectionPolicy::RequireFamily(
            antecedent_model::MechanismFamily::LinearGaussian,
        ),
    );
    let (control, active) = (-1.0, 2.0);
    // Natural indirect edge set: world 1 reads its own mediator, world 0 its own.
    let indirect = edge_query(control, active, &[(X, M), (M, Y)]);
    let evaluation = antecedent_counterfactual::cross_world::evaluate_cross_world(
        &engine,
        &data,
        &indirect,
        &ExecutionContext::for_tests(3),
    )
    .unwrap();
    let structural_y = |x: f64, m: f64, uy: f64| 1.7 * x + 4.0 * m + uy;
    for unit in 0..fixture.uy.len() {
        let (um, uy) = (fixture.um[unit], fixture.uy[unit]);
        // World 1: X -> Y reads the baseline treatment, X -> M and M -> Y the active one.
        let plus = structural_y(control, 0.8 * active + um, uy);
        let minus = structural_y(control, 0.8 * control + um, uy);
        assert!((evaluation.plus[unit] - plus).abs() < 1e-8, "unit {unit} plus");
        assert!((evaluation.minus[unit] - minus).abs() < 1e-8, "unit {unit} minus");
    }
    // The per-unit contrast (the outcome disturbance cancels) is constant and exact.
    let unit_effects = evaluation.unit_effects();
    assert!(unit_effects.iter().all(|e| (e - 4.0 * 0.8 * (active - control)).abs() < 1e-8));
}

/// Same claim under the non-separable basis with a noisy outcome, read through
/// the per-unit contrasts: they follow the unit's own mediator disturbance, and
/// the unit's outcome disturbance cancels because both worlds carry it. An
/// outcome disturbance not shared per unit leaves `U_Y(i) - U_Y(j)` in the
/// contrast.
#[test]
fn the_outcome_noise_is_shared_per_unit_under_the_non_separable_mechanism() {
    antecedent::evidence_unit!("capability", "structural.cross_world_edge_contrast");
    let fixture = NonSeparable::with_outcome_noise(2000, 1.0);
    let n = fixture.u.len();
    assert!(
        fixture.uy.iter().map(|u| u * u).sum::<f64>() / n as f64 > 0.4,
        "outcome noise is real"
    );
    let (control, active) = (-1.0, 2.0);
    let result = evaluate_cross_world_effect(
        mediation_dag(),
        &fixture.table(),
        &edge_query(control, active, &[(X, M), (M, Y)]),
        CrossWorldOptions {
            mechanism: NestedOutcomeMechanism::NonSeparableBasis,
            interval_requested: false,
        },
        &ExecutionContext::for_tests(3),
    )
    .unwrap();
    let mean_error = (0..n)
        .map(|i| {
            let u = fixture.u[i];
            let truth = NonSeparable::outcome(control, 0.8 * active + u)
                - NonSeparable::outcome(control, 0.8 * control + u);
            (result.unit_effects[i] - truth).abs()
        })
        .sum::<f64>()
        / n as f64;
    // The basis fit is approximate (the structural outcome is not in its span);
    // an unshared outcome disturbance is off by about |U_Y(i) - U_Y(j)|.
    let rotated =
        (0..n).map(|i| (fixture.uy[(i + 1) % n] - fixture.uy[i]).abs()).sum::<f64>() / n as f64;
    assert!(mean_error < 0.15, "mean per-unit contrast error {mean_error}");
    assert!(rotated > 4.0 * mean_error, "fixture cannot tell shared from unshared: {rotated}");
}

fn engine_with(
    data: &TabularData,
    policy: antecedent_model::SelectionPolicy,
) -> antecedent_counterfactual::CounterfactualEngine {
    let compiled = antecedent_model::CompiledCausalModel::compile(mediation_dag()).unwrap();
    let (store, _) = antecedent_model::MechanismRegistry::standard()
        .assign_and_fit(&compiled, data, policy)
        .unwrap();
    antecedent_counterfactual::CounterfactualEngine::new(compiled.with_mechanisms(store))
}

/// The point is a mean of per-unit contrasts, and a mean is invariant to any
/// permutation of units inside a term, so the point alone cannot tell one shared
/// exogenous term per unit from independent draws per world. The per-unit
/// contrasts can: unit `i`'s effect must be the structural contrast computed from
/// unit `i`'s own abduced mediator disturbance in both worlds. Under the
/// natural indirect edge set the intervened world reads its own mediator and the
/// baseline reads its own, so mismatched (unshared) disturbances would show here.
#[test]
fn per_unit_effects_use_one_shared_exogenous_term_across_worlds() {
    antecedent::evidence_unit!("capability", "structural.cross_world_edge_contrast");
    let fixture = NonSeparable::new(600);
    let data = fixture.table();
    let (control, active) = (-1.0, 2.0);
    let options = CrossWorldOptions {
        mechanism: NestedOutcomeMechanism::NonSeparableBasis,
        interval_requested: false,
    };
    let indirect = CrossWorldQuery::natural_indirect(v(X), v(M), v(Y), control, active).unwrap();
    let result = evaluate_cross_world_effect(
        mediation_dag(),
        &data,
        &indirect,
        options,
        &ExecutionContext::for_tests(21),
    )
    .unwrap();
    assert_eq!(result.unit_effects.len(), fixture.u.len());
    let mut worst = 0.0_f64;
    let mut total = 0.0_f64;
    for (unit, u) in fixture.u.iter().enumerate() {
        // Y(control, M(active)) - Y(control, M(control)) with the unit's own U_M.
        let truth = NonSeparable::outcome(control, 0.8 * active + u)
            - NonSeparable::outcome(control, 0.8 * control + u);
        let error = (result.unit_effects[unit] - truth).abs();
        worst = worst.max(error);
        total += error;
    }
    let mean_error = total / fixture.u.len() as f64;
    assert!(mean_error < 0.3, "mean per-unit error {mean_error} (worst {worst})");
    // Unshared disturbances would put a different unit's term in one world:
    // that per-unit answer is far from this one.
    let shifted: f64 = fixture
        .u
        .iter()
        .enumerate()
        .map(|(unit, _)| {
            let other = fixture.u[(unit + 1) % fixture.u.len()];
            let unshared = NonSeparable::outcome(control, 0.8 * active + other)
                - NonSeparable::outcome(control, 0.8 * control + fixture.u[unit]);
            (result.unit_effects[unit] - unshared).abs()
        })
        .sum::<f64>()
        / fixture.u.len() as f64;
    assert!(shifted > 5.0 * mean_error.max(1e-3), "fixture cannot tell shared from unshared");
}
