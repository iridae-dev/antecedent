//! Engineering tests of the surface `mechanism_selection.rs` covers. `mechanism_selection.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
use std::sync::Arc;

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
use antecedent_core::CausalRng;
#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
use antecedent_data::TabularData;
#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
use antecedent_graph::{Dag, DenseNodeId};
#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
use antecedent_kernels::standard_normal;
#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, MechanismAssignment, ModelError, SelectionOptions,
    SelectionPolicy, SelectionRule,
};
use antecedent_model::{MechanismFamily, MechanismRegistry, NoiseInferenceMode};

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
const CHILD: u32 = 1;

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn uniform(rng: &mut CausalRng, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * rng.next_f64()
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn gaussian_noise(rng: &mut CausalRng, n: usize, sd: f64) -> Vec<f64> {
    (0..n).map(|_| sd * standard_normal(rng)).collect()
}

/// A known-truth child `y` of one or two parents. Returns the data and the graph.
#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
struct Truth {
    data: TabularData,
    graph: Dag,
    /// Dense node of the outcome `y` (the last column).
    y_node: u32,
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn truth(parents: &[(&str, Vec<f64>)], y: &[f64]) -> Truth {
    let mut columns: Vec<(&str, &[f64])> =
        parents.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    columns.push(("y", y));
    let data = TabularData::from_f64_columns(columns).unwrap();
    let child = u32::try_from(parents.len()).unwrap();
    let mut graph = Dag::with_variables(child + 1);
    for p in 0..parents.len() {
        graph
            .insert_directed(
                DenseNodeId::from_raw(u32::try_from(p).unwrap()),
                DenseNodeId::from_raw(child),
            )
            .unwrap();
    }
    Truth { data, graph, y_node: child }
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn threshold(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(12);
    let x: Vec<f64> = (0..n).map(|_| uniform(&mut rng, -1.0, 1.0)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> =
        x.iter().zip(&e).map(|(x, e)| 2.0 * f64::from(u8::from(*x > 0.3)) + e).collect();
    truth(&[("x", x)], &y)
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn sinusoidal(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(14);
    let x: Vec<f64> = (0..n).map(|_| uniform(&mut rng, -3.0, 3.0)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> = x.iter().zip(&e).map(|(x, e)| (2.0 * x).sin() + e).collect();
    truth(&[("x", x)], &y)
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn linear(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(15);
    let x: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> = x.iter().zip(&e).map(|(x, e)| 1.0 + 2.0 * x + e).collect();
    truth(&[("x", x)], &y)
}

/// A binary child with `logit P(t = 1) = 3 x² − 3`.
#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn quadratic_logit(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(16);
    let x: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|x| {
            let p = 1.0 / (1.0 + (-(3.0 * x * x - 3.0)).exp());
            f64::from(u8::from(rng.next_f64() < p))
        })
        .collect();
    truth(&[("x", x)], &y)
}

/// Linear against the tree families, for both outcome types.
#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn trees_against_linear() -> MechanismRegistry {
    MechanismRegistry {
        continuous: Arc::from([
            MechanismFamily::LinearGaussian,
            MechanismFamily::TreeBoostedAdditive,
            MechanismFamily::TreeForestAdditive,
            MechanismFamily::Constant,
        ]),
        discrete: Arc::from([
            MechanismFamily::Discrete,
            MechanismFamily::TreeBoostedCategorical,
            MechanismFamily::TreeForestCategorical,
            MechanismFamily::Constant,
        ]),
    }
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn fit(
    truth: &Truth,
    registry: &MechanismRegistry,
    policy: SelectionPolicy,
    options: &SelectionOptions,
) -> Result<(CompiledCausalModel, CompiledMechanismStore, Vec<MechanismAssignment>), ModelError> {
    let compiled = CompiledCausalModel::compile(truth.graph.clone())?;
    let (store, assignments) =
        registry.assign_and_fit_with_kernel(&compiled, &truth.data, policy, options)?;
    Ok((compiled, store, assignments))
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn child(assignments: &[MechanismAssignment], node: u32) -> &MechanismAssignment {
    assignments.iter().find(|a| a.node == DenseNodeId::from_raw(node)).unwrap()
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn score(assignment: &MechanismAssignment, family: MechanismFamily) -> f64 {
    assignment.candidates.iter().find(|c| c.family == family).unwrap().score
}

fn is_tree(family: MechanismFamily) -> bool {
    family.id().starts_with("tree_")
}

#[test]
fn tree_family_ids_and_capability_flags_are_stable() {
    use MechanismFamily as F;
    let ids: Vec<_> = [
        F::TreeBoostedAdditive,
        F::TreeForestAdditive,
        F::TreeBoostedCategorical,
        F::TreeForestCategorical,
    ]
    .iter()
    .map(|f| f.id())
    .collect();
    assert_eq!(
        ids,
        [
            "tree_boosted_additive",
            "tree_forest_additive",
            "tree_boosted_categorical",
            "tree_forest_categorical"
        ]
    );
    for family in [F::TreeBoostedAdditive, F::TreeForestAdditive] {
        assert!(family.is_continuous() && !family.is_categorical());
        assert!(family.has_additive_disturbance());
        assert_eq!(family.noise_inference_mode(), NoiseInferenceMode::Invertible);
        assert!(family.can_modify_effects() && family.attribution_compatible());
    }
    for family in [F::TreeBoostedCategorical, F::TreeForestCategorical] {
        assert!(family.is_categorical() && !family.is_continuous());
        assert!(!family.has_additive_disturbance());
        assert_eq!(family.noise_inference_mode(), NoiseInferenceMode::Posterior);
        assert!(family.can_modify_effects() && family.attribution_compatible());
    }
    // The standard registry is unchanged: no family is added by default.
    let standard = MechanismRegistry::standard();
    assert!(standard.continuous.iter().chain(standard.discrete.iter()).all(|f| !is_tree(*f)));
    let nonlinear = MechanismRegistry::with_nonlinear_families();
    assert!(nonlinear.continuous.contains(&F::TreeBoostedAdditive));
    assert!(nonlinear.discrete.contains(&F::TreeForestCategorical));
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
mod with_providers {
    use super::*;
    use antecedent_model::{
        MechanismSlot, MechanismWorkspace, ParentBatch, evaluate_column, infer_noise_column,
        infer_noise_column_rng, log_prob_column, sample_noise_column,
    };

    fn parent_values(truth: &Truth, count: usize) -> Vec<f64> {
        use antecedent_data::TableView;
        let mut out = Vec::new();
        for p in 0..count {
            let var = antecedent_core::VariableId::from_raw(u32::try_from(p).unwrap());
            out.extend_from_slice(&truth.data.float64_cow(var).unwrap());
        }
        out
    }

    fn outcome(truth: &Truth) -> Vec<f64> {
        use antecedent_data::TableView;
        let var = antecedent_core::VariableId::from_raw(truth.y_node);
        truth.data.float64_cow(var).unwrap().to_vec()
    }

    /// The selected family is a tree ensemble that beats linear on held-out score.
    fn assert_tree_ensemble_wins(name: &str, truth: &Truth) {
        let assignments = fit(
            truth,
            &trees_against_linear(),
            SelectionPolicy::BestScore,
            &SelectionOptions::default(),
        )
        .unwrap()
        .2;
        let node = child(&assignments, truth.y_node);
        assert!(is_tree(node.selected), "{name}: selected {:?}", node.selected);
        let linear_score = score(node, MechanismFamily::LinearGaussian);
        assert!(
            score(node, node.selected) > linear_score + 0.1,
            "{name}: tree {} vs linear {linear_score}",
            score(node, node.selected)
        );
        // Only the inadmissible constant fails; no tree family does.
        assert!(
            node.failed_families.iter().all(|(f, _)| !is_tree(*f)),
            "{name}: {:?}",
            node.failed_families
        );
        assert_eq!(node.provenance.rule, SelectionRule::BestScore);
        // Both ensembles were scored on the same folds as linear.
        for family in [MechanismFamily::TreeBoostedAdditive, MechanismFamily::TreeForestAdditive] {
            assert!(node.candidates.iter().any(|c| c.family == family), "{name}: {family:?}");
        }
    }

    #[test]
    fn a_tree_ensemble_recovers_a_threshold_mechanism() {
        assert_tree_ensemble_wins("threshold", &threshold(2000));
    }

    #[test]
    fn a_tree_ensemble_recovers_a_sinusoidal_mechanism() {
        assert_tree_ensemble_wins("sinusoidal", &sinusoidal(2000));
    }

    #[test]
    fn a_tree_ensemble_beats_the_linear_family_on_a_step() {
        let truth = threshold(2000);
        let registry = MechanismRegistry::with_nonlinear_families();
        let assignments =
            fit(&truth, &registry, SelectionPolicy::BestScore, &SelectionOptions::default())
                .unwrap()
                .2;
        let node = child(&assignments, CHILD);
        assert!(is_tree(node.selected), "selected {:?}", node.selected);
        assert!(score(node, node.selected) > score(node, MechanismFamily::LinearGaussian));
        // The spline-interaction family needs two parents; with one it is recorded as failed.
        assert!(node.failed_families.iter().any(|(family, reason)| {
            *family == MechanismFamily::LinearSpline && reason.contains("at least two parents")
        }));
    }

    #[test]
    fn linear_truth_keeps_the_linear_family() {
        let truth = linear(2000);
        let assignments = fit(
            &truth,
            &trees_against_linear(),
            SelectionPolicy::BestScore,
            &SelectionOptions::default(),
        )
        .unwrap()
        .2;
        let node = child(&assignments, CHILD);
        assert_eq!(node.selected, MechanismFamily::LinearGaussian, "{:?}", node.candidates);
        assert_eq!(node.candidates.iter().filter(|c| is_tree(c.family)).count(), 2);
    }

    #[test]
    fn a_binary_node_with_a_nonlinear_logit_selects_a_tree_classifier() {
        let truth = quadratic_logit(3000);
        let assignments = fit(
            &truth,
            &trees_against_linear(),
            SelectionPolicy::BestScore,
            &SelectionOptions::default(),
        )
        .unwrap()
        .2;
        let node = child(&assignments, CHILD);
        assert!(
            matches!(
                node.selected,
                MechanismFamily::TreeBoostedCategorical | MechanismFamily::TreeForestCategorical
            ),
            "selected {:?}: {:?}",
            node.selected,
            node.candidates
        );
        assert!(score(node, node.selected) > score(node, MechanismFamily::Discrete));
        assert_eq!(node.selected.noise_inference_mode(), NoiseInferenceMode::Posterior);
    }

    #[test]
    fn additive_tree_noise_inversion_round_trips_and_samples_the_truth() {
        let truth = threshold(1500);
        let (_, store, assignments) = fit(
            &truth,
            &trees_against_linear(),
            SelectionPolicy::BestScore,
            &SelectionOptions::default(),
        )
        .unwrap();
        assert!(is_tree(child(&assignments, CHILD).selected));
        let slot = store.get(DenseNodeId::from_raw(CHILD));
        let MechanismSlot::TreeAdditive { sigma, .. } = slot else {
            panic!("tree additive expected, got {slot:?}");
        };
        let n = 1500;
        let x = parent_values(&truth, 1);
        let y = outcome(&truth);
        let batch = ParentBatch { n_rows: n, n_parents: 1, values: &x };
        let mut noise = vec![0.0; n];
        infer_noise_column(slot, &y, batch, &mut noise).unwrap();
        let mut replay = vec![0.0; n];
        evaluate_column(slot, batch, &noise, &mut replay, &mut MechanismWorkspace::default())
            .unwrap();
        for (a, b) in replay.iter().zip(&y) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
        let mut mode_noise = vec![0.0; n];
        let mode =
            infer_noise_column_rng(slot, &y, batch, &mut mode_noise, &mut CausalRng::from_seed(1))
                .unwrap();
        assert_eq!(mode, NoiseInferenceMode::Invertible);
        // The noise scale is the out-of-fold residual scale; its closeness to the generating 0.3
        // and the recovered step levels are measured over repeated samples by
        // `additive_tree_fit_recovers_the_step_truth_over_repeated_samples` in
        // `model_measurement.rs`.
        assert!(sigma.is_finite() && *sigma > 0.0, "sigma {sigma}");
        // Sampling at a fixed parent value is deterministic under a fixed seed and finite.
        for at in [0.8, -0.5] {
            let m = 4000;
            let parents = vec![at; m];
            let mut eps = vec![0.0; m];
            sample_noise_column(slot, m, &mut CausalRng::from_seed(5), &mut eps).unwrap();
            let mut draws = vec![0.0; m];
            evaluate_column(
                slot,
                ParentBatch { n_rows: m, n_parents: 1, values: &parents },
                &eps,
                &mut draws,
                &mut MechanismWorkspace::default(),
            )
            .unwrap();
            let mean = draws.iter().sum::<f64>() / m as f64;
            assert!(mean.is_finite(), "x = {at}: mean {mean}");
        }
        // The density is the Gaussian around the ensemble mean (the draw at zero noise) with the
        // fitted scale: -ln(sigma) - ln(2 pi) / 2 - (y - mean)^2 / (2 sigma^2) at every row.
        let mut lp = vec![0.0; n];
        log_prob_column(slot, &y, batch, &mut lp).unwrap();
        let mut ensemble_mean = vec![0.0; n];
        evaluate_column(
            slot,
            batch,
            &vec![0.0; n],
            &mut ensemble_mean,
            &mut MechanismWorkspace::default(),
        )
        .unwrap();
        for ((got, y), mean) in lp.iter().zip(&y).zip(&ensemble_mean) {
            let want = -sigma.ln()
                - 0.5 * (2.0 * std::f64::consts::PI).ln()
                - (y - mean).powi(2) / (2.0 * sigma * sigma);
            assert!((got - want).abs() < 1e-9, "log density {got} vs {want}");
        }
    }

    #[test]
    fn additive_tree_log_density_is_the_gaussian_around_the_ensemble_mean() {
        let truth = threshold(1500);
        let (_, store, _) = fit(
            &truth,
            &trees_against_linear(),
            SelectionPolicy::BestScore,
            &SelectionOptions::default(),
        )
        .unwrap();
        let slot = store.get(DenseNodeId::from_raw(CHILD));
        let MechanismSlot::TreeAdditive { sigma, .. } = slot else {
            panic!("tree additive expected, got {slot:?}");
        };
        let n = 1500;
        let x = parent_values(&truth, 1);
        let y = outcome(&truth);
        let batch = ParentBatch { n_rows: n, n_parents: 1, values: &x };
        // The density is the Gaussian around the ensemble mean (the draw at zero noise) with the
        // fitted scale: -ln(sigma) - ln(2 pi) / 2 - (y - mean)^2 / (2 sigma^2) at every row.
        let mut lp = vec![0.0; n];
        log_prob_column(slot, &y, batch, &mut lp).unwrap();
        let mut ensemble_mean = vec![0.0; n];
        evaluate_column(
            slot,
            batch,
            &vec![0.0; n],
            &mut ensemble_mean,
            &mut MechanismWorkspace::default(),
        )
        .unwrap();
        for ((got, y), mean) in lp.iter().zip(&y).zip(&ensemble_mean) {
            let want = -sigma.ln()
                - 0.5 * (2.0 * std::f64::consts::PI).ln()
                - (y - mean).powi(2) / (2.0 * sigma * sigma);
            assert!((got - want).abs() < 1e-9, "log density {got} vs {want}");
        }
    }

    #[test]
    fn categorical_tree_abduction_replays_the_observation_and_normalises() {
        let truth = quadratic_logit(3000);
        let (_, store, _) = fit(
            &truth,
            &trees_against_linear(),
            SelectionPolicy::BestScore,
            &SelectionOptions::default(),
        )
        .unwrap();
        let slot = store.get(DenseNodeId::from_raw(CHILD));
        assert!(matches!(slot, MechanismSlot::TreeCategorical { .. }), "{slot:?}");
        let n = 3000;
        let x = parent_values(&truth, 1);
        let t = outcome(&truth);
        let batch = ParentBatch { n_rows: n, n_parents: 1, values: &x };
        let mut noise = vec![0.0; n];
        let mode =
            infer_noise_column_rng(slot, &t, batch, &mut noise, &mut CausalRng::from_seed(3))
                .unwrap();
        assert_eq!(mode, NoiseInferenceMode::Posterior);
        let mut replay = vec![0.0; n];
        evaluate_column(slot, batch, &noise, &mut replay, &mut MechanismWorkspace::default())
            .unwrap();
        assert_eq!(replay, t);
        // Probabilities over the support sum to one at every row.
        let mut total = vec![0.0; n];
        for level in [0.0, 1.0] {
            let mut lp = vec![0.0; n];
            log_prob_column(slot, &vec![level; n], batch, &mut lp).unwrap();
            for (acc, l) in total.iter_mut().zip(&lp) {
                *acc += l.exp();
            }
        }
        assert!(total.iter().all(|v| (v - 1.0).abs() < 1e-9));
    }
}
