//! Nonlinear and tree-ensemble mechanism selection against known truths, per-node
//! constraints, dependency-aware splits and selection provenance.
//!
//! The tree families fit through `antecedent-learn` providers, so the recovery and
//! round-trip tests are gated on the `ml-gbdt` and `ml-forest` features; everything
//! else (constraints, splits, failure records, capability flags) runs without them.

use std::sync::Arc;

use antecedent_core::CausalRng;
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, MechanismAssignment, MechanismFamily,
    MechanismRegistry, ModelError, SelectionOptions,
    SelectionPolicy, SelectionRule, ValidationSplits,
};

fn uniform(rng: &mut CausalRng, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * rng.next_f64()
}

fn gaussian_noise(rng: &mut CausalRng, n: usize, sd: f64) -> Vec<f64> {
    (0..n).map(|_| sd * standard_normal(rng)).collect()
}

/// A known-truth child `y` of one or two parents. Returns the data and the graph.
struct Truth {
    data: TabularData,
    graph: Dag,
    /// Dense node of the outcome `y` (the last column).
    y_node: u32,
}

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

fn quadratic(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(11);
    let x: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> = x.iter().zip(&e).map(|(x, e)| 1.0 + 0.5 * x + 0.8 * x * x + e).collect();
    truth(&[("x", x)], &y)
}

fn interaction(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(13);
    let x1: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let x2: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> = x1.iter().zip(&x2).zip(&e).map(|((a, b), e)| a * b + e).collect();
    truth(&[("x1", x1), ("x2", x2)], &y)
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
fn sinusoidal(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(14);
    let x: Vec<f64> = (0..n).map(|_| uniform(&mut rng, -3.0, 3.0)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> = x.iter().zip(&e).map(|(x, e)| (2.0 * x).sin() + e).collect();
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

fn fit(
    truth: &Truth,
    registry: &MechanismRegistry,
    policy: SelectionPolicy,
    options: &SelectionOptions,
) -> Result<(CompiledCausalModel, CompiledMechanismStore, Vec<MechanismAssignment>), ModelError> {
    let compiled = CompiledCausalModel::compile(truth.graph.clone())?;
    let (store, assignments) =
        registry.assign_and_fit_with(&compiled, &truth.data, policy, options)?;
    Ok((compiled, store, assignments))
}

fn child(assignments: &[MechanismAssignment], node: u32) -> &MechanismAssignment {
    assignments.iter().find(|a| a.node == DenseNodeId::from_raw(node)).unwrap()
}

fn score(assignment: &MechanismAssignment, family: MechanismFamily) -> f64 {
    assignment.candidates.iter().find(|c| c.family == family).unwrap().score
}

fn is_tree(family: MechanismFamily) -> bool {
    family.id().starts_with("tree_")
}

/// Two parents, `y = x1^2 + sin(2 x2) + e`: additive and smooth, with no cross-parent term.
fn additive_smooth(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(17);
    let x1: Vec<f64> = (0..n).map(|_| uniform(&mut rng, -2.0, 2.0)).collect();
    let x2: Vec<f64> = (0..n).map(|_| uniform(&mut rng, -2.0, 2.0)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> =
        x1.iter().zip(&x2).zip(&e).map(|((a, b), e)| a * a + (2.0 * b).sin() + e).collect();
    truth(&[("x1", x1), ("x2", x2)], &y)
}

/// Two parents, `y = 1 + 2 x1 - x2 + e`.
fn linear_two_parents(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(18);
    let x1: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let x2: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> = x1.iter().zip(&x2).zip(&e).map(|((a, b), e)| 1.0 + 2.0 * a - b + e).collect();
    truth(&[("x1", x1), ("x2", x2)], &y)
}

/// Without a tree provider the basis families still recover the truth that suits each one,
/// and the linear family keeps a linear truth: the selected family is the simplest one that
/// earns its held-out score.
#[test]
fn basis_families_recover_the_family_that_suits_each_known_truth() {
    let registry = MechanismRegistry::with_heterogeneity_families();
    let cases: [(&str, Truth, MechanismFamily); 3] = [
        ("product", interaction(900), MechanismFamily::LinearInteractions),
        ("additive smooth", additive_smooth(1500), MechanismFamily::LinearSpline),
        ("linear", linear_two_parents(1500), MechanismFamily::LinearGaussian),
    ];
    for (name, truth, expected) in cases {
        let assignments =
            fit(&truth, &registry, SelectionPolicy::BestScore, &SelectionOptions::default())
                .unwrap()
                .2;
        let node = child(&assignments, truth.y_node);
        assert_eq!(node.selected, expected, "{name}: {:?}", node.candidates);
        if expected != MechanismFamily::LinearGaussian {
            // The nonlinear truth is worth the extra parameters: it beats the linear family.
            assert!(
                score(node, expected) > score(node, MechanismFamily::LinearGaussian) + 0.1,
                "{name}: {:?}",
                node.candidates
            );
        }
    }
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
mod with_providers {
    use super::*;
    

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
    fn a_tree_ensemble_recovers_a_quadratic_mechanism() {
        assert_tree_ensemble_wins("quadratic", &quadratic(2000));
    }

    #[test]
    fn a_tree_ensemble_recovers_an_interaction_mechanism() {
        assert_tree_ensemble_wins("interaction", &interaction(3000));
    }

    /// Serial dependence inflates shuffled scores of a flexible family; time-ordered
    /// splits remove the inflation, and agree with shuffled splits on independent rows.
    #[test]
    fn time_ordered_splits_remove_the_inflation_that_serial_dependence_causes() {
        let forest = MechanismFamily::TreeForestAdditive;
        let registry = trees_against_linear();
        let ordered = SelectionOptions {
            splits: ValidationSplits::TimeOrdered { purge: 0 },
            ..SelectionOptions::default()
        };
        let forest_score = |truth: &Truth, options: &SelectionOptions| {
            let assignments = fit(truth, &registry, SelectionPolicy::BestScore, options).unwrap().2;
            score(child(&assignments, truth.y_node), forest)
        };

        // Dependent rows: a slowly moving covariate and an unrelated slowly moving
        // outcome. Neighbouring rows are near copies, so a shuffled fold lets a held-out
        // row's neighbours train its prediction.
        let n = 1500;
        let mut rng = CausalRng::from_seed(31);
        let (mut x, mut y) = (vec![0.0; n], vec![0.0; n]);
        for t in 1..n {
            x[t] = 0.98 * x[t - 1] + 0.2 * standard_normal(&mut rng);
            y[t] = 0.98 * y[t - 1] + 0.2 * standard_normal(&mut rng);
        }
        let dependent = truth(&[("x", x)], &y);
        let inflated = forest_score(&dependent, &SelectionOptions::default());
        let honest = forest_score(&dependent, &ordered);
        assert!(inflated > honest + 0.1, "shuffled {inflated} vs time-ordered {honest}");

        // Independent rows: the two schemes agree up to the smaller training windows.
        let independent = sinusoidal(1800);
        let shuffled = forest_score(&independent, &SelectionOptions::default());
        let blocked = forest_score(&independent, &ordered);
        assert!((shuffled - blocked).abs() < 0.2, "shuffled {shuffled} vs time-ordered {blocked}");
    }
}
