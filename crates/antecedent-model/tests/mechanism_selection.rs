//! Nonlinear and tree-ensemble mechanism selection against known truths, per-node
//! constraints, dependency-aware splits and selection provenance.
//!
//! The tree families fit through `antecedent-learn` providers, so the recovery and
//! round-trip tests are gated on the `ml-gbdt` and `ml-forest` features; everything
//! else (constraints, splits, failure records, capability flags) runs without them.

use antecedent_core::CausalRng;
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, MechanismAssignment, MechanismFamily,
    MechanismRegistry, ModelError, SelectionOptions, SelectionPolicy,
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

fn interaction(n: usize) -> Truth {
    let mut rng = CausalRng::from_seed(13);
    let x1: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let x2: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
    let e = gaussian_noise(&mut rng, n, 0.3);
    let y: Vec<f64> = x1.iter().zip(&x2).zip(&e).map(|((a, b), e)| a * b + e).collect();
    truth(&[("x1", x1), ("x2", x2)], &y)
}

#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
/// Linear against the tree families, for both outcome types.
#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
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
