//! Exact evaluation of recovery formulas against enumerated SCM truth,
//! the downstream effect, the bounded-class sweep and the observed-law refusals.
#![allow(clippy::cast_possible_truncation, reason = "test indices are small")]

mod support {
    pub mod recovery_scm;
}

use antecedent_core::{ExecutionContext, LawOrigin};
use antecedent_estimate::evaluate_exact_recovery;
use antecedent_graph::DenseNodeId;
use antecedent_identify::{
    RecoveredEffectQuery, RecoveryDecision, RecoveryDerivation, RecoveryDetail, RecoveryLimits,
    WitnessMechanism, decide_observation_recovery, verify_recovery_witness,
};
use support::recovery_scm::{MModel, Rng, dags};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn derive(model: &MModel, effect: Option<&RecoveredEffectQuery>) -> Box<RecoveryDerivation> {
    match decide_observation_recovery(
        &model.graph,
        &model.query(),
        &model.catalog(),
        effect,
        RecoveryLimits::default(),
        &ctx(),
    )
    .unwrap()
    {
        RecoveryDecision::Recovered(d) => d,
        RecoveryDecision::NonRecoverable(_) => panic!("expected recoverable"),
    }
}

fn close(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance)
}

/// The complete-case analysis `P(X, O | R = 1)` a wrong implementation would give.
fn complete_case(model: &MModel) -> Vec<f64> {
    let law = model.observed_law();
    let s = (model.k + model.m) as usize;
    let mut out = vec![0.0; 1 << s];
    let vars = model.observed_variables();
    let proxy_start = 2 * model.k + model.m;
    let card = |n: u32| if n >= proxy_start { 3 } else { 2 };
    let mut total = 0.0;
    for (index, p) in law.probabilities().iter().enumerate() {
        let mut rest = index;
        let mut levels = vec![0usize; vars.len()];
        for (i, n) in vars.iter().enumerate().rev() {
            levels[i] = rest % card(*n);
            rest /= card(*n);
        }
        let level = |node: u32| levels[vars.iter().position(|n| *n == node).unwrap()];
        if *p == 0.0 || (0..model.k).any(|i| level(model.r(i)) != 1) {
            continue;
        }
        let target = (0..model.k)
            .map(|i| level(model.proxy(i)))
            .chain((0..model.m).map(|j| level(model.o(j))));
        out[target.fold(0usize, |acc, b| (acc << 1) | b)] += p;
        total += p;
    }
    out.iter().map(|p| p / total).collect()
}

#[test]
fn single_censoring_recovery_matches_the_enumerated_truth() {
    // O -> X, O -> R: R _||_ X | O, so P(X, O) = P(X | O, R = 1) P(O).
    let model = MModel::new(1, 1, &[(1, 0)], &[vec![1]], 21).unwrap();
    let derivation = derive(&model, None);
    let recovered = evaluate_exact_recovery(&derivation, &model.observed_law(), &ctx()).unwrap();
    let truth = model.truth();
    assert!(
        close(recovered.law().probabilities(), &truth, 1e-12),
        "{:?} vs {truth:?}",
        recovered.law().probabilities()
    );
    // The fixture discriminates: complete-case analysis is wrong here.
    let naive = complete_case(&model);
    assert!(naive.iter().zip(&truth).any(|(a, b)| (a - b).abs() > 1e-3), "{naive:?} {truth:?}");
    // The derived law carries its provenance and never claims to be observed.
    assert!(
        matches!(&recovered.descriptor().origin, LawOrigin::Recovered { derivation: d } if d.as_ref() == derivation.identity())
    );
    // The table's own provenance comes from the derivation, never the observed
    // snapshot, so it cannot pose as the observed pattern law: offered back as the
    // observed law, it is refused on its snapshot before anything is evaluated.
    assert_eq!(recovered.law().snapshot_identity(), format!("recovered:{}", derivation.identity()));
    assert_ne!(recovered.law().snapshot_identity(), model.observed_law().snapshot_identity());
    assert_eq!(
        recovered.law().snapshot_identity(),
        format!("recovered:{}", recovered.derivation_identity())
    );
    let posed = evaluate_exact_recovery(&derivation, recovered.law(), &ctx()).unwrap_err();
    assert_eq!(posed.detail, antecedent_identify::RecoveryDetail::InvalidObservedLaw);
    assert!(posed.message.contains("snapshot"), "{posed}");
    // The descriptor never supplies a population law to a catalog route.
    assert_ne!(recovered.descriptor().origin, LawOrigin::Measured);
    // Closed form P(x | o, R = 1) P(o) straight from the table.
    let law = model.observed_law();
    let p = law.probabilities(); // axes O, R, X* (levels 0, 1, ?)
    let at = |o: usize, r: usize, x: usize| p[o * 6 + r * 3 + x];
    for x in 0..2 {
        for o in 0..2 {
            let p_o: f64 =
                (0..2).flat_map(|r| (0..3).map(move |s| (r, s))).map(|(r, s)| at(o, r, s)).sum();
            let cc = at(o, 1, x) / (at(o, 1, 0) + at(o, 1, 1));
            assert!((recovered.law().probabilities()[x * 2 + o] - cc * p_o).abs() < 1e-12);
        }
    }
}

#[test]
fn cross_censoring_matches_the_enumerated_truth() {
    // X0 -> X1, X0 -> R1, X1 -> R0: each missingness depends on the other variable.
    let model = MModel::new(2, 0, &[(0, 1)], &[vec![1], vec![0]], 8).unwrap();
    let derivation = derive(&model, None);
    let record = derivation.record();
    assert_eq!(record.factors[0].conditioning, vec![3, 5], "p(R0 = 1 | X1) via (R1, X*1)");
    assert_eq!(record.factors[1].conditioning, vec![2, 4], "p(R1 = 1 | X0) via (R0, X*0)");
    let recovered = evaluate_exact_recovery(&derivation, &model.observed_law(), &ctx()).unwrap();
    let truth = model.truth();
    assert!(
        close(recovered.law().probabilities(), &truth, 1e-12),
        "{:?} vs {truth:?}",
        recovered.law().probabilities()
    );
    let naive = complete_case(&model);
    assert!(naive.iter().zip(&truth).any(|(a, b)| (a - b).abs() > 1e-3));
    // Hand-derived: P(x0, x1) = P(R = 11, x0, x1) / [p(R0 = 1 | x1) p(R1 = 1 | x0)],
    // p(R0 = 1 | x1) = P(R0 = 1, R1 = 1, X*1 = x1) / P(R1 = 1, X*1 = x1).
    let law = model.observed_law();
    let p = law.probabilities(); // axes R0, R1, X*0, X*1
    let at = |r0: usize, r1: usize, a: usize, b: usize| p[((r0 * 2 + r1) * 3 + a) * 3 + b];
    let sum = |f: &dyn Fn(usize, usize, usize, usize) -> bool| -> f64 {
        let mut total = 0.0;
        for r0 in 0..2 {
            for r1 in 0..2 {
                for a in 0..3 {
                    for b in 0..3 {
                        if f(r0, r1, a, b) {
                            total += at(r0, r1, a, b);
                        }
                    }
                }
            }
        }
        total
    };
    for x0 in 0..2 {
        for x1 in 0..2 {
            let p_r0 = sum(&|r0, r1, _, b| r0 == 1 && r1 == 1 && b == x1)
                / sum(&|_, r1, _, b| r1 == 1 && b == x1);
            let p_r1 = sum(&|r0, r1, a, _| r0 == 1 && r1 == 1 && a == x0)
                / sum(&|r0, _, a, _| r0 == 1 && a == x0);
            let hand = at(1, 1, x0, x1) / (p_r0 * p_r1);
            assert!((hand - truth[x0 * 2 + x1]).abs() < 1e-12);
            assert!((recovered.law().probabilities()[x0 * 2 + x1] - hand).abs() < 1e-12);
        }
    }
}

#[test]
fn the_colluder_archetype_has_a_recoverable_target() {
    // X0 -> R1 <- R0 (a colluder). The class refuses it as an unsupported
    // mechanism; this checks, by enumeration, that the refusal is not hiding a
    // nonrecoverable target: P(X0, X1) = P(R = 11, x0, x1) / [p(R0 = 1) p(R1 = 1 | x0, R0 = 1)].
    let mut model = MModel::new(2, 0, &[(0, 1)], &[vec![], vec![0]], 13).unwrap();
    model.graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(3)).unwrap();
    model.mechanisms.insert(3, vec![0.3, 0.6, 0.7, 0.2]);
    let truth = model.truth();
    let law = model.observed_law();
    let p = law.probabilities(); // R0, R1, X*0, X*1
    let at = |r0: usize, r1: usize, a: usize, b: usize| p[((r0 * 2 + r1) * 3 + a) * 3 + b];
    let r0: f64 = (0..2)
        .flat_map(|r1| (0..3).flat_map(move |a| (0..3).map(move |b| (r1, a, b))))
        .map(|(r1, a, b)| at(1, r1, a, b))
        .sum();
    for x0 in 0..2 {
        let joint: f64 = (0..3).map(|b| at(1, 1, x0, b)).sum();
        let cond: f64 = (0..2)
            .flat_map(|r1| (0..3).map(move |b| (r1, b)))
            .map(|(r1, b)| at(1, r1, x0, b))
            .sum();
        for x1 in 0..2 {
            let formula = at(1, 1, x0, x1) / (r0 * (joint / cond));
            assert!((formula - truth[x0 * 2 + x1]).abs() < 1e-12);
        }
    }
    let error = decide_observation_recovery(
        &model.graph,
        &model.query(),
        &model.catalog(),
        None,
        RecoveryLimits::default(),
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(error.detail, RecoveryDetail::UnsupportedMechanism);
}

/// The test SCM with a witness model's mechanisms (`k / 60`, graph parent order),
/// checked to be positive and one mechanism per non-proxy node on its graph parents.
fn witness_model(model: &MModel, mechanisms: &[WitnessMechanism]) -> MModel {
    let mut out = model.clone();
    assert_eq!(mechanisms.len(), (2 * model.k + model.m) as usize);
    for mechanism in mechanisms {
        let parents: Vec<u32> = model
            .graph
            .parents(DenseNodeId::from_raw(mechanism.node))
            .iter()
            .map(|p| p.raw())
            .collect();
        assert_eq!(mechanism.parents, parents, "a witness mechanism is not on its graph parents");
        assert!(mechanism.numerators.iter().all(|k| *k > 0 && *k < 60), "non-positive witness");
        let table = mechanism.numerators.iter().map(|k| f64::from(*k) / 60.0).collect();
        assert!(out.mechanisms.insert(mechanism.node, table).is_some(), "not a non-proxy node");
    }
    out
}

/// Every graph of one (k, m) size, or a seeded sample of `limit` of them.
fn sweep(k: u32, m: u32, limit: Option<usize>, seed: u64) -> (usize, usize, usize) {
    let s = k + m;
    let substantive = dags(s);
    let parent_sets = 1u64 << s;
    let total = substantive.len() as u64 * parent_sets.pow(k);
    let mut rng = Rng::new(seed);
    let picks: Vec<u64> = match limit {
        None => (0..total).collect(),
        Some(n) => (0..n).map(|_| rng.below(total)).collect(),
    };
    let (mut recovered, mut witnessed, mut gaps) = (0, 0, 0);
    for (i, pick) in picks.iter().enumerate() {
        let mut rest = *pick;
        let edges = &substantive[(rest % substantive.len() as u64) as usize];
        rest /= substantive.len() as u64;
        let responses: Vec<Vec<u32>> = (0..k)
            .map(|_| {
                let mask = rest % parent_sets;
                rest /= parent_sets;
                (0..s).filter(|b| (mask >> b) & 1 == 1).collect()
            })
            .collect();
        let model = MModel::new(k, m, edges, &responses, seed ^ (i as u64)).unwrap();
        let violating = (0..k).any(|i| responses[i as usize].contains(&i));
        match decide_observation_recovery(
            &model.graph,
            &model.query(),
            &model.catalog(),
            None,
            RecoveryLimits::default(),
            &ctx(),
        ) {
            Ok(RecoveryDecision::Recovered(d)) => {
                assert!(
                    !violating,
                    "a self-censoring graph was recovered: {edges:?} {responses:?}"
                );
                let law = evaluate_exact_recovery(&d, &model.observed_law(), &ctx()).unwrap();
                assert!(
                    close(law.law().probabilities(), &model.truth(), 1e-10),
                    "{edges:?} {responses:?}"
                );
                recovered += 1;
            }
            Ok(RecoveryDecision::NonRecoverable(w)) => {
                assert!(violating, "a compliant graph was declared nonrecoverable");
                verify_recovery_witness(&model.graph, &model.query(), &w).unwrap();
                // Independently of the library's verifier: both witness models,
                // enumerated by the test SCM, give the same observed pattern law
                // and different targets.
                assert_eq!(w.edge.1, model.r(w.edge.0), "the witness names a self-censoring edge");
                let (a, b) = (witness_model(&model, &w.first), witness_model(&model, &w.second));
                assert!(
                    close(
                        a.observed_law().probabilities(),
                        b.observed_law().probabilities(),
                        1e-12
                    ),
                    "witness models disagree on the observed law: {edges:?} {responses:?}"
                );
                assert!(!close(&a.truth(), &b.truth(), 1e-6), "witness targets agree: {edges:?}");
                witnessed += 1;
            }
            Err(e) if e.detail == RecoveryDetail::WitnessUnavailable => gaps += 1,
            Err(e) => panic!("{e}"),
        }
    }
    (recovered, witnessed, gaps)
}

#[test]
fn every_graph_of_the_bounded_class_matches_truth_or_has_a_verified_witness() {
    // Exhaustive for up to three substantive nodes with k <= 2, and k = 3 with no
    // fully observed variable; seeded samples at the larger sizes.
    let mut totals = (0, 0, 0);
    for (k, m, limit) in [
        (1, 0, None),
        (1, 1, None),
        (1, 2, None),
        (2, 0, None),
        (2, 1, None),
        (3, 0, None),
        (2, 2, Some(400)),
        (3, 1, Some(300)),
        (3, 2, Some(150)),
    ] {
        let (r, w, g) = sweep(k, m, limit, 7 + u64::from(k * 10 + m));
        assert!(r > 0 && w > 0, "k={k} m={m}: {r} recovered, {w} witnessed");
        totals = (totals.0 + r, totals.1 + w, totals.2 + g);
    }
    // Non-vacuous counts; the listed-gap set is empty in this class.
    assert!(totals.0 >= 2000, "{totals:?}");
    assert!(totals.1 >= 12000, "{totals:?}");
    assert_eq!(totals.2, 0, "listed gaps (witness unavailable): {totals:?}");
}

