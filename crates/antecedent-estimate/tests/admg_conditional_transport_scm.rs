//! Conditional transport against enumerated latent-SCM truth.
//!
//! The oracle never touches the symbolic layer: each bidirected edge is a binary
//! latent, the target population shifts the mechanism of every selected node,
//! and the truth is `P*(y | do(x), w) = P*(y, w | do(x)) / P*(w | do(x))`
//! enumerated in the target model. The route's answer is the checked formula,
//! bound to a catalog of every source experiment plus the target observational
//! joint, evaluated by the exact provider.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "binary levels and small graph coordinates"
)]

#[path = "common/admg_conditional_scm.rs"]
mod admg_conditional_scm;

use admg_conditional_scm::{Scm, query, request};
use antecedent_core::ExecutionContext;
use antecedent_estimate::{EstimationError, prepare_exact_admg_conditional_transport};
use antecedent_expr::{ExactEvaluationLimits, ExactTransportData};
use antecedent_identify::{
    ADMG_CONDITIONAL_DEFAULT_LIMITS, BoundConditionalTransportFunctional,
    ConditionalTransportDecision, WitnessSearch,
    decide_admg_conditional_transport, search_conditional_witness,
};

enum Outcome {
    Identified,
    Proven,
    NotCertified,
}

/// Exact fraction for the independent witness check (separate code from the
/// library's verifier: different representation and enumeration order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Frac(i128, i128);

fn gcd(a: i128, b: i128) -> i128 {
    if b == 0 { a.abs() } else { gcd(b, a % b) }
}

impl Frac {
    fn norm(n: i128, d: i128) -> Self {
        let g = gcd(n, d).max(1) * d.signum();
        Self(n / g, d / g)
    }
    fn parse(text: &str) -> Self {
        let (n, d) = text.split_once('/').expect("p/q");
        Self::norm(n.parse().unwrap(), d.parse().unwrap())
    }
    fn add(self, o: Self) -> Self {
        Self::norm(self.0 * o.1 + o.0 * self.1, self.1 * o.1)
    }
    fn mul(self, o: Self) -> Self {
        let (g1, g2) = (gcd(self.0, o.1).max(1), gcd(o.0, self.1).max(1));
        Self::norm((self.0 / g1) * (o.0 / g2), (self.1 / g2) * (o.1 / g1))
    }
    fn complement(self) -> Self {
        Self::norm(self.1 - self.0, self.1)
    }
}

/// One witness model as lookup tables keyed by node / edge, over `n` nodes.
struct WitnessScm<'a> {
    n: usize,
    model: &'a antecedent_identify::WitnessModelRecord,
}

impl WitnessScm<'_> {
    /// Joint mass of `world` (the intervened nodes' bits fixed) in one population,
    /// summed over every latent configuration (first latent varies slowest).
    fn mass(&self, target: bool, intervened: usize, world: usize) -> Frac {
        let cards: Vec<usize> = self.model.latents.iter().map(|l| l.probabilities.len()).collect();
        let configs: usize = cards.iter().product();
        let mut total = Frac(0, 1);
        for code in 0..configs {
            // Decode the mixed-radix latent configuration.
            let mut u = vec![0usize; cards.len()];
            let mut rest = code;
            for e in (0..cards.len()).rev() {
                u[e] = rest % cards[e];
                rest /= cards[e];
            }
            let mut m = Frac(1, 1);
            for (e, latent) in self.model.latents.iter().enumerate() {
                m = m.mul(Frac::parse(&latent.probabilities[u[e]]));
            }
            for node in 0..self.n {
                if intervened & (1 << node) != 0 {
                    continue;
                }
                let kernel = self
                    .model
                    .target
                    .iter()
                    .find(|k| target && k.node as usize == node)
                    .unwrap_or_else(|| {
                        self.model.source.iter().find(|k| k.node as usize == node).unwrap()
                    });
                let mut row = 0usize;
                for p in &kernel.parents {
                    row = row * 2 + ((world >> *p) & 1);
                }
                for edge in &kernel.latents {
                    let e = self.model.latents.iter().position(|l| l.edge == *edge).unwrap();
                    row = row * cards[e] + u[e];
                }
                let p = Frac::parse(&kernel.ones[row]);
                m = m.mul(if (world >> node) & 1 == 1 { p } else { p.complement() });
            }
            total = total.add(m);
        }
        total
    }
}

/// Independent re-check of a verified witness on the three-node test class
/// (node `i` is variable `i`): both models agree on every source experiment and
/// the target observational law, and the conditional differs at the level.
fn independently_verified(
    n: usize,
    w: &antecedent_identify::ConditionalWitnessRecord,
    y: &[usize],
    x: &[usize],
    c: &[usize],
) -> bool {
    let (a, b) = (WitnessScm { n, model: &w.first }, WitnessScm { n, model: &w.second });
    for mask in 0..(1usize << n) {
        for world in 0..(1usize << n) {
            if a.mass(false, mask, world) != b.mass(false, mask, world) {
                return false;
            }
        }
    }
    for world in 0..(1usize << n) {
        if a.mass(true, 0, world) != b.mass(true, 0, world) {
            return false;
        }
    }
    let bits = |vs: &[usize], levels: &[u8]| {
        vs.iter()
            .zip(levels)
            .fold((0usize, 0usize), |(m, s), (v, l)| (m | (1 << v), s | (usize::from(*l) << v)))
    };
    let (xm, xs) = bits(x, &w.treatment_level);
    let (cm, cs) = bits(c, &w.conditioned_level);
    let (ym, ys) = bits(y, &w.outcome_level);
    let value = |m: &WitnessScm<'_>| {
        let (mut num, mut den) = (Frac(0, 1), Frac(0, 1));
        for world in (0..(1usize << n)).filter(|wd| wd & xm == xs && wd & cm == cs) {
            let p = m.mass(true, xm, world);
            den = den.add(p);
            if world & ym == ys {
                num = num.add(p);
            }
        }
        assert!(den.0 > 0, "positive conditioning mass");
        Frac::norm(num.0 * den.1, num.1 * den.0)
    };
    let (va, vb) = (value(&a), value(&b));
    va != vb && Frac::parse(&w.first_value) == va && Frac::parse(&w.second_value) == vb
}

/// Decide, and when identified compare the point at every level of `x ∪ w`.
fn check(scm: &Scm, y: &[usize], x: &[usize], w: &[usize]) -> Outcome {
    let ctx = ExecutionContext::for_tests(3);
    let (catalog, data) = scm.catalog_and_laws();
    let decision = decide_admg_conditional_transport(
        &scm.diagram(),
        &query(y, x, w),
        &catalog,
        ADMG_CONDITIONAL_DEFAULT_LIMITS,
        &ctx,
    )
    .unwrap();
    let functional = match decision {
        ConditionalTransportDecision::Identified(bound) => bound,
        ConditionalTransportDecision::ProvenNonTransportable(proof) => {
            // Every verified witness is re-checked by the independent verifier
            // above and by the library verifier from its record.
            assert!(
                independently_verified(scm.n, proof.witness(), y, x, w),
                "directed={:?} bidirected={:?} selected={:?}",
                scm.directed,
                scm.bidirected,
                scm.selected
            );
            proof.recheck(&scm.diagram(), &query(y, x, w), &ctx).unwrap();
            return Outcome::Proven;
        }
        ConditionalTransportDecision::NotCertified(_) => return Outcome::NotCertified,
        other => panic!("a full catalog is never missing evidence or exhausted: {other:?}"),
    };
    for level in 0..(1usize << scm.n) {
        // One representative per level of x ∪ w.
        if (0..scm.n).any(|i| (level >> i) & 1 == 1 && !x.contains(&i) && !w.contains(&i)) {
            continue;
        }
        let expected = scm.truth(y, x, w, level).expect("positive parameterization");
        let point = evaluate(&functional, &data, x, w, level).unwrap();
        assert_eq!(point.probabilities.len(), expected.len());
        for (atom, (actual, truth)) in
            point.atoms.iter().zip(point.probabilities.iter().zip(&expected))
        {
            assert_eq!(atom.len(), y.len());
            assert!(
                (actual - truth).abs() < 1e-10,
                "y={y:?} x={x:?} w={w:?} level={level} directed={:?} bidirected={:?} selected={:?}: {actual} != {truth}",
                scm.directed,
                scm.bidirected,
                scm.selected
            );
        }
    }
    Outcome::Identified
}

fn evaluate(
    functional: &BoundConditionalTransportFunctional,
    data: &ExactTransportData,
    x: &[usize],
    w: &[usize],
    level: usize,
) -> Result<antecedent_expr::ExactDistribution, EstimationError> {
    let ctx = ExecutionContext::for_tests(3);
    prepare_exact_admg_conditional_transport(
        functional,
        data.clone(),
        &request(x, w, level),
        ExactEvaluationLimits::default(),
        &ctx,
    )?
    .evaluate(&ctx)
}

#[test]
fn every_three_node_conditional_query_matches_the_enumerated_truth() {
    let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
    let (mut identified, mut proven, mut not_certified, mut cross_checked) =
        (0usize, 0usize, 0usize, 0usize);
    for directed in 0..8usize {
        for bidirected in 0..8usize {
            for selected in 0..8usize {
                for params in 0..2 {
                    let scm = Scm {
                        n: 3,
                        directed: pairs
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| directed & (1 << i) != 0)
                            .map(|(_, e)| *e)
                            .collect(),
                        bidirected: pairs
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| bidirected & (1 << i) != 0)
                            .map(|(_, e)| *e)
                            .collect(),
                        selected: (0..3).filter(|i| selected & (1 << i) != 0).collect(),
                        params,
                        target_zero: Vec::new(),
                    };
                    for y in 0..3usize {
                        for w in (0..3usize).filter(|w| *w != y) {
                            let x = 3 - y - w;
                            for treatments in [vec![x], vec![]] {
                                match check(&scm, &[y], &treatments, &[w]) {
                                    Outcome::Identified => {
                                        identified += 1;
                                        // Cross-check on a sample: no witness search
                                        // ever verifies on an identified query.
                                        if params == 0
                                            && (directed + bidirected + selected + y) % 7 == 0
                                        {
                                            let ctx = ExecutionContext::for_tests(3);
                                            let search = search_conditional_witness(
                                                &scm.diagram(),
                                                &query(&[y], &treatments, &[w]),
                                                &mut |_| Ok(()),
                                                &ctx,
                                            )
                                            .unwrap();
                                            assert_eq!(search, WitnessSearch::NotFound);
                                            cross_checked += 1;
                                        }
                                    }
                                    Outcome::Proven => proven += 1,
                                    Outcome::NotCertified => not_certified += 1,
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "three-node sweep: identified {identified}, proven {proven}, not certified {not_certified}, identified cross-checked {cross_checked}"
    );
    // 64 graphs x 8 selections x 12 query shapes x 2 parameterizations.
    assert_eq!(identified + proven + not_certified, 64 * 8 * 12 * 2);
    assert_eq!(identified, 11_304, "identified {identified}");
    // Every reduced-joint s-hedge on three nodes (984 before the witness stage)
    // now carries an exactly verified two-model witness.
    assert_eq!(proven, 984, "proven {proven}");
    assert_eq!(not_certified, 0, "not certified {not_certified}");
    assert!(cross_checked > 100, "cross-checked {cross_checked}");
}

/// Deterministic 64-bit generator (splitmix64).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[test]
fn a_seeded_four_node_sample_matches_the_enumerated_truth() {
    let pairs: Vec<(usize, usize)> = (0..4).flat_map(|a| (a + 1..4).map(move |b| (a, b))).collect();
    let mut rng = Rng(0x2A2B_B1C0);
    let (mut identified, mut proven, mut not_certified, mut multi) =
        (0usize, 0usize, 0usize, 0usize);
    for _ in 0..400 {
        let directed = rng.below(64);
        let bidirected = rng.below(64);
        let scm = Scm {
            n: 4,
            directed: pairs
                .iter()
                .enumerate()
                .filter(|(i, _)| directed & (1 << i) != 0)
                .map(|(_, e)| *e)
                .collect(),
            bidirected: pairs
                .iter()
                .enumerate()
                .filter(|(i, _)| bidirected & (1 << i) != 0)
                .map(|(_, e)| *e)
                .collect(),
            selected: (0..4).filter(|_| rng.below(3) == 0).collect(),
            params: rng.below(3),
            target_zero: Vec::new(),
        };
        // A random role for every node: outcome, treatment, conditioned, or absent.
        let (mut y, mut x, mut w) = (Vec::new(), Vec::new(), Vec::new());
        for node in 0..4 {
            match rng.below(4) {
                0 => y.push(node),
                1 => x.push(node),
                2 => w.push(node),
                _ => {}
            }
        }
        if y.is_empty() || w.is_empty() {
            continue;
        }
        multi += usize::from(y.len() > 1 || w.len() > 1);
        match check(&scm, &y, &x, &w) {
            Outcome::Identified => identified += 1,
            Outcome::Proven => proven += 1,
            Outcome::NotCertified => not_certified += 1,
        }
    }
    eprintln!(
        "four-node sample: identified {identified}, proven {proven}, not certified {not_certified}, multi {multi}"
    );
    assert!(identified > 150, "identified {identified}");
    assert!(proven + not_certified > 15, "proven {proven}, not certified {not_certified}");
    assert!(multi > 100, "multi-variable outcomes or conditioned sets {multi}");
}

