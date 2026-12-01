//! Engineering tests of the surface `neyman_randomization_enumeration.rs` covers. `neyman_randomization_enumeration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent_estimate::randomized_neyman::{
    complete_unit_itt, weighted_itt,
};

fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    fn rec(start: usize, n: usize, k: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        for i in start..n {
            cur.push(i);
            rec(i + 1, n, k, cur, out);
            cur.pop();
        }
    }
    let mut out = Vec::new();
    rec(0, n, k, &mut Vec::new(), &mut out);
    out
}

fn close(a: f64, b: f64, what: &str) {
    assert!((a - b).abs() <= 1e-11 * (1.0 + a.abs().max(b.abs())), "{what}: {a} vs {b}");
}

const Y0: [f64; 9] = [0.0, 1.0, 1.0, 2.0, 2.5, 3.0, 7.0, 0.5, 12.0];
const TAU: [f64; 9] = [1.0, -2.0, 0.5, 4.0, 0.0, 3.0, -1.5, 6.0, -4.0];

fn y1() -> Vec<f64> {
    Y0.iter().zip(&TAU).map(|(a, b)| a + b).collect()
}

#[test]
fn hajek_contrast_with_constant_arm_probabilities_is_the_complete_randomization_contrast() {
    let y1 = y1();
    let n1 = 4;
    let (p1, p0) = (n1 as f64 / 9.0, 1.0 - n1 as f64 / 9.0);
    for treated in combinations(9, n1) {
        let mut outcomes = Vec::new();
        let mut flags = Vec::new();
        let mut probs = Vec::new();
        for i in 0..9 {
            let t = treated.contains(&i);
            outcomes.push(if t { y1[i] } else { Y0[i] });
            flags.push(t);
            probs.push(if t { p1 } else { p0 });
        }
        let weighted = weighted_itt(&outcomes, &flags, &probs, &[1.0; 9]).expect("weighted");
        let t: Vec<f64> = treated.iter().map(|&i| y1[i]).collect();
        let c: Vec<f64> = (0..9).filter(|i| !treated.contains(i)).map(|i| Y0[i]).collect();
        let plain = complete_unit_itt(&t, &c).expect("plain");
        close(weighted.effect, plain.effect, "effect");
        close(weighted.variance, plain.variance_upper_bound, "variance");
    }
}

