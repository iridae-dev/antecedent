// SPDX-License-Identifier: MIT OR Apache-2.0
#[derive(Debug)]
pub struct RegimeKernelError(&'static str);
impl RegimeKernelError {
    fn from_message(m: &'static str) -> Self {
        Self(m)
    }
}
include!("body.rs");
fn main() {
    for (n, k) in [(65536, 2), (8192, 64), (2048, 257)] {
        let m = n * k;
        let scores: Vec<_> = (0..m).map(|i| (i as f64).sin()).collect();
        let actions: Vec<_> = (0..m).map(|i| scores[i] > 0.0).collect();
        let p: Vec<_> = (0..m).map(|i| 0.5 + scores[i] * 0.4).collect();
        let c: Vec<_> = (0..m).map(|i| 0.95 + scores[i] * 0.04).collect();
        let t = std::time::Instant::now();
        let mut result = None;
        for _ in 0..8 {
            result = Some(
                evaluate_g_formula_value(
                    std::hint::black_box(&scores),
                    &actions,
                    &p,
                    &c,
                    n,
                    k,
                    0.01,
                )
                .unwrap(),
            );
        }
        eprintln!("regime-{k},{}", t.elapsed().as_micros());
        println!("{result:?}");
    }
    for (q, p, c) in [(1.0, 0., 0.), (f64::NAN, 0., 0.), (1., 0.5, 0.), (f64::MAX, 0.5, 0.5)] {
        println!(
            "{:?}",
            evaluate_g_formula_value(&[q; 16], &[true; 16], &[p; 16], &[c; 16], 2, 8, 0.01)
                .unwrap_err()
        );
    }

    for i in [0, 7, 15] {
        let mut c = [0.5; 16];
        c[i] = 0.;
        println!(
            "{:?}",
            evaluate_g_formula_value(&[f64::MAX; 16], &[true; 16], &[0.5; 16], &c, 2, 8, 0.01)
                .unwrap_err()
        );
    }
}
