// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_stats::{
    DenseLinearAlgebra, FaerBackend, LeastSquaresWorkspace, StatsError as ModelError,
};
use std::hint::black_box as bb;
use std::sync::Arc;
struct FitFrame<'a> {
    parents: Vec<&'a [f64]>,
}
impl FitFrame<'_> {
    fn n_parents(&self) -> usize {
        self.parents.len()
    }
}
enum MechanismSlot {
    LinearGaussian { intercept: f64, coeffs: Arc<[f64]>, sigma: f64 },
}
include!("body.rs");
fn assembly(
    frame: &FitFrame,
    y: &[f64],
    ridge: f64,
    weights: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    include!("assembly.rs");
    (x, target)
}
fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}
fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    for (n, p) in [(128, 1), (1024, 4), (4097, 8)] {
        let cols: Vec<Vec<_>> = (0..p)
            .map(|j| {
                (0..n).map(|i| ((i + j * 13) as f64 * (1.71 + j as f64 * 0.19)).sin()).collect()
            })
            .collect();
        let frame = FitFrame { parents: cols.iter().map(Vec::as_slice).collect() };
        let y: Vec<_> =
            (0..n).map(|i| 0.125 + cols[0][i] * 1.3 + (i as f64 * 3.1).cos() * 0.02).collect();
        let weights: Vec<_> = (0..n).map(|i| [0., 1., 1., 2., 0., 3.][i % 6]).collect();
        let mut ws = LeastSquaresWorkspace::default();
        for (name, ridge, w) in [
            ("bootstrap", 0., Some(&weights[..])),
            ("ridge", 0.125, Some(&weights[..])),
            ("plain", 0., None),
        ] {
            let label = format!("{name}-{n}");
            let mut last = None;
            let t = std::time::Instant::now();
            for _ in 0..if label.contains(&filter) { (32768 / n).max(3) } else { 1 } {
                last = Some(
                    fit_linear_gaussian_weighted(bb(&frame), &y, FaerBackend, &mut ws, ridge, w)
                        .unwrap(),
                );
            }
            if label.contains(&filter) {
                eprintln!("{label},{}", t.elapsed().as_micros());
            }
            let MechanismSlot::LinearGaussian { intercept, coeffs, sigma } = last.unwrap();
            println!("{label} {:?} {:?}", bits(&[intercept, sigma]), bits(&coeffs));
            let label = format!("design-{name}-{n}");
            if label.contains(&filter) {
                let t = std::time::Instant::now();
                for _ in 0..524288 / n {
                    bb(assembly(bb(&frame), &y, ridge, w));
                }
                eprintln!("{label},{}", t.elapsed().as_micros());
            }
            let (x, target) = assembly(&frame, &y, ridge, w);
            println!("{:?} {:?}", bits(&x), bits(&target));
            let label = format!("rss-{name}-{n}");
            if label.contains(&filter) {
                let t = std::time::Instant::now();
                for _ in 0..524288 / n {
                    bb(data_rss(bb(&frame), &y, intercept, &coeffs, w));
                }
                eprintln!("{label},{}", t.elapsed().as_micros());
            }
            println!("{}", data_rss(&frame, &y, intercept, &coeffs, w).to_bits());
        }
    }
}
