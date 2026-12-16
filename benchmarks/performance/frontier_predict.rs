// SPDX-License-Identifier: MIT OR Apache-2.0
use std::hint::black_box;
#[derive(PartialEq)]
enum EnsembleCrpsForm {
    Fair,
    Standard,
}
mod detail {
    pub const INVALID_LAW: () = ();
}
fn invalid(_: (), _: &str) {}
include!("predict_body.rs");
fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    macro_rules! measure {
        ($name:expr,$times:expr,$body:expr) => {{
            let name = $name;
            if name.contains(&filter) {
                let start = std::time::Instant::now();
                let mut result = 0;
                for _ in 0..$times {
                    result = black_box($body).to_bits();
                }
                eprintln!("{name},{}", start.elapsed().as_micros());
                println!("{name} {result}");
            }
        }};
    }
    let n = 8192;
    let mut x: Vec<_> = (0..n).map(|i| ((i * 179) % 4073) as f64 / 97.).collect();
    for shape in ["random", "ordered"] {
        if shape == "ordered" {
            x.sort_by(f64::total_cmp);
        }
        let atoms: Vec<_> = x.iter().map(|&v| (v, 1. / n as f64)).collect();
        measure!(format!("{shape}-atoms"), 64, crps_weighted_atoms(black_box(&atoms), 17.));
        measure!(
            format!("{shape}-empirical"),
            64,
            empirical(black_box(&x), &17., EnsembleCrpsForm::Standard).unwrap()
        );
        for y in [-10., 0., 17., 50.] {
            println!("{}", crps_weighted_atoms(&atoms, y).to_bits());
        }
    }
    measure!("fair", 256, crps_ensemble_energy_sorted(black_box(&x), 17., true));
    let w = vec![1. / 512.; 512];
    for d in [1, 2, 3, 4, 8, 16] {
        let y = vec![0.1; d];
        measure!(format!("energy-{d}"), 8, energy_score_weighted(black_box(&x), &w, d, &y));
        for scale in [1e-200, 1e200] {
            let a: Vec<_> = x[..16 * d].iter().map(|v| v * scale).collect();
            println!("{}", energy_score_weighted(&a, &w[..16], d, &y).to_bits());
        }
    }
}
