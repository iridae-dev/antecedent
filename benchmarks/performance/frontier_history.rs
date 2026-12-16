// SPDX-License-Identifier: MIT OR Apache-2.0
use std::{cmp::Ordering, collections::BTreeMap, hint::black_box};
include!("history_body.rs");
fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    for (label, k) in [("binary", 2), ("ties", 33), ("distinct", 32771), ("sparse", 32771)] {
        let n = 32768;
        let rows = |offset: usize| {
            (0..n)
                .map(|i| Row {
                    index: if label == "sparse" { usize::MAX - i } else { i * 2 + offset },
                    weight: 1. + (i % 5) as f64,
                    score: ((i * 179 + offset) % k) as f64 / k as f64,
                    outcome: (i as f64 * 1.1).sin(),
                })
                .collect::<Vec<_>>()
        };
        let a = rows(0);
        let b = rows(1);
        let mut t = std::time::Instant::now();
        let (pairs, count) = match_rows(None, black_box(&a), &b);
        let name = format!("{label}-match");
        if name.contains(&filter) {
            for _ in 1..4 {
                black_box(match_rows(None, black_box(&a), &b));
            }
            eprintln!("{name},{}", t.elapsed().as_micros());
            println!("{count}");
            let mut out = Vec::new();
            for p in &pairs {
                for z in
                    [p.query as u64, p.donor as u64, p.weight.to_bits(), p.difference.to_bits()]
                {
                    out.extend(z.to_le_bytes());
                }
            }
            std::io::Write::write_all(&mut std::io::stdout(), &out).unwrap();
        }
        let weights: Vec<_> = pairs.iter().map(|p| p.weight).collect();
        let donors: Vec<_> = pairs.iter().map(|p| p.donor).collect();
        let noise: Vec<_> = pairs.iter().map(|p| p.difference.powi(2)).collect();
        let name = format!("{label}-error");
        if name.contains(&filter) {
            t = std::time::Instant::now();
            let mut result = None;
            for _ in 0..8 {
                result = black_box(abadie_imbens_standard_error(
                    black_box(&weights),
                    &donors,
                    &noise,
                    &noise,
                ));
            }
            eprintln!("{name},{}", t.elapsed().as_micros());
            println!("{name} {}", result.unwrap().to_bits());
        }
    }
}

#[test]
fn sparse_and_dense_donor_ids_preserve_first_noise_and_order() {
    let w = [1., 3., 1., 2., 5., 4.];
    let q = [2., 0., 1., 0., 3., 5.];
    let d = [3., 1., 7., 100., 200., 300.];
    let ids = [4usize, 2, 9, 4, 9, 2];
    let check = |ids: &[usize]| abadie_imbens_standard_error(&w, ids, &q, &d).unwrap().to_bits();
    assert_eq!(check(&ids), check(&ids.map(|i| usize::MAX - 10 + i)));
    assert!(abadie_imbens_standard_error(&[f64::NAN], &[0], &[1.], &[1.]).is_none());
}
