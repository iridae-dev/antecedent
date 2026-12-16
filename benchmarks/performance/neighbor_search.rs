// SPDX-License-Identifier: MIT OR Apache-2.0
mod error {
    pub use antecedent_stats::StatsError;
}
mod matching;
mod matching_boxtree;
use antecedent_core::ExecutionContext;
use matching::{MatchingDistance, MatchingIndex};
use std::hint::black_box;
use std::io::{BufWriter, Write};

fn main() {
    let mut out = BufWriter::new(std::io::stdout().lock());
    let ctx = ExecutionContext::production_default(2);
    let filter = std::env::args().nth(1).unwrap_or_default();
    for (name, n, d) in [
        ("ci", 120, 3),
        ("line", 4096, 1),
        ("plane", 4096, 2),
        ("space", 4096, 3),
        ("wide", 1536, 8),
        ("ties", 1024, 3),
        ("tiny", 256, 3),
        ("huge", 256, 3),
    ] {
        if !name.contains(&filter) {
            continue;
        }
        let mut rng = antecedent_core::CausalRng::from_seed(23);
        let mut x: Vec<_> = (0..n * d)
            .map(|p| {
                let v = rng.next_f64() - 0.5;
                match name {
                    "ci" => (((p / d + p % d * 17) as f64) * 0.01).sin() + 0.05 * ((p / d) as f64),
                    "ties" => (v * 5.).round(),
                    "tiny" => v * 1e-200,
                    "huge" => v * 1e200,
                    _ => v,
                }
            })
            .collect();
        let metric = if d == 1 { MatchingDistance::Absolute } else { MatchingDistance::Euclidean };
        for k in [1, 3, 5, 17] {
            let mut distances = vec![0.; n];
            let mut all = Vec::new();
            let cycles = if name == "ci" { 200 } else { 1 };
            let t = std::time::Instant::now();
            for _ in 0..cycles {
                if name == "ci" {
                    for i in 1..n {
                        let j = rng.next_u64() as usize % (i + 1);
                        x.swap(i * d + 1, j * d + 1);
                    }
                }
                MatchingIndex::kth_self_distances_within(
                    black_box(&x),
                    n,
                    d,
                    metric,
                    k,
                    &mut distances,
                    &ctx,
                )
                .unwrap();
                all.extend_from_slice(&distances);
            }
            eprintln!("{name}-self{k},{}", t.elapsed().as_micros());
            for value in all {
                out.write_all(&value.to_bits().to_le_bytes()).unwrap();
            }
        }
        let ids: Vec<_> = (0..n).rev().collect();
        let t = std::time::Instant::now();
        let idx = MatchingIndex::exact_within(&x, d, &ids, metric, &ctx).unwrap();
        eprintln!("{name}-build,{}", t.elapsed().as_micros());
        let q: Vec<_> = x.iter().map(|&v| v * 0.99).collect();
        let mut rows = vec![0; n];
        let mut distances = vec![0.; n];
        let t = std::time::Instant::now();
        let ok = idx.match_all_within(&q, n, Some(0.15), &mut rows, &mut distances, &ctx).unwrap();
        eprintln!("{name}-match,{}", t.elapsed().as_micros());
        out.write_all(&ok.to_le_bytes()).unwrap();
        for (i, v) in rows.iter().zip(distances) {
            out.write_all(&i.to_le_bytes()).unwrap();
            out.write_all(&v.to_bits().to_le_bytes()).unwrap();
        }
        if d > 1 {
            let mut pairs = Vec::new();
            let mut results = Vec::new();
            let t = std::time::Instant::now();
            for row in q.chunks_exact(d) {
                idx.nearest_k(row, 5, &mut pairs).unwrap();
                results.extend_from_slice(&pairs);
            }
            eprintln!("{name}-top5,{}", t.elapsed().as_micros());
            for (i, v) in results {
                out.write_all(&i.to_le_bytes()).unwrap();
                out.write_all(&v.to_bits().to_le_bytes()).unwrap();
            }
        }
    }
}
