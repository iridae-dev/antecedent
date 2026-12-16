// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_core::{AssignmentDesign, ExposureLevel, ExposureMapping};
use antecedent_stats::StatsError;
mod interference;
use interference::{
    ExposureProbabilityMethod, exposure_probabilities, exposure_probability_level_work,
};
use std::hint::black_box;
use std::io::{BufWriter, Write};

fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let mut out = BufWriter::new(std::io::stdout().lock());
    for (name, n, degree) in [
        ("cluster", 10000, 4),
        ("count", 10000, 12),
        ("independent", 4096, 24),
        ("weighted", 512, 9),
        ("mixed", 2048, 12),
        ("irregular", 1024, 10),
        ("unequal", 4096, 11),
    ] {
        if !name.contains(&filter) {
            continue;
        }
        let mapping = match name {
            "cluster" => ExposureMapping::OwnTreatment,
            "irregular" | "weighted" | "mixed" => ExposureMapping::WeightedNeighborExposure,
            "unequal" => ExposureMapping::NeighborFraction,
            _ => ExposureMapping::NeighborCount,
        };
        let design = match name {
            "irregular" => AssignmentDesign::ClusterRandomization {
                clusters: (0..n).map(|i| (i / 2) as u32).collect(),
                treated_clusters: n / 4,
            },
            "cluster" => AssignmentDesign::ClusterRandomization {
                clusters: (0..n).map(|i| (i % 1000) as u32).collect(),
                treated_clusters: 500,
            },
            "independent" | "unequal" => AssignmentDesign::Bernoulli {
                probabilities: (0..n).map(|i| 0.1 + (i % 17) as f64 * 0.05).collect(),
            },
            _ => AssignmentDesign::CompleteRandomization { treated: n / 2 },
        };
        let incoming: Vec<Vec<_>> = (0..n)
            .map(|i| {
                (0..if matches!(name, "unequal" | "irregular") { i % (degree + 1) } else { degree })
                    .map(|j| {
                        let step = if name == "cluster" { [1, 7, 31, 101][j] } else { j + 1 };
                        let w = match name {
                            "weighted" => 1.0 / (j + 1) as f64,
                            "irregular" => 1. + ((i * 3 + j * 5) % 7) as f64,
                            "mixed" => 1. + (j % 3) as f64,
                            _ => 1.,
                        };
                        ((i + n - step) % n, w)
                    })
                    .collect()
            })
            .collect();
        let t = std::time::Instant::now();
        let quote = exposure_probability_level_work(&design, &incoming, &mapping, 2000);
        eprintln!("{name}-quote,{}", t.elapsed().as_micros());
        writeln!(out, "{quote:?}").unwrap();
        for own in [0., 1.] {
            let neighbors = match name {
                "cluster" => 0.,
                "weighted" => 1. / (1..=degree).map(|j| 1. / j as f64).sum::<f64>(),
                "mixed" | "unequal" | "irregular" => 0.5,
                _ => (degree / 2) as f64,
            };
            let t = std::time::Instant::now();
            let r = exposure_probabilities(
                &design,
                black_box(&incoming),
                &mapping,
                ExposureLevel { own, neighbors },
                2000,
                42,
            )
            .unwrap();
            eprintln!("{name}-{own},{}", t.elapsed().as_micros());
            assert_eq!(r.method, ExposureProbabilityMethod::Exact);
            for p in r.probabilities {
                out.write_all(&p.to_bits().to_le_bytes()).unwrap();
            }
        }
    }
}
