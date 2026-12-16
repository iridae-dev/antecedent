// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_stats::{gram, measurement_error::MeasurementErrorError};
mod model {
    include!("latent_body.rs");

    #[test]
    fn maximum_sum_start_keeps_the_declared_order() {
        let codes = [15; 64];
        let data = LatentClassData {
            codings: &codes,
            units: 1,
            coding_count: 64,
            categories: 16,
            latent_levels: 8,
        };
        let layout = Layout { j: 8, c: 16, k: 64, slots: 64, pinned: None };
        let row = sum_score_start(&data, &layout);
        let reference: Vec<_> = (0..8)
            .map(|l| {
                let d = 7.0 - l as f64;
                (-(d * d) / (2.0 * 0.3 * 0.3)).exp() + 1e-6
            })
            .collect();
        let sum: f64 = reference.iter().sum();
        assert!(
            row.into_iter().map(f64::to_bits).eq(reference.iter().map(|x| (x / sum).to_bits()))
        );
    }
    pub fn run() {
        use std::hint::black_box;
        let filter = std::env::args().nth(1).unwrap_or_default();
        for (label, n, j, k, shared) in [
            ("binary", 4096, 2, 5, false),
            ("ordinal", 2048, 3, 12, false),
            ("shared", 4096, 3, 20, true),
            ("pinned", 4096, 2, 2, true),
        ] {
            let mut rng = CausalRng::from_seed(47);
            let codings: Vec<_> = (0..n * k)
                .map(|a| {
                    if rng.next_f64() < 0.83 {
                        (a / k % j) as u8
                    } else {
                        (rng.next_f64() * j as f64) as u8
                    }
                })
                .collect();
            let data = LatentClassData {
                codings: &codings,
                units: n,
                coding_count: k,
                categories: j,
                latent_levels: j,
            };
            let constraints = LatentClassConstraints {
                exchangeable: shared,
                lowest_level: (k == 2).then(|| vec![0.915, 0.085]),
            };
            let layout = Layout {
                j,
                c: j,
                k,
                slots: if shared { 1 } else { k },
                pinned: constraints.lowest_level.clone(),
            };
            let settings =
                LatentClassSettings { starts: 2, max_iterations: 120, ..Default::default() };
            macro_rules! measure {
                ($tag:expr,$times:expr,$body:expr) => {{
                    let name = format!("{label}-{}", $tag);
                    if name.contains(&filter) {
                        let t = std::time::Instant::now();
                        let mut result = None;
                        for _ in 0..$times {
                            result = Some(black_box($body));
                        }
                        eprintln!("{name},{}", t.elapsed().as_micros());
                        println!("{name} {:?}", result.unwrap());
                    }
                }};
            }
            let start = sum_score_start(&data, &layout);
            let mut r = start.clone();
            let p = m_step(&data, &layout, &start);
            measure!("start", 20, sum_score_start(black_box(&data), &layout));
            measure!("maximize", 20, {
                let a = m_step(black_box(&data), &layout, &start);
                (a.pi, a.theta)
            });
            measure!("expect", 20, e_step(black_box(&data), &layout, &p, &mut r).to_bits());
            if format!("{label}-expect").contains(&filter) {
                println!("{:?}", r.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            }
            let fit = run_em(&data, &layout, start, &settings);
            measure!("errors", 4, standard_errors(black_box(&data), &layout, &fit));
            measure!("fit", 1, {
                let report = fit_latent_class(black_box(&data), &constraints, &settings).unwrap();
                assert!(report.converged && report.standard_errors.is_some());
                report
            });
        }
    }
}
fn main() {
    model::run()
}
