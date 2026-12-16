// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_stats::{dcor::*, survival::*};
use std::hint::black_box;

fn measure<T>(name: &str, mut work: impl FnMut() -> T) -> T {
    let start = std::time::Instant::now();
    let out = black_box(work());
    eprintln!("{name},{}", start.elapsed().as_micros());
    out
}
fn bits(xs: &[f64]) {
    println!("{:?}", xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
}
fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    if "conditional".contains(&filter) {
        for m in [9, 257] {
            let n = 1024;
            let a: Vec<_> = (0..n).map(|i| i >= 512).collect();
            let z: Vec<_> = (0..n).map(|i| (i % 2) as f64).collect();
            let c: Vec<_> = (0..n).map(|i| (i / 2 % 2) as f64).collect();
            let d: Vec<_> = (0..n)
                .map(|i| if i % 11 < 5 { (i * 31 % (m - 1) + 1) as f64 } else { m as f64 })
                .collect();
            let left: Vec<_> =
                d.iter().enumerate().map(|(i, &t)| if i % 7 < 3 { t * 0.5 } else { 0.0 }).collect();
            for ep in [
                SurvivalEndpoint::Survival,
                SurvivalEndpoint::CumulativeIncidence { target_cause: 2 },
            ] {
                let code: Vec<_> = (0..n)
                    .map(|i| {
                        if i % 11 >= 4 {
                            0
                        } else if i % 3 == 0 && ep != SurvivalEndpoint::Survival {
                            2
                        } else {
                            1
                        }
                    })
                    .collect();
                let input = ConditionalObservationRows {
                    survival: SurvivalRows {
                        duration: &d,
                        event_code: &code,
                        treated: &a,
                        delayed_entry: Some(&left),
                    },
                    entry_stratum: &z,
                    censoring_stratum: &c,
                    population_weights: [0.41, 0.59],
                    censoring_floor: 0.01,
                };
                let name = format!(
                    "conditional-{m}-{}",
                    if ep == SurvivalEndpoint::Survival { "rmst" } else { "cif" }
                );
                let out = measure(&name, || {
                    standardized_conditional_survival(&input, m as f64, ep, 399, 17, || false)
                        .unwrap()
                });
                let s = out.summary;
                let b = out.band.unwrap();
                for v in
                    [&s.times, &s.control, &s.treated, &b.times, &b.difference, &b.lower, &b.upper]
                {
                    bits(v)
                }
                println!(
                    "{:?}",
                    (
                        s.rmst_control.map(f64::to_bits),
                        s.rmst_treated.map(f64::to_bits),
                        s.minimum_event_risk_set,
                        s.minimum_event_risk_set_by_arm,
                        out.minimum_censoring_survival.to_bits(),
                        b.replicates_ok,
                        b.minimum_horizon_risk_set
                    )
                );
            }
        }
    }
    for (label, m, delayed, weighted) in [
        ("ordinary", 3, false, false),
        ("dense", 512, false, false),
        ("late", 128, true, false),
        ("fixed", 4, true, true),
        ("wide", 64, true, true),
    ] {
        if !label.contains(&filter) {
            continue;
        }
        let n = 1024;
        let a: Vec<_> = (0..n).map(|i| i >= n / 2).collect();
        let grid: Vec<_> = (0..=m).map(|i| i as f64).collect();
        let tau = m as f64;
        let g: Vec<_> = (0..n)
            .flat_map(|i| grid.iter().map(move |t| 1. / (1. + t * (1. + (i % 7) as f64) * 0.01)))
            .collect();
        let known = KnownCensoring { times: &grid, survival: &g, minimum_probability: 0.001 };
        for ep in
            [SurvivalEndpoint::Survival, SurvivalEndpoint::CumulativeIncidence { target_cause: 1 }]
        {
            let cause: Vec<_> = (0..n)
                .map(|i| match (i % 8, a[i]) {
                    (0, _) | (1, false) => 1,
                    (2, _) => 2,
                    _ => 0,
                })
                .collect();
            let d: Vec<_> = (0..n)
                .map(|i| {
                    if cause[i] == 0 {
                        tau
                    } else if m == 3 {
                        cause[i] as f64
                    } else {
                        (1 + i * 31 % (m - 1)) as f64
                    }
                })
                .collect();
            let e: Vec<_> = cause
                .iter()
                .map(|&c| if ep == SurvivalEndpoint::Survival { c.min(1) } else { c })
                .collect();
            let l: Vec<_> = (0..n).map(|i| if i % 8 >= 6 { tau * 0.5 } else { 0. }).collect();
            let r = SurvivalRows {
                duration: &d,
                event_code: &e,
                treated: &a,
                delayed_entry: delayed.then_some(&l),
            };
            let k = weighted.then_some(&known);
            let name = format!(
                "{label}-{}",
                if ep == SurvivalEndpoint::Survival { "rmst" } else { "cif" }
            );
            let i = measure(&format!("{name}-interval"), || {
                randomized_survival_bootstrap_intervals(black_box(&r), k, tau, ep, 299, 17).unwrap()
            });
            println!(
                "{} {} {}",
                i.replicates_requested,
                i.replicates_ok,
                i.rmst_difference.is_some()
            );
            bits(&i.difference_at_tau);
            if let Some(v) = i.rmst_difference {
                bits(&v)
            }
            let b = measure(&format!("{name}-band"), || {
                randomized_survival_bootstrap_difference_band_with_observation(
                    black_box(&r),
                    k,
                    tau,
                    ep,
                    399,
                    17,
                    || false,
                )
                .unwrap()
            });
            println!("{} {:?}", b.replicates_ok, b.minimum_horizon_risk_set);
            for v in [&b.times, &b.difference, &b.lower, &b.upper] {
                bits(v)
            }
        }
    }
    if "dcor".contains(&filter) {
        for n in [31, 4096, 65536] {
            let y: Vec<_> = (0..n).map(|i| (i as f64 * 1.25).cos()).collect();
            let prep = DistanceY::new(&y);
            for t in [false, true] {
                let x: Vec<_> =
                    (0..n).map(|i| if t { (i % 13) as f64 } else { (i as f64).sin() }).collect();
                let name = format!("dcor-{n}-{t}");
                let v = measure(&name, || distance_correlation(black_box(&x), &y));
                let w = measure(&format!("{name}-prepared"), || prep.correlate(black_box(&x)));
                bits(&[v, w]);
                assert_eq!(v.to_bits(), w.to_bits())
            }
        }
    }
}
