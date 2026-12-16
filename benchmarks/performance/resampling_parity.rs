// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_stats::{dcor::*, survival::*};

fn main() {
    let mut state = 731_u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as usize
    };
    for case in 0..128 {
        let n = 32 + next() % 128;
        let a: Vec<_> = (0..n).map(|i| i % 3 == 0).collect();
        let times: Vec<_> = (0..=8).map(|i| i as f64).collect();
        let d: Vec<_> = (0..n)
            .map(|i| {
                if i % 7 == 0 {
                    9.0
                } else if case % 8 == 0 && i == 1 {
                    -0.0
                } else {
                    (1 + next() % 9) as f64
                }
            })
            .collect();
        let entry: Vec<_> =
            d.iter().map(|&t| if next() % 3 == 0 { 0.0 } else { t * 0.5 }).collect();
        let g: Vec<_> = (0..n)
            .flat_map(|i| times.iter().map(move |t| 1. / (1. + t * (1. + (i % 9) as f64) * 0.03)))
            .collect();
        let known = KnownCensoring { times: &times, survival: &g, minimum_probability: 0.01 };
        let seed = next() as u64;
        for ep in
            [SurvivalEndpoint::Survival, SurvivalEndpoint::CumulativeIncidence { target_cause: 2 }]
        {
            let code: Vec<_> = (0..n)
                .map(|i| {
                    if ep != SurvivalEndpoint::Survival && i % 29 == 0 {
                        2
                    } else {
                        (next() % 2) as i64
                    }
                })
                .collect();
            for delayed_entry in [None, Some(entry.as_slice())] {
                let r =
                    SurvivalRows { duration: &d, event_code: &code, treated: &a, delayed_entry };
                for k in [None, Some(&known)] {
                    let out = randomized_survival_bootstrap_intervals(&r, k, 8., ep, 219, seed);
                    println!(
                        "{:?}",
                        out.map(|s| (
                            s.rmst_difference.map(|v| v.map(f64::to_bits)),
                            s.difference_at_tau.map(f64::to_bits),
                            s.replicates_ok,
                            s.replicates_requested
                        ))
                    );
                }
            }
        }
        let scale = [1e-200, 1., 1e200, f64::MIN_POSITIVE][case % 4];
        let y: Vec<_> = (0..n).map(|_| (next() % 73) as f64 * scale).collect();
        let p = DistanceY::new(&y);
        for x in [&d, &entry, &y] {
            println!("{:?}", [distance_correlation(x, &y).to_bits(), p.correlate(x).to_bits()]);
        }
    }
}
