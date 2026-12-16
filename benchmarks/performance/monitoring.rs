// SPDX-License-Identifier: MIT OR Apache-2.0
extern crate self as antecedent_kernels;
mod special;
use antecedent_stats::adaptive_inference::AdaptiveInferenceError;
pub use special::{norm_cdf, norm_inv, norm_pdf, norm_sf};
include!("panels.rs");
mod group_sequential;
use group_sequential::*;
use std::hint::black_box;

fn bits(xs: &[f64]) {
    println!("{:?}", xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
}
fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    for (label, f, side) in [
        ("three", vec![1. / 3., 2. / 3., 1.], Sidedness::OneSidedUpper),
        ("two", vec![1. / 3., 2. / 3., 1.], Sidedness::TwoSidedSymmetric),
        ("close", vec![0.4, 0.401, 0.402, 0.9, 1.], Sidedness::OneSidedUpper),
        ("many", (1..=10).map(|i| i as f64 / 10.).collect(), Sidedness::TwoSidedSymmetric),
    ] {
        if !label.contains(&filter) {
            continue;
        }
        for spending in [SpendingFunction::OBrienFlemingType, SpendingFunction::PocockType] {
            let name = format!("{label}-{}", spending.as_str());
            let t = std::time::Instant::now();
            let b = boundaries(black_box(&f), 0.025, spending, side, &|| false).unwrap();
            eprintln!("{name}-boundary,{}", t.elapsed().as_micros());
            bits(&b.critical);
            bits(&b.cumulative_spend);
            bits(&b.spend_increments);
            let t = std::time::Instant::now();
            let probs = [0., -2., 2., 6.].map(|d| {
                crossing_probabilities(black_box(&f), &b.critical, side, d, &|| false).unwrap()
            });
            eprintln!("{name}-cross,{}", t.elapsed().as_micros());
            for p in probs {
                bits(&p)
            }
            if label == "three" || label == "two" {
                let t = std::time::Instant::now();
                let s = stagewise_inference(
                    &f,
                    &b.critical,
                    side,
                    StagewiseLook { look: 2, statistic: 2.1 },
                    0.95,
                    &|| false,
                )
                .unwrap();
                eprintln!("{name}-inference,{}", t.elapsed().as_micros());
                bits(&[s.median_unbiased, s.lower, s.upper, s.p_value_at_null]);
            }
        }
    }
}
