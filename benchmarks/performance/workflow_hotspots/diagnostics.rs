// SPDX-License-Identifier: MIT OR Apache-2.0
extern crate serde;
use antecedent_validate::staleness;
mod data_diagnostics;
use antecedent_core::ExecutionContext;
use antecedent_data::TabularData;
use data_diagnostics::*;
fn main() {
    let ctx = ExecutionContext::for_tests(5);
    for (n, p) in [(1000, 3), (10000, 3), (10000, 6), (100000, 4), (4096, 12)] {
        for mode in 0..3 {
            let names: Vec<_> = (0..p).map(|i| format!("x{i}")).collect();
            let cols: Vec<Vec<_>> = (0..p)
                .map(|j| {
                    (0..n)
                        .map(|i| match mode {
                            1 => {
                                if (i + j) % 19 == 0 {
                                    f64::NAN
                                } else {
                                    ((i + j) % 7) as f64
                                }
                            }
                            2 => {
                                if (i + j) % 2 == 0 {
                                    -0.0
                                } else {
                                    0.
                                }
                            }
                            _ => ((i as f64) * (j as f64 + 1.23)).sin(),
                        })
                        .collect()
                })
                .collect();
            let data = TabularData::from_f64_columns(
                names.iter().zip(&cols).map(|(k, v)| (k.as_str(), v.as_slice())),
            )
            .unwrap();
            let run = || {
                diagnose_data(
                    &data,
                    &DataDiagnostics::default(),
                    &DataDiagnosticContext::default(),
                    &ctx,
                )
                .unwrap()
            };
            println!("{}", serde_json::to_string(&run()).unwrap());
            if mode < 2 {
                let start = std::time::Instant::now();
                for _ in 0..6 {
                    std::hint::black_box(run());
                }
                eprintln!("profile-{n}x{p}-{mode},{}", start.elapsed().as_micros());
            }
        }
    }
}
