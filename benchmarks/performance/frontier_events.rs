// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_core::ExecutionContext;
use std::hint::black_box;
const OPERATION_BUDGET: usize = usize::MAX;
#[derive(Debug)]
enum EventError {
    Fit(&'static str),
    Numerical(&'static str),
    Budget,
    Unstable,
}
impl EventError {
    fn invalid(s: &'static str) -> Self {
        Self::Fit(s)
    }
}
struct EventWindow {
    start: f64,
    end: f64,
}
struct Arrival {
    kind: usize,
    time: f64,
}
struct EventHistory {
    catalog: Vec<usize>,
    events: Vec<Arrival>,
    left: Vec<Arrival>,
    window: EventWindow,
}
fn poll(ctx: &ExecutionContext) -> Result<(), EventError> {
    if ctx.cancellation.is_cancelled() { Err(EventError::Budget) } else { Ok(()) }
}
mod kernel {
    include!("events_body.rs");
    pub fn run() {
        use super::black_box;
        let filter = std::env::args().nth(1).unwrap_or_default();
        let ctx = ExecutionContext::production_default(17);
        for n in [2usize, 8, 17] {
            let m = 2048;
            let h = EventHistory {
                catalog: (0..n).collect(),
                events: (0..m)
                    .map(|i| Arrival {
                        kind: ((i * 2654435761usize) >> 17) % n,
                        time: i as f64 * 0.25 + 0.01 + ((i * 179) % 83) as f64 * 0.002,
                    })
                    .collect(),
                left: vec![Arrival { kind: 0, time: -1. }],
                window: EventWindow { start: 0., end: m as f64 * 0.25 },
            };
            let mut w = Work::new(&ctx);
            for (label, decay) in [
                ("common", vec![1.2; n * n]),
                ("mixed", (0..n * n).map(|i| 0.7 + i as f64 * 0.003).collect()),
            ] {
                let p = HawkesParameters {
                    baseline: vec![0.4; n],
                    branching: vec![0.12 / n as f64; n * n],
                    decay: decay.clone(),
                };
                macro_rules! time {
                    ($tag:expr,$times:expr,$body:expr) => {{
                        let name = format!("{}-{label}-{n}", $tag);
                        if name.contains(&filter) {
                            let start = std::time::Instant::now();
                            let mut result = None;
                            for _ in 0..$times {
                                result = Some(black_box($body));
                            }
                            eprintln!("{name},{}", start.elapsed().as_micros());
                            println!("{name} {:?} {}", result.unwrap(), w.remaining);
                        }
                    }};
                }
                time!(
                    "likelihood",
                    4,
                    log_likelihood(black_box(&h), &p, &mut w).unwrap().to_bits()
                );
                if label == "mixed" {
                    time!("offspring", 4, p.excitation_offspring(black_box(0), 16.).unwrap());
                    let design = Likelihood::new(&h, &decay, &mut w).unwrap();
                    time!("information", 32, black_box(&design).weak_information(&mut w).unwrap());
                    let x = [p.baseline.clone(), p.branching.clone()].concat();
                    let mut g = vec![0.; x.len()];
                    time!(
                        "gradient",
                        80,
                        design.evaluate(black_box(&x), &mut g, &mut w).unwrap().to_bits()
                    );
                    println!("{:?}", g.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                    if n <= 8 {
                        let spec = HawkesFitSpec { decay, column_cap: 0.8, iterations: 2000 };
                        time!("fit", 2, fit(black_box(&h), &spec, &mut w));
                    }
                }
            }
        }
    }
}
fn main() {
    kernel::run()
}
