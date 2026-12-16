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

    #[test]
    fn periodic_fit_still_refuses_after_iteration_limit() {
        let ctx = ExecutionContext::production_default(17);
        let mut work = Work::new(&ctx);
        let h = EventHistory {
            catalog: (0..8).collect(),
            events: (0..2048)
                .map(|i| Arrival { kind: i % 8, time: i as f64 * 0.25 + 0.01 })
                .collect(),
            left: vec![Arrival { kind: 0, time: -1.0 }],
            window: EventWindow { start: 0.0, end: 512.0 },
        };
        let spec = HawkesFitSpec {
            decay: (0..64).map(|i| 0.7 + i as f64 * 0.003).collect(),
            column_cap: 0.8,
            iterations: 2000,
        };
        assert!(matches!(
            fit(&h, &spec, &mut work),
            Err(EventError::Fit("optimizer iteration limit"))
        ));
    }

    #[test]
    fn shared_rate_preserves_tiny_compensator_increments() {
        let h = EventHistory {
            catalog: vec![0, 1],
            events: vec![],
            left: vec![Arrival { kind: 0, time: 0.0 }],
            window: EventWindow { start: 0., end: 1. },
        };
        let mut state = HistoryState::at(&h, &[1.2; 4], 0.0, &h.left);
        let mut integral = [0.; 4];
        state.advance(1e-200, &mut integral);
        let expected = 1.2 * -(-1.2_f64 * 1e-200).exp_m1() / 1.2;
        assert_eq!(integral.map(f64::to_bits), [expected, 0., expected, 0.].map(f64::to_bits));
    }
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
                        time!("fit", 2, fit(black_box(&h), &spec, &mut w).unwrap());
                    }
                }
            }
        }
    }
}
fn main() {
    kernel::run()
}
