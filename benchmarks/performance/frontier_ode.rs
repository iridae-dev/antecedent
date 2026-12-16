// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_core::ExecutionContext;
#[derive(Debug)]
enum EquilibriumError {
    Resource(String),
    Nonconvergence { residual: f64 },
}
fn invalid(x: &str) -> EquilibriumError {
    EquilibriumError::Resource(x.into())
}
fn check_cancel(ctx: &ExecutionContext) -> Result<(), EquilibriumError> {
    if ctx.cancellation.is_cancelled() { Err(invalid("cancel")) } else { Ok(()) }
}
#[derive(Debug, PartialEq, Clone)]
pub struct Clamp {
    variable: usize,
    value: f64,
}
include!("ode_body.rs");
fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let ctx = ExecutionContext::production_default(17);
    for (n, points) in [(8, 2049), (128, 513), (512, 129)] {
        let mut initial: Vec<_> = (0..n).map(|i| (i as f64).cos()).collect();
        initial[0] = -0.;
        let times: Vec<_> = (0..points).map(|i| i as f64 * 0.03125).collect();
        for label in ["free", "clamped", "reject"] {
            let name = format!("{label}-{n}");
            if !name.contains(&filter) {
                continue;
            }
            let actions = if label == "clamped" {
                vec![
                    TimedClamp { time: 0.01, clamps: vec![Clamp { variable: n - 1, value: -0. }] },
                    TimedClamp {
                        time: 1.,
                        clamps: vec![
                            Clamp { variable: n - 1, value: 0.3 },
                            Clamp { variable: 0, value: 1. },
                        ],
                    },
                ]
            } else {
                vec![]
            };
            let rate = if label == "reject" { 100. } else { 0.25 };
            let t = std::time::Instant::now();
            let mut result = None;
            for _ in 0..4 {
                let calls = std::cell::Cell::new(0);
                let out = integrate(&initial, &times, &actions, OdePolicy::default(), &ctx, |v| {
                    calls.set(calls.get() + 1);
                    Ok(v.iter()
                        .zip(v.iter().cycle().skip(1))
                        .map(|(a, b)| b * 0.1 - rate * a)
                        .collect())
                })
                .unwrap();
                result = Some((out, calls.get()));
            }
            eprintln!("{name},{}", t.elapsed().as_micros());
            let (out, calls) = result.unwrap();
            println!("{name} {calls} {} {}", out.accepted_steps, out.rejected_steps);
            for v in out.times.into_iter().chain(out.states.into_iter().flatten()) {
                std::io::Write::write_all(&mut std::io::stdout(), &v.to_bits().to_le_bytes())
                    .unwrap();
            }
        }
    }
}

#[test]
fn repeated_clamp_keeps_the_last_value_and_signed_zero_in_the_drift() {
    let ctx = ExecutionContext::production_default(7);
    let at = |time, value| TimedClamp { time, clamps: vec![Clamp { variable: 0, value }] };
    let actions = [at(0., 2.), at(0., -0.), at(0.5, 1.)];
    let out = integrate(&[2., 0.], &[0., 0.5, 1.], &actions, OdePolicy::default(), &ctx, |v| {
        assert!(v[0].to_bits() == (-0.0_f64).to_bits() || v[0].to_bits() == 1.0_f64.to_bits());
        Ok(vec![3., v[0]])
    })
    .unwrap();
    assert_eq!(out.states[0][0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(out.states[1][0].to_bits(), 1.0_f64.to_bits());
}
