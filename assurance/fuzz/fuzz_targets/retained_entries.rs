// SPDX-License-Identifier: MIT OR Apache-2.0
#![no_main]

#[path = "../../robustness_fixtures/retained_entries.rs"]
mod fixtures;

use antecedent::analysis::events::PreparedMarkedDraw;
use antecedent::analysis::fitted_dependent_measurement::CompiledFittedDependentMeasurement;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let &[selector, size, budget, seed, ref counts @ ..] = data else { return };
    let ctx = fixtures::context();
    let cancel = selector & 2 != 0;
    if selector & 1 == 0 {
        let paths = 1 + usize::from(size % 4);
        let max_events = 1 + usize::from(budget % 16);
        let baseline = (f64::from(size) + 1.0) / 128.0;
        if let Ok(plan) = fixtures::marked_draw(&ctx, baseline, paths, max_events, u64::from(seed))
        {
            if cancel {
                ctx.cancellation.cancel();
            }
            match PreparedMarkedDraw::execute(&plan, &ctx) {
                Err(error) if cancel => assert!(fixtures::is_marked_cancellation(&error)),
                Ok(drawn) => {
                    assert!(!cancel);
                    assert_eq!(drawn.len(), paths);
                    assert!(drawn.iter().all(|path| path.len() <= max_events));
                }
                Err(_) => {}
            }
        }
    } else {
        let draws = 2 + u32::from(size % 8);
        let counts = counts.iter().take(8).map(|&count| u64::from(count)).collect();
        let prior = 0.5 + f64::from(budget) / 16.0;
        if let Ok(plan) = fixtures::fitted_measurement(&ctx, counts, draws, prior, u64::from(seed))
        {
            if cancel {
                ctx.cancellation.cancel();
                let error = CompiledFittedDependentMeasurement::execute(&plan, &ctx).unwrap_err();
                assert!(fixtures::is_measurement_cancellation(&error));
            } else {
                let report = CompiledFittedDependentMeasurement::execute(&plan, &ctx).unwrap();
                assert_eq!(report.posterior_draws.len(), draws as usize);
                assert!(report.posterior_draws.iter().flatten().all(|p| (0.0..=1.0).contains(p)));
            }
        }
    }
});
