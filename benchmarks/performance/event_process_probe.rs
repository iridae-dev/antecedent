//! Native Hawkes stage timing and allocation measurements for the public launch fixture.
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::Study;
use antecedent::analysis::events::{
    EventForecastRequest, EventHistory, EventSource, EventWindow, EventWorldRequest, HawkesFitSpec,
    HawkesParameters,
};
use antecedent::design::decision_artifact::contract_from_json;
use antecedent::design::decision_eval::Verdict;
use antecedent_core::ExecutionContext;
use antecedent_core::measurement_record::ResourceProbe;
use antecedent_kernels::native_probe::{CountingAllocator, NativeProbe, set_counting};
use std::hint::black_box;
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure<T>(stage: &str, paths: usize, run: impl Fn() -> T, check: impl Fn(&T)) {
    check(&run());
    for repeat in 0..7 {
        let start = Instant::now();
        let value = black_box(run());
        let elapsed = start.elapsed().as_nanos();
        check(&value);
        println!("{stage},{paths},timing,{repeat},{elapsed},,,");
    }

    // Existing inputs and outputs from timing are outside the allocation windows.
    // Drop each counted output while counting is still enabled.
    for repeat in 0..7 {
        set_counting(true);
        NativeProbe.begin_window();
        let before = NativeProbe.allocation();
        let value = black_box(run());
        let after = NativeProbe.allocation().expect("allocator probe must observe the stage");
        drop(value);
        set_counting(false);
        let count = after.count - before.map_or(0, |sample| sample.count);
        let bytes = after.total_bytes - before.map_or(0, |sample| sample.total_bytes);
        let peak =
            after.peak_live_bytes.saturating_sub(before.map_or(0, |sample| sample.live_bytes));
        println!("{stage},{paths},allocation,{repeat},,{count},{bytes},{peak}");
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "a linear script of stage measurements sharing one fixture; splitting it would obscure it"
)]
fn main() {
    set_counting(false);
    let path = std::env::args_os().nth(1).expect("path to the launch fixture JSON");
    let fixture = std::fs::read_to_string(path).unwrap();
    let (history, mut worlds, contract): (EventHistory, EventWorldRequest, String) =
        serde_json::from_str(&fixture).unwrap();
    let contract = contract_from_json(&contract).unwrap();
    let parameters =
        HawkesParameters { baseline: vec![0.4], branching: vec![0.35], decay: vec![1.0] };
    let ctx = ExecutionContext::for_tests(11);
    // Closed-form exponential intensity and compensator. Sum over prior arrivals directly.
    let mut expected = -0.4 * history.window.end;
    for (i, event) in history.events.iter().enumerate() {
        let prior: f64 = history.events[..i].iter().map(|p| (p.time - event.time).exp()).sum();
        expected += (0.4 + 0.35 * prior).ln() + 0.35 * (event.time - history.window.end).exp_m1();
    }
    let prepared =
        Study::prepare_event_likelihood(history.clone(), parameters.clone(), &ctx).unwrap();
    println!(
        "stage,paths,pass,repeat,elapsed_ns,allocation_calls,allocated_bytes,peak_extra_live_bytes"
    );
    measure(
        "prepared_likelihood",
        0,
        || prepared.execute(&ctx).unwrap(),
        |value| assert!((value - expected).abs() < 1e-10),
    );

    let forecast = EventWindow { start: history.window.end, end: history.window.end + 4.0 };
    for paths in [1, 256, 1024] {
        let fitted = paths == 1;
        let source = if fitted {
            EventSource::Fitted {
                fit: HawkesFitSpec { decay: vec![1.0], column_cap: 0.9, iterations: 1600 },
                refits: 0,
            }
        } else {
            EventSource::Declared { parameters: parameters.clone() }
        };
        let request = EventForecastRequest {
            history: history.clone(),
            forecast,
            source,
            paths,
            max_events: 1024,
            seed: 403,
        };
        let prepared = Study::prepare_event_forecast(request.clone(), None, &ctx).unwrap();
        if paths == 256 {
            measure(
                "prepare_declared_forecast",
                paths,
                || Study::prepare_event_forecast(request.clone(), None, &ctx).unwrap(),
                |plan| assert_eq!(plan.program_identity(), prepared.program_identity()),
            );
        }
        let stage = if fitted { "fit_one_path" } else { "declared_paths" };
        measure(
            stage,
            paths,
            || prepared.execute(&ctx).unwrap(),
            |value| {
                assert_eq!(value.paths().len(), paths);
                assert!(
                    value
                        .paths()
                        .iter()
                        .flatten()
                        .all(|e| e.time >= forecast.start && e.time < forecast.end)
                );
                assert_eq!(value.fit().is_some(), fitted);
                if let Some(fit) = value.fit() {
                    assert!(fit.log_likelihood >= expected);
                }
            },
        );

        if !fitted {
            let law = prepared.execute(&ctx).unwrap();
            worlds.policy.paths = paths;
            for with_decision in [false, true] {
                let plan = Study::prepare_event_worlds(
                    &law,
                    worlds.clone(),
                    with_decision.then(|| contract.clone()),
                    &ctx,
                )
                .unwrap();
                let stage =
                    if with_decision { "paired_worlds_and_decision" } else { "paired_worlds" };
                measure(
                    stage,
                    paths,
                    || plan.execute(&ctx).unwrap(),
                    |value| {
                        assert_eq!(value.distribution.n_draws(), paths);
                        assert_eq!(value.grid.len(), 2);
                        assert_eq!(value.decision.is_some(), with_decision);
                        if let Some(decision) = &value.decision {
                            assert!(
                                matches!(&decision.verdict, Verdict::UniquelyOptimal(action) if action == "hold")
                            );
                        }
                    },
                );
            }
        }
    }
}
