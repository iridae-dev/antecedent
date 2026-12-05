// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../../robustness_fixtures/retained_entries.rs"]
mod fixtures;

use antecedent::analysis::events::PreparedMarkedDraw;
use antecedent::analysis::fitted_dependent_measurement::CompiledFittedDependentMeasurement;

#[test]
fn prepared_marked_draw_refuses_a_cancelled_context() {
    let ctx = fixtures::context();
    let plan = fixtures::marked_draw(&ctx, 0.5, 2, 16, 17).expect("valid marked draw");
    let drawn = PreparedMarkedDraw::execute(&plan, &ctx).expect("the control draws two paths");
    assert_eq!(drawn.len(), 2);
    assert!(drawn.iter().all(|path| path.len() <= 16));

    ctx.cancellation.cancel();
    let error = PreparedMarkedDraw::execute(&plan, &ctx).unwrap_err();
    assert!(fixtures::is_marked_cancellation(&error), "{error}");
}

#[test]
fn fitted_dependent_measurement_refuses_a_cancelled_context() {
    let ctx = fixtures::context();
    let counts = vec![70, 10, 10, 10, 5, 5, 5, 85];
    let plan = fixtures::fitted_measurement(&ctx, counts, 4, 1.0, 7).expect("valid checked table");
    let report = CompiledFittedDependentMeasurement::execute(&plan, &ctx)
        .expect("the control publishes four draws");
    assert_eq!(report.posterior_draws.len(), 4);

    ctx.cancellation.cancel();
    let error = CompiledFittedDependentMeasurement::execute(&plan, &ctx).unwrap_err();
    assert!(fixtures::is_measurement_cancellation(&error), "{error}");
}
