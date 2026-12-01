//! Engineering tests of the surface `events.rs` covers. `events.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent::Study;
use antecedent::analysis::events::{
    Arrival, EventError, EventForecastRequest, EventHistory, EventSource, EventWindow,
};
use antecedent::prelude::ExecutionContext;

fn history(end: f64, events: Vec<Arrival>) -> EventHistory {
    EventHistory {
        catalog: vec!["mention".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "news".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end },
        left: vec![],
        events,
        gaps: vec![],
    }
}

fn fixture_request(paths: Vec<Vec<Arrival>>) -> EventForecastRequest {
    EventForecastRequest {
        history: history(1.0, vec![]),
        forecast: EventWindow { start: 1.0, end: 3.0 },
        paths: paths.len(),
        source: EventSource::Fixture { paths },
        max_events: 128,
        seed: 51,
    }
}

#[path = "events_support/cluster_oracle.rs"]
mod common_truth;

#[test]
fn unmeasured_count_interval_is_withheld() {
    let ctx = ExecutionContext::for_tests(0);
    let request = fixture_request(vec![vec![], vec![]]);
    let plan = Study::prepare_event_forecast(request, None, &ctx).unwrap();
    let error = plan.count_interval(0, &ctx).unwrap_err();
    assert!(matches!(error, EventError::IntervalUnmeasured));
    assert_eq!(error.reason_code(), Some("uncertainty_representation_insufficient"));
}

