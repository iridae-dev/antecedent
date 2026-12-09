//! Fuzz study construction through the public builder: a small byte-decoded table, graph and
//! average-effect query are compiled and prepared, and the event-forecast and inverse-outcome
//! requests are decoded from the same bytes.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

use antecedent::analysis::events::EventForecastRequest;
use antecedent::{InverseQuery, Study, TargetDirection};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::{PanelData, PanelUnit, TabularData, TimeSeriesData};
use antecedent_graph::{Dag, DenseNodeId};
use libfuzzer_sys::fuzz_target;

const MAX_ROWS: usize = 64;
const MAX_COLS: usize = 6;

fn real(chunk: &[u8]) -> f64 {
    let mut raw = [0u8; 8];
    raw[..chunk.len()].copy_from_slice(chunk);
    f64::from_le_bytes(raw)
}

fn pick<T: Copy>(options: &[T], byte: u8) -> T {
    options[usize::from(byte) % options.len()]
}

fuzz_target!(|data: &[u8]| {
    let ctx = ExecutionContext::production_default(0);

    // Event forecast requests decode from JSON and lower to a plan.
    if let Ok(request) = serde_json::from_slice::<EventForecastRequest>(data) {
        let _ = Study::prepare_event_forecast(request, None, &ctx);
    }

    let Some((head, rest)) = data.split_at_checked(4) else {
        return;
    };
    let n_cols = usize::from(head[0]) % (MAX_COLS - 1) + 2;
    let rows = usize::from(head[1]) % MAX_ROWS + 1;
    let mut values = rest.chunks(8).map(real);
    let columns: Vec<Vec<f64>> =
        (0..n_cols).map(|_| (0..rows).map(|_| values.next().unwrap_or(0.0)).collect()).collect();
    let named: Vec<(String, &[f64])> =
        columns.iter().enumerate().map(|(i, c)| (format!("v{i}"), c.as_slice())).collect();

    // The graph: byte-decoded edges over the table's variables.
    let mut dag = Dag::with_variables(n_cols as u32);
    for pair in rest.chunks(2).take(2 * n_cols) {
        if let [from, to] = pair {
            let from = DenseNodeId::from_raw(u32::from(*from) % n_cols as u32);
            let to = DenseNodeId::from_raw(u32::from(*to) % n_cols as u32);
            let _ = dag.insert_directed(from, to);
        }
    }
    let treatment = VariableId::from_raw(u32::from(head[2]) % n_cols as u32);
    let outcome = VariableId::from_raw(u32::from(head[3]) % n_cols as u32);
    let query = AverageEffectQuery::binary_ate(treatment, outcome);

    if let Ok(table) = TabularData::from_f64_columns(named.iter().map(|(n, c)| (n.as_str(), *c))) {
        let builder = Study::tabular(table).graph(dag.clone()).average_effect(query.clone());
        if let Ok(study) = builder.build() {
            let _ = study.prepare(&ctx);
        }
    }
    if let Ok(series) =
        TimeSeriesData::from_f64_columns(named.iter().map(|(n, c)| (n.as_str(), *c)), 1)
    {
        let _ = Study::series(series.clone()).graph(dag.clone()).build();
        let unit = PanelUnit { unit_id: 0, series };
        if let Ok(panel) = PanelData::try_new(vec![unit]) {
            let _ = Study::panel(panel).graph(dag).build();
        }
    }

    // The inverse-outcome question.
    let numbers: Vec<f64> = rest.chunks(8).take(3).map(real).collect();
    let at = |i: usize| numbers.get(i).copied().unwrap_or(0.0);
    let queries = [
        InverseQuery::TargetMean {
            threshold: at(0),
            direction: pick::<TargetDirection>(
                &[TargetDirection::AtLeast, TargetDirection::AtMost],
                head[0],
            ),
        },
        InverseQuery::ChanceConstraint { threshold: at(0), probability: at(1) },
        InverseQuery::Quantile { level: at(1), threshold: at(2) },
        InverseQuery::ObservationalScenarios,
    ];
    let _ = pick::<InverseQuery>(&queries, head[1]);
});
