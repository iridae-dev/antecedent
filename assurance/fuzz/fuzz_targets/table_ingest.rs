//! Fuzz the dataset constructors with columns decoded from raw bytes: tabular, time-series,
//! panel, network and multi-environment data. Non-finite cells are passed through so the
//! missing-cell and refusal paths are exercised.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

use antecedent_data::table::TableView;
use antecedent_data::{
    MultiEnvironmentData, NetworkData, NetworkEdge, PanelData, PanelUnit, TabularData,
    TimeSeriesData,
};
use libfuzzer_sys::fuzz_target;

const MAX_ROWS: usize = 64;
const MAX_COLS: usize = 8;

fn read_f64(chunk: &[u8]) -> f64 {
    let mut raw = [0u8; 8];
    raw[..chunk.len()].copy_from_slice(chunk);
    f64::from_le_bytes(raw)
}

fn columns(data: &[u8], n_cols: usize, rows: usize) -> Vec<Vec<f64>> {
    let mut values = data.chunks(8).map(read_f64);
    (0..n_cols).map(|_| (0..rows).map(|_| values.next().unwrap_or(0.0)).collect()).collect()
}

fn named(cols: &[Vec<f64>]) -> Vec<(String, &[f64])> {
    cols.iter().enumerate().map(|(i, c)| (format!("v{i}"), c.as_slice())).collect()
}

fuzz_target!(|data: &[u8]| {
    let Some((head, rest)) = data.split_at_checked(3) else {
        return;
    };
    let n_cols = usize::from(head[0]) % MAX_COLS + 1;
    let rows = usize::from(head[1]) % MAX_ROWS + 1;
    let cols = columns(rest, n_cols, rows);

    let tabular = TabularData::from_f64_columns(named(&cols));
    let series = TimeSeriesData::from_f64_columns(named(&cols), u64::from(head[2]));
    if let Ok(table) = &tabular {
        let _ = table.row_count();
        let _ = table.with_schema(table.schema().clone());
        let names: Vec<String> = (0..cols.len()).map(|i| format!("v{i}")).collect();
        let _ = TabularData::try_from_schema_f64(
            table.schema().clone(),
            names.iter().map(String::as_str).zip(cols.iter().map(Vec::as_slice)),
        );
    }

    if let Ok(series) = &series {
        let _ = series.with_weights(vec![1.0; series.row_count()].into());
        let _ = series.with_time_index(series.time_index().clone());
        if let Ok(units) = MultiEnvironmentData::try_new(vec![series.clone(), series.clone()]) {
            let _ = units.env_count();
        }
        let panel_units = vec![
            PanelUnit { unit_id: u32::from(head[0]), series: series.clone() },
            PanelUnit { unit_id: u32::from(head[1]), series: series.clone() },
        ];
        if let Ok(panel) = PanelData::try_new(panel_units) {
            let _ = panel.total_rows();
            let _ = panel.as_multi_env();
        }
    }
    let _ = MultiEnvironmentData::try_new(Vec::<TimeSeriesData>::new());
    let _ = PanelData::try_new(Vec::<PanelUnit>::new());

    if let Ok(table) = tabular {
        let edges: Vec<NetworkEdge> = rest
            .chunks(10)
            .take(MAX_ROWS)
            .map(|c| {
                let weight = read_f64(c.get(2..).unwrap_or(&[]));
                NetworkEdge::new(
                    u64::from(c.first().copied().unwrap_or(0)) % (MAX_ROWS as u64 + 2),
                    u64::from(c.get(1).copied().unwrap_or(0)) % (MAX_ROWS as u64 + 2),
                    weight,
                )
            })
            .collect();
        if let Ok(network) = NetworkData::try_new(table, edges) {
            let _ = network.incoming(0);
            let _ = network.edges().len();
        }
    }
});
