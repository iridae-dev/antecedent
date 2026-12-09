//! discovery-parity PCMCI multi-var conformance (edge set + val/p matrix entries).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use antecedent_core::{
    CausalSchemaBuilder, ExecutionContext, Lag, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_discovery::{DiscoveryConstraints, DiscoveryWorkspace, Pcmci, TemporalConstraints};
use antecedent_test_support::{conformance_dir, load_expected_json};
use serde_json::Value as JsonValue;

fn fixture_dir() -> PathBuf {
    conformance_dir("discovery/pcmci_multivar")
}

fn close(a: f64, b: f64, atol: f64, rtol: f64) -> bool {
    (a - b).abs() <= atol + rtol * b.abs()
}

fn load_series(expected: &JsonValue) -> (TimeSeriesData, Vec<VariableId>, Vec<String>) {
    let names: Vec<String> = expected["variables"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let csv = fs::read_to_string(fixture_dir().join("data.csv")).expect("data.csv");
    let mut cols: Vec<Vec<f64>> = names.iter().map(|_| Vec::new()).collect();
    for (i, line) in csv.lines().enumerate() {
        if i == 0 {
            continue;
        }
        for (j, part) in line.split(',').enumerate() {
            cols[j].push(part.parse().unwrap());
        }
    }
    let n = cols[0].len();
    assert_eq!(n, expected["n"].as_u64().unwrap() as usize);

    let mut b = CausalSchemaBuilder::new();
    for name in &names {
        b.add_variable(
            name.as_str(),
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let owned: Vec<OwnedColumn> = cols
        .into_iter()
        .enumerate()
        .map(|(i, data)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(i as u32),
                    Arc::from(data),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    let storage = OwnedColumnarStorage::try_new(schema, owned, None, None).unwrap();
    let data = TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap();
    let vars: Vec<VariableId> = (0..names.len()).map(|i| VariableId::from_raw(i as u32)).collect();
    (data, vars, names)
}

fn name_idx(names: &[String], name: &str) -> usize {
    names.iter().position(|n| n == name).unwrap_or_else(|| panic!("unknown var {name}"))
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one reference-parity scenario: fit, then compare edges, p-values and matrices against the stored reference in sequence"
)]
fn discovery_pcmci_multivar_edges_and_matrices() {
    let expected = load_expected_json(&fixture_dir());
    let tig = &expected["reference"];
    let outs = &tig["outputs"];
    assert_eq!(tig["available"].as_bool(), Some(true));

    let max_lag = expected["max_lag"].as_u64().unwrap() as u32;
    let alpha = expected["alpha"].as_f64().unwrap();
    let fdr = expected["fdr"].as_bool().unwrap_or(false);
    let (data, vars, names) = load_series(&expected);

    let pcmci = Pcmci::new().with_fdr(fdr).with_constraints(DiscoveryConstraints {
        temporal: TemporalConstraints {
            max_lag: Lag::from_raw(max_lag),
            min_lag: Lag::from_raw(1),
        },
        alpha,
        max_cond_size: 3,
        ..DiscoveryConstraints::default()
    });
    let mut ws = DiscoveryWorkspace::default();
    let result = pcmci.run_kernel(&data, &vars, &mut ws, &ExecutionContext::for_tests(42)).unwrap();

    let recovered: BTreeSet<(u32, u32, u32)> = result
        .evidence
        .links
        .iter()
        .map(|s| (s.link.source.raw(), s.link.source_lag.raw(), s.link.target.raw()))
        .collect();

    let mut tig_set = BTreeSet::new();
    for p in outs["recovered_parents"].as_array().unwrap() {
        tig_set.insert((
            name_idx(&names, p["source"].as_str().unwrap()) as u32,
            p["source_lag"].as_u64().unwrap() as u32,
            name_idx(&names, p["target"].as_str().unwrap()) as u32,
        ));
    }
    assert_eq!(recovered, tig_set, "edge-set mismatch rust={recovered:?} discovery={tig_set:?}");

    // True structural parents must be recovered.
    for p in expected["true_parents"].as_array().unwrap() {
        let key = (
            name_idx(&names, p["source"].as_str().unwrap()) as u32,
            p["source_lag"].as_u64().unwrap() as u32,
            name_idx(&names, p["target"].as_str().unwrap()) as u32,
        );
        assert!(recovered.contains(&key), "missing true parent {key:?}");
    }

    let val_matrix = outs["val_matrix"].as_array().unwrap();
    let p_matrix = outs["p_matrix"].as_array().unwrap();
    let q_matrix = outs.get("q_matrix").and_then(|v| v.as_array());
    let atol_s = expected["atol_stat"].as_f64().unwrap();
    let rtol_s = expected["rtol_stat"].as_f64().unwrap();
    let atol_p = expected["atol_p"].as_f64().unwrap();
    let rtol_p = expected["rtol_p"].as_f64().unwrap();

    // The fixtures carry no q_matrix, so the FDR check is against Benjamini-Hochberg applied
    // to the reference implementation's own p_matrix over the lagged family (lags 1..=max_lag
    // of every ordered pair; lag 0 is excluded from the correction).
    let mut reference_q: BTreeMap<(u32, u32, u32), f64> = BTreeMap::new();
    if fdr && q_matrix.is_none() {
        let mut family = Vec::new();
        for (i, row) in p_matrix.iter().enumerate() {
            for (j, cell) in row.as_array().unwrap().iter().enumerate() {
                for tau in 1..=max_lag as usize {
                    family.push(((i as u32, tau as u32, j as u32), cell[tau].as_f64().unwrap()));
                }
            }
        }
        let m = family.len() as f64;
        let mut order: Vec<usize> = (0..family.len()).collect();
        order.sort_by(|&a, &b| family[a].1.total_cmp(&family[b].1));
        let mut running = 1.0_f64;
        for (rank, &idx) in order.iter().enumerate().rev() {
            running = running.min(family[idx].1 * m / (rank as f64 + 1.0));
            reference_q.insert(family[idx].0, running);
        }
    }

    let by_key: BTreeMap<(u32, u32, u32), _> = result
        .evidence
        .links
        .iter()
        .map(|s| ((s.link.source.raw(), s.link.source_lag.raw(), s.link.target.raw()), s))
        .collect();

    for ((src, slag, tgt), scored) in &by_key {
        let i = *src as usize;
        let j = *tgt as usize;
        let tau = *slag as usize;
        let ref_val = val_matrix[i][j][tau].as_f64().unwrap();
        let ref_p = p_matrix[i][j][tau].as_f64().unwrap();
        assert!(
            close(scored.statistic, ref_val, atol_s, rtol_s),
            "stat mismatch link=({src},{slag}->{tgt}): rust={} tig={ref_val}",
            scored.statistic
        );
        assert!(
            close(scored.p_value, ref_p, atol_p, rtol_p),
            "p mismatch link=({src},{slag}->{tgt}): rust={} tig={ref_p}",
            scored.p_value
        );
        if fdr {
            let adj = scored.adjusted_p_value.unwrap_or_else(|| {
                panic!("FDR run must publish an adjusted p for ({src},{slag}->{tgt})")
            });
            let ref_q = q_matrix.map_or_else(
                || reference_q[&(*src, *slag, *tgt)],
                |qmat| qmat[i][j][tau].as_f64().unwrap(),
            );
            assert!(
                close(adj, ref_q, atol_p, rtol_p),
                "q mismatch link=({src},{slag}->{tgt}): rust={adj} reference={ref_q}"
            );
        }
    }
}

#[test]
fn temporal_public_searches_refuse_bad_alpha_and_doubled_lag_before_frames() {
    use antecedent_discovery::{Lpcmci, PcmciPlus};
    let expected = load_expected_json(&fixture_dir());
    let (data, vars, _) = load_series(&expected);
    let ctx = ExecutionContext::for_tests(7);
    for (alpha, max_lag) in [(f64::NAN, 1), (1.0, 1), (0.05, u32::MAX)] {
        let constraints = DiscoveryConstraints {
            alpha,
            temporal: TemporalConstraints {
                min_lag: Lag::from_raw(1),
                max_lag: Lag::from_raw(max_lag),
            },
            ..Default::default()
        };
        let mut ws = DiscoveryWorkspace::default();
        assert!(
            Pcmci::new()
                .with_constraints(constraints.clone())
                .run_kernel(&data, &vars, &mut ws, &ctx)
                .is_err()
        );
        assert!(
            PcmciPlus::new()
                .with_constraints(constraints.clone())
                .run_kernel(&data, &vars, &mut ws, &ctx)
                .is_err()
        );
        assert!(
            Lpcmci::new()
                .with_constraints(constraints)
                .run_kernel(&data, &vars, &mut ws, &ctx)
                .is_err()
        );
    }
}
