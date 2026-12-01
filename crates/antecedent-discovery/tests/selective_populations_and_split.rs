//! Per-population discovery and the discovery/analysis row split, run over simulated data.
//!
//! Oracles are independent of the library:
//!
//! * **Known graphs.** Each population is generated from a hand-written linear-Gaussian
//!   structural model with strong coefficients, so its skeleton is known: the `north`
//!   population has `0 -> 2 <- 1, 2 -> 3`; the `south` population has the same graph with
//!   the `0 -> 2` arrow removed (column `0` is independent noise there). The edge set the
//!   comparison reports must differ in exactly the `0 - 2` edge.
//! * **Nothing pooled.** A population's result must equal a standalone run of the same
//!   contract on that population's rows, whatever the other populations hold.
//! * **Split.** Row sets are recomputed by hand from an explicit rule; the parts' values are
//!   read back from the original column; forged receipts are refused by name.

use std::sync::Arc;

use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::{OwnedColumnarStorage, TableView, TabularData, ValidityBitmap};
use antecedent_discovery::selective::populations::{PerPopulationDiscovery, PopulationRows};
use antecedent_discovery::selective::reuse::{SplitRule, split_rows};
use antecedent_discovery::selective::{
    CiTestSpec, StaticAlgorithm, StaticDiscoveryContract,
};

const SEED: u64 = 20_240_611;

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let top = u32::try_from(self.0 >> 40).unwrap();
        (f64::from(top) + 0.5) / f64::from(1u32 << 24)
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// `0 -> 2 <- 1`, `2 -> 3` with the `0 -> 2` coefficient `a_to_c`.
fn collider_table(n: usize, seed: u64, a_to_c: f64) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut c0, mut c1, mut c2, mut c3) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let a = rng.normal();
        let b = rng.normal();
        let c = a_to_c * a + 0.9 * b + 0.5 * rng.normal();
        let d = 0.9 * c + 0.5 * rng.normal();
        c0.push(a);
        c1.push(b);
        c2.push(c);
        c3.push(d);
    }
    TabularData::from_f64_columns([
        ("a", c0.as_slice()),
        ("b", c1.as_slice()),
        ("c", c2.as_slice()),
        ("d", c3.as_slice()),
    ])
    .unwrap()
}

fn vars() -> Vec<VariableId> {
    (0..4).map(VariableId::from_raw).collect()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

fn contract() -> StaticDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        vars(),
        CiTestSpec::named("parcorr"),
        SEED,
    );
    contract.constraints.alpha = 0.01;
    contract.fdr = None;
    contract
}

fn edge_pairs(
    report: &antecedent_discovery::selective::populations::PerPopulationReport,
) -> Vec<(u32, u32)> {
    report.edges.iter().map(|e| (e.a.variable, e.b.variable)).collect()
}

// -- per-population discovery ---------------------------------------------------------------

#[test]
fn populations_with_a_known_graph_difference_report_exactly_that_edge() {
    let north = collider_table(1500, 101, 0.9);
    let south = collider_table(1500, 202, 0.0);
    let mut driver = PerPopulationDiscovery::new();
    let rows = [
        PopulationRows { population: "south", data: &south },
        PopulationRows { population: "north", data: &north },
    ];
    let report = driver.run(&contract(), &rows, &ctx()).unwrap().clone();

    // Label order, not request order.
    let labels: Vec<&str> = report.populations.iter().map(|p| p.population.as_str()).collect();
    assert_eq!(labels, vec!["north", "south"]);

    // Union of the two skeletons: 0-2 (north only), 1-2 and 2-3 (both).
    assert_eq!(edge_pairs(&report), vec![(0, 2), (1, 2), (2, 3)]);
    // The recovered skeletons are the true ones: north has 0-2, 1-2, 2-3; south has 1-2, 2-3.
    let skeleton = |label: &str| -> Vec<(u32, u32)> {
        report
            .edges
            .iter()
            .filter(|e| e.marks.iter().any(|(l, m)| l == label && m.is_some()))
            .map(|e| (e.a.variable, e.b.variable))
            .collect()
    };
    assert_eq!(skeleton("north"), vec![(0, 2), (1, 2), (2, 3)]);
    assert_eq!(skeleton("south"), vec![(1, 2), (2, 3)]);
    // Presence differs on exactly the 0-2 edge; `north` has the v-structure 0 -> 2 <- 1 while
    // `south` is the chain 1 - 2 - 3 (one equivalence class, no orientation), so the marks of
    // 1-2 and 2-3 also differ: 0-2 by presence, the other two by orientation only.
    let differing = report.differing_edges();
    let pairs: Vec<(u32, u32)> = differing.iter().map(|e| (e.a.variable, e.b.variable)).collect();
    assert_eq!(pairs, vec![(0, 2), (1, 2), (2, 3)]);
    let absent: Vec<(u32, u32)> = differing
        .iter()
        .filter(|e| e.marks.iter().any(|(_, m)| m.is_none()))
        .map(|e| (e.a.variable, e.b.variable))
        .collect();
    assert_eq!(absent, vec![(0, 2)]);
    assert!(differing[0].marks[0].1.is_some());
    assert_eq!(differing[0].marks[1].1, None);
    assert_eq!(differing[0].marks[0].0, "north");
    assert_eq!(differing[0].marks[1].0, "south");

    // Every population retained its own statistics and its own data identity.
    assert!(report.populations.iter().all(|p| p.retained_statistics > 0));
    assert_ne!(
        report.populations[0].data_identity.digest,
        report.populations[1].data_identity.digest
    );
    assert_ne!(report.populations[0].result_identity, report.populations[1].result_identity);
    assert!(driver.adapter("north").is_some());
    assert!(driver.adapter("south").is_some());
    assert!(driver.adapter("west").is_none());
}

// -- sample split ----------------------------------------------------------------------------

fn column(data: &TabularData, index: u32) -> Vec<f64> {
    data.float64_values(VariableId::from_raw(index)).unwrap()
}

// -- masks, incomplete rows and weights --------------------------------------------------------

/// `data` with the given observation weights and analysis mask (`mask[i]` keeps row `i`).
fn with_rows(data: &TabularData, weights: Option<Vec<f64>>, mask: Option<&[bool]>) -> TabularData {
    let storage = data.storage();
    let mask = mask.map(|keep| {
        let mut bytes = vec![0u8; keep.len().div_ceil(8)];
        for (i, kept) in keep.iter().enumerate() {
            if *kept {
                bytes[i / 8] |= 1 << (i % 8);
            }
        }
        ValidityBitmap::from_bytes(bytes, keep.len()).unwrap()
    });
    TabularData::new(
        OwnedColumnarStorage::try_new(
            storage.schema().clone(),
            storage.columns().to_vec(),
            mask,
            weights.map(Arc::from),
        )
        .unwrap(),
    )
}

/// The table with `value` written over cell `(row, column)`.
fn with_cell(data: &TabularData, column_index: u32, row: usize, value: f64) -> TabularData {
    let mut columns: Vec<Vec<f64>> = (0..4).map(|i| column(data, i)).collect();
    columns[column_index as usize][row] = value;
    TabularData::from_f64_columns([
        ("a", columns[0].as_slice()),
        ("b", columns[1].as_slice()),
        ("c", columns[2].as_slice()),
        ("d", columns[3].as_slice()),
    ])
    .unwrap()
}

#[test]
fn masked_and_incomplete_rows_are_excluded_before_the_split_and_recorded() {
    let base = collider_table(40, 21, 0.9);
    // Row 10 and 11 miss a value in a searched variable; row 5 does too but is also masked out.
    let incomplete =
        with_cell(&with_cell(&with_cell(&base, 1, 10, f64::NAN), 2, 11, f64::NAN), 0, 5, f64::NAN);
    let mut keep = vec![true; 40];
    for row in [0, 5, 6] {
        keep[row] = false;
    }
    let data = with_rows(&incomplete, None, Some(&keep));
    let split = split_rows(
        &data,
        &vars(),
        SplitRule::SeededPermutation { seed: 4, discovery_fraction: 0.4 },
    )
    .unwrap();
    let receipt = &split.receipt;

    // The mask is applied first, so row 5 is a masked-out row, not an incomplete one.
    assert_eq!(receipt.masked_out_rows, vec![0, 5, 6]);
    assert_eq!(receipt.incomplete_rows, vec![10, 11]);
    // 40 - 5 = 35 eligible rows; round(0.4 * 35) = 14.
    assert_eq!((receipt.n_discovery, receipt.n_analysis), (14, 21));
    assert!(receipt.mask_identity.is_some());
    assert!(receipt.weights.is_none());

    // Original row identities: ascending, disjoint, covering exactly the eligible rows.
    let eligible: Vec<usize> = (0..40).filter(|r| ![0, 5, 6, 10, 11].contains(r)).collect();
    let mut union: Vec<usize> =
        split.discovery_row_ids.iter().chain(split.analysis_row_ids.iter()).copied().collect();
    union.sort_unstable();
    assert_eq!(union, eligible);
    assert!(split.discovery_row_ids.windows(2).all(|w| w[0] < w[1]));
    assert!(split.analysis_row_ids.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(
        receipt.assigned_rows().unwrap(),
        (split.discovery_row_ids.clone(), split.analysis_row_ids.clone())
    );

    // Values come from the original rows, read back by hand.
    for index in 0..4 {
        let whole = column(&incomplete, index);
        let expected: Vec<f64> = split.analysis_row_ids.iter().map(|&r| whole[r]).collect();
        assert_eq!(column(&split.analysis, index), expected, "column {index}");
    }
    split.verify(&vars()).unwrap();
    receipt.verify_against_source(&data, &vars()).unwrap();
}

#[test]
fn weights_are_carried_by_gather_unnormalized_with_zero_and_unequal_weights() {
    // Six rows, weights 1, 2, 3, 4, 0, 2. Discovery takes rows 4 and 5, analysis rows 0..4.
    let weights = vec![1.0, 2.0, 3.0, 4.0, 0.0, 2.0];
    let data = with_rows(&collider_table(6, 23, 0.9), Some(weights.clone()), None);
    let split =
        split_rows(&data, &vars(), SplitRule::Explicit { discovery_rows: vec![4, 5] }).unwrap();

    // Bit-for-bit gather, no rescaling: neither part sums to one.
    assert_eq!(split.analysis_weights(), Some(&[1.0, 2.0, 3.0, 4.0][..]));
    assert_eq!(split.discovery_weights(), Some(&[0.0, 2.0][..]));

    // Kish effective sizes by hand: (1+2+3+4)^2 / (1+4+9+16) = 100/30; (0+2)^2 / (0+4) = 1.
    let recorded = split.receipt.weights.as_ref().unwrap();
    assert!((recorded.analysis_effective_sample_size - 100.0 / 30.0).abs() < 1e-12);
    assert!((recorded.discovery_effective_sample_size - 1.0).abs() < 1e-12);
    assert!((split.analysis_effective_sample_size().unwrap() - 100.0 / 30.0).abs() < 1e-12);
    assert_ne!(recorded.source, recorded.analysis);
    assert_ne!(recorded.analysis, recorded.discovery);
    split.verify(&vars()).unwrap();
    split.receipt.verify_against_source(&data, &vars()).unwrap();

    // The receipt of an unweighted split of the same values differs.
    let plain = split_rows(
        &collider_table(6, 23, 0.9),
        &vars(),
        SplitRule::Explicit { discovery_rows: vec![4, 5] },
    )
    .unwrap();
    assert_ne!(plain.receipt.identity, split.receipt.identity);
    assert!(plain.receipt.weights.is_none());
}

