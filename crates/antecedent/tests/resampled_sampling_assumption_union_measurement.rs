//! Joint-endpoint coverage of the compiler-owned stratified-cluster,
//! stratified-moving-block and panel-block assumption unions.
//!
//! Every design draws raw rows whose mean is 1 and adds the fixed bias range
//! [0, 1], so the true set is [1, 2]. The lower endpoint must cover 1 and the
//! upper endpoint must cover 2. Every outer replicate regenerates the rows and
//! reruns the complete chain.
//!
//! * Stratified clusters: two strata of equal size with means 0.5 and 1.5, each
//!   made of two-row clusters with a shared Gaussian shock.
//! * Stratified moving blocks: two interleaved stationary AR(1) series
//!   (`rho = 0.3`, unit marginal SD) with means 0.5 and 1.5 and equal length.
//! * Moving blocks: one stationary AR(1) series (`rho = 0.3`, unit marginal SD) about 1.
//! * Supplied whole-chain resampling: independent unit-variance rows about 1, with 200 iid
//!   row-resampled chains supplied by the caller.
//! * Panel blocks: ten interleaved panels, each a stationary AR(1) series
//!   (`rho = 0.3`, unit marginal SD) about 1 plus an independent panel shift with
//!   SD 0.3.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::propagation_chain::PropagationChain;
use std::sync::Arc;

use antecedent::analysis::sampling_assumption_union::{
    MovingBlockSamplingAssumptionUnionRequest, PanelBlockSamplingAssumptionUnionRequest,
    SamplingAssumptionUnionRequest, StratifiedClusterSamplingAssumptionUnionRequest,
    StratifiedMovingBlockSamplingAssumptionUnionRequest,
    compile_moving_block_sampling_assumption_union, compile_panel_block_sampling_assumption_union,
    compile_sampling_assumption_union, compile_stratified_cluster_sampling_assumption_union,
    compile_stratified_moving_block_sampling_assumption_union,
};
use antecedent_contract::propagation_chain::{
    ChainReading, LawMeaning, StageKind, TableConstruction,
};
use antecedent_core::{CalibrationBasis, ExecutionContext};
use antecedent_io::propagation_chain_record::{
    ChainOpWire, ChainSourceWire, ChainStageWire, PropagationChainRecordWire,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, ar1_noise, gaussian,
    grid_n, grid_seed, map_replicates, n_sim,
};

const REPLICATES: usize = 200;
const BLOCK: usize = 4;

type Scored = Option<((f64, f64), f64, CalibrationBasis)>;

/// The complete chain: the mean of the raw rows plus the fixed bias range [0, 1].
fn chain(label: &str, observations: &[f64]) -> PropagationChainRecordWire {
    PropagationChain::draft(
        TableConstruction::JointDraws,
        ChainReading::AssumptionEnvelope,
        "answer",
        vec![
            ChainSourceWire::draws("raw.units", LawMeaning::Sampling, label, observations),
            ChainSourceWire::interval("fixed.bias", 0.0, 1.0),
        ],
        vec![ChainStageWire::new(
            "answer",
            StageKind::DerivedQuantity,
            &["raw.units", "fixed.bias"],
            ChainOpWire::binary("sum"),
        )],
    )
    .with_output_quantity(ScientificQuantityWire {
        version: 1,
        variable_id: "target.mean_plus_bias".into(),
        variable_name: "target mean plus fixed bias".into(),
        role: "outcome".into(),
        units: "score".into(),
        population_id: "target".into(),
        regime_id: "observed".into(),
        horizon: 0,
        functional_id: "identified_set_mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    })
}

fn stratified_cluster(seed: u64, n: usize) -> Scored {
    let mut cluster_noise = gaussian(seed ^ 0x5C1A_1001);
    let mut unit_noise = gaussian(seed ^ 0x5C1A_1002);
    let observations: Vec<f64> = (0..n / 2)
        .flat_map(|cluster| {
            let mean = if cluster < n / 4 { 0.5 } else { 1.5 };
            let shared = cluster_noise();
            [mean + shared + 0.3 * unit_noise(), mean + shared + 0.3 * unit_noise()]
        })
        .collect();
    let rows = observations.len();
    let request = StratifiedClusterSamplingAssumptionUnionRequest {
        original: chain("stratified-cluster-raw-units", &observations),
        unit_ids: (0..rows).map(|row| format!("unit-{row}")).collect(),
        cluster_ids: (0..rows).map(|row| format!("cluster-{}", row / 2)).collect(),
        stratum_ids: (0..rows)
            .map(|row| format!("stratum-{}", usize::from(row / 2 >= n / 4)))
            .collect(),
        bootstrap_replicates: REPLICATES,
        level: REPORTED_LEVEL,
    };
    let ctx = ExecutionContext::for_tests(grid_seed(seed));
    let plan = compile_stratified_cluster_sampling_assumption_union(request, &ctx).ok()?;
    let candidate = plan.calibration_candidate(&ctx).ok()?;
    assert_eq!(candidate.basis.interval_method.as_ref(), STRATIFIED_CLUSTER);
    Some(((candidate.result.union_lower, candidate.result.union_upper - 1.0), 1.0, candidate.basis))
}

fn stratified_moving_block(seed: u64, n: usize) -> Scored {
    let length = n / 2;
    let series = [
        ar1_noise(length, 0.3, 1.0, seed ^ 0x5B10_C001),
        ar1_noise(length, 0.3, 1.0, seed ^ 0x5B10_C002),
    ];
    let observations: Vec<f64> =
        (0..2 * length).map(|row| [0.5, 1.5][row % 2] + series[row % 2][row / 2]).collect();
    let rows = observations.len();
    let request = StratifiedMovingBlockSamplingAssumptionUnionRequest {
        original: chain("stratified-moving-block-raw-series", &observations),
        unit_ids: (0..rows).map(|row| format!("row-{row}")).collect(),
        stratum_ids: (0..rows).map(|row| format!("series-{}", row % 2)).collect(),
        block_length: BLOCK,
        bootstrap_replicates: REPLICATES,
        level: REPORTED_LEVEL,
    };
    let ctx = ExecutionContext::for_tests(grid_seed(seed));
    let plan = compile_stratified_moving_block_sampling_assumption_union(request, &ctx).ok()?;
    let candidate = plan.calibration_candidate(&ctx).ok()?;
    assert_eq!(candidate.basis.interval_method.as_ref(), STRATIFIED_MOVING_BLOCK);
    Some(((candidate.result.union_lower, candidate.result.union_upper - 1.0), 1.0, candidate.basis))
}

fn panel_block(seed: u64, length: usize) -> Scored {
    const PANELS: usize = 10;
    let mut shift = gaussian(seed ^ 0x9A4E_1001);
    let panels: Vec<Vec<f64>> = (0..PANELS as u64)
        .map(|panel| {
            let offset = 1.0 + 0.3 * shift();
            ar1_noise(length, 0.3, 1.0, seed ^ (0x9A4E_2000 + panel))
                .into_iter()
                .map(|noise| offset + noise)
                .collect()
        })
        .collect();
    let observations: Vec<f64> =
        (0..PANELS * length).map(|row| panels[row % PANELS][row / PANELS]).collect();
    let rows = observations.len();
    let request = PanelBlockSamplingAssumptionUnionRequest {
        original: chain("panel-block-raw-units", &observations),
        unit_ids: (0..rows).map(|row| format!("row-{row}")).collect(),
        panel_ids: (0..rows).map(|row| format!("panel-{:02}", row % PANELS)).collect(),
        block_length: BLOCK,
        bootstrap_replicates: REPLICATES,
        level: REPORTED_LEVEL,
    };
    let ctx = ExecutionContext::for_tests(grid_seed(seed));
    let plan = compile_panel_block_sampling_assumption_union(request, &ctx).ok()?;
    let candidate = plan.calibration_candidate(&ctx).ok()?;
    assert_eq!(candidate.basis.interval_method.as_ref(), PANEL_BLOCK);
    Some(((candidate.result.union_lower, candidate.result.union_upper - 1.0), 1.0, candidate.basis))
}

const MOVING_BLOCK: &str = "bonferroni_basic_moving_block_bootstrap";
const SUPPLIED: &str = "bonferroni_basic_supplied_bootstrap";
const STRATIFIED_CLUSTER: &str = "bonferroni_basic_stratified_cluster_bootstrap";
const STRATIFIED_MOVING_BLOCK: &str = "bonferroni_basic_stratified_moving_block_bootstrap";
const PANEL_BLOCK: &str = "bonferroni_basic_panel_block_bootstrap";

fn measure(
    unit: &'static str,
    test: &'static str,
    dgp: &'static str,
    interval: &'static str,
    product: &'static str,
    cov: &str,
    base: u64,
    replicate: impl Fn(u64) -> Scored + Sync,
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval }, REPORTED_LEVEL)
        .measures("capability", unit)
        .for_product(product);
    for result in map_replicates(n_sim(), |rep| replicate(base + rep)) {
        if let Some((interval, truth, basis)) = result {
            let construction = Construction {
                query: basis.query.to_string(),
                graph_class: basis.graph_class.to_string(),
                structure: basis.structure.to_string(),
                modality: basis.modality.to_string(),
                inference: basis.inference.to_string(),
                estimator: basis.estimator.to_string(),
                interval_method: basis.interval_method.to_string(),
                se_kind: basis.se_kind.to_string(),
                dependence: basis.dependence.to_string(),
                posterior: basis.posterior.to_string(),
                functional: basis.functional.to_string(),
                identification: basis.identification.to_string(),
                reported_level: basis.level,
                // The compiled program publishes under its family's unit; the candidate
                // returns the basis without a unit id.
                unit: Some(format!("capability\t{unit}")),
            };
            tally.bind_validation(
                &construction,
                ScopeFacts {
                    row_count: basis.row_count,
                    replicates_ok: basis.replicates_ok,
                    posterior_draws: basis.posterior_draws,
                    unidentified_mass: basis.unidentified_mass,
                },
                &basis.validation,
            );
            tally.record(Some(interval), truth);
        } else {
            tally.skip();
        }
    }
    if let Some(id) = tally.record_id() {
        assert_eq!(id, cov);
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 2293 grid whole"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.stratified_cluster_sampling_assumption_union sampling_assumption_union.stratified_cluster.joint_set_endpoints cov.identified_set.none.frequentist.bonferroni_basic_stratified_cluster_bootstrap.l95.stratified_cluster_sampling_assumption_union_joint_endpoints_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn stratified_cluster_sampling_assumption_union_joint_endpoints_l95() {
    let n = grid_n(160);
    measure(
        "propagation_chain.stratified_cluster_sampling_assumption_union",
        "stratified_cluster_sampling_assumption_union_joint_endpoints_l95",
        "two_strata_means_0_5_and_1_5_gaussian_two_unit_clusters_plus_fixed_bias",
        STRATIFIED_CLUSTER,
        "sampling_assumption_union.stratified_cluster.joint_set_endpoints",
        "cov.identified_set.none.frequentist.bonferroni_basic_stratified_cluster_bootstrap.l95.stratified_cluster_sampling_assumption_union_joint_endpoints_l95.v2_validation_none",
        0x5C1A_7001,
        |seed| stratified_cluster(seed, n),
    );
}

#[doc = "antecedent-measurement-group 2294 grid whole"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.stratified_moving_block_sampling_assumption_union sampling_assumption_union.stratified_moving_block.joint_set_endpoints cov.identified_set.none.frequentist.bonferroni_basic_stratified_moving_block_bootstrap.l95.stratified_moving_block_sampling_assumption_union_joint_endpoints_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn stratified_moving_block_sampling_assumption_union_joint_endpoints_l95() {
    let n = grid_n(160);
    measure(
        "propagation_chain.stratified_moving_block_sampling_assumption_union",
        "stratified_moving_block_sampling_assumption_union_joint_endpoints_l95",
        "two_interleaved_ar1_rho_0_3_series_means_0_5_and_1_5_plus_fixed_bias",
        STRATIFIED_MOVING_BLOCK,
        "sampling_assumption_union.stratified_moving_block.joint_set_endpoints",
        "cov.identified_set.none.frequentist.bonferroni_basic_stratified_moving_block_bootstrap.l95.stratified_moving_block_sampling_assumption_union_joint_endpoints_l95.v2_validation_none",
        0x5B10_7001,
        |seed| stratified_moving_block(seed, n),
    );
}

#[doc = "antecedent-measurement-group 2295 grid whole"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.panel_block_sampling_assumption_union sampling_assumption_union.panel_block.joint_set_endpoints cov.identified_set.none.frequentist.bonferroni_basic_panel_block_bootstrap.l95.panel_block_sampling_assumption_union_joint_endpoints_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn panel_block_sampling_assumption_union_joint_endpoints_l95() {
    let length = grid_n(40);
    measure(
        "propagation_chain.panel_block_sampling_assumption_union",
        "panel_block_sampling_assumption_union_joint_endpoints_l95",
        "ten_interleaved_ar1_rho_0_3_panels_shift_sd_0_3_plus_fixed_bias",
        PANEL_BLOCK,
        "sampling_assumption_union.panel_block.joint_set_endpoints",
        "cov.identified_set.none.frequentist.bonferroni_basic_panel_block_bootstrap.l95.panel_block_sampling_assumption_union_joint_endpoints_l95.v2_validation_none",
        0x9A4E_7001,
        |seed| panel_block(seed, length),
    );
}

fn moving_block(seed: u64, n: usize) -> Scored {
    let series = ar1_noise(n, 0.3, 1.0, seed ^ 0x5B10_D001);
    let observations: Vec<f64> = series.iter().map(|noise| 1.0 + noise).collect();
    let request = MovingBlockSamplingAssumptionUnionRequest {
        original: chain("moving-block-raw-series", &observations),
        unit_ids: (0..n).map(|row| format!("row-{row}")).collect(),
        block_length: BLOCK,
        bootstrap_replicates: REPLICATES,
        level: REPORTED_LEVEL,
    };
    let ctx = ExecutionContext::for_tests(grid_seed(seed));
    let plan = compile_moving_block_sampling_assumption_union(request, &ctx).ok()?;
    let candidate = plan.calibration_candidate(&ctx).ok()?;
    assert_eq!(candidate.basis.interval_method.as_ref(), MOVING_BLOCK);
    Some(((candidate.result.union_lower, candidate.result.union_upper - 1.0), 1.0, candidate.basis))
}

/// The next value of a splitmix64 stream.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Independent unit-variance rows about 1 whose whole-chain iid row resamples the caller
/// supplies; the route owns only the endpoints it forms from them.
fn supplied_union(seed: u64, n: usize) -> Scored {
    let mut noise = gaussian(seed ^ 0x5A0C_1001);
    let observations: Vec<f64> = (0..n).map(|_| 1.0 + noise()).collect();
    let mut state = seed ^ 0x5A0C_2002;
    let bootstrap: Vec<PropagationChainRecordWire> = (0..REPLICATES)
        .map(|_| {
            let resample: Vec<f64> = (0..n)
                .map(|_| {
                    let index = usize::try_from(splitmix(&mut state) % n as u64).unwrap();
                    observations[index]
                })
                .collect();
            chain("supplied-raw-units", &resample)
        })
        .collect();
    let request = SamplingAssumptionUnionRequest {
        original: chain("supplied-raw-units", &observations),
        bootstrap,
        replicate_ids: (0..REPLICATES).map(|replicate| format!("replicate-{replicate}")).collect(),
        resampling_design_identity: "iid row resampling with replacement".into(),
        level: REPORTED_LEVEL,
    };
    let ctx = ExecutionContext::for_tests(grid_seed(seed));
    let plan = compile_sampling_assumption_union(request, &ctx).ok()?;
    let result = plan.execute(&ctx).ok()?;
    // The route publishes no calibration basis of its own, so the construction is declared here
    // from what the route is: a Bonferroni basic bootstrap of the supplied whole-chain reruns.
    let functional = format!("joint_set_endpoints:supplied_replicates={REPLICATES}");
    let basis = CalibrationBasis::new(
        [
            "IdentifiedSet",
            "None",
            "fixed",
            "tabular",
            "Frequentist",
            "sampling_assumption_union_v1",
            SUPPLIED,
            "",
            "supplied_whole_chain_resampling",
            "",
            functional.as_str(),
        ]
        .map(Arc::from),
        REPORTED_LEVEL,
        Arc::from("partial"),
        n as u64,
        Some(u32::try_from(REPLICATES).unwrap()),
        None,
        0.0,
    )
    .with_validation("none");
    Some(((result.union_lower, result.union_upper - 1.0), 1.0, basis))
}

#[doc = "antecedent-measurement-group 2543 grid whole"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.moving_block_sampling_assumption_union sampling_assumption_union.moving_block.joint_set_endpoints cov.identified_set.none.frequentist.bonferroni_basic_moving_block_bootstrap.l95.moving_block_sampling_assumption_union_joint_endpoints_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn moving_block_sampling_assumption_union_joint_endpoints_l95() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.moving_block_sampling_assumption_union"
    );
    let n = grid_n(160);
    measure(
        "propagation_chain.moving_block_sampling_assumption_union",
        "moving_block_sampling_assumption_union_joint_endpoints_l95",
        "one_ar1_rho_0_3_series_about_1_plus_fixed_bias",
        MOVING_BLOCK,
        "sampling_assumption_union.moving_block.joint_set_endpoints",
        "cov.identified_set.none.frequentist.bonferroni_basic_moving_block_bootstrap.l95.moving_block_sampling_assumption_union_joint_endpoints_l95.v2_validation_none",
        0x5B10_8001,
        |seed| moving_block(seed, n),
    );
}

#[doc = "antecedent-measurement-group 2553 grid whole"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.sampling_assumption_union sampling_assumption_union.supplied.joint_set_endpoints cov.identified_set.none.frequentist.bonferroni_basic_supplied_bootstrap.l95.sampling_assumption_union_joint_endpoints_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn sampling_assumption_union_joint_endpoints_l95() {
    antecedent::evidence_unit!("capability", "propagation_chain.sampling_assumption_union");
    let n = grid_n(120);
    measure(
        "propagation_chain.sampling_assumption_union",
        "sampling_assumption_union_joint_endpoints_l95",
        "iid_unit_variance_rows_about_1_with_supplied_row_resamples_plus_fixed_bias",
        SUPPLIED,
        "sampling_assumption_union.supplied.joint_set_endpoints",
        "cov.identified_set.none.frequentist.bonferroni_basic_supplied_bootstrap.l95.sampling_assumption_union_joint_endpoints_l95.v2_validation_none",
        0x5A0C_7001,
        |seed| supplied_union(seed, n),
    );
}
