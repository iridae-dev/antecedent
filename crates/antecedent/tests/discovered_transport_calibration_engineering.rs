//! Engineering tests of the surface `discovered_transport_calibration.rs` covers. `discovered_transport_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "exercises the deprecated direct facade path")]

mod common;

use antecedent_core::ExecutionContext;
use antecedent_stats::ci::{
    CiBatchRequest, CiWorkspace, ConditionalIndependenceTest, GSquared, SignificanceMethod,
    SymbolicCmi,
};
use common::calibration::{
    Construction, REPORTED_LEVEL,
};

const INTERVAL: &str = "percentile_bootstrap_or_logical_support";

#[test]
fn sparse_discrete_ci_uses_the_declared_permutation_null() {
    use antecedent_stats::SparseDiscreteCi;
    use antecedent_stats::ci::{CiPreparationPlan, CiQuery, ConfidenceMethod};
    let x = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let y = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0];
    let columns = [&x[..], &y[..]];
    let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 0 }];
    let request = CiBatchRequest {
        columns: &columns,
        queries: &queries,
        z_flat: &[],
        significance: SignificanceMethod::Analytic,
        confidence: ConfidenceMethod::None,
    };
    let ctx = ExecutionContext::for_tests(71);
    let provider = SparseDiscreteCi::new(199).unwrap();
    let prepared = provider.prepare(&columns, &CiPreparationPlan::default(), &ctx).unwrap();
    assert!(
        GSquared::new().test_batch(&prepared, &request, &mut CiWorkspace::default(), &ctx).is_err()
    );
    let actual =
        provider.test_batch(&prepared, &request, &mut CiWorkspace::default(), &ctx).unwrap();
    let mut permutation = prepared;
    permutation.plan.significance =
        SignificanceMethod::BlockShuffle { replicates: 199, block_size: 1 };
    let expected = SymbolicCmi::new()
        .test_batch(&permutation, &request, &mut CiWorkspace::default(), &ctx)
        .unwrap();
    assert_eq!(actual.results[0].statistic.to_bits(), expected.results[0].statistic.to_bits());
    assert_eq!(actual.results[0].p_value.to_bits(), expected.results[0].p_value.to_bits());
}

fn construction() -> Construction {
    Construction {
        query: "DiscoveredTransport".into(),
        graph_class: "Pag".into(),
        structure: "discovered".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "transport.empirical_table_plugin".into(),
        interval_method: INTERVAL.into(),
        se_kind: "percentile_or_logical_support".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "target_interventional_contrast.fci_cutoff_0_05_sparse_1023.trial_compatibility_fisher_exact_alpha_0_01.declared_selection_joint_pretreatment_standardization.bounded_outcome_confidence_set"
            .into(),
        identification: "discovered_class".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    }
}

fn temporal_construction() -> Construction {
    Construction {
        graph_class: "TemporalCpdag".into(),
        dependence: "block".into(),
        interval_method: "block_percentile_bootstrap".into(),
        se_kind: "percentile".into(),
        functional: "target_interventional_contrast.pcmci_plus_full_allowed_edge_holm_including_contemporaneous.v1".into(),
        ..construction()
    }
}

#[test]
fn temporal_construction_keeps_its_own_percentile_sampling_identity() {
    let temporal = temporal_construction();
    let pag = construction();
    assert_eq!(temporal.graph_class, "TemporalCpdag");
    assert_eq!(temporal.dependence, "block");
    assert_eq!(temporal.interval_method, "block_percentile_bootstrap");
    assert_eq!(temporal.se_kind, "percentile");
    assert_eq!(pag.se_kind, "percentile_or_logical_support");
    assert_ne!(temporal.interval_method, pag.interval_method);
    assert_ne!(temporal.functional, pag.functional);
}

