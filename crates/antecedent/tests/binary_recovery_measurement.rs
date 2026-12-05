//! Fixed binary-recovery posterior.
//!
//! The m-graph is enumerated from its mechanisms: one substantive edge, one
//! response parent, seed 21. A concentration of `1e-8` updates the positive
//! pattern cells and leaves structural zeros at zero. The recovery of that
//! posterior mean stays at the enumerated target.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

#[path = "../../antecedent-estimate/tests/support/recovery_scm.rs"]
mod recovery_scm;

mod common;

use antecedent::analysis::posterior_point;
use antecedent_core::{ExecutionContext, RegimeId};
use antecedent_estimate::evaluate_exact_recovery;
use antecedent_estimate::posterior_mean::{DirichletNamespace, PosteriorRequest};
use antecedent_expr::{ExactDiscreteLaw, LawTolerance};
use antecedent_identify::{RecoveryDecision, RecoveryLimits, decide_observation_recovery};
use recovery_scm::MModel;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;

#[doc = "antecedent-measurement-group 2022 once"]
#[doc = "antecedent-measurement-assay capability:design_based.binary_observation_recovery_bayesian recovery.binary_observation.bayesian.point.1 cov.binary_recovery.not_applicable.frequentist.none.l95.binary_recovery_posterior_matches_the_fixture.v2_validation_not_applicable.enumerated"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn binary_recovery_posterior_matches_the_fixture() {
    let model = MModel::new(1, 1, &[(1, 0)], &[vec![1]], 21).unwrap();
    let derivation = match decide_observation_recovery(
        &model.graph,
        &model.query(),
        &model.catalog(),
        None,
        RecoveryLimits::default(),
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
    {
        RecoveryDecision::Recovered(derivation) => derivation,
        RecoveryDecision::NonRecoverable(_) => panic!("expected a recovery"),
    };
    let observed = model.observed_law();
    let truth = model.truth();
    let frequentist =
        evaluate_exact_recovery(&derivation, &observed, &ExecutionContext::for_tests(1)).unwrap();
    for (got, want) in frequentist.law().probabilities().iter().zip(&truth) {
        assert!((got - want).abs() <= 1e-10, "enumerated recovery {got} vs {want}");
    }
    let test = "binary_recovery_posterior_matches_the_fixture";
    let unit = "design_based.binary_observation_recovery_bayesian";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "seeded_m_graph", interval: "none" },
        LEVEL,
    )
    .labelled("enumerated")
    .measures("capability", unit)
    .for_product("recovery.binary_observation.bayesian.point.1");
    let construction = Construction {
        query: "BinaryRecovery".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: 8,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let probabilities = observed.probabilities().to_vec();
    for returned in map_replicates(1, |_| -> Vec<f64> {
        let mean = posterior_point::dirichlet_supported(
            &probabilities,
            PosteriorRequest::IndependentNormal { scale: 1e-8 },
            DirichletNamespace::BinaryRecovery,
            &ExecutionContext::for_tests(1),
        )
        .unwrap();
        let updated = ExactDiscreteLaw::try_new(
            observed.population(),
            RegimeId::from_raw(7),
            observed.interventions().to_vec(),
            observed.axes().to_vec(),
            mean,
            observed.snapshot_identity(),
            LawTolerance::default(),
        )
        .unwrap();
        evaluate_exact_recovery(&derivation, &updated, &ExecutionContext::for_tests(1))
            .unwrap()
            .law()
            .probabilities()
            .to_vec()
    }) {
        let matched = returned.len() == truth.len()
            && returned.iter().zip(&truth).all(|(got, want)| (got - want).abs() <= 1e-6);
        assert!(matched, "enumerated: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}
