//! Fixed joint Bayesian candidate.
//!
//! Two independent sources of 128 rows, outcomes 1 and 3. The precision blocks
//! are `a = 128.01`, `b = 128`, `c = 256.25`, so the target-effect mean is
//! `(c * 384 - b * 512) / (a c - b²)` and the variance is `c / (a c - b²)`.
//! The first execution fits the joint model and draws 1024 times. Raising only
//! the decision threshold reuses that fit.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::recalc_bayesian::PosteriorSummarySpec;
use antecedent::analysis::recalc_joint_bayesian::{
    JointBayesianRequest, JointBayesianSession, execute_joint_bayesian_with_receipt,
};
use antecedent::analysis::recalc_receipt::UtilitySpec;
use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    TransportQuery, VariableId,
};
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointPriors, JointTransportModel, JointTransportOptions,
    PriorProvenance, SourceData, SourceDependence, SourceSharing, TargetData, TransportGraphClass,
    VaryingBlock,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_prob::fit_counts::count_bayesian_work;
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;

fn request() -> JointBayesianRequest {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(vec![0.0, 1.0].into()),
            ),
        }),
        "source",
        "target",
        vec![VariableId::from_raw(0)],
    );
    let sources = ["a", "b"]
        .into_iter()
        .map(|id| {
            let treatment = (0..128).map(|row| row % 2 == 1).collect::<Vec<_>>();
            let outcome =
                treatment.iter().map(|treated| if *treated { 3.0 } else { 1.0 }).collect();
            SourceData {
                id: id.into(),
                identity: DataIdentity {
                    snapshot_digest: format!("snapshot-{id}"),
                    datum_ids: (0..128).map(|row| format!("{id}-{row}")).collect(),
                },
                treatment,
                outcome,
                covariates: vec![],
                noise_variance: 1.0,
            }
        })
        .collect();
    JointBayesianRequest {
        diagram: SelectionDiagram::try_new(graph, vec![]).unwrap(),
        query,
        model: JointTransportModel {
            graph: TransportGraphClass::FixedDag,
            features: vec![],
            varying: VaryingBlock::Intercept,
            sharing: SourceSharing::SharedVaryingBlock,
            dependence: SourceDependence::IndependentSamples,
            priors: JointPriors {
                invariant: GaussianPrior::isotropic(1, 0.0, 100.0, PriorProvenance::Declared),
                varying: GaussianPrior::isotropic(1, 0.0, 4.0, PriorProvenance::Declared),
            },
            max_unsupported_mass: 0.0,
            conflict_z_threshold: 3.0,
        },
        sources,
        target: TargetData {
            identity: DataIdentity {
                snapshot_digest: "target".into(),
                datum_ids: (0..40).map(|row| format!("target-{row}")).collect(),
            },
            rows: 40,
            covariates: vec![],
        },
        options: JointTransportOptions { draws: 1024, seed: 19 },
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

fn algebra() -> (f64, f64) {
    let a = 128.01;
    let b = 128.0;
    let c = 256.25;
    let det = a * c - b * b;
    ((c * 384.0 - b * 512.0) / det, c / det)
}

#[doc = "antecedent-measurement-group 2020 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_bayesian_recalculation recalculation.joint_bayesian_candidate.diagnostic cov.joint_bayesian_candidate.not_applicable.frequentist.none.l95.joint_bayesian_candidate_matches_the_fixture.v2_validation_not_applicable.precision"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_bayesian_candidate_matches_the_fixture() {
    let (mean, variance) = algebra();
    let truth = [
        (mean, 1e-12),
        (variance, 1e-12),
        (3.0, 0.0),
        (1024.0, 0.0),
        (mean, 0.03),
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 0.0),
    ];
    let test = "joint_bayesian_candidate_matches_the_fixture";
    let unit = "propagation_chain.joint_bayesian_recalculation";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "two_source_precision", interval: "none" },
        LEVEL,
    )
    .labelled("precision")
    .measures("capability", unit)
    .for_product("recalculation.joint_bayesian_candidate.diagnostic");
    let construction = Construction {
        query: "JointBayesianCandidate".into(),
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
        row_count: 256,
        replicates_ok: None,
        posterior_draws: Some(1024),
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(1, |_| {
        let ctx = ExecutionContext::for_tests(19);
        let mut request = request();
        let mut session = JointBayesianSession::new();
        let (outcome, work) = count_bayesian_work(|| {
            execute_joint_bayesian_with_receipt(&mut session, &request, &ctx).unwrap()
        });
        let (target_mean, target_variance) = {
            let fit = session.fit().unwrap();
            (fit.target_effect_mean, fit.target_effect_variance)
        };
        request.summary.threshold = 2.0;
        let (_, reused) = count_bayesian_work(|| {
            execute_joint_bayesian_with_receipt(&mut session, &request, &ctx).unwrap()
        });
        vec![
            target_mean,
            target_variance,
            work.model_fits as f64,
            work.posterior_draws as f64,
            outcome.law.mean,
            outcome.decision.net_benefit - outcome.law.mean,
            f64::from(u8::from(outcome.decision.treat)),
            (reused.model_fits + reused.posterior_draws) as f64,
        ]
    }) {
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= tol);
        assert!(matched, "precision: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}
