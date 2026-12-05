//! Repeated-sampling accuracy and coverage of the published linear adjustment on
//! explicit and accepted DAGs. A missing interval counts as a failed replicate.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::{AcceptedGraph, PublishedScalarUncertainty, RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::LinearAdjustmentAte;
use antecedent_graph::{Dag, DenseNodeId};
use common::measurement::{
    CoverageTally, REPORTED_LEVEL, RecordKey, gaussian, grid_n, map_replicates, n_sim, stream_seed,
};
use common::measurement_bind::constructions;

const TRUE_EFFECT: f64 = 1.75;
// Set before measurement, on the outcome scale of this fixed synthetic study.
const POINT_TOLERANCE: f64 = 0.5;
const POINT_LEVEL: f64 = 0.95;
const DGP: &str = "gaussian_outcome_with_threshold_confounding";
const POINT_PRODUCT: &str = "all_observed.mean.point_accuracy";

fn measure(
    test: &'static str,
    accepted: bool,
    validation: &'static str,
    suite: RefuteSuite,
    stream: u64,
) {
    let rows = grid_n(400);
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: DGP, interval: "analytic_se" },
        REPORTED_LEVEL,
    );
    let mut accuracy =
        CoverageTally::for_record(RecordKey { test, dgp: DGP, interval: "none" }, POINT_LEVEL)
            .named(format!("{test} [point accuracy]"));
    let structure = if accepted { "accepted" } else { "explicit" };
    let expected_owner = format!("AverageEffect/Dag/{structure}/Frequentist/{validation}");
    for observed in map_replicates(n_sim(), |replicate| {
        let ctx = ExecutionContext::for_tests(stream_seed(replicate, stream));
        let mut assignment = ctx.rng.stream(1);
        let mut normal = gaussian(stream_seed(replicate, stream ^ 0xe687_1ea7_f041_9c25));
        let (mut t, mut y, mut z) =
            (Vec::with_capacity(rows), Vec::with_capacity(rows), Vec::with_capacity(rows));
        for _ in 0..rows {
            let confounder = normal();
            let propensity = if confounder > 0.0 { 0.75 } else { 0.25 };
            let action = f64::from(assignment.next_f64() < propensity);
            t.push(action);
            z.push(confounder);
            y.push(1.25 + TRUE_EFFECT * action + 0.75 * confounder + normal());
        }
        let data = TabularData::from_f64_columns([("t", &t[..]), ("y", &y[..]), ("z", &z[..])])
            .expect("fixed numeric design");
        let mut graph = Dag::with_variables(3);
        for (from, to) in [(2, 0), (2, 1), (0, 1)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        let study = if accepted {
            Study::tabular(data.clone()).graph(AcceptedGraph::from(graph))
        } else {
            Study::tabular(data.clone()).graph(graph)
        };
        let prepared = study
            .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
            .estimator(LinearAdjustmentAte::default().with_bootstrap_replicates(0))
            .refute(suite)
            .build()
            .expect("linear adjustment is declared for this validation mode")
            .prepare(&ctx)
            .expect("the fixed graph identifies the effect");
        let result = prepared.estimate(&data, &ctx).ok()?;
        let owner = result.unit().expect("the validated result has a publishing unit");
        assert_eq!(owner.kind(), "matrix");
        assert_eq!(owner.record_id(), expected_owner);
        let contract = prepared.contract_for_result(&result).expect("the result has a contract");
        let reported = constructions(&contract, &result);
        let [(construction, scope, bound_validation)] = reported.as_slice() else {
            panic!("expected one analytic interval basis, got {reported:?}");
        };
        assert_eq!(*bound_validation, validation);
        assert_eq!(construction.structure, if accepted { "accepted" } else { "fixed" });
        assert_eq!(construction.estimator, "linear.adjustment.ate");
        assert_eq!(construction.functional, "all_observed.mean");
        assert_eq!(scope.row_count, u64::try_from(rows).unwrap());
        let effect = result.estimate().as_effect()?;
        let published = PublishedScalarUncertainty::select(effect);
        assert_eq!(published.method.as_str(), construction.interval_method);
        assert_eq!(published.level.to_bits(), construction.reported_level.to_bits());
        Some((
            construction.clone(),
            *scope,
            *bound_validation,
            effect.ate,
            published.interval(effect),
        ))
    }) {
        let Some((construction, scope, validation, estimate, interval)) = observed else {
            tally.skip();
            accuracy.skip();
            continue;
        };
        tally.bind_validation(&construction, scope, validation);
        tally.record(interval, TRUE_EFFECT);
        let mut point = construction;
        point.interval_method = "none".into();
        point.se_kind.clear();
        point.functional = POINT_PRODUCT.into();
        point.reported_level = POINT_LEVEL;
        accuracy.bind_validation(&point, scope, validation);
        accuracy.record_performance(&estimate, (estimate - TRUE_EFFECT).abs() <= POINT_TOLERANCE);
    }
    tally.assert();
    accuracy.assert_performance("absolute_ate_error_at_most_0.5");
}

#[doc = "antecedent-measurement-group 1840 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Frequentist/cheap all_observed.mean cov.average_effect.dag.frequentist.analytic_se.l95.validated_linear_adjustment_cheap_l95.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Frequentist/cheap all_observed.mean.point_accuracy cov.average_effect.dag.frequentist.none.l95.validated_linear_adjustment_cheap_l95.v2_validation_cheap"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn validated_linear_adjustment_cheap_l95() {
    measure(
        "validated_linear_adjustment_cheap_l95",
        false,
        "cheap",
        RefuteSuite::Cheap,
        0x967b_ee27,
    );
}

#[doc = "antecedent-measurement-group 1841 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Frequentist/full all_observed.mean cov.average_effect.dag.frequentist.analytic_se.l95.validated_linear_adjustment_full_l95.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Frequentist/full all_observed.mean.point_accuracy cov.average_effect.dag.frequentist.none.l95.validated_linear_adjustment_full_l95.v2_validation_full"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn validated_linear_adjustment_full_l95() {
    measure("validated_linear_adjustment_full_l95", false, "full", RefuteSuite::Full, 0x3959_b079);
}

#[doc = "antecedent-measurement-group 1842 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Frequentist/none all_observed.mean cov.average_effect.dag.frequentist.analytic_se.l95.accepted_linear_adjustment_none_l95.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Frequentist/none all_observed.mean.point_accuracy cov.average_effect.dag.frequentist.none.l95.accepted_linear_adjustment_none_l95.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn accepted_linear_adjustment_none_l95() {
    measure("accepted_linear_adjustment_none_l95", true, "none", RefuteSuite::None, 0x505a_ad59);
}

#[doc = "antecedent-measurement-group 1843 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Frequentist/cheap all_observed.mean cov.average_effect.dag.frequentist.analytic_se.l95.accepted_linear_adjustment_cheap_l95.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Frequentist/cheap all_observed.mean.point_accuracy cov.average_effect.dag.frequentist.none.l95.accepted_linear_adjustment_cheap_l95.v2_validation_cheap.v2_structure_accepted"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn accepted_linear_adjustment_cheap_l95() {
    measure("accepted_linear_adjustment_cheap_l95", true, "cheap", RefuteSuite::Cheap, 0xa480_91b1);
}

#[doc = "antecedent-measurement-group 1844 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Frequentist/full all_observed.mean cov.average_effect.dag.frequentist.analytic_se.l95.accepted_linear_adjustment_full_l95.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Frequentist/full all_observed.mean.point_accuracy cov.average_effect.dag.frequentist.none.l95.accepted_linear_adjustment_full_l95.v2_validation_full.v2_structure_accepted"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn accepted_linear_adjustment_full_l95() {
    measure("accepted_linear_adjustment_full_l95", true, "full", RefuteSuite::Full, 0x5022_9a63);
}

#[doc = "antecedent-measurement-group 1856 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Frequentist/none all_observed.mean cov.average_effect.dag.frequentist.analytic_se.l95.explicit_linear_adjustment_none_l95.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Frequentist/none all_observed.mean.point_accuracy cov.average_effect.dag.frequentist.none.l95.explicit_linear_adjustment_none_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn explicit_linear_adjustment_none_l95() {
    measure("explicit_linear_adjustment_none_l95", false, "none", RefuteSuite::None, 0xf303_11a6);
}
