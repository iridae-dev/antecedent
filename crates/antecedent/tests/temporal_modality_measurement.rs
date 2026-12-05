//! Coverage of the cluster interval returned by each temporal data modality
//! on independent groups with an analytic lag-one pulse effect.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;
#[path = "common/grid_cell.rs"]
mod grid_cell;

use antecedent::{
    AcceptedGraph, BayesianConfig, ClassPrior, EstimatorId, InferenceMode,
    PublishedScalarUncertainty, RefuteSuite, Study, StudyResult,
};
use antecedent_contract::DataClassification;
use antecedent_core::{
    CausalQuery, ExecutionContext, Intervention, Lag, ResponseFunctional, ResponseQuery,
    TemporalPolicy, Value,
};
use antecedent_data::{MultiEnvironmentData, TimeSeriesData};
use antecedent_graph::{TemporalCpdag, TemporalPag};
use common::measurement::{
    CoverageTally, REPORTED_LEVEL, RecordKey, grid_n, map_replicates, n_sim, stream_seed,
};
use common::measurement_bind::constructions;
use common::panel_dgp::{
    T, UnitSpec, Y, Z, curve_query, lagged_ty_dag, panel, pulse_query, unit_series,
};
use common::reported::published_scalar_interval;
use grid_cell::{
    Cell, PointTolerance, ScalarAccuracy, Target, measure_published_response,
    measure_published_scalar, run_variant,
};

const GROUPS: u64 = 64;
const TRUTH: f64 = 1.35;

fn measure(
    test: &'static str,
    classification: DataClassification,
    construction: &str,
    stream: u64,
) {
    let spec = UnitSpec { n: grid_n(64), beta: TRUTH, gz: 0.0, phi: 0.6, rho: 0.6 };
    let owner_id = format!("PulseEffect/TemporalDag/explicit/Frequentist/none#{construction}");
    let owner_wire = format!("construction\t{owner_id}");
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "independent_temporal_ar1_groups", interval: "analytic_se" },
        REPORTED_LEVEL,
    );
    for ((basis, scope, validation), interval) in map_replicates(n_sim(), |rep| {
        let seed = stream_seed(rep, stream);
        let members: Vec<_> =
            (0..GROUPS).map(|member| unit_series(spec, stream_seed(seed, member))).collect();
        let (builder, dependence) = match classification {
            DataClassification::Panel => (Study::panel(panel(members)), "panel_cluster"),
            DataClassification::MultiEnvironment => (
                Study::series_multi(MultiEnvironmentData::try_new(members).unwrap()),
                "environment_cluster",
            ),
            _ => unreachable!("this assay defines two modalities"),
        };
        let ctx = ExecutionContext::for_tests(seed);
        let study = builder
            .graph(lagged_ty_dag())
            .temporal_query(pulse_query())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        let result = run_variant(&study, &ctx).unwrap();
        assert_eq!(result.logical_plan.data_classification, classification);
        let owner = result.unit().expect("the interval has a publishing construction");
        assert_eq!(owner.kind(), "construction");
        assert_eq!(owner.record_id(), owner_id);
        let mut reported = constructions(&study.inspect().unwrap(), &result).into_iter();
        let (basis, scope, validation) = reported.next().expect("the pulse reports its interval");
        assert!(reported.next().is_none());
        assert_eq!(basis.unit.as_deref(), Some(owner_wire.as_str()));
        assert_eq!(basis.functional, "pulse.h1.all_observed");
        assert_eq!(basis.se_kind, "panel_cluster_hac");
        assert_eq!(basis.dependence, dependence);
        assert_eq!(validation, "none");
        let effect = result.estimate().as_effect().unwrap();
        let publication = PublishedScalarUncertainty::select(effect);
        assert_eq!(publication.method.as_str(), basis.interval_method);
        assert_eq!(publication.level.to_bits(), basis.reported_level.to_bits());
        let interval = publication.interval(effect).expect("published analytic interval");
        ((basis, scope, validation), interval)
    }) {
        tally.bind_validation(&basis, scope, validation);
        tally.record(Some(interval), TRUTH);
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 1846 grid"]
#[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/none#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.panel_pulse_cluster_ar1_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn panel_pulse_cluster_ar1_l95() {
    measure(
        "panel_pulse_cluster_ar1_l95",
        DataClassification::Panel,
        "panel_temporal_effect_dag",
        0x061c_d1ab_1358_8f6e,
    );
}

#[doc = "antecedent-measurement-group 1847 grid"]
#[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/none#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_pulse_cluster_ar1_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn multi_environment_pulse_cluster_ar1_l95() {
    measure(
        "multi_environment_pulse_cluster_ar1_l95",
        DataClassification::MultiEnvironment,
        "multi_environment_temporal_effect",
        0x9c84_ece3_a770_2f19,
    );
}

const FIXED_STRUCTURES: &[(bool, RefuteSuite)] = &[
    (false, RefuteSuite::None),
    (true, RefuteSuite::None),
    (false, RefuteSuite::Cheap),
    (true, RefuteSuite::Cheap),
    (false, RefuteSuite::Full),
    (true, RefuteSuite::Full),
];

fn independent_members(seed: u64) -> Vec<TimeSeriesData> {
    let spec = UnitSpec { n: grid_n(64), beta: TRUTH, gz: 0.0, phi: 0.45, rho: 0.0 };
    (0..GROUPS).map(|member| unit_series(spec, stream_seed(seed, member))).collect()
}

fn inference_mode(bayesian: bool) -> InferenceMode {
    if bayesian {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400).prior_scale(8.0))
    } else {
        InferenceMode::Frequentist
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum FixedGraph {
    Dag,
    Cpdag,
    Pag,
}

impl FixedGraph {
    fn attach(self, builder: antecedent::StudyBuilder, accepted: bool) -> antecedent::StudyBuilder {
        match self {
            Self::Dag => {
                let graph = lagged_ty_dag();
                if accepted {
                    builder.graph(AcceptedGraph::temporal_dag(graph))
                } else {
                    builder.graph(graph)
                }
            }
            Self::Cpdag => {
                let graph = TemporalCpdag::from_temporal_dag(&lagged_ty_dag());
                if accepted {
                    builder.graph(AcceptedGraph::from(graph))
                } else {
                    builder.graph(graph)
                }
            }
            Self::Pag => {
                // A lone directed edge is not visible, so the class identifier
                // reports no identified mass. Contemporaneous `z → t` and `z → y`
                // make `t@1 → y` visible. This generator's outcome does not depend
                // on `z`, so the lagged treatment effect stays `TRUTH`.
                let mut graph = TemporalPag::empty();
                let t0 = graph.add_lagged(T, Lag::CONTEMPORANEOUS).unwrap();
                let t1 = graph.add_lagged(T, Lag::from_raw(1)).unwrap();
                let y0 = graph.add_lagged(Y, Lag::CONTEMPORANEOUS).unwrap();
                let z0 = graph.add_lagged(Z, Lag::CONTEMPORANEOUS).unwrap();
                graph.insert_directed(t1, y0).unwrap();
                graph.insert_directed(z0, t0).unwrap();
                graph.insert_directed(z0, y0).unwrap();
                if accepted {
                    builder.graph(AcceptedGraph::from(graph))
                } else {
                    builder.graph(graph)
                }
            }
        }
    }
}

/// The lag-one pulse and single-step sustained intervention have the same closed-form
/// effect. Different modalities, structures, inferences and validation modes still
/// execute their own Rust result. The generator has independent outcome innovations.
fn measure_effect(
    test: &'static str,
    family: u64,
    graph: FixedGraph,
    environment: bool,
    sustained: bool,
    bayesian: bool,
) {
    let policy =
        if sustained { TemporalPolicy::sustained(-1, -1) } else { TemporalPolicy::pulse(-1) };
    let cell = Cell {
        test,
        dgp: "independent_temporal_groups_with_lag_one_effect",
        interval: if bayesian { "posterior_quantile" } else { "analytic_se" },
        estimator: if bayesian {
            EstimatorId::BayesianTemporalGcomp.as_str()
        } else {
            EstimatorId::TemporalLinearAdjustment.as_str()
        },
        variants: FIXED_STRUCTURES.len(),
    };
    let run = |rep, variant: usize| {
        let seed = stream_seed(family, rep);
        let members = independent_members(seed);
        let builder = if environment {
            Study::series_multi(MultiEnvironmentData::try_new(members).unwrap())
        } else {
            Study::panel(panel(members))
        };
        let (accepted, suite) = FIXED_STRUCTURES[variant];
        let builder = graph.attach(builder, accepted);
        // A Bayesian effect on a class graph publishes a posterior only as a class-prior
        // mixture of its completion posteriors; this class has one completion.
        let builder = if bayesian && !matches!(graph, FixedGraph::Dag) {
            builder.class_prior(ClassPrior::from_ordered([1.0]).unwrap())
        } else {
            builder
        };
        let study = builder
            .temporal_query(pulse_query().with_policy(policy.clone()))
            .inference(inference_mode(bayesian))
            .refute(suite)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        let result = run_variant(&study, &ExecutionContext::for_tests(seed)).unwrap();
        (study, result)
    };
    measure_published_scalar(
        cell,
        &Target::new(TRUTH),
        run,
        |result| {
            let column = bayesian.then(|| {
                result
                    .posterior
                    .as_ref()
                    .and_then(antecedent::CausalPosterior::effect_column)
                    .expect("a published temporal effect posterior")
            });
            vec![[published_scalar_interval(result, column), None]]
        },
        // Law (`independent_members`): 64 independent units of `grid_n(64)` rows (48, 64 or 128,
        // so `n` is the pooled 3072 to 8192 rows), `y(t) = 1 + 1.35 t(t-1) + e` with `e` iid
        // standard normal and `t = .45 t(t-1) + .4 z + u` of variance `1.16 / (1 - .45^2) = 1.45`.
        // The lag-one coefficient has `sqrt(n)`-scale sd `1 / sqrt(1.45) = .83` (the lagged
        // treatment given `z` has sd 1.12 if `z` is adjusted: `.89`); `unit_sd = 1.0`, tolerance
        // `3 / sqrt(3072) = .054` at the smallest grid point, against the truth 1.35.
        ScalarAccuracy {
            level: 0.95,
            tolerance: PointTolerance::design_se(1.0),
            criterion: "absolute_temporal_effect_error_within_three_design_standard_errors",
            point: StudyResult::effect,
        },
    );
}

fn measure_panel_response(
    test: &'static str,
    family: u64,
    graph: FixedGraph,
    level_only: bool,
    bayesian: bool,
) {
    let curve = curve_query(vec![1]);
    let query = if level_only {
        ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: Y,
            interventions: vec![Intervention::set(T, Value::f64(1.0))].into(),
        })
        .with_temporal(curve.temporal.clone().unwrap())
    } else {
        curve
    };
    let targets = if level_only {
        Target::scalar(1.0 + TRUTH)
    } else {
        vec![Target::labelled("dose_0", 1.0), Target::labelled("dose_1", 1.0 + TRUTH)]
    };
    let cell = Cell {
        test,
        dgp: "independent_temporal_groups_with_lag_one_effect",
        // Each fit contributes a point to the same between-unit confidence band.
        interval: "analytic_se",
        estimator: if bayesian {
            EstimatorId::TemporalResponseBayesian.as_str()
        } else {
            EstimatorId::TemporalResponseGcomp.as_str()
        },
        variants: FIXED_STRUCTURES.len(),
    };
    measure_published_response(
        cell,
        &targets,
        |_| targets.iter().map(|target| target.truth).collect(),
        |rep, variant| {
            let seed = stream_seed(family, rep);
            let (accepted, suite) = FIXED_STRUCTURES[variant];
            let study = graph
                .attach(Study::panel(panel(independent_members(seed))), accepted)
                .query(CausalQuery::Response(query.clone()))
                .inference(inference_mode(bayesian))
                .refute(suite)
                .bootstrap_replicates(0)
                .build()
                .unwrap();
            let result = run_variant(&study, &ExecutionContext::for_tests(seed)).unwrap();
            Some((study, result))
        },
        &(0..targets.len()).collect::<Vec<_>>(),
        // Same law as `measure_effect` (`y = 1 + 1.35 a`, pooled `n >= 3072`): the fitted level
        // at dose `a` has `sqrt(n)`-scale sd `sqrt(1 + a^2 / 1.45)`, 1.30 at `a = 1`;
        // `unit_sd = 1.5`, tolerance `3 * 1.5 / sqrt(3072) = .081` against the truths 1.0 and 2.35.
        PointTolerance::design_se(1.5),
    );
}

macro_rules! coverage_tests {
    ($(
        $(#[$attr:meta])*
        $name:ident: $family:literal, $runner:ident($($setting:expr),+);
    )+) => {$(
        $(#[$attr])*
        #[test]
        #[ignore = "measurement: run via assurance/measurement.sh"]
        fn $name() {
            $runner(stringify!($name), $family, $($setting),+);
        }
    )+};
}

coverage_tests! {
    #[doc = "antecedent-measurement-group 1873 grid"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/none#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/none#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/cheap#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/cheap#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/full#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/full#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/none#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/none#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/cheap#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/cheap#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/full#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/full#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.panel_pulse_dag_frequentist_published_effect.v2_validation_full.v2_structure_accepted"]
    panel_pulse_dag_frequentist_published_effect: 0x85E0_D100, measure_effect(FixedGraph::Dag, false, false, false);

    #[doc = "antecedent-measurement-group 1874 grid"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/none#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/none#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/cheap#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/cheap#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/full#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/full#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/none#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/none#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/cheap#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/cheap#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/full#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/full#panel_temporal_effect_dag pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.panel_pulse_dag_bayesian_published_effect.v2_validation_full.v2_structure_accepted"]
    panel_pulse_dag_bayesian_published_effect: 0x85E0_D101, measure_effect(FixedGraph::Dag, false, false, true);

    #[doc = "antecedent-measurement-group 1875 grid"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/none#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/none#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/cheap#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/cheap#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/full#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/full#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/none#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/none#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/cheap#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/cheap#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/full#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/full#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.panel_sustained_dag_frequentist_published_effect.v2_validation_full.v2_structure_accepted"]
    panel_sustained_dag_frequentist_published_effect: 0x85E0_D102, measure_effect(FixedGraph::Dag, false, true, false);

    #[doc = "antecedent-measurement-group 1876 grid"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/none#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/none#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/cheap#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/cheap#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/full#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/full#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/none#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/none#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/cheap#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/cheap#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/full#panel_temporal_effect_dag sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/full#panel_temporal_effect_dag sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.panel_sustained_dag_bayesian_published_effect.v2_validation_full.v2_structure_accepted"]
    panel_sustained_dag_bayesian_published_effect: 0x85E0_D103, measure_effect(FixedGraph::Dag, false, true, true);

    #[doc = "antecedent-measurement-group 1877 grid"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/none#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/none#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/cheap#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/cheap#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/full#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/full#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/none#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/none#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/cheap#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/cheap#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/full#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Frequentist/full#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.frequentist.none.l95.multi_environment_pulse_dag_frequentist_published_effect.v2_validation_full.v2_structure_accepted"]
    multi_environment_pulse_dag_frequentist_published_effect: 0x85E0_D104, measure_effect(FixedGraph::Dag, true, false, false);

    #[doc = "antecedent-measurement-group 1878 grid"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/none#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/none#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/cheap#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/cheap#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/full#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/explicit/Bayesian/full#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/none#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/none#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/cheap#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/cheap#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/full#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalDag/accepted/Bayesian/full#multi_environment_temporal_effect pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_dag.bayesian.none.l95.multi_environment_pulse_dag_bayesian_published_effect.v2_validation_full.v2_structure_accepted"]
    multi_environment_pulse_dag_bayesian_published_effect: 0x85E0_D105, measure_effect(FixedGraph::Dag, true, false, true);

    #[doc = "antecedent-measurement-group 1879 grid"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/none#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/none#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/cheap#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/cheap#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/full#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Frequentist/full#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/none#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/none#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/cheap#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/cheap#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/full#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Frequentist/full#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.frequentist.none.l95.multi_environment_sustained_dag_frequentist_published_effect.v2_validation_full.v2_structure_accepted"]
    multi_environment_sustained_dag_frequentist_published_effect: 0x85E0_D106, measure_effect(FixedGraph::Dag, true, true, false);

    #[doc = "antecedent-measurement-group 1880 grid"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/none#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/none#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/cheap#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/cheap#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/full#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/explicit/Bayesian/full#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/none#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/none#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/cheap#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/cheap#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/full#multi_environment_temporal_effect sustained:1.h1.all_observed cov.sustained_effect.temporal_dag.bayesian.posterior_quantile.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalDag/accepted/Bayesian/full#multi_environment_temporal_effect sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_dag.bayesian.none.l95.multi_environment_sustained_dag_bayesian_published_effect.v2_validation_full.v2_structure_accepted"]
    multi_environment_sustained_dag_bayesian_published_effect: 0x85E0_D107, measure_effect(FixedGraph::Dag, true, true, true);

    #[doc = "antecedent-measurement-group 1881 grid"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.frequentist.analytic_se.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_full.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.frequentist.none.l95.panel_response_curve_dag_frequentist_published_response.v2_validation_full.v2_structure_accepted.dose_1"]
    panel_response_curve_dag_frequentist_published_response: 0x85E0_D120, measure_panel_response(FixedGraph::Dag, false, false);

    #[doc = "antecedent-measurement-group 1882 grid"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/explicit/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_dag.bayesian.analytic_se.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_full.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalDag/accepted/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.response_curve.temporal_dag.bayesian.none.l95.panel_response_curve_dag_bayesian_published_response.v2_validation_full.v2_structure_accepted.dose_1"]
    panel_response_curve_dag_bayesian_published_response: 0x85E0_D121, measure_panel_response(FixedGraph::Dag, false, true);

    #[doc = "antecedent-measurement-group 1883 grid"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.analytic_se.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.frequentist.none.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.analytic_se.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.frequentist.none.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.analytic_se.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.frequentist.none.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.analytic_se.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Frequentist/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.frequentist.none.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.analytic_se.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Frequentist/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.frequentist.none.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.frequentist.analytic_se.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Frequentist/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.frequentist.none.l95.panel_intervention_response_dag_frequentist_published_response.v2_validation_full.v2_structure_accepted"]
    panel_intervention_response_dag_frequentist_published_response: 0x85E0_D122, measure_panel_response(FixedGraph::Dag, true, false);

    #[doc = "antecedent-measurement-group 1884 grid"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.bayesian.analytic_se.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.bayesian.none.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.bayesian.analytic_se.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.bayesian.none.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.bayesian.analytic_se.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/explicit/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.bayesian.none.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.bayesian.analytic_se.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/none#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.bayesian.none.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.bayesian.analytic_se.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/cheap#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.bayesian.none.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_dag.bayesian.analytic_se.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalDag/accepted/Bayesian/full#panel_temporal_response_dag all_observed.mean.complete.pulse.h1.point_accuracy cov.intervention_response.temporal_dag.bayesian.none.l95.panel_intervention_response_dag_bayesian_published_response.v2_validation_full.v2_structure_accepted"]
    panel_intervention_response_dag_bayesian_published_response: 0x85E0_D123, measure_panel_response(FixedGraph::Dag, true, true);

    #[doc = "antecedent-measurement-group 1885 grid"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Frequentist/none#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Frequentist/none#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.frequentist.none.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Frequentist/cheap#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Frequentist/cheap#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.frequentist.none.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Frequentist/full#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Frequentist/full#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.frequentist.none.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Frequentist/none#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Frequentist/none#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.frequentist.none.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Frequentist/cheap#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Frequentist/cheap#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.frequentist.none.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Frequentist/full#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Frequentist/full#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.frequentist.none.l95.panel_pulse_effect_cpdag_frequentist.v2_validation_full.v2_structure_accepted"]
    panel_pulse_effect_cpdag_frequentist: 0x85E0_D140, measure_effect(FixedGraph::Cpdag, false, false, false);

    #[doc = "antecedent-measurement-group 1886 grid"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Frequentist/none#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Frequentist/none#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.frequentist.none.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Frequentist/cheap#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Frequentist/cheap#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.frequentist.none.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Frequentist/full#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Frequentist/full#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.frequentist.none.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Frequentist/none#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Frequentist/none#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.frequentist.none.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Frequentist/cheap#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Frequentist/cheap#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.frequentist.none.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Frequentist/full#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.frequentist.analytic_se.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Frequentist/full#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.frequentist.none.l95.panel_sustained_effect_cpdag_frequentist.v2_validation_full.v2_structure_accepted"]
    panel_sustained_effect_cpdag_frequentist: 0x85E0_D141, measure_effect(FixedGraph::Cpdag, false, true, false);

    #[doc = "antecedent-measurement-group 1887 grid"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.analytic_se.l95.panel_response_curve_cpdag_frequentist.v2_validation_full.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.frequentist.none.l95.panel_response_curve_cpdag_frequentist.v2_validation_full.v2_structure_accepted.dose_1"]
    panel_response_curve_cpdag_frequentist: 0x85E0_D142, measure_panel_response(FixedGraph::Cpdag, false, false);

    #[doc = "antecedent-measurement-group 1888 grid"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.analytic_se.l95.panel_response_curve_cpdag_bayesian.v2_validation_full.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalCpdag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_cpdag.bayesian.none.l95.panel_response_curve_cpdag_bayesian.v2_validation_full.v2_structure_accepted.dose_1"]
    panel_response_curve_cpdag_bayesian: 0x85E0_D143, measure_panel_response(FixedGraph::Cpdag, false, true);

    #[doc = "antecedent-measurement-group 1889 grid"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.frequentist.analytic_se.l95.panel_intervention_response_cpdag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.frequentist.none.l95.panel_intervention_response_cpdag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.frequentist.analytic_se.l95.panel_intervention_response_cpdag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.frequentist.none.l95.panel_intervention_response_cpdag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.frequentist.analytic_se.l95.panel_intervention_response_cpdag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.frequentist.none.l95.panel_intervention_response_cpdag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.frequentist.analytic_se.l95.panel_intervention_response_cpdag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.frequentist.none.l95.panel_intervention_response_cpdag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.frequentist.analytic_se.l95.panel_intervention_response_cpdag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.frequentist.none.l95.panel_intervention_response_cpdag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.frequentist.analytic_se.l95.panel_intervention_response_cpdag_frequentist.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.frequentist.none.l95.panel_intervention_response_cpdag_frequentist.v2_validation_full.v2_structure_accepted"]
    panel_intervention_response_cpdag_frequentist: 0x85E0_D144, measure_panel_response(FixedGraph::Cpdag, true, false);

    #[doc = "antecedent-measurement-group 1890 grid"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.bayesian.analytic_se.l95.panel_intervention_response_cpdag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.bayesian.none.l95.panel_intervention_response_cpdag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.bayesian.analytic_se.l95.panel_intervention_response_cpdag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.bayesian.none.l95.panel_intervention_response_cpdag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.bayesian.analytic_se.l95.panel_intervention_response_cpdag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.bayesian.none.l95.panel_intervention_response_cpdag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.bayesian.analytic_se.l95.panel_intervention_response_cpdag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.bayesian.none.l95.panel_intervention_response_cpdag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.bayesian.analytic_se.l95.panel_intervention_response_cpdag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.bayesian.none.l95.panel_intervention_response_cpdag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.bayesian.analytic_se.l95.panel_intervention_response_cpdag_bayesian.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalCpdag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_cpdag.bayesian.none.l95.panel_intervention_response_cpdag_bayesian.v2_validation_full.v2_structure_accepted"]
    panel_intervention_response_cpdag_bayesian: 0x85E0_D145, measure_panel_response(FixedGraph::Cpdag, true, true);

    #[doc = "antecedent-measurement-group 1891 grid"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Frequentist/none#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.frequentist.analytic_se.l95.panel_pulse_effect_pag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Frequentist/none#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.frequentist.none.l95.panel_pulse_effect_pag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Frequentist/cheap#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.frequentist.analytic_se.l95.panel_pulse_effect_pag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Frequentist/cheap#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.frequentist.none.l95.panel_pulse_effect_pag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Frequentist/full#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.frequentist.analytic_se.l95.panel_pulse_effect_pag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Frequentist/full#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.frequentist.none.l95.panel_pulse_effect_pag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Frequentist/none#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.frequentist.analytic_se.l95.panel_pulse_effect_pag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Frequentist/none#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.frequentist.none.l95.panel_pulse_effect_pag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Frequentist/cheap#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.frequentist.analytic_se.l95.panel_pulse_effect_pag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Frequentist/cheap#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.frequentist.none.l95.panel_pulse_effect_pag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Frequentist/full#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.frequentist.analytic_se.l95.panel_pulse_effect_pag_frequentist.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Frequentist/full#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.frequentist.none.l95.panel_pulse_effect_pag_frequentist.v2_validation_full.v2_structure_accepted"]
    panel_pulse_effect_pag_frequentist: 0x85E0_D146, measure_effect(FixedGraph::Pag, false, false, false);

    #[doc = "antecedent-measurement-group 1892 grid"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Frequentist/none#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.frequentist.analytic_se.l95.panel_sustained_effect_pag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Frequentist/none#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.frequentist.none.l95.panel_sustained_effect_pag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Frequentist/cheap#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.frequentist.analytic_se.l95.panel_sustained_effect_pag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Frequentist/cheap#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.frequentist.none.l95.panel_sustained_effect_pag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Frequentist/full#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.frequentist.analytic_se.l95.panel_sustained_effect_pag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Frequentist/full#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.frequentist.none.l95.panel_sustained_effect_pag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Frequentist/none#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.frequentist.analytic_se.l95.panel_sustained_effect_pag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Frequentist/none#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.frequentist.none.l95.panel_sustained_effect_pag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Frequentist/cheap#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.frequentist.analytic_se.l95.panel_sustained_effect_pag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Frequentist/cheap#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.frequentist.none.l95.panel_sustained_effect_pag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Frequentist/full#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.frequentist.analytic_se.l95.panel_sustained_effect_pag_frequentist.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Frequentist/full#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.frequentist.none.l95.panel_sustained_effect_pag_frequentist.v2_validation_full.v2_structure_accepted"]
    panel_sustained_effect_pag_frequentist: 0x85E0_D147, measure_effect(FixedGraph::Pag, false, true, false);

    #[doc = "antecedent-measurement-group 1893 grid"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.analytic_se.l95.panel_response_curve_pag_frequentist.v2_validation_full.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.frequentist.none.l95.panel_response_curve_pag_frequentist.v2_validation_full.v2_structure_accepted.dose_1"]
    panel_response_curve_pag_frequentist: 0x85E0_D148, measure_panel_response(FixedGraph::Pag, false, false);

    #[doc = "antecedent-measurement-group 1894 grid"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_none.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_none.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_cheap.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_cheap.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_full.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_full.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_none.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_none.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_cheap.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_cheap.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_full.v2_structure_accepted.dose_0"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.analytic_se.l95.panel_response_curve_pag_bayesian.v2_validation_full.v2_structure_accepted.dose_1"]
    #[doc = "antecedent-measurement-assay construction:ResponseCurve/TemporalPag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.response_curve.temporal_pag.bayesian.none.l95.panel_response_curve_pag_bayesian.v2_validation_full.v2_structure_accepted.dose_1"]
    panel_response_curve_pag_bayesian: 0x85E0_D149, measure_panel_response(FixedGraph::Pag, false, true);

    #[doc = "antecedent-measurement-group 1895 grid"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.frequentist.analytic_se.l95.panel_intervention_response_pag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.frequentist.none.l95.panel_intervention_response_pag_frequentist.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.frequentist.analytic_se.l95.panel_intervention_response_pag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.frequentist.none.l95.panel_intervention_response_pag_frequentist.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.frequentist.analytic_se.l95.panel_intervention_response_pag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.frequentist.none.l95.panel_intervention_response_pag_frequentist.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.frequentist.analytic_se.l95.panel_intervention_response_pag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Frequentist/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.frequentist.none.l95.panel_intervention_response_pag_frequentist.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.frequentist.analytic_se.l95.panel_intervention_response_pag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Frequentist/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.frequentist.none.l95.panel_intervention_response_pag_frequentist.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.frequentist.analytic_se.l95.panel_intervention_response_pag_frequentist.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Frequentist/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.frequentist.none.l95.panel_intervention_response_pag_frequentist.v2_validation_full.v2_structure_accepted"]
    panel_intervention_response_pag_frequentist: 0x85E0_D14A, measure_panel_response(FixedGraph::Pag, true, false);

    #[doc = "antecedent-measurement-group 1896 grid"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.bayesian.analytic_se.l95.panel_intervention_response_pag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.bayesian.none.l95.panel_intervention_response_pag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.bayesian.analytic_se.l95.panel_intervention_response_pag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.bayesian.none.l95.panel_intervention_response_pag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.bayesian.analytic_se.l95.panel_intervention_response_pag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/explicit/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.bayesian.none.l95.panel_intervention_response_pag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.bayesian.analytic_se.l95.panel_intervention_response_pag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Bayesian/none#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.bayesian.none.l95.panel_intervention_response_pag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.bayesian.analytic_se.l95.panel_intervention_response_pag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Bayesian/cheap#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.bayesian.none.l95.panel_intervention_response_pag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.bayesian.analytic_se.l95.panel_intervention_response_pag_bayesian.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:InterventionResponse/TemporalPag/accepted/Bayesian/full#panel_temporal_response_class all_observed.mean.complete.pulse.h1.identified_envelope_accuracy cov.intervention_response.temporal_pag.bayesian.none.l95.panel_intervention_response_pag_bayesian.v2_validation_full.v2_structure_accepted"]
    panel_intervention_response_pag_bayesian: 0x85E0_D14B, measure_panel_response(FixedGraph::Pag, true, true);

    #[doc = "antecedent-measurement-group 2157 grid"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Bayesian/none#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Bayesian/none#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.bayesian.none.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Bayesian/cheap#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Bayesian/cheap#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.bayesian.none.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Bayesian/full#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/explicit/Bayesian/full#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.bayesian.none.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Bayesian/none#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Bayesian/none#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.bayesian.none.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Bayesian/cheap#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Bayesian/cheap#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.bayesian.none.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Bayesian/full#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalCpdag/accepted/Bayesian/full#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_cpdag.bayesian.none.l95.panel_pulse_effect_cpdag_bayesian.v2_validation_full.v2_structure_accepted"]
    panel_pulse_effect_cpdag_bayesian: 0x85E0_D14C, measure_effect(FixedGraph::Cpdag, false, false, true);

    #[doc = "antecedent-measurement-group 2158 grid"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Bayesian/none#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Bayesian/none#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.bayesian.none.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Bayesian/cheap#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Bayesian/cheap#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.bayesian.none.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Bayesian/full#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/explicit/Bayesian/full#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.bayesian.none.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Bayesian/none#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Bayesian/none#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.bayesian.none.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Bayesian/cheap#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Bayesian/cheap#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.bayesian.none.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Bayesian/full#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_cpdag.bayesian.posterior_quantile.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalCpdag/accepted/Bayesian/full#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_cpdag.bayesian.none.l95.panel_sustained_effect_cpdag_bayesian.v2_validation_full.v2_structure_accepted"]
    panel_sustained_effect_cpdag_bayesian: 0x85E0_D14D, measure_effect(FixedGraph::Cpdag, false, true, true);

    #[doc = "antecedent-measurement-group 2159 grid"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Bayesian/none#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_pulse_effect_pag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Bayesian/none#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.bayesian.none.l95.panel_pulse_effect_pag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Bayesian/cheap#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_pulse_effect_pag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Bayesian/cheap#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.bayesian.none.l95.panel_pulse_effect_pag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Bayesian/full#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_pulse_effect_pag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/explicit/Bayesian/full#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.bayesian.none.l95.panel_pulse_effect_pag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Bayesian/none#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_pulse_effect_pag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Bayesian/none#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.bayesian.none.l95.panel_pulse_effect_pag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Bayesian/cheap#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_pulse_effect_pag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Bayesian/cheap#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.bayesian.none.l95.panel_pulse_effect_pag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Bayesian/full#panel_temporal_effect_class pulse.h1.all_observed cov.pulse_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_pulse_effect_pag_bayesian.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:PulseEffect/TemporalPag/accepted/Bayesian/full#panel_temporal_effect_class pulse.h1.all_observed.point_accuracy cov.pulse_effect.temporal_pag.bayesian.none.l95.panel_pulse_effect_pag_bayesian.v2_validation_full.v2_structure_accepted"]
    panel_pulse_effect_pag_bayesian: 0x85E0_D14E, measure_effect(FixedGraph::Pag, false, false, true);

    #[doc = "antecedent-measurement-group 2160 grid"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Bayesian/none#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_sustained_effect_pag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Bayesian/none#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.bayesian.none.l95.panel_sustained_effect_pag_bayesian.v2_validation_none"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Bayesian/cheap#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_sustained_effect_pag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Bayesian/cheap#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.bayesian.none.l95.panel_sustained_effect_pag_bayesian.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Bayesian/full#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_sustained_effect_pag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/explicit/Bayesian/full#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.bayesian.none.l95.panel_sustained_effect_pag_bayesian.v2_validation_full"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Bayesian/none#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_sustained_effect_pag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Bayesian/none#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.bayesian.none.l95.panel_sustained_effect_pag_bayesian.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Bayesian/cheap#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_sustained_effect_pag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Bayesian/cheap#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.bayesian.none.l95.panel_sustained_effect_pag_bayesian.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Bayesian/full#panel_temporal_effect_class sustained:1.h1.all_observed cov.sustained_effect.temporal_pag.bayesian.posterior_quantile.l95.panel_sustained_effect_pag_bayesian.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay construction:SustainedEffect/TemporalPag/accepted/Bayesian/full#panel_temporal_effect_class sustained:1.h1.all_observed.point_accuracy cov.sustained_effect.temporal_pag.bayesian.none.l95.panel_sustained_effect_pag_bayesian.v2_validation_full.v2_structure_accepted"]
    panel_sustained_effect_pag_bayesian: 0x85E0_D14F, measure_effect(FixedGraph::Pag, false, true, true);
}
