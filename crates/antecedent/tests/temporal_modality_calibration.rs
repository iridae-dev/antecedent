//! Coverage of the cluster interval returned by each temporal data modality
//! on independent groups with an analytic lag-one pulse effect.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::{PublishedScalarUncertainty, RefuteSuite, Study};
use antecedent_contract::DataClassification;
use antecedent_core::ExecutionContext;
use antecedent_data::MultiEnvironmentData;
use common::calibration::{
    CoverageTally, REPORTED_LEVEL, RecordKey, grid_n, map_replicates, n_sim, stream_seed,
};
use common::calibration_bind::constructions;
use common::panel_dgp::{UnitSpec, lagged_ty_dag, panel, pulse_query, unit_series};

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
        let result = study.run(&ctx).unwrap();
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

#[doc = "antecedent-calibration-group 1846 grid"]
#[doc = "antecedent-calibration-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/none#panel_temporal_effect_dag pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.panel_pulse_cluster_ar1_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn panel_pulse_cluster_ar1_l95() {
    measure(
        "panel_pulse_cluster_ar1_l95",
        DataClassification::Panel,
        "panel_temporal_effect_dag",
        0x061c_d1ab_1358_8f6e,
    );
}

#[doc = "antecedent-calibration-group 1847 grid"]
#[doc = "antecedent-calibration-assay construction:PulseEffect/TemporalDag/explicit/Frequentist/none#multi_environment_temporal_effect pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.analytic_se.l95.multi_environment_pulse_cluster_ar1_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn multi_environment_pulse_cluster_ar1_l95() {
    measure(
        "multi_environment_pulse_cluster_ar1_l95",
        DataClassification::MultiEnvironment,
        "multi_environment_temporal_effect",
        0x9c84_ece3_a770_2f19,
    );
}
