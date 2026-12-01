//! Engineering tests of the surface `scientific_bridge_interval_calibration.rs` covers. `scientific_bridge_interval_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::neg_cmp_op_on_partial_ord, reason = "a NaN rate must fail the range test")]
#![allow(clippy::float_cmp, reason = "the declared level and replayed values are compared exactly")]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "bounded simulation sizes and small indices"
)]

mod common;

use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, QuantityClass, TrialEffectPair, TrialLevelValidation, ValueKind,
};
use antecedent_contract::{
    QuantityRole,
    ScientificQuantity,
};
use common::calibration::{
    Construction, ScopeFacts, gaussian, stream_seed, uniform,
};

const LEVEL: f64 = 0.95;

fn quantity(
    variable: &str,
    units: &str,
    functional: &str,
    population: &str,
    regime: &str,
) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: population.into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn surrogate_contract(trials: Vec<TrialEffectPair>) -> BridgeContract {
    BridgeContract {
        kind: BridgeKind::SurrogateTerminalOutcome,
        source: BridgeEndpoint {
            quantity: quantity(
                "trial:biomarker",
                "mmol_per_l",
                "average_effect",
                "adults",
                "do(t=1)",
            ),
            class: QuantityClass::SurrogateEndpoint,
        },
        target: BridgeEndpoint {
            quantity: quantity(
                "trial:survival",
                "log_hazard",
                "average_effect",
                "adults",
                "do(t=1)",
            ),
            class: QuantityClass::TerminalOutcome,
        },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping: BridgeMapping::TrialLevelLinear(TrialLevelValidation {
            trials,
            min_trials: 3,
            min_r_squared: 0.3,
        }),
        assumptions: vec![BridgeAssumption {
            id: "validation".into(),
            kind: AssumptionKind::SurrogateValidation,
            statement: "the surrogate is validated at the trial level".into(),
            evidence: Some("meta-analysis:fixture".into()),
        }],
        transport: None,

        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    }
}

struct Scored {
    construction: Construction,
    scope: ScopeFacts,
    interval: (f64, f64),
    truth: f64,
}

// Each simulation redraws both the trial-level association and the source observations.
// Shared evidence uses the actual validation trials for both fits. In the independent
// study the source distribution has a different center and an independent random stream.
fn score_trial_bootstrap(shared: bool, n: usize, seed: u64) -> Option<Scored> {
    use antecedent_contract::bridge::SourceMappingDependence;
    use antecedent_io::bridge_trial_interval::{
        TrialBridgeExperiment, TrialBridgeReleaseDesign, TrialMeanStudy,
    };
    let mut noise = gaussian(seed);
    let mut validation = uniform(seed, 1);
    let mut external = uniform(seed, 2);
    let (intercept, slope) = (0.1, 0.9);
    let pairs = (0..n)
        .map(|_| {
            let x = 2. * validation() - 1.;
            TrialEffectPair {
                surrogate_effect: x,
                terminal_effect: intercept + slope * x + 0.35 * noise(),
            }
        })
        .collect();
    let mut contract = surrogate_contract(pairs);
    contract.source_value = ValueKind::Bootstrap;
    contract.target_value = ValueKind::Bootstrap;
    if let BridgeMapping::TrialLevelLinear(v) = &mut contract.mapping {
        v.min_r_squared = 0.;
    }
    let (study, dependence, mu) = if shared {
        (
            TrialMeanStudy::Shared,
            SourceMappingDependence::SharedTrialMean { evidence: "meta-analysis:fixture".into() },
            0.,
        )
    } else {
        let observations = (0..n).map(|_| external() - 0.25).collect();
        (
            TrialMeanStudy::Independent {
                study_id: "external".into(),
                surrogate_effects: observations,
            },
            SourceMappingDependence::Independent {
                evidence: "independently generated external source trials".into(),
            },
            0.25,
        )
    };
    contract.source_dependence = Some(dependence);
    let experiment = TrialBridgeExperiment {
        contract,
        study,
        level: LEVEL,
        replicates: 399,
        seed: stream_seed(seed, 10),
        release_design: Some(if shared {
            TrialBridgeReleaseDesign::SharedUniformGaussianV1
        } else {
            TrialBridgeReleaseDesign::IndependentShiftedUniformV1
        }),
    };
    let built = experiment.construct(&antecedent_core::ExecutionContext::for_tests(seed)).ok()?;
    let key = built.basis.key;
    Some(Scored {
        construction: Construction {
            query: key.query,
            graph_class: key.graph_class,
            structure: key.structure,
            modality: key.modality,
            inference: key.inference,
            estimator: key.estimator,
            interval_method: key.interval_method,
            se_kind: key.se_kind,
            dependence: key.dependence,
            posterior: key.posterior,
            functional: key.functional,
            identification: key.identification,
            reported_level: key.level,
            unit: None,
        },
        scope: ScopeFacts {
            row_count: built.basis.scope.row_count,
            replicates_ok: built.basis.scope.replicates_ok,
            posterior_draws: None,
            unidentified_mass: 0.,
        },
        interval: (built.endpoints[0], built.endpoints[1]),
        truth: intercept + slope * mu,
    })
}

#[test]
fn trial_bridge_scoring_binds_shared_sample_truth_and_scope() {
    for n in [40, 80, 160] {
        let scored = score_trial_bootstrap(true, n, 0x6b10_0000).unwrap();
        assert!((scored.truth - 0.1).abs() < 1e-14);
        assert_eq!(scored.construction.dependence, "shared_trial_mean");
        assert!(
            scored
                .construction
                .functional
                .starts_with("release_design=shared_uniform_gaussian_v1;")
        );
        assert_eq!(scored.scope.row_count, n as u64);
        assert_eq!(scored.scope.replicates_ok, Some(399));
        assert_eq!(scored.construction.reported_level, 0.95);
        assert!(
            scored.interval.0.is_finite()
                && scored.interval.0 < scored.interval.1
                && scored.interval.1.is_finite()
        );
    }
}

#[test]
fn trial_bridge_scoring_binds_independent_source_truth_and_scope() {
    for n in [40, 80, 160] {
        let scored = score_trial_bootstrap(false, n, 0x6b20_0000).unwrap();
        assert!((scored.truth - 0.325).abs() < 1e-14);
        assert_eq!(scored.construction.dependence, "independent_trial_mean");
        assert!(
            scored
                .construction
                .functional
                .starts_with("release_design=independent_shifted_uniform_v1;")
        );
        assert_eq!(scored.scope.row_count, n as u64);
        assert_eq!(scored.scope.replicates_ok, Some(399));
        assert_eq!(scored.construction.reported_level, 0.95);
        assert!(
            scored.interval.0.is_finite()
                && scored.interval.0 < scored.interval.1
                && scored.interval.1.is_finite()
        );
    }
}

