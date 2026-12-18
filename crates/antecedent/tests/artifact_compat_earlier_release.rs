//! Compatibility class of recovery, mixed-source and study-plan artifacts sealed by the
//! previous release.
//!
//! The bytes in `tests/fixtures/earlier_release_artifacts/` were produced by the
//! previous release's shipped code (see the README there) and are immutable evidence:
//! they are never regenerated with current code.
//!
//! Class: requires regeneration. These saves are bare family bytes, not saved-study
//! containers, so every reader refuses them as the retired format and none replays them: the
//! content is re-exported by the current producer from the same inputs. The study plans are
//! JSON declarations whose earlier ranking spelling is refused by the plan consumer.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::consume_mixed_source_artifact;
use antecedent::design::{StudyPlanArtifactWire, StudyPlanConsumeLimits};
use antecedent_core::ExecutionContext;
use antecedent_io::mixed_source_artifact::MixedSourceConsumeLimits;
use antecedent_io::recovery_artifact::{RecoveryArtifactWire, RecoveryConsumeLimits};
use antecedent_io::recovery_chain_artifact::RecoveryChainArtifactWire;
use antecedent_io::sampled_recovery_artifact::{
    SampledRecoveryArtifactWire, SampledRecoveryConsumeLimits,
};

const OBSERVATION_RECOVERY: &[u8] =
    include_bytes!("fixtures/earlier_release_artifacts/observation_recovery_point.cbor");
const MIXED_SOURCE: &[u8] =
    include_bytes!("fixtures/earlier_release_artifacts/mixed_source_point.cbor");
const RECOVERY_CHAIN: &[u8] =
    include_bytes!("fixtures/earlier_release_artifacts/recovery_chain_recovered.cbor");
const SAMPLED_RECOVERY: &[u8] =
    include_bytes!("fixtures/earlier_release_artifacts/sampled_recovery.cbor");
const STUDY_PLAN_MZ: &[u8] =
    include_bytes!("fixtures/earlier_release_artifacts/study_plan_mz.json");
const STUDY_PLAN_MIXED: &[u8] =
    include_bytes!("fixtures/earlier_release_artifacts/study_plan_mixed.json");

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

/// Whether `error` is the typed refusal of bytes that are not a saved-study container.
fn is_retired_format(error: &impl std::fmt::Debug) -> bool {
    format!("{error:?}").contains(antecedent_core::reason_details::compiled_study::RETIRED_FORMAT)
}

#[test]
fn an_earlier_observation_recovery_artifact_is_refused_as_the_retired_format() {
    // A save from the previous release is not a saved-study container: it is refused by its
    // format, at decoding and at consuming, and is never replayed.
    let error = RecoveryArtifactWire::decode(OBSERVATION_RECOVERY)
        .expect_err("an earlier save is not read");
    assert!(is_retired_format(&error), "{error:?}");
    let outcome = RecoveryArtifactWire::consume_typed(
        OBSERVATION_RECOVERY,
        RecoveryConsumeLimits::default(),
        &ctx(),
    );
    let error = match outcome {
        Ok(_) => panic!("an earlier save is not accepted"),
        Err(error) => error,
    };
    assert!(is_retired_format(&error), "{error:?}");
}

#[test]
fn an_earlier_sampled_recovery_artifact_is_refused_as_the_retired_format() {
    // The stored wire also carries the calibration label `unmeasured`, renamed to
    // `not_measured` with no alias; its bytes are refused by their format before that matters.
    let error = SampledRecoveryArtifactWire::decode(SAMPLED_RECOVERY)
        .expect_err("an earlier save is not read");
    assert!(is_retired_format(&error), "{error:?}");
    let outcome = SampledRecoveryArtifactWire::consume_with_limits(
        SAMPLED_RECOVERY,
        SampledRecoveryConsumeLimits::default(),
        &ctx(),
    );
    let error = outcome.expect_err("an earlier save is not consumed");
    assert!(is_retired_format(&error), "{error:?}");
}

#[test]
fn an_earlier_recovery_chain_artifact_is_refused_as_the_retired_format() {
    let error =
        RecoveryChainArtifactWire::decode(RECOVERY_CHAIN).expect_err("an earlier save is not read");
    assert!(is_retired_format(&error), "{error:?}");
    let outcome = RecoveryChainArtifactWire::consume_typed(RECOVERY_CHAIN, &ctx());
    let error = outcome.expect_err("an earlier save is not accepted");
    assert!(is_retired_format(&error), "{error:?}");
}

#[test]
fn an_earlier_mixed_source_artifact_is_refused_as_the_retired_format() {
    // The artifact predates the saved-study container: it is refused by its format before
    // its payload is read.
    let outcome = consume_mixed_source_artifact(
        MIXED_SOURCE,
        MixedSourceConsumeLimits::default(),
        &ExecutionContext::for_tests(3),
    );
    let error = outcome.expect_err("an earlier save is not accepted");
    assert!(is_retired_format(&error), "{error:?}");
}

#[test]
fn earlier_study_plans_are_inspectable_and_refused() {
    for (name, bytes, ranking) in [
        ("mz-transport plan", STUDY_PLAN_MZ, "x6.ranking.v1"),
        ("mixed-source plan", STUDY_PLAN_MIXED, "x6.ranking.v1"),
    ] {
        let wire: StudyPlanArtifactWire =
            serde_json::from_slice(bytes).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(wire.premises.ranking, ranking, "{name}");
        let outcome = wire.consume_with_limits(
            StudyPlanConsumeLimits::default(),
            &ExecutionContext::for_tests(9),
        );
        let error = format!("{:?}", outcome.err().unwrap_or_else(|| panic!("{name}: accepted")));
        assert!(
            error.contains(antecedent_core::reason_details::study_plan::INVALID_ARTIFACT),
            "{name}: {error}"
        );
    }
}
