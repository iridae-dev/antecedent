//! Compatibility boundary for counterfactual transport artifacts.
//!
//! The historical v1 fixture is retained unchanged, but its search receipt used
//! different accounting. A v2 consumer must refuse those bytes rather than
//! silently reinterpret the receipt. A freshly produced v2 artifact is independently
//! re-decided and evaluated under the identity and truth of the same fixture.
//!
//! An optional current-format fixture can be written separately with
//! `cargo test -p antecedent --test artifact_compat_counterfactual_transport_golden -- --ignored write_`
//!
//! The expected value is enumerated by the independent finite-SCM oracle used by the
//! lifecycle tests; the fixtures are included by path so one oracle serves every layer.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::too_many_lines,
    dead_code,
    reason = "test fixtures: the enumerated probabilities are compared bit for bit"
)]

#[path = "../../antecedent-identify/tests/support/counterfactual_transport_adapter.rs"]
mod counterfactual_transport_adapter;
#[path = "../../antecedent-identify/tests/support/counterfactual_transport_cases.rs"]
mod counterfactual_transport_cases;
#[path = "../../antecedent-identify/tests/support/finite_scm_oracle.rs"]
mod finite_scm_oracle;

use std::path::PathBuf;

use antecedent::{
    CounterfactualTransportOptions, CounterfactualTransportPreparation,
    PreparedCounterfactualTransport, prepare_counterfactual_transport,
};
use antecedent_core::ExecutionContext;
use antecedent_io::counterfactual_transport_artifact::{
    ConsumedCounterfactualTransport, ConsumedCounterfactualTransportOutcome,
    CounterfactualTransportConsumeLimits as Limits, consume_counterfactual_transport_with_limits,
};
use antecedent_io::counterfactual_transport_wire::{
    COUNTERFACTUAL_TRANSPORT_ARTIFACT_VERSION, CounterfactualTransportArtifactError as E,
    CounterfactualTransportArtifactWire as Wire, CounterfactualTransportExpectedIdentity,
};
use antecedent_test_support::read_fixture_bytes;
use counterfactual_transport_adapter as adapter;
use counterfactual_transport_cases::{Case, ExpectedClass, all_cases};

const LEGACY_GOLDEN: &str = "counterfactual_transport_v1.bin";
const CURRENT_GOLDEN: &str = "counterfactual_transport_v2.bin";
const CASE: &str = "nonlinear_mediation_covariate_shift";
const TARGET: &str = "Y_{x0,M_{x1}}";

fn fixture_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("tests/fixtures")
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn case() -> Case {
    all_cases().into_iter().find(|c| c.name == CASE).expect("fixture exists")
}

fn prepared(case: &Case) -> PreparedCounterfactualTransport {
    let target = case.targets.iter().find(|t| t.label == TARGET).expect("target exists");
    assert_eq!(target.class, ExpectedClass::Identified);
    let problem = adapter::problem(case);
    let adapted = adapter::catalog(case);
    let sources = adapter::sources(case, &adapter::evidence_controllable(case));
    let query = adapter::query(case, &target.query, sources);
    let laws = adapter::laws(case, &adapted);
    let options = CounterfactualTransportOptions {
        variable_names: case.graph.observed.iter().map(|n| (*n).to_owned()).collect(),
        ..Default::default()
    };
    match prepare_counterfactual_transport(
        &problem,
        &query,
        &adapted.catalog,
        Some(laws),
        &options,
        &ctx(),
    )
    .expect("prepares")
    {
        CounterfactualTransportPreparation::Identified(prepared) => *prepared,
        other @ CounterfactualTransportPreparation::ProvenNonTransportable(_) => {
            panic!("expected a derivation, got {other:?}")
        }
    }
}

/// The saved-study container around a wire edited after it was sealed, under the wire's own
/// identity, so the consumer's own checks do the refusing.
fn resealed(wire: &Wire) -> Vec<u8> {
    antecedent_io_core::compiled_study::export_family_artifact(
        "counterfactual_transport",
        &[&wire.premises_digest, &wire.data_digest],
        antecedent_io::to_cbor(wire).expect("encode"),
    )
    .expect("container")
}

fn consume(
    bytes: &[u8],
    expected: &CounterfactualTransportExpectedIdentity,
) -> Result<ConsumedCounterfactualTransport, E> {
    consume_counterfactual_transport_with_limits(bytes, expected, Limits::default(), &ctx())
}

#[test]
#[ignore = "writes the v2 fixture; run with `-- --ignored write_`"]
fn write_counterfactual_transport_v2_golden() {
    let case = case();
    let prepared = prepared(&case);
    let result = prepared.estimate(&ctx()).expect("estimates");
    let dir = fixture_dir();
    std::fs::create_dir_all(&dir).expect("create the fixture directory");
    std::fs::write(dir.join(CURRENT_GOLDEN), result.export_artifact().expect("export"))
        .expect("write the golden");
}

#[test]
fn the_legacy_golden_is_refused_and_v2_is_replayed_and_gated() {
    let bytes = read_fixture_bytes(
        &fixture_dir(),
        LEGACY_GOLDEN,
        "the historical v1 compatibility fixture must be retained unchanged",
    );
    let none = CounterfactualTransportExpectedIdentity::default();
    // The historical bytes are no saved-study container: an earlier save refuses as the
    // retired format and is never replayed.
    let refused = consume(&bytes, &none).unwrap_err();
    assert!(
        matches!(&refused, E::Decode(m) if m.contains(antecedent_core::reason_details::compiled_study::RETIRED_FORMAT)),
        "{refused:?}"
    );
    if !cfg!(feature = "development")
        && !antecedent_io_core::unit_support::capability_status(
            "design_based.counterfactual_transport_evaluation",
        )
        .is_some_and(|(admitted, _)| admitted)
    {
        return;
    }
    let case = case();
    let fresh_prepared = prepared(&case);
    let fresh = fresh_prepared.estimate(&ctx()).expect("estimates");
    let identity = fresh.identity().expect("identity");
    let truth = case
        .targets
        .iter()
        .find(|t| t.label == TARGET)
        .and_then(|t| t.expected_value)
        .expect("an identified target is defined");

    let current_bytes = fresh.export_artifact().expect("current artifact exports");
    let consumed = consume(&current_bytes, &identity)
        .expect("a fresh consumer re-decides and re-evaluates the v2 artifact");
    let ConsumedCounterfactualTransportOutcome::Identified(identified) = &consumed.outcome else {
        panic!("expected an identified artifact");
    };
    assert!((identified.point.probability - truth).abs() <= 1e-12);
    assert_eq!(consumed.wire.version, COUNTERFACTUAL_TRANSPORT_ARTIFACT_VERSION);

    // A newer version is refused before the payload is read.
    let mut newer: Wire = consumed.wire.clone();
    newer.version = COUNTERFACTUAL_TRANSPORT_ARTIFACT_VERSION + 1;
    let error = consume(&resealed(&newer), &none).unwrap_err();
    assert_eq!(error, E::UnsupportedVersion { version: 3 });
    // A v2 envelope cannot claim the legacy receipt semantics, nor can it
    // claim an unknown required feature.
    let mut feature = consumed.wire;
    feature.required_features = vec!["counterfactual_transport_v1".into()];
    let error = consume(&resealed(&feature), &none).unwrap_err();
    assert_eq!(error, E::UnsupportedSemantics("required_features"));
    feature.required_features = vec!["counterfactual_transport_v3".into()];
    let error = consume(&resealed(&feature), &none).unwrap_err();
    assert_eq!(error, E::UnsupportedSemantics("required_features"));
}
