//! Engineering tests of the surface `typed_transported_mechanism_facade.rs` covers. `typed_transported_mechanism_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "These fixtures retain behavioral coverage of the public compatibility entry points."
)]

use std::collections::BTreeMap;

use antecedent::analysis::mechanism_composition::MechanismCompositionRefusal;
use antecedent::analysis::typed_transported_mechanism::{
    DETAIL_INVARIANCE_CONTRADICTED, DETAIL_SHIFTED_WITHOUT_TARGET_EVIDENCE,
    DETAIL_TYPED_IDENTITY_MISMATCH, FittedMechanism, MeanSpec, MechanismSpec, ParameterDependence,
    ResponseFamily, TypedTransportRequest, transport_typed_mechanisms, verify_typed_transport,
};
use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_model::compose::{
    MechanismContext, MechanismOrigin, MechanismProvenance, SelectionDiagramDeclaration,
    SelectionNodeDeclaration,
};
use antecedent_model::typed_mechanism_transport::{
    fit_mechanism, refit_in_target, transport_typed,
};

type Columns = BTreeMap<String, Vec<f64>>;

fn normal(rng: &mut CausalRng) -> f64 {
    let u1 = rng.next_f64().max(1e-300);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn poisson(lambda: f64, rng: &mut CausalRng) -> f64 {
    let limit = (-lambda).exp();
    let mut p = 1.0;
    let mut k = 0.0;
    loop {
        p *= rng.next_f64();
        if p <= limit {
            return k;
        }
        k += 1.0;
    }
}

fn population(shifted: bool, n: usize, seed: u64) -> Columns {
    let mut rng = CausalRng::from_seed(seed);
    let x: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let counts: Vec<f64> = x
        .iter()
        .map(|v| {
            let eta = if shifted { 0.5 + 0.2 * v + 0.25 * v * v } else { 0.2 + 0.3 * v };
            poisson(eta.exp(), &mut rng)
        })
        .collect();
    let mut cols = Columns::new();
    cols.insert("x".into(), x);
    cols.insert("n".into(), counts);
    cols
}

fn context(population: &str) -> MechanismContext {
    MechanismContext { population: population.into(), regime: "observational".into() }
}

fn provenance(population: &str, variable: &str) -> MechanismProvenance {
    MechanismProvenance {
        origin: MechanismOrigin::Fitted,
        artifact_id: format!("fit:{population}:{variable}"),
        evidence_id: format!("evidence:{population}"),
    }
}

fn spec(variable: &str) -> MechanismSpec {
    if variable == "x" {
        MechanismSpec {
            variable: "x".into(),
            parents: vec![],
            mean: MeanSpec::Polynomial { degree: 1, interactions: false },
            family: ResponseFamily::Gaussian,
        }
    } else {
        MechanismSpec {
            variable: "n".into(),
            parents: vec!["x".into()],
            mean: MeanSpec::Polynomial { degree: 2, interactions: false },
            family: ResponseFamily::Poisson,
        }
    }
}

struct Fits {
    source_x: FittedMechanism,
    source_n: FittedMechanism,
    target_x: FittedMechanism,
    target_n: FittedMechanism,
}

fn fits() -> Fits {
    let source = population(false, 5000, 21);
    let target = population(true, 5000, 22);
    let source_x =
        fit_mechanism(&spec("x"), &source, context("source"), provenance("source", "x"), None)
            .unwrap();
    let source_n =
        fit_mechanism(&spec("n"), &source, context("source"), provenance("source", "n"), None)
            .unwrap();
    let target_x =
        refit_in_target(&source_x, &target, context("target"), provenance("target", "x")).unwrap();
    let target_n =
        refit_in_target(&source_n, &target, context("target"), provenance("target", "n")).unwrap();
    Fits { source_x, source_n, target_x, target_n }
}

fn request(f: &Fits, shifted: &[&str], targets: Vec<FittedMechanism>) -> TypedTransportRequest {
    TypedTransportRequest {
        target: context("target"),
        diagram: SelectionDiagramDeclaration {
            source_population: "source".into(),
            target_population: "target".into(),
            selection_nodes: vec![SelectionNodeDeclaration {
                name: "S".into(),
                points_into: shifted.iter().map(|s| (*s).to_owned()).collect(),
            }],
        },
        source_mechanisms: vec![f.source_x.clone(), f.source_n.clone()],
        target_mechanisms: targets,
        invariances: vec![],
        dependence: ParameterDependence::IndependentByDesign {
            justification: "disjoint independently generated samples".into(),
        },
        invariance_level: 0.01,
    }
}

#[test]
fn a_shifted_mechanism_without_target_evidence_is_refused() {
    let f = fits();
    let ctx = ExecutionContext::for_tests(1);
    let refusal: MechanismCompositionRefusal =
        transport_typed_mechanisms(&request(&f, &["n"], vec![f.target_x.clone()]), &ctx)
            .unwrap_err();
    if refusal.code() == "not_supported" && !cfg!(feature = "development") {
        return;
    }
    assert_eq!(refusal.code(), "transport_missing_evidence");
    assert_eq!(refusal.details(), vec![DETAIL_SHIFTED_WITHOUT_TARGET_EVIDENCE]);
}

#[test]
fn a_wrongly_declared_invariance_is_flagged_by_target_data() {
    let f = fits();
    let ctx = ExecutionContext::for_tests(1);
    // The count mechanism shifted, but the diagram declares no selection node into it.
    let refusal =
        transport_typed_mechanisms(&request(&f, &[], vec![f.target_n.clone()]), &ctx).unwrap_err();
    if refusal.code() == "not_supported" && !cfg!(feature = "development") {
        return;
    }
    assert_eq!(refusal.code(), "quantity_semantics_mismatch");
    assert_eq!(refusal.details(), vec![DETAIL_INVARIANCE_CONTRADICTED]);
}

#[test]
fn the_identity_is_verified_only_against_what_it_re_derives() {
    let f = fits();
    let ctx = ExecutionContext::for_tests(1);
    let req = request(&f, &["n"], vec![f.target_x.clone(), f.target_n.clone()]);
    let identity = transport_typed(&req).unwrap().identity_hex();
    assert!(verify_typed_transport(&req, &identity, &ctx).is_ok());
    let refusal = verify_typed_transport(&req, &"0".repeat(64), &ctx).unwrap_err();
    assert_eq!(refusal.details(), vec![DETAIL_TYPED_IDENTITY_MISMATCH]);
}

#[test]
fn replay_binds_passing_consistency_evidence_and_its_diagnostic() {
    let f = fits();
    let ctx = ExecutionContext::for_tests(1);
    let retained = request(&f, &["n"], vec![f.target_x.clone(), f.target_n.clone()]);
    let baseline = transport_typed(&retained).unwrap();
    let identity = baseline.identity_hex();
    let check = baseline.dispositions()[1].consistency.unwrap();
    assert!(!check.rejected);
    let replayed = verify_typed_transport(&retained, &identity, &ctx).unwrap();
    assert_eq!(replayed.dispositions()[1].consistency, Some(check));
    let standing = replayed.claim_standing();
    assert_eq!(
        standing.trust,
        antecedent_contract::composition_verification::TrustStanding::NotApplicable
    );
    assert_eq!(
        standing.calibration,
        antecedent_contract::composition_verification::CalibrationDeclaration::PointOnly
    );
    assert!(matches!(
        &standing.support,
        antecedent_contract::composition_verification::SupportStanding::Unsupported { coordinates }
            if coordinates == &["structural.typed_mechanism_transport"]
    ));
    assert_eq!(replayed.composition_node("replayed").support, standing.support);

    let target = population(true, 5000, 22);
    let mut relabelled_provenance = provenance("target", "x");
    relabelled_provenance.evidence_id = "other-target-evidence".into();
    let relabelled =
        refit_in_target(&f.source_x, &target, context("target"), relabelled_provenance).unwrap();
    let mut shifted_target = target;
    for value in shifted_target.get_mut("x").unwrap() {
        *value += 0.01;
    }
    let slightly_shifted =
        refit_in_target(&f.source_x, &shifted_target, context("target"), provenance("target", "x"))
            .unwrap();
    let variants = [
        (vec![f.target_n.clone()], "removed"),
        (vec![relabelled, f.target_n.clone()], "relabelled"),
        (vec![slightly_shifted, f.target_n.clone()], "changed"),
    ];
    for (target_mechanisms, variant) in variants {
        let mutation = TypedTransportRequest { target_mechanisms, ..retained.clone() };
        let changed = transport_typed(&mutation).unwrap();
        let changed_check = changed.dispositions()[1].consistency;
        match variant {
            "removed" => assert!(changed_check.is_none()),
            "relabelled" => assert_eq!(changed_check, Some(check)),
            _ => {
                let changed_check = changed_check.unwrap();
                assert!(!changed_check.rejected);
                assert_ne!(changed_check.statistic.to_bits(), check.statistic.to_bits());
            }
        }
        let error = verify_typed_transport(&mutation, &identity, &ctx).unwrap_err();
        assert_eq!(error.details(), vec![DETAIL_TYPED_IDENTITY_MISMATCH], "{variant}");
    }
}
