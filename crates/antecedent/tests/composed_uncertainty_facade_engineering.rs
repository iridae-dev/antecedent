//! Engineering tests of the surface `composed_uncertainty_facade.rs` covers. `composed_uncertainty_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent::analysis::joint_law_propagation::{
    PropagationDraws, propagate_aligned_linear_spread,
};
use antecedent_contract::PropagationOperation;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// A distribution artifact whose columns are `columns` (all equally long).
fn artifact(snapshot: &str, alignment: DrawAlignment, columns: &[&[f64]]) -> DistributionArtifact {
    let names = ["a", "b", "c"];
    let quantities: Vec<ScientificQuantity> =
        (0..columns.len()).map(|i| quantity(names[i])).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &quantities,
        alignment,
        DistributionProvenance {
            source_id: format!("study-{snapshot}"),
            provider_id: "engine".into(),
            rng_id: format!("splitmix-{snapshot}"),
            snapshot_id: snapshot.into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .expect("identity");
    let rows = columns[0].len();
    let mut draws = Vec::with_capacity(rows * columns.len());
    for row in 0..rows {
        for column in columns {
            draws.push(column[row]);
        }
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, columns.len()],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::NativeSupported,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .expect("artifact")
}

fn enumerated(scale: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for (xv, yv, count) in [(0.0, 0.0, 1), (0.0, 2.0, 4), (1.0, 0.0, 3), (1.0, 2.0, 2)] {
        for _ in 0..count * scale {
            x.push(xv);
            y.push(yv);
        }
    }
    (x, y)
}

fn pair(snapshot: &str, scale: usize) -> (PropagationDraws, PropagationDraws) {
    let (x, y) = enumerated(scale);
    let joint = artifact(snapshot, DrawAlignment::Joint, &[&x, &y]);
    (
        PropagationDraws::from_artifact_column("x", &joint, 0).expect("x"),
        PropagationDraws::from_artifact_column("y", &joint, 1).expect("y"),
    )
}

// ------------------------------------------------------------------ interval

fn contrast_claim() -> antecedent::analysis::joint_law_propagation::PropagationClaim {
    let (x, y) = pair("snap-enum", 1);
    propagate_aligned_linear_spread(PropagationOperation::Contrast, (1.0, -1.0), &x, &y, &ctx())
        .expect("spread")
}

/// The calibration annotation of a composed interval: its label, the record resolved under
/// the composed coordinate and the status below the measured size.
#[test]
#[allow(deprecated)] // covers the deprecated calibration slot, kept until 4.0
fn a_composed_interval_carries_its_calibration_annotation() {
    let claim = contrast_claim();
    let support = claim.check_composed_interval("normal_approximation", 200).expect("interval");
    assert_eq!(support.label(), "measured_interval");
    // Calibration annotates: a record under the composed coordinate resolves, else the
    // interval is reported with the status that names why not.
    if let Some(id) = support.record_id() {
        assert!(id.starts_with("cov.composed_quantity."));
    }
    // Below the measured size the interval is still reported, annotated as not calibrated
    // there.
    let small = claim.check_composed_interval("normal_approximation", 100).expect("small");
    assert_ne!(
        small.calibration().status,
        antecedent_io::contract_section::CalibrationStatus::Calibrated
    );
}
