//! Composed-uncertainty readings through the facade: the spread of a composed
//! quantity, the composed interval check, exceedance decisions and the spread
//! of a transported claim.
//!
//! Oracles are enumerated finite laws and closed forms computed here.
//!
//! * Ten rows `(x, y)`: `(0,0)` x1, `(0,2)` x4, `(1,0)` x3, `(1,2)` x2.
//!   `E[X] = 0.5`, `E[Y] = 1.2`, population `Var X = 0.25`, `Var Y = 0.96`,
//!   `E[XY] = 0.4`, `Cov = -0.2`, `Var(X - Y) = 1.61`. The rows of
//!   `g = x y` are two 2s and eight 0s: mean `0.4`, sample variance
//!   `6.4 / 9`, standard error of the mean `4 / 15`, `P(g > 1) = 0.2`.
//! * A mixture of `[0, 1, 2, 3]` (weight 0.4) and `[0, 0, 0, 2]` (weight 0.6)
//!   has `P(X > 1.5) = 0.4 * 0.5 + 0.6 * 0.25 = 0.35` with standard error
//!   `sqrt(0.16 * 0.25 / 4 + 0.36 * 0.1875 / 4)`.
//! * Transported pieces `s = [1, 2, 3, 4]`, `t = [2, 1, 4, 3]`,
//!   `f = [0, 0, 1, 2]` sum row-wise to `[3, 3, 8, 9]`: mean `5.75` and
//!   population variance `(2 * 2.75^2 + 2.25^2 + 3.25^2) / 4 = 7.6875`.

use antecedent::analysis::joint_law_propagation::{
    LinearDependence, MomentInput, PropagationDraws, propagate_aligned_linear_spread,
    propagate_linear_moments_spread, propagate_transported_spread_aligned,
};
use antecedent_contract::{InputRole, PropagationOperation};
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

fn pieces() -> [Vec<f64>; 3] {
    [vec![1.0, 2.0, 3.0, 4.0], vec![2.0, 1.0, 4.0, 3.0], vec![0.0, 0.0, 1.0, 2.0]]
}

fn piece_draws(snapshot: &str) -> [PropagationDraws; 3] {
    let [s, t, f] = pieces();
    let joint = artifact(snapshot, DrawAlignment::Joint, &[&s, &t, &f]);
    [
        PropagationDraws::from_artifact_column("source", &joint, 0).expect("s"),
        PropagationDraws::from_artifact_column("target", &joint, 1).expect("t"),
        PropagationDraws::from_artifact_column("functional", &joint, 2).expect("f"),
    ]
}

// ------------------------------------------------------------------ spread

#[test]
fn a_linear_moments_spread_agrees_with_the_aligned_rows() {
    antecedent::evidence_unit!("capability", "joint_law.composed_spread_linear");
    let inputs = [
        MomentInput {
            id: "x".into(),
            evidence_id: "snap-enum".into(),
            role: InputRole::Estimate,
            mean: 0.5,
        },
        MomentInput {
            id: "y".into(),
            evidence_id: "snap-enum".into(),
            role: InputRole::Estimate,
            mean: 1.2,
        },
    ];
    let claim = propagate_linear_moments_spread(
        PropagationOperation::Contrast,
        &inputs,
        &[1.0, -1.0],
        &[0.25, -0.2, -0.2, 0.96],
        &LinearDependence::Covariance { id: "enumeration".into() },
        &ctx(),
    )
    .expect("spread");
    assert_eq!(claim.label(), "uncalibrated_spread");
    assert_eq!(claim.route(), "linear_moments");
    assert!((claim.value("variance").expect("variance") - 1.61).abs() < 1e-12);
}

// ------------------------------------------------------------------ interval

fn contrast_claim() -> antecedent::analysis::joint_law_propagation::PropagationClaim {
    let (x, y) = pair("snap-enum", 1);
    propagate_aligned_linear_spread(PropagationOperation::Contrast, (1.0, -1.0), &x, &y, &ctx())
        .expect("spread")
}

#[test]
fn a_composed_interval_is_reported_with_its_calibration_at_its_coordinate() {
    antecedent::evidence_unit!("capability", "joint_law.composed_interval_check");
    let claim = contrast_claim();
    let coordinate = claim.coordinate_id().expect("coordinate");
    assert_eq!(coordinate, "contrast|aligned_joint_law|estimate,estimate");
    // The caller supplies no record: the registry decides. The key is the claim's own
    // coordinate, construction and declared evidence size, so a caller cannot name a record.
    let basis = claim.composed_interval_basis("normal_approximation", 200).expect("key");
    assert_eq!(&*basis.functional, coordinate.as_str());
    assert_eq!(&*basis.interval_method, "normal_approximation");
    assert_eq!(&*basis.estimator, "joint_law.aligned_joint_law");
    assert_eq!(basis.row_count, 200);

    // The normal approximation of a linear contrast of aligned draws is built from the
    // claim's mean -0.7 and variance 1.61 (independent closed form): z(0.975) = 1.959964.
    let support = claim.check_composed_interval("normal_approximation", 200).expect("interval");
    assert!((support.nominal_level() - 0.95).abs() < 1e-12);
    let half = 1.959_963_984_540_054 * 1.61_f64.sqrt();
    let (lower, upper) = support.bounds().expect("bounds");
    assert!((lower - (-0.7 - half)).abs() < 1e-6, "lower {lower}");
    assert!((upper - (-0.7 + half)).abs() < 1e-6, "upper {upper}");

    // Below the measured size the interval is still reported; a construction without draws
    // in the claim reports no bounds.
    let small = claim.check_composed_interval("normal_approximation", 100).expect("small");
    assert!(small.bounds().is_some());
    let other = claim
        .check_composed_interval("aligned_draw_equal_tail_exchangeable_rank", 200)
        .expect("construction");
    assert!(other.bounds().is_none());
    let error = claim.check_composed_interval("normal_approximation", 0).expect_err("rows");
    assert_eq!(error.code(), "invalid_argument");

    // An interval of the whole composition without a named construction is refused.
    let refusal = claim.interval().expect_err("unqualified");
    assert_eq!(refusal.code(), "uncertainty_representation_insufficient");
    assert_eq!(
        refusal.details(),
        vec![antecedent_core::reason_details::joint_law_propagation::NO_INTERVAL_CONSTRUCTION]
    );
}

// ---------------------------------------------------------------- exceedance

// -------------------------------------------------------------- transported

/// A transported claim composed from its three pieces equals the moments that
/// `assurance/verification/conformance/composition/transported_composition/reference.py` derives in exact rational
/// arithmetic: `c . m` and `c' Sigma c` under a supplied covariance (every cross term kept), the
/// population moments of the aligned row combinations under one joint law, and no value at
/// all when the pieces are declared independent or their dependence is unknown.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the pinned reference, each propagation and its exact comparisons for the transported composition"
)]
fn a_transported_composition_equals_the_independent_moment_truth() {
    antecedent::evidence_unit!("capability", "joint_law.transported_composition");
    use antecedent::analysis::joint_law_propagation::propagate;
    use antecedent_contract::{
        InputAlignment, PropagationDependence, PropagationInput, PropagationRequest,
        RequestedReading,
    };
    use antecedent_io::joint_law_propagation_artifact::{PropagationRequestWire, float_bits};

    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/composition/transported_composition/expected.json"
    ))
    .unwrap();
    let relative = pin["tolerance"]["relative"].as_f64().unwrap();
    let close = |actual: f64, expected: f64| {
        (actual - expected).abs() <= relative * 1.0_f64.max(actual.abs()).max(expected.abs())
    };
    let numbers = |value: &serde_json::Value| -> Vec<f64> {
        value.as_array().unwrap().iter().map(|v| v.as_str().unwrap().parse().unwrap()).collect()
    };

    // Under a supplied covariance of the three pieces.
    let case = &pin["covariance_route"];
    let (coefficients, means, covariance) =
        (numbers(&case["coefficients"]), numbers(&case["means"]), numbers(&case["covariance"]));
    let declared = |dependence: PropagationDependence| PropagationRequest {
        operation: PropagationOperation::TransportedComposition,
        inputs: [
            InputRole::SourceSampling,
            InputRole::TargetSampling,
            InputRole::TransportFunctional,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, role)| PropagationInput {
            id: format!("piece{i}"),
            evidence_id: "shared-source-evidence".into(),
            role,
            alignment: InputAlignment::MomentsOnly,
        })
        .collect(),
        dependence,
        reading: RequestedReading::Point,
    };
    let wire = PropagationRequestWire::LinearCombination {
        coefficients: float_bits(&coefficients),
        means: float_bits(&means),
        covariance: float_bits(&covariance),
    };
    let claim = propagate(
        &declared(PropagationDependence::Covariance { id: "shared-source-evidence".into() }),
        wire.clone(),
        &ctx(),
    )
    .expect("a covariance supports the composition");
    assert!(close(claim.value("mean").expect("mean"), case["expected"]["mean"].as_f64().unwrap()));
    assert!(close(
        claim.value("variance").expect("variance"),
        case["expected"]["variance"].as_f64().unwrap()
    ));

    // Independence and unknown dependence are never assumed.
    let refused: Vec<&str> = pin["refused_without_dependence"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(refused, ["unknown", "declared_independent"]);
    for name in refused {
        let dependence = match name {
            "unknown" => PropagationDependence::Unknown,
            _ => PropagationDependence::DeclaredIndependent,
        };
        let error =
            propagate(&declared(dependence), wire.clone(), &ctx()).expect_err("no dependence");
        assert_eq!(error.code(), "joint_law_required");
        assert_eq!(
            error.details(),
            vec![
                antecedent_core::reason_details::joint_law_propagation::TRANSPORTED_DEPENDENCE_REQUIRED
            ]
        );
    }

    // Under the aligned draws of one joint law.
    let case = &pin["aligned_route"];
    let columns: Vec<Vec<f64>> =
        case["pieces"].as_array().unwrap().iter().map(|c| numbers(c)).collect();
    let joint = artifact(
        "snap-pinned-pieces",
        DrawAlignment::Joint,
        &[&columns[0], &columns[1], &columns[2]],
    );
    let source = PropagationDraws::from_artifact_column("source", &joint, 0).expect("s");
    let target = PropagationDraws::from_artifact_column("target", &joint, 1).expect("t");
    let functional = PropagationDraws::from_artifact_column("functional", &joint, 2).expect("f");
    let weights = numbers(&case["coefficients"]);
    let claim = propagate_transported_spread_aligned(
        &source,
        &target,
        &functional,
        [weights[0], weights[1], weights[2]],
        &ctx(),
    )
    .expect("aligned pieces");
    assert!(close(claim.value("mean").expect("mean"), case["expected"]["mean"].as_f64().unwrap()));
    assert!(close(
        claim.value("variance").expect("variance"),
        case["expected"]["variance"].as_f64().unwrap()
    ));
}

#[test]
fn a_transported_spread_from_aligned_pieces_matches_the_row_sums() {
    antecedent::evidence_unit!("capability", "joint_law.composed_spread_transported");
    let [s, t, f] = piece_draws("snap-pieces");
    let claim =
        propagate_transported_spread_aligned(&s, &t, &f, [1.0, 1.0, 1.0], &ctx()).expect("spread");
    assert_eq!(claim.label(), "uncalibrated_spread");
    assert!((claim.value("mean").expect("mean") - 5.75).abs() < 1e-12);
    assert!((claim.value("variance").expect("variance") - 7.6875).abs() < 1e-12);

    // A piece from another joint law is not paired with the others.
    let [_, other_t, _] = piece_draws("snap-other-pieces");
    let error = propagate_transported_spread_aligned(&s, &other_t, &f, [1.0, 1.0, 1.0], &ctx())
        .expect_err("alignment");
    assert_eq!(error.code(), "joint_law_required");
    assert_eq!(
        error.details(),
        vec![antecedent_core::reason_details::joint_law_propagation::ALIGNMENT_MISMATCH]
    );

    // Independently sampled pieces are never paired by index.
    let [a, b, c] = pieces();
    let marginals = artifact("snap-marginals", DrawAlignment::IndependentMarginals, &[&a, &b, &c]);
    let ms = PropagationDraws::from_artifact_column("source", &marginals, 0).expect("s");
    let mt = PropagationDraws::from_artifact_column("target", &marginals, 1).expect("t");
    let mf = PropagationDraws::from_artifact_column("functional", &marginals, 2).expect("f");
    let error = propagate_transported_spread_aligned(&ms, &mt, &mf, [1.0, 1.0, 1.0], &ctx())
        .expect_err("index pairing");
    assert_eq!(
        error.details(),
        vec![antecedent_core::reason_details::joint_law_propagation::INDEX_PAIRING_REFUSED]
    );
}
