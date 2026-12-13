//! Exact hand-value assays for structural and temporal routes that publish a product.
//!
//! Each test runs one compiled route through its real entry on a small fixed fixture and
//! compares every published value with a value derived here from a closed form, an
//! enumeration or a planted construction, without the library path:
//!
//! * the assessed bridge's robust utility bounds are the mapped-draw mean shifted by the widest
//!   Bonferroni Wald band of two hand-fitted trial lines;
//! * the native cohort fit and its compact refit equal a hand-solved OLS with the HC3
//!   sandwich on a balanced design with a planted effect;
//! * the declared scenario covariance is the multinomial covariance of two linear scores over
//!   six shared rows, enumerated exactly;
//! * the dependent and joint measured observations are Bayes' rule over the declared error law;
//! * the fitted-model arrow strengths and nested counterfactual follow the hand-fitted linear
//!   mechanisms and the per-row abduction;
//! * the joint mechanism sensitivity range is the extremal vertex of the contaminated law;
//! * the scenario envelope points are the enumerated truths of each scenario's own latent SCM;
//! * the general temporal counterfactual reproduces the two-slice abduction by hand.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "closed-form algebra uses short symbols; each fixture keeps its setup together"
)]

#[path = "../../antecedent-estimate/tests/common/admg_conditional_scm.rs"]
mod admg_conditional_scm;
mod common;

use std::sync::Arc;

use admg_conditional_scm::{Scm, query as scenario_query, request as scenario_request};
use antecedent::analysis::bridge_transport_premise_assessment::BridgeTransportPremiseAssessmentRequest;
use antecedent::analysis::cohort_decision::{CohortDecisionSource, CohortExpectation};
use antecedent::analysis::model_operation::ModelOperationAnswer;
use antecedent::analysis::observation_query::{
    DependentMeasuredObservationRequest, DependentMeasurementWire, JointMeasuredObservationRequest,
};
use antecedent::analysis::temporal_counterfactual::{
    GeneralFactualUnitWire, GeneralFitWire, GeneralMechanismWire, GeneralTemporalRequestWire,
    GeneralWorldWire,
};
use antecedent::planner::PlanRoute;
use antecedent::{
    DependenceInput, InferenceMode, MechanismCompositionRequest, MechanismInput, MechanismSource,
    PreparedMechanismComposition, PreparedTransportScenarios, RefuteSuite, Study, StudyBuilder,
};
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, QuantityClass, SourceMappingDependence, TransportabilityPremise, TrialEffectPair,
    TrialLevelValidation, ValueKind,
};
use antecedent_contract::{
    MeasuredIndicator, MechanismDeclaration, MechanismOriginKind, ObservedSlot, QuantityRole,
    ScientificQuantity, SlotProvenance, SlotValue,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_core::{
    ArrowStrengthsTarget, CausalQuery, DependenceGroup, DistributionAvailability, Environment,
    EvidenceCatalog, EvidenceKind, EvidenceRegime, ExecutionContext, Intervention,
    InterventionAssignment, ModelOperation, NestedCounterfactualTarget, RegimeBinding, RegimeId,
    RegimeKind, SamplingDesign, SearchLimits, SimulateQuery, SimulationTarget, Value,
    VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_estimate::cohort_linear_effect::FIT_PROCEDURE_ID;
use antecedent_estimate::scenario_covariance::ScenarioCovariance;
use antecedent_estimate::transport_scenarios::ScenarioSetReport;
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    LawTolerance,
};
use antecedent_graph::{Admg, Dag, DenseNodeId, SelectionDiagram};
use antecedent_identify::sid::scenarios::{
    ScenarioCoordinate, TransportScenario, TransportScenarioSet,
};
use antecedent_identify::{
    BoundZTransportFunctional, SidLimits, ZTransportQuery, ZTransportResult,
    bind_z_transport_catalog, identify_z_transport,
};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_io::scenario_covariance_artifact::{
    CovarianceMethodWire, CovarianceScenarioWire, CovarianceSpec, FunctionalWire, RowTableWire,
    ScoreTermWire,
};
use antecedent_model::compose::{Domain, TabularRow};
use antecedent_stats::normal_ppf;
use antecedent_validate::{JointDeviationSpec, JointFactor, JointFactorBound};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

/// Compare `got` with `want` within `tol` and score the comparison as one exact fixture whose
/// record is the one `record` names.
#[allow(clippy::too_many_arguments, reason = "one score names everything the record keys on")]
fn score_exact(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &'static str,
    record: &str,
    rows: u64,
    got: &[f64],
    want: &[f64],
    tol: f64,
) {
    assert_eq!(got.len(), want.len(), "{test}: scored width");
    let matched = got.iter().zip(want).all(|(a, b)| (a - b).abs() <= tol);
    assert!(matched, "{test}: {got:?} vs {want:?}");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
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
        },
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(got, matched);
    assert_eq!(tally.record_id().as_deref(), Some(record));
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

// ----------------------------------------------------------------------------------------------
// Hand linear algebra shared by the cohort fit and the fitted-model assays.
// ----------------------------------------------------------------------------------------------

fn invert(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut m: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row = a[i].clone();
            row.extend((0..n).map(|j| f64::from(u8::from(i == j))));
            row
        })
        .collect();
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs())).unwrap();
        m.swap(col, pivot);
        let scale = m[col][col];
        for entry in &mut m[col] {
            *entry /= scale;
        }
        for row in 0..n {
            if row != col {
                let factor = m[row][col];
                let pivot_row = m[col].clone();
                for (entry, p) in m[row].iter_mut().zip(&pivot_row) {
                    *entry -= factor * p;
                }
            }
        }
    }
    m.into_iter().map(|row| row[n..].to_vec()).collect()
}

/// Ordinary least squares by the normal equations: coefficients, the residuals, the leverages
/// and `(X'X)^-1`.
struct HandFit {
    beta: Vec<f64>,
    residuals: Vec<f64>,
    leverage: Vec<f64>,
    xtx_inverse: Vec<Vec<f64>>,
}

fn hand_fit(design: &[Vec<f64>], y: &[f64]) -> HandFit {
    let p = design[0].len();
    let mut xtx = vec![vec![0.0; p]; p];
    let mut xty = vec![0.0; p];
    for (row, &target) in design.iter().zip(y) {
        for i in 0..p {
            xty[i] += row[i] * target;
            for j in 0..p {
                xtx[i][j] += row[i] * row[j];
            }
        }
    }
    let xtx_inverse = invert(&xtx);
    let beta: Vec<f64> = (0..p).map(|i| (0..p).map(|j| xtx_inverse[i][j] * xty[j]).sum()).collect();
    let residuals = design
        .iter()
        .zip(y)
        .map(|(row, &target)| target - row.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>())
        .collect();
    let leverage = design
        .iter()
        .map(|row| {
            (0..p).map(|i| (0..p).map(|j| row[i] * xtx_inverse[i][j] * row[j]).sum::<f64>()).sum()
        })
        .collect();
    HandFit { beta, residuals, leverage, xtx_inverse }
}

/// OLS of `y` on an intercept and `cols`: the coefficients (intercept first) and the residual
/// sum of squares.
fn ols_with_intercept(cols: &[&[f64]], y: &[f64]) -> (Vec<f64>, f64) {
    let design: Vec<Vec<f64>> = (0..y.len())
        .map(|r| std::iter::once(1.0).chain(cols.iter().map(|c| c[r])).collect())
        .collect();
    let fit = hand_fit(&design, y);
    let rss = fit.residuals.iter().map(|e| e * e).sum();
    (fit.beta, rss)
}

// ----------------------------------------------------------------------------------------------
// structural.assessed_bridge_robust_decision
// ----------------------------------------------------------------------------------------------

const BRIDGE_ROWS: usize = 1024;
const SOURCE_TRIALS: usize = 64;
const TARGET_TRIALS: usize = 32;
const SOURCE_INTERCEPT: f64 = 0.44;
const SOURCE_NOISE: f64 = 0.30;
const TARGET_NOISE: f64 = 0.20;
const SHIFT: f64 = 0.20;
const SLOPE: f64 = 0.62;
const FIXED_UTILITY: f64 = 0.38;
const GRID: [f64; 3] = [-0.8, 0.0, 0.8];

fn bridge_quantity(variable: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "target-adults".into(),
        regime_id: "do(t=1)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn equally_spaced(index: usize, len: usize, radius: f64) -> f64 {
    radius * (2.0 * index as f64 / (len - 1) as f64 - 1.0)
}

fn fixed_noise(index: usize, len: usize, magnitude: f64) -> f64 {
    if index.min(len - 1 - index).is_multiple_of(2) { magnitude } else { -magnitude }
}

fn trial_pairs(len: usize, intercept: f64, noise: f64) -> Vec<(f64, f64)> {
    (0..len)
        .map(|i| {
            let x = equally_spaced(i, len, 1.0);
            (x, intercept + SLOPE * x + fixed_noise(i, len, noise))
        })
        .collect()
}

fn trial_validation(pairs: &[(f64, f64)]) -> TrialLevelValidation {
    TrialLevelValidation {
        trials: pairs
            .iter()
            .map(|&(surrogate_effect, terminal_effect)| TrialEffectPair {
                surrogate_effect,
                terminal_effect,
            })
            .collect(),
        min_trials: 5,
        min_r_squared: 0.0,
    }
}

/// Intercept, slope, residual sum of squares, mean and sum of squares of `x` of a trial line.
struct TrialLine {
    intercept: f64,
    slope: f64,
    rss: f64,
    mean_x: f64,
    sxx: f64,
    n: f64,
}

fn trial_line(pairs: &[(f64, f64)]) -> TrialLine {
    let n = pairs.len() as f64;
    let mx = pairs.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pairs.iter().map(|p| p.1).sum::<f64>() / n;
    let sxx = pairs.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
    let sxy = pairs.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>();
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let rss = pairs.iter().map(|p| (p.1 - intercept - slope * p.0).powi(2)).sum::<f64>();
    TrialLine { intercept, slope, rss, mean_x: mx, sxx, n }
}

impl TrialLine {
    fn at(&self, x: f64) -> f64 {
        self.intercept + self.slope * x
    }

    /// `s^2 (1/n + (x - mean)^2 / Sxx)` with `s^2 = rss / (n - 2)`.
    fn prediction_variance(&self, x: f64) -> f64 {
        self.rss / (self.n - 2.0) * (1.0 / self.n + (x - self.mean_x).powi(2) / self.sxx)
    }
}

fn transport_premise() -> TransportabilityPremise {
    TransportabilityPremise {
        id: "trial-surrogate-to-target".into(),
        statement: "source predictive innovation transfers to target adults".into(),
        established_in: BridgeScope {
            population_id: "source-trial-adults".into(),
            regime_id: "do(t=1)".into(),
        },
        applies_to: BridgeScope {
            population_id: "target-adults".into(),
            regime_id: "do(t=1)".into(),
        },
        evidence: Some("separate-source-and-target-validation".into()),
    }
}

fn source_law(surrogate: &ScientificQuantity) -> DistributionArtifact {
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity: DistributionIdentity::new(
                DistributionMeaningWire::PosteriorPredictive,
                std::slice::from_ref(surrogate),
                DrawAlignment::Joint,
                DistributionProvenance {
                    source_id: "independent-source-predictive-law".into(),
                    provider_id: "synthetic-surrogate-provider".into(),
                    rng_id: "fixed-symmetric-grid".into(),
                    snapshot_id: "bridge-decision-source".into(),
                    causal_contract_id: "trial-surrogate-effect".into(),
                },
            )
            .unwrap(),
            axes: ["draw".into(), "quantity".into()],
            shape: [BRIDGE_ROWS, 1],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        (0..BRIDGE_ROWS).map(|i| equally_spaced(i, BRIDGE_ROWS, 0.55)).collect(),
    )
    .unwrap()
}

#[doc = "antecedent-measurement-group 2561 once"]
#[doc = "antecedent-measurement-assay capability:structural.assessed_bridge_robust_decision transport.bridge_decision.robust.values.1 cov.assessed_robust_bounds.not_applicable.frequentist.none.l95.assessed_robust_bounds_follow_the_hand_discrepancy_band.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn assessed_robust_bounds_follow_the_hand_discrepancy_band() {
    antecedent::evidence_unit!("capability", "structural.assessed_bridge_robust_decision");
    let premise = transport_premise();
    let source_pairs = trial_pairs(SOURCE_TRIALS, SOURCE_INTERCEPT, SOURCE_NOISE);
    let target_pairs = trial_pairs(TARGET_TRIALS, SOURCE_INTERCEPT + SHIFT, TARGET_NOISE);
    let source = trial_validation(&source_pairs);
    let target = trial_validation(&target_pairs);
    let assessment =
        antecedent::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(BridgeTransportPremiseAssessmentRequest {
            premise: premise.clone(),
            source: source.clone(),
            target,
            source_trial_ids: (0..SOURCE_TRIALS).map(|i| format!("source-{i}")).collect(),
            target_trial_ids: (0..TARGET_TRIALS).map(|i| format!("target-{i}")).collect(),
            surrogate_grid: GRID.to_vec(),
            equivalence_margin: 0.55,
        })
        .unwrap();
    let surrogate = bridge_quantity("trial:surrogate", "mmol/l");
    let terminal = bridge_quantity("trial:terminal", "log_hazard");
    let decision = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "terminal".into(),
                kind: ActionKind::External,
                inputs: vec![terminal.clone()],
                utility: UtilityExpr::Input(0),
            },
            DecisionAction {
                id: "fixed".into(),
                kind: ActionKind::External,
                inputs: vec![terminal.clone()],
                utility: UtilityExpr::sum(
                    UtilityExpr::Const(FIXED_UTILITY),
                    UtilityExpr::product(UtilityExpr::Const(0.0), UtilityExpr::Input(0)),
                ),
            },
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "target-adults".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let robust_contract = DecisionContract {
        criterion: DecisionCriterion::MaximinOverStructures,
        ..decision.clone()
    };
    let bridge =
        antecedent::analysis::bridge_transport_decision::CompiledBridgeTransportDecision::compile(
            BridgeContract {
                kind: BridgeKind::SurrogateTerminalOutcome,
                source: BridgeEndpoint {
                    quantity: surrogate.clone(),
                    class: QuantityClass::SurrogateEndpoint,
                },
                target: BridgeEndpoint {
                    quantity: terminal.clone(),
                    class: QuantityClass::TerminalOutcome,
                },
                source_value: ValueKind::PredictiveLaw,
                target_value: ValueKind::PredictiveLaw,
                evidence_scope: premise.established_in.clone(),
                mapping: BridgeMapping::TrialLevelLinear(source),
                assumptions: vec![BridgeAssumption {
                    id: "source-trial-relation".into(),
                    kind: AssumptionKind::SurrogateValidation,
                    statement:
                        "the surrogate and terminal effects share a trial-level linear relation"
                            .into(),
                    evidence: Some("source-trial-validation".into()),
                }],
                transport: Some(premise),
                mapping_uncertainty: None,
                source_dependence: Some(SourceMappingDependence::Independent {
                    evidence: "the predictive schedule and validation pairs are independent".into(),
                }),
                estimand_bridge: None,
            },
            source_law(&surrogate),
            7182,
            decision,
        )
        .unwrap();
    let assessed = antecedent::analysis::bridge_transport_decision::CompiledAssessedBridgeTransportDecision::compile(assessment, bridge).unwrap();
    let robust = antecedent::analysis::bridge_transport_decision::CompiledAssessedBridgeRobustDecision::compile(assessed, robust_contract).unwrap();
    let ctx = ExecutionContext::for_tests(570);
    let bounds = robust.execute(&ctx).unwrap();

    // The widest Bonferroni Wald band over the three grid points, from two hand-fitted lines.
    let (source_line, target_line) = (trial_line(&source_pairs), trial_line(&target_pairs));
    let z = normal_ppf(1.0 - 0.05 / (2.0 * GRID.len() as f64));
    let mut lower_min = f64::INFINITY;
    let mut upper_max = f64::NEG_INFINITY;
    for x in GRID {
        let difference = target_line.at(x) - source_line.at(x);
        let se = (source_line.prediction_variance(x) + target_line.prediction_variance(x)).sqrt();
        lower_min = lower_min.min(difference - z * se);
        upper_max = upper_max.max(difference + z * se);
    }
    // The linear action's expected utility is the mapped-draw mean shifted by the band.
    let mapped_mean = bounds.assessed.bridge.bridge.inspect().mean;
    let action = |id: &str| {
        bounds.robust.actions.iter().find(|action| action.id == id).expect("declared action")
    };
    let got = [
        action("terminal").utility_lower - mapped_mean,
        action("terminal").utility_upper - mapped_mean,
        action("fixed").utility_lower,
        action("fixed").utility_upper,
    ];
    let want = [lower_min, upper_max, FIXED_UTILITY, FIXED_UTILITY];
    score_exact(
        "structural.assessed_bridge_robust_decision",
        "transport.bridge_decision.robust.values.1",
        "assessed_robust_bounds_follow_the_hand_discrepancy_band",
        "AssessedRobustBounds",
        "cov.assessed_robust_bounds.not_applicable.frequentist.none.l95.assessed_robust_bounds_follow_the_hand_discrepancy_band.v2_validation_not_applicable.hand_value",
        got.len() as u64,
        &got,
        &want,
        1e-9,
    );
}

// ----------------------------------------------------------------------------------------------
// structural.native_cohort_fit and structural.compact_model_refit
// ----------------------------------------------------------------------------------------------

const COHORT_SOURCE_BYTES: &[u8] =
    include_bytes!("../../antecedent-io-core/tests/fixtures/cohort_decision_source_v1.bin");
const COHORT_SOURCE_IDENTITY: &str =
    "6fd024b0c15c6416187582f952b3c6c0cdb1ed8ebca01b8851209a50eb82140d";

/// A balanced twelve-row design: control `y = 2 + z + e`, treated `y = 4.5 + 1.5 z + e` with
/// `e = -1` on the first block of each arm and `+1` on the second (treated: `-1` and `+1`
/// around the arm line), so the planted conditional effect is `2.5 + 0.5 z` and the block
/// noise is orthogonal to the design.
fn cohort_rows() -> ([f64; 12], [f64; 12], [f64; 12]) {
    (
        [0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 2.0, 3.5, 5.0, 4.0, 5.5, 7.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
    )
}

/// The hand values of the fit: the effect coefficients `b`, the HC3 covariance of `b`, the
/// row count, the design width and the largest leverage of the design `[1, z, t, t z]`.
fn cohort_hand_values() -> (Vec<f64>, Vec<f64>) {
    let (outcome, treatment, feature) = cohort_rows();
    let design: Vec<Vec<f64>> =
        (0..12).map(|i| vec![1.0, feature[i], treatment[i], treatment[i] * feature[i]]).collect();
    let fit = hand_fit(&design, &outcome);
    // The planted effect: tau(z) = 2.5 + 0.5 z.
    assert!((fit.beta[2] - 2.5).abs() < 1e-9 && (fit.beta[3] - 0.5).abs() < 1e-9);
    let p = 4;
    let mut meat = vec![vec![0.0; p]; p];
    for (row, (e, h)) in design.iter().zip(fit.residuals.iter().zip(&fit.leverage)) {
        let scale = e * e / ((1.0 - h) * (1.0 - h));
        for i in 0..p {
            for j in 0..p {
                meat[i][j] += row[i] * row[j] * scale;
            }
        }
    }
    let sandwich = |i: usize, j: usize| {
        let mut total = 0.0;
        for a in 0..p {
            for b in 0..p {
                total += fit.xtx_inverse[i][a] * meat[a][b] * fit.xtx_inverse[b][j];
            }
        }
        total
    };
    let max_leverage = fit.leverage.iter().copied().fold(f64::MIN, f64::max);
    let mut want = vec![fit.beta[2], fit.beta[3]];
    for i in [2, 3] {
        for j in [2, 3] {
            want.push(sandwich(i, j));
        }
    }
    want.extend([12.0, 4.0, max_leverage]);
    (fit.beta, want)
}

fn published_fit_values(fit: &antecedent::analysis::cohort_decision::NativeCohortFit) -> Vec<f64> {
    let linear = fit.linear_fit();
    let mut got = linear.coefficients.clone();
    got.extend_from_slice(&linear.covariance);
    got.extend([linear.rows as f64, linear.width as f64, linear.max_leverage]);
    got
}

fn cohort_quantities() -> (
    antecedent_io::quantity_wire::ScientificQuantityWire,
    [antecedent_io::quantity_wire::ScientificQuantityWire; 1],
) {
    let source = CohortDecisionSource::consume(
        COHORT_SOURCE_BYTES,
        &CohortExpectation::for_identity(COHORT_SOURCE_IDENTITY),
    )
    .unwrap();
    let mut response = source.quantity().clone();
    response.functional_id = "conditional_mean_difference".into();
    let mut modifier = response.clone();
    modifier.variable_id = "z".into();
    modifier.variable_name = "z".into();
    modifier.role = QuantityRole::Covariate;
    modifier.units = "1".into();
    modifier.regime_id = "observed".into();
    modifier.functional_id = "mean".into();
    ((&response).into(), [(&modifier).into()])
}

#[doc = "antecedent-measurement-group 2570 once"]
#[doc = "antecedent-measurement-assay capability:structural.native_cohort_fit cohort_decision.native_fit.values.1 cov.cohort_native_fit.not_applicable.frequentist.none.l95.native_cohort_fit_matches_the_hand_ols_hc3.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn native_cohort_fit_matches_the_hand_ols_hc3() {
    antecedent::evidence_unit!("capability", "structural.native_cohort_fit");
    let (outcome, treatment, feature) = cohort_rows();
    let (response, modifiers) = cohort_quantities();
    let columns: [&[f64]; 1] = [&feature];
    let ctx = ExecutionContext::for_tests(9);
    let plan =
        Study::compile_native_cohort_fit(&outcome, &treatment, &columns, &response, &modifiers)
            .unwrap();
    assert_eq!(plan.plan_view().route().as_str(), "NativeCohortFit");
    let run = plan.execute(&ctx).unwrap();
    let got = published_fit_values(&run.fit);
    let (_, want) = cohort_hand_values();
    score_exact(
        "structural.native_cohort_fit",
        "cohort_decision.native_fit.values.1",
        "native_cohort_fit_matches_the_hand_ols_hc3",
        "CohortNativeFit",
        "cov.cohort_native_fit.not_applicable.frequentist.none.l95.native_cohort_fit_matches_the_hand_ols_hc3.v2_validation_not_applicable.hand_value",
        12,
        &got,
        &want,
        1e-9,
    );
}

#[doc = "antecedent-measurement-group 2562 once"]
#[doc = "antecedent-measurement-assay capability:structural.compact_model_refit cohort_decision.compact_refit.values.1 cov.compact_refit.not_applicable.frequentist.none.l95.compact_refit_matches_the_hand_ols_hc3.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn compact_refit_matches_the_hand_ols_hc3() {
    antecedent::evidence_unit!("capability", "structural.compact_model_refit");
    let (outcome, treatment, feature) = cohort_rows();
    let (response, modifiers) = cohort_quantities();
    let columns: [&[f64]; 1] = [&feature];
    let ctx = ExecutionContext::for_tests(9);
    // The retained model and its original training rows come from the native fit.
    let fit =
        Study::compile_native_cohort_fit(&outcome, &treatment, &columns, &response, &modifiers)
            .unwrap()
            .execute(&ctx)
            .unwrap()
            .fit;
    let model = fit.export();
    let bytes = model.to_bytes("retained-native-model").unwrap();
    let refit = Study::compile_compact_model_refit(
        &bytes,
        model.identity(),
        fit.rows().clone(),
        FIT_PROCEDURE_ID,
        &ctx,
    )
    .unwrap();
    assert_eq!(refit.plan_view().route().as_str(), "CompactModelRefit");
    let refitted = refit.execute(&ctx).unwrap().fit;
    let got = published_fit_values(&refitted);
    let (_, want) = cohort_hand_values();
    score_exact(
        "structural.compact_model_refit",
        "cohort_decision.compact_refit.values.1",
        "compact_refit_matches_the_hand_ols_hc3",
        "CompactRefit",
        "cov.compact_refit.not_applicable.frequentist.none.l95.compact_refit_matches_the_hand_ols_hc3.v2_validation_not_applicable.hand_value",
        12,
        &got,
        &want,
        1e-9,
    );
}

// ----------------------------------------------------------------------------------------------
// structural.declared_scenario_covariance
// ----------------------------------------------------------------------------------------------

/// Six rows `(z, x, y)`. The two scores are cell indicators, so their resampling covariance is
/// the closed multinomial formula `(E[ab] - E[a]E[b]) / n`.
const TABLE: [(u8, u8, u8); 6] = [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 0, 0), (1, 1, 1), (1, 1, 0)];

fn score_a(row: (u8, u8, u8)) -> f64 {
    match (row.1, row.2) {
        (1, 1) => 1.0,
        (0, 1) => -1.0,
        _ => 0.0,
    }
}

fn score_b(row: (u8, u8, u8)) -> f64 {
    match (row.1, row.2) {
        (1, 1) => 1.0,
        (1, 0) => -1.0,
        _ => 0.0,
    }
}

fn multinomial_covariance(left: fn((u8, u8, u8)) -> f64, right: fn((u8, u8, u8)) -> f64) -> f64 {
    let n = TABLE.len() as f64;
    let a: Vec<f64> = TABLE.into_iter().map(left).collect();
    let b: Vec<f64> = TABLE.into_iter().map(right).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n;
    let cross = a.iter().zip(&b).map(|(x, y)| x * y).sum::<f64>() / n;
    (cross - mean(&a) * mean(&b)) / n
}

/// The two empirical-proportion scores as a declared covariance specification, enumerated
/// exactly.
fn covariance_spec() -> CovarianceSpec {
    let term = |coefficient: f64, pattern: &[(&str, i64)]| ScoreTermWire {
        coefficient,
        pattern: pattern.iter().map(|&(column, code)| (column.to_owned(), code)).collect(),
    };
    let scenario = |id: &str, terms: Vec<ScoreTermWire>| CovarianceScenarioWire {
        id: id.to_owned(),
        snapshot: "snapshot:rows-v1".into(),
        dependence: "shared_rows".into(),
        unit_ids: None,
        functional: FunctionalWire::LinearScore { terms },
    };
    CovarianceSpec {
        table: RowTableWire {
            columns: vec!["z".into(), "x".into(), "y".into()],
            unit_ids: (0..TABLE.len()).map(|i| format!("u{i}")).collect(),
            rows: TABLE
                .iter()
                .map(|&(z, x, y)| vec![i64::from(z), i64::from(x), i64::from(y)])
                .collect(),
        },
        scenarios: vec![
            scenario(
                "a",
                vec![term(1.0, &[("x", 1), ("y", 1)]), term(-1.0, &[("x", 0), ("y", 1)])],
            ),
            scenario(
                "b",
                vec![term(1.0, &[("x", 1), ("y", 1)]), term(-1.0, &[("x", 1), ("y", 0)])],
            ),
        ],
        method: CovarianceMethodWire::ExactEnumeration {
            max_compositions: 10_000,
            max_failure_mass: 0.0,
        },
    }
}

fn covariance_values(out: &ScenarioCovariance) -> Vec<f64> {
    assert_eq!(out.failed_replicates, 0);
    vec![
        out.entry(0, 0),
        out.entry(0, 1),
        out.entry(1, 0),
        out.entry(1, 1),
        out.means[0],
        out.means[1],
    ]
}

#[doc = "antecedent-measurement-group 2563 once"]
#[doc = "antecedent-measurement-assay capability:structural.declared_scenario_covariance shared_scenario_covariance.1 cov.declared_scenario_covariance.not_applicable.frequentist.none.l95.declared_scenario_covariance_is_the_multinomial_closed_form.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn declared_scenario_covariance_is_the_multinomial_closed_form() {
    antecedent::evidence_unit!("capability", "structural.declared_scenario_covariance");
    let ctx = ExecutionContext::for_tests(1);
    let out = StudyBuilder::scenario_shared_covariance(&covariance_spec(), &ctx)
        .unwrap_or_else(|err| panic!("scenario covariance refused: {err:?}"));
    let got = covariance_values(&out);
    // Over six rows the entries are the closed multinomial moments: 17/216 on the diagonal,
    // 11/216 off it, and each score has mean 1/6.
    let n = TABLE.len() as f64;
    let want = [
        multinomial_covariance(score_a, score_a),
        multinomial_covariance(score_a, score_b),
        multinomial_covariance(score_b, score_a),
        multinomial_covariance(score_b, score_b),
        TABLE.into_iter().map(score_a).sum::<f64>() / n,
        TABLE.into_iter().map(score_b).sum::<f64>() / n,
    ];
    assert!((want[0] - 17.0 / 216.0).abs() < 1e-15 && (want[1] - 11.0 / 216.0).abs() < 1e-15);
    score_exact(
        "structural.declared_scenario_covariance",
        "shared_scenario_covariance.1",
        "declared_scenario_covariance_is_the_multinomial_closed_form",
        "DeclaredScenarioCovariance",
        "cov.declared_scenario_covariance.not_applicable.frequentist.none.l95.declared_scenario_covariance_is_the_multinomial_closed_form.v2_validation_not_applicable.hand_value",
        TABLE.len() as u64,
        &got,
        &want,
        1e-12,
    );
}

// ----------------------------------------------------------------------------------------------
// structural.dependent_measured_observation and structural.joint_measured_observation
// ----------------------------------------------------------------------------------------------

fn level_of(levels: &[(String, f64)], name: &str) -> f64 {
    levels.iter().find(|(l, _)| l == name).map(|(_, p)| *p).unwrap()
}

fn observation_quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role: match variable {
            "S" => QuantityRole::Treatment,
            "Y" => QuantityRole::Outcome,
            _ => QuantityRole::Covariate,
        },
        units: "category".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn table_input(variable: &str, parents: &[&str], rows: &[(&[&str], [f64; 2])]) -> MechanismInput {
    let levels = vec!["0".to_owned(), "1".to_owned()];
    MechanismInput {
        declaration: MechanismDeclaration {
            output: observation_quantity(variable),
            parents: parents.iter().map(|p| observation_quantity(p)).collect(),
            conditioning_variable_ids: parents.iter().map(|p| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Declared,
            artifact_id: format!("declared:{variable}"),
            evidence_id: format!("assumed:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::DeclaredTable {
            levels: levels.clone(),
            rows: rows
                .iter()
                .map(|(config, p)| TabularRow {
                    parent_levels: parents
                        .iter()
                        .zip(config.iter())
                        .map(|(parent, l)| ((*parent).to_owned(), (*l).to_owned()))
                        .collect(),
                    probabilities: vec![("0".to_owned(), p[0]), ("1".to_owned(), p[1])],
                })
                .collect(),
        },
        output_support: Domain::Levels(levels.clone()),
        parent_domains: parents
            .iter()
            .map(|p| ((*p).to_owned(), Domain::Levels(levels.clone())))
            .collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

/// `C -> Y` with `P(C = 1) = 0.1`, `P(Y = 1 | C = 0) = 0.1` and `P(Y = 1 | C = 1) = 0.7`.
fn construct_model(ctx: &ExecutionContext) -> PreparedMechanismComposition {
    let mechanisms = vec![
        table_input("C", &[], &[(&[], [0.9, 0.1])]),
        table_input("Y", &["C"], &[(&["0"], [0.9, 0.1]), (&["1"], [0.3, 0.7])]),
    ];
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.declaration.parents {
            edges.push((p.variable_id.clone(), m.declaration.output.variable_id.clone()));
        }
    }
    StudyBuilder::mechanism_composition(
        MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            edges,
            admissions: Vec::new(),
            dependence: DependenceInput::Unknown,
            admit_declared_mechanisms: true,
        },
        ctx,
    )
    .unwrap()
}

fn assay_model(population: &str) -> MeasurementModel {
    MeasurementModel {
        model_id: "assay-validation".into(),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "test_result".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "category".into(),
        },
        construct: MeasurementVariable {
            id: "C".into(),
            kind: MeasurementKind::LatentScientific,
            units: "category".into(),
        },
        binding: MeasurementBinding {
            population_id: population.into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: 0.9,
                specificity: 0.8,
                sensitivity_variance: 0.0,
                specificity_variance: 0.0,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "assay".into(), version: 1 },
        evidence: ParameterEvidence::Declared { declarer: "lab".into() },
    }
}

fn measured_slot(model: Option<MeasurementModel>, recorded: &str) -> ObservedSlot {
    ObservedSlot {
        variable_id: "C".into(),
        level: recorded.into(),
        provenance: SlotProvenance::Recorded,
        value: SlotValue::Measured(MeasuredIndicator {
            indicator_id: "test_result".into(),
            kind: MeasurementKind::NoisyMisclassified,
            model,
            positive_level: Some("1".into()),
            representation: RepresentationVersion {
                coordinate_system_id: "assay".into(),
                version: 1,
            },
        }),
    }
}

#[doc = "antecedent-measurement-group 2568 once"]
#[doc = "antecedent-measurement-assay capability:structural.joint_measured_observation observation_query.finite_law_conditioning.joint_levels.1 cov.joint_measured.not_applicable.frequentist.none.l95.joint_measured_levels_match_the_two_indicator_bayes_rule.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_measured_levels_match_the_two_indicator_bayes_rule() {
    antecedent::evidence_unit!("capability", "structural.joint_measured_observation");
    let ctx = ExecutionContext::for_tests(1);
    let prepared = construct_model(&ctx);
    // Two positive indicators with sensitivities 0.9 and 0.7 and specificity 0.8, errors
    // independent given the construct.
    let first = measured_slot(Some(assay_model("pop")), "1");
    let mut second_model = assay_model("pop");
    second_model.model_id = "assay-validation-2".into();
    second_model.indicator.id = "test_result_2".into();
    if let MeasurementParameters::Binary { rates, .. } = &mut second_model.parameters {
        rates[0].sensitivity = 0.7;
    }
    let mut second = measured_slot(Some(second_model), "1");
    if let SlotValue::Measured(indicator) = &mut second.value {
        indicator.indicator_id = "test_result_2".into();
    }
    let request = JointMeasuredObservationRequest {
        outcome: "Y".into(),
        conditioning: vec![second, first],
        interventions: Vec::new(),
        dependence: "conditionally_independent_given_construct".into(),
    };
    let plan = prepared.compile_joint_measured_observation(&request).expect("joint compiler");
    assert_eq!(plan.plan_view().route().as_str(), "JointMeasuredObservation");
    let claim = plan.execute(&ctx).expect("joint conditional law");
    let levels = claim.conditional_levels().expect("levels");
    // P(both positive | C = 1) P(C = 1) = 0.9 * 0.7 * 0.1 = 0.063; with C = 0:
    // 0.2 * 0.2 * 0.9 = 0.036; evidence 0.099.
    let posterior = 0.063 / 0.099;
    let y1 = 0.1 * (1.0 - posterior) + 0.7 * posterior;
    let got = [level_of(&levels, "1"), level_of(&levels, "0")];
    let want = [y1, 1.0 - y1];
    score_exact(
        "structural.joint_measured_observation",
        "observation_query.finite_law_conditioning.joint_levels.1",
        "joint_measured_levels_match_the_two_indicator_bayes_rule",
        "JointMeasured",
        "cov.joint_measured.not_applicable.frequentist.none.l95.joint_measured_levels_match_the_two_indicator_bayes_rule.v2_validation_not_applicable.hand_value",
        2,
        &got,
        &want,
        1e-12,
    );
}

#[doc = "antecedent-measurement-group 2564 once"]
#[doc = "antecedent-measurement-assay capability:structural.dependent_measured_observation observation_query.finite_law_conditioning.dependent_levels.1 cov.dependent_measured.not_applicable.frequentist.none.l95.dependent_measured_levels_match_the_joint_error_bayes_rule.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn dependent_measured_levels_match_the_joint_error_bayes_rule() {
    antecedent::evidence_unit!("capability", "structural.dependent_measured_observation");
    let ctx = ExecutionContext::for_tests(1);
    let prepared = construct_model(&ctx);
    let request = DependentMeasuredObservationRequest {
        outcome: "Y".into(),
        observed: Vec::new(),
        measured: vec![("assay_a".into(), "1".into()), ("assay_b".into(), "1".into())],
        interventions: Vec::new(),
        error_law: DependentMeasurementWire {
            construct: "C".into(),
            population_id: "pop".into(),
            regime_id: "observational".into(),
            evidence_id: "joint-assay-validation".into(),
            indicator_ids: vec!["assay_a".into(), "assay_b".into()],
            indicator_levels: vec![vec!["0".into(), "1".into()], vec!["0".into(), "1".into()]],
            construct_levels: vec!["0".into(), "1".into()],
            probability_bits: [0.7_f64, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.85]
                .into_iter()
                .map(f64::to_bits)
                .collect(),
        },
    };
    let plan = prepared
        .compile_dependent_measured_observation(&request)
        .expect("dependent-error compiler");
    assert_eq!(plan.plan_view().route().as_str(), "DependentMeasuredObservation");
    let claim = plan.execute(&ctx).expect("joint-error conditional law");
    let levels = claim.conditional_levels().expect("levels");
    // Both indicators read 1: the error table gives 0.1 under C = 0 and 0.85 under C = 1.
    let posterior = (0.1 * 0.85) / (0.9 * 0.1 + 0.1 * 0.85);
    let y1 = 0.1 * (1.0 - posterior) + 0.7 * posterior;
    let got = [level_of(&levels, "1"), level_of(&levels, "0")];
    let want = [y1, 1.0 - y1];
    score_exact(
        "structural.dependent_measured_observation",
        "observation_query.finite_law_conditioning.dependent_levels.1",
        "dependent_measured_levels_match_the_joint_error_bayes_rule",
        "DependentMeasured",
        "cov.dependent_measured.not_applicable.frequentist.none.l95.dependent_measured_levels_match_the_joint_error_bayes_rule.v2_validation_not_applicable.hand_value",
        2,
        &got,
        &want,
        1e-12,
    );
}

// ----------------------------------------------------------------------------------------------
// structural.fitted_model_attribution and structural.fitted_model_simulation
// ----------------------------------------------------------------------------------------------

const MODEL_ROWS: usize = 300;
const MODEL_SEED: u64 = 0x5EED_0D0C;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// `x -> y`, `x -> z`, `y -> z`, linear with bounded wiggles. Variables `0 = x`, `1 = y`,
/// `2 = z`.
fn linear_model_data() -> (TabularData, Dag, [Vec<f64>; 3]) {
    let x: Vec<f64> = (0..MODEL_ROWS)
        .map(|i| (i % 17) as f64 * 0.2 - 1.6 + 0.2 * (i as f64 * 1.3).cos())
        .collect();
    let y: Vec<f64> =
        (0..MODEL_ROWS).map(|i| 1.0 + 2.0 * x[i] + 0.4 * (i as f64 * 0.37).sin()).collect();
    let z: Vec<f64> = (0..MODEL_ROWS)
        .map(|i| -0.5 + 0.7 * x[i] + 1.5 * y[i] + 0.4 * (i as f64 * 0.91).cos())
        .collect();
    let data = TabularData::from_f64_columns([
        ("x", x.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(0, 1), (0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    (data, graph, [x, y, z])
}

/// Run `operation` on the fitted model of a study prepared on `data` and `graph`.
fn operate(
    data: &TabularData,
    graph: &Dag,
    operation: &ModelOperation,
    family: &str,
) -> ModelOperationAnswer {
    let ctx = ExecutionContext::for_tests(MODEL_SEED);
    let carrier =
        CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::InterventionalSample {
            interventions: Arc::from([]),
            draws: 1,
            seed: 0,
        }));
    let prepared = Study::tabular(data.clone())
        .graph(graph.clone())
        .query(carrier)
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let compiled = prepared.model_operation(operation, &ctx).unwrap();
    assert_eq!(compiled.lowered().route(), family);
    compiled.into_answer()
}

fn on_large_stack<T: Send + 'static>(body: impl FnOnce() -> T + Send + 'static) -> T {
    antecedent::support::caller_thread()
        .stack_size(32 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap()
}

#[doc = "antecedent-measurement-group 2566 once"]
#[doc = "antecedent-measurement-assay capability:structural.fitted_model_attribution gcm.fitted_model_attribution.arrow_strengths.1 cov.arrow_strength.not_applicable.frequentist.none.l95.fitted_model_arrow_strengths_match_the_hand_formulas.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn fitted_model_arrow_strengths_match_the_hand_formulas() {
    antecedent::evidence_unit!("capability", "structural.fitted_model_attribution");
    let (strengths, [x, y, z]) = on_large_stack(|| {
        let (data, graph, columns) = linear_model_data();
        let ModelOperationAnswer::ArrowStrengths(strengths) = operate(
            &data,
            &graph,
            &ModelOperation::ArrowStrengths(ArrowStrengthsTarget),
            "FittedModelAttribution",
        ) else {
            panic!("an arrow-strengths target returns the strengths");
        };
        (strengths, columns)
    });
    assert_eq!(strengths.len(), 3, "one strength per edge");
    // Hand fits: y on x, z on x and y, residual variances on n - p degrees of freedom, and the
    // model-implied variances propagated from the root's sample variance.
    let n = MODEL_ROWS as f64;
    let (by, rss_y) = ols_with_intercept(&[&x], &y);
    let (bz, rss_z) = ols_with_intercept(&[&x, &y], &z);
    let mean_x = x.iter().sum::<f64>() / n;
    let var_x = x.iter().map(|value| (value - mean_x).powi(2)).sum::<f64>() / (n - 1.0);
    let noise_y = rss_y / (n - 2.0);
    let noise_z = rss_z / (n - 3.0);
    let var_y = by[1] * by[1] * var_x + noise_y;
    // (parent, child, coefficient, parent variance, child noise variance)
    let edges = [
        (0_u32, 1_u32, by[1], var_x, noise_y),
        (0, 2, bz[1], var_x, noise_z),
        (1, 2, bz[2], var_y, noise_z),
    ];
    let mut got = Vec::new();
    let mut want = Vec::new();
    for (parent, child, beta, parent_variance, noise) in edges {
        let edge = strengths
            .iter()
            .find(|edge| edge.parent == v(parent) && edge.child == v(child))
            .expect("every declared edge has a strength");
        let contribution = beta * beta * parent_variance;
        got.extend([edge.coefficient, edge.variance_contribution, edge.strength]);
        want.extend([beta, contribution, 0.5 * (1.0 + contribution / noise).ln()]);
    }
    score_exact(
        "structural.fitted_model_attribution",
        "gcm.fitted_model_attribution.arrow_strengths.1",
        "fitted_model_arrow_strengths_match_the_hand_formulas",
        "ArrowStrength",
        "cov.arrow_strength.not_applicable.frequentist.none.l95.fitted_model_arrow_strengths_match_the_hand_formulas.v2_validation_not_applicable.hand_value",
        MODEL_ROWS as u64,
        &got,
        &want,
        1e-8,
    );
}

#[doc = "antecedent-measurement-group 2567 once"]
#[doc = "antecedent-measurement-assay capability:structural.fitted_model_simulation gcm.fitted_model_simulation.nested_counterfactual.1 cov.nested_counterfactual.not_applicable.frequentist.none.l95.fitted_model_nested_counterfactual_matches_the_hand_abduction.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn fitted_model_nested_counterfactual_matches_the_hand_abduction() {
    antecedent::evidence_unit!("capability", "structural.fitted_model_simulation");
    let (got, [x, y, z]) = on_large_stack(|| {
        let (data, graph, columns) = linear_model_data();
        // Z_{x = 1, M_{x = 0}} with M = y: the mediation contrast of x on z through y.
        let operation = ModelOperation::NestedCounterfactual(NestedCounterfactualTarget {
            outer: Arc::from([Intervention::set(v(0), Value::f64(0.0))]),
            inner: Arc::from([Intervention::set(v(0), Value::f64(1.0))]),
            frozen: Arc::from([v(1)]),
            outcome: v(2),
        });
        let ModelOperationAnswer::NestedCounterfactual(mean) =
            operate(&data, &graph, &operation, "FittedModelSimulation")
        else {
            panic!("a nested counterfactual returns its mean");
        };
        (mean, columns)
    });
    // Abduction on the hand-fitted linear mechanisms is per row: the mediator the outer world
    // gives is `y_i - b_yx x_i`, and the outcome under x = 1 is
    // `z_i + b_zx (1 - x_i) - b_zy b_yx x_i`.
    let (by, _) = ols_with_intercept(&[&x], &y);
    let (bz, _) = ols_with_intercept(&[&x, &y], &z);
    let want =
        (0..MODEL_ROWS).map(|i| z[i] + bz[1] * (1.0 - x[i]) - bz[2] * by[1] * x[i]).sum::<f64>()
            / MODEL_ROWS as f64;
    score_exact(
        "structural.fitted_model_simulation",
        "gcm.fitted_model_simulation.nested_counterfactual.1",
        "fitted_model_nested_counterfactual_matches_the_hand_abduction",
        "NestedCounterfactual",
        "cov.nested_counterfactual.not_applicable.frequentist.none.l95.fitted_model_nested_counterfactual_matches_the_hand_abduction.v2_validation_not_applicable.hand_value",
        MODEL_ROWS as u64,
        &[got],
        &[want],
        1e-8,
    );
}

// ----------------------------------------------------------------------------------------------
// structural.joint_z_transport_mechanism_sensitivity
// ----------------------------------------------------------------------------------------------

const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);

fn p_y1(w: bool, x: bool) -> f64 {
    match (w, x) {
        (false, false) => 0.2,
        (false, true) => 0.5,
        (true, false) => 0.3,
        (true, true) => 0.8,
    }
}

/// The source law over `w x y` with `P(w = 1) = 0.35` and `P(x = 1) = 0.4`.
fn z_probabilities() -> Vec<f64> {
    let mut out = Vec::with_capacity(8);
    for w in [false, true] {
        for x in [false, true] {
            for y in [false, true] {
                let p_w = if w { 0.35 } else { 0.65 };
                let p_x = if x { 0.4 } else { 0.6 };
                out.push(p_w * p_x * if y { p_y1(w, x) } else { 1.0 - p_y1(w, x) });
            }
        }
    }
    out
}

/// The extremal vertices of the box with both fractions `e`: with
/// `Delta(w) = P(y | w, 1) - P(y | w, 0)` and `psi = sum_w P(w) Delta(w)`, the upper end is
/// `(1 - e) sum_w P(w) D+(w) + e max_w D+(w)` with `D+(w) = (1 - e) Delta(w) + e`, and the
/// lower end is the same with `D-(w) = (1 - e) Delta(w) - e` and `min_w`.
fn z_hand_range(e: f64) -> (f64, f64, f64) {
    let delta = [p_y1(false, true) - p_y1(false, false), p_y1(true, true) - p_y1(true, false)];
    let p_w = [0.65, 0.35];
    let psi = p_w[0] * delta[0] + p_w[1] * delta[1];
    let upper_term = |w: usize| (1.0 - e) * delta[w] + e;
    let lower_term = |w: usize| (1.0 - e) * delta[w] - e;
    let upper = (1.0 - e) * (p_w[0] * upper_term(0) + p_w[1] * upper_term(1))
        + e * upper_term(0).max(upper_term(1));
    let lower = (1.0 - e) * (p_w[0] * lower_term(0) + p_w[1] * lower_term(1))
        + e * lower_term(0).min(lower_term(1));
    (psi, lower, upper)
}

fn z_diagram() -> SelectionDiagram {
    let mut graph = Admg::with_variables(4);
    for (from, to) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    for (a, b) in [(0, 3), (1, 3), (1, 2)] {
        graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap()
}

fn z_functional() -> BoundZTransportFunctional {
    let query = ZTransportQuery {
        outcomes: Arc::from([Y]),
        treatments: Arc::from([X]),
        controllable: Arc::from([Z]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: Z,
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ZTransportResult::Identified(proof) = identify_z_transport(
        &z_diagram(),
        &query,
        SidLimits::default(),
        &ExecutionContext::for_tests(0),
    )
    .unwrap() else {
        panic!("registered surrogate");
    };
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [Z],
        [InterventionAssignment { variable: Z, value: Value::Bool(false) }],
        [W, X, Y],
        "source",
        DistributionAvailability::Joint,
    )
    .unwrap();
    let catalog = EvidenceCatalog::try_new(
        [Environment::try_new(
            "source",
            [W, Z, X, Y]
                .into_iter()
                .map(|variable| VariableCoordinate {
                    variable,
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>(),
            [],
        )
        .unwrap()],
        [regime],
        [RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from("snapshot-0"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        None,
    )
    .unwrap();
    bind_z_transport_catalog(&z_diagram(), &query, &proof, &catalog).unwrap()
}

#[doc = "antecedent-measurement-group 2569 once"]
#[doc = "antecedent-measurement-assay capability:structural.joint_z_transport_mechanism_sensitivity transport.z_joint_sensitivity.range.1 cov.z_joint_sensitivity.not_applicable.frequentist.none.l95.joint_z_sensitivity_range_matches_the_hand_vertices.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_z_sensitivity_range_matches_the_hand_vertices() {
    antecedent::evidence_unit!("capability", "structural.joint_z_transport_mechanism_sensitivity");
    let ctx = ExecutionContext::for_tests(1);
    let law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [W, X, Y].map(|variable| DiscreteAxis {
            variable,
            values: Arc::from([Value::Bool(false), Value::Bool(true)]),
        }),
        z_probabilities(),
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap();
    let exact = ExactTransportData::try_new([law], 64).unwrap();
    let prepared = StudyBuilder::z_transport(
        z_diagram(),
        z_functional(),
        exact,
        Assignment::from_pairs([(X, Value::Bool(true))]),
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .unwrap();
    let mut got = Vec::new();
    let mut want = Vec::new();
    for fraction in [0.0, 0.05, 0.3] {
        let spec = JointDeviationSpec::new(vec![
            JointFactorBound { factor: JointFactor::OutcomeKernel, max_fraction: fraction },
            JointFactorBound { factor: JointFactor::SharedParentMarginal, max_fraction: fraction },
        ]);
        let result = prepared.joint_mechanism_sensitivity(&spec, &ctx).unwrap();
        let (psi, lower, upper) = z_hand_range(fraction);
        got.extend([result.baseline, result.range.minimum, result.range.maximum]);
        want.extend([psi, lower, upper]);
    }
    assert!((want[0] - 0.37).abs() < 1e-12, "the registered baseline is 0.37");
    score_exact(
        "structural.joint_z_transport_mechanism_sensitivity",
        "transport.z_joint_sensitivity.range.1",
        "joint_z_sensitivity_range_matches_the_hand_vertices",
        "ZJointSensitivity",
        "cov.z_joint_sensitivity.not_applicable.frequentist.none.l95.joint_z_sensitivity_range_matches_the_hand_vertices.v2_validation_not_applicable.hand_value",
        8,
        &got,
        &want,
        1e-12,
    );
}

// ----------------------------------------------------------------------------------------------
// structural.scenario_envelope_estimate
// ----------------------------------------------------------------------------------------------

const SCENARIO_BUDGET: SearchLimits = SearchLimits { operations: 100_000, depth: 256 };
const SCENARIOS: [&str; 4] = ["chain", "parent", "shifted", "unconfounded"];

type Edges = Vec<(usize, usize)>;

/// `(name, directed, bidirected, selected)` of every scenario over `x(0)`, `y(1)`, `w(2)`.
fn scenario_shapes() -> Vec<(&'static str, Edges, Edges, Vec<usize>)> {
    vec![
        ("chain", vec![(0, 1), (1, 2)], vec![(0, 1)], vec![2]),
        ("parent", vec![(0, 1), (2, 1)], vec![(0, 1)], vec![2]),
        ("shifted", vec![(0, 1), (1, 2)], vec![(0, 1)], vec![1]),
        ("unconfounded", vec![(0, 1), (1, 2)], vec![], vec![2]),
    ]
}

fn scm_of(name: &str, params: usize) -> Scm {
    let (_, directed, bidirected, selected) =
        scenario_shapes().into_iter().find(|(n, ..)| *n == name).unwrap();
    Scm { n: 3, directed, bidirected, selected, params, target_zero: Vec::new() }
}

fn scenario_coordinates() -> Arc<[ScenarioCoordinate]> {
    ["x", "y", "w"]
        .into_iter()
        .enumerate()
        .map(|(i, name)| ScenarioCoordinate {
            variable: VariableId::from_raw(u32::try_from(i).unwrap()),
            name: Arc::from(name),
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect()
}

fn scenario_set() -> Vec<TransportScenario> {
    SCENARIOS
        .iter()
        .map(|name| TransportScenario {
            name: Arc::from(*name),
            diagram: scm_of(name, 0).diagram(),
            weight: None,
            coordinates: scenario_coordinates(),
        })
        .collect()
}

fn prepare_scenarios(
    catalog: EvidenceCatalog,
    data: ExactTransportData,
    at: Assignment,
) -> PreparedTransportScenarios {
    StudyBuilder::conditional_transport_scenarios(
        &TransportScenarioSet::try_new(scenario_set()).unwrap(),
        scenario_query(&[1], &[0], &[2]),
        antecedent::EvidenceSearch { catalog, budget: SCENARIO_BUDGET },
        data,
        at,
        ExactEvaluationLimits::default(),
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
}

fn scenario_row<'a>(
    report: &'a ScenarioSetReport,
    name: &str,
) -> &'a antecedent_estimate::transport_scenarios::ScenarioResult {
    report.scenarios.iter().find(|s| &*s.name == name).unwrap()
}

#[doc = "antecedent-measurement-group 2571 once"]
#[doc = "antecedent-measurement-assay capability:structural.scenario_envelope_estimate transport.scenario_envelope.point.1 cov.scenario_envelope.not_applicable.frequentist.none.l95.scenario_envelope_points_match_the_enumerated_truths.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn scenario_envelope_points_match_the_enumerated_truths() {
    antecedent::evidence_unit!("capability", "structural.scenario_envelope_estimate");
    let mut got = Vec::new();
    let mut want = Vec::new();
    // Laws enumerated from a scenario's own latent SCM: that scenario's point is its truth,
    // by normalization (`chain`, `unconfounded`) or by a moved w (`parent`).
    for name in ["chain", "parent", "unconfounded"] {
        for params in [0, 3] {
            let model = scm_of(name, params);
            let (catalog, data) = model.catalog_and_laws();
            for level in [0b000, 0b001, 0b100, 0b101] {
                let report = prepare_scenarios(
                    catalog.clone(),
                    data.clone(),
                    scenario_request(&[0], &[2], level),
                )
                .estimate(&ExecutionContext::for_tests(1))
                .unwrap();
                let truth = model.truth(&[1], &[0], &[2], level).unwrap();
                let point =
                    &scenario_row(&report, name).distribution.as_ref().unwrap().probabilities;
                assert_eq!(point.len(), truth.len(), "{name} params {params} level {level}");
                got.extend_from_slice(point);
                want.extend_from_slice(&truth);
            }
        }
    }
    score_exact(
        "structural.scenario_envelope_estimate",
        "transport.scenario_envelope.point.1",
        "scenario_envelope_points_match_the_enumerated_truths",
        "ScenarioEnvelope",
        "cov.scenario_envelope.not_applicable.frequentist.none.l95.scenario_envelope_points_match_the_enumerated_truths.v2_validation_not_applicable.hand_value",
        got.len() as u64,
        &got,
        &want,
        1e-12,
    );
}

// ----------------------------------------------------------------------------------------------
// temporal.general_temporal_counterfactual
// ----------------------------------------------------------------------------------------------

/// The two-slice chain `L0 -> A0 -> L1 -> A1 -> Y` with `L0 = 1 + U_L0`,
/// `L1 = 0.5 A0 + U_L1` and `Y = L1 + 2 A1 + U_Y`. Unit `u0` was observed at
/// `(1, 0, 0.5, 1, 3)`, so `U_L1 = 0.5` and `U_Y = 0.5`; unit `u1` at `(2, 1, 1, 0, 1)`, so
/// `U_L1 = 0.5` and `U_Y = 0`.
fn general_request() -> GeneralTemporalRequestWire {
    let mechanism = |node: u32, intercept: f64, parents: Vec<(u32, f64)>| GeneralMechanismWire {
        node,
        intercept,
        parent_coefficients: parents,
        noise_halfwidth: None,
    };
    let unit = |unit: &str, values: [f64; 5]| GeneralFactualUnitWire {
        unit: unit.to_owned(),
        history: format!("{unit}-history"),
        times: vec![0, 1],
        values: values.to_vec(),
    };
    let units = vec!["u0".to_owned(), "u1".to_owned()];
    let world = |name: &str, actions: [f64; 2]| GeneralWorldWire {
        name: name.to_owned(),
        times: vec![0, 1],
        actions: actions.to_vec(),
        units: units.clone(),
    };
    GeneralTemporalRequestWire {
        horizon: 2,
        latent_confounding: false,
        fit: GeneralFitWire {
            fit_id: "two-slice-chain".to_owned(),
            mechanisms: vec![
                mechanism(0, 1.0, vec![]),
                mechanism(2, 0.0, vec![(1, 0.5)]),
                mechanism(4, 0.0, vec![(2, 1.0), (3, 2.0)]),
            ],
        },
        snapshot: "two-slice-snapshot".to_owned(),
        factual: vec![unit("u0", [1.0, 0.0, 0.5, 1.0, 3.0]), unit("u1", [2.0, 1.0, 1.0, 0.0, 1.0])],
        worlds: vec![world("always", [1.0, 1.0]), world("never", [0.0, 0.0])],
    }
}

#[doc = "antecedent-measurement-group 2572 once"]
#[doc = "antecedent-measurement-assay capability:temporal.general_temporal_counterfactual counterfactual.general_temporal.world_means.1 cov.general_temporal.not_applicable.frequentist.none.l95.general_temporal_world_means_match_the_hand_abduction.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn general_temporal_world_means_match_the_hand_abduction() {
    antecedent::evidence_unit!("capability", "temporal.general_temporal_counterfactual");
    let ctx = ExecutionContext::for_tests(21);
    let compiled = Study::compile_general_temporal_counterfactual(general_request(), &ctx).unwrap();
    assert_eq!(compiled.plan_view().route(), PlanRoute::GeneralTemporalCounterfactual);
    let evaluated = compiled.evaluate(&ctx).unwrap();
    // Abduction: U_L1 = 0.5 for both units, U_Y = 0.5 and 0. Under actions (1, 1) both units
    // have L1 = 0.5 * 1 + 0.5 = 1, so Y = 1 + 2 + U_Y = 3.5 and 3 (mean 3.25); under (0, 0) both
    // have L1 = 0.5, so Y = 0.5 + 0 + U_Y = 1 and 0.5 (mean 0.75).
    let (u_l1, u_y) = ([0.5, 0.5], [0.5, 0.0]);
    let world_mean = |a0: f64, a1: f64| {
        (0..2)
            .map(|unit| {
                let l1 = 0.5 * a0 + u_l1[unit];
                l1 + 2.0 * a1 + u_y[unit]
            })
            .sum::<f64>()
            / 2.0
    };
    let want = [world_mean(1.0, 1.0), world_mean(0.0, 0.0)];
    assert_eq!(want.map(f64::to_bits), [3.25_f64, 0.75].map(f64::to_bits));
    score_exact(
        "temporal.general_temporal_counterfactual",
        "counterfactual.general_temporal.world_means.1",
        "general_temporal_world_means_match_the_hand_abduction",
        "GeneralTemporal",
        "cov.general_temporal.not_applicable.frequentist.none.l95.general_temporal_world_means_match_the_hand_abduction.v2_validation_not_applicable.hand_value",
        2,
        &evaluated.result().world_means,
        &want,
        1e-12,
    );
}
