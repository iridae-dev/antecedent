//! Known-truth scores for transport capabilities that name a product and have no assay.
//!
//! The shared-row covariance is the multinomial covariance of two linear scores.
//! The joint Gaussian posterior is the conjugate precision update. The learned
//! joint posterior is that transport on a quadratic mechanism inside the degree-2
//! basis. The learned joint posterior runs the compiled `LearnedJointTransport`
//! program. The shared-row covariance calls its declared public producer. The
//! Gaussian joint posterior runs the compiled `JointBayesianTransport` program through
//! `measure`, on the four-row target its input bounds take.
//!
//! The declared-row smoothed dose response, its outcome posterior, the learned trial
//! contrasts, the discovered-class estimates, the empirical transport grid and the typed
//! mechanism composition are scored through their public producers, which the
//! development measurement build admits. Interval products are scored by repeated-sampling
//! coverage against a known generating law; point and decision products by tolerance or
//! exact agreement with an enumerated, closed-form or independently computed value.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "These fixtures retain behavioral coverage of the public compatibility entry points."
)]
#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "closed-form algebra uses short symbols and exact integer widths"
)]

mod common;
#[path = "learned_continuous_dgp/mod.rs"]
mod learned_dgp;
#[path = "smoothed_dose_dgp/mod.rs"]
mod smoothed_dgp;

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::analysis::IntervalEstimand;
use antecedent::analysis::bayesian_posterior_row::ResidualPriorWire;
use antecedent::analysis::compiled_temporal_interval::TemporalDependentIntervalRequest;
use antecedent::analysis::discovered_transport::{
    DiscoveredTransportReport, transport_discovered_structure_with_context,
};
use antecedent::analysis::discovered_transport_estimate::{
    AnswerKind, TransportEvidence, estimate_discovered_transport,
};
use antecedent::analysis::discovered_transport_temporal::{
    TemporalClass, TemporalHorizon, estimate_discovered_temporal_transport,
    transport_temporal_class_with_context,
};
use antecedent::analysis::typed_transported_mechanism::{
    FittedMechanism, MeanSpec, MechanismRole, MechanismSpec, ParameterDependence, ResponseFamily,
    TypedTransportRequest, transport_typed_mechanisms,
};
use antecedent::analysis::{TransportGridData, TransportGridQuery};
use antecedent::{Study, StudyBuilder};
use antecedent_core::{
    CausalRng, ContinuousDomain, DistributionAvailability, Environment, EvidenceCatalog,
    EvidenceKind, EvidenceRegime, ExecutionContext, GridSpec, Lag, RegimeId, RegimeKind,
    ResponseFunctional, ResponseQuery, TransportQuery, Value, VariableCoordinate, VariableDomain,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::selective::{
    CiTestSpec, StaticAlgorithm, StaticDiscoveryContract, StaticSelectiveDiscovery,
};
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointPriors, JointTransportFit, JointTransportModel,
    JointTransportOptions, PriorProvenance, SourceData, SourceDependence, SourceSharing,
    TargetData, TransportGraphClass, VaryingBlock,
};
use antecedent_estimate::learned_joint_transport::{LearnedJointFit, LearnedJointModel};
use antecedent_estimate::scenario_covariance::{
    CovarianceMethod, ExactEnumerationOptions, ScenarioCovariance, ScenarioRowEstimator,
    SharedRowBootstrapOptions, exact_or_bootstrap_covariance,
};
use antecedent_estimate::temporal_dependent_interval::{
    DependentIntervalConfig, IntervalMethod, SequenceHistory, UnitHistories,
};
use antecedent_estimate::temporal_initial_state::{
    InitialStateLaw, InitialStatePopulation, InitialStateSpec,
};
use antecedent_estimate::{
    DoseBasis, EmpiricalTableOptions, EstimationError, LearnedContinuousOptions, LearnerSpec,
    LinearSpec, RegimeSample, SmoothedDoseInput, SmoothedDoseOptions, StatisticalTransportInput,
    TrialSampling,
};
use antecedent_expr::{Assignment, ExactEvaluationLimits, InterventionAssignment};
use antecedent_graph::TemporalDag;
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    ClassicalTransportQuery, ClassicalTransportResult, SidLimits, identify_classical_transport,
};
use antecedent_identify::{TransportFormula, TransportIdentification, TransportIdentifier};
use antecedent_io::scenario_covariance_artifact::{
    CovarianceMethodWire, CovarianceScenarioWire, CovarianceSpec, FunctionalWire, RowTableWire,
    ScoreTermWire,
};
use antecedent_io::smoothed_dose_posterior_artifact::SmoothedDosePosteriorModelWire;
use antecedent_io::temporal_interval_artifact::TemporalIntervalArtifactWire;
use antecedent_model::compose::{
    MechanismContext, MechanismOrigin, MechanismProvenance, SelectionDiagramDeclaration,
    SelectionNodeDeclaration,
};
use antecedent_model::typed_mechanism_transport::{fit_mechanism, refit_in_target};
use antecedent_stats::{
    CiBatchRequest, CiBatchResult, CiResult, CiWorkspace, ConditionalIndependenceTest,
    PreparedCiTest, StatsError,
};

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, gaussian, map_replicates, n_sim,
    stream_seed, uniform, unit_uniform,
};

const LEVEL: f64 = 0.95;
const FEATURE: u32 = 1;
const DRAWS: usize = 32;
const PRIOR_VAR: f64 = 4.0;
const ROWS_N: usize = 60;

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score_exact(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &'static str,
    record: &str,
    rows: u64,
    draws: Option<u32>,
    got: &[f64],
    want: &[(f64, f64)],
) {
    assert_eq!(got.len(), want.len(), "{test}: scored width");
    let matched = got.iter().zip(want).all(|(value, (truth, tol))| (value - truth).abs() <= *tol);
    assert!(matched, "{test}: {got:?} vs {want:?}");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    let construction = Construction {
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
    };
    tally.bind_validation(
        &construction,
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: draws,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(got, matched);
    assert_eq!(tally.record_id().as_deref(), Some(record));
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn proof() -> TransportIdentification {
    let mut graph = Admg::with_variables(3);
    for (from, to) in [(0, 2), (FEATURE, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(FEATURE)]).unwrap();
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(2),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.0, 1.0])),
            ),
        }),
        "source",
        "target",
        [VariableId::from_raw(0)],
    );
    let identified = TransportIdentifier::new().identify(&diagram, &query).unwrap();
    assert!(matches!(
        &identified,
        TransportIdentification::Transportable {
            formula: TransportFormula::Standardize { .. },
            ..
        }
    ));
    identified
}

struct Sample {
    x: Vec<f64>,
    treated: Vec<bool>,
    y: Vec<f64>,
    noise: f64,
}

fn covariate(index: usize, offset: usize) -> f64 {
    let k = (index + offset) as f64;
    1.5 * (0.37 * k).sin() + 0.2
}

fn sample(n: usize, offset: usize, noise: f64, outcome: impl Fn(f64, bool) -> f64) -> Sample {
    let mut x = Vec::with_capacity(n);
    let mut treated = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let z = covariate(i, offset);
        let on = i % 2 == 0;
        y.push(outcome(z, on));
        x.push(z);
        treated.push(on);
    }
    Sample { x, treated, y, noise }
}

fn source_data(id: &str, sample: &Sample) -> SourceData {
    let n = sample.y.len();
    SourceData {
        id: id.into(),
        identity: DataIdentity {
            snapshot_digest: format!("snap-{id}"),
            datum_ids: (0..n).map(|i| format!("{id}-{i}")).collect(),
        },
        treatment: sample.treated.clone(),
        outcome: sample.y.clone(),
        covariates: vec![sample.x.clone()],
        noise_variance: sample.noise,
    }
}

fn target_covariate() -> Vec<f64> {
    (0..40).map(|j| 0.4 * (0.21 * f64::from(j)).cos() + 0.3).collect()
}

fn target_data() -> TargetData {
    let x = target_covariate();
    let n = x.len();
    TargetData {
        identity: DataIdentity {
            snapshot_digest: "target-snapshot".into(),
            datum_ids: (0..n).map(|j| format!("target-{j}")).collect(),
        },
        rows: n,
        covariates: vec![x],
    }
}

/// The Gaussian joint program publishes through `measure`, whose declared input bounds take
/// a four-row target: the first four rows of [`target_covariate`].
fn measured_target_covariate() -> Vec<f64> {
    target_covariate().into_iter().take(4).collect()
}

fn measured_target_data() -> TargetData {
    let x = measured_target_covariate();
    let n = x.len();
    TargetData {
        identity: DataIdentity {
            snapshot_digest: "measured-target-snapshot".into(),
            datum_ids: (0..n).map(|j| format!("target-{j}")).collect(),
        },
        rows: n,
        covariates: vec![x],
    }
}

fn gaussian_model() -> JointTransportModel {
    JointTransportModel {
        graph: TransportGraphClass::FixedDag,
        features: vec![FEATURE],
        varying: VaryingBlock::Intercept,
        sharing: SourceSharing::IndependentVaryingBlocks,
        dependence: SourceDependence::IndependentSamples,
        priors: JointPriors {
            invariant: GaussianPrior::isotropic(3, 0.0, PRIOR_VAR, PriorProvenance::Declared),
            varying: GaussianPrior::isotropic(1, 0.0, PRIOR_VAR, PriorProvenance::Declared),
        },
        max_unsupported_mass: 0.0,
        conflict_z_threshold: 3.0,
    }
}

fn learned_model() -> LearnedJointModel {
    LearnedJointModel {
        graph: TransportGraphClass::FixedDag,
        features: vec![FEATURE],
        basis_degree: 2,
        varying: VaryingBlock::Intercept,
        sharing: SourceSharing::IndependentVaryingBlocks,
        dependence: SourceDependence::IndependentSamples,
        priors: JointPriors {
            invariant: GaussianPrior::isotropic(5, 0.0, 1.0e6, PriorProvenance::Declared),
            varying: GaussianPrior::isotropic(1, 0.0, 1.0e6, PriorProvenance::Declared),
        },
        max_unsupported_mass: 0.0,
        conflict_z_threshold: 3.0,
    }
}

fn options() -> JointTransportOptions {
    JointTransportOptions { draws: DRAWS, seed: 19 }
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(19)
}

/// Gauss-Jordan inverse. The joint posterior oracle never calls the engine.
fn invert(mut a: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut inv: Vec<Vec<f64>> =
        (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for col in 0..n {
        let pivot = (col..n).max_by(|&r, &s| a[r][col].abs().total_cmp(&a[s][col].abs())).unwrap();
        a.swap(col, pivot);
        inv.swap(col, pivot);
        let scale = a[col][col];
        assert!(scale.abs() > 1e-12, "singular conjugate precision at column {col}");
        for j in 0..n {
            a[col][j] /= scale;
            inv[col][j] /= scale;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            for j in 0..n {
                a[r][j] -= factor * a[col][j];
                inv[r][j] -= factor * inv[col][j];
            }
        }
    }
    inv
}

/// Conjugate posterior of the intercept-varying Gaussian transport model.
///
/// One covariate. Parameter order is treatment, treatment-by-covariate,
/// covariate, then one intercept per source. The prior is isotropic on each block.
fn conjugate(samples: &[&Sample], theta_var: f64, gamma_var: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
    let q = 3;
    let dim = q + samples.len();
    let mut precision = vec![vec![0.0; dim]; dim];
    let mut rhs = vec![0.0; dim];
    for i in 0..q {
        precision[i][i] = 1.0 / theta_var;
    }
    for b in 0..samples.len() {
        precision[q + b][q + b] = 1.0 / gamma_var;
    }
    for (s, sample) in samples.iter().enumerate() {
        let weight = 1.0 / sample.noise;
        for i in 0..sample.y.len() {
            let a = if sample.treated[i] { 1.0 } else { 0.0 };
            let x = sample.x[i];
            let mut z = vec![0.0; dim];
            z[0] = a;
            z[1] = a * x;
            z[2] = x;
            z[q + s] = 1.0;
            for j in 0..dim {
                rhs[j] += weight * z[j] * sample.y[i];
                for k in 0..dim {
                    precision[j][k] += weight * z[j] * z[k];
                }
            }
        }
    }
    let covariance = invert(precision);
    let mean = (0..dim).map(|i| (0..dim).map(|j| covariance[i][j] * rhs[j]).sum()).collect();
    (mean, covariance)
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}

fn quadratic_form(cov: &[Vec<f64>], contrast: &[f64]) -> f64 {
    let mut total = 0.0;
    for (i, left) in contrast.iter().enumerate() {
        for (j, right) in contrast.iter().enumerate() {
            total += left * cov[i][j] * right;
        }
    }
    total
}

fn target_effect(mean: &[f64], cov: &[Vec<f64>]) -> (f64, f64) {
    let x = measured_target_covariate();
    let xbar = x.iter().sum::<f64>() / x.len() as f64;
    let mut contrast = vec![0.0; mean.len()];
    contrast[0] = 1.0;
    contrast[1] = xbar;
    (dot(&contrast, mean), quadratic_form(cov, &contrast))
}

fn fit_joint(samples: &[Sample]) -> JointTransportFit {
    let sources: Vec<SourceData> = samples
        .iter()
        .enumerate()
        .map(|(i, sample)| source_data(&format!("s{}", i + 1), sample))
        .collect();
    // The compiled `JointBayesianTransport` program gates `structural.joint_bayesian_transport` and
    // publishes through `measure`, the route's only executing entry point.
    let (_, fit, _) = antecedent::Study::compile_joint_bayesian_transport(
        proof(),
        gaussian_model(),
        sources,
        measured_target_data(),
        options(),
        &ctx(),
    )
    .unwrap_or_else(|err| panic!("joint transport program refused: {err:?}"))
    .measure(LEVEL, &ctx())
    .unwrap_or_else(|err| panic!("joint transport fit refused: {err:?}"));
    fit
}

fn linear_outcome(intercept: f64, effect: f64, slope: f64) -> impl Fn(f64, bool) -> f64 {
    move |x, treated| {
        let a = if treated { 1.0 } else { 0.0 };
        intercept + 0.5 * x + a * (effect + slope * x)
    }
}

/// Six rows `(z, x, y)`. The two scores are cell indicators, so their resampling
/// covariance is the closed multinomial formula `(E[ab] - E[a]E[b]) / n`.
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

fn row_estimator(
    id: &str,
    units: &[Arc<str>],
    score: fn((u8, u8, u8)) -> f64,
) -> ScenarioRowEstimator {
    let scores: Vec<f64> = TABLE.into_iter().map(score).collect();
    let n = scores.len();
    ScenarioRowEstimator::new(id, "snapshot:rows-v1", units.to_vec(), move |counts| {
        if counts.len() != scores.len() {
            return Err(EstimationError::unsupported("row multiplicities do not match the table"));
        }
        Ok(counts.iter().zip(&scores).map(|(c, s)| f64::from(*c) * s).sum::<f64>() / n as f64)
    })
}

#[doc = "antecedent-measurement-group 2183 once"]
#[doc = "antecedent-measurement-assay capability:structural.shared_scenario_covariance shared_scenario_covariance.1 cov.shared_scenario_covariance.not_applicable.frequentist.none.l95.shared_scenario_covariance_matches_the_multinomial.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn shared_scenario_covariance_matches_the_multinomial() {
    let units: Vec<Arc<str>> = (0..TABLE.len()).map(|i| Arc::from(format!("u{i}"))).collect();
    let family = vec![row_estimator("a", &units, score_a), row_estimator("b", &units, score_b)];
    let exact = ExactEnumerationOptions { max_compositions: 10_000, max_failure_mass: 0.0 };
    let bootstrap = SharedRowBootstrapOptions { replicates: 2, seed: 1, max_failure_fraction: 0.0 };
    let out = exact_or_bootstrap_covariance(&family, &exact, &bootstrap, &ctx())
        .unwrap_or_else(|err| panic!("scenario covariance refused: {err:?}"));
    assert_eq!(out.method, CovarianceMethod::ExactEnumeration);
    assert_eq!(out.failed_replicates, 0);
    let got = [
        out.entry(0, 0),
        out.entry(0, 1),
        out.entry(1, 0),
        out.entry(1, 1),
        out.means[0],
        out.means[1],
        out.failed_mass,
    ];
    let want = [
        (multinomial_covariance(score_a, score_a), 1e-12),
        (multinomial_covariance(score_a, score_b), 1e-12),
        (multinomial_covariance(score_b, score_a), 1e-12),
        (multinomial_covariance(score_b, score_b), 1e-12),
        (TABLE.into_iter().map(score_a).sum::<f64>() / TABLE.len() as f64, 1e-12),
        (TABLE.into_iter().map(score_b).sum::<f64>() / TABLE.len() as f64, 1e-12),
        (0.0, 0.0),
    ];
    score_exact(
        "structural.shared_scenario_covariance",
        "shared_scenario_covariance.1",
        "shared_scenario_covariance_matches_the_multinomial",
        "shared_scenario_covariance",
        "cov.shared_scenario_covariance.not_applicable.frequentist.none.l95.shared_scenario_covariance_matches_the_multinomial.v2_validation_not_applicable.hand_value",
        TABLE.len() as u64,
        None,
        &got,
        &want,
    );
}

/// The six-row table and the two empirical-proportion scores of
/// [`shared_scenario_covariance_matches_the_multinomial`] as a declared covariance
/// specification, enumerated exactly.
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

/// Score a published scenario covariance against the closed-form multinomial moments.
fn score_published_covariance(test: &'static str, record: &str, out: &ScenarioCovariance) {
    assert_eq!(out.failed_replicates, 0);
    let got = [
        out.entry(0, 0),
        out.entry(0, 1),
        out.entry(1, 0),
        out.entry(1, 1),
        out.means[0],
        out.means[1],
    ];
    let want = [
        (multinomial_covariance(score_a, score_a), 1e-12),
        (multinomial_covariance(score_a, score_b), 1e-12),
        (multinomial_covariance(score_b, score_a), 1e-12),
        (multinomial_covariance(score_b, score_b), 1e-12),
        (TABLE.into_iter().map(score_a).sum::<f64>() / TABLE.len() as f64, 1e-12),
        (TABLE.into_iter().map(score_b).sum::<f64>() / TABLE.len() as f64, 1e-12),
    ];
    score_exact(
        "structural.shared_scenario_covariance",
        "shared_scenario_covariance.1",
        test,
        "shared_scenario_covariance",
        record,
        TABLE.len() as u64,
        None,
        &got,
        &want,
    );
}

#[doc = "antecedent-measurement-group 2495 once"]
#[doc = "antecedent-measurement-assay capability:structural.shared_scenario_covariance shared_scenario_covariance.1 cov.shared_scenario_covariance.not_applicable.frequentist.none.l95.compiled_scenario_covariance_matches_the_multinomial.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn compiled_scenario_covariance_matches_the_multinomial() {
    let out = Study::compile_scenario_covariance(covariance_spec(), &ctx())
        .unwrap()
        .covariance(&ctx())
        .unwrap_or_else(|err| panic!("scenario covariance refused: {err:?}"));
    score_published_covariance(
        "compiled_scenario_covariance_matches_the_multinomial",
        "cov.shared_scenario_covariance.not_applicable.frequentist.none.l95.compiled_scenario_covariance_matches_the_multinomial.v2_validation_not_applicable.hand_value",
        &out,
    );
}

#[doc = "antecedent-measurement-group 2496 once"]
#[doc = "antecedent-measurement-assay capability:structural.shared_scenario_covariance shared_scenario_covariance.1 cov.shared_scenario_covariance.not_applicable.frequentist.none.l95.declared_scenario_covariance_matches_the_multinomial.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn declared_scenario_covariance_matches_the_multinomial() {
    antecedent::evidence_unit!("capability", "structural.declared_scenario_covariance");
    let out = StudyBuilder::scenario_shared_covariance(&covariance_spec(), &ctx())
        .unwrap_or_else(|err| panic!("scenario covariance refused: {err:?}"));
    score_published_covariance(
        "declared_scenario_covariance_matches_the_multinomial",
        "cov.shared_scenario_covariance.not_applicable.frequentist.none.l95.declared_scenario_covariance_matches_the_multinomial.v2_validation_not_applicable.hand_value",
        &out,
    );
}

#[doc = "antecedent-measurement-group 2184 once"]
#[doc = "antecedent-measurement-assay capability:structural.joint_bayesian_transport joint_bayesian_transport.1 cov.joint_bayesian_transport.not_applicable.frequentist.none.l95.joint_bayesian_posterior_matches_the_conjugate.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_bayesian_posterior_matches_the_conjugate() {
    let rows = sample(ROWS_N, 0, 1.0, linear_outcome(1.0, 2.0, 0.3));
    let (mean, cov) = conjugate(&[&rows], PRIOR_VAR, PRIOR_VAR);
    let (effect, variance) = target_effect(&mean, &cov);
    let fit = fit_joint(&[rows]);
    assert_eq!(fit.posterior_mean.len(), mean.len());
    assert_eq!(fit.draws.n_draws, DRAWS);
    let mut got = fit.posterior_mean.clone();
    got.extend_from_slice(&fit.posterior_covariance);
    got.push(fit.target_effect_mean);
    got.push(fit.target_effect_variance);
    got.push(fit.effect_covariance[fit.effect_covariance.len() - 1]);
    got.push(fit.draws.n_draws as f64);
    let mut want: Vec<(f64, f64)> = mean.iter().map(|value| (*value, 1e-8)).collect();
    for row in &cov {
        want.extend(row.iter().map(|value| (*value, 1e-8)));
    }
    want.extend([(effect, 1e-8), (variance, 1e-8), (variance, 1e-8), (DRAWS as f64, 0.0)]);
    score_exact(
        "structural.joint_bayesian_transport",
        "joint_bayesian_transport.1",
        "joint_bayesian_posterior_matches_the_conjugate",
        "joint_bayesian_transport",
        "cov.joint_bayesian_transport.not_applicable.frequentist.none.l95.joint_bayesian_posterior_matches_the_conjugate.v2_validation_not_applicable.hand_value",
        ROWS_N as u64,
        Some(u32::try_from(DRAWS).unwrap()),
        &got,
        &want,
    );
}

#[doc = "antecedent-measurement-group 2185 once"]
#[doc = "antecedent-measurement-assay capability:structural.joint_bayesian_transport joint_bayesian_transport.2 cov.joint_bayesian_diagnostics.not_applicable.frequentist.none.l95.joint_bayesian_disagreement_matches_the_source_posteriors.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_bayesian_disagreement_matches_the_source_posteriors() {
    let left = sample(ROWS_N, 0, 1.0, linear_outcome(1.0, 2.0, 0.3));
    let right = sample(ROWS_N, 3, 1.0, linear_outcome(1.0, 0.0, 0.3));
    let (mean_l, cov_l) = conjugate(&[&left], PRIOR_VAR, PRIOR_VAR);
    let (mean_r, cov_r) = conjugate(&[&right], PRIOR_VAR, PRIOR_VAR);
    let (effect_l, var_l) = target_effect(&mean_l, &cov_l);
    let (effect_r, var_r) = target_effect(&mean_r, &cov_r);
    let z = (effect_l - effect_r) / (var_l + var_r).sqrt();
    let fit = fit_joint(&[left, right]);
    let disagreement = &fit.diagnostics.disagreement;
    assert_eq!(disagreement.per_source.len(), 2);
    assert_eq!(disagreement.pairs.len(), 1);
    assert!((disagreement.per_source[0].mean - effect_l).abs() < 1e-8);
    assert!((disagreement.per_source[1].mean - effect_r).abs() < 1e-8);
    assert!(fit.diagnostics.r_hat.is_none(), "exact iid draws report no split r-hat");
    let got = [
        disagreement.pairs[0].z,
        disagreement.max_abs_z,
        f64::from(u8::from(disagreement.flagged)),
        fit.diagnostics.effective_sample_size,
    ];
    let want = [
        (z, 1e-8),
        (z.abs(), 1e-8),
        (f64::from(u8::from(z.abs() > 3.0)), 0.0),
        (DRAWS as f64, 0.0),
    ];
    score_exact(
        "structural.joint_bayesian_transport",
        "joint_bayesian_transport.2",
        "joint_bayesian_disagreement_matches_the_source_posteriors",
        "joint_bayesian_diagnostics",
        "cov.joint_bayesian_diagnostics.not_applicable.frequentist.none.l95.joint_bayesian_disagreement_matches_the_source_posteriors.v2_validation_not_applicable.hand_value",
        (ROWS_N * 2) as u64,
        Some(u32::try_from(DRAWS).unwrap()),
        &got,
        &want,
    );
}

#[doc = "antecedent-measurement-group 2186 once"]
#[doc = "antecedent-measurement-assay capability:structural.learned_joint_transport learned_joint_transport.1 cov.learned_joint_transport.not_applicable.frequentist.none.l95.learned_joint_posterior_matches_the_quadratic_truth.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn learned_joint_posterior_matches_the_quadratic_truth() {
    // Noise-free rows whose mean is inside the degree-2 basis. A weak prior and a
    // declared noise of 1e-4 pin the posterior on that mechanism.
    let rows = sample(ROWS_N, 0, 1.0e-4, |x, treated| {
        let a = if treated { 1.0 } else { 0.0 };
        1.0 + 0.5 * x + 0.4 * x * x + a * (2.0 + 1.5 * x + 1.2 * x * x)
    });
    let source = source_data("s1", &rows);
    // The compiled `LearnedJointTransport` program, which gates `structural.learned_joint_transport`
    // and fits through the producer the public route calls.
    let (_, fit) = antecedent::Study::compile_learned_joint_transport(
        proof(),
        learned_model(),
        vec![source],
        target_data(),
        options(),
        &ctx(),
    )
    .unwrap_or_else(|err| panic!("learned joint program refused: {err:?}"))
    .fit(&ctx())
    .unwrap_or_else(|err| panic!("learned joint fit refused: {err:?}"));
    let coefficient = |fit: &LearnedJointFit, name: &str| -> f64 {
        let index = fit
            .parameter_names
            .iter()
            .position(|candidate| candidate == name)
            .unwrap_or_else(|| panic!("missing {name} in {:?}", fit.parameter_names));
        fit.posterior_mean[index]
    };
    let x = target_covariate();
    let truth = x.iter().map(|z| 2.0 + 1.5 * z + 1.2 * z * z).sum::<f64>() / x.len() as f64;
    assert!(fit.target_effect_variance > 0.0 && fit.target_effect_variance < 1.0e-4);
    assert_eq!(fit.draws.n_draws, DRAWS);
    let names = [
        ("theta.treatment", 2.0),
        ("theta.treatment:x1", 1.5),
        ("theta.treatment:x1^2", 1.2),
        ("theta.x1", 0.5),
        ("theta.x1^2", 0.4),
        ("gamma.s1.intercept", 1.0),
    ];
    let mut got: Vec<f64> = names.iter().map(|(name, _)| coefficient(&fit, name)).collect();
    got.push(fit.target_effect_mean);
    got.push(fit.draws.n_draws as f64);
    let mut want: Vec<(f64, f64)> = names.iter().map(|(_, value)| (*value, 1e-5)).collect();
    want.push((truth, 1e-5));
    want.push((DRAWS as f64, 0.0));
    score_exact(
        "structural.learned_joint_transport",
        "learned_joint_transport.1",
        "learned_joint_posterior_matches_the_quadratic_truth",
        "learned_joint_transport",
        "cov.learned_joint_transport.not_applicable.frequentist.none.l95.learned_joint_posterior_matches_the_quadratic_truth.v2_validation_not_applicable.hand_value",
        ROWS_N as u64,
        Some(u32::try_from(DRAWS).unwrap()),
        &got,
        &want,
    );
}

// -- interval coverage ----------------------------------------------------------------------------

const PERCENTILE: &str = "percentile_bootstrap";
/// Bootstrap replicates per execution: the replicate floor of the smoothed-dose and learned cells.
const BOOTSTRAP: u32 = 199;

/// One replicate's reported interval and the truth it is scored against.
struct Covered {
    band: (f64, f64),
    truth: f64,
    rows: u64,
    replicates: Option<u32>,
    draws: Option<u32>,
}

/// Score repeated-sampling coverage of one interval product. A replicate that refuses or
/// withholds its interval is a skip and counts as a miss.
#[allow(clippy::too_many_arguments, reason = "one record key, one product and its construction")]
fn score_coverage(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    dgp: &'static str,
    interval: &'static str,
    record: &str,
    construction: &Construction,
    runs: Vec<Option<Covered>>,
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval }, LEVEL)
        .measures("capability", unit)
        .for_product(product);
    let mut bound = false;
    for run in runs {
        match run {
            Some(run) => {
                tally.bind_validation(
                    construction,
                    ScopeFacts {
                        row_count: run.rows,
                        replicates_ok: run.replicates,
                        posterior_draws: run.draws,
                        unidentified_mass: 0.0,
                    },
                    "not_applicable",
                );
                bound = true;
                tally.record(Some(run.band), run.truth);
            }
            None => tally.skip(),
        }
    }
    assert!(bound, "{test}: no replicate returned an interval");
    assert_eq!(tally.record_id().as_deref(), Some(record));
    tally.assert();
}

// -- smoothed dose response with declared rows ---------------------------------------------------

/// Expected trial and target rows of one smoothed-dose dataset.
const DOSE_TRIAL: usize = 1200;
const DOSE_TARGET: usize = 900;
/// Bandwidth and the scored grid dose.
const DOSE_H: f64 = 0.5;
const DOSE_AT: f64 = 2.0;
/// Rows per declared cluster.
const CLUSTER_ROWS: usize = 6;
/// Autoregressive coefficient of the serial covariate and noise, and the declared lag: blocks
/// of `lag + 1 = 7` rows carry `0.5^7` of the correlation across a block boundary.
const SERIAL_AR: f64 = 0.5;
const SERIAL_LAG: u32 = 6;
/// Mean shift of the sampled target covariate that the declared weights undo.
const TILT: f64 = 0.4;

/// The declared-row publishers of the smoothed dose response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeclaredRows {
    Weighted,
    Clustered,
    ClusteredWeighted,
    Serial,
    SerialWeighted,
}

impl DeclaredRows {
    const fn unit(self) -> &'static str {
        match self {
            Self::Weighted => "design_based.smoothed_dose_weighted",
            Self::Clustered => "design_based.smoothed_dose_clustered",
            Self::ClusteredWeighted => "design_based.smoothed_dose_clustered_weighted",
            Self::Serial => "design_based.smoothed_dose_serial",
            Self::SerialWeighted => "design_based.smoothed_dose_serial_weighted",
        }
    }

    const fn product(self) -> &'static str {
        match self {
            Self::Weighted => "transport.smoothed_dose_response.weighted.percentile_interval",
            Self::Clustered => "transport.smoothed_dose_response.clustered.percentile_interval",
            Self::ClusteredWeighted => {
                "transport.smoothed_dose_response.clustered_weighted.percentile_interval"
            }
            Self::Serial => "transport.smoothed_dose_response.serial.percentile_interval",
            Self::SerialWeighted => {
                "transport.smoothed_dose_response.serial_weighted.percentile_interval"
            }
        }
    }

    const fn dgp(self) -> &'static str {
        match self {
            Self::Weighted => "smoothed_dose_tilted_target_with_density_ratio_weights",
            Self::Clustered => "smoothed_dose_shared_cluster_components",
            Self::ClusteredWeighted => "smoothed_dose_shared_cluster_components_tilted_target",
            Self::Serial => "smoothed_dose_autoregressive_rows",
            Self::SerialWeighted => "smoothed_dose_autoregressive_rows_tilted_target",
        }
    }

    const fn weighted(self) -> bool {
        matches!(self, Self::Weighted | Self::ClusteredWeighted | Self::SerialWeighted)
    }

    const fn clustered(self) -> bool {
        matches!(self, Self::Clustered | Self::ClusteredWeighted)
    }

    const fn serial(self) -> bool {
        matches!(self, Self::Serial | Self::SerialWeighted)
    }

    const fn dependence(self) -> &'static str {
        if self.clustered() {
            "cluster"
        } else if self.serial() {
            "block"
        } else {
            "iid"
        }
    }
}

/// One nested-cohort dataset of the quadratic smoothed-dose law with declared rows.
///
/// The covariate and outcome noise have unit marginal variance in every design: independent
/// draws, an equal split between a shared cluster component and an own component, or a
/// stationary AR(1) in row order. The trial law of `z` is `N(0, 1)` and the target law
/// `N(0.3, 1)`, so the population smoothed target is `Scenario::Good.truth`. With weights the
/// target rows are sampled from `N(0.3 + TILT, 1)` and weighted by the density ratio
/// `exp(-TILT (z - 0.3) + TILT^2 / 2)`, which restores the target law; trial rows weigh one.
fn declared_dose_rows(rows: DeclaredRows, seed: u64) -> SmoothedDoseInput {
    let mut stream = smoothed_dgp::Stream(stream_seed(seed, 0xDEC1));
    let (mean, _) = smoothed_dgp::Scenario::Good.target_law();
    let total = DOSE_TRIAL + DOSE_TARGET;
    let p_trial = DOSE_TRIAL as f64 / total as f64;
    let innovation = (1.0 - SERIAL_AR * SERIAL_AR).sqrt();
    let half = 0.5_f64.sqrt();
    let (mut covariate_state, mut noise_state) = (stream.normal(), stream.normal());
    let (mut cluster_covariate, mut cluster_noise) = (0.0, 0.0);
    let (mut z, mut y, mut a, mut density, mut source) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut weights, mut groups) = (Vec::new(), Vec::new());
    for row in 0..total {
        let (covariate_noise, outcome_noise) = if rows.clustered() {
            if row % CLUSTER_ROWS == 0 {
                cluster_covariate = stream.normal();
                cluster_noise = stream.normal();
            }
            (
                half * cluster_covariate + half * stream.normal(),
                half * cluster_noise + half * stream.normal(),
            )
        } else if rows.serial() {
            covariate_state = SERIAL_AR * covariate_state + innovation * stream.normal();
            noise_state = SERIAL_AR * noise_state + innovation * stream.normal();
            (covariate_state, noise_state)
        } else {
            (stream.normal(), stream.normal())
        };
        let in_trial = stream.uniform() < p_trial;
        let shift = if rows.weighted() { TILT } else { 0.0 };
        let covariate = if in_trial { covariate_noise } else { mean + shift + covariate_noise };
        let weight = if in_trial || !rows.weighted() {
            1.0
        } else {
            (-TILT * (covariate - mean) + 0.5 * TILT * TILT).exp()
        };
        if in_trial {
            let dose = stream.dose(covariate);
            a.push(dose);
            density.push(smoothed_dgp::dose_density(dose, covariate));
            y.push(
                smoothed_dgp::mean_outcome(smoothed_dgp::Scenario::Good, dose, covariate)
                    + outcome_noise,
            );
        } else {
            a.push(0.0);
            density.push(0.0);
            y.push(0.0);
        }
        z.push(covariate);
        source.push(in_trial);
        weights.push(weight);
        groups.push(u32::try_from(row / CLUSTER_ROWS).expect("cluster ids fit u32"));
    }
    SmoothedDoseInput {
        features: vec![0],
        covariates: vec![z],
        outcome: y,
        dose: a,
        dose_density: density,
        source,
        sampling: TrialSampling::NestedCohort,
        sampling_weights: rows.weighted().then_some(weights),
        cluster: rows.clustered().then_some(groups),
        serial_lag: rows.serial().then_some(SERIAL_LAG),
    }
}

fn dose_construction(unit: &str, dependence: &str) -> Construction {
    Construction {
        query: "ClassicalTransport".into(),
        graph_class: "Admg".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "transport.smoothed_dose_transport_aipw".into(),
        interval_method: PERCENTILE.into(),
        se_kind: "percentile".into(),
        dependence: dependence.into(),
        posterior: String::new(),
        functional: "smoothed_dose_response".into(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    }
}

/// One execution of the public interval route on declared rows, at the scored dose.
fn declared_dose_interval(rows: DeclaredRows, rep: u64) -> Option<Covered> {
    let (diagram, names) = smoothed_dgp::diagram();
    let input = declared_dose_rows(rows, rep);
    let count = input.outcome.len() as u64;
    let options = SmoothedDoseOptions {
        folds: 3,
        bootstrap: BOOTSTRAP,
        coverage_level: LEVEL,
        ..SmoothedDoseOptions::default()
    };
    let ctx = ExecutionContext::for_tests(rep);
    let run = StudyBuilder::smoothed_dose_transport(
        diagram,
        smoothed_dgp::query(&[DOSE_AT], DOSE_H),
        input,
        options,
        names,
        &ctx,
    )
    .and_then(|prepared| prepared.interval(&ctx))
    .ok()?;
    assert_eq!(run.unit().as_str(), rows.unit(), "the declared rows select their publisher");
    let band = run.intervals().first().copied().flatten()?;
    Some(Covered {
        band,
        truth: smoothed_dgp::Scenario::Good.truth(DOSE_AT, DOSE_H),
        rows: count,
        replicates: u32::try_from(run.replicates().len()).ok(),
        draws: None,
    })
}

fn cover_declared_dose(rows: DeclaredRows, test: &'static str, record: &str) {
    let runs = map_replicates(n_sim(), |rep| declared_dose_interval(rows, rep));
    score_coverage(
        rows.unit(),
        rows.product(),
        test,
        rows.dgp(),
        PERCENTILE,
        record,
        &dose_construction(rows.unit(), rows.dependence()),
        runs,
    );
}

#[doc = "antecedent-measurement-group 2268 once"]
#[doc = "antecedent-measurement-assay capability:design_based.smoothed_dose_weighted transport.smoothed_dose_response.weighted.percentile_interval cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.weighted_smoothed_dose_interval_covers_the_tilted_target.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn weighted_smoothed_dose_interval_covers_the_tilted_target() {
    cover_declared_dose(
        DeclaredRows::Weighted,
        "weighted_smoothed_dose_interval_covers_the_tilted_target",
        "cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.weighted_smoothed_dose_interval_covers_the_tilted_target.v2_validation_not_applicable",
    );
}

#[doc = "antecedent-measurement-group 2269 once"]
#[doc = "antecedent-measurement-assay capability:design_based.smoothed_dose_clustered transport.smoothed_dose_response.clustered.percentile_interval cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.clustered_smoothed_dose_interval_covers_the_target.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn clustered_smoothed_dose_interval_covers_the_target() {
    cover_declared_dose(
        DeclaredRows::Clustered,
        "clustered_smoothed_dose_interval_covers_the_target",
        "cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.clustered_smoothed_dose_interval_covers_the_target.v2_validation_not_applicable",
    );
}

#[doc = "antecedent-measurement-group 2270 once"]
#[doc = "antecedent-measurement-assay capability:design_based.smoothed_dose_clustered_weighted transport.smoothed_dose_response.clustered_weighted.percentile_interval cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.clustered_weighted_smoothed_dose_interval_covers_the_tilted_target.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn clustered_weighted_smoothed_dose_interval_covers_the_tilted_target() {
    cover_declared_dose(
        DeclaredRows::ClusteredWeighted,
        "clustered_weighted_smoothed_dose_interval_covers_the_tilted_target",
        "cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.clustered_weighted_smoothed_dose_interval_covers_the_tilted_target.v2_validation_not_applicable",
    );
}

#[doc = "antecedent-measurement-group 2271 once"]
#[doc = "antecedent-measurement-assay capability:design_based.smoothed_dose_serial transport.smoothed_dose_response.serial.percentile_interval cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.serial_smoothed_dose_interval_covers_the_target.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn serial_smoothed_dose_interval_covers_the_target() {
    cover_declared_dose(
        DeclaredRows::Serial,
        "serial_smoothed_dose_interval_covers_the_target",
        "cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.serial_smoothed_dose_interval_covers_the_target.v2_validation_not_applicable",
    );
}

#[doc = "antecedent-measurement-group 2272 once"]
#[doc = "antecedent-measurement-assay capability:design_based.smoothed_dose_serial_weighted transport.smoothed_dose_response.serial_weighted.percentile_interval cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.serial_weighted_smoothed_dose_interval_covers_the_tilted_target.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn serial_weighted_smoothed_dose_interval_covers_the_tilted_target() {
    cover_declared_dose(
        DeclaredRows::SerialWeighted,
        "serial_weighted_smoothed_dose_interval_covers_the_tilted_target",
        "cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.serial_weighted_smoothed_dose_interval_covers_the_tilted_target.v2_validation_not_applicable",
    );
}

// -- smoothed dose outcome posterior --------------------------------------------------------------

const POSTERIOR_DRAWS: usize = 2000;

/// The declared Gaussian outcome posterior on independent samples. Its estimand is the smoothed
/// target standardized over the observed target rows, `a^2 + h^2 / 5 + mean_T(z) (1 + a / 2)`,
/// computed from the rows. The known residual variance is the generating one.
fn outcome_posterior_interval(rep: u64) -> Option<Covered> {
    let input = smoothed_dgp::draw(
        smoothed_dgp::Design::IndependentSamples,
        smoothed_dgp::Scenario::Good,
        DOSE_TRIAL,
        DOSE_TARGET,
        stream_seed(rep, 0x0B05),
    );
    let target: Vec<f64> = input.covariates[0]
        .iter()
        .zip(&input.source)
        .filter_map(|(z, in_trial)| (!*in_trial).then_some(*z))
        .collect();
    let target_mean = target.iter().sum::<f64>() / target.len() as f64;
    let count = input.outcome.len() as u64;
    let (diagram, names) = smoothed_dgp::diagram();
    let ctx = ExecutionContext::for_tests(rep);
    let prepared = StudyBuilder::smoothed_dose_transport(
        diagram,
        smoothed_dgp::query(&[DOSE_AT], DOSE_H),
        input,
        SmoothedDoseOptions { folds: 3, ..SmoothedDoseOptions::default() },
        names,
        &ctx,
    )
    .ok()?;
    let model = SmoothedDosePosteriorModelWire {
        basis: DoseBasis::default(),
        intercept_scale: 10.0,
        coefficient_scale: 10.0,
        residual: ResidualPriorWire::KnownVariance(1.0),
        min_local_rows: 50,
        draws: POSTERIOR_DRAWS,
        seed: stream_seed(rep, 0x0B06),
    };
    let posterior = prepared.posterior_with_context(model, &ctx).ok()?;
    assert_eq!(
        posterior.unit().map(antecedent::support::UnitId::as_str),
        Some("design_based.smoothed_dose_outcome_posterior")
    );
    let result = posterior.result();
    let band = (*result.lower.first()?, *result.upper.first()?);
    Some(Covered {
        band,
        truth: DOSE_AT * DOSE_AT + DOSE_H * DOSE_H / 5.0 + target_mean * (1.0 + DOSE_AT / 2.0),
        rows: count,
        replicates: None,
        draws: u32::try_from(POSTERIOR_DRAWS).ok(),
    })
}

#[doc = "antecedent-measurement-group 2273 once"]
#[doc = "antecedent-measurement-assay capability:design_based.smoothed_dose_outcome_posterior transport.smoothed_dose_response.outcome_posterior.credible_interval cov.classical_transport.admg.bayesian.posterior_quantile.l95.outcome_posterior_interval_covers_the_smoothed_target.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn outcome_posterior_interval_covers_the_smoothed_target() {
    let unit = "design_based.smoothed_dose_outcome_posterior";
    let construction = Construction {
        query: "ClassicalTransport".into(),
        graph_class: "Admg".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Bayesian".into(),
        estimator: "transport.smoothed_dose_posterior".into(),
        interval_method: "posterior_quantile".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: "conjugate_normal".into(),
        functional: "smoothed_dose_response".into(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let runs = map_replicates(n_sim(), outcome_posterior_interval);
    score_coverage(
        unit,
        "transport.smoothed_dose_response.outcome_posterior.credible_interval",
        "outcome_posterior_interval_covers_the_smoothed_target",
        "smoothed_dose_independent_samples_quadratic_curve_known_variance",
        "posterior_quantile",
        "cov.classical_transport.admg.bayesian.posterior_quantile.l95.outcome_posterior_interval_covers_the_smoothed_target.v2_validation_not_applicable",
        &construction,
        runs,
    );
}

// -- learned trial transport ---------------------------------------------------------------------

/// Trial and target rows of one learned-trial coverage dataset.
const LEARNED_TRIAL: usize = 300;
const LEARNED_TARGET: usize = 200;

fn learned_options(bootstrap: u32) -> LearnedContinuousOptions {
    LearnedContinuousOptions {
        outcome: LearnerSpec::Linear(LinearSpec::default()),
        folds: 3,
        bootstrap,
        coverage_level: LEVEL,
        ..LearnedContinuousOptions::default()
    }
}

fn learned_construction(unit: &str) -> Construction {
    Construction {
        query: "ClassicalTransport".into(),
        graph_class: "Admg".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "transport.learned_trial_aipw".into(),
        interval_method: PERCENTILE.into(),
        se_kind: "percentile".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "target_mean_contrast".into(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    }
}

/// The joint outer-refit bootstrap interval of the learned continuous facade on a nested cohort
/// of the `Good` law, whose target mean contrast is exactly 2.5.
fn learned_continuous_band(rep: u64) -> Option<Covered> {
    let (diagram, query, names) = learned_dgp::graph();
    let input = learned_dgp::draw(
        learned_dgp::Design::NestedCohort,
        learned_dgp::Scenario::Good,
        LEARNED_TRIAL,
        LEARNED_TARGET,
        stream_seed(rep, 0x4C43),
    );
    let rows = input.outcome.len() as u64;
    let ctx = ExecutionContext::for_tests(rep);
    let run = StudyBuilder::learned_continuous_transport(
        diagram,
        query,
        input,
        learned_options(BOOTSTRAP),
        names,
        &ctx,
    )
    .and_then(|prepared| prepared.bootstrap_interval(&ctx))
    .ok()?;
    Some(Covered {
        band: run.interval()?,
        truth: learned_dgp::Scenario::Good.truth(),
        rows,
        replicates: u32::try_from(run.replicates().len()).ok(),
        draws: None,
    })
}

#[doc = "antecedent-measurement-group 2274 once"]
#[doc = "antecedent-measurement-assay capability:design_based.learned_continuous_trial_bootstrap transport.learned_continuous_trial.bootstrap_interval.percentile_interval cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.learned_continuous_bootstrap_interval_covers_the_contrast.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn learned_continuous_bootstrap_interval_covers_the_contrast() {
    let unit = "design_based.learned_continuous_trial_bootstrap";
    let runs = map_replicates(n_sim(), learned_continuous_band);
    score_coverage(
        unit,
        "transport.learned_continuous_trial.bootstrap_interval.percentile_interval",
        "learned_continuous_bootstrap_interval_covers_the_contrast",
        "learned_continuous_nested_cohort_good_overlap",
        PERCENTILE,
        "cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.learned_continuous_bootstrap_interval_covers_the_contrast.v2_validation_not_applicable",
        &learned_construction(unit),
        runs,
    );
}

/// The learned trial facade with a bootstrap request, on independent samples of the `Good` law.
fn learned_trial_band(rep: u64) -> Option<Covered> {
    let (diagram, query, _) = learned_dgp::graph();
    let input = learned_dgp::draw(
        learned_dgp::Design::IndependentSamples,
        learned_dgp::Scenario::Good,
        LEARNED_TRIAL,
        LEARNED_TARGET,
        stream_seed(rep, 0x4C44),
    );
    let rows = input.outcome.len() as u64;
    let ctx = ExecutionContext::for_tests(rep);
    let result = StudyBuilder::learned_trial_transport(
        diagram,
        query,
        input,
        learned_options(0).trial_options(BOOTSTRAP),
        &ctx,
    )
    .and_then(|prepared| prepared.estimate(&ctx))
    .ok()?;
    let fit = result.estimate();
    Some(Covered {
        band: fit.interval?,
        truth: learned_dgp::Scenario::Good.truth(),
        rows,
        replicates: u32::try_from(fit.replicates.len()).ok(),
        draws: None,
    })
}

#[doc = "antecedent-measurement-group 2275 once"]
#[doc = "antecedent-measurement-assay capability:design_based.learned_trial_aipw_bootstrap transport.learned_trial_aipw.bootstrap.percentile_interval cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.learned_trial_bootstrap_interval_covers_the_contrast.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn learned_trial_bootstrap_interval_covers_the_contrast() {
    let unit = "design_based.learned_trial_aipw_bootstrap";
    let runs = map_replicates(n_sim(), learned_trial_band);
    score_coverage(
        unit,
        "transport.learned_trial_aipw.bootstrap.percentile_interval",
        "learned_trial_bootstrap_interval_covers_the_contrast",
        "learned_continuous_independent_samples_good_overlap",
        PERCENTILE,
        "cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.learned_trial_bootstrap_interval_covers_the_contrast.v2_validation_not_applicable",
        &learned_construction(unit),
        runs,
    );
}

#[doc = "antecedent-measurement-group 2276 once"]
#[doc = "antecedent-measurement-assay capability:design_based.learned_trial_aipw_point transport.learned_trial_aipw.point.mean_contrast cov.learned_trial_aipw_point.not_applicable.frequentist.none.l95.learned_trial_point_matches_the_known_contrast.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn learned_trial_point_matches_the_known_contrast() {
    // Independent samples of 20 000 trial and 15 000 target rows. Both nuisance families are
    // correctly specified, the target contrast is exactly 2.5 and the standard error of the
    // augmented estimate is about 0.02; the tolerance is five of those.
    let (trial, target) = (20_000, 15_000);
    let (diagram, query, _) = learned_dgp::graph();
    let input = learned_dgp::draw(
        learned_dgp::Design::IndependentSamples,
        learned_dgp::Scenario::Good,
        trial,
        target,
        0x4C45,
    );
    let ctx = ctx();
    let result = StudyBuilder::learned_trial_transport(
        diagram,
        query,
        input,
        learned_options(0).trial_options(0),
        &ctx,
    )
    .and_then(|prepared| prepared.estimate(&ctx))
    .unwrap_or_else(|err| panic!("learned trial point refused: {err:?}"));
    let fit = result.estimate();
    assert!(fit.interval.is_none(), "a point request attaches no interval");
    score_exact(
        "design_based.learned_trial_aipw_point",
        "transport.learned_trial_aipw.point.mean_contrast",
        "learned_trial_point_matches_the_known_contrast",
        "learned_trial_aipw_point",
        "cov.learned_trial_aipw_point.not_applicable.frequentist.none.l95.learned_trial_point_matches_the_known_contrast.v2_validation_not_applicable.hand_value",
        (trial + target) as u64,
        None,
        &[fit.estimate],
        &[(learned_dgp::Scenario::Good.truth(), 0.1)],
    );
}

#[doc = "antecedent-measurement-group 2329 once"]
#[doc = "antecedent-measurement-assay capability:design_based.learned_continuous_trial_point transport.learned_continuous_trial.point.mean_contrast cov.learned_continuous_point.not_applicable.frequentist.none.l95.learned_continuous_point_matches_the_known_contrast.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn learned_continuous_point_matches_the_known_contrast() {
    // A nested cohort of 35 000 rows, 20 000 expected in the trial. Both nuisance families are
    // correctly specified (the outcome is linear in z within each arm, and the trial and
    // target covariate laws N(0, 1) and N(0.5, 1) differ by a log-odds linear in z), so the
    // target contrast is E[2 + z] = 2.5 under N(0.5, 1). The standard error of the augmented
    // estimate is about 0.02 at this size; the tolerance is five of those.
    let (trial, target) = (20_000, 15_000);
    let (diagram, query, names) = learned_dgp::graph();
    let input = learned_dgp::draw(
        learned_dgp::Design::NestedCohort,
        learned_dgp::Scenario::Good,
        trial,
        target,
        0x4C46,
    );
    let rows = input.outcome.len() as u64;
    let ctx = ctx();
    let result = StudyBuilder::learned_continuous_transport(
        diagram,
        query,
        input,
        learned_options(0),
        names,
        &ctx,
    )
    .and_then(|prepared| prepared.estimate(&ctx))
    .unwrap_or_else(|err| panic!("learned continuous point refused: {err:?}"));
    assert_eq!(result.publication_unit(), Some("design_based.learned_continuous_trial_point"));
    let fit = result.estimate();
    score_exact(
        "design_based.learned_continuous_trial_point",
        "transport.learned_continuous_trial.point.mean_contrast",
        "learned_continuous_point_matches_the_known_contrast",
        "learned_continuous_point",
        "cov.learned_continuous_point.not_applicable.frequentist.none.l95.learned_continuous_point_matches_the_known_contrast.v2_validation_not_applicable.hand_value",
        rows,
        None,
        &[fit.estimate],
        &[(learned_dgp::Scenario::Good.truth(), 0.1)],
    );
}

// -- whole-unit dependent temporal interval -------------------------------------------------------

/// Independent units of the dependent-interval design.
const TEMPORAL_UNITS: usize = 100;
/// Whole-unit bootstrap replicates of the measured protocol.
const TEMPORAL_REPLICATES: usize = 500;
/// The marginalized response under do(0, 0) with target initial-state law (0.3, 0.7).
///
/// Every unit carries each of the 16 binary (s0, a1, l2, a2) histories once, so the
/// intermediate state is 0 or 1 with probability 1/2 given (s0, a1). Under do(0, 0) the
/// history mean is 0.3 + 0.1 l2 + 0.1 s0 + 0.2 s0 l2 (the unit shock and history noise are
/// mean zero): 0.35 at s0 = 0 and 0.55 at s0 = 1, so 0.3 * 0.35 + 0.7 * 0.55 = 0.49.
const TEMPORAL_TRUTH: f64 = 0.49;

/// One panel: a shared +-0.2 unit shock (probability 1/2 each) gives within-unit dependence,
/// and each history adds independent N(0, 0.1^2) noise.
fn temporal_units(n: usize, seed: u64) -> Vec<UnitHistories> {
    let mut coin = uniform(seed, 0x7E31);
    let mut noise = gaussian(stream_seed(seed, 0x7E32));
    (0..n)
        .map(|unit| {
            let shock = if coin() < 0.5 { 0.2 } else { -0.2 };
            let mut histories = Vec::with_capacity(16);
            for s0 in 0..2u32 {
                for a1 in 0..2u32 {
                    for l2 in 0..2u32 {
                        for a2 in 0..2u32 {
                            let base = 0.3
                                + 0.1 * f64::from(l2)
                                + 0.1 * f64::from(s0)
                                + 0.2 * f64::from(s0 * l2)
                                + 0.05 * f64::from(a1 + a2);
                            histories.push(SequenceHistory::two_step(
                                histories.len() as u64,
                                s0,
                                a1,
                                l2,
                                a2,
                                base + shock + 0.1 * noise(),
                            ));
                        }
                    }
                }
            }
            UnitHistories { unit_id: unit as u64, histories }
        })
        .collect()
}

/// The studentized whole-unit interval the compiled `TemporalDependentInterval` program
/// publishes, read from the original source artifact its measured run carries.
fn temporal_band(rep: u64) -> Option<Covered> {
    let seed = stream_seed(rep, 0x7E30);
    let law = InitialStateLaw::new(
        InitialStatePopulation::Target,
        "fixed_target",
        vec![(0, 0.3), (1, 0.7)],
    )
    .ok()?;
    let request = TemporalDependentIntervalRequest::new(
        &format!("independent-units-{rep}"),
        Some(temporal_units(TEMPORAL_UNITS, seed)),
        [0, 0],
        IntervalEstimand::Marginalized(InitialStateSpec::Law(law)),
        DependentIntervalConfig {
            replicates: TEMPORAL_REPLICATES,
            seed: stream_seed(seed, 0x7E33),
            method: IntervalMethod::Studentized,
            ..DependentIntervalConfig::default()
        },
    );
    let run = Study::compile_temporal_dependent_interval(request)
        .ok()?
        .execute(&ExecutionContext::for_tests(rep))
        .ok()?;
    let source = TemporalIntervalArtifactWire::decode(run.measured.source_artifact()).ok()?;
    let result = &source.result;
    assert_eq!(result.method, "studentized", "the published interval is the bootstrap-t");
    assert!((result.level - LEVEL).abs() < 1e-12, "published level {}", result.level);
    Some(Covered {
        band: (result.lower, result.upper),
        truth: TEMPORAL_TRUTH,
        rows: result.units,
        replicates: u32::try_from(result.replicates.len()).ok(),
        draws: None,
    })
}

#[doc = "antecedent-measurement-group 2330 once"]
#[doc = "antecedent-measurement-assay capability:temporal.temporal_dependent_interval dependent_temporal_interval.studentized cov.temporal_transport.selection_admg.frequentist.bootstrap_studentized.l95.temporal_dependent_interval_covers_the_marginalized_response.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn temporal_dependent_interval_covers_the_marginalized_response() {
    let unit = "temporal.temporal_dependent_interval";
    let runs = map_replicates(n_sim(), temporal_band);
    score_coverage(
        unit,
        "dependent_temporal_interval.studentized",
        "temporal_dependent_interval_covers_the_marginalized_response",
        "independent_units_shared_shock_fixed_target",
        "bootstrap_studentized",
        "cov.temporal_transport.selection_admg.frequentist.bootstrap_studentized.l95.temporal_dependent_interval_covers_the_marginalized_response.v2_validation_not_applicable",
        &Construction {
            query: "TemporalTransport".into(),
            graph_class: "SelectionAdmg".into(),
            structure: "fixed".into(),
            modality: "panel".into(),
            inference: "Frequentist".into(),
            estimator: "dependent_temporal_interval".into(),
            interval_method: "bootstrap_studentized".into(),
            se_kind: String::new(),
            dependence: "whole_unit".into(),
            posterior: String::new(),
            functional: "marginalized_initial_state".into(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        runs,
    );
}

// -- discovered-class transport ------------------------------------------------------------------

/// d-separation by moralization of the ancestral set, independent of the library's graphs.
fn d_separated(parents: &[Vec<usize>], x: usize, y: usize, z: &[usize]) -> bool {
    let n = parents.len();
    let mut ancestral = vec![false; n];
    let mut stack: Vec<usize> = vec![x, y];
    stack.extend_from_slice(z);
    for &s in &stack {
        ancestral[s] = true;
    }
    while let Some(node) = stack.pop() {
        for &p in &parents[node] {
            if !ancestral[p] {
                ancestral[p] = true;
                stack.push(p);
            }
        }
    }
    let mut adjacent = vec![vec![false; n]; n];
    for node in 0..n {
        if !ancestral[node] {
            continue;
        }
        for &p in &parents[node] {
            adjacent[node][p] = true;
            adjacent[p][node] = true;
            for &q in &parents[node] {
                if p != q {
                    adjacent[p][q] = true;
                    adjacent[q][p] = true;
                }
            }
        }
    }
    let mut seen = vec![false; n];
    let mut frontier = vec![x];
    seen[x] = true;
    while let Some(node) = frontier.pop() {
        if node == y {
            return false;
        }
        for next in 0..n {
            if adjacent[node][next] && ancestral[next] && !seen[next] && !z.contains(&next) {
                seen[next] = true;
                frontier.push(next);
            }
        }
    }
    true
}

/// A conditional-independence oracle of a declared DAG: discovery returns that DAG's class.
struct DsepOracle {
    parents: Vec<Vec<usize>>,
}

impl ConditionalIndependenceTest for DsepOracle {
    fn test_batch(
        &self,
        prepared: &PreparedCiTest,
        request: &CiBatchRequest<'_>,
        _workspace: &mut CiWorkspace,
        _ctx: &ExecutionContext,
    ) -> Result<CiBatchResult, StatsError> {
        prepared.ensure_compatible(request)?;
        let results = request
            .queries
            .iter()
            .map(|q| {
                let z = &request.z_flat[q.z_start..q.z_start + q.z_len];
                let separated = d_separated(&self.parents, q.x, q.y, z);
                CiResult {
                    statistic: if separated { 0.0 } else { 1.0 },
                    p_value: if separated { 1.0 } else { 0.0 },
                    df: 0.0,
                    ci: None,
                }
            })
            .collect();
        Ok(CiBatchResult { results })
    }
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// `E[y | do(x)]` on the levels 0 and 1, from an experiment on `x`, trial to clinic.
fn class_query() -> TransportQuery {
    TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: v(1),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "clinic",
        [v(0)],
    )
}

/// `x -> y <- z <- {c, d}` over x0 y1 z2 c3 d4. Both colliders are unshielded, so every edge
/// is compelled and the class has one member. The mechanism of `z` differs between the
/// populations and is the selection target.
fn class_parents() -> Vec<Vec<usize>> {
    vec![vec![], vec![0, 2], vec![3, 4], vec![], vec![]]
}

fn class_p_y(x: f64, z: f64) -> f64 {
    0.1 + 0.3 * x + 0.4 * z + 0.1 * x * z
}

fn class_p_z(c: f64, d: f64, target: bool) -> f64 {
    if target { 0.8 - 0.3 * c - 0.3 * d } else { 0.2 + 0.3 * c + 0.3 * d }
}

/// Rows of one population; the treatment is randomized in both.
fn class_rows(rows: usize, target: bool, seed: u64) -> TabularData {
    let mut columns: Vec<Vec<f64>> = (0..5).map(|_| Vec::with_capacity(rows)).collect();
    for i in 0..rows as u64 {
        let bern =
            |k: u64, p: f64| f64::from(u8::from(unit_uniform(stream_seed(seed, i * 8 + k)) < p));
        let (x, c, d) = (bern(0, 0.5), bern(1, 0.5), bern(2, 0.5));
        let z = bern(3, class_p_z(c, d, target));
        let y = bern(4, class_p_y(x, z));
        for (column, value) in columns.iter_mut().zip([x, y, z, c, d]) {
            column.push(value);
        }
    }
    let names: Vec<String> = (0..5).map(|i| format!("v{i}")).collect();
    TabularData::from_f64_columns(
        names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)),
    )
    .unwrap()
}

/// `E*[y | do(x = a)]` by enumerating the target population's structural model.
fn class_truth(a: f64) -> f64 {
    let mut total = 0.0;
    for c in [0.0, 1.0] {
        for d in [0.0, 1.0] {
            let pz = class_p_z(c, d, true);
            total += 0.25 * ((1.0 - pz) * class_p_y(a, 0.0) + pz * class_p_y(a, 1.0));
        }
    }
    total
}

/// The oracle class of the source rows, transported. The run's seed is the contract's.
fn class_report(source: &TabularData, seed: u64) -> Result<DiscoveredTransportReport, String> {
    let ctx = ExecutionContext::for_tests(seed);
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        (0..5).map(VariableId::from_raw).collect(),
        CiTestSpec::declared(
            "dsep:compelled_selection_class",
            Arc::new(DsepOracle { parents: class_parents() }),
        ),
        seed,
    );
    contract.fdr = None;
    let mut adapter = StaticSelectiveDiscovery::new();
    adapter.run(&contract, source, &ctx).map_err(|err| format!("discovery: {err:?}"))?;
    let outcome = adapter.outcome().ok_or("discovery retained no outcome")?;
    transport_discovered_structure_with_context(outcome, &[v(2)], &class_query(), 16, &ctx)
        .map_err(|err| format!("transport: {err:?}"))
}

#[doc = "antecedent-measurement-group 2277 once"]
#[doc = "antecedent-measurement-assay capability:design_based.discovered_static_transport_estimate transport.discovered_static_estimate.point cov.discovered_static_estimate.not_applicable.frequentist.none.l95.discovered_static_point_matches_the_enumerated_target.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn discovered_static_point_matches_the_enumerated_target() {
    // 200 000 rows per population: each level's standard error is about 0.002, and the
    // tolerances are five of those.
    let rows = 200_000;
    let source = class_rows(rows, false, 0x5717);
    let target = class_rows(rows, true, 0x5718);
    let report = class_report(&source, 19).unwrap_or_else(|err| panic!("{err}"));
    let ctx = ctx();
    let mut evidence = TransportEvidence::new(&source, &target);
    evidence.limits.operations = 2_000_000_000;
    let estimate = estimate_discovered_transport(&report, &class_query(), &evidence, &ctx)
        .unwrap_or_else(|err| panic!("discovered static estimate refused: {err:?}"));
    let answer = estimate.answer();
    assert_eq!(answer.kind, AnswerKind::Point);
    let (low, high) = answer.contrast.expect("a two-level contrast");
    let got = [
        answer.levels[0].low,
        answer.levels[0].high,
        answer.levels[1].low,
        answer.levels[1].high,
        low,
        high,
    ];
    let contrast = class_truth(1.0) - class_truth(0.0);
    let want = [
        (class_truth(0.0), 0.01),
        (class_truth(0.0), 0.01),
        (class_truth(1.0), 0.01),
        (class_truth(1.0), 0.01),
        (contrast, 0.012),
        (contrast, 0.012),
    ];
    score_exact(
        "design_based.discovered_static_transport_estimate",
        "transport.discovered_static_estimate.point",
        "discovered_static_point_matches_the_enumerated_target",
        "discovered_static_estimate",
        "cov.discovered_static_estimate.not_applicable.frequentist.none.l95.discovered_static_point_matches_the_enumerated_target.v2_validation_not_applicable.hand_value",
        (2 * rows) as u64,
        None,
        &got,
        &want,
    );
}

/// Rows per population of one class-interval replicate, and its bootstrap replicates.
const CLASS_ROWS: usize = 4000;
const CLASS_BOOTSTRAP: u32 = 200;

/// The candidate contrast interval of the compelled class: coverage conditional on the class.
fn class_interval(rep: u64) -> Option<Covered> {
    let seed = stream_seed(rep, 0xC1A5);
    let source = class_rows(CLASS_ROWS, false, seed);
    let target = class_rows(CLASS_ROWS, true, seed ^ 0x5EED);
    let report = class_report(&source, rep).ok()?;
    let mut evidence = TransportEvidence::new(&source, &target);
    evidence.bootstrap_replicates = CLASS_BOOTSTRAP;
    evidence.limits.operations = 2_000_000_000;
    let ctx = ExecutionContext::for_tests(rep);
    let estimate = estimate_discovered_transport(&report, &class_query(), &evidence, &ctx).ok()?;
    let answer = estimate.answer();
    if answer.kind != AnswerKind::Point {
        return None;
    }
    let interval = answer.interval.as_ref()?;
    Some(Covered {
        band: (interval.low, interval.high),
        truth: class_truth(1.0) - class_truth(0.0),
        rows: (2 * CLASS_ROWS) as u64,
        replicates: Some(CLASS_BOOTSTRAP),
        draws: None,
    })
}

#[doc = "antecedent-measurement-group 2278 once"]
#[doc = "antecedent-measurement-assay capability:design_based.discovered_static_transport_estimate transport.discovered_static_estimate.contrast_interval cov.discovered_transport.cpdag.frequentist.percentile_bootstrap.l95.compelled_class_contrast_interval_covers_the_target.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn compelled_class_contrast_interval_covers_the_target() {
    let unit = "design_based.discovered_static_transport_estimate";
    let construction = Construction {
        query: "DiscoveredTransport".into(),
        graph_class: "Cpdag".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "transport.empirical_table_plugin".into(),
        interval_method: PERCENTILE.into(),
        se_kind: "percentile".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "target_interventional_contrast".into(),
        identification: "discovered_class".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let runs = map_replicates(n_sim(), class_interval);
    score_coverage(
        unit,
        "transport.discovered_static_estimate.contrast_interval",
        "compelled_class_contrast_interval_covers_the_target",
        "compelled_collider_class_selection_on_z",
        PERCENTILE,
        "cov.discovered_transport.cpdag.frequentist.percentile_bootstrap.l95.compelled_class_contrast_interval_covers_the_target.v2_validation_not_applicable",
        &construction,
        runs,
    );
}

/// `y_t <- x_{t-1}, z_{t-1}` and an autoregressive `z`; `z` is selected. Variables x0 y1 z2.
fn lagged_template() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = graph.add_lagged(v(0), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(v(1), Lag::from_raw(0)).unwrap();
    let z1 = graph.add_lagged(v(2), Lag::from_raw(1)).unwrap();
    let z0 = graph.add_lagged(v(2), Lag::from_raw(0)).unwrap();
    for (from, to) in [(x1, y0), (z1, y0), (z1, z0)] {
        graph.insert_directed(from, to).unwrap();
    }
    graph
}

fn lagged_p_y(x: f64, z: f64) -> f64 {
    0.1 + 0.4 * x + 0.3 * z + 0.1 * x * z
}

/// One series of a population: `z` is a two-state chain whose transition differs, `x` is
/// randomized at every step and `y` responds to both one step later.
fn lagged_rows(steps: usize, target: bool, seed: u64) -> TabularData {
    let (mut xs, mut ys, mut zs) = (vec![0.0], vec![0.0], vec![0.0]);
    for t in 1..steps {
        let u = |k: u64| unit_uniform(stream_seed(seed, t as u64 * 4 + k));
        let pz = if target { 0.6 - 0.4 * zs[t - 1] } else { 0.2 + 0.5 * zs[t - 1] };
        zs.push(f64::from(u8::from(u(0) < pz)));
        xs.push(f64::from(u8::from(u(1) < 0.5)));
        ys.push(f64::from(u8::from(u(2) < lagged_p_y(xs[t - 1], zs[t - 1]))));
    }
    TabularData::from_f64_columns([
        ("v0", xs.as_slice()),
        ("v1", ys.as_slice()),
        ("v2", zs.as_slice()),
    ])
    .unwrap()
}

#[doc = "antecedent-measurement-group 2279 once"]
#[doc = "antecedent-measurement-assay capability:temporal.discovered_temporal_transport_estimate transport.discovered_temporal_estimate.point cov.discovered_temporal_estimate.not_applicable.frequentist.none.l95.discovered_temporal_point_matches_the_stationary_target.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn discovered_temporal_point_matches_the_stationary_target() {
    // The target chain's stationary law solves `pi = 0.6 - 0.4 pi`. 400 000 steps per
    // population give each level a standard error near 0.002; the tolerances are five of those.
    let steps = 400_000;
    let ctx = ctx();
    let template = lagged_template();
    let report = transport_temporal_class_with_context(
        TemporalClass::Dag(&template),
        0,
        TemporalHorizon { horizon_steps: 1, history: None },
        &[v(2)],
        &class_query(),
        64,
        &ctx,
    )
    .unwrap_or_else(|err| panic!("temporal class refused: {err:?}"));
    let source = lagged_rows(steps, false, 0x7E41);
    let target = lagged_rows(steps, true, 0x7E42);
    let mut evidence = TransportEvidence::new(&source, &target);
    evidence.limits.operations = 2_000_000_000;
    let estimate = estimate_discovered_temporal_transport(&report, &class_query(), &evidence, &ctx)
        .unwrap_or_else(|err| panic!("discovered temporal estimate refused: {err:?}"));
    let answer = estimate.answer();
    assert_eq!(answer.kind, AnswerKind::Point);
    let pi = 0.6 / 1.4;
    let truth = |a: f64| (1.0 - pi) * lagged_p_y(a, 0.0) + pi * lagged_p_y(a, 1.0);
    let (low, high) = answer.contrast.expect("a two-level contrast");
    let got = [
        answer.levels[0].low,
        answer.levels[0].high,
        answer.levels[1].low,
        answer.levels[1].high,
        low,
        high,
    ];
    let contrast = truth(1.0) - truth(0.0);
    let want = [
        (truth(0.0), 0.01),
        (truth(0.0), 0.01),
        (truth(1.0), 0.01),
        (truth(1.0), 0.01),
        (contrast, 0.012),
        (contrast, 0.012),
    ];
    score_exact(
        "temporal.discovered_temporal_transport_estimate",
        "transport.discovered_temporal_estimate.point",
        "discovered_temporal_point_matches_the_stationary_target",
        "discovered_temporal_estimate",
        "cov.discovered_temporal_estimate.not_applicable.frequentist.none.l95.discovered_temporal_point_matches_the_stationary_target.v2_validation_not_applicable.hand_value",
        (2 * steps) as u64,
        None,
        &got,
        &want,
    );
}

// -- empirical transport grid ---------------------------------------------------------------------

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 2280 once"]
#[doc = "antecedent-measurement-assay capability:design_based.transport_grid_empirical transport.grid_empirical.point cov.transport_grid_empirical.not_applicable.frequentist.none.l95.grid_empirical_points_match_the_sample_means.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn grid_empirical_points_match_the_sample_means() {
    // `x -> y` with `x <-> y` and no selection: the target answer is the source experiment.
    // Each intervention world supplies its own rows, so `E[y | do(x)]` is that world's sample
    // mean of `y`: 3/8 under `do(x = 0)` and 7/10 under `do(x = 1)`.
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, []).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ctx = ctx();
    let ClassicalTransportResult::Identified(proof) =
        identify_classical_transport(&diagram, &query, SidLimits::default(), &ctx).unwrap()
    else {
        panic!("the direct transport question is identified");
    };
    let environment = |name| {
        Environment::try_new(
            name,
            [0, 1].map(|n| VariableCoordinate {
                variable: v(n),
                domain: VariableDomain::Binary,
                unit: None,
            }),
            [],
        )
        .unwrap()
    };
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [v(0)],
        [],
        [v(1)],
        "source",
        DistributionAvailability::Joint,
    )
    .unwrap();
    let catalog = EvidenceCatalog::try_new(
        [environment("source"), environment("target")],
        [regime],
        [],
        None,
    )
    .unwrap();
    let worlds: [(i64, &[f64]); 2] = [
        (0, &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]),
        (1, &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    ];
    let samples = worlds
        .iter()
        .map(|(value, outcomes)| RegimeSample {
            population: Arc::from("source"),
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from("snapshot"),
            interventions: Arc::from([InterventionAssignment {
                variable: v(0),
                value: Value::Int64(*value),
            }]),
            columns: BTreeMap::from([(v(1), outcomes.iter().map(|y| Some(*y)).collect())]),
        })
        .collect();
    let input = StatisticalTransportInput { supplied: vec![], samples };
    let options =
        EmpiricalTableOptions { bootstrap_replicates: 0, ..EmpiricalTableOptions::default() };
    let result = StudyBuilder::transport_grid(
        TransportGridQuery {
            diagram,
            functional: proof.bind_catalog(&catalog).unwrap(),
            at: vec![
                Assignment::from_pairs([(v(0), Value::Int64(0))]),
                Assignment::from_pairs([(v(0), Value::Int64(1))]),
            ],
            limits: ExactEvaluationLimits::default(),
        },
        TransportGridData::Statistical(input, options),
        &ctx,
    )
    .and_then(|prepared| prepared.estimate(&ctx))
    .unwrap_or_else(|err| panic!("empirical grid refused: {err:?}"));
    let got: Vec<f64> = result
        .points()
        .iter()
        .map(|point| point.distribution().and_then(|law| law.mean(v(1)).ok()).unwrap_or(f64::NAN))
        .collect();
    let want: Vec<(f64, f64)> = worlds
        .iter()
        .map(|(_, outcomes)| (outcomes.iter().sum::<f64>() / outcomes.len() as f64, 1e-12))
        .collect();
    score_exact(
        "design_based.transport_grid_empirical",
        "transport.grid_empirical.point",
        "grid_empirical_points_match_the_sample_means",
        "transport_grid_empirical",
        "cov.transport_grid_empirical.not_applicable.frequentist.none.l95.grid_empirical_points_match_the_sample_means.v2_validation_not_applicable.hand_value",
        18,
        None,
        &got,
        &want,
    );
}

/// empirical grid points equal hand sample means 3/8 and 7/10
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_empirical_grid_publishes_the_hand_sample_means_per_world() {
    antecedent::evidence_unit!("capability", "design_based.transport_grid_empirical");
    // `x -> y` with `x <-> y` and no selection: the target answer is the source experiment.
    // Each intervention world supplies its own rows, so `E[y | do(x)]` is that world's sample
    // mean of `y`: 3/8 under `do(x = 0)` and 7/10 under `do(x = 1)`.
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, []).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ctx = ctx();
    let ClassicalTransportResult::Identified(proof) =
        identify_classical_transport(&diagram, &query, SidLimits::default(), &ctx).unwrap()
    else {
        panic!("the direct transport question is identified");
    };
    let environment = |name| {
        Environment::try_new(
            name,
            [0, 1].map(|n| VariableCoordinate {
                variable: v(n),
                domain: VariableDomain::Binary,
                unit: None,
            }),
            [],
        )
        .unwrap()
    };
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [v(0)],
        [],
        [v(1)],
        "source",
        DistributionAvailability::Joint,
    )
    .unwrap();
    let catalog = EvidenceCatalog::try_new(
        [environment("source"), environment("target")],
        [regime],
        [],
        None,
    )
    .unwrap();
    let worlds: [(i64, &[f64]); 2] = [
        (0, &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]),
        (1, &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    ];
    let samples = worlds
        .iter()
        .map(|(value, outcomes)| RegimeSample {
            population: Arc::from("source"),
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from("snapshot"),
            interventions: Arc::from([InterventionAssignment {
                variable: v(0),
                value: Value::Int64(*value),
            }]),
            columns: BTreeMap::from([(v(1), outcomes.iter().map(|y| Some(*y)).collect())]),
        })
        .collect();
    let input = StatisticalTransportInput { supplied: vec![], samples };
    let options =
        EmpiricalTableOptions { bootstrap_replicates: 0, ..EmpiricalTableOptions::default() };
    let result = StudyBuilder::transport_grid(
        TransportGridQuery {
            diagram,
            functional: proof.bind_catalog(&catalog).unwrap(),
            at: vec![
                Assignment::from_pairs([(v(0), Value::Int64(0))]),
                Assignment::from_pairs([(v(0), Value::Int64(1))]),
            ],
            limits: ExactEvaluationLimits::default(),
        },
        TransportGridData::Statistical(input, options),
        &ctx,
    )
    .and_then(|prepared| prepared.estimate(&ctx))
    .unwrap_or_else(|err| panic!("empirical grid refused: {err:?}"));
    let got: Vec<f64> = result
        .points()
        .iter()
        .map(|point| point.distribution().and_then(|law| law.mean(v(1)).ok()).unwrap_or(f64::NAN))
        .collect();
    let want: Vec<(f64, f64)> = worlds
        .iter()
        .map(|(_, outcomes)| (outcomes.iter().sum::<f64>() / outcomes.len() as f64, 1e-12))
        .collect();
    assert_eq!(got.len(), want.len());
    for (value, (truth, tolerance)) in got.iter().zip(&want) {
        assert!((value - truth).abs() <= *tolerance, "{got:?} vs {want:?}");
    }
}

// -- typed mechanism composition ------------------------------------------------------------------

fn typed_normal(rng: &mut CausalRng) -> f64 {
    let u1 = rng.next_f64().max(1e-300);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn typed_poisson(lambda: f64, rng: &mut CausalRng) -> f64 {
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

/// Source `x ~ N(0, 1)`, `n | x ~ Poisson(exp(0.2 + 0.3 x))`; the target keeps `x` and shifts
/// the count to `Poisson(exp(0.5 + 0.2 x + 0.25 x^2))`.
fn typed_population(shifted: bool, n: usize, seed: u64) -> BTreeMap<String, Vec<f64>> {
    let mut rng = CausalRng::from_seed(seed);
    let x: Vec<f64> = (0..n).map(|_| typed_normal(&mut rng)).collect();
    let counts: Vec<f64> = x
        .iter()
        .map(|value| {
            let eta =
                if shifted { 0.5 + 0.2 * value + 0.25 * value * value } else { 0.2 + 0.3 * value };
            typed_poisson(eta.exp(), &mut rng)
        })
        .collect();
    BTreeMap::from([("x".to_owned(), x), ("n".to_owned(), counts)])
}

fn typed_context(population: &str) -> MechanismContext {
    MechanismContext { population: population.into(), regime: "observational".into() }
}

fn typed_provenance(population: &str, variable: &str) -> MechanismProvenance {
    MechanismProvenance {
        origin: MechanismOrigin::Fitted,
        artifact_id: format!("fit:{population}:{variable}"),
        evidence_id: format!("evidence:{population}"),
    }
}

fn typed_spec(variable: &str) -> MechanismSpec {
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

fn typed_fit(population: &BTreeMap<String, Vec<f64>>, variable: &str) -> FittedMechanism {
    fit_mechanism(
        &typed_spec(variable),
        population,
        typed_context("source"),
        typed_provenance("source", variable),
        None,
    )
    .unwrap()
}

/// The Wald statistic `d' (S_source + S_target)^-1 d` of two fits, by an independent inverse.
fn wald(source: &FittedMechanism, target: &FittedMechanism) -> (f64, usize) {
    let d = source.parameters().len();
    let diff: Vec<f64> =
        source.parameters().iter().zip(target.parameters()).map(|(a, b)| a - b).collect();
    let sum: Vec<Vec<f64>> = (0..d)
        .map(|i| {
            (0..d)
                .map(|j| source.covariance()[i * d + j] + target.covariance()[i * d + j])
                .collect()
        })
        .collect();
    (quadratic_form(&invert(sum), &diff), d)
}

#[doc = "antecedent-measurement-group 2281 once"]
#[doc = "antecedent-measurement-assay capability:structural.typed_mechanism_transport transport.typed_mechanism_composition.consistency cov.typed_mechanism_composition.not_applicable.frequentist.none.l95.typed_composition_consistency_matches_the_wald_statistic.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn typed_composition_consistency_matches_the_wald_statistic() {
    // The selection node points into the count, so the count comes from the target fit and
    // the invariant covariate is carried from the source. The carried covariate's target fit
    // is compared with its source fit by a Wald test on two parameters (mean and log scale),
    // whose chi-square tail is exactly `exp(-W / 2)`.
    let source = typed_population(false, 5000, 21);
    let target = typed_population(true, 5000, 22);
    let source_x = typed_fit(&source, "x");
    let source_n = typed_fit(&source, "n");
    let refit = |fit: &FittedMechanism, variable: &str| {
        refit_in_target(fit, &target, typed_context("target"), typed_provenance("target", variable))
            .unwrap()
    };
    let (target_x, target_n) = (refit(&source_x, "x"), refit(&source_n, "n"));
    let level = 0.01;
    let request = TypedTransportRequest {
        target: typed_context("target"),
        diagram: SelectionDiagramDeclaration {
            source_population: "source".into(),
            target_population: "target".into(),
            selection_nodes: vec![SelectionNodeDeclaration {
                name: "S".into(),
                points_into: vec!["n".into()],
            }],
        },
        source_mechanisms: vec![source_x.clone(), source_n],
        target_mechanisms: vec![target_x.clone(), target_n],
        invariances: vec![],
        dependence: ParameterDependence::IndependentByDesign {
            justification: "disjoint independently generated samples".into(),
        },
        invariance_level: level,
    };
    let ctx = ctx();
    let composition = transport_typed_mechanisms(&request, &ctx)
        .unwrap_or_else(|err| panic!("typed composition refused: {err:?}"));
    let disposition = |variable: &str| {
        composition
            .dispositions()
            .iter()
            .find(|item| item.variable == variable)
            .unwrap_or_else(|| panic!("no disposition for {variable}"))
            .clone()
    };
    let (x, n) = (disposition("x"), disposition("n"));
    let check = x.consistency.expect("target data test the carried covariate");
    let (statistic, d) = wald(&source_x, &target_x);
    assert_eq!(d, 2, "an intercept-only Gaussian has a mean and a log scale");
    let p_value = (-statistic / 2.0).exp();
    let flag = |value: bool| f64::from(u8::from(value));
    let got = [
        check.statistic,
        check.degrees_of_freedom as f64,
        check.p_value,
        flag(check.rejected),
        flag(x.role == MechanismRole::Transported),
        flag(x.fitted_population == "source"),
        flag(n.role == MechanismRole::NativeInTarget),
        flag(n.fitted_population == "target"),
    ];
    let want = [
        (statistic, 1e-9 * statistic.max(1.0)),
        (2.0, 0.0),
        (p_value, 1e-9),
        (flag(p_value < level), 0.0),
        (1.0, 0.0),
        (1.0, 0.0),
        (1.0, 0.0),
        (1.0, 0.0),
    ];
    score_exact(
        "structural.typed_mechanism_transport",
        "transport.typed_mechanism_composition.consistency",
        "typed_composition_consistency_matches_the_wald_statistic",
        "typed_mechanism_composition",
        "cov.typed_mechanism_composition.not_applicable.frequentist.none.l95.typed_composition_consistency_matches_the_wald_statistic.v2_validation_not_applicable.hand_value",
        10_000,
        None,
        &got,
        &want,
    );
}
