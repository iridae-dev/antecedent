//! Transport, measurement and recovery estimates refuse what their documentation refuses.
//!
//! Every case feeds one entry a hostile or malformed input (a pooled error with one validated
//! source, an alpha grid that does not start at zero, repeat codings that do not identify the
//! latent classes, duplicated recovery rows, a bootstrap request a caller-learner route does
//! not run, a blank native population, a bound of zero on an assumption range, a cancelled
//! context, a query that names the same population as source and target, a contamination
//! fraction above one) and asserts the typed refusal the entry's `# Errors` section names. Each
//! refusal is paired with the valid control that differs from it in that one value. Every
//! expected value is derived from the stated rule or a hand count.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    clippy::too_many_lines,
    dead_code,
    reason = "the deprecated direct entries are the subject; the shared fixtures serve several cases"
)]

#[path = "../../../crates/antecedent-estimate/tests/support/recovery_scm.rs"]
mod recovery_scm;

use std::sync::Arc;

use antecedent::analysis::kernel_programs::z_transport::CompiledZTransport;
use antecedent::analysis::transport_sensitivity::{
    self, TransportRoute, TransportSensitivityEntryRefusal, TransportSensitivityRefusal,
    TransportSensitivityRequest, TransportSensitivitySpec, ViolationFamily,
};
use antecedent::analysis::{transported_constructors, transported_measurement};
use antecedent::estimate::{
    self, SmoothedDoseInput, SmoothedDoseOptions, TrialAipwInput, TrialAipwOptions,
};
use antecedent::identify::{
    BoundZTransportFunctional, IdentificationError, SidLimits, TwoSourceZTransportQuery,
    ZTransportQuery, ZTransportResult as IdentifiedZTransport, ZTransportSourceSpec,
};
use antecedent::inference::measurement_error::{
    LatentClassConstraints, LatentClassData, LatentClassSettings,
};
use antecedent::inference::{
    self, AlphaCriterion, AlphaSelectionOptions, BetaHyperparameters, BetaSource,
    GammaHyperparameters, GammaSource, ProbError,
};
use antecedent::{PreparedZTransport, Study, StudyBuilder, ZTransportResult, identify, validate};
use antecedent_contract::bridge::{BridgeScope, TrialEffectPair, TrialLevelValidation};
use antecedent_contract::evidence_ledger::{
    EvidenceLedger, Lineage, ObservationId, SourceDeclaration, SourceId, SourceKind,
    TransportIdentity,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, QuantityRole, ReasoningView,
    ScientificQuantity, SlotAvailability,
};
use antecedent_core::{
    ContinuousDomain, ContractIdentities, DependenceGroup, DistributionAvailability, Environment,
    EvidenceCatalog, EvidenceKind, EvidenceRegime, ExecutionContext, GridSpec,
    InterventionAssignment, RegimeBinding, RegimeId, RegimeKind, ResponseFunctional, ResponseQuery,
    SamplingDesign, SemanticDigest, SmoothedDoseTransportQuery, SmoothingKernel, SupportStatus,
    TransportQuery, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_design::decision_transported_source::{
    DETAIL_NOT_TRANSPORTED, TransportDeclaration, TransportedResponse, TransportedRoute,
};
use antecedent_estimate::measurement_transport_pooled::{
    PooledDifferentialRequest, PopulationValidation,
};
use antecedent_estimate::{
    BayesianTransportLawProvider, DoseBasis, EstimationError, LearnerSpec, LinearSpec,
    LogisticSpec, ObservationPattern, ObservationRow, SampledObservationInput,
    SampledRecoveryConfig, SampledRecoveryDetail, TrialSampling, derive_sampled_recovery,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, NodeRef, SelectionDiagram};
use antecedent_identify::{
    MissingEvidenceCertificate, RecoveredEffectQuery, RecoveryLimits, TransportIdentification,
    TransportIdentifier, ZTransportDecision, decide_z_transport_with_catalog,
};
use antecedent_io::IoError;
use antecedent_learn::{PredictionTask, resolve_for};
use recovery_scm::{MModel, Rng, SNAPSHOT, v};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0)
}

/// A context whose cancellation token has already fired.
fn cancelled_ctx() -> ExecutionContext {
    let context = ExecutionContext::for_tests(1);
    context.cancellation.cancel();
    context
}

fn refusal_of<T, E>(result: Result<T, E>, what: &str) -> E {
    match result {
        Ok(_) => panic!("{what}: was admitted"),
        Err(error) => error,
    }
}

fn coded(error: &EstimationError) -> (&'static str, Option<String>) {
    let (code, message) = error.coded_refusal().expect("a coded refusal");
    (code, message.detail().map(str::to_owned))
}

fn quantity(variable: &str, population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: population.into(),
        regime_id: "do(treatment=1)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

// -- pooled differential measurement transport --------------------------------------------------

fn validation(label: &str, counts: [u64; 4]) -> PopulationValidation {
    PopulationValidation {
        population: label.into(),
        true_positive: counts[0],
        false_negative: counts[1],
        true_negative: counts[2],
        false_positive: counts[3],
    }
}

/// Pooling differential error needs at least two validated sources distinct from each other and
/// from the target, true positives and true negatives in every validation sample, a target
/// sample with rows and no more positives than rows, and at least 1000 draws; the corrected
/// prevalence of the valid control is a proportion with an ordered interval.
#[test]
fn s6_pooled_differential_transport_refuses_requests_outside_its_stated_domain() {
    let context = ctx();
    let first = validation("a", [900, 100, 900, 100]);
    let second = validation("b", [905, 95, 895, 105]);
    let run = |sources: &[PopulationValidation], positive: u64, total: u64, draws: usize| {
        transported_measurement::transport_pooled_differential_prevalence(
            PooledDifferentialRequest {
                sources,
                target_validation: None,
                target_population: "t",
                observed_positive: positive,
                observed_total: total,
                draws,
            },
            &context,
        )
    };
    let pair = [first.clone(), second.clone()];
    let corrected = run(&pair, 30, 100, 1000).expect("the control");
    assert!((0.0..=1.0).contains(&corrected.prevalence));
    assert!(corrected.interval.0 <= corrected.interval.1);
    assert_eq!(corrected.calibration, "not_measured");

    let one_source = refusal_of(run(std::slice::from_ref(&first), 30, 100, 1000), "one source");
    assert_eq!(
        coded(&one_source),
        ("differential_error_not_pooled", Some("measurement_pooled.too_few_sources".to_owned()))
    );

    let invalid = |error: &EstimationError| {
        assert_eq!(
            coded(error),
            ("invalid_argument", Some("measurement_pooled.invalid".to_owned())),
            "{error:?}"
        );
    };
    let repeated = refusal_of(run(&[first.clone(), first.clone()], 30, 100, 1000), "a repeat");
    invalid(&repeated);
    assert!(
        format!("{repeated:?}")
            .contains("source populations must be distinct and differ from the target"),
        "{repeated:?}"
    );
    let labelled = refusal_of(
        run(&[first.clone(), validation("t", [80, 20, 90, 10])], 30, 100, 1000),
        "a source labelled as the target",
    );
    invalid(&labelled);
    let no_positives = refusal_of(
        run(&[first.clone(), validation("c", [0, 0, 90, 10])], 30, 100, 1000),
        "a source without true positives",
    );
    invalid(&no_positives);
    assert!(
        format!("{no_positives:?}").contains("every validation sample needs true positives"),
        "{no_positives:?}"
    );
    invalid(&refusal_of(run(&pair, 101, 100, 1000), "more positives than rows"));
    invalid(&refusal_of(run(&pair, 0, 0, 1000), "a target sample without rows"));
    let few_draws = refusal_of(run(&pair, 30, 100, 999), "fewer than 1000 draws");
    invalid(&few_draws);
    assert!(format!("{few_draws:?}").contains("at least 1000 draws"), "{few_draws:?}");
}

// -- power-prior alpha selection ------------------------------------------------------------------

fn invalid_prior(message: &'static str) -> ProbError {
    ProbError::InvalidPrior { message }
}

fn shape(message: &'static str) -> ProbError {
    ProbError::Shape { message }
}

fn error_of<T>(result: Result<T, ProbError>, what: &str) -> ProbError {
    match result {
        Err(error) => error,
        Ok(_) => panic!("{what}: was admitted"),
    }
}

/// The option rules of an alpha selection, with the message each one is refused under.
fn option_rules(
    base: &AlphaSelectionOptions,
    rows: usize,
) -> Vec<(AlphaSelectionOptions, ProbError)> {
    let grid_rule = "alpha grid must be strictly increasing and inside [0, 1]";
    let level_rule = "credible level must be finite and in (0, 1)";
    vec![
        (
            AlphaSelectionOptions { grid: vec![0.5, 1.0], ..base.clone() },
            invalid_prior("alpha grid must start at 0, the target-only fit"),
        ),
        (
            AlphaSelectionOptions { grid: Vec::new(), ..base.clone() },
            invalid_prior("alpha grid must hold 1..=1000 points"),
        ),
        (
            AlphaSelectionOptions { grid: vec![0.0, 0.5, 0.5], ..base.clone() },
            invalid_prior(grid_rule),
        ),
        (AlphaSelectionOptions { grid: vec![0.0, 1.5], ..base.clone() }, invalid_prior(grid_rule)),
        (AlphaSelectionOptions { level: 1.0, ..base.clone() }, invalid_prior(level_rule)),
        (AlphaSelectionOptions { level: f64::NAN, ..base.clone() }, invalid_prior(level_rule)),
        (
            AlphaSelectionOptions { discrepancy_bound: Some(-0.1), ..base.clone() },
            invalid_prior("discrepancy bound must be finite and >= 0"),
        ),
        (
            AlphaSelectionOptions::new(AlphaCriterion::CrossValidated { folds: 1 }),
            invalid_prior("cross-validation folds must be in 2..=rows"),
        ),
        (
            AlphaSelectionOptions::new(AlphaCriterion::CrossValidated { folds: rows + 1 }),
            invalid_prior("cross-validation folds must be in 2..=rows"),
        ),
    ]
}

/// A Beta power prior needs at least two target trials, a grid that starts at zero and increases
/// inside `[0, 1]`, a credible level in `(0, 1)`, a finite non-negative discrepancy bound, folds
/// between two and the rows, and a source with successes no greater than trials; the control
/// selects a discount on the grid whose prior adds `alpha` times the source counts to the base.
#[test]
fn s6_beta_power_prior_selection_refuses_invalid_options_and_sources() {
    let base = BetaHyperparameters { alpha: 1.0, beta: 1.0 };
    let source = BetaSource { base, successes: 6, trials: 10 };
    let outcomes = [true, true, false, true, false, true, true, false, false, true];
    let options = AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes);

    let (prior, report) =
        inference::select_beta_prior(source, &outcomes, &options).expect("the control");
    let alpha = report.selected_alpha;
    assert!(options.grid.iter().any(|a| a.to_bits() == alpha.to_bits()), "a grid value");
    assert!((prior.alpha - (1.0 + alpha * 6.0)).abs() < 1e-12, "successes add to alpha");
    assert!((prior.beta - (1.0 + alpha * 4.0)).abs() < 1e-12, "failures add to beta");
    let report_only =
        inference::select_beta_power_prior(source, &outcomes, &options).expect("the control");
    assert_eq!(report_only.selected_alpha.to_bits(), alpha.to_bits());

    for (invalid, expected) in option_rules(&options, outcomes.len()) {
        assert_eq!(
            error_of(
                inference::select_beta_power_prior(source, &outcomes, &invalid),
                "invalid options"
            ),
            expected
        );
        assert_eq!(
            error_of(inference::select_beta_prior(source, &outcomes, &invalid), "invalid options"),
            expected
        );
    }

    let few = shape("alpha selection needs at least two target trials");
    assert_eq!(
        error_of(inference::select_beta_power_prior(source, &[true], &options), "one trial"),
        few
    );
    assert_eq!(error_of(inference::select_beta_prior(source, &[], &options), "no trial"), few);

    let too_many = BetaSource { successes: 11, ..source };
    assert_eq!(
        error_of(inference::select_beta_prior(too_many, &outcomes, &options), "successes > trials"),
        shape("source successes must not exceed trials")
    );
    let flat = BetaSource { base: BetaHyperparameters { alpha: 0.0, beta: 1.0 }, ..source };
    assert_eq!(
        error_of(inference::select_beta_power_prior(flat, &outcomes, &options), "a flat base"),
        invalid_prior("Beta shapes must be finite and > 0")
    );
}

/// A Gamma power prior needs at least two target observations, the same option rules, and a
/// source with a finite non-negative exposure and a valid base; the control selects a discount
/// whose prior adds `alpha` times the source count and exposure to the base.
#[test]
fn s6_gamma_power_prior_selection_refuses_invalid_options_and_sources() {
    let base = GammaHyperparameters { shape: 1.0, rate: 1.0 };
    let source = GammaSource { base, total_count: 12, exposure: 10.0 };
    let counts = [1_u64, 2, 0, 3, 1, 2, 4, 1];
    let options = AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes);

    let (prior, report) =
        inference::select_gamma_prior(source, &counts, &options).expect("the control");
    let alpha = report.selected_alpha;
    assert!(options.grid.iter().any(|a| a.to_bits() == alpha.to_bits()), "a grid value");
    assert!((prior.shape - (1.0 + alpha * 12.0)).abs() < 1e-12, "the count adds to the shape");
    assert!((prior.rate - (1.0 + alpha * 10.0)).abs() < 1e-12, "the exposure adds to the rate");
    let report_only =
        inference::select_gamma_power_prior(source, &counts, &options).expect("the control");
    assert_eq!(report_only.selected_alpha.to_bits(), alpha.to_bits());

    for (invalid, expected) in option_rules(&options, counts.len()) {
        assert_eq!(
            error_of(
                inference::select_gamma_power_prior(source, &counts, &invalid),
                "invalid options"
            ),
            expected
        );
        assert_eq!(
            error_of(inference::select_gamma_prior(source, &counts, &invalid), "invalid options"),
            expected
        );
    }

    let few = shape("alpha selection needs at least two target observations");
    assert_eq!(
        error_of(inference::select_gamma_power_prior(source, &[3], &options), "one observation"),
        few
    );
    assert_eq!(error_of(inference::select_gamma_prior(source, &[], &options), "none"), few);

    for exposure in [-1.0, f64::NAN, f64::INFINITY] {
        let bad = GammaSource { exposure, ..source };
        assert_eq!(
            error_of(inference::select_gamma_prior(bad, &counts, &options), "a bad exposure"),
            invalid_prior("source exposure must be finite and >= 0")
        );
    }
    let flat = GammaSource { base: GammaHyperparameters { shape: 0.0, rate: 1.0 }, ..source };
    assert_eq!(
        error_of(inference::select_gamma_power_prior(flat, &counts, &options), "a flat base"),
        invalid_prior("Gamma shape and rate must be finite and > 0")
    );
}

// -- repeat codings of a latent class -------------------------------------------------------------

/// Forty units alternating between two latent levels, each coded three times with one coding in
/// ten flipped by a fixed rule.
fn latent_codings(units: usize) -> Vec<u8> {
    let mut codings = Vec::with_capacity(units * 3);
    for unit in 0..units {
        let level = (unit % 2) as u8;
        for coding in 0..3 {
            let flipped = (unit * 7 + coding * 3 + unit / 2) % 10 == 0;
            codings.push(if flipped { 1 - level } else { level });
        }
    }
    codings
}

/// Repeat codings need a row-major `units x codings` table of codes inside the declared
/// categories, at least ten units per latent level, valid fit settings and enough conditionally
/// independent codings to identify the classes; a cancelled context stops before any fit.
#[test]
fn s6_repeat_codings_refuse_unidentified_or_malformed_latent_class_inputs() {
    let invalid_input =
        ("invalid_argument", antecedent_core::reason_details::measurement_model::INPUT_INVALID);
    let units = 40;
    let codings = latent_codings(units);
    let data = LatentClassData {
        codings: &codings,
        units,
        coding_count: 3,
        categories: 2,
        latent_levels: 2,
    };
    let constraints = LatentClassConstraints::default();
    let settings = LatentClassSettings::default();
    let fit = estimate::measurement::fit_repeat_codings(&data, &constraints, &settings, &ctx())
        .expect("three codings identify two latent levels");
    assert_eq!(fit.units, units);
    assert_eq!(fit.prevalence.len(), 2);
    assert!((fit.prevalence.iter().sum::<f64>() - 1.0).abs() < 1e-9, "a distribution");

    let refused = |data: &LatentClassData<'_>, settings: &LatentClassSettings| {
        refusal_of(
            estimate::measurement::fit_repeat_codings(data, &constraints, settings, &ctx()),
            "a refused fit",
        )
    };
    for bad in [
        LatentClassSettings { starts: 0, ..settings },
        LatentClassSettings { max_iterations: 0, ..settings },
        LatentClassSettings { tolerance: 0.0, ..settings },
        LatentClassSettings { min_separation: 1.0, ..settings },
    ] {
        let error = refused(&data, &bad);
        assert_eq!((error.code, error.detail), invalid_input, "{error}");
    }

    // A code outside the declared categories.
    let mut outside = codings.clone();
    outside[5] = 2;
    let error = refused(&LatentClassData { codings: &outside, ..data }, &settings);
    assert_eq!((error.code, error.detail), invalid_input, "{error}");
    // A table that is not `units x codings`, and too few units for two latent levels.
    let error = refused(&LatentClassData { codings: &codings[1..], ..data }, &settings);
    assert_eq!((error.code, error.detail), invalid_input, "{error}");
    let error = refused(&LatentClassData { codings: &codings[..15], units: 5, ..data }, &settings);
    assert_eq!((error.code, error.detail), invalid_input, "{error}");

    // Two codings with no declared law of the lowest level do not identify two classes.
    let pairs: Vec<u8> = (0..2 * units).map(|i| ((i / 2) % 2) as u8).collect();
    let two = LatentClassData { codings: &pairs, coding_count: 2, ..data };
    let error = refused(&two, &settings);
    assert_eq!(
        (error.code, error.detail),
        (
            "measurement_not_identified",
            antecedent_core::reason_details::measurement_model::INSUFFICIENT_REPLICATES
        ),
        "{error}"
    );

    let error = refusal_of(
        estimate::measurement::fit_repeat_codings(&data, &constraints, &settings, &cancelled_ctx()),
        "a cancelled context",
    );
    assert_eq!(
        (error.code, error.detail),
        ("cancelled_no_claim", antecedent_core::reason_details::measurement_model::CANCELLED),
        "{error}"
    );
}

// -- sampled observation recovery -----------------------------------------------------------------

const EDGES: [(u32, u32); 3] = [(0, 1), (2, 0), (2, 1)];
const P_O: f64 = 0.4;
const P_X0: [f64; 2] = [0.3, 0.7];
const P_X1: [f64; 4] = [0.2, 0.5, 0.6, 0.8];
const P_R0: [f64; 2] = [0.5, 0.8];
const P_R1: [f64; 2] = [0.6, 0.9];

fn bern(p1: f64, level: u8) -> f64 {
    if level == 1 { p1 } else { 1.0 - p1 }
}

fn recovery_model() -> MModel {
    let mut model = MModel::new(2, 1, &EDGES, &[vec![2], vec![0]], 5).unwrap();
    model.mechanisms.insert(2, vec![P_O]);
    model.mechanisms.insert(0, P_X0.to_vec());
    model.mechanisms.insert(1, P_X1.to_vec());
    model.mechanisms.insert(3, P_R0.to_vec());
    model.mechanisms.insert(4, P_R1.to_vec());
    model
}

fn pattern_probabilities() -> std::collections::BTreeMap<ObservationPattern, f64> {
    let mut out = std::collections::BTreeMap::new();
    for o in 0..2u8 {
        for x0 in 0..2u8 {
            for x1 in 0..2u8 {
                for r0 in 0..2u8 {
                    for r1 in 0..2u8 {
                        let p = bern(P_O, o)
                            * bern(P_X0[usize::from(o)], x0)
                            * bern(P_X1[usize::from(2 * x0 + o)], x1)
                            * bern(P_R0[usize::from(o)], r0)
                            * bern(P_R1[usize::from(x0)], r1);
                        let pattern = ObservationPattern {
                            responses: r0 | (r1 << 1),
                            proxies: (r0 & x0) | ((r1 & x1) << 1),
                            fully: o,
                        };
                        *out.entry(pattern).or_insert(0.0) += p;
                    }
                }
            }
        }
    }
    out
}

fn seeded_rows(n: usize, seed: u64) -> Vec<ObservationRow> {
    let table: Vec<(ObservationPattern, f64)> = pattern_probabilities().into_iter().collect();
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|i| {
            let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
            let mut acc = 0.0;
            let mut chosen = table[table.len() - 1].0;
            for (pattern, p) in &table {
                acc += p;
                if u < acc {
                    chosen = *pattern;
                    break;
                }
            }
            ObservationRow { id: i as u64, pattern: chosen }
        })
        .collect()
}

fn recovery_derivation() -> antecedent_identify::recovery::RecoveryDerivation {
    let model = recovery_model();
    let catalog = model.catalog();
    let mut graph = Admg::empty();
    for n in 0..model.k + model.m {
        graph.add_node(NodeRef::Static(v(n))).unwrap();
    }
    for (a, b) in EDGES {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    let effect =
        RecoveredEffectQuery { graph, outcomes: Arc::from([v(1)]), treatments: Arc::from([v(0)]) };
    derive_sampled_recovery(
        &model.graph,
        &model.query(),
        &catalog,
        &effect,
        RecoveryLimits::default(),
        &ctx(),
    )
    .map(|derivation| *derivation)
    .unwrap()
}

/// A sampled recovery needs a configuration with at least two replicates, no tolerated failed
/// replicate under the `BCa` interval and two distinct contrast levels, a non-empty set of rows
/// of unique ids bound to the catalog's snapshot, and a count in every complete-case cell the
/// recovery divides by; the control recovers an effect with an ordered interval.
#[test]
fn s6_sampled_recovery_refuses_malformed_requests_and_unrecoverable_patterns() {
    let derivation = recovery_derivation();
    let config = SampledRecoveryConfig::bca(7142);
    let rows = seeded_rows(600, 8123);
    let data = SampledObservationInput { snapshot_id: SNAPSHOT.to_string(), rows: rows.clone() };
    let context = ctx();
    let result = estimate::estimate_sampled_recovery(&derivation, &data, &config, &context)
        .expect("the control");
    assert_eq!(result.failed_replicates, 0, "the supported BCa procedure tolerates none");
    assert!(result.interval.lower <= result.interval.upper);

    let invalid = |what: &str, data: &SampledObservationInput, config: &SampledRecoveryConfig| {
        let error = refusal_of(
            estimate::estimate_sampled_recovery(&derivation, data, config, &context),
            what,
        );
        assert_eq!(error.detail, SampledRecoveryDetail::InvalidInput, "{what}: {error}");
    };
    invalid("one replicate", &data, &SampledRecoveryConfig { replicates: 1, ..config });
    invalid(
        "a tolerated failure under BCa",
        &data,
        &SampledRecoveryConfig { max_failed_fraction: 0.1, ..config },
    );
    invalid(
        "equal contrast levels",
        &data,
        &SampledRecoveryConfig { treated_level: 0.0, control_level: 0.0, ..config },
    );
    invalid(
        "a non-finite tolerance",
        &data,
        &SampledRecoveryConfig { normalization_tolerance: f64::NAN, ..config },
    );
    invalid("no rows", &SampledObservationInput { rows: Vec::new(), ..data.clone() }, &config);
    invalid(
        "another snapshot",
        &SampledObservationInput { snapshot_id: "another-snapshot".to_owned(), ..data.clone() },
        &config,
    );
    let mut repeated = rows.clone();
    repeated[1].id = repeated[0].id;
    invalid(
        "a repeated row id",
        &SampledObservationInput { rows: repeated, ..data.clone() },
        &config,
    );

    // Five rows cannot fill the eight complete-case cells the recovery formula divides by.
    let sparse =
        SampledObservationInput { snapshot_id: SNAPSHOT.to_string(), rows: seeded_rows(5, 11) };
    let error = refusal_of(
        estimate::estimate_sampled_recovery(&derivation, &sparse, &config, &context),
        "a zero complete-case cell",
    );
    assert_eq!(error.detail, SampledRecoveryDetail::UnrecoverablePattern, "{error}");
    assert!(!error.patterns.is_empty(), "the offending patterns are retained");
}

// -- learner-backed trial and dose transport ------------------------------------------------------

fn missing_evidence() -> TransportIdentification {
    TransportIdentification::MissingEvidence(MissingEvidenceCertificate {
        reason: Arc::from("s6.missing"),
        missing: Arc::from([VariableId::from_raw(0)]),
        message: Arc::from("a source regime is absent"),
    })
}

fn trial_diagram() -> SelectionDiagram {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    SelectionDiagram::try_new(graph, vec![]).unwrap()
}

fn trial_query() -> TransportQuery {
    TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0., 1.])),
            ),
        }),
        "trial",
        "target",
        [VariableId::from_raw(0)],
    )
}

/// A randomized source trial (rows 0..120) whose outcome is `1 + 2 t` exactly, and target
/// nonparticipants (rows 120..200): the transported contrast is exactly 2.
fn trial_input() -> TrialAipwInput {
    TrialAipwInput {
        features: vec![],
        covariates: vec![],
        outcome: (0..200).map(|i| if i < 120 { 1. + 2. * f64::from(i % 2) } else { 0. }).collect(),
        treatment: (0..200).map(|i| i % 2 == 1).collect(),
        source: (0..200).map(|i| i < 120).collect(),
        randomization: vec![0.5; 200],
        sampling: TrialSampling::NestedCohort,
    }
}

fn trial_options() -> TrialAipwOptions {
    TrialAipwOptions {
        outcome: LearnerSpec::Linear(LinearSpec::default()),
        membership: LearnerSpec::Logistic(LogisticSpec::default()),
        folds: 3,
        bootstrap: 0,
        ..TrialAipwOptions::default()
    }
}

/// A trial AIPW with caller learners runs no bootstrap, needs a direct or standardization
/// certificate, features equal to the certified standardizers, at least two folds, a nominal
/// level in `(0, 1)`, randomization probabilities strictly inside `(0, 1)` on source rows and a
/// live context; the control transports the exact contrast of two.
#[test]
fn s6_trial_aipw_with_factories_refuses_unsupported_inference_and_invalid_rows() {
    let options = trial_options();
    let outcome = resolve_for(options.outcome, PredictionTask::Regression).unwrap();
    let membership = resolve_for(options.membership, PredictionTask::BinaryProbability).unwrap();
    let id = TransportIdentifier::new().identify(&trial_diagram(), &trial_query()).unwrap();
    let run = |id: &TransportIdentification,
               input: &TrialAipwInput,
               options: &TrialAipwOptions,
               context: &ExecutionContext| {
        estimate::estimate_trial_aipw_with_factories(
            id,
            input,
            options,
            context,
            &*outcome,
            &*membership,
        )
    };
    let context = ExecutionContext::for_tests(11);
    let fitted = run(&id, &trial_input(), &options, &context).expect("the control");
    assert!((fitted.estimate - 2.0).abs() < 1e-6, "the exact contrast, got {}", fitted.estimate);
    assert!(fitted.external_nuisances_unverified);

    let bootstrapped = TrialAipwOptions { bootstrap: 5, ..options };
    let error = refusal_of(run(&id, &trial_input(), &bootstrapped, &context), "a bootstrap");
    assert_eq!(error.reason_code(), Some("route_not_supported"), "{error:?}");

    let invalid = |what: &str, error: EstimationError, needle: &str| {
        assert!(matches!(error, EstimationError::Data(_)), "{what}: {error:?}");
        assert!(format!("{error:?}").contains(needle), "{what}: {error:?}");
    };
    invalid(
        "a missing-evidence identification",
        refusal_of(run(&missing_evidence(), &trial_input(), &options, &context), "no certificate"),
        "requires a direct or standardization certificate",
    );
    invalid(
        "a feature the certificate does not name",
        refusal_of(
            run(&id, &TrialAipwInput { features: vec![0], ..trial_input() }, &options, &context),
            "a stray feature",
        ),
        "invalid certified trial AIPW input or options",
    );
    invalid(
        "one fold",
        refusal_of(
            run(&id, &trial_input(), &TrialAipwOptions { folds: 1, ..options }, &context),
            "one fold",
        ),
        "invalid certified trial AIPW input or options",
    );
    invalid(
        "a nominal level of one",
        refusal_of(
            run(
                &id,
                &trial_input(),
                &TrialAipwOptions { coverage_level: 1.0, ..options },
                &context,
            ),
            "level one",
        ),
        "invalid certified trial AIPW input or options",
    );
    let mut certain = vec![0.5; 200];
    certain[0] = 1.0;
    invalid(
        "a source row treated with certainty",
        refusal_of(
            run(
                &id,
                &TrialAipwInput { randomization: certain, ..trial_input() },
                &options,
                &context,
            ),
            "a randomization of one",
        ),
        "known randomization probabilities are invalid",
    );
    let error = refusal_of(run(&id, &trial_input(), &options, &cancelled_ctx()), "cancelled");
    assert_eq!(error.reason_code(), Some("transport_budget_cancel"), "{error:?}");
}

fn dose_diagram() -> SelectionDiagram {
    let mut graph = Admg::with_variables(3);
    for (from, to) in [(0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    SelectionDiagram::try_new(graph, vec![VariableId::from_raw(0)]).unwrap()
}

fn dose_query() -> SmoothedDoseTransportQuery {
    SmoothedDoseTransportQuery {
        outcome: VariableId::from_raw(2),
        dose: VariableId::from_raw(1),
        source_population: Arc::from("trial"),
        target_population: Arc::from("target"),
        grid: Arc::from([1.0, 2.0]),
        bandwidth: 0.5,
        kernel: SmoothingKernel::Epanechnikov,
        dose_support: (0.0, 4.0),
        density_provenance: Arc::from("known"),
    }
}

fn dose_options() -> SmoothedDoseOptions {
    SmoothedDoseOptions {
        folds: 3,
        basis: DoseBasis { degree: 2, knots: Vec::new(), interactions: false },
        min_membership_probability: 0.02,
        min_local_ess: 2.0,
        min_distinct_doses: 2,
        ..SmoothedDoseOptions::default()
    }
}

/// Ninety rows, fifty of them source rows, with doses spread over `[0, 4)` under the uniform
/// known density `1/4` and an outcome that is linear in the covariate and the dose plus a small
/// fixed disturbance.
fn dose_input() -> SmoothedDoseInput {
    let rows = 90_u32;
    let covariate: Vec<f64> = (0..rows).map(|i| f64::from((i * 37) % 91) / 45.0 - 1.0).collect();
    let dose: Vec<f64> = (0..rows).map(|i| 4.0 * f64::from((i * 29) % 90) / 90.0).collect();
    let outcome: Vec<f64> = (0..rows as usize)
        .map(|i| {
            1.0 + 0.5 * covariate[i] + 0.8 * dose[i] + 0.05 * (f64::from((i as u32 * 13) % 7) - 3.0)
        })
        .collect();
    SmoothedDoseInput {
        features: vec![0],
        covariates: vec![covariate],
        outcome,
        dose,
        dose_density: vec![0.25; rows as usize],
        source: (0..rows).map(|i| i % 9 < 5).collect(),
        sampling: TrialSampling::NestedCohort,
        sampling_weights: None,
        cluster: None,
        serial_lag: None,
    }
}

/// A smoothed dose transport with caller learners runs no bootstrap and no time-ordered folds,
/// needs a direct or standardization certificate, at least two folds, and a positive known dose
/// density inside the declared support on every source row; the control returns one estimate per
/// grid dose.
#[test]
fn s6_smoothed_dose_with_factories_refuses_unsupported_inference_and_invalid_rows() {
    let options = dose_options();
    let outcome = resolve_for(options.outcome, PredictionTask::Regression).unwrap();
    let membership = resolve_for(options.membership, PredictionTask::BinaryProbability).unwrap();
    let query = dose_query();
    let id =
        TransportIdentifier::new().identify(&dose_diagram(), &query.transport_query()).unwrap();
    let context = ExecutionContext::for_tests(7);
    let run = |id: &TransportIdentification,
               input: &SmoothedDoseInput,
               options: &SmoothedDoseOptions,
               context: &ExecutionContext| {
        estimate::estimate_smoothed_dose_with_factories(
            id,
            &query,
            input,
            options,
            context,
            &*outcome,
            &*membership,
        )
    };
    let fitted = run(&id, &dose_input(), &options, &context).expect("the control");
    assert_eq!(fitted.grid.len(), 2, "one point per declared grid dose");

    let bootstrapped = SmoothedDoseOptions { bootstrap: 5, ..dose_options() };
    let error = refusal_of(run(&id, &dose_input(), &bootstrapped, &context), "a bootstrap");
    assert_eq!(error.reason_code(), Some("route_not_supported"), "{error:?}");
    let lagged = SmoothedDoseInput { serial_lag: Some(2), ..dose_input() };
    let error = refusal_of(run(&id, &lagged, &options, &context), "time-ordered rows");
    assert_eq!(error.reason_code(), Some("route_not_supported"), "{error:?}");

    let invalid = |what: &str, error: EstimationError, needle: &str| {
        assert!(matches!(error, EstimationError::Data(_)), "{what}: {error:?}");
        assert!(format!("{error:?}").contains(needle), "{what}: {error:?}");
    };
    invalid(
        "a missing-evidence identification",
        refusal_of(run(&missing_evidence(), &dose_input(), &options, &context), "no certificate"),
        "requires a direct or standardization certificate",
    );
    invalid(
        "one fold",
        refusal_of(
            run(&id, &dose_input(), &SmoothedDoseOptions { folds: 1, ..dose_options() }, &context),
            "one fold",
        ),
        "invalid certified smoothed dose transport input or options",
    );
    let mut no_density = vec![0.25; 90];
    no_density[0] = 0.0;
    let error = refusal_of(
        run(
            &id,
            &SmoothedDoseInput { dose_density: no_density, ..dose_input() },
            &options,
            &context,
        ),
        "a zero known density on a source row",
    );
    let (code, detail) = coded(&error);
    assert_eq!(code, "transport_support_failure");
    assert_eq!(
        detail.as_deref(),
        Some(antecedent_core::reason_details::dose_response::DOSE_DENSITY_INVALID)
    );
    let error = refusal_of(run(&id, &dose_input(), &options, &cancelled_ctx()), "cancelled");
    assert_eq!(error.reason_code(), Some("transport_budget_cancel"), "{error:?}");
}

// -- transported constructors ---------------------------------------------------------------------

const PROVIDER: &str = "transport-constructors";

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn claim(value: f64) -> ClaimEnvelope {
    ClaimEnvelope::new(
        digest(1),
        ContractIdentities::new(
            digest(10),
            digest(11),
            Some(digest(12)),
            Some(digest(13)),
            digest(14),
            digest(15),
            digest(16),
        ),
        ClaimKind::Point,
        Some(value),
        Some(Arc::from("mmol_per_l")),
        ReasoningView::new(
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
        ),
        ClaimDomains::new(
            DomainStatus::Identified,
            DomainStatus::Supported,
            DomainStatus::Evaluated,
        ),
        None,
        [Arc::<str>::from("prior:p0")],
    )
}

fn bridge(
    claim_population: &str,
    selection_targets: &[&str],
) -> transported_constructors::TransportedSurrogateBridge {
    transported_constructors::TransportedSurrogateBridge {
        surrogate: ScientificQuantity {
            units: "mmol_per_l".into(),
            ..quantity("trial:biomarker", claim_population)
        },
        terminal: ScientificQuantity {
            units: "log_hazard".into(),
            ..quantity("trial:survival", claim_population)
        },
        validation: TrialLevelValidation {
            trials: [(0.0, 0.1), (0.5, 0.5), (1.0, 0.9), (1.5, 1.5)]
                .into_iter()
                .map(|(surrogate_effect, terminal_effect)| TrialEffectPair {
                    surrogate_effect,
                    terminal_effect,
                })
                .collect(),
            min_trials: 4,
            min_r_squared: 0.9,
        },
        validated_in: BridgeScope {
            population_id: "adults".into(),
            regime_id: "do(treatment=1)".into(),
        },
        validation_evidence: "meta-analysis:ckd-2024".into(),
        diagram: transported_constructors::BridgeSelectionDiagram {
            source_population: "adults".into(),
            target_population: claim_population.into(),
            selection_targets: selection_targets.iter().map(|s| (*s).to_owned()).collect(),
        },
        terminal_variable: "survival".into(),
        relation_modifiers: vec!["age".into()],
    }
}

/// A surrogate bridge carries a claim to another population only while no selection arrow
/// points into the terminal outcome and the claim lies outside the validated population; the
/// control maps a surrogate effect of 0.8 through the trial-level regression `0.06 + 0.92 x`
/// (least squares over the four validation trials) to 0.796.
#[test]
fn s6_surrogate_bridge_response_refuses_contradicted_premises_and_native_claims() {
    let built = transported_constructors::surrogate_bridge_response(
        &bridge("children", &["biomarker"]),
        &claim(0.8),
        PROVIDER,
    )
    .expect("the control");
    assert!((built.evaluation.value - 0.796).abs() < 1e-12, "{}", built.evaluation.value);

    // A selection arrow into the terminal outcome contradicts the transport premise.
    let refused = transported_constructors::surrogate_bridge_response(
        &bridge("children", &["survival"]),
        &claim(0.8),
        PROVIDER,
    )
    .unwrap_err();
    assert_eq!(refused.code, "bridge_assumption_missing");
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::scientific_bridge::TRANSPORT_PREMISE_CONTRADICTED_BY_SELECTION_DIAGRAM
    );
    assert!(refused.remedy.is_some());

    // A claim in the validated population is a native bridged claim, not a transported one.
    let refused = transported_constructors::surrogate_bridge_response(
        &bridge("adults", &[]),
        &claim(0.8),
        PROVIDER,
    )
    .unwrap_err();
    assert_eq!(refused.detail, DETAIL_NOT_TRANSPORTED);
}

fn rows(start: u32, end: u32) -> Vec<ObservationId> {
    (start..end).map(|i| ObservationId::from_key("registry", &i.to_le_bytes())).collect()
}

fn carried_transport() -> TransportIdentity {
    TransportIdentity {
        source_populations: vec!["trial_a".to_owned()],
        target_population: "registry".to_owned(),
        selection_diagram: digest(1),
        assumptions: vec!["outcome mechanism invariant".to_owned()],
    }
}

fn ledger_with_claim() -> (EvidenceLedger, SourceId, SourceId) {
    let mut ledger = EvidenceLedger::new();
    let cohort = ledger
        .add_source(
            SourceDeclaration::new("registry cohort", SourceKind::ObservationSet)
                .with_observations(rows(0, 100)),
        )
        .unwrap();
    let carried = ledger
        .add_source(
            SourceDeclaration::new("trial a claim", SourceKind::ExternalClaim)
                .with_observations(rows(1_000, 1_100))
                .with_lineage(Lineage::Original)
                .with_transport(carried_transport()),
        )
        .unwrap();
    (ledger, cohort, carried)
}

fn contribution(
    source: SourceId,
    estimate: f64,
    transport: Option<f64>,
) -> transported_constructors::TransportedContribution {
    transported_constructors::TransportedContribution {
        source,
        estimate,
        sampling_variance: 1.0,
        transport_variance: transport,
    }
}

/// A transported synthesis needs a transport variance on every transported contribution, a
/// non-blank native population and at least one transported source, and a refusal leaves the
/// ledger as it was; the control pools a native `y = 1, v = 1` with a transported `y = 2, v = 1`
/// of transport variance `0.5` to `1.4` with variance `0.6` (equal weights `1 / (v + t)` are
/// `1` and `1 / 1.5`).
#[test]
fn s6_transported_synthesis_response_refuses_undeclared_variance_and_blank_population() {
    let (mut ledger, cohort, carried) = ledger_with_claim();
    let method =
        transported_constructors::TransportedSynthesisMethod::Pool { sampling_covariance: None };
    let both = [contribution(cohort, 1.0, None), contribution(carried, 2.0, Some(0.5))];
    let before = ledger.state_digest();

    // The route's refusal before any ledger change: a blank native population.
    let refused = transported_constructors::transported_synthesis_response(
        &mut ledger,
        "blank population",
        &both,
        &method,
        Some("  "),
        quantity("pooled", "registry"),
        PROVIDER,
    )
    .unwrap_err();
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::transported_synthesis::NATIVE_POPULATION_BLANK
    );
    assert_eq!(refused.code, "invalid_argument");
    assert_eq!(ledger.state_digest(), before);

    // A transported claim without its transport variance.
    let refused = transported_constructors::transported_synthesis_response(
        &mut ledger,
        "no transport variance",
        &[contribution(cohort, 1.0, None), contribution(carried, 2.0, None)],
        &method,
        None,
        quantity("pooled", "registry"),
        PROVIDER,
    )
    .unwrap_err();
    assert_eq!(refused.code, "transport_missing_evidence");
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::transported_synthesis::TRANSPORT_VARIANCE_UNDECLARED
    );
    assert_eq!(ledger.state_digest(), before);

    // Native sources only: nothing was transported.
    let second = ledger
        .add_source(
            SourceDeclaration::new("second cohort", SourceKind::ObservationSet)
                .with_observations(rows(5_000, 5_100)),
        )
        .unwrap();
    let before = ledger.state_digest();
    let refused = transported_constructors::transported_synthesis_response(
        &mut ledger,
        "native only",
        &[contribution(cohort, 1.0, None), contribution(second, 1.5, None)],
        &method,
        None,
        quantity("pooled", "registry"),
        PROVIDER,
    )
    .unwrap_err();
    assert_eq!(refused.detail, DETAIL_NOT_TRANSPORTED);
    assert_eq!(ledger.state_digest(), before);

    // The control registers the synthesis and states it in the target population.
    let built = transported_constructors::transported_synthesis_response(
        &mut ledger,
        "pooled effect",
        &both,
        &method,
        Some("registry"),
        quantity("pooled", "registry"),
        PROVIDER,
    )
    .expect("the control");
    assert!((built.evaluation.estimate - 1.4).abs() < 1e-12, "{}", built.evaluation.estimate);
    assert!((built.evaluation.variance - 0.6).abs() < 1e-12, "{}", built.evaluation.variance);
    assert_ne!(ledger.state_digest(), before, "the synthesis is registered");
}

// -- the assumption range of a transported point --------------------------------------------------

fn sensitivity_spec() -> TransportSensitivitySpec {
    TransportSensitivitySpec {
        route: TransportRoute::StatisticalTransport,
        quantity: quantity("y", "target"),
        point_value: 0.4,
        family: ViolationFamily::AdditiveShift { bound: 0.2 },
        grid_points: 5,
        source_population: "source".into(),
        target_population: "target".into(),
        query_binding: "query".into(),
        provider_snapshot: "snapshot".into(),
        causal_contract_id: "contract".into(),
    }
}

fn declaration(route: TransportedRoute, sources: &[&str]) -> TransportDeclaration {
    TransportDeclaration {
        route,
        source_identity: "query".into(),
        source_populations: sources.iter().map(|s| (*s).to_owned()).collect(),
        target_population: "target".into(),
        transport_identities: vec!["selection-diagram".into()],
        assumptions: vec!["invariant mechanism".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: None,
        provider_id: "provider".into(),
        snapshot_id: "snapshot".into(),
        causal_contract_id: "contract".into(),
    }
}

/// The assumption range of a transported point value needs a route with a scalar premise, a
/// finite point, a positive finite bound, a grid of at least two points, a target distinct from
/// the source with the quantity stated in it, and no blank identity; the range of a response
/// also needs a named route and a coordinate the response has. The control is the additive
/// shift of `0.2` over five grid points: the range at the last point is `0.4 -+ 0.2`.
#[test]
fn s6_transport_assumption_range_refuses_specs_outside_its_stated_domain() {
    let range = transport_sensitivity::transport_assumption_range(&sensitivity_spec())
        .expect("the control");
    assert_eq!(range.grid().len(), 5);
    assert!((range.lower()[0] - 0.4).abs() < 1e-12 && (range.upper()[0] - 0.4).abs() < 1e-12);
    assert!((range.lower()[4] - 0.2).abs() < 1e-12 && (range.upper()[4] - 0.6).abs() < 1e-12);

    let refusal = |edit: &dyn Fn(&mut TransportSensitivitySpec)| {
        let mut spec = sensitivity_spec();
        edit(&mut spec);
        refusal_of(transport_sensitivity::transport_assumption_range(&spec), "an invalid spec")
    };
    assert!(matches!(
        refusal(&|s| s.route = TransportRoute::DiscoveredStructure),
        TransportSensitivityRefusal::NoScalarFamily { .. }
    ));
    assert!(matches!(
        refusal(&|s| s.point_value = f64::NAN),
        TransportSensitivityRefusal::NonFinitePoint
    ));
    for bound in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            refusal(&|s| s.family = ViolationFamily::AdditiveShift { bound }),
            TransportSensitivityRefusal::InvalidBound
        ));
    }
    for points in [0, 1] {
        assert!(matches!(
            refusal(&|s| s.grid_points = points),
            TransportSensitivityRefusal::InvalidGrid { .. }
        ));
    }
    assert!(matches!(
        refusal(&|s| {
            s.point_value = 0.0;
            s.family = ViolationFamily::ProportionalShift { bound: 0.2 };
        }),
        TransportSensitivityRefusal::ProportionalAtZero
    ));
    assert!(matches!(
        refusal(&|s| s.source_population = "target".into()),
        TransportSensitivityRefusal::NotTransported
    ));
    assert!(matches!(
        refusal(&|s| s.quantity.population_id = "source".into()),
        TransportSensitivityRefusal::QuantityNotInTarget { .. }
    ));
    assert!(matches!(
        refusal(&|s| s.query_binding = String::new()),
        TransportSensitivityRefusal::BlankIdentity(_)
    ));

    // The range of a response: a named route, a coordinate the response has, a valid grid.
    let response = TransportedResponse::declared_point(
        vec![quantity("y", "target")],
        vec![0.4],
        &declaration(TransportedRoute::Declared, &["source"]),
    )
    .expect("a declared point");
    let request = |route, coordinate, grid_points| TransportSensitivityRequest {
        coordinate,
        route,
        family: ViolationFamily::AdditiveShift { bound: 0.2 },
        grid_points,
    };
    let named = Some(TransportRoute::StatisticalTransport);
    let range = transport_sensitivity::transport_range(&response, &request(named, 0, 5))
        .expect("the control range");
    assert_eq!(range.grid().len(), 5);
    assert!(matches!(
        refusal_of(
            transport_sensitivity::transport_range(&response, &request(None, 0, 5)),
            "no route"
        ),
        TransportSensitivityEntryRefusal::RouteUndeclared
    ));
    assert!(matches!(
        refusal_of(
            transport_sensitivity::transport_range(&response, &request(named, 1, 5)),
            "a coordinate the response lacks"
        ),
        TransportSensitivityEntryRefusal::CoordinateOutOfRange { index: 1, available: 1 }
    ));
    assert!(matches!(
        refusal_of(
            transport_sensitivity::transport_range(&response, &request(named, 0, 1)),
            "a one-point grid"
        ),
        TransportSensitivityEntryRefusal::Range(TransportSensitivityRefusal::InvalidGrid { .. })
    ));
}

// -- z-transport ----------------------------------------------------------------------------------

const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);

fn binary(variable: VariableId) -> DiscreteAxis {
    DiscreteAxis { variable, values: Arc::from([Value::Bool(false), Value::Bool(true)]) }
}

/// `W -> Z` and `X -> Y`: two disconnected components.
fn disconnected() -> SelectionDiagram {
    let mut graph = Admg::with_variables(4);
    for (from, to) in [(0, 1), (2, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap()
}

/// The source's checked formula `P(Y = true | do(X = false)) = probability_true`, prepared
/// directly and compiled, so both entry families see the same input.
fn z_pair(
    probability_true: f64,
    context: &ExecutionContext,
) -> (PreparedZTransport, CompiledZTransport) {
    let diagram = disconnected();
    let (treatment, outcome, population) = (X, Y, "alpha");
    let nodes = [W, Z, X, Y];
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [treatment],
        [InterventionAssignment { variable: treatment, value: Value::Bool(false) }],
        [outcome],
        population,
        DistributionAvailability::Joint,
    )
    .unwrap();
    let snapshot = format!("{population}-joint");
    let coordinates: Vec<VariableCoordinate> = nodes
        .iter()
        .map(|&variable| VariableCoordinate {
            variable,
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect();
    let catalog = EvidenceCatalog::try_new(
        ["alpha", "beta", "target"].map(|name| {
            Environment::try_new(name, coordinates.clone(), Arc::<[VariableId]>::from([])).unwrap()
        }),
        [regime],
        [RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from(snapshot.as_str()),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        None,
    )
    .unwrap();
    let query = ZTransportQuery {
        outcomes: Arc::from([outcome]),
        treatments: Arc::from([treatment]),
        controllable: Arc::from([treatment]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: treatment,
            value: Value::Bool(false),
        }]),
        source: Arc::from(population),
        target: Arc::from("target"),
    };
    let ZTransportDecision::Identified(proof) = decide_z_transport_with_catalog(
        &diagram,
        &query,
        &catalog,
        SidLimits::default(),
        &ExecutionContext::for_tests(0),
    )
    .expect("identified") else {
        panic!("the component joint identifies");
    };
    let functional =
        antecedent_identify::bind_z_transport_catalog(&diagram, &query, &proof, &catalog).unwrap();
    let law = ExactDiscreteLaw::try_new(
        population,
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(treatment, Value::Bool(false))],
        [binary(outcome)],
        [1.0 - probability_true, probability_true],
        snapshot,
        LawTolerance::default(),
    )
    .unwrap();
    let data = ExactTransportData::try_new([law], 8).unwrap();
    let request = Assignment::from_pairs([(treatment, Value::Bool(false))]);
    let limits = ExactEvaluationLimits::default();
    let prepared = StudyBuilder::z_transport(
        diagram.clone(),
        functional.clone(),
        data.clone(),
        request.clone(),
        limits,
        context,
    )
    .unwrap();
    let compiled =
        Study::compile_z_transport(diagram, functional, data, request, limits, context).unwrap();
    (prepared, compiled)
}

fn outcome_probability(result: &ZTransportResult) -> f64 {
    let law = result.distribution();
    let slot = law.outcomes.iter().position(|o| *o == Y).expect("the outcome in the law");
    law.atoms
        .iter()
        .zip(law.probabilities.iter())
        .filter(|(atom, _)| atom[slot] == Value::Bool(true))
        .map(|(_, p)| *p)
        .sum()
}

fn assert_cancelled(what: &str, result: Result<ZTransportResult, IoError>) {
    match result {
        Err(IoError::Refused { code, message }) => {
            assert_eq!(code, "transport_budget_cancel", "{what}");
            assert!(message.contains("cancelled"), "{what}: {message}");
        }
        Err(other) => panic!("{what}: refused with a different error: {other:?}"),
        Ok(_) => panic!("{what}: was admitted"),
    }
}

/// A z-transport estimate re-evaluates the frozen formula only under a live context: a fired
/// cancellation token is refused with `transport_budget_cancel` by the prepared and the compiled
/// entry, the point-only and the posterior-interval variant alike; the control returns the
/// declared source probability `0.3` through every entry.
#[test]
fn s6_z_transport_estimate_refuses_a_cancelled_context() {
    let context = ctx();
    let (prepared, compiled) = z_pair(0.3, &context);
    for (what, result) in [
        ("prepared", PreparedZTransport::estimate(&prepared, &context)),
        ("compiled", CompiledZTransport::estimate(&compiled, &context)),
        (
            "prepared posterior",
            PreparedZTransport::estimate_bayesian(
                &prepared,
                BayesianTransportLawProvider::EmpiricalSupport,
                200,
                &context,
            ),
        ),
        (
            "compiled posterior",
            CompiledZTransport::estimate_bayesian(
                &compiled,
                BayesianTransportLawProvider::EmpiricalSupport,
                200,
                &context,
            ),
        ),
    ] {
        let result = result.unwrap_or_else(|error| panic!("{what}: the control: {error:?}"));
        assert!((outcome_probability(&result) - 0.3).abs() < 1e-12, "{what}");
    }

    let cancelled = cancelled_ctx();
    assert_cancelled("prepared", PreparedZTransport::estimate(&prepared, &cancelled));
    assert_cancelled("compiled", CompiledZTransport::estimate(&compiled, &cancelled));
    assert_cancelled(
        "prepared posterior",
        PreparedZTransport::estimate_bayesian(
            &prepared,
            BayesianTransportLawProvider::EmpiricalSupport,
            200,
            &cancelled,
        ),
    );
    assert_cancelled(
        "compiled posterior",
        CompiledZTransport::estimate_bayesian(
            &compiled,
            BayesianTransportLawProvider::EmpiricalSupport,
            200,
            &cancelled,
        ),
    );
}

// -- the registered surrogate formula -------------------------------------------------------------

fn surrogate_graph() -> Admg {
    let mut graph = Admg::with_variables(4);
    for (from, to) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    for (a, b) in [(0, 3), (1, 3), (1, 2)] {
        graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    graph
}

fn surrogate_diagram() -> SelectionDiagram {
    SelectionDiagram::try_new(surrogate_graph(), Arc::<[VariableId]>::from([])).unwrap()
}

fn surrogate_query() -> ZTransportQuery {
    ZTransportQuery {
        outcomes: Arc::from([Y]),
        treatments: Arc::from([X]),
        controllable: Arc::from([Z]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: Z,
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    }
}

fn surrogate_catalog() -> EvidenceCatalog {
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
    EvidenceCatalog::try_new(
        [Environment::try_new(
            "source",
            [W, Z, X, Y]
                .into_iter()
                .map(|variable| VariableCoordinate {
                    variable,
                    domain: VariableDomain::Unspecified,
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
    .unwrap()
}

fn surrogate_proof() -> Box<antecedent::identify::ZTransportDerivation> {
    let IdentifiedZTransport::Identified(proof) = identify::identify_z_transport(
        &surrogate_diagram(),
        &surrogate_query(),
        SidLimits::default(),
        &ctx(),
    )
    .unwrap() else {
        panic!("the registered surrogate formula identifies");
    };
    proof
}

/// The source law `P(W) P(X | W) P(Y | W, X)` under `do(Z = 0)` with `P(W) = (0.5, 0.5)`,
/// `P(X = 1 | W) = (0.4, 0.6)` and `P(Y = 1 | W, X)` of `(0.2, 0.6)` for `W = 0` and
/// `(0.3, 0.9)` for `W = 1`, cells ordered by `W`, `X`, `Y`.
fn surrogate_data() -> ExactTransportData {
    let law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [
            DiscreteAxis { variable: W, values: Arc::from([Value::Int64(0), Value::Int64(1)]) },
            binary(X),
            DiscreteAxis {
                variable: Y,
                values: Arc::from([Value::Float64(0.0), Value::Float64(1.0)]),
            },
        ],
        vec![0.24, 0.06, 0.08, 0.12, 0.14, 0.06, 0.03, 0.27],
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap();
    ExactTransportData::try_new([law], 1 << 20).unwrap()
}

/// A z-transport query needs controllable variables, distinct non-blank populations, observed
/// variables without repeats, outcomes apart from treatments and an assignment of controllable
/// variables only; a derivation binds only to the diagram and query it was derived for, and two
/// sources name distinct populations apart from the target. The control identifies the
/// registered surrogate formula and binds it to its catalog.
#[test]
fn s6_z_transport_identification_refuses_malformed_queries() {
    let proof = surrogate_proof();
    let catalog = surrogate_catalog();
    let bound: BoundZTransportFunctional = identify::bind_z_transport_catalog(
        &surrogate_diagram(),
        &surrogate_query(),
        &proof,
        &catalog,
    )
    .expect("the control binds");
    assert_eq!(bound.cited_regimes().len(), 1, "the one source regime the formula cites");

    let invalid_input = |error: IdentificationError, code: &str| match error {
        IdentificationError::InvalidInput { message } => assert_eq!(message, code),
        other => panic!("expected the invalid-input code {code}, got {other:?}"),
    };
    let queries = |what: &str, edit: ZTransportQuery, code: &str| {
        invalid_input(
            refusal_of(
                identify::identify_z_transport(
                    &surrogate_diagram(),
                    &edit,
                    SidLimits::default(),
                    &ctx(),
                ),
                what,
            ),
            code,
        );
        // The same query refuses before any catalog is read.
        invalid_input(
            refusal_of(
                identify::decide_z_transport_inspecting(
                    &surrogate_diagram(),
                    &edit,
                    &catalog,
                    SidLimits::default(),
                    &ctx(),
                ),
                what,
            ),
            code,
        );
    };
    queries(
        "one population as source and target",
        ZTransportQuery { target: Arc::from("source"), ..surrogate_query() },
        "z_transport.invalid_query",
    );
    queries(
        "a blank source",
        ZTransportQuery { source: Arc::from(" "), ..surrogate_query() },
        "z_transport.invalid_query",
    );
    queries(
        "an unknown outcome",
        ZTransportQuery { outcomes: Arc::from([VariableId::from_raw(9)]), ..surrogate_query() },
        "z_transport.unknown_variable",
    );
    queries(
        "a repeated treatment",
        ZTransportQuery { treatments: Arc::from([X, X]), ..surrogate_query() },
        "z_transport.duplicate_variable",
    );
    queries(
        "an outcome that is a treatment",
        ZTransportQuery { outcomes: Arc::from([X]), ..surrogate_query() },
        "z_transport.outcomes_overlap_treatments",
    );
    queries(
        "an assignment of a variable that is not controllable",
        ZTransportQuery {
            experiment_assignment: Arc::from([InterventionAssignment {
                variable: X,
                value: Value::Bool(false),
            }]),
            ..surrogate_query()
        },
        "z_transport.invalid_experiment_assignment",
    );
    let no_controllable =
        ZTransportQuery { controllable: Arc::<[VariableId]>::from([]), ..surrogate_query() };
    let error = refusal_of(
        identify::identify_z_transport(
            &surrogate_diagram(),
            &no_controllable,
            SidLimits::default(),
            &ctx(),
        ),
        "no controllable variable",
    );
    assert!(matches!(
        error,
        IdentificationError::UnsupportedInput {
            code: "z_transport.unsupported_controllable_count"
        }
    ));
    let error = refusal_of(
        identify::decide_z_transport_inspecting(
            &surrogate_diagram(),
            &no_controllable,
            &catalog,
            SidLimits::default(),
            &ctx(),
        ),
        "no controllable variable",
    );
    assert!(matches!(
        error,
        IdentificationError::UnsupportedInput {
            code: "z_transport.unsupported_controllable_count"
        }
    ));

    // A derivation binds only to the diagram it was derived for.
    let foreign = {
        let mut graph = Admg::with_variables(4);
        for (from, to) in [(0, 1), (1, 2), (2, 3)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap()
    };
    let error = refusal_of(
        identify::bind_z_transport_catalog(&foreign, &surrogate_query(), &proof, &catalog),
        "a foreign diagram",
    );
    assert!(matches!(
        error,
        IdentificationError::InvalidDerivation { code: "z_transport.proof_input_mismatch" }
    ));

    // Two sources must be distinct populations apart from the target.
    let source = |population: &str| ZTransportSourceSpec {
        population: Arc::from(population),
        controllable: Arc::<[VariableId]>::from([Z]),
        experiment_assignment: Arc::from(vec![InterventionAssignment {
            variable: Z,
            value: Value::Bool(false),
        }]),
        selection_targets: Arc::<[VariableId]>::from([]),
    };
    let two_sources = |first: &str, second: &str, target: &str| TwoSourceZTransportQuery {
        outcomes: Arc::from([Y]),
        treatments: Arc::from([X]),
        target: Arc::from(target),
        sources: [source(first), source(second)],
    };
    for (what, query) in [
        ("one source twice", two_sources("source", "source", "target")),
        ("a source that is the target", two_sources("source", "target", "target")),
    ] {
        invalid_input(
            refusal_of(
                identify::decide_two_source_z_transport(
                    &surrogate_graph(),
                    &query,
                    [&catalog, &catalog],
                    SidLimits::default(),
                    &ctx(),
                ),
                what,
            ),
            "z_transport.two_source_population_collision",
        );
    }
}

/// The one-factor mechanism sensitivity of a registered surrogate formula needs a contamination
/// fraction inside `[0, 1]`, a finite decision threshold, the diagram the proof was derived for
/// and a live context; the control is the hand baseline
/// `0.5 (0.6 - 0.2) + 0.5 (0.9 - 0.3) = 0.5` with a range that contains it.
#[test]
fn s6_z_transport_mechanism_sensitivity_refuses_invalid_fractions_and_foreign_proofs() {
    let diagram = surrogate_diagram();
    let proof = surrogate_proof();
    let functional = antecedent_identify::bind_z_transport_catalog(
        &diagram,
        &surrogate_query(),
        &proof,
        &surrogate_catalog(),
    )
    .unwrap();
    let data = surrogate_data();
    let context = ctx();

    let result = validate::z_transport_mechanism_sensitivity(
        &diagram,
        &functional,
        &data,
        0.1,
        None,
        &context,
    )
    .expect("the control");
    let response = &result.response;
    assert!((response.baseline - 0.5).abs() < 1e-9, "{}", response.baseline);
    assert!(response.minimum < response.baseline && response.baseline < response.maximum);
    assert_eq!(result.provider_snapshot, "snapshot-0");

    let fraction_rule = "maximum contamination fraction must be in [0, 1]";
    for fraction in [1.5, -0.1, f64::NAN, f64::INFINITY] {
        let error = refusal_of(
            validate::z_transport_mechanism_sensitivity(
                &diagram,
                &functional,
                &data,
                fraction,
                None,
                &context,
            ),
            "a fraction outside [0, 1]",
        );
        assert!(matches!(error, validate::ZTransportSensitivityError::InvalidSensitivity(_)));
        assert_eq!(error.to_string(), fraction_rule);
    }
    let error = refusal_of(
        validate::z_transport_mechanism_sensitivity(
            &diagram,
            &functional,
            &data,
            0.1,
            Some(f64::NAN),
            &context,
        ),
        "a non-finite threshold",
    );
    assert!(matches!(error, validate::ZTransportSensitivityError::InvalidSensitivity(_)));
    assert_eq!(error.to_string(), "contrast weights, outcome values, and threshold must be finite");

    let mut graph = Admg::with_variables(4);
    for (from, to) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let foreign = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
    assert_eq!(
        refusal_of(
            validate::z_transport_mechanism_sensitivity(
                &foreign,
                &functional,
                &data,
                0.1,
                None,
                &context,
            ),
            "a foreign diagram"
        ),
        validate::ZTransportSensitivityError::InvalidProof
    );
    assert_eq!(
        refusal_of(
            validate::z_transport_mechanism_sensitivity(
                &diagram,
                &functional,
                &data,
                0.1,
                None,
                &cancelled_ctx(),
            ),
            "a cancelled context"
        ),
        validate::ZTransportSensitivityError::Cancelled
    );
}
