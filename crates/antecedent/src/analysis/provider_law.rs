//! Verification of a conditional law a provider supplies, run by the library.
//!
//! A provider declares a law once ([`ProviderLawDeclaration`]) and answers its declared
//! operations through a [`LawExecutor`]. [`verify_provider_law`] validates the declaration,
//! then runs the executor at probe points placed over the declared parent domains, and checks
//! the executor against its own declaration:
//!
//! * the quantile inverts the distribution function (the generalised inverse for a discrete,
//!   integer-valued or atomic law);
//! * the mean of seeded draws agrees with the declared mean within a multiple of the draws'
//!   own standard error;
//! * a seeded call repeated with the same seeds returns bit-identical values;
//! * draws and quantiles stay inside the declared output support;
//! * the declared coupling round-trips (a value abduced through the coupling replays to
//!   itself), and an additive residual keeps the same mean and variance at every parent;
//! * a declared closed form, presented with [`verify_provider_law_with_closed_form`], agrees
//!   with the executor at the probe points;
//! * a declared log probability has total mass one, checked from the declared operations
//!   alone: summed over a finite or integer support (outward from the mode, with a bounded
//!   truncation remainder, where it is unbounded), integrated over a bounded interval, or,
//!   over an unbounded continuous support, held to at most one over the plan's probe range
//!   and to the fraction of seeded draws that fall in it.
//!
//! Only operations the declaration lists are called. Every observed value is computed here
//! from what the executor returned, and every expected value comes from a different
//! operation, from the declaration, or from the closed form.
//!
//! Passing the probes shows that the executor is coherent with its declaration at the probe
//! points. It shows nothing about whether the law is scientifically right. The receipt is
//! recorded as library-run, so a receipt of caller-reported observations never stands in for
//! it, and the receipt belongs to the declaration it was produced for: a change to any
//! declared field is a different declaration with a different digest.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::result_large_err,
    reason = "provider-law refusals return the shared ExternalRefusal on the cold path"
)]

use std::collections::VecDeque;
use std::sync::Arc;

use antecedent_contract::interface_contract::SupportDomain;
use antecedent_contract::{
    DisturbanceCoupling, ExternalCapability, ExternalContractError, ExternalRefusal,
    ExternalTrustState, ProviderLawDeclaration, ProviderLawFault, ProviderObjectIdentity,
    ProviderVerificationReceipt, VerificationProbe, VerificationProbeKind, capability_name,
    probe_name, verify_conditional_law_run,
};
use antecedent_core::{CanonicalWriter, CausalRng, ExecutionContext, derive_stream};
use antecedent_design::operation_vocabulary::{capability_of, operation_of};
use antecedent_kernels::special::norm_cdf;
use antecedent_model::compose::{MechanismForm, TabularRow};
use antecedent_model::provider_law::{
    LawCoupling, LawDescription, LawDomain, LawOperations, ProviderLawMechanism,
};
use antecedent_model::{
    DynamicMechanism, LawExecutor, MechanismWorkspace, ModelError, ParentBatch, ProviderFailure,
};
use antecedent_stats::result_law::Operation;

use crate::analysis::supplied_identity::Declaration;
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;

const FORM_TAG: &str = "antecedent.provider_law.closed_form.v1";
/// Tag of the question one verification of a provider law asks.
const VERIFICATION_QUESTION_TAG: &str = "antecedent.provider_law.verification.v1";
/// The evaluator the verification program names.
const VERIFICATION_EVALUATOR: &str = "verify_provider_law";
const ROLE_DRAWS: u64 = 1;
const ROLE_REFERENCE: u64 = 2;
const ROLE_ABDUCTION: u64 = 3;
/// Values of a declared operation evaluated in one call while a total mass is computed.
const MASS_CHUNK: usize = 4096;
/// Consecutive non-increasing terms, each below the tolerance, that end a sum over an
/// unbounded integer support.
const TAIL_RUN: usize = 16;
/// Values probed to locate the mode of an unbounded integer mass function.
const MODE_SEEDS: usize = 129;
/// Nodes and weights of the 15-point Kronrod rule and its embedded 7-point Gauss rule on
/// `[-1, 1]` (the nodes are symmetric; the last is the centre).
const KRONROD_NODES: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_4,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_47,
    0.0,
];
const KRONROD_WEIGHTS: [f64; 8] = [
    0.022_935_322_010_529_225,
    0.063_092_092_629_978_55,
    0.104_790_010_322_250_18,
    0.140_653_259_715_525_92,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_83,
];
const GAUSS_WEIGHTS: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_7,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

// ---------------------------------------------------------------------------
// The probe plan.
// ---------------------------------------------------------------------------

/// How a provider law is probed: how many points per parent, how many draws per sampling
/// probe, the seed, and the tolerances.
///
/// Every number is the caller's. Probe points are placed over the *declared* parent domains:
/// at the boundaries and interior of a bounded domain, at every level of a binary or
/// categorical parent (up to the plan's count, spread from first to last), and over
/// [`Self::with_probe_range`] for the unbounded side of a real or non-negative parent, which
/// the declaration cannot bound.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbePlan {
    points_per_parent: usize,
    corners: usize,
    draws: usize,
    levels: usize,
    standard_errors: f64,
    tolerance: f64,
    range_lower: f64,
    range_upper: f64,
    seed: u64,
}

impl ProbePlan {
    /// A plan with `points_per_parent` probe values for each parent, `draws` draws per
    /// sampling probe and the stream `seed`. The other numbers take the values documented on
    /// their setters.
    #[must_use]
    pub const fn new(points_per_parent: usize, draws: usize, seed: u64) -> Self {
        Self {
            points_per_parent,
            corners: 8,
            draws,
            levels: 9,
            standard_errors: 5.0,
            tolerance: 1e-9,
            range_lower: -3.0,
            range_upper: 3.0,
            seed,
        }
    }

    /// A documented default: five values per parent and 4096 draws per sampling probe.
    #[must_use]
    pub const fn standard(seed: u64) -> Self {
        Self::new(5, 4096, seed)
    }

    /// Probe at most `corners` corners of the parent box (corners combine the first and last
    /// probe value of every parent; the default is 8). The values along each parent axis
    /// through the centre are always probed.
    #[must_use]
    pub const fn with_corners(mut self, corners: usize) -> Self {
        self.corners = corners;
        self
    }

    /// The number of probability levels at which the quantile and the distribution function
    /// are compared, and the number of values at which a discrete law's probabilities are
    /// compared (the default is 9).
    #[must_use]
    pub const fn with_levels(mut self, levels: usize) -> Self {
        self.levels = levels;
        self
    }

    /// How many standard errors of the draws a sample mean, or a residual mean or variance,
    /// may differ from its expected value (the default is 5).
    #[must_use]
    pub const fn with_standard_errors(mut self, standard_errors: f64) -> Self {
        self.standard_errors = standard_errors;
        self
    }

    /// The absolute tolerance of the exact checks: a distribution function at a quantile, a
    /// round trip, a closed form (the default is `1e-9`). It is also the round-trip tolerance
    /// the verified law's mechanism is held to.
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// The range probed for a parent the declaration leaves unbounded: both ends for a real
    /// parent, the upper end for a non-negative one (the default is `[-3, 3]`).
    #[must_use]
    pub const fn with_probe_range(mut self, lower: f64, upper: f64) -> Self {
        self.range_lower = lower;
        self.range_upper = upper;
        self
    }

    fn validate(&self) -> Result<(), ExternalRefusal> {
        let bad = |field: &str, need: &str| Err(invalid_plan(field, need));
        if self.points_per_parent == 0 {
            return bad("points_per_parent", "at least one probe value per parent");
        }
        if self.draws < 2 {
            return bad("draws", "at least two draws per sampling probe");
        }
        if self.levels == 0 {
            return bad("levels", "at least one probability level");
        }
        if !(self.standard_errors.is_finite() && self.standard_errors > 0.0) {
            return bad("standard_errors", "a positive finite number of standard errors");
        }
        if !(self.tolerance.is_finite() && self.tolerance > 0.0) {
            return bad("tolerance", "a positive finite tolerance");
        }
        if !(self.range_lower.is_finite()
            && self.range_upper.is_finite()
            && self.range_lower < self.range_upper)
        {
            return bad("probe_range", "a finite range with its lower end below its upper end");
        }
        Ok(())
    }
}

fn invalid_plan(field: &str, need: &str) -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("invalid_argument"),
        "verify",
        antecedent_core::reason_details::external_object_verification::INVALID_PROBE,
    )
    .with_offending(format!("probe plan: {field}"))
    .with_expected(need)
}

// ---------------------------------------------------------------------------
// The declaration as the model reads it.
// ---------------------------------------------------------------------------

fn law_domain(domain: &SupportDomain, integer_valued: bool) -> LawDomain {
    match domain {
        SupportDomain::Real if integer_valued => LawDomain::Integer { lower: None, upper: None },
        SupportDomain::Real => LawDomain::Real,
        SupportDomain::NonNegative if integer_valued => {
            LawDomain::Integer { lower: Some(0.0), upper: None }
        }
        SupportDomain::NonNegative => LawDomain::NonNegative,
        SupportDomain::Binary => LawDomain::Binary,
        SupportDomain::Interval { lower_bits, upper_bits } => {
            let (lower, upper) = (f64::from_bits(*lower_bits), f64::from_bits(*upper_bits));
            if integer_valued {
                LawDomain::Integer { lower: Some(lower.ceil()), upper: Some(upper.floor()) }
            } else {
                LawDomain::Interval { lower, upper }
            }
        }
        SupportDomain::Categorical { levels } => LawDomain::Categorical { levels: levels.len() },
    }
}

/// The description of a declared law that the model's mechanism runs under: its parent
/// domains, output support, atoms, operations, coupling and residual reference, with the
/// round-trip tolerance its receipt records.
pub(crate) fn law_description(
    declaration: &ProviderLawDeclaration,
    round_trip_tolerance: f64,
) -> LawDescription {
    LawDescription {
        name: declaration.contract.identity.object_id.clone(),
        operations: LawOperations {
            mean: declares_operation(declaration, Operation::Mean),
            sample: declares_operation(declaration, Operation::Sample),
            cdf: declares_operation(declaration, Operation::Cdf),
            quantile: declares_operation(declaration, Operation::Quantile),
            log_probability: declares_operation(declaration, Operation::Density),
        },
        parent_domains: declaration.parent_domains.iter().map(|d| law_domain(d, false)).collect(),
        output: law_domain(&declaration.output_support, declaration.integer_valued),
        atoms: declaration.atoms.clone(),
        coupling: match declaration.coupling {
            DisturbanceCoupling::None => LawCoupling::None,
            DisturbanceCoupling::AdditiveResidual => LawCoupling::AdditiveResidual,
            DisturbanceCoupling::RankPreserving => LawCoupling::RankPreserving,
        },
        residual_reference: declaration.residual_reference.clone(),
        round_trip_tolerance,
    }
}

/// Whether the declaration lists the provider capability that `operation` is.
///
/// A law operation with no provider capability is not declared. A capability that does not map
/// back to the same operation is not declared either.
fn declares_operation(declaration: &ProviderLawDeclaration, operation: Operation) -> bool {
    capability_of(operation).is_some_and(|capability| {
        operation_of(capability) == Some(operation) && declaration.declares(capability)
    })
}

// ---------------------------------------------------------------------------
// The closed form a declaration may carry as a digest.
// ---------------------------------------------------------------------------

/// A closed form a declaration names by its digest, presented so the library can check the
/// executor against it.
///
/// A form is either linear-Gaussian (an intercept, one coefficient per declared parent in the
/// declared order, and a residual variance) or a finite conditional table (the levels of the
/// output and, for each configuration of the parents, the probability of each level). The
/// constructors validate the numbers; the form is checked against the declaration it is
/// presented with when the law is verified.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderClosedForm {
    kind: FormKind,
}

#[derive(Clone, Debug, PartialEq)]
enum FormKind {
    LinearGaussian { intercept: f64, variance: f64, coefficients: Vec<f64> },
    Table { levels: Vec<String>, rows: Vec<(Vec<String>, Vec<f64>)> },
}

fn invalid_closed_form(why: &str) -> ExternalRefusal {
    let mut refusal = ExternalContractError::InvalidDeclaration.to_refusal();
    refusal.stage = "declare";
    refusal.with_offending("closed form").with_expected(why)
}

impl ProviderClosedForm {
    /// `Y | parents ~ Normal(intercept + sum_i coefficients[i] * parent_i, residual_variance)`,
    /// with one coefficient per declared parent in the declared order.
    ///
    /// # Errors
    /// A number that is not finite, or a residual variance that is not positive.
    pub fn linear_gaussian(
        intercept: f64,
        coefficients: &[f64],
        residual_variance: f64,
    ) -> Result<Self, ExternalRefusal> {
        if !intercept.is_finite() || coefficients.iter().any(|c| !c.is_finite()) {
            return Err(invalid_closed_form("a finite intercept and finite coefficients"));
        }
        if !(residual_variance.is_finite() && residual_variance > 0.0) {
            return Err(invalid_closed_form("a positive finite residual variance"));
        }
        Ok(Self {
            kind: FormKind::LinearGaussian {
                intercept,
                variance: residual_variance,
                coefficients: coefficients.to_vec(),
            },
        })
    }

    /// A finite conditional table. `levels` are the output levels; each row is
    /// `(parent levels in the declared parent order, probability of each output level in the
    /// order of levels)`.
    ///
    /// # Errors
    /// No levels or a repeated level, a row of the wrong width, a probability that is not in
    /// `[0, 1]` or a row that does not sum to one, or rows that disagree on the number of
    /// parents.
    pub fn finite_table(
        levels: &[String],
        rows: &[(Vec<String>, Vec<f64>)],
    ) -> Result<Self, ExternalRefusal> {
        if levels.is_empty()
            || levels.iter().enumerate().any(|(i, level)| levels[..i].contains(level))
        {
            return Err(invalid_closed_form("one or more distinct output levels"));
        }
        let width = rows.first().map(|(parents, _)| parents.len());
        for (parents, probabilities) in rows {
            let sum: f64 = probabilities.iter().sum();
            if probabilities.len() != levels.len()
                || probabilities.iter().any(|p| !(p.is_finite() && (0.0..=1.0).contains(p)))
                || (sum - 1.0).abs() > 1e-6
                || Some(parents.len()) != width
            {
                return Err(invalid_closed_form(
                    "rows with one probability per output level, summing to one, over the same \
                     number of parents",
                ));
            }
        }
        Ok(Self { kind: FormKind::Table { levels: levels.to_vec(), rows: rows.to_vec() } })
    }

    /// The form as the model describes it, with the declaration's parent names.
    fn to_model(
        &self,
        declaration: &ProviderLawDeclaration,
    ) -> Result<MechanismForm, ExternalRefusal> {
        let parents = &declaration.parents;
        match &self.kind {
            FormKind::LinearGaussian { intercept, variance, coefficients } => {
                if coefficients.len() != parents.len() {
                    return Err(invalid_form(
                        declaration,
                        "one coefficient per declared parent, in the declared order",
                    ));
                }
                Ok(MechanismForm::LinearGaussian {
                    intercept: *intercept,
                    sigma: variance.sqrt(),
                    coefficients: parents
                        .iter()
                        .cloned()
                        .zip(coefficients.iter().copied())
                        .collect(),
                })
            }
            FormKind::Table { levels, rows } => {
                if rows.iter().any(|(row_parents, _)| row_parents.len() != parents.len()) {
                    return Err(invalid_form(
                        declaration,
                        "table rows over exactly the declared parents, in the declared order",
                    ));
                }
                Ok(MechanismForm::Tabular {
                    levels: levels.clone(),
                    rows: rows
                        .iter()
                        .map(|(parent_levels, probabilities)| TabularRow {
                            parent_levels: parents
                                .iter()
                                .cloned()
                                .zip(parent_levels.iter().cloned())
                                .collect(),
                            probabilities: levels
                                .iter()
                                .cloned()
                                .zip(probabilities.iter().copied())
                                .collect(),
                        })
                        .collect(),
                })
            }
        }
    }
}

/// The canonical digest of a closed form: the value a declaration's `closed_form_digest`
/// holds when the declaration names this form.
#[must_use]
pub fn closed_form_digest(form: &ProviderClosedForm) -> String {
    let mut stream = CanonicalWriter::new(FORM_TAG);
    match &form.kind {
        FormKind::LinearGaussian { intercept, variance, coefficients } => {
            stream.word(1).real(*intercept).real(*variance).reals(coefficients);
        }
        FormKind::Table { levels, rows } => {
            stream.word(2).texts(levels.as_slice());
            stream.ordered_items(rows, |stream, (parent_levels, probabilities)| {
                stream.texts(parent_levels.as_slice()).reals(probabilities);
            });
        }
    }
    stream.finish_hex()
}

#[allow(
    clippy::cast_precision_loss,
    reason = "a level index is far below 2^53 and converts exactly"
)]
fn level_code(domain: &SupportDomain, name: &str) -> Option<f64> {
    match domain {
        SupportDomain::Binary => match name {
            "0" => Some(0.0),
            "1" => Some(1.0),
            _ => None,
        },
        SupportDomain::Categorical { levels } => {
            levels.iter().position(|level| level == name).map(|index| index as f64)
        }
        _ => None,
    }
}

fn invalid_form(declaration: &ProviderLawDeclaration, why: &str) -> ExternalRefusal {
    let mut refusal = ExternalContractError::InvalidDeclaration.to_refusal();
    refusal.stage = "verify";
    refusal
        .with_offending(format!("closed form of `{}`", declaration.contract.identity.object_id))
        .with_expected(why)
}

/// Whether the closed form can describe the declared law at all.
fn check_form(
    declaration: &ProviderLawDeclaration,
    form: &MechanismForm,
) -> Result<(), ExternalRefusal> {
    match form {
        MechanismForm::LinearGaussian { intercept, sigma, coefficients } => {
            if !(intercept.is_finite() && sigma.is_finite() && *sigma > 0.0) {
                return Err(invalid_form(declaration, "a finite intercept and a positive scale"));
            }
            if declaration.output_support != SupportDomain::Real || declaration.integer_valued {
                return Err(invalid_form(
                    declaration,
                    "a linear-Gaussian form needs an output support that is the whole real line",
                ));
            }
            let named = |name: &String| declaration.parents.contains(name);
            if coefficients.iter().any(|(name, value)| !named(name) || !value.is_finite()) {
                return Err(invalid_form(
                    declaration,
                    "finite coefficients on declared parents only",
                ));
            }
        }
        MechanismForm::Tabular { rows, .. } => {
            let finite = |domain: &SupportDomain| {
                matches!(domain, SupportDomain::Binary | SupportDomain::Categorical { .. })
            };
            if declaration.integer_valued
                || !finite(&declaration.output_support)
                || !declaration.parent_domains.iter().all(finite)
            {
                return Err(invalid_form(
                    declaration,
                    "a table needs a binary or categorical output and parents",
                ));
            }
            let bad_row = |row: &TabularRow| {
                row.probabilities.iter().any(|(level, p)| {
                    !p.is_finite()
                        || *p < 0.0
                        || level_code(&declaration.output_support, level).is_none()
                }) || (row.probabilities.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() > 1e-6
            };
            if rows.iter().any(bad_row) {
                return Err(invalid_form(
                    declaration,
                    "rows of probabilities over the output levels that sum to one",
                ));
            }
        }
    }
    Ok(())
}

fn tabular_row<'a>(
    declaration: &ProviderLawDeclaration,
    rows: &'a [TabularRow],
    point: &[f64],
) -> Option<&'a TabularRow> {
    rows.iter().find(|row| {
        row.parent_levels.len() == declaration.parents.len()
            && declaration.parents.iter().zip(point).zip(&declaration.parent_domains).all(
                |((name, &value), domain)| {
                    row.parent_levels
                        .iter()
                        .any(|(p, level)| p == name && level_code(domain, level) == Some(value))
                },
            )
    })
}

/// `(output code, probability)` of the table at `point`.
fn table_masses(
    declaration: &ProviderLawDeclaration,
    rows: &[TabularRow],
    point: &[f64],
) -> Option<Vec<(f64, f64)>> {
    tabular_row(declaration, rows, point)?
        .probabilities
        .iter()
        .map(|(level, p)| Some((level_code(&declaration.output_support, level)?, *p)))
        .collect()
}

fn form_mean(
    declaration: &ProviderLawDeclaration,
    form: &MechanismForm,
    point: &[f64],
) -> Option<f64> {
    match form {
        MechanismForm::LinearGaussian { intercept, coefficients, .. } => Some(
            intercept
                + coefficients.iter().fold(0.0, |sum, (name, coefficient)| {
                    let at = declaration.parents.iter().position(|p| p == name);
                    sum + at.map_or(0.0, |index| coefficient * point[index])
                }),
        ),
        MechanismForm::Tabular { rows, .. } => Some(
            table_masses(declaration, rows, point)?.iter().map(|(code, p)| code * p).sum::<f64>(),
        ),
    }
}

/// The values at which the form's distribution function is compared with the executor's.
fn form_thresholds(
    declaration: &ProviderLawDeclaration,
    form: &MechanismForm,
    point: &[f64],
) -> Option<Vec<f64>> {
    match form {
        MechanismForm::LinearGaussian { sigma, .. } => {
            let mean = form_mean(declaration, form, point)?;
            Some([-1.0, 0.0, 1.0].iter().map(|z| mean + sigma * z).collect())
        }
        MechanismForm::Tabular { rows, .. } => {
            Some(table_masses(declaration, rows, point)?.iter().map(|(code, _)| *code).collect())
        }
    }
}

fn form_cdf(
    declaration: &ProviderLawDeclaration,
    form: &MechanismForm,
    point: &[f64],
    threshold: f64,
) -> Option<f64> {
    match form {
        MechanismForm::LinearGaussian { sigma, .. } => {
            let mean = form_mean(declaration, form, point)?;
            Some(norm_cdf((threshold - mean) / sigma))
        }
        MechanismForm::Tabular { rows, .. } => Some(
            table_masses(declaration, rows, point)?
                .iter()
                .filter(|(code, _)| *code <= threshold)
                .map(|(_, p)| p)
                .sum::<f64>(),
        ),
    }
}

// ---------------------------------------------------------------------------
// Refusals.
// ---------------------------------------------------------------------------

fn describe_point(declaration: &ProviderLawDeclaration, point: &[f64]) -> String {
    if point.is_empty() {
        return "no parents".to_owned();
    }
    declaration
        .parents
        .iter()
        .zip(point)
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn provider_failed(operation: ExternalCapability, failure: &ProviderFailure) -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("callback_provider_unavailable"),
        "verify",
        antecedent_core::reason_details::callback_protocol::PROVIDER_FAILED,
    )
    .with_offending(capability_name(operation))
    .with_supplied(failure.message())
}

fn cancelled() -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("cancelled_no_claim"),
        "verify",
        antecedent_core::reason_details::callback_protocol::CANCELLED,
    )
    .with_offending("provider law verification")
}

fn missing_probe(kind: VerificationProbeKind) -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("external_verification_failed"),
        "verify",
        antecedent_core::reason_details::external_object_verification::MISSING_PROBE,
    )
    .with_offending(probe_name(kind))
    .with_remedy(
        "declare operations the library can compare with one another (a distribution function \
         with its quantile, or a mean with draws) or a finite support",
    )
}

/// The refusal for a log probability that nothing else can check: the declaration that would
/// make the law verifiable is named.
fn unverifiable_density() -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("external_verification_failed"),
        "verify",
        antecedent_core::reason_details::external_object_verification::MISSING_PROBE,
    )
    .with_offending(probe_name(VerificationProbeKind::Normalization))
    .with_expected(
        "a way to check the total mass of the declared log density, which has an unbounded \
         continuous support and no second operation",
    )
    .with_remedy(
        "declare a sample operation (the mass of the density over the plan's probe range is \
         compared with the fraction of seeded draws in it), or a distribution function with \
         its quantile, or declare a bounded output support (an interval) or an integer-valued \
         or finite one",
    )
}

fn form_not_presented() -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("external_verification_failed"),
        "verify",
        antecedent_core::reason_details::external_object_verification::MISSING_PROBE,
    )
    .with_offending(probe_name(VerificationProbeKind::ClosedFormAgreement))
    .with_expected(
        "the closed form the declaration names, presented to verify_provider_law_with_closed_form",
    )
    .with_remedy(
        "verify with verify_provider_law_with_closed_form, presenting the closed form whose \
         digest is the declaration's closed_form_digest",
    )
}

fn model_refusal(
    error: &ModelError,
    kind: VerificationProbeKind,
    declaration: &ProviderLawDeclaration,
    point: &[f64],
) -> ExternalRefusal {
    use antecedent_core::reason_details::callback_protocol as detail;
    match error {
        ModelError::ProviderLawFailed { operation, invalid_output, message, .. } => {
            let (code, why) = if *invalid_output {
                (
                    antecedent_core::reason_code!("callback_output_invalid"),
                    detail::OUTPUT_NOT_FINITE,
                )
            } else {
                (
                    antecedent_core::reason_code!("callback_provider_unavailable"),
                    detail::PROVIDER_FAILED,
                )
            };
            ExternalRefusal::new(code, "verify", why)
                .with_offending(format!("{operation} at {}", describe_point(declaration, point)))
                .with_supplied(message.clone())
        }
        ModelError::DeclaredRegionViolated { value, .. } => ExternalRefusal::new(
            antecedent_core::reason_code!("callback_output_invalid"),
            "verify",
            detail::OUTPUT_OUTSIDE_SUPPORT,
        )
        .with_offending(format!(
            "{} at {}",
            probe_name(VerificationProbeKind::Support),
            describe_point(declaration, point)
        ))
        .with_supplied(value.clone()),
        other => ExternalRefusal::new(
            antecedent_core::reason_code!("external_verification_failed"),
            "verify",
            antecedent_core::reason_details::external_object_verification::FAILED_PROBE,
        )
        .with_offending(format!("{} at {}", probe_name(kind), describe_point(declaration, point)))
        .with_supplied(other.to_string()),
    }
}

fn admission_refusal(error: &antecedent_core::execution::AdmissionError) -> ExternalRefusal {
    if matches!(error, antecedent_core::execution::AdmissionError::Cancelled) {
        return cancelled();
    }
    ExternalRefusal::new(
        antecedent_core::reason_code!("execution_resource_limit"),
        "verify",
        antecedent_core::reason_details::mechanism_composition::PROVIDER_LAW_RESOURCE_REFUSED,
    )
    .with_offending("probe buffers of the provider law verification")
    .with_supplied(error.to_string())
    .with_remedy("raise the memory limit or lower the probe plan's draws and levels")
}

fn work_refusal(what: &str, limit: u64) -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("execution_resource_limit"),
        "verify",
        antecedent_core::reason_details::mechanism_composition::PROVIDER_LAW_RESOURCE_REFUSED,
    )
    .with_offending(what.to_owned())
    .with_expected(format!("at most {limit} evaluations of the declared operations"))
    .with_remedy("raise the context's work limit or narrow the probe range of the plan")
}

// ---------------------------------------------------------------------------
// Numbers.
// ---------------------------------------------------------------------------

/// How far `value` lies outside the declared support: zero inside, and the distance to the
/// nearest point otherwise. A non-integer value of an integer-valued law adds its distance to
/// the nearest integer.
#[allow(
    clippy::cast_precision_loss,
    reason = "a level count is far below 2^53 and converts exactly"
)]
pub(crate) fn support_gap(support: &SupportDomain, integer_valued: bool, value: f64) -> f64 {
    let domain = match support {
        SupportDomain::Real => 0.0,
        SupportDomain::NonNegative => (-value).max(0.0),
        SupportDomain::Binary => value.abs().min((value - 1.0).abs()),
        SupportDomain::Interval { lower_bits, upper_bits } => {
            let (lower, upper) = (f64::from_bits(*lower_bits), f64::from_bits(*upper_bits));
            (lower - value).max(value - upper).max(0.0)
        }
        SupportDomain::Categorical { levels } => {
            let top = levels.len().saturating_sub(1) as f64;
            (value - value.round().clamp(0.0, top)).abs()
        }
    };
    domain + if integer_valued { (value - value.round()).abs() } else { 0.0 }
}

/// How far `value` lies outside the convex hull of the support, for a mean.
#[allow(
    clippy::cast_precision_loss,
    reason = "a level count is far below 2^53 and converts exactly"
)]
pub(crate) fn hull_gap(support: &SupportDomain, value: f64) -> f64 {
    match support {
        SupportDomain::Binary => (-value).max(value - 1.0).max(0.0),
        SupportDomain::Categorical { levels } => {
            (-value).max(value - levels.len().saturating_sub(1) as f64).max(0.0)
        }
        other => support_gap(other, false, value),
    }
}

#[derive(Clone, Copy, Debug)]
struct Moments {
    mean: f64,
    variance: f64,
    se_mean: f64,
    se_variance: f64,
}

impl Moments {
    #[allow(
        clippy::cast_precision_loss,
        reason = "the number of residuals is far below 2^53 and converts exactly"
    )]
    fn of(values: &[f64]) -> Self {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let central = |power: i32| values.iter().map(|v| (v - mean).powi(power)).sum::<f64>() / n;
        let second = central(2);
        let variance = if n > 1.0 { second * n / (n - 1.0) } else { 0.0 };
        let fourth = central(4);
        Self {
            mean,
            variance,
            se_mean: (variance / n).sqrt(),
            se_variance: ((fourth - second * second).max(0.0) / n).sqrt(),
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "a probe count is far below 2^53 and converts exactly"
)]
fn spaced(lower: f64, upper: f64, count: usize) -> Vec<f64> {
    if count == 1 || lower >= upper {
        return vec![if lower >= upper { lower } else { lower + (upper - lower) / 2.0 }];
    }
    (0..count).map(|i| lower + (upper - lower) * (i as f64 / (count - 1) as f64)).collect()
}

#[allow(
    clippy::cast_precision_loss,
    reason = "a level count is far below 2^53 and converts exactly"
)]
fn level_codes(levels: usize, count: usize) -> Vec<f64> {
    if count >= levels {
        return (0..levels).map(|i| i as f64).collect();
    }
    if count == 1 {
        return vec![0.0];
    }
    let mut codes: Vec<f64> =
        (0..count).map(|i| (i as f64 * (levels - 1) as f64 / (count - 1) as f64).round()).collect();
    codes.dedup();
    codes
}

/// What the total mass of a declared log probability is computed over.
#[derive(Clone, Copy, Debug, PartialEq)]
enum MassSupport {
    /// Finite levels or integers `lower..=upper`, either end possibly infinite.
    Countable { lower: f64, upper: f64 },
    /// A bounded continuous interval.
    Bounded { lower: f64, upper: f64 },
    /// A continuous support unbounded on a side, integrated over the plan's probe range.
    Unbounded { lower: f64, upper: f64 },
}

#[allow(
    clippy::cast_precision_loss,
    reason = "a level count is far below 2^53 and converts exactly"
)]
fn mass_support(
    declaration: &ProviderLawDeclaration,
    plan: &ProbePlan,
) -> Result<MassSupport, ExternalRefusal> {
    let integer = declaration.integer_valued;
    Ok(match &declaration.output_support {
        SupportDomain::Binary => MassSupport::Countable { lower: 0.0, upper: 1.0 },
        SupportDomain::Categorical { levels } => {
            MassSupport::Countable { lower: 0.0, upper: levels.len().saturating_sub(1) as f64 }
        }
        SupportDomain::Interval { lower_bits, upper_bits } => {
            let (lower, upper) = (f64::from_bits(*lower_bits), f64::from_bits(*upper_bits));
            if integer {
                MassSupport::Countable { lower: lower.ceil(), upper: upper.floor() }
            } else {
                MassSupport::Bounded { lower, upper }
            }
        }
        SupportDomain::NonNegative if integer => {
            MassSupport::Countable { lower: 0.0, upper: f64::INFINITY }
        }
        SupportDomain::NonNegative => {
            let lower = plan.range_lower.max(0.0);
            if plan.range_upper <= lower {
                return Err(invalid_plan(
                    "probe_range",
                    "an upper end above zero for a non-negative output",
                ));
            }
            MassSupport::Unbounded { lower, upper: plan.range_upper }
        }
        SupportDomain::Real if integer => {
            MassSupport::Countable { lower: f64::NEG_INFINITY, upper: f64::INFINITY }
        }
        SupportDomain::Real => {
            MassSupport::Unbounded { lower: plan.range_lower, upper: plan.range_upper }
        }
    })
}

/// Whether the declared log probability is the only operation that can show the total mass
/// is one: a distribution function with its quantile shows it by inversion instead.
fn needs_mass_normalization(declaration: &ProviderLawDeclaration) -> bool {
    declaration.declares(ExternalCapability::LogProbability)
        && !(declaration.declares(ExternalCapability::Cdf)
            && declaration.declares(ExternalCapability::Quantile))
}

/// The integers probed to locate the mode of an integer mass function that is unbounded on a
/// side: spread over the plan's probe range inside the support.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the seed count is the non-negative whole number of integers in the range, capped at MODE_SEEDS, so the float-to-count cast neither truncates nor changes sign, and indices convert exactly"
)]
fn mode_seeds(plan: &ProbePlan, lower: f64, upper: f64) -> Vec<f64> {
    let low = plan.range_lower.ceil().max(lower);
    let high = plan.range_upper.floor().min(upper);
    if low > high {
        let centre = (0.5 * (plan.range_lower + plan.range_upper)).round();
        return vec![centre.clamp(lower, upper)];
    }
    let count = ((high - low + 1.0).min(MODE_SEEDS as f64)) as usize;
    let mut seeds: Vec<f64> = (0..count)
        .map(|i| {
            if count == 1 {
                low
            } else {
                low + ((high - low) * i as f64 / (count - 1) as f64).round()
            }
        })
        .collect();
    seeds.dedup();
    seeds
}

/// One panel of an adaptive Gauss-Kronrod integration.
#[derive(Clone, Copy)]
struct Panel {
    lower: f64,
    upper: f64,
    value: f64,
    error: f64,
}

fn domain_values(
    domain: &SupportDomain,
    count: usize,
    range: (f64, f64),
) -> Result<Vec<f64>, &'static str> {
    match domain {
        SupportDomain::Real => Ok(spaced(range.0, range.1, count)),
        SupportDomain::NonNegative => {
            if range.1 > 0.0 {
                Ok(spaced(range.0.max(0.0), range.1, count))
            } else {
                Err("an upper end above zero for a non-negative parent")
            }
        }
        SupportDomain::Interval { lower_bits, upper_bits } => {
            Ok(spaced(f64::from_bits(*lower_bits), f64::from_bits(*upper_bits), count))
        }
        SupportDomain::Binary => Ok(level_codes(2, count)),
        SupportDomain::Categorical { levels } => Ok(level_codes(levels.len(), count)),
    }
}

fn push_unique(points: &mut Vec<Vec<f64>>, point: Vec<f64>) {
    if !points.contains(&point) {
        points.push(point);
    }
}

/// The probe points: the centre of the declared parent box, every probed value of each parent
/// with the others at the centre, and up to the plan's number of corners.
fn probe_points(
    declaration: &ProviderLawDeclaration,
    plan: &ProbePlan,
) -> Result<Vec<Vec<f64>>, ExternalRefusal> {
    let range = (plan.range_lower, plan.range_upper);
    let mut lists = Vec::with_capacity(declaration.parents.len());
    for (name, domain) in declaration.parents.iter().zip(&declaration.parent_domains) {
        let values = domain_values(domain, plan.points_per_parent, range)
            .map_err(|need| invalid_plan(&format!("probe_range for parent `{name}`"), need))?;
        lists.push(values);
    }
    let centre: Vec<f64> = lists.iter().map(|list| list[list.len() / 2]).collect();
    let mut points = vec![centre.clone()];
    for (axis, list) in lists.iter().enumerate() {
        for &value in list {
            let mut point = centre.clone();
            point[axis] = value;
            push_unique(&mut points, point);
        }
    }
    let dimension = lists.len();
    let available =
        if dimension < usize::BITS as usize { 1_usize << dimension } else { usize::MAX };
    for mask in 0..plan.corners.min(available) {
        let point: Vec<f64> = lists
            .iter()
            .enumerate()
            .map(|(axis, list)| {
                let high = axis < usize::BITS as usize && (mask >> axis) & 1 == 1;
                if high { list[list.len() - 1] } else { list[0] }
            })
            .collect();
        push_unique(&mut points, point);
    }
    Ok(points)
}

fn stream(plan: &ProbePlan, index: usize, role: u64) -> CausalRng {
    CausalRng::from_seed(derive_stream(plan.seed, ((index as u64) << 8) | role))
}

fn seeds(plan: &ProbePlan, index: usize, role: u64, rows: usize) -> Vec<u64> {
    let mut rng = stream(plan, index, role);
    (0..rows).map(|_| rng.next_u64()).collect()
}

// ---------------------------------------------------------------------------
// The probe record.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Worst {
    kind: VerificationProbeKind,
    score: f64,
    observed: f64,
    expected: f64,
    tolerance: f64,
}

/// The worst-scoring observation of each probe kind: the value that stands for the kind in
/// the receipt.
#[derive(Default)]
struct Gauges {
    worst: Vec<Worst>,
}

impl Gauges {
    fn note(&mut self, kind: VerificationProbeKind, observed: f64, expected: f64, tolerance: f64) {
        let gap = (observed - expected).abs();
        let score = if tolerance > 0.0 {
            gap / tolerance
        } else if gap == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        let entry = Worst { kind, score, observed, expected, tolerance };
        match self.worst.iter_mut().find(|w| w.kind == kind) {
            Some(existing) if existing.score >= score => {}
            Some(existing) => *existing = entry,
            None => self.worst.push(entry),
        }
    }

    fn get(&self, kind: VerificationProbeKind) -> Option<VerificationProbe> {
        self.worst.iter().find(|w| w.kind == kind).map(|w| VerificationProbe {
            kind,
            observed: w.observed,
            expected: w.expected,
            tolerance: w.tolerance,
        })
    }
}

#[derive(Clone, Copy)]
struct Jump {
    step: f64,
    predecessor: bool,
}

// ---------------------------------------------------------------------------
// One verification run.
// ---------------------------------------------------------------------------

struct Run<'a> {
    declaration: &'a ProviderLawDeclaration,
    executor: Arc<dyn LawExecutor>,
    plan: &'a ProbePlan,
    ctx: &'a ExecutionContext,
    form: Option<MechanismForm>,
    mechanism: ProviderLawMechanism,
    gauges: Gauges,
    work: u64,
}

impl Run<'_> {
    fn check_cancelled(&self) -> Result<(), ExternalRefusal> {
        if self.ctx.cancellation.is_cancelled() { Err(cancelled()) } else { Ok(()) }
    }

    fn failed(
        &self,
        kind: VerificationProbeKind,
        label: &str,
        point: &[f64],
        observed: f64,
        expected: f64,
        tolerance: f64,
    ) -> ExternalRefusal {
        ExternalRefusal::new(
            antecedent_core::reason_code!("external_verification_failed"),
            "verify",
            antecedent_core::reason_details::external_object_verification::FAILED_PROBE,
        )
        .with_offending(format!(
            "{} at {} ({label})",
            probe_name(kind),
            describe_point(self.declaration, point)
        ))
        .with_expected(format!("{expected} within {tolerance}"))
        .with_supplied(observed.to_string())
    }

    /// Compare an observed value with an expected one, record it under every kind in `kinds`
    /// and refuse, naming the first kind and the point, when it is out of tolerance.
    fn within(
        &mut self,
        kinds: &[VerificationProbeKind],
        label: &str,
        point: &[f64],
        observed: f64,
        expected: f64,
        tolerance: f64,
    ) -> Result<(), ExternalRefusal> {
        let agrees = observed.is_finite()
            && expected.is_finite()
            && tolerance.is_finite()
            && (observed - expected).abs() <= tolerance;
        if !agrees {
            return Err(self.failed(kinds[0], label, point, observed, expected, tolerance));
        }
        for kind in kinds {
            self.gauges.note(*kind, observed, expected, tolerance);
        }
        Ok(())
    }

    /// Call one declared operation of the executor on `rows` copies of `point`. An operation
    /// the declaration does not list is never called.
    fn call(
        &mut self,
        operation: ExternalCapability,
        rows: usize,
        point: &[f64],
        invoke: impl FnOnce(&dyn LawExecutor, &[&[f64]], &mut [f64]) -> Result<(), ProviderFailure>,
    ) -> Result<Vec<f64>, ExternalRefusal> {
        if !self.declaration.declares(operation) {
            return Err(ExternalContractError::MissingCapability(operation).to_refusal());
        }
        let columns: Vec<Vec<f64>> = point.iter().map(|&value| vec![value; rows]).collect();
        let views: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let mut output = vec![f64::NAN; rows];
        invoke(self.executor.as_ref(), &views, &mut output)
            .map_err(|failure| provider_failed(operation, &failure))?;
        let usable = |value: f64| {
            if operation == ExternalCapability::LogProbability {
                !value.is_nan()
            } else {
                value.is_finite()
            }
        };
        if let Some(row) = output.iter().position(|value| !usable(*value)) {
            return Err(self.failed(
                VerificationProbeKind::Shape,
                &format!(
                    "`{}` left row {row} unwritten or returned a value that is not finite",
                    capability_name(operation)
                ),
                point,
                output[row],
                0.0,
                0.0,
            ));
        }
        self.gauges.note(VerificationProbeKind::Shape, 0.0, 0.0, 0.0);
        Ok(output)
    }

    fn in_support(
        &mut self,
        source: &str,
        point: &[f64],
        values: &[f64],
    ) -> Result<(), ExternalRefusal> {
        let declaration = self.declaration;
        let outside = values.iter().find(|v| {
            support_gap(&declaration.output_support, declaration.integer_valued, **v) > 0.0
        });
        if let Some(&value) = outside {
            let mut support = declaration.output_support.describe();
            if declaration.integer_valued {
                support.push_str(" (integer valued)");
            }
            return Err(ExternalRefusal::new(
                antecedent_core::reason_code!("external_verification_failed"),
                "verify",
                antecedent_core::reason_details::external_object_verification::FAILED_PROBE,
            )
            .with_offending(format!(
                "{} at {} ({source} outside the declared output support)",
                probe_name(VerificationProbeKind::Support),
                describe_point(declaration, point)
            ))
            .with_expected(support)
            .with_supplied(value.to_string()));
        }
        self.gauges.note(VerificationProbeKind::Support, 0.0, 0.0, 0.0);
        Ok(())
    }

    fn jump_at(&self, value: f64) -> Option<Jump> {
        let declaration = self.declaration;
        let discrete = declaration.integer_valued
            || matches!(
                declaration.output_support,
                SupportDomain::Binary | SupportDomain::Categorical { .. }
            );
        let step = if discrete {
            1.0
        } else if declaration.atoms.contains(&value) {
            f64::EPSILON.sqrt() * (1.0 + value.abs())
        } else {
            return None;
        };
        let below = support_gap(&declaration.output_support, false, value - step);
        Some(Jump { step, predecessor: below <= 0.0 })
    }

    /// The support values at which a discrete law's probabilities are compared.
    #[allow(
        clippy::cast_precision_loss,
        reason = "the offset of a support value is far below 2^53 and converts exactly"
    )]
    fn discrete_values(&self) -> Option<Vec<f64>> {
        let declaration = self.declaration;
        let count = self.plan.levels;
        match &declaration.output_support {
            SupportDomain::Binary => Some(level_codes(2, count)),
            SupportDomain::Categorical { levels } => Some(level_codes(levels.len(), count)),
            support if declaration.integer_valued => {
                let (lower, upper) = match support {
                    SupportDomain::NonNegative => (0.0, f64::INFINITY),
                    SupportDomain::Interval { lower_bits, upper_bits } => {
                        (f64::from_bits(*lower_bits).ceil(), f64::from_bits(*upper_bits).floor())
                    }
                    _ => (self.plan.range_lower.ceil(), f64::INFINITY),
                };
                Some((0..count).map(|i| lower + i as f64).take_while(|v| *v <= upper).collect())
            }
            _ => None,
        }
    }

    /// The standard-error multiple's allowance plus the plan's tolerance.
    fn allowance(&self, standard_error: f64) -> f64 {
        self.plan.standard_errors * standard_error + self.plan.tolerance
    }

    /// The residual moments about the mean at the declared reference point, for an additive
    /// coupling.
    fn reference(&mut self) -> Result<Option<Moments>, ExternalRefusal> {
        let declaration = self.declaration;
        let Some(reference) = declaration.residual_reference.as_deref() else {
            return Ok(None);
        };
        if declaration.coupling != DisturbanceCoupling::AdditiveResidual {
            return Ok(None);
        }
        let rows = self.plan.draws;
        let seeds = seeds(self.plan, 0, ROLE_REFERENCE, rows);
        let mean = self.call(ExternalCapability::Mean, 1, reference, |e, c, o| e.mean(c, o))?[0];
        let draws = self
            .call(ExternalCapability::Sample, rows, reference, |e, c, o| e.sample(c, &seeds, o))?;
        let residuals: Vec<f64> = draws.iter().map(|v| v - mean).collect();
        Ok(Some(Moments::of(&residuals)))
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "probe counts are far below 2^53 and convert exactly"
    )]
    fn probe_point(
        &mut self,
        index: usize,
        point: &[f64],
        reference: Option<&Moments>,
    ) -> Result<(), ExternalRefusal> {
        use ExternalCapability as Op;
        use VerificationProbeKind as Kind;
        self.check_cancelled()?;
        let (declaration, plan) = (self.declaration, self.plan);
        let levels = plan.levels;
        let grid: Vec<f64> = (1..=levels).map(|i| i as f64 / (levels + 1) as f64).collect();

        let mut draws = None;
        if declaration.declares(Op::Sample) {
            let words = seeds(plan, index, ROLE_DRAWS, plan.draws);
            let first =
                self.call(Op::Sample, plan.draws, point, |e, c, o| e.sample(c, &words, o))?;
            let again =
                self.call(Op::Sample, plan.draws, point, |e, c, o| e.sample(c, &words, o))?;
            let differing =
                first.iter().zip(&again).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            self.within(
                &[Kind::SeededBehavior],
                "the same seeds returned different draws",
                point,
                differing as f64,
                0.0,
                0.0,
            )?;
            self.in_support("a draw", point, &first)?;
            draws = Some(first);
        }

        let mut quantiles = None;
        if declaration.declares(Op::Quantile) {
            let values =
                self.call(Op::Quantile, levels, point, |e, c, o| e.quantile(c, &grid, o))?;
            self.in_support("a quantile", point, &values)?;
            if let Some(row) = (1..values.len()).find(|&i| values[i] < values[i - 1]) {
                return Err(self.failed(
                    Kind::Normalization,
                    "the quantile function decreases in the level",
                    point,
                    values[row],
                    values[row - 1],
                    0.0,
                ));
            }
            quantiles = Some(values);
        }

        let mean = if declaration.declares(Op::Mean) {
            let value = self.call(Op::Mean, 1, point, |e, c, o| e.mean(c, o))?[0];
            let gap = hull_gap(&declaration.output_support, value);
            if gap > 0.0 {
                return Err(self.failed(
                    Kind::Support,
                    "the declared mean lies outside the declared output support",
                    point,
                    value,
                    value - gap,
                    0.0,
                ));
            }
            self.gauges.note(Kind::Support, 0.0, 0.0, 0.0);
            Some(value)
        } else {
            None
        };
        if let Some(declared) = mean {
            self.mean_agreement(point, declared, draws.as_deref())?;
        }
        if declaration.coupling == DisturbanceCoupling::AdditiveResidual
            && let (Some(draws), Some(declared), Some(reference)) = (&draws, mean, reference)
        {
            self.parent_independence(point, draws, declared, reference)?;
        }

        if declaration.declares(Op::Cdf)
            && let Some(values) = &quantiles
        {
            self.inversion(point, &grid, values)?;
        }
        self.discrete_probabilities(point)?;
        self.mass_normalization(point, draws.as_deref())?;
        self.closed_form(point, mean)?;

        if declaration.coupling != DisturbanceCoupling::None {
            let values: Option<Vec<f64>> = draws
                .as_ref()
                .map(|d| d.iter().take(levels).copied().collect())
                .or_else(|| quantiles.clone());
            if let Some(values) = values {
                self.round_trip(index, point, &values)?;
            }
        }
        Ok(())
    }

    /// The declared mean against the mean of draws (or, with no sampler, of the quantile
    /// function at evenly spaced levels).
    #[allow(
        clippy::cast_precision_loss,
        reason = "a row count is far below 2^53 and converts exactly"
    )]
    fn mean_agreement(
        &mut self,
        point: &[f64],
        declared: f64,
        draws: Option<&[f64]>,
    ) -> Result<(), ExternalRefusal> {
        use ExternalCapability as Op;
        let rows = self.plan.draws;
        let stratified: Vec<f64>;
        let values: &[f64] = match draws {
            Some(draws) => draws,
            None if self.declaration.declares(Op::Quantile) => {
                let levels: Vec<f64> = (0..rows).map(|i| (i as f64 + 0.5) / rows as f64).collect();
                stratified =
                    self.call(Op::Quantile, rows, point, |e, c, o| e.quantile(c, &levels, o))?;
                stratified.as_slice()
            }
            None => return Ok(()),
        };
        let moments = Moments::of(values);
        let allowance = self.allowance(moments.se_mean);
        self.within(
            &[VerificationProbeKind::Moments, VerificationProbeKind::KnownTruth],
            "the mean of the draws against the declared mean",
            point,
            moments.mean,
            declared,
            allowance,
        )
    }

    /// The additive coupling's claim: the residual law about the mean does not depend on the
    /// parents, so its mean and variance here agree with those at the reference point.
    fn parent_independence(
        &mut self,
        point: &[f64],
        draws: &[f64],
        declared: f64,
        reference: &Moments,
    ) -> Result<(), ExternalRefusal> {
        let residuals: Vec<f64> = draws.iter().map(|v| v - declared).collect();
        let here = Moments::of(&residuals);
        let kinds = [VerificationProbeKind::Moments];
        let allowance = self.allowance(here.se_mean.hypot(reference.se_mean));
        self.within(
            &kinds,
            "the residual mean at this parent against the reference point (the parent-independence \
             claim of the additive coupling)",
            point,
            here.mean,
            reference.mean,
            allowance,
        )?;
        let allowance = self.allowance(here.se_variance.hypot(reference.se_variance));
        self.within(
            &kinds,
            "the residual variance at this parent against the reference point (the \
             parent-independence claim of the additive coupling)",
            point,
            here.variance,
            reference.variance,
            allowance,
        )
    }

    /// The quantile inverts the distribution function: `F(Q(u)) = u` for a continuous law, and
    /// `F(Q(u)) >= u > F(Q(u) - step)` where the law has mass at the quantile.
    #[allow(clippy::needless_range_loop, reason = "the row indexes several parallel buffers")]
    fn inversion(
        &mut self,
        point: &[f64],
        grid: &[f64],
        quantiles: &[f64],
    ) -> Result<(), ExternalRefusal> {
        use ExternalCapability as Op;
        use VerificationProbeKind as Kind;
        let tolerance = self.plan.tolerance;
        let kinds = [Kind::Normalization, Kind::KnownTruth];
        let at = self.call(Op::Cdf, quantiles.len(), point, |e, c, o| e.cdf(c, quantiles, o))?;
        if let Some(row) = at.iter().position(|v| !(0.0..=1.0).contains(v)) {
            return Err(self.failed(
                Kind::Normalization,
                "the distribution function leaves [0, 1]",
                point,
                at[row],
                at[row].clamp(0.0, 1.0),
                0.0,
            ));
        }
        let jumps: Vec<Option<Jump>> = quantiles.iter().map(|&q| self.jump_at(q)).collect();
        let shifted: Vec<f64> = quantiles
            .iter()
            .zip(&jumps)
            .map(|(&q, jump)| jump.filter(|j| j.predecessor).map_or(q, |j| q - j.step))
            .collect();
        let below = if jumps.iter().any(|j| j.is_some_and(|j| j.predecessor)) {
            Some(self.call(Op::Cdf, shifted.len(), point, |e, c, o| e.cdf(c, &shifted, o))?)
        } else {
            None
        };
        for row in 0..quantiles.len() {
            let level = grid[row];
            match jumps[row] {
                None => self.within(
                    &kinds,
                    "the distribution function at the quantile of a level",
                    point,
                    at[row],
                    level,
                    tolerance,
                )?,
                Some(jump) => {
                    self.within(
                        &kinds,
                        "the distribution function at the quantile reaches its level",
                        point,
                        at[row].min(level),
                        level,
                        tolerance,
                    )?;
                    if let (true, Some(below)) = (jump.predecessor, &below) {
                        self.within(
                            &kinds,
                            "the distribution function just below the quantile stays under its \
                             level",
                            point,
                            below[row].max(level),
                            level,
                            tolerance,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// For a discrete law with a distribution function: each level's probability against the
    /// jump of the distribution function.
    #[allow(clippy::needless_range_loop, reason = "the row indexes several parallel buffers")]
    fn discrete_probabilities(&mut self, point: &[f64]) -> Result<(), ExternalRefusal> {
        use ExternalCapability as Op;
        use VerificationProbeKind as Kind;
        let declaration = self.declaration;
        if !declaration.declares(Op::LogProbability) || !declaration.declares(Op::Cdf) {
            return Ok(());
        }
        let Some(values) = self.discrete_values() else {
            return Ok(());
        };
        let tolerance = self.plan.tolerance;
        let logs = self.call(Op::LogProbability, values.len(), point, |e, c, o| {
            e.log_probability(c, &values, o)
        })?;
        let at = self.call(Op::Cdf, values.len(), point, |e, c, o| e.cdf(c, &values, o))?;
        let jumps: Vec<Option<Jump>> = values.iter().map(|&v| self.jump_at(v)).collect();
        let previous: Vec<f64> = values
            .iter()
            .zip(&jumps)
            .map(|(&v, j)| j.filter(|j| j.predecessor).map_or(v, |j| v - j.step))
            .collect();
        let below = self.call(Op::Cdf, values.len(), point, |e, c, o| e.cdf(c, &previous, o))?;
        for row in 0..values.len() {
            let has_below = jumps[row].is_some_and(|j| j.predecessor);
            let mass = at[row] - if has_below { below[row] } else { 0.0 };
            self.within(
                &[Kind::KnownTruth],
                "the probability of a level against the jump of the distribution function",
                point,
                logs[row].exp(),
                mass,
                tolerance,
            )?;
        }
        Ok(())
    }

    /// Count `evaluations` of declared operations against the context's work limit, and poll
    /// for cancellation.
    fn charge(&mut self, evaluations: usize, what: &str) -> Result<(), ExternalRefusal> {
        self.check_cancelled()?;
        self.work = self.work.saturating_add(evaluations as u64);
        let limit = self.ctx.composition_work_limit();
        if self.work > limit { Err(work_refusal(what, limit)) } else { Ok(()) }
    }

    /// `exp(log p)` of the declared log probability at `values`, evaluated in chunks. A
    /// probability above one is refused.
    fn masses(&mut self, point: &[f64], values: &[f64]) -> Result<Vec<f64>, ExternalRefusal> {
        let tolerance = self.plan.tolerance;
        let mut masses = Vec::with_capacity(values.len());
        for chunk in values.chunks(MASS_CHUNK) {
            self.charge(chunk.len(), "evaluations of the declared log probability")?;
            let logs =
                self.call(ExternalCapability::LogProbability, chunk.len(), point, |e, c, o| {
                    e.log_probability(c, chunk, o)
                })?;
            for &log in &logs {
                let mass = log.exp();
                if mass > 1.0 + tolerance {
                    return Err(self.failed(
                        VerificationProbeKind::Normalization,
                        "a probability above one",
                        point,
                        mass,
                        1.0,
                        tolerance,
                    ));
                }
                masses.push(mass);
            }
        }
        Ok(masses)
    }

    /// `exp(log p)` of the declared log density at `values`: finite, never negative.
    fn densities(&mut self, point: &[f64], values: &[f64]) -> Result<Vec<f64>, ExternalRefusal> {
        self.charge(values.len(), "evaluations of the declared log density")?;
        let logs =
            self.call(ExternalCapability::LogProbability, values.len(), point, |e, c, o| {
                e.log_probability(c, values, o)
            })?;
        let mut densities = Vec::with_capacity(logs.len());
        for (&value, &log) in values.iter().zip(&logs) {
            let density = log.exp();
            if !density.is_finite() {
                return Err(self.failed(
                    VerificationProbeKind::Normalization,
                    &format!("the log density at {value} is not finite"),
                    point,
                    density,
                    0.0,
                    0.0,
                ));
            }
            densities.push(density);
        }
        Ok(densities)
    }

    /// The sum of a mass function on one side of its mode, from `start` stepping by `step`
    /// towards `limit` (inclusive). The sum stops when `TAIL_RUN` consecutive non-increasing
    /// terms are all below the tolerance; the remainder past that point is bounded by the
    /// geometric tail at the largest ratio of consecutive terms in that run. Returns the sum,
    /// the remainder bound and the number of terms evaluated.
    fn tail(
        &mut self,
        point: &[f64],
        start: f64,
        step: f64,
        limit: f64,
        peak: f64,
    ) -> Result<(f64, f64, f64), ExternalRefusal> {
        let (mut next, mut sum, mut count, mut previous) = (start, 0.0, 0.0, peak);
        let mut run = 0_usize;
        let mut ratios: VecDeque<f64> = VecDeque::with_capacity(TAIL_RUN + 1);
        let within_limit = |value: f64| if step > 0.0 { value <= limit } else { value >= limit };
        let mut size = 64;
        loop {
            let mut values = Vec::with_capacity(size);
            while values.len() < size && within_limit(next) {
                values.push(next);
                next += step;
            }
            if values.is_empty() {
                return Ok((sum, 0.0, count));
            }
            size = (size * 2).min(MASS_CHUNK);
            for mass in self.masses(point, &values)? {
                sum += mass;
                count += 1.0;
                if mass <= previous {
                    run += 1;
                    ratios.push_back(if previous > 0.0 { mass / previous } else { 0.0 });
                    if ratios.len() > TAIL_RUN {
                        ratios.pop_front();
                    }
                } else {
                    run = 0;
                    ratios.clear();
                }
                previous = mass;
                if run >= TAIL_RUN && mass < self.plan.tolerance {
                    let worst = ratios.iter().copied().fold(0.0, f64::max);
                    if mass == 0.0 {
                        return Ok((sum, 0.0, count));
                    }
                    if worst < 1.0 {
                        return Ok((sum, mass * worst / (1.0 - worst), count));
                    }
                }
            }
        }
    }

    /// The total of a mass function over the integers `lower..=upper`. With both ends finite
    /// every value is summed. Otherwise the mode is located by evaluation and the sum runs
    /// outward from it on each unbounded side. Returns the total, the truncation remainder
    /// bound and the number of terms.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the chunk size is the whole number of remaining terms capped at MASS_CHUNK, non-negative and exact in a float, and term counts convert exactly"
    )]
    fn countable_total(
        &mut self,
        point: &[f64],
        lower: f64,
        upper: f64,
    ) -> Result<(f64, f64, f64), ExternalRefusal> {
        if lower.is_finite() && upper.is_finite() {
            let count = (upper - lower + 1.0).max(0.0);
            let (mut total, mut done) = (0.0, 0.0);
            while done < count {
                let size = (count - done).min(MASS_CHUNK as f64) as usize;
                let values: Vec<f64> = (0..size).map(|i| lower + done + i as f64).collect();
                total += self.masses(point, &values)?.iter().sum::<f64>();
                done += size as f64;
            }
            return Ok((total, 0.0, count));
        }
        let seeds = mode_seeds(self.plan, lower, upper);
        let seed_masses = self.masses(point, &seeds)?;
        let (mut at, mut peak) = (0, f64::NEG_INFINITY);
        for (index, &mass) in seed_masses.iter().enumerate() {
            if mass > peak {
                (at, peak) = (index, mass);
            }
        }
        let mut mode = seeds[at];
        if peak <= 0.0 {
            return Err(self.failed(
                VerificationProbeKind::Normalization,
                "the mass function is zero at every value probed to locate its mode; widen the \
                 plan's probe range",
                point,
                0.0,
                1.0,
                self.plan.tolerance,
            ));
        }
        loop {
            let mut neighbours = Vec::with_capacity(2);
            if mode - 1.0 >= lower {
                neighbours.push(mode - 1.0);
            }
            if mode + 1.0 <= upper {
                neighbours.push(mode + 1.0);
            }
            if neighbours.is_empty() {
                break;
            }
            let masses = self.masses(point, &neighbours)?;
            let (best, top) = masses
                .iter()
                .copied()
                .enumerate()
                .fold((0, f64::NEG_INFINITY), |a, (i, m)| if m > a.1 { (i, m) } else { a });
            if top > peak {
                (mode, peak) = (neighbours[best], top);
            } else {
                break;
            }
        }
        let (above, above_bound, above_count) = self.tail(point, mode + 1.0, 1.0, upper, peak)?;
        let (below, below_bound, below_count) = self.tail(point, mode - 1.0, -1.0, lower, peak)?;
        Ok((peak + above + below, above_bound + below_bound, 1.0 + above_count + below_count))
    }

    /// The 15-point Kronrod rule on `[lower, upper]` with the embedded 7-point Gauss rule's
    /// difference as the error estimate.
    #[allow(clippy::needless_range_loop, reason = "the index pairs nodes with their weights")]
    fn gauss_kronrod(
        &mut self,
        point: &[f64],
        lower: f64,
        upper: f64,
    ) -> Result<Panel, ExternalRefusal> {
        let centre = 0.5 * (lower + upper);
        let half = 0.5 * (upper - lower);
        let mut nodes = Vec::with_capacity(15);
        for x in &KRONROD_NODES[..7] {
            nodes.push(centre - half * x);
            nodes.push(centre + half * x);
        }
        nodes.push(centre);
        let f = self.densities(point, &nodes)?;
        let (mut kronrod, mut gauss) = (0.0, 0.0);
        for j in 0..7 {
            let pair = f[2 * j] + f[2 * j + 1];
            kronrod += KRONROD_WEIGHTS[j] * pair;
            if j % 2 == 1 {
                gauss += GAUSS_WEIGHTS[j / 2] * pair;
            }
        }
        kronrod += KRONROD_WEIGHTS[7] * f[14];
        gauss += GAUSS_WEIGHTS[3] * f[14];
        Ok(Panel { lower, upper, value: kronrod * half, error: ((kronrod - gauss) * half).abs() })
    }

    /// Adaptive integration of the density over `[lower, upper]`: the panel with the largest
    /// error estimate is bisected until the summed estimate is within `target` or no panel
    /// can be split. Returns the integral and its error estimate.
    fn adaptive(
        &mut self,
        point: &[f64],
        lower: f64,
        upper: f64,
        target: f64,
    ) -> Result<(f64, f64), ExternalRefusal> {
        let span = upper - lower;
        let mut panels = vec![self.gauss_kronrod(point, lower, upper)?];
        loop {
            let error: f64 = panels.iter().map(|p| p.error).sum();
            if error <= target {
                break;
            }
            let Some((worst, _)) =
                panels.iter().enumerate().max_by(|a, b| a.1.error.total_cmp(&b.1.error))
            else {
                break;
            };
            let panel = panels.swap_remove(worst);
            if panel.upper - panel.lower <= span * 1e-12 {
                panels.push(panel);
                break;
            }
            let middle = 0.5 * (panel.lower + panel.upper);
            panels.push(self.gauss_kronrod(point, panel.lower, middle)?);
            panels.push(self.gauss_kronrod(point, middle, panel.upper)?);
        }
        Ok((panels.iter().map(|p| p.value).sum(), panels.iter().map(|p| p.error).sum()))
    }

    /// The total mass of the declared density over `[lower, upper]`: the integral between the
    /// declared atoms plus the mass reported at each atom. Returns the total and the
    /// integrator's error estimate.
    #[allow(
        clippy::cast_precision_loss,
        reason = "the number of integration cuts is far below 2^53 and converts exactly"
    )]
    fn integrate(
        &mut self,
        point: &[f64],
        lower: f64,
        upper: f64,
    ) -> Result<(f64, f64), ExternalRefusal> {
        let atoms: Vec<f64> = self
            .declaration
            .atoms
            .iter()
            .copied()
            .filter(|atom| *atom >= lower && *atom <= upper)
            .collect();
        let mut total =
            if atoms.is_empty() { 0.0 } else { self.masses(point, &atoms)?.iter().sum::<f64>() };
        let mut cuts = vec![lower];
        cuts.extend(atoms.iter().copied().filter(|atom| *atom > lower && *atom < upper));
        cuts.push(upper);
        let target = self.plan.tolerance / (cuts.len() - 1) as f64;
        let mut error = 0.0;
        for pair in cuts.windows(2) {
            let (value, bound) = self.adaptive(point, pair[0], pair[1], target)?;
            total += value;
            error += bound;
        }
        Ok((total, error))
    }

    /// The declared log probability against the requirement that its total mass is one,
    /// using only the declared operation and, where the support is unbounded, the declared
    /// sampler:
    ///
    /// * finite or integer support: the masses sum to one (an unbounded integer support is
    ///   summed outward from the mode, and the truncation remainder bound is part of the
    ///   allowance);
    /// * bounded continuous support: the density integrates to one within the tolerance plus
    ///   the integrator's own error estimate;
    /// * unbounded continuous support: the mass over the plan's probe range is at most one,
    ///   and agrees with the fraction of seeded draws in that range within the plan's
    ///   standard-error multiple.
    #[allow(
        clippy::cast_precision_loss,
        reason = "draw counts are far below 2^53 and convert exactly"
    )]
    fn mass_normalization(
        &mut self,
        point: &[f64],
        draws: Option<&[f64]>,
    ) -> Result<(), ExternalRefusal> {
        use VerificationProbeKind as Kind;
        let declaration = self.declaration;
        if !needs_mass_normalization(declaration) {
            return Ok(());
        }
        let kinds = [Kind::Normalization, Kind::KnownTruth];
        let tolerance = self.plan.tolerance;
        match mass_support(declaration, self.plan)? {
            MassSupport::Countable { lower, upper } => {
                let (total, remainder, terms) = self.countable_total(point, lower, upper)?;
                let allowance = tolerance + terms * f64::EPSILON + remainder;
                let label = format!(
                    "the probabilities of the support values sum to one (truncation remainder \
                     bound {remainder})"
                );
                self.within(&kinds, &label, point, total, 1.0, allowance)?;
            }
            MassSupport::Bounded { lower, upper } => {
                let (total, error) = self.integrate(point, lower, upper)?;
                let label = format!(
                    "the density integrates to one over the declared interval (integrator error \
                     estimate {error})"
                );
                self.within(&kinds, &label, point, total, 1.0, tolerance + error)?;
            }
            MassSupport::Unbounded { lower, upper } => {
                let (mass, error) = self.integrate(point, lower, upper)?;
                let label = format!(
                    "the mass of the density over the probe range [{lower}, {upper}] does not \
                     exceed one (integrator error estimate {error})"
                );
                self.within(&kinds[..1], &label, point, mass.max(1.0), 1.0, tolerance + error)?;
                let Some(draws) = draws else {
                    return Err(unverifiable_density());
                };
                let n = draws.len() as f64;
                let inside = draws.iter().filter(|d| **d >= lower && **d <= upper).count() as f64;
                let share = mass.clamp(0.0, 1.0);
                let spread = (share * (1.0 - share) / n).sqrt().max(1.0 / n);
                let label = "the mass of the density over the probe range against the fraction of \
                             seeded draws in it";
                self.within(
                    &kinds,
                    label,
                    point,
                    mass,
                    inside / n,
                    self.allowance(spread) + error,
                )?;
            }
        }
        self.gauges.note(Kind::Support, 0.0, 0.0, 0.0);
        Ok(())
    }

    /// The executor's mean and distribution function against the declared closed form.
    fn closed_form(&mut self, point: &[f64], mean: Option<f64>) -> Result<(), ExternalRefusal> {
        use ExternalCapability as Op;
        let Some(form) = self.form.clone() else {
            return Ok(());
        };
        let declaration = self.declaration;
        let kinds = [VerificationProbeKind::ClosedFormAgreement];
        let uncovered = || {
            invalid_form(
                declaration,
                &format!(
                    "a form that covers the probe point {}",
                    describe_point(declaration, point)
                ),
            )
        };
        if let Some(observed) = mean {
            let expected = form_mean(declaration, &form, point).ok_or_else(uncovered)?;
            self.within(
                &kinds,
                "the executor's mean against the declared closed form",
                point,
                observed,
                expected,
                self.plan.tolerance * (1.0 + expected.abs()),
            )?;
        }
        if declaration.declares(Op::Cdf) {
            let thresholds = form_thresholds(declaration, &form, point).ok_or_else(uncovered)?;
            let observed =
                self.call(Op::Cdf, thresholds.len(), point, |e, c, o| e.cdf(c, &thresholds, o))?;
            for (threshold, observed) in thresholds.iter().zip(observed) {
                let expected =
                    form_cdf(declaration, &form, point, *threshold).ok_or_else(uncovered)?;
                self.within(
                    &kinds,
                    "the executor's distribution function against the declared closed form",
                    point,
                    observed,
                    expected,
                    self.plan.tolerance,
                )?;
            }
        }
        Ok(())
    }

    /// Abduce the disturbance of observed values through the declared coupling and replay it:
    /// the replayed value is the observed one.
    fn round_trip(
        &mut self,
        index: usize,
        point: &[f64],
        values: &[f64],
    ) -> Result<(), ExternalRefusal> {
        use VerificationProbeKind as Kind;
        let rows = values.len();
        let flat: Vec<f64> =
            point.iter().flat_map(|&value| std::iter::repeat_n(value, rows)).collect();
        let batch = ParentBatch { n_rows: rows, n_parents: point.len(), values: &flat };
        let mut noise = vec![0.0; rows];
        let mut replayed = vec![0.0; rows];
        let mut rng = stream(self.plan, index, ROLE_ABDUCTION);
        let declaration = self.declaration;
        let refuse =
            |error: &ModelError| model_refusal(error, Kind::CouplingRoundTrip, declaration, point);
        self.mechanism
            .infer_noise_column_rng(values, batch, &mut noise, &mut rng)
            .map_err(|error| refuse(&error))?;
        self.mechanism
            .evaluate_column(batch, &noise, &mut replayed, &mut MechanismWorkspace::default())
            .map_err(|error| refuse(&error))?;
        for (&observed, &back) in values.iter().zip(&replayed) {
            self.within(
                &[Kind::CouplingRoundTrip],
                "an abduced disturbance replayed through the coupling",
                point,
                back,
                observed,
                self.plan.tolerance,
            )?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<VerificationProbe>, ExternalRefusal> {
        use VerificationProbeKind as Kind;
        if self.gauges.get(Kind::KnownTruth).is_none() && self.gauges.get(Kind::Support).is_some() {
            // A law with no pair of operations to compare is held to its support.
            self.gauges.note(Kind::KnownTruth, 0.0, 0.0, 0.0);
        }
        let order = [
            Kind::KnownTruth,
            Kind::Shape,
            Kind::Support,
            Kind::Normalization,
            Kind::Moments,
            Kind::SeededBehavior,
            Kind::ClosedFormAgreement,
            Kind::CouplingRoundTrip,
        ];
        let probes: Vec<VerificationProbe> =
            order.iter().filter_map(|kind| self.gauges.get(*kind)).collect();
        for required in self.declaration.required_probes() {
            if !probes.iter().any(|probe| probe.kind == required) {
                return Err(missing_probe(required));
            }
        }
        Ok(probes)
    }
}

// ---------------------------------------------------------------------------
// The verified law.
// ---------------------------------------------------------------------------

/// A provider's executor paired with the receipt the library produced by running it against
/// its declaration: the only value that can run as a mechanism of a composed model.
///
/// The receipt covers this declaration and no other. It shows that the executor is coherent
/// with what it declares at the probe points; it shows nothing about whether the law is
/// scientifically right.
#[derive(Clone)]
pub struct VerifiedProviderLaw {
    declaration: ProviderLawDeclaration,
    declaration_digest: String,
    executor: Arc<dyn LawExecutor>,
    receipt: ProviderVerificationReceipt,
    receipt_digest: String,
    trust: ExternalTrustState,
    description: LawDescription,
    closed_form: Option<ProviderClosedForm>,
}

impl std::fmt::Debug for VerifiedProviderLaw {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VerifiedProviderLaw")
            .field("provider", &self.declaration.contract.identity)
            .field("declaration_digest", &self.declaration_digest)
            .field("receipt_digest", &self.receipt_digest)
            .finish_non_exhaustive()
    }
}

impl VerifiedProviderLaw {
    /// The declaration the receipt covers.
    #[must_use]
    pub const fn declaration(&self) -> &ProviderLawDeclaration {
        &self.declaration
    }

    /// The canonical digest of the declaration, every declared field included.
    #[must_use]
    pub fn declaration_digest(&self) -> &str {
        &self.declaration_digest
    }

    /// The canonical digest of the receipt, the probes and their observed values included.
    #[must_use]
    pub fn receipt_digest(&self) -> &str {
        &self.receipt_digest
    }

    /// The provider object, version, snapshot and exact request the law was verified at.
    #[must_use]
    pub const fn provider_identity(&self) -> &ProviderObjectIdentity {
        &self.declaration.contract.identity
    }

    /// The trust the law holds: exact-request verification of this declaration by a library
    /// run.
    #[must_use]
    pub const fn trust(&self) -> &ExternalTrustState {
        &self.trust
    }

    /// Run the probes again for a re-presented provider.
    ///
    /// `declaration` must be this law's declaration: a change to any declared field changes
    /// the digest and is refused. The executor may be a different object (a provider that
    /// was reloaded), and it is verified afresh under `plan`.
    ///
    /// # Errors
    /// A declaration whose digest differs, or any refusal of [`verify_provider_law`].
    pub fn reverify(
        &self,
        declaration: &ProviderLawDeclaration,
        executor: Arc<dyn LawExecutor>,
        plan: &ProbePlan,
        ctx: &ExecutionContext,
    ) -> Result<Self, ExternalRefusal> {
        let presented = declaration.digest();
        if presented != self.declaration_digest {
            return Err(ExternalRefusal::new(
                antecedent_core::reason_code!("external_binding_mismatch"),
                "verify",
                antecedent_core::reason_details::provider_transport::IDENTITY_MISMATCH,
            )
            .with_offending("provider law declaration digest")
            .with_expected(self.declaration_digest.clone())
            .with_supplied(presented));
        }
        verify_published(declaration, executor, plan, ctx, self.closed_form.as_ref())
    }

    /// The description the model's mechanism runs under, with the round-trip tolerance the
    /// receipt records.
    pub(crate) const fn description(&self) -> &LawDescription {
        &self.description
    }

    /// The receipt.
    pub(crate) const fn receipt(&self) -> &ProviderVerificationReceipt {
        &self.receipt
    }

    /// The executor.
    pub(crate) const fn executor(&self) -> &Arc<dyn LawExecutor> {
        &self.executor
    }

    /// A new model mechanism running the executor under the derived description.
    ///
    /// # Errors
    /// The description is incoherent for the model.
    pub(crate) fn mechanism(&self) -> Result<ProviderLawMechanism, ModelError> {
        ProviderLawMechanism::new(self.description.clone(), Arc::clone(&self.executor))
    }

    /// The closed form the law was verified against, as the model describes it, or `None`
    /// when the declaration carries no closed form. A form exists only when the verification
    /// that produced this value was presented with it and the executor agreed with it.
    ///
    /// # Errors
    /// The presented form does not describe the declared parents.
    pub(crate) fn closed_form_model(&self) -> Result<Option<MechanismForm>, ExternalRefusal> {
        self.closed_form.as_ref().map(|form| form.to_model(&self.declaration)).transpose()
    }
}

/// Verify a provider's conditional law by running its executor.
///
/// The declaration is validated, then the executor is run at probe points placed over the
/// declared parent domains under `plan`, and checked against its own declaration (see the
/// module documentation). Only the operations the declaration lists are called. Cancellation
/// is polled between probe points, and the probe buffers are admitted against the context's
/// memory limit before they are allocated.
///
/// A declaration that carries the digest of a closed form is refused here, because the form
/// itself is not part of the declaration: present it with
/// [`verify_provider_law_with_closed_form`].
///
/// # Errors
/// An invalid plan or declaration; a provider failure or an output that is not usable; a
/// failed probe, naming the probe kind, the parent point and the observed and expected values;
/// cancellation; a memory limit.
pub fn verify_provider_law(
    declaration: &ProviderLawDeclaration,
    executor: Arc<dyn LawExecutor>,
    plan: &ProbePlan,
    ctx: &ExecutionContext,
) -> Result<VerifiedProviderLaw, ExternalRefusal> {
    verify_published(declaration, executor, plan, ctx, None)
}

/// As [`verify_provider_law`], presenting the closed form the declaration names. The form's
/// digest ([`closed_form_digest`]) must be the declaration's `closed_form_digest`, and the
/// executor must agree with the form at the probe points.
///
/// # Errors
/// As [`verify_provider_law`], and a form whose digest is not the declared one, a form given
/// for a declaration that names none, or a form that cannot describe the declared law.
pub fn verify_provider_law_with_closed_form(
    declaration: &ProviderLawDeclaration,
    executor: Arc<dyn LawExecutor>,
    form: &ProviderClosedForm,
    plan: &ProbePlan,
    ctx: &ExecutionContext,
) -> Result<VerifiedProviderLaw, ExternalRefusal> {
    verify_published(declaration, executor, plan, ctx, Some(form))
}

/// The question one verification of a provider law asks: the digest of the declaration, the
/// digest of the presented closed form and every number of the plan, so a different
/// declaration, form or plan is a different program. The executor is not part of the question;
/// it is what the program probes.
fn verification_question(
    declaration: &ProviderLawDeclaration,
    plan: &ProbePlan,
    closed_form: Option<&ProviderClosedForm>,
) -> [u8; 32] {
    let mut question = Declaration::new(VERIFICATION_QUESTION_TAG);
    question
        .field("declaration", &declaration.digest())
        .field("closed_form", &closed_form.map(closed_form_digest))
        .field("points_per_parent", &plan.points_per_parent)
        .field("corners", &plan.corners)
        .field("draws", &plan.draws)
        .field("levels", &plan.levels)
        .field("standard_errors", &plan.standard_errors)
        .field("tolerance", &plan.tolerance)
        .field("range_lower", &plan.range_lower)
        .field("range_upper", &plan.range_upper)
        .field("seed", &plan.seed);
    question.finish()
}

/// Verify under the unit of the verification of a provider law, whose program is sealed over
/// [`verification_question`].
fn verify_published(
    declaration: &ProviderLawDeclaration,
    executor: Arc<dyn LawExecutor>,
    plan: &ProbePlan,
    ctx: &ExecutionContext,
    closed_form: Option<&ProviderClosedForm>,
) -> Result<VerifiedProviderLaw, ExternalRefusal> {
    let (scoped, publication) = enter_family(
        ctx,
        ProgramCell::ProviderLawVerification,
        VERIFICATION_EVALUATOR,
        verification_question(declaration, plan, closed_form),
    )
    .map_err(unit_not_supported)?;
    publication.finish_without_product(verify_with_closed_form(
        declaration,
        executor,
        plan,
        &scoped,
        closed_form,
    ))
}

/// The refusal of a release build that does not support the verification unit.
#[allow(clippy::needless_pass_by_value, reason = "map_err passes the support refusal by value")]
fn unit_not_supported(refusal: antecedent_core::NotSupported) -> ExternalRefusal {
    ExternalRefusal::new(
        refusal.code(),
        "verify",
        antecedent_core::reason_details::provider_transport::UNIT_NOT_SUPPORTED,
    )
    .with_offending("provider law verification")
    .with_supplied(refusal.to_string())
}

#[allow(clippy::too_many_lines, reason = "the closed-form check reads in order in one place")]
fn verify_with_closed_form(
    declaration: &ProviderLawDeclaration,
    executor: Arc<dyn LawExecutor>,
    plan: &ProbePlan,
    ctx: &ExecutionContext,
    closed_form: Option<&ProviderClosedForm>,
) -> Result<VerifiedProviderLaw, ExternalRefusal> {
    plan.validate()?;
    if let Err(ProviderLawFault::CouplingSupportInadmissible) = declaration.check() {
        return Err(ExternalRefusal::new(
            antecedent_core::reason_code!("mechanism_composition_incoherent"),
            "verify",
            antecedent_core::reason_details::mechanism_composition::PROVIDER_LAW_COUPLING_SUPPORT_INADMISSIBLE,
        )
        .with_offending(format!("{} coupling", declaration.coupling.as_str()))
        .with_expected("an output support that is the whole real line and not integer-valued")
        .with_supplied(format!(
            "{:?}{}",
            declaration.output_support,
            if declaration.integer_valued { " (integer-valued)" } else { "" }
        ))
        .with_remedy(
            "declare the rank-preserving coupling, or declare no coupling, for a law whose \
             output is bounded, discrete or integer-valued",
        ));
    }
    declaration.validate().map_err(|error| {
        let mut refusal = error.to_refusal();
        refusal.stage = "verify";
        refusal
    })?;
    let form = match (declaration.closed_form_digest.as_deref(), closed_form) {
        (None, None) => None,
        (Some(_), None) => return Err(form_not_presented()),
        (declared, Some(form)) => {
            let digest = closed_form_digest(form);
            if !declared.is_some_and(|d| d.eq_ignore_ascii_case(&digest)) {
                return Err(ExternalRefusal::new(
                    antecedent_core::reason_code!("external_binding_mismatch"),
                    "verify",
                    antecedent_core::reason_details::provider_transport::IDENTITY_MISMATCH,
                )
                .with_offending("closed form digest")
                .with_expected(declared.unwrap_or("no closed form").to_owned())
                .with_supplied(digest));
            }
            let model = form.to_model(declaration)?;
            check_form(declaration, &model)?;
            Some(model)
        }
    };
    if needs_mass_normalization(declaration)
        && matches!(mass_support(declaration, plan)?, MassSupport::Unbounded { .. })
        && !declaration.declares(ExternalCapability::Sample)
    {
        return Err(unverifiable_density());
    }
    let points = probe_points(declaration, plan)?;

    let rows = plan.draws.max(plan.levels).max(MASS_CHUNK) as u64;
    let columns = declaration.parents.len() as u64 + 10;
    let bytes = rows
        .checked_mul(columns)
        .and_then(|cells| cells.checked_mul(8))
        .ok_or_else(|| admission_refusal(&antecedent_core::execution::AdmissionError::Overflow))?;
    let _buffers =
        ctx.acquire_serial_numerical_admission(bytes).map_err(|e| admission_refusal(&e))?;

    let mechanism = ProviderLawMechanism::new(
        law_description(declaration, plan.tolerance),
        Arc::clone(&executor),
    )
    .map_err(|error| {
        let mut refusal = ExternalContractError::InvalidDeclaration.to_refusal();
        refusal.stage = "verify";
        refusal
            .with_offending("the model cannot run the declared law")
            .with_supplied(error.to_string())
    })?;
    let mut run = Run {
        declaration,
        executor: Arc::clone(&executor),
        plan,
        ctx,
        form,
        mechanism,
        gauges: Gauges::default(),
        work: 0,
    };
    let reference = run.reference()?;
    for (index, point) in points.iter().enumerate() {
        run.probe_point(index, point, reference.as_ref())?;
    }
    let probes = run.finish()?;

    let receipt = verify_conditional_law_run(declaration, &probes).map_err(|error| {
        let mut refusal = error.to_refusal();
        refusal.stage = "verify";
        refusal
    })?;
    let tolerance = receipt.coupling_round_trip_tolerance(declaration).unwrap_or(plan.tolerance);
    Ok(VerifiedProviderLaw {
        declaration: declaration.clone(),
        declaration_digest: declaration.digest(),
        executor,
        receipt_digest: receipt.digest(),
        trust: ExternalTrustState::ExactRequestVerified(Box::new(receipt.clone())),
        description: law_description(declaration, tolerance),
        receipt,
        closed_form: closed_form.cloned(),
    })
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    reason = "test counts, indices and the top 53 bits of a seed convert exactly"
)]
mod tests {
    type DeclarationEdit = Box<dyn Fn(&mut ProviderLawDeclaration)>;

    fn integer_count(k: f64) -> u64 {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "these doubles pass a non-negative integer count as an f64"
        )]
        {
            k as u64
        }
    }

    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use antecedent_contract::{
        DistributionMeaning, LawProviderContract, QuantityRole, ScientificQuantity,
    };
    use antecedent_core::CancellationToken;
    use antecedent_kernels::special::norm_inv;

    use super::*;
    use ExternalCapability as C;

    fn unit(seed: u64) -> f64 {
        ((seed >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn fill(columns: &[&[f64]], output: &mut [f64], f: impl Fn(f64, usize) -> f64) {
        for (row, slot) in output.iter_mut().enumerate() {
            *slot = f(columns.first().map_or(0.0, |c| c[row]), row);
        }
    }

    /// `Y | x ~ Normal(slope * x, base + growth * |x|)`, with switches that break one
    /// property at a time and a record of which operations were called.
    #[derive(Default)]
    struct Normal {
        slope: f64,
        base: f64,
        growth: f64,
        mean_bias: f64,
        quantile_skew: f64,
        repeat_drift: bool,
        forbid_undeclared: bool,
        cancel_on_sample: Option<CancellationToken>,
        drift: AtomicU64,
        sample_calls: AtomicUsize,
    }

    impl Normal {
        fn sd(&self, x: f64) -> f64 {
            self.base + self.growth * x.abs()
        }
    }

    impl LawExecutor for Normal {
        fn mean(&self, parents: &[&[f64]], output: &mut [f64]) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, _| self.slope * x + self.mean_bias);
            Ok(())
        }

        fn sample(
            &self,
            parents: &[&[f64]],
            seeds: &[u64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            self.sample_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(token) = &self.cancel_on_sample {
                token.cancel();
            }
            let extra = if self.repeat_drift {
                self.drift.fetch_add(1, Ordering::SeqCst) as f64 * 1e-3
            } else {
                0.0
            };
            fill(parents, output, |x, row| {
                self.slope * x + self.sd(x) * norm_inv(unit(seeds[row])) + extra
            });
            Ok(())
        }

        fn cdf(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            assert!(!self.forbid_undeclared, "an undeclared distribution function was called");
            fill(parents, output, |x, row| norm_cdf((values[row] - self.slope * x) / self.sd(x)));
            Ok(())
        }

        fn quantile(
            &self,
            parents: &[&[f64]],
            levels: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            assert!(!self.forbid_undeclared, "an undeclared quantile function was called");
            fill(parents, output, |x, row| {
                let skew = if levels[row] > 0.5 { self.quantile_skew } else { 0.0 };
                self.slope * x + self.sd(x) * norm_inv(levels[row]) + skew
            });
            Ok(())
        }

        fn log_probability(
            &self,
            _parents: &[&[f64]],
            _values: &[f64],
            _output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            assert!(!self.forbid_undeclared, "an undeclared log probability was called");
            Err(ProviderFailure::new("the normal stand-in has no density"))
        }
    }

    /// `Y | x ~ Bernoulli(0.2 + 0.6 x)` for `x` in `[0, 1]`.
    struct Bernoulli;

    impl Bernoulli {
        fn p(x: f64) -> f64 {
            0.2 + 0.6 * x
        }
    }

    impl LawExecutor for Bernoulli {
        fn mean(&self, parents: &[&[f64]], output: &mut [f64]) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, _| Self::p(x));
            Ok(())
        }

        fn sample(
            &self,
            parents: &[&[f64]],
            seeds: &[u64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| f64::from(unit(seeds[row]) > 1.0 - Self::p(x)));
            Ok(())
        }

        fn cdf(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| {
                if values[row] < 0.0 {
                    0.0
                } else if values[row] < 1.0 {
                    1.0 - Self::p(x)
                } else {
                    1.0
                }
            });
            Ok(())
        }

        fn quantile(
            &self,
            parents: &[&[f64]],
            levels: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| f64::from(levels[row] > 1.0 - Self::p(x)));
            Ok(())
        }

        fn log_probability(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| {
                if values[row] > 0.5 { Self::p(x).ln() } else { (1.0 - Self::p(x)).ln() }
            });
            Ok(())
        }
    }

    /// `Y | x ~ Poisson(1 + x)` for `x` in `[0, 3]`.
    struct Poisson;

    impl Poisson {
        fn cdf_at(lambda: f64, k: f64) -> f64 {
            if k < 0.0 {
                return 0.0;
            }
            let (mut term, mut total) = ((-lambda).exp(), 0.0);
            for i in 0..=integer_count(k) {
                total += term;
                term *= lambda / (i + 1) as f64;
            }
            total.min(1.0)
        }

        fn quantile_at(lambda: f64, level: f64) -> f64 {
            let mut k = 0.0;
            while k < 1000.0 && Self::cdf_at(lambda, k) < level {
                k += 1.0;
            }
            k
        }
    }

    impl LawExecutor for Poisson {
        fn mean(&self, parents: &[&[f64]], output: &mut [f64]) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, _| 1.0 + x);
            Ok(())
        }

        fn sample(
            &self,
            parents: &[&[f64]],
            seeds: &[u64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| Self::quantile_at(1.0 + x, unit(seeds[row])));
            Ok(())
        }

        fn cdf(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| Self::cdf_at(1.0 + x, values[row].floor()));
            Ok(())
        }

        fn quantile(
            &self,
            parents: &[&[f64]],
            levels: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| Self::quantile_at(1.0 + x, levels[row]));
            Ok(())
        }

        fn log_probability(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| {
                let (lambda, k) = (1.0 + x, values[row]);
                let log_factorial: f64 = (2..=integer_count(k)).map(|i| (i as f64).ln()).sum();
                k * lambda.ln() - lambda - log_factorial
            });
            Ok(())
        }
    }

    /// `Y | x ~ Uniform(0, 1 + x)` for `x` in `[0, 2]`; `overshoot` pushes draws out of the
    /// declared support.
    #[derive(Default)]
    struct Bounded {
        overshoot: f64,
    }

    impl LawExecutor for Bounded {
        fn mean(&self, parents: &[&[f64]], output: &mut [f64]) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, _| f64::midpoint(1.0, x));
            Ok(())
        }

        fn sample(
            &self,
            parents: &[&[f64]],
            seeds: &[u64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| unit(seeds[row]) * (1.0 + x) + self.overshoot);
            Ok(())
        }

        fn cdf(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| (values[row] / (1.0 + x)).clamp(0.0, 1.0));
            Ok(())
        }

        fn quantile(
            &self,
            parents: &[&[f64]],
            levels: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| levels[row] * (1.0 + x));
            Ok(())
        }
    }

    fn declaration(
        capabilities: &[C],
        coupling: DisturbanceCoupling,
        parent: SupportDomain,
        output: SupportDomain,
    ) -> ProviderLawDeclaration {
        ProviderLawDeclaration {
            contract: LawProviderContract {
                identity: ProviderObjectIdentity {
                    provider_id: "provider".into(),
                    object_id: "law".into(),
                    version_id: "v1".into(),
                    snapshot_id: "snapshot".into(),
                    request_id: "request".into(),
                },
                quantities: vec![ScientificQuantity {
                    variable_id: "Y".into(),
                    variable_name: "Y".into(),
                    role: QuantityRole::Outcome,
                    units: "u".into(),
                    population_id: "pop".into(),
                    regime_id: "observational".into(),
                    horizon: 0,
                    functional_id: "realization".into(),
                    conditioning: Vec::new(),
                    transform_id: "identity".into(),
                }],
                meaning: DistributionMeaning::InterventionalPredictive,
                capabilities: capabilities.to_vec(),
            },
            parents: vec!["X".into()],
            parent_domains: vec![parent],
            output_support: output,
            integer_valued: false,
            atoms: Vec::new(),
            coupling,
            residual_reference: (coupling == DisturbanceCoupling::AdditiveResidual)
                .then(|| vec![0.0]),
            closed_form_digest: None,
            invariance: Vec::new(),
        }
    }

    const ALL: [C; 5] = [C::Sample, C::Cdf, C::Quantile, C::LogProbability, C::Mean];
    const NO_DENSITY: [C; 4] = [C::Sample, C::Cdf, C::Quantile, C::Mean];

    fn normal_law(coupling: DisturbanceCoupling) -> ProviderLawDeclaration {
        let operations: &[C] = match coupling {
            DisturbanceCoupling::AdditiveResidual => &[C::Sample, C::Mean],
            DisturbanceCoupling::RankPreserving => &NO_DENSITY,
            DisturbanceCoupling::None => &[C::Sample, C::Mean, C::Cdf, C::Quantile],
        };
        declaration(operations, coupling, SupportDomain::Real, SupportDomain::Real)
    }

    fn plan() -> ProbePlan {
        ProbePlan::new(5, 2048, 17).with_probe_range(-2.0, 2.0)
    }

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(3)
    }

    fn normal() -> Normal {
        Normal { slope: 0.5, base: 1.0, ..Normal::default() }
    }

    fn verify(
        declaration: &ProviderLawDeclaration,
        executor: impl LawExecutor + 'static,
    ) -> Result<VerifiedProviderLaw, ExternalRefusal> {
        verify_provider_law(declaration, Arc::new(executor), &plan(), &ctx())
    }

    fn refusal_of(
        declaration: &ProviderLawDeclaration,
        executor: impl LawExecutor + 'static,
    ) -> ExternalRefusal {
        verify(declaration, executor).expect_err("the executor must be refused")
    }

    fn failed_probe(refusal: &ExternalRefusal, kind: VerificationProbeKind) {
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::external_object_verification::FAILED_PROBE
        );
        let offending = refusal.offending.as_deref().unwrap_or_default();
        assert!(offending.starts_with(probe_name(kind)), "{offending}");
        assert!(offending.contains("X="), "the parent point is named: {offending}");
        assert!(refusal.expected.is_some() && refusal.supplied.is_some());
    }

    fn assert_library_run(law: &VerifiedProviderLaw) {
        assert!(law.trust().verifies_conditional_law(law.declaration()));
        assert!(law.receipt().covers_library_run_conditional_law(law.declaration()));
        assert_eq!(law.declaration_digest(), law.declaration().digest());
        assert_eq!(law.receipt_digest(), law.receipt().digest());
        assert_eq!(law.provider_identity(), &law.declaration().contract.identity);
        for required in law.declaration().required_probes() {
            let probes = law.receipt().probes_for_conditional_law(law.declaration()).unwrap();
            assert!(probes.iter().any(|p| p.kind == required), "{required:?} is recorded");
        }
    }

    #[test]
    fn a_coherent_normal_law_verifies_under_each_coupling_it_supports() {
        for coupling in [
            DisturbanceCoupling::None,
            DisturbanceCoupling::AdditiveResidual,
            DisturbanceCoupling::RankPreserving,
        ] {
            let declaration = normal_law(coupling);
            let law =
                verify(&declaration, normal()).unwrap_or_else(|e| panic!("{coupling:?}: {e:?}"));
            assert_library_run(&law);
            let tolerance = law.receipt().coupling_round_trip_tolerance(&declaration);
            assert_eq!(
                tolerance.is_some(),
                coupling != DisturbanceCoupling::None,
                "only a declared coupling has a round-trip probe"
            );
            assert!(law.mechanism().is_ok());
        }
    }

    #[test]
    fn a_coherent_discrete_integer_and_bounded_law_verifies() {
        let bernoulli = declaration(
            &ALL,
            DisturbanceCoupling::RankPreserving,
            SupportDomain::interval(0.0, 1.0),
            SupportDomain::Binary,
        );
        assert_library_run(&verify(&bernoulli, Bernoulli).unwrap());

        let mut poisson = declaration(
            &ALL,
            DisturbanceCoupling::RankPreserving,
            SupportDomain::interval(0.0, 3.0),
            SupportDomain::NonNegative,
        );
        poisson.integer_valued = true;
        assert_library_run(&verify(&poisson, Poisson).unwrap());

        let bounded = declaration(
            &[C::Sample, C::Cdf, C::Quantile, C::Mean],
            DisturbanceCoupling::RankPreserving,
            SupportDomain::interval(0.0, 2.0),
            SupportDomain::interval(0.0, 3.0),
        );
        assert_library_run(&verify(&bounded, Bounded::default()).unwrap());
    }

    #[test]
    fn a_mean_that_disagrees_with_the_sampler_fails_the_mean_probe() {
        let refusal = refusal_of(
            &normal_law(DisturbanceCoupling::RankPreserving),
            Normal { mean_bias: 0.5, ..normal() },
        );
        failed_probe(&refusal, VerificationProbeKind::Moments);
        assert!(refusal.offending.unwrap().contains("declared mean"));
    }

    #[test]
    fn a_quantile_that_does_not_invert_the_distribution_function_fails() {
        let refusal = refusal_of(
            &normal_law(DisturbanceCoupling::RankPreserving),
            Normal { quantile_skew: 0.4, ..normal() },
        );
        failed_probe(&refusal, VerificationProbeKind::Normalization);
        let observed: f64 = refusal.supplied.unwrap().parse().unwrap();
        assert!(observed.is_finite());
    }

    #[test]
    fn a_call_that_is_not_repeatable_under_the_same_seeds_fails() {
        let refusal = refusal_of(
            &normal_law(DisturbanceCoupling::None),
            Normal { repeat_drift: true, ..normal() },
        );
        failed_probe(&refusal, VerificationProbeKind::SeededBehavior);
    }

    #[test]
    fn a_value_outside_the_declared_support_fails_naming_the_point() {
        let bounded = declaration(
            &[C::Sample, C::Mean],
            DisturbanceCoupling::None,
            SupportDomain::interval(0.0, 2.0),
            SupportDomain::interval(0.0, 3.0),
        );
        let refusal = refusal_of(&bounded, Bounded { overshoot: 10.0 });
        failed_probe(&refusal, VerificationProbeKind::Support);
        let offending = refusal.offending.unwrap();
        assert!(offending.contains("X=1"), "the centre point is named: {offending}");
        assert!(refusal.expected.unwrap().contains("interval[0,3]"));
        let value: f64 = refusal.supplied.unwrap().parse().unwrap();
        assert!(value > 3.0);
    }

    #[test]
    fn a_heteroscedastic_law_fails_an_additive_coupling_and_passes_a_rank_coupling() {
        let skedastic = || Normal { growth: 1.0, ..normal() };
        let additive = refusal_of(&normal_law(DisturbanceCoupling::AdditiveResidual), skedastic());
        failed_probe(&additive, VerificationProbeKind::Moments);
        assert!(additive.offending.unwrap().contains("parent-independence"));

        let ranked = verify(&normal_law(DisturbanceCoupling::RankPreserving), skedastic());
        assert_library_run(&ranked.unwrap());
        // The same law with a constant scale satisfies the additive claim.
        assert_library_run(
            &verify(&normal_law(DisturbanceCoupling::AdditiveResidual), normal()).unwrap(),
        );
    }

    #[test]
    fn an_operation_the_declaration_does_not_list_is_never_called() {
        // The stand-in panics if the distribution function, quantile or density is called.
        let strict = Normal { forbid_undeclared: true, ..normal() };
        let declaration = normal_law(DisturbanceCoupling::AdditiveResidual);
        assert!(!declaration.declares(C::Cdf) && !declaration.declares(C::Quantile));
        assert_library_run(&verify(&declaration, strict).unwrap());

        // A law that declares only a sampler has nothing to compare and is held to its support.
        let sampler = declaration_only(&[C::Sample]);
        let law = verify(&sampler, Normal { forbid_undeclared: true, ..normal() }).unwrap();
        assert_library_run(&law);
    }

    fn declaration_only(operations: &[C]) -> ProviderLawDeclaration {
        declaration(operations, DisturbanceCoupling::None, SupportDomain::Real, SupportDomain::Real)
    }

    #[test]
    fn a_law_whose_probe_cannot_be_formed_is_refused_naming_it() {
        // A mean with no draws and no quantile cannot be compared with anything.
        let refusal = refusal_of(&declaration_only(&[C::Mean]), normal());
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::external_object_verification::MISSING_PROBE
        );
        assert_eq!(refusal.offending.as_deref(), Some("moments"));
    }

    fn linear_form(slope: f64) -> ProviderClosedForm {
        ProviderClosedForm::linear_gaussian(0.0, &[slope], 1.0).unwrap()
    }

    fn with_form(form: &ProviderClosedForm) -> ProviderLawDeclaration {
        let mut declaration = normal_law(DisturbanceCoupling::RankPreserving);
        declaration.closed_form_digest = Some(closed_form_digest(form));
        declaration
    }

    fn verify_form(
        declaration: &ProviderLawDeclaration,
        form: &ProviderClosedForm,
    ) -> Result<VerifiedProviderLaw, ExternalRefusal> {
        verify_provider_law_with_closed_form(declaration, Arc::new(normal()), form, &plan(), &ctx())
    }

    #[test]
    fn a_declared_closed_form_is_checked_against_the_executor_through_the_public_function() {
        let (agree, disagree) = (linear_form(0.5), linear_form(2.0));
        let declaration = with_form(&agree);
        let law = verify_form(&declaration, &agree).unwrap();
        assert_library_run(&law);
        assert!(
            law.receipt()
                .probes_for_conditional_law(&declaration)
                .unwrap()
                .iter()
                .any(|p| p.kind == VerificationProbeKind::ClosedFormAgreement)
        );

        // A form whose digest is not the declared one is another identity.
        let mismatched = verify_form(&declaration, &disagree).unwrap_err();
        assert_eq!(
            mismatched.detail,
            antecedent_core::reason_details::provider_transport::IDENTITY_MISMATCH
        );
        assert_eq!(mismatched.expected.as_deref(), Some(closed_form_digest(&agree).as_str()));
        assert_eq!(mismatched.supplied.as_deref(), Some(closed_form_digest(&disagree).as_str()));

        // A declaration that names a form disagreeing with the executor fails the probe.
        let failed = verify_form(&with_form(&disagree), &disagree).unwrap_err();
        failed_probe(&failed, VerificationProbeKind::ClosedFormAgreement);

        // Without the form, the declaration cannot be verified, and the refusal says how.
        let missing = verify(&declaration, normal()).unwrap_err();
        assert_eq!(
            missing.detail,
            antecedent_core::reason_details::external_object_verification::MISSING_PROBE
        );
        assert_eq!(missing.offending.as_deref(), Some("closed_form_agreement"));
        assert!(missing.remedy.unwrap().contains("verify_provider_law_with_closed_form"));

        // A form for a declaration that names none is refused.
        assert!(verify_form(&normal_law(DisturbanceCoupling::RankPreserving), &agree).is_err());

        // A form with the wrong number of coefficients cannot describe the declared law.
        let wide = ProviderClosedForm::linear_gaussian(0.0, &[0.5, 1.0], 1.0).unwrap();
        let named = with_form(&wide);
        assert!(verify_form(&named, &wide).is_err());
    }

    #[test]
    fn the_constructors_refuse_numbers_that_describe_no_law() {
        assert!(ProviderClosedForm::linear_gaussian(f64::NAN, &[1.0], 1.0).is_err());
        assert!(ProviderClosedForm::linear_gaussian(0.0, &[f64::INFINITY], 1.0).is_err());
        assert!(ProviderClosedForm::linear_gaussian(0.0, &[1.0], 0.0).is_err());
        assert!(ProviderClosedForm::linear_gaussian(0.0, &[1.0], -1.0).is_err());
        let levels: Vec<String> = vec!["0".into(), "1".into()];
        let row = |parent: &str, p: &[f64]| (vec![parent.to_owned()], p.to_vec());
        assert!(ProviderClosedForm::finite_table(&levels, &[row("0", &[0.5, 0.5])]).is_ok());
        assert!(ProviderClosedForm::finite_table(&[], &[]).is_err());
        assert!(ProviderClosedForm::finite_table(&["0".into(), "0".into()], &[]).is_err());
        assert!(ProviderClosedForm::finite_table(&levels, &[row("0", &[0.5, 0.6])]).is_err());
        assert!(ProviderClosedForm::finite_table(&levels, &[row("0", &[1.5, -0.5])]).is_err());
        assert!(ProviderClosedForm::finite_table(&levels, &[row("0", &[1.0])]).is_err());
        let uneven = [row("0", &[0.5, 0.5]), (Vec::new(), vec![0.5, 0.5])];
        assert!(ProviderClosedForm::finite_table(&levels, &uneven).is_err());
    }

    #[test]
    fn a_table_form_is_checked_at_the_levels_of_its_parent() {
        struct Table;
        impl LawExecutor for Table {
            fn cdf(
                &self,
                parents: &[&[f64]],
                values: &[f64],
                output: &mut [f64],
            ) -> Result<(), ProviderFailure> {
                fill(parents, output, |x, row| {
                    let p = if x > 0.5 { 0.7 } else { 0.3 };
                    if values[row] < 0.0 {
                        0.0
                    } else if values[row] < 1.0 {
                        1.0 - p
                    } else {
                        1.0
                    }
                });
                Ok(())
            }

            fn quantile(
                &self,
                parents: &[&[f64]],
                levels: &[f64],
                output: &mut [f64],
            ) -> Result<(), ProviderFailure> {
                fill(parents, output, |x, row| {
                    let p = if x > 0.5 { 0.7 } else { 0.3 };
                    f64::from(levels[row] > 1.0 - p)
                });
                Ok(())
            }
        }
        let form = |p_zero: f64, p_one: f64| {
            let rows = [("0", p_zero), ("1", p_one)]
                .map(|(level, p)| (vec![level.to_owned()], vec![1.0 - p, p]));
            ProviderClosedForm::finite_table(&["0".into(), "1".into()], &rows).unwrap()
        };
        let mut declaration = declaration(
            &[C::Cdf, C::Quantile],
            DisturbanceCoupling::RankPreserving,
            SupportDomain::Binary,
            SupportDomain::Binary,
        );
        let (right, wrong) = (form(0.3, 0.7), form(0.3, 0.4));
        let run = |form: &ProviderClosedForm, declaration: &ProviderLawDeclaration| {
            verify_provider_law_with_closed_form(
                declaration,
                Arc::new(Table),
                form,
                &plan(),
                &ctx(),
            )
        };
        declaration.closed_form_digest = Some(closed_form_digest(&right));
        assert_library_run(&run(&right, &declaration).unwrap());
        declaration.closed_form_digest = Some(closed_form_digest(&wrong));
        failed_probe(
            &run(&wrong, &declaration).unwrap_err(),
            VerificationProbeKind::ClosedFormAgreement,
        );
    }

    #[test]
    fn changing_a_declared_field_changes_the_digest_and_reverify_refuses() {
        let declaration = normal_law(DisturbanceCoupling::RankPreserving);
        let law = verify(&declaration, normal()).unwrap();
        let again = law
            .reverify(&declaration, Arc::new(normal()), &plan(), &ctx())
            .expect("the same declaration verifies again");
        assert_eq!(again.declaration_digest(), law.declaration_digest());

        let edits: Vec<(&str, DeclarationEdit)> = vec![
            ("provider", Box::new(|d| d.contract.identity.provider_id = "other".into())),
            ("request", Box::new(|d| d.contract.identity.request_id = "other".into())),
            ("parent", Box::new(|d| d.parents = vec!["Z".into()])),
            ("domain", Box::new(|d| d.parent_domains = vec![SupportDomain::NonNegative])),
            ("support", Box::new(|d| d.output_support = SupportDomain::NonNegative)),
            ("integer", Box::new(|d| d.integer_valued = true)),
            ("atoms", Box::new(|d| d.atoms = vec![0.0])),
            ("coupling", Box::new(|d| d.coupling = DisturbanceCoupling::None)),
            ("closed form", Box::new(|d| d.closed_form_digest = Some("a".repeat(64)))),
        ];
        for (field, edit) in &edits {
            let mut changed = declaration.clone();
            edit(&mut changed);
            assert_ne!(changed.digest(), law.declaration_digest(), "{field}");
            let refusal = law
                .reverify(&changed, Arc::new(normal()), &plan(), &ctx())
                .expect_err("a changed declaration is refused");
            assert_eq!(
                refusal.detail,
                antecedent_core::reason_details::provider_transport::IDENTITY_MISMATCH,
                "{field}"
            );
        }
        // A receipt of the original declaration does not cover a changed one.
        let mut changed = declaration;
        changed.output_support = SupportDomain::NonNegative;
        assert!(!law.trust().verifies_conditional_law(&changed));
    }

    #[test]
    fn cancellation_stops_the_probe_loop_between_points() {
        let ctx = ctx();
        let executor =
            Arc::new(Normal { cancel_on_sample: Some(ctx.cancellation.clone()), ..normal() });
        let declaration = normal_law(DisturbanceCoupling::None);
        let refusal =
            verify_provider_law(&declaration, executor.clone(), &plan(), &ctx).unwrap_err();
        assert_eq!(refusal.code, antecedent_core::reason_code!("cancelled_no_claim"));
        let points = probe_points(&declaration, &plan()).unwrap().len();
        // The first point ran its two seeded calls; no later point was started.
        assert!(points > 1);
        assert_eq!(executor.sample_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn probe_buffers_are_admitted_against_the_memory_limit_first() {
        let tight = ExecutionContext::for_tests(3).with_memory_limit(Some(64));
        let executor = Arc::new(Normal { cancel_on_sample: None, ..normal() });
        let refusal = verify_provider_law(
            &normal_law(DisturbanceCoupling::None),
            executor.clone(),
            &plan(),
            &tight,
        )
        .unwrap_err();
        assert_eq!(refusal.code, antecedent_core::reason_code!("execution_resource_limit"));
        assert_eq!(executor.sample_calls.load(Ordering::SeqCst), 0, "nothing ran or allocated");
    }

    #[test]
    fn a_plan_is_validated_and_nothing_is_run_for_a_bad_one() {
        let declaration = normal_law(DisturbanceCoupling::None);
        let bad = [
            ProbePlan::new(0, 100, 1),
            ProbePlan::new(3, 1, 1),
            plan().with_levels(0),
            plan().with_tolerance(0.0),
            plan().with_tolerance(f64::NAN),
            plan().with_standard_errors(-1.0),
            plan().with_probe_range(1.0, 1.0),
        ];
        for plan in &bad {
            let executor = Arc::new(normal());
            let refusal = verify_provider_law(&declaration, executor.clone(), plan, &ctx())
                .expect_err("the plan is refused");
            assert_eq!(refusal.code, antecedent_core::reason_code!("invalid_argument"));
            assert_eq!(executor.sample_calls.load(Ordering::SeqCst), 0);
        }
        let mut invalid = declaration;
        invalid.parents.clear();
        assert!(verify(&invalid, normal()).is_err(), "an invalid declaration is refused");
    }

    #[test]
    fn a_provider_failure_is_a_typed_refusal_naming_the_operation() {
        // An executor that implements nothing fails every operation it is asked.
        struct Silent;
        impl LawExecutor for Silent {}
        // An output that is not finite is refused as an unusable output, not a failed probe.
        struct Nan;
        impl LawExecutor for Nan {
            fn sample(
                &self,
                _parents: &[&[f64]],
                _seeds: &[u64],
                output: &mut [f64],
            ) -> Result<(), ProviderFailure> {
                output.fill(f64::NAN);
                Ok(())
            }
        }
        let refusal = refusal_of(&declaration_only(&[C::Sample]), Silent);
        assert_eq!(refusal.code, antecedent_core::reason_code!("callback_provider_unavailable"));
        assert_eq!(refusal.offending.as_deref(), Some("sample"));
        assert!(refusal.supplied.unwrap().contains("does not implement"));
        let unusable = refusal_of(&declaration_only(&[C::Sample]), Nan);
        assert!(unusable.offending.unwrap().starts_with("shape at X="));
    }

    #[test]
    fn probe_points_cover_the_declared_domains() {
        let mut declaration = declaration(
            &[C::Sample],
            DisturbanceCoupling::None,
            SupportDomain::Real,
            SupportDomain::Real,
        );
        declaration.parents = vec!["A".into(), "B".into(), "C".into(), "D".into()];
        declaration.parent_domains = vec![
            SupportDomain::Real,
            SupportDomain::interval(0.0, 4.0),
            SupportDomain::Categorical { levels: vec!["a".into(), "b".into(), "c".into()] },
            SupportDomain::Binary,
        ];
        let plan = ProbePlan::new(3, 10, 1).with_probe_range(-1.0, 1.0).with_corners(16);
        let points = probe_points(&declaration, &plan).unwrap();
        let column = |axis: usize| -> Vec<f64> {
            let mut values: Vec<f64> = points.iter().map(|p| p[axis]).collect();
            values.sort_by(f64::total_cmp);
            values.dedup();
            values
        };
        assert_eq!(column(0), vec![-1.0, 0.0, 1.0], "an unbounded parent uses the plan's range");
        assert_eq!(column(1), vec![0.0, 2.0, 4.0], "a bounded parent spans its boundaries");
        assert_eq!(column(2), vec![0.0, 1.0, 2.0], "every level of a categorical parent");
        assert_eq!(column(3), vec![0.0, 1.0], "both levels of a binary parent");
        assert!(
            points.contains(&vec![-1.0, 0.0, 0.0, 0.0])
                && points.contains(&vec![1.0, 4.0, 2.0, 1.0])
        );
        // A non-negative parent needs a range with room above zero.
        declaration.parent_domains[0] = SupportDomain::NonNegative;
        let flat = ProbePlan::new(3, 10, 1).with_probe_range(-2.0, -1.0);
        assert!(probe_points(&declaration, &flat).is_err());
        // A law with no parents is probed once.
        declaration.parents.clear();
        declaration.parent_domains.clear();
        assert_eq!(probe_points(&declaration, &plan).unwrap(), vec![Vec::<f64>::new()]);
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "the tolerance is the exact value passed to the description"
    )]
    fn the_declaration_converts_to_the_models_description_on_every_domain_form() {
        let base = declaration(
            &ALL,
            DisturbanceCoupling::RankPreserving,
            SupportDomain::Real,
            SupportDomain::Real,
        );
        let describe = |edit: &dyn Fn(&mut ProviderLawDeclaration)| {
            let mut d = base.clone();
            edit(&mut d);
            law_description(&d, 1e-6)
        };
        assert_eq!(describe(&|_| {}).output, LawDomain::Real);
        assert_eq!(describe(&|_| {}).parent_domains, vec![LawDomain::Real]);
        assert_eq!(describe(&|_| {}).round_trip_tolerance, 1e-6);
        assert_eq!(describe(&|_| {}).name, "law");
        assert_eq!(
            describe(&|d| d.output_support = SupportDomain::NonNegative).output,
            LawDomain::NonNegative
        );
        assert_eq!(
            describe(&|d| d.output_support = SupportDomain::interval(-1.5, 2.5)).output,
            LawDomain::Interval { lower: -1.5, upper: 2.5 }
        );
        assert_eq!(
            describe(&|d| d.output_support = SupportDomain::Binary).output,
            LawDomain::Binary
        );
        assert_eq!(
            describe(&|d| d.output_support =
                SupportDomain::Categorical { levels: vec!["a".into(), "b".into(), "c".into()] })
            .output,
            LawDomain::Categorical { levels: 3 }
        );
        let integer = |support: SupportDomain| {
            describe(&|d| {
                d.output_support = support.clone();
                d.integer_valued = true;
            })
            .output
        };
        assert_eq!(integer(SupportDomain::Real), LawDomain::Integer { lower: None, upper: None });
        assert_eq!(
            integer(SupportDomain::NonNegative),
            LawDomain::Integer { lower: Some(0.0), upper: None }
        );
        assert_eq!(
            integer(SupportDomain::interval(0.5, 4.5)),
            LawDomain::Integer { lower: Some(1.0), upper: Some(4.0) }
        );
        // A parent is never integer valued, and each parent keeps its own domain.
        let parents = describe(&|d| {
            d.parents = vec!["X".into(), "Z".into()];
            d.parent_domains = vec![SupportDomain::Binary, SupportDomain::interval(0.0, 1.0)];
            d.integer_valued = true;
            d.output_support = SupportDomain::NonNegative;
        });
        assert_eq!(
            parents.parent_domains,
            vec![LawDomain::Binary, LawDomain::Interval { lower: 0.0, upper: 1.0 }]
        );

        let mixed = describe(&|d| {
            d.output_support = SupportDomain::NonNegative;
            d.atoms = vec![0.0, 2.5];
        });
        assert_eq!(mixed.atoms, vec![0.0, 2.5]);
        assert_eq!(mixed.coupling, LawCoupling::RankPreserving);
        assert_eq!(mixed.residual_reference, None);

        let additive = law_description(&normal_law(DisturbanceCoupling::AdditiveResidual), 1e-9);
        assert_eq!(additive.coupling, LawCoupling::AdditiveResidual);
        assert_eq!(additive.residual_reference, Some(vec![0.0]));
        assert_eq!(
            additive.operations,
            LawOperations {
                mean: true,
                sample: true,
                cdf: false,
                quantile: false,
                log_probability: false
            }
        );
        assert_eq!(
            law_description(&normal_law(DisturbanceCoupling::None), 1e-9).coupling,
            LawCoupling::None
        );
        assert_eq!(
            describe(&|_| {}).operations,
            LawOperations {
                mean: true,
                sample: true,
                cdf: true,
                quantile: true,
                log_probability: true,
            }
        );
        // The description is one the model accepts.
        assert!(ProviderLawMechanism::new(additive, Arc::new(normal())).is_ok());
    }

    #[test]
    fn the_closed_form_digest_moves_with_every_number() {
        let base = linear_form(0.5);
        let digest = closed_form_digest(&base);
        assert_eq!(digest.len(), 64);
        // One coefficient per parent, in declared order, by bits.
        crate::identity_laws::ordered_laws(&[0.25, 0.5, -0.5], |coefficients| {
            ProviderClosedForm::linear_gaussian(0.0, coefficients, 1.0)
                .ok()
                .map(|form| closed_form_digest(&form))
        });
        crate::identity_laws::bit_exact(|intercept| {
            ProviderClosedForm::linear_gaussian(intercept, &[0.5], 1.0)
                .ok()
                .map(|form| closed_form_digest(&form))
        });
        let levels = vec!["lo".to_owned(), "mid".to_owned(), "hi".to_owned()];
        let equal = vec![0.5, 0.25, 0.25];
        crate::identity_laws::ordered_laws(&levels, |names| {
            ProviderClosedForm::finite_table(names, &[(Vec::new(), equal.clone())])
                .ok()
                .map(|form| closed_form_digest(&form))
        });
        let row = |parent: &str, probability: f64| {
            (vec![parent.to_owned()], vec![1.0 - probability, probability])
        };
        let binary = vec!["0".to_owned(), "1".to_owned()];
        crate::identity_laws::ordered_laws(
            &[row("a", 0.25), row("b", 0.5), row("c", 0.75)],
            |rows| {
                ProviderClosedForm::finite_table(&binary, rows)
                    .ok()
                    .map(|form| closed_form_digest(&form))
            },
        );
        crate::identity_laws::bit_exact(|probability| {
            let rows = [(Vec::new(), vec![probability, 1.0 - probability])];
            ProviderClosedForm::finite_table(&binary, &rows)
                .ok()
                .map(|form| closed_form_digest(&form))
        });
        assert_ne!(
            closed_form_digest(
                &ProviderClosedForm::finite_table(&binary, &[row("a", 0.25)]).unwrap()
            ),
            digest
        );
    }

    /// A law that declares only a log probability (and, optionally, a sampler): `log` is the
    /// log mass or log density at `(parent, value)`, shifted by `ln(scale)`.
    struct Density {
        log: fn(f64, f64) -> f64,
        scale: f64,
        draw: Option<fn(f64, u64) -> f64>,
    }

    impl LawExecutor for Density {
        fn sample(
            &self,
            parents: &[&[f64]],
            seeds: &[u64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            let draw = self.draw.ok_or_else(|| ProviderFailure::new("no sampler"))?;
            fill(parents, output, |x, row| draw(x, seeds[row]));
            Ok(())
        }

        fn log_probability(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            fill(parents, output, |x, row| (self.log)(x, values[row]) + self.scale.ln());
            Ok(())
        }
    }

    fn bernoulli_log(x: f64, y: f64) -> f64 {
        let p = 0.2 + 0.6 * x;
        if y > 0.5 { p.ln() } else { (1.0 - p).ln() }
    }

    fn poisson_log(x: f64, k: f64) -> f64 {
        let lambda = 1.0 + x;
        let log_factorial: f64 = (2..=integer_count(k)).map(|i| (i as f64).ln()).sum();
        k * lambda.ln() - lambda - log_factorial
    }

    fn beta_like_log(_x: f64, y: f64) -> f64 {
        6.0_f64.ln() + y.ln() + (1.0 - y).ln()
    }

    fn truncated_exponential_log(_x: f64, y: f64) -> f64 {
        -y - (1.0 - (-2.0_f64).exp()).ln()
    }

    fn standard_normal_log(_x: f64, y: f64) -> f64 {
        -0.5 * y * y - 0.5 * (2.0 * std::f64::consts::PI).ln()
    }

    fn standard_normal_draw(_x: f64, seed: u64) -> f64 {
        norm_inv(unit(seed))
    }

    fn density_law(
        parent: SupportDomain,
        output: SupportDomain,
        integer_valued: bool,
        sampler: bool,
    ) -> ProviderLawDeclaration {
        let operations: &[C] =
            if sampler { &[C::LogProbability, C::Sample] } else { &[C::LogProbability] };
        let mut declared = declaration(operations, DisturbanceCoupling::None, parent, output);
        declared.integer_valued = integer_valued;
        declared
    }

    fn density(log: fn(f64, f64) -> f64, scale: f64) -> Density {
        Density { log, scale, draw: None }
    }

    #[test]
    fn a_normalised_bernoulli_and_poisson_pass_with_a_log_probability_alone() {
        let bernoulli =
            density_law(SupportDomain::interval(0.0, 1.0), SupportDomain::Binary, false, false);
        let law = verify(&bernoulli, density(bernoulli_log, 1.0)).unwrap();
        assert_library_run(&law);

        let poisson =
            density_law(SupportDomain::interval(0.0, 3.0), SupportDomain::NonNegative, true, false);
        assert_library_run(&verify(&poisson, density(poisson_log, 1.0)).unwrap());

        // A categorical law is summed over every level.
        let categorical = density_law(
            SupportDomain::Binary,
            SupportDomain::Categorical { levels: vec!["a".into(), "b".into(), "c".into()] },
            false,
            false,
        );
        let thirds = Density { log: |_, _| (1.0_f64 / 3.0).ln(), scale: 1.0, draw: None };
        assert_library_run(&verify(&categorical, thirds).unwrap());
    }

    #[test]
    fn an_unnormalised_mass_function_fails_naming_the_observed_total() {
        let bernoulli =
            density_law(SupportDomain::interval(0.0, 1.0), SupportDomain::Binary, false, false);
        let refusal = refusal_of(&bernoulli, density(bernoulli_log, 1.1));
        failed_probe(&refusal, VerificationProbeKind::Normalization);
        let total: f64 = refusal.supplied.unwrap().parse().unwrap();
        assert!((total - 1.1).abs() < 1e-9, "the observed total is named: {total}");

        let poisson =
            density_law(SupportDomain::interval(0.0, 3.0), SupportDomain::NonNegative, true, false);
        let refusal = refusal_of(&poisson, density(poisson_log, 0.9));
        failed_probe(&refusal, VerificationProbeKind::Normalization);
        let total: f64 = refusal.supplied.unwrap().parse().unwrap();
        assert!((total - 0.9).abs() < 1e-6, "{total}");
    }

    #[test]
    fn a_density_on_a_bounded_interval_is_integrated() {
        let beta = density_law(
            SupportDomain::interval(0.0, 1.0),
            SupportDomain::interval(0.0, 1.0),
            false,
            false,
        );
        assert_library_run(&verify(&beta, density(beta_like_log, 1.0)).unwrap());

        let scaled = refusal_of(&beta, density(beta_like_log, 1.1));
        failed_probe(&scaled, VerificationProbeKind::Normalization);
        let total: f64 = scaled.supplied.unwrap().parse().unwrap();
        assert!((total - 1.1).abs() < 1e-6, "{total}");

        // A density that is not a polynomial needs the adaptive refinement.
        let exponential = density_law(
            SupportDomain::interval(0.0, 1.0),
            SupportDomain::interval(0.0, 2.0),
            false,
            false,
        );
        assert_library_run(&verify(&exponential, density(truncated_exponential_log, 1.0)).unwrap());
        failed_probe(
            &refusal_of(&exponential, density(truncated_exponential_log, 0.8)),
            VerificationProbeKind::Normalization,
        );
    }

    #[test]
    fn an_unbounded_density_is_held_to_the_fraction_of_draws_in_the_probe_range() {
        let declared = density_law(SupportDomain::Real, SupportDomain::Real, false, true);
        let wide = || plan().with_probe_range(-6.0, 6.0);
        let run = |scale: f64, plan: &ProbePlan| {
            let executor =
                Density { log: standard_normal_log, scale, draw: Some(standard_normal_draw) };
            verify_provider_law(&declared, Arc::new(executor), plan, &ctx())
        };
        assert_library_run(&run(1.0, &wide()).unwrap());
        // A range that holds only part of the mass still agrees with the draws in it.
        assert_library_run(&run(1.0, &plan().with_probe_range(-1.0, 1.0)).unwrap());

        let refusal = run(1.1, &wide()).unwrap_err();
        failed_probe(&refusal, VerificationProbeKind::Normalization);
        let mass: f64 = refusal.supplied.unwrap().parse().unwrap();
        assert!((mass - 1.1).abs() < 1e-3, "{mass}");

        // A mass inside the range that the draws do not reproduce is refused too.
        let thin = run(1.3, &plan().with_probe_range(-1.0, 1.0)).unwrap_err();
        failed_probe(&thin, VerificationProbeKind::Normalization);
    }

    #[test]
    fn an_unbounded_density_with_no_second_operation_names_the_declaration_that_would_verify_it() {
        let declared = density_law(SupportDomain::Real, SupportDomain::Real, false, false);
        let executor = Arc::new(density(standard_normal_log, 1.0));
        let refusal =
            verify_provider_law(&declared, executor, &plan(), &ctx()).expect_err("refused");
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::external_object_verification::MISSING_PROBE
        );
        assert_eq!(refusal.offending.as_deref(), Some("normalization"));
        assert!(refusal.remedy.unwrap().contains("declare a sample operation"));
    }

    #[test]
    fn the_work_limit_bounds_a_total_mass_computation() {
        let poisson =
            density_law(SupportDomain::interval(0.0, 3.0), SupportDomain::NonNegative, true, false);
        let tight = ctx().with_composition_work_limit(50);
        let refusal =
            verify_provider_law(&poisson, Arc::new(density(poisson_log, 1.0)), &plan(), &tight)
                .unwrap_err();
        assert_eq!(refusal.code, antecedent_core::reason_code!("execution_resource_limit"));
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::mechanism_composition::PROVIDER_LAW_RESOURCE_REFUSED
        );
    }

    /// The identity of the program one verification lowers to.
    fn program_identity(
        declaration: &ProviderLawDeclaration,
        plan: &ProbePlan,
        form: Option<&ProviderClosedForm>,
    ) -> antecedent_core::SemanticDigest {
        crate::analysis::supplied_terminal::lower_family(
            ProgramCell::ProviderLawVerification,
            VERIFICATION_EVALUATOR,
            verification_question(declaration, plan, form),
        )
        .expect("the verification program declares its operators")
        .identity()
    }

    #[test]
    fn the_verification_program_follows_the_declaration_the_form_and_the_plan() {
        let declaration = normal_law(DisturbanceCoupling::RankPreserving);
        let base = program_identity(&declaration, &plan(), None);
        assert_eq!(base, program_identity(&declaration, &plan(), None), "stable across runs");

        // Every number of the plan is a declared input.
        for other in [
            ProbePlan::new(5, 2048, 18).with_probe_range(-2.0, 2.0),
            ProbePlan::new(6, 2048, 17).with_probe_range(-2.0, 2.0),
            ProbePlan::new(5, 2049, 17).with_probe_range(-2.0, 2.0),
            plan().with_levels(10),
            plan().with_corners(7),
            plan().with_standard_errors(4.0),
            plan().with_tolerance(1e-8),
            plan().with_probe_range(-2.0, 3.0),
        ] {
            assert_ne!(base, program_identity(&declaration, &other, None), "{other:?}");
        }

        // The declaration and the presented closed form are declared inputs too.
        let mut other_declaration = declaration.clone();
        other_declaration.contract.identity.version_id = "v2".into();
        assert_ne!(base, program_identity(&other_declaration, &plan(), None));
        let form = linear_form(1.0);
        let mut with_digest = declaration.clone();
        with_digest.closed_form_digest = Some(closed_form_digest(&form));
        assert_ne!(base, program_identity(&with_digest, &plan(), Some(&form)));
        let other_form = linear_form(2.0);
        assert_ne!(
            program_identity(&with_digest, &plan(), Some(&form)),
            program_identity(&with_digest, &plan(), Some(&other_form))
        );
    }

    #[test]
    fn a_verification_through_the_compiler_returns_the_law_it_verified() {
        // The published verification is the kernel's verification under the program's scope: the
        // same declaration and plan give the same receipt digest.
        let declaration = normal_law(DisturbanceCoupling::RankPreserving);
        let first = verify(&declaration, normal()).unwrap();
        let second = verify(&declaration, normal()).unwrap();
        assert_eq!(first.receipt_digest(), second.receipt_digest());
        assert_library_run(&first);
        let again = first.reverify(&declaration, Arc::new(normal()), &plan(), &ctx()).unwrap();
        assert_eq!(again.receipt_digest(), first.receipt_digest());
    }
}
