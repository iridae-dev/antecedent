//! A conditional law supplied by a provider, run as a mechanism of a compiled model.
//!
//! The provider implements [`LawExecutor`], which answers the operations its declaration
//! lists. [`ProviderLawMechanism`] wraps an executor and a [`LawDescription`] as a
//! [`DynamicMechanism`], so sampling, abduction, noise replay and attribution run it like any
//! other mechanism.
//!
//! # One meaning of the disturbance
//!
//! The declared [`LawCoupling`] fixes what the noise column of the node is, and no coupling is
//! inferred from the operations the law happens to supply.
//!
//! * [`LawCoupling::RankPreserving`]: the noise is the rank `u` in `(0, 1)`. Forward the value
//!   is `Q(u | parents)`. For a law with no atoms, abduction is `u = F(y | parents)`, clamped
//!   as a categorical node clamps, and the quantile at that rank must reproduce `y` within the
//!   declared tolerance (so a rank of exactly `0` or `1` either round-trips or is a numerical
//!   failure). For a finite-support law (binary, or categorical with levels coded by sorted
//!   index) or a law with declared atoms, the rank of an observed value is an interval
//!   `(F(y-), F(y)]` and abduction draws uniformly inside it: a posterior draw.
//! * [`LawCoupling::AdditiveResidual`]: the noise is the residual `e`. Forward the value is
//!   `m(parents) + e`, abduction is `e = y - m(parents)`, and the noise column is drawn as
//!   `sample(reference, seed) - m(reference)` at the declared residual reference point. The
//!   output support must be the whole real line.
//! * [`LawCoupling::None`]: the noise is an opaque unit-uniform carrier of the seed, and the
//!   value is `sample(parents, seed)`. Forward sampling and replay of the same noise work;
//!   abduction is a typed refusal.
//!
//! Every operation used is first checked against the declared set, and parent values,
//! produced values and observed values are checked against the declared regions.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::CausalRng;

use crate::batch::{MechanismWorkspace, ParentBatch};
use crate::compile::{DynamicMechanism, DynamicNoiseMeaning};
use crate::error::{DeclaredRegionKind, ModelError};
use crate::mechanism::{NoiseInferenceMode, categorical_noise, draw_within_bin};

/// Rows per block when the noise column of an additive law is drawn. A block size, not a
/// limit: any number of rows is drawn block by block.
const NOISE_BLOCK_ROWS: usize = 4096;

/// A failure reported by a provider's [`LawExecutor`].
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct ProviderFailure {
    message: String,
}

impl ProviderFailure {
    /// A failure with a message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }

    /// The message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for ProviderFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ProviderFailure {}

fn not_implemented(operation: &str) -> ProviderFailure {
    ProviderFailure::new(format!("the executor does not implement `{operation}`"))
}

/// The operations a provider answers for one conditional law.
///
/// Every method defaults to a failure: an executor implements the operations its declaration
/// lists. The declaration decides which operations a request may use, and a method the
/// declaration does not list is never called.
///
/// `parents` holds one column per declared parent, in the declaration's parent order, every
/// column as long as `output`. Row `i` of every argument and of `output` belongs to the same
/// unit.
pub trait LawExecutor: Send + Sync {
    /// The conditional mean given the parents.
    ///
    /// # Errors
    /// The provider could not evaluate the operation.
    fn mean(&self, _parents: &[&[f64]], _output: &mut [f64]) -> Result<(), ProviderFailure> {
        Err(not_implemented("mean"))
    }

    /// One draw per row given the parents. `seeds` holds one word per row; a draw is a
    /// function of its parents and its seed.
    ///
    /// A word is a full-entropy 64-bit word: across rows the words behave as independent
    /// uniform draws from all of `u64`, so an executor may read one as a uniform with the
    /// top 53 bits (`((word >> 11) + 0.5) / 2^53`) or use it as the seed of its own
    /// generator. The words are not the bit pattern of a double. The same word and parents
    /// give the same draw. The probe supplies words from a seeded stream; a compiled model
    /// supplies, for a row, a fixed bijective mix of that row's noise value, so the same
    /// noise always carries the same word.
    ///
    /// # Errors
    /// The provider could not evaluate the operation.
    fn sample(
        &self,
        _parents: &[&[f64]],
        _seeds: &[u64],
        _output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        Err(not_implemented("sample"))
    }

    /// The conditional cumulative distribution function `F(value | parents)`.
    ///
    /// # Errors
    /// The provider could not evaluate the operation.
    fn cdf(
        &self,
        _parents: &[&[f64]],
        _values: &[f64],
        _output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        Err(not_implemented("cdf"))
    }

    /// The conditional quantile function `Q(probability | parents)`.
    ///
    /// # Errors
    /// The provider could not evaluate the operation.
    fn quantile(
        &self,
        _parents: &[&[f64]],
        _probabilities: &[f64],
        _output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        Err(not_implemented("quantile"))
    }

    /// The log probability (a finite-support law or an atom) or log density (the continuous
    /// part) of `value` given the parents.
    ///
    /// # Errors
    /// The provider could not evaluate the operation.
    fn log_probability(
        &self,
        _parents: &[&[f64]],
        _values: &[f64],
        _output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        Err(not_implemented("log_probability"))
    }
}

/// The values a parent takes, or the law produces. Categorical levels are coded `0, 1, ...`
/// by their sorted index.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub enum LawDomain {
    /// Any finite real.
    Real,
    /// A real that is zero or positive.
    NonNegative,
    /// Zero or one.
    Binary,
    /// A closed interval.
    Interval {
        /// Lower bound.
        lower: f64,
        /// Upper bound.
        upper: f64,
    },
    /// The integer codes `0..levels`.
    Categorical {
        /// Number of levels.
        levels: usize,
    },
    /// The integers, optionally bounded: a count law is the integers from zero. The support is
    /// discrete without being a finite set of levels.
    Integer {
        /// Smallest value, when the support is bounded below.
        lower: Option<f64>,
        /// Largest value, when the support is bounded above.
        upper: Option<f64>,
    },
}

impl LawDomain {
    fn contains(&self, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        match self {
            Self::Real => true,
            Self::NonNegative => value >= 0.0,
            Self::Binary => matches!(value, 0.0 | 1.0),
            Self::Interval { lower, upper } => value >= *lower && value <= *upper,
            #[allow(clippy::cast_precision_loss, reason = "a level count is far below 2^53")]
            Self::Categorical { levels } => {
                value.fract() == 0.0 && value >= 0.0 && value < *levels as f64
            }
            Self::Integer { lower, upper } => {
                value.fract() == 0.0
                    && lower.is_none_or(|l| value >= l)
                    && upper.is_none_or(|u| value <= u)
            }
        }
    }

    /// Whether the support is discrete: finite levels, or integers. The rank of an observed value of such a law is an interval, not a point.
    fn is_discrete(&self) -> bool {
        matches!(self, Self::Binary | Self::Categorical { .. } | Self::Integer { .. })
    }

    /// Whether `value` has a predecessor on the support, whose cumulative probability bounds
    /// the rank interval of `value` from below. Meaningful for a discrete support.
    fn has_predecessor(&self, value: f64) -> bool {
        match self {
            Self::Integer { lower, .. } => lower.is_none_or(|l| value - 1.0 >= l),
            _ => value >= 1.0,
        }
    }
}

/// How the disturbance of a law is shared between the factual world and a counterfactual one.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LawCoupling {
    /// No coupling is declared; abduction is refused.
    None,
    /// The disturbance is the residual about the conditional mean.
    AdditiveResidual,
    /// The disturbance is the rank of the value within its conditional law.
    RankPreserving,
}

/// Which operations the declaration lists.
#[doc(hidden)]
#[allow(clippy::struct_excessive_bools, reason = "one flag per declared operation")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LawOperations {
    /// Conditional mean.
    pub mean: bool,
    /// Seeded draws.
    pub sample: bool,
    /// Cumulative distribution function.
    pub cdf: bool,
    /// Quantile function.
    pub quantile: bool,
    /// Log probability or log density.
    pub log_probability: bool,
}

#[derive(Clone, Copy, Debug)]
enum Operation {
    Mean,
    Sample,
    Cdf,
    Quantile,
    LogProbability,
}

impl Operation {
    const fn name(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Sample => "sample",
            Self::Cdf => "cdf",
            Self::Quantile => "quantile",
            Self::LogProbability => "log_probability",
        }
    }

    const fn declared(self, operations: LawOperations) -> bool {
        match self {
            Self::Mean => operations.mean,
            Self::Sample => operations.sample,
            Self::Cdf => operations.cdf,
            Self::Quantile => operations.quantile,
            Self::LogProbability => operations.log_probability,
        }
    }
}

/// Everything the model needs to know about a declared law.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub struct LawDescription {
    /// Name used in errors.
    pub name: String,
    /// Operations the declaration lists.
    pub operations: LawOperations,
    /// Domain of each parent, in the declaration's parent order.
    pub parent_domains: Vec<LawDomain>,
    /// Support of the produced value.
    pub output: LawDomain,
    /// Declared atoms of an otherwise continuous law, empty when there are none.
    pub atoms: Vec<f64>,
    /// How the disturbance couples across worlds.
    pub coupling: LawCoupling,
    /// Parent values at which the residual of an additive law is drawn; present exactly for
    /// [`LawCoupling::AdditiveResidual`].
    pub residual_reference: Option<Vec<f64>>,
    /// Absolute tolerance within which the quantile at an abduced rank must reproduce the
    /// observed value.
    pub round_trip_tolerance: f64,
}

impl LawDescription {
    fn validate(&self) -> Result<(), ModelError> {
        let bad = |message: String| Err(ModelError::Unsupported { message });
        let name = &self.name;
        if !(self.round_trip_tolerance.is_finite() && self.round_trip_tolerance > 0.0) {
            return bad(format!(
                "provider law `{name}` needs a positive finite round-trip tolerance"
            ));
        }
        let domain_bad = |domain: &LawDomain| match domain {
            LawDomain::Interval { lower, upper } => {
                !(lower.is_finite() && upper.is_finite() && lower <= upper)
            }
            LawDomain::Categorical { levels } => *levels == 0,
            LawDomain::Integer { lower, upper } => {
                lower.is_some_and(|l| !l.is_finite() || l.fract() != 0.0)
                    || upper.is_some_and(|u| !u.is_finite() || u.fract() != 0.0)
                    || matches!((lower, upper), (Some(l), Some(u)) if l > u)
            }
            _ => false,
        };
        if self.parent_domains.iter().chain([&self.output]).any(domain_bad) {
            return bad(format!("provider law `{name}` declares a malformed domain"));
        }
        match (&self.coupling, &self.residual_reference) {
            (LawCoupling::AdditiveResidual, Some(reference)) => {
                if reference.len() != self.parent_domains.len() {
                    return Err(ModelError::Shape {
                        message: format!(
                            "provider law `{name}`: the residual reference has {} values for {} \
                             parents",
                            reference.len(),
                            self.parent_domains.len()
                        ),
                    });
                }
                if reference.iter().zip(&self.parent_domains).any(|(v, d)| !d.contains(*v)) {
                    return bad(format!(
                        "provider law `{name}`: the residual reference lies outside a parent \
                         domain"
                    ));
                }
                if self.output != LawDomain::Real {
                    return bad(format!(
                        "provider law `{name}`: an additive residual needs an output support \
                         that is the whole real line"
                    ));
                }
            }
            (LawCoupling::AdditiveResidual, None) => {
                return bad(format!(
                    "provider law `{name}`: an additive residual needs a reference"
                ));
            }
            (_, Some(_)) => {
                return bad(format!(
                    "provider law `{name}`: a residual reference is declared without an additive \
                     coupling"
                ));
            }
            (_, None) => {}
        }
        if !self.atoms.is_empty()
            && (self.output.is_discrete()
                || self.coupling == LawCoupling::AdditiveResidual
                || self.atoms.iter().any(|a| !self.output.contains(*a)))
        {
            return bad(format!(
                "provider law `{name}`: atoms are declared on a support or coupling that admits \
                 none, or outside the support"
            ));
        }
        Ok(())
    }
}

/// A [`LawExecutor`] run as a [`DynamicMechanism`] under a declared [`LawDescription`].
#[doc(hidden)]
pub struct ProviderLawMechanism {
    spec: LawDescription,
    executor: Arc<dyn LawExecutor>,
}

impl ProviderLawMechanism {
    /// Wrap an executor under its declaration.
    ///
    /// # Errors
    /// The description is incoherent: a malformed domain, a residual reference of the wrong
    /// length or outside a parent domain, an additive coupling on a bounded output or without
    /// a reference, atoms where none are admitted, or a tolerance that is not positive.
    pub fn new(spec: LawDescription, executor: Arc<dyn LawExecutor>) -> Result<Self, ModelError> {
        spec.validate()?;
        Ok(Self { spec, executor })
    }

    fn mode(&self) -> NoiseInferenceMode {
        let ranked = self.spec.coupling == LawCoupling::RankPreserving;
        if ranked && (self.spec.output.is_discrete() || !self.spec.atoms.is_empty()) {
            NoiseInferenceMode::Posterior
        } else {
            NoiseInferenceMode::Invertible
        }
    }

    fn require(&self, operation: Operation) -> Result<(), ModelError> {
        if operation.declared(self.spec.operations) {
            Ok(())
        } else {
            Err(ModelError::OperationNotDeclared {
                mechanism: self.spec.name.clone(),
                operation: operation.name().to_owned(),
            })
        }
    }

    fn call(
        &self,
        operation: Operation,
        result: Result<(), ProviderFailure>,
    ) -> Result<(), ModelError> {
        result.map_err(|failure| ModelError::ProviderLawFailed {
            mechanism: self.spec.name.clone(),
            operation: operation.name().to_owned(),
            invalid_output: false,
            message: failure.message,
        })
    }

    fn invalid_output(&self, operation: Operation, message: String) -> ModelError {
        ModelError::ProviderLawFailed {
            mechanism: self.spec.name.clone(),
            operation: operation.name().to_owned(),
            invalid_output: true,
            message,
        }
    }

    fn violated(&self, kind: DeclaredRegionKind, value: f64) -> ModelError {
        ModelError::DeclaredRegionViolated {
            mechanism: self.spec.name.clone(),
            kind,
            value: value.to_string(),
        }
    }

    /// Parent columns, checked against the declared parent domains.
    fn parent_columns<'a>(&self, parents: ParentBatch<'a>) -> Result<Vec<&'a [f64]>, ModelError> {
        if parents.n_parents != self.spec.parent_domains.len() {
            return Err(ModelError::Shape {
                message: format!(
                    "provider law `{}` declares {} parents but the batch has {}",
                    self.spec.name,
                    self.spec.parent_domains.len(),
                    parents.n_parents
                ),
            });
        }
        let columns = parents.columns()?;
        for (column, domain) in columns.iter().zip(&self.spec.parent_domains) {
            if let Some(&bad) = column.iter().find(|v| !domain.contains(**v)) {
                return Err(self.violated(DeclaredRegionKind::ParentDomain, bad));
            }
        }
        Ok(columns)
    }

    fn check_in_output(&self, values: &[f64], kind: DeclaredRegionKind) -> Result<(), ModelError> {
        match values.iter().find(|v| !self.spec.output.contains(**v)) {
            Some(&bad) => Err(self.violated(kind, bad)),
            None => Ok(()),
        }
    }

    fn check_probabilities(&self, operation: Operation, values: &[f64]) -> Result<(), ModelError> {
        match values.iter().find(|p| !(p.is_finite() && **p >= 0.0 && **p <= 1.0)) {
            Some(bad) => Err(self.invalid_output(
                operation,
                format!("returned {bad}, which is not a probability in [0, 1]"),
            )),
            None => Ok(()),
        }
    }

    fn check_finite(&self, operation: Operation, values: &[f64]) -> Result<(), ModelError> {
        match values.iter().find(|v| !v.is_finite()) {
            Some(bad) => Err(self.invalid_output(operation, format!("returned {bad}"))),
            None => Ok(()),
        }
    }

    /// The additive noise column: `sample(reference, seed) - m(reference)`.
    fn residual_noise(
        &self,
        n_rows: usize,
        rng: &mut CausalRng,
        output: &mut [f64],
    ) -> Result<(), ModelError> {
        self.require(Operation::Mean)?;
        self.require(Operation::Sample)?;
        let reference =
            self.spec.residual_reference.as_deref().ok_or_else(|| ModelError::Shape {
                message: format!(
                    "provider law `{}` is additive but declares no residual reference",
                    self.spec.name
                ),
            })?;
        if n_rows == 0 {
            return Ok(());
        }
        let block = n_rows.min(NOISE_BLOCK_ROWS);
        let columns: Vec<Vec<f64>> = reference.iter().map(|&v| vec![v; block]).collect();
        let one_row: Vec<&[f64]> = columns.iter().map(|c| &c[..1]).collect();
        let mut mean = [0.0];
        self.call(Operation::Mean, self.executor.mean(&one_row, &mut mean))?;
        self.check_finite(Operation::Mean, &mean)?;
        let mut seeds = vec![0_u64; block];
        for chunk in output[..n_rows].chunks_mut(block) {
            let len = chunk.len();
            for seed in &mut seeds[..len] {
                *seed = rng.next_u64();
            }
            let rows: Vec<&[f64]> = columns.iter().map(|c| &c[..len]).collect();
            self.call(Operation::Sample, self.executor.sample(&rows, &seeds[..len], chunk))?;
            self.check_in_output(chunk, DeclaredRegionKind::OutputSupport)?;
            for value in chunk.iter_mut() {
                *value -= mean[0];
            }
        }
        Ok(())
    }

    fn abduct(
        &self,
        value: &[f64],
        parents: ParentBatch<'_>,
        output: &mut [f64],
        rng: &mut CausalRng,
    ) -> Result<NoiseInferenceMode, ModelError> {
        let n = parents.n_rows;
        if value.len() < n || output.len() < n {
            return Err(ModelError::Shape {
                message: "provider law abduction buffers too short".into(),
            });
        }
        match self.spec.coupling {
            LawCoupling::None => Err(ModelError::CounterfactualCouplingUnavailable {
                mechanism: self.spec.name.clone(),
                coupling: "none".into(),
                missing_operation: None,
            }),
            LawCoupling::AdditiveResidual => {
                self.require(Operation::Mean)?;
                let columns = self.parent_columns(parents)?;
                self.check_in_output(&value[..n], DeclaredRegionKind::ObservedSupport)?;
                let out = &mut output[..n];
                self.call(Operation::Mean, self.executor.mean(&columns, out))?;
                self.check_finite(Operation::Mean, out)?;
                for (slot, &observed) in out.iter_mut().zip(value) {
                    *slot = observed - *slot;
                }
                Ok(NoiseInferenceMode::Invertible)
            }
            LawCoupling::RankPreserving => {
                self.abduct_rank(&value[..n], parents, &mut output[..n], rng)
            }
        }
    }

    #[allow(
        clippy::needless_range_loop,
        reason = "index-based loops over parallel buffers; the subscript also names the row"
    )]
    fn abduct_rank(
        &self,
        value: &[f64],
        parents: ParentBatch<'_>,
        out: &mut [f64],
        rng: &mut CausalRng,
    ) -> Result<NoiseInferenceMode, ModelError> {
        self.require(Operation::Cdf)?;
        self.require(Operation::Quantile)?;
        if !self.spec.atoms.is_empty() {
            self.require(Operation::LogProbability)?;
        }
        let columns = self.parent_columns(parents)?;
        self.check_in_output(value, DeclaredRegionKind::ObservedSupport)?;
        let n = value.len();
        let mut scratch = vec![0.0; n];
        if self.spec.output.is_discrete() {
            // The rank of a value `k` is the interval (F(k - 1), F(k)]; the first value of the
            // support has no predecessor and its interval starts at zero, so the law is never
            // asked about a point outside its support.
            for (shifted, &y) in out.iter_mut().zip(value) {
                *shifted = if self.spec.output.has_predecessor(y) { y - 1.0 } else { y };
            }
            self.call(Operation::Cdf, self.executor.cdf(&columns, out, &mut scratch))?;
            self.check_probabilities(Operation::Cdf, &scratch)?;
            self.call(Operation::Cdf, self.executor.cdf(&columns, value, out))?;
            self.check_probabilities(Operation::Cdf, out)?;
            for r in 0..n {
                let lo = if self.spec.output.has_predecessor(value[r]) { scratch[r] } else { 0.0 };
                out[r] = self.draw_in_rank_interval(value[r], lo, out[r], rng)?;
            }
        } else {
            self.call(Operation::Cdf, self.executor.cdf(&columns, value, out))?;
            self.check_probabilities(Operation::Cdf, out)?;
            let has_atom = value.iter().any(|y| self.spec.atoms.contains(y));
            if has_atom {
                self.call(
                    Operation::LogProbability,
                    self.executor.log_probability(&columns, value, &mut scratch),
                )?;
            }
            for r in 0..n {
                let hi = out[r];
                out[r] = if self.spec.atoms.contains(&value[r]) {
                    let mass = scratch[r].exp();
                    if !mass.is_finite() {
                        return Err(self.invalid_output(
                            Operation::LogProbability,
                            format!("returned {} at the atom {}", scratch[r], value[r]),
                        ));
                    }
                    self.draw_in_rank_interval(value[r], (hi - mass).max(0.0), hi, rng)?
                } else {
                    hi.clamp(f64::EPSILON, 1.0 - f64::EPSILON)
                };
            }
        }
        // The abduced rank must replay to the observed value.
        self.call(Operation::Quantile, self.executor.quantile(&columns, out, &mut scratch))?;
        for r in 0..n {
            let reproduced = (scratch[r] - value[r]).abs() <= self.spec.round_trip_tolerance;
            if !reproduced {
                return Err(ModelError::Numerical {
                    message: format!(
                        "provider law `{}`: the rank {} abduced for the observed value {} \
                         replays to {}, outside the round-trip tolerance {}",
                        self.spec.name,
                        out[r],
                        value[r],
                        scratch[r],
                        self.spec.round_trip_tolerance
                    ),
                });
            }
        }
        Ok(self.mode())
    }

    fn draw_in_rank_interval(
        &self,
        observed: f64,
        lo: f64,
        hi: f64,
        rng: &mut CausalRng,
    ) -> Result<f64, ModelError> {
        if lo > hi {
            return Err(self.invalid_output(
                Operation::Cdf,
                format!("is not nondecreasing around the value {observed}"),
            ));
        }
        draw_within_bin(lo, hi, rng, |u| u > lo && u <= hi).ok_or_else(|| ModelError::Numerical {
            message: format!(
                "provider law `{}`: the observed value {observed} has probability {:e}, below \
                 the resolution of a uniform draw; its noise cannot be abduced faithfully",
                self.spec.name,
                hi - lo
            ),
        })
    }
}

impl DynamicMechanism for ProviderLawMechanism {
    fn sample_noise_column(
        &self,
        n_rows: usize,
        rng: &mut CausalRng,
        output: &mut [f64],
    ) -> Result<(), ModelError> {
        if output.len() < n_rows {
            return Err(ModelError::Shape { message: "noise output too short".into() });
        }
        if self.spec.coupling == LawCoupling::AdditiveResidual {
            return self.residual_noise(n_rows, rng, output);
        }
        for slot in &mut output[..n_rows] {
            *slot = rng.next_f64().clamp(f64::EPSILON, 1.0 - f64::EPSILON);
        }
        Ok(())
    }

    fn evaluate_column(
        &self,
        parents: ParentBatch<'_>,
        noise: &[f64],
        output: &mut [f64],
        _workspace: &mut MechanismWorkspace,
    ) -> Result<(), ModelError> {
        let n = parents.n_rows;
        if output.len() < n || noise.len() < n {
            return Err(ModelError::Shape { message: "evaluate buffers too short".into() });
        }
        let columns = self.parent_columns(parents)?;
        let (noise, out) = (&noise[..n], &mut output[..n]);
        match self.spec.coupling {
            LawCoupling::RankPreserving => {
                self.require(Operation::Quantile)?;
                noise.iter().try_for_each(|&u| categorical_noise(u).map(|_| ()))?;
                self.call(Operation::Quantile, self.executor.quantile(&columns, noise, out))?;
            }
            LawCoupling::AdditiveResidual => {
                self.require(Operation::Mean)?;
                if let Some(bad) = noise.iter().find(|e| !e.is_finite()) {
                    return Err(ModelError::Numerical {
                        message: format!("additive residual noise must be finite, got {bad}"),
                    });
                }
                self.call(Operation::Mean, self.executor.mean(&columns, out))?;
                self.check_finite(Operation::Mean, out)?;
                for (slot, &e) in out.iter_mut().zip(noise) {
                    *slot += e;
                }
            }
            LawCoupling::None => {
                self.require(Operation::Sample)?;
                noise.iter().try_for_each(|&u| categorical_noise(u).map(|_| ()))?;
                // The same noise carries the same word, so a replay and every arm that shares
                // the row reproduce the draw. The bit pattern of a uniform in [0, 1) shares its
                // sign and exponent bits across rows, so the word is the bijective mix of the
                // pattern, which is full-entropy.
                let seeds: Vec<u64> =
                    noise.iter().map(|u| crate::nonlinear_sde::splitmix_mix(u.to_bits())).collect();
                self.call(Operation::Sample, self.executor.sample(&columns, &seeds, out))?;
            }
        }
        self.check_in_output(out, DeclaredRegionKind::OutputSupport)
    }

    fn infer_noise_column(
        &self,
        value: &[f64],
        parents: ParentBatch<'_>,
        output: &mut [f64],
    ) -> Result<(), ModelError> {
        if self.mode() == NoiseInferenceMode::Posterior {
            return Err(ModelError::Unsupported {
                message: format!(
                    "the noise of provider law `{}` is a posterior draw and needs a random \
                     stream to abduce",
                    self.spec.name
                ),
            });
        }
        // An invertible abduction draws nothing, so the stream is never read.
        self.abduct(value, parents, output, &mut CausalRng::from_seed(0)).map(|_| ())
    }

    fn infer_noise_column_rng(
        &self,
        value: &[f64],
        parents: ParentBatch<'_>,
        output: &mut [f64],
        rng: &mut CausalRng,
    ) -> Result<NoiseInferenceMode, ModelError> {
        self.abduct(value, parents, output, rng)
    }

    fn noise_inference_mode(&self) -> NoiseInferenceMode {
        self.mode()
    }

    fn noise_meaning(&self) -> DynamicNoiseMeaning {
        match self.spec.coupling {
            LawCoupling::AdditiveResidual => DynamicNoiseMeaning::Residual,
            LawCoupling::None | LawCoupling::RankPreserving => DynamicNoiseMeaning::UnitUniform,
        }
    }

    fn log_prob_column(
        &self,
        values: &[f64],
        parents: ParentBatch<'_>,
        output: &mut [f64],
    ) -> Result<(), ModelError> {
        let n = parents.n_rows;
        if values.len() < n || output.len() < n {
            return Err(ModelError::Shape { message: "dynamic log_prob buffers too short".into() });
        }
        self.require(Operation::LogProbability)?;
        let columns = self.parent_columns(parents)?;
        self.check_in_output(&values[..n], DeclaredRegionKind::ObservedSupport)?;
        let out = &mut output[..n];
        self.call(
            Operation::LogProbability,
            self.executor.log_probability(&columns, &values[..n], out),
        )?;
        match out.iter().find(|v| v.is_nan()) {
            Some(_) => Err(self.invalid_output(Operation::LogProbability, "returned NaN".into())),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "stand-in laws index levels by their code"
)]
pub(crate) mod test_support {
    //! Stand-in laws with closed forms, shared by the model's engine tests.

    use super::*;
    use crate::compile::MechanismSlot;

    /// Seed word to a uniform in (0, 1).
    #[allow(clippy::cast_precision_loss, reason = "53-bit mantissa extraction")]
    fn unit(seed: u64) -> f64 {
        ((seed >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    /// `Y | x ~ Logistic(location = x, scale = 1 + x)`: heteroscedastic, so the rank and the
    /// residual of a value move differently with `x`.
    pub(crate) struct Logistic;

    impl LawExecutor for Logistic {
        fn mean(&self, parents: &[&[f64]], output: &mut [f64]) -> Result<(), ProviderFailure> {
            output.copy_from_slice(parents[0]);
            Ok(())
        }
        fn sample(
            &self,
            parents: &[&[f64]],
            seeds: &[u64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &seed) in output.iter_mut().zip(parents[0]).zip(seeds) {
                let u = unit(seed);
                *slot = x + (1.0 + x) * (u / (1.0 - u)).ln();
            }
            Ok(())
        }
        fn cdf(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &y) in output.iter_mut().zip(parents[0]).zip(values) {
                *slot = 1.0 / (1.0 + (-(y - x) / (1.0 + x)).exp());
            }
            Ok(())
        }
        fn quantile(
            &self,
            parents: &[&[f64]],
            probabilities: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &u) in output.iter_mut().zip(parents[0]).zip(probabilities) {
                *slot = x + (1.0 + x) * (u / (1.0 - u)).ln();
            }
            Ok(())
        }
        fn log_probability(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &y) in output.iter_mut().zip(parents[0]).zip(values) {
                let scale = 1.0 + x;
                let z = (y - x) / scale;
                *slot = -z - 2.0 * (-z).exp().ln_1p() - scale.ln();
            }
            Ok(())
        }
    }

    /// `Y | x ~ Uniform(0, 1 + x)`.
    pub(crate) struct Uniform;

    impl LawExecutor for Uniform {
        fn cdf(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &y) in output.iter_mut().zip(parents[0]).zip(values) {
                *slot = (y / (1.0 + x)).clamp(0.0, 1.0);
            }
            Ok(())
        }
        fn quantile(
            &self,
            parents: &[&[f64]],
            probabilities: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &u) in output.iter_mut().zip(parents[0]).zip(probabilities) {
                *slot = u * (1.0 + x);
            }
            Ok(())
        }
    }

    /// A three-level law, `P(Y = k | x) = [0.5 - 0.1x, 0.3, 0.2 + 0.1x]`, on `x` in `[0, 2]`.
    pub(crate) struct ThreeLevels;

    impl ThreeLevels {
        fn cumulative(x: f64) -> [f64; 3] {
            [0.5 - 0.1 * x, 0.8 - 0.1 * x, 1.0]
        }
    }

    impl LawExecutor for ThreeLevels {
        fn cdf(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &y) in output.iter_mut().zip(parents[0]).zip(values) {
                *slot = Self::cumulative(x)[y as usize];
            }
            Ok(())
        }
        fn quantile(
            &self,
            parents: &[&[f64]],
            probabilities: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &u) in output.iter_mut().zip(parents[0]).zip(probabilities) {
                let cumulative = Self::cumulative(x);
                *slot = cumulative.iter().position(|&c| c >= u).unwrap_or(2) as f64;
            }
            Ok(())
        }
    }

    /// `Y | x ~ Poisson(1 + x)`, on the integers from zero.
    pub(crate) struct Poisson;

    impl Poisson {
        fn cumulative(rate: f64, k: f64) -> f64 {
            if k < 0.0 {
                return 0.0;
            }
            let mut term = (-rate).exp();
            let mut total = term;
            let mut j = 1.0;
            while j <= k {
                term *= rate / j;
                total += term;
                j += 1.0;
            }
            total.min(1.0)
        }
    }

    impl LawExecutor for Poisson {
        fn cdf(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &y) in output.iter_mut().zip(parents[0]).zip(values) {
                *slot = Self::cumulative(1.0 + x, y);
            }
            Ok(())
        }
        fn quantile(
            &self,
            parents: &[&[f64]],
            probabilities: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &u) in output.iter_mut().zip(parents[0]).zip(probabilities) {
                let mut k = 0.0;
                while Self::cumulative(1.0 + x, k) < u {
                    k += 1.0;
                }
                *slot = k;
            }
            Ok(())
        }
    }

    /// With probability 0.3 the value is the atom `0`; otherwise it is `Exponential(1 + x)`.
    pub(crate) struct AtomThenExponential;

    impl LawExecutor for AtomThenExponential {
        fn cdf(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &y) in output.iter_mut().zip(parents[0]).zip(values) {
                *slot = 0.3 + 0.7 * (1.0 - (-(1.0 + x) * y).exp());
            }
            Ok(())
        }
        fn quantile(
            &self,
            parents: &[&[f64]],
            probabilities: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &u) in output.iter_mut().zip(parents[0]).zip(probabilities) {
                *slot = if u <= 0.3 { 0.0 } else { -(1.0 - (u - 0.3) / 0.7).ln() / (1.0 + x) };
            }
            Ok(())
        }
        fn log_probability(
            &self,
            parents: &[&[f64]],
            values: &[f64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for ((slot, &x), &y) in output.iter_mut().zip(parents[0]).zip(values) {
                *slot =
                    if y == 0.0 { 0.3_f64.ln() } else { (0.7 * (1.0 + x)).ln() - (1.0 + x) * y };
            }
            Ok(())
        }
    }

    pub(crate) fn all_operations() -> LawOperations {
        LawOperations { mean: true, sample: true, cdf: true, quantile: true, log_probability: true }
    }

    pub(crate) fn description(
        coupling: LawCoupling,
        parent: LawDomain,
        output: LawDomain,
    ) -> LawDescription {
        LawDescription {
            name: "y".into(),
            operations: all_operations(),
            parent_domains: vec![parent],
            output,
            atoms: Vec::new(),
            residual_reference: (coupling == LawCoupling::AdditiveResidual).then(|| vec![0.0]),
            coupling,
            round_trip_tolerance: 1e-9,
        }
    }

    pub(crate) fn slot_of(
        spec: LawDescription,
        executor: impl LawExecutor + 'static,
    ) -> MechanismSlot {
        let mechanism = ProviderLawMechanism::new(spec, Arc::new(executor)).unwrap();
        MechanismSlot::Dynamic { id: Arc::from("y"), mechanism: Arc::new(mechanism) }
    }

    pub(crate) fn logistic_slot(coupling: LawCoupling) -> MechanismSlot {
        slot_of(description(coupling, LawDomain::NonNegative, LawDomain::Real), Logistic)
    }

    /// A dynamic mechanism that overrides nothing beyond the required methods:
    /// `y = 2 * parent + noise`.
    pub(crate) struct PlainAdditive;

    impl DynamicMechanism for PlainAdditive {
        fn sample_noise_column(
            &self,
            n_rows: usize,
            _rng: &mut CausalRng,
            output: &mut [f64],
        ) -> Result<(), ModelError> {
            output[..n_rows].fill(0.25);
            Ok(())
        }
        fn evaluate_column(
            &self,
            parents: ParentBatch<'_>,
            noise: &[f64],
            output: &mut [f64],
            _workspace: &mut MechanismWorkspace,
        ) -> Result<(), ModelError> {
            let column = parents.column(0)?;
            for r in 0..parents.n_rows {
                output[r] = 2.0 * column[r] + noise[r];
            }
            Ok(())
        }
    }

    pub(crate) fn plain_slot() -> MechanismSlot {
        MechanismSlot::Dynamic { id: Arc::from("plain"), mechanism: Arc::new(PlainAdditive) }
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, reason = "sample sizes are far below 2^53")]
#[allow(clippy::float_cmp, reason = "the reference constants and clamps are exact by construction")]
mod tests {
    use super::test_support::*;
    use super::*;
    use crate::compile::MechanismSlot;
    use crate::mechanism::{
        evaluate_column, infer_noise_column, infer_noise_column_rng, log_prob_column,
        noise_inference_mode_of, reference_noise, reference_noise_of, sample_noise_column,
    };

    fn batch(values: &[f64]) -> ParentBatch<'_> {
        ParentBatch { n_rows: values.len(), n_parents: 1, values }
    }

    fn evaluate(
        slot: &MechanismSlot,
        parents: &[f64],
        noise: &[f64],
    ) -> Result<Vec<f64>, ModelError> {
        let mut out = vec![0.0; parents.len()];
        let mut ws = MechanismWorkspace::default();
        evaluate_column(slot, batch(parents), noise, &mut out, &mut ws)?;
        Ok(out)
    }

    fn abduce(
        slot: &MechanismSlot,
        parents: &[f64],
        values: &[f64],
        seed: u64,
    ) -> Result<(Vec<f64>, NoiseInferenceMode), ModelError> {
        let mut noise = vec![0.0; parents.len()];
        let mut rng = CausalRng::from_seed(seed);
        let mode = infer_noise_column_rng(slot, values, batch(parents), &mut noise, &mut rng)?;
        Ok((noise, mode))
    }

    fn draw_noise(slot: &MechanismSlot, n: usize, seed: u64) -> Vec<f64> {
        let mut noise = vec![0.0; n];
        sample_noise_column(slot, n, &mut CausalRng::from_seed(seed), &mut noise).unwrap();
        noise
    }

    fn assert_close(a: &[f64], b: &[f64], tolerance: f64) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tolerance, "{a:?} vs {b:?}");
        }
    }

    /// Writes the word it is handed, read as a uniform by the top 53 bits, as the draw.
    struct WordAsUniform;

    impl LawExecutor for WordAsUniform {
        fn sample(
            &self,
            _parents: &[&[f64]],
            seeds: &[u64],
            output: &mut [f64],
        ) -> Result<(), ProviderFailure> {
            for (slot, &word) in output.iter_mut().zip(seeds) {
                *slot = ((word >> 11) as f64 + 0.5) / (1_u64 << 53) as f64;
            }
            Ok(())
        }
    }

    #[test]
    fn the_words_handed_to_an_uncoupled_law_are_uniform_and_follow_the_noise() {
        let spec = description(LawCoupling::None, LawDomain::NonNegative, LawDomain::Real);
        let slot = slot_of(spec, WordAsUniform);
        let n = 20_000;
        let x = vec![0.0; n];
        let noise = draw_noise(&slot, n, 11);
        let draws = evaluate(&slot, &x, &noise).unwrap();
        let mean = draws.iter().sum::<f64>() / n as f64;
        let variance = draws.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / n as f64;
        // Uniform(0, 1): mean 1/2 with standard error sqrt(1/12 / n); the variance of the
        // sample variance is (1/80 - 1/144) / n. Five standard errors each.
        let mean_band = 5.0 * (1.0 / 12.0 / n as f64).sqrt();
        let variance_band = 5.0 * ((1.0 / 80.0 - 1.0 / 144.0) / n as f64).sqrt();
        assert!((mean - 0.5).abs() < mean_band, "mean {mean}");
        assert!((variance - 1.0 / 12.0).abs() < variance_band, "variance {variance}");
        // The same noise carries the same word: a replay and a second arm reproduce the draw.
        let again = evaluate(&slot, &x, &noise).unwrap();
        assert_eq!(draws, again);
        let swapped: Vec<f64> = noise.iter().rev().copied().collect();
        let reversed = evaluate(&slot, &x, &swapped).unwrap();
        assert!(draws.iter().rev().zip(&reversed).all(|(a, b)| a == b));
    }

    #[test]
    fn the_reference_noise_follows_the_meaning_of_the_noise() {
        let rank = logistic_slot(LawCoupling::RankPreserving);
        let additive = logistic_slot(LawCoupling::AdditiveResidual);
        let none = logistic_slot(LawCoupling::None);
        assert_eq!(reference_noise_of(&rank), 0.5);
        assert_eq!(reference_noise_of(&none), 0.5);
        assert_eq!(reference_noise_of(&additive), 0.0);
        assert_eq!(reference_noise_of(&plain_slot()), 0.0);
        // The const accessor is the built-in families' reference and is unchanged.
        assert_eq!(reference_noise(&rank), 0.0);
    }

    #[test]
    fn rank_preserving_replay_reproduces_a_continuous_law() {
        let slot = logistic_slot(LawCoupling::RankPreserving);
        let x = [0.0, 0.5, 2.0, 1.0, 3.0];
        let noise = draw_noise(&slot, x.len(), 7);
        let y = evaluate(&slot, &x, &noise).unwrap();
        let (abduced, mode) = abduce(&slot, &x, &y, 1).unwrap();
        assert_eq!(mode, NoiseInferenceMode::Invertible);
        assert_close(&abduced, &noise, 1e-9);
        let replayed = evaluate(&slot, &x, &abduced).unwrap();
        assert_close(&replayed, &y, 1e-9);
        assert_eq!(noise_inference_mode_of(&slot), NoiseInferenceMode::Invertible);
    }

    #[test]
    fn additive_replay_reproduces_the_value_and_recovers_the_residual() {
        let slot = logistic_slot(LawCoupling::AdditiveResidual);
        let x = [0.0, 0.5, 2.0, 1.0];
        let noise = draw_noise(&slot, x.len(), 11);
        let y = evaluate(&slot, &x, &noise).unwrap();
        // y = x + e because the mean of the stand-in law is its location.
        for ((y, x), e) in y.iter().zip(&x).zip(&noise) {
            assert!((y - (x + e)).abs() < 1e-12);
        }
        let (abduced, mode) = abduce(&slot, &x, &y, 1).unwrap();
        assert_eq!(mode, NoiseInferenceMode::Invertible);
        assert_close(&abduced, &noise, 1e-12);
        let mut direct = vec![0.0; x.len()];
        infer_noise_column(&slot, &y, batch(&x), &mut direct).unwrap();
        assert_close(&direct, &noise, 1e-12);
    }

    #[test]
    fn the_additive_noise_is_the_reference_law_centred_on_its_mean() {
        // At the reference x = 0 the stand-in law has location 0 and scale 1, so the residual
        // draw is a standard logistic and its sample mean is near 0 with variance pi^2 / 3.
        let slot = logistic_slot(LawCoupling::AdditiveResidual);
        let n = 20_000;
        let noise = draw_noise(&slot, n, 3);
        let mean = noise.iter().sum::<f64>() / n as f64;
        let variance = noise.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((variance - std::f64::consts::PI.powi(2) / 3.0).abs() < 0.2, "variance {variance}");
    }

    #[test]
    fn a_finite_support_law_replays_for_any_draw_inside_the_rank_interval() {
        let spec = description(
            LawCoupling::RankPreserving,
            LawDomain::Interval { lower: 0.0, upper: 2.0 },
            LawDomain::Categorical { levels: 3 },
        );
        let slot = slot_of(spec, ThreeLevels);
        assert_eq!(noise_inference_mode_of(&slot), NoiseInferenceMode::Posterior);
        let x = [0.0, 1.0, 2.0, 0.5, 1.5, 0.0];
        let noise = draw_noise(&slot, x.len(), 5);
        let y = evaluate(&slot, &x, &noise).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..40 {
            let (abduced, mode) = abduce(&slot, &x, &y, seed).unwrap();
            assert_eq!(mode, NoiseInferenceMode::Posterior);
            assert_eq!(evaluate(&slot, &x, &abduced).unwrap(), y);
            seen.extend(abduced.iter().map(|u| u.to_bits()));
        }
        // The draw is a posterior draw, not a fixed point of the interval.
        assert!(seen.len() > x.len());
        // The no-stream form refuses a posterior abduction.
        let mut out = vec![0.0; x.len()];
        assert!(matches!(
            infer_noise_column(&slot, &y, batch(&x), &mut out),
            Err(ModelError::Unsupported { .. })
        ));
    }

    #[test]
    fn an_integer_valued_law_replays_for_any_draw_inside_the_rank_interval() {
        let spec = description(
            LawCoupling::RankPreserving,
            LawDomain::NonNegative,
            LawDomain::Integer { lower: Some(0.0), upper: None },
        );
        let slot = slot_of(spec, Poisson);
        // The abduction of a count has positive mass: a posterior draw, not an inversion.
        assert_eq!(noise_inference_mode_of(&slot), NoiseInferenceMode::Posterior);
        let x = [0.0, 1.0, 2.0, 0.5, 3.0, 0.0];
        let noise = draw_noise(&slot, x.len(), 5);
        let y = evaluate(&slot, &x, &noise).unwrap();
        assert!(y.iter().all(|v| v.fract() == 0.0 && *v >= 0.0));
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..40 {
            let (abduced, mode) = abduce(&slot, &x, &y, seed).unwrap();
            assert_eq!(mode, NoiseInferenceMode::Posterior);
            assert_eq!(evaluate(&slot, &x, &abduced).unwrap(), y);
            seen.extend(abduced.iter().map(|u| u.to_bits()));
        }
        assert!(seen.len() > x.len());
        // The value zero has no predecessor: its rank interval is (0, F(0)] and the law is
        // never asked for F(-1). A value that is not an integer is outside the support.
        let (u, _) = abduce(&slot, &[0.0], &[0.0], 3).unwrap();
        assert!(u[0] > 0.0 && u[0] <= (-1.0_f64).exp());
        assert!(matches!(
            abduce(&slot, &[0.0], &[1.5], 3),
            Err(ModelError::DeclaredRegionViolated {
                kind: DeclaredRegionKind::ObservedSupport,
                ..
            })
        ));
    }

    #[test]
    fn a_declared_atom_is_abduced_inside_its_mass() {
        let mut spec = description(
            LawCoupling::RankPreserving,
            LawDomain::NonNegative,
            LawDomain::NonNegative,
        );
        spec.atoms = vec![0.0];
        let slot = slot_of(spec, AtomThenExponential);
        assert_eq!(noise_inference_mode_of(&slot), NoiseInferenceMode::Posterior);
        // The first value is the atom, the others lie in the continuous part.
        let x = [0.0, 1.0, 0.5];
        let y = [0.0, 0.4, 1.3];
        for seed in 0..20 {
            let (abduced, mode) = abduce(&slot, &x, &y, seed).unwrap();
            assert_eq!(mode, NoiseInferenceMode::Posterior);
            // The atom's rank lies in (0, 0.3]; replaying it, even under another parent, is 0.
            assert!(abduced[0] > 0.0 && abduced[0] <= 0.3);
            assert_close(&evaluate(&slot, &x, &abduced).unwrap(), &y, 1e-9);
            assert_eq!(evaluate(&slot, &[2.0, 2.0, 2.0], &abduced).unwrap()[0], 0.0);
        }
    }

    // Hand-derived counterfactual of the heteroscedastic stand-in law, Y | x ~ Logistic(x, 1 + x).
    //
    // Factual unit: x = 0, y = 2. Counterfactual parent: x' = 1.
    // * Rank coupling: u = F(2 | 0) = 1 / (1 + e^-2), so logit(u) = 2. Then
    //   y' = Q(u | 1) = 1 + (1 + 1) * logit(u) = 1 + 2 * 2 = 5.
    // * Additive coupling: e = y - m(0) = 2 - 0 = 2, so y' = m(1) + e = 1 + 2 = 3.
    #[test]
    fn rank_and_additive_couplings_give_different_counterfactuals() {
        let rank = logistic_slot(LawCoupling::RankPreserving);
        let additive = logistic_slot(LawCoupling::AdditiveResidual);
        let (u, _) = abduce(&rank, &[0.0], &[2.0], 1).unwrap();
        assert!((u[0] - 1.0 / (1.0 + (-2.0_f64).exp())).abs() < 1e-12);
        assert_close(&evaluate(&rank, &[1.0], &u).unwrap(), &[5.0], 1e-9);
        let (e, _) = abduce(&additive, &[0.0], &[2.0], 1).unwrap();
        assert_close(&e, &[2.0], 1e-12);
        assert_close(&evaluate(&additive, &[1.0], &e).unwrap(), &[3.0], 1e-12);
    }

    #[test]
    fn ranks_of_exactly_zero_and_one_round_trip_or_are_a_numerical_failure() {
        let spec = description(
            LawCoupling::RankPreserving,
            LawDomain::NonNegative,
            LawDomain::Interval { lower: 0.0, upper: 10.0 },
        );
        let uniform = slot_of(spec, Uniform);
        // F(0) = 0 and F(1) = 1 at x = 0: clamped ranks whose quantiles reproduce the values.
        let (u, _) = abduce(&uniform, &[0.0, 0.0], &[0.0, 1.0], 1).unwrap();
        assert_eq!(u[0], f64::EPSILON);
        assert_eq!(u[1], 1.0 - f64::EPSILON);
        assert_close(&evaluate(&uniform, &[0.0, 0.0], &u).unwrap(), &[0.0, 1.0], 1e-9);
        // A logistic value of 60 has a rank that rounds to 1; its clamped rank replays near 36.
        let logistic = logistic_slot(LawCoupling::RankPreserving);
        assert!(matches!(abduce(&logistic, &[0.0], &[60.0], 1), Err(ModelError::Numerical { .. })));
    }

    #[test]
    fn values_outside_the_declared_regions_are_refused() {
        let rank = logistic_slot(LawCoupling::RankPreserving);
        let region = |error: ModelError| match error {
            ModelError::DeclaredRegionViolated { kind, .. } => kind,
            other => panic!("expected a region violation, got {other:?}"),
        };
        // A parent outside its domain, at evaluation and at abduction.
        assert_eq!(
            region(evaluate(&rank, &[-1.0], &[0.5]).unwrap_err()),
            DeclaredRegionKind::ParentDomain
        );
        assert_eq!(
            region(abduce(&rank, &[-1.0], &[0.0], 1).unwrap_err()),
            DeclaredRegionKind::ParentDomain
        );
        // An output outside the declared support: Q(0.9 | x = 1) = 1.8 on a support [0, 1].
        let narrow = slot_of(
            description(
                LawCoupling::RankPreserving,
                LawDomain::NonNegative,
                LawDomain::Interval { lower: 0.0, upper: 1.0 },
            ),
            Uniform,
        );
        assert_eq!(
            region(evaluate(&narrow, &[1.0], &[0.9]).unwrap_err()),
            DeclaredRegionKind::OutputSupport
        );
        // An observed value outside it, and a non-finite one.
        assert_eq!(
            region(abduce(&narrow, &[0.0], &[4.0], 1).unwrap_err()),
            DeclaredRegionKind::ObservedSupport
        );
        assert_eq!(
            region(abduce(&rank, &[0.0], &[f64::NAN], 1).unwrap_err()),
            DeclaredRegionKind::ObservedSupport
        );
        // A level outside a categorical support.
        let levels = slot_of(
            description(
                LawCoupling::RankPreserving,
                LawDomain::Interval { lower: 0.0, upper: 2.0 },
                LawDomain::Categorical { levels: 3 },
            ),
            ThreeLevels,
        );
        for bad in [3.0, -1.0, 0.5] {
            assert_eq!(
                region(abduce(&levels, &[0.0], &[bad], 1).unwrap_err()),
                DeclaredRegionKind::ObservedSupport
            );
        }
    }

    #[test]
    fn an_undeclared_operation_is_named_and_never_synthesised() {
        let mut spec =
            description(LawCoupling::RankPreserving, LawDomain::NonNegative, LawDomain::Real);
        spec.operations.quantile = false;
        let slot = slot_of(spec, Logistic);
        let error = evaluate(&slot, &[0.0], &[0.5]).unwrap_err();
        assert_eq!(
            error,
            ModelError::OperationNotDeclared {
                mechanism: "y".into(),
                operation: "quantile".into()
            }
        );
        let mut spec =
            description(LawCoupling::RankPreserving, LawDomain::NonNegative, LawDomain::Real);
        spec.operations.cdf = false;
        let slot = slot_of(spec, Logistic);
        assert!(matches!(
            abduce(&slot, &[0.0], &[1.0], 1),
            Err(ModelError::OperationNotDeclared { operation, .. }) if operation == "cdf"
        ));
        // Likelihood needs log_probability and is not built from a density assumption.
        let mut spec =
            description(LawCoupling::AdditiveResidual, LawDomain::NonNegative, LawDomain::Real);
        spec.operations.log_probability = false;
        let slot = slot_of(spec, Logistic);
        let mut out = [0.0];
        assert!(matches!(
            log_prob_column(&slot, &[1.0], batch(&[0.0]), &mut out),
            Err(ModelError::OperationNotDeclared { operation, .. }) if operation == "log_probability"
        ));
        // A declared operation the executor does not answer is a provider failure.
        let slot = slot_of(
            description(LawCoupling::RankPreserving, LawDomain::NonNegative, LawDomain::Real),
            Uniform,
        );
        assert!(matches!(
            log_prob_column(&slot, &[1.0], batch(&[0.0]), &mut out),
            Err(ModelError::ProviderLawFailed { invalid_output: false, .. })
        ));
    }

    #[test]
    fn a_law_with_no_coupling_samples_and_replays_but_cannot_be_abduced() {
        let slot = logistic_slot(LawCoupling::None);
        let x = [0.0, 1.0, 2.0];
        let noise = draw_noise(&slot, 3, 9);
        let first = evaluate(&slot, &x, &noise).unwrap();
        assert_eq!(evaluate(&slot, &x, &noise).unwrap(), first);
        // The same noise under another parent value replays through the sampler.
        assert_ne!(evaluate(&slot, &[2.0, 1.0, 0.0], &noise).unwrap(), first);
        assert_eq!(
            abduce(&slot, &x, &first, 1).unwrap_err(),
            ModelError::CounterfactualCouplingUnavailable {
                mechanism: "y".into(),
                coupling: "none".into(),
                missing_operation: None,
            }
        );
    }

    #[test]
    fn the_density_is_the_providers_and_a_default_dynamic_mechanism_keeps_its_behaviour() {
        let slot = logistic_slot(LawCoupling::RankPreserving);
        let mut out = [0.0];
        log_prob_column(&slot, &[2.0], batch(&[0.0]), &mut out).unwrap();
        // ln f(2 | 0) for a standard logistic: -2 - 2 ln(1 + e^-2).
        assert!((out[0] - (-2.0 - 2.0 * (-2.0_f64).exp().ln_1p())).abs() < 1e-12);
        // A mechanism that overrides nothing is a residual, additively inverted, invertible.
        let plain = plain_slot();
        assert_eq!(reference_noise_of(&plain), 0.0);
        let (noise, mode) = abduce(&plain, &[1.0, 2.0], &[2.5, 4.25], 1).unwrap();
        assert_eq!(mode, NoiseInferenceMode::Invertible);
        assert_eq!(noise, vec![0.5, 0.25]);
    }

    #[test]
    fn an_incoherent_description_is_refused_at_construction() {
        let build = |edit: &dyn Fn(&mut LawDescription)| {
            let mut spec =
                description(LawCoupling::AdditiveResidual, LawDomain::NonNegative, LawDomain::Real);
            edit(&mut spec);
            ProviderLawMechanism::new(spec, Arc::new(Logistic)).err()
        };
        assert!(build(&|_| {}).is_none());
        assert!(build(&|s| s.output = LawDomain::NonNegative).is_some());
        assert!(build(&|s| s.residual_reference = None).is_some());
        assert!(build(&|s| s.residual_reference = Some(vec![-1.0])).is_some());
        assert!(build(&|s| s.residual_reference = Some(vec![0.0, 0.0])).is_some());
        assert!(build(&|s| s.round_trip_tolerance = 0.0).is_some());
        assert!(build(&|s| s.atoms = vec![0.0]).is_some());
        assert!(
            build(&|s| s.output = LawDomain::Integer { lower: Some(1.5), upper: None }).is_some()
        );
        assert!(build(&|s| s.coupling = LawCoupling::RankPreserving).is_some());
    }
}
