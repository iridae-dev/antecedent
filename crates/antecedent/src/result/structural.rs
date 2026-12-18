use super::{
    CausalPosterior, CausalResponse, IdentificationStatus, ResponseEnvelope, ResponseValue,
};

/// Meaning of structural atom weights retained on a response result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum StructuralWeightBasis {
    /// Probabilities supplied by a graph posterior.
    PosteriorProbability,
    /// Enumeration weights over CPDAG/PAG completions; not posterior probabilities.
    CompletionEnumeration,
    /// Caller-declared mass over class members. Not a graph posterior and not
    /// completion enumeration.
    CallerSuppliedClassPrior,
    /// Graph-posterior probability of each equivalence-class atom times a caller-declared
    /// conditional mass over the atom's members (uniform under a named assumption, or keyed
    /// by member fingerprint). A probability under that declaration: within a Markov
    /// equivalence class every member fits score-equivalent data equally well, so the
    /// within-class measure is declared, never learned.
    PosteriorWithDeclaredClassPrior,
    /// Graph-posterior probability of each equivalence-class atom times the share of a
    /// uniform sample of the class's members that drew each member: a Monte Carlo estimate of
    /// a declared uniform class measure, not that measure over every member. A reader may not
    /// take a minimum over the structures or a verdict over every member from it.
    SampledClassMeasure,
    /// Predictive stacking weights over alternative compositions: the shares of a mixture
    /// fitted on validation evidence. Not a posterior and not a probability that a structure is
    /// true; the mixture is closed over the proposed candidates and says nothing of structures
    /// that were not proposed. The weights carry no `Genuine` claim probability in a decision
    /// adapter and never feed a posterior-labelled output.
    PredictiveStacking,
}

impl StructuralWeightBasis {
    /// Every basis, in declaration order.
    #[doc(hidden)]
    pub const ALL: [Self; 6] = [
        Self::PosteriorProbability,
        Self::CompletionEnumeration,
        Self::CallerSuppliedClassPrior,
        Self::PosteriorWithDeclaredClassPrior,
        Self::SampledClassMeasure,
        Self::PredictiveStacking,
    ];

    /// Snake-case name used by the bindings and the result artifact wire format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PosteriorProbability => "posterior_probability",
            Self::CompletionEnumeration => "completion_enumeration",
            Self::CallerSuppliedClassPrior => "caller_supplied_class_prior",
            Self::PosteriorWithDeclaredClassPrior => "posterior_with_declared_class_prior",
            Self::SampledClassMeasure => "sampled_class_measure",
            Self::PredictiveStacking => "predictive_stacking",
        }
    }
}

impl From<StructuralWeightBasis> for antecedent_io::StructuralWeightBasisWire {
    fn from(basis: StructuralWeightBasis) -> Self {
        match basis {
            StructuralWeightBasis::PosteriorProbability => Self::PosteriorProbability,
            StructuralWeightBasis::CompletionEnumeration => Self::CompletionEnumeration,
            StructuralWeightBasis::CallerSuppliedClassPrior => Self::CallerSuppliedClassPrior,
            StructuralWeightBasis::PosteriorWithDeclaredClassPrior => {
                Self::PosteriorWithDeclaredClassPrior
            }
            StructuralWeightBasis::SampledClassMeasure => Self::SampledClassMeasure,
            StructuralWeightBasis::PredictiveStacking => Self::PredictiveStacking,
        }
    }
}

/// How identified structural atoms may be combined.
///
/// Mass-weighting is supported only when every contributing atom names the same
/// estimand. Completion enumeration is a [`StructuralWeightBasis`], not a
/// reason to treat class members as posterior probability.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum StructuralAggregationPolicy {
    /// Identified atoms share one estimand identity; a probability-weighted
    /// mean of their values is the same functional.
    SameEstimandWeightedMean,
    /// Identified atoms share one partially identified estimand; publish the
    /// identified set, not a fake scalar mixture.
    IdentifiedSetEnvelope,
    /// Identified atoms name different estimands. No scalar mixture.
    GraphDependentAtoms,
}

impl StructuralAggregationPolicy {
    /// Snake-case name used in diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SameEstimandWeightedMean => "same_estimand_weighted_mean",
            Self::IdentifiedSetEnvelope => "identified_set_envelope",
            Self::GraphDependentAtoms => "graph_dependent_atoms",
        }
    }
}

/// One structural atom in a graph-dependent response.
#[derive(Clone, Debug)]
pub struct StructuralResponseAtom {
    /// Stable key within this result.
    pub graph_key: u64,
    /// Raw atom weight in the declared basis.
    pub weight: f64,
    /// Structural identification/evaluation status.
    pub status: IdentificationStatus,
    /// Numerical response when identified and evaluable.
    pub value: Option<ResponseValue>,
    /// Completion-conditional posterior, without assigning structural probabilities.
    pub posterior: Option<CausalPosterior>,
    /// Full function-valued atom, including its conditional sampling uncertainty.
    pub response: Option<CausalResponse>,
}

/// Structural uncertainty retained separately from sampling uncertainty.
#[derive(Clone, Debug)]
pub struct StructuralResponseMixture {
    /// Interpretation of [`StructuralResponseAtom::weight`].
    pub weight_basis: StructuralWeightBasis,
    /// Every examined structural atom, including nonidentified/unevaluable atoms.
    pub atoms: Vec<StructuralResponseAtom>,
    /// Fraction of total weight with an evaluable identified response.
    pub identified_mass: f64,
    /// Fraction proved or conservatively treated as structurally unidentified.
    pub unidentified_mass: f64,
    /// Fraction identified in theory but not evaluable by the selected estimator.
    pub unevaluable_mass: f64,
    /// Fraction on identified atoms that were never evaluated because the
    /// Interactive latency tier's graph budget left them out of the stratified
    /// subsample. Neither unidentified nor a failed estimate; the four masses
    /// sum to one. Zero outside the Interactive tier.
    pub subsampled_out_mass: f64,
    /// Pointwise range over identified atom point responses.
    pub identified_set: Option<ResponseEnvelope>,
    /// Interval for a scalar [`Self::identified_set`] that adds sampling
    /// uncertainty to the point bounds. Published on class-aware
    /// temporal Pulse / Sustained effects. Frequentist: an Imbens–Manski interval
    /// with per-completion endpoints from the shared circular-block replicates,
    /// covering the true effect with asymptotic probability at least the stated
    /// level whenever it is one retained identified completion's effect.
    /// Bayesian: product-posterior envelope quantiles from independently seeded
    /// per-completion posterior draws (every retained completion's posterior puts
    /// at most `1 − Φ(c)` of its mass outside each endpoint). When the completion
    /// enumeration was capped the interval is still published, flagged
    /// `truncated`, with a warning diagnostic.
    pub identified_set_interval: Option<antecedent_estimate::IdentifiedSetInterval>,
    /// Probability-weighted summary when a scalar `SameEstimandWeightedMean` mix is
    /// published (`E[τ | identified]`). Retained unidentified mass does not
    /// suppress this field; consumers should read `identification.status` and
    /// `unidentified_mass` alongside it.
    pub conditional_on_identified: Option<ResponseValue>,
    /// Whether reported mass covers the full class rather than a capped subset.
    pub full_mass_scope: bool,
    /// Atoms whose identification search was capped before a determination.
    pub truncated_atoms: usize,
    /// How the identified atoms were combined, for routes that aggregate across
    /// graphs. `None` for routes whose atoms are not graph alternatives to be
    /// combined under a policy.
    pub aggregation_policy: Option<StructuralAggregationPolicy>,
}

/// The four structural masses of a [`StructuralResponseMixture`], each a share of one
/// total weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StructuralMasses {
    pub(crate) identified: f64,
    pub(crate) unidentified: f64,
    pub(crate) unevaluable: f64,
    pub(crate) subsampled_out: f64,
}

/// Why raw structural weights could not be turned into masses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StructuralMassesError {
    total: f64,
}

impl std::fmt::Display for StructuralMassesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "structural weights need a finite positive total and finite non-negative parts (total {})",
            self.total
        )
    }
}

impl std::error::Error for StructuralMassesError {}

impl From<StructuralMassesError> for crate::CausalError {
    fn from(error: StructuralMassesError) -> Self {
        Self::Compile { message: error.to_string() }
    }
}

impl StructuralMasses {
    /// No examined mass: every share zero, for an ensemble with no usable total.
    pub(crate) const NONE: Self =
        Self { identified: 0.0, unidentified: 0.0, unevaluable: 0.0, subsampled_out: 0.0 };

    /// Each raw weight sum as its share of `total`, clamped to `[0, 1]`.
    ///
    /// Nothing is redistributed: unidentified, unevaluable and subsampled-out weight keep
    /// their own share. A share of a sum taken in a different order than `total` can round
    /// one ulp above one (or a part one ulp below zero), so it is clamped rather than
    /// refused. A non-finite or non-positive `total`, or a non-finite part, is refused.
    pub(crate) fn shares(
        identified: f64,
        unidentified: f64,
        unevaluable: f64,
        subsampled_out: f64,
        total: f64,
    ) -> Result<Self, StructuralMassesError> {
        let parts = [identified, unidentified, unevaluable, subsampled_out];
        if !total.is_finite() || total <= 0.0 || parts.iter().any(|part| !part.is_finite()) {
            return Err(StructuralMassesError { total });
        }
        let share = |part: f64| (part / total).clamp(0.0, 1.0);
        Ok(Self {
            identified: share(identified),
            unidentified: share(unidentified),
            unevaluable: share(unevaluable),
            subsampled_out: share(subsampled_out),
        })
    }
}

#[cfg(test)]
mod structural_masses_tests {
    use super::{StructuralMasses, StructuralMassesError};

    const WEIGHTS: [f64; 5] = [
        0.438_961_630_044_563_1,
        0.508_426_488_249_981_8,
        0.778_442_615_000_145_8,
        0.520_938_417_613_145_2,
        0.393_255_094_964_226_06,
    ];

    #[test]
    fn a_share_that_rounds_above_one_is_clamped_and_valid() {
        let sum = antecedent_stats::result_law::canonical_weight_sum(WEIGHTS);
        let weights: Vec<f64> = WEIGHTS.iter().map(|w| w / sum).collect();
        let total = antecedent_stats::result_law::canonical_weight_sum(weights.iter().copied());
        let forward: f64 = weights.iter().sum();
        // One ulp above the total: the share rounds above one before the clamp.
        let above = total * (1.0 + f64::EPSILON);
        assert!(above / total > 1.0);
        for identified in [forward, above, total] {
            let masses = StructuralMasses::shares(identified, 0.0, 0.0, 0.0, total)
                .expect("finite positive total");
            assert!(masses.identified <= 1.0 && masses.identified > 1.0 - 1e-12);
            antecedent_io::validate_mixture_masses(
                masses.identified,
                masses.unidentified,
                masses.unevaluable,
                masses.subsampled_out,
            )
            .unwrap();
        }
    }

    #[test]
    fn shares_keep_every_mass_separate() {
        let masses = StructuralMasses::shares(2.0, 1.0, 0.5, 0.5, 4.0).unwrap();
        assert_eq!(masses.identified.to_bits(), 0.5_f64.to_bits());
        assert_eq!(masses.unidentified.to_bits(), 0.25_f64.to_bits());
        assert_eq!(masses.unevaluable.to_bits(), 0.125_f64.to_bits());
        assert_eq!(masses.subsampled_out.to_bits(), 0.125_f64.to_bits());
    }

    #[test]
    fn a_degenerate_total_or_part_is_refused() {
        for total in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                StructuralMasses::shares(1.0, 0.0, 0.0, 0.0, total),
                Err(StructuralMassesError { .. })
            ));
        }
        assert!(StructuralMasses::shares(f64::NAN, 0.0, 0.0, 0.0, 1.0).is_err());
    }
}
