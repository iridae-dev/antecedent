//! Identifier / estimator ids, defaults, and pair allowlists.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::OnceLock;

use antecedent_core::{AssumptionRecord, CausalQueryKind, IdentificationStatus};
use antecedent_expr::{EstimandMethod, IdentifiedEstimand};
use antecedent_identify::{EstimandSelectionError, IdentificationResult};

use super::InferenceTarget;
use crate::error::CausalError;

/// Wire names in [`IdentifierId::ALL`] order, derived from [`IdentifierId::as_str`].
fn identifier_names() -> &'static [&'static str] {
    static NAMES: OnceLock<Vec<&'static str>> = OnceLock::new();
    NAMES.get_or_init(|| IdentifierId::ALL.iter().map(IdentifierId::as_str).collect()).as_slice()
}

/// Wire names in [`EstimatorId::ALL`] order, derived from [`EstimatorId::as_str`].
fn estimator_names() -> &'static [&'static str] {
    static NAMES: OnceLock<Vec<&'static str>> = OnceLock::new();
    NAMES.get_or_init(|| EstimatorId::ALL.iter().map(EstimatorId::as_str).collect()).as_slice()
}

/// Parse a closed-set id through a name index built once from [`ALL`] / [`as_str`], so a new
/// variant cannot compile into `estimator_data` / `identifier_data` and still miss `FromStr`.
fn parse_closed<T: Copy>(
    s: &str,
    index: &'static HashMap<&'static str, T>,
    kind: &'static str,
    expected: &'static [&'static str],
) -> Result<T, UnknownStrategy> {
    index.get(s).copied().ok_or_else(|| UnknownStrategy { kind, got: s.to_string(), expected })
}

/// Name -> id for every identifier, built once.
fn identifier_index() -> &'static HashMap<&'static str, IdentifierId> {
    static INDEX: OnceLock<HashMap<&'static str, IdentifierId>> = OnceLock::new();
    INDEX.get_or_init(|| IdentifierId::ALL.iter().map(|id| (id.as_str(), *id)).collect())
}

/// Name -> id for every estimator, built once.
fn estimator_index() -> &'static HashMap<&'static str, EstimatorId> {
    static INDEX: OnceLock<HashMap<&'static str, EstimatorId>> = OnceLock::new();
    INDEX.get_or_init(|| EstimatorId::ALL.iter().map(|id| (id.as_str(), *id)).collect())
}

/// Declare a closed-set id enum together with its `ALL` catalog, both
/// generated from one variant list.
///
/// `FromStr` walks `ALL`, so a variant added to the enum but missing from a
/// hand-maintained catalog would compile and then fail to parse. Generating
/// both from the same list makes that omission impossible.
macro_rules! closed_id_enum {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $( $(#[$vmeta:meta])* $variant:ident, )+
        }
        all_doc = $all_doc:literal;
    ) => {
        $(#[$meta])*
        $vis enum $name {
            $( $(#[$vmeta])* $variant, )+
        }

        impl $name {
            #[doc = $all_doc]
            pub const ALL: &'static [$name] = &[ $( Self::$variant, )+ ];
        }
    };
}

closed_id_enum! {
/// Closed set of identification strategies.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum IdentifierId {
    /// Classic backdoor adjustment-set search.
    BackdoorAdjustment,
    /// Efficient (optimal) backdoor adjustment.
    BackdoorEfficient,
    /// Front-door identification.
    Frontdoor,
    /// Instrumental-variable identification.
    Iv,
    /// Sharp regression discontinuity.
    RdSharp,
    /// Temporal unfolded backdoor.
    TemporalBackdoorUnfolded,
    /// Lagged instrument on the unfolded window graph.
    TemporalIvUnfolded,
    /// Class-aware / generalized adjustment (PAG-safe).
    GeneralizedAdjustment,
    /// Shpitser–Pearl general ID (semi-Markovian).
    GeneralId,
    /// Path-restricted natural effects.
    PathSpecificNatural,
    /// Pairwise backdoor identification for response functionals.
    ResponseBackdoor,
    /// Structural-mechanism identification for staged counterfactuals.
    GcmParametric,
    /// Conservative single-source sID (direct / S-admissible / singleton c-component).
    TransportSid,
    /// Design-based interference: assignment design identifies the exposure contrast.
    InterferenceDesign,
    /// Randomized trial assignment directly identifies the ITT.
    RandomizedDesign,
    /// Difference-in-differences: parallel untreated trends identify the treated-group effect.
    ParallelTrends,
    /// Synthetic control: a convex combination of donor outcomes is the untreated counterfactual.
    ConvexDonorCounterfactual,
    /// Synthetic difference-in-differences: convex unit and time weights reproduce the
    /// untreated trend.
    ConvexUnitTimeTrends,
    /// Fuzzy regression discontinuity: the jump in outcome over the jump in treatment receipt
    /// at the cutoff.
    FuzzyRdLocalRatio,
    /// Regression kink: the slope change in outcome over the slope change in treatment dose at
    /// the cutoff.
    RegressionKinkLocalRatio,
    /// Conditional dose response under supplied density and group exchangeability.
    ContinuousDoseExchangeability,
    /// `AutoIdentifier` — all applicable estimands, no silent estimator choice.
    Auto,
}
all_doc = "Every closed-set identifier, in declaration order (powers [`UnknownStrategy::expected`]).";
}

/// Per-identifier data-only facts backing [`IdentifierId::as_str`],
/// [`IdentifierId::is_dag_only`], and `identify_provenance_step`.
///
/// Purely descriptive — the real behavioral dispatch lives in
/// [`identify_static_query_with_rd`] / [`identify_pag`] / [`identify_admg`], which stay
/// exhaustive `match`es and are not table-driven.
pub(super) struct IdentifierData {
    name: &'static str,
    is_dag_only: bool,
    pub(super) provenance: (&'static str, &'static str),
}

/// Provenance pair for the common case where the family and step names coincide.
const fn same_step(name: &'static str) -> (&'static str, &'static str) {
    (name, name)
}

#[allow(clippy::too_many_lines, reason = "the identifier table: one arm per identifier")]
pub(super) const fn identifier_data(id: IdentifierId) -> IdentifierData {
    match id {
        IdentifierId::BackdoorAdjustment => IdentifierData {
            name: "backdoor.adjustment",
            is_dag_only: true,
            provenance: same_step("identify.backdoor"),
        },
        IdentifierId::BackdoorEfficient => IdentifierData {
            name: "backdoor.efficient",
            is_dag_only: true,
            provenance: same_step("identify.efficient_backdoor"),
        },
        IdentifierId::Frontdoor => IdentifierData {
            name: "frontdoor",
            is_dag_only: true,
            provenance: same_step("identify.frontdoor"),
        },
        IdentifierId::Iv => {
            IdentifierData { name: "iv", is_dag_only: true, provenance: same_step("identify.iv") }
        }
        IdentifierId::RdSharp => IdentifierData {
            name: "rd.sharp",
            is_dag_only: true,
            provenance: ("identify.rd_design", "identify.rd_sharp"),
        },
        IdentifierId::TemporalBackdoorUnfolded => IdentifierData {
            name: "temporal.backdoor.unfolded",
            is_dag_only: true,
            provenance: ("identify.temporal_backdoor", "identify.temporal_backdoor_unfolded"),
        },
        IdentifierId::TemporalIvUnfolded => IdentifierData {
            name: "temporal.iv.unfolded",
            is_dag_only: true,
            provenance: ("identify.temporal_iv", "identify.temporal_iv_unfolded"),
        },
        IdentifierId::GeneralizedAdjustment => IdentifierData {
            name: "generalized.adjustment",
            is_dag_only: false,
            provenance: same_step("identify.generalized_adjustment"),
        },
        IdentifierId::GeneralId => IdentifierData {
            name: "general.id",
            is_dag_only: true,
            provenance: same_step("identify.general_id"),
        },
        IdentifierId::PathSpecificNatural => IdentifierData {
            name: "path_specific.natural",
            is_dag_only: true,
            provenance: same_step("identify.path_specific"),
        },
        IdentifierId::GcmParametric => IdentifierData {
            name: "gcm.parametric",
            is_dag_only: true,
            provenance: same_step("counterfactual.aap"),
        },
        IdentifierId::TransportSid => IdentifierData {
            name: "transport.sid",
            is_dag_only: false,
            provenance: same_step("identify.transport.sid"),
        },
        IdentifierId::InterferenceDesign => IdentifierData {
            name: "interference.design",
            is_dag_only: true,
            provenance: same_step("identify.interference.design"),
        },
        IdentifierId::RandomizedDesign => IdentifierData {
            name: "randomized.design",
            is_dag_only: false,
            provenance: same_step("identify.randomized.design"),
        },
        IdentifierId::ParallelTrends => IdentifierData {
            name: "quasi.parallel_trends",
            is_dag_only: false,
            provenance: same_step("identify.parallel_trends"),
        },
        IdentifierId::ConvexDonorCounterfactual => IdentifierData {
            name: "quasi.convex_donor_counterfactual",
            is_dag_only: false,
            provenance: same_step("identify.convex_donor_counterfactual"),
        },
        IdentifierId::ConvexUnitTimeTrends => IdentifierData {
            name: "quasi.convex_unit_time_trends",
            is_dag_only: false,
            provenance: same_step("identify.convex_unit_time_trends"),
        },
        IdentifierId::FuzzyRdLocalRatio => IdentifierData {
            name: "quasi.fuzzy_rd.local_ratio",
            is_dag_only: false,
            provenance: ("identify.rd_design", "identify.rd_fuzzy_local_ratio"),
        },
        IdentifierId::RegressionKinkLocalRatio => IdentifierData {
            name: "quasi.regression_kink.local_ratio",
            is_dag_only: false,
            provenance: ("identify.rd_design", "identify.regression_kink_local_ratio"),
        },
        IdentifierId::ContinuousDoseExchangeability => IdentifierData {
            name: "policy.continuous_dose_exchangeability",
            is_dag_only: false,
            provenance: same_step("identify.policy.continuous_dose"),
        },
        IdentifierId::ResponseBackdoor => IdentifierData {
            name: "response.backdoor",
            is_dag_only: true,
            provenance: ("identify.response", "identify.response_backdoor"),
        },
        IdentifierId::Auto => IdentifierData {
            name: "auto",
            is_dag_only: true,
            provenance: same_step("identify.auto"),
        },
    }
}

impl IdentifierId {
    /// Canonical wire id.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        identifier_data(*self).name
    }

    /// Whether this identifier requires a DAG (not a raw PAG).
    #[must_use]
    pub const fn is_dag_only(&self) -> bool {
        identifier_data(*self).is_dag_only
    }

    /// The estimator a static average effect runs when this identifier is declared and the
    /// caller selected none: the complete ID algorithm yields a functional, not an adjustment
    /// set, so only the functional plug-in evaluates it.
    pub(crate) const fn static_native_estimator(self) -> Option<EstimatorId> {
        match self {
            Self::GeneralId => Some(EstimatorId::FunctionalEffect),
            _ => None,
        }
    }

    /// The identification strategy a synthetic panel `method` rests on.
    pub(crate) const fn for_synthetic_panel(method: antecedent_core::SyntheticPanelMethod) -> Self {
        match method {
            antecedent_core::SyntheticPanelMethod::Control => Self::ConvexDonorCounterfactual,
            antecedent_core::SyntheticPanelMethod::DifferenceInDifferences => {
                Self::ConvexUnitTimeTrends
            }
        }
    }

    /// The identification strategy of a local polynomial ratio: the slope ratio of a
    /// regression kink, or the jump ratio of a fuzzy discontinuity.
    pub(crate) const fn for_local_ratio(kink: bool) -> Self {
        if kink { Self::RegressionKinkLocalRatio } else { Self::FuzzyRdLocalRatio }
    }

    /// The identification strategy a graphless design-based `query` declares: the quasi-
    /// experimental designs name their own, every other design identifies by its randomized
    /// assignment.
    pub(crate) fn for_design_query(query: &antecedent_core::CausalQuery) -> Self {
        use antecedent_core::CausalQuery;
        match query {
            CausalQuery::PanelDid(_) => Self::ParallelTrends,
            CausalQuery::SyntheticControl(query) => Self::for_synthetic_panel(query.method),
            CausalQuery::LocalPolynomialRatio(query) => Self::for_local_ratio(query.kink),
            _ => Self::RandomizedDesign,
        }
    }
}

impl FromStr for IdentifierId {
    type Err = UnknownStrategy;

    /// Parse a wire / builder id string.
    ///
    /// # Errors
    ///
    /// [`UnknownStrategy`] when `s` does not match any closed-set identifier name.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_closed(s, identifier_index(), "identifier", identifier_names())
    }
}

impl std::fmt::Display for IdentifierId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

closed_id_enum! {
/// Closed set of estimators.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum EstimatorId {
    /// OLS g-computation / linear adjustment ATE.
    LinearAdjustmentAte,
    /// Inverse-probability weighting.
    PropensityWeighting,
    /// Propensity-score matching.
    PropensityMatching,
    /// Propensity stratification.
    PropensityStratification,
    /// Covariate distance matching.
    DistanceMatching,
    /// Augmented IPW.
    Aipw,
    /// GLM (logit) adjustment.
    GlmAdjustment,
    /// Linear front-door two-stage (product of coefficients).
    FrontDoorTwoStage,
    /// Plug-in of the nonparametric front-door functional.
    FrontDoorFunctional,
    /// Wald IV.
    IvWald,
    /// Two-stage least squares.
    Iv2Sls,
    /// Bayesian joint linear Gaussian IV with fixed unit disturbance loading.
    BayesianIvJointLinear,
    /// Sharp local-linear RD.
    RdSharp,
    /// Bayesian local-linear sharp RD with fixed bandwidth.
    BayesianRdLocalLinear,
    /// Bayesian g-computation.
    BayesianGcomp,
    /// Bayesian quadratic-basis g-computation with an explicit shrinkage prior.
    BayesianBasisGcomp,
    /// Cross-fitted orthogonal ATE with shared Bayesian-bootstrap nuisance refits.
    BayesianRobustAte,
    /// Bayesian Gaussian interaction model, averaged over observed modifiers.
    BayesianConditional,
    /// Temporal linear adjustment.
    TemporalLinearAdjustment,
    /// Bayesian g-computation on the lag-aligned temporal adjustment design.
    BayesianTemporalGcomp,
    /// Untempered Gaussian-likelihood posterior of a single-step temporal linear effect, under a
    /// declared serially independent innovation. Unsupported; calibration `not_measured`.
    BayesianTemporalWhiteInnovation,
    /// Mean-scale contrast of a Bernoulli logit temporal model over independent panel subjects:
    /// the unpenalized maximum-likelihood fit with a delta-method standard error. Unsupported;
    /// calibration `not_measured`.
    TemporalGlmLinkContrast,
    /// Laplace posterior of the same mean-scale contrast under a Gaussian coefficient prior.
    /// Unsupported; calibration `not_measured`.
    BayesianTemporalGlmLinkContrast,
    /// Wald contrast of a lagged instrument on the unfolded window graph: the effect of treatment
    /// under the declared exclusion and exogeneity of the lag. Unsupported; calibration `not_measured`.
    TemporalLaggedInstrument,
    /// Reduced-form ratio posterior of the same lagged-instrument effect. Unsupported; calibration
    /// `not_measured`.
    BayesianTemporalLaggedInstrument,
    /// Sequential g-computation of a sustained treatment window.
    TemporalSequentialGcomp,
    /// Discrete plug-in evaluation of an identified interventional distribution.
    FunctionalDistribution,
    /// Discrete plug-in evaluation of an identified scalar functional (ATE / path NE).
    FunctionalEffect,
    /// Static linear structural mediation.
    StaticMediationLinear,
    /// Conditional linear adjustment (effect modifiers).
    ConditionalLinearAdjustment,
    /// Temporal linear mediation (path-product).
    TemporalMediation,
    /// Bayesian response.temporal.bayesian estimator.
    TemporalResponseBayesian,
    /// Bayesian response.bayesian estimator.
    ResponseBayesian,
    /// Bayesian temporal.mediation.bayesian estimator.
    BayesianTemporalMediation,
    /// Kennedy-style doubly robust continuous response curve / point derivative.
    ResponseKennedyDr,
    /// Riesz-representer average derivative estimator.
    ResponseRieszAde,
    /// Low-dimensional GAM plug-in Jacobian / directional derivative.
    ResponseGamDerivative,
    /// Additive-GAM g-computation for static, shifted, or stochastic interventions.
    ResponseInterventionGcomp,
    /// Cell-saturated AIPW for discrete joint `Set` interventions.
    CellAipw,
    /// Temporal dose-over-horizon / policy-path g-computation.
    TemporalResponseGcomp,
    /// Fitted additive GCM mechanisms with abduction–action–prediction ITE.
    GcmFit,
    /// Bayesian-bootstrap anomaly attribution under a fitted GCM.
    GcmFitBayesian,
    /// Bayesian-bootstrap distribution-change attribution under a fitted GCM.
    GcmAttributionBayesian,
    /// Dahabreh trial-to-target IPW (Direct / S-admissible standardize only).
    TransportTrialIpw,
    /// Bayesian-bootstrap trial-to-target IPW conditional on supplied probabilities.
    TransportTrialBayesianBootstrap,
    /// Horvitz–Thompson / Hájek exposure contrast under a known assignment design.
    InterferenceHtHajek,
    /// Cluster-randomized total exposure contrast under partial interference.
    InterferenceClusterNeyman,
    /// Exact two-stage saturation exposure contrast, point and variance proxy only.
    InterferenceSaturationExact,
    /// Supplied-propensity observational network exposure point contrast.
    InterferenceObservationalIpw,
    /// Bayesian finite-network Gaussian potential-outcome exposure contrast.
    InterferenceBayesianGaussian,
    /// Cluster-level Bayesian-bootstrap posterior of the cluster total exposure contrast
    /// (unsupported, uncalibrated).
    InterferenceClusterBayesianBootstrap,
    /// Horvitz--Thompson design-based Bernoulli ITT.
    RandomizedHt,
    /// Local Epanechnikov-kernel response with supplied inverse dose density.
    ContinuousDoseKernel,
    /// Bernoulli ITT adjusted by a declared pre-assignment covariate with fixed coefficient.
    RandomizedFixedCupedHt,
    /// Complete cluster-randomized ITT over cluster totals adjusted by a fixed pre-assignment covariate.
    RandomizedClusterFixedCuped,
    /// Cluster ITT after the OLS slope of cluster outcome totals on cluster prediction totals.
    /// The Neyman variance treats that slope as fixed.
    RandomizedClusterEstimatedCuped,
    /// Fitted multi-covariate ANCOVA under independent Bernoulli assignment.
    RandomizedAncova,
    /// Wald CACE/LATE under independent Bernoulli encouragement.
    RandomizedWaldCace,
    /// Switchback unit-period HT with independent-sequence variance.
    RandomizedSwitchbackHt,
    /// Difference-in-means ITT for complete or stratified randomization.
    RandomizedNeyman,
    /// Doubly robust held-out policy value under known randomized propensities.
    RandomizedDrPolicy,
    /// Fixed-policy inverse-probability value under known randomized propensities.
    RandomizedIpwPolicy,
    /// Fixed multi-action policy IPW value under known randomized action probabilities.
    RandomizedMultiActionIpwPolicy,
    /// Randomized product-limit survival/RMST or competing-risk incidence.
    RandomizedSurvivalProductLimit,
    /// Prespecified sequential inverse-probability regime value.
    LongitudinalIpwRegime,
    /// Prespecified sequential g-formula value from supplied conditional rewards.
    LongitudinalGFormulaRegime,
    /// Sequentially augmented regime value from supplied Q scores.
    LongitudinalSequentialDrRegime,
    /// Additive binary marginal structural model with stabilized IPTW.
    LongitudinalMarginalStructuralModel,
    /// Cross-fitted DML / AIPW average treatment effect.
    Dml,
    /// Doubly robust CATE learner (`DRLearner`).
    DrLearner,
    /// Native honest causal forest CATE.
    CausalForest,
    /// Bayesian panel difference-in-differences posterior (unsupported, uncalibrated).
    BayesianPanelDid,
    /// Bayesian simplex synthetic-control posterior (unsupported, uncalibrated).
    BayesianSyntheticControl,
    /// Bayesian fuzzy-jump and kink local-ratio posterior (unsupported, uncalibrated).
    BayesianLocalRatio,
    /// Frequentist difference-in-differences of a declared panel design (unsupported unless a
    /// coverage record names the design).
    PanelDid,
    /// Frequentist convex-donor synthetic control and synthetic difference-in-differences.
    SyntheticControl,
    /// Frequentist fuzzy-jump and kink local ratio with bias-corrected local polynomials.
    LocalRatio,
    /// Piecewise-exponential posterior of the randomized survival and restricted-mean
    /// contrast (unsupported, uncalibrated).
    BayesianPiecewiseSurvival,
    /// Frequentist empirical-distribution-function quantiles of a randomized trial's potential
    /// outcomes and their difference, with the delta-method influence interval.
    RandomizedQuantile,
    /// Dirichlet-multinomial grid-distribution posterior of the randomized potential-outcome
    /// quantiles and their difference (unsupported, uncalibrated).
    BayesianRandomizedQuantile,
    /// Per-group polynomial dose-curve posterior of a fixed group-to-dose policy value
    /// (unsupported, uncalibrated).
    BayesianDosePolicy,
    /// Posterior of the arm contrasts of a randomized trial over the trial's own units, the same
    /// target as the design-based row (unsupported, uncalibrated).
    BayesianRandomizedFinitePopulation,
    /// Posterior of the arm contrasts of a randomized trial in the population the units are
    /// sampled from (unsupported, uncalibrated).
    BayesianRandomizedSuperpopulation,
    /// Bayesian-bootstrap posterior of the complier effect under known Bernoulli encouragement
    /// (unsupported, uncalibrated).
    BayesianComplierEffect,
    /// Posterior of the switchback direct effect under a declared carryover and within-sequence
    /// dependence (unsupported, uncalibrated).
    BayesianSwitchback,
    /// Posterior of a fixed binary policy's value under known randomization (unsupported,
    /// uncalibrated).
    BayesianBinaryPolicyValue,
    /// Posterior of a prespecified sequential regime's value under known sequential
    /// randomization (unsupported, uncalibrated).
    BayesianSequentialRegimeValue,
    /// Normal interval of the observational cross-fit sequential contrast (unsupported,
    /// uncalibrated).
    SequentialCrossfitContrastWald,
    /// Modular posterior of the observational cross-fit sequential contrast (unsupported,
    /// uncalibrated).
    BayesianSequentialCrossfitContrast,
    /// Frequentist within-period history-matched contrast (unsupported, uncalibrated).
    PeriodHistoryMatching,
    /// Bayesian outcome-model effect on the treated of a period-and-history design
    /// (unsupported, uncalibrated). A model-based estimand, not a matching posterior.
    BayesianPeriodHistoryOutcomeModel,
    /// Cluster-robust Horvitz-Thompson excursion contrasts of a sequentially randomized
    /// unit-period design (unsupported, uncalibrated).
    TemporalDesignExcursion,
    /// Cluster Bayesian-bootstrap posterior of the same excursion contrasts (unsupported,
    /// uncalibrated).
    BayesianTemporalDesignExcursion,
    /// Inverse-probability weighted regime survival with a whole-procedure subject bootstrap
    /// (unsupported, uncalibrated).
    TemporalRegimeSurvival,
    /// Joint-likelihood parametric g-formula posterior of regime survival (unsupported,
    /// uncalibrated).
    BayesianTemporalRegimeSurvival,
    /// Sharp Balke-Pearl bounds on the average effect of a binary treatment under a binary
    /// instrument, with an Imbens-Manski row-bootstrap interval (unsupported, uncalibrated).
    IvBoundsSharp,
    /// Bayesian-bootstrap posterior of the same bounds' endpoints (unsupported, uncalibrated).
    BayesianIvBounds,
    /// Bernoulli ITT residualized by the pooled slope of a declared pre-assignment covariate.
    RandomizedEstimatedCupedHt,
    /// Fixed binary policy value read as the point-only evaluator reads it: the
    /// inverse-probability value minus the mean assigned cost, with the IPW row-score standard
    /// errors and pointwise intervals around it.
    RandomizedIpwPolicyNet,
    /// Fixed multi-action policy value read as the point-only evaluator reads it: the
    /// inverse-probability value minus the mean assigned cost, with the multi-action IPW
    /// row-score standard errors and pointwise intervals around it.
    RandomizedMultiActionIpwPolicyNet,
    /// Horvitz-Thompson 2x2 main effects and interaction over a four-cell multi-arm design
    /// assigned independently by row, with Young-inequality variance bounds.
    RandomizedFactorialBernoulliHt,
}
all_doc = "Every closed-set estimator, in declaration order (powers [`UnknownStrategy::expected`]).";
}

impl EstimatorId {
    /// Default response estimator for `functional` when the caller did not override it.
    #[must_use]
    pub const fn default_for_response(functional: &antecedent_core::ResponseFunctional) -> Self {
        use antecedent_core::ResponseFunctional;
        match functional {
            ResponseFunctional::MeanCurve { .. } | ResponseFunctional::PointDerivative { .. } => {
                Self::ResponseKennedyDr
            }
            ResponseFunctional::AverageDerivative { .. } => Self::ResponseRieszAde,
            ResponseFunctional::DirectionalDerivative { .. }
            | ResponseFunctional::Jacobian { .. } => Self::ResponseGamDerivative,
            ResponseFunctional::InterventionResponse { .. } => Self::ResponseInterventionGcomp,
        }
    }

    /// Pulse or sustained temporal effect procedure: sequential g-computation
    /// for a multi-step sustained schedule, otherwise the single-step Bayesian
    /// g-computation or frequentist linear adjustment.
    #[must_use]
    pub(crate) fn temporal_effect_procedure(
        query: &antecedent_core::TemporalEffectQuery,
        bayesian: bool,
    ) -> Self {
        if query.is_multi_step_sustained() {
            Self::TemporalSequentialGcomp
        } else if bayesian {
            Self::BayesianTemporalGcomp
        } else {
            Self::TemporalLinearAdjustment
        }
    }

    /// [`Self::temporal_effect_procedure`] for an inference mode.
    #[must_use]
    pub(crate) fn temporal_effect_for(
        query: &antecedent_core::TemporalEffectQuery,
        inference: &crate::InferenceMode,
    ) -> Self {
        Self::temporal_effect_procedure(
            query,
            matches!(inference, crate::InferenceMode::Bayesian(_)),
        )
    }

    /// Temporal response estimator of an inference mode.
    #[must_use]
    pub(crate) const fn temporal_response_for(inference: &crate::InferenceMode) -> Self {
        match inference {
            crate::InferenceMode::Frequentist => Self::TemporalResponseGcomp,
            crate::InferenceMode::Bayesian(_) => Self::TemporalResponseBayesian,
        }
    }

    /// Static response estimator of an inference mode: the functional's
    /// default under frequentist inference, the Bayesian response otherwise.
    #[must_use]
    pub(crate) const fn static_response_for(
        functional: &antecedent_core::ResponseFunctional,
        inference: &crate::InferenceMode,
    ) -> Self {
        use antecedent_core::ResponseFunctional;
        match inference {
            crate::InferenceMode::Frequentist => Self::default_for_response(functional),
            // A Bayesian derivative keeps the derivative estimator's id, as on a Dag: the
            // posterior is read from the same local fit, not from the Bayesian level curve.
            crate::InferenceMode::Bayesian(_) => match functional {
                ResponseFunctional::AverageDerivative { .. }
                | ResponseFunctional::PointDerivative { .. }
                | ResponseFunctional::DirectionalDerivative { .. }
                | ResponseFunctional::Jacobian { .. } => Self::default_for_response(functional),
                _ => Self::ResponseBayesian,
            },
        }
    }

    /// Temporal mediation estimator of an inference mode.
    #[must_use]
    pub(crate) const fn temporal_mediation_for(inference: &crate::InferenceMode) -> Self {
        match inference {
            crate::InferenceMode::Frequentist => Self::TemporalMediation,
            crate::InferenceMode::Bayesian(_) => Self::BayesianTemporalMediation,
        }
    }
}

/// Per-estimator data-only facts backing [`EstimatorId::as_str`],
/// [`EstimatorId::parallel_task_dimension`], [`EstimatorId::kernel_label`], and
/// `estimate_provenance_step`.
///
/// What each estimator estimates (query kinds, inference mode, design variants) is its
/// [`super::EstimatorTarget`], the sibling exhaustive table `estimator_target` in `targets.rs`.
///
/// The static-ATE identifier allow-list is [`Self::compatible`]. Fit dispatch in
/// [`estimate_static_effect`] / [`estimate_static_effect_default`] and
/// [`estimand_compatible_with_estimator`] stay exhaustive `match`es.
pub(super) struct EstimatorData {
    name: &'static str,
    parallel_task_dimension: &'static str,
    kernel_label: &'static str,
    pub(super) provenance: (&'static str, &'static str),
    /// Identifiers [`validate_static_pair`] accepts with this estimator.
    compatible: &'static [IdentifierId],
    /// How the estimator composes with a declared missing-data policy.
    missing: MissingCompatibility,
    /// Whether the estimator-family sealer seals a study that resolves to this estimator.
    sealing: FamilySealing,
}

/// Whether the estimator-family sealer (the last route sealer, which seals a study to the
/// lowered program of its plan through the shared route executors) seals a study that
/// resolves to an estimator, and why. The retained-route gate checks the declaration
/// against the specialised sealers: one declared [`Self::Specialised`] must be named by a
/// specialised sealer, one declared [`Self::Residual`] must not be.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FamilySealing {
    /// A specialised sealer serves every shape of this estimator; the family sealer does not
    /// admit it.
    Specialised,
    /// No specialised sealer names this estimator; the family sealer seals it, for the
    /// stated reason.
    Residual(&'static str),
    /// A specialised sealer admits some shapes of this estimator; the shapes it declines, as
    /// stated, fall to the family sealer.
    DeclinedShapes(&'static str),
}

impl FamilySealing {
    /// Whether the family sealer admits a study resolving to the estimator.
    #[must_use]
    pub(crate) const fn family_admits(self) -> bool {
        !matches!(self, Self::Specialised)
    }

    /// Why the family sealer admits the estimator, if it does.
    #[must_use]
    #[allow(dead_code, reason = "read by the sealing tests")]
    pub(crate) const fn reason(self) -> Option<&'static str> {
        match self {
            Self::Specialised => None,
            Self::Residual(reason) | Self::DeclinedShapes(reason) => Some(reason),
        }
    }
}

const LEARNER_OR_MATCHING: &str = "a learner or matching estimator no cell sealer names: the adjustment sealers admit only the checked linear, GLM, propensity and AIPW estimators, and this one runs from the shared static executor";
const NO_CELL_SEALER: &str = "no cell sealer names this estimator; it runs from the shared static executor under the lowered program of its plan";
const SPECIALIST_BY_SHAPE: &str = "the specialist sealer admits these by study shape and the Bayesian prior, not by estimator id; the id is not named in any sealer";
const NO_TEMPORAL_SEALER: &str = "no temporal sealer names this estimator: the temporal sealers admit the pulse and sustained DAG configurations they check, and this one runs from the shared temporal executor";
const TRANSPORT_DECLINED: &str = "the transport sealer admits an explicit or accepted Dag or Admg transport study with a retained sID proof, the supplied trial columns and no graph posterior; a transport study over a graph posterior runs from the shared posterior executor under the lowered program of its plan";
const INTERFERENCE_DECLINED: &str = "the interference sealer admits an explicit or accepted Dag interference study over a fixed network with no graph posterior, tiers or custom validators; an interference study over a graph posterior runs from the shared posterior executor under the lowered program of its plan";

/// How an estimator composes with a declared missing-data policy.
///
/// Every estimator fits the rows its route's selection policy keeps: the route family's
/// policies (`error`, `complete_case`, inverse-probability weighting, the panel restrictions)
/// select or weight rows before the fit, whichever estimator runs. Multiple imputation is
/// different: it runs the estimator on every completed table and pools the fits, which is
/// defined only for an estimator whose fit is a point and a variance (Rubin's rules) or
/// posterior draws (stacking) under the inference mode the study runs.
#[derive(Clone, Copy, Debug)]
pub(crate) enum MissingCompatibility {
    /// Runs on the rows the route's selection policy keeps; its fits are not pooled across
    /// imputations.
    RowSelection,
    /// Also pooled across the data multiple imputation completes.
    Pooled(ImputationPooling),
}

/// Where and how an estimator's fits are pooled under multiple imputation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImputationPooling {
    /// The completed data the estimator runs on.
    pub(crate) data: ImputedData,
    /// The inference modes whose fits are pooled.
    pub(crate) inference: InferenceTarget,
    /// Query kinds outside the estimator's declared target on which a route reports this
    /// estimator's fit, and so pools it.
    pub(crate) reported_on: &'static [CausalQueryKind],
}

/// The data multiple imputation completes for an estimator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ImputedData {
    /// Missing cells of a row table, drawn by the tabular imputation model.
    Rows,
    /// Missing time points of a single series, drawn by the lagged imputation model.
    Series,
}

const ROW_SELECTION: MissingCompatibility = MissingCompatibility::RowSelection;

const fn pooled_rows(inference: InferenceTarget) -> MissingCompatibility {
    MissingCompatibility::Pooled(ImputationPooling {
        data: ImputedData::Rows,
        inference,
        reported_on: &[],
    })
}

const fn pooled_series(inference: InferenceTarget) -> MissingCompatibility {
    MissingCompatibility::Pooled(ImputationPooling {
        data: ImputedData::Series,
        inference,
        reported_on: &[],
    })
}

/// AIPW pools its frequentist fit on the average effect it targets, and on a conditional
/// effect whose route fits AIPW scores and reports `aipw`.
const AIPW_POOLING: MissingCompatibility = MissingCompatibility::Pooled(ImputationPooling {
    data: ImputedData::Rows,
    inference: InferenceTarget::Frequentist,
    reported_on: &[CausalQueryKind::ConditionalEffect],
});

const ADJUSTMENT: &[IdentifierId] = &[
    IdentifierId::BackdoorAdjustment,
    IdentifierId::BackdoorEfficient,
    IdentifierId::GeneralizedAdjustment,
    IdentifierId::Auto,
];
const BACKDOOR_AND_AUTO: &[IdentifierId] =
    &[IdentifierId::BackdoorAdjustment, IdentifierId::BackdoorEfficient, IdentifierId::Auto];
const FRONTDOOR_AND_AUTO: &[IdentifierId] = &[IdentifierId::Frontdoor, IdentifierId::Auto];
const IV_AND_AUTO: &[IdentifierId] = &[IdentifierId::Iv, IdentifierId::Auto];
const RD: &[IdentifierId] = &[IdentifierId::RdSharp];
const RD_AND_AUTO: &[IdentifierId] = &[IdentifierId::RdSharp, IdentifierId::Auto];
const INTERFERENCE: &[IdentifierId] = &[IdentifierId::InterferenceDesign];
const RANDOMIZED: &[IdentifierId] = &[IdentifierId::RandomizedDesign];
const DOSE: &[IdentifierId] = &[IdentifierId::ContinuousDoseExchangeability];
const GENERAL_ID: &[IdentifierId] = &[IdentifierId::GeneralId];
const NONE: &[IdentifierId] = &[];

// Keeping this as an exhaustive `match` rather than an indexed table preserves the compile
// error when a new variant is added and its row is forgotten.
#[allow(
    clippy::too_many_lines,
    reason = "one data row per EstimatorId in an exhaustive match; each row is independent, so the length is the variant count"
)]
pub(super) const fn estimator_data(id: EstimatorId) -> EstimatorData {
    match id {
        EstimatorId::LinearAdjustmentAte => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the linear sealer admits a Frequentist DAG ATE with an identification cache and a retainable plain linear query (compiled_linear::can_retain); a CPDAG, PAG or mixed cell, a tiered or graph-posterior study, a query the compiled linear product cannot retain and a Bayesian study fall here",
            ),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: ADJUSTMENT,
            name: "linear.adjustment.ate",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "ols.faer",
            provenance: ("estimate.linear_adjustment", "estimate.linear_adjustment_ate"),
        },
        EstimatorId::PropensityWeighting => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the propensity sealer admits a Frequentist DAG ATE with a Mean functional, no custom validators, no tiers, explicit or accepted structure, a None, Cheap, PlaceboAndRcc or Full suite and no spec excluding undeclared levels; a declared level exclusion, another refuter suite, custom validators, a tiered study, another functional and a Bayesian study fall here",
            ),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: ADJUSTMENT,
            name: "propensity.weighting",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "ipw",
            provenance: ("estimate.propensity", "estimate.propensity_weighting"),
        },
        EstimatorId::PropensityMatching => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the propensity sealer admits a Frequentist DAG ATE with a Mean functional, no custom validators, no tiers, explicit or accepted structure, a None, Cheap, PlaceboAndRcc or Full suite and no spec excluding undeclared levels; the others fall here",
            ),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: ADJUSTMENT,
            name: "propensity.matching",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "matching",
            provenance: ("estimate.propensity", "estimate.propensity_matching"),
        },
        EstimatorId::PropensityStratification => EstimatorData {
            sealing: FamilySealing::Residual(LEARNER_OR_MATCHING),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: ADJUSTMENT,
            name: "propensity.stratification",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "propensity.stratification",
            provenance: ("estimate.propensity", "estimate.propensity_stratification"),
        },
        EstimatorId::DistanceMatching => EstimatorData {
            sealing: FamilySealing::Residual(LEARNER_OR_MATCHING),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: ADJUSTMENT,
            name: "distance.matching",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "matching",
            provenance: ("estimate.matching", "estimate.distance_matching"),
        },
        EstimatorId::Aipw => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the AIPW sealer admits a mean ATE on a DAG, or on a co-determined tiered ADMG, with a Mean functional over all observed units, distinct numeric arms, no spec excluding undeclared levels, Frequentist inference and an overlap policy requiring diagnostics; a Bayesian study, a CPDAG, PAG or mixed cell, another target population or functional, and a trimmed-overlap fit fall here",
            ),
            missing: AIPW_POOLING,
            compatible: ADJUSTMENT,
            name: "aipw",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "aipw",
            provenance: same_step("estimate.aipw"),
        },
        EstimatorId::GlmAdjustment => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the GLM sealer admits a Frequentist DAG ATE with a Mean functional, a treatment-only intervention, no custom validators, no tiers and explicit or accepted structure; another functional, a non-treatment intervention, custom validators and a Bayesian study fall here",
            ),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: ADJUSTMENT,
            name: "glm.adjustment",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "glm.logit",
            provenance: ("estimate.glm_adjustment", "estimate.glm_adjustment_ate"),
        },
        EstimatorId::FrontDoorTwoStage => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the front-door sealer admits a Frequentist DAG ATE with a Mean functional over all observed units; another target population or functional, a Bayesian study and a non-DAG cell fall here",
            ),
            missing: ROW_SELECTION,
            compatible: FRONTDOOR_AND_AUTO,
            name: "frontdoor.linear_two_stage",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "frontdoor.linear_two_stage",
            provenance: ("estimate.frontdoor", "estimate.frontdoor_two_stage"),
        },
        EstimatorId::FrontDoorFunctional => EstimatorData {
            sealing: FamilySealing::Residual(NO_CELL_SEALER),
            missing: ROW_SELECTION,
            compatible: FRONTDOOR_AND_AUTO,
            name: "frontdoor.functional",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "frontdoor.functional",
            provenance: same_step("estimate.frontdoor_functional"),
        },
        EstimatorId::IvWald => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the IV sealer admits Wald only for a Frequentist DAG ATE; a Bayesian study and a non-DAG cell fall here",
            ),
            missing: ROW_SELECTION,
            compatible: IV_AND_AUTO,
            name: "iv.wald",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "iv.wald",
            provenance: ("estimate.iv", "estimate.wald_iv"),
        },
        EstimatorId::Iv2Sls => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the IV sealer admits two-stage least squares only for a Frequentist DAG ATE whose instrument is a binary 0/1 column matching the checked Wald functional; a continuous or multi-valued instrument (the preparation refuses it as unsupported) and a Bayesian study fall here",
            ),
            missing: ROW_SELECTION,
            compatible: IV_AND_AUTO,
            name: "iv.2sls",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "2sls",
            provenance: ("estimate.iv", "estimate.two_stage_least_squares"),
        },
        EstimatorId::BayesianIvJointLinear => EstimatorData {
            sealing: FamilySealing::Residual(SPECIALIST_BY_SHAPE),
            missing: ROW_SELECTION,
            compatible: IV_AND_AUTO,
            name: "iv.bayesian_joint_linear",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian_iv.joint_fixed_loading",
            provenance: ("estimate.bayesian_iv", "estimate.bayesian_iv_joint_fixed_loading"),
        },
        EstimatorId::RdSharp => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the sharp-RD sealer admits a Frequentist DAG ATE with an RD configuration, no custom validators, explicit or accepted structure and a None, Cheap, PlaceboAndRcc or Full suite; a study without the configuration, with custom validators or tiers and any Bayesian study fall here",
            ),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: RD,
            name: "rd.sharp",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "rd.local_linear",
            provenance: ("estimate.rd", "estimate.rd_sharp"),
        },
        EstimatorId::BayesianRdLocalLinear => EstimatorData {
            sealing: FamilySealing::Residual(SPECIALIST_BY_SHAPE),
            missing: pooled_rows(InferenceTarget::Bayesian),
            compatible: RD_AND_AUTO,
            name: "rd.bayesian_local_linear",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian_rd.local_linear",
            provenance: ("estimate.bayesian_rd", "estimate.bayesian_rd_local_linear"),
        },
        EstimatorId::BayesianConditional => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the Bayesian conditional sealer admits a Bayesian DAG conditional effect with an identification cache, no custom validators, explicit or accepted structure and a None, Cheap or Full suite; a CPDAG, PAG or mixed conditional cell, custom validators and tiered studies fall here",
            ),
            missing: pooled_rows(InferenceTarget::Bayesian),
            compatible: ADJUSTMENT,
            name: "conditional.bayesian",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian.conditional",
            provenance: same_step("estimate.bayesian_conditional"),
        },
        EstimatorId::BayesianGcomp => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the Bayesian g-computation sealer admits a Bayesian DAG ATE with an identification cache, a Mean functional and an all, treated or untreated population; another functional or population, and a cell that is not a DAG ATE, fall here",
            ),
            missing: pooled_rows(InferenceTarget::Bayesian),
            compatible: ADJUSTMENT,
            name: "bayesian.gcomp",
            parallel_task_dimension: "analysis",
            kernel_label: "ols.faer",
            provenance: same_step("estimate.bayesian_gcomp"),
        },
        EstimatorId::BayesianBasisGcomp => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the Bayesian basis sealer admits a Bayesian explicit-DAG ATE with no refuter suite, no custom validators, no tiers and no graph posterior; an accepted structure, a refuter suite, custom validators and any Frequentist study fall here",
            ),
            missing: ROW_SELECTION,
            compatible: ADJUSTMENT,
            name: "bayesian.basis.gcomp",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian_basis_gcomp.quadratic_tz_z2",
            provenance: same_step("estimate.bayesian_basis_gcomp"),
        },
        EstimatorId::BayesianRobustAte => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the Bayesian robust-ATE sealer admits a Bayesian explicit-DAG ATE with no refuter suite, no custom validators, no tiers and no graph posterior; an accepted structure, a refuter suite and custom validators fall here",
            ),
            missing: ROW_SELECTION,
            compatible: BACKDOOR_AND_AUTO,
            name: "bayesian.robust_ate",
            parallel_task_dimension: "bootstrap.draw",
            kernel_label: "bayesian_bootstrap.aipw",
            provenance: same_step("estimate.bayesian_robust_ate"),
        },
        EstimatorId::TemporalSequentialGcomp => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "temporal.sequential.gcomp",
            parallel_task_dimension: "mechanism",
            kernel_label: "ols.faer.temporal.sequential",
            provenance: same_step("estimate.temporal_sequential"),
        },
        EstimatorId::TemporalLinearAdjustment => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: pooled_series(InferenceTarget::Frequentist),
            compatible: NONE,
            name: "temporal.linear.adjustment",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "ols.faer.temporal",
            provenance: ("estimate.temporal_linear", "estimate.temporal_linear_adjustment"),
        },
        EstimatorId::BayesianTemporalGcomp => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: pooled_series(InferenceTarget::Bayesian),
            compatible: NONE,
            name: "bayesian.temporal.gcomp",
            parallel_task_dimension: "analysis",
            kernel_label: "ols.faer.temporal",
            provenance: ("estimate.bayesian_temporal_gcomp", "estimate.bayesian.temporal.gcomp"),
        },
        EstimatorId::TemporalGlmLinkContrast => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "temporal.glm_link_contrast",
            parallel_task_dimension: "analysis",
            kernel_label: "glm.faer.temporal.link_contrast",
            provenance: (
                "estimate.temporal_glm_link_contrast",
                "estimate.temporal.glm_link_contrast",
            ),
        },
        EstimatorId::TemporalLaggedInstrument => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "temporal.lagged_instrument",
            parallel_task_dimension: "analysis",
            kernel_label: "iv.wald.temporal",
            provenance: (
                "estimate.temporal_lagged_instrument",
                "estimate.temporal.lagged_instrument",
            ),
        },
        EstimatorId::BayesianTemporalLaggedInstrument => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "bayesian.temporal.lagged_instrument",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian.iv.reduced_form_ratio.temporal",
            provenance: (
                "estimate.bayesian_temporal_lagged_instrument",
                "estimate.bayesian.temporal.lagged_instrument",
            ),
        },
        EstimatorId::BayesianTemporalGlmLinkContrast => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "bayesian.temporal.glm_link_contrast",
            parallel_task_dimension: "analysis",
            kernel_label: "laplace.temporal.link_contrast",
            provenance: (
                "estimate.bayesian_temporal_glm_link_contrast",
                "estimate.bayesian.temporal.glm_link_contrast",
            ),
        },
        EstimatorId::BayesianTemporalWhiteInnovation => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "bayesian.temporal.white_innovation_linear",
            parallel_task_dimension: "analysis",
            kernel_label: "ols.faer.temporal.white_innovation",
            provenance: (
                "estimate.bayesian_temporal_white_innovation",
                "estimate.bayesian.temporal.white_innovation_linear",
            ),
        },
        EstimatorId::FunctionalDistribution => EstimatorData {
            sealing: FamilySealing::Residual(NO_CELL_SEALER),
            missing: pooled_rows(InferenceTarget::Both),
            compatible: NONE,
            name: "functional.distribution",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "functional.distribution",
            provenance: same_step("estimate.functional_distribution"),
        },
        EstimatorId::StaticMediationLinear => EstimatorData {
            sealing: FamilySealing::Residual(NO_CELL_SEALER),
            missing: pooled_rows(InferenceTarget::Both),
            compatible: NONE,
            name: "mediation.linear",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "ols.faer.mediation",
            provenance: same_step("estimate.mediation.linear"),
        },
        EstimatorId::FunctionalEffect => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the functional-effect sealer admits a Mean ATE or conditional effect over all observed units on a mixed ADMG whose estimand is general-ID with no graph posterior and no tiers; another functional or population, a DAG cell and a study whose estimand is not general-ID fall here",
            ),
            missing: ROW_SELECTION,
            compatible: GENERAL_ID,
            name: "functional.effect",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "functional.effect",
            provenance: same_step("estimate.functional_effect"),
        },
        EstimatorId::ConditionalLinearAdjustment => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the conditional sealer admits a Frequentist conditional effect with exactly one effect modifier, no custom validators, explicit or accepted structure, a None, Cheap or Full refuter suite and its class proof; a multi-modifier query, custom validators, another refuter suite and a cell whose class proof is missing fall here",
            ),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: ADJUSTMENT,
            name: "conditional.linear.adjustment",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "ols.faer.conditional",
            provenance: ("estimate.conditional_linear", "estimate.conditional_linear_adjustment"),
        },
        EstimatorId::BayesianTemporalMediation => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: pooled_series(InferenceTarget::Bayesian),
            compatible: NONE,
            name: "temporal.mediation.bayesian",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian.gaussian",
            provenance: (
                "estimate.bayesian_temporal_mediation",
                "estimate.bayesian_temporal_mediation",
            ),
        },
        EstimatorId::ResponseBayesian => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the static DAG response sealer admits this estimator for a Bayesian complete-observation all-observed Mean query with no custom validators and, for a mean curve, no refuter suite; an intervention response under another suite, tiers, a temporal query and a CPDAG or PAG response cell fall here",
            ),
            missing: pooled_rows(InferenceTarget::Bayesian),
            compatible: NONE,
            name: "response.bayesian",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian.gaussian",
            provenance: same_step("estimate.response.bayesian"),
        },
        EstimatorId::TemporalResponseBayesian => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "response.temporal.bayesian",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian.gaussian",
            provenance: (
                "estimate.response.temporal.bayesian",
                "estimate.response.temporal.bayesian",
            ),
        },
        EstimatorId::TemporalMediation => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: pooled_series(InferenceTarget::Frequentist),
            compatible: NONE,
            name: "temporal.mediation",
            parallel_task_dimension: "bootstrap.replicate",
            kernel_label: "ols.faer.temporal",
            provenance: same_step("estimate.temporal_mediation"),
        },
        EstimatorId::ResponseKennedyDr => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the static DAG response sealer admits this estimator only for a Frequentist mean curve with no refuter suite, no custom validators, a complete observation, an all-observed Mean query and a DAG; an intervention response, a refuter suite, custom validators, tiers and a CPDAG or PAG response cell fall here",
            ),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: NONE,
            name: "response.kennedy_dr",
            parallel_task_dimension: "crossfit.fold",
            kernel_label: "response.kennedy_dr.gam",
            provenance: same_step("estimate.response.kennedy_dr"),
        },
        EstimatorId::ResponseRieszAde => EstimatorData {
            sealing: FamilySealing::Residual(NO_CELL_SEALER),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: NONE,
            name: "response.riesz_ade",
            parallel_task_dimension: "crossfit.fold",
            kernel_label: "response.riesz_ade.gam",
            provenance: same_step("estimate.response.riesz_ade"),
        },
        EstimatorId::ResponseGamDerivative => EstimatorData {
            sealing: FamilySealing::Residual(NO_CELL_SEALER),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: NONE,
            name: "response.gam_derivative",
            parallel_task_dimension: "outcome",
            kernel_label: "response.gam.derivative",
            provenance: same_step("estimate.response.gam_derivative"),
        },
        EstimatorId::ResponseInterventionGcomp => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the static DAG response sealer admits this estimator only for a Frequentist intervention response with a complete observation, an all-observed Mean query and no custom validators; a mean curve, tiers and a CPDAG or PAG response cell fall here",
            ),
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: NONE,
            name: "response.intervention_gcomp",
            parallel_task_dimension: "intervention",
            kernel_label: "response.gam.intervention_gcomp",
            provenance: (
                "estimate.response.intervention_gcomp",
                "estimate.response.intervention_gcomp",
            ),
        },
        EstimatorId::CellAipw => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the cell-AIPW sealer admits a Frequentist DAG response or co-determined joint cell with no custom validators, no shared batch design and no continuous cell; a Bayesian study, a study with custom validators, a shared batch design or a continuous cell, and a non-explicit, non-accepted structure fall here",
            ),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "cell.aipw",
            parallel_task_dimension: "cell",
            kernel_label: "aipw.cell",
            provenance: same_step("estimate.cell.aipw"),
        },
        EstimatorId::TemporalResponseGcomp => EstimatorData {
            sealing: FamilySealing::Residual(NO_TEMPORAL_SEALER),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "temporal.response.gcomp",
            parallel_task_dimension: "horizon",
            kernel_label: "ols.faer.temporal.response",
            provenance: same_step("estimate.temporal_response.gcomp"),
        },
        EstimatorId::GcmFit => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the counterfactual, attribution and simulation sealers admit a supplied or accepted DAG; a counterfactual on a CPDAG runs the per-unit route on every DAG completion from the shared static executor, under the lowered program of its plan",
            ),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "gcm.fit",
            parallel_task_dimension: "analysis",
            kernel_label: "gcm.aap",
            provenance: same_step("estimate.gcm.fit"),
        },
        EstimatorId::GcmFitBayesian => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "gcm.fit.bayesian",
            parallel_task_dimension: "analysis",
            kernel_label: "gcm.attribution.bayesian",
            provenance: same_step("estimate.gcm.fit.bayesian"),
        },
        EstimatorId::GcmAttributionBayesian => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "gcm.attribution.bayesian",
            parallel_task_dimension: "analysis",
            kernel_label: "gcm.attribution.bayesian",
            provenance: same_step("estimate.gcm.attribution.bayesian"),
        },
        EstimatorId::TransportTrialIpw => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(TRANSPORT_DECLINED),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "transport.trial_ipw",
            parallel_task_dimension: "analysis",
            kernel_label: "transport.trial_ipw",
            provenance: same_step("estimate.transport.trial_ipw"),
        },
        EstimatorId::TransportTrialBayesianBootstrap => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(TRANSPORT_DECLINED),
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "transport.trial_bayesian_bootstrap",
            parallel_task_dimension: "analysis",
            kernel_label: "transport.trial_bayesian_bootstrap",
            provenance: (
                "estimate.transport.trial_bayesian_bootstrap",
                "estimate.transport.trial_bayesian_bootstrap",
            ),
        },
        EstimatorId::InterferenceHtHajek => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(INTERFERENCE_DECLINED),
            missing: ROW_SELECTION,
            compatible: INTERFERENCE,
            name: "interference.ht_hajek",
            parallel_task_dimension: "analysis",
            kernel_label: "interference.ht_hajek",
            provenance: same_step("estimate.interference.ht_hajek"),
        },
        EstimatorId::InterferenceClusterNeyman => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(INTERFERENCE_DECLINED),
            missing: ROW_SELECTION,
            compatible: INTERFERENCE,
            name: "interference.cluster_neyman",
            parallel_task_dimension: "analysis",
            kernel_label: "interference.cluster_neyman",
            provenance: (
                "estimate.interference.cluster_neyman",
                "estimate.interference.cluster_neyman",
            ),
        },
        EstimatorId::InterferenceSaturationExact => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(INTERFERENCE_DECLINED),
            missing: ROW_SELECTION,
            compatible: INTERFERENCE,
            name: "interference.saturation_exact",
            parallel_task_dimension: "analysis",
            kernel_label: "interference.saturation_exact",
            provenance: (
                "estimate.interference.saturation_exact",
                "estimate.interference.saturation_exact",
            ),
        },
        EstimatorId::InterferenceObservationalIpw => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(INTERFERENCE_DECLINED),
            missing: ROW_SELECTION,
            compatible: INTERFERENCE,
            name: "interference.observational_ipw",
            parallel_task_dimension: "analysis",
            kernel_label: "interference.observational_ipw",
            provenance: (
                "estimate.interference.observational_ipw",
                "estimate.interference.observational_ipw",
            ),
        },
        EstimatorId::InterferenceBayesianGaussian => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(INTERFERENCE_DECLINED),
            missing: ROW_SELECTION,
            compatible: INTERFERENCE,
            name: "interference.bayesian_gaussian",
            parallel_task_dimension: "analysis",
            kernel_label: "interference.bayesian_gaussian",
            provenance: (
                "estimate.interference.bayesian_gaussian",
                "estimate.interference.bayesian_gaussian",
            ),
        },
        EstimatorId::InterferenceClusterBayesianBootstrap => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(INTERFERENCE_DECLINED),
            missing: ROW_SELECTION,
            compatible: INTERFERENCE,
            name: "interference.cluster_bayesian_bootstrap",
            parallel_task_dimension: "analysis",
            kernel_label: "interference.cluster_bayesian_bootstrap",
            provenance: (
                "estimate.interference.cluster_bayesian_bootstrap",
                "estimate.interference.cluster_bayesian_bootstrap",
            ),
        },
        EstimatorId::BayesianComplierEffect => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: pooled_rows(InferenceTarget::Bayesian),
            compatible: RANDOMIZED,
            name: "bayesian.complier_effect",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian.complier_effect",
            provenance: same_step("estimate.bayesian_complier_effect"),
        },
        EstimatorId::RandomizedHt => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: RANDOMIZED,
            name: "randomized.ht_itt",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.ht_itt",
            provenance: same_step("estimate.randomized.ht_itt"),
        },
        EstimatorId::ContinuousDoseKernel => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: DOSE,
            name: "policy.triangular_kernel_inverse_density",
            parallel_task_dimension: "analysis",
            kernel_label: "policy.triangular_kernel_inverse_density",
            provenance: same_step("estimate.policy.continuous_dose"),
        },
        EstimatorId::RandomizedFixedCupedHt => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: RANDOMIZED,
            name: "randomized.fixed_cuped_ht_itt",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.fixed_cuped_ht_itt",
            provenance: (
                "estimate.randomized.fixed_cuped_ht_itt",
                "estimate.randomized.fixed_cuped_ht_itt",
            ),
        },
        EstimatorId::RandomizedEstimatedCupedHt => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: RANDOMIZED,
            name: "randomized.estimated_cuped_ht_itt",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.estimated_cuped_ht_itt",
            provenance: same_step("estimate.randomized.estimated_cuped_ht_itt"),
        },
        EstimatorId::RandomizedClusterFixedCuped => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "randomized.cluster_fixed_cuped_itt",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.cluster_fixed_cuped_itt",
            provenance: same_step("estimate.randomized.cluster_fixed_cuped_itt"),
        },
        EstimatorId::RandomizedClusterEstimatedCuped => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "randomized.cluster_estimated_cuped_itt",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.cluster_estimated_cuped_itt",
            provenance: same_step("estimate.randomized.cluster_estimated_cuped_itt"),
        },
        EstimatorId::RandomizedAncova => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: RANDOMIZED,
            name: "randomized.ancova_itt",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.ancova_itt",
            provenance: same_step("estimate.randomized.ancova_itt"),
        },
        EstimatorId::RandomizedWaldCace => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: RANDOMIZED,
            name: "randomized.wald_cace_late",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.wald_cace_late",
            provenance: (
                "estimate.randomized.wald_cace_late",
                "estimate.randomized.wald_cace_late",
            ),
        },
        EstimatorId::RandomizedSwitchbackHt => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: RANDOMIZED,
            name: "randomized.switchback_ht_itt",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.switchback_ht_itt",
            provenance: (
                "estimate.randomized.switchback_ht_itt",
                "estimate.randomized.switchback_ht_itt",
            ),
        },
        EstimatorId::RandomizedNeyman => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: pooled_rows(InferenceTarget::Frequentist),
            compatible: RANDOMIZED,
            name: "randomized.neyman_itt",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.neyman_itt",
            provenance: same_step("estimate.randomized.neyman_itt"),
        },
        EstimatorId::RandomizedDrPolicy => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "randomized.dr_policy",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.dr_policy",
            provenance: (
                "estimate.policy_value.doubly_robust",
                "estimate.policy_value.doubly_robust",
            ),
        },
        EstimatorId::RandomizedIpwPolicy => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "randomized.ipw_policy",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.ipw_policy",
            provenance: same_step("estimate.policy_value.ipw"),
        },
        EstimatorId::RandomizedMultiActionIpwPolicy => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "randomized.multi_action_ipw_policy",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.multi_action_ipw_policy",
            provenance: (
                "estimate.policy_value.multi_action_ipw",
                "estimate.policy_value.multi_action_ipw",
            ),
        },
        EstimatorId::RandomizedIpwPolicyNet => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "randomized.ipw_policy_net",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.ipw_policy_net",
            provenance: same_step("estimate.policy_value.ipw"),
        },
        EstimatorId::RandomizedMultiActionIpwPolicyNet => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "randomized.multi_action_ipw_policy_net",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.multi_action_ipw_policy_net",
            provenance: (
                "estimate.policy_value.multi_action_ipw",
                "estimate.policy_value.multi_action_ipw",
            ),
        },
        EstimatorId::RandomizedFactorialBernoulliHt => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "randomized.factorial_bernoulli_ht",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.factorial_bernoulli_ht",
            provenance: same_step("estimate.randomized.factorial_bernoulli"),
        },
        EstimatorId::RandomizedSurvivalProductLimit => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "randomized.survival_product_limit",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized.survival_product_limit",
            provenance: same_step("estimate.survival.product_limit"),
        },
        EstimatorId::LongitudinalIpwRegime => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "longitudinal.ipw_regime",
            parallel_task_dimension: "subject",
            kernel_label: "longitudinal.ipw_regime",
            provenance: same_step("estimate.longitudinal.ipw_regime"),
        },
        EstimatorId::LongitudinalGFormulaRegime => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "longitudinal.g_formula_regime",
            parallel_task_dimension: "subject",
            kernel_label: "longitudinal.g_formula_regime",
            provenance: (
                "estimate.longitudinal.g_formula_regime",
                "estimate.longitudinal.g_formula_regime",
            ),
        },
        EstimatorId::LongitudinalSequentialDrRegime => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "longitudinal.sequential_dr_regime",
            parallel_task_dimension: "subject",
            kernel_label: "longitudinal.sequential_dr_regime",
            provenance: (
                "estimate.longitudinal.sequential_dr_regime",
                "estimate.longitudinal.sequential_dr_regime",
            ),
        },
        EstimatorId::LongitudinalMarginalStructuralModel => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "longitudinal.marginal_structural_model",
            parallel_task_dimension: "subject",
            kernel_label: "longitudinal.marginal_structural_model",
            provenance: (
                "estimate.longitudinal.marginal_structural_model",
                "estimate.longitudinal.marginal_structural_model",
            ),
        },
        EstimatorId::Dml => EstimatorData {
            sealing: FamilySealing::Residual(LEARNER_OR_MATCHING),
            missing: ROW_SELECTION,
            compatible: ADJUSTMENT,
            name: "dml",
            parallel_task_dimension: "crossfit.fold",
            kernel_label: "dml",
            provenance: same_step("estimate.dml"),
        },
        EstimatorId::DrLearner => EstimatorData {
            sealing: FamilySealing::Residual(LEARNER_OR_MATCHING),
            missing: ROW_SELECTION,
            compatible: ADJUSTMENT,
            name: "dr.learner",
            parallel_task_dimension: "crossfit.fold",
            kernel_label: "dr.learner",
            provenance: same_step("estimate.dr.learner"),
        },
        EstimatorId::CausalForest => EstimatorData {
            sealing: FamilySealing::Residual(LEARNER_OR_MATCHING),
            missing: ROW_SELECTION,
            compatible: ADJUSTMENT,
            name: "causal.forest",
            parallel_task_dimension: "forest.tree",
            kernel_label: "causal.forest",
            provenance: same_step("estimate.causal.forest"),
        },
        EstimatorId::BayesianPanelDid => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "bayesian.panel_did",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian_did.normal_inverse_gamma",
            provenance: same_step("estimate.bayesian_panel_did"),
        },
        EstimatorId::BayesianSyntheticControl => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "bayesian.synthetic_control",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian_synthetic_control.pairwise_metropolis",
            provenance: same_step("estimate.bayesian_synthetic_control"),
        },
        EstimatorId::BayesianBinaryPolicyValue => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "bayesian.binary_policy_value",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian.binary_policy_value",
            provenance: same_step("estimate.bayesian_binary_policy_value"),
        },
        EstimatorId::BayesianSequentialRegimeValue => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "bayesian.sequential_regime_value",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian.sequential_regime_value",
            provenance: same_step("estimate.bayesian_sequential_regime_value"),
        },
        EstimatorId::BayesianPiecewiseSurvival => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "bayesian.piecewise_survival",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian_survival.piecewise_exponential_gamma",
            provenance: same_step("estimate.bayesian_piecewise_survival"),
        },
        EstimatorId::RandomizedQuantile => EstimatorData {
            sealing: FamilySealing::DeclinedShapes(
                "the randomized-effect sealer admits a randomized-trial study (structure source RandomizedTrial) with no graph posterior, tiered background or split; the quantile contrast on a declared or accepted DAG, Frequentist or Bayesian, is no randomized-trial study and falls here, running from the shared static executor under the lowered program of its plan",
            ),
            missing: ROW_SELECTION,
            compatible: BACKDOOR_AND_AUTO,
            name: "randomized.quantile",
            parallel_task_dimension: "analysis",
            kernel_label: "randomized_quantile.empirical_cdf_inversion",
            provenance: same_step("design_based.randomized_quantile_grid"),
        },
        EstimatorId::BayesianRandomizedQuantile => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: BACKDOOR_AND_AUTO,
            name: "bayesian.randomized_quantile",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian_quantile.dirichlet_grid_inversion",
            provenance: same_step("estimate.bayesian_randomized_quantile"),
        },
        EstimatorId::BayesianDosePolicy => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: DOSE,
            name: "bayesian.continuous_dose_policy",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian_dose_policy.group_polynomial_conjugate",
            provenance: same_step("estimate.bayesian_continuous_dose_policy"),
        },
        EstimatorId::PeriodHistoryMatching => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "matching.period_history_contrast",
            parallel_task_dimension: "analysis",
            kernel_label: "matching.period_history_contrast",
            provenance: same_step("estimate.period_history_matching"),
        },
        EstimatorId::BayesianPeriodHistoryOutcomeModel => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "bayesian.period_history_outcome_model",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian_gaussian.period_history_outcome_model",
            provenance: same_step("estimate.bayesian_period_history_outcome_model"),
        },
        EstimatorId::TemporalDesignExcursion => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "temporal_design.excursion",
            parallel_task_dimension: "analysis",
            kernel_label: "temporal_design.cluster_ratio_ht",
            provenance: same_step("estimate.temporal_design_excursion"),
        },
        EstimatorId::BayesianTemporalDesignExcursion => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "bayesian.temporal_design.excursion",
            parallel_task_dimension: "analysis",
            kernel_label: "temporal_design.cluster_bayesian_bootstrap",
            provenance: same_step("estimate.bayesian_temporal_design_excursion"),
        },
        EstimatorId::TemporalRegimeSurvival => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "temporal_design.regime_survival",
            parallel_task_dimension: "analysis",
            kernel_label: "temporal_design.ipw_hazard_subject_bootstrap",
            provenance: same_step("estimate.temporal_regime_survival"),
        },
        EstimatorId::BayesianTemporalRegimeSurvival => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "bayesian.temporal_design.regime_survival",
            parallel_task_dimension: "analysis",
            kernel_label: "temporal_design.joint_likelihood_g_formula",
            provenance: same_step("estimate.bayesian_temporal_regime_survival"),
        },
        EstimatorId::IvBoundsSharp => EstimatorData {
            sealing: FamilySealing::Residual(NO_CELL_SEALER),
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "iv_bounds.balke_pearl",
            parallel_task_dimension: "analysis",
            kernel_label: "iv_bounds.balke_pearl_row_bootstrap",
            provenance: same_step("estimate.iv_bounds_sharp"),
        },
        EstimatorId::BayesianIvBounds => EstimatorData {
            sealing: FamilySealing::Residual(NO_CELL_SEALER),
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "bayesian.iv_bounds.endpoint_bootstrap",
            parallel_task_dimension: "analysis",
            kernel_label: "iv_bounds.bayesian_bootstrap_endpoints",
            provenance: same_step("estimate.bayesian_iv_bounds"),
        },
        EstimatorId::SequentialCrossfitContrastWald => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "sequential.crossfit_contrast.wald",
            parallel_task_dimension: "crossfit.fold",
            kernel_label: "sequential.crossfit_contrast",
            provenance: same_step("estimate.sequential_crossfit_contrast_wald"),
        },
        EstimatorId::BayesianSequentialCrossfitContrast => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: RANDOMIZED,
            name: "bayesian.sequential_crossfit_contrast",
            parallel_task_dimension: "crossfit.fold",
            kernel_label: "sequential.crossfit_contrast",
            provenance: same_step("estimate.bayesian_sequential_crossfit_contrast"),
        },
        EstimatorId::BayesianLocalRatio => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "bayesian.local_ratio",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian_local_ratio.joint_local_linear",
            provenance: same_step("estimate.bayesian_local_ratio"),
        },
        EstimatorId::PanelDid => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "panel_did",
            parallel_task_dimension: "analysis",
            kernel_label: "panel_did.design_based",
            provenance: same_step("estimate.panel_did"),
        },
        EstimatorId::SyntheticControl => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "synthetic_control",
            parallel_task_dimension: "analysis",
            kernel_label: "synthetic_control.convex_donor",
            provenance: same_step("estimate.synthetic_control"),
        },
        EstimatorId::LocalRatio => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: ROW_SELECTION,
            compatible: NONE,
            name: "local_ratio",
            parallel_task_dimension: "analysis",
            kernel_label: "local_ratio.bias_corrected_local_polynomial",
            provenance: same_step("estimate.local_ratio"),
        },
        EstimatorId::BayesianRandomizedFinitePopulation => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: pooled_rows(InferenceTarget::Bayesian),
            compatible: RANDOMIZED,
            name: "bayesian.randomized_finite_population",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian.randomized_arm_contrast",
            provenance: same_step("estimate.bayesian_randomized_arm_contrast"),
        },
        EstimatorId::BayesianSwitchback => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: pooled_rows(InferenceTarget::Bayesian),
            compatible: RANDOMIZED,
            name: "bayesian.switchback_effect",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian.switchback_effect",
            provenance: same_step("estimate.bayesian_switchback_effect"),
        },
        EstimatorId::BayesianRandomizedSuperpopulation => EstimatorData {
            sealing: FamilySealing::Specialised,
            missing: pooled_rows(InferenceTarget::Bayesian),
            compatible: RANDOMIZED,
            name: "bayesian.randomized_superpopulation",
            parallel_task_dimension: "analysis",
            kernel_label: "bayesian.randomized_arm_contrast",
            provenance: same_step("estimate.bayesian_randomized_arm_contrast"),
        },
    }
}

impl EstimatorId {
    /// Canonical wire id.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        estimator_data(*self).name
    }

    /// Parallel-task dimension label for physical planning.
    #[must_use]
    pub const fn parallel_task_dimension(&self) -> &'static str {
        estimator_data(*self).parallel_task_dimension
    }

    /// Dense-kernel label recorded on the physical plan.
    #[must_use]
    pub const fn kernel_label(&self) -> &'static str {
        estimator_data(*self).kernel_label
    }

    /// How the estimator composes with a declared missing-data policy.
    #[must_use]
    pub(crate) const fn missing_compatibility(self) -> MissingCompatibility {
        estimator_data(self).missing
    }

    /// Whether the estimator-family sealer seals a study that resolves to this estimator.
    #[must_use]
    pub(crate) const fn family_sealing(self) -> FamilySealing {
        estimator_data(self).sealing
    }

    /// Whether the estimator's posterior is a Dirichlet-weighted (Bayesian) bootstrap whatever
    /// `BayesianConfig::backend` says: the backend selects a parametric posterior algorithm and
    /// these estimators run none.
    #[must_use]
    pub(crate) const fn posterior_is_bayesian_bootstrap(self) -> bool {
        matches!(
            self,
            Self::BayesianRobustAte
                | Self::TransportTrialBayesianBootstrap
                | Self::InterferenceClusterBayesianBootstrap
                | Self::BayesianLocalRatio
                | Self::BayesianRandomizedQuantile
                | Self::BayesianComplierEffect
                | Self::BayesianBinaryPolicyValue
                | Self::BayesianSequentialRegimeValue
                | Self::BayesianSequentialCrossfitContrast
                | Self::BayesianTemporalDesignExcursion
                | Self::BayesianIvBounds
        )
    }
}

impl FromStr for EstimatorId {
    type Err = UnknownStrategy;

    /// Parse a wire / builder id string.
    ///
    /// # Errors
    ///
    /// [`UnknownStrategy`] when `s` does not match any closed-set estimator name.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_closed(s, estimator_index(), "estimator", estimator_names())
    }
}

impl std::fmt::Display for EstimatorId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when a strategy name does not match any known strategy.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
#[error("unknown {kind} `{got}`; expected one of: {}", .expected.join(", "))]
pub struct UnknownStrategy {
    /// Which strategy family failed to parse (`"identifier"` or `"estimator"`).
    pub kind: &'static str,
    /// The name that failed to parse.
    pub got: String,
    /// Every accepted name, for the error message.
    pub expected: &'static [&'static str],
}

impl From<UnknownStrategy> for CausalError {
    fn from(e: UnknownStrategy) -> Self {
        crate::compile_reason!("unknown_strategy", "{e}")
    }
}

/// Default identifier as a closed enum.
pub const DEFAULT_IDENTIFIER_ID: IdentifierId = IdentifierId::BackdoorAdjustment;

/// Default estimator as a closed enum.
pub const DEFAULT_ESTIMATOR_ID: EstimatorId = EstimatorId::LinearAdjustmentAte;

/// Default distribution identifier enum.
pub const DEFAULT_DISTRIBUTION_IDENTIFIER_ID: IdentifierId = IdentifierId::GeneralId;
/// Default distribution estimator enum.
pub const DEFAULT_DISTRIBUTION_ESTIMATOR_ID: EstimatorId = EstimatorId::FunctionalDistribution;

/// Default response identifier enum.
pub const DEFAULT_RESPONSE_IDENTIFIER_ID: IdentifierId = IdentifierId::ResponseBackdoor;
/// Default response-curve estimator enum.
pub const DEFAULT_RESPONSE_ESTIMATOR_ID: EstimatorId = EstimatorId::ResponseKennedyDr;

/// Compile-time allowlist for continuous-response identify/estimate pairs.
///
/// # Errors
///
/// Incompatible identifier/estimator pair.
pub fn validate_response_pair(
    identifier: IdentifierId,
    estimator: EstimatorId,
) -> Result<(), CausalError> {
    if identifier != IdentifierId::ResponseBackdoor
        || !matches!(
            estimator,
            EstimatorId::ResponseKennedyDr
                | EstimatorId::ResponseRieszAde
                | EstimatorId::ResponseGamDerivative
                | EstimatorId::ResponseInterventionGcomp
                | EstimatorId::CellAipw
                | EstimatorId::ResponseBayesian
        )
    {
        return Err(CausalError::Compile {
            message: format!(
                "Response requires identifier response.backdoor and a response.* estimator (got {:?} / {:?})",
                identifier.as_str(),
                estimator.as_str()
            ),
        });
    }
    Ok(())
}

/// Compile-time allowlist for class-aware Cpdag/Pag response (same theory as ATE).
///
/// # Errors
///
/// Incompatible identifier/estimator pair.
pub fn validate_class_response_pair(
    identifier: IdentifierId,
    estimator: EstimatorId,
) -> Result<(), CausalError> {
    if identifier != IdentifierId::GeneralizedAdjustment
        || !matches!(
            estimator,
            EstimatorId::ResponseKennedyDr
                | EstimatorId::ResponseRieszAde
                | EstimatorId::ResponseGamDerivative
                | EstimatorId::ResponseInterventionGcomp
                | EstimatorId::CellAipw
                | EstimatorId::ResponseBayesian
        )
    {
        return Err(CausalError::Compile {
            message: format!(
                "Cpdag/Pag/Admg response requires identifier generalized.adjustment and a \
                 response.* estimator (kennedy_dr, riesz_ade, gam_derivative, \
                 intervention_gcomp or bayesian) (got {:?} / {:?})",
                identifier.as_str(),
                estimator.as_str()
            ),
        });
    }
    Ok(())
}

/// Compile-time allowlist of identifier/estimator pairs for the static ATE path.
///
/// The pairs live on each estimator's compatible-identifier list. `BayesianRobustAte`
/// is not an adjustment estimator: it is sealed only for an explicit retained DAG, so
/// `generalized.adjustment` is refused while backdoor and `auto` accept it.
///
/// # Errors
///
/// Unknown ids or incompatible pairs.
pub fn validate_static_pair(
    identifier: IdentifierId,
    estimator: EstimatorId,
) -> Result<(), CausalError> {
    let supported = estimator_data(estimator).compatible.contains(&identifier);
    if !supported {
        return Err(crate::compile_reason!(
            "strategy_incompatible",
            "identifier {:?} is not compatible with estimator {:?}",
            identifier.as_str(),
            estimator.as_str()
        ));
    }
    Ok(())
}

/// Default path-specific identifier enum.
pub const DEFAULT_PATH_IDENTIFIER_ID: IdentifierId = IdentifierId::PathSpecificNatural;
/// Default path-specific estimator enum.
pub const DEFAULT_PATH_ESTIMATOR_ID: EstimatorId = EstimatorId::FunctionalEffect;

/// Default PAG identifier enum.
pub const DEFAULT_PAG_IDENTIFIER_ID: IdentifierId = IdentifierId::GeneralizedAdjustment;
/// Default PAG estimator enum.
pub const DEFAULT_PAG_ESTIMATOR_ID: EstimatorId = EstimatorId::LinearAdjustmentAte;

/// Default ADMG identifier enum.
pub const DEFAULT_ADMG_IDENTIFIER_ID: IdentifierId = IdentifierId::GeneralId;
/// Default ADMG estimator enum.
pub const DEFAULT_ADMG_ESTIMATOR_ID: EstimatorId = EstimatorId::FunctionalEffect;

/// Default conditional identifier enum.
pub const DEFAULT_CONDITIONAL_IDENTIFIER_ID: IdentifierId = IdentifierId::BackdoorAdjustment;
/// Default conditional estimator enum.
pub const DEFAULT_CONDITIONAL_ESTIMATOR_ID: EstimatorId = EstimatorId::ConditionalLinearAdjustment;

/// Whether an identification status is acceptable when estimands are present.
#[must_use]
pub fn identification_status_acceptable(status: IdentificationStatus) -> bool {
    matches!(
        status,
        IdentificationStatus::NonparametricallyIdentified
            | IdentificationStatus::PartiallyIdentified
            | IdentificationStatus::GraphDependent
            | IdentificationStatus::IdentifiedUnderParametricRestrictions
    )
}

/// Gate identification: reject `NotIdentified` and empty estimands.
///
/// # Errors
///
/// Effect not identified or no estimand returned.
pub fn require_identified(result: &IdentificationResult) -> Result<(), CausalError> {
    if matches!(result.status, IdentificationStatus::NotIdentified)
        || result.estimands.is_empty()
        || !identification_status_acceptable(result.status)
    {
        return Err(CausalError::not_identified(
            result.status,
            antecedent_identify::search_truncated(result),
            "effect not identified",
        ));
    }
    Ok(())
}

/// Whether an estimand method is compatible with an estimator.
#[must_use]
#[allow(clippy::too_many_lines, reason = "one exhaustive match over every estimator id")]
pub fn estimand_compatible_with_estimator(method: EstimandMethod, estimator: &EstimatorId) -> bool {
    match estimator {
        EstimatorId::LinearAdjustmentAte
        | EstimatorId::PropensityWeighting
        | EstimatorId::PropensityMatching
        | EstimatorId::PropensityStratification
        | EstimatorId::DistanceMatching
        | EstimatorId::Aipw
        | EstimatorId::GlmAdjustment
        | EstimatorId::BayesianGcomp
        | EstimatorId::BayesianBasisGcomp
        | EstimatorId::BayesianConditional
        | EstimatorId::ConditionalLinearAdjustment
        | EstimatorId::ResponseKennedyDr
        | EstimatorId::ResponseRieszAde
        | EstimatorId::ResponseGamDerivative
        | EstimatorId::ResponseInterventionGcomp
        | EstimatorId::CellAipw
        | EstimatorId::Dml
        | EstimatorId::DrLearner
        | EstimatorId::CausalForest
        | EstimatorId::ResponseBayesian
        | EstimatorId::RandomizedQuantile
        | EstimatorId::BayesianRandomizedQuantile
        | EstimatorId::BayesianRobustAte => method.is_backdoor_family(),
        EstimatorId::FrontDoorTwoStage | EstimatorId::FrontDoorFunctional => {
            matches!(method, EstimandMethod::FrontDoor)
        }
        EstimatorId::IvWald | EstimatorId::Iv2Sls | EstimatorId::BayesianIvJointLinear => {
            matches!(method, EstimandMethod::Iv)
        }
        EstimatorId::RdSharp | EstimatorId::BayesianRdLocalLinear => {
            matches!(method, EstimandMethod::RdSharp)
        }
        EstimatorId::TemporalLinearAdjustment
        | EstimatorId::BayesianTemporalGcomp
        | EstimatorId::BayesianTemporalWhiteInnovation
        | EstimatorId::TemporalGlmLinkContrast
        | EstimatorId::BayesianTemporalGlmLinkContrast
        | EstimatorId::TemporalSequentialGcomp => {
            matches!(method, EstimandMethod::TemporalBackdoorUnfolded)
        }
        EstimatorId::TemporalLaggedInstrument | EstimatorId::BayesianTemporalLaggedInstrument => {
            matches!(method, EstimandMethod::TemporalIvUnfolded)
        }
        EstimatorId::TemporalResponseGcomp | EstimatorId::TemporalResponseBayesian => {
            matches!(
                method,
                EstimandMethod::TemporalBackdoorUnfolded | EstimandMethod::BackdoorAdjustment
            )
        }
        EstimatorId::TemporalMediation | EstimatorId::BayesianTemporalMediation => {
            method.is_temporal_mediation() || matches!(method, EstimandMethod::FrontDoor)
        }
        EstimatorId::FunctionalDistribution => matches!(method, EstimandMethod::GeneralId),
        EstimatorId::StaticMediationLinear => matches!(method, EstimandMethod::PathSpecificNatural),
        EstimatorId::FunctionalEffect => {
            matches!(method, EstimandMethod::PathSpecificNatural | EstimandMethod::GeneralId)
        }
        EstimatorId::GcmFit
        | EstimatorId::GcmFitBayesian
        | EstimatorId::GcmAttributionBayesian
        | EstimatorId::TransportTrialIpw
        | EstimatorId::TransportTrialBayesianBootstrap
        | EstimatorId::InterferenceHtHajek
        | EstimatorId::InterferenceClusterNeyman
        | EstimatorId::InterferenceSaturationExact
        | EstimatorId::InterferenceObservationalIpw
        | EstimatorId::InterferenceBayesianGaussian
        | EstimatorId::InterferenceClusterBayesianBootstrap
        | EstimatorId::ContinuousDoseKernel
        | EstimatorId::RandomizedSurvivalProductLimit
        | EstimatorId::LongitudinalIpwRegime
        | EstimatorId::LongitudinalGFormulaRegime
        | EstimatorId::LongitudinalSequentialDrRegime
        | EstimatorId::LongitudinalMarginalStructuralModel
        | EstimatorId::BayesianPanelDid
        | EstimatorId::BayesianSyntheticControl
        | EstimatorId::BayesianSequentialRegimeValue
        | EstimatorId::SequentialCrossfitContrastWald
        | EstimatorId::BayesianSequentialCrossfitContrast
        | EstimatorId::PeriodHistoryMatching
        | EstimatorId::BayesianPeriodHistoryOutcomeModel
        | EstimatorId::TemporalDesignExcursion
        | EstimatorId::BayesianTemporalDesignExcursion
        | EstimatorId::TemporalRegimeSurvival
        | EstimatorId::BayesianTemporalRegimeSurvival
        | EstimatorId::IvBoundsSharp
        | EstimatorId::BayesianIvBounds
        | EstimatorId::BayesianPiecewiseSurvival
        | EstimatorId::BayesianDosePolicy
        | EstimatorId::BayesianLocalRatio
        | EstimatorId::PanelDid
        | EstimatorId::SyntheticControl
        | EstimatorId::LocalRatio => false,
        EstimatorId::RandomizedHt
        | EstimatorId::RandomizedFixedCupedHt
        | EstimatorId::RandomizedEstimatedCupedHt
        | EstimatorId::RandomizedClusterFixedCuped
        | EstimatorId::RandomizedClusterEstimatedCuped
        | EstimatorId::RandomizedAncova
        | EstimatorId::RandomizedWaldCace
        | EstimatorId::RandomizedSwitchbackHt
        | EstimatorId::BayesianRandomizedFinitePopulation
        | EstimatorId::BayesianRandomizedSuperpopulation
        | EstimatorId::BayesianComplierEffect
        | EstimatorId::BayesianSwitchback
        | EstimatorId::RandomizedNeyman
        | EstimatorId::RandomizedFactorialBernoulliHt => {
            matches!(method, EstimandMethod::RandomizedItt)
        }
        EstimatorId::RandomizedDrPolicy
        | EstimatorId::BayesianBinaryPolicyValue
        | EstimatorId::RandomizedIpwPolicy
        | EstimatorId::RandomizedMultiActionIpwPolicy
        | EstimatorId::RandomizedIpwPolicyNet
        | EstimatorId::RandomizedMultiActionIpwPolicyNet => {
            matches!(method, EstimandMethod::RandomizedPolicyValue)
        }
    }
}

/// Select a single estimand matching the estimator (no silent Auto `.first()`).
///
/// # Errors
///
/// No estimand, or multiple estimands without a unique estimator-compatible match.
pub fn select_estimand(
    identification: &IdentificationResult,
    estimator: EstimatorId,
) -> Result<IdentifiedEstimand, CausalError> {
    select_estimand_index(identification, estimator).map(|i| identification.estimands[i].clone())
}

/// Select the estimand as [`select_estimand`] does and narrow the identification to it.
///
/// A multi-strategy identification lists alternatives whose status and assumptions
/// differ. The returned identification carries exactly the selected estimand's claim, so
/// what reaches the estimate and the result is the claim of the strategy actually used.
///
/// # Errors
///
/// No estimand, or multiple estimands without a unique estimator-compatible match.
pub fn select_claim(
    identification: IdentificationResult,
    estimator: EstimatorId,
) -> Result<(IdentificationResult, IdentifiedEstimand), CausalError> {
    let index = select_estimand_index(&identification, estimator)?;
    let estimand = identification.estimands[index].clone();
    let mut claim = if identification.estimand_claims.is_empty() {
        identification
    } else {
        identification.narrowed_to(index).unwrap_or(identification)
    };
    if let Some(restriction) = estimator.claim_restriction() {
        claim.restrict_claim(&restriction);
    }
    Ok((claim, estimand))
}

impl EstimatorId {
    /// Whether this estimator's Bayesian posterior reads a prior. The functional-effect
    /// estimator's posterior is a Rubin Bayesian bootstrap of the identified functional on the
    /// empirical law: Dirichlet row weights with no prior over the cells' probabilities.
    pub(crate) const fn bayesian_reads_prior(self) -> bool {
        !matches!(self, Self::FunctionalEffect)
    }
}

impl EstimatorId {
    /// Restriction under which this estimator's target equals the identified functional, when
    /// it needs one.
    ///
    /// An estimator that evaluates the identified functional keeps the identifier's claim; how
    /// it models a regression inside that functional is an estimation-scope record, because the
    /// regression is a feature of the observed law that a richer model can fit without changing
    /// the target. An estimator that computes a *different* functional of the observed law is
    /// the queried effect only under a restriction on the structural model, and that
    /// restriction is part of the identification claim: the constant-effect (or monotonicity)
    /// restriction of a Wald ratio, recorded by the IV identifier, the restriction under
    /// which a product of regression coefficients is the front-door effect, and the restriction
    /// under which `total − direct` is the pure natural indirect effect the path-specific
    /// identifier certifies, recorded here because those identifiers cannot know which
    /// estimator will run.
    #[must_use]
    pub fn claim_restriction(self) -> Option<AssumptionRecord> {
        match self {
            Self::FrontDoorTwoStage => Some(antecedent_estimate::linear_path_product_restriction()),
            Self::StaticMediationLinear => {
                Some(antecedent_estimate::linear_no_interaction_restriction())
            }
            _ => None,
        }
    }
}

/// Index of the estimand the estimator consumes: the identification result's own selection
/// rule, with the estimator-to-method compatibility table as the predicate.
fn select_estimand_index(
    identification: &IdentificationResult,
    estimator: EstimatorId,
) -> Result<usize, CausalError> {
    identification
        .select_estimand_index(|estimand| {
            if estimand.is_adjustment_shaped() {
                return estimand_compatible_with_estimator(
                    EstimandMethod::BackdoorAdjustment,
                    &estimator,
                );
            }
            estimand
                .method_kind()
                .is_ok_and(|method| estimand_compatible_with_estimator(method, &estimator))
        })
        .map_err(|error| match error {
            EstimandSelectionError::NoEstimand => {
                CausalError::Compile { message: "no estimand returned".into() }
            }
            // Auto lists every strategy that identified the query (criterion estimands and the
            // general ID functional); name them so a caller sees which methods the estimator
            // matched.
            EstimandSelectionError::Ambiguous { methods, matched } => CausalError::Compile {
                message: format!(
                    "{}{}: {}: identifier returned {} estimands ({}); select an explicit identifier or an \
                     estimator that uniquely matches one method (got estimator {:?}, matching {})",
                    crate::error::REASON_PREFIX,
                    antecedent_core::reason_code!("invalid_argument"),
                    antecedent_core::reason_details::estimand_selection::AMBIGUOUS,
                    methods.len(),
                    methods.iter().map(|method| &**method).collect::<Vec<&str>>().join(", "),
                    estimator.as_str(),
                    matched
                ),
            },
            // `EstimandSelectionError` is non-exhaustive; a later reason is still a refusal.
            other => {
                CausalError::Compile { message: format!("estimand selection failed: {other:?}") }
            }
        })
}

/// Allowlist for interventional-distribution identify+estimate.
///
/// # Errors
///
/// Incompatible identifier/estimator pair.
pub fn validate_distribution_pair(
    identifier: IdentifierId,
    estimator: EstimatorId,
) -> Result<(), CausalError> {
    let supported = matches!(
        (&identifier, &estimator),
        (IdentifierId::GeneralId | IdentifierId::Auto, EstimatorId::FunctionalDistribution)
    );
    if !supported {
        return Err(CausalError::Compile {
            message: format!(
                "Distribution requires identifier general.id|auto with estimator \
                 functional.distribution (got {:?} / {:?})",
                identifier.as_str(),
                estimator.as_str()
            ),
        });
    }
    Ok(())
}

/// Allowlist for path-specific natural-effect identify+estimate.
///
/// # Errors
///
/// Incompatible identifier/estimator pair.
pub fn validate_path_specific_pair(
    identifier: IdentifierId,
    estimator: EstimatorId,
) -> Result<(), CausalError> {
    let supported = matches!(
        (&identifier, &estimator),
        (IdentifierId::PathSpecificNatural | IdentifierId::Auto, EstimatorId::FunctionalEffect)
    );
    if !supported {
        return Err(CausalError::Compile {
            message: format!(
                "PathSpecific requires identifier path_specific.natural|auto with estimator \
                 functional.effect (got {:?} / {:?})",
                identifier.as_str(),
                estimator.as_str()
            ),
        });
    }
    Ok(())
}

// What each identification step states wherever a recipe runs it; a step without a statement
// states its variant doc.

crate::support::statement! {
    operation: IdentifierId::BackdoorAdjustment,
    states: "Back-door adjustment on a fixed DAG with every variable observed: the effect is the \
        adjustment formula over a set that blocks every back-door path from the treatment to the \
        outcome and holds no descendant of the treatment. A conditional effect augments the set \
        with the declared pre-treatment effect modifiers and averages over their observed \
        distribution. An estimator that declares a front-door, instrumental-variable or sharp \
        regression-discontinuity design identifies the effect by that design instead.",
}

crate::support::statement! {
    operation: IdentifierId::GeneralizedAdjustment,
    states: "Generalized (PAG-safe) adjustment on a graph class. A CPDAG is read as its Markov \
        equivalence class and a PAG as its maximal-ancestral-graph completions, each read as its \
        most-confounded ADMG and admitted only when its treatment edges are visible; every \
        completion is identified on its own by an adjustment set valid for the query (augmented \
        with the effect modifiers, which must be pre-treatment in every contributing completion, \
        for a conditional effect; valid for the derivative for a response functional), and where \
        adjustment fails on a PAG completion the Shpitser-Pearl ID algorithm runs on it with \
        every invisible directed edge (Zhang 2008) also read as latent-confounded. Completions \
        are envelope atoms with frozen enumeration weights, not posterior probabilities, and the \
        runtime class stays the supplied class: completions that identify the same estimand are \
        combined as the frozen-weight mixture, whose frequentist standard error is the joint \
        influence-function standard error on the shared rows (not the spread of the \
        completion-specific effects; estimate.envelope.se_omits_between_atom_variance only when \
        it is non-finite) and whose Bayesian draws are the posterior of the mixture functional \
        with completions rank-coupled by their influence-function correlation on the shared rows \
        (estimate.envelope.bayesian_mixture_functional), not a distribution over completion \
        effects; completions that disagree publish the completion identified set (pointwise \
        minimum and maximum for a surface) with GraphDependent status; completions that do not \
        identify are retained as unidentified mass. Refuters run on each identified completion \
        against its own estimate and their reports mix by completion weight. A PAG whose \
        treatment edges are invisible in every completion, a circle-free graph that is not a \
        maximal ancestral graph, tail-tail selection edges, and a capped completion search asked \
        to confer class-wide identification are refused. Temporal classes are read the same way \
        over their stationary temporal DAG or MAG completions (circle marks refined to directed \
        or bidirected members after a visibility check; finite-window equivalence is audited and \
        a capped audit cannot confer class-wide identification); a fully oriented supplied class \
        stays its class. On a TemporalAdmg a response functional reads the template's unrolled \
        window and adjusts on its proper back-door graph, so a latent common cause stays in the \
        graph. On a CoDetermined tier background the certified set is the O(p) closure of the \
        background's own ADMG, not a search over a supplied ADMG, and a caller graph set \
        alongside tiered_background is a conflict. On an Unknown tier background the effect is \
        read under the two declared orientation scenarios (the treatment before every same-tier \
        peer: the pretreatment set; after every peer: the tier closure) and never collapsed: the \
        headline effect is NaN, the status GraphDependent and scenario_effects and \
        scenario_intervals hold the pair, which are neither exhaustive completions nor bounds; \
        the frequentist scenario intervals form a 95% simultaneous max-t band from the joint \
        influence-function covariance, and each Bayesian scenario posterior is marginal, with no \
        cross-scenario posterior or mixture.",
}

crate::support::statement! {
    operation: IdentifierId::GeneralId,
    states: "The complete Shpitser-Pearl ID algorithm on a semi-Markovian graph over \
        finite-discrete variables (IDC for a contrast conditional on pre-treatment modifiers; ID* \
        from the observational joint for a population-level cross-world mean E[Y_x | X = x'] - \
        E[Y | X = x'], which under latent confounding is not a per-unit counterfactual). \
        Bidirected edges are never dropped to coerce a DAG; an unidentified query is refused with \
        the typed witness (a hedge, a bow arc), which is not a proof of non-identifiability; a \
        prior does not identify an unidentified contrast; a modifier a treated period can reach, \
        a modifier that descends from the treatment and a repeated modifier are refused. A CPDAG \
        or PAG is read through every completion and every ADMG each stands for: the answer is \
        published when the candidates agree; a distribution whose completions disagree publishes, \
        atom by atom, the lowest and highest probability over the identified completions with the \
        enumeration-weighted mean beside them (estimate.distribution.class_envelope); a candidate \
        the algorithm refuses is unidentified mass on a CPDAG and refuses the query on a PAG, \
        since no functional is then correct for every model the PAG represents. On a TemporalAdmg \
        the rows of a static query carry no time index, so the functional is that of the \
        contemporaneous projection of the template (each variable once, at lag 0, with its \
        directed and bidirected edges; the DAG route for a latent-free projection) and the rows \
        are read as the consecutive times of one series; a variable at more than one lag is \
        refused rather than retargeted onto a different estimand. A temporal effect is identified \
        on a three-period window of the unrolled template (the history, the treated period and \
        the outcome period), unconditional on any variable but the modifier; a window that holds \
        a hedge is refused with the next attempts, and contemporaneous atoms and multiple outcome \
        horizons are refused.",
}

crate::support::statement! {
    operation: IdentifierId::TemporalBackdoorUnfolded,
    states: "Back-door adjustment on the window graph a TemporalDag unfolds to: the adjustment \
        set I(h) of each horizon is certified on the unfolded DAG and its premises enter the \
        identification record. An AverageEffect on one series denotes the lag-0 contrast E[Y_t | \
        do(X_t = active)] - E[Y_t | do(X_t = control)]; effect modifiers, a non-mean functional \
        and a population other than AllObserved are refused for it (next attempt: \
        TemporalConditionalPulse or a temporal ResponseCurve). When unfolding cannot certify a \
        single-step pulse because an ancestor of the treatment lies on a lagged cycle (for \
        example an autoregressive treatment edge t[t-1] -> t[t], as PCMCI commonly discovers), \
        the pulse is identified by parent adjustment on Z = pa(T[t]), its lagged and \
        contemporaneous parents (derivation rule temporal.parent_adjustment), whose premises are \
        recorded as identification assumptions: causal sufficiency (no latent or bidirected \
        structure) and every parent an oriented edge observed at its lag; a parent beyond \
        max_history_lag refuses, and multi-step windows, class completions and graph-posterior \
        atoms are identified by unfolding alone. A conditional temporal effect has one modifier, \
        contemporaneous with the outcome, and a single step. The cross-world readings on one lag \
        (the nested direct effect, the path-specific effect through one mediator, a unit \
        counterfactual and the interventional mean) are identified only with an empty back-door \
        set; a nonempty back-door set is refused.",
}

crate::support::statement! {
    operation: IdentifierId::ResponseBackdoor,
    states: "Pairwise back-door identification of a response functional: one adjustment set valid \
        for the intervention level, the curve or the derivative of each treatment-outcome pair. A \
        coordinate with no directed path from the treatment to the outcome is the exact \
        structural zero, with a degenerate band and the typed note response.dag.no_directed_path. \
        On an ADMG the adjustment criterion runs on the proper back-door graph, so a latent \
        common cause stays in the graph.",
}

crate::support::statement! {
    operation: IdentifierId::PathSpecificNatural,
    states: "Natural path-specific identification (Avin, Shpitser & Pearl 2005; Shpitser 2013): \
        each P(v | pa(v)) over the outcome's ancestors takes the treatment at the active level on \
        edges that start a selected path and at the control level elsewhere, minus the \
        all-control g-formula (the edge g-formula); with latent confounding on the outcome's \
        ancestors it is Shpitser's district formula with the recanting-district criterion. When \
        every path is selected the effect is the total effect and general ID runs on the surgical \
        graph. A recanting witness (a treatment child that starts both a selected and an \
        unselected directed path), a latent common cause of the selected and the complementary \
        child, a mediator-outcome confounder the graph states, a treatment-induced intermediate \
        covariate not listed as a mediator, and empty or truncated path sets are refused as not \
        identified. A mediation decomposition identifies the total, natural direct and pure \
        natural indirect effect E[Y(a0, M(a1))] - E[Y(a0)], each on its own and the indirect \
        effect never as total minus direct; the natural direct effect is the path-specific effect \
        along the edges that avoid the mediator. A CPDAG is identified in every DAG completion; a \
        PAG is read through the ADMGs that share the m-separation model of each MAG completion \
        and reported only when every candidate identifies it, as a point when the candidates \
        yield one functional and as the identified set otherwise (an invisible edge that leaves a \
        candidate unidentified, or a treatment with only invisible edges, refuses). On a temporal \
        ADMG or PAG the window is the unrolled template (a PAG's stationary MAG completions \
        unfolded one template lag further back and marginalized onto the window by the \
        inducing-path rule): the treatment is the pulse period's coordinate, the outcome the \
        horizon period's and the mediators the declared variable at every period between them, \
        one outcome horizon per study, and a latent common cause of the mediator and the outcome \
        in the same period is refused; a static query on a TemporalAdmg reads its contemporaneous \
        projection. The selected-path and cross-world assumptions are not tested.",
}

crate::support::statement! {
    operation: IdentifierId::GcmParametric,
    states: "Structural-mechanism identification: the query is answered by a fitted graphical \
        causal model, one mechanism per node, under the graph (abduction, action and prediction \
        for a counterfactual; Shapley allocation for an attribution), so the identification is \
        parametric in the selected mechanism families and the graph is not tested. A CPDAG is \
        read member by member over its DAG completions (it assumes causal sufficiency, so a \
        per-unit counterfactual runs on every completion), a PAG member by member over its MAG \
        completions, each read as its most-confounded mixed graph, and an ADMG attributes to the \
        noise blocks of its ancestral sub-graph; members that disagree publish none. A temporal \
        graph is unrolled over the window its longest lag spans to a lag-aligned static SCM: the \
        first rows repeat the first period and a contemporaneous edge of a template repeats in \
        every period.",
}

crate::support::statement! {
    operation: IdentifierId::TransportSid,
    states: "Single-source selection-diagram identification by the implemented sID subset: \
        Direct, or an S-admissible standardization, with the declared selection targets. A DAG is \
        read as the selection diagram of a model with no latent confounding (its ADMG embedding, \
        every edge directed). A CPDAG or PAG stands for several diagrams that can disagree on the \
        transport formula, so sID decides every member on its own selection diagram (each DAG \
        completion of a CPDAG, every ADMG sharing the m-separation model of a MAG completion of a \
        PAG): members that certify the same formula identify the transported quantity by it, \
        members that certify different formulas leave it partially identified, one case per \
        distinct formula, a member sID does not certify is unidentified mass, and the uncertified \
        members are disclosed; completion weights are enumeration weights, not posterior \
        probabilities. A certified recursive factorization (RecursiveFactorization) and \
        NotCertified are refused. A TemporalAdmg reads its contemporaneous projection (a variable \
        at more than one lag refused), its rows the consecutive times of one series.",
}

crate::support::statement! {
    operation: IdentifierId::InterferenceDesign,
    states: "Design-based identification of an exposure contrast: the known assignment mechanism \
        and the exposure mapping on the fixed network identify it (the assignment is independent \
        of the potential outcomes by design), so no edge of the structure enters the \
        identification: a latent confounder or an unresolved orientation cannot move it, and the \
        structure, of any class (a TemporalAdmg read as its contemporaneous projection), binds \
        only the unit schema, whose width must equal the unit table's.",
}

// What each estimator states wherever a recipe admits it, and under one inference where `when`
// names it; an estimator without a statement states its variant doc.

crate::support::statement! {
    operation: EstimatorId::LinearAdjustmentAte,
    states: "OLS g-computation: the treatment coefficient of a linear outcome regression on the \
        treatment and the adjustment set. Its analytic standard error is HC1 or the declared \
        se_kind (Python estimator_config={'se_kind': ...}), or a row bootstrap when replicates \
        are requested.",
}

crate::support::statement! {
    operation: EstimatorId::GlmAdjustment,
    states: "GLM (logit) adjustment: the average inverse-link contrast of a logistic outcome \
        regression on the treatment and the adjustment set. Its analytic standard error is HC1 or \
        the declared se_kind (Python estimator_config={'se_kind': ...}), or a row bootstrap when \
        replicates are requested.",
}

crate::support::statement! {
    operation: EstimatorId::PropensityWeighting,
    states: "Inverse-probability weighting. Propensities are clipped into [0.01, 0.99] and \
        nothing is trimmed by default; a configured overlap clip or trim changes the inference \
        binding. It does not refit the linear back-door path, so its full suite reduces to \
        overlap and the overlap rule, the E-value, nonparametric sensitivity and Riesz \
        sensitivity (binary treatment only); placebo, dummy outcome, random and unobserved common \
        cause, bootstrap coverage, data subset, drop-covariate graph and linear or partial-linear \
        sensitivity are not applicable to it.",
}

crate::support::statement! {
    operation: EstimatorId::PropensityMatching,
    states: "Propensity-score matching. Propensities are clipped into [0.01, 0.99] and nothing is \
        trimmed by default; a configured overlap clip or trim changes the inference binding. It \
        does not refit the linear back-door path, so its full suite reduces to overlap and the \
        overlap rule, the E-value, nonparametric sensitivity and Riesz sensitivity (binary \
        treatment only); placebo, dummy outcome, random and unobserved common cause, bootstrap \
        coverage, data subset, drop-covariate graph and linear or partial-linear sensitivity are \
        not applicable to it.",
}

crate::support::statement! {
    operation: EstimatorId::PropensityStratification,
    states: "Propensity stratification. Propensities are clipped into [0.01, 0.99] and nothing is \
        trimmed by default; a configured overlap clip or trim changes the inference binding. It \
        does not refit the linear back-door path, so its full suite reduces to overlap and the \
        overlap rule, the E-value, nonparametric sensitivity and Riesz sensitivity (binary \
        treatment only); placebo, dummy outcome, random and unobserved common cause, bootstrap \
        coverage, data subset, drop-covariate graph and linear or partial-linear sensitivity are \
        not applicable to it.",
}

crate::support::statement! {
    operation: EstimatorId::DistanceMatching,
    states: "Covariate distance matching. It does not refit the linear back-door path, so its \
        full suite reduces to overlap and the overlap rule, the E-value, nonparametric \
        sensitivity and Riesz sensitivity (binary treatment only); placebo, dummy outcome, random \
        and unobserved common cause, bootstrap coverage, data subset, drop-covariate graph and \
        linear or partial-linear sensitivity are not applicable to it.",
}

crate::support::statement! {
    operation: EstimatorId::Aipw,
    states: "Augmented inverse-probability weighting. Propensities are clipped into [0.01, 0.99] \
        and nothing is trimmed by default; a configured overlap clip or trim changes the \
        inference binding. It does not refit the linear back-door path, so its full suite reduces \
        to overlap and the overlap rule, the E-value, nonparametric sensitivity and Riesz \
        sensitivity (binary treatment only); placebo, dummy outcome, random and unobserved common \
        cause, bootstrap coverage, data subset, drop-covariate graph and linear or partial-linear \
        sensitivity are not applicable to it.",
}

crate::support::statement! {
    operation: EstimatorId::FrontDoorTwoStage,
    states: "Linear front-door two-stage estimate (the product of coefficients) under the \
        front-door design. It does not refit the linear back-door path, so its full suite reduces \
        to overlap and the overlap rule, the E-value, nonparametric sensitivity and Riesz \
        sensitivity (binary treatment only); placebo, dummy outcome, random and unobserved common \
        cause, bootstrap coverage, data subset, drop-covariate graph and linear or partial-linear \
        sensitivity are not applicable to it.",
}

crate::support::statement! {
    operation: EstimatorId::FrontDoorFunctional,
    states: "Plug-in of the nonparametric front-door functional under the front-door design. It \
        does not refit the linear back-door path, so its full suite reduces to overlap and the \
        overlap rule, the E-value, nonparametric sensitivity and Riesz sensitivity (binary \
        treatment only); placebo, dummy outcome, random and unobserved common cause, bootstrap \
        coverage, data subset, drop-covariate graph and linear or partial-linear sensitivity are \
        not applicable to it.",
}

crate::support::statement! {
    operation: EstimatorId::IvWald,
    states: "Wald instrumental-variable ratio under the declared instrument. It does not refit \
        the linear back-door path, so its full suite reduces to overlap and the overlap rule, the \
        E-value, nonparametric sensitivity and Riesz sensitivity (binary treatment only); \
        placebo, dummy outcome, random and unobserved common cause, bootstrap coverage, data \
        subset, drop-covariate graph and linear or partial-linear sensitivity are not applicable \
        to it.",
}

crate::support::statement! {
    operation: EstimatorId::Iv2Sls,
    states: "Two-stage least squares under the declared instrument. It does not refit the linear \
        back-door path, so its full suite reduces to overlap and the overlap rule, the E-value, \
        nonparametric sensitivity and Riesz sensitivity (binary treatment only); placebo, dummy \
        outcome, random and unobserved common cause, bootstrap coverage, data subset, \
        drop-covariate graph and linear or partial-linear sensitivity are not applicable to it.",
}

crate::support::statement! {
    operation: EstimatorId::RdSharp,
    states: "Sharp local-linear regression discontinuity; it requires an rd_config, and its \
        standard error kind is selected through quasi.SharpRegressionDiscontinuity(..., se=...). \
        It does not refit the linear back-door path, so its full suite reduces to overlap and the \
        overlap rule, the E-value, nonparametric sensitivity and Riesz sensitivity (binary \
        treatment only); placebo, dummy outcome, random and unobserved common cause, bootstrap \
        coverage, data subset, drop-covariate graph and linear or partial-linear sensitivity are \
        not applicable to it.",
}

crate::support::statement! {
    operation: EstimatorId::RandomizedQuantile,
    states: "Frequentist empirical-distribution-function quantiles of a randomized trial's \
        potential outcomes and their difference, with the delta-method influence interval.",
}

crate::support::statement! {
    operation: EstimatorId::BayesianRandomizedQuantile,
    states: "Dirichlet-multinomial grid-distribution posterior of a randomized trial's \
        potential-outcome quantiles and their difference.",
}

crate::support::statement! {
    operation: EstimatorId::BayesianGcomp,
    states: "Bayesian g-computation with a Gaussian identity-link outcome regression linear in \
        the treatment and each adjustment column with no treatment × covariate interaction \
        (assumption bayesian.gcomp.linear_gaussian_outcome); its credible interval is for that \
        model's treatment contrast, and the hmc backend floors under-specified draw counts to \
        clear the MCMC publication gate. Bayesian(likelihood=logit|probit|poisson) fits a \
        Bernoulli or Poisson GLM instead and averages the inverse-link contrast over the rows; \
        the conjugate backend and a transferred prior refuse a non-Gaussian likelihood \
        (likelihood_not_supported), and a Gaussian fit to a 0/1 or count outcome reports \
        estimate.bayesian.gaussian_likelihood_discrete_outcome. On a CoDetermined closure it is \
        one posterior of the closure functional on the certified adjustment columns; the prior \
        supplies no identification. On a graph class each completion keeps its own conjugate \
        posterior.",
}

crate::support::statement! {
    operation: EstimatorId::BayesianBasisGcomp,
    states: "Bayesian g-computation with Gaussian quadratic covariate terms and \
        treatment-by-covariate interactions under an isotropic shrinkage prior, for AllObserved \
        only. Its conditional effect conditions on the complete adjustment set, so declared \
        effect modifiers must equal that set; other modifier projections are refused. It refuses \
        other populations, nonbinary treatment, and transferred priors.",
}

crate::support::statement! {
    operation: EstimatorId::BayesianRobustAte,
    states: "Cross-fitted orthogonal ATE with shared Bayesian-bootstrap nuisance refits, for an \
        AllObserved binary mean ATE on a fixed DAG: it refits cross-fitted weighted ridge outcome \
        and ridge-logistic propensity nuisances under each shared Exp(1) Bayesian-bootstrap \
        row-weight draw, then computes the orthogonal AIPW score using those same weights. Its \
        interval is a modular bootstrap pushforward conditional on observed rows, stable row IDs, \
        folds, linear nuisance bases, fixed penalties, and propensity clipping. It refuses other \
        populations, nonbinary treatment, and transferred priors.",
}

crate::support::statement! {
    operation: EstimatorId::BayesianRdLocalLinear,
    states: "Bayesian sharp regression discontinuity: a sharp-assignment local-linear Gaussian \
        model with the caller-declared rectangular bandwidth, plug-in outcome variance, and \
        isotropic prior_scale.",
}

crate::support::statement! {
    operation: EstimatorId::BayesianIvJointLinear,
    states: "Joint Gaussian structural IV model with one instrument, no covariates, independent \
        unit-variance stage disturbances, and a fixed unit loading of the treatment disturbance \
        in the outcome equation, under an isotropic Normal prior; a first-stage F below 10 is \
        refused. The free-loading control-function candidate is not exposed.",
}

crate::support::statement! {
    operation: EstimatorId::ConditionalLinearAdjustment,
    states: "Conditional linear adjustment: a linear treatment-by-modifier interaction regression \
        reporting b_t + b_tx * mean(modifier), the effect averaged over the modifier's \
        distribution, whose influence function and standard error include the sampling variance \
        of the modifier mean. Exceedance and quantile outcome functionals on binary 0/1 arms are \
        computed from cross-fitted AIPW scores with the modifier added to the adjustment set \
        (estimate.conditional.crossfit_aipw_scores), not from the interaction model. Its cheap \
        suite is overlap and the E-value on the conditional effect; its full suite refits the \
        interaction model under the effect refuters.",
}

crate::support::statement! {
    operation: EstimatorId::BayesianConditional,
    states: "Gaussian, Bernoulli logit or probit, or Poisson log-link interaction regression with \
        a centred treatment-by-modifier interaction, averaged over the declared modifiers on the \
        outcome scale; each posterior draw adds Bayesian-bootstrap uncertainty in the modifier \
        mean, and on a graph class each completion keeps its own conjugate posterior. Its cheap \
        suite is binary propensity overlap or the continuous conditional residual-support \
        assessment, the E-value and the predictive checks; its full suite adds prior sensitivity.",
}

crate::support::statement! {
    operation: EstimatorId::FunctionalEffect,
    states: "Discrete plug-in evaluation of the identified functional over finite-discrete \
        variables on the empirical cell table (an average effect such as the front-door formula, \
        a conditional contrast averaged over the observed law of the modifiers, a natural or \
        path-specific effect, a mediation component, a cross-world mean, or an intervention level \
        or curve as the identified P(Y | do(X = x)) at each level); bidirected edges stay \
        bidirected, so it is neither g-computation on a coerced DAG nor transport. On a series it \
        is evaluated on the lag-aligned window table. Its refuter state refits the whole compiled \
        program on perturbed copies of the table: a placebo treatment (the permuted treatment \
        removes the effect the functional reads; exact null 0), subset stability and, under full, \
        the placebo outcome and bootstrap stability of the whole procedure, each a joint \
        statistic over the refitted value, with the sensitivity grid for a path-specific effect \
        and, on a supplied or accepted ADMG, the cross-world sensitivity range, which passes the \
        front-door table and flags a planted weak effect as sign-fragile (on other classes it is \
        reported as a refuter that did not run, with the reason); on a series it refits a random \
        contiguous stretch of 80% of the windows and windows whose treatment columns are rotated \
        together by whole windows, and full adds a 50% stretch and a split-half stationarity \
        test. A resample that empties a cell the functional reads has that refuter refused with \
        its reason, and the random common cause is not applicable because the plug-in has no \
        adjustment set.",
}

crate::support::statement! {
    operation: EstimatorId::FunctionalEffect,
    when: [crate::support::SupportInference::Frequentist],
    states: "Frequentist uncertainty is a bootstrap of the rows when replicates are requested: \
        circular blocks of consecutive rows on a projected TemporalAdmg (block length the \
        structural rule for a lag span of one; IntervalMethod CircularBlockSe, dependence \
        circular_block:row_block) and circular blocks of consecutive windows, never shorter than \
        the window, on a temporal window table; a declared independent-subject or clustered-panel \
        design refuses a series draw with a typed reason naming the next attempt, and without \
        replicates the point stands. A natural direct effect or a cross-world counterfactual is \
        point only, except a cross-world mean on a supplied ADMG or TemporalAdmg without \
        validation, which reports a normal interval from the bootstrap SE when replicates are \
        requested. A mediation's components are resampled separately and no joint is disclosed, \
        except on an ADMG, where one replicate evaluates the three components and \
        estimate.mediation.joint discloses the paired draws.",
}

crate::support::statement! {
    operation: EstimatorId::FunctionalEffect,
    when: [crate::support::SupportInference::Bayesian],
    states: "The Bayesian evaluator draws one shared Rubin Bayesian-bootstrap Dirichlet(1,...,1) \
        row law (one weight per block of consecutive rows on a series) for all identified \
        conditional probability factors and evaluates the functional on each draw (procedure \
        functional.dirichlet); it is not bayesian.gcomp, conditional.bayesian or HMC, and takes \
        no transferred prior. Its refuter state runs the placebo treatment and prior sensitivity \
        in place of the stability refuters (under full, also the placebo outcome). A mediation's \
        draws are paired and estimate.mediation.joint discloses them, except on a PAG, where the \
        components' posterior means are published without draws.",
}

crate::support::statement! {
    operation: EstimatorId::FunctionalDistribution,
    states: "Interventional distribution of a finite-discrete outcome by the finite-discrete CPT \
        plug-in of the identified functional, honouring analysis masks; no scalar-mean surrogate \
        or continuous density is claimed. Its refuter state refits the compiled program on \
        perturbed copies of the table, each a joint statistic over the vector of atom \
        probabilities: the distribution placebo, per-stratum normalization and full-table \
        total-variation stability over twenty 80-percent subsets, and under full twenty \
        50-percent subsets and bootstrap stability. The atoms are levels of a law, so the \
        treatment-keyed null refuters do not apply, and a resample that empties a cell the \
        functional reads has that refuter refused with its reason.",
}

crate::support::statement! {
    operation: EstimatorId::FunctionalDistribution,
    when: [crate::support::SupportInference::Frequentist],
    states: "Every atom probability publishes a 95% logit-scale delta-method interval from its \
        own bootstrap SE, expit(logit p̂ ± z·se/(p̂(1 − p̂))), which lies inside [0, 1]; a binary \
        {0, 1} outcome's interventional mean uses the Y = 1 atom's interval. On a series the \
        bootstrap refits on circular blocks of consecutive rows.",
}

crate::support::statement! {
    operation: EstimatorId::FunctionalDistribution,
    when: [crate::support::SupportInference::Bayesian],
    states: "One shared Rubin Bayesian-bootstrap Dirichlet(1,...,1)/Exp(1) row law for all \
        identified CPT factors (one weight per block of consecutive rows on a series): published \
        atoms are posterior mean probabilities with joint atom draws, joint outcomes and \
        conditional tables keep their probability uncertainty, a scalar mean posterior is \
        included only when defined, and no transferred prior is taken. Prior sensitivity replaces \
        the stability refuters.",
}

crate::support::statement! {
    operation: EstimatorId::GcmFit,
    states: "Fitted additive graphical-causal-model mechanisms, one per node, selected per node \
        by mean held-out predictive log-likelihood on one shared seeded 5-fold partition \
        (stratified on the outcome for categorical families) less a BIC-scaled parameter-count \
        penalty (k ln n / 2n per row), so a richer family wins only by predicting rows it did not \
        fit: linear-Gaussian, linear_interactions (every cross-parent product) and linear_spline \
        (additive cubic regression spline, three fixed quantile knots per parent with at least \
        five distinct values, plus cross-parent products of every smooth column) for continuous \
        nodes, discrete, discrete_interactions and discrete_spline for categorical nodes, and \
        constant only for a degenerate column. Selection is invariant to the units of the outcome \
        and of every parent (parents are standardized inside basis and categorical fits and \
        back-transformed); basis families are refused for a node with fewer than two parents or \
        fewer than 10 rows per expanded column (recorded in failed_families), and a categorical \
        fit that does not converge is refused with mechanism_fit_not_converged. Mechanisms refit \
        on each data click. A counterfactual is the one-treatment, one-outcome two-world ITE Y(a) \
        - Y(a0) by abduction, action and prediction (the control on the query, by default a hard \
        set to 0), not a factual-versus-counterfactual residual; unit-level ITEs are exact only \
        for invertible additive-noise mechanisms (linear-Gaussian, linear_interactions, \
        linear_spline, hierarchical linear, BVAR, state-space residual path, constant, GP \
        predictive mean, dynamic), whose disturbances are recovered by exact inversion \
        (diagnostic gcm.counterfactual, noise_inference=Invertible). Diagnostic \
        gcm.counterfactual.support reports the pooled treatment range and flags a unit whose \
        covariate cell or abducted disturbance lies outside the range observed in the arm it is \
        predicted into (counterfactual.unit_extrapolative); it is still predicted by \
        extrapolation. Per-unit effects are disclosed as equal by construction \
        (estimate.unit_effects_homogeneous) only when every path mechanism is additively \
        separable and no heterogeneity-capable family was fit on those paths; otherwise \
        gcm.counterfactual.heterogeneity_rejected names the rejected families and scores. Anomaly \
        attribution publishes the anomaly scores and Shapley noise contributions; change \
        attribution publishes the mechanism-swap Shapley contributions to the change of the mean \
        between two time-range populations; neither is an average treatment effect. A temporal \
        series is windowed circularly (every period equally often) and block-resampled as \
        gathered series. Its attribution refuters refit the whole vector of mean scores and \
        contributions on random row subsets (the held-out-population check of the fitted \
        mechanisms) and, under full, on bootstrap resamples, each reporting one joint chi-square \
        statistic; ATE-shaped contrast refuters do not apply. A counterfactual runs the \
        functional refuter state: the placebo treatment (the permuted treatment removes the \
        mechanism the abducted noise is pushed through), the cross-world sensitivity range, \
        subset stability and, under full, the placebo outcome and the bootstrap stability of the \
        whole procedure; subset stability of a homogeneous linear effect has a constant target \
        and is reported as a refuter that did not run.",
}

crate::support::statement! {
    operation: EstimatorId::GcmFit,
    when: [crate::support::SupportInference::Frequentist],
    states: "A counterfactual's sampling uncertainty is unavailable: neither mean_ite nor \
        unit_effects carries an interval (counterfactual.unit_effect_intervals is None; \
        diagnostic gcm.counterfactual.uncertainty_unavailable), because a unit's ITE is computed \
        under the fitted SCM, depends jointly on every path mechanism's parameters and on \
        disturbances abducted with them, and each family is selected on the same data, so a \
        delta-method interval conditional on the selected family would ignore selection. An \
        attribution with no replicate count publishes the point alone; with bootstrap replicates \
        on a series its interval is a whole-procedure circular-block multinomial bootstrap of the \
        lag-aligned times (blocks of at least the lag span plus one rows, each drawn at a uniform \
        start and wrapping) that refits every mechanism under the replicate's frequency weights, \
        with the replicate SD as SE (IntervalMethod CircularBlockSe); a declared \
        independent-subject or clustered design refuses the block resample.",
}

crate::support::statement! {
    operation: EstimatorId::GcmFit,
    when: [crate::support::SupportInference::Bayesian],
    states: "A Bayesian bootstrap over the fitted mechanisms, then abduction, action and \
        prediction on the original units for every draw. Discrete mechanisms are many-to-one: \
        their disturbance is drawn uniformly within the observed category's CDF bin once per draw \
        and replayed under both interventions (noise_inference=PosteriorNoise), so unit effects \
        downstream of them rest on a rank-preserving coupling recorded in the result's notes and \
        are not a point-identified unit ITE. unit_effects are the posterior mean of the per-draw \
        unit ITEs; the draws, standard error and credible interval describe mean_ite over the \
        observed units and carry mechanism-refit uncertainty only, so they are not an interval \
        for a population beyond the observed units (diagnostic gcm.counterfactual.bayesian).",
}

crate::support::statement! {
    operation: EstimatorId::GcmFitBayesian,
    states: "Bayesian-bootstrap posterior of the target mean anomaly scores under the fitted GCM, \
        conditional on mechanism-family selection from unweighted observed data: each draw refits \
        every mechanism under shared Dirichlet row weights (on a series, one Exp(1) weight per \
        contiguous block of at least the lag span plus one lag-aligned times) while holding \
        observed marginal reference statistics fixed, and the posterior is held to its \
        closed-form Dirichlet moments; members or atoms that disagree keep their posteriors and \
        publish none. It does not address model misspecification or identification uncertainty, \
        and runs the data refuters of gcm.fit with no prior-sensitivity state.",
}

crate::support::statement! {
    operation: EstimatorId::GcmAttributionBayesian,
    states: "Bayesian-bootstrap posterior of the mechanism-change Shapley contributions between \
        two time-range populations under the fitted GCM, conditional on mechanism-family \
        selection from the unweighted populations: one Dirichlet row-weight vector per population \
        (blocks of lag-aligned times on a series) is shared across its mechanism factors, and the \
        posterior is held to its closed-form Dirichlet moments; members or atoms that disagree \
        publish none. It does not address model misspecification or identification uncertainty.",
}

crate::support::statement! {
    operation: EstimatorId::StaticMediationLinear,
    states: "Static linear structural mediation on a complete-data DAG: additive linear parent \
        regressions with independent disturbances and no treatment-mediator interaction, whose \
        Direct and Mediated aliases denote the natural direct and indirect effects. The indirect \
        contrast reports total − direct (the total natural indirect effect) while identification \
        certifies the pure natural indirect effect; they coincide under the no-interaction \
        restriction (assumption mediation.no_interaction), so the identification claim is \
        downgraded to IdentifiedUnderParametricRestrictions with mediation.linear_no_interaction \
        whenever it runs. The natural direct effect Y(active, M(control)) - Y(control, \
        M(control)) for the treatment -> mediator, treatment -> outcome, mediator -> outcome DAG \
        under the compatible linear-Gaussian SCM replays the mediator's control-world value and \
        both outcome worlds from one abduced exogenous table and is point only. Validation runs \
        the static mediation-native suite (a placebo mediator targets the indirect effect; the \
        random common cause and subset target the requested contrast) and, for the natural direct \
        effect, the functional refuter state with a placebo treatment that removes the paths the \
        cross-world functional reads, a mediator placebo that returns the total effect and the \
        cross-world sensitivity range.",
}

crate::support::statement! {
    operation: EstimatorId::StaticMediationLinear,
    when: [crate::support::SupportInference::Frequentist],
    states: "The decomposition's interval is the pairs-bootstrap SD (se_bootstrap; se_analytic is \
        NaN); the natural direct effect publishes no sampling interval or repeated-sampling \
        coverage.",
}

crate::support::statement! {
    operation: EstimatorId::StaticMediationLinear,
    when: [crate::support::SupportInference::Bayesian],
    states: "Bayesian linear natural effects: the mechanism posteriors under the isotropic \
        conjugate Gaussian prior (the Study Bayesian conjugate configuration, including its prior \
        scale), then the natural-effect product; the natural direct effect published is the \
        posterior mean. A shared coefficient prior assigned to both mechanisms, an unmapped prior \
        artifact and an external power prior are refused by the mediation prior contract.",
}

crate::support::statement! {
    operation: EstimatorId::CellAipw,
    states: "Cell-saturated AIPW of the scalar cell mean for discrete joint Set interventions; on \
        the CoDetermined closure the same-tier joint do(t1, t2) is identified by joint adjustment \
        on the known closure ADMG, not by a supplied ADMG plug-in. Its cheap suite runs overlap \
        and the E-value on the requested-cell minus control-cell (arm 0) contrast, not the \
        intervention level; its full suite runs the effect refuters on that contrast.",
}

crate::support::statement! {
    operation: EstimatorId::ResponseInterventionGcomp,
    states: "Additive-GAM g-computation of one intervention coordinate for Set, Shift, Bernoulli, \
        Gaussian and Categorical interventions; Soft and Sequence interventions require a \
        structural or temporal model and are refused. On a graph class completions that agree \
        publish the joint influence-function band on shared rows, and completions that disagree \
        publish the completion identified set. Its refuter state is plugin-level: cheap runs \
        overlap on the level (an E-value is not defined for a level), full adds the overlap rule \
        and the sampling stability of the level (bootstrap, data subset, graph); contrast-shaped \
        refuters (placebo, dummy outcome, random and unobserved common cause, E-value, \
        sensitivity, Riesz) are not supported for a level, and on a class the reports are mixed \
        only when every completion answers the same level, with how far the completions disagree \
        reported.",
}

crate::support::statement! {
    operation: EstimatorId::ResponseBayesian,
    states: "Bayesian additive outcome regression for an intervention level or a response curve: \
        Gaussian, Bernoulli logit or probit, or Poisson log-link, with non-Gaussian draws \
        evaluated on the outcome scale; one treatment, complete observations, AllObserved. On the \
        CoDetermined closure the regression on the treatments and the closure's adjustment set is \
        additive in the treatments, so the published level is that model's joint level, not the \
        saturated cell mean, and a law with a treatment interaction is answered by the additive \
        model. On a graph class per-completion posteriors are not mixed \
        (estimate.envelope.response_posterior_not_mixed): completions that return the same \
        response publish that one posterior, disagreeing ones the completion identified set, and \
        no simultaneous band or multi-atom posterior mixture is published. On a level its refuter \
        state runs plugin-level overlap on the posterior-mean level and the prior and posterior \
        predictive checks of the outcome regression, and full adds the overlap rule and \
        level-native prior sensitivity (the response refitted at each prior-grid point and its \
        posterior-mean level read back, not a dose coefficient); a curve is refit as the \
        posterior mean curve under the same posterior path, prior and draws configuration.",
}

crate::support::statement! {
    operation: EstimatorId::ResponseKennedyDr,
    states: "Kennedy-style doubly robust response: a pseudo-outcome from cross-fitted \
        additive-GAM outcome and homoskedastic Gaussian treatment-density nuisances, smoothed by \
        a Gaussian local quadratic at an explicit caller bandwidth (Silverman's rule is refused). \
        The derivative estimand is the true slope m'(a), not a bandwidth-smoothed surrogate; an \
        elasticity is a*m'(a)/mu(a) at a positive treatment point and positive fitted response, \
        log_scale=treatment requires a positive evaluation point and log_scale=outcome a positive \
        fitted response. A response curve is evaluated pointwise (on a graph class per \
        completion), with only selected AIPW (OutcomeIndependentGiven(Z)), marginal right or left \
        Kaplan-Meier (IndependentGiven([])) and conditional right or left Cox IPCW \
        (IndependentGiven(Z)) observation pairs (docs/observation-contract.md), and no \
        conditional delayed entry, interval or truncation MLE, or joint observation and curve \
        bands.",
}

crate::support::statement! {
    operation: EstimatorId::ResponseKennedyDr,
    when: [crate::support::SupportInference::Frequentist],
    states: "The point value is the local-quadratic slope; identity-scale intervals are robust \
        bias-corrected (Calonico-Cattaneo-Titiunik, pilot bandwidth = caller bandwidth: \
        numerically the local-cubic slope for order 1 and the local-quartic curvature for order \
        2, each with its own Eicker-White SE), centred at the bias-corrected slope with that SE \
        as standard_error (diagnostic response.derivative_interval_bias_corrected). The \
        elasticity point is the local-quadratic ratio and its interval the bounded Fieller set \
        from the joint normal test for the bias-corrected local level and slope with their \
        heteroskedasticity-robust covariance, unbounded when the level is not separated from zero \
        (response.derivative_interval_unbounded; the point remains), with a local delta-method \
        standard_error; transformed intervals make no coverage claim. A curve's simultaneous \
        critical value is floored at the pointwise z. Intervals treat the cross-fitted \
        pseudo-outcome as data and condition on the fitted nuisances and the caller bandwidth.",
}

crate::support::statement! {
    operation: EstimatorId::ResponseKennedyDr,
    when: [crate::support::SupportInference::Bayesian],
    states: "Rubin Dirichlet(1,...,1)/Exp(1) row-weight posterior: every draw refits the \
        cross-fitted additive-GAM outcome and Gaussian treatment nuisances on its weighted \
        training folds and rebuilds the pseudo-outcome (not a frozen reweight), holding only the \
        caller bandwidth, fold assignment, spline knots and penalty fixed (assumption \
        bayesian.derivative.estimator_bootstrap). The value is the posterior mean of the weighted \
        local-quadratic coordinate; the credible interval and standard_error come from the \
        per-draw robust bias-corrected coordinate at the same bandwidth, scale transforms are \
        applied per draw, and an elasticity publishes this draw-based interval because the \
        per-draw transform carries the joint level and slope uncertainty. Coefficient priors and \
        transfer fail closed.",
}

crate::support::statement! {
    operation: EstimatorId::ResponseRieszAde,
    states: "Observed-law Gaussian-score Riesz average derivative with a cross-fitted \
        additive-GAM outcome derivative: the representer assumes the treatment is homoskedastic \
        Gaussian given the adjustment set with an additive mean (assumption \
        response.riesz_ade.gaussian_score); custom and uniform weighting are refused.",
}

crate::support::statement! {
    operation: EstimatorId::ResponseRieszAde,
    when: [crate::support::SupportInference::Frequentist],
    states: "The interval is the influence-function interval and conditions on the fitted \
        nuisances.",
}

crate::support::statement! {
    operation: EstimatorId::ResponseRieszAde,
    when: [crate::support::SupportInference::Bayesian],
    states: "Rubin Dirichlet(1,...,1)/Exp(1) row-weight posterior in which every draw cross-fits: \
        each fold refits the additive-GAM outcome and the Gaussian treatment law on its weighted \
        training rows and scores its held-out rows with the Riesz ADE, and the draw is the \
        weighted mean of the held-out scores (not a frozen-score reweight and not an in-sample \
        plug-in); quantile credible interval. Coefficient priors and transfer fail closed.",
}

crate::support::statement! {
    operation: EstimatorId::ResponseGamDerivative,
    states: "Additive-GAM plug-in gradient with at most two treatments, a common adjustment set \
        and a shared complete-case row set; not doubly robust. Treatment smooths are unpenalized \
        cubic regression splines on the nuisance basis (a roughness penalty would shrink the \
        gradient at first order) and adjustment smooths keep nuisance_lambda; differential \
        missingness across outcomes is refused. A Jacobian is published row-major, outcomes by \
        treatments, and a directional derivative is the unnormalized inner product of the \
        gradient with the supplied direction. Support at the evaluation point is a declared \
        diagnostic: the nearest-row joint criterion (response.joint_nearest_row_distance, \
        criterion nearest_row_leave_one_out_p95) reports the distance and its threshold.",
}

crate::support::statement! {
    operation: EstimatorId::ResponseGamDerivative,
    when: [crate::support::SupportInference::Frequentist],
    states: "The frequentist plug-in publishes a pointwise coefficient-sandwich band around the \
        gradient.",
}

crate::support::statement! {
    operation: EstimatorId::ResponseGamDerivative,
    when: [crate::support::SupportInference::Bayesian],
    states: "Rubin Dirichlet(1,...,1)/Exp(1) row-weight posterior: each draw refits the additive \
        regression spline under the draw's weights with fixed knots and penalty; the pointwise \
        quantile bands cover the derivative when the additive components lie in, or are well \
        approximated by, the cubic-spline space, and sieve approximation bias is not inside them. \
        Coefficient priors and transfer fail closed.",
}

crate::support::statement! {
    operation: EstimatorId::InterferenceHtHajek,
    states: "Design-based Horvitz-Thompson / Hájek exposure contrast under the known assignment \
        design; the variance is the conservative Young bound, not Aronow-Samii. A custom exposure \
        mapping, and a cluster assignment with a mapping other than NeighborFraction, refuse with \
        construction_not_supported. The network and the realized assignment freeze at prepare and \
        the unit table is the data, so a refresh executes on new outcomes under the frozen design.",
}

crate::support::statement! {
    operation: EstimatorId::InterferenceBayesianGaussian,
    states: "Finite-network Gaussian potential-outcome posterior for the supplied units and fixed \
        graph under Y_i(z,g) = alpha + beta*z + gamma*g + epsilon_i, the same unit disturbance \
        shared across exposure-specific potential outcomes: an analytic conjugate Gaussian \
        backend, variance fixed to one, and an independent Normal(0, prior_sd²) coefficient \
        prior. The estimand is the finite-network average to-minus-from contrast; inference \
        conditions on the realized assignment and is model based, with no superpopulation or \
        design-based randomization guarantee, and there is no re-randomization test. Only \
        Bernoulli assignment with NeighborCount exposure is admitted, with a full-rank observed \
        intercept, own-treatment and neighbor-count design and both queried exposure levels in \
        the realized assignment. Refresh refits outcomes under the frozen network and assignment.",
}

crate::support::statement! {
    operation: EstimatorId::TransportTrialIpw,
    states: "Binary trial-to-target ATE by Dahabreh IPW from caller-supplied trial membership and \
        known selection and treatment probabilities, with the delta-method SE of that ratio of \
        means over iid rows (on a series the Newey-West long-run variance of its per-row \
        influence at the block length); the inner ResponseCurve names the treatment and outcome \
        only and is not a dose-response estimate. It reads a formula only through its \
        certificate, so every certified case of a class is estimated by this one weighting. A \
        derivative or non-mean inner response, an embedded population, an observation mechanism \
        or a temporal attachment refuse with construction_not_supported. The selection diagram \
        and trial column bindings freeze at prepare, and each execution reads the trial columns \
        from its own data.",
}

crate::support::statement! {
    operation: EstimatorId::TransportTrialBayesianBootstrap,
    states: "Dirichlet(1,...,1) posterior over the observed trial rows of the same \
        trial-to-target IPW contrast (on a series trial rows share their block's weight), \
        conditional on the supplied selection and treatment probabilities, the selected trial \
        sample size and the target sample size; it carries no uncertainty from fitted probability \
        models or target sampling, the backend and coefficient-prior settings do not define it, \
        and supplied coefficient and transferred priors refuse.",
}

crate::support::statement! {
    operation: EstimatorId::TemporalLinearAdjustment,
    states: "Temporal linear adjustment: least-squares slope fits of the outcome on the \
        lag-aligned unfolded back-door design (each design row keeps its lag window from the \
        original series, and the sampling weights of a resampled series are read by the fits); a \
        pulse runs it directly rather than slicing a ResponseCurve surface. A one-modifier \
        conditional effect is (beta_T + beta_TxW * mean(W)) * (active - control); more than one \
        modifier and a multi-step window are refused. The cross-world readings with one lag are \
        linear points: the nested direct effect is the direct slope times the treatment contrast, \
        the path-specific effect the one-mediator edge product, a counterfactual the total slope \
        times the contrast, and the interventional distribution the linear interventional mean, \
        not a discrete atom table. On a graph class it runs on every identified completion and \
        publishes the completion-weighted mean (enumeration is not a posterior probability). A \
        mapped coefficient prior is refused. Its cheap suite runs the E-value (overlap is not \
        applicable on a temporal-unfolded design, surfaced as a refute.validator.not_applicable \
        diagnostic); a conditional effect runs the functional refuter state instead: the \
        circular-shift placebo treatment, contiguous-window subset stability and, under full, the \
        placebo outcome and the negative-control outcome, pre-trend and anticipation checks, the \
        placebo and control checks at the exact null 0 and the stability checks at the original \
        value (a planted effect of the treatment of the pulse period is detected by the pre-trend \
        check); its circular-block bootstrap stability is refused, not run, because the \
        interaction design reads no sampling weights.",
}

crate::support::statement! {
    operation: EstimatorId::TemporalLinearAdjustment,
    when: [crate::support::SupportInference::Frequentist],
    states: "Uncertainty, when replicates are requested, is one shared circular-block bootstrap \
        of the lag-aligned series times that refits every regression the point reads (nuisance \
        and adjustment coefficients and any modifier mean included) on every identified \
        completion or atom with the frozen weights reapplied; the block length is max(span, \
        ⌈m^{1/3}⌉) over the m shared times, lengthened to ⌈b_PW·m^{1/6}⌉ (the Politis-White \
        length at the fixed-b rate) when an influence, the mixture score or a normal-equation \
        score is persistently dependent, and the replicate SD carries the circular fixed-b and \
        Bartlett kernel-bias factors (CircularBlockSe); \
        estimate.temporal.circular_block_se.short_series warns when the score effective rows fall \
        below 155 (docs/short-series-thresholds.md). With several completions an Imbens-Manski \
        interval for the identified set is read off the same replicates (identified_set_interval: \
        it covers a retained completion's effect with asymptotic probability at least 90%, and is \
        flagged truncated when the completion enumeration or its audit is capped). No interval is \
        published when no replicates are requested, the bootstrap is cancelled, or too few \
        replicates survive.",
}

crate::support::statement! {
    operation: EstimatorId::TemporalLinearAdjustment,
    when: [crate::support::SupportInference::Bayesian],
    states: "Each regression has a tempered Gaussian-likelihood posterior under the isotropic \
        slope prior (residual variance plugged in; covariance widened by the aligned rows over \
        the effective rows of the slope scores); draw d of every regression enters draw d of the \
        functional, the published point is the functional at the posterior-mean coefficients and \
        the interval is equal-tailed. One completion publishes that posterior; several publish \
        the completion-weighted mean of the posterior means and an interval for the identified \
        set over the completion posteriors, which are not mixed. The functional refuter state \
        runs the placebo treatment, prior sensitivity and, under full, the placebo outcome, the \
        posterior predictive check of a lag-aware reference model and the control checks.",
}

crate::support::statement! {
    operation: EstimatorId::BayesianTemporalGcomp,
    states: "Bayesian g-computation on the lag-aligned temporal adjustment design: conjugate or \
        Laplace fits of each stationary Gaussian mechanism once on its complete observed rows, \
        reusing its coefficient draws across time copies; a unit counterfactual is the posterior \
        of the total slope times the treatment contrast with an equal-tailed credible interval \
        and its draws. Transfer binds lag-aware coefficient names (coef_<var>@lag<k>): transfer \
        across a different lag, window or covariate layout, or from an artifact without lag-aware \
        names, fails closed unless an explicit NamedParameters mapping is declared; multi-step \
        windows refuse transfer and keep isotropic per-mechanism priors, and HMC composition is \
        refused. On a graph class every identified completion is fitted and, with a ClassPrior, \
        aggregate_effect_envelope mixes the draws and retains unidentified mass (the blended mean \
        is identified-mass-only under default EnvelopeOptions); a capped completion search cannot \
        confer class-wide identification (full_mass_scope, truncated_atoms) or publish a \
        full-class mixture. Its cheap suite runs the E-value and the predictive checks (overlap \
        is not applicable on a temporal-unfolded design); the posterior predictive check checks \
        each stationary mechanism and adds a lag-1 residual-autocorrelation discrepancy, the \
        prior predictive check simulates from the prior in force, and full prior sensitivity \
        refits the composed effect. Over a class graph posterior an average effect mixes the \
        frequentist-style suite (no predictive checks, no prior sensitivity).",
}

crate::support::statement! {
    operation: EstimatorId::TemporalSequentialGcomp,
    states: "Sequential g-computation of a sustained treatment window: every treatment offset is \
        intervened on, on an identified unfolded linear-additive DAG, AllObserved complete rows, \
        no split, with no last-step collapse; on a graph class it runs on the directed \
        completions and bidirected MAG completions are unevaluable, their mass retained. Cheap \
        and full refit the actual sequential model with the intervention window preserved; \
        single-regression sensitivity formulas are not applicable, and sequential \
        unobserved-confounder perturbations are available. Frequentist uncertainty resamples \
        circular blocks of consecutive lag-aligned rows shared across mechanisms (at least \
        max(max lag + 1, ⌈n^{1/3}⌉) rows, lengthened to ⌈b_PW·n^{1/6}⌉, at most n/3, when the \
        contrast influence or a normal-equation score is persistently dependent), with the \
        replicate SD scaled by the circular-Bartlett fixed-b factor.",
}

crate::support::statement! {
    operation: EstimatorId::TemporalLaggedInstrument,
    states: "Wald contrast of a lagged instrument on the unfolded window graph: the effect of the \
        treatment under the declared exclusion and exogeneity of the lag.",
}

crate::support::statement! {
    operation: EstimatorId::BayesianTemporalLaggedInstrument,
    states: "Reduced-form ratio posterior of the same lagged-instrument effect, under the \
        declared exclusion and exogeneity of the lag.",
}

crate::support::statement! {
    operation: EstimatorId::TemporalMediation,
    states: "Temporal linear mediation (path product): one mediator, lag-one treatment, linear \
        additive mechanisms without treatment-mediator interaction; the mediator (M ~ T + S), \
        outcome (Y ~ T + M + S) and reduced-form (Y ~ T + S) regressions and the refuters share \
        one adjustment set per horizon, S(h) = I(h) (the T→Y back-door set) plus every parent of \
        M and Y that is not a treatment or mediator descendant, certified on the unfolded DAG as \
        a T→M, joint (T, M)→Y and T→Y back-door set and recorded in the \
        temporal_mediation.adjustment_sets assumption and the mediation_grid slice adjustment. A \
        horizon whose mediator-outcome confounding only a treatment descendant would block is \
        refused (NotCertified); treatment-induced intermediate covariates require a larger path \
        model; natural effects use the explicit no-interaction alias. With zero replicates no SE \
        is published. On a TemporalCpdag it runs independently on every valid TemporalDag \
        completion and horizon, each adjusting its own S(h), and returns the completion \
        identified set, never an enumeration-weighted mean: completions that fit different \
        designs, an unidentified or capped completion and several horizons keep an unbanded \
        identified set (per-completion iid analytic SEs are NaN); latent-confounded natural \
        mediation on a TemporalPag is not claimed. Its cheap suite runs placebo-mediator and \
        random-common-cause contrast refits plus empirical binary mediator-range overlap when \
        applicable, per completion and horizon against its own effect; full adds \
        contiguous-window stability.",
}

crate::support::statement! {
    operation: EstimatorId::BayesianTemporalMediation,
    states: "Bayesian temporal mediation: independent Gaussian mechanism posteriors composed per \
        draw, retaining the per-draw decomposition, with the per-horizon adjustment set S(h) of \
        temporal.mediation. On a TemporalCpdag it runs per completion and horizon, with \
        per-horizon identified sets and a primary scalar that is non-authoritative without a \
        ClassPrior; mapped mechanism-prior transfer binds per completion and cannot upgrade \
        identification or invent class probabilities. Its cheap suite adds mechanism predictive \
        checks to the mediation refuters; full adds contiguous-window stability and contrast \
        prior sensitivity.",
}

crate::support::statement! {
    operation: EstimatorId::TemporalResponseGcomp,
    states: "Temporal dose-over-horizon and policy-path g-computation (\
        TemporalResponseSpec required): the outcome at each horizon regressed on the lag-aligned \
        treatment and that horizon's certified adjustment and evaluated at the intervention \
        (curves, Set, Shift and Soft), or unfolded sequential g-computation for multi-step and \
        joint Sequence, Soft multiplicative and truncated_shift interventions. Soft \
        multiplicative scales the structural assignment; truncated_shift defines the \
        population-mean-targeting shift f_policy = f + clip(mu + delta, l, u) - mu with mu = E[f] \
        under the preceding interventions, preserving parent effects and innovations, and \
        outcomes are not clipped. Joint single-time Sequence is supported when every coordinate \
        is identified; nested Sequence is refused. A derivative is the local linear slope at one \
        horizon rescaled at the requested point (identity, log, elasticity, observed-weight \
        average, Jacobian, directional); order other than one, uniform or custom weighting, more \
        than one horizon and a mapped coefficient prior are refused. Completions and horizons are \
        not mixed: a graph class publishes the completion identified set (pointwise minimum and \
        maximum over completion surfaces, no weighted mean and no class-level band) with a \
        disagreement diagnostic, and a derivative the completion-weighted mean slope. The \
        selected-AIPW outcome nuisance conditions on the declared observation set and on every \
        downstream design column, so the pseudo-outcome regression is orthogonal to the estimated \
        selection probability; IndependentGiven(Z) lag-aligns Z at the policy treatment offset; \
        unsupported non-Complete observation pairs refuse at compile. A declared feedback \
        mechanism publishes the finite-horizon rollout of the declared dynamics \
        (model.delayed_feedback.finite_horizon), which are declared, not fitted, and carry no \
        band. Its refuters run the TemporalDag Pulse-native suite on each requested horizon's own \
        Pulse witness (overlap, the placebo and sensitivity checks and, under full, the subset \
        and circular-block checks); a curve re-runs the whole temporal executor on perturbed \
        series (the treatment series with time-ordered blocks of about n^(1/3) steps shuffled, \
        under full a circular 80% window), and the random common cause is not applicable because \
        each horizon's adjustment is a certified set of lagged nodes of the supplied graph.",
}

crate::support::statement! {
    operation: EstimatorId::TemporalResponseGcomp,
    when: [crate::support::SupportInference::Frequentist],
    states: "With bootstrap replicates (Study default 199) pointwise SEs come from a joint \
        circular-block bootstrap of lag-aligned rows (block max(max(unfolded span, \
        ceil(sqrt(n))), min(ceil(b_PW·n^(1/6)), n/3)), recorded as \
        response.temporal.block_length), every horizon refit on the same resampled times with \
        covariate averages recomputed, deviations scaled by the circular-Bartlett fixed-b \
        critical-value ratio, the HC1 factor and each cell's kernel-bias factor \
        (response.temporal.kernel_bias_factor; response.temporal.effective_rows, and \
        response.temporal.block.short_series below 15). The pointwise band is mean ± 1.96 SE for \
        the population level E[Y_h | do(A)], and a simultaneous band over the dose × horizon grid \
        (max-studentized deviation, at least 40 replicates) is published beside it \
        (response.simultaneous_band.*); a derivative publishes a scalar interval or a pointwise \
        band with a sup-t simultaneous band from the same replicates, and on a graph class the \
        shared replicates reapply the frozen completion weights. With zero replicates no band is \
        published (estimate.temporal_response.no_band_method): the analytic homoskedastic band \
        would treat lag-aligned rows as independent. Observation-adjusted curves and single Set \
        or Shift responses resample lag-aligned outcome-time tuples and refit the observation \
        nuisance and every horizon.",
}

crate::support::statement! {
    operation: EstimatorId::TemporalResponseBayesian,
    states: "Bayesian temporal response with per-horizon identified designs: a Gaussian additive \
        outcome regression, one treatment, AllObserved, complete observations. Each horizon's \
        likelihood is tempered by 1/kappa_h (a generalized power posterior; kappa_h is the \
        largest autoregressive-prewhitened Newey-West long-run-variance ratio of that horizon's \
        grid-cell level scores, floored at 1; diagnostic response.temporal_bayesian.tempering), \
        because lag-aligned h-step residuals are MA(h-1) when the outcome or treatment is \
        persistent; heteroskedasticity and mean misspecification are not corrected. Pointwise \
        credible intervals and a simultaneous credible band over the grid (max-studentized \
        deviation of the draws; across horizons a product of independent per-horizon posteriors, \
        not a joint horizon posterior) condition on the observed covariate and treatment average; \
        a derivative publishes an equal-tailed interval, or a pointwise band with a sup-t \
        simultaneous band, from joint draws. Multi-step and joint Sequence overlays use \
        sequential mechanism posteriors. The five supported non-Complete observation pairs use \
        estimate.temporal_observed_bayes: Gaussian SEM latent-trajectory Gibbs under declared \
        ignorable joint-trajectory CAR and distinct priors, with pointwise and joint-draw \
        simultaneous bands. On a graph class the completion posteriors are not mixed: one \
        completion publishes its band, several the union of their credible intervals as an \
        envelope band for the identified set, and a ClassPrior publishes \
        conditional_on_identified only when every identified atom is aligned and unidentified \
        mass is zero. Its refuters add the prior and posterior predictive checks of the witness \
        regression and, under full, prior sensitivity. No nonlinear or stochastic-policy response \
        claim.",
}

#[cfg(test)]
mod names {
    use super::{EstimatorId, IdentifierId};

    /// `ALL` is generated from the enum's own variant list, so every variant
    /// is present exactly once; distinct wire names keep `FromStr` injective.
    #[test]
    fn each_catalog_round_trips_through_from_str_with_distinct_wire_names() {
        fn check<T>(catalog: &'static str, all: &[T], unknown: &str, as_str: fn(&T) -> &'static str)
        where
            T: std::str::FromStr + PartialEq + std::fmt::Debug + Copy,
            T::Err: std::fmt::Debug,
        {
            for id in all {
                assert_eq!(as_str(id).parse::<T>().unwrap(), *id, "{catalog} {id:?}");
            }
            assert!(unknown.parse::<T>().is_err(), "{catalog} unknown wire name");
            let names: std::collections::HashSet<_> = all.iter().map(as_str).collect();
            assert_eq!(names.len(), all.len(), "{catalog} wire names are distinct");
        }
        check("identifier", IdentifierId::ALL, "not.an.identifier", IdentifierId::as_str);
        check("estimator", EstimatorId::ALL, "not.an.estimator", EstimatorId::as_str);
    }

    #[test]
    fn quasi_experimental_designs_declare_their_own_identifier() {
        use antecedent_core::{
            CausalQuery, LocalPolynomialRatioQuery, PanelDidQuery, SyntheticControlQuery,
            SyntheticPanelMethod, VariableId,
        };
        use std::sync::Arc;

        let variable = VariableId::from_raw(0);
        let did = PanelDidQuery::new(
            variable,
            Vec::<bool>::new(),
            Vec::<bool>::new(),
            Vec::<Arc<str>>::new(),
            Vec::<Arc<str>>::new(),
        );
        assert_eq!(
            IdentifierId::for_design_query(&CausalQuery::PanelDid(did)).as_str(),
            "quasi.parallel_trends"
        );
        let mut synthetic = SyntheticControlQuery::new(
            variable,
            Vec::<Arc<str>>::new(),
            Vec::<i64>::new(),
            "unit",
            1,
        );
        for (method, wire) in [
            (SyntheticPanelMethod::Control, "quasi.convex_donor_counterfactual"),
            (SyntheticPanelMethod::DifferenceInDifferences, "quasi.convex_unit_time_trends"),
        ] {
            synthetic.method = method;
            assert_eq!(IdentifierId::for_synthetic_panel(method).as_str(), wire);
            assert_eq!(
                IdentifierId::for_design_query(&CausalQuery::SyntheticControl(synthetic.clone()))
                    .as_str(),
                wire
            );
        }
        for (kink, wire) in
            [(false, "quasi.fuzzy_rd.local_ratio"), (true, "quasi.regression_kink.local_ratio")]
        {
            let ratio = LocalPolynomialRatioQuery {
                outcome: variable,
                treatment: variable,
                running: variable,
                cutoff: 0.0,
                bandwidth: 1.0,
                kink,
                options: None,
            };
            assert_eq!(IdentifierId::for_local_ratio(kink).as_str(), wire);
            assert_eq!(
                IdentifierId::for_design_query(&CausalQuery::LocalPolynomialRatio(ratio)).as_str(),
                wire
            );
        }
    }
}
