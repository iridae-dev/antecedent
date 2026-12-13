//! The compiled program families that lower outside the route matrix, as one table.
//!
//! One row per family: its name and the [`RouteFamily`](crate::planner::RouteFamily) that
//! lowers it. The capability unit its support status is read under is derived from the two
//! (`canonical_unit!`); no row writes it. `program_families!` hands every row to
//! a generator macro, and the generators build from it the `PlanRoute` variants with
//! their stable names and families (`registry`), the `ProgramCell` variants with their
//! stable names, plan routes and every exhaustive match over them (`planner::lowered`).
//! Adding a family is one row here.
//!
//! A row's name is its identity: `ProgramCell::as_str` and `PlanRoute::as_str` write it
//! into claim ids, contract seals and evidence manifests. A row is never renamed, and
//! rows keep their order.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Expand `$generator! { [$context] rows }` over every program-family row.
///
/// A row is `doc name => RouteFamily variant;`, the doc being
/// the plan route's public doc. `$context` is passed through first, in brackets, so a
/// generator can join the rows to a table of its own.
macro_rules! program_families {
    ($generator:ident $([$($context:tt)*])?) => {
        $generator! {
            [$($($context)*)?]
            /// Complete observational policy learning and scoring.
            ObservationalPolicy => DesignBased;
            /// Observation, intervention, or parameter redraw over a declared composed model.
            DeclaredObservation => Structural;
            /// Exact posterior update of a declared finite or conjugate model.
            ObservationPosteriorUpdate => Structural;
            /// Exact evidence requirement for a declared probability threshold.
            ObservationEvidenceRequirement => Structural;
            /// Joint measured-signal observation of a composed finite model.
            JointMeasuredObservation => Structural;
            /// Dependent-error measurement of one finite construct.
            DependentMeasuredObservation => Structural;
            /// Fitted dependent-error measurement with posterior draws.
            FittedDependentMeasuredObservation => Structural;
            /// Model-derived paired intervention worlds and a decision.
            CyclicActionWorldDecision => Cyclic;
            /// Joint fitted-mechanism posterior predictive action worlds.
            CyclicPosteriorActionDecision => Cyclic;
            /// Target-population feedback standardization over a cyclic fit and a decision.
            CyclicTargetFeedbackDecision => Cyclic;
            /// Checked bridge transport and predictive utility.
            BridgeTransportDecision => Structural;
            /// Premise assessment of a checked bridge transport.
            BridgeTransportPremiseAssessment => Structural;
            /// Matched bridge validation and conditional predictive utility.
            AssessedBridgeTransportDecision => Structural;
            /// Envelope-robust predictive utility under matched bridge validation.
            AssessedBridgeRobustDecision => Structural;
            /// Predictive utility under an independent target-line posterior.
            AssessedBridgePosteriorDecision => Structural;
            /// Fitted source-target effect posterior and utility.
            JointTransportEffectDecision => Structural;
            /// Trial inverse-probability-weighted transport and a decision.
            TrialIpwTransportDecision => Structural;
            /// Trial inverse-probability-weighted predictive transport and a decision.
            TrialIpwPredictiveDecision => Structural;
            /// Joint source-target predictive transport and a decision.
            JointTransportPredictiveDecision => Structural;
            /// Target-population time-ordered path-specific transport.
            TemporalPathTransport => Temporal;
            /// Sampled paired contrast on a time-ordered selection graph.
            SampledTemporalPathTransport => Temporal;
            /// Full-refit bootstrap contrast on a continuous sequential chain.
            ContinuousChainTransport => Temporal;
            /// Whole-chain resampling union around an assumption envelope.
            SamplingAssumptionUnion => PropagationChain;
            /// Whole-chain resampling union with independent and identically distributed units.
            IidSamplingAssumptionUnion => PropagationChain;
            /// Compiler-generated whole-cluster bootstrap assumption union.
            ClusterSamplingAssumptionUnion => PropagationChain;
            /// Whole-chain resampling union with moving-block resampling.
            MovingBlockSamplingAssumptionUnion => PropagationChain;
            /// Complete cluster draws stay within each declared stratum and preserve the cluster's member rows.
            StratifiedClusterSamplingAssumptionUnion => PropagationChain;
            /// Overlapping blocks stay consecutive within their declared series, including interleaved series.
            StratifiedMovingBlockSamplingAssumptionUnion => PropagationChain;
            /// Two-stage draws select source panels and preserve consecutive blocks within the sampled panel.
            PanelBlockSamplingAssumptionUnion => PropagationChain;
            /// An observational policy value under m-out-of-n full-refit subsampling.
            PolicySubsampling => DesignBased;
            /// Sequential policy evaluation with a reliability diagnostic.
            SequentialPolicyReliability => DesignBased;
            /// Replay a bundle with a compiler-executed terminal.
            BundleRecomputation => PropagationChain;
            /// Decision at a cutoff in a posterior or sampling interval coordinate.
            BridgeIntervalThreshold => PropagationChain;
            /// Percentile confidence interval with whole-trial refits of an estimated mapping.
            TrialBridgePercentileInterval => PropagationChain;
            /// The equal-tailed credible interval of a joint posterior affine pushforward.
            PosteriorAffineBridge => PropagationChain;
            /// Joint outcome rows mapped into a declared vector of target coordinates.
            JointOutcomeBridge => PropagationChain;
            /// Sharp image of a scalar identified set.
            IdentifiedSetBridge => PropagationChain;
            /// A sampling distribution carried through a fixed map or a validation-trial refit.
            SamplingDistributionBridge => PropagationChain;
            /// Bundle replay with a live scientific bridge terminal.
            BridgeBundleRecomputation => PropagationChain;
            /// Bundle replay with a refitted cyclic posterior producer.
            CyclicPosteriorBundleRecomputation => PropagationChain;
            /// Bundle replay with an embedded cyclic posterior fit node.
            CyclicPosteriorNodeBundleRecomputation => PropagationChain;
            /// Bundle replay with an embedded trial-IPW fit node.
            TrialIpwNodeBundleRecomputation => PropagationChain;
            /// Bundle replay with a graph-imputation transport fit.
            GraphImputationTransportNodeBundleRecomputation => PropagationChain;
            /// Bundle replay with a joint source-target effect fit.
            JointTransportEffectNodeBundleRecomputation => PropagationChain;
            /// Bundle replay with an embedded joint predictive transport fit and decision.
            JointTransportPredictiveNodeDecisionBundleRecomputation => PropagationChain;
            /// Bundle replay with an embedded trial-IPW predictive fit and decision.
            TrialIpwPredictiveNodeDecisionBundleRecomputation => PropagationChain;
            /// Fit the cyclic posterior, standardize over the target frame and score the decision.
            ///
            /// # Errors
            /// A changed execution seed, a source or model refusal, or an invalid target frame.
            CyclicTargetFeedbackNodeDecisionBundleRecomputation => PropagationChain;
            /// Bundle replay with an embedded graph-imputation predictive fit and decision.
            GraphImputationPredictiveNodeDecisionBundleRecomputation => PropagationChain;
            /// Bundle replay with an embedded assessed-bridge posterior fit and decision.
            AssessedBridgePosteriorNodeDecisionBundleRecomputation => PropagationChain;
            /// Bundle replay with an embedded sequential policy reliability fit.
            SequentialPolicyReliabilityNodeBundleRecomputation => PropagationChain;
            /// Checked connected components and a joint posterior decision.
            JointComponentPosteriorDecision => PropagationChain;
            /// Checked connected components with a bounded-component posterior decision.
            BoundedComponentPosteriorDecision => PropagationChain;
            /// Bundle replay with a parameter-posterior decision terminal.
            PosteriorDecisionBundleRecomputation => PropagationChain;
            /// Joint optimum set across declared structural and preference states.
            IntegratedScheduleDecision => PropagationChain;
            /// Bundle replay with a retained cohort and affine decision terminal.
            CohortDecisionBundleRecomputation => PropagationChain;
            /// Bundle replay with an exact or sampled transport point and an affine terminal.
            CounterfactualTransportDecisionBundleRecomputation => PropagationChain;
            /// Sharp binary principal-surrogate bounds from jointly observed randomized endpoints.
            PatientSurrogateIdentification => DesignBased;
            /// Bundle replay with an active ledger pool and affine decision terminal.
            LedgerPooledDecisionBundleRecomputation => PropagationChain;
            /// Complete marginal and conditional PAG identification.
            DirectPagIdentification => Structural;
            /// Paired subject inference across a joint longitudinal selection and MNAR box.
            LongitudinalJointSensitivity => PropagationChain;
            /// A graph-selection imputation composite.
            GraphImputation => GraphImputation;
            /// Graph-imputation effect posterior and downstream utility.
            GraphImputationEffectDecision => GraphImputation;
            /// Graph-imputation Bernoulli predictive-world draws and a decision.
            GraphImputationBernoulliPredictiveWorldDecision => GraphImputation;
            /// Graph-imputation Gaussian target predictive-world draws and a decision.
            GraphImputationGaussianTargetPredictiveWorldDecision => GraphImputation;
            /// Graph-imputation Bernoulli predictive decision with a whole-cluster bootstrap.
            GraphImputationBernoulliPredictiveClusterBootstrapDecision => GraphImputation;
            /// Graph-imputation Gaussian predictive decision with a whole-cluster bootstrap.
            GraphImputationGaussianPredictiveClusterBootstrapDecision => GraphImputation;
            /// Graph-imputation target standardization and downstream utility.
            GraphImputationTransportDecision => GraphImputation;
            /// Graph-imputation transport with a whole-cluster bootstrap.
            GraphImputationTransportClusterBootstrapDecision => GraphImputation;
            /// Graph-imputation transport with a confounded target.
            GraphImputationConfoundedTransportDecision => GraphImputation;
            /// Graph-imputation confounded transport with a whole-cluster bootstrap.
            GraphImputationConfoundedTransportClusterBootstrapDecision => GraphImputation;
            /// Graph-imputation transport over mixed target covariates.
            GraphImputationKernelTransportDecision => GraphImputation;
            /// Graph-imputation mixed-covariate kernel transport with a whole-cluster bootstrap.
            GraphImputationKernelTransportClusterBootstrapDecision => GraphImputation;
            /// Graph-imputation confounded kernel transport with a whole-cluster bootstrap.
            GraphImputationConfoundedKernelTransportClusterBootstrapDecision => GraphImputation;
            /// Graph-imputation transport under a missing-at-random target.
            GraphImputationMarTransportDecision => GraphImputation;
            /// A scientifically closed categorical posterior candidate.
            CategoricalPosteriorCandidate => CategoricalPosteriorCandidate;
            /// A bounded fixed-shift MNAR operation.
            MnarFixedShift => DesignBased;
            /// Latent additive soft-intervention discovery and prediction.
            LatentSoftIntervention => Structural;
            /// Forecasts of timestamped events and their composed world responses.
            EventProcess => Structural;
            /// A fitted joint multi-channel panel response over its declared program worlds.
            JointPanelResponse => JointPanel;
            /// A fitted joint panel response under a piecewise or smooth time-varying mechanism.
            JointPanelTimeVarying => JointPanel;
            /// A joint panel response pooled over multiply imputed completed panels.
            JointPanelImputation => JointPanel;
            /// A search for the best program over a fitted joint panel response.
            JointPanelProgramSearch => JointPanel;
            /// Held-out selection of a program from randomized or instrumented candidates.
            JointPanelProgramSelection => JointPanel;
            /// An independent experiment conditioning a joint panel or design law, and the
            /// decision and next-study value read from the conditioned law.
            JointPanelExperiment => JointPanel;
            /// A design-native joint functional with its retained design proof.
            JointDesign => JointPanel;
            /// A validation check of a compiled temporal structure search on the study's own data.
            DiscoveryValidation => Discovery;
            /// Permutation falsification of a study's declared DAG against its retained table.
            GraphFalsification => Structural;
            /// The transported static path-specific counterfactual of a supplied affine
            /// additive-noise model.
            TransportedPathSpecific => Structural;
            /// An edge-strength or do-contrast operation of a prepared study on its own fitted
            /// model.
            FittedModelAttribution => Structural;
            /// A do-sampler, evaluation or nested counterfactual of a prepared study on its own
            /// fitted model.
            FittedModelSimulation => Structural;
            /// A process-local feedback system of declared callback mechanisms, solved by
            /// Newton's method.
            LocalCyclicCallback => Cyclic;
            /// A structural decision over supplied point, graph-dependent, weighted-atom or scenario claims.
            SuppliedClaimDecision => PropagationChain;
            /// A decision over per-action identified sets of utility, supplied or enclosed from input sets.
            IdentifiedSetDecision => PropagationChain;
            /// A decision contract evaluated on a declared aligned law or a grid of means.
            ContractLawDecision => PropagationChain;
            /// A functional of one action's utility under a declared aligned law.
            DecisionFunctionalValue => PropagationChain;
            /// A decision or functional over several supported inputs, with support decided per action.
            SupportedInputDecision => PropagationChain;
            /// A decision over the surface of an assumption-sensitivity artifact.
            SensitivityDecision => PropagationChain;
            /// An inverse decision query over forward evidence, or its finite-enumeration baseline.
            InverseQueryDecision => PropagationChain;
            /// Ranking statements over aligned decision draws.
            DecisionDrawsRanking => PropagationChain;
            /// Catalogued posterior sources adapted to a future candidate signal.
            PriorSignalAdaptation => Planning;
            /// The evidence obligations a failed identification owes.
            EvidenceObligations => Planning;
            /// The Bayes action and expected regret of a finite decision problem under state draws.
            FiniteActionDecision => PropagationChain;
            /// A bounded search over adaptive policy families against a response source.
            AdaptivePolicySearch => Planning;
            /// A search for the declared studies that repair a failed identification contract.
            IdentificationRepair => Planning;
            /// The cheapest declared studies that make a failed multi-source decision identify.
            StudyAdditionPlanning => Planning;
            /// A frozen z-transport failure and the declared evidence that would repair it.
            ZTransportEvidencePlanning => Planning;
            /// A ranking of candidate designs under an objective over a graph posterior.
            DesignRanking => Planning;
            /// Further choice studies ranked by expected value of sample information.
            ChoiceStudyRanking => Planning;
            /// Identification flags of graphs and graph posteriors, with and without interventions.
            StructureIdentification => Planning;
            /// Classical sID, the evidence-catalog search and binding, and meta-transport identification.
            ClassicalTransportIdentification => DesignBased;
            /// Single-source z-transport, its catalog binding and the two-source combination.
            ZTransportIdentification => DesignBased;
            /// Multi-source mz-transport identification and its catalog binding.
            MzTransportIdentification => DesignBased;
            /// Mixed-source proof search and its catalog binding.
            MixedSourceIdentification => DesignBased;
            /// Conditional transport over a latent-confounded selection ADMG.
            AdmgConditionalTransportIdentification => DesignBased;
            /// General finite counterfactual transport identification.
            CounterfactualTransportIdentification => DesignBased;
            /// Recovery of a law from one partially observed pattern law.
            ObservationRecoveryIdentification => DesignBased;
            /// Recovery of an ordered response chain.
            ChainRecoveryIdentification => DesignBased;
            /// The raw contrast of two arms, its comparison with an adjusted estimate, and a
            /// mean-outcome pair on declared reporting scales.
            DescriptiveComparison => DesignBased;
            /// The conditional odds ratio of matched case-control sets.
            MatchedCaseControl => DesignBased;
            /// A conditional prediction from a lagged linear regression of one series.
            TemporalLinearPrediction => Associational;
            /// The measured sample-split effect replayed from its canonical source.
            SampleSplitEffect => Structural;
            /// The measured sample-split parent-set effect replayed from its canonical source.
            SampleSplitParentSetEffect => Structural;
            /// A binary nested-Markov Fisher interval over declared regime counts.
            NestedMarkovFisherInterval => Structural;
            /// A binary nested-Markov posterior over declared regime counts.
            NestedMarkovPosterior => Structural;
            /// A learned polynomial-basis joint source-target transport posterior.
            LearnedJointTransport => Structural;
            /// A Gaussian joint source-target transport posterior and its measured target effect.
            JointBayesianTransport => Structural;
            /// The shared-row covariance of declared scenario estimates.
            SharedScenarioCovariance => Structural;
            /// Equilibria of a feedback system with registered external mechanisms.
            ExternalFeedbackEquilibrium => Cyclic;
            /// A sampled counterfactual transport estimate from count tables.
            SampledCounterfactualTransport => Structural;
            /// The measured interval of a sealed sampled counterfactual transport estimate.
            SampledCounterfactualTransportInterval => Structural;
            /// Sampled observation recovery with its whole-row bootstrap.
            SampledObservationRecovery => Structural;
            /// Measured replay of a sampled observation-recovery source.
            MeasuredSampledObservationRecovery => Structural;
            /// Ordered-response observation recovery on an exact observed law.
            ChainObservationRecovery => Structural;
            /// Misclassification-corrected exposure association from case-control counts.
            ExposureMisclassificationCorrection => Associational;
            /// Linear outcome model on per-unit exposure probabilities.
            SoftExposureCorrection => Associational;
            /// Prevalence under a declared covariate-dependent detection function.
            DetectionDependentPrevalenceCorrection => Associational;
            /// Latent-class fit of repeat codings of one latent facet.
            RepeatCodingsLatentClass => Associational;
            /// Imputation of a measured exposure from its declaration.
            MeasuredExposureImputation => PropagationChain;
            /// Rubin pooling of per-draw measured-exposure estimates.
            MeasuredExposurePooling => PropagationChain;
            /// Power-prior discount of a Beta-Binomial source chosen from the target trials.
            PowerPriorBetaSelection => Associational;
            /// Power-prior discount of a Gamma-Poisson source chosen from the target counts.
            PowerPriorGammaSelection => Associational;
            /// Power-prior discount of external Gaussian sources chosen from a linear target.
            PowerPriorLinearSelection => Associational;
            /// Exact or empirical evaluation of a checked single-source z-transport formula.
            ZTransportEstimate => DesignBased;
            /// Declared external prior sources composed with a baseline at their discounts.
            ExternalPriorComposition => Associational;
            /// Declared external prior sources moved toward a target population.
            ExternalPriorTransport => Associational;
            /// Augmented transported response grid on caller-supplied nuisances.
            TransportResponseGrid => Structural;
            /// Finite graph/selection transport scenario set.
            TransportScenarioSet => Structural;
            /// Measurement-error model carried to another population under a declared premise.
            MeasurementModelTransport => Structural;
            /// Differential measurement error pooled across validated populations.
            PooledDifferentialTransport => Structural;
            /// Retained fitted effect transported to a cohort of another population.
            TransportedCohortEffect => Structural;
            /// Bias-aware intervals and band of a randomized-dose response grid.
            DoseGridBiasAware => DesignBased;
            /// Smoothed dose-response transport fitted with caller-supplied learners.
            SmoothedDoseLearnerTransport => DesignBased;
            /// Likelihood fit of a feedback system with registered external mechanisms.
            ExternalFeedbackFit => Cyclic;
            /// Measured interval of one named result of an adaptive experiment.
            AdaptiveResultInterval => DesignBased;
            /// Measured credible interval of one named result of a choice study.
            ChoiceResultInterval => DesignBased;
            /// Measured interval of a declared cohort's mean conditional effect.
            CohortMeanInterval => Structural;
            /// Measured posterior interval of a count-fitted observation probability.
            CountFittedInterval => Structural;
            /// Measured whole-unit interval of a finite two-step temporal response.
            TemporalDependentInterval => Temporal;
            /// Rosenbaum hidden-bias bounds of supplied matched pairs, pair vectors or matched
            /// sets.
            MatchedDesignSensitivity => DesignBased;
            /// E-values of an effect estimate, a vector of estimates or posterior draws a caller
            /// supplies.
            SuppliedEstimateEValue => PropagationChain;
            /// The outcome-kernel contamination range of a checked z-transport formula.
            ZTransportMechanismSensitivity => Structural;
            /// Joint mechanism assumption range of a checked surrogate z-transport formula.
            JointZTransportMechanismSensitivity => Structural;
            /// Endpoint bootstrap interval for a checked joint z-transport sensitivity range.
            JointZTransportSensitivityInterval => Structural;
            /// Transport over the equivalence class a compiled static selective search returns:
            /// its envelope, an estimate, a trial-compatible estimate or a confidence set.
            DiscoveredClassTransport => DesignBased;
            /// One static selective structure search per declared population, nothing pooled.
            PerPopulationStructureSearch => Discovery;
            /// A static selective structure search localized to the variables a change affected, the rest of the structure fixed by declared or earlier-established statements.
            ScopedStaticSearch => Discovery;
            /// Trial-to-target AIPW transport fitted with caller-supplied learners.
            TrialAipwLearnerTransport => DesignBased;
            /// Factorized joint-cell AIPW fitted with caller-supplied learners.
            JointCellsLearnerFit => DesignBased;
            /// Likelihood, fit and conditional draws of a finite-rank marked Hawkes kernel.
            MarkedEventProcess => Structural;
            /// Offspring functionals, immigrant-trend challenges and release-time comparisons of
            /// a Hawkes excitation kernel.
            HawkesExcitation => Structural;
            /// An agreed Hawkes direct mass carried by the parameter-intervention bridge, with
            /// its intervened continuations, excluded-shock handoff and release study.
            HawkesParameterBridge => Structural;
            /// A decision across a preference set on a declared law or grid of means, answered by linear programs over the admissible set.
            TradeoffLawDecision => PropagationChain;
            /// A decision across a preference set on a declared law, answered by certified subdivision of the admissible set.
            TradeoffCertifiedLawDecision => PropagationChain;
            /// A decision across supplied structure claims and a preference set, answered by linear programs.
            TradeoffStructuralDecision => PropagationChain;
            /// A decision across supplied structure claims and a preference set, answered by certified subdivision.
            TradeoffCertifiedStructuralDecision => PropagationChain;
            /// The preference parameters compatible with recorded choices.
            PreferenceCompatibleSet => Associational;
            /// Preference parameters estimated from recorded choices read as noisy, with their intervals.
            PreferenceChoiceModel => Associational;
            /// A decision across a preference set by the exact route, composed over the compiled
            /// study, design or chain programs that estimate its quantities.
            PreferenceAttachedDecision => PropagationChain;
            /// A decision across a preference set by the certified route, composed over the
            /// compiled study, design or chain programs that estimate its quantities.
            CertifiedPreferenceAttachedDecision => PropagationChain;
            /// An ordinary decision contract evaluated on what the compiled study, design or
            /// chain programs it is composed over estimate.
            ContractAttachedDecision => PropagationChain;
            /// A robust decision over explicitly joint scenarios, composed over the anchor
            /// study's compiled program.
            JointScenarioAttachedDecision => PropagationChain;
            /// Expected value of sample information over candidate studies, composed over the
            /// compiled program of the study that carries the state belief.
            EvsiAttachedDecision => PropagationChain;
            /// Counterfactual worlds of a declared finite structural causal model, executed over
            /// shared exogenous states and sealed with their numbers and states.
            CrossWorldFiniteExecution => Structural;
            /// Every named action history replayed against each unit's once-abduced exogenous
            /// history of a declared temporal model.
            GeneralTemporalCounterfactual => Temporal;
            /// Exact evaluation of a declared finite-horizon contingent policy.
            SequentialPolicyEvaluation => Structural;
            /// Assessment of a sampled decision from declared draws or a producer carrier.
            DecisionReliabilityAssessment => PropagationChain;
            /// The three derived uncertainty components of a sampled decision.
            DecisionReliabilityDerivation => PropagationChain;
            /// Assumption range of a transported point under a declared shift.
            TransportAssumptionRange => PropagationChain;
            /// Quantile-grid bridge from a linear-Gaussian composition to a finite SCM.
            DiscretizedLinearGaussianBridge => Structural;
            /// Fitted linear-Gaussian mechanisms carried under a selection diagram.
            FittedMechanismTransport => Structural;
            /// A contingent policy's value transported to another population.
            TransportedPolicyEvaluation => Structural;
            /// A contingent policy's value shifted to another period.
            TemporalPolicyEvaluation => Structural;
            /// An adaptive trial's arm means standardized to a target stratum law.
            AdaptiveTrialTransport => Structural;
            /// Generalized least squares of native and transported claims, transport error once.
            SynthesisPooling => Structural;
            /// Hierarchical borrowing of native and transported claims under a declared prior.
            SynthesisBorrowing => Structural;
            /// A transported claim as the prior of a native likelihood.
            SynthesisTransportedPrior => Structural;
            /// A surrogate bridge carried outside the population where it was validated.
            SurrogateBridge => Structural;
            /// Native conditional-effect OLS/HC3 over ordered training columns.
            NativeCohortFit => Structural;
            /// Refit a retained compact effect under its original training and learner.
            CompactModelRefit => Structural;
            /// A decision contract evaluated on a value transported to its target population.
            TransportedSourceDecision => PropagationChain;
            /// An inverse query on the forward claim of a composition of mechanisms.
            ComposedSourceInverse => PropagationChain;
            /// An inverse query on the cohort-mean contrast of a retained effect model.
            CohortSourceInverse => PropagationChain;
            /// An inverse query on a value transported to its target population.
            TransportedSourceInverse => PropagationChain;
            /// Classification of enumerated actions against a supported forward mean response.
            FiniteActionInverse => PropagationChain;
            /// Bayes inversion of an aligned observational law over declared scenarios.
            ObservationalScenarioInverse => PropagationChain;
            /// A path-specific edge-intervention contrast on a supplied explicit DAG under shared
            /// abduced exogenous terms.
            CrossWorldEdgeContrast => Structural;
            /// Exact evaluation of a decided counterfactual identification on a discrete law.
            CounterfactualIdEvaluation => Structural;
            /// A typed mechanism fitted from one population's retained data.
            TypedMechanismFit => Structural;
            /// A source mechanism's specification refitted on target data.
            TypedMechanismRefit => Structural;
            /// Typed mechanisms carried under a selection diagram, shifted ones from target refits.
            TypedMechanismTransport => Structural;
            /// The Monte Carlo point of a transported mean contrast of typed mechanisms.
            TypedTransportContrast => Structural;
            /// The first-order parameter uncertainty of a transported typed-mechanism contrast.
            TypedTransportUncertainty => Structural;
            /// The first-order interval of a transported typed-mechanism contrast.
            TypedTransportInterval => Structural;
            /// The resampling spread of a transported composition of joint-law inputs.
            JointLawTransportedSpread => PropagationChain;
            /// A transported composition of joint-law inputs.
            JointLawTransported => PropagationChain;
            /// The resampling spread of a linear combination of joint-law inputs.
            JointLawLinearSpread => PropagationChain;
            /// The mean and variance of a linear combination of joint-law inputs.
            JointLawLinearMoments => PropagationChain;
            /// A nonlinear functional of inputs under their aligned joint law.
            JointLawAlignedFunctional => PropagationChain;
            /// The resampling spread of a functional under an aligned joint law.
            JointLawFunctionalSpread => PropagationChain;
            /// The probability that a composed quantity exceeds a threshold.
            JointLawExceedance => PropagationChain;
            /// A known-weight mixture of joint-law inputs.
            JointLawMixture => PropagationChain;
            /// The envelope of a composition over the dependence its inputs admit.
            JointLawDependenceEnvelope => PropagationChain;
            /// The exact law of a declared adaptive procedure's terminal state under a truth.
            AdaptiveProcedureLaw => PropagationChain;
            /// Replications of a declared adaptive procedure and its adaptive-weighting statement.
            AdaptiveWeightingSimulation => PropagationChain;
            /// The Bayesian posterior statement of a declared adaptive procedure.
            AdaptiveBayesianMartingaleGap => PropagationChain;
            /// The decision-theoretic statement of a declared adaptive procedure.
            AdaptiveDecisionReport => PropagationChain;
            /// The ordered p-value of a fixed-sample, group-sequential or whole-procedure reading.
            AdaptiveOrderedPValue => PropagationChain;
            /// The anytime-valid exclusion statement of a declared adaptive procedure.
            AdaptiveAnytimeExclusion => PropagationChain;
            /// The statement of a declared repeated-measures adaptive procedure.
            AdaptiveRepeatedMeasures => PropagationChain;
            /// A simulation, run or history of a declared participant-level adaptive procedure.
            AdaptiveParticipantProcedure => PropagationChain;
            /// A structure search on the discovery part of a declared sample split.
            SampleSplitDiscovery => Discovery;
            /// The analysis-part effect of a sample split with its HC3 standard error.
            SampleSplitEffectHc3 => DesignBased;
            /// The analysis-part effect of a sample split with its HC1 standard error.
            SampleSplitEffectHc1 => DesignBased;
            /// The analysis-part effect of a sample split with its cluster-robust standard error.
            SampleSplitEffectCluster => DesignBased;
            /// A portable regime-learning RPCMCI search, retained for replay.
            LearnedRpcmciDiscovery => Discovery;
            // Entries of sensitivity_range, evidence_ledger, data_diagnostics, staleness, transport_grid,
            // mz_transport, discovered_transport, repair, recovery, dose_grid_functional, msm_sensitivity,
            // finite_discrete, rank_drop_estimate, effect_constancy_consumers, counterfactual_transport,
            // categorical_treatment, transported_measurement, horizon_composition, policy_value,
            // structure_route/acceptance and decision_evidence/adaptive.
            /// The statistical pooling of study summaries in an evidence ledger.
            EvidenceLedgerStatisticalPooling => PropagationChain;
            /// The equal-study Gaussian pooling of an evidence ledger.
            EvidenceLedgerEqualStudyGaussian => PropagationChain;
            /// The random-effects pooling of an evidence ledger.
            EvidenceLedgerRandomEffects => PropagationChain;
            /// The hierarchical borrowing of an evidence ledger.
            EvidenceLedgerHierarchicalBorrowing => PropagationChain;
            /// The range of a pooling over the dependence an evidence ledger admits.
            EvidenceLedgerDependenceRange => PropagationChain;
            /// A categorical-treatment regime fitted under declared rows.
            CategoricalTreatmentDeclared => DesignBased;
            /// The evaluation or refresh of a retained general counterfactual transport.
            CounterfactualTransportEvaluation => DesignBased;
            /// Fit-free diagnostics of a data table.
            RetainedDataDiagnostics => Associational;
            /// Fit-free diagnostics of the data a prepared study retains.
            PreparedDataDiagnostics => Associational;
            /// Fit-free diagnostics of the data every member of a prepared batch retains.
            BatchDataDiagnostics => Associational;
            /// The transport envelope of a discovered equivalence class.
            DiscoveredTransportEnvelope => Structural;
            /// A dose-grid functional under an attested quadratic conditional mean.
            QuadraticDoseEstimate => DesignBased;
            /// A smoothed dose-grid functional.
            DoseGridFunctionalEstimate => DesignBased;
            /// A consumer of a retained effect-constancy partition.
            EffectConstancyConsumers => Temporal;
            /// The contrast of a finite discrete table over its declared draws.
            FiniteDiscreteContrastEstimate => StaticEffect;
            /// A nonlinear composition of horizon draws under an aligned joint law.
            HorizonCompositionFunctional => PropagationChain;
            /// The sharp average-effect bounds of a marginal sensitivity model.
            MsmBoundsEstimate => DesignBased;
            /// The exact point contrasts of a retained transport over exact laws.
            MzTransportPoint => DesignBased;
            /// The point contrasts of a retained transport over counted laws.
            MzTransportEmpirical => DesignBased;
            /// An estimate on the design that remains after a rank-drop preflight.
            RankDropEstimate => StaticEffect;
            /// The evaluation of a retained binary-observation recovery.
            ObservationRecoveryEstimate => DesignBased;
            /// The search and ranking of caller-supplied identification repairs.
            CallerRepairRanking => DesignBased;
            /// The replay of an identification-repair search receipt.
            RepairSearchReceipt => DesignBased;
            /// The staleness baseline of the data a prepared study retains.
            StalenessBaseline => Associational;
            /// A staleness report of new data against a prepared study.
            PreparedStalenessReport => Associational;
            /// A staleness report of new data against an exported baseline.
            ArtifactStalenessReport => Associational;
            /// The graph posterior pooled over imputed tables.
            PooledImputationPosterior => GraphImputation;
            /// A transport grid over counted laws.
            TransportGridEmpirical => DesignBased;
            /// A transport grid over exact laws.
            TransportGridExact => DesignBased;
            /// The transport of a measurement-error model's estimate.
            MeasurementModelTransportEstimate => Structural;
            /// A finite-history adaptive policy comparison as decision evidence.
            AdaptiveRegimeEvidence => DesignBased;
            /// The value of a prepared policy on a fitted model.
            PreparedPolicyValue => DesignBased;
            /// The E-value range of a retained result.
            RetainedSensitivityEValue => DesignBased;
            /// The omitted-variable-bias range of a retained result.
            RetainedSensitivityOmittedVariableBias => DesignBased;
            /// The mediation-correlation range of a retained result.
            RetainedSensitivityMediationCorrelation => DesignBased;
            /// The mediation-path omitted-variable-bias range of a retained result.
            RetainedSensitivityMediationPathOvb => DesignBased;
            /// The empirical marginal-sensitivity range of a retained result.
            RetainedSensitivityEmpiricalMsm => DesignBased;
            /// The E-value posterior of a retained result.
            RetainedSensitivityEValuePosterior => DesignBased;
            /// The omitted-variable-bias posterior of a retained result.
            RetainedSensitivityOmittedVariableBiasPosterior => DesignBased;
            /// The mediation-correlation posterior of a retained result.
            RetainedSensitivityMediationCorrelationPosterior => DesignBased;
            /// The mediation-component E-value posterior of a retained result.
            RetainedSensitivityMediationComponentEValuePosterior => DesignBased;
            /// The mediation-component omitted-variable-bias posterior of a retained result.
            RetainedSensitivityMediationComponentOvbPosterior => DesignBased;
            /// The omitted-variable-bias range of a retained marginal structural model.
            RetainedSensitivityMsmParametersOvb => DesignBased;
            /// The E-value range of a retained marginal structural model.
            RetainedSensitivityMsmParametersEValue => DesignBased;
            /// The omitted-variable-bias range of a marginal structural model refitted under weights.
            RetainedSensitivityMsmParametersRefitOvb => DesignBased;
            /// The E-value posterior of a retained marginal structural model.
            RetainedSensitivityMsmParametersEValuePosterior => DesignBased;
            /// The omitted-variable-bias posterior of a retained marginal structural model.
            RetainedSensitivityMsmParametersOvbPosterior => DesignBased;
            // Entries of the live adaptive-inference session, the flagship workflow, the learned
            // trial transports, the artifact moment readers and the file, derived-treatment,
            // survival, vector-treatment, temporal, cohort, ranking and discovered-transport
            // facades.
            /// The Bayesian posterior result of a live adaptive-inference session.
            AdaptiveLiveBayesianPosterior => PropagationChain;
            /// The posterior stopping result of a live adaptive-inference session.
            AdaptiveLiveStopping => PropagationChain;
            /// The repeated-measures adaptive-weighting result of a live adaptive-inference session.
            AdaptiveLiveRepeatedMeasuresWeighting => PropagationChain;
            /// The adaptive-weighting result of a live adaptive-inference session.
            AdaptiveLiveWeighting => PropagationChain;
            /// The anytime-valid confidence sequence of a live adaptive-inference session.
            AdaptiveLiveConfidenceSequence => PropagationChain;
            /// The group-sequential result of a live adaptive-inference session.
            AdaptiveLiveGroupSequential => PropagationChain;
            /// A weighted Gaussian summary streamed from a table file.
            FileWeightedGaussian => Associational;
            /// The mixed-module decision of the flagship workflow.
            FlagshipMixed => PropagationChain;
            /// A utility replay of the flagship workflow.
            FlagshipUtilityUpdate => PropagationChain;
            /// A prior replay of the flagship workflow.
            FlagshipPriorUpdate => PropagationChain;
            /// A period replay of the flagship workflow.
            FlagshipPeriodUpdate => PropagationChain;
            /// The trial-compatible estimate of a discovered transport class.
            DiscoveredTrialCompatibleEstimate => DesignBased;
            /// The trial-compatible confidence set of a discovered transport class.
            DiscoveredTrialConfidenceSet => DesignBased;
            /// Factorized joint-cell estimation of a derived treatment.
            FactorizedJointCells => DesignBased;
            /// A bounded conditional synthesis of checked study claims.
            CheckedStudyClaimComposition => PropagationChain;
            /// The survival effect of an observational request.
            ObservationalSurvivalEffect => DesignBased;
            /// A logistic standardization of a declared recipe.
            RecipeLogisticStandardization => DesignBased;
            /// The resolution of a declared source evidence against its preparation.
            SourceEvidenceResolution => PropagationChain;
            /// The binary nested Markov pilot fit.
            BinaryNestedMarkovPilot => Discovery;
            /// The selective execution of a temporal counterfactual request.
            TemporalSelectiveExecution => Temporal;
            /// The temporal counterfactual of a fixed population.
            TemporalFixedPopulation => Temporal;
            /// The joint fit of a vector of treatments.
            VectorTreatmentFit => DesignBased;
            /// The contrast set of two intervention worlds of a graphical causal model.
            GcmContrastSet => Structural;
            /// The covariate-shift transport of a result to a cohort.
            CohortTransportFromResult => DesignBased;
            /// The ranking of declared candidate designs by their value of information.
            DesignRankingEvaluation => Planning;
            /// The learned trial transport point.
            LearnedTrialAipwPoint => DesignBased;
            /// The learned trial transport bootstrap interval.
            LearnedTrialAipwBootstrap => DesignBased;
            /// The learned continuous trial transport point.
            LearnedContinuousTrialPoint => DesignBased;
            /// The learned continuous trial transport analytic interval.
            LearnedContinuousTrialAnalytic => DesignBased;
            /// The learned continuous trial transport bootstrap interval.
            LearnedContinuousTrialBootstrap => DesignBased;
            /// The moments of an aligned joint distribution artifact.
            JointDistributionMoments => PropagationChain;
            /// The moments and exceedance of a weighted aligned joint artifact.
            AlignedDrawMoments => PropagationChain;
            /// The moments of an aligned joint artifact loaded from bytes.
            LoadedJointMoments => PropagationChain;
            /// The exceedance probability of an interventional predictive law.
            InterventionalProbabilityAbove => PropagationChain;
            /// The equal-tailed interval of a causal-functional posterior coordinate.
            PosteriorIntervalAlignedDraws => PropagationChain;
            /// The equal-tailed interval of a posterior coordinate of another meaning.
            PosteriorIntervalMeaning => PropagationChain;
            /// The forward source of a mechanism composition's declared actions.
            ComposedForwardSource => PropagationChain;
            // The facade entries of the design, choice-inference, measurement, validation,
            // transport and discovery modules that run as the program of their family.
            /// The pooled posterior of a declared choice-inference procedure.
            ChoicePooledPosterior => PropagationChain;
            /// The pooled stopping statement of a declared choice-inference procedure.
            ChoicePooledStopping => PropagationChain;
            /// The hierarchical posterior of a declared choice-inference procedure.
            ChoiceHierarchicalPosterior => PropagationChain;
            /// The hierarchical stopping statement of a declared choice-inference procedure.
            ChoiceHierarchicalStopping => PropagationChain;
            /// The exact law of a declared choice-inference procedure under a kernel.
            ChoiceOperatingCharacteristics => PropagationChain;
            /// The expected value of sample information of candidate studies under a pooled posterior.
            ChoicePooledStudyRanking => PropagationChain;
            /// The expected value of sample information of candidate studies under a hierarchical posterior.
            ChoiceHierarchicalStudyRanking => PropagationChain;
            /// The conditional transport of a prepared ADMG functional over its retained laws.
            AdmgConditionalTransport => Structural;
            /// The point law of a prepared mixed-source transport functional.
            MixedSourcePoint => Structural;
            /// The posterior row of a prepared dose-grid study.
            DoseGridPosteriorRow => DesignBased;
            /// The cohort-mean contrast source of a fitted effect model under a declared population shift.
            CohortDeclaredShift => Structural;
            /// The cohort-mean contrast source of a fitted effect model.
            CohortMeanContrast => Structural;
            /// The effect corrected for continuous error in the outcome.
            ContinuousOutcomeError => DesignBased;
            /// The effect corrected for continuous regressor error by regression calibration.
            ContinuousRegressionCalibration => DesignBased;
            /// The effect corrected for continuous regressor error by simulation extrapolation.
            ContinuousSimex => DesignBased;
            /// The cross-world execution of a finite Markovian structural model resumed under a changed request.
            CrossWorldFiniteScmResume => Temporal;
            /// The whole-path spread of an executed cross-world row.
            CrossWorldWholePathSpread => Temporal;
            /// A linear-Gaussian structural model discretized under a declared plan.
            DiscretizedLinearGaussianScm => Structural;
            /// The one-factor outcome-kernel sensitivity of a prepared exact study on its checked graph.
            FixedGraphOutcomeKernelSensitivity => DesignBased;
            /// The outcome-kernel sensitivity of a prepared exact study restricted to one treatment level.
            FixedGraphTreatmentLevelKernelSensitivity => DesignBased;
            /// The bounded contamination of an isolated root mechanism of a prepared exact study.
            FixedGraphRootMechanismSensitivity => DesignBased;
            /// The bounded contamination of a categorical conditional mechanism of a prepared exact study.
            FixedGraphConditionalMechanismSensitivity => DesignBased;
            /// The exact law of a prepared transport over its retained laws.
            ExactLawTransport => Structural;
            /// The evidence plan over the routes of a read failure.
            EvidencePlanOverRoutes => Planning;
            /// The obligations, next actions and ranked plan owed for a refused identification.
            FallbackEvidenceNeeds => Planning;
            /// The latent-class effects of a declared request under a computation budget.
            LatentClassEffects => DesignBased;
            /// Draws of an exposure measured with declared misclassification.
            ExposureMisclassificationDraws => DesignBased;
            /// Draws of an exposure measured by a declared soft score.
            SoftExposureDraws => DesignBased;
            /// Draws of an exposure whose detection depends on a declared mechanism.
            DetectionDependentPrevalenceDraws => DesignBased;
            /// Draws of an exposure from repeated codings under a latent class.
            RepeatCodedExposureDraws => DesignBased;
            /// The effect pooled over the completed tables of a measured exposure.
            MeasuredExposureEffect => DesignBased;
            /// The effect pooled over the structure posterior of the completed tables of a measured exposure.
            MeasuredExposureStructureEffect => DesignBased;
            /// Percentile subject-bootstrap intervals of the weighted product-limit survival contrast.
            TrajectorySurvivalBootstrap => DesignBased;
            /// The sealed report of a declared predictive assessment.
            PredictiveAssessmentSealedReport => DesignBased;
            /// The jointly evaluated worlds and contrasts of a prepared linear joint response.
            JointLinearResponseWorlds => StaticResponse;
            /// The tier diagnostics a tiered average-effect result carries.
            TierDiagnosticsReading => StaticEffect;
            /// The refutation of a supplied result's target on the data its handle was computed on.
            TargetRefutation => DesignBased;
            /// The refutation of a supplied result's target on the retained observations of its handle.
            TargetRefutationRetained => DesignBased;
            /// The ranking of root causes from a change-attribution result.
            RootCauseRanking => Structural;
            /// The ranking of candidate designs through a prepared contract.
            ContractBoundDesignRanking => Planning;
            /// The ranking of candidate studies through a repair family's unlocked identification.
            RepairBoundDesignRanking => Planning;
            /// The verdict of an arrival checked against a proposal receipt.
            ProposalReceiptArrival => Planning;
            // Entries of the facade that publish a result from declared inputs: transport and
            // scenario evaluation, retained sensitivity ranges, measurement models, smoothed dose
            // responses and decision evidence.
            /// The report of every compiled completion of a CPDAG under a transport question.
            CpdagCompletionEstimate => Structural;
            /// The joint sampling covariance of declared scenario estimates over one shared row table.
            DeclaredScenarioCovariance => Structural;
            /// The selection differences behind a finite scenario set report.
            ScenarioInvarianceReport => Structural;
            /// The report of every compiled scenario of a finite scenario set.
            ScenarioEnvelopeEstimate => Structural;
            /// The history-aware functional of a two-step temporal transport sequence.
            TwoStepTemporalEstimate => Structural;
            /// A query of a fitted transported mechanism composition, sealed as an artifact.
            FittedMechanismQuery => Structural;
            /// The transport estimate across the members of a discovered static class.
            DiscoveredStaticTransportEstimate => DesignBased;
            /// The transport envelope across the members of a discovered temporal class.
            DiscoveredTemporalClassEnvelope => Temporal;
            /// The transport estimate across the members of a discovered temporal class.
            DiscoveredTemporalTransportEstimate => Temporal;
            /// The declared-grid quantile effect of a randomized assignment.
            RandomizedQuantileGrid => DesignBased;
            /// The discrepancy diagnostic between two declared mechanisms.
            MechanismDiscrepancyDiagnostic => PropagationChain;
            /// The augmented inverse-probability estimate of a multi-level treatment.
            GeneralizedPropensityAipw => DesignBased;
            /// The nonlinear mediation effects of a declared request.
            NonlinearMediationEstimate => Structural;
            /// The checked transport formula on delivered proposal arrival counts.
            ProposalArrival => DesignBased;
            /// A staged recalculation of a joint Bayesian candidate.
            JointBayesianRecalculation => PropagationChain;
            /// The effect estimated on the analysis part of a seeded split.
            SplitEffectEstimate => DesignBased;
            /// The frequency table of structures over resampled discoveries.
            StructureStabilityFrequencies => Discovery;
            /// The estimate corrected for classical continuous measurement error.
            ClassicalMeasurementError => PropagationChain;
            /// The estimate corrected with repeated measurements.
            RepeatedMeasurementError => PropagationChain;
            /// The estimate corrected for binary misclassification.
            BinaryMisclassification => PropagationChain;
            /// The estimate over a probabilistic categorical measurement.
            ProbabilisticCategoricalMeasurement => PropagationChain;
            /// The estimate over an externally supplied latent posterior.
            ExternalLatentPosteriorMeasurement => PropagationChain;
            /// The E-value range over the retained coordinates.
            RetainedEValueRange => PropagationChain;
            /// The omitted-variable bias range over the retained coordinates.
            RetainedOmittedVariableBiasRange => PropagationChain;
            /// The mediation correlation range over the retained coordinates.
            RetainedMediationCorrelationRange => PropagationChain;
            /// The mediation path bias range over the retained coordinates.
            RetainedMediationPathBiasRange => PropagationChain;
            /// The mediation component E-value range over the retained coordinates.
            RetainedMediationComponentEValueRange => PropagationChain;
            /// The mediation component bias range over the retained coordinates.
            RetainedMediationComponentBiasRange => PropagationChain;
            /// The smoothed dose response under serial dependence and sampling weights.
            SmoothedDoseSerialWeighted => DesignBased;
            /// The smoothed dose response under serial dependence.
            SmoothedDoseSerial => DesignBased;
            /// The smoothed dose response over clusters under sampling weights.
            SmoothedDoseClusteredWeighted => DesignBased;
            /// The smoothed dose response over clusters.
            SmoothedDoseClustered => DesignBased;
            /// The smoothed dose response under sampling weights.
            SmoothedDoseWeighted => DesignBased;
            /// The smoothed dose response over independent rows.
            SmoothedDoseResponse => DesignBased;
            /// The combination of two z-transport factors with independent components.
            ZTransportIndependentComponents => Structural;
            /// The combination of two z-transport factors that factorize under the intervention.
            ZTransportFactorizedComponents => Structural;
            /// The compiled joint excursion design and its decision evidence.
            JointExcursionEvidence => DesignBased;
            /// The compiled joint static regime design and its decision evidence.
            JointStaticRegimeEvidence => DesignBased;
            /// The compiled joint static regime design with bootstrap inference and its decision evidence.
            JointStaticRegimeBootstrapEvidence => DesignBased;
            /// The compiled matched-pair design and its decision evidence.
            MatchedPairEvidence => DesignBased;
            /// The compiled joint switchback design and its decision evidence.
            SwitchbackEvidence => DesignBased;
            /// The compiled complete-cluster design and its decision evidence.
            ClusterEvidence => DesignBased;
            // Entries and nested units of the remaining publication sites.
            /// A weighted target-population effect declared over a study's route.
            WeightedTargetEffect => DesignBased;
            /// An AIPW estimate with cluster-level cross-fitting declared over a study's route.
            ClusteredDmlAipw => DesignBased;
            /// An AIPW estimate with a penalized propensity model declared over a study's route.
            PenalizedPropensityAipw => DesignBased;
            /// The interval candidates of a decision margin derived from joint experiment evidence.
            DecisionMarginIntervalCandidates => Planning;
            /// The ranking of candidate studies conditional on retained evidence.
            ConditionalStudyRanking => Planning;
            /// The detection of a changed mechanism between two fitted structural models.
            MechanismChangeDetection => Structural;
            /// The attribution of one unit's outcome change to its mechanisms.
            UnitChangeAttribution => Structural;
            /// The intrinsic causal influence of each node of a fitted structural model.
            IntrinsicInfluenceAttribution => Structural;
            /// Confidence set of the candidates that attain the best value, published by a reliability derivation.
            DecisionReliabilityOptimalityConfidenceSet => PropagationChain;
            /// Wilson intervals of the ranking probabilities at the effective sample size.
            DecisionReliabilityRankingProbabilityInterval => PropagationChain;
            /// Selection-corrected interval of the selected candidate's value.
            DecisionReliabilitySelectionCorrectedInterval => PropagationChain;
            /// Winner's-curse bound of supplied estimates.
            DecisionReliabilitySelectionAwareEvaluation => DesignBased;
            /// Structural result a declared policy combines over the structures of a claim decision.
            DecisionStructuralPolicy => PropagationChain;
            /// Robustness verdicts over structures, support and claims of a claim decision.
            DecisionRobustVerdicts => PropagationChain;
            /// Atoms of a scenario or completion report read as supplied claims.
            DecisionScenarioClaims => PropagationChain;
            /// Bundle verifiers that read a decision from a verified mean-only claim or transport point.
            CompositionVerifiers => PropagationChain;
            /// Pooled multi-source evaluation published by a supported input decision.
            CompositionMultiSource => PropagationChain;
            /// Decision source read from a native response claim.
            NativeResponseClaimSource => PropagationChain;
            /// Chain execution scored against a multi-action decision contract.
            ChainDecision => PropagationChain;
            /// Chain execution with rowwise assumption bounds scored against a decision contract.
            ChainRobustDecision => PropagationChain;
            /// Panel update conditioned on compiled excursion evidence.
            ExcursionPanelBridge => DesignBased;
            /// Panel update conditioned jointly on retained experiment evidence.
            JointExcursionPanelBridge => DesignBased;
            /// Checked external signal and update consumed by a design ranking.
            DesignExternalSignal => Planning;
            /// Declaration check of a durable study candidate.
            DesignStudyCandidate => Planning;
            /// Consumption of a rollout artifact binding a finite source law to a terminal decision and study ranking.
            RolloutStateConsumption => PropagationChain;
            /// Sampled and interval readings of an executed cross-world quantity.
            CrossWorldSampledAndIntervalReadings => Structural;
            /// Acyclic joint model composed from fitted and declared mechanisms, and its readings.
            MechanismCompositionAcyclicJointModel => Structural;
            /// Interval of a bridged claim value carried through the mapping with its estimation uncertainty.
            ScientificBridgeInterval => PropagationChain;
            /// Power-prior discount of external outcome-prior sources selected from the study's table.
            OutcomePriorAlphaSelection => Associational;
            /// Point prediction and standard error of a compact runtime export for one query.
            CompactExportEvaluation => DesignBased;
            /// Global effect-constancy test over a declared set of partition effects.
            EffectConstancyTest => Temporal;
            /// Responder-weighted intention-to-treat estimate under randomized missing outcomes.
            RandomizedMissingOutcomesItt => DesignBased;
            /// Sensitivity of an estimand across a bounded grid of missing-outcome departures.
            MissingOutcomeDepartureSensitivity => DesignBased;
            /// Mechanism selection and fit of a graphical causal model.
            GcmMechanismSelection => Structural;
            /// Transfer of an aligned parameter posterior into a known-variance Gaussian prior.
            MappedPosteriorTransfer => PropagationChain;
            /// Retargeted claims over one row snapshot with their plug-in score covariance and simultaneous band.
            BatchRetargetCovariance => DesignBased;
            /// Score covariance of retargeted claims over a cross-fitted double machine learning score table.
            DmlScoreCovariance => DesignBased;
            /// Retarget of a prepared study that refits the adjusted estimate under target weights.
            PreparedAdjustedRecalculation => DesignBased;
            /// Retarget of a prepared study that reweights its retained score table.
            PreparedScoreRetarget => DesignBased;
            /// Joint influence-function covariance and simultaneous inference over a batch family.
            BatchJointFamilyInference => DesignBased;
            /// Weighted-population effect under declared sampling weights.
            SamplingWeightsEstimate => DesignBased;
            /// Regularized doubly robust effect under a declared outcome-nuisance prior.
            OutcomeNuisancePrior => DesignBased;
            /// Pointwise coefficient-sandwich band of the frequentist additive-GAM response derivative.
            ResponseGamDerivative => StaticEffect;
            /// Point-only simplex or ridge-augmented synthetic control gap.
            SyntheticControlPoint => Temporal;
            /// Plug-in statistical transport estimate over a learned categorical table.
            StatisticalLearnedCategorical => Structural;
            /// Plug-in statistical transport estimate over an empirical table.
            StatisticalPlugin => Structural;
            /// Bayesian-bootstrap posterior of a statistical transport estimate over the empirical support.
            StatisticalEmpiricalSupportPosterior => Structural;
            /// Dirichlet posterior of a statistical transport estimate over a state space.
            StatisticalStateSpacePosterior => Structural;
            /// Structure search re-run on every completed table of a multiple-imputation pass.
            GraphSelectionPerImputation => Discovery;
            /// Publishes the composed interval of a joint-law propagation claim.
            JointLawComposedInterval => PropagationChain;
            /// Publishes the not-measured-coordinate check of a composed interval.
            JointLawComposedIntervalCheck => PropagationChain;
            /// Publishes the pooled interval of an evidence-ledger result.
            EvidenceLedgerPooledInterval => PropagationChain;
            /// Publishes the smoothed-rank count interval of a prepared event forecast.
            EventCountInterval => Temporal;
            /// Publishes the posterior mean of a local-quadratic dose response.
            QuadraticDoseBayesian => DesignBased;
            /// Publishes the posterior mean of a dose-grid functional.
            DoseGridFunctionalBayesian => DesignBased;
            /// Publishes the posterior mean of a penalized-propensity score contrast.
            PenalizedPropensityAipwBayesian => DesignBased;
            /// Publishes the posterior mean of a clustered cross-fitted score contrast.
            ClusteredDmlAipwBayesian => DesignBased;
            /// Publishes the posterior mean of a batch-retargeted score contrast.
            BatchRetargetCovarianceBayesian => DesignBased;
            /// Publishes the posterior mean of a learned-continuous score table.
            LearnedContinuousTrialBayesian => Structural;
            /// Publishes the posterior mean of each smoothed-dose grid point.
            SmoothedDoseResponseBayesian => Structural;
            /// Publishes the posterior mean of a new-period refresh sample.
            NewPeriodRefreshBayesian => Temporal;
            /// Publishes the posterior mean of an effect-constancy contrast.
            EffectConstancyBayesian => Temporal;
            /// Publishes the posterior mean of shared-scenario covariance entries.
            SharedScenarioCovarianceBayesian => Structural;
            /// Publishes the posterior mean of decision functional weights.
            DecisionFunctionalsBayesian => PropagationChain;
            /// Publishes the posterior mean of functional-inverse weights.
            FunctionalInverseBayesian => PropagationChain;
            /// Publishes the posterior mean of finite-action-inverse weights.
            FiniteActionInverseBayesian => PropagationChain;
            /// Publishes the posterior mean of a binary-observation recovery table.
            BinaryObservationRecoveryBayesian => DesignBased;
            /// Publishes the posterior mean of a chain-observation recovery table.
            ChainObservationRecoveryBayesian => DesignBased;
            /// Publishes the posterior mean of multi-source limited-experiment weights.
            MultiSourceLimitedExperimentBayesian => Structural;
            /// Publishes the posterior mean of two-step temporal weights.
            TwoStepTemporalBayesian => Structural;
            /// Publishes the posterior mean of conditional-transport weights.
            AdmgConditionalBayesian => Structural;
            /// Publishes the posterior mean of an uncertain initial-state distribution.
            UncertainInitialStateBayesian => Temporal;
            /// Publishes the posterior mean of the marginal-structural-model effect.
            MarginalStructuralModelBayesian => DesignBased;
            /// Publishes the posterior mean of joint treatment coefficients.
            VectorTreatmentBayesian => DesignBased;
            /// Publishes the posterior mean of dummy-coded categorical coefficients.
            CategoricalTreatmentBayesian => DesignBased;
            /// Publishes the posterior mean of a population's mechanism coefficients.
            MechanismDiscrepancyBayesian => DesignBased;
            /// Publishes the posterior mean of each latent class's treatment coefficient.
            LatentClassEffectsBayesian => DesignBased;
            /// Publishes the posterior mean of mediator and outcome coefficients.
            NonlinearMediationBayesian => Structural;
            /// Publishes the expected-score interval of a prepared predictive assessment.
            PredictiveScoreInterval => DesignBased;
            /// Publishes a proper score of a forecast law.
            PredictiveProperScores => DesignBased;
            /// Publishes the variance of a mean score difference.
            PredictiveScoreDifferences => DesignBased;
            /// Publishes the calibration diagnostics of one predictive assessment.
            PredictiveCalibrationDiagnostics => DesignBased;
            /// Publishes the distribution drift between two windows.
            PredictiveDistributionDrift => DesignBased;
            /// Publishes the outcome posterior of a smoothed dose-response transport.
            SmoothedDoseOutcomePosterior => DesignBased;
            /// Publishes the initial-state marginalized effect of a temporal panel.
            TemporalUncertainInitialState => Temporal;
            /// Publishes a provider callback executed under the law-posterior protocol.
            ProviderCallbackLawPosteriorProtocol => PropagationChain;
            /// Publishes a provider callback result reused under the replay policy.
            ProviderCallbackReplayPolicy => PropagationChain;
            /// Publishes a provider callback executed for a declared consumer.
            ProviderCallbackConsumers => PropagationChain;
            /// Publishes a provider callback result resumed from its portable artifact.
            ProviderCallbackPortableResult => PropagationChain;
            /// Publishes a selective recalculation with a receipt.
            RecalculationSelective => PropagationChain;
            /// Publishes an adjusted-effect recalculation.
            RecalculationAdjusted => PropagationChain;
            /// Publishes a Bayesian recalculation.
            RecalculationBayesian => PropagationChain;
            /// Publishes the frozen-score artifact of a recalculation session.
            RecalculationFrozenScoresArtifact => PropagationChain;
            /// Publishes a frozen-score cell recalculation.
            RecalculationFrozenScores => PropagationChain;
            /// Publishes a design-specific recalculation.
            RecalculationDesignSpecific => PropagationChain;
            /// Publishes a doubly-robust recalculation.
            RecalculationDoublyRobust => PropagationChain;
            /// Publishes a temporal recalculation.
            RecalculationTemporal => PropagationChain;
            /// Publishes a static-response recalculation.
            RecalculationStaticResponse => PropagationChain;
            /// Publishes a composite recalculation.
            RecalculationComposite => PropagationChain;
            /// A typed claim derived through a prepared scientific bridge, with its propagated uncertainty.
            ScientificBridgeClaim => PropagationChain;
            /// One joint law of separately estimated laws whose draws pair row for row.
            JointLawRowPairing => PropagationChain;
            /// One joint law of several cyclic evidence reports under a declared dependence.
            CyclicEvidenceJointLaw => PropagationChain;
            /// The value of a policy over clustered units whose responses depend on others' treatment.
            DependentPolicyEvaluation => DesignBased;
            /// Exact joint posterior and decision over finite categorical hypotheses from row-identified partially observed participants.
            FiniteJointObservationDecision => Structural;
            /// Exact joint posterior and decision over continuous, hierarchical and mixed-outcome supports from participants composed across sources.
            JointParticipantInferenceDecision => Structural;
            /// A hierarchical normal posterior updated exactly with disjoint new observations.
            RecalculationHierarchicalUpdate => PropagationChain;
            /// A Bayesian regression posterior kept as reweighted draws and updated with disjoint new observations.
            RecalculationReweightedUpdate => PropagationChain;
            /// The exact posterior of an adaptive choice experiment's authenticated task and response log.
            AdaptiveChoiceArrival => DesignBased;
            /// The aligned posterior of an adaptively allocated participant trial's arm rates.
            AlignedArrivalPosterior => DesignBased;
            /// Posterior decisions over a retained joint prior whose rows a study signal updates.
            AlignedPosteriorDecisions => Planning;
            /// Constrained value of a continuous study signal over a retained joint prior.
            DesignConstrainedContinuousSignal => Planning;
            /// Posterior rows supplied by a design engine, valued under the decision's utilities and constraints.
            DesignExternalPosteriorRows => Planning;
            /// Predictive stacking over alternative versions of a mechanism composition, with weight uncertainty.
            MechanismRevisionStackedComposition => Structural;
            /// Partial pooling of a parent mechanism and its contextual specializations under a declared exchangeability.
            MechanismPartialPooling => Structural;
            /// Joint partial pooling of related mechanisms over ordered parameter coordinates under a declared between-context covariance.
            MechanismJointPartialPooling => Structural;
            /// Proposals of mechanism revisions from a discovered structure, values without standing that owe identification and validation.
            MechanismRevisionDiscoveryProposals => Structural;
            /// Stacking of alternative compositions on validation rows observed under declared interventions, scored by the density of each row's non-intervened variables under its intervention.
            MechanismRevisionInterventionalStacking => Structural;
            /// The prior predictive check of a Bayesian g-computation: replicated outcomes drawn from the prior in force against the observed outcome.
            PriorPredictiveCheck => DesignBased;
            /// The posterior predictive check of a Bayesian g-computation: replicated outcomes drawn at the posterior against the observed outcome.
            PosteriorPredictiveCheck => DesignBased;
            /// The conditional joint law of a composed continuous model given aggregate values and intervals, with the law's own identity.
            AggregateObservation => Structural;
            /// A composed model that runs verified provider-supplied conditional laws beside linear mechanisms: draws, interventional means, one declared operation of a law and counterfactual values, each under the declared operations of the law.
            ProviderComposition => Structural;
            /// Partial-R² omitted-variable-bias ranges of a regression summary, a vector of summaries or posterior draws a caller supplies.
            SuppliedOmittedVariableBias => DesignBased;
            /// Mediator-outcome correlation and partial-R² ranges of mediation summaries, a vector of mediation components or mediation path summaries, or posterior draws of mediation summaries a caller supplies.
            SuppliedMediationSensitivity => DesignBased;
            /// Partial-R² sensitivity of the exposure parameters of a marginal structural model fitted by weighted least squares to the outcome, exposure columns and subject weights a caller supplies.
            SuppliedMsmParameterSensitivity => DesignBased;
            /// The prior sensitivity check of the posterior of a target vector, from baseline and alternative-prior draws a caller supplies.
            SuppliedPriorSensitivityTarget => DesignBased;
            /// The posterior-predictive check of a target vector, from the observed target, posterior draws and replicated targets a caller supplies.
            SuppliedPosteriorPredictiveTarget => DesignBased;
            /// The Gaussian predictive law of declared aggregate targets of a linear-Gaussian state-space model with declared parameters, filtered over series observed at their own frequencies with a ragged edge, optionally reconciled over a declared aggregation structure.
            Nowcast => Temporal;
            /// The reconciliation of a law that declares sampling over a declared aggregation structure: sampled joint draws mapped by the minimum-trace projection and checked for coherence, under a new law identity.
            LawReconciliation => PropagationChain;
            /// A decision contract evaluated on declared laws, each admitted to every input by its own declaration.
            DeclaredLawDecision => PropagationChain;
            /// The split conformal interval of declared laws: the fixed predictor of each calibration law scored against the realised outcomes, widened by the conformal rank, for test laws whose declarations are compatible with those of the calibration laws.
            ConformalSplitInterval => PropagationChain;
            /// The rolling conformal interval of declared laws: split calibration with the latest rows weighted one and the others zero.
            ConformalRollingInterval => PropagationChain;
            /// The weighted conformal interval of declared laws with declared weights, which relate the calibration rows to the test population.
            ConformalWeightedInterval => PropagationChain;
            /// The adaptive conformal interval of declared laws for a dependent sequence: the level moves with the misses of the sequence.
            ConformalAdaptiveInterval => PropagationChain;
            /// The conformalized quantile interval of declared laws: the declared quantile band widened by the conformal rank of its scores.
            ConformalizedQuantileInterval => PropagationChain;
            /// The model-based central interval of the law of a contrast over arms of hard interventions of a composed model whose provider laws are taken as the laws of their quantities: declared quantiles of the one law where it declares them, otherwise empirical quantiles of paired draws under each arm, with the simulation error of those quantiles.
            ProviderCompositionInterval => Structural;
            /// The verification of a provider's conditional law by running its executor at probe points over its declared parent domains and checking it against its own declaration and, where presented, its closed form.
            ProviderLawVerification => Structural;
            /// A predictive mixture fitted to held-out rows or carried under an explicit weight-invariance obligation.
            DeclaredLawStacking => PropagationChain;
            /// Conditional-variance Shapley shares of the aligned layer draws of a declared law.
            DeclaredLawAttribution => PropagationChain;
            /// Weighted linear rows of declared law columns.
            DeclaredLawAggregate => PropagationChain;
            /// Equal-tailed quantile brackets conditional on a declared law.
            DeclaredLawModelInterval => PropagationChain;
        }
    };
}

pub(crate) use program_families;

#[cfg(test)]
#[path = "program_families_tests.rs"]
mod tests;
