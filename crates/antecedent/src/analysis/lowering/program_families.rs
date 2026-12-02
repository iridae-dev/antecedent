//! The compiled program families that lower outside the route matrix, as one table.
//!
//! One row per family: its name, the [`RouteFamily`](crate::planner::RouteFamily) that
//! lowers it, and the support unit key its support status is read under (an empty
//! string until the family is keyed to a unit). `program_families!` hands every row to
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
/// A row is `doc name => RouteFamily variant, unit "support unit key";`, the doc being
/// the plan route's public doc. `$context` is passed through first, in brackets, so a
/// generator can join the rows to a table of its own.
macro_rules! program_families {
    ($generator:ident $([$($context:tt)*])?) => {
        $generator! {
            [$($($context)*)?]
            /// Complete observational policy learning and scoring.
            ObservationalPolicy => DesignBased, unit "estimate.observational_policy_value";
            /// Observation, intervention, or parameter redraw over a declared composed model.
            DeclaredObservation => Structural, unit "observation_query.finite_law_conditioning";
            /// Exact posterior update of a declared finite or conjugate model.
            ObservationPosteriorUpdate => Structural, unit "observation_query.posterior_update";
            /// Exact evidence requirement for a declared probability threshold.
            ObservationEvidenceRequirement => Structural, unit "observation_query.evidence_requirement";
            /// Joint measured-signal observation of a composed finite model.
            JointMeasuredObservation => Structural, unit "observation_query.finite_law_conditioning";
            /// Dependent-error measurement of one finite construct.
            DependentMeasuredObservation => Structural, unit "observation_query.finite_law_conditioning";
            /// Fitted dependent-error measurement with posterior draws.
            FittedDependentMeasuredObservation => Structural, unit "observation_query.finite_law_conditioning";
            /// Model-derived paired intervention worlds and a decision.
            CyclicActionWorldDecision => Cyclic, unit "cyclic.action_world_decisions";
            /// Joint fitted-mechanism posterior predictive action worlds.
            CyclicPosteriorActionDecision => Cyclic, unit "cyclic.action_world_decisions";
            /// Target-population feedback standardization over a cyclic fit and a decision.
            CyclicTargetFeedbackDecision => Cyclic, unit "cyclic.action_world_decisions";
            /// Checked bridge transport and predictive utility.
            BridgeTransportDecision => Structural, unit "transport.bridge_decision";
            /// Premise assessment of a checked bridge transport.
            BridgeTransportPremiseAssessment => Structural, unit "transport.bridge_premise_assessment";
            /// Matched bridge validation and conditional predictive utility.
            AssessedBridgeTransportDecision => Structural, unit "transport.bridge_decision.assessed";
            /// Envelope-robust predictive utility under matched bridge validation.
            AssessedBridgeRobustDecision => Structural, unit "transport.bridge_decision.robust";
            /// Predictive utility under an independent target-line posterior.
            AssessedBridgePosteriorDecision => Structural, unit "transport.bridge_decision.posterior";
            /// Fitted source-target effect posterior and utility.
            JointTransportEffectDecision => Structural, unit "transport.joint_transport_decision";
            /// Trial inverse-probability-weighted transport and a decision.
            TrialIpwTransportDecision => Structural, unit "transport.trial_ipw_decision";
            /// Trial inverse-probability-weighted predictive transport and a decision.
            TrialIpwPredictiveDecision => Structural, unit "transport.trial_ipw_decision";
            /// Joint source-target predictive transport and a decision.
            JointTransportPredictiveDecision => Structural, unit "transport.joint_transport_decision";
            /// Target-population time-ordered path-specific transport.
            TemporalPathTransport => Temporal, unit "transport.temporal_path_specific";
            /// Sampled paired contrast on a time-ordered selection graph.
            SampledTemporalPathTransport => Temporal, unit "transport.temporal_path_sampled";
            /// Full-refit bootstrap contrast on a continuous sequential chain.
            ContinuousChainTransport => Temporal, unit "transport.temporal_path_continuous";
            /// Whole-chain resampling union around an assumption envelope.
            SamplingAssumptionUnion => PropagationChain, unit "composition.sampling_assumption_union";
            /// Whole-chain resampling union with independent and identically distributed units.
            IidSamplingAssumptionUnion => PropagationChain, unit "composition.sampling_assumption_union";
            /// Compiler-generated whole-cluster bootstrap assumption union.
            ClusterSamplingAssumptionUnion => PropagationChain, unit "composition.sampling_assumption_union";
            /// Whole-chain resampling union with moving-block resampling.
            MovingBlockSamplingAssumptionUnion => PropagationChain, unit "composition.sampling_assumption_union";
            /// Complete cluster draws stay within each declared stratum and preserve the cluster's member rows.
            StratifiedClusterSamplingAssumptionUnion => PropagationChain, unit "composition.sampling_assumption_union.stratified_cluster";
            /// Overlapping blocks stay consecutive within their declared series, including interleaved series.
            StratifiedMovingBlockSamplingAssumptionUnion => PropagationChain, unit "composition.sampling_assumption_union.stratified_moving_block";
            /// Two-stage draws select source panels and preserve consecutive blocks within the sampled panel.
            PanelBlockSamplingAssumptionUnion => PropagationChain, unit "composition.sampling_assumption_union.panel_block";
            /// An observational policy value under m-out-of-n full-refit subsampling.
            PolicySubsampling => DesignBased, unit "estimate.observational_policy_value.subsampling";
            /// Sequential policy evaluation with a reliability diagnostic.
            SequentialPolicyReliability => DesignBased, unit "decision_reliability.sampled_decision";
            /// Replay a bundle with a compiler-executed terminal.
            BundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Decision at a cutoff in a posterior or sampling interval coordinate.
            BridgeIntervalThreshold => PropagationChain, unit "scientific_bridge.distribution_bridges";
            /// Percentile confidence interval with whole-trial refits of an estimated mapping.
            TrialBridgePercentileInterval => PropagationChain, unit "scientific_bridge.distribution_bridges";
            /// The equal-tailed credible interval of a joint posterior affine pushforward.
            PosteriorAffineBridge => PropagationChain, unit "scientific_bridge.distribution_bridges";
            /// Joint outcome rows mapped into a declared vector of target coordinates.
            JointOutcomeBridge => PropagationChain, unit "scientific_bridge.distribution_bridges";
            /// Sharp image of a scalar identified set.
            IdentifiedSetBridge => PropagationChain, unit "scientific_bridge.typed_bridges";
            /// A sampling distribution carried through a fixed map or a validation-trial refit.
            SamplingDistributionBridge => PropagationChain, unit "scientific_bridge.distribution_bridges";
            /// Bundle replay with a live scientific bridge terminal.
            BridgeBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Bundle replay with a refitted cyclic posterior producer.
            CyclicPosteriorBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Bundle replay with an embedded cyclic posterior fit node.
            CyclicPosteriorNodeBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Bundle replay with an embedded trial-IPW fit node.
            TrialIpwNodeBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Bundle replay with a graph-imputation transport fit.
            GraphImputationTransportNodeBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Bundle replay with a joint source-target effect fit.
            JointTransportEffectNodeBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Bundle replay with an embedded joint predictive transport fit and decision.
            JointTransportPredictiveNodeDecisionBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Bundle replay with an embedded trial-IPW predictive fit and decision.
            TrialIpwPredictiveNodeDecisionBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Fit the cyclic posterior, standardize over the target frame and score the decision.
            ///
            /// # Errors
            /// A changed execution seed, a source or model refusal, or an invalid target frame.
            CyclicTargetFeedbackNodeDecisionBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Bundle replay with an embedded graph-imputation predictive fit and decision.
            GraphImputationPredictiveNodeDecisionBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Bundle replay with an embedded assessed-bridge posterior fit and decision.
            AssessedBridgePosteriorNodeDecisionBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Bundle replay with an embedded sequential policy reliability fit.
            SequentialPolicyReliabilityNodeBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Checked connected components and a joint posterior decision.
            JointComponentPosteriorDecision => PropagationChain, unit "cyclic.component_posterior_decisions";
            /// Checked connected components with a bounded-component posterior decision.
            BoundedComponentPosteriorDecision => PropagationChain, unit "cyclic.component_posterior_decisions";
            /// Bundle replay with a parameter-posterior decision terminal.
            PosteriorDecisionBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Joint optimum set across declared structural and preference states.
            IntegratedScheduleDecision => PropagationChain, unit "design.integrated_schedule_decision";
            /// Bundle replay with a retained cohort and affine decision terminal.
            CohortDecisionBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Bundle replay with an exact or sampled transport point and an affine terminal.
            CounterfactualTransportDecisionBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Sharp binary principal-surrogate bounds from jointly observed randomized endpoints.
            PatientSurrogateIdentification => DesignBased, unit "identify.patient_surrogate";
            /// Bundle replay with an active ledger pool and affine decision terminal.
            LedgerPooledDecisionBundleRecomputation => PropagationChain, unit "composition.bundle";
            /// Complete marginal and conditional PAG identification.
            DirectPagIdentification => Structural, unit "identify.pag_direct";
            /// Paired subject inference across a joint longitudinal selection and MNAR box.
            LongitudinalJointSensitivity => PropagationChain, unit "sensitivity.longitudinal_joint";
            /// A graph-selection imputation composite.
            GraphImputation => GraphImputation, unit "graph_imputation.compiled_candidate";
            /// Graph-imputation effect posterior and downstream utility.
            GraphImputationEffectDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation Bernoulli predictive-world draws and a decision.
            GraphImputationBernoulliPredictiveWorldDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation Gaussian target predictive-world draws and a decision.
            GraphImputationGaussianTargetPredictiveWorldDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation Bernoulli predictive decision with a whole-cluster bootstrap.
            GraphImputationBernoulliPredictiveClusterBootstrapDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation Gaussian predictive decision with a whole-cluster bootstrap.
            GraphImputationGaussianPredictiveClusterBootstrapDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation target standardization and downstream utility.
            GraphImputationTransportDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation transport with a whole-cluster bootstrap.
            GraphImputationTransportClusterBootstrapDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation transport with a confounded target.
            GraphImputationConfoundedTransportDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation confounded transport with a whole-cluster bootstrap.
            GraphImputationConfoundedTransportClusterBootstrapDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation transport over mixed target covariates.
            GraphImputationKernelTransportDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation mixed-covariate kernel transport with a whole-cluster bootstrap.
            GraphImputationKernelTransportClusterBootstrapDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation confounded kernel transport with a whole-cluster bootstrap.
            GraphImputationConfoundedKernelTransportClusterBootstrapDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// Graph-imputation transport under a missing-at-random target.
            GraphImputationMarTransportDecision => GraphImputation, unit "graph_imputation.compiled_decision";
            /// A scientifically closed categorical posterior candidate.
            CategoricalPosteriorCandidate => CategoricalPosteriorCandidate, unit "categorical_treatment.compiled_candidate";
            /// A bounded fixed-shift MNAR operation.
            MnarFixedShift => DesignBased, unit "mnar_fixed_shift.compiled_candidate";
            /// Latent additive soft-intervention discovery and prediction.
            LatentSoftIntervention => Structural, unit "estimate.latent_soft_intervention";
            /// Forecasts of timestamped events and their composed world responses.
            EventProcess => Structural, unit "forecast.event_process";
            /// A fitted joint multi-channel panel response over its declared program worlds.
            JointPanelResponse => JointPanel, unit "joint_response.interval_readings";
            /// A fitted joint panel response under a piecewise or smooth time-varying mechanism.
            JointPanelTimeVarying => JointPanel, unit "joint_response.interval_readings";
            /// A joint panel response pooled over multiply imputed completed panels.
            JointPanelImputation => JointPanel, unit "joint_response.interval_readings";
            /// A search for the best program over a fitted joint panel response.
            JointPanelProgramSearch => JointPanel, unit "joint_response.interval_readings";
            /// Held-out selection of a program from randomized or instrumented candidates.
            JointPanelProgramSelection => JointPanel, unit "joint_response.interval_readings";
            /// An independent experiment conditioning a joint panel or design law, and the
            /// decision and next-study value read from the conditioned law.
            JointPanelExperiment => JointPanel, unit "joint_response.interval_readings";
            /// A design-native joint functional with its retained design proof.
            JointDesign => JointPanel, unit "joint_response.interval_readings";
            /// A validation check of a compiled temporal structure search on the study's own data.
            DiscoveryValidation => Discovery, unit "validate.discovery_stability";
            /// Permutation falsification of a study's declared DAG against its retained table.
            GraphFalsification => Structural, unit "gcm.model.graph_falsification";
            /// The transported static path-specific counterfactual of a supplied affine
            /// additive-noise model.
            TransportedPathSpecific => Structural, unit "counterfactual.transported_additive";
            /// An edge-strength or do-contrast operation of a prepared study on its own fitted
            /// model.
            FittedModelAttribution => Structural, unit "gcm.attribute.mechanism_refit";
            /// A do-sampler, evaluation or nested counterfactual of a prepared study on its own
            /// fitted model.
            FittedModelSimulation => Structural, unit "gcm.simulate.mechanism_refit";
            /// A process-local feedback system of declared callback mechanisms, solved by
            /// Newton's method.
            LocalCyclicCallback => Cyclic, unit "cyclic.general_systems";
            /// A structural decision over supplied point, graph-dependent, weighted-atom or scenario claims.
            SuppliedClaimDecision => PropagationChain, unit "decision.structural_robustness";
            /// A decision over per-action identified sets of utility, supplied or enclosed from input sets.
            IdentifiedSetDecision => PropagationChain, unit "decision.structural_robustness";
            /// A decision contract evaluated on a declared aligned law or a grid of means.
            ContractLawDecision => PropagationChain, unit "decision.contract";
            /// A functional of one action's utility under a declared aligned law.
            DecisionFunctionalValue => PropagationChain, unit "decision.functionals";
            /// A decision or functional over several supported inputs, with support decided per action.
            SupportedInputDecision => PropagationChain, unit "composition.boundary";
            /// A decision over the surface of an assumption-sensitivity artifact.
            SensitivityDecision => PropagationChain, unit "decision.sensitivity_composition";
            /// An inverse decision query over forward evidence, or its finite-enumeration baseline.
            InverseQueryDecision => PropagationChain, unit "decision.functional_inverse";
            /// Ranking statements over aligned decision draws.
            DecisionDrawsRanking => PropagationChain, unit "decision_reliability.ranking_statement";
            /// Catalogued posterior sources adapted to a future candidate signal.
            PriorSignalAdaptation => Planning, unit "design.prior_signal_planning";
            /// The evidence obligations a failed identification owes.
            EvidenceObligations => Planning, unit "design.evidence_obligations";
            /// The Bayes action and expected regret of a finite decision problem under state draws.
            FiniteActionDecision => PropagationChain, unit "design.evsi";
            /// A bounded search over adaptive policy families against a response source.
            AdaptivePolicySearch => Planning, unit "design.adaptive_policy_search";
            /// A search for the declared studies that repair a failed identification contract.
            IdentificationRepair => Planning, unit "design.identification_repair";
            /// The cheapest declared studies that make a failed multi-source decision identify.
            StudyAdditionPlanning => Planning, unit "design.study_planning";
            /// A frozen z-transport failure and the declared evidence that would repair it.
            ZTransportEvidencePlanning => Planning, unit "design.identification_repair";
            /// A ranking of candidate designs under an objective over a graph posterior.
            DesignRanking => Planning, unit "design.objective_ranking";
            /// Further choice studies ranked by expected value of sample information.
            ChoiceStudyRanking => Planning, unit "design.evsi";
            /// Identification flags of graphs and graph posteriors, with and without interventions.
            StructureIdentification => Planning, unit "design.structure_identification";
            /// Classical sID, the evidence-catalog search and binding, and meta-transport identification.
            ClassicalTransportIdentification => DesignBased, unit "transport.classical_identification";
            /// Single-source z-transport, its catalog binding and the two-source combination.
            ZTransportIdentification => DesignBased, unit "transport.z_identification";
            /// Multi-source mz-transport identification and its catalog binding.
            MzTransportIdentification => DesignBased, unit "transport.multi_source_limited_experiment";
            /// Mixed-source proof search and its catalog binding.
            MixedSourceIdentification => DesignBased, unit "identify.mixed_source_proof_search";
            /// Conditional transport over a latent-confounded selection ADMG.
            AdmgConditionalTransportIdentification => DesignBased, unit "transport.admg_conditional";
            /// General finite counterfactual transport identification.
            CounterfactualTransportIdentification => DesignBased, unit "counterfactual.transport_general";
            /// Recovery of a law from one partially observed pattern law.
            ObservationRecoveryIdentification => DesignBased, unit "recovery.binary_observation";
            /// Recovery of an ordered response chain.
            ChainRecoveryIdentification => DesignBased, unit "recovery.chain_observation";
            /// The raw contrast of two arms, its comparison with an adjusted estimate, and a
            /// mean-outcome pair on declared reporting scales.
            DescriptiveComparison => DesignBased, unit "estimate.descriptive_comparison";
            /// The conditional odds ratio of matched case-control sets.
            MatchedCaseControl => DesignBased, unit "estimate.matched_case_control_odds_ratio";
            /// A conditional prediction from a lagged linear regression of one series.
            TemporalLinearPrediction => Associational, unit "estimate.temporal_linear_prediction";
            /// The measured sample-split effect replayed from its canonical source.
            SampleSplitEffect => Structural, unit "discovery.sample_split_effect";
            /// The measured sample-split parent-set effect replayed from its canonical source.
            SampleSplitParentSetEffect => Structural, unit "discovery.sample_split_parent_set_effect";
            /// A binary nested-Markov Fisher interval over declared regime counts.
            NestedMarkovFisherInterval => Structural, unit "identify.binary_nested_markov_fisher";
            /// A binary nested-Markov posterior over declared regime counts.
            NestedMarkovPosterior => Structural, unit "identify.binary_nested_markov";
            /// A learned polynomial-basis joint source-target transport posterior.
            LearnedJointTransport => Structural, unit "transport.learned_joint";
            /// A Gaussian joint source-target transport posterior and its measured target effect.
            JointBayesianTransport => Structural, unit "transport.joint_bayesian";
            /// The shared-row covariance of declared scenario estimates.
            SharedScenarioCovariance => Structural, unit "transport.shared_scenario_covariance";
            /// Equilibria of a feedback system with registered external mechanisms.
            ExternalFeedbackEquilibrium => Cyclic, unit "cyclic.external_mechanisms";
            /// A sampled counterfactual transport estimate from count tables.
            SampledCounterfactualTransport => Structural, unit "counterfactual.transport_sampled";
            /// The measured interval of a sealed sampled counterfactual transport estimate.
            SampledCounterfactualTransportInterval => Structural, unit "counterfactual.transport_sampled_interval";
            /// Sampled observation recovery with its whole-row bootstrap.
            SampledObservationRecovery => Structural, unit "recovery.sampled_observation";
            /// Measured replay of a sampled observation-recovery source.
            MeasuredSampledObservationRecovery => Structural, unit "recovery.sampled_observation";
            /// Ordered-response observation recovery on an exact observed law.
            ChainObservationRecovery => Structural, unit "recovery.chain_observation";
            /// Misclassification-corrected exposure association from case-control counts.
            ExposureMisclassificationCorrection => Associational, unit "measurement.exposure_misclassification";
            /// Linear outcome model on per-unit exposure probabilities.
            SoftExposureCorrection => Associational, unit "measurement.soft_exposure";
            /// Prevalence under a declared covariate-dependent detection function.
            DetectionDependentPrevalenceCorrection => Associational, unit "measurement.detection_dependent_prevalence";
            /// Latent-class fit of repeat codings of one latent facet.
            RepeatCodingsLatentClass => Associational, unit "measurement.repeat_codings_latent_class";
            /// Imputation of a measured exposure from its declaration.
            MeasuredExposureImputation => PropagationChain, unit "measurement.measured_exposure_effect";
            /// Rubin pooling of per-draw measured-exposure estimates.
            MeasuredExposurePooling => PropagationChain, unit "measurement.measured_exposure_effect";
            /// Power-prior discount of a Beta-Binomial source chosen from the target trials.
            PowerPriorBetaSelection => Associational, unit "association.conjugate_count_posterior";
            /// Power-prior discount of a Gamma-Poisson source chosen from the target counts.
            PowerPriorGammaSelection => Associational, unit "association.conjugate_count_posterior";
            /// Power-prior discount of external Gaussian sources chosen from a linear target.
            PowerPriorLinearSelection => Associational, unit "prior.composed_named_coordinates";
            /// Exact or empirical evaluation of a checked single-source z-transport formula.
            ZTransportEstimate => DesignBased, unit "transport.single_source_z_transport";
            /// Declared external prior sources composed with a baseline at their discounts.
            ExternalPriorComposition => Associational, unit "prior.external_composition";
            /// Declared external prior sources moved toward a target population.
            ExternalPriorTransport => Associational, unit "prior.external_composition";
            /// Augmented transported response grid on caller-supplied nuisances.
            TransportResponseGrid => Structural, unit "transport.augmented_response_grid";
            /// Finite graph/selection transport scenario set.
            TransportScenarioSet => Structural, unit "transport.finite_scenario_envelope";
            /// Measurement-error model carried to another population under a declared premise.
            MeasurementModelTransport => Structural, unit "transport.measurement_model";
            /// Differential measurement error pooled across validated populations.
            PooledDifferentialTransport => Structural, unit "measurement.model_contract";
            /// Retained fitted effect transported to a cohort of another population.
            TransportedCohortEffect => Structural, unit "transport.covariate_shift_cohort_effect";
            /// Bias-aware intervals and band of a randomized-dose response grid.
            DoseGridBiasAware => DesignBased, unit "estimate.dose_grid_bias_aware";
            /// Smoothed dose-response transport fitted with caller-supplied learners.
            SmoothedDoseLearnerTransport => DesignBased, unit "transport.smoothed_dose_caller_learners";
            /// Likelihood fit of a feedback system with registered external mechanisms.
            ExternalFeedbackFit => Cyclic, unit "cyclic.external_mechanisms";
            /// Measured interval of one named result of an adaptive experiment.
            AdaptiveResultInterval => DesignBased, unit "adaptive_inference.unsupported_guarantees";
            /// Measured credible interval of one named result of a choice study.
            ChoiceResultInterval => DesignBased, unit "choice_inference.interval_candidates";
            /// Measured interval of a declared cohort's mean conditional effect.
            CohortMeanInterval => Structural, unit "cohort_decision.interval";
            /// Measured posterior interval of a count-fitted observation probability.
            CountFittedInterval => Structural, unit "observation_query.calibrated_probability";
            /// Measured whole-unit interval of a finite two-step temporal response.
            TemporalDependentInterval => Temporal, unit "temporal.dependent_interval";
            /// Rosenbaum hidden-bias bounds of supplied matched pairs, pair vectors or matched
            /// sets.
            MatchedDesignSensitivity => DesignBased, unit "sensitivity.matched_hidden_bias";
            /// E-values of an effect estimate, a vector of estimates or posterior draws a caller
            /// supplies.
            SuppliedEstimateEValue => PropagationChain, unit "sensitivity.supplied_estimate_evalue";
            /// The outcome-kernel contamination range of a checked z-transport formula.
            ZTransportMechanismSensitivity => Structural, unit "sensitivity.joint_mechanism";
            /// Joint mechanism assumption range of a checked surrogate z-transport formula.
            JointZTransportMechanismSensitivity => Structural, unit "sensitivity.joint_mechanism";
            /// Endpoint bootstrap interval for a checked joint z-transport sensitivity range.
            JointZTransportSensitivityInterval => Structural, unit "sensitivity.joint_uncertainty";
            /// Transport over the equivalence class a compiled static selective search returns:
            /// its envelope, an estimate, a trial-compatible estimate or a confidence set.
            DiscoveredClassTransport => DesignBased, unit "transport.cpdag_class_envelope";
            /// One static selective structure search per declared population, nothing pooled.
            PerPopulationStructureSearch => Discovery, unit "discovery.per_population";
            /// Trial-to-target AIPW transport fitted with caller-supplied learners.
            TrialAipwLearnerTransport => DesignBased, unit "transport.trial_aipw_caller_learners";
            /// Factorized joint-cell AIPW fitted with caller-supplied learners.
            JointCellsLearnerFit => DesignBased, unit "estimate.joint_cells_caller_learners";
            /// Likelihood, fit and conditional draws of a finite-rank marked Hawkes kernel.
            MarkedEventProcess => Structural, unit "forecast.marked_event_process";
            /// Offspring functionals, immigrant-trend challenges and release-time comparisons of
            /// a Hawkes excitation kernel.
            HawkesExcitation => Structural, unit "forecast.hawkes_excitation";
            /// An agreed Hawkes direct mass carried by the parameter-intervention bridge, with
            /// its intervened continuations, excluded-shock handoff and release study.
            HawkesParameterBridge => Structural, unit "forecast.hawkes_parameter_bridge";
            /// A decision across a preference set on a declared law or grid of means, answered by linear programs over the admissible set.
            TradeoffLawDecision => PropagationChain, unit "preference_decision.exact";
            /// A decision across a preference set on a declared law, answered by certified subdivision of the admissible set.
            TradeoffCertifiedLawDecision => PropagationChain, unit "preference_decision.certified";
            /// A decision across supplied structure claims and a preference set, answered by linear programs.
            TradeoffStructuralDecision => PropagationChain, unit "preference_decision.exact";
            /// A decision across supplied structure claims and a preference set, answered by certified subdivision.
            TradeoffCertifiedStructuralDecision => PropagationChain, unit "preference_decision.certified";
            /// The preference parameters compatible with recorded choices.
            PreferenceCompatibleSet => Associational, unit "preference_learning.compatible_set";
            /// Preference parameters estimated from recorded choices read as noisy, with their intervals.
            PreferenceChoiceModel => Associational, unit "preference_learning.choice_model";
            /// A decision across a preference set by the exact route, composed over the compiled
            /// study, design or chain programs that estimate its quantities.
            PreferenceAttachedDecision => PropagationChain, unit "preference_decision.exact";
            /// A decision across a preference set by the certified route, composed over the
            /// compiled study, design or chain programs that estimate its quantities.
            CertifiedPreferenceAttachedDecision => PropagationChain, unit "preference_decision.certified";
            /// An ordinary decision contract evaluated on what the compiled study, design or
            /// chain programs it is composed over estimate.
            ContractAttachedDecision => PropagationChain, unit "decision.contract";
            /// A robust decision over explicitly joint scenarios, composed over the anchor
            /// study's compiled program.
            JointScenarioAttachedDecision => PropagationChain, unit "decision.compiled_joint_scenarios";
            /// Expected value of sample information over candidate studies, composed over the
            /// compiled program of the study that carries the state belief.
            EvsiAttachedDecision => PropagationChain, unit "design.evsi";
            /// Counterfactual worlds of a declared finite structural causal model, executed over
            /// shared exogenous states and sealed with their numbers and states.
            CrossWorldFiniteExecution => Structural, unit "cross_world_execution.finite_markovian_scm";
            /// Every named action history replayed against each unit's once-abduced exogenous
            /// history of a declared temporal model.
            GeneralTemporalCounterfactual => Temporal, unit "counterfactual.temporal_fixed_population";
            /// Exact evaluation of a declared finite-horizon contingent policy.
            SequentialPolicyEvaluation => Structural, unit "sequential_evaluation.policy_evaluation";
            /// Assessment of a sampled decision from declared draws or a producer carrier.
            DecisionReliabilityAssessment => PropagationChain, unit "decision_reliability.sampled_decision";
            /// The three derived uncertainty components of a sampled decision.
            DecisionReliabilityDerivation => PropagationChain, unit "decision_reliability.derived_numerical_interval";
            /// Assumption range of a transported point under a declared shift.
            TransportAssumptionRange => PropagationChain, unit "transport.assumption_range";
            /// Quantile-grid bridge from a linear-Gaussian composition to a finite SCM.
            DiscretizedLinearGaussianBridge => Structural, unit "model.discretized_linear_gaussian_scm";
            /// Fitted linear-Gaussian mechanisms carried under a selection diagram.
            FittedMechanismTransport => Structural, unit "transport.fitted_linear_gaussian_mechanism";
            /// A contingent policy's value transported to another population.
            TransportedPolicyEvaluation => Structural, unit "transport.policy_evaluation";
            /// A contingent policy's value shifted to another period.
            TemporalPolicyEvaluation => Structural, unit "transport.period_shift_policy";
            /// An adaptive trial's arm means standardized to a target stratum law.
            AdaptiveTrialTransport => Structural, unit "transport.adaptive_trial_source";
            /// Generalized least squares of native and transported claims, transport error once.
            SynthesisPooling => Structural, unit "transport.synthesis_pooling";
            /// Hierarchical borrowing of native and transported claims under a declared prior.
            SynthesisBorrowing => Structural, unit "transport.synthesis_borrowing";
            /// A transported claim as the prior of a native likelihood.
            SynthesisTransportedPrior => Structural, unit "transport.synthesis_transported_prior";
            /// A surrogate bridge carried outside the population where it was validated.
            SurrogateBridge => Structural, unit "transport.surrogate_bridge_premise";
            /// Native conditional-effect OLS/HC3 over ordered training columns.
            NativeCohortFit => Structural, unit "cohort_decision.mean_contrast";
            /// Refit a retained compact effect under its original training and learner.
            CompactModelRefit => Structural, unit "composition.bundle";
            /// A decision contract evaluated on a value transported to its target population.
            TransportedSourceDecision => PropagationChain, unit "decision.transported_source";
            /// An inverse query on the forward claim of a composition of mechanisms.
            ComposedSourceInverse => PropagationChain, unit "inverse.composed_forward_source";
            /// An inverse query on the cohort-mean contrast of a retained effect model.
            CohortSourceInverse => PropagationChain, unit "inverse.cohort_forward_source";
            /// An inverse query on a value transported to its target population.
            TransportedSourceInverse => PropagationChain, unit "inverse.transported_forward_source";
            /// Classification of enumerated actions against a supported forward mean response.
            FiniteActionInverse => PropagationChain, unit "decision.finite_action_inverse";
            /// Bayes inversion of an aligned observational law over declared scenarios.
            ObservationalScenarioInverse => PropagationChain, unit "inverse.observational_scenarios";
            /// A path-specific edge-intervention contrast on a supplied explicit DAG under shared
            /// abduced exogenous terms.
            CrossWorldEdgeContrast => Structural, unit "counterfactual.dag_edge_effect";
            /// Exact evaluation of a decided counterfactual identification on a discrete law.
            CounterfactualIdEvaluation => Structural, unit "counterfactual.admg_exact_evaluation";
            /// A typed mechanism fitted from one population's retained data.
            TypedMechanismFit => Structural, unit "transport.typed_mechanism_fit";
            /// A source mechanism's specification refitted on target data.
            TypedMechanismRefit => Structural, unit "transport.typed_mechanism_refit";
            /// Typed mechanisms carried under a selection diagram, shifted ones from target refits.
            TypedMechanismTransport => Structural, unit "transport.typed_mechanism_composition";
            /// The Monte Carlo point of a transported mean contrast of typed mechanisms.
            TypedTransportContrast => Structural, unit "transport.typed_mechanism_point";
            /// The first-order parameter uncertainty of a transported typed-mechanism contrast.
            TypedTransportUncertainty => Structural, unit "transport.typed_mechanism_uncertainty";
            /// The first-order interval of a transported typed-mechanism contrast.
            TypedTransportInterval => Structural, unit "transport.typed_mechanism_interval";
            /// The resampling spread of a transported composition of joint-law inputs.
            JointLawTransportedSpread => PropagationChain, unit "joint_law.composed_spread_transported";
            /// A transported composition of joint-law inputs.
            JointLawTransported => PropagationChain, unit "joint_law.transported_composition";
            /// The resampling spread of a linear combination of joint-law inputs.
            JointLawLinearSpread => PropagationChain, unit "joint_law.composed_spread_linear";
            /// The mean and variance of a linear combination of joint-law inputs.
            JointLawLinearMoments => PropagationChain, unit "joint_law.linear_moment_propagation";
            /// A nonlinear functional of inputs under their aligned joint law.
            JointLawAlignedFunctional => PropagationChain, unit "joint_law.aligned_nonlinear_functional";
            /// The resampling spread of a functional under an aligned joint law.
            JointLawFunctionalSpread => PropagationChain, unit "joint_law.composed_spread_aligned_functional";
            /// The probability that a composed quantity exceeds a threshold.
            JointLawExceedance => PropagationChain, unit "joint_law.composed_exceedance";
            /// A known-weight mixture of joint-law inputs.
            JointLawMixture => PropagationChain, unit "joint_law.known_weight_mixture";
            /// The envelope of a composition over the dependence its inputs admit.
            JointLawDependenceEnvelope => PropagationChain, unit "joint_law.dependence_envelope";
            /// The exact law of a declared adaptive procedure's terminal state under a truth.
            AdaptiveProcedureLaw => PropagationChain, unit "adaptive_inference.procedure_law";
            /// Replications of a declared adaptive procedure and its adaptive-weighting statement.
            AdaptiveWeightingSimulation => PropagationChain, unit "adaptive_inference.procedure_weighting_simulation";
            /// The Bayesian posterior statement of a declared adaptive procedure.
            AdaptiveBayesianMartingaleGap => PropagationChain, unit "adaptive_inference.procedure_bayesian_martingale_gap";
            /// The decision-theoretic statement of a declared adaptive procedure.
            AdaptiveDecisionReport => PropagationChain, unit "adaptive_inference.procedure_decision_report";
            /// The ordered p-value of a fixed-sample, group-sequential or whole-procedure reading.
            AdaptiveOrderedPValue => PropagationChain, unit "adaptive_inference.procedure_ordered_p_value";
            /// The anytime-valid exclusion statement of a declared adaptive procedure.
            AdaptiveAnytimeExclusion => PropagationChain, unit "adaptive_inference.procedure_anytime_exclusion";
            /// The statement of a declared repeated-measures adaptive procedure.
            AdaptiveRepeatedMeasures => PropagationChain, unit "adaptive_inference.procedure_repeated_measures";
            /// A simulation, run or history of a declared participant-level adaptive procedure.
            AdaptiveParticipantProcedure => PropagationChain, unit "adaptive_inference.participant_family";
            /// A structure search on the discovery part of a declared sample split.
            SampleSplitDiscovery => Discovery, unit "discovery.sample_split_analysis";
            /// The analysis-part effect of a sample split with its HC3 standard error.
            SampleSplitEffectHc3 => DesignBased, unit "discovery.sample_split_analysis_effect_hc3";
            /// The analysis-part effect of a sample split with its HC1 standard error.
            SampleSplitEffectHc1 => DesignBased, unit "discovery.sample_split_analysis_effect_hc1";
            /// The analysis-part effect of a sample split with its cluster-robust standard error.
            SampleSplitEffectCluster => DesignBased, unit "discovery.sample_split_analysis_effect_cluster";
            /// A portable regime-learning RPCMCI search, retained for replay.
            LearnedRpcmciDiscovery => Discovery, unit "discovery.learned_rpcmci_replay";
            // Entries of sensitivity_range, evidence_ledger, data_diagnostics, staleness, transport_grid,
            // mz_transport, discovered_transport, repair, recovery, dose_grid_functional, msm_sensitivity,
            // finite_discrete, rank_drop_estimate, effect_constancy_consumers, counterfactual_transport,
            // categorical_treatment, transported_measurement, horizon_composition, policy_value,
            // structure_route/acceptance and decision_evidence/adaptive.
            /// The statistical pooling of study summaries in an evidence ledger.
            EvidenceLedgerStatisticalPooling => PropagationChain, unit "evidence_ledger.statistical_pooling";
            /// The equal-study Gaussian pooling of an evidence ledger.
            EvidenceLedgerEqualStudyGaussian => PropagationChain, unit "evidence_ledger.equal_study_gaussian";
            /// The random-effects pooling of an evidence ledger.
            EvidenceLedgerRandomEffects => PropagationChain, unit "evidence_ledger.random_effects";
            /// The hierarchical borrowing of an evidence ledger.
            EvidenceLedgerHierarchicalBorrowing => PropagationChain, unit "evidence_ledger.hierarchical_borrowing";
            /// The range of a pooling over the dependence an evidence ledger admits.
            EvidenceLedgerDependenceRange => PropagationChain, unit "evidence_ledger.dependence_range";
            /// A categorical-treatment regime fitted under declared rows.
            CategoricalTreatmentDeclared => DesignBased, unit "estimate.categorical_treatment";
            /// The evaluation or refresh of a retained general counterfactual transport.
            CounterfactualTransportEvaluation => DesignBased, unit "counterfactual.transport_general";
            /// Fit-free diagnostics of a data table.
            RetainedDataDiagnostics => Associational, unit "data.diagnostics";
            /// Fit-free diagnostics of the data a prepared study retains.
            PreparedDataDiagnostics => Associational, unit "data.diagnostics_prepared";
            /// Fit-free diagnostics of the data every member of a prepared batch retains.
            BatchDataDiagnostics => Associational, unit "data.diagnostics_batch";
            /// The transport envelope of a discovered equivalence class.
            DiscoveredTransportEnvelope => Structural, unit "transport.cpdag_class_envelope";
            /// A dose-grid functional under an attested quadratic conditional mean.
            QuadraticDoseEstimate => DesignBased, unit "estimate.quadratic_dose";
            /// A smoothed dose-grid functional.
            DoseGridFunctionalEstimate => DesignBased, unit "estimate.dose_grid_functional";
            /// A consumer of a retained effect-constancy partition.
            EffectConstancyConsumers => Temporal, unit "temporal.effect_constancy_consumers";
            /// The contrast of a finite discrete table over its declared draws.
            FiniteDiscreteContrastEstimate => StaticEffect, unit "estimate.finite_discrete_contrast";
            /// A nonlinear composition of horizon draws under an aligned joint law.
            HorizonCompositionFunctional => PropagationChain, unit "joint_law.composed_spread_aligned_functional";
            /// The sharp average-effect bounds of a marginal sensitivity model.
            MsmBoundsEstimate => DesignBased, unit "sensitivity.marginal_structural_model";
            /// The exact point contrasts of a retained transport over exact laws.
            MzTransportPoint => DesignBased, unit "transport.mz_exact_point";
            /// The point contrasts of a retained transport over counted laws.
            MzTransportEmpirical => DesignBased, unit "transport.mz_empirical";
            /// An estimate on the design that remains after a rank-drop preflight.
            RankDropEstimate => StaticEffect, unit "estimate.preflight_rank_drop";
            /// The evaluation of a retained binary-observation recovery.
            ObservationRecoveryEstimate => DesignBased, unit "recovery.binary_observation";
            /// The search and ranking of caller-supplied identification repairs.
            CallerRepairRanking => DesignBased, unit "design.caller_repair_ranking";
            /// The replay of an identification-repair search receipt.
            RepairSearchReceipt => DesignBased, unit "design.repair_search_receipt";
            /// The staleness baseline of the data a prepared study retains.
            StalenessBaseline => Associational, unit "validate.staleness_baseline";
            /// A staleness report of new data against a prepared study.
            PreparedStalenessReport => Associational, unit "validate.staleness_prepared";
            /// A staleness report of new data against an exported baseline.
            ArtifactStalenessReport => Associational, unit "validate.staleness_artifact";
            /// The graph posterior pooled over imputed tables.
            PooledImputationPosterior => GraphImputation, unit "discovery.pooled_imputation_posterior";
            /// A transport grid over counted laws.
            TransportGridEmpirical => DesignBased, unit "transport.grid_empirical";
            /// A transport grid over exact laws.
            TransportGridExact => DesignBased, unit "transport.grid_exact";
            /// The transport of a measurement-error model's estimate.
            MeasurementModelTransportEstimate => Structural, unit "transport.measurement_model";
            /// A finite-history adaptive policy comparison as decision evidence.
            AdaptiveRegimeEvidence => DesignBased, unit "decision_evidence.adaptive_regime";
            /// The value of a prepared policy on a fitted model.
            PreparedPolicyValue => DesignBased, unit "gcm.prepared_policy_value";
            /// The E-value range of a retained result.
            RetainedSensitivityEValue => DesignBased, unit "sensitivity.retained_evalue";
            /// The omitted-variable-bias range of a retained result.
            RetainedSensitivityOmittedVariableBias => DesignBased, unit "sensitivity.retained_omitted_variable_bias";
            /// The mediation-correlation range of a retained result.
            RetainedSensitivityMediationCorrelation => DesignBased, unit "sensitivity.retained_mediation_correlation";
            /// The mediation-path omitted-variable-bias range of a retained result.
            RetainedSensitivityMediationPathOvb => DesignBased, unit "sensitivity.retained_mediation_path_ovb";
            /// The empirical marginal-sensitivity range of a retained result.
            RetainedSensitivityEmpiricalMsm => DesignBased, unit "sensitivity.retained_empirical_msm";
            /// The E-value posterior of a retained result.
            RetainedSensitivityEValuePosterior => DesignBased, unit "sensitivity.retained_evalue_posterior";
            /// The omitted-variable-bias posterior of a retained result.
            RetainedSensitivityOmittedVariableBiasPosterior => DesignBased, unit "sensitivity.retained_omitted_variable_bias_posterior";
            /// The mediation-correlation posterior of a retained result.
            RetainedSensitivityMediationCorrelationPosterior => DesignBased, unit "sensitivity.retained_mediation_correlation_posterior";
            /// The mediation-component E-value posterior of a retained result.
            RetainedSensitivityMediationComponentEValuePosterior => DesignBased, unit "sensitivity.retained_mediation_component_evalue_posterior";
            /// The mediation-component omitted-variable-bias posterior of a retained result.
            RetainedSensitivityMediationComponentOvbPosterior => DesignBased, unit "sensitivity.retained_mediation_component_ovb_posterior";
            /// The omitted-variable-bias range of a retained marginal structural model.
            RetainedSensitivityMsmParametersOvb => DesignBased, unit "sensitivity.retained_msm_parameters_ovb";
            /// The E-value range of a retained marginal structural model.
            RetainedSensitivityMsmParametersEValue => DesignBased, unit "sensitivity.retained_msm_parameters_evalue";
            /// The omitted-variable-bias range of a marginal structural model refitted under weights.
            RetainedSensitivityMsmParametersRefitOvb => DesignBased, unit "sensitivity.retained_msm_parameters_refit_ovb";
            /// The E-value posterior of a retained marginal structural model.
            RetainedSensitivityMsmParametersEValuePosterior => DesignBased, unit "sensitivity.retained_msm_parameters_evalue_posterior";
            /// The omitted-variable-bias posterior of a retained marginal structural model.
            RetainedSensitivityMsmParametersOvbPosterior => DesignBased, unit "sensitivity.retained_msm_parameters_ovb_posterior";
            // Entries of the live adaptive-inference session, the flagship workflow, the learned
            // trial transports, the artifact moment readers and the file, derived-treatment,
            // survival, vector-treatment, temporal, cohort, ranking and discovered-transport
            // facades.
            /// The Bayesian posterior result of a live adaptive-inference session.
            AdaptiveLiveBayesianPosterior => PropagationChain, unit "adaptive_inference.bayesian_posterior";
            /// The posterior stopping result of a live adaptive-inference session.
            AdaptiveLiveStopping => PropagationChain, unit "adaptive_inference.decision_theoretic_stopping";
            /// The repeated-measures adaptive-weighting result of a live adaptive-inference session.
            AdaptiveLiveRepeatedMeasuresWeighting => PropagationChain, unit "adaptive_inference.repeated_measures_weighting";
            /// The adaptive-weighting result of a live adaptive-inference session.
            AdaptiveLiveWeighting => PropagationChain, unit "adaptive_inference.adaptive_weighting";
            /// The anytime-valid confidence sequence of a live adaptive-inference session.
            AdaptiveLiveConfidenceSequence => PropagationChain, unit "adaptive_inference.anytime_valid_sequence";
            /// The group-sequential result of a live adaptive-inference session.
            AdaptiveLiveGroupSequential => PropagationChain, unit "adaptive_inference.group_sequential";
            /// A weighted Gaussian summary streamed from a table file.
            FileWeightedGaussian => Associational, unit "data.file_weighted_gaussian";
            /// The mixed-module decision of the flagship workflow.
            FlagshipMixed => PropagationChain, unit "composition.flagship_mixed";
            /// A utility replay of the flagship workflow.
            FlagshipUtilityUpdate => PropagationChain, unit "composition.flagship_utility_update";
            /// A prior replay of the flagship workflow.
            FlagshipPriorUpdate => PropagationChain, unit "composition.flagship_prior_update";
            /// A period replay of the flagship workflow.
            FlagshipPeriodUpdate => PropagationChain, unit "composition.flagship_period_update";
            /// The trial-compatible estimate of a discovered transport class.
            DiscoveredTrialCompatibleEstimate => DesignBased, unit "transport.discovered_trial_compatible_estimate";
            /// The trial-compatible confidence set of a discovered transport class.
            DiscoveredTrialConfidenceSet => DesignBased, unit "transport.discovered_trial_confidence_set";
            /// Factorized joint-cell estimation of a derived treatment.
            FactorizedJointCells => DesignBased, unit "estimate.factorized_joint_cells";
            /// A bounded conditional synthesis of checked study claims.
            CheckedStudyClaimComposition => PropagationChain, unit "composition.checked_study_claim";
            /// The survival effect of an observational request.
            ObservationalSurvivalEffect => DesignBased, unit "estimate.observational_survival_effect";
            /// A logistic standardization of a declared recipe.
            RecipeLogisticStandardization => DesignBased, unit "estimate.recipe_logistic_standardization";
            /// The resolution of a declared source evidence against its preparation.
            SourceEvidenceResolution => PropagationChain, unit "composition.source_evidence";
            /// The binary nested Markov pilot fit.
            BinaryNestedMarkovPilot => Discovery, unit "identify.binary_nested_markov";
            /// The selective execution of a temporal counterfactual request.
            TemporalSelectiveExecution => Temporal, unit "cross_world_execution.temporal_selective";
            /// The temporal counterfactual of a fixed population.
            TemporalFixedPopulation => Temporal, unit "counterfactual.temporal_fixed_population";
            /// The joint fit of a vector of treatments.
            VectorTreatmentFit => DesignBased, unit "estimate.vector_treatment";
            /// The contrast set of two intervention worlds of a graphical causal model.
            GcmContrastSet => Structural, unit "counterfactual.gcm_contrast_set";
            /// The covariate-shift transport of a result to a cohort.
            CohortTransportFromResult => DesignBased, unit "transport.covariate_shift_cohort_effect";
            /// The ranking of declared candidate designs by their value of information.
            DesignRankingEvaluation => Planning, unit "design.ranking_artifact";
            /// The learned trial transport point.
            LearnedTrialAipwPoint => DesignBased, unit "transport.learned_trial_aipw.point";
            /// The learned trial transport bootstrap interval.
            LearnedTrialAipwBootstrap => DesignBased, unit "transport.learned_trial_aipw.bootstrap";
            /// The learned continuous trial transport point.
            LearnedContinuousTrialPoint => DesignBased, unit "transport.learned_continuous_trial";
            /// The learned continuous trial transport analytic interval.
            LearnedContinuousTrialAnalytic => DesignBased, unit "transport.learned_continuous_trial.analytic_interval";
            /// The learned continuous trial transport bootstrap interval.
            LearnedContinuousTrialBootstrap => DesignBased, unit "transport.learned_continuous_trial.bootstrap_interval";
            /// The moments of an aligned joint distribution artifact.
            JointDistributionMoments => PropagationChain, unit "distribution.joint_alignment";
            /// The moments and exceedance of a weighted aligned joint artifact.
            AlignedDrawMoments => PropagationChain, unit "distribution.aligned_joint_draws";
            /// The moments of an aligned joint artifact loaded from bytes.
            LoadedJointMoments => PropagationChain, unit "composition.language_parity";
            /// The exceedance probability of an interventional predictive law.
            InterventionalProbabilityAbove => PropagationChain, unit "distribution.meanings";
            /// The equal-tailed interval of a causal-functional posterior coordinate.
            PosteriorIntervalAlignedDraws => PropagationChain, unit "distribution.aligned_joint_draws";
            /// The equal-tailed interval of a posterior coordinate of another meaning.
            PosteriorIntervalMeaning => PropagationChain, unit "distribution.meanings";
            /// The forward source of a mechanism composition's declared actions.
            ComposedForwardSource => PropagationChain, unit "inverse.composed_forward_source";
            // The facade entries of the design, choice-inference, measurement, validation,
            // transport and discovery modules that run as the program of their family.
            /// The pooled posterior of a declared choice-inference procedure.
            ChoicePooledPosterior => PropagationChain, unit "choice_inference.pooled_posterior";
            /// The pooled stopping statement of a declared choice-inference procedure.
            ChoicePooledStopping => PropagationChain, unit "choice_inference.pooled_stopping";
            /// The hierarchical posterior of a declared choice-inference procedure.
            ChoiceHierarchicalPosterior => PropagationChain, unit "choice_inference.hierarchical_posterior";
            /// The hierarchical stopping statement of a declared choice-inference procedure.
            ChoiceHierarchicalStopping => PropagationChain, unit "choice_inference.hierarchical_stopping";
            /// The exact law of a declared choice-inference procedure under a kernel.
            ChoiceOperatingCharacteristics => PropagationChain, unit "choice_inference.operating_characteristics";
            /// The expected value of sample information of candidate studies under a pooled posterior.
            ChoicePooledStudyRanking => PropagationChain, unit "choice_inference.pooled_study_ranking";
            /// The expected value of sample information of candidate studies under a hierarchical posterior.
            ChoiceHierarchicalStudyRanking => PropagationChain, unit "choice_inference.hierarchical_study_ranking";
            /// The conditional transport of a prepared ADMG functional over its retained laws.
            AdmgConditionalTransport => Structural, unit "transport.admg_conditional";
            /// The point law of a prepared mixed-source transport functional.
            MixedSourcePoint => Structural, unit "transport.mixed_source_point";
            /// The posterior row of a prepared dose-grid study.
            DoseGridPosteriorRow => DesignBased, unit "estimate.dose_grid_posterior";
            /// The cohort-mean contrast source of a fitted effect model under a declared population shift.
            CohortDeclaredShift => Structural, unit "cohort_decision.declared_shift";
            /// The cohort-mean contrast source of a fitted effect model.
            CohortMeanContrast => Structural, unit "cohort_decision.mean_contrast";
            /// The effect corrected for continuous error in the outcome.
            ContinuousOutcomeError => DesignBased, unit "measurement.continuous_outcome_error";
            /// The effect corrected for continuous regressor error by regression calibration.
            ContinuousRegressionCalibration => DesignBased, unit "measurement.continuous_regression_calibration";
            /// The effect corrected for continuous regressor error by simulation extrapolation.
            ContinuousSimex => DesignBased, unit "measurement.continuous_simex";
            /// The cross-world execution of a finite Markovian structural model resumed under a changed request.
            CrossWorldFiniteScmResume => Temporal, unit "cross_world_execution.finite_markovian_scm";
            /// The whole-path spread of an executed cross-world row.
            CrossWorldWholePathSpread => Temporal, unit "cross_world_execution.whole_path_spread";
            /// A linear-Gaussian structural model discretized under a declared plan.
            DiscretizedLinearGaussianScm => Structural, unit "model.discretized_linear_gaussian_scm";
            /// The one-factor outcome-kernel sensitivity of a prepared exact study on its checked graph.
            FixedGraphOutcomeKernelSensitivity => DesignBased, unit "sensitivity.fixed_graph.outcome_kernel";
            /// The outcome-kernel sensitivity of a prepared exact study restricted to one treatment level.
            FixedGraphTreatmentLevelKernelSensitivity => DesignBased, unit "sensitivity.fixed_graph.treatment_level_kernel";
            /// The bounded contamination of an isolated root mechanism of a prepared exact study.
            FixedGraphRootMechanismSensitivity => DesignBased, unit "sensitivity.fixed_graph.root_mechanism";
            /// The bounded contamination of a categorical conditional mechanism of a prepared exact study.
            FixedGraphConditionalMechanismSensitivity => DesignBased, unit "sensitivity.fixed_graph.conditional_mechanism";
            /// The exact law of a prepared transport over its retained laws.
            ExactLawTransport => Structural, unit "transport.exact_law";
            /// The evidence plan over the routes of a read failure.
            EvidencePlanOverRoutes => Planning, unit "design.evidence_plan";
            /// The obligations, next actions and ranked plan owed for a refused identification.
            FallbackEvidenceNeeds => Planning, unit "design.fallback_evidence_needs";
            /// The latent-class effects of a declared request under a computation budget.
            LatentClassEffects => DesignBased, unit "estimate.latent_class_effects";
            /// Draws of an exposure measured with declared misclassification.
            ExposureMisclassificationDraws => DesignBased, unit "measurement.exposure_misclassification";
            /// Draws of an exposure measured by a declared soft score.
            SoftExposureDraws => DesignBased, unit "measurement.soft_exposure";
            /// Draws of an exposure whose detection depends on a declared mechanism.
            DetectionDependentPrevalenceDraws => DesignBased, unit "measurement.detection_dependent_prevalence";
            /// Draws of an exposure from repeated codings under a latent class.
            RepeatCodedExposureDraws => DesignBased, unit "measurement.repeat_codings_latent_class";
            /// The effect pooled over the completed tables of a measured exposure.
            MeasuredExposureEffect => DesignBased, unit "measurement.measured_exposure_effect";
            /// The effect pooled over the structure posterior of the completed tables of a measured exposure.
            MeasuredExposureStructureEffect => DesignBased, unit "measurement.measured_exposure_structure_effect";
            /// Percentile subject-bootstrap intervals of the weighted product-limit survival contrast.
            TrajectorySurvivalBootstrap => DesignBased, unit "estimate.trajectory_survival";
            /// The sealed report of a declared predictive assessment.
            PredictiveAssessmentSealedReport => DesignBased, unit "predictive_assessment.sealed_report";
            /// The jointly evaluated worlds and contrasts of a prepared linear joint response.
            JointLinearResponseWorlds => StaticResponse, unit "response.joint_linear_worlds";
            /// The tier diagnostics a tiered average-effect result carries.
            TierDiagnosticsReading => StaticEffect, unit "estimate.tier_diagnostics";
            /// The refutation of a supplied result's target on the data its handle was computed on.
            TargetRefutation => DesignBased, unit "validate.target_refutation";
            /// The refutation of a supplied result's target on the retained observations of its handle.
            TargetRefutationRetained => DesignBased, unit "validate.target_refutation_retained";
            /// The ranking of root causes from a change-attribution result.
            RootCauseRanking => Structural, unit "gcm.root_cause_ranking";
            /// The ranking of candidate designs through a prepared contract.
            ContractBoundDesignRanking => Planning, unit "design.contract_bound_ranking";
            /// The ranking of candidate studies through a repair family's unlocked identification.
            RepairBoundDesignRanking => Planning, unit "design.repair_bound_ranking";
            /// The verdict of an arrival checked against a proposal receipt.
            ProposalReceiptArrival => Planning, unit "design.proposal_receipt";
            // Entries of the facade that publish a result from declared inputs: transport and
            // scenario evaluation, retained sensitivity ranges, measurement models, smoothed dose
            // responses and decision evidence.
            /// The report of every compiled completion of a CPDAG under a transport question.
            CpdagCompletionEstimate => Structural, unit "transport.cpdag_completion";
            /// The joint sampling covariance of declared scenario estimates over one shared row table.
            DeclaredScenarioCovariance => Structural, unit "transport.shared_scenario_covariance";
            /// The selection differences behind a finite scenario set report.
            ScenarioInvarianceReport => Structural, unit "transport.scenario_invariance";
            /// The report of every compiled scenario of a finite scenario set.
            ScenarioEnvelopeEstimate => Structural, unit "transport.finite_scenario_envelope";
            /// The history-aware functional of a two-step temporal transport sequence.
            TwoStepTemporalEstimate => Structural, unit "transport.two_step_temporal";
            /// A query of a fitted transported mechanism composition, sealed as an artifact.
            FittedMechanismQuery => Structural, unit "transport.fitted_mechanism_query";
            /// The transport estimate across the members of a discovered static class.
            DiscoveredStaticTransportEstimate => DesignBased, unit "transport.discovered_static_estimate";
            /// The transport envelope across the members of a discovered temporal class.
            DiscoveredTemporalClassEnvelope => Temporal, unit "transport.cpdag_class_envelope";
            /// The transport estimate across the members of a discovered temporal class.
            DiscoveredTemporalTransportEstimate => Temporal, unit "transport.discovered_temporal_estimate";
            /// The declared-grid quantile effect of a randomized assignment.
            RandomizedQuantileGrid => DesignBased, unit "estimate.randomized_quantile";
            /// The discrepancy diagnostic between two declared mechanisms.
            MechanismDiscrepancyDiagnostic => PropagationChain, unit "sensitivity.mechanism_discrepancy";
            /// The augmented inverse-probability estimate of a multi-level treatment.
            GeneralizedPropensityAipw => DesignBased, unit "estimate.generalized_propensity_aipw";
            /// The nonlinear mediation effects of a declared request.
            NonlinearMediationEstimate => Structural, unit "estimate.nonlinear_mediation";
            /// The checked transport formula on delivered proposal arrival counts.
            ProposalArrival => DesignBased, unit "design.proposal_arrival";
            /// A staged recalculation of a joint Bayesian candidate.
            JointBayesianRecalculation => PropagationChain, unit "recalculation.joint_bayesian_candidate";
            /// The effect estimated on the analysis part of a seeded split.
            SplitEffectEstimate => DesignBased, unit "discovery.sample_split_effect";
            /// The frequency table of structures over resampled discoveries.
            StructureStabilityFrequencies => Discovery, unit "discovery.structure_posterior";
            /// The estimate corrected for classical continuous measurement error.
            ClassicalMeasurementError => PropagationChain, unit "measurement.classical_continuous_error";
            /// The estimate corrected with repeated measurements.
            RepeatedMeasurementError => PropagationChain, unit "measurement.repeated_measurements";
            /// The estimate corrected for binary misclassification.
            BinaryMisclassification => PropagationChain, unit "measurement.binary_misclassification";
            /// The estimate over a probabilistic categorical measurement.
            ProbabilisticCategoricalMeasurement => PropagationChain, unit "measurement.probabilistic_categorical";
            /// The estimate over an externally supplied latent posterior.
            ExternalLatentPosteriorMeasurement => PropagationChain, unit "measurement.external_latent_posterior";
            /// The E-value range over the retained coordinates.
            RetainedEValueRange => PropagationChain, unit "sensitivity.retained_evalue";
            /// The omitted-variable bias range over the retained coordinates.
            RetainedOmittedVariableBiasRange => PropagationChain, unit "sensitivity.retained_omitted_variable_bias";
            /// The mediation correlation range over the retained coordinates.
            RetainedMediationCorrelationRange => PropagationChain, unit "sensitivity.retained_mediation_correlation";
            /// The mediation path bias range over the retained coordinates.
            RetainedMediationPathBiasRange => PropagationChain, unit "sensitivity.retained_mediation_path_ovb";
            /// The mediation component E-value range over the retained coordinates.
            RetainedMediationComponentEValueRange => PropagationChain, unit "sensitivity.retained_mediation_component_evalue";
            /// The mediation component bias range over the retained coordinates.
            RetainedMediationComponentBiasRange => PropagationChain, unit "sensitivity.retained_mediation_component_ovb";
            /// The smoothed dose response under serial dependence and sampling weights.
            SmoothedDoseSerialWeighted => DesignBased, unit "transport.smoothed_dose_response.serial_weighted";
            /// The smoothed dose response under serial dependence.
            SmoothedDoseSerial => DesignBased, unit "transport.smoothed_dose_response.serial";
            /// The smoothed dose response over clusters under sampling weights.
            SmoothedDoseClusteredWeighted => DesignBased, unit "transport.smoothed_dose_response.clustered_weighted";
            /// The smoothed dose response over clusters.
            SmoothedDoseClustered => DesignBased, unit "transport.smoothed_dose_response.clustered";
            /// The smoothed dose response under sampling weights.
            SmoothedDoseWeighted => DesignBased, unit "transport.smoothed_dose_response.weighted";
            /// The smoothed dose response over independent rows.
            SmoothedDoseResponse => DesignBased, unit "transport.smoothed_dose_response";
            /// The combination of two z-transport factors with independent components.
            ZTransportIndependentComponents => Structural, unit "transport.z_transport.independent_components";
            /// The combination of two z-transport factors that factorize under the intervention.
            ZTransportFactorizedComponents => Structural, unit "transport.z_transport.intervention_factorized_components";
            /// The compiled joint excursion design and its decision evidence.
            JointExcursionEvidence => DesignBased, unit "decision_evidence.excursion";
            /// The compiled joint static regime design and its decision evidence.
            JointStaticRegimeEvidence => DesignBased, unit "decision_evidence.static_regime";
            /// The compiled joint static regime design with bootstrap inference and its decision evidence.
            JointStaticRegimeBootstrapEvidence => DesignBased, unit "decision_evidence.static_regime_bootstrap";
            /// The compiled matched-pair design and its decision evidence.
            MatchedPairEvidence => DesignBased, unit "decision_evidence.matched_pairs";
            /// The compiled joint switchback design and its decision evidence.
            SwitchbackEvidence => DesignBased, unit "decision_evidence.switchback";
            /// The compiled complete-cluster design and its decision evidence.
            ClusterEvidence => DesignBased, unit "decision_evidence.cluster";
            // Entries and nested units of the remaining publication sites.
            /// A weighted target-population effect declared over a study's route.
            WeightedTargetEffect => DesignBased, unit "estimate.weighted_target_effect";
            /// An AIPW estimate with cluster-level cross-fitting declared over a study's route.
            ClusteredDmlAipw => DesignBased, unit "estimate.clustered_dml_aipw";
            /// An AIPW estimate with a penalized propensity model declared over a study's route.
            PenalizedPropensityAipw => DesignBased, unit "estimate.penalized_propensity_aipw";
            /// The interval candidates of a decision margin derived from joint experiment evidence.
            DecisionMarginIntervalCandidates => Planning, unit "decision.experimental_margin.interval_candidates";
            /// The ranking of candidate studies conditional on retained evidence.
            ConditionalStudyRanking => Planning, unit "design.conditional_study_ranking";
            /// The detection of a changed mechanism between two fitted structural models.
            MechanismChangeDetection => Structural, unit "attribution.mechanism_change_detection";
            /// The attribution of one unit's outcome change to its mechanisms.
            UnitChangeAttribution => Structural, unit "attribution.unit_change";
            /// The intrinsic causal influence of each node of a fitted structural model.
            IntrinsicInfluenceAttribution => Structural, unit "gcm.attribution.intrinsic_influence";
            /// Confidence set of the candidates that attain the best value, published by a reliability derivation.
            DecisionReliabilityOptimalityConfidenceSet => PropagationChain, unit "decision_reliability.optimality_confidence_set";
            /// Wilson intervals of the ranking probabilities at the effective sample size.
            DecisionReliabilityRankingProbabilityInterval => PropagationChain, unit "decision_reliability.ranking_probability_interval";
            /// Selection-corrected interval of the selected candidate's value.
            DecisionReliabilitySelectionCorrectedInterval => PropagationChain, unit "decision_reliability.selection_corrected_interval";
            /// Winner's-curse bound of supplied estimates.
            DecisionReliabilitySelectionAwareEvaluation => DesignBased, unit "decision_reliability.selection_aware_evaluation";
            /// Structural result a declared policy combines over the structures of a claim decision.
            DecisionStructuralPolicy => PropagationChain, unit "decision.structural_policy";
            /// Robustness verdicts over structures, support and claims of a claim decision.
            DecisionRobustVerdicts => PropagationChain, unit "decision.robust_verdicts";
            /// Atoms of a scenario or completion report read as supplied claims.
            DecisionScenarioClaims => PropagationChain, unit "decision.scenario_claims";
            /// Bundle verifiers that read a decision from a verified mean-only claim or transport point.
            CompositionVerifiers => PropagationChain, unit "composition.verifiers";
            /// Pooled multi-source evaluation published by a supported input decision.
            CompositionMultiSource => PropagationChain, unit "composition.multi_source";
            /// Decision source read from a native response claim.
            NativeResponseClaimSource => PropagationChain, unit "composition.native_response_claims";
            /// Chain execution scored against a multi-action decision contract.
            ChainDecision => PropagationChain, unit "composition.chain_decision";
            /// Chain execution with rowwise assumption bounds scored against a decision contract.
            ChainRobustDecision => PropagationChain, unit "composition.chain_robust_decision";
            /// Panel update conditioned on compiled excursion evidence.
            ExcursionPanelBridge => DesignBased, unit "decision_evidence.excursion_panel_bridge";
            /// Panel update conditioned jointly on retained experiment evidence.
            JointExcursionPanelBridge => DesignBased, unit "decision_evidence.joint_excursion_panel_bridge";
            /// Checked external signal and update consumed by a design ranking.
            DesignExternalSignal => Planning, unit "design.external_signal";
            /// Declaration check of a durable study candidate.
            DesignStudyCandidate => Planning, unit "design.study_candidate";
            /// Consumption of a rollout artifact binding a finite source law to a terminal decision and study ranking.
            RolloutStateConsumption => PropagationChain, unit "composition.rollout_state";
            /// Sampled and interval readings of an executed cross-world quantity.
            CrossWorldSampledAndIntervalReadings => Structural, unit "cross_world_execution.sampled_and_interval_readings";
            /// Acyclic joint model composed from fitted and declared mechanisms, and its readings.
            MechanismCompositionAcyclicJointModel => Structural, unit "mechanism_composition.acyclic_joint_model";
            /// Interval of a bridged claim value carried through the mapping with its estimation uncertainty.
            ScientificBridgeInterval => PropagationChain, unit "scientific_bridge.interval";
            /// Power-prior discount of external outcome-prior sources selected from the study's table.
            OutcomePriorAlphaSelection => Associational, unit "prior.outcome_alpha_selection";
            /// Point prediction and standard error of a compact runtime export for one query.
            CompactExportEvaluation => DesignBased, unit "estimate.compact_runtime_export";
            /// Global effect-constancy test over a declared set of partition effects.
            EffectConstancyTest => Temporal, unit "temporal.effect_constancy";
            /// Responder-weighted intention-to-treat estimate under randomized missing outcomes.
            RandomizedMissingOutcomesItt => DesignBased, unit "estimate.randomized_missing_outcomes";
            /// Sensitivity of an estimand across a bounded grid of missing-outcome departures.
            MissingOutcomeDepartureSensitivity => DesignBased, unit "sensitivity.missing_outcome_departure";
            /// Mechanism selection and fit of a graphical causal model.
            GcmMechanismSelection => Structural, unit "gcm.model.mechanism_selection";
            /// Transfer of an aligned parameter posterior into a known-variance Gaussian prior.
            MappedPosteriorTransfer => PropagationChain, unit "distribution.mapped_posterior_transfer";
            /// Retargeted claims over one row snapshot with their plug-in score covariance and simultaneous band.
            BatchRetargetCovariance => DesignBased, unit "estimate.batch_retarget_covariance";
            /// Score covariance of retargeted claims over a cross-fitted double machine learning score table.
            DmlScoreCovariance => DesignBased, unit "estimate.dml_score_covariance";
            /// Retarget of a prepared study that refits the adjusted estimate under target weights.
            PreparedAdjustedRecalculation => DesignBased, unit "recalculation.prepared_adjusted";
            /// Retarget of a prepared study that reweights its retained score table.
            PreparedScoreRetarget => DesignBased, unit "recalculation.prepared_score_retarget";
            /// Joint influence-function covariance and simultaneous inference over a batch family.
            BatchJointFamilyInference => DesignBased, unit "estimate.batch_joint_family";
            /// Weighted-population effect under declared sampling weights.
            SamplingWeightsEstimate => DesignBased, unit "estimate.sampling_weights";
            /// Regularized doubly robust effect under a declared outcome-nuisance prior.
            OutcomeNuisancePrior => DesignBased, unit "estimate.outcome_nuisance_prior";
            /// Pointwise coefficient-sandwich band of the frequentist additive-GAM response derivative.
            ResponseGamDerivative => StaticEffect, unit "estimate.response_gam_derivative";
            /// Point-only simplex or ridge-augmented synthetic control gap.
            SyntheticControlPoint => Temporal, unit "quasi.synthetic_control";
            /// Plug-in statistical transport estimate over a learned categorical table.
            StatisticalLearnedCategorical => Structural, unit "transport.statistical_learned_categorical";
            /// Plug-in statistical transport estimate over an empirical table.
            StatisticalPlugin => Structural, unit "transport.statistical_plugin";
            /// Bayesian-bootstrap posterior of a statistical transport estimate over the empirical support.
            StatisticalEmpiricalSupportPosterior => Structural, unit "transport.statistical_empirical_support_posterior";
            /// Dirichlet posterior of a statistical transport estimate over a state space.
            StatisticalStateSpacePosterior => Structural, unit "transport.statistical_state_space_posterior";
            /// Structure search re-run on every completed table of a multiple-imputation pass.
            GraphSelectionPerImputation => Discovery, unit "estimate.graph_selection_per_imputation";
            /// Publishes the composed interval of a joint-law propagation claim.
            JointLawComposedInterval => PropagationChain, unit "joint_law.composed_interval";
            /// Publishes the not-measured-coordinate check of a composed interval.
            JointLawComposedIntervalCheck => PropagationChain, unit "joint_law.composed_interval_check";
            /// Publishes the pooled interval of an evidence-ledger result.
            EvidenceLedgerPooledInterval => PropagationChain, unit "evidence_ledger.pooled_interval";
            /// Publishes the smoothed-rank count interval of a prepared event forecast.
            EventCountInterval => Temporal, unit "forecast.event_count_interval";
            /// Publishes the posterior mean of a local-quadratic dose response.
            QuadraticDoseBayesian => DesignBased, unit "estimate.quadratic_dose.bayesian";
            /// Publishes the posterior mean of a dose-grid functional.
            DoseGridFunctionalBayesian => DesignBased, unit "estimate.dose_grid_functional.bayesian";
            /// Publishes the posterior mean of a penalized-propensity score contrast.
            PenalizedPropensityAipwBayesian => DesignBased, unit "estimate.penalized_propensity_aipw.bayesian";
            /// Publishes the posterior mean of a clustered cross-fitted score contrast.
            ClusteredDmlAipwBayesian => DesignBased, unit "estimate.clustered_dml_aipw.bayesian";
            /// Publishes the posterior mean of a batch-retargeted score contrast.
            BatchRetargetCovarianceBayesian => DesignBased, unit "estimate.batch_retarget_covariance.bayesian";
            /// Publishes the posterior mean of a learned-continuous score table.
            LearnedContinuousTrialBayesian => Structural, unit "transport.learned_continuous_trial.bayesian";
            /// Publishes the posterior mean of each smoothed-dose grid point.
            SmoothedDoseResponseBayesian => Structural, unit "transport.smoothed_dose_response.bayesian";
            /// Publishes the posterior mean of a new-period refresh sample.
            NewPeriodRefreshBayesian => Temporal, unit "temporal.new_period_refresh.bayesian";
            /// Publishes the posterior mean of an effect-constancy contrast.
            EffectConstancyBayesian => Temporal, unit "temporal.effect_constancy.bayesian";
            /// Publishes the posterior mean of shared-scenario covariance entries.
            SharedScenarioCovarianceBayesian => Structural, unit "transport.shared_scenario_covariance.bayesian";
            /// Publishes the posterior mean of decision functional weights.
            DecisionFunctionalsBayesian => PropagationChain, unit "decision.functionals.bayesian";
            /// Publishes the posterior mean of functional-inverse weights.
            FunctionalInverseBayesian => PropagationChain, unit "decision.functional_inverse.bayesian";
            /// Publishes the posterior mean of finite-action-inverse weights.
            FiniteActionInverseBayesian => PropagationChain, unit "decision.finite_action_inverse.bayesian";
            /// Publishes the posterior mean of a binary-observation recovery table.
            BinaryObservationRecoveryBayesian => DesignBased, unit "recovery.binary_observation.bayesian";
            /// Publishes the posterior mean of a chain-observation recovery table.
            ChainObservationRecoveryBayesian => DesignBased, unit "recovery.chain_observation.bayesian";
            /// Publishes the posterior mean of multi-source limited-experiment weights.
            MultiSourceLimitedExperimentBayesian => Structural, unit "transport.multi_source_limited_experiment.bayesian";
            /// Publishes the posterior mean of two-step temporal weights.
            TwoStepTemporalBayesian => Structural, unit "transport.two_step_temporal.bayesian";
            /// Publishes the posterior mean of conditional-transport weights.
            AdmgConditionalBayesian => Structural, unit "transport.admg_conditional.bayesian";
            /// Publishes the posterior mean of an uncertain initial-state distribution.
            UncertainInitialStateBayesian => Temporal, unit "temporal.uncertain_initial_state.bayesian";
            /// Publishes the posterior mean of the marginal-structural-model effect.
            MarginalStructuralModelBayesian => DesignBased, unit "sensitivity.marginal_structural_model.bayesian";
            /// Publishes the posterior mean of joint treatment coefficients.
            VectorTreatmentBayesian => DesignBased, unit "estimate.vector_treatment.bayesian";
            /// Publishes the posterior mean of dummy-coded categorical coefficients.
            CategoricalTreatmentBayesian => DesignBased, unit "estimate.categorical_treatment.bayesian";
            /// Publishes the posterior mean of a population's mechanism coefficients.
            MechanismDiscrepancyBayesian => DesignBased, unit "sensitivity.mechanism_discrepancy.bayesian";
            /// Publishes the posterior mean of each latent class's treatment coefficient.
            LatentClassEffectsBayesian => DesignBased, unit "estimate.latent_class_effects.bayesian";
            /// Publishes the posterior mean of mediator and outcome coefficients.
            NonlinearMediationBayesian => Structural, unit "estimate.nonlinear_mediation.bayesian";
            /// Publishes the expected-score interval of a prepared predictive assessment.
            PredictiveScoreInterval => DesignBased, unit "predictive_assessment.score_interval";
            /// Publishes a proper score of a forecast law.
            PredictiveProperScores => DesignBased, unit "predictive_assessment.proper_scores";
            /// Publishes the variance of a mean score difference.
            PredictiveScoreDifferences => DesignBased, unit "predictive_assessment.score_differences";
            /// Publishes the calibration diagnostics of one predictive assessment.
            PredictiveCalibrationDiagnostics => DesignBased, unit "predictive_assessment.calibration_diagnostics";
            /// Publishes the distribution drift between two windows.
            PredictiveDistributionDrift => DesignBased, unit "predictive_assessment.distribution_drift";
            /// Publishes the outcome posterior of a smoothed dose-response transport.
            SmoothedDoseOutcomePosterior => DesignBased, unit "transport.smoothed_dose_response.outcome_posterior";
            /// Publishes the initial-state marginalized effect of a temporal panel.
            TemporalUncertainInitialState => Temporal, unit "temporal.uncertain_initial_state";
            /// Publishes a provider callback executed under the law-posterior protocol.
            ProviderCallbackLawPosteriorProtocol => PropagationChain, unit "provider_callback.law_posterior_protocol";
            /// Publishes a provider callback result reused under the replay policy.
            ProviderCallbackReplayPolicy => PropagationChain, unit "provider_callback.replay_policy";
            /// Publishes a provider callback executed for a declared consumer.
            ProviderCallbackConsumers => PropagationChain, unit "provider_callback.consumers";
            /// Publishes a provider callback result resumed from its portable artifact.
            ProviderCallbackPortableResult => PropagationChain, unit "provider_callback.portable_result";
            /// Publishes a selective recalculation with a receipt.
            RecalculationSelective => PropagationChain, unit "recalculation.selective";
            /// Publishes an adjusted-effect recalculation.
            RecalculationAdjusted => PropagationChain, unit "recalculation.adjusted";
            /// Publishes a Bayesian recalculation.
            RecalculationBayesian => PropagationChain, unit "recalculation.bayesian";
            /// Publishes the frozen-score artifact of a recalculation session.
            RecalculationFrozenScoresArtifact => PropagationChain, unit "recalculation.frozen_scores_artifact";
            /// Publishes a frozen-score cell recalculation.
            RecalculationFrozenScores => PropagationChain, unit "recalculation.frozen_scores";
            /// Publishes a design-specific recalculation.
            RecalculationDesignSpecific => PropagationChain, unit "recalculation.design_specific";
            /// Publishes a doubly-robust recalculation.
            RecalculationDoublyRobust => PropagationChain, unit "recalculation.doubly_robust";
            /// Publishes a temporal recalculation.
            RecalculationTemporal => PropagationChain, unit "recalculation.temporal";
            /// Publishes a static-response recalculation.
            RecalculationStaticResponse => PropagationChain, unit "recalculation.static_response";
            /// Publishes a composite recalculation.
            RecalculationComposite => PropagationChain, unit "recalculation.composite";
            /// A typed claim derived through a prepared scientific bridge, with its propagated uncertainty.
            ScientificBridgeClaim => PropagationChain, unit "scientific_bridge.typed_bridges";
            /// One joint law of separately estimated laws whose draws pair row for row.
            JointLawRowPairing => PropagationChain, unit "joint_law.ledger_overlap_and_row_pairing";
            /// One joint law of several cyclic evidence reports under a declared dependence.
            CyclicEvidenceJointLaw => PropagationChain, unit "cyclic.cyclic_family";
        }
    };
}

pub(crate) use program_families;

#[cfg(test)]
#[path = "program_families_tests.rs"]
mod tests;
