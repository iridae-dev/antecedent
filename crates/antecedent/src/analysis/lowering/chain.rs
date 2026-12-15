//! Propagation-chain lowering: every compiled chain carries a lowered program.
//!
//! A chain compiles through its own entry
//! (`compile_propagation_chain`), not through `Study::compile`, because it binds
//! no study: its sources are declared draws, intervals and points. It lowers to
//! the same six layers:
//!
//! 1. the chain's output as a typed functional keyed by the digest of the
//!    declared chain, so two chains lower to different programs;
//! 2. the dependence contract as the identification of overlap: which rows,
//!    clusters, models, priors, disturbances and periods each stage inherits and
//!    what every combining stage shares. Nothing is identified from
//!    observations;
//! 3. the statistical program from the law the output carries (a sampling law, a
//!    posterior, or an exact enclosure or point) and one model slot per stage;
//! 4. the evidence: one source per chain source, the stages in sequence, and the
//!    declared chain itself (the record identity the execution seals);
//! 5. one physical operator per stage and, for a combined decision, one scoring
//!    operator, with their output bytes admitted;
//! 6. the claim demand.
//!
//! Lowering computes no number and grants no support: a chain value is a labelled
//! point or uncalibrated spread, and an interval of a composed quantity stays
//! not constructed without a measured coverage record.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::propagation_chain::{
    ChainPlan, ChainRefusal, FIX_CHAIN_DECLARATION, LawMeaning, NodeRepresentation, StageKind,
};
use antecedent_contract::{ClaimKind, DataClassification};
use antecedent_core::{
    ByteEstimates, CanonicalWriter, LikelihoodModel, OrdinaryBayesianLikelihood, PhysicalEffect,
    PhysicalOperator, Prior, ScoreFrequentist, ScoreModel,
};
use antecedent_io::propagation_chain_record::{
    ChainDeferredTableWire, PROPAGATION_CHAIN_ASSUMPTION_VERSION,
    PROPAGATION_CHAIN_JOINT_LAW_VERSION, PROPAGATION_CHAIN_LAW_VERSION, PropagationChainDraftWire,
    PropagationChainRecordWire, chain_law_facets, propagation_chain_draft_identity,
    propagation_chain_identity,
};
use antecedent_stats::result_law::Basis;

use crate::planner::lowered::{
    CarrierDemand, ChainLoweredParts, ChainProgram, ClaimDemand, Composition, DecisionProgram,
    DesignShape, EvidenceDecisionProgram, EvidenceRole, EvidenceSourceRef, FunctionalKind,
    IdentificationLayer, LoweredProgram, NonGraphicalIdentification, PhysicalLayer, ProblemTarget,
    ScientificProblem, UncertaintyReading,
};
use crate::planner::statistical::{ModelRole, ModelSlot, Realization, StatisticalProgram};

/// Why a chain's design shape is not a quoted adjustment design.
const CHAIN_DESIGN_SHAPE: &str = "a propagation chain combines declared sources; it fits no \
                                  adjustment design";

const QUERY_TAG: &str = "antecedent.propagation_chain.lowered_query";
const SOURCE_TAG: &str = "antecedent.propagation_chain.lowered_source";
const DEFERRED_SOURCE_TAG: &str = "antecedent.propagation_chain.lowered_deferred_source.v1";

fn refuse(reason: impl std::fmt::Display) -> ChainRefusal {
    ChainRefusal::new(
        antecedent_core::reason_code!("invalid_argument"),
        antecedent_core::reason_details::propagation_chain::LOWERING,
        format!("propagation chain lowering: {reason}"),
        None,
        FIX_CHAIN_DECLARATION,
    )
}

/// The identity a sealed record of `draft` carries: the declaration, the draws, the
/// future-study draws and the changes, with the label the rule yields and no results.
///
/// # Errors
///
/// A stored name that is not one of the format's names.
pub(crate) fn declaration_identity(
    draft: &PropagationChainRecordWire,
    deferred: Option<&ChainDeferredTableWire>,
    plan: &ChainPlan,
) -> Result<String, ChainRefusal> {
    let mut declared = draft.clone();
    plan.label.clone_into(&mut declared.label);
    match deferred {
        // A draft whose family table is bound at execution has its own identity domain.
        Some(table) => propagation_chain_draft_identity(&PropagationChainDraftWire {
            record: declared,
            deferred: table.clone(),
        }),
        None => propagation_chain_identity(&declared),
    }
    .map_err(|error| error.to_refusal())
}

fn uncertainty(plan: &ChainPlan) -> UncertaintyReading {
    match plan.stage(&plan.output) {
        Some(output) => match (
            output.representation,
            output.meaning,
            output.meaning.and_then(|meaning| chain_law_facets(meaning).basis),
        ) {
            (
                NodeRepresentation::Enclosure,
                Some(LawMeaning::Sampling | LawMeaning::Posterior | LawMeaning::Predictive),
                _,
            ) => UncertaintyReading::AssumptionEnvelope,
            (NodeRepresentation::Enclosure, _, _) => UncertaintyReading::Envelope,
            (NodeRepresentation::Draws, _, Some(Basis::Posterior)) => UncertaintyReading::Posterior,
            (NodeRepresentation::Draws, _, Some(Basis::Predictive)) => {
                UncertaintyReading::Predictive
            }
            (NodeRepresentation::Draws, _, _) => UncertaintyReading::Sampling,
            _ => UncertaintyReading::None,
        },
        None => UncertaintyReading::None,
    }
}

fn source_digest(
    source: &antecedent_io::propagation_chain_record::ChainSourceWire,
    deferred: Option<&ChainDeferredTableWire>,
) -> [u8; 32] {
    // A slot of a deferred table has no draws yet: it is digested by its place in the table,
    // whose rows and seed are declared. A concrete source keeps its digest exactly.
    if let Some(table) = deferred
        && let Some(slot) = table.slots.iter().position(|id| *id == source.id)
    {
        let mut writer = CanonicalWriter::new(DEFERRED_SOURCE_TAG);
        writer
            .text(&source.id)
            .text(&source.representation)
            .text(&table.construction)
            .word(table.rows)
            .word(table.seed)
            .word(slot as u64);
        return writer.finish();
    }
    let mut writer = CanonicalWriter::new(SOURCE_TAG);
    writer.text(&source.id).text(&source.representation).word(source.values.len() as u64);
    for value in &source.values {
        writer.word(*value);
    }
    writer.finish()
}

/// The namespace of the names a chain gives its program, model families and plan. These are
/// program names, not refusal details.
const PROPAGATION_CHAIN_NAMESPACE: &str = "propagation_chain";

fn statistical_program(
    draft: &PropagationChainRecordWire,
    plan: &ChainPlan,
    uncertainty: UncertaintyReading,
) -> Result<StatisticalProgram, ChainRefusal> {
    let name = format!("{PROPAGATION_CHAIN_NAMESPACE}.{}", plan.reading.as_str());
    let realization = match uncertainty {
        UncertaintyReading::Sampling => {
            Realization::Frequentist(ScoreFrequentist::new(ScoreModel::new(name).map_err(refuse)?))
        }
        UncertaintyReading::Posterior => Realization::Bayesian(OrdinaryBayesianLikelihood::new(
            LikelihoodModel::new(name).map_err(refuse)?,
            Prior::new(format!("{PROPAGATION_CHAIN_NAMESPACE}.declared_posterior_sources"))
                .map_err(refuse)?,
        )),
        UncertaintyReading::Predictive => {
            Realization::DeclaredPredictive { evaluator: Arc::from(name) }
        }
        UncertaintyReading::MonteCarlo => {
            return Err(refuse("Monte Carlo decision draws require their own compiler route"));
        }
        UncertaintyReading::AssumptionEnvelope => {
            let draw_meaning = plan
                .stage(&plan.output)
                .and_then(|stage| stage.meaning)
                .ok_or_else(|| refuse("an assumption envelope needs a draw-law meaning"))?;
            Realization::DeclaredAssumptionEnvelope { evaluator: Arc::from(name), draw_meaning }
        }
        UncertaintyReading::Envelope | UncertaintyReading::Empirical | UncertaintyReading::None => {
            Realization::ExactPoint { evaluator: Arc::from(name) }
        }
    };
    let models: Vec<ModelSlot> = draft
        .stages
        .iter()
        .map(|stage| ModelSlot {
            role: if matches!(stage.kind.as_str(), "preposterior_update" | "predictive_mapping") {
                ModelRole::Outcome
            } else {
                ModelRole::Mechanism
            },
            family: Arc::from(format!("{PROPAGATION_CHAIN_NAMESPACE}.{}.{}", stage.kind, stage.id)),
            inputs: Arc::from(Vec::new()),
            output: None,
        })
        .collect();
    Ok(StatisticalProgram {
        identifier: None,
        estimator: None,
        realization,
        models: Arc::from(models),
        folds: None,
        resampling: None,
        posterior: None,
        design: DesignShape::not_design_based(CHAIN_DESIGN_SHAPE),
        operators: Arc::from(Vec::new()),
    })
}

fn operator(effect: PhysicalEffect, output: Option<u64>) -> Result<PhysicalOperator, ChainRefusal> {
    let mut builder = PhysicalOperator::declare(effect);
    if let Some(point) = effect.required_cancellation_point() {
        builder = builder.cancellation_point(point);
    }
    if let Some(bytes) = output {
        builder = builder.estimates(ByteEstimates::absent().with_output(bytes));
    }
    builder.build().map_err(refuse)
}

/// One read of the sources, then one operator per stage; the last chain stage
/// carries the table bytes. A combined decision adds its scoring operator.
fn physical_layer(
    draft: &PropagationChainRecordWire,
    deferred: Option<&ChainDeferredTableWire>,
    decision: Option<&DecisionProgram>,
) -> Result<PhysicalLayer, ChainRefusal> {
    let rows = draft
        .sources
        .iter()
        .map(|s| s.values.len() as u64)
        .chain(deferred.map(|table| table.rows))
        .max()
        .unwrap_or(1);
    let nodes = (draft.sources.len() + draft.stages.len()) as u64;
    let retained_joint_columns = draft.joint_outputs.len() as u64;
    let table_bytes = rows
        .saturating_mul(nodes.saturating_add(retained_joint_columns).saturating_add(1))
        .saturating_mul(8);
    let mut effects = vec![PhysicalEffect::Read];
    for stage in &draft.stages {
        effects.push(match StageKind::from_name(&stage.kind) {
            Some(StageKind::Transport) => PhysicalEffect::Transport,
            Some(StageKind::PreposteriorUpdate) => PhysicalEffect::Prior,
            _ => PhysicalEffect::Condition,
        });
    }
    let last = effects.len() - 1;
    let mut operators = effects
        .into_iter()
        .enumerate()
        .map(|(index, effect)| operator(effect, (index == last).then_some(table_bytes)))
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(decision) = decision {
        // Utility and chance-constraint scoring is a physical step of this
        // combined program. The law route may retain one utility column per
        // action and a weight column; the envelope route retains less.
        let decision_bytes = rows.saturating_mul(decision.actions() as u64 + 1).saturating_mul(8);
        operators.push(operator(PhysicalEffect::Condition, Some(decision_bytes))?);
    }
    Ok(PhysicalLayer {
        operators: Arc::from(operators),
        design: DesignShape::not_design_based(CHAIN_DESIGN_SHAPE),
    })
}

/// Lower a checked chain.
///
/// `draft` is the declared chain with no results, `plan` what the chain rule
/// decided for it. Nothing is evaluated.
///
/// # Errors
///
/// A name the format does not know, a model name the statistical vocabulary
/// refuses, or a physical operator that does not declare its cancellation point.
pub(crate) fn lower_chain(
    draft: Arc<PropagationChainRecordWire>,
    deferred: Option<ChainDeferredTableWire>,
    plan: ChainPlan,
) -> Result<LoweredProgram, ChainRefusal> {
    lower_chain_with_decision(draft, deferred, plan, None)
}

/// Lower a chain and an optional decision contract as one six-layer program.
/// The caller checks the decision's quantities and carrier before supplying it.
#[allow(clippy::too_many_lines, reason = "the steps read in order in one place")]
pub(crate) fn lower_chain_with_decision(
    draft: impl Into<Arc<PropagationChainRecordWire>>,
    deferred: Option<ChainDeferredTableWire>,
    plan: ChainPlan,
    declared_decision: Option<DecisionProgram>,
) -> Result<LoweredProgram, ChainRefusal> {
    let draft = draft.into();
    let identity = declaration_identity(&draft, deferred.as_ref(), &plan)?;
    let query = CanonicalWriter::digest_bytes(QUERY_TAG, identity.as_bytes());
    let uncertainty = uncertainty(&plan);
    if let Some(decision) = &declared_decision {
        let supported = matches!(
            (decision.carrier(), uncertainty),
            (CarrierDemand::ParameterPosterior, UncertaintyReading::Posterior)
                | (CarrierDemand::PredictiveLaw, UncertaintyReading::Predictive)
                | (CarrierDemand::IdentifiedSet, UncertaintyReading::AssumptionEnvelope)
        );
        if !supported {
            return Err(refuse(
                "the decision's law or identified-set carrier does not match the chain output reading",
            ));
        }
    }
    let reading = plan.reading.as_str();
    let scientific = ScientificProblem {
        runtime_query: None,
        identity_scope: crate::planner::lowered::ProgramIdentityScope::Semantic,
        target: ProblemTarget::QueryFunctional {
            kind: FunctionalKind::PropagatedChain,
            outcome: None,
            query,
        },
        plan_id: Arc::from(format!("{PROPAGATION_CHAIN_NAMESPACE}.{reading}")),
        data: DataClassification::Tabular,
        graph_class: "none",
        query_variables: Arc::from(Vec::new()),
        source_digest: None,
        support_coordinate: None,
        supported: false,
        support_status: None,
    };
    let identification = IdentificationLayer::NonGraphical(Arc::new(
        NonGraphicalIdentification::SharedEvidenceContract { contract: query },
    ));
    let statistical = statistical_program(&draft, &plan, uncertainty)?;
    let physical = physical_layer(&draft, deferred.as_ref(), declared_decision.as_ref())?;
    let sources: Vec<EvidenceSourceRef> = draft
        .sources
        .iter()
        .map(|source| EvidenceSourceRef {
            role: EvidenceRole::ChainSource,
            digest: Some(source_digest(source, deferred.as_ref())),
        })
        .collect();
    let stages = draft.stages.len();
    // Only the answer's own utility stage is a terminal decision: the generic
    // decision program reads the answer, not an unrelated intermediate stage.
    // Version 1 keeps its original lowered identity and stage-only verdict.
    let decision_reference = draft
        .stages
        .iter()
        .find(|stage| stage.id == draft.output)
        .and_then(|stage| stage.decision_reference);
    let decision = if let Some(declared) = declared_decision {
        Some(declared)
    } else if let Some(reference_bits) = decision_reference
        && matches!(
            draft.version,
            PROPAGATION_CHAIN_LAW_VERSION
                | PROPAGATION_CHAIN_ASSUMPTION_VERSION
                | PROPAGATION_CHAIN_JOINT_LAW_VERSION
        )
    {
        let reference = f64::from_bits(reference_bits);
        let assumption_envelope = draft.version == PROPAGATION_CHAIN_ASSUMPTION_VERSION;
        Some(DecisionProgram {
            // The utility stage already transforms every aligned row. Its
            // expected value is enough to compare with a fixed reference.
            carrier: if assumption_envelope {
                CarrierDemand::IdentifiedSet
            } else {
                CarrierDemand::Mean
            },
            utility: DecisionProgram::utility_form(Some(vec![(reference, 0.0), (0.0, 1.0)])),
            actions: 2,
            constraints: 0,
            chance_threshold: 0.0,
            utility_unit: draft.output_quantity.as_ref().and_then(|quantity| {
                (quantity.role == "utility").then(|| Arc::from(quantity.units.as_str()))
            }),
            contract_identity: Some(Arc::from(identity.as_str())),
            information_value: None,
            scenario_source: assumption_envelope.then(|| Arc::from(identity.as_str())),
        })
    } else {
        None
    };
    let evidence = EvidenceDecisionProgram {
        sources: Arc::from(sources),
        composition: Composition::Chained { stages },
        decision,
        planning: None,
        chain: Some(ChainProgram::new(draft, deferred, plan, identity)),
    };
    let claim = ClaimDemand {
        uncertainty,
        kind: Some(match uncertainty {
            UncertaintyReading::Envelope | UncertaintyReading::AssumptionEnvelope => {
                ClaimKind::Bounds
            }
            UncertaintyReading::Predictive => ClaimKind::Associational,
            _ => ClaimKind::Point,
        }),
    };
    Ok(ChainLoweredParts {
        reading,
        scientific,
        identification,
        statistical,
        evidence,
        physical,
        claim,
    }
    .finish())
}

// What each capability route this family lowers states. A capability unit's claim is composed
// from the statements of the routes that run under it.

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveLiveWeighting,
    states: "From an epsilon-greedy trial with interim looks, what is an arm's mean or the \
        contrast of two arms, estimated so that the adaptive assignment does not bias it? \
        Estimand: Arm mean or two-arm contrast of expected outcomes. Graph: Not applicable; the \
        contrast is causal where assignment given history is the identifying assumption, which \
        the retained probabilities encode. Scope: One population; units enrolled sequentially; \
        one outcome per unit. Hadad, Hirshberg, Zhan, Wager and Athey (2021): augmented \
        inverse-probability scores Gamma_i(a) = m_i(a) + 1[A_i = a](Y_i - m_i(a))/e_i(a) with a \
        predictable outcome model m_i and predictable weights h_i make sum_i h_i (Gamma_i - mu) a \
        martingale, so the weighted mean has no adaptivity bias and a martingale central limit \
        theorem under stabilizing weights; the plug-in variance sum h_i^2 (Gamma_i - mu_hat)^2 / \
        (sum h_i)^2 is its estimate. The martingale property is checked here by exact enumeration \
        of an adaptive policy. NOT inherited: the central limit theorem for two-arm contrasts \
        with the variance-stabilizing weight chosen here (the paper treats arm values), nor \
        coverage of any interval; estimand arms must have probability at least the declared floor \
        at every unit or the route refuses (no clipping). Publishes a point only; nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveLiveConfidenceSequence,
    states: "For bounded outcomes under adaptive assignment and data-dependent stopping, what \
        time-uniform confidence sequence does each arm's mean have? Estimand: Arm means and their \
        contrast. Graph: Not applicable. Scope: One population; outcomes bounded in [0, 1]. \
        Robbins (1970) and Howard, Ramdas, McAuliffe and Sekhon (2021): for observations bounded \
        in [0, 1] (sub-Gaussian with variance proxy 1/4 by Hoeffding's lemma), the normal mixture \
        of exp(lambda S_m - lambda^2 m/8) is a nonnegative supermartingale started at one, so by \
        Ville's inequality, with probability at least 1 - alpha, simultaneously for every sample \
        size, |S_m| < sqrt((m + n0) ln((m + n0)/(n0 alpha^2))) / 2. A contrast is bounded by a \
        union bound over two arms at alpha/2. The premise is that the observations of an arm in \
        pull order are independent with a common mean (stack of rewards) and that delays do not \
        depend on outcomes. NOT inherited: a measured coverage of the sequence under the adaptive \
        procedure; the running intersection is empty exactly when the premise fails, and that is \
        refused. Publishes a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveLiveBayesianPosterior,
    states: "After a Thompson-sampling trial with interim looks, what is each arm's posterior and \
        which arm is best, valid despite the adaptive assignment? Estimand: Posterior of each \
        arm's success probability, posterior probability that each arm is best, posterior \
        expected loss of choosing each arm. Graph: Not applicable; the arm means are causal \
        contrasts only where the randomization is the identifying assumption. Scope: One \
        population; Bernoulli outcomes in {0, 1}; uniform or any Beta prior with shapes at least \
        one. Conjugacy of the Beta-Bernoulli model: with a Beta(a, b) prior and s successes and f \
        failures observed on an arm, the posterior is Beta(a + s, b + f). Under any assignment \
        rule that depends only on the observed history and on randomization independent of the \
        unobserved outcomes and parameters, the assignment probabilities factor out of the \
        likelihood (likelihood principle), so the posterior is the same as under fixed assignment \
        with the same counts; the posterior mean and the posterior probability of superiority are \
        martingales of the prior predictive, checked here by exact enumeration of a Thompson \
        tree. The probability that an arm is best is the integral of its density times the \
        product of the other arms' distribution functions, evaluated by composite Gauss-Legendre \
        quadrature against the continued-fraction incomplete beta function. NOT inherited: any \
        frequentist coverage of a credible interval or error rate of a decision under adaptive \
        sampling and stopping; the premise (ignorable assignment, ignorable delay, history-only \
        stopping) is stated and the route is closed outside it. Publishes a point only; nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveLiveStopping,
    states: "At an interim look of a Thompson-sampling trial, does the declared posterior \
        expected-loss rule say stop, and which arm would be chosen? Estimand: Stop-or-continue \
        indicator, best arm and its expected loss. Graph: Not applicable. Scope: As \
        adaptive_inference.bayesian_posterior. Bayes decision rule on the exact posterior: the \
        expected loss of choosing arm k is E[max_j theta_j] - E[theta_k] with E[max_j theta_j] = \
        integral of (1 - prod_j F_j(t)) dt over [0, 1]; the rule stops when the best arm's \
        expected loss falls below the declared threshold. The decision is a deterministic \
        function of the retained history. NOT inherited: any probability of a wrong stop, error \
        rate or regret guarantee; the reliability of the sampled or adaptively selected decision \
        is a separate claim and is not supported. Publishes a point only; nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveLiveGroupSequential,
    states: "For a randomized trial with fixed allocation and pre-specified interim looks, what \
        efficacy boundaries spend the declared alpha, and did the observed statistic cross one? \
        Estimand: Efficacy boundary crossing at each look. Graph: Not applicable. Scope: One \
        population; fixed 1:1 or fixed-probability randomization; one outcome per unit. Armitage, \
        McPherson and Rowe (1969), Lan and DeMets (1983), Jennison and Turnbull (2000): with \
        independent increments the interim standardized statistics are jointly normal with \
        covariance sqrt(t_j/t_k); the boundary at look k solves P(first crossing at k) = \
        alpha*(t_k) - alpha*(t_{k-1}) by recursive numerical integration, for \
        O'Brien-Fleming-type and Pocock-type spending functions and one-sided or two-sided \
        symmetric boundaries. Realized information fractions spend alpha by realized information. \
        NOT inherited: any property under adaptive assignment (independent increments fail), \
        non-binding futility, bias-adjusted estimates or stagewise confidence intervals after \
        stopping (not supported; the repeated confidence interval is a separate measured route), \
        or conditional power. Publishes an interval; nothing beyond the estimand and scope is \
        claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveParticipantProcedure,
    states: "What is the posterior, the decision and the time-uniform frequentist reading at each \
        look of an adaptive experiment whose participants give several binary responses, under \
        historical informative priors, Thompson allocation with a minimum exploration \
        probability, and expected-loss, futility and recruitment-cap decisions, and does a \
        retained history replay under the declared procedure? Estimand: The posterior of each arm \
        mean, the decision of each look, and the simultaneous bounds on each arm mean and on its \
        difference from the control. Graph: Not applicable: a property of the declared collection \
        procedure and the retained history. Scope: The experiment's participants, each with 2 to \
        32 binary responses (3 or 6 in the delivered configurations) and a declared \
        intra-participant correlation; 2 to 4 arms with arm 0 the control; at most 65535 \
        participants, 64 looks and a follow-up delay of at most 32 looks; at most 16 historical \
        sources of at most 100000 trials per arm. Participant counts are beta-binomial with a \
        declared intra-participant correlation rho; the arm mean has a Beta prior resolved from a \
        declared initial prior and historical sources by the power prior with fixed discounts \
        (alpha = alpha0 + sum a0 s, beta = beta0 + sum a0 (n - s); effective sample size alpha + \
        beta). After completed participants with S successes among M = m n responses the \
        posterior is Beta(alpha0 + S / D, beta0 + (M - S) / D), D = 1 + (m - 1) rho: exact at rho \
        = 0 and a conservative design-effect approximation to the beta-binomial posterior \
        otherwise, a function of the completed counts only. Allocation is the probability each \
        arm is best, clamped from below at a declared floor and renormalized until no entry is \
        under it. At each look the declared decisions are taken in order (expected loss, \
        futility, recruitment cap). The frequentist reading is the variance-adaptive predictable \
        plug-in empirical Bernstein confidence sequence (Waudby-Smith and Ramdas 2024) of each \
        arm's participant success proportions at alpha / K, built from that arm's own completions \
        in order (a procedure retained under the earlier normal-mixture Hoeffding sequence at \
        alpha / (2 (K - 1)) replays under it); all K arm sequences cover at once, so every \
        contrast and the comparison of the data-selected best treatment with the control are \
        covered at once. Borrowing is part of the declaration identity and is frozen before \
        recruitment; a retained history replays when its allocation probabilities are the \
        declared policy's and its looks are the declared decisions'. The posterior and the \
        confidence sequence are separate claims. The posterior is the exact participant-aware \
        beta-binomial posterior, evaluated by two-dimensional quadrature with the correlation \
        declared or integrated jointly under a declared prior, with its quadrature error read \
        from the best-probability identity; the confidence sequences are a finite-time theorem \
        under the independence of participants' proportions, not a measured coverage of the whole \
        procedure. simulate_participant_procedure is the whole-procedure entry point a \
        calibration design calls.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveAnytimeExclusion,
    states: "Do time-uniform confidence-sequence bounds at the data-dependent stopping time of a \
        declared adaptive procedure exclude the truth with probability at most alpha, and what is \
        that probability exactly? Estimand: Per-cell simultaneous bounds at the stopping time and \
        the exact probability that they exclude a hypothesized truth. Graph: Not applicable: the \
        result is a property of the declared collection procedure (assignment rule, enrolment \
        schedule, outcome delay and loss, exposure failure, stopping rule, final selection) under \
        a hypothesized truth or a prior predictive. Scope: The experiment's own units; Bernoulli \
        outcomes, at most 4 arms, 4 discrete contexts with known probabilities, 8 cells, 24 \
        looks, 65535 units (counts are 16-bit) and a lag of at most 4 looks; a procedure beyond \
        the exact-law state and work bounds is simulated under a work and memory budget. For \
        Bernoulli arms the mixture-Hoeffding confidence sequence of Howard, Ramdas, McAuliffe and \
        Sekhon (2021) gives bounds valid simultaneously over time, hence at any stopping time, so \
        the bounds at a stopping time exclude the cell mean with probability at most alpha \
        divided by the number of cells. The exact probability that the terminal bounds exclude a \
        hypothesized truth is computed by the whole-procedure law, so the bound is checked at a \
        declared truth rather than assumed; the premise (one context, outcome-independent loss) \
        is checked and refused otherwise. This is a check of a declared procedure at a declared \
        truth, not a coverage record. Publishes a point only; nothing beyond the estimand and \
        scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveBayesianMartingaleGap,
    states: "Does a declared Beta prior's posterior mean stay a martingale of the whole adaptive \
        procedure, and by how much does it fail when delay or loss depends on outcome values? \
        Estimand: The expected terminal posterior mean minus the prior mean for each cell, and \
        the Beta posteriors and probability each arm is best at observed terminal counts. Graph: \
        Not applicable: the result is a property of the declared collection procedure (assignment \
        rule, enrolment schedule, outcome delay and loss, exposure failure, stopping rule, final \
        selection) under a hypothesized truth or a prior predictive. Scope: The experiment's own \
        units; Bernoulli outcomes, at most 4 arms, 4 discrete contexts with known probabilities, \
        8 cells, 24 looks, 65535 units (counts are 16-bit) and a lag of at most 4 looks; a \
        procedure beyond the exact-law state and work bounds is simulated under a work and memory \
        budget. When the assignment policy and stopping rule depend only on observed history and \
        loss of outcomes does not depend on their values, the likelihood principle makes the \
        data-collection process ignorable and the posterior mean of each arm is a martingale: \
        E[terminal posterior mean] equals the prior mean (Gelman et al., Bayesian Data Analysis, \
        ignorable stopping and missing data). The expectation is computed exactly under the prior \
        predictive of the whole procedure (Polya urn per cell, lost outcomes still updating the \
        truth), so a nonzero gap is a witness of a failed premise. Outcome-dependent delay or \
        loss is refused as a premise, since the observed counts alone are then not the \
        likelihood. The gap and the closed-form Beta report are exact conditional diagnostics, \
        not a coverage statement.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveDecisionReport,
    states: "What are the stopping-time law, expected sample size, decision law, probability of a \
        wrong decision and expected regret of a declared expected-loss stopping procedure under a \
        hypothesized truth? Estimand: The stopping-time law, expected enrolled units, decision \
        law, wrong-decision probability and expected regret. Graph: Not applicable: the result is \
        a property of the declared collection procedure (assignment rule, enrolment schedule, \
        outcome delay and loss, exposure failure, stopping rule, final selection) under a \
        hypothesized truth or a prior predictive. Scope: The experiment's own units; Bernoulli \
        outcomes, at most 4 arms, 4 discrete contexts with known probabilities, 8 cells, 24 \
        looks, 65535 units (counts are 16-bit) and a lag of at most 4 looks; a procedure beyond \
        the exact-law state and work bounds is simulated under a work and memory budget. Under \
        the declared procedure and a hypothesized truth the exact law of the terminal state gives \
        the distribution of the stopping look, the expected number of units enrolled, the \
        probability of deciding each arm, the probability that the decided arm is not the better \
        arm under the truth and the expected regret (the truth difference weighted by the \
        wrong-decision probability). The rule must be an expected-loss rule: a fixed-sample \
        design is not a decision-theoretic procedure and is refused. All values are exact \
        conditional arithmetic of the declared model; no coverage is claimed. Publishes a point \
        only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveProcedureLaw,
    states: "What is the exact law of the terminal state of a fully declared adaptive procedure \
        under a hypothesized truth or a Beta prior predictive? Estimand: The exact probability of \
        each terminal atom of the declared procedure and the estimator laws derived from it, with \
        the undefined mass. Graph: Not applicable: the result is a property of the declared \
        collection procedure (assignment rule, enrolment schedule, outcome delay and loss, \
        exposure failure, stopping rule, final selection) under a hypothesized truth or a prior \
        predictive. Scope: The experiment's own units; Bernoulli outcomes. Arms, contexts, cells, \
        looks and outcome lag are quoted against the execution rather than refused at a fixed \
        count. Unit counts are 16-bit (at most 65535). A procedure beyond the exact-law state and \
        work bounds is simulated under a work and memory budget. The procedure is a finite-state \
        Markov process over the observed state (counts per cell, pending outcomes, look index, \
        stopped flag): at each look the assignment rule is re-evaluated from observed counts \
        only, units are assigned, outcomes arrive after the declared lag subject to \
        value-dependent retention, exposure failures replace the assigned arm, and the stopping \
        rule is checked. Dynamic programming over the observed state computes the exact \
        probability of every terminal atom under a fixed Bernoulli truth or, with a Beta prior, \
        under the Polya urn prior predictive of each cell. Stopping time, delay, loss, exposure \
        failure and policy selection are inside the computation, and every element must be \
        declared: a missing or inconsistent element is refused with its own detail. The law is \
        exact conditional arithmetic on the declared model and supplies no interval or \
        calibration support. enumerate_law is bounded by MAX_LAW_STATES and MAX_LAW_WORK and \
        refuses with a limit beyond them.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveOrderedPValue,
    states: "What are the stagewise-ordered tail probabilities of the observed terminal state of \
        a fixed-randomization sequential procedure under the exact whole-procedure law, and the \
        normal-model stagewise median-unbiased inference of a stopped statistic? Estimand: \
        Stagewise-ordered p-values at the observed terminal state and the normal-model stagewise \
        median-unbiased estimate and limits. Graph: Not applicable: the result is a property of \
        the declared collection procedure (assignment rule, enrolment schedule, outcome delay and \
        loss, exposure failure, stopping rule, final selection) under a hypothesized truth or a \
        prior predictive. Scope: The experiment's own units; Bernoulli outcomes, at most 4 arms, \
        4 discrete contexts with known probabilities, 8 cells, 24 looks, 65535 units (counts are \
        16-bit) and a lag of at most 4 looks; a procedure beyond the exact-law state and work \
        bounds is simulated under a work and memory budget. For a fixed-randomization design the \
        exact law of the terminal state gives each terminal state's tail probability under a \
        stagewise ordering (stops favouring the plus arm ranked highest, earlier higher; non-stop \
        terminal states by the estimate; stops favouring the minus arm lowest) following Tsiatis, \
        Rosner and Mehta (1984). The ordered p-value is the sum of the law over states ranked at \
        least as extreme as the observed one; undefined estimates count in both tails \
        (conservative). Inverting the test over a declared contrast grid with a nuisance baseline \
        grid gives a confidence set at the grid (inversion_interval). The normal-model stagewise \
        p-value, median-unbiased estimate and limits for the stopped statistic follow Lan and \
        DeMets spending. Adaptive assignment is refused for the group-sequential paradigm, and \
        fixed-sample designs refuse data-dependent stopping. Publishes a point only; nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveRepeatedMeasures,
    states: "What is the law and the derived uncertainty of a contrast estimated from repeated or \
        clustered Gaussian measurements of units under a declared adaptive or fixed assignment, \
        with the within-unit dependence declared? Estimand: The exact (fixed allocation) or \
        simulated law of the contrast of arm means of unit summaries, with the design effect. \
        Graph: Not applicable: a property of the declared collection procedure and within-unit \
        dependence structure. Scope: The experiment's units, each with m in [2, 32] measurements; \
        Gaussian outcomes; fixed or epsilon-greedy unit-level assignment, no interim analysis and \
        no stopping. Within-unit dependence is declared (compound symmetry, AR(1), or a unit \
        random effect) and never defaulted. The unit summary variance is sigma^2 w'Rw, the design \
        effect is m Var / sigma^2 (1 + (m - 1) rho under compound symmetry and for random-effect \
        clusters), and the AR(1) generalized least squares weights have variance sigma^2 (1 + \
        rho) / D. For a fixed two-arm allocation the exact contrast law is the binomial mixture \
        of normals over arm counts, counting only revealed units. An adaptive (epsilon-greedy \
        over unit summaries) procedure has no closed form and is simulated under a declared seed \
        with replicate streams keyed by (seed, replicate); exact forms and Monte Carlo error are \
        reported separately. Fixed-sample analysis after adaptive assignment, independence \
        assumed for dependent measurements and any paradigm other than fixed sample and adaptive \
        weighting are refused; a guarantee is never paired across cells. Monte Carlo error is \
        reported separately from the exact forms; no coverage is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveWeightingSimulation,
    states: "What is the sampling law of an adaptively weighted contrast estimate under the \
        stopping time, delay, loss and policy selection of a declared procedure, by \
        whole-procedure simulation? Estimand: The empirical sampling law (mean, bias, standard \
        deviation, Monte Carlo standard error) of the adaptively weighted contrast under the \
        declared procedure and a hypothesized truth. Graph: Not applicable: the result is a \
        property of the declared collection procedure (assignment rule, enrolment schedule, \
        outcome delay and loss, exposure failure, stopping rule, final selection) under a \
        hypothesized truth or a prior predictive. Scope: The experiment's own units; Bernoulli \
        outcomes, at most 4 arms, 4 discrete contexts with known probabilities, 8 cells, 24 \
        looks, 65535 units (counts are 16-bit) and a lag of at most 4 looks; a procedure beyond \
        the exact-law state and work bounds is simulated under a work and memory budget. The \
        AIPW-style adaptively weighted estimate of Hadad, Hirshberg, Zhan, Wager and Athey (2021) \
        is computed on every replicate of the declared procedure (assignment rule, stopping time, \
        delay, loss, selection) with streams keyed by seed and replicate index; the empirical law \
        of the estimator and its Monte Carlo error are reported. The plug-in variance is a \
        diagnostic and no coverage statement is made. Deterministic assignment (UCB) has no \
        weighted estimate (positivity), and outcome-dependent loss is refused because the scores \
        are then not martingale differences. Monte Carlo with reported error; a measured Wald \
        containment is not a coverage claim.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptiveLiveRepeatedMeasuresWeighting,
    states: "From an adaptive trial of subjects each measured repeatedly, what is the contrast of \
        arm means with the subject, not the measurement, as the unit? Estimand: Contrast of \
        subject-level mean outcomes (or measurement-weighted means). Graph: Not applicable. \
        Scope: Subjects enrolled sequentially, each with its measurements; assignment per \
        subject. Subject-level reduction: with assignment made per subject and each subject's \
        measurements reduced to its mean (or weighted by its measurement count), the subject is \
        the unit of the martingale of propagation_chain.adaptive_live_weighting, so arbitrary \
        within-subject dependence is absorbed in the subject-level score and no independence \
        between measurements is assumed. NOT inherited: any result for hierarchical clustered \
        assignment (assignment by cluster with member outcomes), which is a separate cell; any \
        coverage; subjects with missing measurements enter only when their planned measurements \
        are observed. Publishes a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ChoiceHierarchicalPosterior,
    states: "What is the population posterior from repeated respondent choices? Estimand: \
        Posterior population shares, probabilities of best, expected loss and heterogeneity \
        summaries. Graph: Not applicable. Scope: Repeated categorical choices per respondent. \
        Integrate the hierarchical Dirichlet-multinomial model using the responder count vectors \
        and declared population prior. Publishes a point only; nothing beyond the estimand and \
        scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ChoiceHierarchicalStopping,
    states: "Does the declared loss rule stop the repeated-choice study? Estimand: Best option, \
        posterior probability of best, expected loss and stop indicator. No stopping reliability \
        claim. Graph: Not applicable. Scope: Repeated categorical choices per respondent. Apply \
        the contract's expected-loss rule to the hierarchical posterior. Publishes a point only; \
        nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ChoiceHierarchicalStudyRanking,
    states: "Estimand: Hierarchical study EVSI and net value. Graph: The graph and outcome domain \
        declared by the validated request. Scope: Conditional on the population and \
        interpretation declared by the input. Value a new independent respondent while preserving \
        dependence between their repeated choices. Posterior integration is conditional on the \
        retained counts and the supplied hierarchy.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ChoiceOperatingCharacteristics,
    states: "Estimand: Exact enumerated selection, stopping and enrollment probabilities under \
        the supplied kernel. Graph: The graph and outcome domain declared by the validated \
        request. Scope: Conditional on the population and interpretation declared by the input. A \
        retained categorical-choice contract fixes the looks and the rule; the distribution is \
        conditional on the supplied kernel.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ChoicePooledPosterior,
    states: "What is the pooled posterior after the declared look? Estimand: Pooled Dirichlet \
        parameters and posterior summaries, including prior diagnostics. Graph: Not applicable. \
        Scope: One categorical choice per respondent. Update the Dirichlet prior qualified \
        against retained sources with observed category counts. Publishes a point only; nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ChoicePooledStopping,
    states: "Does the declared loss rule stop the pooled-choice study? Estimand: Best option, \
        posterior probability of best, expected loss and stop indicator. No stopping reliability \
        claim. Graph: Not applicable. Scope: One categorical choice per respondent. Evaluate the \
        declared posterior loss rule under the qualified pooled Dirichlet posterior; conflicting \
        retained sources refuse a decision. Publishes a point only; nothing beyond the estimand \
        and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ChoicePooledStudyRanking,
    states: "Estimand: Pooled study EVSI and net value. Graph: The graph and outcome domain \
        declared by the validated request. Scope: Conditional on the population and \
        interpretation declared by the input. Rank prospective categorical studies using the \
        posterior retained at the exact declared look and a pooled Dirichlet predictive law.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::SupportedInputDecision,
    states: "Can a decision input carry its support, trust, calibration and capabilities from \
        evidence only, can each action be judged on its own coordinates, and can sources be \
        combined only under a declared operation that refuses shared or unknown dependence? \
        Estimand: decision input trust, per-action support and composition dependence boundary. \
        Graph: Only an independently identified fixed-graph or declared structural-scenario \
        contract; this composition cell does not identify a graph. Scope: Population, regime, \
        horizon, conditioning, coordinate support and source and target snapshot identities \
        remain separately bound; support labels are caller-supplied coordinates of the \
        quantities, not verified. Acceptance boundary: a DecisionInput wraps a mean grid, an \
        aligned joint law or a scalar claim with its provenance and a per-coordinate support map, \
        and its trust comes only from evidence: an artifact labelled native or exact is stored as \
        unverified unless a matching native execution record or an exact-request verification \
        receipt is supplied, and a contract that requires native or verified inputs refuses the \
        label. Hand anchors: four equally weighted joint draws x0 = [1, 2, 3, 2] (mean 2) and x1 \
        = [4, 0, 2, 6] (mean 3) with identity utilities give E[U(wait)] = 2, E[U(treat)] = 3, \
        E[max] = (4 + 2 + 3 + 6)/4 = 3.75 and EVPI = 0.75; a mean source with E[Y|do(a=0)] = 1 \
        and E[Y|do(a=1)] = 3 under the affine utility 2x - 1 gives wait = 1 and treat = 5, and \
        cannot answer a probability, a quantile or a nonlinear utility. An action that reads a \
        missing or too weakly supported coordinate is marked unsupported or unevaluated with a \
        reason while the supported actions are still compared (one missing coordinate beside a \
        supported action; all actions unsupported is a state, not an error). Independent pooling \
        and paired draws are refused when two inputs share data, a prior or a fitted model, when \
        dependence is unknown or undeclared (a pair with no declared relation is unknown), or \
        when two inputs declared independent carry one snapshot identity, unless a covariance or \
        joint-law route names one of the pair as an aligned joint law. Pooling, borrowing, \
        transport and evidence reuse are separate declared operations and an undeclared operation \
        refuses. Conflicting structural atoms are averaged only when every atom carries a \
        declared probability (finite, non-negative, summing to at most one, missing mass \
        retained). This record grants no causal, interval or probability support. Claim policy: \
        this record computes point decision values from supplied laws and means and checks \
        declarations. Every standard error, interval or diagnostic a source carries stays \
        labelled calibration 'not_measured' (or 'point_only').",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AssessedBridgePosteriorNodeDecisionBundleRecomputation,
    states: "Can a composed decision be exported as one portable bundle of typed nodes and \
        Merkle-bound edges that an independent consumer verifies node by node, labels point-only \
        or joint-draw from ancestor facts, and never claims to have replayed a referenced \
        provider or study? Estimand: verification and labelled consumption of a composed decision \
        bundle. Graph: No graph is identified. The bundle's own graph is the dependency graph of \
        its nodes; the causal contract or program a node carries is verified only to the extent \
        its own artifact consumer verifies it, and a bundle never claims that a serialized result \
        recreates an executable study. Scope: Quantity coordinates, populations, regimes, \
        horizons, snapshots and exact provider requests stay separately bound per node as \
        published facts; a mismatch across an edge fails the dependent node and nothing is \
        converted or reinterpreted. Acceptance boundary: a bundle is a typed directed acyclic \
        graph of nodes (fifteen kinds) and dependency edges; each edge carries the Merkle digest \
        of its upstream node, so a changed upstream identity changes the digest of every \
        dependent node and of the bundle, while declaration order of nodes and edges does not \
        change the identity. Hand-enumerated decision over four equally likely joint draws: risky \
        = E[p * q] = (4 + 0 + 4 + 0) / 4 = 2 and safe = max(3, 0) = 3, so the consumer reports \
        expected utilities 2 and 3 read from verified artifacts and labels the result joint_draw. \
        An external mean claim (declared mean 4.25) supports only a point-only attested decision: \
        the result is labelled point_only_attested, its declared mean is shown for inspection but \
        is not a verified value, and a decision that needs an aligned joint law over a mean-only \
        claim fails unsupported_law. An embedded node is verified by its registered per-kind \
        verifier through the artifact's own consumer; a node with no verifier fails \
        unknown_node_kind. A reference node needs a supplied provider or data source: without one \
        it is reference_unresolved, with a matching one it is verified only as 'matched a \
        supplied source' and is never replayed, and a provider that answered another request \
        fails provider_request_changed. A tampered quantity, swapped evidence or a graph or \
        snapshot mismatch fails the dependent node at its named stage even after resealing the \
        inner artifact, resealed container edits are refused at their stage, and a consumer that \
        retained the bundle identity refuses any other. This record grants no causal, interval, \
        coverage or probability support. Claim policy: the bundle certifies decoding, identities \
        and bindings only. Every point value or diagnostic read from an embedded artifact keeps \
        that artifact's own status, with calibration 'not_measured' where it declares so; the \
        bundle adds no interval and no coverage claim.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ChainDecision,
    states: "Estimand: Model-conditional action utilities and selected decision. Graph: The graph \
        and outcome domain declared by the validated request. Scope: Conditional on the \
        population and interpretation declared by the input. Evaluate the exact declared action \
        coordinates against aligned draws of the admitted chain. The law and decision share a \
        retained compiled identity.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ChainRobustDecision,
    states: "Estimand: Assumption-conditional utility enclosures and dominance decision. Graph: \
        The graph and outcome domain declared by the validated request. Scope: Conditional on the \
        population and interpretation declared by the input. Propagate each admitted chain row's \
        assumption enclosure through interval arithmetic before comparing action utility and \
        constraint bounds.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CheckedStudyClaimComposition,
    states: "What contrast or aggregate can these independently trusted prepared-study point \
        claims establish? Estimand: Finite point contrast or aggregate across the declared \
        worlds. Graph: Prepared point claims for verified finite worlds and linear contrasts. \
        Scope: One declared observation, data snapshot, compatible outcome units, and common \
        assumptions across parents. When exact target coefficients agree with the verified parent \
        targets, their finite linear combination is the declared contrast or aggregate \
        conditional on the caller-trusted claims.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::FlagshipMixed,
    states: "What decision follows from the declared dependence and mixed-module policy for the \
        flagship fixture? Estimand: Mixed decision mean, variance, and affine expected utilities \
        under the fixture's declared dependence. Graph: Fixed flagship bounded workflow with \
        declared dependence. Scope: Fixed cluster-assignment trial, binary two-step temporal \
        histories, and Gaussian cost-model fixture. The joint mean is the affine combination of \
        fitted moments. Its variance is the covariance quadratic form of the declared dependence, \
        including the shared-parameter policy's Gaussian posterior correlation.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::FlagshipPeriodUpdate,
    states: "What does temporal refitting change when the flagship period still contains its \
        histories? Estimand: Updated affine decision and temporal mechanism refit/reuse counts. \
        Graph: Fixed flagship bounded workflow with declared dependence. Scope: Retained flagship \
        inputs with a replacement period containing all 24 time-aligned histories. Refit the \
        temporal mechanisms on the contained histories and reuse identification, the cluster \
        trial and the retained cost posterior.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::FlagshipPriorUpdate,
    states: "How does the flagship decision change when the cost prior scale is replaced? \
        Estimand: Updated affine decision and native posterior refit/reuse counts. Graph: Fixed \
        flagship bounded workflow with declared dependence. Scope: Retained flagship inputs with \
        a finite positive replacement cost prior scale. Refit the cost posterior for the new \
        scale, reuse cost identification and both other fits, and recompute the decision under \
        the existing dependence.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::FlagshipUtilityUpdate,
    states: "How does a new benefit change the flagship decision and which inputs does it reuse? \
        Estimand: Updated affine decision moments and per-stage utility replay counts. Graph: \
        Fixed flagship bounded workflow with declared dependence. Scope: Retained flagship inputs \
        under independent dependence with finite declared benefit. Replacing the benefit in the \
        weighted sum reuses the retained fits and changes the mean and variance with the new \
        coefficient.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::LoadedJointMoments,
    states: "Can Rust and Python composition parity be consumed under a checked semantic \
        contract? Estimand: Rust and Python composition parity. Graph: Only an independently \
        identified fixed-graph or declared structural-scenario contract; this composition cell \
        does not identify a graph. Scope: Population, regime, horizon, conditioning, coordinate \
        support and source/target snapshot identities remain separately bound. Frozen acceptance \
        boundary: Both surfaces report means (1/2,1), covariance 1/2, identical \
        quantity/trust/support identities and the same refusal details. A changed semantic ID or \
        wrong distribution meaning refuses on both language surfaces. This record alone grants no \
        causal or interval support. Publishes no inferential quantity; nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CompositionMultiSource,
    states: "Can one decision over a three-action program be answered from a native response \
        claim and two external studies, with each action's support reported, shared data and \
        overlapping evidence refused as independent, a design ranked, the whole composed into one \
        portable bundle, and every mutation of a binding fact either refused or recalculated only \
        where it matters? Estimand: composed multi-source decision over a dose-indexed program \
        with hand-derived expected utilities, value of information and bundle labels. Graph: \
        Graph x -> a, x -> y, a -> y with program y under do(a) over a three-dose grid. The \
        acceptance identifies nothing itself: the program binding, the native claim and the \
        external bindings each carry their own graph facts, and a changed graph or premise is \
        refused at the program binding. Scope: One target population and one dose grid {0, 1, 2}; \
        each source keeps its own quantity coordinates, snapshot and provider facts, and a \
        mismatch is refused, never converted. A dose a source does not support is reported as \
        unsupported with its reason and is not extrapolated. Acceptance composition, not a new \
        algorithm. Story: graph x -> a, x -> y, a -> y; program y under do(a) for a in {0, 1, 2}; \
        native claim N (response means 2, 4, 6; dose 2 unsupported), external E1 attested means \
        (1, 3, 5.5), external E2 bound means (2, 3.5, 5) and a joint law of two equally weighted \
        rows (2, 6, 3, theta=0.25) and (2, 1, 7, theta=0.75); actions wait (m0), treat (m1 - 1), \
        extend (m2 - 3). E1 and E2 are declared independent; N and E2 share data (registry 7). \
        Hand-derived values: N alone gives wait 2, treat 3 and extend unsupported; N then E1 \
        gives 2, 3, 2.5 (treat optimal); the E2 means give (2, 2.5, 2); the law utilities (2, 5, \
        0) and (2, 0, 4) give E[U] = (2, 2.5, 2), EVPI 2 (1 with extend masked), expected regrets \
        (2.5, 2, 2.5) and P(U_treat >= 5) = 0.5; the design ranking gives EVPI 1/8, EVSI 1/16 and \
        net values 0.0425 and 0.0125. A probability or quantile is answered only by the aligned \
        joint law and refused over a mean; shared data refuses independent pooling unless a \
        supported dependence route is named; unknown dependence is never independence; \
        conflicting atoms are not averaged. The composed bundle labels the law decision \
        joint_draw and the mean-only decision point_only_attested. Mutation table over quantity, \
        law, structure, support, snapshot, provider operation, evidence overlap and utility: each \
        is refused at its named boundary or recalculates exactly the stages that depend on it (a \
        utility change recomputes only the decision with zero fit work; a snapshot change refits \
        once and equals an independent rerun; unrelated external-study branches stay valid). The \
        Python story obtains its native means through the original checked kernel fit on crossed \
        additive-SCM data and passes actual issued authority directly to composition; \
        reconstructing means or metadata grants no native authority. This particular mean \
        response supplies no joint draws. The shared planner binds external branches to \
        graph/query/regime/evidence/populations/grid. The original acceptance proves binding and \
        numerical composition, but actual combined native-plus-provider selective execution is a \
        separate required acceptance still being implemented. The study ranking currently checks \
        the original law digest; full source/prior/terminal binding belongs to the rollout \
        artifact. This record grants no additional causal or inferential support. Claim policy: \
        every value is a point value or an enumerated finite-law quantity. Standard errors, \
        p-values, intervals and Monte Carlo errors that appear inside the composed artifacts are \
        diagnostics with calibration not_measured. No interval or coverage claim is made.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::NativeResponseClaimSource,
    states: "Can a native mean-curve response be consumed by decision and inverse flows as a \
        typed claim whose coordinates, support, trust and calibration travel with it, without a \
        mean ever becoming an outcome law? Estimand: typed native response claim and its decision \
        source. Graph: Only an independently identified fixed-graph or declared \
        structural-scenario contract; this adapter does not identify a graph and does not \
        estimate the response. Scope: The response supplies its native outcome, treatment, grid, \
        horizon and functional. Explicit ScientificQuantity descriptors declared on an executed \
        response are checked in Rust against every program coordinate before native decision \
        composition, including units, population, regime, horizon, functional, conditioning and \
        transform; incompatible program labels cannot replace them. Legacy views without \
        descriptors take explicitly declared measurement semantics from ProgramBinding. Nothing \
        converts units or turns a mean into an outcome law. Acceptance boundary: a \
        point-identified static mean response over the grid {1, 2} mg for outcome y (mmHg) in the \
        target population is a claim with one coordinate per dose (variable y, units mmHg, \
        population target, regimes do(dose=1) and do(dose=2), horizon 0, functional mean, \
        transform identity), a support label per coordinate, native provider trust, a \
        not_measured calibration and the program identity. With native means E[y|do(1)] = 3 and \
        E[y|do(2)] = 5, action A reading the dose-1 mean (utility m1) has expected utility 3.0 \
        and action B reading the dose-2 mean (utility m2 - 1.5) has 3.5, so B is uniquely \
        optimal. A response that retained two aligned draws per coordinate, dose 1 [2, 4] and \
        dose 2 [4, 6] with the same means 3 and 5, also supplies an aligned joint law: B's \
        per-draw utility is [2.5, 4.5] so P(utility_B <= 3) = 1/2, which a mean source cannot \
        answer and refuses (source not supplied) instead. The joint law is a posterior over the \
        causal mean curve, not an interventional outcome law. A coordinate outside empirical \
        support or lacking evidence is withheld and reported, never used; a source with no \
        supported coordinate refuses. A response for another outcome, treatment, grid or \
        population than the program, an envelope or unidentified response, an unlabeled point \
        support, a unit that contradicts the program, and a caller-asserted calibration refuse. \
        This record grants no causal, interval or probability support. Python now retains and \
        requires the actual opaque producing execution state. Native claims compare the complete \
        public projection to the retained response, derive snapshot and RNG from its producing \
        context, and check graph/status and canonical declared-premise identity against retained \
        identification. No caller can substitute a contract ID, uncertainty, snapshot, graph or \
        result projection to mint native authority. Claim policy: the supported claim is the \
        POINT mean at each coordinate. Every standard error, interval or diagnostic a response \
        carries is labelled calibration 'not_measured' (or 'point_only'); a calibrated status \
        cannot be asserted by the caller.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::PropagationChain,
    states: "When a chain of three or more transformations (pool, mapping, transport, derived \
        quantity, nonlinear utility, preposterior update) is declared over aligned draws, \
        intervals and points, what value, spread or enclosure does the chain carry, and does an \
        independent consumer reproduce it? Estimand: The row-wise composed quantity, its spread \
        or its enclosure, as declared. Graph: No graph is identified. The chain's dependence \
        contract (shared rows, clusters, models, priors, disturbances, periods) is the \
        identification of overlap; stages are the declared operations. Scope: Each source \
        declares its quantity, alignment, shared factors and meaning (posterior, predictive, \
        sampling, interval, point); the chain does not convert populations or regimes. The chain \
        adds no estimator: it evaluates the declared stages exactly. Over an aligned draw table \
        every stage runs row by row, so for X with mean m and variance s2 an affine stage a X + b \
        has mean a m + b and variance a^2 s2, a stage on two aligned columns is evaluated on the \
        pairs (the difference of X and 2X + 1 has variance s2, not 5 s2), E[g(X)] is the row mean \
        of g (for g(x) = 1 - exp(-x) and X ~ N(m, s2) it is 1 - exp(-m + s2 / 2), not g(m)), and \
        independent sources are joined by their product table (E[XY] = E[X] E[Y]). Declared \
        intervals propagate by interval arithmetic into an enclosure that holds under every \
        coupling (for 2 e - c with e in [0, 1] and c in [0.1, 0.4] it is [-0.4, 1.9]); an \
        assumption envelope pairs sampling rows with interval assumptions into rowwise \
        enclosures. A withdrawn source invalidates exactly its dependents and every other stage \
        keeps its stored numbers bit for bit; the sealed record replays to identical bits under \
        an independent consumer. A value is point_only and its spread uncalibrated; posterior and \
        predictive draws keep their declared meaning. No interval or coverage claim is made and \
        none is earned; independent coverage measurement of composed intervals is a separate \
        record.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RolloutStateConsumption,
    states: "Can a fresh consumer establish that a study ranking used the actual supplied finite \
        state law and exact terminal decision, retaining the source trust and uncertainty \
        standing? Estimand: Binding of actual scalar state realizations, ordered prior, exact \
        terminal decision and study ranking; original EVPI/EVSI values are independently \
        replayed. Graph: No new identification claim; the independently supplied state law \
        retains its own scope. Scope: Exact source population, regime, time, quantities, \
        provider, snapshot, draw alignment and state interpretation are preserved. Semantic \
        binding over the original distribution and study-ranking consumers, not a new inference \
        method. A bounded unweighted aligned source explicitly interpreted as a \
        parameter/causal-functional posterior state, or an interventional predictive scalar \
        explicitly named state, projects to exactly the ordered finite prior used by the original \
        terminal decision. Full terminal actions, utilities, admissibility and units and the \
        original ranking identity are retained. Fresh consumption reads the original source and \
        ranking artifacts and recomputes the scalar projection and full binding; no mean-only, \
        weighted-law, marginal pairing or independent ordering can substitute. The rollout bundle \
        node checks the complete source identity upstream and full terminal decision on its \
        ranking edge. Structural identification, native execution and inferential calibration are \
        never upgraded by binding. Source trust and calibration are retained without upgrade. \
        Conditional exact finite-law EVPI/EVSI values remain distinct from posterior or sampling \
        guarantees; approximate source/Monte Carlo diagnostics stay not_measured.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ClusterSamplingAssumptionUnion,
    states: "Around an assumption envelope whose sampling rows are resampled whole-chain, which \
        interval joins the bootstrap lower and upper endpoint bounds at the final composed \
        coordinate, and what does it not claim? Estimand: Bonferroni basic-bootstrap bounds of \
        the lower and upper endpoint means of an assumption envelope at one composed coordinate. \
        Graph: No graph is identified. The union is over a declared propagation chain of reading \
        assumption_envelope with at least one sampling-draw source and one interval source; \
        stages and interval assumptions are those of the original chain. Scope: The raw sampling \
        units of the declared table are the resampling population: independent rows, whole \
        clusters (cluster independence declared), overlapping blocks of one equally spaced series \
        (stationarity and weak dependence declared), or panels. Interval assumptions are held \
        fixed in every rerun. The original chain and every resampled rerun are compiled and \
        executed through the propagation-chain program. Each rerun keeps the declared interval \
        assumptions fixed and resamples only the sampling rows (independent units, complete \
        clusters, stratified clusters, overlapping moving blocks, panels with blocks, or reruns \
        the caller declares). With lower_hat and upper_hat the weighted means of the original \
        rowwise lower and upper enclosures and lower* and upper* the same means over the reruns, \
        the reported bounds are the basic bootstrap bounds with type-7 quantiles and a Bonferroni \
        split of the level, lower = 2 lower_hat - Q_(1 - a/2)(lower*) and upper = 2 upper_hat - \
        Q_(a/2)(upper*). On hand-built replicates whose endpoint means are known the bounds equal \
        that formula exactly; on raw units of known variance the resampled interval's half-width \
        reproduces the sampling standard error of the mean within bootstrap noise (about 1.96 \
        times 0.5 over the square root of 400 for the independent-unit case, larger for complete \
        clusters and moving blocks of a dependent series). The bounds are a bootstrap candidate \
        for the assumption-identified set at a nominal level, and the Imbens-Manski construction \
        for a partially identified parameter is not implemented. The result is a bootstrap \
        candidate with calibration not_measured; no coverage statement is made and none is earned \
        by this record.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::PanelBlockSamplingAssumptionUnion,
    states: "What bounds result from panel-block whole-chain resampling? Estimand: \
        Basic-bootstrap lower and upper bounds for the assumption envelope endpoints. Graph: Not \
        applicable. Scope: Declared rows, group identifiers, and the original fixed assumptions. \
        Two-stage draws select source panels and preserve consecutive blocks within the sampled \
        panel. Fixed assumptions and the two-sided basic bootstrap of the endpoint means are \
        retained. Publishes an interval; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::StratifiedClusterSamplingAssumptionUnion,
    states: "What bounds result from stratified-cluster whole-chain resampling? Estimand: \
        Basic-bootstrap lower and upper bounds for the assumption envelope endpoints. Graph: Not \
        applicable. Scope: Declared rows, group identifiers, and the original fixed assumptions. \
        Complete cluster draws stay within each declared stratum and preserve the cluster's \
        member rows. Fixed assumptions and the two-sided basic bootstrap of the endpoint means \
        are retained. Publishes an interval; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::StratifiedMovingBlockSamplingAssumptionUnion,
    states: "What bounds result from stratified-moving-block whole-chain resampling? Estimand: \
        Basic-bootstrap lower and upper bounds for the assumption envelope endpoints. Graph: Not \
        applicable. Scope: Declared rows, group identifiers, and the original fixed assumptions. \
        Overlapping blocks stay consecutive within their declared series, including interleaved \
        series. Fixed assumptions and the two-sided basic bootstrap of the endpoint means are \
        retained. Publishes an interval; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::SourceEvidenceResolution,
    states: "Can actual original source diagnostics and semantic lineage survive decisions and \
        inverse artifacts without conflating recognition with verification or importing native \
        execution authority? Estimand: Original scoped diagnostic evidence and exact action \
        contributor lineage; original point means and uncertainty remain unchanged. Graph: \
        Original native response graph and checked identification are preserved; no new \
        identification evidence. Scope: Full original quantity including population, regime, \
        units, conditioning and time is matched; globals remain global. Original native \
        diagnostic scope and semantic coordinate/contributor lineage survive original \
        decision/inverse evaluation; actual reexecution resolves only the matching original \
        operation; fresh imports retain original unresolved status without execution authority or \
        calibration upgrade. Diagnostic values remain original estimates, with no transformed \
        local values, trust upgrade or calibration support. Recognized/claim-present imports can \
        remain unresolved and are never advertised as independently verified native execution.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CompositionVerifiers,
    states: "Can each embedded artifact of a composition bundle be verified through that \
        artifact's own consumer, publishing the binding facts from the decoded fields, with \
        external mean decisions kept point-only attested and joint-draw decisions kept to the \
        aligned-law requirement? Estimand: per-node verification and published binding facts of a \
        composition bundle. Graph: No graph is identified: a verifier checks one artifact against \
        its declared neighbours; the graph, snapshot or contract an artifact states is compared, \
        not discovered. Scope: Quantity coordinates, snapshots, evidence digests and provider \
        requests are compared as published facts per node; nothing is converted, and a coordinate \
        carried by a consumer that its sources do not carry is refused. Acceptance boundary: one \
        verifier per portable artifact kind (distribution, external claim, decision contract, \
        decision result, sensitivity, study ranking, inverse query, repair report, evidence \
        relationship) decodes the artifact through its own consumer, recomputes its identity and \
        publishes quantity coordinates, snapshot, law and trust from the decoded fields, never \
        from text a producer wrote beside it. Hand-enumerated anchor shared with the bundle \
        record: four equally likely joint draws give risky = (4 + 0 + 4 + 0) / 4 = 2 and safe = \
        max(3, 0) = 3. Only an aligned joint distribution publishes the joint law; an external \
        claim publishes law mean_only and trust externally_attested, upgraded to \
        verified_extension only when it retains its exact-request verification receipt, and a \
        mean decision is evaluated from the claim's finite response grid and refuses what a mean \
        cannot answer. A decision whose functional needs an aligned joint law over a mean-only \
        claim fails unsupported_law. A changed mean value, a swapped quantity (after resealing \
        the inner artifact), snapshot or evidence, a decision over another contract or an \
        unrelated source, and a changed provider request each fail the dependent node at their \
        named stage. A ranking is replayed candidate by candidate and bound to its source \
        digests. Embedded kinds with no verifier (causal contract, attestation, quantity \
        coordinates, transformation) fail unknown_node_kind and must travel as references. \
        Recalculation receipts are not covered. This record grants no causal, interval or \
        coverage support. Claim policy: external mean decisions are point-only attested, and \
        joint-draw decisions retain the aligned-law requirement. A verifier establishes decoding, \
        identity recomputation and binding agreement only; no interval, coverage or calibration \
        claim is made and any diagnostic inside an artifact keeps its own 'not_measured' status.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::BoundedComponentPosteriorDecision,
    states: "Can feedback declared between components with explicit coefficients be fitted \
        jointly from common training rows, decided between hard-clamp action worlds, optionally \
        through a logistic bounded transform, and replayed independently? Estimand: \
        Model-conditional utility of each component action world and the verdict over them, \
        predictive over the fitted couplings; bounded outputs are logistic transforms of the \
        real-valued predictive. Graph: Components connected by declared port couplings with \
        feedback, lowered to one specified cyclic system under global contraction. Scope: The \
        declared components and common training rows; no population transport is implied. \
        Connected scalar or vector components with declared coupling coefficients lower to one \
        specified cyclic system whose solvability is certified globally; the declared coupling \
        coefficients are fitted jointly from one common set of training rows and the fitted \
        system is solved in each action world on shared disturbances. For a component pair whose \
        consumer depends on the clamped producer with coupling b and self weight s, the paired \
        change is b / (1 - s) for each posterior draw. A bounded decision applies the logistic \
        transform to each real-valued fitted draw after fitting, so the bounded values lie in [0, \
        1] while the structural ports and Gaussian disturbances remain real-valued. The result is \
        conditional on the declared components, coefficients, covariance and sampler schedule; a \
        cycle among components is solved only through this jointly fitted route. Publishes no \
        inferential quantity; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CyclicEvidenceJointLaw,
    states: "Can the evidence reports of several cyclic systems be composed into one joint law \
        only when their draws are paired by an established alignment and their source evidence is \
        not double counted? Estimand: None: a joint law of several cyclic evidence reports under \
        a declared dependence. Graph: Cyclic systems whose evidence reports were produced under \
        their own certified solvability. Scope: Explicit native cyclic evidence objects composed \
        only under an established draw pairing; source evidence, statistical fit and \
        row-alignment identities stay separate. Publishes no inferential quantity; nothing beyond \
        the estimand and scope is claimed. Shared evidence declared independent, an unknown or \
        mismatched pairing, failed slots, incompatible quantity declarations and an uncertainty \
        port without an outcome law are refused.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointScenarioAttachedDecision,
    states: "Which action remains admissible under explicitly supplied joint scenarios, and what \
        remains unresolved? Estimand: Per-scenario decision values and robust choice conditional \
        on explicit joint scenarios. Graph: Supported anchor study plus an explicit finite joint \
        scenario source; no Cartesian completion of marginal bounds. Scope: Quantities must match \
        each action's declared population, regime and horizon; causal binding names the anchor \
        target and identification. The shared compiler binds a finite joint scenario carrier to \
        the anchor causal target and identification, decision declaration and source content. The \
        existing structural/robust evaluator evaluates joint rows within each scenario and \
        applies invariant, maximin or report-only policy across scenarios. No posterior is \
        inferred. standing is conditional on the declared joint laws and exhaustiveness; \
        incomplete search or unidentified states force an incomplete verdict while retaining \
        per-state values and unrenormalized mass. No sampling interval or calibration claim. \
        Joint model premises and exhaustiveness remain declarations; native_verified is false.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ContractAttachedDecision,
    states: "Can durable decision contracts be consumed under a checked semantic contract? \
        Estimand: durable decision contracts. Graph: Only an independently identified fixed-graph \
        or declared structural-scenario contract; this composition cell does not identify a \
        graph. Scope: Population, regime, horizon, conditioning, coordinate support and \
        source/target snapshot identities remain separately bound. Frozen acceptance boundary: \
        Expected utility is 0 for A and 1 for B, so B is selected if both are admissible. A hard \
        constraint excludes an action rather than adding a penalty; no admissible action is \
        explicit. This record alone grants no causal or interval support. Publishes a point only; \
        nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::FiniteActionInverse,
    states: "Of a caller-enumerated finite set of interventions on one treatment, each with a \
        declared cost and constraints, which reach a target mean E[Y^do(a)] >= threshold (or <=) \
        under a supported forward response, which are infeasible, which cannot be assessed \
        (unsupported or off the evaluated grid), and what evidence would be missing? Estimand: \
        Membership of each enumerated action in {a : E[Y^do(a)] >= threshold} (or <=), relative \
        to the enumerated set; no density, quantile or probability target. Graph: Whatever the \
        forward route accepts: the cell takes no graph and adds no identification claim. It \
        requires a scalar-outcome mean curve (ResponseCurve, static dose or temporal \
        dose-by-horizon surface) that is point identified; identified sets, class mixtures and \
        non-mean functionals are refused. Scope: The forward response's declared target \
        population and the one selected outcome horizon, echoed on the report; the cell adds no \
        population or horizon. Actions are points of the forward evaluation's own coordinates \
        (dose, or dose and one declared horizon). An inverse report never compares actions across \
        outcome horizons. No new identification or estimation theorem. The cell is exact \
        enumeration: for each enumerated action a it compares the forward response's published \
        point m(a) = E[Y^do(a)] with the threshold t, calling a feasible iff m(a) - t >= -tol \
        (at-least; the mirror image for at-most) after declared constraints and budget and a \
        support check. A finite-input margin that overflows finite precision is unevaluated, \
        never classified. The truth of m(a) is exactly the supported forward route's (a \
        ResponseCurve mean-curve response route, identification and support inherited unchanged); \
        this cell never refits, interpolates or extrapolates it. 'Feasible', 'infeasible', \
        'necessary' and 'sufficient' are relative to the enumerated action set and the forward \
        assumptions; an action absent from the forward evaluation is unevaluated, never excluded. \
        A threshold on a mean cannot establish a chance constraint P(Y^do(a) >= y) >= q (two laws \
        with equal means differ in tail probabilities), a target-quantile query needs the \
        interventional distribution, and an observational P(X | Y) is not an intervention. \
        Point-based classification. When the forward route published a pointwise or simultaneous \
        interval, an action is flagged robustly_feasible when that interval, as published and at \
        the forward route's own level, lies on the feasible side of the threshold; the flag adds \
        no coverage claim (a pointwise band is not joint over the grid and selection of an action \
        by its estimate is not adjusted for). When a temporal result publishes a pointwise \
        interval and a separate simultaneous band, the latter is used. On a static curve the \
        forward route's one worst-case support label is copied to every point and labelled \
        surface_worst_case. Study-planner options are hypothetical catalog deltas, not observed \
        evidence, and sensitivity ranges are assumption ranges, not confidence intervals.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::FiniteActionInverseBayesian,
    states: "Can a finite-action inverse of a Dirichlet posterior mean be consumed as a point? \
        Estimand: finite-action inverse of the Dirichlet posterior mean. Graph: No graph is \
        identified. Scope: The same finite action set the frequentist inverse reads. The \
        finite-action inverse uses the Dirichlet posterior mean of the law it already reads. No \
        new action. No interval. Publishes a point only; nothing beyond the estimand and scope is \
        claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::InverseQueryDecision,
    states: "Can generalized finite inverse decision query be consumed under a checked semantic \
        contract? Estimand: generalized finite inverse decision query. Graph: Only an \
        independently identified fixed-graph or declared structural-scenario contract; this \
        composition cell does not identify a graph. Scope: Population, regime, horizon, \
        conditioning, coordinate support and source/target snapshot identities remain separately \
        bound. Acceptance boundary: over the ordered action grid a0,a1,a2 with outcome laws \
        Bernoulli(1/4, 1/2, 3/4) (four equiprobable aligned rows), the least action with P(Y>=1) \
        >= 1/2 is a1; E[Y] >= 1/2 is likewise satisfied first by a1; under the engine's \
        left-inverse quantile the median inf{x: F(x) >= 1/2} is 0 for a0 and a1 and 1 for a2, so \
        the median target is checked separately from the mean. The forward value of a1 (E[Y] = \
        1/2) inverts to exactly a1. Point, interval-region, identified-set, all-scenario and \
        posterior-probability feasibility are separate fields and none is derived from another; \
        one found grid point is never a global feasibility claim over a continuous domain. A \
        mean-only source cannot satisfy a probability or quantile target, and independent \
        marginals refuse a nonlinear utility inversion. This record grants no causal, coverage or \
        probability support. Publishes a point only; nothing beyond the estimand and scope is \
        claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::FunctionalInverseBayesian,
    states: "Can an inverse of the functional of a Dirichlet posterior mean be consumed as a \
        point? Estimand: inverse of the functional of the Dirichlet posterior mean. Graph: No \
        graph is identified. Scope: The same finite law the frequentist inverse reads. The \
        inverse reads the Dirichlet posterior mean of the finite law the functional already \
        evaluates. No new functional. No interval. Publishes a point only; nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DecisionFunctionalValue,
    states: "Can typed expectation, probability and quantile functionals be consumed under a \
        checked semantic contract? Estimand: typed expectation, probability and quantile \
        functionals. Graph: Only an independently identified fixed-graph or declared \
        structural-scenario contract; this composition cell does not identify a graph. Scope: \
        Population, regime, horizon, conditioning, coordinate support and source/target snapshot \
        identities remain separately bound. Frozen acceptance boundary: E[Y]=3/2, Var(Y)=3/4, \
        P(Y>1)=3/4, q_0.5=2 and tail expectation follows explicitly selected tail rule. Mean-only \
        input cannot answer quantile or threshold probability; independent marginals cannot \
        answer nonlinear joint utility. This record alone grants no causal or interval support. \
        Publishes a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DecisionFunctionalsBayesian,
    states: "Can the functional of a Dirichlet posterior mean of the finite law be consumed as a \
        point? Estimand: functional of the Dirichlet posterior mean of the finite law. Graph: No \
        graph is identified. The caller owns the decision contract. Scope: One finite law over \
        the actions the functional already compares. A Dirichlet posterior on the finite law the \
        decision functional already reads. The published number is the functional of the \
        posterior mean. A wide concentration stays at the finite-law expectation 1.5. No \
        interval. Publishes a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DecisionRobustVerdicts,
    states: "Can the robustness verdict of a decision under structural uncertainty, and its \
        replayable result with retained external-callback receipts, be consumed under a checked \
        semantic contract? Estimand: robustness verdict under structural uncertainty. Graph: Only \
        an independently identified fixed-graph or declared structural-scenario contract; this \
        composition cell does not identify a graph. Scope: Population, regime, horizon, \
        conditioning, coordinate support and source/target snapshot identities remain separately \
        bound. Acceptance boundary: with structures s1 (A=5, B=3) and s2 (A=6, B=2) A is \
        StructurallyRobust with ranges A in [5,6] and B in [2,3]; with s2 (A=1, B=4) there is a \
        GraphDependentChoice listing each structure's leader and no selected action. A structure \
        that fails a support rule for every action is set aside: if A still wins with and without \
        it the verdict is SupportRobust, if ignoring support changes the choice it is \
        SupportDependent, and when no structure supports an action it is \
        UnsupportedExtrapolation. An unidentified or unevaluated structure gives \
        InsufficientClaims, exclusions or hard constraints that remove every action give \
        NoAdmissibleAction, and WorstCaseChoice, BayesChoice (0.5*5+0.5*1 = 3.0 against \
        0.5*3+0.5*4 = 3.5, with unresolved and unsupported mass reported and never normalized \
        away) and ReportOnly (never chooses) follow the declared policy. An external-callback \
        value keeps its receipt (provider, snapshot, request fingerprint, attested value, trust \
        limit) through export and replay and is never labelled native: ExternalTrustLimit has no \
        native variant. This record grants no causal, interval or probability support. Publishes \
        a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DecisionScenarioClaims,
    states: "Can the real scenario, weighted-scenario and CPDAG-completion reports be adapted \
        into decision atoms and per-action identified-set intervals without renormalizing \
        unresolved mass or reading completion counts as probabilities? Estimand: scenario and \
        completion claims as decision atoms and identified-set intervals. Graph: Only an \
        independently identified fixed-graph or declared structural-scenario contract; each \
        scenario or completion keeps the status the existing report gave it and this adapter does \
        not identify a graph. Scope: Population, regime, horizon, conditioning, coordinate \
        support and source and target snapshot identities remain separately bound; each atom \
        keeps the scenario's own status, declared weight and caller-bound support. Acceptance \
        boundary: each scenario of a ScenarioSetReport becomes one structural atom keeping its \
        status, declared weight and support; a structurally unidentified scenario is an \
        unidentified atom and every other scenario that produced no law is an unevaluated atom, \
        and their mass is retained, never renormalized over the identified scenarios. Declared \
        weights are used only for a WeightedScenarioReport. Hand anchors: scenario a_direct gives \
        P(y=1) = 0.08 + 0.48 = 0.56 and b_standardize gives 0.75 * 0.2 + 0.25 * 0.8 = 0.35, with \
        actions treat (utility y - cost) and hold (utility 0.5 y). At cost 0.05 treat beats hold \
        in both scenarios (0.51 > 0.28 and 0.30 > 0.175), so the invariant best action is treat; \
        at cost 0.2 treat leads under a_direct (0.36 > 0.28) and hold under b_standardize (0.175 \
        > 0.15) so no action is invariant, and maximin picks hold because treat's worst case 0.15 \
        is below hold's 0.175. With an unresolved scenario present (c_shift selects on y; d_late \
        is left unevaluated) invariance and worst case are left unchecked. A CPDAG report is \
        graph dependent: one unweighted atom per completion, a truncated enumeration becomes one \
        unevaluated atom carrying the unread count, and completion counts are never \
        probabilities, so Bayes over them refuses. An identified set (an envelope, a weighted \
        report's range or an interval source) becomes one interval per action by interval \
        arithmetic and covers identified scenarios only. A source that differs from the identity \
        the caller retained, an action input bound to no scenario outcome and a policy other than \
        the contract's refuse. This record grants no causal, interval-coverage or probability \
        support. Claim policy: the supported claim is the point decision values and leaders over \
        the supplied scenarios and the set-valued intervals reported as given. No interval \
        produced here is a coverage claim, and every standard error or diagnostic a scenario law \
        carries stays labelled calibration 'not_measured'. The interval endpoint adapter \
        propagates caller-supplied original identified-set ranges without authenticating source \
        calibration. Uncertainty endpoints require one shared quantity across all actions; \
        separate marginal intervals supply no joint coverage contract and refuse. Numeric ranges \
        remain descriptive and no new simultaneous or decision guarantee is issued.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::SensitivityDecision,
    states: "Can sensitivity result in durable decisions be consumed under a checked semantic \
        contract? Estimand: sensitivity result in durable decisions. Graph: Only an independently \
        identified fixed-graph or declared structural-scenario contract; this composition cell \
        does not identify a graph. Scope: Population, regime, horizon, conditioning, coordinate \
        support and source/target snapshot identities remain separately bound. Acceptance \
        boundary: over the declared grid gamma in {0,1,2}, action A has utility 2-gamma and B has \
        1, so A leads at 0, they tie exactly at 1 and B leads at 2; there is no invariant unique \
        action over the full range and the exact tie coordinate is 1. On a grid {0,0.5,1.5,2} the \
        sign change of 1-gamma lies between 0.5 and 1.5 and the linear crossing 1 is reported as \
        a labelled interpolation, never as an evaluated point. A declared assumption range is not \
        a sampling interval and never a probability: a reported sampling interval is carried \
        beside the decision, composition of the two is refused (composition_not_supported; the \
        supported list is empty), and unsupported coordinates, mixed estimands and foreign inputs \
        refuse. This record grants no causal, coverage or probability support. Publishes a point \
        only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DecisionStructuralPolicy,
    states: "Can structural decision policy and robustness be consumed under a checked semantic \
        contract? Estimand: structural decision policy and robustness. Graph: Only an \
        independently identified fixed-graph or declared structural-scenario contract; this \
        composition cell does not identify a graph. Scope: Population, regime, horizon, \
        conditioning, coordinate support and source/target snapshot identities remain separately \
        bound. Frozen acceptance boundary: Maximin selects B (minimum 0 versus -1); report-only \
        shows graph dependence and no probability-weighted winner. Bayes-over-structures refuses \
        without genuine atom probabilities; unevaluated mass is never normalized away. This \
        record alone grants no causal or interval support. Publishes a point only; nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::IdentifiedSetDecision,
    states: "Can structural claims (point, graph-dependent, weighted graph atoms, finite \
        scenarios) and identified-set partial identification be adapted into a decision under a \
        declared policy? Estimand: adapted structural claims and identified-set decision. Graph: \
        Only an independently identified fixed-graph or declared structural-scenario contract; \
        this composition cell does not identify a graph. Scope: Population, regime, horizon, \
        conditioning, coordinate support and source/target snapshot identities remain separately \
        bound. Acceptance boundary: an identified set gives one utility interval per action. With \
        A in [2,8] and B in [4,6] the lower-bound leader is B, the upper-bound leader is A, no \
        action is necessarily best and both stay possibly optimal; maximin selects B (worst cases \
        2 and 4); maximum regrets are 4 and 4 so minimax regret ties, while widening B to [3,6] \
        gives regrets 4 (A) and 5 (B) and selects A. A in [5,8] against B in [1,4] is necessarily \
        best (5 > 4) but touching intervals [4,8] and [1,4] are not. Losses are minimized at \
        their worst case. An identified set has no probability law, so Bayes over it refuses, and \
        criteria other than expected utility, loss, worst case and minimax regret are not \
        supported for a set. Completion counts are never probabilities, graph-dependent claims \
        carry none, and unidentified or unevaluated mass is never renormalized away. This record \
        grants no causal, coverage or probability support; the intervals are supplied identified \
        sets, not estimated ones. Publishes a point only; nothing beyond the estimand and scope \
        is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TransportedSourceDecision,
    states: "Can a transported point or law, with its transport receipt, be the source of a \
        decision, and under which acceptance, support and uncertainty rules? Estimand: The \
        expected utility of each action under the transported mean (affine utilities) or the \
        probability criterion under a transported law. Graph: Not applicable: the source \
        populations and transport identities are carried by the receipt; no graph is estimated by \
        the decision. Scope: A target population named by the receipt; a response whose \
        coordinates are not stated in the target is refused. A transported response is a value (a \
        point of one or more mean coordinates, or a law) with a receipt: route, source and target \
        populations, transport identity digests, assumptions, a support label (extrapolative at \
        best) and an uncalibrated-standard-error disposition. A decision on it is the existing \
        affine expected utility of the transported mean, or the probability criterion of a \
        transported law; a law is never inferred from a mean and an interval is refused. The \
        receipt travels with the decision, the default support policy refuses a transported \
        label, and labels are never inflated to native, exact or measured. The route label of a \
        typed source (cohort effect, mechanism, policy, synthesis) must carry digest identities; \
        hand-declared text identities are for declared routes only. No standard error is carried \
        into the decision; exact finite-law arithmetic supplies no interval support.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DecisionReliabilityDerivation,
    states: "What numerical (Monte Carlo) interval does a candidate's expected utility, a \
        decision-minus-candidate difference or an event probability carry at the effective sample \
        size of the supplied draws? Estimand: Wald or Wilson numerical intervals for utilities, \
        differences to a candidate and event probabilities, with the effective sample size. \
        Graph: Not applicable: the statement is about draws of utilities of a finite candidate \
        set whose law is the supplied one. Scope: The population of the supplied draws: the law \
        the producer sampled; nothing is said about a different law. For a utility functional \
        estimated from n draws with estimator standard error se at effective sample size n_eff, \
        the Wald interval estimate +/- z se is derived when n_eff >= 30 (normal Monte Carlo \
        error); a probability uses the Wilson interval at n_eff. Effective sample size is the \
        estimator's own: batch-means for autocorrelated streams, Kish for importance weights, \
        paired influence series under common random numbers, added variances for independent \
        streams, so shared streams are accounted for once in the paired difference errors. \
        Optional Bonferroni simultaneity over all reported intervals. The source uncertainty (the \
        spread of the law the draws came from) is separate and never summed; below n_eff 30 the \
        interval is refused. Statements are about the value under the supplied law. The statement \
        is conditional on the supplied law and on normal Monte Carlo error at the reported \
        effective sample size.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DecisionReliabilityOptimalityConfidenceSet,
    states: "Which retained candidates cannot be excluded as the best, at a stated level, from \
        paired or independent difference errors? Estimand: The set of retained candidates not \
        excluded as best at the stated level, with its basis and critical value. Graph: Not \
        applicable: the statement is about draws of utilities of a finite candidate set whose law \
        is the supplied one. Scope: The population of the supplied draws: the law the producer \
        sampled; nothing is said about a different law. Multiple comparisons with the best (Hsu \
        1996): with K retained candidates, candidate j is excluded when its estimated utility is \
        below the best by more than the critical value times the standard error of the paired \
        (common random numbers) or independent-stream difference, using a one-sided Bonferroni \
        over the K-1 competitors for K <= 64 and K^2 n <= 2^27; otherwise the dependence-free \
        marginal two-sided Bonferroni over K. The set is for the best RETAINED candidate: \
        unretained candidates are counted, never covered, and an adaptive candidate set without a \
        search record is refused. The statement is conditional on the supplied law and on normal \
        Monte Carlo error at the reported effective sample size.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DecisionReliabilityRankingProbabilityInterval,
    states: "Can a ranking or optimality probability, a confidence or credible set for the best \
        action, or an interval for a selected decision's value be published as a calibrated \
        claim? Estimand: The probability that a candidate is best under the supplied law, a \
        candidate's expected utility, the best retained candidate and the value of the selected \
        candidate, each as a 95% interval or set at a measured coordinate. Graph: No graph. A \
        finite candidate set of per-draw utilities supplied by a producer that declares the draws \
        source, coupling and serial dependence. Scope: Whatever population and horizon the \
        producer computed the utilities for; this record reasons about the draws and their stream \
        identities, never about the population. Adjacent variant of \
        propagation_chain.decision_draws_ranking and \
        decision_reliability.selection_aware_evaluation. A published ranking probability (Wilson \
        interval at the effective sample size), utility interval (Wald), optimality confidence \
        set (Bonferroni over the retained candidates) and selection-corrected interval \
        (simultaneous over the candidates considered) are statements about the whole procedure \
        under the supplied law, with the Monte Carlo draws as the only randomness. Each is \
        published at a coordinate (candidate-set size, Monte Carlo budget, selection rule, \
        coupling, serial dependence) exactly when a current attesting non-boundary coverage \
        record measured that construction against a known optimum and the budget lies inside its \
        measured range; the record is resolved from the shipped coverage table, never declared by \
        a caller. Component Monte Carlo error alone does not cover the selected decision, and the \
        statements say nothing about candidates a search considered but did not retain or about a \
        law other than the one supplied. Every other request is still reported, annotated \
        outside_measured_scope or not_measured instead of calibrated, and the point diagnostics \
        remain available. Additional known-law candidate counts, retained draw budgets, ties and \
        numerical offsets are owned only through the exact independently collected record \
        identities allocated below. The original two/eight/sixty-four-candidate rows and newly \
        earned candidate/budget/tie/offset rows retain their own numerical protocols and recorded \
        ranges. The eight-candidate original wald_normal utility construction now has its three \
        genuine coupling records. There is no interpolation to a functional or budget not \
        supported by an allocated record. Current source attestation is still required before \
        restoring supported status.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DecisionDrawsRanking,
    states: "Over a finite candidate set, with what Monte Carlo probability under the supplied \
        law is an action best, in the top k, or better than a baseline? Estimand: P(candidate is \
        best), P(candidate in top k) and P(candidate better than baseline) under the supplied law \
        over the supplied candidates. Graph: No graph. A finite candidate set of per-draw \
        utilities supplied by a producer that declares the draws source, coupling and serial \
        dependence. Scope: Whatever population and horizon the producer computed the utilities \
        for; this record reasons about the draws and their stream identities, never about the \
        population. Indicator means of the supplied joint draws: at each draw a candidate's share \
        of the best (or top-k) slots is 1/e when it ties with e-1 others, and a baseline \
        comparison counts a tie one half. The estimates carry the paradigm of the source law \
        (posterior probability, sampling frequency or known-law Monte Carlo) and are labelled \
        uncalibrated; draws are paired by index only on a declared shared simulation or declared \
        independent streams. Adaptively generated candidates refuse without a search record, and \
        the statement is over the retained candidates as supplied. Each probability is a Monte \
        Carlo estimate with a standard error, labelled with its paradigm and uncalibrated; no \
        confidence set or probability guarantee is published. Publishing is the unsupported \
        record decision_reliability.ranking_probability_interval.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DecisionReliabilitySelectionCorrectedInterval,
    states: "What interval for the value of the selected candidate accounts for having selected \
        the best of the n considered candidates, beside the held-out interval and the \
        winner's-curse bound? Estimand: The selection-corrected interval of the selected \
        candidate's value with the numerical and selection half-widths, the held-out interval and \
        the expected-bias bound. Graph: Not applicable: the statement is about draws of utilities \
        of a finite candidate set whose law is the supplied one. Scope: The population of the \
        supplied draws: the law the producer sampled; nothing is said about a different law. For \
        the candidate selected by a search that considered n_considered candidates, the two-sided \
        Bonferroni critical value over n_considered widens the numerical half-width by a \
        separately reported selection extra; beside it sits the held-out Wald interval from an \
        independent validation stream or split, and the expected-bias bound from the \
        winner's-curse bound (exact only for declared-independent streams). A pre-specified \
        decision has no selection-corrected interval. The statement is conditional on the \
        supplied law and on normal Monte Carlo error at the reported effective sample size. \
        publish() reports each route annotated with the calibration of its coordinate, \
        not_measured where no coverage record covers it.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ChoiceStudyRanking,
    states: "Can preposterior EVSI and cost mapping be consumed under a checked semantic \
        contract? Estimand: preposterior EVSI and cost mapping. Graph: Only an independently \
        identified fixed-graph or declared structural-scenario contract; this composition cell \
        does not identify a graph. Scope: Population, regime, horizon, conditioning, coordinate \
        support and source/target snapshot identities remain separately bound. Frozen acceptance \
        boundary: Current value 1/2, post-signal value 3/4, EVSI 1/4, EVPI 1/2; utility-unit \
        study cost 1/10 gives net 3/20. Cost in currency without a cost-to-utility map and \
        changed terminal action set refuse net-value comparison. Executed oracles: a Gaussian \
        sample mean under a conjugate normal belief (prior N(1/2, 1), noise variance 12, n = 4, \
        actions 0 and theta) gives the closed-form EVSI 0.04165773529384315 and EVPI \
        0.19779655740130607; a binomial bet decision gives EVSI 1/16 and EVPI 1/8 for the native \
        signal and for each equivalent external update mode. This record alone grants no causal \
        or interval support. Publishes a point only; nothing beyond the estimand and scope is \
        claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::IntegratedScheduleDecision,
    states: "Which prespecified two-action schedules remain compatible with an optimal choice \
        across structural and preference alternatives after transport? Estimand: The union of all \
        true optimal schedules under the declared structural and preference worlds after \
        standardization to the target population. Graph: Finite unweighted alternatives for \
        whether the second action has a causal effect. Scope: Independent source trajectories \
        with a binary predecision history and a separate target sample of that history. Under \
        independent source trajectories and target rows, sequential exchangeability as required \
        by each structural alternative, conditional outcome observation exchangeability, \
        positivity, consistency and conditional transportability, a Bonferroni Hoeffding region \
        for eight conditional endpoint means, four natural second-action probabilities and one \
        target prevalence covers the primitive vector simultaneously. Eliminating a schedule only \
        when a simultaneous contrast upper bound is negative preserves all true maximizers across \
        every declared world whenever the region covers. The route reports a confidence set for \
        the final optimum set, with a finite-sample false-publication guarantee under its \
        premises and a separately resolved empirical calibration scope. The example calibration \
        requires verified binary endpoints and its matching prespecified world declaration.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AlignedDrawMoments,
    states: "Can a fresh consumer recover the same joint covariance and nonlinear functional from \
        exported, aligned multivariate draws? Estimand: Finite-draw covariance and nonlinear \
        expectation of named supported coordinates. Graph: An already identified \
        finite-coordinate claim; this representation cannot establish a graph theorem. Scope: \
        Every coordinate retains its own population, regime, horizon, conditioning and units; \
        compatible joint draws share one declared source and snapshot. Finite weighted-sum \
        contract: each draw index denotes one joint realization over all named coordinates; \
        independently sampled marginals do not determine covariance or nonlinear functionals. \
        This cell makes no posterior coverage claim. Publishes a point only; nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointDistributionMoments,
    states: "Can a consumer tell whether supplied draws represent one aligned joint realization, \
        and which causal quantity each axis means? Estimand: A typed joint distribution over \
        named causal quantities, with derived covariance and nonlinear expectations when their \
        required joint law exists. Graph: A previously identified, finite coordinate causal \
        claim; graph identification belongs to its prerequisite record. Scope: Each quantity \
        names its population, intervention or regime, conditioning, and time; these coordinates \
        remain distinct across export and refresh. Semantic contract: covariance and nonlinear \
        functionals require aligned draws from one joint law; independently sampled marginals \
        cannot supply their dependence. This record makes no identification or coverage claim. \
        Publishes a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::MappedPosteriorTransfer,
    states: "Can a posterior over named coefficients become a prior for a changed design without \
        losing covariance, identities or residual-variance meaning? Estimand: Target coefficient \
        posterior after sequential update, compared with a pooled known-variance posterior on the \
        same observations. Graph: A fixed identified Gaussian linear design with stable named \
        coefficient identities; causal identification belongs to the source and target claims. \
        Scope: Source and target design columns require explicit named mappings, one known \
        residual-variance meaning and separately checked snapshot and regime identities. For a \
        Gaussian linear model with known shared residual variance, sequential conjugate updating \
        under an explicit coefficient map equals pooled updating when the complete mean and \
        covariance are transported. Draw-based transfer requires aligned parameter-posterior \
        draws; marginal summaries cannot establish off-diagonal covariance. No interval support \
        transfers to a changed method or coordinate. Publishes a point only; nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::InterventionalProbabilityAbove,
    states: "Can a consumer refuse a distribution whose draws represent the wrong random quantity \
        before evaluating it? Estimand: Whether a supplied distribution can answer one declared \
        operation without changing its random-quantity meaning. Graph: A previously identified \
        claim, whose graph and proof are checked outside this representation cell. Scope: \
        Distribution meaning is bound to the aligned joint-draw population, regime, time, \
        conditioning and functional coordinates. Semantic contract: a posterior over a causal \
        mean, an estimator sampling law and a predictive outcome law are distinct objects; only a \
        declared interventional outcome law can directly answer an interventional outcome \
        threshold. No identification or calibration theorem is claimed. Publishes a point only; \
        nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EvidenceLedgerDependenceRange,
    states: "How far can the pooled estimate and its variance move when the studies' sampling \
        correlation is unknown but lies in a declared interval? Estimand: minimum and maximum \
        pooled estimate and variance over the declared correlation interval. Graph: No graph. \
        Summary data with one declared common correlation interval. Scope: Studies estimating one \
        common effect with unknown, equicorrelated sampling error. Studies with standard errors \
        s_i and one common pairwise correlation rho have covariance D R(rho) D. With A = sum 1/s, \
        B = sum 1/s^2, P = sum y/s^2, Q = sum y/s, m = (k-1)B - A^2 and m_P = (k-1)P - AQ, GLS \
        gives mu(rho) = (P + m_P rho)/(B + m rho) and V(rho) = (1-rho)(1+(k-1)rho)/(B + m rho). \
        mu is a Moebius function of rho, monotone on the range, so its extremes are at the \
        endpoints; dV/drho has the sign of -(k-1) m rho^2 - 2(k-1) B rho + ((k-2) B - m), whose \
        real roots inside the range are evaluated beside the endpoints, so the extremes of V are \
        exact (an interior maximum equal to the smaller variance occurs for two studies at rho = \
        s_min/s_max). The range must lie strictly inside the positive definite interval \
        (-1/(k-1), 1) and have lo < hi. The result is a structural envelope labelled \
        assumption_range: never a point, interval or posterior, and it does not turn unknown \
        dependence into independence. Publishes a range over the declared assumptions; nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EvidenceLedgerEqualStudyGaussian,
    states: "Estimand: Unweighted study mean and study-level variance of the mean. Graph: The \
        graph and outcome domain declared by the validated request. Scope: Conditional on the \
        population and interpretation declared by the input. The ledger requires declared \
        independence and disjoint original rows. Pool equal study weights; estimate variance by \
        the sample variance between studies divided by the study count.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EvidenceLedgerHierarchicalBorrowing,
    states: "What do the studies' partially pooled effects and the common mean look like under a \
        normal-normal hierarchical model with a declared prior on the between-study standard \
        deviation? Estimand: posterior mean and variance of the common mean and of each study \
        effect under the declared prior. Graph: No graph. Summary data with a declared \
        exchangeable-study model. Scope: Study effects exchangeable draws from one normal \
        population distribution. y_i | theta_i ~ N(theta_i, v_i), theta_i | mu, tau ~ N(mu, \
        tau^2), mu flat or normal, tau from a declared finite prior. Given tau the posteriors of \
        mu and theta_i are normal in closed form (mu: precision sum 1/(v_i+tau^2) plus the prior \
        precision; theta_i: shrinkage factor B_i = tau^2/(tau^2+v_i), mean B_i y_i + (1-B_i) \
        mu_hat, variance B_i v_i + (1-B_i)^2 Var(mu)); the marginal likelihood of tau is the \
        product of normal densities with mu integrated out. The reported posterior mean and \
        variance are the exact finite mixture over the declared support (Rubin 1981; prior on tau \
        as discussed in Gelman 2006). A continuous prior is an approximation by its support. The \
        ledger requires the likelihood sources pairwise independent and any prior's data origin \
        disjoint from them. The output is a posterior mean and variance: point-only, no credible \
        interval or calibration claim. Publishes a point only; nothing beyond the estimand and \
        scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EvidenceLedgerPooledInterval,
    states: "Can an interval, posterior or coverage statement be reported for pooled or borrowed \
        evidence? Estimand: The pooled mean of independent (or declared-covariance) study \
        summaries, as a 95% interval. Graph: No graph. Scope: Not applicable. Adjacent interval \
        route of the pooling and random-effects records. Two constructions exist and are reported \
        only as a measured scalar bound to a currently attesting coverage record of exactly that \
        construction: the Wald z interval of the fixed-effect (inverse-variance or \
        declared-covariance) pooled mean, and the Hartung-Knapp-Sidik-Jonkman t interval (k - 1 \
        degrees of freedom, variance floored at the conditional one) of the DerSimonian-Laird or \
        REML random-effects mean, each conditional on the declared study variances being the \
        studies' sampling variances. Legacy records are retained only at their actual measured \
        construction, study-count, generating-family and size coordinates (the original grid has \
        5/10/15/20/25/30 studies and 75/100/200 rows per study); a missing configuration or \
        out-of-scope count/size refuses not_supported. In particular, the absent \
        moderate-heterogeneity5/10/15-study HKSJ rows are not supported by other HKSJ rows. A \
        hierarchical borrowing posterior and an assumption range have no measured construction \
        and refuse; a result registered for accounting only has no numbers, so no interval can \
        logically exist for it. The additive equal-study Gaussian construction uses the \
        unweighted mean of independent marginally Gaussian study estimates sharing a common \
        marginal mean and the study-level Student t interval with k-1 degrees of freedom; unequal \
        unknown variances give conservative coverage at the supported 0.95 level. Independent \
        Gaussian random effects with a common superpopulation mean satisfy this model. Arbitrary \
        unequal fixed means do not. This is a distinct construction, not a relabeling of Wald or \
        HKSJ, and its twelve distinct formal records are allocated only to their actual measured \
        study-count, size and generating-family coordinates. Current HKSJ publication is \
        restricted to the baseline-family measured counts20/25/30. The strong-family5/15 records \
        remain historical candidate evidence and cannot widen publication. The improved explicit \
        equal-study Gaussian workflow earns the original5/10/15 families with its own identity. \
        Publishes an interval; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EvidenceLedgerRandomEffects,
    states: "What is the between-study variance and the random-effects pooled mean of independent \
        study summaries? Estimand: between-study variance and random-effects pooled mean with \
        variance conditional on tau^2. Graph: No graph. Summary data: one estimate and variance \
        per source. Scope: Study-specific true effects drawn from one normal distribution \
        (random-effects model). DerSimonian-Laird moment estimator tau^2 = max(0, (Q - (k-1)) / \
        C) with Q = sum w (y - mu_FE)^2, w = 1/v and C = W - sum w^2 / W, and restricted maximum \
        likelihood tau^2 from the first stationary point of the restricted likelihood above zero \
        (score 1/2 [sum w^2 (y-mu)^2 - sum w + sum w^2 / W], bisected on a doubling bracket). The \
        pooled mean uses weights 1/(v + tau^2); its variance is conditional on the estimated \
        tau^2 and does not carry the uncertainty of tau^2. I^2 = max(0, (Q - df)/Q). For two \
        studies both estimators equal (d^2 - (v1+v2))/2. Independent sources only; the ledger \
        refuses overlapping or unknown sources. Point values only: no interval is claimed. \
        Publishes a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EvidenceLedgerStatisticalPooling,
    states: "What is the minimum-variance linear pooled estimate of study summaries with a stated \
        covariance, and may these sources be pooled at all? Estimand: pooled study effect (fixed \
        effect) and its model-based variance. Graph: No graph. Summary data: one estimate per \
        source and a covariance. Scope: Studies assumed to estimate one common effect (fixed \
        effect); heterogeneity is reported as Q and handled by the random-effects record. \
        Generalized least squares pooling (Aitken 1935) of study estimates y with sampling \
        covariance S: the pooled estimate is 1'S^-1 y / 1'S^-1 1 with variance 1 / 1'S^-1 1; with \
        a diagonal S this is inverse-variance fixed-effect pooling (Borenstein et al. 2009, ch. \
        11). The covariance is validated symmetric positive semidefinite and refused otherwise; a \
        singular covariance has no weights and is refused. Weights may be negative under strong \
        positive correlation and are reported. The ledger supports the pooling only when its \
        sources are pairwise independent (known, disjoint observations) or when a declared \
        covariance with cross terms preserves their dependence; unknown overlap and shared rows \
        declared independent are refused. The result is a point with its model-based variance; no \
        interval or coverage is claimed. Publishes a point only; nothing beyond the estimand and \
        scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CohortSourceInverse,
    states: "Can the weighted cohort-mean contrast of a retained fitted effect model be the \
        forward claim of a finite-action inverse query? Estimand: The cohort-mean contrast as a \
        per-action forward mean and the actions that satisfy the inverse target. Graph: Not \
        applicable: the forward source is a value of the action response; its causal standing is \
        carried by the origin. Scope: The population the source response is stated in; a shifted \
        or transported source carries its receipt and is labelled extrapolative. The cohort-mean \
        contrast tau_bar is a mean of the action response and answers a target mean; it is a \
        point source, so a quantile or probability constraint is refused \
        point_only_law_requested. A cohort declared to be the model's own population is a native \
        source of the cohort record; a cohort from another population under a declared covariate \
        shift is a transported source: it is accepted only with its receipt and explicit \
        acceptance of a transported input, labelled extrapolative, with the model's standard \
        error kept as a diagnostic, and refused identically by every consumer that does not \
        accept it. Exact finite-law arithmetic supplies no interval support; a point source \
        answers a target mean only.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ComposedForwardSource,
    states: "Can a composed mechanism model (linear-Gaussian or finite) supply the per-action \
        forward claim of a finite-action inverse query, and under which conditions? Estimand: The \
        per-action forward mean (or exact law) of the composed model, its origin and the actions \
        that satisfy the inverse target. Graph: Not applicable: the forward source is a value of \
        the action response; its causal standing is carried by the origin. Scope: The population \
        the source response is stated in; a shifted or transported source carries its receipt and \
        is labelled extrapolative. For each candidate action a the composed model gives the \
        interventional response: a linear-Gaussian intervention query supplies its conditional \
        outcome law for outcome coordinates (affine probability and quantile, quadratic expected \
        utility and variance); mean coordinates and mean contrasts stay point estimates. Residual \
        outcome variance is retained separately from parameter uncertainty, which is not \
        propagated; a finite composition supplies the exact law of each action under the caller's \
        coding of outcome levels. A composition with admitted (carried) mechanisms is a \
        transported claim: it is accepted only with the carrying receipt and the explicit \
        acceptance of a transported input, labelled extrapolative, never supported. The inverse \
        query then keeps the actions whose forward value satisfies the target. Exact finite and \
        analytic conditional Gaussian laws supply no parameter interval support; mean coordinates \
        and contrasts answer affine target means only.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ObservationalScenarioInverse,
    states: "Given an observational joint law of covariates and an outcome, how likely is each \
        scenario of a covariate event given an outcome event, and the converse, as an \
        associational description? Estimand: P(E), P(scenario | E), P(E | scenario) and the lift \
        for each scenario cell, with the effective event draws. Graph: Not applicable: \
        associational; no graph and no intervention is used. Scope: The population the \
        observational law is a sample of; no transport is applied. For a supplied aligned \
        observational law (draws with optional importance weights) of a scenario coordinate X and \
        an outcome Y, the event E = {Y in region}: P(E), P(S | E) = P(S and E) / P(E), P(E | S) \
        and the lift P(E | S) / P(E) are Bayes inversions by weighted counting, with the Kish \
        effective sample size of the weights. The result is labelled associational: it does not \
        rank actions and is not an intervention effect. A joint law of X and Y is required (a \
        marginal law or a response curve carries none), the meaning must be observational (an \
        empirical outcome or a posterior predictive), conditioning on the outcome coordinate \
        itself is refused, and an event with no mass is refused. Sampling variability of the \
        ratio estimates is not reported; effective_event_draws is reported and the consistency of \
        the ratios from a sampled law is the only candidate measured claim.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TransportedSourceInverse,
    states: "Can a transported response (a declared point or law, a transported policy value, a \
        transported synthesis) be the forward claim of a finite-action inverse query? Estimand: \
        The transported response as a per-action forward claim and the actions that satisfy the \
        inverse target. Graph: Not applicable: the forward source is a value of the action \
        response; its causal standing is carried by the origin. Scope: The population the source \
        response is stated in; a shifted or transported source carries its receipt and is \
        labelled extrapolative. A transported response with its receipt is a forward source only \
        when the input policy accepts a transported input; the receipt (route, populations, \
        diagram identity, assumptions, extrapolative support) is bound into the origin and \
        re-derived on consume. A transported point answers a target mean and refuses a quantile \
        or probability; a transported law answers them under the same acceptance. The default \
        native-only policy refuses with not_supported. Exact finite-law arithmetic supplies no \
        interval support; a point source answers a target mean only.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawAlignedFunctional,
    states: "What is the expectation of a product or other nonlinear functional of two uncertain \
        inputs, and when may their draws be paired? Estimand: E[g(X, Y)] over the aligned rows. \
        Graph: Not applicable: aligned draws of declared quantities. Scope: Columns of one \
        distribution artifact (one study, provider, stream and snapshot) in one population and \
        regime. E[g(X, Y)] is an expectation under the joint law of (X, Y). Rows of draws are \
        realizations of one joint law only when every input carries the same alignment identity; \
        then the row mean of g converges to the joint expectation (for a product, E[XY] = rho s_x \
        s_y + mu_x mu_y). Pairing the rows of independently sampled marginals by index is the \
        product law and is a different claim; it is refused, as is pairing rows of two different \
        joint laws. A covariance does not determine a nonlinear functional. Publishes a point \
        only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawExceedance,
    states: "What is the probability that a composed quantity exceeds a cutoff, from a \
        known-weight mixture or aligned draws, and what does the Monte Carlo band support? \
        Estimand: The exceedance probability of a composed quantity with its Monte Carlo band and \
        verdict. Graph: Not applicable: the dependence between composed claims is a declared \
        joint-law input, not a graph. Scope: The composed quantity at its composed coordinate \
        under the supplied evidence; every component keeps its own population and regime. For a \
        mixture with known weights w_i of component laws the exceedance probability is the \
        weighted sum of component exceedances with Monte Carlo standard error sqrt(sum w_i^2 \
        var_i); no joint law is needed. For aligned composed draws the exceedance is the \
        exceedance fraction with an Agresti-Coull adjusted Monte Carlo band, and the verdict Act, \
        Withhold or Unresolved concerns Monte Carlo error only (a probability of 1 still has a \
        nonzero band). A posterior reading of the composed quantity is not supported. Every \
        numeric result is labelled uncalibrated_spread.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawComposedInterval,
    states: "Can an interval or posterior statement be reported for a quantity composed from \
        several uncertain inputs? Estimand: The composed contrast (or sum) of two estimates, as a \
        95% normal-approximation interval. Graph: As the joint_law.* records. Scope: As the \
        joint_law.* records. A component interval does not cover a composition, so a composed \
        interval is read only through check_composed_interval, which derives the key from the \
        sealed claim (operation, route, input roles, dependence declaration, construction and the \
        declared number of observations behind the least-supported input) and resolves it against \
        the shipped coverage records; the caller supplies no record. Measured: the normal \
        approximation to the propagated variance of a linear contrast of two estimates, on the \
        linear-moments route with a supplied covariance or declared independence over distinct \
        evidence, and on the aligned-joint-law route, at 95% from 200 observations (200 to 800), \
        on Gaussian and skewed pairs with the covariance estimated from the same rows or draws. \
        Nonlinear operations, mixtures, envelopes and transported pieces have no record and are \
        not supported, a declaration of independence is a premise the library cannot check, and a \
        posterior of a composed quantity is undefined by logic (no prior over the composed \
        quantity exists). The labelled point value under a supported dependence route, or the \
        dependence envelope, is otherwise the result. Publishes an interval; nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawComposedIntervalCheck,
    states: "Does a measured coverage record at the composed coordinate and construction support \
        a composed interval, and what is returned without one? Estimand: None: support decision. \
        Graph: Not applicable. Scope: Not applicable. check_composed_interval reports a composed \
        interval at the claim's own composed coordinate (operation, route, input roles) and named \
        construction, re-derived from the sealed claim at every call. The caller offers no \
        record: the key is derived from the claim and resolved against the shipped coverage \
        records (propagation_chain.joint_law_composed_interval). A measured record at that coordinate, \
        construction, nominal level and evidence size makes the interval calibrated; without one \
        the interval is still reported, annotated with the status that names why (calibration \
        annotates, it never refuses). A record measured at another coordinate or for another \
        construction refuses with the specific detail; an envelope claim has no composed \
        interval. The interval is re-derived from the sealed claim at every check and is not \
        sealed into the artifact; its calibration is annotated from the shipped coverage records.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::HorizonCompositionFunctional,
    states: "What is the spread of a nonlinear composed functional (product, ratio, min, last \
        stage of a chain) of aligned component draws? Estimand: The mean, spread and Monte Carlo \
        standard error of a nonlinear functional of aligned draws. Graph: Not applicable: the \
        dependence between composed claims is a declared joint-law input, not a graph. Scope: The \
        composed quantity at its composed coordinate under the supplied evidence; every component \
        keeps its own population and regime. A nonlinear functional's expectation is not \
        determined by a covariance: it is the expectation under an aligned joint law, so rows \
        g(theta_i) are formed from draws of one alignment and the spread is the n - 1 divisor \
        sample variance with a Monte Carlo standard error and an optional effective size. Draws \
        without a shared alignment identity are never paired by index and a covariance is refused \
        for a nonlinear operation. The result carries the label uncalibrated_spread; an interval \
        candidate (normal, draw percentile of type 6 or 7, marginal) exists for later measurement \
        and reports calibration not_measured. A linear composition across the horizons of one \
        temporal response has a 95% interval (horizon_composition_interval: the composed point \
        value with the spread of the joint replicates at the dispersion of the composed \
        influence; fixed-b normal reference for block-bootstrap replicates, batch-means Student-t \
        reference for block-weight draws), measured by \
        measurement_composition_horizon_measurement from 80 rows and 199 replicates for the \
        cumulative effect and the contrast of two horizons at one dose; it is not sealed into the \
        result, carries no calibration statement, and nonlinear compositions, gapped series and \
        other levels have none. Every other numeric result is labelled uncalibrated_spread.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawLinearSpread,
    states: "What is the spread (variance, standard error) of a linear composition of component \
        estimates, labelled uncalibrated, and which dependence supports it? Estimand: The \
        variance and standard error of a linear composition at its composed coordinate, labelled \
        uncalibrated_spread. Graph: Not applicable: the dependence between composed claims is a \
        declared joint-law input, not a graph. Scope: The composed quantity at its composed \
        coordinate under the supplied evidence; every component keeps its own population and \
        regime. For a linear transform c'theta of component estimates the delta method is exact: \
        Var(c'theta) = c' S c from the supplied covariance S, or from aligned rows when the draws \
        are aligned. Independence is accepted only for distinct evidence declared through the \
        ledger; the same dependence that supports the point value supports the spread, and a \
        correlation range or marginals alone give only the labelled envelope. Shared evidence \
        declared independent refuses evidence_double_counted. The spread carries the label \
        uncalibrated_spread and is not an interval. Every numeric result is labelled \
        uncalibrated_spread.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawTransportedSpread,
    states: "What is the spread of a transported composition of source sampling, target sampling \
        and the transport functional, and which dependence support it? Estimand: The variance and \
        standard error of the transported composition at its composed coordinate. Graph: Not \
        applicable: the dependence between the pieces is a declared covariance or an aligned \
        joint law. Scope: The target population of the transported claim; the source evidence is \
        named in the pieces. A spread of the pieces of one transported claim needs all three \
        pieces named (source sampling, target sampling, transport functional) and their \
        dependence: a covariance for a linear combination, or one aligned joint law of the three \
        pieces (whose population covariance is formed from the aligned rows). Declared \
        independence of pieces that share evidence, an unknown dependence and two of three pieces \
        are refused. The result is labelled uncalibrated_spread. Labelled uncalibrated_spread; an \
        interval of the composition is not supported.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawDependenceEnvelope,
    states: "What values can a functional of two marginals take when nothing is known about their \
        dependence, or when only a correlation range is declared? Estimand: Extreme values of \
        P(X+Y<=t), P(X-Y<=t), E[XY], Cov and Var(aX+bY) over couplings; extremes over a declared \
        correlation range. Graph: Not applicable. Scope: Two marginals of one population and \
        regime; no dependence between them is asserted. Over every coupling of two marginals: \
        P(X+Y<=t) lies between sup_x max(F(x)+G(t-x)-1, 0) and inf_x min(F(x)+G(t-x), 1) and both \
        bounds are attained (Makarov 1982; Rueschendorf 1982); for a function with a nonnegative \
        (nonpositive) mixed second difference the extremes of E[g(X,Y)] are at the comonotone and \
        countermonotone couplings of the marginals' quantile functions (Lorentz 1953; Tchen 1980; \
        Hoeffding 1940; Frechet 1951), so Cov, E[XY] and Var(aX+bY) have exact extremes. The sign \
        structure is verified on the whole atom lattice before a coupling extreme is reported as \
        a bound. A declared correlation range gives the endpoints of quantities linear in rho. \
        The result is an envelope, never a point, interval or posterior, and never a substitute \
        for an aligned joint law. Publishes no inferential quantity; nothing beyond the estimand \
        and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawMixture,
    states: "What are the mean and variance of a finite mixture of uncertain components when the \
        weights are known? Estimand: Mean and variance of the mixture, with within- and \
        between-component parts. Graph: Not applicable. Scope: Components are alternative sources \
        of one quantity in one population and regime. Law of total variance: for a mixture with \
        known weights w_i, E = sum w_i mu_i and Var = sum w_i v_i + sum w_i (mu_i - E)^2. No \
        joint law of the components is needed because a mixture selects one component; unknown \
        weights are refused. Publishes a point only; nothing beyond the estimand and scope is \
        claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawRowPairing,
    states: "Are two propagation inputs independent or pairable by row according to the ledger \
        and their real alignment identities, rather than by strings or draw counts? Estimand: \
        None: a dependence decision. Graph: Not applicable. Scope: Propagation inputs with \
        evidence source ids and alignment identities, and an evidence ledger. A propagation input \
        declared independent is accepted only when the ledger establishes its evidence rows \
        disjoint from the others' (shared rows: evidence_double_counted; undeclared: \
        sampling_dependence_unknown). Rows of separate inputs are pairable only when their \
        alignment identities are equal: the same joint alignment id pairs, different ids are \
        alignment_mismatch and independent marginals are index_pairing_refused, so equal draw \
        counts do not make rows pairable. Publishes no inferential quantity; nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawLinearMoments,
    states: "What are the mean and variance of a linear transform, contrast, sum or weighted sum \
        of uncertain inputs, and which dependence information must be supplied before they are \
        formed? Estimand: Mean and variance of sum a_i X_i under the supplied or aligned \
        covariance. Graph: Not applicable: summaries or aligned draws of declared quantities. \
        Scope: Every input names the evidence it rests on; inputs are combined within one \
        population and regime and no transport is performed. Delta method for a linear map: for Y \
        = sum a_i X_i, E[Y] = a'mu and Var(Y) = a' Sigma a, exact with no approximation; Var(X - \
        Y) = Var X + Var Y - 2 Cov(X, Y). The covariance Sigma is supplied (shared evidence, or \
        an explicit joint moment), computed from aligned draws of one joint law, or is diagonal \
        only for inputs with distinct evidence declared independent. A covariance that is not \
        symmetric positive semidefinite is refused, never repaired. No dependence is assumed when \
        none is declared. Publishes a point only; nothing beyond the estimand and scope is \
        claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawTransported,
    states: "May a transported interval, or the source-sampling, target-sampling and \
        transport-functional pieces of one transported claim, be composed with another claim? \
        Estimand: none: this record is the rule for the transported case; values come from the \
        linear or aligned routes. Graph: As the transported claim's selection diagram; this route \
        does not examine it. Scope: The transported claim's target population and the other \
        claim's population are named by their inputs; calibration is not inherited across \
        targets. A transported interval depends on source sampling, target sampling and the \
        transport functional, and the pieces are dependent when evidence is shared; independence \
        is never assumed for them. The composition needs the aligned draws of one joint law (one \
        alignment identity for every piece) or a supplied covariance between the pieces; a \
        transported interval composed with another claim without either is refused. A component \
        interval does not cover the composition. Publishes no inferential quantity; nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::BinaryMisclassification,
    states: "With a binary outcome misclassified at known or validated sensitivity and \
        specificity, what are the corrected prevalence and risk difference, with the \
        sensitivity/specificity uncertainty propagated and arm-specific error kept separate? \
        Estimand: Latent prevalence and the two-arm risk difference of the latent condition. \
        Graph: Not applicable; the risk difference is a causal contrast only where exposure \
        assignment is identified. Scope: Rates are bound to a population, regime and arm; \
        differential-by-arm is an explicit per-arm declaration, other axes refused. Rogan and \
        Gladen (1978): pi = (p* + Sp - 1)/(Se + Sp - 1). For two exposure arms under \
        non-differential error RD = (p1* - p0*)/J with J = Se + Sp - 1 (Youden's index); the \
        delta-method variance adds RD^2 (Var Se + Var Sp)/J^2 to the binomial sampling variance \
        and keeps the covariance shared rates induce between arms. Differential error uses \
        arm-specific rates from independent validation samples. Refused when J is at or below the \
        declared minimum. NOT inherited: any interval guarantee; corrected proportions are \
        reported unclipped. Publishes a point only; nothing beyond the estimand and scope is \
        claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ClassicalMeasurementError,
    states: "With additive classical measurement error of known or validated variance in a \
        continuous regressor, what is the corrected linear adjusted effect and its standard error \
        including the error-variance uncertainty? Estimand: Coefficient of the latent regressor \
        in E[Y | X, Z] = a + b X + g'Z, and linear functionals of the coefficient vector. Graph: \
        Not applicable to the correction; the corrected coefficient is a causal effect only where \
        the identification layer supports the adjustment set and the linear model. Scope: One \
        population, regime and arm per model; a reliability measured elsewhere applies only under \
        a declared invariance premise (refused here). Carroll, Ruppert, Stefanski and Crainiceanu \
        (2006) ch. 3-4: with W = X + U, U independent of (X, Z, Y) with mean zero and variance \
        sigma_u^2, the naive least-squares slope is attenuated by lambda = \
        Var(X|Z)/(Var(X|Z)+sigma_u^2); the corrected score V(Y - V'b) + S b (S = diag(0, \
        sigma_u^2/k, 0)) has root (M - mean S)^-1 r, which equals regression calibration for a \
        linear outcome model. The standard error is the first-order delta method over the stacked \
        corrected score and the error-variance estimate. Inherited: consistency for a linear \
        model with error-free covariates. NOT inherited: any finite-sample or coverage guarantee, \
        nonlinear outcome models. Publishes a point only; nothing beyond the estimand and scope \
        is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ExternalLatentPosteriorMeasurement,
    states: "Given a latent-variable posterior supplied by an external provider, what is the \
        linear outcome effect of the latent regressor, how far is the provider trusted, and is \
        the provider's own uncertainty propagated? Estimand: Coefficient of the latent regressor \
        in a linear outcome model. Graph: Not applicable; identification of the outcome model is \
        separate. Scope: The posterior is bound to the model's population and regime through the \
        provider contract's quantity coordinates. Regression calibration (Carroll et al. 2006 ch. \
        4): for a linear outcome model E[Y|W] = a + b E[X|W], so the posterior mean substitutes \
        exactly when the posterior does not condition on Y; a single draw adds Berkson noise and \
        attenuates the slope. When the posterior conditions on Y its joint draws are proper \
        imputations and Rubin (1987) combination applies: T = W + (1+1/S) B. NOT inherited: any \
        property of the provider's posterior (it is attested or exact-request verified, never \
        native); the substitution route cannot represent the provider's hyperparameter \
        uncertainty and says so. Publishes a point only; nothing beyond the estimand and scope is \
        claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::MeasuredExposureEffect,
    states: "With an exposure that is misclassified (possibly differently by outcome level), \
        recorded as per-unit probabilities, detected with a covariate-dependent probability or \
        coded repeatedly, what is the causal effect of the true exposure, with the measurement's \
        uncertainty carried through the whole estimate? Estimand: The query's scalar effect of \
        the true exposure. Graph: The query's own graph class; the measured exposure is the \
        query's treatment, the other variables of the graph (or the declared covariates) enter \
        the imputation. Scope: One population and regime; the error rates, detection function or \
        probabilities are declared for it and the imputation conditions on the outcome and the \
        covariates. The declaration gives each unit a likelihood L_ij of what was recorded under \
        latent level j (P(W | X = j, Y) for a misclassified exposure, the detection function for \
        a detected one, the response laws for repeat codings, one for supplied probabilities). \
        The latent level is drawn from its posterior prior_ij L_ij f(y | j, z) / sum, where the \
        exposure model (softmax in the covariates, or the supplied probabilities) and the outcome \
        model (Gaussian, or logistic for a 0/1 outcome) are fitted by EM on a row bootstrap and \
        the measurement parameters are redrawn per draw (Beta posteriors of validation rates, \
        multivariate normal detection parameters, bootstrap refits of the latent class model). \
        Each completed table is estimated by the ordinary engine and the m estimates are pooled \
        by Rubin (1987): total = within + (1 + 1/m) between with Rubin's degrees of freedom for a \
        t interval. The draws are proper multiple imputations only when the imputation models \
        contain the relations the analysis relies on. NOT inherited: coverage, and any property \
        of a misspecified imputation outcome model. Publishes an interval; nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ProbabilisticCategoricalMeasurement,
    states: "With categorical labels assigned under a declared confusion matrix, what are the \
        corrected category proportions, expected counts and category outcome means, with \
        confusion-matrix uncertainty propagated? Estimand: True-category proportions, expected \
        counts, outcome means and contrasts. Graph: Not applicable; category outcome contrasts \
        are associations unless identification supports a causal reading. Scope: One population, \
        regime and arm per confusion matrix; non-differential only. pi = C^-1 p* for a \
        column-stochastic confusion matrix C[observed, true] (the K-category extension of Rogan \
        and Gladen 1978; its K=2 case is the Youden inversion, checked in tests). Observed-class \
        outcome means obey ybar = Q mu with Q[j,k] = C[j,k] pi_k / p*_j. Variance is delta-method \
        over multinomial observed proportions, independent class means and independent confusion \
        columns; the outcome-mean Jacobian is a central finite difference of the exact map. \
        Refused when the 1-norm condition number exceeds the declared bound. NOT inherited: \
        coverage; per-unit calibrated probabilities are not consumed. Publishes a point only; \
        nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RepeatedMeasurementError,
    states: "With replicated error-prone measurements of a continuous regressor, what are the \
        within/between variance components and ICC, and what is the corrected linear adjusted \
        effect with the replicate-variance uncertainty propagated? Estimand: Within variance, \
        between variance and ICC; coefficient of the latent regressor in a linear outcome model. \
        Graph: Not applicable to the correction; causal reading requires identification of the \
        adjustment set. Scope: One population, regime and arm per model; replicates must share \
        the latent value and have independent equal-variance errors. Searle, Casella and \
        McCulloch (1992) ch. 3: one-way random-effects ANOVA estimators MSW and (MSB-MSW)/n0 for \
        unbalanced designs. Carroll et al. (2006) ch. 4: with replicates averaged, the row error \
        variance is sigma_u^2/k_i and the same corrected score applies. The within variance is \
        estimated from the analysis sample's own replicates and its influence function is \
        retained in the covariance (a ratio-of-means linearization, distribution free). NOT \
        inherited: normality-based F intervals for variance components or any coverage guarantee. \
        Publishes a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CertifiedPreferenceAttachedDecision,
    states: "When an action's value is not affine in the declared trade-off parameters (a \
        discount factor, a breakpoint location, a risk attitude) or the criterion is not an \
        expectation, over which parts of the admissible set is each action proven best, and how \
        much of the set is left undecided? Estimand: Per action: the volume fraction of the \
        admissible set where it is proven best, whether it is necessarily or possibly best, and \
        enclosures of its criterion and worst-case regret; the undecided and boundary volume; the \
        certified regions; the verdict under the preference policy. Graph: No graph of its own. \
        Attributes are quantities supplied as aligned joint draws of an analysis, or fixed \
        declared values; across structures, one law per structure under the contract's structural \
        policy. Scope: The target population and horizon the preference contract names; every \
        quantity input carries that scope and its units. The trade-off parameters are declared \
        judgments with named assumptions, not properties of a population. The declared parameter \
        box is covered by sub-boxes, and on each box every action's criterion is enclosed with \
        outward-rounded interval arithmetic: each end is computed with round-to-nearest and moved \
        one representable step outward (two steps for exp and ln, which assumes the platform \
        functions err by less), and weighted sums are widened by 2 (n + 1) eps times the sum of \
        magnitudes so any summation order is enclosed. With a linear form, the parameter-free \
        parts are enclosed once per draw and combined affinely with the parameter intervals, and \
        margins combine expected parts first; otherwise the natural interval extension of the \
        expression is used (Moore, Kearfott and Cloud). Criteria follow the decision layer's \
        definitions: expectation, threshold probability P(U >= t), weighted empirical quantile, \
        largest per-draw regret and expected regret (ranked through expected-utility margins). A \
        box is certified for an action only when its enclosures prove the action better than \
        every admissible rival by more than the tie tolerance on the whole box; a box is never \
        labelled from a point evaluation. Necessarily and possibly best are read from certified \
        boxes (Greco, Mousseau and Slowinski 2008), and worst-case regret over the set (Boutilier \
        et al. 2006) is enclosed: its upper end over every kept box, its lower end over boxes \
        wholly inside the relations and their centre points. Subdivision is deterministic: the \
        undecided box of largest relative volume is split at the midpoint of its relatively \
        widest parameter until every box is decided, the next boxes do not fit the execution or a \
        caller box budget, or every width is at most the minimum fraction of its declared range; \
        undecided volume is reported, not resolved. Linear relations are checked per box with the \
        same arithmetic: a box proven to violate one is dropped, a box neither proven inside nor \
        outside is kept, flagged and counted in full. Reported fractions are volume fractions of \
        kept boxes relative to the declared ranges; they are not SMAA acceptability indices and \
        carry no probability. Hard constraints are evaluated once, independent of the parameters. \
        Across structures, the certified analysis is repeated under the contract's structural \
        policy and unresolved structure mass is reported. Every statement is a proven enclosure \
        over declared assumptions or an explicit undecided remainder; nothing is a probability, \
        an interval estimate or a calibrated quantity. Undecided volume shrinks with the box \
        budget but is never resolved by a point evaluation. A measure share is the weight of \
        supplied parameter points. The rigor checks against dense grids and closed-form switch \
        points were written with the implementation; no independent method review is recorded.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::PreferenceAttachedDecision,
    states: "When each action's value is affine in declared trade-off parameters and the \
        criterion is an expectation, which action is best at every admissible value of those \
        parameters, which can be best at some value, how far can each action fall behind the \
        best, and where does the preferred action change? Estimand: Per action: the range of its \
        expected utility or loss over the admissible preference set, necessarily best, possibly \
        best, worst-case regret and dominance; per pair: the margin range, witnesses and switch \
        value; the verdict under the preference policy (necessarily best, never beaten, \
        preference dependent, maximin, minimax regret, measure choice, tied, report only). Graph: \
        No graph of its own. Attributes are quantities an analysis supplied as aligned joint \
        draws or means, or fixed declared values; across structures, one source per structure \
        under the contract's structural policy. Scope: The target population and horizon the \
        preference contract names; every quantity input carries that scope and its units. The \
        trade-off parameters are declared judgments with named assumptions, not properties of a \
        population. A value model with a linear form gives each action the value v_a(theta) = \
        c_a0 + sum_j theta_j c_aj, where c_aj is the expectation of part j of the linear form \
        (part 0 is the fixed part) under the supplied source: aligned joint draws, or means for \
        parts affine in the attributes. The admissible set is the declared parameter box cut by \
        the declared linear relations. Every reported quantity is then the optimum of a linear \
        program over that set: the range of each action's value and of each pairwise margin; \
        necessarily best (ahead of every rival by more than the tie tolerance at every admissible \
        point, one program per rival); possibly best (best against every rival at one common \
        admissible point, one feasibility program); worst-case regret (the largest of v_b - v_a \
        over rivals b and admissible points, floored at zero); and switches, the pairs whose \
        order changes inside the set, with an admissible point on each side and the switch value \
        when the margin depends on one parameter. These are the necessary and possible relations \
        of Greco, Mousseau and Slowinski (2008) and the max regret of Boutilier et al. (2006), \
        applied to expected utilities of causal quantities in place of fixed criterion \
        evaluations or known outcome utilities; necessarily and possibly best are statements \
        about the best action and are stronger than the paper's pairwise relations. Programs are \
        solved by a bounded working-set primal simplex with Bland's rule, and every outcome is \
        rechecked before it is returned: feasibility and a non-negative least-squares dual fit \
        for an optimum, Farkas multipliers for infeasibility, a feasible improving ray for \
        unboundedness. Expected loss is read smaller-is-better. Expected regret ranks actions as \
        expected utility does at every point, so its verdict comes from expected-utility margins \
        and no regret amounts are reported. A measure share is the weight of a supplied finite \
        set of weighted parameter points, not SMAA's integral over a weight density. Across \
        structures the analysis is repeated under the contract's structural policy; unidentified \
        and unevaluated structure mass is reported and never renormalized. Shape parameters (a \
        parameter inside a kink, a product of parameters, exp or ln), criteria that are not \
        affine in the parameters and the worst case of expected regret are refused and answered \
        by preference_decision.certified. Route choice (preference_route) sends a contract here \
        exactly when the model has a linear form and the criterion is an expected utility, \
        expected loss or expected regret. A set holding value relations (choices learned under \
        shape parameters) is refused here and decided by preference_decision.certified. In the \
        compiled route the members of a CPDAG or PAG atom are weighed by a declared class prior \
        (uniform under a named assumption or keyed by member fingerprint) times the atom weight, \
        enumerated up to a declared exact limit (32) and, above it, drawn uniformly under a \
        uniform measure (clique-picking from an exact count for a CPDAG, circle-endpoint \
        rejection within a budget for a PAG); a sampled decision reports the verdict on the \
        sampled measure with Monte Carlo errors of the margins, or each sampled member's verdict \
        with a one-sided Clopper-Pearson bound on the mass where another action is best, never a \
        verdict over every member, and sampled class masses carry exact Clopper-Pearson \
        intervals, never renormalised. Studies share evidence when they observe the same rows of \
        one table (a projection keeps its source table's rows) or, for studies of different \
        tables keyed in one namespace, the same units; keys that cannot be compared leave the \
        overlap unknown and refuse. A chain joining separately fitted studies is compiled with \
        its family table deferred, its work budget checked at compile, and execution binds each \
        study's posterior moments to it. A range over the preference set is a range over declared \
        assumptions: it carries no probability, no interval and no calibration status, and the \
        statement text never calls it one. The source's sampling uncertainty is not propagated; \
        expectations are read from the supplied draws or means. draw_share_best_everywhere is the \
        weight of draws in which the only never-beaten action is at least as good as every rival \
        at every vertex of the set (vertex enumeration admitted by the execution): a point \
        diagnostic of the supplied law, not a calibrated probability and not an interval. A \
        measure share is the weight of supplied parameter points; it is a probability of \
        preferences only when the supplied measure is one.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ProviderCallbackConsumers,
    states: "May an external provider's output be used as source evidence for a transport, a \
        transported claim be handed to an external consumer, and a callback law be scored by the \
        predictive assessment, each through the interface contract? Estimand: none: connection of \
        declared quantities. Graph: Not applicable. A callback is a declared provider object; the \
        check does not identify. Scope: A callback names the population and regime of its \
        quantity; a consumer connects only for the same population and regime. Carrying it to \
        another population is a declared transport, never an implicit conversion. A callback's \
        output is connected to a consumer exactly when the interface contract accepts the \
        produced port of its declaration for the consumed port (same variable, units, population, \
        regime, horizon, functional, conditioning, transform and semantic identity, support \
        containment, offered operations and uncertainty meaning); a mismatch is refused before \
        the provider is invoked. A transported claim reaches a callback input exactly when the \
        claim's produced port equals the input's declared quantity (population, regime) and \
        declares its evidence. A callback law is offered to the predictive assessment as a \
        provider law with its declared provider identity and trust label exactly when it is \
        replayable, complete and attested or confirmed verified; an accepted sample is scored as \
        its empirical distribution. NOT inherited: any property of the declared populations, \
        equivalence of populations without a declared transport, any interval. Publishes no \
        inferential quantity; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ProviderCallbackLawPosteriorProtocol,
    states: "May a law, posterior or nested callback that Antecedent does not own be asked for \
        its mean, draws, distribution function, quantile function or posterior update, each \
        negotiated on its own, with the answer accepted only as a well-formed law of the declared \
        quantity? Estimand: none: the callback's own declared quantity; no causal estimand is \
        identified. Graph: Not applicable. A callback is a declared provider object; the check \
        does not identify. Scope: A callback names the population and regime of its quantity; a \
        consumer connects only for the same population and regime. Carrying it to another \
        population is a declared transport, never an implicit conversion. A callback declaration \
        is well formed exactly when its provider object identity is complete, its quantity, \
        semantic identity and numeric support are valid, its operation set is non-empty and every \
        operation belongs to its kind (a law or nested callback answers mean, sample, cdf and \
        quantile; a posterior callback answers mean, sample and posterior update), its meaning \
        belongs to its kind, a posterior update is declared exactly with its candidate, prior and \
        observation and with the observation law, a nested callback has an input supplied by a \
        callback and no other does, and the projection to the interface contract is itself valid. \
        Each operation is a distinct provider capability: a requested operation that is not \
        declared is refused and no other operation substitutes. An answer is accepted by \
        validate_output exactly when it has the number and operation of the query, every value is \
        finite and inside the declared support, a distribution function is in [0, 1], \
        non-decreasing in the threshold, zero below the support and one at and above a bounded \
        support's upper end, and a quantile function is non-decreasing in the level; an accepted \
        answer is a well-formed object of the declared quantity and nothing about the provider's \
        numerical truth. The reference Gaussian callback is compared with tabulated \
        standard-normal values and the conjugate-normal posterior mean. NOT inherited: numerical \
        correctness of any provider, any interval, posterior guarantee, joint law, identification \
        evidence or native trust. Publishes no inferential quantity; nothing beyond the estimand \
        and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ProviderCallbackPortableResult,
    states: "Can a callback result be carried to another process as a declaration and a portable \
        output, consumed with every identity recomputed and every bound checked, resumed only by \
        a supplied compatible provider, and otherwise recorded as an unavailable stage while the \
        historical result stays inspectable? Estimand: none: transport of a declared callback \
        result. Graph: Not applicable. A callback is a declared provider object; the check does \
        not identify. Scope: A callback names the population and regime of its quantity; a \
        consumer connects only for the same population and regime. Carrying it to another \
        population is a declared transport, never an implicit conversion. callback_result_v1 \
        holds the declaration as the interface-contract wire plus its execution facts, the \
        request (query values as bit patterns), the stage (computed or unavailable), the output \
        as little-endian IEEE words, a standing and its identities. A consumer rebuilds the \
        declaration, requires the stored contract to be the declaration's own projection, \
        recomputes the declaration, request, output and artifact identities, re-runs the output \
        check against the declared support and recomputes the standing; it refuses any change a \
        reseal does not repair (a dependency version, the replay contract, the provider, the \
        seed, a value), a stored native trust level, a malformed stored law and every collection \
        above its bound. Resume imports the historical result and answers a request only through \
        a supplied provider that is the declared object (reuse under the replay contract, or \
        recomputation); with no provider the stage is recorded unavailable. The artifact is not a \
        promise that a closure runs elsewhere. NOT inherited: numerical truth of the stored \
        output and any interval or native trust. Publishes no inferential quantity; nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ProviderCallbackReplayPolicy,
    states: "When may a stored answer of a callback be reused for a request, when must it be \
        recomputed, and when is the request refused: for deterministic pure, seeded stochastic, \
        stateful and side-effecting callbacks, with dependencies changed, a provider replaced or \
        hidden state changed? Estimand: none: reuse and execution policy; no estimand. Graph: Not \
        applicable. A callback is a declared provider object; the check does not identify. Scope: \
        A callback names the population and regime of its quantity; a consumer connects only for \
        the same population and regime. Carrying it to another population is a declared \
        transport, never an implicit conversion. Reuse is a predicate on identities, with no \
        provider in scope. A stored result answers a request exactly when the dependency \
        declaration is complete, the declaration identity (which binds every dependency version \
        and the provider request) and the request identity (which binds the query as bit \
        patterns, the seed unless the callback is deterministic, the digest of every supplied \
        input and the idempotency key) are equal, and the replay contract supports it: a \
        deterministic or seeded result is reused; a stateful result is reused only when the \
        callback exposes a state identity through the protocol and it equals the stored one; a \
        side-effecting result only under a declared idempotent contract with the same key. An \
        opaque or undeclared dependency set gives no stable identity: the result is recomputed, \
        or refused for a side-effecting callback, never reused. Stochastic callbacks draw from a \
        stream determined by the master seed and the semantic stream identity alone. A \
        side-effecting callback is invoked only with an explicit opt-in, never while planning or \
        verifying, and never retried outside its declared idempotent contract; a stateful \
        callback is not invoked while verifying. A result is supported-external only when \
        replayable, complete and attested or confirmed verified; otherwise it is diagnostic. NOT \
        inherited: that a declared dependency set is complete, that a provider honours its stream \
        or reports its state truthfully, any interval or native trust. Publishes no inferential \
        quantity; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationAdjusted,
    states: "Can checked adjusted regression retain its actual fit and covariance for supported \
        contrasts, fixed-row target standardization, utility changes and point predictions, while \
        invalidating changed model/data/causal roles and explaining real work? Estimand: Declared \
        response-scale mean contrasts or conditional point predictions under the fitted \
        parametric model; covariance is a diagnostic conditional on the declared target row law. \
        Graph: Fully observed static DAG; one or multiple joint treatment roles, one outcome and \
        a checked common adjustment set. No latent graph, temporal regime or external provider is \
        supported. Scope: Observed finite complete row snapshot; target weights over those same \
        rows are supplied fixed-law declarations with dependency variables limited to checked \
        adjustment roles. No new target rows, unknown population transfer or target sampling \
        variance is inferred. Sufficient joint backdoor criterion on a fully observed static DAG: \
        no common adjustment variable is a descendant of any joint treatment, and every treatment \
        is d-separated from the outcome given the set after removing outgoing arrows from all \
        intervention roles. The identification crate retains the checked certificate. Existing \
        joint OLS/dummy-coded engines and the shared GLM solve/Fisher covariance primitives \
        supply retained coefficients and full covariance. Numeric requests are restricted to \
        per-coordinate observed ranges with exact binary action states; categorical requests \
        require populated declared levels and reference coding. This is a parametric mean-model \
        contract under declared model validity, not verification of joint/conditional positivity \
        or an outcome joint law. Conditional supplied row weights may standardize the fitted \
        response only over retained rows and declared adjustment dependencies. Shared stage \
        identities bind causal roles, graph, complete row snapshot, design, support, \
        link/coding/fit settings, selected contrast, target and utility; incompatible changes \
        refit or refuse. Reported analytic SEs remain not_measured diagnostics. Analytic standard \
        errors preserve producing assumptions and calibration not_measured. No confidence \
        interval, coverage record, calibrated guarantee or portable refitting state is added.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationBayesian,
    states: "Can the original checked bayesian engine retain compatible executed state and \
        independently replay its actual result? Estimand: Observed fixed DAG with the original \
        Gaussian linear or declared quadratic-basis causal ATE engine; bounded coefficient prior, \
        known residual variance or NIG as supported by the original engine. Graph: Observed fixed \
        DAG with the original Gaussian linear or declared quadratic-basis causal ATE engine; \
        bounded coefficient prior, known residual variance or NIG as supported by the original \
        engine. Scope: One observed target population. Native source posterior transfer binds an \
        independently replayed full source snapshot; known identical source/likelihood content is \
        refused. No partial-overlap guarantee without unit identifiers. Original checked \
        preparation and original conjugate Gaussian/basis engine issue the actual posterior. \
        Retention and summary never create new draws. A changed likelihood/configuration \
        invalidates numerical state while compatible causal proof is retained. Source transfer is \
        admitted only through a bounded capsule embedding source raw data, checked source \
        graph/query/configuration and original posterior artifact: fresh verification reruns the \
        source posterior and compares its complete artifact before the target uses it. Known \
        same-content source/target likelihood is refused before work; absence of partial overlap \
        identifiers cannot establish independence. Selected joint transport remains a separate \
        measurement-internal candidate, not a public calibrated transport support. Point-only \
        causal estimates and not_measured diagnostics. No new coverage or posterior guarantee.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationComposite,
    states: "Can one actual retained native response and two real attested providers execute a \
        supported mean decision with one shared measured dependency receipt, selective \
        invalidation and fresh revalidation? Estimand: Supported finite affine mean-response \
        utility with ordered native/foreign alternatives; selected foreign fallback remains \
        separately exercised by the original kernel-support fixture. Graph: Selected finite \
        front-door ADMG T→M→Y with T↔Y, original ordinary ID and empirical whole finite factors. \
        Scope: Same exact original native/external response coordinates and declared target \
        population; all three original providers and evidence standing preserved. The original \
        checked finite native engine supplies real producing state and its original execution \
        context. Two real foreign mean callbacks execute under their original external program \
        and policy contracts. All three inputs enter the original supported composition boundary \
        as ordered alternatives, preserving native versus externally attested standing. One \
        shared original RecalcPlan/receipt accounts for actual native factors/integrations, \
        branch-specific provider entries and terminal decision work. Utility-only changes do no \
        provider/native work; one foreign request mutation invokes only that provider plus the \
        original decision; native data changes refresh original native factors while compatible \
        providers remain retained. Failed transactions leave prior native/provider/decision state \
        usable while attempted side effects remain recorded. Fresh-process replay explicitly \
        reexecutes supplied raw native requests and compatible supplied callbacks, and \
        independently consumes the original receipt. This finite mean workflow does not create a \
        joint law, arbitrary callback runtime or calibrated ranking guarantee. Point-only native \
        and attested mean estimates, not_measured uncertainty. No joint distribution, inferential \
        interval, posterior-decision or study-ranking support is inferred from shared execution.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationDesignSpecific,
    states: "Can the checked design analysis retain compatible executed state, invalidate only \
        changed dependencies, and independently consume its results? Estimand: Existing checked \
        IV2SLS, sharp linear RD and linear front-door design-specific study engines. Graph: \
        Existing checked IV2SLS, sharp linear RD and linear front-door design-specific study \
        engines. Scope: Declared IID raw study rows and checked IV/exclusion, RD window or \
        front-door mediator assumptions. Existing checked IV2SLS, sharp linear RD and linear \
        front-door design-specific study engines. Original dependency binding and immutable \
        retention use the shared planner over the existing checked engines. Actual component \
        observers establish work performed; a receipt supplies no executable state. Point-only \
        causal estimates and not_measured diagnostics. No new coverage or posterior guarantee.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationDoublyRobust,
    states: "Can checked DML AIPW and DR-Learner retain their own marginal scores and CATE model \
        for compatible target/utility operations and point prediction, while measuring actual \
        work and refusing unavailable state? Estimand: Marginal binary AIPW mean contrasts under \
        fixed same-row targets; separate final-stage conditional model point predictions. Graph: \
        Fully observed static DAG, one binary treatment and mean outcome, checked \
        adjustment-shaped identification. No latent, temporal, design-specific or external \
        provider contract. Scope: IID observed complete-case rows, untrimmed AllObserved score \
        population. Supplied fixed same-row target weights name only adjustment dependencies and \
        retained row order. Model-point predictions follow the retained ordered feature schema; \
        no new-population causal or uncertainty support. Existing checked preparation identifies \
        a binary mean effect and selects its adjustment set before the existing cross-fitted DML \
        AIPW or DR-Learner engine runs. The untrimmed marginal per-arm AIPW score, complete-case \
        row IDs, folds, overlap and nuisance learner/seed declarations bind same-row retargeting. \
        The final-stage CATE predictor is a distinct model-point object and supplies neither \
        marginal scores nor sampling covariance. Partially linear DML, trimmed scores and \
        unsupported targets cannot be substituted. The shared planner preserves dependency \
        identities; changed data, causal roles, learner/fold/RNG declarations recompute or \
        refuse. Executing learner counters distinguish nuisance fold fits and final-stage model \
        fitting. Analytic covariance remains a not_measured diagnostic. No new interval, coverage \
        or CATE inference support. Producing assumptions and calibration not_measured survive \
        selective reuse and export.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationFrozenScores,
    states: "Can the cell-saturated AIPW route be recalculated selectively with the fits counted \
        by the estimator's own instrument, and can a fresh session resume from a frozen-score \
        artifact alone and retarget it with zero fits while refusing everything that needs data \
        or a fit? Estimand: cell-saturated AIPW interaction or cell contrast and cross-fitted \
        AIPW average effect under selective recalculation and frozen-score retargeting. Graph: No \
        new graph is identified: the planner compares declared stage identities and the executor \
        runs the existing cell-saturated AIPW estimator for jointly intervened binary treatments \
        under the caller's graph and declared adjustment set, screened against descendants of the \
        treatments. The retarget support and the declared inputs are caller declarations, \
        recorded and never verified here. Scope: The source population, the target population and \
        its row weights, the row design and the treatment grid remain separate declared stages; a \
        target change is a reweight of frozen scores only when the retarget route is declared \
        supported, and a resumed retarget is valid only over the frozen row ids. Acceptance \
        boundary (all counts are exact integers read from \
        antecedent_estimate::cell_aipw::count_cell_model_fits, the estimator's own thread-local \
        instrument, which counts each multinomial propensity and per-cell outcome regression that \
        actually completed, and cross-checked by measuring the call from outside). The cell route \
        drives the cell-saturated AIPW interaction contrast over two binary treatments. A first \
        run does 5 folds x (1 propensity + 4 cell regressions) = 25 fits, 1 identification (the \
        declared-adjustment descendant screen), 1 score build, 1 reweight and 1 decision, equals \
        an independent fit-and-summarize, and reuses nothing. A utility-only change recomputes \
        only the decision: 0 fits and an unchanged law. A compatible target-weight change under a \
        supported retarget reweights the frozen cell scores: 0 fits, 1 reweight and 1 decision, \
        equal to an independent rerun; without a retarget support it refits. Changed outcomes, \
        fold seed, graph or adjustment set refit a whole number of 25-fit sets and a changed \
        graph or query re-identifies. Portable resume: a ScoreResumeSession is built only from a \
        frozen-score artifact (cell scores or cross-fit AIPW scores frozen by \
        freeze_crossfit_scores) and holds no data and no fitted model. Its one supported \
        operation is retarget over the SAME row ids, with zero fits, equal to the live retarget; \
        an unchanged request reproduces the first run's law; every request that needs data or a \
        fit (a changed outcome, folds, graph, adjustment, row design, data snapshot or new rows) \
        is refused with Unavailable { missing: Data } (recalc.unavailable_data) before any work \
        and leaves the session unchanged; a different row id list or weight count is refused \
        (recalc.row_ids_mismatch, recalc.row_count_mismatch). A requested data snapshot that \
        differs from the frozen one makes the score artifact Unavailable rather than reused. \
        Resealed or foreign artifact bytes are refused at resume (recalc.frozen_scores_rejected, \
        frozen_scores.identity_mismatch). This record grants no interval, coverage or probability \
        support. Claim policy: the supported claim is the counted work and the point law and net \
        benefit of the existing AIPW routes. The law standard error is a reported diagnostic \
        labelled calibration 'not_measured'; no interval is produced. Limits to state: a resumed \
        receipt is a verified in-process record, not a sealed artifact, because the \
        recalc_receipt_v1 format refuses a derived stage reused in a fresh process; and \
        ResumeContext cannot express 'scores bound, data absent', so the resume path plans under \
        supplied_data = true as a flag standing for the artifact-bound snapshot identity and \
        every other request is refused with the plan made under supplied_data = false.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationFrozenScoresArtifact,
    states: "Can the frozen cross-fitted or cell AIPW score table of one run be exported as a \
        portable, identity-bound artifact that a fresh consumer verifies by recomputing its fit \
        identity and artifact identity and that carries scores but no data and no model? \
        Estimand: portable record of frozen cross-fitted or cell AIPW scores. Graph: No graph is \
        identified: the artifact carries scores and stage identities for one workflow and checks \
        their consistency only. Scope: Populations, data and the treatment grid appear only as \
        opaque per-stage own-input digests and the bound snapshot digest; the artifact neither \
        resolves nor interprets them. Row ids are the frozen complete-case row index. A \
        frozen_scores_v1 artifact stores the score columns, held-out propensities, observed cells \
        and outcomes, row ids and fold ids as bit-exact plain data, the estimator identity (the \
        nuisance provenance label), the fit identity (the effective identity of the \
        score-artifact stage that produced the scores), the data snapshot digest, the producing \
        workflow's own-input stage digests, the input row count and one BLAKE3 identity over all \
        of it that is independent of the order the stage declarations were supplied in. A \
        consumer trusts none of the stored table: it checks the format bounds (bytes, rows, \
        columns, values and stages) and the table shape, recomputes the fit identity from the \
        stored stage digests, requires the stored snapshot digest to be the declared one and \
        recomputes the artifact identity; an edit of any of them is refused \
        (frozen_scores.identity_mismatch) even when the container is resealed, and a consumer \
        that retained the identity independently also refuses a consistently resealed artifact of \
        another run. The artifact decides nothing and computes nothing: it carries scores, and no \
        estimate, interval or coverage claim. Claim policy: the artifact makes no estimate and no \
        interval claim; its content is scores, stage digests and identities.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointBayesianRecalculation,
    states: "Which model-conditional target-effect inspection values and verified work follow \
        from checked joint source and target recalculation? Estimand: Candidate mean, standard \
        deviation and empirical quantile inspection summaries, decision projection and \
        actual-work receipt. Graph: Fixed DAG with checked source and target transport \
        declarations. Scope: The retained execution target or specified transport population \
        under its original scope. Checks the fixed-DAG transport question and configured Gaussian \
        likelihood and priors, reuses identical retained stages, and commits the verified \
        actual-work receipt before returning the candidate projection. Model-conditional \
        candidate inspection; retained empirical quantiles do not confer measured transport \
        standing.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationSelective,
    states: "Can a causal workflow be recalculated selectively, reusing the stage artifacts whose \
        declared inputs and upstream identities are unchanged, recomputing only what changed, \
        refusing what a fresh process cannot supply, and proving the reuse by counted \
        cross-fitted fold fits rather than by the plan alone? Estimand: stage reuse plan and \
        cross-fitted AIPW average effect with a net-benefit decision under selective \
        recalculation. Graph: No new graph is identified: the planner compares declared stage \
        identities, and the executor runs the existing identify-and-estimate route for a binary \
        treatment under the caller's accepted graph and adjustment set. The retarget support and \
        the declared inputs are caller declarations, recorded and never verified here. Scope: The \
        source population, target population and its row weights, the row design and the \
        treatment grid are separate declared stages; a target change is a reweight of frozen \
        scores only when the retarget route is declared supported and the weights are a supported \
        function of the adjustment set. Acceptance boundary (all counts are exact integers). The \
        executor drives the cross-fitted AIPW average effect with 5 folds and 2 nuisance sets, so \
        a first run does 1 identification, 10 fold fits, 1 score build, 1 reweight and 1 decision \
        and reuses nothing. A utility-only change recomputes only the utility input and the \
        decision: 0 identifications, 0 fold fits, 0 score builds, 0 reweights, 1 decision, with \
        the law bit-identical. A compatible target-weight change under a supported retarget \
        recomputes the target population, the law and the decision with 0 fold fits and 0 score \
        builds, 1 reweight and 1 decision, equal to an independent rerun; without a declared \
        retarget support the same change recomputes the score artifact (a refit), and an \
        incompatible target is refused at the law with the decision blocked. Changed folds or \
        RNG, new outcomes, or a changed graph, query or regime recompute exactly the stages \
        downstream of the changed input, and for every stage the plan names the dependency that \
        determined its status. A change to one external study invalidates only that study's \
        provider request, prior and the decision. In a fresh process no derived stage is reused \
        unless portable scores are supplied and then never the law or the decision; a missing \
        fit, data snapshot or provider is refused naming which; an off-grid or unsupported \
        request is refused (naming a separately supported route when one exists). The per-call \
        batch cache is not a persistent fit cache: a second session fits again. This record \
        grants no interval, coverage or probability support. Claim policy: the supported claim is \
        the plan table and the counted work, plus the point law and net benefit of the existing \
        AIPW route. The law standard error is a reported diagnostic labelled calibration \
        'not_measured'; no interval is produced.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationStaticResponse,
    states: "Can the checked static analysis retain compatible executed state, invalidate only \
        changed dependencies, and independently consume its results? Estimand: Finite identified \
        ADMG response grids and bounded multi-source transport with exact discrete source laws. \
        Graph: Finite identified ADMG response grids and bounded multi-source transport with \
        exact discrete source laws. Scope: Declared finite populations, source regimes and \
        snapshot-bound exact laws; empirical CPT complete-case row identities. Finite identified \
        ADMG response grids and bounded multi-source transport with exact discrete source laws. \
        Original dependency binding and immutable retention use the shared planner over the \
        existing checked engines. Actual component observers establish work performed; a receipt \
        supplies no executable state. Point-only causal estimates and not_measured diagnostics. \
        No new coverage or posterior guarantee.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationTemporal,
    states: "Can the original checked temporal engine retain compatible executed state and \
        independently replay its actual result? Estimand: Observed five-variable binary \
        longitudinal DAG S0,A1,L2,A2,Y; selection confined to unconfounded root S0, invariant \
        remaining mechanisms, two actual intervention periods. Graph: Observed five-variable \
        binary longitudinal DAG S0,A1,L2,A2,Y; selection confined to unconfounded root S0, \
        invariant remaining mechanisms, two actual intervention periods. Scope: Whole measured \
        source-unit histories and supplied normalized target initial-state law. Source empirical \
        joint and exact initial target marginal retain distinct provider origins. Unit IDs and \
        complete paths bind empirical state; no new unsupported horizon extrapolation. For a DAG \
        with root S0 and selection only into S0, invariant remaining mechanisms make source \
        P(S0,Y|do(A1,A2)) conditional on supported S0 invariant. Existing general ID checks the \
        actual observational source intervention joint; a binder relabels only actual \
        observational leaves to the real source regime while preserving all algebra. Dividing \
        that checked joint by the positive source S0 marginal and mixing the supplied target S0 \
        law identifies the target response. The exact native source expression/root and bound \
        executable expression/root are exported and independently replayed from raw whole units. \
        New intervention sequence/data invalidates required mechanism work; compatible initial \
        law and utility changes reuse source factors/proof. Bound5-node source identification is \
        fixed-input preflight/postcheck, not an incrementally charged generic search. Whole-unit \
        bootstrap interval is a separate not_measured internal candidate; public dependent \
        inference is not supported. Original checked point/source execution remains point-only. \
        Named response and paired-effect 95% endpoints resolve their own four original5c measured \
        records with current main-source bit-identical replay attestation. No covariance, source \
        artifact, arbitrary graph, initial law or history regime inherits interval standing. \
        Exact n64..256, complete16 binary histories, original checked two-step source/proof and \
        initial law(.3,.7), B500,min_units20,max_failed_fraction.05; response studentized, paired \
        effect studentized/percentile/basic only.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::BridgeIntervalThreshold,
    states: "Can the aligned draws of a posterior or a predictive law be carried across a bridge, \
        with the mapping's own uncertainty and its dependence on the source declared, so that the \
        bridged quantity is again aligned draws? Estimand: The aligned draws of the target \
        quantity under the declared bridge assumptions. Graph: As \
        scientific_bridge.typed_bridges. Scope: As scientific_bridge.typed_bridges. The draws are \
        about the contract's source quantity in its population and regime; a bridge established \
        elsewhere carries its transportability premise. Adjacent variant of \
        scientific_bridge.typed_bridges. A bridge of draws maps each row of an aligned joint draw \
        table, so row i of the bridged table is the image of row i of the source table and every \
        other column keeps its pairing; the alignment identity of the table is the source's. An \
        exact map (identity or declared affine) maps each draw. A declared affine map with \
        uncertain coefficients draws its intercept and slope jointly from their declared normal \
        law, conditionally on the source draw through the declared covariance of the slope and \
        the source estimate; the source's spread comes only from its draws and the mapping's only \
        from the mapping, and the moments of the result are those of a + b M for the trivariate \
        covariance [[Va, d, 0], [d, Vb, c], [0, c, V]], which is the first-order delta-method \
        variance of BridgeContract::propagate_affine_uncertainty (exact for a normal mapping \
        law). A trial-level line draws its coefficients from the Student-t law of its \
        least-squares fit on k - 2 degrees of freedom (a scale mixture, with the trial residual \
        added for a predictive law) and is supported only for draws inside the validated range. A \
        measurement correction draws sensitivity and specificity from Beta laws of their declared \
        means and variances, conditioned on the recorded prevalence being attainable. A mapped \
        table is read as an uncalibrated spread; an interval is published only through the \
        measured-coverage gate of a bridged mean and otherwise refused. A fixed affine map \
        transforms each estimator replicate with its row weight. An estimated trial line is \
        refitted on validation-trial pairs sampled independently or jointly with the declared \
        source mean. A fixed vector map evaluates every coordinate of a weighted observed or \
        predictive outcome row together. Publishes no inferential quantity; nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ScientificBridgeInterval,
    states: "Can an interval, posterior or coverage statement be reported for a bridged claim? \
        Estimand: The value of the target quantity under the declared bridge assumptions, as a \
        95% interval carrying the source claim's declared standard error through the mapping. \
        Graph: As scientific_bridge.typed_bridges. Scope: As scientific_bridge.typed_bridges. \
        Adjacent variant of scientific_bridge.typed_bridges. The interval of a bridged value is a \
        scoped statement built from two sampling uncertainties and none other: the source claim's \
        declared standard error (supplied with the claim; a declared point value states none) \
        carried through the mapping, and the mapping's own estimation uncertainty (the prediction \
        error of the trial-level line over k validation trials, Student-t with k-2 degrees of \
        freedom; the declared variances of the sensitivity and specificity by the delta method). \
        An identity or declared affine map is an exact monotone transform of the source interval \
        and adds nothing to measure. It is published for the estimating mappings only where a \
        current attesting coverage record measured that construction at the bridge kind, mapping, \
        direction and validated trial count (or validation units), resolved from the shipped \
        coverage table and never declared by a caller. The declared assumptions of the bridge \
        stay unresolved obligations the interval does not discharge, and invariance across \
        populations is a declared premise. An unscoped request, a posterior and a joint law are \
        refused with a typed reason; an interval with no source standard error is refused naming \
        it. Measured against known generators: a linear trial-level relation with 15 to 40 \
        validation trials (source standard error 0.1, residual sd 0.15, prediction interval of a \
        new trial's terminal effect) and a binary-misclassification correction with sensitivity \
        0.9 and specificity 0.8 estimated from 100 to 400 validation units each (latent \
        prevalence 0.2 and 0.5). A latent prevalence of 0.02 is a named boundary and supports \
        nothing. Identity and declared affine maps are exact monotone transforms of the declared \
        source interval and need no record: their level is the source interval's own. The trial \
        effects are treated as exact points, the declared assumptions stay unresolved obligations \
        and invariance across populations is a declared premise.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::IdentifiedSetBridge,
    states: "Under which declared assumptions does a claim about one quantity answer a question \
        about another (a latent construct and its measured outcome, a stated preference and \
        realized behavior, a surrogate and a terminal outcome, a predictive quantity and a causal \
        quantity, a model parameter and an intervention response, a endpoint and a decision \
        utility), and which substitutions refuse? Estimand: The value of the target quantity \
        under the declared bridge assumptions. Graph: Not applicable to the bridge itself. The \
        predictive-to-causal bridge consumes an identification (adjustment set, exchangeability, \
        positivity, consistency) established or declared by the identification layer; the bridge \
        records it as a named assumption and does not check it. Scope: Each bridge names the \
        population and regime its evidence was established for. A claim about another population \
        or regime is bridged only under a declared transportability premise for exactly that \
        transport; the source and target quantities are about one population, and the regime \
        changes only where the bridge kind is a predictive-to-causal or parameter-to-response \
        bridge. A bridge is a declared derivation of one quantity's value from another's, \
        conditional on assumptions the contract lists; the library proves none of them. (1) \
        Latent construct and measured outcome: for a binary indicator of sensitivity Se and \
        specificity Sp the recorded prevalence is p* = Se p + (1 - Sp)(1 - p), so p = (p* + Sp - \
        1)/(Se + Sp - 1) when Se + Sp - 1 > 0 (Rogan and Gladen 1978), and the forward map is p*. \
        (2) Surrogate and terminal outcome: when trial-level treatment effects satisfy Delta_T = \
        alpha + beta Delta_S, the least-squares line over validation trials predicts the terminal \
        effect of a trial from its surrogate effect inside the range the trials covered, and the \
        trial-level coefficient of determination measures the association (Buyse et al. 2000; \
        Prentice 1989 for the definition of a surrogate). (3) Predictive quantity and causal \
        quantity: under conditional exchangeability, positivity and consistency given a declared \
        adjustment set Z, the Z-standardized predictive functional equals the interventional one \
        (Pearl 1995, back-door adjustment); a value already standardized under that \
        identification is carried unchanged. (4) Parameter and response, stated preference and \
        behavior, endpoint and utility: an affine map of a mean is exact for the mean of the \
        mapped quantity because expectation commutes with affine maps; an unchanged value under a \
        declared linkage is an assumption, not a derivation. NOT inherited: individual-level \
        surrogacy, any interval or prediction interval for the bridged value, any property of the \
        declared assumptions (carried as unresolved obligations), invariance of a relation across \
        populations (a declared transportability premise, Pearl and Bareinboim 2014) and a \
        nonlinear map of a mean as the mean of the mapped law. A fixed affine map on a closed \
        identified interval has sharp extrema at its endpoints, including a reversed order for a \
        negative slope and a singleton for a constant map. Publishes a point only; nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::LongitudinalJointSensitivity,
    states: "How does the 11 versus 00 schedule contrast and threshold decision change over a \
        joint region of longitudinal treatment selection and final-outcome MNAR departures under \
        common subject sampling? Estimand: Assumption range and paired simultaneous sampling band \
        of the schedule mean contrast; optional threshold decision on both. Graph: Two binary \
        treatments with recorded binary baseline and intermediate histories and one scalar final \
        outcome. Scope: One named independent-subject population, with the 11 versus 00 treatment \
        schedule contrast in the final outcome's declared unit. A sequential additive conditional \
        potential-outcome selection contrast at each treatment decision and a final additive \
        conditional pattern-mixture mean shift identify an affine schedule contrast by nested \
        conditional total expectation. A rectangular region has exact extrema at its corners, and \
        the absolute bootstrap difference of two affine fits has its supremum at a corner. \
        Sampling coverage is nominal and calibration uses only current records for the \
        source-fixed design declaration and exact registered method and level. The threshold is \
        compared jointly after projecting the band onto both endpoints. The assumption range \
        itself has no probability.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::MechanismDiscrepancyDiagnostic,
    states: "Do an independent source sample and an independent target sample, on comparable \
        scales, show a detectable difference between the linear conditional mechanism of one node \
        given its parents, and which coefficient differences could this comparison have detected? \
        Estimand: Wald test of equal linear conditional-mechanism coefficients between \
        independent source and target samples, with per-coefficient minimal detectable \
        differences. Graph: No graph is identified: the diagnostic compares the linear \
        conditional mechanism of one declared node given its declared parents between two \
        samples; it informs only a selection node on that node and does not identify, orient or \
        test a graph. Scope: Source and target are separate named samples recorded on the same \
        units, coordinates and protocol id; the node, parents, units and protocol id are part of \
        the identity. Independence of the two samples is declared and refuses when units are \
        shared or dependence is unknown. For a node V with parents pa (names, units and one \
        measurement protocol id declared per sample) each of two INDEPENDENT samples is \
        summarized by n, X'X, X'y and y'y (p = 1 + |pa| design columns, residual degrees of \
        freedom n - p of at least 2) and fitted by OLS, b = (X'X)^-1 X'y, s2 = RSS/(n - p), Vhat \
        = s2 (X'X)^-1. The null is that ONE linear coefficient vector E[V | pa] is shared by the \
        source and the target; the intercept is always fitted and whether it enters the \
        comparison is declared. With d = b_target - b_source over the compared coefficients the \
        Wald statistic is W = d' (Vhat_s + Vhat_t)^-1 d, referred to chi-square with df equal to \
        the number of compared coefficients; the per-coefficient breakdown reports d_j, se_j = \
        sqrt(Vhat_s,jj + Vhat_t,jj), the two-sided normal p-value and its Holm adjustment. The \
        minimal detectable difference of coefficient j is (z_{1-alpha/2} + z_{power}) se_j at the \
        declared alpha and power (normal quantiles by bisection on erfc; 1.959964 and 0.841621 at \
        0.05 and 0.8). Anchors: x = [0,1,2,3] and y_s = [1,3,2,4] give b = [1.3, 0.8], s2 = 0.9 \
        and Vhat = [[0.63,-0.27],[-0.27,0.18]]; a target y_s + 0.5x compared on the slope alone \
        has W = 0.25/0.36 on df 1 with p = erfc(sqrt(W/2)); a target y_s + 0.5 + 0.5x compared on \
        both coefficients has W = 25/6 on df 2 with p = exp(-25/12), slope se 0.6 and minimal \
        detectable slope difference 2.801585 x 0.6; identical samples give W = 0 and p = 1 \
        exactly; the two-parent frozen data of the vector-treatment cell give the slope-block \
        statistic (9 + 3 + 2.25)/(72 x 3.25/18). Non-rejection NEVER certifies invariance: \
        non_rejection_certifies_invariance is false on every result and the caveat and the \
        minimal detectable differences travel with it. The test informs only a selection node on \
        the node itself and is a linear-Gaussian-mean diagnostic. Incomparable measurements (a \
        different node, parent set, unit or protocol id, or a blank declaration) refuse, and \
        shared units or an unknown dependence refuse because the summed covariance is valid only \
        for independent samples. Every statistic, standard error, p-value and minimal detectable \
        difference is a diagnostic labelled calibration not_measured; no interval, coverage or \
        invariance support is granted. Claim policy: the statistic, degrees of freedom, p-values, \
        Holm-adjusted p-values, standard errors and minimal detectable differences are \
        diagnostics labelled calibration 'not_measured' (inference claim \
        asymptotic_wald_calibration_not_measured). No interval is produced and no claim that the \
        mechanism is invariant is made: failing to reject is attached to the minimal detectable \
        differences, never to invariance.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RetainedMediationComponentEValueRange,
    states: "Vector E-value sensitivity of retained mediation effects in their respective \
        standardized outcome scales. Estimand: Vector E-value sensitivity of retained mediation \
        effects in their respective standardized outcome scales. Graph: The checked retained \
        model and target selected for the request. Scope: The retained table and the matching \
        compiled results, with one bound target per requested coordinate. Vector E-value \
        sensitivity of retained mediation effects in their respective standardized outcome \
        scales. The reported range is conditional on its declared sensitivity model and data.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RetainedMediationComponentBiasRange,
    states: "Vector partial-R² sensitivity of the retained mediator–outcome coefficients, read as \
        mediation components. Estimand: Vector partial-R² sensitivity of the retained \
        mediator–outcome coefficients, read as mediation components. Graph: The checked retained \
        model and target selected for the request. Scope: The retained table and the matching \
        compiled results, with one bound target per requested coordinate. Vector partial-R² \
        sensitivity of the retained mediator–outcome coefficients, read as mediation components. \
        The reported range is conditional on its declared sensitivity model and data.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::SuppliedEstimateEValue,
    states: "For an effect estimate computed outside the library (a ratio with its limits, a \
        standardized difference with its standard error, a vector of such estimates or posterior \
        draws), how strong would unmeasured confounding have to be to explain it away? Estimand: \
        The E-values of the estimate and of its limit nearest the null (or of the posterior \
        median and credible limit), and the range of worst-case adjusted ratios over confounder \
        strengths, bound to the caller's target. Graph: None: the program reads no graph and no \
        data. The caller supplies the estimate; its estimation, scale and outcome prevalence are \
        the caller's. Scope: The population the caller's estimate is about; nothing is \
        re-estimated. VanderWeele and Ding (2017): for a risk ratio RR >= 1 the E-value RR + \
        sqrt(RR (RR - 1)) is the smallest common strength s of a confounder's associations with \
        treatment and outcome whose bounding factor B(s) = s^2 / (2 s - 1) (Ding and VanderWeele \
        2016) reaches RR; a protective ratio reads its reciprocal; the limit nearest the null has \
        its own E-value, 1 when the interval contains the null. Odds and hazard ratios convert to \
        risk ratios by the cited approximations (rare outcome: as is; common: sqrt(OR), (1 - \
        0.5^sqrt(HR)) / (1 - 0.5^sqrt(1/HR))), a standardized mean difference d by exp(0.91 d). \
        The range tabulates the worst-case adjusted ratio RR / B(s), capped at the null, on a \
        grid of strengths. A vector is read at its weakest coordinate and a posterior draw by \
        draw with the joint retention probability (repository-defined readings). An assumption \
        range of the supplied estimate: closed-form arithmetic on the supplied numbers. No \
        interval, posterior or calibration is computed or claimed; the scale conversions are the \
        cited approximations and their accuracy is not assessed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TransportAssumptionRange,
    states: "What range of a transported quantity follows from a bounded declared violation of \
        its transport premise, and at which shift does a decision on it change? Estimand: The \
        band of the transported quantity at each declared shift and the shift at which a \
        reference is reached. Graph: Not applicable: the premise violation is a declared bounded \
        shift of the transported quantity, for each of 13 declared transport routes with a scalar \
        value. Scope: A transported quantity stated in a named target population; a claim about \
        the source population needs no transport premise and is refused as not transported. For a \
        transported point value v and a declared bound b on the premise violation, the additive \
        family gives the range [v - b, v + b] and the proportional family gives [v - b |v|, v + b \
        |v|]; a grid of declared shift points gives the band at each point. The reference value \
        is reached at the closed-form shift |reference - v| (additive) or |reference - v| / |v| \
        (proportional), or not at all inside the bound. The range is an assumption range on a \
        caller-declared bound: it states no probability and no coverage, it never composes with \
        sampling uncertainty (withheld route_not_supported, \
        transport_sensitivity.interval_not_composed), and a structural premise (a discovered \
        structure) has no scalar family and is refused with a remedy. An assumption range on a \
        declared bound; not a probability, not an interval from data, never combined with a \
        sampling interval.",
}

#[cfg(test)]
mod site_tests {
    use super::*;
    use crate::analysis::propagation_chain::{PropagationChain, compile_propagation_chain};
    use crate::identity_laws::{
        ADVERSARIAL_TEXT, all_distinct, bit_exact, injective, ordered_laws,
    };
    use antecedent_contract::propagation_chain::{ChainReading, TableConstruction};
    use antecedent_core::ExecutionContext;
    use antecedent_io::propagation_chain_record::{
        ChainCoefficientWire, ChainOpWire, ChainSourceWire, ChainStageWire,
    };

    fn source(values: &[f64]) -> ChainSourceWire {
        ChainSourceWire::draws("estimate", LawMeaning::Sampling, "rows", values)
    }

    #[test]
    fn site_chain_source_digest_orders_rows_and_frames_its_texts() {
        ordered_laws(&[1.0_f64, 2.0, 3.0], |values| Some(source_digest(&source(values), None)));
        bit_exact(|value| Some(source_digest(&source(&[value, 1.0]), None)));
        injective(
            &ADVERSARIAL_TEXT,
            |pair| *pair,
            |(id, representation)| {
                let mut wire = source(&[1.0]);
                (*id).clone_into(&mut wire.id);
                (*representation).clone_into(&mut wire.representation);
                Some(source_digest(&wire, None))
            },
        );
    }

    #[test]
    fn site_chain_source_digest_binds_a_deferred_slot_by_its_column() {
        let table = |slots: &[&str], rows: u64, seed: u64| ChainDeferredTableWire {
            construction: "moment_matched_normal".into(),
            rows,
            seed,
            slots: slots.iter().map(|slot| (*slot).to_owned()).collect(),
            declared_cross: Vec::new(),
            within_blocks: Vec::new(),
        };
        let digest = |slots: &[&str], rows: u64, seed: u64| {
            source_digest(&source(&[]), Some(&table(slots, rows, seed)))
        };
        all_distinct(&[
            digest(&["estimate", "other"], 8, 3),
            digest(&["other", "estimate"], 8, 3),
            digest(&["estimate", "other"], 9, 3),
            digest(&["estimate", "other"], 8, 4),
            source_digest(&source(&[]), None),
        ]);
    }

    #[test]
    fn site_chain_lowered_query_binds_the_declaration() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Key {
            swapped: bool,
            slope: u64,
        }

        let ctx = ExecutionContext::for_tests(23);
        let draft = |values: &[f64], slope: f64| {
            PropagationChain::draft(
                TableConstruction::JointDraws,
                ChainReading::Spread,
                "output",
                vec![ChainSourceWire::draws("source", LawMeaning::Sampling, "aligned", values)],
                vec![ChainStageWire::new(
                    "output",
                    StageKind::DerivedQuantity,
                    &["source"],
                    ChainOpWire::affine(
                        ChainCoefficientWire::fixed(slope),
                        ChainCoefficientWire::fixed(0.0),
                    ),
                )],
            )
        };
        let identity = |values: &[f64], slope: f64| {
            let compiled =
                compile_propagation_chain(draft(values, slope), &ctx).expect("chain compiler");
            let chain = compiled.lowered().propagation_chain().expect("the lowered chain");
            let again = lower_chain_with_decision(
                chain.draft().clone(),
                chain.deferred().cloned(),
                chain.plan().clone(),
                None,
            )
            .expect("the same chain lowers again");
            assert_eq!(again.identity(), compiled.lowered().identity());
            compiled.lowered().identity()
        };
        let cases = [
            Key { swapped: false, slope: 2.0_f64.to_bits() },
            Key { swapped: false, slope: 2.0_f64.to_bits() },
            Key { swapped: true, slope: 2.0_f64.to_bits() },
            Key { swapped: false, slope: 3.0_f64.to_bits() },
        ];
        crate::identity_laws::injective(
            &cases,
            |key| *key,
            |key| {
                let values: &[f64] = if key.swapped { &[2.0, 1.0, 3.0] } else { &[1.0, 2.0, 3.0] };
                Some(identity(values, f64::from_bits(key.slope)))
            },
        );
    }
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::BridgeBundleRecomputation,
    states: "Bundle replay with a live scientific bridge terminal. Each embedded node is recomputed \
        by its own compiled program and checked against the identity the bundle stored before \
        its terminal runs; the replay adds no estimate of its own and claims only what the \
        recomputed nodes claim. A node whose recomputation disagrees refuses. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::BundleRecomputation,
    states: "Replay a bundle with a compiler-executed terminal. Each embedded node is recomputed by \
        its own compiled program and checked against the identity the bundle stored before its \
        terminal runs; the replay adds no estimate of its own and claims only what the \
        recomputed nodes claim. A node whose recomputation disagrees refuses. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CohortDecisionBundleRecomputation,
    states: "Bundle replay with a retained cohort and affine decision terminal. Each embedded node \
        is recomputed by its own compiled program and checked against the identity the bundle \
        stored before its terminal runs; the replay adds no estimate of its own and claims \
        only what the recomputed nodes claim. A node whose recomputation disagrees refuses. \
        Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ComposedSourceInverse,
    states: "An inverse query on the forward claim of a composition of mechanisms. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ContractLawDecision,
    states: "A decision contract evaluated on a declared aligned law or a grid of means. Nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CounterfactualTransportDecisionBundleRecomputation,
    states: "Bundle replay with an exact or sampled transport point and an affine terminal. Each \
        embedded node is recomputed by its own compiled program and checked against the \
        identity the bundle stored before its terminal runs; the replay adds no estimate of \
        its own and claims only what the recomputed nodes claim. A node whose recomputation \
        disagrees refuses. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CyclicPosteriorBundleRecomputation,
    states: "Bundle replay with a refitted cyclic posterior producer. Each embedded node is \
        recomputed by its own compiled program and checked against the identity the bundle \
        stored before its terminal runs; the replay adds no estimate of its own and claims \
        only what the recomputed nodes claim. A node whose recomputation disagrees refuses. \
        Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CyclicPosteriorNodeBundleRecomputation,
    states: "Bundle replay with an embedded cyclic posterior fit node. Each embedded node is \
        recomputed by its own compiled program and checked against the identity the bundle \
        stored before its terminal runs; the replay adds no estimate of its own and claims \
        only what the recomputed nodes claim. A node whose recomputation disagrees refuses. \
        Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::CyclicTargetFeedbackNodeDecisionBundleRecomputation,
    states: "Fit the cyclic posterior, standardize over the target frame and score the decision. \
        Each embedded node is recomputed by its own compiled program and checked against the \
        identity the bundle stored before its terminal runs; the replay adds no estimate of \
        its own and claims only what the recomputed nodes claim. A node whose recomputation \
        disagrees refuses. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EvsiAttachedDecision,
    states: "Expected value of sample information over candidate studies, composed over the \
        compiled program of the study that carries the state belief. Nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::FiniteActionDecision,
    states: "The Bayes action and expected regret of a finite decision problem under state draws. \
        Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::GraphImputationPredictiveNodeDecisionBundleRecomputation,
    states: "Bundle replay with an embedded graph-imputation predictive fit and decision. Each \
        embedded node is recomputed by its own compiled program and checked against the \
        identity the bundle stored before its terminal runs; the replay adds no estimate of \
        its own and claims only what the recomputed nodes claim. A node whose recomputation \
        disagrees refuses. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::GraphImputationTransportNodeBundleRecomputation,
    states: "Bundle replay with a graph-imputation transport fit. Each embedded node is recomputed \
        by its own compiled program and checked against the identity the bundle stored before \
        its terminal runs; the replay adds no estimate of its own and claims only what the \
        recomputed nodes claim. A node whose recomputation disagrees refuses. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::IidSamplingAssumptionUnion,
    states: "Whole-chain resampling union with independent and identically distributed units. Each \
        replicate reruns the whole chain on resampled raw units and the union endpoints \
        enclose the original assumption interval; the resampling design is the declared one \
        and is bound into the program identity. No coverage is claimed; calibration is not \
        measured. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointComponentPosteriorDecision,
    states: "Checked connected components and a joint posterior decision. Nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointLawFunctionalSpread,
    states: "The resampling spread of a functional under an aligned joint law. Nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointOutcomeBridge,
    states: "Joint outcome rows mapped into a declared vector of target coordinates. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointTransportEffectNodeBundleRecomputation,
    states: "Bundle replay with a joint source-target effect fit. Each embedded node is recomputed \
        by its own compiled program and checked against the identity the bundle stored before \
        its terminal runs; the replay adds no estimate of its own and claims only what the \
        recomputed nodes claim. A node whose recomputation disagrees refuses. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointTransportPredictiveNodeDecisionBundleRecomputation,
    states: "Bundle replay with an embedded joint predictive transport fit and decision. Each \
        embedded node is recomputed by its own compiled program and checked against the \
        identity the bundle stored before its terminal runs; the replay adds no estimate of \
        its own and claims only what the recomputed nodes claim. A node whose recomputation \
        disagrees refuses. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::LedgerPooledDecisionBundleRecomputation,
    states: "Bundle replay with an active ledger pool and affine decision terminal. Each embedded \
        node is recomputed by its own compiled program and checked against the identity the \
        bundle stored before its terminal runs; the replay adds no estimate of its own and \
        claims only what the recomputed nodes claim. A node whose recomputation disagrees \
        refuses. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::MeasuredExposureImputation,
    states: "Imputation of a measured exposure from its declaration. Nothing beyond the estimand \
        and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::MeasuredExposurePooling,
    states: "Rubin pooling of per-draw measured-exposure estimates. Nothing beyond the estimand and \
        scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::MovingBlockSamplingAssumptionUnion,
    states: "Whole-chain resampling union with moving-block resampling. Each replicate reruns the \
        whole chain on resampled raw units and the union endpoints enclose the original \
        assumption interval; the resampling design is the declared one and is bound into the \
        program identity. No coverage is claimed; calibration is not measured. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::PosteriorAffineBridge,
    states: "The equal-tailed credible interval of a joint posterior affine pushforward. Nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::PosteriorDecisionBundleRecomputation,
    states: "Bundle replay with a parameter-posterior decision terminal. Each embedded node is \
        recomputed by its own compiled program and checked against the identity the bundle \
        stored before its terminal runs; the replay adds no estimate of its own and claims \
        only what the recomputed nodes claim. A node whose recomputation disagrees refuses. \
        Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::PosteriorIntervalAlignedDraws,
    states: "The equal-tailed interval of a causal-functional posterior coordinate. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::PosteriorIntervalMeaning,
    states: "The equal-tailed interval of a posterior coordinate of another meaning. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::SamplingAssumptionUnion,
    states: "Whole-chain resampling union around an assumption envelope. Each replicate reruns the \
        whole chain on resampled raw units and the union endpoints enclose the original \
        assumption interval; the resampling design is the declared one and is bound into the \
        program identity. No coverage is claimed; calibration is not measured. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::SamplingDistributionBridge,
    states: "A sampling distribution carried through a fixed map or a validation-trial refit. \
        Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ScientificBridgeClaim,
    states: "A typed claim derived through a prepared scientific bridge, with its propagated \
        uncertainty. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::SequentialPolicyReliabilityNodeBundleRecomputation,
    states: "Bundle replay with an embedded sequential policy reliability fit. Each embedded node \
        is recomputed by its own compiled program and checked against the identity the bundle \
        stored before its terminal runs; the replay adds no estimate of its own and claims \
        only what the recomputed nodes claim. A node whose recomputation disagrees refuses. \
        Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::SuppliedClaimDecision,
    states: "A structural decision over supplied point, graph-dependent, weighted-atom or scenario \
        claims. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TradeoffCertifiedLawDecision,
    states: "A decision across a preference set on a declared law, answered by certified \
        subdivision of the admissible set. The preference set and the measure are declared; \
        the verdict is relative to them and makes no probability statement about preferences. \
        Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TradeoffCertifiedStructuralDecision,
    states: "A decision across supplied structure claims and a preference set, answered by \
        certified subdivision. The preference set and the measure are declared; the verdict is \
        relative to them and makes no probability statement about preferences. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TradeoffLawDecision,
    states: "A decision across a preference set on a declared law or grid of means, answered by \
        linear programs over the admissible set. The preference set and the measure are \
        declared; the verdict is relative to them and makes no probability statement about \
        preferences. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TradeoffStructuralDecision,
    states: "A decision across supplied structure claims and a preference set, answered by linear \
        programs. The preference set and the measure are declared; the verdict is relative to \
        them and makes no probability statement about preferences. Nothing beyond the estimand \
        and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TrialBridgePercentileInterval,
    states: "Percentile confidence interval with whole-trial refits of an estimated mapping. \
        Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TrialIpwNodeBundleRecomputation,
    states: "Bundle replay with an embedded trial-IPW fit node. Each embedded node is recomputed by \
        its own compiled program and checked against the identity the bundle stored before its \
        terminal runs; the replay adds no estimate of its own and claims only what the \
        recomputed nodes claim. A node whose recomputation disagrees refuses. Nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::TrialIpwPredictiveNodeDecisionBundleRecomputation,
    states: "Bundle replay with an embedded trial-IPW predictive fit and decision. Each embedded \
        node is recomputed by its own compiled program and checked against the identity the \
        bundle stored before its terminal runs; the replay adds no estimate of its own and \
        claims only what the recomputed nodes claim. A node whose recomputation disagrees \
        refuses. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationHierarchicalUpdate,
    states: "Can a hierarchical normal posterior over groups be updated exactly with disjoint \
        new observations and agree with batch recomputation over every observation absorbed? \
        Estimand: Posterior mean and standard deviation of the grand mean or of one named group \
        effect, from per-group counts and sums with known within-group variance, a declared \
        normal or flat prior on the grand mean and a declared finite prior on the between-group \
        scale. Graph: No causal graph; exchangeable group effects as declared. Scope: One \
        evidence lineage and one specification. An update is accepted only for observation \
        identities not yet absorbed, under the same specification and lineage; reused \
        identities, a changed specification or lineage, or an append without a retained state \
        are refused and leave the session unchanged. A start with a retained state is a refit \
        from the supplied observations. The posterior is the exact finite mixture of the \
        existing normal-normal borrowing and equals the batch computation over the union of the \
        observations. Point-only moments with not_measured calibration; no interval, coverage \
        or population guarantee.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RecalculationReweightedUpdate,
    states: "Can a Bayesian logistic or Poisson regression posterior kept as weighted draws be \
        updated with disjoint new observations, with a typed refusal when the weights degenerate? \
        Estimand: Posterior mean, standard deviation, quantiles and tail probability of one \
        coefficient under a declared independent Gaussian prior. Graph: No causal graph; the \
        supplied design matrix defines the regression. Scope: One evidence lineage and one \
        specification. Draws come from the Laplace approximation of the first fit and carry \
        self-normalized importance weights against the exact unnormalized posterior; an update \
        multiplies each weight by the likelihood of the new observations. Reused observation \
        identities, a changed specification or lineage, or an append without a retained state \
        are refused. An update that leaves fewer effective draws than the declared fraction is \
        refused as requiring a refit; a start with the supplied observations is the refit. The \
        weights equal the batch weights at the same draws; agreement with a refit or exact \
        enumeration holds to Monte Carlo error governed by the effective sample size. \
        not_measured calibration; no coverage or posterior guarantee.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::LawReconciliation,
    states: "Given a law that declares sampling over named coordinates and a declared \
        aggregation structure over them, what is the law whose joint draws satisfy the structure \
        exactly? Estimand: The reconciled joint draws at every level of the structure and at the \
        bottom level, under a law identity of their own that records the identity of the law \
        that was reconciled, the structure and the error-covariance choice, with the coherence \
        checks the draws passed. Graph: Not applicable: a declared summing structure of full \
        column rank over bottom series. Scope: One population and reading of the reconciled \
        law. Retained joint draws are reconciled as they are; any other law is sampled under \
        the declared draw count and seed when it declares the sample operation, and a law that \
        does not is refused with nothing approximated from another operation. The one \
        minimum-trace map of the declared error covariance (Wickramasuriya, Athanasopoulos and \
        Hyndman, Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series \
        through Trace Minimization, Journal of the American Statistical Association, 2019) is \
        applied to every joint draw and the draws are checked against the structure. NOT \
        inherited: the unbiasedness of the base forecasts the method assumes, any assessment, \
        interval or calibration claim of the base law, and any measurement of the reconciled \
        law; an incoherent, rank-deficient or unknown structure, a covariance that is not \
        positive definite and draws that are not one joint realization each refuse. Publishes \
        draws and their lineage; nothing beyond the estimand and scope is claimed.",
    refuses: [
        antecedent_core::reason_details::reconciliation::UNKNOWN_SERIES,
        antecedent_core::reason_details::reconciliation::SERIES_MISMATCH,
        antecedent_core::reason_details::reconciliation::INCOHERENT_STRUCTURE,
        antecedent_core::reason_details::reconciliation::COVARIANCE_NOT_PSD,
        antecedent_core::reason_details::reconciliation::OPERATION_UNDECLARED,
        antecedent_core::reason_details::reconciliation::DRAWS_UNALIGNED,
        antecedent_core::reason_details::reconciliation::UNIT_NOT_SUPPORTED,
        antecedent_core::reason_details::nowcast::RESOURCE_LIMIT,
        antecedent_core::reason_details::nowcast::CANCELLED,
    ],
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DeclaredLawDecision,
    states: "Given declared laws, each with the quantity every column denotes, and a decision \
        contract, which action maximizes expected utility, and which assumptions does the answer \
        stand on? Estimand: The expected utility of every action under the declared laws, the \
        action the criterion selects, the chance-constraint probabilities, and the obligations \
        of the laws and the way separate laws are read, listed with the result. Graph: Not \
        applicable: the laws are declared, not derived. Scope: The population, regime and \
        horizon each law declares. An input that is an outcome law is admitted only by a law \
        whose declaration has an outcome subject, a predictive basis and the interventional \
        reading in the regime the action names (the counterfactual reading where the utility \
        reads two worlds of one unit); a law that does not is refused with the premise it \
        lacks, how it could be supplied and the assumption that would supply it. A stored draw \
        set is read as it is with its weights; an exact form is drawn in slices from one \
        seeded stream per law and never materialised whole; the expected utility is the \
        weighted mean of the utility over the rows, with its Monte Carlo error. NOT inherited: \
        any assessment, interval or calibration claim of the laws, any identification of the \
        regime a law is declared in beyond its declaration, and the independence of columns \
        that are not paired rows, which the result lists as an assumption; a utility that reads \
        several columns of laws that are not paired rows, a law that declares no sample, a \
        memory limit the draws exceed and a contract that does not validate each refuse. \
        Publishes a decision; nothing beyond the estimand and scope is claimed.",
    refuses: [
        antecedent_core::reason_details::law_demand::ASSUMPTION_REQUIRED,
        antecedent_core::reason_details::law_demand::COORDINATE,
        antecedent_core::reason_details::law_demand::DECLARATION,
        antecedent_core::reason_details::law_demand::EVALUATION,
        antecedent_core::reason_details::law_demand::JOINT_ROWS_REQUIRED,
        antecedent_core::reason_details::law_demand::NO_ARTIFACT_MEANING,
        antecedent_core::reason_details::law_demand::OPERATION_UNDECLARED,
        antecedent_core::reason_details::law_demand::OUTCOME_INPUT_SUBSTITUTION,
        antecedent_core::reason_details::law_demand::OUTCOME_INPUT_UNMET,
        antecedent_core::reason_details::law_demand::RESOURCE,
    ],
}
