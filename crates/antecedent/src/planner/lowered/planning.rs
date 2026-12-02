//! Layer four of a planning program: the declared planning request and the
//! Monte Carlo store its simulation is admitted for.
//!
//! The request's identity covers the design, every planning assumption
//! (effect, outcome law, intracluster correlation, serial dependence,
//! attrition, allocation ratio, level and tails, priors), the criterion, the
//! goal and the simulation size and seed, so two plans that differ in any of
//! them have different lowered identities.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::SemanticDigest;
use antecedent_design::planning::PlanningRequest;

#[path = "canon.rs"]
pub(crate) mod canon;

use canon::CanonPut;

/// Bytes of one replicate's retained outcome: decision flags, the estimate, its
/// variance, the stopping look and the enrolled units.
pub const SIMULATION_RECORD_BYTES: u64 = 64;

/// The Monte Carlo store a planning simulation holds: one record per replicate
/// and one data scratch per worker, quoted with checked arithmetic.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SimulationQuote {
    pub(crate) replicates: u64,
    pub(crate) record_bytes: u64,
    pub(crate) scratch_bytes: u64,
    pub(crate) workers: u64,
    pub(crate) total_bytes: u64,
}

impl SimulationQuote {
    /// Quote `replicates` records and `workers` scratches of `scratch_bytes`,
    /// or `None` when a product or the sum overflows `u64`.
    #[must_use]
    pub const fn quote(replicates: u64, scratch_bytes: u64, workers: u64) -> Option<Self> {
        let Some(records) = replicates.checked_mul(SIMULATION_RECORD_BYTES) else {
            return None;
        };
        let Some(scratch) = scratch_bytes.checked_mul(workers) else {
            return None;
        };
        let Some(total_bytes) = records.checked_add(scratch) else {
            return None;
        };
        Some(Self {
            replicates,
            record_bytes: SIMULATION_RECORD_BYTES,
            scratch_bytes,
            workers,
            total_bytes,
        })
    }

    /// Replicates the simulation runs.
    #[must_use]
    pub const fn replicates(&self) -> u64 {
        self.replicates
    }

    /// Bytes of one replicate record.
    #[must_use]
    pub const fn record_bytes(&self) -> u64 {
        self.record_bytes
    }

    /// Bytes of one worker's data scratch at the largest planned size.
    #[must_use]
    pub const fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }

    /// Workers the quote provisions scratch for.
    #[must_use]
    pub const fn workers(&self) -> u64 {
        self.workers
    }

    /// Bytes the simulation leases before it allocates.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

/// A planning request carried by a lowered program.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanningProgram {
    pub(crate) request: Arc<PlanningRequest>,
    pub(crate) request_identity: SemanticDigest,
    pub(crate) simulation: Option<SimulationQuote>,
}

impl PlanningProgram {
    /// The declared request.
    #[must_use]
    pub fn request(&self) -> &PlanningRequest {
        &self.request
    }

    /// Identity of the declared request.
    #[must_use]
    pub const fn request_identity(&self) -> SemanticDigest {
        self.request_identity
    }

    /// Quoted simulation store, when the request simulates.
    #[must_use]
    pub const fn simulation(&self) -> Option<SimulationQuote> {
        self.simulation
    }

    /// Write the program to a lowered identity. The quote is physical
    /// accounting derived from the request, which the identity already covers.
    pub(crate) fn write<S: CanonPut>(&self, writer: &mut S) {
        writer.text("planning").bytes(self.request_identity.as_bytes());
    }
}

// What each capability unit this family lowers states: its claim is composed from this
// statement (ADR 0034).

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_EXPERIMENTAL_MARGIN_INTERVAL_CANDIDATES,
    estimand: "The declared derived decision margin under the experiment or regime.",
    applies: "The explicit population and assignment or regime in each candidate study.",
    states: "The interval is the first-order delta-method interval of the derived margin; its \
        calibration is annotated from the shipped coverage records measured under each assignment \
        design, never inherited from a component.",
    theorem: "A derived decision margin keeps the dependence of its joint experimental evidence \
        and reports its first-order sampling interval at its own construction: assignment design, \
        dependence, adjustment, target and derived quantity. The calibration slot of that \
        interval is resolved from the shipped coverage records: calibrated exactly when a current \
        attesting record measured the whole derived margin under that construction and the number \
        of independently randomized units lies in the measured range, otherwise \
        outside_measured_scope, measured_below_nominal or not_measured. Calibration annotates the \
        interval; it never withholds it, and no component support is inherited.",
    reference: "crates/antecedent-design/src/decision_evidence/derive.rs",
    guarantee: "margin_interval_reported_with_the_calibration_slot_of_its_own_construction",
    graph_class: "Randomized trial or declared observational regime, as named by the producer.",
    question: "What does a derived decision-margin interval carry about its own measured \
        calibration?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_ADAPTIVE_POLICY_SEARCH,
    estimand: "The selected policy, its in-sample and held-out path utility, paired contrasts \
        with a baseline family, and constraint reports.",
    applies: "The declared response source's population and horizon; held-out values are on \
        independent draws or held-out units the source declares.",
    states: "Held-out standard errors are reported but their coverage is not measured \
        (calibration not_measured); the selected in-sample value is optimistic and the optimism \
        is reported.",
    theorem: "The compiled AdaptivePolicySearch route executes the prepared search (seeded \
        elite-refit generations, coordinate polish, fixed evaluation budget, hard and chance path \
        constraints, common random draws, held-out re-evaluation) against the response source \
        bound at execution, and returns the direct search's result exactly. Hand anchors: on a \
        stationary N(0, 1) state with stage utility u (z - 0.5) over ten steps the \
        treat-above-threshold optimum is 10 (phi(0.5) - 0.5 (1 - Phi(0.5))) = 1.978 and the best \
        fixed schedule is never to treat; a linear-quadratic problem reaches its steady-state \
        Riccati gain and cost; a noiseless one-step utility -(u - 0.3)^2 on [0, 1] has its \
        optimum at u = 0.3 with value 0. No global-optimality certificate is claimed; an \
        exhausted budget is reported as incomplete.",
    reference: "assurance/verification/provenance/design.adaptive_policy_search.toml",
    guarantee: "bounded_policy_family_search_with_declared_constraints_and_held_out_value_no_global_optimality_certificate",
    graph_class: "No graph is identified. The response source is taken as the data-generating \
        process; the result is a fitted-model optimisation unless the source states an \
        identification basis and an identified policy effect is requested.",
    question: "Within declared bounded policy families and a declared response source, which \
        history-dependent policy reaches the best expected (or lower-tail) path utility under the \
        declared path constraints, how optimistic is its in-sample value, and does the compiled \
        search reproduce the direct search exactly?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_CONDITIONAL_STUDY_RANKING,
    estimand: "Conditional point structural study order; not EVSI, posterior ranking or \
        sufficient-cause certification.",
    applies: "Same exact original native/external scientific response coordinates and declared \
        target population; all three original providers and evidence standing preserved.",
    states: "No new inference output: original point-only native values, attested foreign values \
        and caller-owned sufficiency declarations retain their standing.",
    theorem: "Original supported composition supplies the actual unique selected action and \
        original source trust. A bounded complete action-to-candidate table selects only that \
        action's original structural declarations. Original rank_structural orders by declared \
        sufficiency, cost, sample budget and semantic identity. This projection does not prove \
        the supplied sufficiency flag. Its artifact binds the full actual native response, both \
        actual issued callback claims, complete requested-stage and terminal contract identities, \
        source order, action dispositions, complete conditional policy and independently \
        validated historical work receipt. Consumption requires an actually executed opaque \
        combined session matching all scientific source contents and reruns original structural \
        ranking. Artifact bytes cannot reconstruct native or callback execution authority.",
    reference: "assurance/verification/provenance/design.conditional_study_ranking.toml; \
        docs/recalculation-capabilities.md",
    guarantee: "source_bound_conditional_point_structural_ranking_and_actual_fresh_replay",
    graph_class: "Selected finite front-door ADMG T→M→Y with T↔Y, original ordinary ID and \
        empirical whole finite factors.",
    question: "Can an actually executed native/two-provider point decision route explicit \
        conditional candidate declarations through original structural study ranking and replay \
        the full handoff against actual fresh scientific state?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_CONTRACT_BOUND_RANKING,
    estimand: "Contract-bound declared objective scores and ranked candidates",
    applies: "Conditional on the population and interpretation declared by the input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Check that the declared ranking objective is eligible for the identified contract. \
        Score active candidates and return positions in the caller's declared list.",
    reference: "assurance/verification/provenance/design.contract_bound_ranking.toml",
    guarantee: "Check that the declared ranking objective is eligible for the identified \
        contract. Score active candidates and return positions in the caller's declared list.",
    graph_class: "The graph and outcome domain declared by the validated request.",
    question: "What does this checked Rust execution return?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_EVIDENCE_OBLIGATIONS,
    estimand: "machine-readable evidence obligations",
    applies: "Population, regime, horizon, conditioning, coordinate support and source/target \
        snapshot identities remain separately bound.",
    states: "Inference claim none; nothing beyond the estimand and scope is claimed.",
    theorem: "Frozen acceptance boundary: Two typed obligations retain exact population, regime, \
        variables and proof-step IDs. Separate marginal studies cannot satisfy one required \
        joint-regime factor. This record alone grants no causal or interval support.",
    reference: "prerequisite feature records external.response_binding, composition.provenance",
    guarantee: "typed_evidence_obligations_with_exact_population_regime_variables_and_proof_step_a_request_never_a_verdict_no_claim",
    graph_class: "Only an independently identified fixed-graph or declared structural-scenario \
        contract; this composition cell does not identify a graph.",
    question: "Can machine-readable evidence obligations be consumed under a checked semantic \
        contract?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_EVIDENCE_PLAN,
    estimand: "evidence plan over the routes of a failed identification",
    applies: "Studies are declared in the study's population; population, regime, horizon and \
        conditioning of every study remain separately bound.",
    states: "Inference claim none; nothing beyond the estimand and scope is claimed.",
    theorem: "Every option is decided by the theorem checker of the route it is on (back-door, \
        front-door, instrument, hedge, sensitivity), not by a variable-name match. Options are \
        ordered by the identification gate (verified_sufficient, not_certified, insufficient, \
        unevaluated, invalid) and only then by the value of a single study: its expected value of \
        sample information under the caller's declared decision, prior and signal, net of the \
        declared cost map. A subset of studies has no value of its own. Costs are compared only \
        in one unit. A proposed study never establishes an assumption, a search a budget stopped \
        is a budget and never an impossibility, and the ordering carries no coverage guarantee. \
        This record alone grants no causal or interval support.",
    reference: "prerequisite feature records design.identification_repair, design.study_candidate",
    guarantee: "verified_options_ordered_by_identification_gate_then_declared_value_net_of_declared_cost_map_point_only_calibration_not_measured_no_claim",
    graph_class: "A failed average-effect identification on a directed or bidirected graph over \
        dense static variables; the unmeasured common causes of bidirected edges are named, not \
        measured.",
    question: "Which declared studies would close a failed identification, verified by each \
        theorem route and ordered by the gate and then by value net of a declared cost map?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_EXPERIMENT_PLANNING,
    estimand: "Sample size, power, assurance or minimum detectable effect of the declared design \
        under its declared assumptions.",
    applies: "The declared design's randomization units, arms, strata, clusters, periods and \
        assumed outcome model; nothing about a realized population.",
    states: "The characteristics are statements about the declared assumptions (calibration \
        not_measured); no coverage or realized-trial calibration is claimed.",
    theorem: "The plan solves the analytic operating characteristic of the declared design and \
        analysis. For a two-sample comparison with variance 1, two-sided level 0.05 and power \
        0.80 the smallest total size is 128 for an effect of 0.5, 52 for 0.8 and 788 for 0.2 \
        (noncentral t; Cohen 1988), and the power at 64 per arm and effect 0.5 is 0.8015; \
        proportions 0.5 against 0.6 need 385 per arm under the unpooled Wald variance; a cluster \
        design inflates the variance by the design effect 1 + ((1 + CV^2) m - 1) rho (1.95 and \
        2.2 for clusters of 20 at rho 0.05 with CV 0 and 0.5). The sample-size, evaluate and \
        minimum-detectable-effect goals invert one another. When a simulation is declared, the \
        whole procedure (data generation, the analysis estimator, the decision) is run under \
        keyed streams and agrees with the analytic value within Monte Carlo error. Every \
        assumption is declared by the caller and retained in the program identity; nothing here \
        shows an assumption holds or that the characteristics are calibrated against realized \
        trials.",
    reference: "assurance/verification/provenance/design.experiment_planning.toml",
    guarantee: "analytic_and_simulated_operating_characteristics_of_declared_design_under_declared_assumptions",
    graph_class: "No graph is identified. A planned trial binds no data; its randomization \
        identifies the assignment contrast when it is analysed.",
    question: "For a declared randomized design and declared planning assumptions, what sample \
        size, power or minimum detectable effect does the compiled plan state, and does \
        simulating the whole procedure agree?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_EXTERNAL_SIGNAL,
    estimand: "external candidate signal and update",
    applies: "Population, regime, horizon, conditioning, coordinate support and source/target \
        snapshot identities remain separately bound.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Frozen acceptance boundary: P(signal=1)=1/2; posterior P(theta=1|signal=1)=3/4 and \
        P(theta=1|signal=0)=1/4. A predictive law without coherent posterior update or wrong \
        candidate/sample ID refuses. This record alone grants no causal or interval support.",
    reference: "prerequisite feature records external.scientific_providers, decision.contract, \
        external.capability_negotiation",
    guarantee: "checked_signal_request_receipt_and_posterior_update_with_external_trust_never_native_point_only",
    graph_class: "Only an independently identified fixed-graph or declared structural-scenario \
        contract; this composition cell does not identify a graph.",
    question: "Can external candidate signal and update be consumed under a checked semantic \
        contract?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_FALLBACK_EVIDENCE_NEEDS,
    estimand: "Evidence obligations, next actions, candidate templates and optional study ranking \
        for the original refused causal query.",
    applies: "Proposed studies are declared for the population of the original study.",
    states: "Inference claim none; nothing beyond the estimand and scope is claimed.",
    theorem: "The directed or bidirected graph is checked for the original identification \
        failure. The evidence-needs product includes obligations with their proof steps, next \
        actions and candidate templates. A ranking requires declared candidate studies and the \
        request-specific theorem and value checks. This output is separate from the causal \
        refusal and the independently executed association.",
    reference: "crates/antecedent/src/analysis/fallback.rs",
    guarantee: "exact_fallback_evidence_needs_point_product",
    graph_class: "DAG or ADMG on the supported one-treatment, one-outcome identification query.",
    question: "What evidence would resolve the identification refusal retained by an opt-in \
        fallback?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_IDENTIFICATION_REPAIR,
    estimand: "theorem-scoped identification repair facade",
    applies: "Population, regime, horizon, conditioning, coordinate support and source/target \
        snapshot identities remain separately bound.",
    states: "Inference claim none; nothing beyond the estimand and scope is claimed.",
    theorem: "Frozen acceptance boundary: A target-Z observation repairs the first only; a \
        Z-measuring study repairs the second only after each theorem checker reruns. A \
        variable-name match without the required population, regime or joint law stays \
        insufficient. This record alone grants no causal or interval support.",
    reference: "prerequisite feature records design.evidence_obligations, design.study_candidate",
    guarantee: "theorem_scoped_repair_classification_by_each_family_checker_with_budgeted_subset_search_exhaustion_never_impossibility_no_claim",
    graph_class: "Only an independently identified fixed-graph or declared structural-scenario \
        contract; this composition cell does not identify a graph.",
    question: "Can theorem-scoped identification repair facade be consumed under a checked \
        semantic contract?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_OBJECTIVE_RANKING,
    estimand: "Declared objective scores and ordering of candidate designs",
    applies: "Conditional on the population and interpretation declared by the input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Calculate the native objective on a compiler-bound candidate list and evaluation \
        context. The result may be a heuristic score conditional on the declared context.",
    reference: "assurance/verification/provenance/design.objective_ranking.toml",
    guarantee: "Calculate the native objective on a compiler-bound candidate list and evaluation \
        context. The result may be a heuristic score conditional on the declared context.",
    graph_class: "The graph and outcome domain declared by the validated request.",
    question: "What does this checked Rust execution return?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_PRIOR_SIGNAL_PLANNING,
    estimand: "prior-to-candidate-signal adaptation for decision planning",
    applies: "Population, regime, horizon, conditioning, coordinate support and source/target \
        snapshot identities remain separately bound; a source population that differs from the \
        target needs a declared transport policy identity, which the adapter does not itself \
        validate scientifically.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Acceptance boundary: two compatible, equally weighted sources with draws {0.2, 0.4} \
        and {0.6, 0.8} pool into the enumerated four equally weighted draws 0.2, 0.4, 0.6, 0.8 \
        with pooled mean 1/2 and are paired with a real future-signal provider; weight times \
        prior strength sets the allocation, conflict shrinkage pulls a source toward the pooled \
        mean, and a source-to-target map is applied before pooling. A coefficient prior or a \
        structural unlock list alone is not a signal; an incompatible or unknown artifact, a \
        changed population without a declared transport policy, and any observation shared \
        between a prior source and the candidate or between two sources refuse. A noisy \
        candidate's EVSI order differs from its structural unlock order, and the existing \
        structural order is sufficiency, then cost units, then sample budget, then semantic id. \
        This record alone grants no causal or interval support.",
    reference: "prerequisite feature records design.identification_repair, design.external_signal",
    guarantee: "checked_prior_to_candidate_signal_adaptation_with_declared_pooling_and_observation_reuse_refusal_point_only",
    graph_class: "Only an independently identified fixed-graph or declared structural-scenario \
        contract; this composition cell does not identify a graph.",
    question: "Can a prior bank and a candidate signal be combined into a checked \
        decision-planning input under a declared semantic contract?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_PROPOSAL_RECEIPT,
    estimand: "per-proposal receipt linking identification repair and design ranking",
    applies: "Population, regime, horizon, conditioning, coordinate support and source and target \
        snapshot identities remain separately bound; an arrival in a population or regime other \
        than the premises the derivation was verified under invalidates it.",
    states: "Claim policy (calibration is not_measured): the supported claim is the binding of \
        identities and the re-run of the repair family's checker, with the EVSI and net-value \
        numbers retained exactly as their own routes computed them. No interval, coverage or \
        probability claim is made; any standard error or diagnostic reported by those routes \
        stays labelled calibration 'not_measured', and no coverage record is allocated (the \
        registry accepts coverage_records only for a calibrated claim).",
    theorem: "Acceptance boundary: a ProposalReceipt binds, by identity and digest and never by \
        copy, the frozen base failure a proposal repairs (repair family, failed contract, \
        unresolved obligation ids, premises and data digests), the hypothetical delta and the \
        derivation the repair family verified on it, the candidate's declared cost and size, the \
        evidence lineage and provider snapshots, the ranking entry (signal request, signal \
        identity, EVSI, net value, rank) and the decision it is a value of. Hand anchors: in the \
        back-door contract Z1 and Z2 each confound T -> Y so the only admissible adjustment set \
        is {Z1, Z2} and only one observational joint law over (T, Y, Z1, Z2) repairs it, while a \
        study of (T, Y, Z1) alone stays insufficient; in the transport contract X -> Y with a \
        selection mechanism on X the source experiment do(X) measuring Y repairs it and a source \
        observation does not. For a binary state guessed for utility 1 with prior 1/2, a signal \
        of accuracy a has EVSI = a - 1/2 (3/4 gives 1/4, 5/8 gives 1/8), and with cost 0.01 \
        utility per USD the 20 USD study has net value 1/4 - 1/5 = 1/20 and the 5 USD study has \
        1/8 - 1/20 = 3/40, so by net value alone the cheaper study would lead; but a proposal's \
        rank puts verified-sufficient studies before insufficient ones and orders by net value \
        (then the ranking's own tie-breakers) within each group, so the 20 USD sufficient study \
        has rank 0 and the 5 USD insufficient study rank 1. A receipt is always hypothetical and \
        never available evidence. The bundle identity covers both artifact digests, the decision \
        contract and every receipt in canonical candidate order, so it does not depend on the \
        order proposals were supplied in. Verification recomputes each receipt from the two \
        retained sealed artifacts and refuses a candidate present in only one, a changed delta, a \
        swapped signal, a changed cost, lineage, value or decision identity, an unsealed \
        artifact, and a bundle that does not cover exactly the ranked candidates. On arrival the \
        repair family's own checker is re-run on the arrived evidence alone: the exact proposed \
        law is verified, a delivery without the needed joint law is still insufficient, and a \
        different population or regime invalidates the derivation. This record grants no causal, \
        interval or probability support.",
    reference: "prerequisite records design.study_planning, design.identification_repair, \
        design.ranking_artifact and design.evsi",
    guarantee: "per_proposal_receipt_binds_repair_and_ranking_by_identity_hypothetical_never_evidence_family_checker_on_arrival_point_only",
    graph_class: "Only an independently identified fixed-graph or declared structural-scenario \
        contract (the failed back-door or transport contract of the repair); this receipt does \
        not identify a graph and does not execute a study.",
    question: "Can the evidence a failed identification contract owes be linked, per proposed \
        study, to the design ranking that values that study, with a verifiable bundle and a \
        re-identification on arrived evidence that never treats a hypothetical derivation as \
        available evidence?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_RANKING_ARTIFACT,
    estimand: "portable design ranking artifact",
    applies: "Population, regime, horizon, conditioning, coordinate support and source/target \
        snapshot identities remain separately bound.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Frozen acceptance boundary: Net values are 3/20 and 1/40, in that order, invariant \
        to input candidate ordering. Altered signal/update fingerprint, overlapping source data \
        or incompatible cost unit refuses replay. This record alone grants no causal or interval \
        support.",
    reference: "prerequisite feature records design.external_signal, composition.provenance",
    guarantee: "sealed_design_ranking_with_graded_replay_native_exact_recomputed_external_values_retained_as_attested_point_only",
    graph_class: "Only an independently identified fixed-graph or declared structural-scenario \
        contract; this composition cell does not identify a graph.",
    question: "Can portable design ranking artifact be consumed under a checked semantic contract?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_REPAIR_BOUND_RANKING,
    estimand: "Repair-qualified study ranking and verified unlocks",
    applies: "Conditional on the population and interpretation declared by the input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Construct active candidates only from independently verified sufficient repair \
        studies. Derive unlocks and preserve declared positions in the ranking.",
    reference: "assurance/verification/provenance/design.repair_bound_ranking.toml",
    guarantee: "Construct active candidates only from independently verified sufficient repair \
        studies. Derive unlocks and preserve declared positions in the ranking.",
    graph_class: "The graph and outcome domain declared by the validated request.",
    question: "What does this checked Rust execution return?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_STRUCTURE_IDENTIFICATION,
    estimand: "Identification flags of the declared structures and their mutilated counterparts",
    applies: "Conditional on the population and interpretation declared by the input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Apply the ID algorithm independently to every bound graph and requested \
        intervention. The output does not propose or rank repairs.",
    reference: "assurance/verification/provenance/design.structure_identification.toml",
    guarantee: "Apply the ID algorithm independently to every bound graph and requested \
        intervention. The output does not propose or rank repairs.",
    graph_class: "The graph and outcome domain declared by the validated request.",
    question: "What does this checked Rust execution return?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_STUDY_CANDIDATE,
    estimand: "durable study candidate",
    applies: "Population, regime, horizon, conditioning, coordinate support and source/target \
        snapshot identities remain separately bound.",
    states: "Inference claim none; nothing beyond the estimand and scope is claimed.",
    theorem: "Frozen acceptance boundary: Declared expected evidence matches that joint regime \
        and preserves sample, timing, unit and cost identities. A candidate observing separate \
        regimes cannot claim the joint factor; missing unit or cost semantics refuse. This record \
        alone grants no causal or interval support.",
    reference: "prerequisite feature records design.evidence_obligations",
    guarantee: "durable_study_candidate_declares_expected_evidence_with_sample_timing_unit_and_cost_identities_never_claims_evidence_it_cannot_collect_no_claim",
    graph_class: "Only an independently identified fixed-graph or declared structural-scenario \
        contract; this composition cell does not identify a graph.",
    question: "Can durable study candidate be consumed under a checked semantic contract?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_STUDY_PLANNING,
    estimand: "Identification of the frozen multi-source/mixed-source query only; no numeric \
        claim, no probability of success.",
    applies: "The base catalog's populations only: a candidate study is collected in the target \
        or in a declared source; new populations or environments are deferred (the catalog delta \
        carries regimes only). Source experiments stay inside the source's declared controllable \
        set; the target never experiments on route Mz; value-restricted studies are refused on \
        route Mixed (mixed-source states identification for every level).",
    states: "Structural plus declared integer cost (u64 cost units); ranking key (cost units, \
        sample budget, subset size, sorted candidate ids), versioned study_plan_ranking.v1. \
        Minimality is claimed only when every strictly cheaper feasible subset of at most three \
        candidates was decided without a stop or an over-cap decision, and means cost-minimal \
        among the verified-derivable subsets of at most three candidates of this declared \
        universe under this search and rule set, never minimal sufficient evidence: a cheaper \
        subset of four or more candidates is never examined, and a cheaper subset the route \
        refuses (for example over the mixed-source usable-distribution bound) or leaves \
        underivable keeps the claim, since it is only not sufficient under this search. Supersets \
        of a sufficient subset are skipped for ranking only and listed dominated; no monotonicity \
        is claimed.",
    theorem: "No new identification theorem. Sufficiency is the soundness of the multi-source \
        route (TR^mz, R-443 Theorems 3-5 and Corollary 1, paper-inherited as in the multi-source \
        limited-experiment record) or the mixed-source route (sound, incomplete bounded rule \
        search, mixed_source_proof_rules.v1) re-run on the preview catalog: a candidate subset is \
        sufficient only when the re-run decision returns Identified and the derivation re-checks \
        (binds, and for mixed-source replays through the independent checker) against the preview \
        catalog. Minimum-cost intervention design is NP-complete in general (Akbari, Etesami and \
        Kiyavash, ICML 2022; graph class and intervention model not verified: paper-inherited), \
        so the planner is an exhaustive, bounded enumeration of a declared universe in cost \
        order, not an optimizer. Positivity of every proposed regime is an explicit premise \
        (Revisiting the General Identifiability Problem, arXiv 2206.01081). 'No sufficient \
        candidate' is none_certified within the universe, never impossible; the only \
        theorem-limited shortcut is a replayed multi-source ProvenNonTransportable base decision \
        (paper-inherited through the multi-source record), whose obstruction concerns the \
        declared controllable sets, so no in-controllable study repairs it; a new population or a \
        wider controllable set is outside this universe.",
    reference: "https://proceedings.mlr.press/v162/akbari22a.html",
    guarantee: "sound_incomplete",
    graph_class: "Exactly the multi-source class on route Mz (2-4 sources, 1-4 controllables per \
        source) and exactly the mixed-source class on route Mixed (at most 10 observed variables, \
        at most 16 usable distributions); the planner adds no graph of its own.",
    question: "Given a failed multi-source (mz) or mixed-source decision and a declared universe \
        of candidate studies with integer costs, which cheapest subset of at most three studies \
        would, if it delivered exactly the declared regimes, make the same route identify the \
        query, and which factor or proof step does it repair?",
}
