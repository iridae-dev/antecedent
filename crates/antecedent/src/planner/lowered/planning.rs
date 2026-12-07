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

// What each capability route this family lowers states. A capability unit's claim is composed
// from the statements of the routes that run under it (ADR 0034).

crate::support::statement! {
    operation: crate::planner::PlanRoute::DecisionMarginIntervalCandidates,
    states: "What does a derived decision-margin interval carry about its own measured \
        calibration? Estimand: The declared derived decision margin under the experiment or \
        regime. Graph: Randomized trial or declared observational regime, as named by the \
        producer. Scope: The explicit population and assignment or regime in each candidate \
        study. A derived decision margin keeps the dependence of its joint experimental evidence \
        and reports its first-order sampling interval at its own construction: assignment design, \
        dependence, adjustment, target and derived quantity. The calibration slot of that \
        interval is resolved from the shipped coverage records: calibrated exactly when a current \
        attesting record measured the whole derived margin under that construction and the number \
        of independently randomized units lies in the measured range, otherwise \
        outside_measured_scope, measured_below_nominal or not_measured. Calibration annotates the \
        interval; it never withholds it, and no component support is inherited. The interval is \
        the first-order delta-method interval of the derived margin.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AdaptivePolicySearch,
    states: "Within declared bounded policy families and a declared response source, which \
        history-dependent policy reaches the best expected (or lower-tail) path utility under the \
        declared path constraints, how optimistic is its in-sample value, and does the compiled \
        search reproduce the direct search exactly? Estimand: The selected policy, its in-sample \
        and held-out path utility, paired contrasts with a baseline family, and constraint \
        reports. Graph: No graph is identified. The response source is taken as the \
        data-generating process; the result is a fitted-model optimisation unless the source \
        states an identification basis and an identified policy effect is requested. Scope: The \
        declared response source's population and horizon; held-out values are on independent \
        draws or held-out units the source declares. The compiled AdaptivePolicySearch route \
        executes the prepared search (seeded elite-refit generations, coordinate polish, fixed \
        evaluation budget, hard and chance path constraints, common random draws, held-out \
        re-evaluation) against the response source bound at execution, and returns the direct \
        search's result exactly. Hand anchors: on a stationary N(0, 1) state with stage utility u \
        (z - 0.5) over ten steps the treat-above-threshold optimum is 10 (phi(0.5) - 0.5 (1 - \
        Phi(0.5))) = 1.978 and the best fixed schedule is never to treat; a linear-quadratic \
        problem reaches its steady-state Riccati gain and cost; a noiseless one-step utility -(u \
        - 0.3)^2 on [0, 1] has its optimum at u = 0.3 with value 0. No global-optimality \
        certificate is claimed; an exhausted budget is reported as incomplete. Held-out standard \
        errors are reported; the selected in-sample value is optimistic and the optimism is \
        reported. Each chance constraint's held-out report carries a Wilson score upper bound \
        (z = 1.96) on the selected policy's violation probability; on held-out draws independent \
        of the selection it is stated to cover that probability one-sided at no less than 0.95, \
        conditional on the selected policy.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ConditionalStudyRanking,
    states: "Can an actually executed native/two-provider point decision route explicit \
        conditional candidate declarations through original structural study ranking and replay \
        the full handoff against actual fresh state? Estimand: Conditional point structural study \
        order; not EVSI, posterior ranking or sufficient-cause certification. Graph: Selected \
        finite front-door ADMG T→M→Y with T↔Y, original ordinary ID and empirical whole finite \
        factors. Scope: Same exact original native/external response coordinates and declared \
        target population; all three original providers and evidence standing preserved. Original \
        supported composition supplies the actual unique selected action and original source \
        trust. A bounded complete action-to-candidate table selects only that action's original \
        structural declarations. Original rank_structural orders by declared sufficiency, cost, \
        sample budget and semantic identity. This projection does not prove the supplied \
        sufficiency flag. Its artifact binds the full actual native response, both actual issued \
        callback claims, complete requested-stage and terminal contract identities, source order, \
        action dispositions, complete conditional policy and independently validated historical \
        work receipt. Consumption requires an actually executed opaque combined session matching \
        all source contents and reruns original structural ranking. Artifact bytes cannot \
        reconstruct native or callback execution authority. No new inference output: original \
        point-only native values, attested foreign values and caller-owned sufficiency \
        declarations retain their standing.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ContractBoundDesignRanking,
    states: "Estimand: Contract-bound declared objective scores and ranked candidates. Graph: The \
        graph and outcome domain declared by the validated request. Scope: Conditional on the \
        population and interpretation declared by the input. Check that the declared ranking \
        objective is eligible for the identified contract. Score active candidates and return \
        positions in the caller's declared list.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EvidenceObligations,
    states: "Can machine-readable evidence obligations be consumed under a checked semantic \
        contract? Estimand: machine-readable evidence obligations. Graph: Only an independently \
        identified fixed-graph or declared structural-scenario contract; this composition cell \
        does not identify a graph. Scope: Population, regime, horizon, conditioning, coordinate \
        support and source/target snapshot identities remain separately bound. Frozen acceptance \
        boundary: Two typed obligations retain exact population, regime, variables and proof-step \
        IDs. Separate marginal studies cannot satisfy one required joint-regime factor. This \
        record alone grants no causal or interval support. Publishes no inferential quantity; \
        nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::EvidencePlanOverRoutes,
    states: "Which declared studies would close a failed identification, verified by each theorem \
        route and ordered by the gate and then by value net of a declared cost map? Estimand: \
        evidence plan over the routes of a failed identification. Graph: A failed average-effect \
        identification on a directed or bidirected graph over dense static variables. Scope: \
        Studies are declared in the study's population; population, regime, horizon and \
        conditioning of every study remain separately bound. Every option is decided by the \
        theorem checker of the route it is on (back-door, front-door, instrument, hedge, \
        sensitivity), not by a variable-name match. Options are ordered by the identification \
        gate (verified_sufficient, not_certified, insufficient, unevaluated, invalid) and only \
        then by the value of a single study: its expected value of sample information under the \
        caller's declared decision, prior and signal, net of the declared cost map. A subset of \
        studies has no value of its own. Costs are compared only in one unit. A proposed study \
        never establishes an assumption, a search a budget stopped is a budget and never an \
        impossibility, and the ordering carries no coverage guarantee. This record alone grants \
        no causal or interval support. Publishes no inferential quantity; nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::Planning,
    states: "For a declared randomized design and declared planning assumptions, what sample \
        size, power or minimum detectable effect does the compiled plan state, and does \
        simulating the whole procedure agree? Estimand: Sample size, power, assurance or minimum \
        detectable effect of the declared design under its declared assumptions. Graph: No graph \
        is identified. A planned trial binds no data; its randomization identifies the assignment \
        contrast when it is analysed. Scope: The declared design's randomization units, arms, \
        strata, clusters, periods and assumed outcome model; nothing about a realized population. \
        The plan solves the analytic operating characteristic of the declared design and \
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
        trials. The characteristics are statements about the declared assumptions (calibration \
        not_measured); no coverage or realized-trial calibration is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DesignExternalSignal,
    states: "Can external candidate signal and update be consumed under a checked semantic \
        contract? Estimand: external candidate signal and update. Graph: Only an independently \
        identified fixed-graph or declared structural-scenario contract; this composition cell \
        does not identify a graph. Scope: Population, regime, horizon, conditioning, coordinate \
        support and source/target snapshot identities remain separately bound. Frozen acceptance \
        boundary: P(signal=1)=1/2; posterior P(theta=1|signal=1)=3/4 and P(theta=1|signal=0)=1/4. \
        A predictive law without coherent posterior update or wrong candidate/sample ID refuses. \
        This record alone grants no causal or interval support. Publishes a point only; nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::AlignedPosteriorDecisions,
    states: "What is a study signal worth when the terminal decision is evaluated on the rows of \
        a retained joint prior? Estimand: expected value of sample information and of perfect \
        information of a declared study signal over a retained joint prior whose rows carry every \
        coordinate the terminal utilities and constraints read. Graph: Only an independently \
        identified fixed-graph or declared structural-scenario contract; this composition cell \
        does not identify a graph. Scope: Population, regime, horizon, conditioning and the \
        retained prior's identity remain separately bound; the signal sees only its declared \
        coordinate and keeps the row index, so the utilities of the unseen coordinates are \
        replayed on every posterior row. Frozen acceptance boundary: rows (response, benefit) = \
        (1/4, -8), (1/4, 0), (3/4, 4), (3/4, 0), equally weighted, with act = response times \
        benefit and hold = 0, and one binomial draw whose success probability is the response: \
        the prior value is 1/4, EVSI is 7/16 - 1/4 = 3/16 and EVPI is 1/2. A signal that does not \
        name the retained prior, a contract that differs from the retained one or a coordinate \
        the prior lacks refuses. This record alone grants no causal or interval support. \
        Publishes a point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DesignConstrainedContinuousSignal,
    states: "What is a continuous study signal worth when the terminal decision keeps its \
        chance constraint on every posterior? Estimand: expected value of sample information of a \
        Gaussian-mean study signal over a retained joint prior, each simulated signal reweighting \
        the prior rows and the best action that still satisfies the original constraint taken on \
        the reweighted belief. Graph: Only an independently identified fixed-graph or declared \
        structural-scenario contract; this composition cell does not identify a graph. Scope: \
        Population, regime, horizon and the retained prior identity remain separately bound. The \
        value is a Monte Carlo estimate under keyed replicate streams with its standard error, \
        it can be negative and it is not bounded by perfect information, because a signal can \
        make every action that pays infeasible. Frozen acceptance boundary: rows -1, 1/2, 2 with \
        masses 3/10, 1/2, 1/5, act paying state squared minus 1, hold paying 0 and act required \
        to keep 65% of the belief on rows with state at most 1: the estimate agrees with the \
        trapezoid quadrature of the predictive density times the best feasible posterior value \
        within 4.5 reported standard errors. A posterior with no feasible action refuses. This \
        record alone grants no causal or interval support. Publishes a point only; nothing beyond \
        the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DesignExternalPosteriorRows,
    states: "Can posterior rows supplied by a design engine be valued under the decision's own \
        utilities and constraints? Estimand: expected value of sample information of an external \
        design engine's posteriors over the retained prior rows, enumerated with their branch \
        masses or simulated as equally weighted draws of its predictive law. Graph: Only an \
        independently identified fixed-graph or declared structural-scenario contract; this \
        composition cell does not identify a graph. Scope: Population, regime, horizon and \
        source snapshot identities remain separately bound; the engine's identity, trust label \
        and update mode are retained and never upgraded to native. Frozen acceptance boundary: an \
        equally weighted two-state guess with posteriors 3/4 and 1/4 is worth EVSI 1/4 and EVPI \
        1/2; over rows -1, 1/2, 2 with masses 3/10, 1/2, 1/5 and the chance constraint of the \
        retained decision, branch masses 4/5 and 1/5 with posteriors (3/8, 5/8, 0) and (0, 0, 1) \
        are worth -9/40. Posteriors that do not normalize, rows that differ from the prior, or \
        branch masses that do not sum to one refuse. This record alone grants no causal or \
        interval support. Publishes a point only; nothing beyond the estimand and scope is \
        claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::FallbackEvidenceNeeds,
    states: "What evidence would resolve the identification refusal retained by an opt-in \
        fallback? Estimand: Evidence obligations, next actions, candidate templates and optional \
        study ranking for the original refused causal query. Graph: DAG or ADMG on the supported \
        one-treatment, one-outcome identification query. Scope: Proposed studies are declared for \
        the population of the original study. The directed or bidirected graph is checked for the \
        original identification failure. The evidence-needs product includes obligations with \
        their proof steps, next actions and candidate templates. A ranking requires declared \
        candidate studies and the request-specific theorem and value checks. This output is \
        separate from the causal refusal and the independently executed association. Publishes no \
        inferential quantity; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::IdentificationRepair,
    states: "Can theorem-scoped identification repair facade be consumed under a checked semantic \
        contract? Estimand: theorem-scoped identification repair facade. Graph: Only an \
        independently identified fixed-graph or declared structural-scenario contract; this \
        composition cell does not identify a graph. Scope: Population, regime, horizon, \
        conditioning, coordinate support and source/target snapshot identities remain separately \
        bound. Frozen acceptance boundary: A target-Z observation repairs the first only; a \
        Z-measuring study repairs the second only after each theorem checker reruns. A \
        variable-name match without the required population, regime or joint law stays \
        insufficient. This record alone grants no causal or interval support. Publishes no \
        inferential quantity; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DesignRanking,
    states: "Estimand: Declared objective scores and ordering of candidate designs. Graph: The \
        graph and outcome domain declared by the validated request. Scope: Conditional on the \
        population and interpretation declared by the input. Calculate the native objective on a \
        compiler-bound candidate list and evaluation context. The result may be a heuristic score \
        conditional on the declared context.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::PriorSignalAdaptation,
    states: "Can a prior bank and a candidate signal be combined into a checked decision-planning \
        input under a declared semantic contract? Estimand: prior-to-candidate-signal adaptation \
        for decision planning. Graph: Only an independently identified fixed-graph or declared \
        structural-scenario contract; this composition cell does not identify a graph. Scope: \
        Population, regime, horizon, conditioning, coordinate support and source/target snapshot \
        identities remain separately bound; a source population that differs from the target \
        needs a declared transport policy identity, which the adapter does not itself validate \
        scientifically. Acceptance boundary: two compatible, equally weighted sources with draws \
        {0.2, 0.4} and {0.6, 0.8} pool into the enumerated four equally weighted draws 0.2, 0.4, \
        0.6, 0.8 with pooled mean 1/2 and are paired with a real future-signal provider; weight \
        times prior strength sets the allocation, conflict shrinkage pulls a source toward the \
        pooled mean, and a source-to-target map is applied before pooling. A coefficient prior or \
        a structural unlock list alone is not a signal; an incompatible or unknown artifact, a \
        changed population without a declared transport policy, and any observation shared \
        between a prior source and the candidate or between two sources refuse. A noisy \
        candidate's EVSI order differs from its structural unlock order, and the existing \
        structural order is sufficiency, then cost units, then sample budget, then semantic id. \
        This record alone grants no causal or interval support. Publishes a point only; nothing \
        beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ProposalReceiptArrival,
    states: "Can the evidence a failed identification contract requires be linked, per proposed \
        study, to the design ranking that values that study, with a verifiable bundle and a \
        re-identification on arrived evidence that never treats a hypothetical derivation as \
        available evidence? Estimand: per-proposal receipt linking identification repair and \
        design ranking. Graph: Only an independently identified fixed-graph or declared \
        structural-scenario contract (the failed back-door or transport contract of the repair); \
        this receipt does not identify a graph and does not execute a study. Scope: Population, \
        regime, horizon, conditioning, coordinate support and source and target snapshot \
        identities remain separately bound; an arrival in a population or regime other than the \
        premises the derivation was verified under invalidates it. Acceptance boundary: a \
        ProposalReceipt binds, by identity and digest and never by copy, the frozen base failure \
        a proposal repairs (repair family, failed contract, unresolved obligation ids, premises \
        and data digests), the hypothetical delta and the derivation the repair family verified \
        on it, the candidate's declared cost and size, the evidence lineage and provider \
        snapshots, the ranking entry (signal request, signal identity, EVSI, net value, rank) and \
        the decision it is a value of. Hand anchors: in the back-door contract Z1 and Z2 each \
        confound T -> Y so the only admissible adjustment set is {Z1, Z2} and only one \
        observational joint law over (T, Y, Z1, Z2) repairs it, while a study of (T, Y, Z1) alone \
        stays insufficient; in the transport contract X -> Y with a selection mechanism on X the \
        source experiment do(X) measuring Y repairs it and a source observation does not. For a \
        binary state guessed for utility 1 with prior 1/2, a signal of accuracy a has EVSI = a - \
        1/2 (3/4 gives 1/4, 5/8 gives 1/8), and with cost 0.01 utility per USD the 20 USD study \
        has net value 1/4 - 1/5 = 1/20 and the 5 USD study has 1/8 - 1/20 = 3/40, so by net value \
        alone the cheaper study would lead; but a proposal's rank puts verified-sufficient \
        studies before insufficient ones and orders by net value (then the ranking's own \
        tie-breakers) within each group, so the 20 USD sufficient study has rank 0 and the 5 USD \
        insufficient study rank 1. A receipt is always hypothetical and never available evidence. \
        The bundle identity covers both artifact digests, the decision contract and every receipt \
        in canonical candidate order, so it does not depend on the order proposals were supplied \
        in. Verification recomputes each receipt from the two retained sealed artifacts and \
        refuses a candidate present in only one, a changed delta, a swapped signal, a changed \
        cost, lineage, value or decision identity, an unsealed artifact, and a bundle that does \
        not cover exactly the ranked candidates. On arrival the repair family's own checker is \
        re-run on the arrived evidence alone: the exact proposed law is verified, a delivery \
        without the needed joint law is still insufficient, and a different population or regime \
        invalidates the derivation. This record grants no causal, interval or probability \
        support. Claim policy: the supported claim is the binding of identities and the re-run of \
        the repair family's checker, with the EVSI and net-value numbers retained exactly as \
        their own routes computed them. No interval, coverage or probability claim is made; any \
        standard error or diagnostic reported by those routes stays labelled calibration \
        'not_measured'.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DesignRankingEvaluation,
    states: "Can portable design ranking artifact be consumed under a checked semantic contract? \
        Estimand: portable design ranking artifact. Graph: Only an independently identified \
        fixed-graph or declared structural-scenario contract; this composition cell does not \
        identify a graph. Scope: Population, regime, horizon, conditioning, coordinate support \
        and source/target snapshot identities remain separately bound. Frozen acceptance \
        boundary: Net values are 3/20 and 1/40, in that order, invariant to input candidate \
        ordering. Altered signal/update fingerprint, overlapping source data or incompatible cost \
        unit refuses replay. This record alone grants no causal or interval support. Publishes a \
        point only; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::RepairBoundDesignRanking,
    states: "Estimand: Repair-qualified study ranking and verified unlocks. Graph: The graph and \
        outcome domain declared by the validated request. Scope: Conditional on the population \
        and interpretation declared by the input. Construct active candidates only from \
        independently verified sufficient repair studies. Derive unlocks and preserve declared \
        positions in the ranking.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::StructureIdentification,
    states: "Estimand: Identification flags of the declared structures and their mutilated \
        counterparts. Graph: The graph and outcome domain declared by the validated request. \
        Scope: Conditional on the population and interpretation declared by the input. Apply the \
        ID algorithm independently to every bound graph and requested intervention. The output \
        does not propose or rank repairs.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::DesignStudyCandidate,
    states: "Can durable study candidate be consumed under a checked semantic contract? Estimand: \
        durable study candidate. Graph: Only an independently identified fixed-graph or declared \
        structural-scenario contract; this composition cell does not identify a graph. Scope: \
        Population, regime, horizon, conditioning, coordinate support and source/target snapshot \
        identities remain separately bound. Frozen acceptance boundary: Declared expected \
        evidence matches that joint regime and preserves sample, timing, unit and cost \
        identities. A candidate observing separate regimes cannot claim the joint factor; missing \
        unit or cost semantics refuse. This record alone grants no causal or interval support. \
        Publishes no inferential quantity; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::StudyAdditionPlanning,
    states: "Given a failed multi-source (mz) or mixed-source decision and a declared universe of \
        candidate studies with integer costs, which cheapest subset of at most three studies \
        would, if it delivered exactly the declared regimes, make the same route identify the \
        query, and which factor or proof step does it repair? Estimand: Identification of the \
        frozen multi-source/mixed-source query only; no numeric claim, no probability of success. \
        Graph: Exactly the multi-source class on route Mz (2-4 sources, 1-4 controllables per \
        source) and exactly the mixed-source class on route Mixed (at most 10 observed variables, \
        at most 16 usable distributions); the planner adds no graph of its own. Scope: The base \
        catalog's populations only: a candidate study is collected in the target or in a declared \
        source; new populations or environments are deferred (the catalog delta carries regimes \
        only). Source experiments stay inside the source's declared controllable set; the target \
        never experiments on route Mz; value-restricted studies are refused on route Mixed \
        (mixed-source states identification for every level). No new identification theorem. \
        Sufficiency is the soundness of the multi-source route (TR^mz, R-443 Theorems 3-5 and \
        Corollary 1, paper-inherited as in the multi-source limited-experiment record) or the \
        mixed-source route (sound, incomplete bounded rule search, mixed_source_proof_rules.v1) \
        re-run on the preview catalog: a candidate subset is sufficient only when the re-run \
        decision returns Identified and the derivation re-checks (binds, and for mixed-source \
        replays through the independent checker) against the preview catalog. Minimum-cost \
        intervention design is NP-complete in general (Akbari, Etesami and Kiyavash, ICML 2022; \
        graph class and intervention model not verified: paper-inherited), so the planner is an \
        exhaustive, bounded enumeration of a declared universe in cost order, not an optimizer. \
        Positivity of every proposed regime is an explicit premise (Revisiting the General \
        Identifiability Problem, arXiv 2206.01081). 'No sufficient candidate' is none_certified \
        within the universe, never impossible; the only theorem-limited shortcut is a replayed \
        multi-source ProvenNonTransportable base decision (paper-inherited through the \
        multi-source record), whose obstruction concerns the declared controllable sets, so no \
        in-controllable study repairs it; a new population or a wider controllable set is outside \
        this universe. Structural plus declared integer cost (u64 cost units); ranking key (cost \
        units, sample budget, subset size, sorted candidate ids), versioned \
        study_plan_ranking.v1. Minimality is claimed only when every strictly cheaper feasible \
        subset of at most three candidates was decided without a stop or an over-cap decision, \
        and means cost-minimal among the verified-derivable subsets of at most three candidates \
        of this declared universe under this search and rule set, never minimal sufficient \
        evidence: a cheaper subset of four or more candidates is never examined, and a cheaper \
        subset the route refuses (for example over the mixed-source usable-distribution bound) or \
        leaves underivable keeps the claim, since it is only not sufficient under this search. \
        Supersets of a sufficient subset are skipped for ranking only and listed dominated; no \
        monotonicity is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ZTransportEvidencePlanning,
    states: "A frozen z-transport failure and the declared evidence that would repair it. Nothing \
        beyond the estimand and scope is claimed.",
}
