# Antecedent 3.x roadmap

Antecedent 3.0 compiles a causal question into an analysis, runs it, and returns the answer with its identification, assumptions, uncertainty, calibration status and citations. A route is supported when it has provenance and an independent check that currently passes. Anything else refuses with a typed reason.

That independent check compares each route with a reference result. It shows that a route gives the right answer on the cases it was checked on. It says much less about what happens when correct pieces are combined: an identified expression feeding an estimator, a prepared study being retargeted, evidence being withdrawn after a decision used it, a result being exported and loaded somewhere else. Those boundaries are where a correct calculation can turn into a wrong conclusion, and they are what the 3.x releases work on.

The plan has three parts, each building on the one before:

1. Prove selected properties of Antecedent's scientific operations and of the Rust code that implements them.
2. Generate adversarial cases against the boundaries between operations, and show that the checks catch deliberately introduced defects.
3. Use the verified operations as parts the compiler can assemble, so that a new combination of methods can be supported without being written by hand. This is 3.6, and it is a research goal.

The first two parts are useful on their own. If the third never ships, the earlier releases still stand.

## What changes for users

Very little directly. Proofs, model checks and adversarial campaigns run during development and at release. They add no runtime cost and no required steps, and nobody using the library has to run a formal tool. Users see their effect in three ways:

- Defects they find are fixed, or the affected route refuses until it is fixed.
- From 3.1, every capability that produces a scientific result is reached through the compiled study path. A direct path that bypassed it is deprecated with its compiled replacement named, and removed in 4.0.
- From 3.2, what may feed what is decided by what each result declares and what each operation requires, not by a list of pairings. A result, prepared study or plan reports each contributing operation's measurement record and whether the computation lies inside its design.
- From 3.5, results from selected workflows carry assurance evidence that can be read through the existing result inspection.
- From 3.6, if the research succeeds, some method combinations become supported without a dedicated implementation.

Support, refusal codes and calibration status keep their 3.0 meaning. Verification evidence never raises a result's standing by itself.

## At a glance

| Release | Focus | What to expect |
| --- | --- | --- |
| 3.1 | Formal foundations and one compiled path | Proof and verification toolchains in CI. Identity, standing and acceptance properties machine-checked across every place they apply, against production Rust where the tools reach. An adversarial campaign that fails when a known defect is introduced. Every capability that produces a scientific result runs through the compiler under one support model. Decisions across trade-offs learned from recorded choices. |
| 3.2 | Scientific state and contracts | Proved rules for evidence withdrawal, supersession, reuse and artifact acceptance. Operation sequences generated from the specification and replayed against the Rust implementation. Composition that keeps unresolved assumptions. External models admitted as relational learners, conditional laws and discovery proposals. Predictive laws that can be assessed, given intervals, reconciled, stacked, conditioned and replayed through the compiler. Composition decided by what each result declares and each operation requires, with the rule proved in Lean, its Rust admission kernel machine-checked, and generated compositions replayed on production code. |
| 3.3 | Causal derivations | Proved identification rules tied to their Rust counterparts. Generated valid and invalid causal compositions checked against those rules. |
| 3.4 | Statistical computation | Verified estimation building blocks and numerical kernels, including proofs of the numerical correctness of the predictive-operation kernels. Checkpointing beyond the 3.1 pilot. Generated tests for invalid variance, dependence and positivity constructions. |
| 3.5 | Proof-carrying results | Two end-to-end workflows whose results carry independently checkable assurance evidence. A dedicated adversarial release gate. |
| 3.6 | Method synthesis (research) | A method combination with no hand-written implementation, derived, compiled, executed and checked against an independent reference. |

3.1 to 3.5 are engineering milestones. Work can move between them, and a release can be split or deferred. 3.6 ships only if its entry criteria are met; otherwise that release carries more of the 3.1 to 3.5 work instead and makes no synthesis claim.

## 3.1: Formal foundations and one compiled path

3.1 sets up the tools, shows that the approach works on real code, and carries its three properties across every place they apply. It also brings every capability that produces a scientific result into the compiler, because everything later in 3.x attaches to compiled operations: a capability left beside the compiler would get no operation record, no assurance and no synthesis.

What it delivers:

- A pinned Lean 4 / Lake toolchain, with reproducible proof builds locally and in CI.
- A comparison of Rust verification tools (Aeneas/Charon, Verus, Creusot, Kani) on representative production code, recording what each can translate, what it has to trust, and what its proofs cost. One becomes the primary route; others are used where they fit better.
- Lean definitions of the basic scientific objects: quantities, assumptions, identities, and what a contract means.
- One description for every verified operation (see [operation records](#operation-records)).
- An assurance record format: the property, the specification and code it covers, the tool and version, the inputs, what is trusted, the result, and what invalidates it. CI checks these records the way it checks the existing evidence records.
- A first adversarial campaign: property-based generation (proptest, Hypothesis, and Plausible for Lean specifications) over identity and contract operations, with deliberately invalid compositions and negative controls. It runs through the existing gates and test runners.
- One compiled path. Every user-facing capability that produces an estimate, interval, posterior, decision, ranking, forecast, test, discovered structure, transported effect or attribution runs through the compiler: one support model, typed refusals, a contract and claim, and evidence binding. This covers the effect families that declare their adjustment, transport and observation recovery, counterfactuals beyond the current routes, measurement models, composition and joint laws, evidence synthesis, adaptive, choice, sequential and predictive procedures, sensitivity and validation, decisions, and design ranking, and puts the families that already lower to compiled programs under the same support model as the support matrix. A second public path to a computation that has a compiled route is deprecated in favour of it and removed in 4.0; the gate that finds such paths checks types and methods, not only names.
- Decisions across trade-offs: deciding when the weights between outcomes are uncertain, and learning them from recorded choices, through a compiled route in Rust and Python.

The proof targets, each across every place it applies:

- A scientific identity does not change when declarations are reordered in a way defined as irrelevant, and any relevant change changes it. This covers every order-insensitive identity encoding, including identities recomputed from decoded bytes, and the lists whose order is deliberately significant.
- A contract transformation cannot raise a claim's standing. This covers every claim operation, checked claim composition, handoff receipt chains, transformation reports, and revalidation of support, trust and calibration.
- Artifact acceptance requires an expected identity established separately from the artifact. Every loader that accepts an artifact offers a form that requires one, bound through one checked comparison.

The first adversarial properties:

- Changing a scientifically relevant part of a target invalidates reuse of the old identity. An irrelevant permutation keeps it.
- Removing a required premise causes a refusal or leaves an unresolved obligation.
- A mismatched artifact expectation is rejected.

Done when:

1. At least three nontrivial properties are machine-checked, at least one of them against production Rust and not only a Lean model.
2. Breaking a verified property makes CI fail.
3. Changing a dependency of an assurance record invalidates or reruns it.
4. The adversarial campaign runs against production code, has positive and negative cases, fails if required cases are missing, and catches at least one deliberately introduced defect.
5. All of it runs on pinned open-source tools.
6. Each proof target names every place it applies, and each place is either machine-checked against production code, checked against a specification with generated cases on production code, or listed with the reason it cannot be.
7. No capability that produces a scientific result is reachable except through the compiler or a deprecated path with a compiled replacement, and every compiled route is decided by one support model.

If Aeneas cannot translate the chosen Rust code at a reasonable cost, use a direct Rust verifier or verify a smaller kernel. Proof scope is not widened to justify a tool that does not fit.

Scientific composition depends on the meanings, evidence and assumptions of the
inputs. An operation declares the capabilities it consumes. The compiler checks
them against the producer's contract and reports unmet obligations. A producer's
graph class, inference method or artifact family constrains a consumer when it
changes a scientific premise or a required execution capability. Verification
cases can focus on concrete routes. For a reusable boundary, exercise distinct
compatible producers where available and refuse an incompatible one. New producers
that satisfy the same contract should compose through the existing consumer API.
3.2 makes this true of every capability that carries a law, by declaration (see
[Composition](#composition)).

### Assess and reuse existing observations

A reproducible preparation step turns timestamped records into inputs for the
existing compiled longitudinal queries. Declare the unit and period, time origin,
eligibility, available alternatives, assignment and its probability when known,
actual exposure, observation windows and missingness or censoring. Retain the
source snapshot and the preparation declaration in the compiler's data identity
and in exported results. Rust owns timing, eligibility, exposure, and censoring
semantics. Python marshals the declarations and reads the prepared result. Verify
ties and duplicate events, time-cutoff leakage, and the difference between no action, failed delivery and an
unobserved outcome. Longitudinal regime, survival, competing-risk and
sequential-contrast queries bind to prepared timestamped tables, and longitudinal
regimes keep censored and unobserved subjects under a declared retention model,
a declared period grid and baseline-fixed eligibility. One documented Python path should prepare the same records
for both an observational comparison and a recorded randomized assignment, with
each route checking its own assumptions. [Temporal designs](docs/guides/temporal-designs.md)

A host can have observations before it has a study design. Start from a scientific
question about two actions or two prespecified policies and an outcome. Declare the
population, eligibility, the time at which each action can be taken, the information
available before it, and the outcome horizon. Use the existing compiled observational
and longitudinal query routes to assess which parts of the question the observations
can answer. Keep an observed group comparison, a causal estimate under declared
premises, and an identification obligation distinct. Retain the source snapshot,
adjustment and overlap diagnostics, and any material limits from missing history or
follow-up. [Observational policies](docs/guides/heterogeneous-effects-and-policies.md#observational-policy-value)
· [Longitudinal regimes](docs/guides/temporal-designs.md)

Carry eligible evidence into the existing prior and study-ranking contracts. Require
matching estimands and units, stable source observation identities, and an explicit
transport or scientific mapping when the source and target differ. If an observation
only supports an association, keep it available for hypothesis formation or an
explicit sensitivity scenario and name the evidence needed for a causal reading.
Retain the borrowing weight and provenance beside a weak-prior comparison. Let the
host use the existing study ranking and decision criteria to choose a follow-up
design, with a predeclared response to disagreement and a trial-only reading.
[Prior transfer](docs/priors.md) · [Study ranking](docs/design-ranking.md)

Deliver this first as a documented Python workflow and an end-to-end verification
case composed from the existing contracts. The case should distinguish a misleading
unadjusted comparison from a known causal effect, refuse a policy whose actions lack
support in the relevant histories, and refuse a prior that changes the outcome
horizon or reuses the same observations as new evidence. Exercise agreement and
disagreement with independent follow-up evidence and verify that neither path changes
the standing of the earlier claim. Add a typed adapter only where an existing
producer cannot express a consumer's required binding.

### Carry evidence across study and decision contracts

Start with one decision that asks for evidence, accepts a supported study's result,
and recomputes when that evidence changes. Use scientific quantities, existing
producer and consumer artifacts, and the evidence ledger for that handoff.
Add Antecedent adapters where a step currently loses a premise or identity.
[Scientific interfaces](docs/guides/build/scientific-interfaces.md) · [Evidence ledger](docs/evidence-ledger.md)

Make arrival a producer-to-decision connection in the compiler. Bind the arrived
artifact and its observed evidence to the retained proposal and the decision's
input contract, then ask the original decision engine to evaluate it. The join
must carry the producer's coordinates, uncertainty meaning, provenance and
current standing. A point contrast from a fixed trial is one conformance case.
Also exercise a history-dependent result and a joint outcome law. Refuse missing
or mismatched evidence or insufficient uncertainty representation at the common
boundary, and keep historical replay available after withdrawal.

The common proposal binds the protocol, quantities, representation and enrollment
rule. Fixed trials and adaptive posterior means replay against their original
decision. A full-history observational delivery now independently replays its
longitudinal posterior, verifies the episode count and supplies the aligned
world means to the original decision. Its valuation retains the joint prior and
reconstructs the original utility on each draw. An adaptive choice experiment
binds its design space, selection rule, stopping rule and participant namespace
to the proposal; its delivered task and response log is authenticated against that
declaration, and the exact choice posterior is replayed through the original
decision. Fixed and adaptive trial and choice results have a current-use ledger check. [Arrived-study execution](docs/conformance/proposals__arrival.md)

- **Adaptive study arrival.** Connect the proposal and decision lifecycle to an existing
  supported adaptive-inference route. Bind the assignment policy, probabilities at
  assignment, exposures, outcome availability, looks and stopping rule to the delivered
  evidence. Verify that replay preserves the interpretation and calibration of the
  supported procedure. [Adaptive inference](docs/adaptive-inference.md)
- **Transfer and measurement bridges.** Verify a source-to-target mapping on one
  held-out hybrid study, and reuse its artifact only for matching populations, regimes
  and outcomes. Preserve uncertainty and dependence when combining overlapping sources.
  Treat export privacy and scientific overlap as independent checks. [Scientific bridges](docs/scientific-bridges.md)

  The binary-prevalence bridge can replay originating survey rows, paired calibration
  rows, the transport derivation, and its propagated spread. It checks the paired
  rates and detects overlapping survey and calibration membership. The native
  finite joint observation model binds those retained sources and behavior rows to
  the original decision. Within the declared hypotheses, a participant observed
  across sources contributes one joint likelihood term. Replay preserves aligned
  measurement and behavioral uncertainty through the compiled utility.
  The joint participant model extends this to continuous parameters on retained draws or
  exact grids, exchangeable group-level parameters, and mixed Gaussian and categorical
  fields. It composes measurement, behavior, trial and choice sources by stable participant
  identity through one joint likelihood and refuses independent pooling of shared participants.
- **Externally produced decision inputs.** Exercise one retained joint predictive law
  from a specialized simulator through a decision contract with action-specific outcomes.
  Prospective valuation under nonlinear utility and statewise constraints covers finite
  signals, continuous signals (Monte Carlo reweighting of the joint prior rows, replayed
  from the retained seed) and a design engine's own posteriors over the prior rows, which
  the sealed artifact retains with the provider's identity and trust. Further routes
  beyond that need a concrete decision, with explicit utility, dependence and replay semantics.
  [Design ranking](docs/design-ranking.md) · [Composition verification](docs/composition-verification.md)

### Evaluate and refresh intervention policies

- **Give each answer its own scientific scope.** Demonstrate a descriptive index,
  a fixed-horizon risk forecast and an intervention effect on the same records.
  Carry distinct claim roles into the decision and refuse a forecast offered in
  place of an interventional outcome law. Verify a case where an anomaly or strong
  predictor points to the wrong intervention. Use the existing evidence-plan path
  to describe a test when intervention evidence is missing.
  [Predictive assessment](docs/predictive-assessment.md) · [Scientific interfaces](docs/guides/build/scientific-interfaces.md)
- **Support a bounded action set.** Extend the lowered policy representation for
  a finite set of named actions, including a declared baseline, and one bounded
  numerical parameter where the action admits it. Bind actions to pre-action
  history, feasibility, costs, and the compatible response model. Compare a
  history-dependent rule with a fixed schedule on aligned draws and check unsupported
  actions, unavailable history, and preferences that change the choice. Add one
  finite shared-budget allocation case across target groups with explicit costs and
  constraints. A policy over clustered units whose responses depend on others' treatment
  is valued through a declared exposure mapping and fitted exposure-response, with
  cluster-bootstrap uncertainty, and decided through the ordinary contract.
  [Adaptive policies](docs/adaptive-policies.md) · [Decisions](docs/decisions.md)
- **Reuse a checked policy and update when evidence changes.** Export, inspect and
  evaluate one lowered policy in a fresh process with a separately retained identity.
  Check scope and current evidence, and verify that applying it does no fitting or
  search. Support one incremental likelihood update with disjoint new observations,
  independent batch recomputation as an oracle, and explicit refusal or refit when
  inputs, model assumptions or evidence identity change. Extend the existing transfer
  case with checked hierarchical borrowing across groups and a conflicting target.
  [Recalculation](docs/recalculation-capabilities.md) · [Evidence ledger](docs/evidence-ledger.md)
- **Evaluate follow-up evidence and event outcomes.** Compose a bounded sequential
  value-of-information case that compares stopping with collecting another declared
  batch, accounting for cost and the current decision. Verify it by enumerating a
  small case and exercise the applicable stopping procedure. Demonstrate the existing
  randomized competing-risk route and add a scoped recurrent-event outcome with a
  declared risk set, follow-up, and within-unit dependence. Distinguish a first-event
  probability from a repeated-event count or rate.
  [Adaptive inference](docs/adaptive-inference.md) · [Survival outcomes](docs/guides/designs/survival-outcomes.md)

Each workflow goes through the compiler and is exposed and documented in Python.
Verify both matched use and refusal. Use formal checks where the contract admits
them, including action feasibility, evidence identity and publication boundaries.
The host retains authority over source access, scheduling and intervention delivery.

### Evidence-driven mechanism specialization and revision

Mechanisms are versioned objects with a lineage. Each revision is classified as a
statistical realization or a change of intervention, context, population, horizon
or structure. An identification derivation is reused only while the target and the
mechanism premises hold. Evidence roles (proposal, fit, selection, validation) are
checked against the ledger, with validation required to be independent. Alternative
structures are combined by predictive stacking on retained validation evidence and
feed a decision over structures, related mechanisms can be partially pooled under a
declared exchangeability (per parameter, or jointly over ordered coordinates with the
covariance within and between mechanisms and contexts carried into composition and
decisions), and dependent claims are revalidated after a revision.
A discovered structure is compared with the live mechanisms and proposes revisions (an
added or removed parent, a reversed orientation, an equivalence class of orientations,
a shared latent cause), each a value without standing that owes what its classification
names; the evidence a discovery read is a proposal role, and later validation must share
no observation with any role of any earlier step of the lineage.
A static PC or FCI search can be localized to the variables a change affected, the rest of the
structure fixed by declared or earlier-established statements.
A stack can be scored on validation rows each observed under a declared intervention, which
separates structures that share an observational law.
The lineage and the revision outcome replay from one artifact.
[Revise mechanisms](docs/guides/mechanism-revision.md) ·
[Mechanism selection](docs/guides/mechanism-selection.md) ·
[Composition verification](docs/composition-verification.md)

What remains:

- Uncertainty from choosing which structures to stack on observed evidence. Value
  of information over stacked structures runs through the compiled design ranking
  and is checked against an exact enumeration, and the stacked intervals have
  coverage assays for the case where one candidate is the generating structure.
  The effect of selecting among structures on the evidence is not in the interval;
  that is 3.2 (see [Predictive laws](#predictive-laws)).
- Admit external conditional laws and structural proposals as revision inputs
  through the provider and proposal contracts of [External models](#external-models),
  carrying their declared provenance and trust. Stacking and pooling cover
  linear-Gaussian and finite-table mechanisms today, and a stack of mixed families
  is refused.

Observation acquisition, candidate proposals and deployment remain with the host.

### Run a scientific workflow across worker boundaries

Exercise the existing Python host contract in two processes with an independently
retained artifact expectation. Start with a completed identification refusal and its
evidence plan, then accept the matching study delivery and recompute the decision.
Check that a later evidence withdrawal prevents current reuse even when the stored
artifact still replays. Connect proposal and arrived-decision lineage to the existing
ledger so Python callers can check scientific standing against the current revision.
Preserve typed outcomes and reasons across the handoff.
[Embedding](docs/guides/build/embedding.md) · [Saved studies](docs/guides/saved-studies.md)

Check `Execution` and `aio` on the same route. A host should be able to distinguish
computational progress, scientific stages, a final outcome, and operational failures.
Verify cancellation and lease release against an active worker. If a specialized
operation needs streaming, wire its native events into the existing Python event
types and declare the supported stages. The host supplies storage, retry policy and
process termination.

Shared-row bootstrap covariance, nested-Markov posterior chains and sequential rollout streams report completed and total units through `Execution(on_progress=...)` and `aio`, under the stage names their lowered operation declares. Sequential rollout also exercises cancellation during native resume, lease release,
and deterministic continuation from the retained checkpoint in a fresh worker.
[Sequential evaluation](docs/sequential-evaluation.md)

### Checkpoint one compiled operation

Define checkpoint eligibility by the lowered operation's work-unit, random-stream
and reduction guarantees. Verify the contract on an expensive, deterministic
operation with independent work units, such as a fixed set of bootstrap replicates. Exercise the existing
compiled selective discovery resume path across worker processes first to establish
the artifact and replay pattern. Bind the checkpoint to the lowered program,
input snapshot, implementation and assurance requirements, and random streams.
Retain completed work by stable unit identity and reduce it in the original order
before publishing a result. Expose inspection and verified resume through Python
using the existing execution and artifact contracts.

The shared-row bootstrap covariance, the nested-Markov posterior and the policy rollout checkpoint by replicate, chain and stream through one mechanism, and a saved checkpoint resumes in a fresh process under a separately retained identity. [Saved studies](docs/guides/saved-studies.md)

Verify a deliberately interrupted run against uninterrupted execution. Cover a worker
restart, a duplicate delivery, incompatible or tampered state, and cancellation before
publication. The checkpoint carries computation state and no claim standing. Use a
formal check for exactly-once contribution and the publication rule where practical,
and test the actual numerical route against its uninterrupted result. 3.4 expands
checkpointing to other compiled operations once the pilot has established a supported boundary.
[Selective discovery](docs/selective-discovery.md) · [Artifact format](docs/artifacts.md)

## 3.2: Scientific state and contracts

3.2 applies the tools to the parts of Antecedent that track what a result is allowed to claim over time: the evidence ledger, reuse of prepared studies, and exported artifacts. These behave as state machines, so the main techniques are transition specifications with proved invariants, with generated traces replayed against the Rust code.

3.2 also admits external models whose inputs or outputs are not a numeric matrix. The tabular factory, `learners.regressor` and `learners.classifier`, is 3.1: a scikit-learn-compatible model or an in-context model is a nuisance learner, each fold gets a fresh instance, and a live object is not a portable prediction map. What remains is a relational learner, a conditional law used as a mechanism, and a structural proposal. See [External models](#external-models).

The third part of 3.2 is forecasting. Composed and external predictive laws get calibration evidence, intervals, reconciliation, stacking, observation queries and temporal counterfactuals as compiled capabilities. See [Predictive laws](#predictive-laws).

The fourth part is composition. It is not an extension added to what 3.1 built: it makes sure the capabilities generalize. What may feed what is decided by what each result declares and what each operation requires, for existing capabilities as much as new ones. It sits beside the formal work because that work answers whether composition can be trusted. See [Composition](#composition).

What it delivers:

- Transition rules for creating, withdrawing and superseding evidence and for which evidence is current, with selected invariants verified against the Rust ledger.
- Rules for when a prepared analysis may be reused after branching, retargeting, rebinding data or changing an assumption.
- Rules for artifact identity, replay, and current versus historical authority.
- Machine-readable obligations on scientific contracts, and rules for keeping, discharging or passing on unresolved premises when operations compose.
- A state-machine specification in Lean 4, the proof tool already pinned, so the release adds no tool. Invariants are proved on the specification for operation sequences of every length. A Lean program enumerates every operation sequence up to a stated length over a stated small alphabet, and a Rust test replays each one against production code and compares statuses and refusal codes. They cover evidence changes, preparation and retargeting, artifact export and acceptance, identity changes, reuse after a dependency changed, and composition of compatible and incompatible quantities. Composition of laws is specified and replayed under [Composition](#composition).
- Minimized counterexamples kept as permanent regression tests.

Done when:

1. Withdrawn evidence cannot regain authority through any supported transition, reuse or artifact path without new justification.
2. Reuse after a relevant dependency change is rejected within the verified scope.
3. A composition of at least two operations keeps its unresolved premises and rejects incompatible meanings.
4. Selected invariants are proved on the transition specification. Every operation sequence up to a stated length and alphabet is generated from it and replayed against the matching Rust operations, with the same statuses and refusal codes.
5. A deliberately introduced fault in identity checking, dependency tracking or authority transitions is caught by trace replay.
6. Assurance records keep properties proved on the model apart from the finite set of traces run against the implementation.

### External models

A relational learner, a conditional law and a discovery proposal are one 3.2 deliverable. Each reuses the learner, mechanism, fold, provenance and execution contracts that already exist. Antecedent does not implement the model, and no foundation-model package becomes a dependency. Tests use deterministic stand-ins. Nori and Kumo are examples of the call shape in the tutorials.

What it delivers:

- A relational learner declares the tables, relationships and entity identities it may read, and a per-entity time cutoff. Each fold receives only that view. Held-out labels and post-treatment columns stay outside it. The snapshot and the information scope are part of the fit receipt. A counterfactual request names the inputs it changes.
- A conditional law can be an executable mechanism inside a composed model. It supplies batched conditional means and samples, and a CDF, quantile or density when the provider declares that operation. The declaration names the parents, the support, what stays invariant across regimes, and how disturbances couple across worlds. Provider identity, uncertainty semantics and external trust stay on the result. A law the host fitted elsewhere and an external forecaster enter the same way. This extends mechanism composition.
- A learned model may propose an initial graph or rank candidate changes. Proposals are checked against the declared constraints and scored by the existing search. Where a sampler needs it, the proposal probability is the correction. A proposal is search guidance. Prior evidence and a discovered structure remain separate claims, and the receipt names the model that proposed the graph. An initialization-only proposal can land before transition proposals.

Tutorials for a relational model, a probabilistic mechanism and a learned discovery model land with these contracts, including fold isolation, leakage, portability and scientific standing for those inputs. The tabular and in-context tutorials are the 3.1 half of that documentation.

This part is done when:

1. A relational fit cannot read a held-out label or a column past its cutoff, and that scope is in the receipt.
2. A mechanism provider runs under an intervention only for operations it declared, and a missing operation is a typed refusal.
3. A structural proposal can change which graphs are searched and cannot raise the standing of the graph it proposes.

### Predictive laws

A predictive law is a joint distribution over future or unobserved quantities. It comes from a fitted mechanism, a composed model or an external provider. 3.1 carries one through a decision contract and stacks alternative structures. 3.2 makes the predictive law an object the compiler works on: it can be assessed, given intervals, reconciled, stacked, conditioned and replayed. Each of these is reached through the compiled study path and is available from Python in the same release. How they compose is set out under [Composition](#composition).

What it delivers:

- **Scoped assessment as evidence.** A calibration assessment of a composed or external predictive law is an attesting record. It names the population, horizon, quantities and scoring rule it covers and is bound to the identity of the law it assessed. A use outside that scope carries no calibration statement from it.
- **Conformal intervals for any predictive law.** Split and rolling calibration, an adaptive variant for dependent sequences, and conformalized quantiles. The interval states the exchangeability or dependence assumption it rests on.
- **Probabilistic hierarchical reconciliation.** Sample-based minimum-trace reconciliation of a joint law over a declared aggregation structure. The reconciled draws are checked for coherence with that structure, and the reconciliation is part of the result's lineage.
- **Uncertainty budget.** A composed result reports how much of its variance each layer contributes, such as measurement, mechanism, transport, structure choice and forecast, with the interaction remainder stated. The parts add up to the total within a stated tolerance.
- **Intervals where a route returns a point today.** Transport, horizon composition, inverse queries, and policy and regime values that feed a forecast return an interval, with the dependence between the composed parts carried into it.
- **General temporal counterfactuals.** Multi-step and nonlinear counterfactuals, counterfactuals on state-space models, and replay of an event path under a changed intervention with the inferred disturbances held fixed.
- **Nowcasting observation models.** Series observed at different frequencies, window-aggregate operators (a sum, mean or end-of-window value over a declared window), and a ragged edge where series stop at different dates.
- **Observation queries on continuous joint laws.** Condition a continuous joint law on an observed value, an interval or an aggregate, and get the conditional law back with its own identity.
- **Continuous and multi-surrogate indices.** A surrogate index over a continuous surrogate or over several surrogates. Its standing comes from validation evidence that shares no observation with the fit.
- **Stacking of predictive laws with selection-aware uncertainty.** Predictive laws from different families are stacked on retained validation evidence. The interval accounts for the weights having been chosen on evidence. This adds the effect of selecting among structures to the stacked intervals of 3.1, and value of information over a stack then uses that uncertainty (see [Evidence-driven mechanism specialization and revision](#evidence-driven-mechanism-specialization-and-revision)).
- **Wider measured scope for joint Bayesian transport.** The measured scope grows to many sources and many covariates.
- **Regime-aware predictive laws.** A forecast runs through discovered regimes or change points. Uncertainty about regime membership and change location is carried into the forecast. The discovered regimes are a proposal and gain no standing from being forecast through.

A law the host fitted elsewhere and an external forecaster enter all of this as conditional laws under [External models](#external-models).

This part is done when:

1. A predictive law assembled from at least two of these operations, for example a nowcast that is reconciled, stacked and given a conformal interval, runs as one compiled study and replays from one artifact.
2. Every interval added here has its own coverage measurement. A scoped assessment, a coherence check or an uncertainty budget never stands in for one.
3. An assessment record is rejected for a law, population or horizon other than the one it names.
4. Reconciled draws satisfy the aggregation structure exactly, and the uncertainty budget's parts reproduce the total.
5. A temporal counterfactual with no change to the intervention reproduces the observed path.
6. A forecast through discovered regimes reports the regime uncertainty it carried, and a stacked interval is wider than one that ignores selection in a case where selection matters.

### Composition

What may feed what is decided by what each result declares and what each operation requires, never by a list of pairings. 3.1 states that new producers satisfying the same contract compose through the existing consumer API. This part makes that true of every capability that produces or consumes a law, existing and new, and only the science prevents a composition. It sits beside the formal work on purpose: the formal work answers whether composition can be trusted.

What it delivers:

- **A declaration on every law-carrying result.** A result that carries a law states what it is a law of, the reading and regime it holds under, its premises and unresolved obligations, and the evidence behind it. Existing results come under it, not only new ones: every producer of a distribution, posterior, sampling law, forecast, event law, and transported or counterfactual law. The stored distribution artifact carries its evidence.
- **Admission by declaration.** An operation admits a law when its declaration meets what the operation requires, and then yields a declared law. Hand-maintained tables of which producer may feed which consumer are replaced by this rule.
- **Premises and refusals.** A missing premise is supplied by derivation, by a test, by an assumption carried as a named obligation, by evidence, or not at all. Refusals fall into scientific, engineering defect, resource and standing classes, and the existing refusals are classified the same way.
- **One table of operations.** Transport, condition, roll forward, nowcast, aggregate, reconcile, stack or combine, intervene, counterfactual, interval, assess, decide and attribute are each specified once: what the operation requires of its inputs and what it does to the reading, regime, obligations and standing of its output. The existing implementations of each accept and emit declared laws. Decision is the terminal operation, and its outcome guard is a predicate on the declaration.
- **One law representation and one planner.** Every law-carrying result is a declared law in one representation, read the same way by every producer and consumer, and the propagation chain is extended to become the plan graph. No parallel law type, meaning vocabulary or second planner is kept.
- **The plan as a graph of operations.** A composition is compiled as a graph, run as one study and replayed from one artifact. A chain is a plan with the plan's identity and wire format. The earlier chain formats are retired and refused with a reason that names the conversion; a 3.1 patch release converts records written in them once the new format is fixed.
- **Units.** An operation is a unit at each input shape its specification admits, where a shape is a compatible shape of the declared law: the attributes that change what the operation computes. A chain is not a unit. A unit from an earlier release that named a chain is restated as the operations it chains. Carry verification only for the operation outputs independently checked at the exercised shapes; an earlier chain check kept for nothing else runs as a diagnostic case of the shapes it exercises.
- **Standing and the measurement trail.** Each statement has its own standing, and no operation raises it. A result, a prepared study or a plan returns each contributing operation's existing measurement record and whether the computation lies inside that record's design. Nothing states or implies that individually calibrated operations make a composition calibrated. Where existing records support them, further error diagnostics for a composition, such as composed error and a conformal reset, are added and never required. A measurement record is a method's calibration record, not a measurement of the user's quantity. Standing per statement and the trail are assurance of their own kind: they are read from the records units already hold, and create none.
- **Python.** The same capabilities, in Python idiom.

The proof targets:

- The rule is stated in Lean: admission is a predicate on declarations, an admitted operation yields a declared law, no operation raises standing, and reading, regime and obligations propagate as specified.
- The admission kernel, the small pure Rust functions that decide admission, is machine-checked against that statement through the primary Rust verification route chosen in 3.1.
- Each operation's specification is checked against the Lean rule by replaying generated compositions on production code: every pair of operations, and longer compositions generated only from specifications that are reachable. Deliberately introduced faults are caught, and minimized counterexamples are kept as regression tests. This fills the composition area of the trace replay under [Scientific state and contracts](#32-scientific-state-and-contracts).
- The structural properties the rule relies on are proved for the operations that have them: aggregation is an exact linear map, reconciliation is a projection onto the coherent laws and fixes every coherent law, a conformal interval's guarantee depends only on ranks under its premise, and conditioning and reweighting are the only operations that can amplify incoming error.

What 3.2 does not prove is that each operation's numerical output is the right law. In 3.2 independent verification checks the method and tests demonstrate handling of admitted shapes. The numerical proof is in 3.4.

The adversarial properties:

- An inadmissible composition is refused however good its parts' records are.
- An observational law offered as an action's outcome is refused, or carries the named assumption.
- Overlapping evidence between parts of a composition is detected.
- A composition never reports better standing than its parts.
- A law the declaration does not admit is refused through an existing route exactly as through a new one.

This part is done when:

1. Every existing capability that produces a law composes under the rule, or is listed with the scientific reason it cannot.
2. No table of permitted producer and consumer pairings remains, and a new producer whose declaration meets an operation's requirements composes with it without changes to the consumer.
3. Every operation in the table has a specification, and every existing implementation accepts and emits declared laws.
4. The rule is proved in Lean, the admission kernel is machine-checked against it, and generated compositions replay on production code with the same admissions, refusals and standing.
5. A deliberately introduced fault in admission, standing or obligation propagation is caught, and its minimized counterexample is kept.
6. A composition reports each contributing operation's measurement record and whether it lies inside its design, and reports no calibration of its own from them.
7. Chains run as plans in one format, every earlier chain check is converted to declared laws, and the same compositions are available from Python.

### Order of work

The order follows what depends on what, and also what a later step would change underneath an earlier one. Composition is not a final step: the law, the operation and the execution path every capability is built on are fixed first, and capabilities are then built on them once. A capability built before those are fixed is rebuilt each time one of them moves. A step is finished when its exit condition holds. Formal work that reads only fixed specifications, and work independent of the rest, fits wherever there is room.

Specifications are edited in place. Before a new decision record is written, the existing ones are checked, and the record that already owns the subject is extended. A new record is written only for a subject none of them covers.

1. **Decisions.**
   - The state-machine tool. Decided: Lean 4, with sequences enumerated by a Lean program and replayed by a Rust test. A tool that needs Node or a JVM is not adopted.
   - The form obligations take on contracts and on the intermediate structures that pass between operations, and which existing structures carry them.
   - What a predictive law is as a compiled object: its identity, the operations it may declare, and how it relates to the mechanism, provider and decision contracts that already exist.
   - What a law declares, the rule that admits a law to an operation, and how a missing premise is supplied, written once so that existing producers and new ones are held to it.
   - What an input shape is, what evidence a method owes at each shape, and how a composed statement reads the measurement records of its operations.
   - For each capability under [Predictive laws](#predictive-laws), the method, its premises, and the pinned external reference its verification will compare against.

   Exit: each decision is written into the record that owns its subject, and the open questions for 3.2 are closed or restated as narrower ones.
2. **Foundations.**
   - Transition rules for the evidence ledger and the state-machine specification of the ledger as it is today.
   - Obligations carried through one existing composition.
   - A conditional law as an executable mechanism, with the predictive law's identity.
   - The composition rule stated in Lean, the declaration on every existing law-carrying result, the existing refusals classified, and one specification per operation.

   Exit: a ledger invariant is proved on the specification and the generated traces replay against the Rust ledger. A provider-supplied conditional law runs inside a composed model, and an undeclared operation is a typed refusal. Every existing producer of a law declares it, or is listed with the scientific reason it cannot.
3. **The law contract.** One representation of a declared law, one identity for a law and a plan, and one wire format for a chain, which is a plan. The earlier chain formats are retired, and a conversion writes their records in the new format. Every operation derives its output declaration from its inputs, so a premise raised anywhere reaches every downstream result. One provider identity, and an assessment that seals its scope when it is produced.

   Exit: the declared-law type, the identity encodings and the plan wire format are fixed, the recorded chain fixtures convert and recompute the same values, and the identity fixtures are regenerated once. Nothing built later changes them.
4. **The operation contract.** Every refusal an operation can raise is classified, and each engineering refusal on a composition path is counted, so that the count can be driven to zero as capabilities land. Resource bounds come from execution budgets, not fixed maxima. The measurement trail and per-statement standing are part of every result's shape. The generated compositions run from fixtures generated from the specifications, so an operation that lands is exercised against every operation it can meet without tests written per pair.

   Exit: adding an operation means its specification, its kernel, its statement and its registrations, and everything else is derived from them.
5. **One execution path.** Input resolution, resource checks, retention, recalculation and result assembly are shared by every operation of the plan. The trail is built by one traversal. Python reaches every composition through one native bridge and one preparation lifecycle.

   Exit: two existing operations run on the shared path with unchanged identities and results, and a new combination of existing operations runs in Rust and Python with no new executor, binding or trail code.
6. **Capabilities on the path.** Each lands on the shared path, accepts and emits declared laws from the start, and is entered in the table of operations. These groups run side by side.
   - Evidence and intervals: scoped assessment as an attesting record, then conformal intervals, then intervals for the routes that return a point today, then the uncertainty budget. The budget is last because it needs a variance from every layer.
   - Temporal: observation queries on continuous joint laws, then nowcasting observation models, then probabilistic reconciliation, then general temporal counterfactuals. Nowcasting and reconciliation share the aggregate operators, and the counterfactuals reuse the state-space models.
   - Structure: stacking of predictive laws with selection-aware uncertainty, then regime-aware laws, then discovery proposals, using the assessment evidence and the temporal models above.
   - External models: provider laws in composed models, transported and given intervals; relational learners; continuous and multi-surrogate indices.

   Exit: every route named under "intervals where a route returns a point today" returns an interval, and the budget's parts reproduce the total on a composed result; a mixed-frequency nowcast with a ragged edge is reconciled over a declared structure, and a counterfactual with an unchanged intervention reproduces the observed path; a stack of laws from different families carries an interval that accounts for selection, and a proposal changes the search without raising the standing of what it proposes; the relational done-when conditions under [External models](#external-models) hold, and a surrogate index takes its standing from validation evidence that shares no observation with the fit. A nowcast reconciled, stacked and given a conformal interval runs as one compiled study and replays from one artifact.
7. **Composition closure and units.**
   - Every existing law-producing capability rechecked against the fixed contracts, and the hand-maintained producer and consumer pairing tables removed.
   - Units derived once from the final compiler: operations at each input shape their specification admits. Earlier checks of chains are converted to compositions of declared laws and keep credit only for what they verified independently.

   Exit: every existing law-producing capability composes under the rule or is listed with its scientific reason, no pairing table remains, no engineering refusal remains on a composition path, nothing chain-shaped is a unit, and the same compositions run from Python.
8. **Formal correspondence.** The admission kernel machine-checked against the Lean rule, replay of every pair of operations and of longer reachable compositions on production code, and the correspondence of declarations, obligations, ledger dependence, artifact acceptance and replay with the code that runs, on production boundaries kept pure. The structural properties fit wherever there is room, since they read only the specifications.

   Exit: a deliberately introduced fault in admission, standing or obligation propagation is caught and its minimized counterexample kept.
9. **Closing.**
   - Rules for reuse of a prepared analysis and for artifact identity and authority, added to the specification once the operations they govern exist.
   - Trace replay over the full operation set, including composition, with a deliberately introduced fault caught and minimized counterexamples kept as regression tests.
   - The build consolidated and its performance measured against the baseline before any evidence is earned.
   - The wider measured scope for joint Bayesian transport.
   - Evidence earned once, after the code it binds is fixed: verification, fuzz, adversarial and formal records carried where the code is unchanged, and one measurement of every interval added in this release.

   Exit: the done-when lists of all four parts of 3.2 hold.

The public Rust and Python surface of steps 3 to 7 lands after the 3.1 API settles. Until then that work stays behind internal boundaries.

## 3.3: Causal derivations

3.3 moves from bookkeeping to the causal mathematics: the rules that turn a question and a graph into an identified expression.

What it delivers:

- A bounded family of causal models and its semantics in Lean.
- Proofs that selected adjustment, intervention, identification or transport steps are sound under explicit premises. These are proofs about individual steps; no claim is made that a whole algorithm is complete.
- At least one of those steps connected to its Rust implementation through the verification route chosen in 3.1.
- Derivation steps written out as artifacts that a separate checker can verify, tied to the existing identification product and contract identities.
- Generated test cases built from the formal rules: inputs that satisfy every premise of a step, and inputs that violate exactly one, run through the identification compiler. The expected outcome comes from the formal rule, an independent reference or a reviewed proposition, never from the code under test.
- Metamorphic tests. Equivalent representations must give the same causal quantity. A change of population, intervention, conditioning set or horizon must never be treated as equivalent. Unsupported transport must not become identification through composition, and a model-conditional prediction must not acquire identified standing.

Done when:

1. Selected identification steps have machine-checked proofs, and at least one Rust implementation is connected to its specification.
2. A sequence of existing rules that has not been combined before is assembled and independently verified.
3. Generated cases cover valid and invalid compositions, and a deliberately omitted premise is caught.
4. Failed, incomplete and non-identified cases stay distinct.

A proof that a derivation is valid says nothing about whether its causal assumptions hold for real data. Results go on reporting those assumptions as assumptions.

## 3.4: Statistical computation

3.4 does for estimation what 3.3 does for identification.

What it delivers:

- Typed statistical building blocks with stated obligations: expectations and conditioning, weighting and covariance, marginalization and differentiation, and selected estimators. Sampling, positivity, dependence and nuisance-fitting assumptions are explicit.
- A study of influence-function and debiasing primitives, restricted to a family of targets where the mathematics is settled.
- Formal proof of the numerical correctness of the predictive-operation kernels, alongside the other estimation building blocks: aggregation, minimum-trace reconciliation, conformal rank computation, stacking weights and Shapley attribution. 3.2 proves only the structural properties of these operations and establishes their output by independent verification.
- Checkpointing expanded from the 3.1 pilot to other compiled operations, under the same exactly-once and publication rules.
- Verified implementation properties for a few critical kernels, and independent checking of interval optimization and equilibrium and root certificates. Gappa, PRECiSA or similar open-source tools are evaluated for floating-point bounds.
- Metamorphic tests: order invariance where a method specifies it, unit conversions, equivalent input representations, and valid decompositions under declared dependence. Numerical and stochastic tolerances are stated explicitly.
- Generated invalid compositions: positivity violations, incompatible sampling assumptions, unsupported dependence or covariance structures, wrong variance propagation, numerically unstable inputs. Each outcome is recorded as a refusal, an unresolved obligation, a numerical failure or a wrong answer.
- Comparison with separately implemented numerical references, and targeted mutations of estimators and certificate checks.

Approximation error, sampling uncertainty, numerical error and statistical coverage remain separate quantities throughout.

Done when:

1. Two or more statistical operations compose into a new executable computation, with their premises carried through.
2. At least two kernels or numerical certificates have independently checked bounds.
3. Invalid dependence or variance constructions produce a typed refusal or an unresolved obligation.
4. A consequential numerical or variance mutation is caught, and generated numerical failures reproduce deterministically.
5. No estimator gains a calibration claim from proof, composition or adversarial testing. Calibration still comes only from coverage measurement.
6. The predictive-operation kernels have machine-checked numerical correctness statements, tied to the Rust code that runs.
7. A deliberately interrupted run of each operation added to checkpointing matches its uninterrupted result.

## 3.5: Proof-carrying results

3.5 joins the pieces end to end, so that a result can carry evidence a separate checker can verify. It also turns the adversarial work from 3.1 to 3.4 into a release gate.

What it delivers:

- Versioned links from the scientific target through the derivation, the statistical operations and the compiled plan to the executed result.
- A small independent checker for derivations and numerical certificates that does not trust the code that produced them.
- Assurance evidence bound to exact dependencies and visible through the existing artifact and result inspection, next to the existing support status.
- Two complete workflows: causal identification through estimation, and either a feedback-system intervention analysis or a program optimization.
- A record of which links are proved mathematically, which are verified against production code, and which solver, library or execution boundaries remain unverified.
- An adversarial release gate combining specification checks, model checking and trace replay, stateful property tests, scientific mutation testing, numerical and certificate checks, and assurance-record dependency checks. It runs on successful and refused workflows and has positive and negative controls. A bounded version runs in ordinary CI and the full campaign runs before release.
- A reviewed set of required mutations: dropping a premise, changing a target identity, accepting mismatched evidence, weakening artifact acceptance, restoring withdrawn authority, raising standing silently, and dropping a dependence obligation.
- Independent review of selected theorem statements, asking whether each theorem says what the science needs, and of numerical references, asking whether they were produced independently of the code under test. Findings become regression tests where a machine can check them and are kept as documented limitations where it cannot.

Done when:

1. Two workflows carry inspectable assurance evidence with exact scope and assumptions.
2. Valid certificates, including independently produced ones, are accepted. Tampered, mismatched or scientifically incompatible ones are rejected.
3. Code or contract changes invalidate or rerun the affected checks.
4. The adversarial gate catches every required mutation within its declared coverage, and fails when selected safeguards are weakened.
5. No mandatory gate can pass with missing tests, stale evidence or an obligation that never ran.
6. At least one review finding is kept as a reproducible regression.
7. Runtime, artifact size, verification time and maintenance cost are measured and published.

## 3.6: Bounded method synthesis (research)

The goal is for Antecedent to build a valid estimation procedure for a combination of supported operations that nobody implemented end to end. A search engine proposes derivations and plans from the verified operations, and the 3.5 checker decides whether they are valid. The search engine is not trusted.

Work starts only when:

- the causal rule library from 3.3 composes,
- the estimation building blocks from 3.4 have explicit contracts,
- generated procedures can be compiled and checked independently (3.5),
- a constrained domain and its stopping and refusal rules are agreed, and
- the adversarial tooling can challenge a synthesized procedure with specifications the synthesizer did not produce.

What it would deliver:

- A restricted domain of causal targets, evidence sources, observation models and estimators.
- A search engine over the typed operations that derives causal and estimation expressions, accumulates their obligations, and produces plans through the existing compiler.
- Independent checking of every derivation and of the applicable implementation and numerical evidence.
- Adversarial variants of each synthesized procedure: missing or altered premises, incompatible evidence, invalid dependence assumptions, changed targets, unsupported steps and numerical edge cases.
- An explanation whenever a combination is unsupported, not identifiable, invalid or beyond the search budget.

Done when:

1. A held-out combination with no hand-written estimator is synthesized, executed, and agrees with an independent reference within a stated tolerance.
2. Its derivation and evidence are checked independently.
3. Invalid combinations are rejected, including at least one with a missing assumption and one with an incompatible dependence.
4. The synthesizer cannot turn an unchecked proposal into a supported result.
5. The result keeps what was checked apart from statistical assumptions, numerical limits and calibration status.

## Rules for every release

**Build on what exists.** The work extends the existing compiler, contracts, prepared studies, identified expressions, support decisions, evidence identities and artifacts. There is no second compiler, claim vocabulary or assurance framework. Formal specifications must correspond to real operations and observable behaviour.

**Say exactly what was established.** A mathematical proof, a verified implementation, a model check, a generated test campaign, a numerical certificate, an executing support check, a calibration measurement and an external review each establish something different, and none stands in for another. Passing generated tests is not a proof, and a proof does not show that real-world causal assumptions hold. Each release's notes say which kinds of evidence back each claim. They are never merged into a single "verified" label or a single coverage percentage.

**Check independently of the code under test.** Whatever proposes a derivation, test case, plan or certificate does not need to be trusted. The check must rest on an independent specification or reference. The implementation's own earlier output is only a regression baseline.

**Fail closed.** Unsupported, unproved, non-identifiable, incompatible and out-of-budget cases stay distinguishable. A failed, incomplete, skipped or empty check never counts as a pass.

**Track dependencies.** An assurance record names its specification, implementation, toolchain, inputs, seeds, configuration, premises and scope. A relevant change reruns or invalidates it.

**Keep calibration separate.** Calibration is measured when methods are stable, and code changes invalidate coverage evidence under the existing rules. Proofs, generated tests, certificates and mutation results never imply calibration, and a composition is not calibrated because its parts are.

**Apply it to what exists.** A new concept, declaration, rule or check applies to every existing capability it concerns, not only to new work. A capability it cannot apply to is listed with the scientific reason.

**Verify selectively.** A small verified kernel, a bounded model check or an independently reproduced numerical reference is often worth more than an expensive attempt to verify a whole subsystem.

**Keep it inside the project.** Users do not run formal tools, submit assurance cases, follow prescribed workflows or ask for approval to use supported features, and ordinary execution carries no proof overhead.

**Use open-source tools only.** Every mandatory check must run on free and open-source software, with no proprietary solver, hosted service, licence or credential. Versions are pinned, licences are checked before adoption, and the toolchain stays small. The candidates are:

| Purpose | Candidates |
| --- | --- |
| Scientific semantics | Lean 4 / Lake |
| Property testing of Lean specifications | Plausible |
| Rust verification | Aeneas/Charon, Verus, Creusot, Kani |
| State-machine specification and invariants | Lean 4 |
| Replaying specification traces against Rust | A Lean trace enumerator and a Rust replay test |
| Property-based testing | proptest (Rust), Hypothesis (Python) |
| Mutation testing | cargo-mutants |
| Constraint solving | Z3 and compatible SMT solvers |
| Numerical certification | Gappa, PRECiSA or alternatives |
| Fuzzing | cargo-fuzz |

A tool is adopted only where it adds a guarantee worth its maintenance cost.

## Operation records

From 3.1 on, every verified operation is described with the same fields. They are attached to the existing operation, not kept in a separate model.

| Field | Meaning |
| --- | --- |
| `inputs` | Named quantities and the kinds of evidence accepted |
| `output` | The resulting quantity and its identity |
| `premises` | Required assumptions, design conditions, support and dependencies |
| `transformation` | The formula, estimation step or computation |
| `justification` | The theorem, verification result or scoped evidence behind it |
| `implementation` | The Rust route, its identity and its execution binding |
| `obligations` | Requirements not yet met, carried to whatever uses the output |
| `limitations` | What is not justified, such as unsupported modes or numerical scope |

Composing operations keeps their provenance and meaning. An obligation is discharged only by a checked rule or valid evidence. The existence of a proof artifact discharges nothing. For operations on laws, the record is the operation's specification in the table under [Composition](#composition): its inputs are declared laws and its output is a declared law.

## Adversarial testing

Adversarial cases are generated from a formal specification of an operation, run against the production code, and compared with an independent expectation. There are three kinds:

- **Meaning-preserving changes**: a different representation of the same thing, such as a permitted reordering, a unit conversion or an equivalent intervention. The result must not change beyond stated numerical and stochastic tolerances.
- **Meaning-changing changes**: a different population, conditioning set, horizon, evidence dependency or dependence model. The affected obligations must be carried forward, rechecked or refused.
- **Invalid combinations**: incompatible estimands, missing identification premises, mismatched evidence, unsupported variance constructions, attempts to restore withdrawn authority, an observational law offered as an action's outcome. The result must be a correctly classified refusal or unresolved obligation.

Expected outcomes come from proved rules, independently specified transition systems, analytic results, separately implemented references or reviewed invariants.

Mutation campaigns inject defects that match real failure modes: dropping a premise, ignoring a population identity, treating dependent evidence as independent, bypassing an acceptance check. A campaign reports detected, undetected, non-applicable and unexecuted mutations separately. A campaign that failed or did not run is not evidence of anything, and a high detection rate says nothing about defects outside the chosen mutations.

Every failure is kept with enough information to reproduce it deterministically, minimized where that does not change the property it violates. Confirmed defects become permanent regression tests.

## CI and release gates

Ordinary CI runs the existing evidence, support, provenance and artifact gates, plus bounded deterministic adversarial tests, fast proof and specification checks, and assurance-record dependency checks. It may not silently skip a required case.

Larger campaigns, such as state-space exploration, long operation sequences, expensive Rust verification, regeneration of numerical references, mutation testing and fuzzing, can run outside ordinary CI as long as their results are reproducible and bound to exact dependencies.

The release gate confirms that the required assurance records exist, state their proposition and scope, still match their code and toolchain, and came from checks that actually ran. It also confirms that adversarial controls caught what they were designed to catch, and that calibration claims rest on their own measurements.

## Risks

Tracked through the whole line: Rust verifier coverage and the cost of maintaining proofs; how closely specifications match the implementation, which is why each property is machine-checked on production code, checked against its specification by generated cases, or listed with the reason it cannot be; admission rules broader or narrower than the science allows; the size of the trusted base; states a model leaves out; whether test expectations are really independent; defects in the test generators themselves; whether the chosen mutations are representative; the scope of numerical tolerances; CI time and cost; keeping records current; and certificate size and checking cost.

## Not planned

- Formal verification of all of Antecedent or its dependencies.
- Proving that real-world causal assumptions hold.
- Treating a proof as a coverage or calibration result.
- General theorem invention or open-ended discovery of statistical methods.
- A separate compiler, contract taxonomy or assurance framework.
- Proof overhead for ordinary users, or required workflows and approvals for applications built on Antecedent.
- Validating arbitrary natural-language scientific claims.
- Autonomous experiments or autonomous scientific decisions.
- Reimplementing every operation in several languages.
- Treating test counts, mutation scores or model-checking success as scientific certification.
- Proprietary dependencies in mandatory verification.
- Hand-maintained tables of which results may feed which operations.
- Treating individually calibrated operations as a calibrated composition.

## Open questions

Each is settled when the work reaches it.

- **3.1:** Which Rust verifier, or combination, is affordable on the first three production kernels? What correspondence can be established between Lean specifications and Rust operations?
- **3.1 and 3.2:** Which existing contract and intermediate structures should carry obligations? Which assurance records can reuse the existing provenance and evidence-record formats unchanged? Which boundaries get adversarial tests first?
- **3.2:** Which existing law-producing capabilities cannot be brought under the declaration, and for what scientific reason? The ledger specification's abstractions and its replay bounds are decided. The parent list is in the machine, checked by `withdrawn_parent_refuses_child`. Overlap, mass and dependence stay a one-step admission check, covered by the evidence-ledger tests. Digests stay the identity-site checks. Dependency and authority on this machine are length 2, a change followed by a use. Identity is the identity-site pair. An artifact that still replays after withdrawal is length 3 on the artifact alphabet, which this machine does not contain. A planted fault of each kind is confirmed separately.
- **3.3:** Which causal model family is formalized first?
- **3.4:** How are stochastic equivalence and floating-point tolerance specified for metamorphic tests?
- **3.5:** Which two workflows make the strongest demonstration? Which certificate claims can a small checker verify? How does certificate checking interact with artifact identity and standing? How is the required mutation set kept current without tuning the gate to it?
- **3.6:** Which held-out combination is a convincing but tractable test, and what domain allows real composition without hiding assumptions?
- **Throughout:** What budgets are acceptable for CI time, proof maintenance, mutation campaigns and certificate size? Which campaigns run only at release?
