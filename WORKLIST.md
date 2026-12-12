# Worklist for this branch

The working record of everything in flight on this branch: what is decided, what is written,
what is built, what is owed, and what is known to be wrong. `ROADMAP.md` says what the release
is for; this file says where each piece stands. It is updated in the same commit as the work
it describes and is deleted before the branch merges. Nothing in the repository reads it.

Antecedent is a compiler and evidence-aware runtime for causal, predictive, and decision
science. The test every item here is held to: a user combines capabilities in ways nobody
anticipated, and only the science may prevent it.

## How to read status

| Mark | Meaning |
|------|---------|
| `[ ]` | Not started |
| `[w]` | Written, never compiled |
| `[b]` | Compiles and its engineering tests pass |
| `[r]` | Reached through the compiler as a registered unit, composing with other operations |
| `[p]` | Reachable from Python in Python idiom |
| `[a]` | Assurance wired: registries, identity sites, proofs or campaign cases where owed |
| `[x]` | Done: all of the above that apply |
| `[!]` | Known wrong; must change |
| `[?]` | Blocked on a decision listed under "Open decisions" |

## 1. State of the branch

- Nothing written on this branch has been compiled. Every `[w]` item carries compile risk; each
  writer's list of uncertain signatures is summarised in section 9.
- **Build hold.** No heavy builds (cargo, nextest, maturin, Lean, Kani, Aeneas) until the release
  branch's session or the owner releases the machine. When released: dedicated target
  directory, one job at a time, `-j 6`, target directories deleted afterwards.
- **Evidence.** The version change owes every verification record. Records stay owed until the
  prior release is fully earned and locked; then the release branch is merged in and one carry
  is made from its final earn commits. Owed records are not a blocker before then.
- Nothing is pushed.
- Worktrees: this branch; `decision-outcome-guard` and `ledger-reuse-standing` hold fixes for
  the prior release (section 3).

## 2. Decisions

### Made

| # | Decision | Recorded in |
|---|----------|-------------|
| D1 | Sub-kernels (aggregate operator, state-space filter, conditioning, reconciliation, conformal, variance budget, result law) are not units. They are verified through the routes that consume them | ADR 0032 |
| D2 | Pinned references: `hierarchicalforecast` for minimum-trace reconciliation, MAPIE for conformal intervals, R `sensitivity` for Shapley effects unless a Python reference exists (not yet checked) | ADR 0049 |
| D3 | An obligation's bound coordinate is typed data in an optional wire section. Scope text is a plain label | code, `4be997aa25` |
| D4 | Composition is closed: any result that carries a law is a valid input wherever a law is required. Admission reads declarations, never a list of supported pairings. Only science refuses | draft, section 4 |
| D5 | Units: per operation, and per link. A link is an operation at each input shape its science admits. Chains are not enumerated. See "Reading of D5" | to fold into ADR 0032 |
| D6 | Standing propagates. A result's record shows, per contributing operation, whether it is measured, and names what made the whole unmeasured. See "Reading of D6" | to fold into ADR 0049 |
| D7 | A class of graphs whose members disagree yields a set form: one law per member, with only member-quantifying operations | draft 2.3 |
| D8 | Counts reconcile by conditioning by default; minimum-trace under a declared normal approximation is available when the analyst declares it | draft 5c |
| D9 | A forecast with no initial state returns the family indexed by state; a decision over it requires a state law | draft 3.2 |
| D10 | One regime coordinate on a law declaration; its identity includes the intervention schedule | draft 2 |
| D11 | Stack weights carry to another population under an obligation; refit where target validation rows exist | draft 3.1 |
| D12 | Rolling-origin error rows are a derived ledger source with per-origin lineage; overlap is checked per origin | draft 8 |
| D13 | The project is described as "a compiler and evidence-aware runtime for causal, predictive, and decision science" everywhere | `31ae8d23f2` |
| D14 | Fixes for defects that also exist in the prior release are isolated, cherry-pickable commits and are prepared before other work | section 3 |

**Reading of D5** (confirmed by the owner, 2026-12-12). Because admission reads only what an input
declares, an operation behaves the same for every producer that declares the same thing. So
the thing to verify is an operation at each distinct input shape it admits: the form, and
whichever of reading, basis, set-or-single and alignment change what the operation computes.
That set is finite and comes from the operation's specification. It is not the set of chains,
which is unbounded. The declaration bookkeeping (how coordinates, reading and obligations
change) is deterministic and is checked for every pair of operations by the acceptance matrix,
which is an engineering check and earns no record.

**Reading of D6** (confirmed by the owner, 2026-12-12). The existing rule that a composition never
has better standing than its parts stays. Added: each operation declares what it does to the
standing of a statement, one of *preserves* (for example a monotone map of a measured
interval), *breaks* (the statement needs a measurement at its new coordinate) or *cannot be
measured*. The end result carries the trail: each contributing operation with its own
standing, and the reason the final statement is unmeasured naming the operations responsible.
One caveat the record must state plainly: every part being measured does not make the whole
measured, because coverage does not compose. The composed statement is measured only by a
preserving chain from a measured statement or by its own record.

### Open

| # | Question | Recommendation |
|---|----------|----------------|
| O9 | Verification of shapes. Owner's direction: provenance and independent verification belong to the unit (the operation's method); a shape needs no cited provenance, only a demonstration that the operation handles it. Proposed criterion: a shape belongs to a unit when its result is tied to the unit's verified shape by an exact, checkable relation (the exact-form result equals the limit of the draws-form result; a mixture conditions component by component). The evidence is a cross-shape agreement test bound to the unit. Where no such relation exists it is a different method and its own unit | Adopt the criterion |
| O10 | Measurement of compositions. Coverage is a property of the composed statement, and compositions cannot be enumerated. Candidate mechanisms that do not enumerate: (a) standing preserved by exact maps; (b) a terminal conformal interval, whose guarantee holds for any upstream law under its stated premise, so the measured unit is the conformal procedure and not the chain; (c) measurement on demand at the user's composed coordinate by simulating from the plan's own generative model, which gives a model-conditional record earned on the user's machine; (d) a conservative interval from a union bound over measured parts; (e) pre-earned records for a short list of named chains. Each needs the existing rule "measured only by its own coverage record" restated | Owner to choose; (b) and (c) as the main route, (a) always, (e) optional |
| O2 | The assessment scope was added as a public field on `PredictiveAssessmentMeta`, a released struct that is not non-exhaustive | Move behind an accessor |
| O3 | Rewrite the paragraphs under the new project description, which still describe only causal capabilities | Owner's call |
| O4 | Does the chain-record route need a way to mark a law interventional, or is the caller's declaration enough if surfaced as an obligation (section 3, item B3) | Decide with the composition rule; affects the prior release only if judged a defect |
| O5 | Existing chain identities and artifacts must not move when the chain becomes the plan graph. Confirm as a hard requirement | Yes |
| O6 | Acceptance matrix scope: all pairs, and triples generated only from reachable specifications | Yes |
| O7 | Forecast-law kinds with no result-law form: unordered categorical and joint finite get forms; point-evaluated stays scorable only | Per draft 2.2 |
| O8 | Removal of obsolete bound keys in `assurance/support/capability_records.toml` by the branch-set and limits work | Confirm |

## 3. Fixes for the prior release

Each is one commit on its own branch cut from the release branch, also cherry-picked here.

| # | Defect | Branch, commit | Status |
|---|--------|----------------|--------|
| B1 | Evidence reuse of a result whose standing is not valid was accepted | `ledger-reuse-standing` `dfa1f9ba44` | `[w]` not compiled |
| B2 | A transported posterior-predictive or empirical outcome law was accepted as an action's outcome in a chain decision | `decision-outcome-guard` `55b62ad74b`; here `cd9d3b55d6` | `[x]` on the prior release branch as `076daf94f4`, built and targeted tests passed there |
| B3 | The same collapse through `source_law_meaning`, reached from `compile_bridge_transport_decision`: an observational source law was accepted as an action's outcome | `decision-outcome-guard` `c1c164ba2e`; here `4610cd7ae9` | `[x]` on the prior release branch as `ddd0fb365c`, built and targeted tests passed there |
| B4 | A chain declared directly by the caller, or built by `compile_chain_stage` on a bridged distribution, with a predictive source and the action's regime label is accepted as an outcome with no record that it is interventional. The chain vocabulary cannot express the distinction | none | `[?]` O4; reported to the release session as by-declaration |

The full list, with what each touches, was sent to the release branch's session on 2026-12-12.
Limit and refusal-code commits on this branch (`d861cf687e`, `2ffd4ebb69`, `298ac4f6e1`) do not
apply there and stay here.

Labels checked against the release tip and reported to its session: three of four were stale
comments only. One is real: the Bayesian longitudinal regime result is labelled
`..._no_interval` with reason `bayesian_posterior_reports_no_interval` while it publishes an
equal-tailed 95% posterior interval (`checked_longitudinal_regime/bayesian_regime.rs`). An
artifact verifier recomputes the label (`analysis_result_artifact/graphless/policy.rs`), so the
fix needs a reader for both spellings.

- [ ] Correct the Bayesian regime label here, with a dual-spelling reader, unless the release
      session asks for it sooner.
- [ ] Stale comments: `longitudinal_regime.rs` ("both routes are point-only"),
      `decision_reliability.rs` module doc, `observational_policy.rs` ("no interval is produced").

## 4. Composition rule

The draft is `adr/0049-composition-draft.md` (untracked until folded). Decisions D4 to D12
settle its open questions.

- [x] The rule is in ADR 0049 and the unit rule in ADR 0032 (`ec96209765`). Code-level notes are in section 11.
- [ ] Operation specifications declared beside each operation: requirements, effects on form,
      coordinates, reading, obligations, alignment and standing, and each premise with its
      supply (derive, test, assume, evidence, none).
- [ ] Refusal classes in the reason registry (scientific, engineering, resource, standing);
      `route_not_supported` and `not_supported` classed as engineering and counted.
- [ ] Acceptance matrix generated from the specifications (O6).

### 4.1 The declared law

- [w] `ResultLaw` forms, declared operations, empirical statements, alignment.
- [w] `LawDeclaration` with identity separate from content digest.
- [w] Declaration has reading, subject, basis, per-column coordinates, obligation and evidence
      references, a declared operation set and one regime coordinate (`1d31bc48e1`).
- [ ] One vocabulary: `DistributionMeaning`, `LawMeaning` and `EventLawMeaning` map to subject,
      basis and reading.
- [w] Conversions between a declared law and `DistributionArtifact`, both ways (`320e58b1da`).
      The artifact has no evidence field, so a law read from one has undeclared evidence.
- [ ] Plan node to law.
- [w] Set form (D7) and state-indexed family (D9).
- [w] Location-scale declares a sample by the quantile transform.
- [ ] One operation vocabulary shared with provider capabilities.
- [ ] Obligations attach to laws and are carried by every operation.
- [w] Standing trail per statement (D6). Composed error is not in it yet (section 4.5).

### 4.2 The plan

- [ ] Propagation chain extended to the plan graph: a declared law per node, a stage kind per
      operation, `class_fits` removed, existing chain identities unchanged (O5).
- [w] A demand source over a declared law; one outcome guard shared with the stored-distribution
      source; an observational law is refused naming the assumption and runs once it is declared.
- [ ] The decision over declared laws as a registered unit with a compiled entry (it is an
      unpublished internal path today).
- [!] New test file is named `z_declared_law_decision_engineering.rs`; rename without the prefix.
- [ ] Per-origin ledger source for rolling error sets (D12).
- [ ] Selective recalculation through plan nodes.

### 4.5 Measurement of composed statements

The rule is in `adr/0031-unified-evidence-records.md`, section "Measurement of composed
statements", with a provenance draft at
`assurance/verification/provenance-draft-composed-measurement.toml` (outside the provenance
directory, read by no gate). Decided by the owner: per-unit measurements always returned,
composed error by total variation, conformal reset; no measurement on demand; standard
textbooks are acceptable sources for elementary results.

- A result returns the trail of per-unit measurements for every composition, and a composed
  error where every step has a total-variation record. Four reasons otherwise: `no_record`,
  `outside_design`, `no_conditioning_factor`, `statement_not_covered`.
- Total-variation records exist for exact forms and finite laws. A chain through draws of a
  continuous law returns its trail and `no_record` unless it ends in a conformal interval.
- Five steps combine cited facts and are stated by no source as such (the recursion, the sum
  over independent inputs, the stack bound, the regret application, the rescaled conditioning
  factor); the ADR lists them with the facts each combines.
- [?] Whether per-draw pushforward of independent draws may take the continuous law's record
      (would shrink `no_record`).
- [ ] Owner's read of the ADR text and sources before any wiring.
- [ ] Trail in results: each operation's record, design membership and treatment of incoming
      error (needs no new science).
- [ ] Total-variation assays per operation and input shape (wiring only; no earn planned).
- [ ] Move the provenance draft into the provenance directory once the implementation exists
      and its review table is bound.

### 4.3 Operations

Status is against the composition rule, not against the standalone kernel.

| Operation | Kernel | As a composing operation | Notes |
|-----------|--------|--------------------------|-------|
| Transport | exists for fitted linear-Gaussian mechanisms and discovered classes | `[ ]` | forward law is private; no operation in the chain; refuses provider mechanisms; no set form |
| Condition (value, aggregate, interval) | `[w]` | `[w]` registered as `structural.aggregate_observation`, `[p]` | Gaussian only; mixtures and finite joints condition exactly and are not wired; takes a composed model, not any law |
| Roll forward | exists (temporal rollout, events, state-space) | `[ ]` | rollout refuses a supplied history; outputs are private forms |
| Nowcast | `[w]` | `[!]` | takes no study data or ledger; declared parameters only; fitted state-space and BVAR families not routed in; registration held |
| Aggregate | `[w]` | `[ ]` | event counts still computed ad hoc |
| Reconcile | `[w]` | `[!]` | accepts only draws; count route missing (D8); error rows not ledger-checked (D12); registration held |
| Stack | exists | `[ ]` | weights across populations (D11) |
| Intervene | exists | `[ ]` | not expressed on a declared law |
| Counterfactual | exists (noise replay, state-space replay, events) | `[ ]` | state-space temporal counterfactual route not started |
| Interval, conformal | `[w]` | `[!]` | requires one law identity for calibration and test; refuses sample-only laws; registration held |
| Interval, model-based | exists | `[ ]` | |
| Assess | exists; scope `[w]`, `[p]` | `[w]` | bridge hard-codes regime "none declared"; scope persisted in the artifact |
| Decide | exists | `[ ]` | no demand source over a declared law |
| Attribute, budget | kernel `[w]` | `[ ]` | layer budget route not started |

### 4.4 Producers that must emit a declared law

- [ ] Temporal rollout under an intervention schedule.
- [ ] Event forecasts (paths to counts through the aggregate operator; reporting delay as a
      ragged edge).
- [ ] Latent soft-intervention forecast (mixture form).
- [ ] Transported mechanisms (expose the forward law; population coordinate; premise as an
      obligation).
- [ ] Provider samples (keep declared operations).
- [ ] Predictive-assessment forecast laws (regime and intervention from the source, not
      hard-coded).
- [ ] Fitted scalar state-space and BVAR families into the multivariate state-space kernel.
- [ ] Python `forecasting.py` laws, which are assembled in Python today.

## 5. Other roadmap work

### Obligations under composition
- [w] Bound scope, composition rule, conflict refusal, typed coordinate, conflict by component.
- [w] Carried through checked claim composition; bridge producers bind what they raise.
- [w][p] Coordinate readable from Python.
- [w] Lean model of the decision rules.
- [ ] Extracted Rust model regenerated; two standing sites pointed back at theorems.
- [ ] Host schema: optional `coordinate` on `evidence_obligation` and `unmet_obligation`
      (`crates/antecedent/schemas/host_contract.schema.json`, `scripts/generate_host_schema.py`).

### Provider laws
- [w] Declaration, verification by running, ordinal-to-seed derivation.
- [w][r][p] Composition with sample, interventional mean, conditional, counterfactual;
      registered as `structural.provider_composition`.
- [!] Interval always refuses.
- [ ] Finite-table mechanisms beside a provider law.
- [ ] Closed-form composition exposed to Python.
- [!] Plan identity is set by overwriting `artifact_id` and `evidence_id`; revisit at build.
- [ ] Tutorial.

### Evidence ledger specification
- [w] Lean model with the corrected reuse rule; refusal proved; proof record (unearned).
- [ ] Trace file regenerated (stale; at least 22 sequences diverge).
- [ ] A record kind for trace replay, apart from proved properties.

### Size limits from the execution context
- [w] Samplers, temporal counterfactual, recalculation (branch set, composite, external,
      receipts), joint transport, predictive assessment, cyclic family and discovery, Python.
- [ ] Two-external composite plan identities pinned (test exists, ignored, empty expected
      value; run once at `b39a0e21b0`).
- [!] Receipt consumer skips the decode memory lease.
- [ ] Sampler work quote for data-heavy targets; nested-Markov Bayesian sampler options through
      the compiled route.
- [ ] Temporal refresh consumer; composition; adaptive inference; remaining artifact consumers.
- [ ] Event paths and count, chain ancestry table still have fixed maxima.
- [ ] `Stage::dependencies` is deprecated with only a hidden replacement.

### Not started
- [ ] State-space parameters fitted from data.
- [ ] Sparse observed-history representation for the temporal recalculation joint.
- [ ] Surrogate-index decision record home.
- [ ] Scope record artifact for assessments consumed from older artifacts (they stay unbound).

## 6. Python surface

- [w] Aggregate observation, assessment scope, obligation coordinates, provider composition.
- [!] Nowcast and conformal modules written against routes that will change.
- [!] Assessment-scope tests live in the conformal test file.
- [!] Predictive-assessment test accepts two exception classes.
- [!] Guessed module path in `python/src/nested_fisher_api.rs`.
- [ ] `CoverageRecord` not re-exported, so Python cannot supply one.
- [ ] Provider-law page says Python has no composition route; now false.

## 7. Assurance wiring

- [w] Test registry rows and suite assignment for every new test file.
- [w] Identity-site rows for provider declaration, closed-form digest, aggregate operator,
      claim premises, aggregate observation, provider composition.
- [ ] Six identity tags deferred until kernels settle (`result_law.identity`,
      `result_law.part`, `compose.linear_functionals`, `compose.gaussian_linear_conditioned`,
      `reconcile.structure`, `reconcile.reconciled`); tags for the assessment scope, conformal
      and nowcast identities.
- [ ] 33 facade signatures unclassified for the compiled-path check; new signatures not yet in
      the public-API snapshots.
- [ ] Five provenance records re-pointed and owed a rebind at the carry.
- [ ] Nowcast refusals use 16 string literals instead of generated constants.
- [ ] Campaign cases `compose_discharges_without_evidence` and
      `compose_conflict_treated_as_append` detect nothing until the extraction is regenerated.
- [ ] Capability records and provenance for the two new units carry no method review.

## 8. First build, in order

1. Pin the two-external composite identities at `b39a0e21b0`.
2. Compile and test the two prior-release fixes on their branches.
3. Type-check this branch in a dedicated target directory; fix in batches by commit.
4. Apply formatting to files left unformatted (nowcast artifact files, conformal files, three
   test files, `statespace/design.rs`, suite 08, `python/src/lib.rs`, facade
   `predictive_assessment.rs`, `nowcast.rs`, `conformal_interval.rs`).
5. Regenerate: compiled units, surfaces, route behaviour, method provenance, unit index,
   support status, admission, public-API snapshots, Rust execution sources index, supported
   bounds, deprecation removals, host schema.
6. Engineering tests; Python build and tests.
7. Lean build, trace regeneration, Aeneas extraction; then Kani.
8. Delete target directories.

## 9. Compile risk by commit

Highest first. Each writer guessed signatures it could not compile against.

| Commit | Area | Main risk |
|--------|------|-----------|
| `e5741bd74a` | scoped assessment, conformal | many test-side API guesses |
| `45da56a0c1` | nowcast, reconciliation | every kernel accessor assumed; hand-derived expected values never run |
| `229759dc1f` | Python bindings | non-exhaustive enums constructed across crates; import paths |
| `452d359977` | aggregate observation | `Reading::MonteCarlo` with a point claim; rebuilt alignment key |
| `4be997aa25` | obligation coordinates, kernel fixes | coordinate wire mapping; `System::new` callers |
| `a09996cfe1` | kernel unification | stats exports used by model tests |
| `9a6cdd6ca4`, `ce414dc6ba` | provider composition and registration | trait bounds in `enter`; publication visibility |
| `f0603ac716` | Lean | large `simp` case splits; generated names guessed |

## 10. After the prior release locks

- [ ] Merge the release branch into this one (brings `release/release_snapshots/` for it).
- [ ] One carry from its final earn commits.
- [ ] Generate the release-notes claims blocks.
- [ ] Coverage measurements for each new interval; no scoped assessment, coherence check or
      budget stands in for one.

## 11. Working notes from the composition design

Code-level material that does not belong in a decision record.

### Existing meaning vocabularies mapped to subject, basis and reading


| Existing value | Subject | Basis | Reading |
|----------------|---------|-------|---------|
| `DistributionMeaning::ParameterPosterior` | parameter | posterior | none |
| `DistributionMeaning::CausalFunctionalPosterior` | functional | posterior | interventional |
| `DistributionMeaning::PosteriorPredictive` | outcome | predictive | observational |
| `DistributionMeaning::InterventionalPredictive` | outcome | predictive | interventional |
| `DistributionMeaning::EstimatorSampling` | the estimand's subject | sampling | that of the estimand |
| `DistributionMeaning::Bootstrap` | the estimand's subject | bootstrap | that of the estimand |
| `DistributionMeaning::EmpiricalOutcome` | outcome | empirical | observational |
| `LawMeaning::Sampling`, `Posterior` | as stated | sampling, posterior | carried separately |
| `LawMeaning::Predictive` | outcome | predictive | carried separately (the value alone does not say) |
| `LawMeaning::Innovation` | outcome disturbance | innovation | carried separately |
| `EventLawMeaning::Fixture` | outcome | enumerated | declared |
| `EventLawMeaning::VerifiedExternal` | outcome | predictive | provider declaration |
| `EventLawMeaning::Fixed`, `PlugIn` | outcome | fixed-parameter conditional, plug-in | observational unless an intervention is declared |
| `EventLawMeaning::RecursiveRefit` | outcome | predictive over refit | as above |
| `EventLawMeaning::WeightedBelief` | outcome | weighted belief | as above |
| `EventLawMeaning::Intervened` | outcome | as its source | interventional (scenario, conditional on the accepted bridge) |

### Where each operation exists in code


| Operation | Exists | Where |
|-----------|--------|-------|
| Transport | mechanism transport (fitted linear-Gaussian, static); discovered-class envelope and estimate (static and temporal, integer-coded tables); trial reweighting and graph imputation; two-step temporal sequence | `antecedent-model/src/mechanism_transport.rs`, `antecedent/src/analysis/{transported_mechanism,discovered_transport*,compiled_*transport*,bridge_transport_*}.rs` |
| Condition | Gaussian on linear functionals; finite and conjugate Bayes; measured indicators | `antecedent-model/src/compose/gaussian_linear.rs` (`condition_gaussian_linear`), `antecedent-model/src/observation_query.rs`, `antecedent/src/analysis/observation_query.rs` |
| Roll forward | linear-Gaussian predictive law; compiled temporal rollout under a schedule; event path forecast; latent soft-intervention forecast | `antecedent-model/src/statespace/forecast.rs`, `antecedent-model/src/temporal_rollout.rs`, `antecedent/src/analysis/events/mod.rs` |
| Nowcast | declared-parameter state-space model with aggregate windows and ragged edge | `antecedent/src/analysis/nowcast.rs`, `antecedent-io-core/src/nowcast_artifact/` |
| Aggregate | the one aggregate operator | `antecedent-model/src/aggregate.rs` |
| Reconcile | sample-based minimum-trace on retained draws | `antecedent-model/src/reconcile.rs` |
| Stack | linear-Gaussian and finite candidate stacks | `antecedent-model/src/compose/stacked.rs` |
| Intervene | overlays, composed `law(interventions)`, event release | `antecedent-model/src/overlay.rs`, `compose/gaussian.rs`, `antecedent/src/analysis/events/release.rs` |
| Counterfactual | noise replay, state-space replay, event replay | `antecedent-model/src/statespace/replay.rs`, `antecedent/src/analysis/events/` |
| Interval | split, rolling, weighted, adaptive, conformalized quantiles; point-estimate-free count interval for events | `antecedent-stats/src/conformal.rs`, `antecedent/src/analysis/conformal_interval.rs`, `events/assessment.rs` |
| Assess | proper scores, PIT, ledger overlap | `antecedent-validate/src/predictive_assessment/`, `antecedent/src/analysis/predictive_assessment.rs` |
| Decide | demand seam; chain decision; action-world and transported-law entry points | `antecedent-design/src/decision_evaluation.rs`, `antecedent/src/analysis/propagation_chain_decision.rs` |
| Attribute, budget | change attribution exists; the layer budget does not | `antecedent-attribution` |

### Code that violates the composition rule, ordered by what fixing it opens


Each item violates the principle today. Order is by how many compositions the fix opens.

| # | Gap | Where | Opens |
|---|-----|-------|-------|
| 1 | No declared-law object carried between the result-law module, the distribution artifact and the chain. Each pair converts by its own entry point or not at all. The only open seam is the conformal route's `ComposedLaw` trait | `antecedent-stats/src/result_law/`, `antecedent-io-core/src/distribution_artifact.rs`, `antecedent-contract/src/propagation_chain.rs`, `antecedent/src/analysis/conformal_interval.rs` (`ComposedLaw`) | every composition |
| 2 | `LawDeclaration` has no reading, subject, basis, per-column coordinates, obligations or declared-operation set; `QuantityCoordinates` lacks variable, conditioning and transform; `regime` and `intervention` duplicate each other | `result_law/declaration.rs` | readings, decisions, assessment scope |
| 3 | Three meaning vocabularies mix basis and reading. The chain collapses `PosteriorPredictive`, `InterventionalPredictive` and `EmpiricalOutcome` to `LawMeaning::Predictive`. The chain's outcome guard then checks the reading `Predictive` and the regime label, not that the law is interventional; the stored-artifact guard checks the meaning. The two disagree, and an observational predictive law passes the chain's guard when its coordinate carries the action's regime label | `antecedent-contract/src/quantity.rs` (`DistributionMeaning`), `propagation_chain.rs` (`LawMeaning`), `events/mod.rs` (`EventLawMeaning`), `propagation_chain_decision.rs` (`prepare_chain_decision`, `compile_transported_law_chain_decision`), `antecedent-design/src/decision_evaluation.rs` (`answers_outcome_law`) | correct decisions on every forecast |
| 4 | Enumerated pairings: `class_fits` gates operator class by stage kind; `compile_action_world_chain_decision` and `compile_transported_law_chain_decision` are two special entry points that accept one carrier each (the transported one only a draws law, and leaves other transport laws to a separate evaluator); the composition bundle lists about fifty node kinds, many per producer; the `composition_*`, `compiled_*transport*` and `bridge_transport_*` modules are per-pair routes | `propagation_chain.rs` (`class_fits`), `propagation_chain_decision.rs`, `antecedent-design/src/composition_bundle/vocabulary.rs`, `antecedent/src/analysis/` | the pair space itself |
| 5 | The demand seam has no source over a declared law. `MeanDemand`, `ArtifactDemand` and `ChainLawDemand` exist; an exact or model-backed law has no route to a decision except through draws copied into a chain. The guard compares the functional identity to the string `outcome` | `decision_evaluation.rs` (`DemandSource` and its implementations) | decide over any law |
| 6 | Producers of laws give private forms. Temporal rollout returns a `TemporalPath` of draws with no declaration; event forecasts return `EventLaw` (arrival paths), with counts computed per call and no aggregate over windows; the transported composed model exposes `JointGaussian` (variables, mean, covariance) and its forward law is read through that type, not as a declared law; provider samples enter assessment as one of eight per-case shapes that keep the values and drop the declared operations | `antecedent-model/src/temporal_rollout.rs`, `antecedent/src/analysis/events/{mod,assessment}.rs` (`count`), `compose/gaussian.rs` (`law`), `antecedent-validate/src/predictive_assessment/law.rs` (`ForecastLaw`) | forecast, transport and events into every consumer |
| 7 | Rollout of a fitted temporal graph refuses a supplied history and starts from the last rows of the fitted series, so an initial state cannot come from another population or a declared law | `antecedent/src/analysis/execute/structural_route.rs` (temporal rollout branch) | forecast in a population with no fitted series; 5a step 4 |
| 8 | The nowcast takes values inline and a model with declared parameters, with no study data and no ledger. The state-space kernel has no estimation and the fitted scalar state-space and Bayesian VAR families are not routed into it. A forecast scope takes its evidence digests from the caller | `antecedent-io-core/src/nowcast_artifact/declaration.rs`, `antecedent-model/src/statespace/forecast.rs` (`PredictiveScope`), `antecedent-model/src/lgssm.rs`, `registry/fit/state_space.rs` | fitted models in forecast and nowcast; ledger-decided overlap |
| 9 | The assessment bridge writes the regime as "none declared" and the intervention as "none" in every law declaration it builds; a law assessed under an intervention or in another population is named under the wrong coordinates. Families with a form are refused: unordered categorical, finite joint | `antecedent-validate/src/predictive_assessment/scope.rs` (`predictor_law_declaration`, `forecast_law_to_result_law`) | assessment of interventional and transported laws |
| 10 | Transport has no operation in the chain. `compile_transported_law_chain_decision` takes an already produced transported law as declared evidence and binds its receipt as a model factor; it neither runs transport nor reads the selection diagram. The mechanism route carries fitted linear-Gaussian mechanisms only, refuses a provider or declared mechanism (`origin_not_fitted`), has no interval, and its variance is the source fit's alone. The class route returns an envelope or an effect from integer-coded tables, not a law, and has no set form | `antecedent-model/src/mechanism_transport.rs`, `antecedent/src/analysis/transported_mechanism.rs`, `discovered_transport*.rs`, `propagation_chain_decision.rs` | the whole transport-then-X family |
| 11 | Reconciliation accepts only retained draws (`NotDraws`) although Gaussian, mixture and moments laws declare `linear map`; there is no count-valid route. Conditioning exists only for a Gaussian (`NotGaussian`) although mixtures and finite joint laws condition exactly; no form declares `conditional law` or `intervention law` | `antecedent-model/src/reconcile.rs`, `compose/gaussian_linear.rs`, `result_law/mod.rs` (`declares`) | reconcile and condition on any form |
| 12 | The conformal route refuses a law without a declared mean or quantile although the guarantee needs only a fixed predictor, and requires calibration and test laws of one identity, which excludes calibration in a source population and a test in a target (covariate shift) and calibration under another regime | `antecedent/src/analysis/conformal_interval.rs`, `antecedent-validate/src/conformal_interval.rs` | intervals on sample laws, transported intervals |
| 13 | The location-scale form declares no sample although the quantile transform derives one exactly | `result_law/mod.rs` (`declares`) | sampling of Student-t laws into every consumer |
| 14 | Two operation vocabularies, `ExternalCapability` and `result_law::Operation`, with no map | `antecedent-contract/src/external.rs`, `result_law/error.rs` | provider laws in operations |
| 15 | Obligations attach to claims, not to laws. Reconciliation and the nowcast state their premises as text on the result | `antecedent-contract/src/obligation.rs`, `reconcile.rs`, `nowcast.rs` | carrying assumptions through a plan |
| 16 | The refusal registry has no class. `route_not_supported` ("no execution route implements this combination") and `not_supported` are the engineering class by their own meaning and are raised on composition paths | `contract/reason_codes.toml`, `contract/reason_details.toml` | the acceptance check |
| 17 | Fixed maxima where the budget rule says none: event paths, event count and the chain ancestry table | `events/mod.rs` (`MAX_EVENTS`, `MAX_PATHS`), `propagation_chain.rs` (`MAX_CHAIN_ANCESTRY_CELLS`, `MAX_CHAIN_ANCESTRY_BYTES`) | large studies |
