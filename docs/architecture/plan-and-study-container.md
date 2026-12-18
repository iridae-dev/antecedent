# One planner and one saved-study container

The design for retiring the earlier chain formats onto the plan and for saving a prepared
study as one versioned container. The decisions it rests on are WORKLIST D30 and D33 to D37;
the specifications are ADR 0049 (The plan) and ADR 0002 (Format version). The work items are
C-64, C-66, C-67 and C-68.

## 0. Findings that shape everything

1. `LawPlan` today (`crates/antecedent/src/analysis/law_plan.rs`) has 13 operations: FittedGaussian, Transport, Nowcast, Condition, Intervene, RollForward, Stack, SampledStack, Attribute, Aggregate, ModelInterval, Decide, Reconcile. It has **no source node for point, interval, draws or estimate, no per-draw map, no pool/combine, no enclosure, no change record, no sub-plan**. It is a model-law planner. The chain is a draw-column calculator. They overlap only at Decide and recalculation, so C-64a is a real build, not a rename.
2. `PlanWire` (law_plan.rs:1156) is raw CBOR from `antecedent_io::to_cbor`, not a CAUSAL container. ADR 0002 says export returns container bytes, so the plan's own export already breaks the rule. Wrapping it is the first step of the container work.
3. `compiled_study_v1` (`antecedent-io-core/src/compiled_study.rs`, format 0.6, a "scoped later format") already has the right skeleton: an independently retained `program.invariant` (program identity, snapshot identity, continuation recipe), a `program.catalog` of roles with inline or external placement, an optional sealed `program.claim`, and `program.body.<role>`. It is what the proposal extends. The continuation recipe is currently opaque bytes, and that opaque slot is what a prepared plan fills.
4. The composition bundle is already an earlier form of the proposal: a typed DAG with Merkle edge digests, `Embedded` versus `Reference` nodes, 66 vocabulary rows, and per-kind verifiers. About 14 of its `NodeKind`s are chain-decision "Fit" kinds, plus `PropagationChain` and `PredictiveChainDecision`. These exist only because each chain-decision producer is its own artifact.
5. `kernel_programs/chain_recovery.rs`, `analysis/recovery_chain.rs` and `antecedent-io/src/recovery_chain_artifact.rs` have **zero** `PropagationChain` references. They are the ordered-response observation recovery and share only a name. Not in scope; the name collision should be noted in C-64 so nobody retires them.
6. `law_demand.rs` carries `OutcomeEvidence::StoredChain` and `stored_chain_answers_outcome`. That is the chain-reading-label compatibility door, and it is exactly what D29 replaces. It retires with C-64c.

## 1. Capability parity table

Legend for "In LawPlan": Y = exists, P = partial, N = absent.

| Chain capability (where) | Becomes | In LawPlan | To add |
|---|---|---|---|
| v1 independent product: point, interval, draws sources with factors and `complete_disclosure` (`ChainSourceWire`) | `Source` node: declared law of form point, interval (enclosure) or draws, with evidence, factors, alignment key and meaning basis | N | `Source{kind, values, factors, alignment, basis}`; point and interval sources are enclosure or point forms per ADR "plan" |
| Stage ops Affine, Reweight, Pool, Binary, Unary, Preposterior, Expression (`ChainOpWire`, stats `StageOp`) | `Map` (derived-quantity, per-draw scalar map: Affine, Unary, Binary, Expression), `Combine` (Pool, Reweight with fixed or covariance-derived weights), `Utility` (decision-utility, `decision_reference`), `Preposterior` as a Map over a declared noise stream (noise is a seed, not a stored vector) | N | One specification per op (C-38). ADR: measurement mapping is Condition under a measurement model, pooling is Combine, predictive mapping is RollForward with innovation. Operator class describes the per-draw map shape only and gates nothing |
| v2 law: output draws and row weights | Output node is a draws law with weights | P (draws laws exist via SampledStack) | Weighted draws form on every Map and Combine output |
| v3 assumption envelope: per-draw lower and upper bounds | Enclosure node (ADR: "a node holds a law, a point or an enclosure") | N | `Enclosure` node kind plus interval-arithmetic Map. Design point: per-row interval arithmetic is an enclosure, not the ADR's set form (an indexed family of laws). Declare the Enclosure operations (range of mean, bound on probability) beside the set form |
| v4 joint outputs: several aligned columns with one weight vector and per-column quantity | Vector (joint) law node with per-column coordinates, plus explicit `Project` | P (joint draws exist from Nowcast and Stack) | `Project{columns}`; per-column coordinates from `ChainJointOutputWire.quantity` |
| Deferred family table and `ChainTableBinding` (`deferred_family_table`, `execute_bound`) | A `MomentMatchedNormal` source node whose mean and covariance inputs are the nodes that supply the moments. The draft and bound split disappears because a node is lazy | N | `FamilyTable{construction, rows, seed, declared_cross, within_blocks}` with ordered input refs. No "draft never sealed" state remains |
| `family_table`, `independent_product_table`, `FamilyEstimate{with_factor, with_unknown_overlap, with_authority}`, `ChainAuthority::retired/apply` | Source nodes with evidence, factors, ledger authority binding. Factor list derived from evidence and declared model, prior and disturbance factors | N | Evidence and authority fields on `Source`; ledger staleness by dependency already in `RecalcPlan` |
| Changes `with_change`, `withdraw`, `reweight`; statuses current, reweighted, invalidated | Withdraw is ledger or source authority loss, so exactly the dependent nodes are stale with `invalidated_by`. Reweight is an assumption change on a Source's weights, so dependents recompute under new weights | P (`recalculate(previous)` with `NodeRecalcStatus`) | Node result status {current, reweighted, invalidated} and `invalidated_by`; `PlanChange` application producing the receipt. The chain's append-only change list becomes a sequence of plan revisions, and the receipt names the deciding change |
| Chain decisions `compile_chain_decision`, `consume_chain_decision`, multi-action, outcome-risk predictive guard | `Decide` | Y (`LawDecisionDeclaration`, `DecisionLawBinding`) | Guard is the declaration predicate (no strings); demand seam takes a plan node directly (ADR "Decision as terminal operation") |
| Action-world decisions (`cyclic_action_world`, per-action regime column) | `Decide` over a joint law with per-column regime coordinates | P | D29: the caller's per-action declaration becomes an obligation with interventional reading; with none, unstated reading and the interventional outcome input refuses with supply assume. **The only new refusal** |
| Transported-law decisions (joint_transport, bridge_transport, graph_imputation, trial_ipw) | Fit or Source, then `Transport`, then `Decide` | P (`Transport` exists for fitted models) | Transport over draws and over the producer-specific laws; one `Source` kind per producer family, not per pair |
| Robust (dominance) decision over an envelope (`propagation_chain_robust_decision.rs`) | `Decide` whose input is an Enclosure node and whose statement is dominance | N | `DecideDominance` as a Decide mode: interval-arithmetic utility and chance constraints, winner only if lower bound exceeds every competitor's upper bound. Ties to the Enclosure node |
| Readings point, spread, posterior, predictive, enclosure, interval | Statements on a node output (ADR). `interval()` and `posterior()` accessors become statement checks | P (`ModelInterval` has no coverage claim) | Statement set per form; interval refused as calibrated without a coverage record at the composed coordinate (ADR 0031/D27) |
| Ancestry limits (`MAX_CHAIN_ANCESTRY_CELLS`, identifier-text charge), `PropagationChainLimits` | ExecutionContext budgets over nodes and bytes. Ancestry counts nodes, not joint columns | P | Delete the constants. Container limits come from `ContainerLimits` and `artifact_byte_ceiling` |
| `sampling_assumption_union` (rerun the whole chain per bootstrap replicate, fixed intervals, Bonferroni basic bounds) | `Replicate{plan_ref, replicates, seed, level}`: an operation whose parameter is a sub-plan, reusing the sub-plan identity | N | **The one item needing a design decision**: a node holding a nested plan. Expressible; see section 5, risk 2. `graph_imputation_transport_decision` replicates through chain decisions the same way |
| `scientific_bridge::compile_chain_stage` (bridge result as one retained stage; `weighted_chain_stage`) | Source node whose law is the bridge draws, or Condition under the measurement model, with the bridge identity as lineage | N | Source from artifact. The existing `scientific_bridge_v1` becomes an embedded artifact node first (section 3) |
| `attach_to` / `from_artifact` (chain section inside another artifact; fixture `attached_posterior`) | A plan section in the study container | N | Section rule in the container (section 3) |
| `kernel_programs/chain_recovery` | Not a propagation chain. No change | | None |
| Bundle `producer_reference`, `PropagationChainVerifier`, `PropagationChain` and "Fit" NodeKinds, `replay_inspection` | One `Plan` verifier: recompute identity, compare node seals | N | Retire the chain kinds with C-64c; the "Fit" kinds fold per section 3 |

**Capabilities that cannot be expressed as a plan of declared laws: none found.** Three are not yet expressible and need new node kinds: Enclosure (v3 and robust), Source (all forms), and the nested-plan `Replicate`. All three are required to be added in C-64a.

A parity gate: for each of the 8 fixtures in `antecedent-io-core/tests/fixtures/chain_compatibility/` and the 8 in `antecedent/tests/fixtures/chain_compatibility/`, convert, execute and compare values bit for bit (kernels, arithmetic and RNG order kept). The fixtures cover v1, v2 reweighted, v2 withdrawn, v2 predictive, v3, v4, deferred declaration and bound, attached posterior, and the three decision forms.

## 2. Producer migration list and writer slices

Modules that build `PropagationChainRecordWire::draft` or call `compile_chain_*`/`consume_chain_*` (non-test): propagation_chain.rs 1.8k lines, propagation_chain_decision.rs 1.0k, propagation_chain_robust_decision.rs 0.8k, scientific_bridge.rs, cyclic_posterior_action_decision.rs, cyclic_action_world_decision.rs, cyclic_component_composition.rs 3.7k, joint_transport_effect_decision.rs, joint_transport_predictive_decision.rs, bridge_transport_decision.rs 2.7k, graph_imputation_transport_decision.rs 2.2k, graph_imputation_effect_decision.rs 2.8k, trial_ipw_predictive_decision.rs, trial_ipw_transport_decision.rs, composition.rs 4.8k (`compile_chain_bundle_recomputation`), sampling_assumption_union.rs 4.1k, preference_decision.rs, `execute/compile_preference/{joint,outcomes}.rs`, `lowering/chain.rs` 3.5k, `lowering/registry.rs`, `lowering/program_families.rs`, `supplied_terminal.rs`, `planner/lowered/{chain,decision,child_codec}.rs`, `planner/plan_view.rs`, `planner/statistical.rs`. Beyond your list, also `graph_imputation_effect_decision.rs`, `trial_ipw_transport_decision.rs`, `cyclic_component_composition.rs` (draft at 2157), and `antecedent-design/src/law_demand.rs`, `composition_verifiers{,/replay_inspection}.rs`, `composition_bundle/{producer_reference,vocabulary}.rs`. `kernel_programs/chain_recovery.rs` is excluded (finding 5).

Python and native: `python/src/{propagation_chain_api,chain_decision_api,sampling_assumption_union_api,transport_decision_api,preferences_api,bundle_recomputation_api,bridge_transport_decision_api,scientific_bridge_api,scientific_bridge_image_api,composition_bundle_api(+compact_refit),cohort_decision_api(+native_fit,transported),discovered_transport_api,integrated_schedule_api,longitudinal_joint_sensitivity_api,pag_identification_api,patient_surrogate_api,posterior_boundary_api,rpcmci_portable_api}.rs`, `lib.rs`, `registry.rs`. Python modules: `propagation_chain.py` (1957 lines), `sampling_assumption_union.py`, `composition_bundle.py` (19 references), `_decision_sources.py`, `_decision_tradeoff.py`, `decision.py`, `cyclic_decisions.py`, `graph_imputation_decision.py`, `transport/decisions.py`, `scientific_bridge.py`, `proposal_arrival.py`, `arrival_ledger.py`, `adaptive_inference.py`, `recalc_temporal.py`, `__init__.py`, `_reason_details.py` (191 references; generated from the registry).

Core layer (not a producer slice, owned by C-64a/c): `antecedent-contract/src/propagation_chain.rs` (compile, ancestry, shared-factor dependence), `antecedent-stats/src/propagation_chain.rs` (`StageOp` kernels, which stay as the Map/Combine kernels), `antecedent-io-core/src/propagation_chain_record*` (wire, identity, graph, bounds).

Today each producer builds a draft of sources and stages, compiles a `ChainProgram`, and consumes a chain decision. Each plan-emitting version is Source nodes (its fit, draws or table), optional Transport/Map/Combine, then Decide.

Disjoint writer slices, parallel once C-64a lands the node kinds (each slice owns its listed files only):

| Slice | Files | Emits |
|---|---|---|
| S1 chain core facade | propagation_chain.rs, propagation_chain_decision.rs, propagation_chain_robust_decision.rs, lowering/chain.rs, planner/lowered/{chain,decision,child_codec}.rs | the native plan builders and the single compile path (the others call it) |
| S2 cyclic | cyclic_posterior_action_decision.rs, cyclic_action_world_decision.rs, cyclic_component_composition.rs | Source (cyclic fit), Decide with per-action regime coordinates |
| S3 joint transport | joint_transport_{effect,predictive}_decision.rs | Source, Transport, Decide |
| S4 bridge and graph imputation | bridge_transport_decision.rs, graph_imputation_{transport,effect}_decision.rs, scientific_bridge.rs | Source from bridge, Transport, Decide, Replicate use |
| S5 trial IPW and preference | trial_ipw_{predictive,transport}_decision.rs, preference_decision.rs, execute/compile_preference/{joint,outcomes}.rs | Source, Decide |
| S6 assumption union | sampling_assumption_union.rs | Replicate over a sub-plan |
| S7 bundle and demand | composition.rs, composition_bundle/*, composition_verifiers*, law_demand.rs | Plan verifier; retire chain NodeKinds and `StoredChain` |
| S8 Python native A | python/src/{propagation_chain,chain_decision,sampling_assumption_union}_api.rs and the three Python modules of the same names | plan builders |
| S9 Python native B | python/src/{transport_decision,preferences,bridge_transport_decision,bundle_recomputation,composition_bundle}_api* and their Python modules | plan emitters |
| S10 Python native C | cohort, discovered_transport, integrated_schedule, longitudinal, pag, patient_surrogate, posterior_boundary, rpcmci, scientific_bridge image | one-line reroutes after S1 |

S1 must land first inside C-64b; S2 to S6 depend on S1's builder API only. Python slices follow their Rust slice. Per the Python-parity rule, every slice ships the Python idiom (a `ant.plan`/compose call, not a mirror).

## 3. One saved-study container

**Assessment: sound, and it is the natural closing step of D30 and D16.** The two existing formats are its halves: the compiled study supplies the frame, the retained invariant, the catalog with inline or external placement and the sealed claim; the composition bundle supplies the node graph (embedded and reference nodes, upstream digests, per-kind verifiers). They already share `catalog_role.rs`, whose `KIND_INVENTORY` maps each artifact kind to the compiled-study role and the bundle producer role. The study container joins them and adds the plan, seals, statements and node values. Two things justify it: (a) `prepare()` produces one prepared object; saving it is saving the plan; (b) the plan already seals per-node identity and content digest, which is the same record the container needs. Constraint: extend the CAUSAL frame and `compiled_study`, not a new frame (finding 3).

**Categories among the ~93 artifact modules** (43 in `antecedent-io-core`, 50 in `antecedent-io`; counts approximate, to be fixed by an inventory in M-1):
- Infrastructure, not a family: ~10 (`artifact_codec`, `artifact_admission`, `artifact_kinds`, `artifact_budget`, `retained_artifact`, `stream_artifact`, `source_witness`-like helpers).
- **Studies** (a prepared operation plus its result; replayable from declarations): ~55. Includes analysis_result, mechanism_composition/revision, joint_law_propagation, nowcast, sensitivity, temporal_counterfactual (two), transported_counterfactual, cross_world_execution, scientific_bridge, conformal_interval, predictive_assessment, the cyclic, transport, nested-Markov, panel, dose, recovery, mediation, treatment-effect and latent-class result artifacts, and the chain record itself.
- **Inputs and records**: ~20 (evidence_ledger, provider_verification and provider_result, external_claim, external_column_claim, external_callback, interface_contract, frozen_scores, observation_query, recalc and staleness receipts, transport_handoff and revalidation, selective_discovery, cohort_decision_source, measurement_model, composition_verification, adaptive_monitoring_contract, policy_program).
- **Wire carriage of a law**: ~3 (`distribution_artifact`/`joint_distribution_v1`, `cross_world_artifact`, bridge image).
- **Portable bundle**: 1 (`composition_bundle_v1`).

**Container schema (fixed in M-1; extends `compiled_study`).** Kind: one `study` kind at a new format minor (compiled_study_v1's 0.6 is already a scoped later format, so replacing it needs no stable-format migration; ADR 0002 gets an in-place edit). Sections:
- `program.invariant`: program identity (the plan identity), data-snapshot identity, plan-schema version. Retained independently by the caller, never read from the container.
- `study.plan`: canonical CBOR of the nodes: id, operation specification, parameters, seeds, ordered input references with law identities, declared obligations, source evidence bindings. This is the LawPlan v5 payload moved into a section.
- `study.seals`: per node law identity and content digest, plus terminal-report seals (today's `NodeSeal`).
- `study.statements`: per node statements with standing, **outside the identity**. Standing is never in identity (ADR 0032).
- `study.node.<id>`: optional stored node values (draws), so a load returns the recorded outcome without recomputation. Absent means replay regenerates them.
- `study.source.<id>` (and the existing `program.catalog` / `program.body.<role>`): imported content (observed rows, imported draws, ledger, provider receipts) with the existing inline or external placement.
- `study.embedded.<id>`: a verbatim legacy per-family artifact, verified by its own consumer (below).
- `program.claim`: the sealed analysis result, unchanged.

**Per-family artifacts become node sections.** A *study* family becomes a node whose operation specification is that family's declaration and whose seal is its existing identity. An *input* stays a source section (catalog role). A *wire carriage* becomes a source or a node's stored values (draws form). The old family wire is no longer an independent export.

**The staging that avoids rework: "embedded-artifact node".** M-1 fixes a node kind `Embedded{kind, identity, bytes}` that holds a legacy per-family artifact verbatim under `study.embedded.<id>`, verified by the family's existing consumer, referenced by identity. All ~55 families can sit in the container on day one without being touched. As each operation lands on the shared path (BE-7 slices), its Embedded node is replaced by a native node and the section disappears. The container schema never changes after M-1; only node vocabulary grows. This is the container-level form of D21/D22 and the same trick the bundle already uses (`NodeSource::Embedded`).

**Read paths.** `prepare()` returns the prepared plan; `export()` writes the container (the container-byte digest and the expected plan identity stay distinct checks, ADR 0022); `ant.load(data, expected=...)` opens by expected program identity first, then returns the recorded outcome from seals, node values and statements; `replay=True` recompiles from `study.plan` and compares each node identity and content digest; resume is the existing separate call. Python needs no new surface beyond one `ant.load` result type. Attached chains (`attach_to`) become a plan section of whatever artifact carries them, so that capability is subsumed.

**Composition bundle: fold, in two steps.**
1. At M-1, define the container's node record as the bundle's node record (kind, identity, Embedded or Reference, input edges with upstream digest). Do not touch the bundle.
2. After the shared path carries the producers (end of C-64b), fold: the bundle's ~14 "Fit" kinds and `PropagationChain` and `PredictiveChainDecision` become `Plan` plus nodes. `Reference` nodes (need a provider or data) become external catalog placement. Verifiers stay as the per-kind registry for third parties; the leaf kinds (external claim, attestation, evidence relationship, quantity coordinates, support/trust/calibration) stay as source sections. ADR 0049 currently says the bundle stays the portable container and a plan exports as one node of it; that sentence is edited in place (no superseding ADR), because two containers of one object is the parallel structure D16 forbids.

**Identity rules.** The expected identity is retained independently and recomputed; the container digest never substitutes. Support decisions never enter identity. Identity covers plan nodes, law identities, specifications, parameters, ordered inputs and declared obligations, never draw values, statements, standing or the record that cites it. Imported-source content digests (draws, rows) enter through the source's identity, as the plan spec already says.

**What is fixed in M-1 versus per operation.**
- Fixed in M-1: container kind and format minor; the section vocabulary and rules above; `Embedded` node; node record shape; seal and statement split; limits; `retired_format` refusal; one `ant.load` result shape; the `Source`, `Enclosure`, and `Replicate` node kinds (they affect the plan identity encoding, so they must not move after).
- Per operation, with BE-7: each family's native node, specification, and parameters; the deletion of its Embedded node and old export; its statements.

## 4. Staging

**C-64a (plan gains chain capabilities).** Depends on the shared execution path (BE-7), the specifications (C-38) and M-1's identity encoding. Adds Source, Map, Combine, Utility, Enclosure, FamilyTable, Project, Replicate, DecideDominance, node status {current, reweighted, invalidated}, change receipts, the D29 reading rule and the container wrap of the plan. Done when each fixture's converted plan matches bit for bit on a development build, from Rust and Python.

**C-64b (producers move).** Slices S1 to S10. Each slice's own tests plus the converted fixtures are its check. S1 first, S2 to S6 in parallel, S7 after S1 to S6, Python slices behind their Rust slices.

**C-64c (retire).** Remove `PropagationChainRecordWire` versions 1 to 4, deferred drafts, `ChainProgram` and `planner/lowered/chain.rs`, the encoders in `propagation_chain_record*`, `consume_*`, `StoredChain`, the 14 bundle chain kinds, `PROPAGATION_CHAIN_*` constants, and the compatibility sections of fixtures. Add `propagation_chain.retired_format` to `contract/reason_details.toml` (class standing or scientific per the registry rule; it names the conversion). Keep the converter as a development tool (a pure function, `tools/` or a test-support crate, not a public API), convert all 16 fixtures into conversion fixtures (inputs the converter reads and outputs the plan reader accepts), and hand it to BR-12.

**Container interleaving.**
- M-1 (before or with C-64a): container schema, Embedded node, wrap of the plan payload, `retired_format`.
- With BE-7 and C-64a: native nodes for the chain's own forms; the chain stops being a family.
- With C-64b and each BE-7 slice thereafter: families migrate one operation at a time; the Embedded node shrinks. Nothing in this re-opens the schema.
- After C-64b: bundle fold.
- Release line: BR-12 converter writes the container as well as the plan, so one conversion covers both earlier formats and the compiled-study format.

Interaction with D30: its "records bound to changed identities are carried forward under the format-change rule" stays; the container adds no identity change beyond the plan's.

## 5. Settled points

1. Enclosure is a node kind of its own, beside the set form (D33).
2. `Replicate` holds a sub-plan; its identity enters the parent's identity and it runs on the same executor; replicate rows are seeds, not draws; its size is bounded by the execution budgets (D34).
3. The converter emits the caller's reading declaration as an obligation for every action-world chain fixture, so converted fixtures do not refuse; a bare predictive tag with an action regime label refuses with supply assume (D29).
4. One `study` kind replaces `compiled_study_v1`; the earlier kind is refused with a reason naming the conversion (D35).
5. Node values are stored optionally under `study.node.<id>`; by default only imported-source draws and terminal values are kept; `export()` can store every node's values for a fast load.
6. `study.statements` is covered by the container digest and re-evaluated at load for live standing, so a stale statement is never read as current.
7. The bundle folds in two steps: the node record is shared at C-66; the fold happens after the producers move (C-68).
8. Every embedded family is a row of the generated inventory (C-66); none remains embedded at release without an owner-approved reason.
9. `python/antecedent/propagation_chain.py` is deleted, not shimmed (D36).
10. The first container task is a generated inventory of artifact kinds (kind, category, producer, consumer, bundle kind); the category counts above come from file names.
11. Parity of converted fixtures compares values only; identities are regenerated once (D30).
