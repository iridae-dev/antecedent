# Fixed assertion review for FA-7 and FA-8

This review covers the 142 identity and 156 standing sites selected from the earlier inventories. Look up each ID in the corresponding [identity](identity_sites.toml) or [standing](standing_sites.toml) review for its production item. Run `python3 assurance/identity/site_inventory.py audit KIND ID` for current links. Historical review text is not execution evidence. The same ID can occur in both inventories.

Each control names a distinction the assertion must catch. These are finite checks. A control describes the expected failure and does not imply a source mutation was run. Unless a row explicitly checks rejection, input validity is a premise. Digest comparisons additionally assume no collision. The registered tests define the exact fixtures. A profile establishes entry only.

## How much does a fixed example establish?

The scanner classifies the text of the selected Rust test. It can miss loops in helpers. It also ignores separate campaign cases and proofs when counting fixed Rust examples. Treat the following counts as a conservative reading of what the unit tests establish.

| Evidence within the fixed group | Identity | Standing | What a passing test rules out |
| --- | ---: | ---: | --- |
| Complete enumeration of a stated input space | 4 | 1 | Every unequal pair for the four finite identity families in the additional review, and both publication flags for typed transport under the current publication configuration. |
| Credit only the described examples or transformations | 20 | 125 | A defect that changes one of the recorded observations. Untested combinations may still differ. |

These are lower bounds on exhaustive coverage. For example, training identity uses generated permutations through a shared comparator. That exercises more than one example but does not enumerate every possible training table. The other rows describe their individual limits. An inventory review can finish with those limits recorded. A claim of general correctness would need further evidence.

The support premise test now covers the full product of five statuses and two premise states on one node fixture. It left the fixed group because the loop is visible in the selected test. The scope still excludes arbitrary input assumption lists.

## Identity

At review, 24 sites across the inventory had only fixed assertions among their Rust unit selectors. Of those, 3 appear below. The rest are addressed in the additional review. This syntactic classification counts some bounded helper calls and can coexist with formal evidence. A † marks rows still classified this way.

### `antecedent.analysis.decision_result.supplied_child_identity`

- **Scope** injective over ADVERSARIAL_TEXT on program/snapshot and on snapshot/execution.
- **Control** A split of the same characters across a field boundary changes the child identity.
- **Limits** No third-field permutation beyond those pairs.

### `antecedent.attached_decision.parent_identity`

- **Scope** ordered_laws on [Some, Some, None] and injective over (tag, decision byte) including a repeated pair.
- **Control** Swapping children, dropping one, or changing the tag or decision changes the digest.
- **Limits** The declared study-order compilation path is not re-run. This checks parent_identity directly.

### `antecedent.bridge_transport_decision.compile_assessed_bridge_posterior_decision`

- **Scope** injective over those three fields, with the base compiled twice.
- **Control** Changing the shift, the design name, or the seed changes the question.
- **Limits** The independence flags stay true.

### `antecedent.bridge_transport_decision.compile_assessed_bridge_robust_decision`

- **Scope** injective over (shift bits, points-versus-default units), with the base compiled twice.
- **Control** A different shift or utility unit changes the question.
- **Limits** Only the maximin criterion is used.

### `antecedent.bridge_transport_decision.compile_assessed_bridge_transport_decision`

- **Scope** injective over (shift bits, seed), with the base pair compiled twice.
- **Control** A different shift or seed changes the question.
- **Limits** The decision criterion stays posterior expected utility.

### `antecedent.bridge_transport_decision.compile_bridge_transport_decision`

- **Scope** injective over those fields, with the base compiled twice.
- **Control** Changing the mean, the slope, the seed, or the utility units changes the question.
- **Limits** The source draws stay on the fixture law.

### `antecedent.bridge_transport_premise_assessment.fingerprint`

- **Scope** injective over those edits of one executed result, with the base hashed twice, plus bit_exact on a grid difference.
- **Control** Swapping grid points or changing any one numerical or presence field changes the fingerprint.
- **Limits** The grid's other coordinates were not each swapped.

### `antecedent.claim_decision_programs.compile_decision_functional`

- **Scope** injective over (action, functional kind, last-draw bits), plus bit_exact on a quantile probability.
- **Control** Expectation and variance do not collide. A quantile probability change or a changed draw changes the program. A non-compiling functional is refused rather than hashed.
- **Limits** The contract body other than the action id is held fixed.

### `antecedent.compact_model_refit.compile`

- **Scope** Two plain compiles of the retained native model, the same model with the bundle node named, a swapped training row, and another learner.
- **Control** Naming the bundle node changes the lowered identity. A reordered training row and another learner are refused.
- **Assumptions** The fixture model binds the native learner and the original training snapshot. BLAKE3 collision neglected.

### `antecedent.compile_decision_program.parent_over`

- **Scope** injective over (answer tag, mean-versus-posterior carrier), with the posterior program rebuilt, and equality with compile_decision_program's identity.
- **Control** An EVSI tag or a mean carrier changes the parent. The rebuilt declaration matches the compiled identity.
- **Limits** Only those two fields of the parent were varied.

### `antecedent.compile_preference.bind.bound_identity`

- **Scope** ordered_laws on three distinct (target, identification) pairs, plus injective framing of contract/target and target/identification over ADVERSARIAL_TEXT.
- **Control** A dropped study, a repeated study, a swap, or text moved across a length prefix changes the digest.
- **Limits** Callers outside bind::bound_identity are not re-executed.

### `antecedent.compile_preference.design.resampling_recipe`

- **Scope** injective over (kind, unit name, replicates, seed). Two premises share one key and one digest.
- **Control** A static-regime recipe paired with a unit, or a unit bootstrap with no unit, is refused. Changing replicates, seed, or unit changes the recipe.
- **Limits** The premise still enters the decision identity, which is a different writer.

### `antecedent.compile_preference.evidence.ledger_of`

- **Scope** Rows 1,2,3 against their reversal, a repeat of row 1, the drop of row 1, another table, and the text pairs ab/1 and a/12, in both counted tests.
- **Control** Dropping a row, changing the table, or splitting ab/1 into a/12 changes the known observations. A repeated row is refused.
- **Assumptions** BoundStudy::rows_for_ledger supplies the analysed indices. The ledger's duplicate-row refusal is the multiplicity rule.

### `antecedent.compile_preference.evidence.row_factor`

- **Scope** set_laws on three row indices through BTreeSet, and injective framing of prefix and origin.
- **Control** Dropping a row or changing the table name changes the factor. Order and repetition do not.
- **Limits** The writer takes a BTreeSet, so unsorted input cannot reach it.

### `antecedent.compile_preference.evidence.unit_factor`

- **Scope** set_laws on three labels collected into a BTreeSet, and injective framing of namespace and label.
- **Control** Dropping a label or moving text across the namespace boundary changes the factor. The shared_units prefix is distinct.
- **Limits** unit_factor itself writes iterator order. Every production caller passes BTreeSet iteration, which is what the law adapts.

### `antecedent.compile_robust.compile.joint_scenarios_source`

- **Scope** injective on source shape (one scenario versus two), with maximin and report-only sharing the two-scenario key, and a rebuilt maximin compile.
- **Control** A one-scenario carrier changes the source digest. The same carrier under another policy does not.
- **Limits** The carrier's own scenario order is the carrier identity, not re-derived here.

### `antecedent.compile_robust.compile.parent_declaration`

- **Scope** injective over (policy, source shape) for the question and for the decision-program identity, with the maximin two-scenario program rebuilt.
- **Control** Changing the policy or the source changes the question. The question matches parent_identity of the anchor and the declaration fields.
- **Limits** The declaration comparison uses the same Declaration writer the production parent uses.

### `antecedent.compiled_adaptive_interval.source_digest`

- **Scope** injective over four 32-byte contracts, including a repeat and a change of only the last byte.
- **Control** A contract that differs in one byte does not share the source digest.
- **Limits** The question digest is a separate site and was not re-checked here.

### `antecedent.compiled_choice_interval.source_digest`

- **Scope** injective over four 32-byte contracts, including a repeat and a last-byte change.
- **Control** A one-byte contract change changes the source digest.
- **Limits** The choice question digest is covered by the existing ordered laws in the same module.

### `antecedent.compiled_joint_cells_learners.source_digest`

- **Scope** ordered_array_laws on four outcome values and bit_exact on the first outcome. A renamed outcome column is a different source.
- **Control** Swapping two outcome rows changes the digest. A schema rename with the same numbers changes it. NaN is admitted only if the table constructor accepts it.
- **Limits** Weights and the analysis mask are not varied.

### `antecedent.compiled_measured_interval.MeasuredIntervalProgram.lower`

- **Scope** injective over (question byte, source byte), including the swap (1,2) versus (2,1) and a repeated (0,0).
- **Control** Changing either digest changes the lowered identity.
- **Limits** Row and column counts stay at the fixture values.

### `antecedent.compiled_native_cohort_fit.question_digest`

- **Scope** The shared python fixture digest, plus three rows: swapped feature ids with fixed columns, a dropped feature, and the text pairs ab/c and a/bc.
- **Control** Swapping feature ids, dropping a feature, or moving text across the two ids changes the lowered identity.
- **Assumptions** Valid quantity wires. BLAKE3 collision neglected. Question and source are the two digests inside compile.

### `antecedent.compiled_native_cohort_fit.source_digest`

- **Scope** The shared python fixture digest, plus outcomes 0,1,2 against a swap of the ends and against -0 in the first row.
- **Control** Swapping outcomes or replacing 0 with -0 changes the lowered identity.
- **Assumptions** Treatment is 0,0,1 in the added fixture. BLAKE3 collision neglected.
- **Limits** Treatment order is not swapped on its own in this fixture.

### `antecedent.composition.compile_bridge_bundle_recomputation`

- **Scope** injective over those fields, with the base compiled twice.
- **Control** Changing any one field changes the program.
- **Limits** The bridge contract's other fields stay on the fixture.

### `antecedent.composition.compile_chain_bundle_recomputation`

- **Scope** injective over those choices, with the base compiled twice.
- **Control** Renaming the terminal, swapping the chain, or dropping a node changes the program.
- **Limits** Edge order inside the bundle is the bundle identity.

### `antecedent.composition.compile_cyclic_posterior_bundle_recomputation`

- **Scope** injective over those choices, with the base compiled twice.
- **Control** A different program byte, artifact, or bundle changes the question.
- **Limits** The terminal name stays fixed.

### `antecedent.composition.compile_predictive_fit_decision_bundle`

- **Scope** injective over renaming each node, with the base compiled twice.
- **Control** Renaming any one node changes the program.
- **Limits** The kind stays Trial.

### `antecedent.composition_decision_terminal.compile_decision_bundle`

- **Scope** injective over those fields through compile_decision_bundle, with the base compiled twice.
- **Control** Swapping two draws, or changing the terminal, byte, or action, changes the program.
- **Limits** The posterior flag stays true.

### `antecedent.composition_sequential_bundle.compile_sequential_reliability_node_bundle`

- **Scope** injective over those fields, with the base compiled twice.
- **Control** Renaming any node or changing the program byte changes the question.
- **Limits** The draw carrier bytes stay on one execution.

### `antecedent.cyclic_component_composition.compile_bounded_component_posterior_decision`

- **Scope** injective over base, prior scale, and utility units, with the base compiled twice.
- **Control** A different prior or utility unit changes the bounded program.
- **Limits** Output quantity order was not swapped.

### `antecedent.dependent_policy.validate.structure_identity`

- **Scope** set_laws on three within-cluster edges, a reversed edge as a different identity, and ordered_laws on four cluster labels written into the front of the cluster vector.
- **Control** A repeated edge is refused. A reversed edge changes the identity. Swapping two cluster labels changes it. A repeated label is admitted and changes the identity.
- **Limits** The first ordered_laws attempt copied a repeated label into a fixed four-slot prefix and panicked. The adapter now writes prefix.len() labels. Exposure and dependence stay on the network fixture.

### `antecedent.design_planning_programs.compile_graph_identification`

- **Scope** injective over (sample key or empty graph, treatment, outcome), with sample 1 rebuilt.
- **Control** An empty graph does not match sample 1. Swapping the endpoints changes the identity.
- **Limits** Edge order inside the graph is the shared Admg encoding, not re-tested here.

### `antecedent.graph_imputation_effect_decision.lower_outer`

- **Scope** injective over (producer byte, source byte, quantity, units), including the swap of producer and source and a repeated base.
- **Control** Swapping producer and source, or changing either digest, the quantity, or the units, changes the question.
- **Limits** The decision actions stay on the fixture contract.

### `antecedent.graph_imputation_kernel_transport_decision.lower_outer`

- **Scope** injective over those edits, with the base compiled twice.
- **Control** Changing the bandwidth or swapping two cluster ids changes the question.
- **Limits** The full cluster list is not enumerated.

### `antecedent.graph_imputation_mar_transport_decision.compile_graph_imputation_mar_transport_with_cluster`

- **Scope** injective over those edits, with the unscheduled base compiled twice.
- **Control** A bootstrap tag, a different seed, or a changed weight does not share the fixed-frame question.
- **Limits** Cluster ids inside the bootstrap were not reordered.

### `antecedent.graph_imputation_transport_decision.lower_outer`

- **Scope** injective over those edits, with the base compiled twice. Cluster ids are swapped as a pair.
- **Control** Moving a cluster id, or changing the target, units, replicates, or seed, changes the question.
- **Limits** The 80 cluster ids are not fully permuted. Compare_variants allows at most five elements.

### `antecedent.input_decision_programs.compile_adaptive_policy_search`

- **Scope** injective over three seeds, with seed 11 built twice.
- **Control** A different seed changes the program. The callback marker is constant in this writer, so it is not a second varying field.
- **Limits** Constraints and objective other than the seed were not varied.

### `antecedent.input_decision_programs.compile_input_functional`

- **Scope** injective over those three fields, including a repeated base, and bit_exact on the threshold.
- **Control** Supported and missing evidence do not share a program. -0 and 0 differ when both compile.
- **Limits** The input coordinates stay on the two-action fixture.

### `antecedent.joint_panel.experiment.joint.component_law_digest`

- **Scope** injective over (dependency byte, component index), with (3, 0) repeated.
- **Control** A different dependency or the next component index changes the digest.
- **Limits** Only two indexes were compared.

### `antecedent.joint_panel.experiment.native.native_experiment_digest`

- **Scope** ordered_laws on three coefficients and injective over (units, evidence byte), with the unit/byte-1 pair repeated.
- **Control** Swapping coefficients or changing the units or the evidence byte changes the digest.
- **Limits** Regularization presence was not varied.

### `antecedent.kernel_programs.exposure_measurement.misclassification_bytes`

- **Scope** injective over count roles, structure tag, and rate bits, plus bit_exact on sensitivity.
- **Control** Swapping exposed cases with exposed controls, swapping control and case rates, or changing the Youden bound changes the digest.
- **Limits** The soft-exposure writer is a different site and was not part of this law.

### `antecedent.kernel_programs.sampled_counterfactual_transport.compile_sampled_counterfactual_transport_interval`

- **Scope** injective over (artifact, premises, data, max_tables), including None versus empty, plus ADVERSARIAL_TEXT across the two digests.
- **Control** A shorter artifact or a swapped digest field changes the lowered identity.
- **Limits** Other consume limits stay at their defaults.

### `antecedent.kernel_programs.sampled_recovery.measured_bytes`

- **Scope** injective over (source, premises, data, max_rows), including None versus empty, plus ADVERSARIAL_TEXT across the two digest fields.
- **Control** An empty digest is not the same as an absent one. Moving text across the two digest fields changes the identity.
- **Limits** Search depth, operation count, and memory limit stay at the default.

### `antecedent.kernel_programs.split_effect.compile_split_effect_source`

- **Scope** injective over (family, source bytes), including a repeat of the same bytes and the empty source.
- **Control** A one-byte change or the parent-set family changes the program.
- **Limits** The bytes are opaque. Their internal canonicalization is not this site.

### `antecedent.kernel_programs.split_effect.compile_split_parent_set_effect_source`

- **Scope** The same injective family/bytes key as the split-effect source, with ParentSet admitted.
- **Control** The two families do not share an identity for the same bytes.
- **Limits** Same opacity limitation as the split-effect source.

### `antecedent.lowering.categorical_posterior_candidate.lower`

- **Scope** injective over (source byte, query byte), with (1, 1) lowered twice.
- **Control** Changing either byte changes the program. The query layer is the query digest.
- **Limits** Row and column counts stay at 8 and 2.

### `antecedent.lowering.chain.lower_chain_with_decision`

- **Scope** injective over (draw swap, slope bits). Each case calls lower_chain_with_decision on the compiled chain and requires the same identity.
- **Control** Swapping the first two draws or changing the slope changes the program.
- **Limits** A decision carrier was not attached.

### `antecedent.lowering.events.lower`

- **Scope** injective over those fields, with the forecast base lowered twice.
- **Control** A parent, a different operation, a different source, or the marked route changes the program.
- **Limits** The horizon stays 0.

### `antecedent.lowering.graph_falsification.query_digest`

- **Scope** injective over those fields, with the default compiled twice, plus the existing bit_exact checks.
- **Control** Some(0) is not None. An empty graph and a different CI test change the digest.
- **Limits** Alpha and significance stay on the bit_exact path.

### `antecedent.lowering.joint_panel.experiment.lower`

- **Scope** injective over (operation index, parent byte, experiment byte), including a repeated first operation and a role swap.
- **Control** Exchanging parent and experiment changes the question. Two operations do not share it.
- **Limits** Only the declared operation list is covered.

### `antecedent.lowering.joint_panel.response.mechanism_identity`

- **Scope** injective over those edits of the fixture request, with the base hashed twice. The test calls mechanism_identity.
- **Control** A different options digest, lag, or season count changes the identity.
- **Limits** The temporal specification was not toggled.

### `antecedent.lowering.joint_panel.search.question`

- **Scope** injective over those fields, with the finite base hashed twice. Parent and source bytes are swapped.
- **Control** None is not Some. An empty contract is not an absent one. Swapping parent and source changes the question.
- **Limits** Carrier stays Mean.

### `antecedent.lowering.mnar_fixed_shift.lower`

- **Scope** injective over shift bits 0.5, 0.5 again, -0.5, and 0.6, calling lower.
- **Control** A sign change or a different magnitude changes the lowered identity.
- **Limits** The row design stays fixed.

### `antecedent.lowering.model_operation.query_digest`

- **Scope** injective over (program byte, label, delta bits), with the base hashed twice.
- **Control** Absent versus present study, a different label, or a different delta changes the query.
- **Limits** Arrow-strength details other than the variant were not varied.

### `antecedent.lowering.query_digest.query_digest`

- **Scope** injective over (treatment, outcome) and ordered_laws on three grid levels, plus bit_exact on one level.
- **Control** Swapping treatment and outcome changes the digest. A grid swap or a bit-distinct level changes it.
- **Limits** Other query variants are not in this fixture. Set-valued query inputs are canonicalized in core.

### `antecedent.mechanism_composition.provider.PreparedProviderComposition.enter`

- **Scope** The verified provider composition entered twice as sample_in and once as mean_in.
- **Control** sample_in and mean_in do not share a program identity. The repeated sample_in does.
- **Assumptions** The family gate admits the composition. An empty declaration still names the operation and the plan.
- **Limits** Intervention sets and draw counts remain in the in-crate enter law.

### `antecedent.mechanism_composition.provider.interval_question`

- **Scope** ordered_laws on three arms, set_laws on three intervention pairs, bit_exact on the level, and injective framing of plan and outcome.
- **Control** Swapping arms changes the question. Reordering or repeating an intervention does not. A level of -0 differs from 0.
- **Limits** Draw count was not put under its own key beyond the existing fixed examples that this test replaced.

### `antecedent.observational_policy.compile_policy_subsampling`

- **Scope** injective over those four fields, with the base schedule compiled twice.
- **Control** Changing any one of shift, rows, replicates, or seed changes the question.
- **Limits** Graph membership is covered by the existing set laws in the same module.

### `antecedent.observational_policy.policy_subsampling_fingerprint`

- **Scope** injective over those edits of one candidate, with the base hashed twice, plus bit_exact on the lower endpoint.
- **Control** Swapping scores or changing the interval, calibration, or row count changes the fingerprint.
- **Limits** The report's other vectors were not permuted.

### `antecedent.planner.lowered.CategoricalPosteriorLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.ChainLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.CyclicLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.DiscoveryValidationLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.GraphFalsificationLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.GraphImputationLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.LocalCyclicCallbackLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.LoweredProgram.identity_without_decision`

- **Scope** injective over (plan, named-cell kind) including a rebuilt cyclic program.
- **Control** Swapping family, design, and reading, or the plan id, changes the digest. Attaching a decision does not change identity_without_decision.
- **Limits** Identification and statistical layers are held fixed in this fixture.

### `antecedent.planner.lowered.LoweredProgram.with_decision`

- **Scope** injective over (which program, action count), including a repeated attachment.
- **Control** A second decision is refused. A different program or action count changes the attached identity. decides_over requires the decision-free digest to agree.
- **Limits** Other decision fields are covered by DecisionProgram.write.

### `antecedent.planner.lowered.MnarFixedShiftLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.ModelOperationLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.PlanningLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.StandaloneCompositionLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.TransportedPathSpecificLoweredParts.finish`

- **Scope** injective over (plan id, builder index) for every finish in programs(), with the first builder rebuilt, and a sampling claim on the cyclic linear builder.
- **Control** Two plan ids do not share an identity. Two builders do not share an identity. A different claim reading on the cyclic builder changes that program.
- **Limits** Identification, statistical, and evidence layers other than the claim reading on the cyclic builder stay at the shared fixture.

### `antecedent.planner.lowered.chain.ChainProgram.write`

- **Scope** injective over Independent, Dependent, and Unknown. The test calls ChainProgram::write. Released bytes of the compiled chain still match.
- **Control** Two statuses do not share a digest. The identity word still matches the released Debug spelling.
- **Assumptions** The fixture chain has a dependence stage. BLAKE3 collision neglected.
- **Limits** The writer check swaps every unequal stage pair and removes a source or shared factor under a fixed declaration. Recompiling reversed source and factor lists preserves the plan encoding. A reordered plan need not itself be admissible.

### `antecedent.planner.lowered.decision.DecisionProgram.write`

- **Scope** injective over those fields, ADVERSARIAL_TEXT across utility unit and contract identity, and bit_exact on the threshold.
- **Control** Setting the same text on unit versus contract versus scenario does not collide. A present information value changes the digest.
- **Limits** The joint-scenario source is still written without a presence word, as the released layout requires. Utility collections are the UtilityForm site.

### `antecedent.planner.lowered.decision.UtilityForm.write`

- **Scope** Three coefficient pairs in each of the three counted tests: reversal, a dropped pair, intercept swapped with slope, -0, and Opaque.
- **Control** Reordering coefficients, dropping one, swapping intercept with slope, or writing Opaque changes the digest. -0 differs from 0.
- **Assumptions** The test writer tag is shared by the compared digests. BLAKE3 collision neglected.
- **Limits** Preference-quantity framing remains in the in-crate utility law.

### `antecedent.planner.statistical.isotropic_prior_name`

- **Scope** injective over the bit patterns of 10, 0.1, 0.2, a tiny finite, both infinities, 0, -0, and two NaN payloads, with 10 repeated. Released strings for 10 and canonical NaN are unchanged. bit_exact remains.
- **Control** Two NaN payloads do not share a name. -0 and 0 do not. Equal bits do.
- **Limits** The posterior program's use of the name is still only the existing bit_exact path.

### `antecedent.propagation_chain_decision.compile_transported_law_chain_decision`

- **Scope** injective over every ordered pair of distinct rows carrying weights 1 and 3, plus the unweighted law and a rebuilt (0,1) pair.
- **Control** Two pairs with the same weights on different rows do not share a program. Rebuilding the same pair agrees.
- **Limits** Weights other than 0, 1, and 3 were not varied. Zero-weight filtering inside the compiler is what the key records.

### `antecedent.provider_law.closed_form_digest`

- **Scope** ordered_laws on three coefficients, three level names, and three conditional rows. Bit_exact on the intercept and on one table probability.
- **Control** A swap or a repeated coefficient changes the digest. A non-finite coefficient or a row that does not sum to one is refused. The linear form and the table do not share a digest.
- **Limits** Parent names are not part of this digest. They are aligned by declaration order.

### `antecedent.sequential_policy_reliability.report_digest`

- **Scope** injective over those edits of one executed report, with the base report hashed twice.
- **Control** Each single-field edit changes the digest.
- **Limits** The report's other vectors were not permuted.

### `antecedent.supplied_identity.NodeRef.encode`

- **Scope** injective over static, lagged, unfolded, and context keys, including a repeated static node and offset -1, 0, and 1.
- **Control** Lag 0 and unfolded offset 0 do not share an encoding. Absent and present environments differ.
- **Limits** Variable ids above the fixture are not enumerated.

### `antecedent.temporal_path_transport.compile_continuous_chain_transport`

- **Scope** injective over those edits of the minimum valid request, with the base compiled twice.
- **Control** Swapping two source rows, two baselines, the active edges, the replicate count, or the seed changes the question.
- **Assumptions** The fixture meets the compiler's size and overlap gates. BLAKE3 collision neglected.
- **Limits** Mediator-parent sets were not generated. Only the strictly increasing fixture is admitted.

### `antecedent.temporal_path_transport.continuous_chain_fingerprint`

- **Scope** injective over those bit fields, including a repeated base and a swapped interval, plus bit_exact on the contrast.
- **Control** Changing the result's calibration string does not change the fingerprint. Changing any numerical field or the program byte does.
- **Limits** Historical status spellings are accepted by replay and were not re-hashed here.

### `antecedent.z_transport_sensitivity_program.compile_z_transport_mechanism_sensitivity`

- **Scope** injective over (law order, fraction bits, threshold bits) and bit_exact on the fraction.
- **Control** Reversing the two laws, or crossing the threshold from absent to present, changes the program. A fraction that does not encode is outside this fixture.
- **Limits** Selection-target and regime sets were not generated as their own set laws. Only the two-law order was swapped.

### `contract.adaptive_design.choice.account`

- **Scope** assert_set on three respondent ids and three source row ids, plus the a versus a#0 spelling and two-source role swap
- **Control** A repeated row must stay admitted and not change the set. Dropping a row changes it. A mixed list containing a#1 is refused rather than stored without that row.
- **Assumptions** Ledger canonicalization also sorts rows. The distinctive account choice is source_row admission and the stored source identity. Hash collision is neglected.

### `core.scientific_target.model.WorldBinding.encode`

- **Scope** set_law on three variable ids: every permutation and repeat keeps the digest, every single drop changes it. The stored order is the sorted ids.
- **Control** Dropping a conditioning variable, or dropping population, unit, or outcome from the writer, fails the set law or the field inequalities.
- **Assumptions** The base binding is admitted. Conditioning that names the outcome is refused by WorldBinding::new.
- **Limits** Other encoded outcome fields, such as units beyond the dimensionless fixture, are outside this fixture.

### `design.adaptive_policy.AdaptivePolicyFamily.identity`

- **Scope** Ordered law on three distinct features, including every admitted permutation, repetition and single deletion, plus one bound change and one role change.
- **Control** Swapping two features, dropping one, or replacing a lag with a current reading of the same variable.
- **Assumptions** Threshold rules name feature 0. Hash collisions are ignored.
- **Limits** Rule-shape variants other than the threshold index are outside this fixture.

### `design.adaptive_policy_search.PreparedAdaptivePolicySearch.identity`

- **Scope** Ordered law on three families with no baseline index, plus a baseline-index swap and a renamed family.
- **Control** Swapping two families or changing a family id.
- **Assumptions** Compile admits the three families and their unequal swaps. Hash collisions are ignored.
- **Limits** A repeated family id is refused by compile when that happens, so multiplicity is an admission rule rather than a digest rule.

### `design.adaptive_policy_search.record_identity`

- **Scope** Ordered law on two family results and one reassociation of a theta vector with its family, plus a changed problem digest.
- **Control** Swapping two families, swapping coordinates inside theta, or changing one problem byte.
- **Assumptions** Attempt feasibility, failure text, stop reason and generations are not in this digest.
- **Limits** The registered seed-replay test still reaches the writer only through execute. The law calls record_identity directly.

### `design.composition_bundle.CompositionBundle.new`

- **Scope** Set law on three inspected pairs through CompositionBundle::new, comparing the bundle identity.
- **Control** Reversing inspected pairs used to change the digest. A value swapped across keys still does.
- **Assumptions** Historical bundles still verify under the unsorted and legacy requirement spellings.
- **Limits** Node and edge permutation was not re-run through the shared comparator.

### `design.composition_bundle.node_digest`

- **Scope** Set law on three inspected pairs under the current digest, the existing v1/v2 requirement framing cases, and one key/value reassociation.
- **Control** Dropping a pair, or swapping the values of mean and cost.
- **Assumptions** Facts stay a BTreeMap. Embedded nodes still clear inspected before the digest.

### `design.composition_verifiers.artifact_inspection.inspect_external_claim`

- **Scope** Set law on three evidence ids with the other roles held fixed, plus three role assignments of the same ids.
- **Control** A comma inside one id, a dropped id, or an id moved from evidence into assumptions.
- **Assumptions** digest_parts frames each part. Hash collisions are ignored.
- **Limits** The law calls evidence_digest, which inspect_external_claim uses. The artifact decoder itself is not re-run.

### `design.confounder_value.ConfounderValueFrame.source_digests`

- **Scope** Injective check on the base frame, a changed artifact identity, and a changed prior draw count.
- **Control** Changing the artifact string or the prior draws changes the set, so the lists must differ.
- **Assumptions** Prior identity is the cp1 digest of the declaration. Ranking later sorts source digests again.
- **Limits** The list does not label which string is the artifact. A role swap is not constructible without a prior-hash preimage.

### `design.decision_evidence.JointExperimentEvidence.adjustment_identity`

- **Scope** Set law on three distinct component adjustments. Repeats of a component are refused by the adapter, matching new().
- **Control** Dropping an adjustment or changing the cost coefficient.
- **Assumptions** Valid evidence has one adjustment per component. Hash collisions are ignored.

### `design.decision_evidence.compile.compile_joint_experiment`

- **Scope** Set law on frequency, value and cost through compile_joint_experiment, comparing the compiled adjustment identity.
- **Control** A second adjustment of value is refused by compile.
- **Assumptions** Compile only admits cluster and complete designs in this fixture.

### `design.decision_evidence.derive.derive_uncalibrated`

- **Scope** Set law on three assumption ids through derive_uncalibrated, each attached to its own assumed input.
- **Control** Dropping an assumption id, or citing one id from two inputs.
- **Assumptions** The range reports ids, not the numeric bounds. Hash collisions are ignored.

### `design.decision_reliability.draws.DecisionDraws.canonical_order`

- **Scope** Set law on three candidates. The independent identity is the id sequence in canonical order together with digest_hex.
- **Control** Dropping a candidate, reversing one utility vector, or replacing 0.0 with -0.0.
- **Assumptions** A repeated id is refused by validate and excluded from the law. Utilities stay in draw order.

### `design.decision_reliability.draws.DecisionDraws.digest_hex`

- **Scope** Same set law as canonical_order. Digest_hex is the second component of the law identity.
- **Control** A dropped candidate or a reversed utility vector.
- **Assumptions** Stream segments in the fixture are whatever carrier() builds. Hash collisions are ignored.

### `design.decision_robust_artifact.RobustResultArtifact.new`

- **Scope** Set law on two external receipts, plus the stored structure order.
- **Control** A second receipt for s1 is refused. Swapping the structure list changes the retained digest order.
- **Assumptions** A repeated structure id is refused before the digest. Hash collisions are ignored.

### `design.decision_robust_artifact.profile_to_wire` †

- **Scope** The existing order-free profile bytes, plus both listing orders of Supported and Extrapolative on one input.
- **Control** A changed status still changes the bytes. Listing the stronger status first no longer raises the status that is read.
- **Assumptions** The wire still stores both rows. The decision uses the weakest.
- **Limits** The profile collection was not passed through the shared comparator.

### `design.decision_robust_artifact.result_wire`

- **Scope** Set law on g1, g2 and g3 through result_wire.
- **Control** Dropping one unsupported atom changes the wire.
- **Assumptions** Actions and shortfalls stay the fixture pair. Hash collisions are ignored.
- **Limits** Assumption strings are still written in caller order.

### `design.decision_robust_artifact.verdict_to_wire`

- **Scope** Set law on leaders a, b and c through verdict_to_wire.
- **Control** Dropping a tied leader changes the bytes.
- **Assumptions** The rest of the result is held fixed. Hash collisions are ignored.

### `design.decision_transported_source.TransportReceipt.canonical_identity`

- **Scope** Set law on three source populations, with assumptions held as a two-element set, through declared_point.
- **Control** Dropping a population or an assumption.
- **Assumptions** Plain population names contain no role delimiter. Hash collisions are ignored.
- **Limits** Three transport identities also exercise set order, duplication and deletion on the receipt itself. Swapping the transport and assumption lists changes the identity.

### `design.decision_transported_source.TransportedResponse.merge_points`

- **Scope** Multiset law on three members with distinct regimes and means, plus a changed mean and a sign-bit change of zero.
- **Control** Changing a member mean, or replacing 0.0 with -0.0.
- **Assumptions** Members share one transport declaration. A repeated coordinate is refused by the point constructor.
- **Limits** The concatenated grid still follows call order. The source identity does not.

### `design.decision_transported_source.finalize`

- **Scope** Set law on registry, trial and clinic through finalize, comparing the receipt's canonical identity.
- **Control** Dropping a population changes the canonical identity. Repeating one does not.
- **Assumptions** The other declaration fields stay at the cohort-effect fixture. Hash collisions are ignored.

### `design.design_ranking_artifact.DesignRankingArtifactWire.canonical`

- **Scope** Multiset law on digests b, a and c through canonical, comparing source_digests.
- **Control** Repeating a digest changes the canonical list. Dropping one does too.
- **Assumptions** The rest of the wire is empty of candidates. Hash collisions are ignored.

### `design.design_ranking_artifact.DesignRankingArtifactWire.provenance_chain`

- **Scope** The chain order and root digest, the plain signal:cand-1: spelling, a provider-field split, and a signal-field colon split, all through provenance_chain.
- **Control** provider (a/b, c) versus (a, b/c), and signal (a:b, c) versus (a, b:c).
- **Assumptions** Unambiguous v1 ids contain no '/', '@', '#' in provider fields and no ':' in signal fields. Hash collisions of the v2 digest are ignored.
- **Source digests** Reorder and repeat the two digests without changing the chain. Dropping one changes the chain.

### `design.design_ranking_artifact.DesignRankingArtifactWire.to_bytes`

- **Scope** Set law on the same two candidates through to_bytes.
- **Control** Dropping a candidate changes the bytes.
- **Assumptions** Duplicate semantic ids are excluded. Hash collisions are ignored.

### `design.design_ranking_artifact.consuming.check_signal`

- **Scope** A constructed native binomial is Ok. update_mode external_posterior is refused at update_mode. A replaced law digest is refused at law_digest.
- **Control** Setting update_mode to native_update, and repeating the first lineage label.
- **Assumptions** The law's mode is read from the law variant, not from the stored label alone.

### `design.design_ranking_artifact.consuming.rebuild_ranking`

- **Scope** Set law on digests b, a and c through rebuild_ranking, comparing source_digests and the ranking identity.
- **Control** Dropping a source digest changes the ranking identity.
- **Assumptions** The wire has no candidates and basis evsi. Duplicate digests are collapsed.

### `design.design_ranking_artifact.sealing.request_wire`

- **Scope** Multiset law on three lineage labels through request_wire, plus a changed candidate id.
- **Control** Repeating a lineage label changes the wire. Changing the candidate id does not reorder the lineage.
- **Assumptions** Lineage is sorted and not de-duplicated. Hash collisions are ignored.

### `design.evsi.assemble`

- **Scope** Two candidates with EVSI 0.1 and 0.4 rank high first in either input order. Index 1 with labels z-stay, a-treat names a-treat. The swapped labels do not.
- **Control** Reversing the two candidates leaves the higher value first. Swapping the action-id strings leaves the index and changes the name it points at.
- **Assumptions** assemble takes bayes_action from the first evaluated row and sorts candidates by value then semantic id.

### `design.evsi.evaluate_in_context`

- **Scope** Set law on ids a, b and c through evaluate_in_context on the tied binomial bet. Truncation keeps the first two in canonical order.
- **Control** A repeated id is refused. Truncation of c, a, b to two leaves c unevaluated.
- **Assumptions** Identical signals, sizes and costs tie. A repeated id is refused by the request.

### `design.inverse_forward_source.ForwardOrigin.canonical_identity`

- **Scope** Set law on u, v and w, on top of the existing two-name example.
- **Control** Dropping a mechanism or adding w.
- **Assumptions** Other origin fields stay at the composed Gaussian fixture. Hash collisions are ignored.

### `design.inverse_forward_source.combined_identity`

- **Scope** Multiset law on actions a, b and c through combined_identity. Reversing them keeps the digest. Editing one premise digest changes it.
- **Control** Repeating an action changes the digest. Editing one premise digest changes it.
- **Assumptions** The family is tabular. The query and result are not part of this digest. Hash collisions are ignored.

### `design.inverse_forward_source.composed_forward_source_accepting`

- **Scope** Set law on the three Gaussian actions through composed_forward_source_accepting under NativeTargetOnly, comparing source identity.
- **Control** A changed premise digest or a changed mean.
- **Assumptions** No transport is attached. Duplicate action ids are refused. Hash collisions are ignored.

### `design.obligation_adapters.identification_failure_obligations`

- **Scope** Set law on variables 0, 1 and 2. The independent identity is the list of proof steps.
- **Control** Dropping the confounder, or repeating an observed variable.
- **Assumptions** An average-effect failure on the six-node graph. Hash collisions are ignored.

### `design.preference_choice_model.Context.identity`

- **Scope** Injective check on seeds 21, 7 and 3 through Context::identity. A different records digest changes the identity.
- **Control** Seed 21 and seed 7 differ. Digest records and other-records differ.
- **Assumptions** Options other than the seed stay at ChoiceModelOptions::default. The decider is pooled and the covariance kind is Model. Hash collisions are ignored.

### `design.preference_model.encode_value_relation`

- **Scope** Ordered law on three row values with positional weights 1, 2, 3, plus an explicit reassociation and a role swap.
- **Control** Swapping two row values without their weights, or swapping chosen and rejected.
- **Assumptions** Origin is declared and tolerance is 0. Hash collisions are ignored.

### `design.prior_signal.adapt_prior_to_signal`

- **Scope** Multiset law on the two-source fixture through adapt_prior_to_signal, plus a doubled weight.
- **Control** Doubling one weight changes the digest.
- **Assumptions** The catalog admits both sources. Hash collisions are ignored.

### `design.prior_signal.combine`

- **Scope** Ordered law on artifact-a (draws 0.2, 0.4, weight 1) and artifact-b (draws 0.6, 0.8, weight 3). Reversing them reverses source_ids and changes source_digest.
- **Control** The reversed order is a different digest. A repeated source changes the digest.
- **Assumptions** Weights are positive and draws are non-empty. adapt_prior_to_signal sorts before this call. Combine does not. Hash collisions are ignored.

### `design.proposal_receipt.ProposalBundle.compute_identity`

- **Scope** Multiset law on the two back-door proposals through compute_identity.
- **Control** Repeating a receipt changes the bundle digest. from_receipts refuses that duplicate.
- **Assumptions** Each receipt's own identity is recomputed from its fields. Hash collisions are ignored.

### `design.proposal_receipt.ProposalBundle.from_receipts`

- **Scope** Set law on the two proposals through from_receipts. A repeated candidate id is refused.
- **Control** A duplicate candidate is refused. Reversing the ranking's candidates does not change the built identity.
- **Assumptions** Receipts share one repair digest, ranking digest and contract.

### `design.proposal_receipt.derive_receipt`

- **Scope** The detail is proposal_receipt.candidate_not_in_ranking for id not-scored on an empty candidate list.
- **Control** Repeating an obligation id changes the receipt list. An id absent from the ranking is an error.
- **Assumptions** find_scored runs before the repair's declared candidate is read.
- **Limits** The hand net values 1/20 and 3/40 were inspected on ProposalBundle::build, which calls derive_receipt. That test body does not name derive_receipt.

### `design.proposal_receipt.snapshots_of`

- **Scope** Multiset law on three lineage labels with no provider, plus the slash split and the lineage string that equals provider:lab/snap.
- **Control** Repeating a lineage label, and provider (a/b, c) versus (a, b/c).
- **Assumptions** Plain provider ids without '/' and without a lineage collision keep provider:{id}/{snapshot}. Hash collisions of the v2 digest are ignored.

### `design.proposal_receipt.sorted`

- **Scope** Multiset law on a, b and c.
- **Control** Repeating a changes the list.
- **Assumptions** Callers that need a set de-duplicate before or after this sort. This function does not.

### `design.ranking.RankingRecord.from_evsi`

- **Scope** Set law on three source digests through from_evsi. Entries are cand-1 EVSI 1/4 net 0.15 and cand-2 EVSI 1/8 net 0.025.
- **Control** Adding another source changes the identity. Reversing candidates does not.
- **Assumptions** The frozen guess decision is prior 1/2 with accuracies 3/4 and 5/8 and cost 1/10.

### `design.ranking.RankingRecord.identity`

- **Scope** The expected order is cheap, small_budget, repair, tie_a, tie_b, impossible. A set law on three of those candidates checks that permutations agree and a drop changes the id sequence.
- **Control** A duplicate id is refused. Reversing the input does not change the identity.
- **Assumptions** Duplicate semantic ids are refused. Ties break by id.

### `design.recalc_update.UpdateObservations.bytes`

- **Scope** ordered_laws on three grouped observations and bit_exact on one value. Unequal group and value lengths are compared with the aligned prefix.
- **Control** Swapping two observations, changing a value, or appending a group or an id the zip would have dropped changes the bytes. Well-formed inputs write no extra trailer.
- **Limits** GLM design-row width inside a well-formed request was not varied. UpdateRequest::validate still refuses unequal lengths before the snapshot.

### `design.repair.prepare`

- **Scope** Set law on sample sizes 1, 2 and 3 through prepare, comparing the sorted valid ids.
- **Control** Dropping a study changes the id list. Repeating one does not add a second valid id.
- **Assumptions** Each study is a feasible sample increase with a positive cost. A repeated semantic id is invalid, not a second valid row.

### `design.repair_artifact.RepairReportArtifact.build`

- **Scope** The candidate multiset law also calls RepairReportArtifact::build and compares report_digest.
- **Control** A repeated candidate changes the artifact digest.
- **Assumptions** Same as prepare.

### `design.sequential_evaluation.model.FiniteSequentialModel.identity_hex`

- **Scope** Set law on states 0 and 1, plus the existing action swap.
- **Control** Dropping state 0, repeating state 1, or swapping WAIT and INSPECT.
- **Assumptions** A repeated state is refused by validate and excluded from the digest. Actions stay positional.

### `design.sequential_evaluation.offpolicy.bootstrap_off_policy` †

- **Scope** Full reversal of the executed log, refusal of one repeated id, and one outcome utility increased by 1.
- **Control** Repeating the first trajectory is refused. Changing its outcome utility changes the log identity.
- **Assumptions** The executed log is longer than five, so the shared enumerator is not applied to every permutation.
- **Limits** Permutations other than a full reversal are not enumerated, because the log is longer than the comparator's five elements.

### `design.sequential_evaluation.policy.ContingentPolicy.decide_stochastic`

- **Scope** Restricted set law on (WAIT, 0.25) and (INSPECT, 0.75). Drops and repeats are refused because they are not a distribution. A separate (0.5, 0.5) input differs.
- **Control** Changing both probabilities to 0.5, or naming WAIT twice.
- **Assumptions** Probabilities that do not sum to 1 are outside the adapter. An action named twice is refused.
- **Limits** The restricted law does not itself admit a second distinct key. The 0.5 case is the separate control.

### `design.signal.ExternalSignal.SignalProvider.prepare`

- **Scope** The provider bound to study-a accepts the reversed lineage and refuses the lineage with one label repeated. A different candidate is also refused.
- **Control** A repeated lineage label and a different candidate id.
- **Assumptions** The fingerprint sorts lineage and keeps multiplicity.

### `design.signal.SignalRequest.fingerprint`

- **Scope** Multiset law on three lineage labels through SignalRequest::fingerprint.
- **Control** Repeating a label changes the fingerprint. A different candidate does too.
- **Assumptions** Other request fields stay at the study-a fixture. Hash collisions are ignored.

### `design.transported_synthesis.classify`

- **Scope** Set law on one native source and two external claims through classify, comparing the classified source ids.
- **Control** Repeating the first contribution is an error. Dropping one changes the source list.
- **Assumptions** Each claim carries a transport variance and the native source does not. Duplicate sources are refused.

### `design.transported_synthesis.synthesize_checked`

- **Scope** Set law on the three contribution slots through synthesize_checked, comparing estimate bits, variance bits and transport identities.
- **Control** Dropping a contribution changes the estimate bits. A repeated source is refused.
- **Assumptions** Pooling with no sampling covariance. The estimate stays with its source across permutations. Hash collisions are ignored.

### `design.z_transport_planner.failure_snapshot_digest`

- **Scope** Set law on the four directed edges and an ordered law on the two obligation strings.
- **Control** Dropping an edge, or swapping the two obligations.
- **Assumptions** A repeated edge is excluded. The query, catalog and status stay at the fixture.

### `estimate.cohort_linear_effect.NativeFitRows.training_identity` †

- **Scope** compare_equal_variants on three outcomes, three treatments, three feature ids, and three feature columns, plus -0 versus 0 on the first outcome and ab/c versus a/bc.
- **Control** Swapping a column without its id, or splitting text across two ids, changes the identity. -0 and 0 differ.
- **Assumptions** Inputs the row struct admits. BLAKE3 collision neglected. Refused variants are not an admission rule.

### `io_core.identity.reuse.score_reuse_digest`

- **Scope** ordered_laws on three adjustment ids and three intervention ids, with the other list held fixed
- **Control** A swap, a dropped element, or a repeated covariate changes the digest. The same ids in adjustment_set and in intervened do not agree.
- **Assumptions** BLAKE3 collision neglected. Other wire fields are held fixed, so the comparison is the two ordered lists.

### `model.aggregate.AggregateOperator.identity`

- **Scope** Ten operators: row reversal, term reversal, and single changes of weight, name, kind, width, column, completeness, and a dropped row.
- **Control** A dropped row, a changed weight bit, or a completeness flag that the digest ignored would make key equality and digest equality disagree.
- **Assumptions** Rows are admitted by from_rows. Duplicate names and duplicate columns are refused before a digest exists.
- **Limits** Hash collisions are not enumerated.

## Standing

At review, 126 sites across the inventory had only fixed assertions among their Rust unit selectors. Of those, 125 appear below. The rest are addressed in the additional review. This syntactic classification counts some bounded helper calls and can coexist with formal evidence. A † marks rows still classified this way.

### `contract.bridge.BridgeContract.plan_distribution` †

- **Scope** a posterior mixture that plans, and an associational claim that is refused as not draws
- **Control** Associational returns SOURCE_NOT_DRAWS.
- **Assumptions** Quantity coordinate mismatch and a missing value kind are separate refusals in the same function.
- **Limits** The quantity-mismatch and meaning-mismatch arms were not re-run.

### `contract.bridge.BridgedClaim.freshness` †

- **Scope** current, withdrawn with a matching snapshot, superseded, historically invalid, and offline
- **Control** superseded_by on the bridge is None. Offline applicability stays None. Withdrawal stays historically valid and currently false.
- **Assumptions** Supersession is not a withdrawal. The bridge must be derived again.

### `contract.bridge.BridgedDistributionClaim.freshness` †

- **Scope** freshness false/None, withdrawn, and superseded, read by ObservedEffect::from_freshness
- **Control** superseded_by is None and currently_applicable is false. Withdrawal is Withdrawn, not a silent still-valid.
- **Assumptions** The effect mapping is the independent reading of the flags.

### `contract.bridge.DrawsPlan.finish` †

- **Scope** one finite summary, the same summary with mean 30 and with variance 0, and refusals for zero draws, a NaN mean, and a negative variance
- **Control** The source evaluated status is not copied. Zero draws, a NaN mean, and a negative variance are refused. Mean 30 keeps the unknown domains and not_measured calibration of mean 3.
- **Assumptions** The source evaluated status is a premise of the draws source. Calibration is the envelope default.

### `contract.bridge.bridge_receipt` †

- **Scope** the receipt of the surrogate contract with and without a propagated variance
- **Control** Identification and support are omitted. accept_as_identified stays unavailable. Propagation retains propagated_variance and omits calibrated_uncertainty rather than uncertainty.
- **Assumptions** Assumptions stay unresolved names. The receipt does not discharge them.

### `contract.bridge.bridged_domains` †

- **Scope** bridged_domains compared with the surrogate derivation and with the source claim domains
- **Control** A source identified and evaluated domain is not copied, and the bridged calibration stays the default not_measured view.
- **Assumptions** The source evaluated and identified statuses stay on the source claim.

### `contract.bridge.derive_bridged_claim_propagating` †

- **Scope** the surrogate derivation, the shared-evidence derivation, the associational refusal, and a point admitted on the same contract
- **Control** An associational source is refused as not a point. A successful bridge does not copy the source identified or evaluated domain and is not calibrated.
- **Assumptions** Domains are bridged_domains. Calibration is the envelope default. Propagation here is None.

### `contract.bridge.obligation` †

- **Scope** the back-door assumption whose evidence is identification:backdoor-z
- **Control** The record id is bridge:backdoor, the status stays Declared, and is_unresolved stays true with the evidence attached.
- **Assumptions** Declared status blocks a stronger claim. Evidence is descriptive.

### `contract.bridge.source_obligations` †

- **Scope** a declared unconfoundedness record beside a supported overlap record, and a claim whose assumption slot is unavailable
- **Control** The supported overlap record is dropped. The unavailable slot is one unresolved bridge_source_assumptions_unavailable record, not an empty success.
- **Assumptions** Resolved records are filtered by is_unresolved. An unavailable slot is not an empty list.

### `contract.bridge.with_source_assumptions` †

- **Scope** the assumption:validation prefix plus the unconfoundedness and overlap source records, then the same list passed again
- **Control** overlap is not appended. A second call does not lengthen the list. assumption:validation stays.
- **Assumptions** The list only grows by source obligation ids that are not already present.

### `contract.claim.CalibrationView.default`

- **Scope** the default value compared field by field with literals, and used as the envelope constructor oracle
- **Control** record id, counts, nominal, observed, basis, and scope are absent, so the default cannot be read as a measurement.
- **Assumptions** There is one default. Secondary slots start empty.

### `contract.claim.ClaimEnvelope.new`

- **Scope** a point with identified, supported, and evaluated domains, and an associational claim with not_claimed identification
- **Control** Positive domains do not make the status calibrated. An associational claim stays not_claimed and not_measured, with empty attestation.
- **Assumptions** Calibration and attestation are filled only by a later projection. The constructor does not validate the scientific payload.

### `contract.claim.ClaimFreshness.of`

- **Scope** offline withdrawal, offline supersession, offline with neither, matching snapshot under withdrawal and under supersession, a matching snapshot that is not locally ready, and a different snapshot
- **Control** A matching snapshot does not override withdrawal or supersession. Offline without those facts leaves applicability unknown. Local unreadiness does not clear a matching snapshot.
- **Assumptions** Historical validity is always true at this constructor. Local readiness is copied, not inferred.

### `contract.claim.HandoffReceipt.lossless`

- **Scope** the four required names and the empty omission, unresolved, and unavailable lists
- **Control** Dropping domains from the retained list makes the receipt not equivalent.
- **Assumptions** Equivalence is the receipt predicate, not a second call to lossless.

### `contract.claim.HandoffReceipt.lossy_scalar`

- **Scope** the retained pair, the four omissions, and the two unavailable operations, then the chain with a lossless receipt
- **Control** equivalent_claim is false, and domains stay omitted after a lossless successor.
- **Assumptions** The receipt describes one claim id. Chain contiguity uses that id.

### `contract.claim.claim_compatibility` †

- **Scope** pool, compare, aggregate with other units, and contrast across replicate id, snapshot, bare kind, and alignment kind
- **Control** Pool returns unsupported_synthesis. Different units are unresolved. A different replicate id, snapshot, bare kind, or alignment kind is not a compatible contrast.
- **Assumptions** Alignment tokens are kind:id strings. Pool is unsupported regardless of alignment.

### `contract.claim.derived_departs_from_parents` †

- **Scope** slack and twice slack on identified mass 0.25, the same comparison after scale-by-3 renormalization, plus the existing refusal, slot, and domain cases
- **Control** A derived mass at parent plus two slacks is parents_not_retroactively_strengthened. An unnormalized doubled partition is identification_masses_invalid.
- **Assumptions** IDENTIFICATION_MONOTONE_SLACK is 1e-12. Partition validity is checked before the monotone comparison.

### `contract.claim.identification_strengthened` †

- **Scope** NaN child, NaN parent, an unnormalized partition, slack and two slacks at identified mass 0.25, the same comparison after scale-by-3 renormalization, status raise and lower, and a two-parent mass above the weaker parent
- **Control** Crossing the slack refuses. An unnormalized scale is identification_masses_invalid. Raising NotIdentified or PartiallyIdentified to nonparametric refuses. Lowering the status does not. A mass above the weaker of two parents refuses.
- **Assumptions** IDENTIFICATION_MONOTONE_SLACK is the contract slack. Masses are a unit partition. An unnormalized scale is a different partition.

### `contract.composition_graph.ClaimStanding.native_point` †

- **Scope** one native node revalidated against itself beside an undeclared node and an unsupported node
- **Control** The undeclared and unsupported nodes are withdrawn, so native support is not the default for an unstated node.
- **Assumptions** Revalidation class is the independent standing outcome.

### `contract.composition_graph.ClaimStanding.provider`

- **Scope** ExactRequestVerified with point-only calibration, Unverified with a held record, and both standings revalidated as a one-node graph
- **Control** Unverified trust is Withdrawn and the node is withdrawn for provider trust. Exact verification stays StillValid. The held record on the unverified standing does not change the trust.
- **Assumptions** of_provider maps Unverified to Withdrawn and every other stated level to Held. Revalidation withdraws Withdrawn trust.

### `contract.composition_graph.ClaimStanding.undeclared` †

- **Scope** the unstated node in the same graph as a native point
- **Control** The unstated node is withdrawn and is not still valid.
- **Assumptions** Unknown trust is not support.

### `contract.composition_graph.CompositionGraph.add_node` †

- **Scope** the malformed-graph cases and the declaration-order identity over 720 node orders
- **Control** Empty unsupported coordinates are EmptyUnsupported. A duplicate key is DuplicateNode.
- **Assumptions** Sort and dedup of assumptions, evidence, and unsupported coordinates is the admission rule.

### `contract.composition_graph.CompositionGraph.validate` †

- **Scope** inherited from a with no edge, inherited from a missing node, the same node after the calibration edge, and a point-only graph
- **Control** The missing edge is InheritedWithoutEdge for node c from a. An unknown source is UnknownNode. Adding the calibration edge makes validate succeed. A point-only graph validates.
- **Assumptions** validate checks the inheritance edge. It does not decide whether the upstream holds the record.

### `contract.composition_graph.CompositionNode.new` †

- **Scope** the native node standing compared with ClaimStanding::native_point after add_node
- **Control** An undeclared standing applied with with_standing is withdrawn on revalidation.
- **Assumptions** new does not take a standing argument, so it cannot start calibrated or provider-held.

### `contract.composition_graph.CompositionNode.with_standing` †

- **Scope** native, undeclared, and unsupported standings on three nodes
- **Control** Undeclared and unsupported nodes are withdrawn. The native node remains the only still-valid claim.
- **Assumptions** The standing value is the one the producer passed. Revalidation does not invent a better one.

### `contract.evidence_envelope.EvidenceBinding.validate` †

- **Scope** blank units on validate, and assert_canonical_set on three premise names through try_new
- **Control** Blank units return evidence_envelope.quantity and try_new fails. A repeated or reordered premise is not admitted by the canonical-set law.
- **Assumptions** validate also refuses a blank world, a blank time, noncanonical premises, and a blank support domain. The named test covers the quantity arm.
- **Limits** Identification status is not a field of this validate. The test name refers to a quantity that is not a well-formed coordinate.

### `contract.evidence_obligation.EvidenceObligation.from_unmet_factor` †

- **Scope** an empty catalog with do(X) on Y, the same catalog with no intervention on Z, and a need with an empty variable list
- **Control** An empty variable list is an error. ObservePopulation is not Intervene. The intervention obligation is not joint.
- **Assumptions** The kind is read from the catalog regimes and the need. A study does not discharge the obligation in this constructor.

### `contract.evidence_obligation.EvidenceObligation.from_unresolved_record` †

- **Scope** a declared check-not-run record, a supported graphical implication, and an id containing a separator
- **Control** The supported graphical implication is not an obligation. The separator id is Err, not None. The carried obligation is not satisfiable by a study.
- **Assumptions** A resolved record is not an obligation. A separator cannot name a slot.

### `contract.evidence_obligation.try_unresolved_assumption_obligations` †

- **Scope** one CheckNotRun record whose id contains the slot separator
- **Control** The call is Err, so the assumption does not disappear.
- **Assumptions** Refusal is the first such record. Resolved records are skipped.

### `contract.evidence_obligation.unrepresentable_assumption_obligation` †

- **Scope** the separator ids a|b and a|c
- **Control** The slot is not the raw id. The two records are not collapsed to one id. The obligation is not satisfiable by a study.
- **Assumptions** The slot and source are assumption_record_ plus the BLAKE3 hex of the record id.

### `contract.evidence_obligation.unresolved_assumption_obligations` †

- **Scope** a representable unresolved record, a resolved record, and two ids containing the slot separator
- **Control** try_unresolved refuses the separator record. The resolved record is not emitted.
- **Assumptions** The infallible form substitutes a digest-keyed obligation when the record id cannot name a slot.

### `contract.external_binding.check_column`

- **Scope** an undeclared column, a mixed supported/weak/missing column, supported values and the same values times 1000, an empty column, and a NaN
- **Control** A mixed column ending in missing evidence is not supported. Scaled values keep the label and change the claim digest. Empty and NaN are refused.
- **Assumptions** Severity order is the contract order. The value digest is not the standing. Support labels are not probability weights.

### `contract.interface.resolve_inherited_calibration` †

- **Scope** a measured interval chain, a mean-only inherited port on that measured upstream, and an inherited port whose quantity id differs
- **Control** A changed quantity stays NotMeasured while the upstream stays Measured. A mean-only inherited port produces one refusal and stays NotMeasured.
- **Assumptions** Inheritance follows the upstream output. A retained unresolved declaration is not Measured unless the port and the upstream match.

### `contract.ledger.EvidenceLedger.apply` †

- **Scope** a growing update applied directly, and a combine that replaces a pool applied directly
- **Control** The citation effective class is Recompute and require_valid fails. The replacement stays StillValid. Update, replace, and supersede keep their distinct refusals.
- **Assumptions** apply records the operation and the pending class. It does not leave the old citation Valid.

### `contract.ledger.EvidenceLedger.effective_class` †

- **Scope** the citation index and the replacement index after apply of the replacing combine
- **Control** The citation index is not StillValid. The replacement index is not Recompute.
- **Assumptions** The class is the pending reclassification. Stored Valid is not the class a caller may reuse.

### `contract.ledger.EvidenceLedger.effective_status` †

- **Scope** the same replacement-before-walk citation and its replacement
- **Control** The citation is not Valid. The replacement is not NeedsRecompute or Withdrawn.
- **Assumptions** Recompute becomes NeedsRecompute attributed to the head. StillValid stays the stored Valid status.

### `contract.ledger.EvidenceLedger.reclassify` †

- **Scope** the superseded model pool and the untouched three-source pool, classified again with the supersession operation id
- **Control** The model pool is not StillValid after the second reclassify. The untouched pool stays StillValid.
- **Assumptions** A result never returns to valid. Withdrawn and replaced are terminal.

### `contract.ledger.EvidenceLedger.require_valid` †

- **Scope** the three-source pool after its third source grows, and the citation of a two-source pool after that pool is replaced
- **Control** The stale pool returns RESULT_NOT_VALID. The replaced citation is not valid. The replacement itself stays valid.
- **Assumptions** Valid status plus StillValid class is the only acceptance.

### `contract.ledger.EvidenceLedger.source_loss_class`

- **Scope** the withdraw-s1 scenario: the s1-s2 pool, the three-source pool, and the s2-s3 pool
- **Control** The two-source pool is Withdrawn, not Recompute. The three-source pool is Recompute, not Withdrawn. The untouched pool is StillValid.
- **Assumptions** A pool needs two remaining members. A permanent loss of one member of two withdraws. One loss from three recomputes.

### `contract.ledger.EvidenceLedger.standing` †

- **Scope** the replacement-before-walk case and the update-makes-stale case
- **Control** Neither citation is StillValid.
- **Assumptions** An unknown result id is None, which require_valid treats as withdrawn.

### `contract.obligation.ObligationRecord.is_unresolved`

- **Scope** all six obligation kinds crossed with declared, supported, contradicted, and untestable
- **Control** Supported user assertion is resolved. CheckNotRun stays unresolved even when the assumption is supported. Contradicted blocks a graphical implication.
- **Assumptions** Untestable and a resolved kind do not by themselves block. A required-check id does not change the decision.

### `contract.propagation_chain.check_propagation_chain` †

- **Scope** ChainReading::Interval on the release chain, a pooling stage with an affine operator, and a forward reference
- **Control** The interval reading does not succeed without the measured record. The next attempt is MEASURE_COMPOSED_COVERAGE.
- **Assumptions** The expected codes are uncertainty_representation_insufficient, route_not_supported, and invalid_argument.
- **Limits** A spread reading that is allowed was not re-opened.

### `contract.provider_transport.AdmittedProviderSource.interface_contract` †

- **Scope** native metadata, attestation where exact verification is required, an undeclared verified port, and a verified port with declared trial evidence
- **Control** Native and unverified-for-the-requirement sources do not admit. Undeclared evidence does not connect. The connected calibration stays NotMeasured and the ledger declaration has no transport identity.
- **Assumptions** interface_contract never writes CalibrationStatus::Measured. Admission is the refusal gate. The port is the standing the connection keeps.

### `contract.reasoning.IdentificationSlot.identified_singleton`

- **Scope** IdentificationStatus::ALL, exact 0 or 1 masses, and try_new of the doubled masses
- **Control** IdentifiedUnderPriorRestrictions has identified mass 0. Doubling either singleton mass is refused as not a unit partition.
- **Assumptions** The singleton partition is exactly 0 and 1. Prior-restricted status cannot infer a point mass.

### `contract.reasoning.IdentificationSlot.try_new` †

- **Scope** exact quarters, half the tolerance inside, ten times the tolerance outside, a zero vector, a negative mass, and scale 2 before and after dividing by the sum
- **Control** Scale 2 without renormalization is identification_mass_not_partition. A sum ten tolerances high is refused. A negative mass is out of range.
- **Assumptions** The named tolerance is 1e-9. Weight basis and search_capped do not decide the partition.
- **Limits** The exact equality abs(sum-1) == tolerance was not pinned to a ulp, only the inside and outside of the named tolerance.

### `contract.revalidate.evaluate_calibration` †

- **Scope** empty holdings, the matching record, a different record, a coordinate mismatch, the matching record while blocked, and a point-only node
- **Control** An empty holding map is upstream_calibration_not_held. A different record is record_differs. A different coordinate is coordinate_mismatch. Blocking clears the held record without a withdrawal. A point-only node is not applicable and not withdrawn.
- **Assumptions** The holding map is the upstream record and coordinate. The contract names no extra tolerance.

### `contract.transform.TransformationReport.refused_on_handle`

- **Scope** a retarget report before and after refused_on_handle, in the crate-local test
- **Control** Identification stays Preserves and does not become Refused. Data stays Preserves.
- **Assumptions** Union adds Refused. It does not replace the layer.

### `contract.transform.intent_effects`

- **Scope** the sixteen TransformIntent variants in the crate-local test, including display, retarget, graph change, and AverageUnweightedClass
- **Control** ChangeGraph does not preserve identification. AverageUnweightedClass refuses identification, program, and results. Display does not invalidate identification.
- **Assumptions** The expected effects are the contract for each intent, not a second call used as an oracle.

### `contract.transport_revalidation.TransportScene.graph` †

- **Scope** a missing source, an inherited calibration from ghost, the base scene, the reversed claim and source lists, a changed source identity, and an unsupported target
- **Control** Both bad scenes return UnknownNode. Reversing claims and sources keeps the identity. A changed source identity changes it. An unsupported target stays unsupported on the graph node.
- **Assumptions** Node keys are claim: plus the claim key, and target_population for the target. Identity is the graph identity.

### `contract.world_point.CheckedWorldPoint.limitations` †

- **Scope** the difference contrast, the 0.25/0.75 weighting, and the same weights times two
- **Control** A zero coefficient is refused by the contrast constructor. The scaled point value is 8.5 while limitations stay the three owed strings.
- **Assumptions** Coefficients are not normalized. Scaling them changes the number and not the standing.

### `core.recalc.StageIdentities.effective`

- **Scope** Hand-built score identities for Supported, NotDeclared, and Incompatible, plus the existing law oracle that names exactly the pre-standing dependencies.
- **Control** Omitting the target edge, or adding it under a supported retarget, disagrees with the hand identity.
- **Assumptions** Declared stages in full_versions. Representation stays undeclared, so it is omitted as a standing input.
- **Limits** Higher-ordinal decision branches are not in this fixture.

### `design.composition_boundary.DecisionInput.with_support_floor`

- **Scope** All 25 pairs of the five support statuses, on a law whose unstated coordinates are set to the original status.
- **Control** A floor of Supported does not raise Extrapolative. A floor of MissingEvidence does not leave Supported in place.
- **Assumptions** Severity order is Supported < WeakOverlap < Extrapolative < OutsideEmpiricalSupport < MissingEvidence.

### `design.decision_adapters.adapt_graph_dependent_claims` †

- **Scope** Leaders are the unique argmax on each graph. The refusal names the claim that carried the probability.
- **Control** ClaimProbability::Genuine is refused with GraphClaimsCarryNoProbability. Weighted values stay absent.
- **Assumptions** No weights are attached. The structural spread of A is the set {5, 6} on the invariant fixture.

### `design.decision_adapters.adapt_point_claim` †

- **Scope** A beats B because 5 > 3. PointOnly yields a structurally robust choice of A. StructuralEnvelope yields insufficient claims.
- **Control** The envelope policy refuses the same point.
- **Assumptions** The claim is a single evaluated atom with supported status.

### `design.decision_adapters.adapt_weighted_graph_atoms` †

- **Scope** Hand products 0.6*5+0.4*1=3.4 and 0.6*3+0.4*2=2.6. The half-scale is 0.3*5+0.2*1=1.7 and 0.3*3+0.2*2=1.3, and the verdict is insufficient because the mass is not 1.
- **Control** The extrapolative atom is not reported supported. Halving the weights does not restore a unit-mass Bayes choice.
- **Assumptions** BayesOverStructures. Unidentified mass 0.2 in the first fixture is not renormalized.

### `design.decision_evidence.EvidenceLedger.withdraw` †

- **Scope** new() refuses 'exp-1+exp-2'. Composed ids of admitted experiments remain a '+' join of those ids.
- **Control** JointExperimentEvidence::new with an id containing '+' returns Invalid.
- **Assumptions** Callers that write the public evidence_id field after construction can still plant a '+'.
- **Limits** unsupported_parts still splits a composed id on '+'. The field is public, so the constructor is the admission gate.

### `design.decision_evidence.decision_interval_calibration_slot` †

- **Scope** The slot refuses when an assumption range is present or no sampling interval exists. The measured margin's slot status is not_measured.
- **Control** The assumed-cost slot is an error. The eight-unit design's slot is an error.
- **Assumptions** No attesting coverage record is loaded. Calibration does not withhold the interval.

### `design.decision_evidence.derive` †

- **Scope** Standing is Robust, AssumptionDependent, or Unresolved from the binding and whether the interval contains the threshold 0. The measured margin contrast is 3.2 from 2.2*(12-6) - 2.0*(11-6).
- **Control** Missing input has no contrast, sampling interval or assumption range. An unspecified exposure is refused.
- **Assumptions** No interference and the cluster design of the evidence fixture.

### `design.decision_evidence.reuse_receipt` †

- **Scope** Stage::ALL is Reused when both arguments are the same digest record. Horizon 9 invalidates every stage. A new evidence id reuses Premise and Adjustment and invalidates Estimate.
- **Control** A changed horizon reuses nothing. A changed evidence id does not reuse the estimate.
- **Assumptions** Stage digests are compared by equality of the recorded strings.

### `design.decision_robustness.AtomSupport.unassessed` †

- **Scope** AtomSupport::unassessed().status_of is MissingEvidence. status_of on Supported listed before Extrapolative, and the reverse listing, is Extrapolative.
- **Control** Supported listed before Extrapolative, and the reverse listing, both read Extrapolative.
- **Assumptions** No per-input row still returns the overall status, which unassessed sets to MissingEvidence.
- **Limits** The Bayes mass test named by the inventory was not re-run.

### `design.inverse_forward_source.ForwardOrigin.validate` †

- **Scope** validate() is ok for the native origin and for version 1 with support supported. The native-composition version with support supported is an error.
- **Control** Setting the cohort origin's version to the native-composition version fails validate. Raising the composed origin's support to supported fails validate.
- **Assumptions** FORWARD_ORIGIN_VERSION_NATIVE_COMPOSITION is not a supported label.

### `design.inverse_forward_source.composed_forward_source_accepting` †

- **Scope** Default policy expects TransportedNotAccepted. Accepting policy expects support extrapolative and the input mean 2.5. Native support is missing_evidence. Saying supported on the native-composition version is refused.
- **Control** The native composition's support is not supported. Inflating that label fails validate.
- **Assumptions** The mechanism receipt is a real transport. Version 1 may still say supported. The native-composition version may not.

### `design.obligation_adapters.assumption_obligations` †

- **Scope** assumption_obligations of the CheckNotRun positivity record has length 1. The empty list has length 0. The study with that record is none_certified. Without it, it is not.
- **Control** Removing the assumption record changes the outcome away from none_certified.
- **Assumptions** The candidate observes the back-door set {Z1, Z2}.

### `design.obligation_adapters.identification_failure_obligations` †

- **Scope** The association query expects INVALID_REQUEST from not_an_average_effect. The average-effect failure on the same graph returns obligations.
- **Control** The average-effect call succeeds. The association call does not return an empty obligation list.
- **Assumptions** Repair routes are defined for an average effect only.

### `design.obligation_adapters.not_an_average_effect` †

- **Scope** The message is the repair-route refusal. identification_failure_obligations returns Ok for the average effect and Err for the association.
- **Control** The average-effect obligations call succeeds.
- **Assumptions** The query kind is part of the refusal text.

### `design.repair_artifact.Rebuilt.rebuild` †

- **Scope** rebuild of a back-door artifact with one positivity record returns the same family id and the same unresolved obligations.
- **Control** The family stored with the positivity assumption does not rebuild to the obligation list of the family stored without it.
- **Assumptions** The candidate is a feasible sample increase. The graph is treatment, outcome and one confounder.

### `design.transported_bridge.TransportedSurrogateBridge.derive` †

- **Scope** The hand regression from trials (0, 0.1), (0.5, 0.5), (1, 0.9), (1.5, 1.5). The refusal names transportability_premise and the selection target.
- **Control** A selection arrow into survival is an error. A surrogate value of 9 is an error.
- **Assumptions** Slope 0.92 and intercept 0.06 are the ordinary regression of those four pairs.

### `estimate.dose_grid_functional.build_report` †

- **Scope** Worst-of three labels, empty points, label_points outside and weak, scaled sampling weights, a threshold above the ESS, a NaN dose, and a NaN sampling weight.
- **Control** A NaN dose labelled supported, or a scaled weight changing the label, fails the test.
- **Assumptions** Kish ESS is scale-free in exact arithmetic. The check compares labels, not ESS bits, because a scale of 7 moved the ESS by one ulp.

### `estimate.frontdoor_derivative.front_door_support` †

- **Scope** Interior point, exterior point, both endpoints, a NaN point, an observed average on a finite range, an observed average on an empty range, a point on an empty range, and a uniform average.
- **Control** An observed average on an empty range labelled supported fails the test.
- **Assumptions** The range comparison is inclusive. Non-finite bounds are not an observed range.

### `estimate.response.bayesian_response_support` †

- **Scope** Interior, both endpoints, outside, weak overlap, a doubled dose and bandwidth, joint inside and outside, stochastic, a shifted scalar, empty points, a NaN coordinate, and a NaN beside an interior point.
- **Control** A NaN coordinate labelled supported, or a joint interior point left supported, fails the test.
- **Assumptions** The effective-sample comparison is strict less-than, with no extra epsilon. Kish effective sample size of four positive weights is at most 4.

### `estimate.response.support_report` †

- **Scope** Outside, weak overlap, a density floor, supported interior, endpoints, the supplied ESS threshold and a positive scale of it, NaN coordinate, NaN ESS, empty points, and a length mismatch.
- **Control** A NaN coordinate or an empty request labelled supported fails the test.
- **Assumptions** The threshold comparison is strict less-than. No new epsilon.

### `estimate.response.weaken_to_extrapolative` †

- **Scope** Weak overlap with a supported coordinate, an outside coordinate, a scalar report with no per-grid labels, and missing evidence beside extrapolative.
- **Control** Raising missing evidence or outside support to extrapolative fails the test.
- **Assumptions** per_grid false publishes no point labels.
- **Limits** bayesian_response_support's kernel path is a separate site.

### `estimate.temporal_support.summarize_surface_support` †

- **Scope** Empty, all supported, mixed supported and outside, all outside, all extrapolative, extrapolative beside outside, and a NaN dose against two finite horizon ranges.
- **Control** A mixed surface labelled supported, or a NaN dose labelled supported, fails the test.
- **Assumptions** Cell labels are the documented three-way split. The summary does not rewrite a cell.

### `facade.attached_decision.ParentDecisionProgram.decision` †

- **Scope** One frequentist preference parent. Supported with empty missing evidence, NotApplicable, and NotSupported with preference_decision.exact.truth.
- **Control** The supported child stays supported while the planted NotSupported decision stays NotSupported and keeps its missing evidence. NotApplicable stays NotApplicable.
- **Assumptions** deciding plants the decision the gate reads. The run used --features development.

### `facade.builder.classify_support` †

- **Scope** AverageEffect on matrix class Dag with no estimator, the same query with BayesianGcomp, a pulse on Dag, and AverageEffect on a class the matrix does not name. Inspection is on, so missing evidence does not change the status.
- **Control** BayesianGcomp or the static pulse reported Supported, or an unknown class given a status, fails the test.
- **Assumptions** The route estimator of the frequentist Dag average-effect cell is supported. BayesianGcomp is not on that row. PulseEffect on Dag is not applicable.

### `facade.compile_preference.design.DesignSource.refit_law` †

- **Scope** refit_law on a compiled static-regime design: finite rows, a scaled finite row, a NaN arm, infinity, a failed slot, and a one-value row. The refit_support mask checks remain.
- **Control** Calibration stays NotMeasured and trust stays Unverified. A non-finite draw, a ragged row, and a failed refit do not produce a law. A positive scale of finite estimates keeps both arms supported.
- **Assumptions** A distribution artifact admits only finite draws, so a non-finite refit is a refusal rather than a partially supported law.

### `facade.compile_preference.design.refit_support` †

- **Scope** Finite rows, a positive scale, signed zero, NaN and a second NaN payload, infinity, an empty buffer, a short row, a ragged remainder, and width zero.
- **Control** A non-finite value clears only its arm. A buffer whose length is not a multiple of the width states no support, instead of treating a missing chunk as support.
- **Assumptions** Failed refits are still refused before this mask is built. Scale here means magnitude of a finite estimate, not a probability threshold.
- **Limits** This test isolates the mask. The separate refit_law test checks the compiled fit.

### `facade.composition_verification.CompositionVerification.verify` †

- **Scope** Same-snapshot held and point graphs. A target change. A re-measured record. An inherited record from a point upstream. Undeclared provider trust along a data edge. An unsupported population whose held record a child tries to inherit.
- **Control** A decision that took the law's lost or replaced record, an inherited record reported held, or an unsupported child left inherited, fails the selectors.
- **Assumptions** A first comparison of a graph with itself is not stale. Calibration loss alone does not refuse the point. Trust and support withdrawals do.

### `facade.composition_verification.invalidation_effects`

- **Scope** Empty log. Query 7 modified and added while query 8 is unbound. An all-results removal followed by a modification. Three versions trimmed to one, read before the trim and at pruned_through.
- **Control** An unbound query reported recomputed, a withdrawal lowered by a later modification, or a trimmed gap reported as still valid, fails the selector.
- **Assumptions** Removed is the only change kind that withdraws. An all-results entry hits every binding. The readable boundary is the log's pruned_through.

### `facade.composition_verification.registry_resolved_calibration` †

- **Scope** Invented held, inherited, a named registry id, point-only, and required. Plain verify keeps a declared held record. Registry resolution reports required with no_record, and the decision and fit stay not applicable.
- **Control** A point mapped to required, or a held declaration left held after registry resolution, fails the selector.
- **Assumptions** The shipped attesting set is empty, so a named record id does not attest. Resolution does not replay a publication unit.

### `facade.contract.CausalContract.preview_transform` †

- **Scope** AverageUnweightedClass and CompatibleDataReplace on the prepared front-door contract. The identity test also refuses AverageUnweightedClass on a CPDAG study through the prepared-study wrapper.
- **Control** A compatible replace that still carries transform.unweighted_class_prior fails the test.
- **Assumptions** The counted call is CausalContract::preview_transform. An unresolved obligation has id transform.unweighted_class_prior.

### `facade.contract.PreparedStudy.apply_refresh` †

- **Scope** CompatibleDataReplace is applied and returns a finite effect. ChangeGraph on the same handle is refused with PREVIEW_NOT_BOUND.
- **Control** A ChangeGraph preview that refreshed the data would fail the test.
- **Assumptions** The preview must still bind the handle. A refused refresh leaves that handle usable for the bound preview.

### `facade.contract.association_reasoning` †

- **Scope** A prepared view that is nonparametrically identified with empirical support, once with no standard error and once with a standard error of 0.2.
- **Control** A result that kept NonparametricallyIdentified, or that restored identification because a standard error was present, fails the test.
- **Assumptions** The identification reason is IDENTIFICATION_NOT_CLAIMED. Empirical support is cleared only when the support slot is available.

### `facade.contract.bind_graphless_reasoning` †

- **Scope** The front-door estimate, the same estimate with support planted NotSupported, a history-match payload on a graphless unit at Supported and at NotSupported, and a history-match payload stamped supported on a capability unit.
- **Control** A capability unit reported as a graphless coordinate, or NotSupported given a coordinate, fails the test. The capability stamp returns an error and leaves the contract status unchanged.
- **Assumptions** The coordinate is graphless:family/design/method/inference_claim and is written only when support_status() is Supported.

### `facade.contract.evidence_needs.derive`

- **Scope** The T→W→Y graph with T↔Y and W↔Y yields collect_panel, find_instrument, both common causes, and experiments on t and w. Nonparametric, partial, and graph-dependent statuses, a missing product, a temporal query, and the same not-identified result on a CPDAG are empty.
- **Control** Needs from an identified product, or from the CPDAG, would mean a failed status or an unreadable class was promoted.
- **Assumptions** The study is built on a compatible DAG and the graph derive reads is then the ADMG or the CPDAG. Names are t, w, y.
- **Limits** The adapter's internal obligation text is the existing hand list for this graph. Derive is what is called.

### `facade.contract.operation_report` †

- **Scope** The prepared front-door contract, the same contract with support set to NotSupported, and a supported cell carrying one unresolved FailedCheck.
- **Control** NotSupported reported as Supported, or a failed check left Executable, fails the test.
- **Assumptions** Export uses the matrix applicability. A FailedCheck is unresolved while its status is Declared.

### `facade.contract.preview_obligation` †

- **Scope** CheckNotRun for a population or query change, and FailedCheck for a failed check.
- **Control** A FailedCheck whose status is Supported fails the test.
- **Assumptions** The constructor always stores AssumptionStatus::Declared. The kind argument is copied through.

### `facade.contract.reports_calibrated_effect_interval` †

- **Scope** Three open families against ResultPayload::HistoryMatch with finite interval endpoints, plus an empty coverage table that stays not measured.
- **Control** Returning true for HistoryMatch, or false for Scalar, fails the test.
- **Assumptions** HistoryMatchEstimate is a closed family even when its own interval fields are filled.
- **Limits** The other closed and open families are not instantiated in this selector.

### `facade.contract.requires_composite_producer` †

- **Scope** Three versioned spellings, Frequentist, Bayesian, empty, a truncated prefix, an embedded name, a leading space, and the bare composite name.
- **Control** A leading character or a missing composite suffix that still returned true fails the selector.
- **Assumptions** The match is an ASCII case-insensitive prefix, not a substring.
- **Limits** StudyResult.calibration_bases_with is still outside this selector.

### `facade.contract.reuse.bind_reuse` †

- **Scope** The front-door estimate with no row weights, then the same estimate with weights 1 and 2 under digest byte 9 and again under digest byte 8.
- **Control** A result with no row weights that received a target-weights digest, or the two planted digests comparing equal, fails the test.
- **Assumptions** bind_reuse copies the binding's target_weights digest and the weight values. It does not derive a digest from the absence of weights.

### `facade.contract.slot_from_envelope` †

- **Scope** Equal identified and unidentified mass at 0.5 and at 2. NotIdentified supplied over a fully identified envelope. A mutated negative unidentified weight. The existing empty and capped selectors.
- **Control** A negative mass reported as full scope, or identified mass raising NotIdentified, fails the new test.
- **Assumptions** The decision total > 0 uses no new epsilon. Capped weight stays incomplete search.
- **Limits** identification_slot_from_result remains outside this helper's selectors.

### `facade.decision_claims.cpdag_claims` †

- **Scope** An empty report, a completion list that does not match the scenario report, Bayes over a two-completion remainder, and maximin on that same remainder.
- **Control** The maximin remainder reported as Point or WeightedGraphPosterior, or Bayes accepting the counts, fails the test.
- **Assumptions** prepare_cpdag_claims is the registered item. Bayes without declared weights is ProbabilitiesNotDeclared with completion_counts true.

### `facade.events.question.bridged` †

- **Scope** The identity-map bridge on a declared structure. Obligations include the structural kernel and the stand-in for unavailable source assumptions.
- **Control** A bridged domain of Identified or Supported, or a resolved kernel obligation, fails the selector.
- **Assumptions** The expected domains are the refusal of Identified and Supported, not a second call.
- **Limits** The bridged numeric value uses a 1e-12 comparison that is not a standing tolerance.

### `facade.events.question.parameter_bridge` †

- **Scope** Identity map, affine intercept 1 slope 2, and the partial map with only an intercept.
- **Control** Accepting a one-sided affine map, or dropping the premise, fails the selector.
- **Assumptions** Evidence on the premise stays empty.

### `facade.events.question.point_claim` †

- **Scope** One observational quantity at value 0.4. The unavailable reason is the consumer spelling IDENTIFICATION_NOT_CLAIMED.
- **Control** An identified or supported domain on this source fails the selector.
- **Assumptions** The claim is built by point_claim, not by copying a status out of the same call.
- **Limits** The value is not varied.

### `facade.fallback.failure_capability_parts` †

- **Scope** Variables t, y observed and u not. One back-door obligation measures u and is CheckNotRun / Declared. A joint law of only t and y has no measure action and is still CheckNotRun. An assumption in the same call is Uncheckable / Untestable. Two back-door obligations produce one neighbor and one action.
- **Control** A measure action for t or y, an assumption marked Supported or CheckNotRun, or two neighbors for one family, would fail.
- **Assumptions** Obligation ids and proof steps validate. An assumption obligation is not satisfiable by a study.

### `facade.fitted_dependent_measurement.nominal_interval_with_calibration` †

- **Scope** Alpha 1 at 200 rows and level 0.95. Level 0.5. Unknown, empty, unit, and NaN levels. A report from alpha 2. Alpha 2's own interval. Counts doubled to 400 rows.
- **Control** A calibrated annotation on the unmeasured coordinate, or a doubled count table borrowing the 300-to-1,200-row record, fails the test.
- **Assumptions** The fixture's coordinate is not an owned current record. Unidentified mass is fixed at 0, so the mass tolerance is not the bound this route crosses.

### `facade.flagship_mixed.claim_node`

- **Scope** Claim, bridge, and decision nodes at ordinary, zero, negative, and non-finite bits. The same key and bits retained. A changed value and a different key. The live withdrawal of the cluster trial.
- **Control** A larger value, a decision role, or a withdrawn source that produced a held record or held trust fails the selectors.
- **Assumptions** A native point is supported coordinates, trust not applicable, and point-only calibration. Supported means the node is not outside support.
- **Limits** The node kind is not part of the content identity. A kind change is a withdrawal when two snapshots are compared, which this constructor does not itself classify.

### `facade.flagship_mixed.source_claim` †

- **Scope** source_claim at 0.5, at 2.0, and at NaN, beside the withdrawn workflow's refusal to authorize the old decision.
- **Control** A scaled or non-finite value that became identified or supported would fail the test.
- **Assumptions** The envelope slots are unavailable. A finite value and a non-finite value are both stored and neither fills a domain.

### `facade.inverse_outcome.classify_action`

- **Scope** The line 1+2a. Dose 2 outside support, dose 1.5 missing evidence, dose 1 extrapolative, a NaN mean, and the same line scaled by 4 against threshold 12.
- **Control** An outside-support dose labelled feasible, a NaN mean labelled feasible, or the scaled miss labelled feasible, fails the test.
- **Assumptions** The tolerance is the test's 1e-12. A common positive scale of the estimate and the threshold preserves the meet and the miss.

### `facade.joint_law_composed_basis.resolve`

- **Scope** The same bases as the slot check: shipped coordinate at two row counts, unidentified mass 0 and 1, and interval method none.
- **Control** A calibrated resolution, or a mass of 1 changing the resolution, fails the test.
- **Assumptions** No owner means no record id, so the calibrated and not-attesting branches are not reached.

### `facade.joint_law_composed_basis.slot`

- **Scope** The shipped aligned-joint-law horizon coordinate at 80 and at 100,000 rows. Unidentified mass 0 and 1. Interval method none.
- **Control** A calibrated slot, or a record id, on the shipped coordinate fails the test.
- **Assumptions** slot has no publication owner, so it does not read shipped records. Mass 0 and mass 1 are compared exactly.

### `facade.learned_continuous.bootstrap_interval` †

- **Scope** Independent samples, 80 trial and 60 target rows, two replicates at level 0.95. The same rows with one replicate.
- **Control** A calibrated slot on this run, or a one-replicate interval, fails the test.
- **Assumptions** The publisher's unit has no current owned record for this construction. The percentile records begin at 250 rows and are not consulted.

### `facade.learned_continuous.bootstrap_interval_slot` †

- **Scope** assert_slot_is_set_only_by_records covers calibrated, outside the measured rows, below nominal, and unowned records. The selector also passes reported false.
- **Control** A slot calibrated with no interval, or calibrated by a record the owner does not hold, fails the helper.
- **Assumptions** The basis key is the route, percentile bootstrap, and point identification.

### `facade.multi_level_treatment.published_interval`

- **Scope** Calibrated slot with and without an interval, an unmeasured slot with an interval, NaN bounds, and an inverted pair.
- **Control** A NaN interval left calibrated fails the test.
- **Assumptions** The not-measured reason remains no_positive_standard_error for every withheld interval.

### `facade.native_claims.NativeResponseClaim.decision_source` †

- **Scope** Both coordinates supported, means 3 and 5. Weak overlap with extrapolative retained. Joint draws still answer a mean requirement as a mean. One outside-support coordinate withheld so the mean is 3. Both unusable coordinates refused. A quantile and an identified-set requirement refused.
- **Control** Keeping the outside-support mean 5, or answering a quantile from means alone, would fail. Relabeling the withheld coordinate Supported would fail.
- **Assumptions** The claim was built by from_response. Withholding starts strictly above Extrapolative.
- **Limits** A joint-draw requirement on a mixed-support claim is outside this fixture. The mean path is the one that drops the coordinate.

### `facade.native_claims.NativeResponseClaim.from_response` †

- **Scope** Supported means 3 and 5. Credible draws of both coordinates. A confidence band and a one-column draw. Summary OutsideEmpiricalSupport beside one Supported coordinate. A MissingEvidence label hidden as OutsideEmpiricalSupport. A partially identified estimate.
- **Control** Hiding MissingEvidence behind another summary, or accepting a partial identification, would build a claim. A supported coordinate that set the summary to Supported would pass the mixed-label check.
- **Assumptions** The program, schema, and dose grid match. Trust is native because the claim is built in process.
- **Limits** Grid mismatch, unit conflict, and a missing label are covered by the existing refusal tests and were not repeated here.

### `facade.observational_policy.cross_fitted_value_candidate` †

- **Scope** A graph-checked cross-fit plan. The same plan asked for a held-out candidate. An information set equal to the whole adjustment set.
- **Control** A calibrated Wald slot, or a held-out candidate accepted on a cross-fit plan, fails the test.
- **Assumptions** The shipped cross-fit record is the subsampling construction. Unidentified mass on this basis is 0.

### `facade.observational_policy.held_out_value_candidate` †

- **Scope** A graph-checked held-out plan with known row assignment. The same plan asked for a cross-fit candidate. An information set equal to the whole adjustment set.
- **Control** A calibrated slot, or a candidate accepted when the information set is not strict, fails the test.
- **Assumptions** Unidentified mass on the basis is 0. The calibration key does not include the propensity values.

### `facade.recalc_composite.CompositeSession.execute` †

- **Scope** Two providers: first receipt has 2 external invocations and 1 decision, verdict uniquely optimal treat. The repeat totals 0. Changing provider 0 recomputes one invocation, leaves provider 1 reused, and builds no factors. A further change whose callback fails leaves that decision and the native receipt in place. Repeating the published request totals 0. A duplicated branch calls no provider.
- **Control** A failed callback that replaced the verdict, a repeat that counted work, or the untouched provider recomputed, would fail.
- **Assumptions** The native response is already executed. The decision contract is the fixture's affine mean contract. Support policy is require-all.

### `facade.recalc_receipt.ReceiptRecorder.finish` †

- **Scope** Same identities with zero work. An identification whose own digest changed, counted once, plus a decision count that is not on the plan. A law summary without a reweight. That summary composed with a reweight. An off-grid treatment grid that blocks the score artifact.
- **Control** Work on a reused identification, a recomputed identification with no count, a summary plus a reweight, or a fold fit on the blocked score artifact would be accepted.
- **Assumptions** Plans use RemovalFirst, in process, on grid except the off-grid case. The identification plan does not include the downstream score and law.
- **Limits** The fold-fit score route and a provider-request counter are outside this plan.

### `facade.response_path.cell_aipw_response`

- **Scope** Not identified, graph dependent, partial, prior, parametric, and nonparametric, each supplied on the same query.
- **Control** Raising not-identified or graph-dependent to a status that carries identified mass fails the test.
- **Assumptions** carries_identified_mass is the contract predicate. The scalar payload stays a point value. The standing claim is identification_status.

### `facade.response_path.cell_arm_support` †

- **Scope** Arm 0b101 of three treatments is (1, 0, 1). Arm 0b10 of two treatments is (0, 1).
- **Control** A summary milder than the label, or another arm's coordinates, fails the selector.
- **Assumptions** The label is Supported because the arm was already refused upstream when it was not an observed cell.
- **Limits** The function cannot refuse. Cell_aipw does that before this label is built.

### `facade.scientific_bridge.consume_scientific_bridge_artifact` †

- **Scope** An identified and supported source at 0.8, hand value 0.796. The same bridge from an unknown source. Empty bytes. A flipped byte. A retained identity that does not match.
- **Control** A replayed source that stayed identified or supported, a bridged claim that stayed evaluated, or an empty artifact that was accepted, fails the selector.
- **Assumptions** The artifact stores the evaluated word and does not store identification or support. The bridge value is 0.06 + 0.92 * 0.8.

### `facade.scientific_bridge_measurement.derive_measurement_bridge_expecting_in` †

- **Scope** 520/1000 and 1040/2000 at the closed-form prevalence. A second call retains the claim id. Wrong retained identity, model, transport, bytes, variable, and population.
- **Control** A larger sample reported supported or calibrated, or a bridged claim that kept the source's evaluated domain, fails the selector.
- **Assumptions** The corrected rate (events/total + 0.8 - 1) / (0.9 + 0.8 - 1) is the value oracle. Sample size does not cross a coverage threshold in this function.
- **Limits** The population mismatch is a string refusal, matched by its text, not a reason code.

### `facade.structure_members.identify_cyclic_member` †

- **Scope** Two-node directed cycle, lagged, is Identified. The same cycle plus a bidirected edge is NotIdentified under lags, and its equilibrium reading is not Identified. The three-node graph with treatment outside the cycle is Identified at equilibrium and Undecided at id work limit 0.
- **Control** Keeping the latent pair Identified under lags, or reporting the zero-budget run as Identified, would fail.
- **Assumptions** ioSCM and SCC-product density. The step cap is the context's identification work limit. Zero steps exhausts the budget.
- **Limits** The latent pair's equilibrium status is checked as not Identified, not pinned to NotIdentified versus Undecided.

### `facade.structure_members.identify_member` †

- **Scope** Forward edge and empty two-node DAG are NonparametricallyIdentified. A parent of the outcome that is not a parent of the treatment stays identified. The bow is NotIdentified with no identification. A cyclic member is an error. Weights 5, 3, 2 and 20, 12, 8 give identified weight 0.8 and mixture 0.625, bit for bit.
- **Control** Marking the bow identified, or letting the scale change the mixture bits, would fail. A cyclic member returned as Identified would fail.
- **Assumptions** General identification on the member's own labels. Weights are positive and finite.
- **Limits** A search-capped static identification is not constructed, so Undecided is not observed on identify_member.

### `facade.support.unit.decide` †

- **Scope** The unlisted-unit and unknown-graphless selectors write NotSupported from the missing id, not from a second call used as the only oracle.
- **Control** An unlisted unit reported supported, or a missing graphless row reported supported, fails the selectors.
- **Assumptions** Development builds can support a unit that still lists release evidence. The matrix selector also compares with classify.
- **Limits** The matrix selector's expected status is classify's return.

### `facade.support.unit.program_gate` †

- **Scope** propagation_chain.bundle_recomputation and the unit no.such.unit.
- **Control** An unlisted unit omitted from the missing list, or a supported current unit invoking the gate, fails the test.
- **Assumptions** A development build records a release refusal and still runs the route. Record gaps are measurement or surface-record strings.
- **Limits** The callback returns Ok, so the release error value is still checked by require_program_unscoped in the same test.

### `facade.transport_grid.TransportGridPoint.support_status`

- **Scope** The exact fixture and the sampled fixture each have one supplied coordinate and one unbound coordinate. Kinds support_failure, zero_ratio_denominator, and empty are outside support. The pair of statuses stays MissingEvidence then Supported.
- **Control** Reading the unbound coordinate as Supported, or a support failure as MissingEvidence, would fail. A summary that called both coordinates executable would fail.
- **Assumptions** The fixture supplies a law only at the second assignment. Population positivity is the summary's stated assumption.
- **Limits** Reload of an old undifferentiated summary string was not re-run. The existing load test still covers it.

### `facade.transport_revalidation.provenance_trust` †

- **Scope** Policy and cohort with no provider, declared verified, declared unverified, declared with no level, and policy with a provider level.
- **Control** A provider level on a library route is an invalid_argument refusal, not held trust.
- **Assumptions** TrustStanding::of_provider maps verified to held and unverified to withdrawn.
- **Limits** Other library routes are the same arm as policy and cohort.

### `facade.transport_revalidation.revalidate` †

- **Scope** First observation and an unchanged scene are still valid with retained authority. One source's evidence change recomputes that claim and the decision and leaves the other source still valid with retained authority. A record held at the scene target stays held for its owner and not applicable for the sibling and the decision. A verified provider trust on a claim stays off the decision. An unsupported target withdraws the transported claim. A record naming an earlier target is lost. Export and consume replay the withdrawn class and the lost calibration.
- **Control** A sibling or decision acquiring the owner's held record or held trust, a withdrawn calibration replaying as held, or an unsupported target staying still valid would fail.
- **Assumptions** Scenes built by TransportSceneBuilder from declared responses. Empty observed-effect maps. No probability mass or scale factor in this classification.

### `facade.transport_revalidation.transported_claim_node` †

- **Scope** Node standing equals transported_claim_standing for a verified extrapolative point, a library route, an undeclared provider, and missing evidence. Identity changes with the value and the coordinate does not. Outside support withdraws that node and leaves an extrapolative sibling still valid. A held record at another coordinate is lost. One at the response coordinate is held. A point-only node beside a held sibling stays not applicable after export and consume.
- **Control** A node whose standing differed from the response, a point-only node that became held beside a sibling, or a restored classification that revived a lost record would fail.
- **Assumptions** Same response fixtures as transported_claim_standing. The node key is the caller key, not the scene graph prefix.

### `facade.transport_revalidation.transported_claim_standing` †

- **Scope** Declared route with exact-request verified, externally attested is not required. Unverified, and no provider. Library route with and without a provider level. Extrapolative, outside empirical support, and missing evidence, including two coordinates sorted by name. Supported and weak-overlap labels refused at construction. A changed point retains support, trust, and point-only calibration. A held record at the response coordinate stays held, a record at another coordinate is lost, and a point-only node beside a held sibling stays not applicable through export and consume.
- **Control** Dropping a coordinate, leaving coordinates unsorted, mapping unverified trust to held, accepting a supported label, or letting a sibling record or a mismatched coordinate become a held calibration would fail.
- **Assumptions** Valid transported responses only. A library route's transport identity is a 64-digit hex digest. Support stronger than extrapolative never becomes a response.

### `facade.transported_measurement.claim_standing` †

- **Scope** A model established for the target is supported, trust not applicable, and point-only. A different prevalence retains that standing while the point changes. A carried binary model has the same standing and its node states support_label:extrapolative, which a native node does not. interval(0.95) leaves the standing unchanged. Missing invariance is refused before a standing exists. An attested external posterior at its own population is held trust and point-only. Carrying that posterior, omitting the provider, and stamping native trust are refused. A sibling held record stays on the sibling. Receipt verification matches the identity and a wrong identity is refused.
- **Control** A carried node without the extrapolative premise, an interval or a sibling record turning the standing into a held or required calibration, or a native trust stamp or a carried posterior producing a standing would fail.
- **Assumptions** Binary misclassification fixtures and one attested external latent posterior of 40 units and 20 draws. The posterior's coefficient is not the oracle. The standing is.
- **Limits** The undeclared-trust arm is not reached on a value: prepare refuses an external posterior with no provider before an estimate exists, and that refusal is the check.

### `facade.transported_mechanism.claim_standing`

- **Scope** A carried outcome and a fully refitted outcome both have trust not applicable, point-only calibration, and the supported facet of an extrapolative label. The node standing equals claim_standing and states support_label:extrapolative. The contrast interval's calibration status is not_measured with no record id, and the standing is unchanged. Identity changes when the outcome is refitted and the standing does not. A selection arrow into a mechanism with no target fit is refused with population_selection_arrow_into_mechanism. verify_mechanism_transport restores the same standing. A wrong identity is refused. A sibling held record is not acquired.
- **Control** A refit or a not_measured interval becoming a held or required calibration, a node missing the extrapolative premise, or a selection arrow with no target fit returning a standing would fail.
- **Assumptions** Linear-Gaussian X to Y with independent-by-design dependence and reported diagonal parameter covariances. No provider participates.

### `facade.typed_transported_mechanism.claim_standing` †

- **Scope** A shifted Gaussian with a target refit calls claim_standing. Expected standing is a native point when the publication is live and structural.typed_mechanism_transport is supported in this build, and unsupported on that unit otherwise. Trust is not applicable and calibration is point-only. The node copies that standing and states support_label:extrapolative. A sibling with held trust and a held record leaves this node's calibration not applicable. verify_typed_transport is the non-live standing, so a live supported claim becomes unsupported on replay. A changed target shift keeps the live standing class and changes identity. A shift with no target fit is refused with shifted_without_target_evidence.
- **Control** Replay keeping a live supported standing, a missing target fit returning a composition, or the node taking the sibling's held trust or record would fail.
- **Assumptions** One intercept-only Gaussian, 48 rows, independent-by-design dependence. The support cell is this build's decision, read before claim_standing.
- **Limits** Live support follows this build's support cell. The test does not force the release and development decisions in one process.

### `facade.typed_transported_mechanism.typed_transport_standing` †

- **Scope** typed_transport_standing(true) and typed_transport_standing(false), compared with the receipt labels and the support cell.
- **Control** A restored publication left Supported, or a live publication disagreeing with the receipt labels, fails the test.
- **Assumptions** The independent standing is native point, withdrawn when the publication is not live or the unit is not supported.

### `identify.envelope.IdentificationEnvelope.from_cases`

- **Scope** Each single status at positive mass. A nonparametric case beside a parametric case. Scale 1 and 4 of a half-unidentified mixture. Empty input. A negative unidentified weight. A solely negative weight.
- **Control** Promoting a mixed parametric envelope to nonparametric, or treating a negative weight as identified mass, fails the new test.
- **Assumptions** Weights are finite. Zero weight is unchanged from the previous accounting.
- **Limits** Invariant conflicts of general-id functionals stay in the existing envelope tests.

### `identify.result.IdentificationResult.identified`

- **Scope** The restrict_claim selector now calls all three constructors on the same binary effect query.
- **Control** A parametric constructor reporting nonparametric fails the selector.
- **Assumptions** Empty estimands on the parametric constructor still report the parametric status. That constructor does not look at estimand count.
- **Limits** identified with an empty estimand list still reports nonparametric. That was not changed.

### `identify.result.IdentificationResult.restrict_claim`

- **Scope** Nonparametric, parametric, prior, partial, graph-dependent, and not-identified statuses, plus one estimand claim and a second distinct premise.
- **Control** Raising a prior or not-identified status, or dropping the second premise, fails the test.
- **Assumptions** The restriction is an AssumptionRecord the caller supplies.

### `identify.tiered.identify_tiered_unknown` †

- **Scope** Four variables with peer and treatment in one unknown tier, the average effect of t on y, and the same query with peer as an effect modifier.
- **Control** A nonparametric status, a collapsed single estimand, or a same-tier modifier left graph-dependent, fails the test.
- **Assumptions** identify_tiered dispatches Unknown to identify_tiered_unknown. The counted call is identify_tiered_unknown.
- **Limits** CoDetermined closure is a different function.

### `io.bridge_interval.construct_bridged_claim_interval` †

- **Scope** Affine slope 0.92 on source 0.8, standard errors 0.05 and 0.10 at level 0.95, and refusals for a missing error, -0.05, NaN, infinity, level 1.5, and a NaN level.
- **Control** A calibrated slot, or a doubled error that leaves the mapped standard error unchanged, fails the test.
- **Assumptions** The mapped standard error of a declared affine map is the absolute slope times the source standard error. Construction records not_measured with reason not_resolved.

### `io.measured_inference.slot_for` †

- **Scope** slot_for with no records at 500 rows and mass 0. The same basis against one covering record at mass 0, row count 1200, mass 1, NaN, and infinity.
- **Control** An outside row count or a NaN mass labelled calibrated fails the test.
- **Assumptions** With test records, slot_for reads calibration_slot_in. The unidentified-mass comparison uses the existing 1e-9 tolerance and treats a non-finite mass as above the record.

### `io_core.bridge_artifact.source_from_wire`

- **Scope** Stored words unknown, evaluated, not_claimed, contradicted, supported, and identified, an unknown spelling, and a NaN value.
- **Control** Identified or supported domains on the restored source, or an unknown spelling accepted, fails the test.
- **Assumptions** The wire has no identification or support field. Those domains are Unknown. An unknown spelling is refused.

### `io_core.bridge_artifact.source_summary_replays` †

- **Scope** The rebuilt source of a sealed bridge of draws, the same wire with evaluated replaced by evaluated, identified, and one flipped value bit.
- **Control** identified or a changed value bit replaying, or the consumer envelope Evaluated, fails the test.
- **Assumptions** The legacy match is only the evaluated spelling. The consumer envelope stays unknown.

### `io_core.calibration.calibration_slot` †

- **Scope** calibration_slot on the fixture basis, calibration_slot_with on a fresh attesting record, a stale record, mass 1, NaN, infinity, and negative infinity.
- **Control** A non-attesting record or a NaN mass labelled calibrated fails the test.
- **Assumptions** calibration_slot passes an empty record list, so it stops at construction not measured. The mass gate is calibration_slot_with, which the registered test also calls. The finite comparison keeps the existing 1e-9 tolerance.

### `io_core.calibration.calibration_slots` †

- **Scope** two bases, one with interval method identified_set, then a forged status on both
- **Control** rederive of the forged slot is not the forged slot.
- **Assumptions** An empty basis list is not_measured with the missing-basis reason.

### `io_core.calibration.rederive_calibration` †

- **Scope** the primary and secondary slot, an attested_not_reverifiable slot, and a not_measured slot with reason forged
- **Control** Reason forged becomes BASIS_MISSING. A calibrated status without a matching basis does not rederive to itself.
- **Assumptions** A missing basis is not_measured with BASIS_MISSING unless the reason is the attested external estimate.

### `io_core.composition_artifact.calibration_from_wire`

- **Scope** point_only with no fields, held with a record and coordinate, bare measured, and calibrated with a record attached.
- **Control** measured or calibrated decoding as Held or PointOnly fails the test.
- **Assumptions** There is no withdrawn or calibrated calibration declaration. A record on a point-only wire is refused by the same decoder.

### `io_core.composition_artifact.node_from_wire` †

- **Scope** A cohort wire at not_applicable and point_only, the same wire with unsupported age, trust held, trust verified, and calibration kind calibrated.
- **Control** An unsupported coordinate decoded as Supported, or verified or calibrated accepted, fails the test.
- **Assumptions** Support is Supported only when the unsupported list is absent. Trust is the named standing.

### `io_core.consume.accept_contract` †

- **Scope** accept_contract on the fixture body with the claim and execution removed, and the same body with no contract.
- **Control** accepts_as_claim on the stripped contract, or accepts_as_replayed_program on a missing contract, fails the test.
- **Assumptions** Claim acceptance requires a present claim and a replayed program. A missing contract is recognized only for storage.

### `io_core.consume.bind_retained_claim` †

- **Scope** The zero-point host projection with the replayed claim id, a digest of nine-bytes, and the legacy artifact that is not a replayed program.
- **Control** The mismatched id accepted as a bound claim, or the legacy acceptance changed, fails the test.
- **Assumptions** The matching id is the claim id the replay stored. An early return leaves a non-replayed consumption unchanged.

### `io_core.consume.claim_kind_of_section`

- **Scope** A not_claimed section, a not_prepared section, a nonparametric slot at identified mass 1 and at 0.6, a NaN identified mass, and unidentified mass of infinity and negative infinity beside identified mass 1.
- **Control** A NaN or infinite mass reported as a point, or a not_prepared section reported as associational, fails the test.
- **Assumptions** not_claimed returns before the mass rule. A finite mass below 1 is a mixture. Non-finite mass is not a share of the identified set.

### `io_core.consume.project_claim_host` †

- **Scope** a sealed zero point, an absent value, and a legacy artifact with no claim
- **Control** Zero is not null and not the string unknown. The legacy value is unsupported, not null and not zero.
- **Assumptions** Non-finite point bits become the token non_finite rather than null. Domains are shown only when references replayed.

### `io_core.consume.project_lossy_scalar` †

- **Scope** the zero point projection plus HandoffReceipt::lossy_scalar and its chain with lossless
- **Control** accepts_as_claim is false, unidentified_mass and accept_as_claim stay on the receipt, and domains stay omitted after the lossless hop.
- **Assumptions** The crate-local test replaces the selector that lived only in identity_contract.rs.

### `io_core.graphless_support.classify_graphless`

- **Scope** Panel 2x2 at 29 and 30 clusters with and without a published interval, an unknown family, twenty equal weights times 1 and times 7, a weight past 0.05 plus the existing 1e-12 slack, and NaN, infinity, and negative infinity.
- **Control** A NaN or negative-infinity weight admitted, or a common scale of finite weights changing the classification, fails the test. Negative and nonfinite normalized weights are refused under the active cap.
- **Assumptions** Development admits a route that meets every threshold. Release refuses the same candidates. The weight slack is the 1e-12 already in admits.

### `io_core.ledger_artifact.effect_from_wire` †

- **Scope** One effect wire for each of the three revalidation classes, class name calibrated, and a non-hex result on a withdrawal.
- **Control** recompute decoded as StillValid, or calibrated or a non-hex result accepted, fails the test.
- **Assumptions** The class name is the independent expected status. The decoder does not rank or repair it.

### `io_core.provider_envelope.decode_provider_envelope` †

- **Scope** Expectation::Declared and Expectation::Verified on a verified-extension seal and on an attested seal, with a matching evidence digest and a mismatched one.
- **Control** Verified expectation on an attested envelope, or a wrong evidence digest, succeeding fails the test.
- **Assumptions** Declared inspection reports the header trust and does not convert attested into verified.

### `io_core.transport_revalidation_artifact.scene_from_wire` †

- **Scope** A canonical one-claim scene, the same wire with trust withdrawn, target coordinate age unsupported, trust verified, and calibration kind calibrated.
- **Control** An unsupported target decoded as Supported, withdrawn trust decoded as Held, or verified or calibrated accepted, fails the test.
- **Assumptions** Support is Supported only when the unsupported list is absent. Trust and calibration are the words the wire names.

### `model.linear_solution.FamilyCertificate.identification` †

- **Scope** Admitted at rho 0.5 is admitted and unmarked. Insufficient at rho 1 storing NotMarkedUnidentified is unmarked. The same insufficient certificate storing PlantedStronger still reads NotMarkedUnidentified. The 1e-12 admission gap is unchanged.
- **Control** Returning PlantedStronger, or giving the admitted and insufficient certificates different identification reports, would fail.
- **Assumptions** PlantedStronger exists only in tests, so a distinct status can be stored without a new public variant. This module does not identify K.

### `state.CausalState.changed_input` †

- **Scope** changed_input on AddConstraint, RemoveConstraint, and RegisterQuery at one version, and the same add at the next version.
- **Control** A removal classified as recompute, or a registered query returning a changed input, fails the test.
- **Assumptions** Removed is the only change that withdraws. The digest binds event content and version.

### `state.CausalState.publish_results_checked` †

- **Scope** publish_results_checked on the same identities after AddConstraint, on rederived identities, on a bare fingerprint after a lineage publication, and on a bare fingerprint and a lineage publication after RemoveConstraint.
- **Control** An identical layer accepted, or a bare fingerprint clearing a withdrawal, fails the test.
- **Assumptions** The caller is already at the current state version. A bare fingerprint has no lineage and no identities.

### `state.CausalState.refresh_results_at` †

- **Scope** The existing test sequences lineage refusal, unbound refresh, removal refusal, lineage restoration, and a later numerical recompute.
- **Control** A bare refresh returning a withdrawn query to still valid fails the test.
- **Assumptions** The expected version is the version captured before the call.

### `state.CausalState.revalidation` †

- **Scope** The state tests write those four classes from the event, including a bare refresh that must not clear a withdrawal.
- **Control** A removal reported as still valid, or a bare refresh clearing it, fails the tests.
- **Assumptions** Lineage publication is what returns a withdrawal to still valid.

### `validate.predictive_assessment.expected_score_interval` †

- **Scope** assert_status_follows_records on 2,000 cases against 110,000, with no records and with one covering record.
- **Control** No records leave both sizes uncalibrated, and the 110,000-case slot is not calibrated by the 2,000-case record.
- **Assumptions** The score query is CRPS at level 0.95. The helper supplies the record.
- **Limits** One score kind and one iid specification.
## Additional review

The additional 21 identity sites and two standing sites have the following bounds. The transport premise test now loops over every support status. Related writers share a row where they share the same test. Names below are unique suffixes within the corresponding inventory. The four enumerations use distinct input keys by construction. They check all unequal pairs within those keys. They have no nontrivial equivalent permutations in scope.

| Identity site | Scope and control |
| --- | --- |
| `statistical.write_operator.collection` | All 32 combinations of port and operator choices must differ. Input order and feedback each vary independently. |
| `lowered.encode_identification.collection` | Distinguish two non-retained variants with the same reason text and zero through three copies of one cache. No claim about the order of distinct caches. |
| `mod.question_identity.collection` | All 16 combinations of table value, edge direction, interval option and query value differ. Only one edge is present. |
| `transported_measurement.ModelsIdentity.collection` | Two ordered positions each have two IDs and two sensitivities. All 16 pairs, including repeated models, differ. This checks the writer before admission. |
| `design.review.model` | Reversing stopping states preserves current identity and changes legacy identity. Repetition changes the encoding and fails validation. Reversing terminal utilities matters. |
| `stats.review.coordinates` | Two uniform and two ordered column declarations differ. Repeated equal columns normalize to uniform through construction. Raw unnormalized repetition differs and empty input fails. |
| `observations_digest0` | Two observations agree under simultaneous key, outcome and index reversal. Reversing only one of those changes the digest. |
| `design_digest` | Three cases with symmetric block and cluster labels allow reversed storage. A changed cluster assignment and a serial rolling design differ. The latter varies both design and dependence. |
| `predictor_digest` | Fit membership ignores order and repetition. Reversing two laws requires a matching index reversal. Swapping per-case fits changes the result. |
| `cpdag_completion.cpdag_identity`, `cpdag_completion.hash_variables` | Four variables and three edges. Edge declaration order is irrelevant. Moving an edge across roles changes the graph alone. A relabel and a separate position swap each change both encodings. The position swap exercises the writer directly. |
| `outcome.result_identity`, `outcome.write_lagged_parents` | Reorder independent evidence, then break associations, vary separating data or duplicate evidence. Equal sorting keys with different statistics retain order. The nested parent writer is observed through the result. |
| `typed_mechanism_transport.admission.identity_of` | Reordering tied invariance declarations preserves the admitted identity and the ordered fixture retains its prior encoding. Changing content or multiplicity distinguishes the declarations. |
| `cyclic_posterior.fa7.reliability_scope` | Reordering clamps, changing a clamp or changing a prior must differ. Changing observation values alone must agree. |
| `cyclic_target_feedback.fa7.reliability_scope` | Resampled baselines and targets preserve scope under the tested changes. Fixed clamp values and order distinguish scopes. |
| `scope.receipt_digest` | Reordering independent fixed pairs agrees. Reassigning justification or changing presence differs. Conflicting and repeated pairs must be rejected at admission. |
| `discretized_scm.identity_of` | Node order, cardinalities and labels matter. Changing values alone preserves the fixture identity. |
| `mechanism_transport.identity_of`, `mechanism_transport.write_dependence`, `mechanism_transport.write_mechanism_body` | Reversing mechanism storage preserves the keyed graph. Edge direction, role, parent associations and table coordinates matter. Reversing a two-by-two covariance block with its transpose agrees. Swapping off-diagonal entries alone differs. No general graph isomorphism claim. |

| Standing site | Scope and control |
| --- | --- |
| `facade.multi_level_treatment.publish_interval` | Check the published interval against the estimate and standard error, with a record, or require the withholding reason. The pairwise fixture separately checks unmeasured standing. Publication depends on available evidence. |
| `facade.composition_verification.with_support_premise` | All five support statuses with the premise present and absent. Weak overlap and extrapolation add the premise only if needed. Other statuses preserve the supplied assumptions. Outside support and missing evidence remain unsupported. |
