# Save, replay and compose scientific work

A scientific result can outlive the process that produced it. You may want to hand a claim to another service, reopen a study and run its estimator, or verify a decision assembled from several sources. Antecedent supports each of these, but the saved objects and checks answer different questions.

This guide gives those operations one path: choose what to save, retain the right identity independently, then decide whether you need to **read**, **recompute**, **resume**, or **use the result now**. For the lower-level wire reference, see [artifact format](../artifacts.md); for the scientific rules for combining sources, see [compose sources into one decision](../composition.md).

## Choose what you need to preserve

| Your question | Save | What a consumer gets |
| --- | --- | --- |
| “What did this analysis report?” | An **analysis result artifact** | The recorded answer and its claim, assumptions, support and uncertainty. Loading it does not recreate a live study or recompute the answer. |
| “Can I reopen and execute this study?” | A **compiled study** with its required bodies | A sealed claim and, for the supported portable continuation, a reconstructed estimator that runs again against the retained source. |
| “How did these sources form a decision?” | A **composition bundle** | A typed dependency graph whose embedded nodes can be checked by their respective verifiers. A reference is matched to a supplied source, not automatically replayed. |
| “What may I reuse after a change?” | A **recalculation session or receipt** | A plan or record of stages reused, recomputed or dropped. A receipt alone is not a live cache in a new process. |
| “Can a small service evaluate this fitted function?” | A **compact model artifact** | Point evaluation within its declared support, plus its model-based standard error—not an executable study or a coverage guarantee. |

A successful historical replay is not the same as authority to use a result today. A withdrawn source may leave the old calculation reproducible while preventing a new decision based on it. [Replay and current decisions](../tutorials/replay-and-current-decisions.md) walks through that distinction.

## Save and hand off a result

Export an analysis result when the next reader needs the recorded claim, rather than a live study. Retain the expected scientific identity separately from the bytes. If the receiver must also check that the *exact bytes* are the ones you wrote, retain the container identity separately too:

```python
import antecedent as ant

artifact = outcome.export()  # outcome is a successful analysis
expected = artifact.expectation
container_identity = ant.artifacts.artifact_identity(artifact.data)

# Store artifact.data; retain expected and container_identity independently.
loaded = ant.load(
    artifact.data, expected=expected, retained_identity=container_identity
)
print(loaded.answer.value, loaded.acceptance.status)
```

`expected` binds the scientific identity requested by the caller, such as a program or claim identity. `retained_identity` binds the exact artifact bytes. They are useful for different checks; an identity read from the received container cannot independently establish that it is the one you intended. Keep the expectations in a separately controlled registry or manifest. An identity is a content check, not a signature of who sent the file.

`ant.load` returns an `Outcome`; read its acceptance as well as its answer. For an analysis result, loading checks the artifact and retains the recorded answer without running a provider, invoking a callback, recreating the study or recomputing the published numbers. A loaded refusal remains a refusal. Malformed bytes and mismatched identities raise errors; inspect their types and fields rather than treating them as successful scientific answers. Other artifact families have their own consumers and may recompute what they publish when loaded.

| Acceptance field | Question it answers |
| --- | --- |
| `status` | Was the artifact loaded, replayed successfully, or unavailable? |
| `identity_bound` | Was it checked against an identity supplied independently? |
| `answer_available` | Is the recorded answer available? |
| `resumable` | Can a live session be resumed from what this artifact holds? |
| `not_replayable`, `mismatches` | Which recorded parts lack replay evidence, and which recomputed parts differ? |

The result can carry method-provenance records. `loaded.citations()` reads the carried citations; the provenance section documents the producer's sources and deviations but does not itself establish acceptance or replay. See [cite the methods behind a study](citing-a-study.md).

### Replay a result from elsewhere

For an analysis result, replay is opt-in: pass `replay=True` to `ant.load`, or call `loaded.replay()`. Replay compares what can be recomputed from the retained evidence with the published values; it does not change the recorded answer. A part in `not_replayable` lacks the evidence needed to recompute it. A part in `mismatches` was recomputed and disagreed. Inspect both rather than assuming that a successful load means a full replay.

### Across a process boundary

The maintained producer and consumer examples save a result, load it in another process, and exercise an identity mismatch and malformed bytes:

```bash
python examples/python/artifact_producer.py --output /tmp/antecedent-handoff
python examples/python/artifact_consumer.py --input /tmp/antecedent-handoff
```

The shared temporary directory demonstrates the file format and process boundary, not an independent trust boundary. In a real handoff, keep `expected.json` or its equivalent where the party supplying artifact bytes cannot rewrite it.

#### Producer

<!-- example: examples/python/artifact_producer.py -->

#### Consumer

<!-- example: examples/python/artifact_consumer.py -->

## Save a study and open it again

A result artifact records an answer; a compiled study can additionally carry what a supported continuation needs to reconstruct and rerun its estimator:

```python
import antecedent as ant
from antecedent import compiled_study

outcome = ant.analyze(
    {"treatment": [0.0, 0.0, 1.0, 1.0], "outcome": [0.0, 0.0, 2.0, 2.0]},
    graph=[("treatment", "outcome")],
    query=ant.AverageEffect("treatment", "outcome"),
    inference=ant.Frequentist(bootstrap=0),
    refute="none",
)
saved = outcome.study.save_compiled_study()
# Store saved.data and saved.expected_identity separately.
reopened = compiled_study.open_study(saved.data, saved.expected_identity)
assert reopened.resumable
assert reopened.estimate == reopened.claim_estimate == 2.0
```

Opening a portable study with its required bodies reconstructs the supported estimator and executes it against the retained source, checking the result against the sealed claim. Read `resumable` and `unresolved` before using `estimate`. A missing required body can leave the sealed claim available while preventing resume; a wrong identity, mismatched body or inconsistent claim is refused.

The current executable save route is scoped to an executed frequentist average-effect study over a supplied DAG, a named estimator with builder defaults, and finite, unmasked, unweighted float64 tabular data. Unsupported configurations refuse rather than promising a continuation. A catalog-only opaque invariant can be opened but has no executable estimate. [Migration from 3.0 to 3.1](../migration-3.1.md#resume-the-study-or-load-the-claim) shows both cases.

In Rust, `PreparedStudy::save_compiled_study(&result, &context, source_uri)` returns bytes and an `expected_identity`; `antecedent::analysis::compiled_study::open` takes the bytes, independently retained identity, resolver and caller-supplied callback flag. Its executable continuation has the same scope. The [implementation](../../crates/antecedent/src/analysis/compiled_study.rs) documents the source requirements and errors.

## Checkpoint an expensive operation and finish it elsewhere

`scenario_shared_covariance` (one unit per bootstrap replicate), `binary_nested_markov` (one unit per sampler chain) and `sequential_evaluation.rollout` (one unit per rollout stream) take `work` and `checkpoint`. Each unit draws from its own stream and the units reduce in index order, so an interrupted and resumed call publishes exactly the uninterrupted result. The call without `work` is the same step asked for every unit not yet held. Exact enumeration, shared random streams and completion-order reductions have no unit boundary: exact enumeration runs whole when neither `work` nor `checkpoint` is given, and refuses either with `unit_checkpoint.not_eligible`.

```python
from antecedent import compiled_study
from antecedent.transport import advanced as transport

state = transport.scenario_shared_covariance(table, scenarios, replicates=2000, work=500)
saved = compiled_study.save_checkpoint(state)
# Store saved.data; retain saved.expected_identity apart from it.

# In another process, with the same arguments:
state = compiled_study.open_checkpoint(saved.data, saved.expected_identity)
result = transport.scenario_shared_covariance(table, scenarios, replicates=2000, checkpoint=state)
```

`checkpoint` also takes a sequence of checkpoints, such as the state of several workers: a unit held twice with the same payload counts once and a unit held with two payloads is refused. State bound to another declaration, input, native build or stream scheme, or whose bytes differ from the retained identity, is refused with `unit_checkpoint.binding_mismatch`. A `Checkpoint` (`antecedent.execution.Checkpoint`) holds computation state and no claim standing. Progress reports completed and total units through `Execution(on_progress=...)` and `aio`, from inside the unit loop of every operation: the fraction is completed over total units under the stage `replicates`, `chains` or `rollouts`, and `reduce` reports completion of the reduction. `Checkpoint.stages` names them.

## What the compiled-study file contains

The `study` artifact uses version 0.7 of the CAUSAL container. It replaces `compiled_study_v1`, which a reader refuses with `compiled_study.retired_format`; open such a file with the release that wrote it and export the study again. The frame has a canonical CBOR manifest, length-prefixed sections and BLAKE3 checksums of on-wire section bytes. Under automatic compression, logical sections of at least 4 KiB are compressed with zstd when that saves enough space.

| Section | Purpose |
| --- | --- |
| `program.invariant` | The writer's exact invariant bytes. A typed continuation binds the program and data-snapshot identities and the continuation recipe. |
| `program.catalog` | A row per body role, with its digest, length and inline or external placement. |
| `program.claim` | The sealed analysis-result claim, when present. |
| `program.body.<role>` | Inline body bytes. An external row stores a URI instead. |
| `study.source.<id>` | An imported source, placed through the same catalog, inline or external. |
| `study.plan` | The canonical plan payload. The invariant carries its plan-schema version. |
| `study.seals` | Each node's law identity and content digest. |
| `study.statements` | Statements about nodes with the standing they had when written. They are outside the invariant identity and covered by the container-byte identity. |
| `study.graph`, `study.embedded.<id>` | Nodes in the record the composition bundle uses, with edges that carry the upstream digest. An embedded node holds an earlier per-family artifact verbatim and is verified by that family's reader on load; a reference node names what must be supplied. |
| `study.node.<id>` | Optional stored node values, so a load returns the recorded outcome without recomputation. |

The writer returns the **invariant identity** separately. The reader checks that expectation; it does not trust an expected identity taken from the file being checked. For an external body, your resolver supplies bytes for the stored URI and the reader checks the cataloged length and digest. Source rows must also reconstruct to the declared content identity. The low-level format and checks are in [`compiled_study.rs`](../../crates/antecedent-io-core/src/compiled_study.rs).

A program-invariant identity, a container-byte identity, and a result's scientific expectation are distinct. Keep the identity required by the consumer you intend to use; one does not automatically substitute for another.

<a id="how-merkle-linked-composition-fits-in"></a>

## Composition bundle and verifiers

A composition bundle is a different artifact from a compiled study. Use it when a decision depends on several typed sources and a consumer needs to inspect and verify their connections. Its nodes form a directed acyclic graph; each edge carries the upstream node's **Merkle digest**. A change to an upstream identity changes the dependent digests and the bundle identity. Reordering declarations does not change that identity.

Embedded nodes are checked using their artifact-specific consumers, with binding facts read from decoded fields. Reference nodes are matched against sources the consumer supplies; they are not replayed merely because the bundle names them. A kind without a verifier must travel as a reference. A consumer that retains the bundle identity independently can refuse a different bundle; without that expectation, it checks internal consistency only.

The claim label matters. A decision over an aligned joint law is `joint_draw`. A decision resting on an external mean is `point_only_attested`: the declared mean is shown, not recomputed. A decision that needs a joint law cannot obtain one by relabeling a mean-only source (`unsupported_law`). Bundle verification checks decoding, identities and bindings; it does not turn an external claim into a native result or establish calibration.

The following sketch uses the `contract` and bound external `claim` from [decisions](../decisions.md):

```python
from antecedent import composition_bundle as cb
from antecedent.outcomes import require_success

result_bytes = cb.mean_decision(contract, claim)
builder = cb.Bundle.builder()
builder.add_artifact("external_claim", claim, node_id="claim")
builder.add_artifact("decision_contract", contract.export(artifact_id="contract"), node_id="contract")
builder.add_artifact("decision_result", result_bytes, node_id="result")
bundle = builder.connect("claim", "result").connect("contract", "result").build()

data, identity = bytes(bundle.export(artifact_id="my-bundle")), bundle.identity
# In another process, use the identity retained separately from data.
consumed = require_success(cb.consume_bundle(data, expected_identity=identity))
consumed.require_verified()
print(consumed.claim_label)  # point_only_attested
print(consumed.value("result", "treat.expected_utility"))  # 9.0
```

`require_verified()` refuses unless every node verifies. `add_artifact(artifact)` can infer the node kind from the container, and accepts objects whose `export(artifact_id=...)` returns container bytes. The Python API provides `BundleBuilder`, `Bundle`, `consume_bundle` and `describe_artifact`; refusals use `composition_bundle.*`. The complete [runnable bundle example](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/composition_bundle.py) includes the source and contract. The [composition guide](../composition.md) explains how claims and dependence are combined before they are saved.

## What changes, and what can be reused?

Identity separates the scientific question, observations and numerical execution. Changing a graph or selection premise can require identification again; changing observations can invalidate a fit and downstream summaries; changing an execution seed or inference configuration changes the numerical execution. A new snapshot is not the old estimate with a new label. The [identity contract](../architecture/identity-contract.md) lists the fields and their effects.

A recalculation plan uses declared dependencies to identify stages to reuse, recompute or drop. A utility-only change can reuse a fit in a supported retained session; a changed input can require a refit, and an operation whose required input was removed is dropped. A receipt records the plan and work. A fresh process does not acquire a live cache by loading that receipt. See [recalculation capabilities](../recalculation-capabilities.md).

Staleness and withdrawal answer another question: **may this claim be used now?** [Staleness diagnostics](staleness.md) can recommend refresh or reidentification as data change. [Composition verification](../composition-verification.md) can classify claims as still valid, needing recomputation or withdrawn when evidence changes. Neither loading a file nor replaying an old number establishes current authority on its own.

## Ship a fitted effect model as a small runtime object

When a service needs to evaluate a fitted effect model without the fitting code, export it with `antecedent.compact_export`. A `CompactExport` stores a coefficient vector, its full covariance, a finite basis (intercept, linear, power and one-hot terms of named quantities), the declared support of every input and a mask of query regions the model must refuse, all under one identity. It evaluates a point prediction `f(x) = b' phi(x)` inside the declared support and outside the mask. It evaluates nothing else.

```python
from antecedent.compact_export import CompactExport, Intercept, Linear, Numeric, Power, Quantity

export = CompactExport.build(
    response=Quantity("y", units="mmHg", role="outcome"),
    inputs=[Numeric("x", 0.0, 10.0, units="mg", role="treatment")],
    terms=[Intercept(), Linear("x"), Power("x", 2)],
    coefficients=[1.0, 2.0, -0.5],
    covariance=[[0.04, 0.0, -0.002], [0.0, 0.01, 0.0], [-0.002, 0.0, 0.0004]],
)
at_two = export.evaluate({"x": 2.0})
at_two.point, at_two.standard_error     # 3.0 and 0.08 * sqrt(11)

kept = export.identity                  # retain this out of band
consumer = CompactExport.consume(bytes(export.export()), expected_identity=kept)
consumer.evaluate({"x": 2.0}) == at_two
```

The only uncertainty it reports is the model-based `sqrt(phi' V phi)`, with calibration not_measured. It carries no extrapolation or misspecification uncertainty and is never an interval. A query outside the support, with a missing, unknown or non-finite quantity, or inside a mask region raises `CompactExportRefusal` with `invalid_argument` and a detail such as `compact_export.out_of_support` or `compact_export.masked_region`. `evaluate_many` returns refusals in place instead of raising. A consumer that passes a different `expected_identity` is refused with `compact_export.identity_unexpected`. Categorical inputs use `Categorical` and `OneHot` terms. A `MaskRegion` names a region to refuse.

## Compact model refits

A native OLS/HC3 compact effect model binds the ordered training columns, its feature
declarations, and the learner used to fit it. In Python, pass the model and its retained
semantic identity to `composition_bundle.refit_compact_model`. Also pass the original
`outcome`, `treatment`, and ordered `features`. Set `learner="ols_hc3_treatment_by_basis"`.
For a bundle, pass the bundle's independently retained identity and the embedded model's
`model_node` instead. The consumer checks the supplied training snapshot and learner. It reruns
the fit. It verifies the entire compact model before returning it. The compact artifact
contains a training digest and keeps the training rows outside the artifact.

Older or caller-declared compact exports can still predict within their retained feature
support. Refitting one requires a binding created by the original native fit. A compact
prediction artifact without that binding reports the missing refit dependency.

## Protect the handoff

Keep each expected identity outside the file it checks, and use the identity appropriate to the consumer. Check the returned acceptance, any replay or verification findings, and the claim's current status before relying on it. Checksums and retained identities detect mismatches; authentication and access control remain the responsibility of your storage and transport.
