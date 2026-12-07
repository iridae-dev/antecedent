# Saved studies, identity and invalidation

A scientific workflow is more than its final number. It has a question, data, assumptions, an executable plan and often results that other decisions depend on. Antecedent can retain a supported compiled study for a later process, export a claim for a consumer, and track how changes affect dependent work. These are related capabilities with different formats and guarantees.

This guide explains what is saved, how the identities fit together, where Merkle-linked composition belongs, and what happens when inputs change. For an application-oriented recipe, see [produce and consume artifacts](build/artifacts-and-handoff.md).

## Save a study and open it again

For a supported portable continuation, save the executed study and keep its expected identity separately from the bytes:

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

Opening a portable study with its required bodies reconstructs the supported estimator and executes it against the retained source; it checks the reproduced estimate against the sealed claim. Read `resumable` and `unresolved` before relying on `estimate`. A missing required body can leave the sealed claim available while preventing resume. A bad identity, mismatched body or inconsistent claim is refused.

The current executable save route is scoped: an executed frequentist average-effect study over a supplied DAG, a named estimator with builder defaults, and finite, unmasked, unweighted float64 tabular data. Unsupported configurations refuse rather than promising a continuation. A catalog-only opaque invariant can be opened but has no executable estimate. See [migration from 3.0 to 3.1](../migration-3.1.md#resume-the-study-or-load-the-claim) and the [compiled study API](../../python/antecedent/compiled_study.py) for the exact interface.

In Rust, `PreparedStudy::save_compiled_study(&result, &context, source_uri)` returns bytes and an `expected_identity`; `antecedent::analysis::compiled_study::open` takes the bytes, that independently retained identity, a resolver and the caller-supplied callback flag. Its executable continuation has the same scope. The [implementation](../../crates/antecedent/src/analysis/compiled_study.rs) documents the errors and the source requirements.

## What the compiled-study file contains

The `compiled_study_v1` artifact uses version 0.6 of the CAUSAL container. The frame has a canonical CBOR manifest, length-prefixed sections and a BLAKE3 digest of on-wire bytes; logical sections of at least 4 KiB use zstd compression. Inside it:

| Section | Purpose |
| --- | --- |
| `program.invariant` | The writer's exact invariant bytes. For a typed continuation they bind program and data-snapshot identities and the continuation recipe. |
| `program.catalog` | A row per body role, with its digest, length and inline or external placement. |
| `program.claim` | The sealed analysis-result claim, when present. |
| `program.body.<role>` | Inline body bytes for that role. An external row stores a URI instead. |

The writer returns the **invariant identity** separately. Opening checks that independently retained expectation; it does not take the expected identity from the file it is meant to verify. For an external body, the caller's resolver supplies bytes for the stored URI, and the reader checks the cataloged length and digest. Source rows must also reconstruct to the declared content identity. A checksum or a digest proves a match to the retained expectation; it does not prove the causal assumptions were true.

The low-level format and checks are specified in [`compiled_study.rs`](../../crates/antecedent-io-core/src/compiled_study.rs). There are also APIs that bind a separately retained **container** identity. A container-byte identity and a program invariant identity answer different questions; do not substitute one for the other.

## How Merkle-linked composition fits in

A saved compiled-study container is not the same format as a composition bundle. When multiple claims, providers and decisions are composed, an Antecedent [composition bundle](../composition.md#composition-bundle-and-verifiers) can store a typed directed acyclic graph of nodes. Each edge carries the upstream node's Merkle digest: changing an upstream identity changes the dependent digests and the bundle identity. Declaration order does not change that identity.

A consumer verifies embedded nodes with the appropriate per-kind reader and binds them to the graph. Reference nodes are matched against supplied sources; they are not replayed merely because the bundle names them. A retained bundle identity lets the consumer refuse a different bundle. Without an independently retained expectation, internal consistency alone cannot establish that the producer sent the bundle the consumer intended.

This structure makes dependencies inspectable, but it does not make every referenced provider or study executable or independently verified. An exported **analysis result** can also carry a claim without restoring a live study; loading such a result and resuming a compiled study are different operations.

## What changes, and what can be reused?

Identity separates the question from its inputs and execution. For example, changing a graph or selection premise can require identification again; changing observations can invalidate a fit and its downstream summaries; changing an execution seed or inference configuration changes the numerical execution. A new snapshot is not the old estimate with a new label. The [identity contract](../architecture/identity-contract.md) lists the fields and their effects.

A recalculation plan uses declared dependencies to decide which stages to reuse, recompute or drop. A utility-only change can reuse a fit in a supported retained session; a changed input can require a refit, and an operation whose required input was removed is dropped. A receipt records the plan and work; a fresh process does not acquire a live cache just by loading that receipt. See [recalculation capabilities](../recalculation-capabilities.md).

Staleness and withdrawal answer another question: **may this claim be used now?** A [staleness diagnostic](staleness.md) can recommend refresh or reidentification as data change. A [composition verification](../composition-verification.md) can classify claims as still valid, needing recomputation or withdrawn when evidence changes. Neither merely loading a file nor replaying an old number establishes current authority. The [replay and current decisions tutorial](../tutorials/replay-and-current-decisions.md) walks through that distinction.

## Protect the handoff

Keep expected identities apart from the bytes they authenticate, preserve the source bodies and execution context required by the continuation, and check `resumable`, unresolved dependencies and claim standing. A valid identity is evidence that you have the expected artifact; it is not a signature of who sent it, a guarantee that every source is still authorized, or proof that a model describes the real world.
