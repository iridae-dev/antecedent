# Embed Antecedent in an application or agent

Your application can submit a causal question, inspect the plan before execution, and receive either a bounded claim or a typed refusal. This guide describes that interface: request and record schemas, status and refusal codes, and the resource, cancellation and callback rules your application needs to handle.

Antecedent supplies the causal computation and its contracts. Your host supplies planning, tool use, permissions and the policy for acting on an answer. Antecedent ships no planner, tool loop, prompt or memory. The same interface serves a service, a notebook tool or an LLM tool layer. For a worked host, read [use a causal analysis as a component in your application](../../tutorials/application-component.md).

The host contract has four parts:

1. a versioned [JSON Schema](#the-schema) for requests, contracts, claims, refusals and the `supported`, `partial` and `unsupported` statuses;
2. [stable status, refusal and error codes](#statuses-refusals-and-error-codes) shared by Rust and Python;
3. [resource, cancellation and callback rules](#resources-cancellation-and-callbacks) a host must follow;
4. [artifact loading and versioning](#loading-artifacts) rules.

A runnable [reference host](#reference-host) exercises all four with no agent logic.

## The schema

The host schema is `crates/antecedent/schemas/host_contract.schema.json`, using JSON Schema 2020-12. Its ID is `urn:antecedent:host-contract:<version>`, and it carries `x-contract-version`. `scripts/generate_host_schema.py` derives it from the registries and enums that own the reason codes, claim and capability kinds, support labels, exceptions and durable artifact format. Checks compare it with the Rust types and installed Python package, so the schema a host validates against describes the vocabulary the library speaks.

Read it from either language:

```rust
let schema = antecedent::host::host_schema()?;      // serde_json::Value
let text = antecedent::host::HOST_SCHEMA_TEXT;      // the committed bytes
```

```python
from antecedent import host
schema = host.schema()          # dict; host.schema_text() is the committed bytes
```

The contract version moves only when a consumer must change (a member removed or
renamed, a meaning changed). New enumeration members and new optional fields do not move
it. A host validates against the version it was written for and ignores what it does
not know. Check `x-contract-version` at start up. In Python, read `host.CONTRACT_VERSION`.
In Rust, read `antecedent::host::HOST_CONTRACT_VERSION`.

What the schema defines:

| Definition | Meaning |
| --- | --- |
| `analysis_request` | what a host submits: a query named by its support-matrix label, a graph, data (column names or a reference, never a callback) and options (inference, seed, threads, bootstrap) |
| `causal_contract` | the immutable record of what was compiled: identities, graph class, structure source, support status and the four reasoning slots |
| `claim_envelope` | the portable claim over a contract and one execution: kind, value, three domains, execution identity, evidence references |
| `operation_report` | the capability report read before running: applicability, readiness, blockers, next actions |
| `refusal` | a typed refusal: registered code, exception family, message, remedy |
| `host_response` | exactly one of a claim or a refusal, with its status |
| `artifact_expectation` | what a consumer retains independently of the bytes |

A request carries no executable content. Data stay in the host. A provider or callback
is supplied in code, never named in a request (see [callbacks](#callbacks)).

## Statuses, refusals and error codes

Every claim and every operation has one of three statuses, decided by one rule in Rust
(`antecedent::host::HostStatus`). Python reads that rule through the native module. The two
cannot differ:

| Status | A host may |
| --- | --- |
| `supported` | use the claim as stated. The route is supported, identified under the declared structure, executed, and nothing contradicts it. |
| `partial` | use only what the record says: an identified set, an open obligation, an unreviewed graph, an unevaluated domain. Relay the limit with the answer. |
| `unsupported` | not use it. The record is a refusal, or a domain is contradicted or outside the declared scope. |

The rules, in order, for a claim: a `refusal` kind, or any domain `contradicted` or
`outside_scope`, is `unsupported`. An `incomplete` or `bounds` kind is `partial`. An
`associational` claim, which is noncausal and reports identification as `not_claimed`, is
`supported` when it is evaluated and `partial` otherwise. It is never counted as an
identified, causal claim, and its record states `causal: false`. An
identified and evaluated claim is `supported`. An `unknown` support domain means no
empirical check ran, stays visible in the domains and does not demote it. Anything else
is `partial`. For an operation: an impossible or unsupported cell, or a failed empirical
check, is `unsupported`. A supported cell with met bindings (`executable`) is `supported`.
The rest (review pending, an assumption or binding missing, a check not run, a resource
limit, unknown support) is `partial`. A status is advice about use, not a verdict about the
world. `supported` does not certify the assumptions.

A claim's support domain is `limited`, and its status `partial`, when the computation itself
flagged a weakness the answer rests on: an overlap clip or trim that bound
(`limited:overlap`), dropped bootstrap replicates (`limited:bootstrap`), weak sampler
diagnostics (`limited:mcmc`), or a failed non-support refuter such as a placebo
(`limited:refuter.<id>`). The result's diagnostics carry the numbers. A failed overlap or
positivity check still reads `contradicted`.

```python
report = prepared.inspect()
host.inspection_status(report)                    # before running
host.claim_status(result.inspect().contract["claim"])   # after
```

```rust
let status = antecedent::host::HostStatus::of_operation(&contract.capability());
let status = antecedent::host::HostStatus::of_claim(&claim);
```

A name outside the registered vocabularies is `unsupported`. A host that cannot read a
record must not use it.

### Refusal codes

A refusal carries a registered runtime-refusal code (`contract/reason_codes.toml`, entries
with `applies_to` containing `runtime_refusal`). The code is part of the contract. It is
checked at compile time in Rust (`unsupported_reason!`). It is checked at construction in Python
(`CausalUnsupportedError(reason_code=...)` raises `ValueError` for an unregistered code).
Every code the package or the examples use is registered. Codes are append-only.
A code is not renamed or reused. Rust and Python share the same list:

```python
host.refusal_codes()                       # frozenset of registered codes
```

```rust
antecedent::host::refusal_code(&error)     // Option<&str>, only ever a registered code
```

A refusal is not a failure to be retried. It names what the caller can change to proceed
(`remedy`, when it states one). Through `next_actions` in the capability report, it names a
supported neighbor. Never substitute a different call silently. The codes, their details
and their remedies are listed in [refusal codes and remedies](../../reference/refusal-codes.md).

### Refusals and failures in Python

A scientific refusal and an operational failure reach your code differently. `ant.estimate(study)` returns an `Outcome`. When the question cannot be answered under the declared structure, the outcome is not accepted. `outcome.accepted` is false. `outcome.answer.kind` is `"refused"`. `outcome.refusal` carries the `code`, `message`, `remedy` and any `next_actions`. Nothing is raised. A cancellation, a resource limit, a corrupt artifact or a callback failure is an operational failure and raises a `CausalError`. To turn a refusal into the registered record, raise it and classify it:

```python
try:
    outcome.refusal.raise_error()
except ant.CausalError as error:
    record = host.refusal_record(error)
```

`ant.prepare` also retains a refusal on the study (`study.refusal`) when the structure you declared cannot identify the question. A host can decline before running anything.

### Error families

A failure that is not a refusal (invalid input, a resource limit, a cancellation, a
corrupt artifact) still classifies into a stable family. The families are the exception
classes of the Python package and the variants of `CausalError`, named by code in the
schema's `error_family` list and `x-error-families` table:

| Family | Host reading |
| --- | --- |
| `unsupported` | a refusal; read `reason_code` and `remedy` |
| `not_identified` | the question has no identified estimand under the declared structure; the message says whether the search stopped at a budget |
| `review_required` | a graph review is pending; answer it, then retry |
| `cancelled` | the study was cancelled; no claim exists |
| `resource` | a memory, worker or budget limit; retry with a larger lease or a smaller problem |
| `serialization` | an artifact or container could not be read or failed an integrity check |
| `data`, `graph`, `compile`, `validate`, `state`, ... | invalid input or inconsistent state; fix the request |

```python
record = host.refusal_record(error)      # {"status", "family", "reason_code", "message", "remedy"}
host.error_family(error)                 # equal to Rust's family for the same failure
```

```rust
antecedent::host::refusal_record(&error)     // serde_json::Value, same shape
antecedent::host::error_family(&error)       // &'static str
```

`family` classifies every failure. `reason_code` is `None` unless the error carries a
registered code. Python-only narrowings (a type error, a value error, a structured
refusal) report the coarse family Rust uses.

## Support cells and their neighbors

A host can ask the support matrix about any coordinate (`query:graph:structure:inference:validation`)
without preparing or fitting anything. `host.support_cells()` lists every supported coordinate.
`host.support_cell_report(coordinate)` classifies one as `supported`, `not_supported` or
`not_applicable`:

```python
from antecedent import host

cells = host.support_cells()                 # every supported coordinate; a pure read
report = host.support_cell_report("TransportQuery:Dag:explicit:Frequentist:none")
print(report["status"])                      # supported, not_supported or not_applicable
print(report["message"][:60])                # the blocker text; None for a supported cell
nearest = report["neighbors"][0]
print(nearest["coordinate"], nearest["changed"], nearest["required_action"])
assert nearest["coordinate"] in cells
assert host.support_cell_report(nearest["coordinate"])["status"] == "supported"
```

`neighbors` are the supported cells of the same graph class that change explicit premises, nearest
first. Each names the `changed` axes (`axis`, `from`, `to`) and the `required_action` a caller
would take. They are alternatives the caller chooses between, never an automatic fallback. A
supported cell has none. A malformed coordinate or an axis value outside the matrix raises
`CausalValueError`. A supported cell does not establish empirical support or interval calibration.
See the [support matrix](../../support-matrix.md).

## Resources, cancellation and callbacks

### Threads and resource leases

Runnable example: [`examples/python/embed_with_controls.py`](https://github.com/iridae-dev/antecedent/blob/v3.1.0/examples/python/embed_with_controls.py).

Parallelism is a budget on an execution context, not a global setting.

* A study runs under an `ExecutionContext`. In Rust, call `ExecutionContext::production(seed, threads)`.
  In Python, call `ant.Execution(threads=...)`. `threads` omitted or `0` takes
  `min(available_parallelism, 16)`. An explicit positive value pins the study to that many
  workers even above the cap. Nested parallel work inside a worker sees one thread.
  A budget is never multiplied.
* Two studies share a machine through one `AdmissionPool` installed on each context
  (`ExecutionContext::with_admission`). Every parallel batch takes one atomic lease on the
  pool for its workers and scratch bytes (`ExecutionContext::admit_scratch`) and returns it
  when the lease drops, including on error and unwind. A batch the pool cannot fully fund
  runs with fewer workers. When it cannot fund even one worker's share, it is refused
  (`ScratchRefusal::PoolShort`) immediately. A host that wants to wait for a root lease
  uses `ExecutionContext::acquire_admission_bounded`, which waits up to a stated bound and
  ends early on cancellation.
* Device bytes are a separate account (`DeviceReservationPool`) and no accelerator is
  enabled. A CPU study never decrements it.
* Process-global pools the library does not own cannot be resized per study. Dense linear
  algebra uses the process-wide BLAS/Rayon pool. A neural learner is serialized behind a
  lock. See the [thread inventory](../../architecture/thread-inventory.md) for each entry and its
  disposition. A host that must bound those sets the process pool once at start up.
* Size the budget for the problem. A refusal with family `resource` means the lease or
  memory limit was too small for this request, not that the question has no answer.

### Admission contract

These rules govern which calls are admitted, cancellable and work-bounded.

* **Which calls.** A public entry point that allocates or loops in proportion to its
  input (rows, variables, draws, grid cells, scenarios, search states, horizon steps,
  artifact contents) takes an `ExecutionContext`. Under that context it:
  1. is admitted against the context's memory budget before it allocates the bulk of its
     working set;
  2. polls cancellation at least once per unit of work that is proportional to input; and
  3. charges a finite work cap and refuses with family `resource` once the cap is passed.

  An entry point whose cost is fixed, or bounded by a compile-time constant, is exempt.
* **Work caps are always finite.** Each kernel declares its cap as a named constant with a
  test one past the bound. A cap a supported capability exposes is published in
  [supported bounds](../../supported-bounds.md). A context can lower a cap. Nothing makes one
  unbounded.
* **Retained output stays charged.** Bytes a result keeps after the call returns remain
  charged to the context's budget for the result's lifetime. They are not released when
  the computing call returns.
* **Decoding trusts nothing.** Loading or checking an artifact costs at most a bound fixed
  by the format. Every count, dimension and grid length read from the bytes is checked
  against that bound before it sizes any work. Nested members share one budget.
* **Third-party code that cannot be interrupted** (a fitting library, BLAS) is admitted
  before it starts and capped in its inputs. That it cannot be cancelled mid-call is
  documented at the entry point, not worked around.
* **Default budget.** `ExecutionContext::production` has an unbounded memory pool and no
  wall clock. The host owns its machine's budget and sets it with `with_admission`. Work
  caps still apply. A default context is never unbounded in work.

### Cancellation

Cancellation is cooperative. A host holds a `CancellationToken`. In Python, pass `ant.Execution(cancel=token)`.
In Rust, use the context's `cancellation` field. Pass it with the call. Call
`cancel()` from any thread.
The engines poll it at named boundaries (table scans, solvers, resampling, search, chains,
providers) and return `cancelled` when the bounded call returns to a boundary. A
cancellation therefore takes effect at the next boundary, not instantly.

* A cancelled call returns no claim and no partial result as a claim. Publishing a partial
  result as a claim is refused. Treat `cancelled` as "nothing was answered".
* Leases are returned on cancellation (workers and scratch bytes, device reservations,
  spill records) before the call reports stopped.
* From Python, `KeyboardInterrupt` raised in the main thread cancels the running native call
  and is what the caller sees. `except CausalError` does not swallow it.
* A provider that cannot be interrupted is admitted as isolated or refused. See below.

### Streaming execution across operations

Use `aio.stream(study, stages=True)` for a prepared study and
`aio.stream_operation(operation, *args, execution=policy, stages=True)` for a
synchronous callable that accepts `execution=`. Both stream `aio.Progress` and,
where the operation emits them, `aio.Stage`. A prepared-study stream finishes with
`aio.Result(outcome)`. A callable stream finishes with `aio.OperationResult(value)`
in the callable's original return type. Operational exceptions still raise. Close
the generator with `contextlib.aclosing` when stopping early so its worker can
observe cancellation and return its lease before the caller moves on.

For `ProposalBundle.recompute_decision`, the scientific stages record validation
of the retained proposal, evaluation of the arrived arms, the lowered contrast,
and the recomputed decision. Their payloads carry identities for correlation.
The final result is where the checked decision and replayable results are returned.
[Fixed trial recomputation](../../design-ranking.md#bind-a-repair-and-a-ranking-into-proposals-and-read-a-study-when-it-arrives)

### Callbacks

A callback (a provider, an intervention program, a design utility) is code the host runs
inside the library's call. The contract:

* A request and an artifact never name code. A declaration describes a provider (identity,
  version, dependencies, contract). The only way a provider runs is that the host passes an
  implementation in code. The library refuses a provider whose identity differs from
  the declared one with zero invocations.
* Planning and verification invoke nothing that has side effects. A side-effecting
  callback needs `allow_side_effects` and is retried only under an idempotent contract.
* Callback output is data. It is accepted only after validation (finite, in support, the
  declared count). A hostile value is refused whole. Native trust cannot be minted by
  metadata or by a stored artifact.
* Bounds on invocation count and output size are exact. The wall-clock bound is enforced
  after the call returns. A callback that never returns is not interrupted. A host that
  must survive a hung callback runs it in a process it can terminate.
* A closure runs with the host's authority and is not sandboxed. Supplying a provider is
  the host's act of trust. Never construct a provider from text a user or a model produced.
  A Python callable that raises is re-raised unchanged (or chained as `__cause__`). A
  traceback into user code survives.

The full threat model, the bounds on every deserialization entry point and the tests that
pin them are in [callback security](../../callback-security.md); the behavior is in
[provider callbacks](../../provider-callbacks.md).

## Loading artifacts

An artifact is a checksummed container: bytes, not code. Loading never runs a callback, never recreates a live study and never imports anything the bytes name. [Save, hand off and accept results](../saved-studies.md#save-and-hand-off-a-result) covers the producer and consumer workflow. The rules a host enforces are these:

* Keep the expectation apart from the bytes. `ant.load(bytes(artifact), expected=expectation)` binds the load to the identity your producer retained. Container metadata never supplies it. Pass `retained_identity=antecedent.artifacts.artifact_identity(data)` as well when the consumer kept the byte identity at the moment the artifact was stored. A loader called with neither identity warns. That unbound form is removed in 4.0.
* Read acceptance, not just success. A load that decodes can still be partial. In Python, `ant.load` returns an `Outcome`. Use `acceptance.identity_bound` together with `acceptance.answer_available`. In Rust, `antecedent::io::load_analysis_result` checks integrity (`is_intact()`) and recomputes nothing. `replay_analysis_result` replays. Its `acceptance.accepts_as_claim()` holds when every published part was recomputed, agrees and carries a claim. That says the artifact is coherent, not that it is the claim you meant. To accept a claim, pass the claim id you retained from the producer, apart from the bytes, to `antecedent::io::accept_claim_expecting(&bytes, &profile, &RetainedClaimIdentity::new(claim_id))`. `acceptance.accepts_as_bound_claim()` then holds only for that claim. Another claim is restricted to storage with `claim_identity_mismatch`. If your code still calls `accept_claim`, call `accept_claim_expecting` instead. The old call warns. A malformed or altered container is a `serialization` error.
* Replay is opt-in. Loading recomputes nothing. `ant.load(..., replay=True)` or `loaded.replay()` recomputes the published numbers of a result from the evidence its artifact carries. It reports which parts were recomputed and agree, which the artifact carries no evidence to recompute (`not_replayable`) and which differ (`mismatches`). A part listed as not replayable keeps its recorded answer and stays usable (see [replay a result from elsewhere](../saved-studies.md#replay-a-result-from-elsewhere)).
* Bound untrusted input. Reject oversized uploads before calling the library. Do not widen a bound to accept one.
* A loaded result is immutable. To change anything, prepare and run again. `ant.rebind` followed by `ant.estimate` re-executes the same plan on new data and keeps the earlier result fixed.
* Staleness is a question for the host, not a timer in the library. Compare new data with a stored artifact or plan using the [staleness diagnostics](../staleness.md) and act on the typed recommendation (reuse, refresh, re-identify, refuse).

### Hand off an arrived decision

Retain the proposal identity when you accept a proposed study. After
recomputation, store the bytes from `ArrivalDecision.export()` and retain their
`artifact_identity` separately. A receiving worker can use
`proposal_arrival.consume_arrival_decision` with both expected identities to
replay the trial and the original decision. For an adaptive delivery, retain
the original repair and ranking artifacts and the monitoring artifact's byte,
contract, and participant-source identities. Bind the plan to the candidate
before ranking. See [adaptive randomized trial arrival](../../conformance/proposals__arrival.md#adaptive-randomized-trials).

For longitudinal observations, retain the aligned prior from the original ranking,
the native longitudinal evidence artifact and its separate byte identity. Declare
the observation namespace in the plan before ranking. Register the arrival with its
exact replayed episode membership to enable the same current-use check. See
[longitudinal joint arrival](../../conformance/proposals__arrival.md#longitudinal-joint-arrival).

For current publication of fixed and adaptive trial results, use the binding from
`arrival_ledger.register_arrival_decision` and retain its identity separately.
Pass the trusted current ledger head to `current_arrival_decision`. Check the
head and publish within the same host transaction or serialized operation.
Withdrawal blocks current publication while the historical receipt remains
replayable. The host supplies the ledger observation keys. For adaptive delivery,
registration verifies their exact membership against the replayed participant
source. See [proposal arrival and current standing](../../design-ranking.md#bind-a-repair-and-a-ranking-into-proposals-and-read-a-study-when-it-arrives).

### Hand off preparation, scientific bridges, and policies

Keep the original timestamped source snapshot with its preparation identity when
a compiled study uses a prepared table or history. For a finite joint decision
from shared measurement and behavior observations, retain the original
measurement bridge receipt and its identity before producing the decision. A
receiving worker can replay the decision with `consume_finite_joint_decision`
and the independently retained identity of the new receipt. See
[timestamped observation preparation](../temporal-designs.md#prepare-timestamped-observations)
and [joint measurement and behavior observations](../../scientific-bridges.md#joint-inference-from-shared-measurement-and-behavior-observations).

For retained policy deployment, keep the evaluated policy identity, expected
model, and evidence binding. Check `decision_at` with the trusted ledger head in
the same host transaction as publication. See
[retained policy decisions](../../sequential-evaluation.md#artifact).

### Resume from a retained checkpoint after worker termination

Publish a native checkpoint and its independently retained expectation at a
completed work boundary. A replacement worker can resume the same lowered
operation using that expectation and the original inputs. The selective
discovery handoff verifies matching result and structure identities after
terminating a producer that published a checkpoint. It also checks that
`aio.run` drains a cancelled worker and that its `Execution` can run the
verified resume again. That cancellation case interrupts the worker before
it enters native resume. See [selective discovery](../../selective-discovery.md).

Sequential rollout also exercises cancellation during native resume while the
worker holds admission. A cancelled call releases its lease and a replacement
worker can retry the same retained prefix. See [sequential evaluation](../../sequential-evaluation.md).

### Versioning

Three versions are separate and a host should record all three:

| Version | Where | Moves when |
| --- | --- | --- |
| Host contract | `x-contract-version` in the schema | a schema consumer must change |
| Durable artifact format | `x-artifact-format` in the schema (`antecedent_io::STABLE_FORMAT`) | the bytes on disk change; a reader migrates older supported formats forward and refuses a format newer than it understands (`minimum_reader_version`) |
| Library package | the crate and wheel version | any release; a package bump alone does not change artifact bytes |

Artifacts written by an older supported format load and migrate. An artifact needing a
newer reader than the host has is refused, not guessed. Pin the library version a service
was validated with. Treat a wire change in the artifact format as a migration (see the
[artifact format](../../artifacts.md)). Registered refusal codes are append-only. A host that
switches on a code keeps working across releases.

## Reference host

[Use a causal analysis as a component in your application](../../tutorials/application-component.md) walks through a host that prepares a request, reads the plan, handles an answer and a typed refusal, applies its own acceptance policy, branches onto changed data and consumes an artifact. `examples/rust/reference_host.rs` and `examples/python/reference_host.py` are the minimal contract host. Each:

1. checks the contract version it was written for;
2. compiles a request and reads the status before running;
3. runs only what is not `unsupported` and reports the claim with its status;
4. reports a refusal as a record with code, family and remedy, never as a number;
5. stores the artifact beside a separately retained expectation and accepts bytes only against it, refusing altered bytes and a different request's identity.

```bash
cargo run -p antecedent --example reference_host
python examples/python/reference_host.py
```

A real host adds its own transport, authentication, queueing and policy on top of this. None of that belongs in the library. None of it changes what a claim means.
