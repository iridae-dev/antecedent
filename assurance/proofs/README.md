# Formal checks

Machine-checked properties of Antecedent operations and the adversarial cases run against
them. Nothing here is needed to build or use the library. Each property is described by
an assurance record in [`assurance/proof_records.toml`](../proof_records.toml),
and the required adversarial cases by
[`assurance/adversarial/adversarial_campaign.toml`](../adversarial/adversarial_campaign.toml).
| Directory | What it holds | Checked by |
| --- | --- | --- |
| `Antecedent/` | Lean specifications and proofs; Plausible-generated cases (`Generated.lean`) | `lake build` here |
| `rust/` | The production Rust kernels translated by Charon and Aeneas (`AntecedentRust/Extracted/`), and proofs that they equal the specifications | `lake build` in `rust/` |
| `kani/` | Kani proof harnesses on the production crates' public API (its own workspace) | `cargo kani` in `kani/` |
| `../adversarial/` | proptest cases against the production crates (its own workspace) | `cargo test` in `assurance/adversarial/` |

Tool versions are pinned in [`toolchain.toml`](toolchain.toml).

## Running the checks

```bash
python3 scripts/lean_packages.py ensure     # per worktree: Lean packages from the offline cache
cd assurance/proofs && lake build            # specifications, proofs, generated cases
cd assurance/proofs/rust && lake exe cache get && lake build
cd assurance/proofs/kani && cargo kani                 # Kani 0.68.0
cd assurance/adversarial && cargo test
```

### Lean packages offline

`.lake/packages` is untracked, so a fresh worktree has none and `lake` would fetch them from
GitHub, which a sandboxed build cannot. `scripts/lean_packages.py` keeps one copy of each
pinned package (at the revision in `lake-manifest.json`, with its build outputs) in
`~/.cache/antecedent-verifiers/lake` (override: `ANTECEDENT_LEAN_CACHE`) and clones it
into a worktree on demand, with no network.

```bash
python3 scripts/lean_packages.py seed --from ~/Desktop/antecedent   # once per machine (or `fetch`, with network)
python3 scripts/lean_packages.py ensure                             # per worktree; `--check` only reports
python3 scripts/seed_target.py --from ~/Desktop/antecedent --with-lean   # worktree setup: Cargo target and Lean packages
```

The scripts that run `lake` call `ensure` first and stop with its message if a package is
missing; they never fetch. A package present at the wrong revision is reported, never overwritten.

After committing a covered Rust, proof or tool change, earn a fresh pass from a clean checkout. `AENEAS_DIR` is an unpacked Aeneas release at the pinned version:

```bash
AENEAS_DIR=/path/to/aeneas python3 assurance/proofs.py run
python3 assurance/proofs.py check
```

`run` prints when each tool phase and each Kani harness starts and finishes, with elapsed time,
and a line every 60 seconds while one is still running. A record is published once every check
of it passed; a record with a failed check is not written, the others still are, and the failures
are listed with the tail of their output (exit status 1). Kani harnesses run in parallel after
the first one has built the package, `max(1, cpus // 4)` at a time; set `ANTECEDENT_KANI_JOBS`
to change it.

`python3 assurance/proofs.py check` is the one entry point for the formal group. It checks the
assurance records and their receipts, the identity and standing site inventories
(`assurance/identity/`), the operation records, the adversarial campaign declaration and its
receipt, and the retained artifact loader scan, reading files only. A record or campaign
without a current receipt is listed as owed with the command that earns it.

The verifier compares the committed pass against the shared evidence store. Proof
passes bind the record's scope and assumptions, the Lean source and lockfiles, and
conservative Rust source trees for implementation checks. The earning run checks
the elaborated axioms of each named theorem and compares regenerated translations
with the committed files. An owed pass means a fresh earning run is required.

Each assurance record describes the scope of its claims. For example:

| Operation | Evidence and assumptions |
| --- | --- |
| Claim standing transition kernels | Production Rust translated by Charon and Aeneas, with equality theorems against the Lean specification. |
| Framing sorts | Charon treats the two Rust sorts as opaque. Hand-written Lean models assume that Rust sorts by the declared byte and integer orders. |
| Declaration-order encoders | Lean proves the model. The correspondence with `write_ids` and `TransportIdentity::encode` is hand-reviewed and exercised by the generated production cases. |
| Graph identity helpers | Kani checks the production helpers on three distinct static variable labels below four, with native exhaustive tests for wire assembly. |

The adversarial cases and deliberate defects are recorded per surface element: each case and mutation is
attached to the entry points, artifact formats and operation boundaries it reaches, and a
surface's record is earned by running its own cases and mutations. `earn --all` runs each case
and each mutation the owed surfaces need once (mutations in disposable worktrees, never the
source checkout) and writes every earned record at once. The whole campaign can
still be run, recording nothing; it builds the extension with an interpreter that satisfies
the package and executes mutations inside a disposable checkout. `assurance/proofs/python-version`
is the patch the review-digest gate runs under, not the interpreter these cases require.

```bash
AENEAS_DIR=/path/to/aeneas python3 scripts/adversarial.py run --mutations
python3 scripts/surfaces.py earn --evidence adversarial SURFACE   # records one surface
python3 scripts/surfaces.py earn --all --evidence adversarial     # every owed surface
python3 scripts/surfaces.py check                                  # what is owed
```

## Operation records

Every operation an assurance record lists in `operations` is described once, in
[`assurance/operation_records.toml`](../operation_records.toml), with the fields
inputs, output, premises, transformation, justification, implementation, obligations and
limitations. A record is keyed by the
operation's defining Rust path and attached to its code by `file` and `item`.
`justification` and `implementation` are generated from the assurance records, identity
sites, public-API snapshots, compiled-path classification and route registry; the other
fields are written by hand, and each premise names the refusal token the checker finds in
the code.

```bash
python3 scripts/operation_records.py --write   # regenerate; add a skeleton for a new operation
python3 scripts/operation_records.py check     # also part of proofs.py check
```

## Adding a translated kernel

Keep the kernel a named function over enumerations, integers or fixed-size arrays, and
have the larger function call it. Add an `extract` line to [`rust/extract.sh`](rust/extract.sh),
run it, write the equality proof in `rust/AntecedentRust/`, and add a
`verified_implementation` check, naming the Rust items it covers, to the record. List the
kernel in the record's `operations`, run `python3 scripts/operation_records.py --write`, and
fill in the hand-written fields of its new operation record.

A kernel may be generic over a trait whose implementation is not translated (the framing
kernels append to any `FrameSink`; production passes a BLAKE3 hasher, the proofs a byte
log). A standard-library call with no Aeneas model goes in its own function, translated as
opaque (`--opaque`) and modelled by hand in `Extracted/<Kernel>/FunsExternal.lean`, which
`extract.sh` keeps across retranslation; the model is a trusted item of the record.
`EXTRACT_ONLY=<Kernel>` retranslates one kernel.

## Composition admission and execution

`Antecedent/Composition.lean` distinguishes the thirteen default operations and the
model-based interval group. `unmet_empty_iff` relates the ordered checks and their
supplies to declaration admission. `run_iff_legal` rules out skipping a refusal or
feeding a terminal report into the next operation. The empty sequence returns its
input law. The proof covers arbitrary lengths given the output facts at each step.
`replace_prefix` permits replacing any law-producing prefix by another with the
same admission facts and regime zero test. This preserves legality for every
fixed continuation, even with different histories and obligations. It says
nothing about equality of numerical results. The native test
`same_shape_admission_ignores_unit_evidence_and_values` varies declaration
identity and Gaussian values across the production specification groups.

`AntecedentRust/Admission.lean` proves agreement for the translated default kernel
and the model-based interval check **if the Rust facts represent the declaration**.
The finite replay exercises that projection and the selected output forms. It
cannot establish the adapter hypothesis for arbitrary Rust inputs. A method can
still refuse a concrete request after its declaration passes.

`sequence_obligations` describes the history of declared kinds. Production sorts
and deduplicates concrete obligations, so `resulting_kinds` gives the membership
property used for comparison. Neither proves discharge. Standing here measures
what can carry forward from the input. An operation's own evidence is handled
separately in `UnitEvidence.lean`. It proves ordered retention and a conditional rational
error bound for arbitrary step and join trees. Transfer and join inequalities are
hypotheses. This does not verify statistical premises or a Rust error implementation.

## Static linear compiler checks

[`Compiler/Semantics.lean`](Antecedent/Compiler/Semantics.lean) relates a resolved study
to the target, identification, statistical, evidence and physical layers. Its observation
is the scientific call before fitting. The model assumes a licensed functional. The
implementation records name exactly which production decisions have translations.

The native tests compile a binary effect on a supplied DAG. One checks the five layers
against the requested worlds and the sealed operation. The other replays every combination
of three changes to the handoff and nine adjusted cases. The latter include a fit
with a common cause, the causal Markov premise, and faults shared by both copies
of the product. World and contrast omissions fail at target binding. The adapter
checks the bound product, status, assumptions, factors, functional and method
against the identifier, estimator and logical plan at installation and dispatch.
A refusal is distinct from an unidentified scientific result. Lean checks the
fixture against its decision function.
Run the native tests separately from the proof build.

```bash
# From the repository root
bash scripts/test.sh dev -p antecedent --features development --lib -E 'test(planner::lowered::site_tests) | test(site_only_graph_identification_is_an_identified_linear_claim)'
# Regenerate only when the Lean cases change
cd assurance/proofs
lake build Antecedent.Compiler.HandoffCases
lake env lean --run CompilerCases.lean > ../../crates/antecedent/src/planner/lowered/handoff_cases.txt
lake build
```

## Stateful parts as transition systems

`Antecedent/LedgerMachine.lean` specifies the evidence ledger as a transition system: a state,
the seven operations named after `LedgerOperation`, the refusals named after the production
refusal details, and a step function. Its header says what is checked and what is not. The theorems
hold for operation sequences of every length (induction over the accepted steps) and are about
the specification only.

`LedgerTraces.lean` is a separate executable that enumerates operation sequences over small
alphabets, shortest first, and writes them with the specification's expected outcome after
every step to `traces/ledger_machine_traces.json`. The file's scopes state each alphabet and
length. Regenerating reproduces the stored file.

```bash
cd assurance/proofs
lake build                       # the specification and its theorems
lake exe ledger_traces           # rewrites traces/ledger_machine_traces.json
```

`assurance/adversarial/tests/ledger_machine_replay.rs` replays each listed sequence
through `EvidenceLedger::apply` and compares statuses and refusal details at every step. The
replay's scope is these finite sequences on this implementation; it proves nothing about other
sequences, and the proofs claim nothing about the Rust. It is its own record kind
(`trace_replay` on `ledger.machine_traces`), not a `machine_checked_proof`. It lives in the
assurance workspace, not in the engineering lane:

```bash
cargo test --manifest-path assurance/adversarial/Cargo.toml --test ledger_machine_replay
```

## Receipt dependencies

Each Lean check builds its declared roots and audits theorem names in those
imports alone. Receipts follow local imports transitively, including translated
modules and their opaque models. Literal file inclusions are bound too.
Unsupported import syntax fails closed. The project configuration, lockfiles,
toolchain pins and execution recipes remain shared inputs. Kani-only checks
have no dependency on the Lean model library. The broad campaign retains its
whole-tree guards. A changed input set requires a new earn.

## Finite replay receipts

The formal runner rebuilds each selected generator in the commit archive,
compares its bytes with the checked-in fixture, and runs an exact Rust test
selection. The receipt records the tool versions, runner, features, names and
pass count. A missing test or ignored result fails that record independently.
The ledger and composition checks compile the campaign's exact test files in
separate packages under `assurance/replay`. Their receipts bind the selected
package, shared workspace and lockfile, fixtures, and production dependency
closure including optional, build and target-specific dependencies. The two
facade lib tests keep the workspace source guard because they use cross-crate
fixtures and path modules. The campaign exercises the same tests. Its case results alone do not attest
fixture regeneration.

| Record | Generator | Bound |
| --- | --- | --- |
| `ledger.machine_traces` | `LedgerTraces.lean` | Five alphabets and prefixes in the proof record |
| `state.operation_traces` | `AreaTraces.lean` | Every one- and two-step word after each of four prefixes |
| `composition.declaration_traces` | `CompositionTraces.lean` | 14 groups on 126 declarations, all pairs and reachable triples |
| `compiler.handoff_traces` | `CompilerCases.lean` | The static linear case file and sealed operation comparison |

The composition generator writes one edge per group and declaration. The
Rust test expands the graph, compares every outcome and observes each carried
declaration before compression. `composition_methods.tsv` separately pins
request-time checks, coordinates, alignment and method metadata, including
methods outside the first-method fixtures. Review these entries against the
rule whenever a method changes. Updating the Rust matrix alone cannot change
the independent expectations.

## Retained artifact admission

Rust callers can use `antecedent::io::load_retained_artifact` with a facade decoder and
the independently saved identity of the original bytes. The binding refusal and the
decoder's refusal have separate variants. The loader's semantic expectations still
apply. The facade compatibility inventory lists older direct entry points that accept
bytes without this binding. The scanner checks additions against that inventory.

The Python semantic consumers take `retained_identity=` for the original container.
A claim, program, or result expectation continues to be checked separately. Retain the
container identity when the artifact is produced or first stored.

## Reviewing formal limitations

From the repository root, run `python3 assurance/limitations.py` for counts,
`python3 assurance/limitations.py --json` for the individual obligations or
`python3 assurance/limitations.py --owner FA-10` to inspect one assignment.
Use `--units` separately to compare units compiled from dispatch with the
generated unit index. Add `--json` to that command to see the observations
and freshness fields. A matching index establishes membership only.

The formal check rediscovers the obligations and compares their grouped
digests with `assurance/limitation_review.json`. To review a change, compare
the affected JSON output before and after the edit, including production
bindings and evidence. Investigate removed obligations and changed owners.
Only after reconciliation, write the output of `--checkpoint` to a temporary
file and replace the checkpoint on success. A checkpoint records the review
boundary. It supplies no tests, proofs, units or positive verdicts.

An assignment indicates work still requiring review. One property can appear
in a proof, an operation, a historical review and an execution observation.
These counts therefore cannot be added to estimate the number of defects.
Closing an owner requires removing it from the open work policy and providing
a supported disposition for every remaining obligation. The executable checks
do not parse planning documents.
