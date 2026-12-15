# ADR 0029: Operation assurance: proof route and operation records

Machine-checked properties of Antecedent are worth most when they hold of the Rust that
runs, not only of a model of it. Every verified operation is described with the same
fields: inputs, output, premises, transformation, justification, implementation,
obligations and limitations. Descriptions are attached to the operations themselves, not
kept in a second model of the library that can drift from it.

## Proof route

- **Aeneas with Charon is the primary route.** Kernels that are pure functions over
  enumerations, integers and fixed-size arrays are translated from the production Rust
  (`assurance/proofs/rust/extract.sh`), and Lean proves the translation equal to the
  specification in `assurance/proofs/`, so the specification's theorems hold of the code.
  When a kernel's decision is inline in a larger function, it is extracted into a named
  function the larger function calls, with unchanged behaviour.
- **Kani is the second route**, for properties of code with standard-library collections,
  byte arrays or hashing that Aeneas cannot translate. Harnesses live in
  `assurance/proofs/kani`, a separate workspace that calls the public API, so no published
  crate gains a `cfg`, dependency or build script. Hashes are stubbed with arbitrary
  values, so a proof uses no property of the hash. A Kani check of a private kernel with
  no public entry point waits until declaring `cfg(kani)` in the crate is worth a
  bookkeeping rebind of every record.
- **Verus and Creusot are not adopted.** They verify code written for them (functions in a
  verification macro with its derives, or code annotated with contracts), which would put
  verification syntax, a dependency and a second compiler into published crates. Users
  carry no proof overhead.
- **Stateful parts are specified as transition systems in Lean.** The evidence ledger, then
  reuse of a prepared analysis and artifact seal and load, are specified in Lean 4, the proof
  tool already pinned. No tool that needs Node or a JVM is adopted, because the toolchain
  stays small, and because Lean gives induction where a bounded checker does not.
  - Invariants are proved on the specification for operation sequences of every length. The
    specification abstracts identities to small values and states which implementation
    details it abstracts away (canonical digests, shared storage). Its operation names are
    the names of the production operations.
  - A Lean program enumerates every operation sequence up to a stated length over a stated
    small alphabet, shortest first, and writes them as a trace file kept in the repository.
    Regenerating the traces reproduces the stored file, and because enumeration is shortest
    first the first failing trace is minimal in length. A Rust test replays each trace
    through the production entry point and compares statuses and refusal codes.
  - A proof about the model and a trace replay are different kinds of record and neither
    lists the other's checks. The proof's scope is the model only. The replay's scope is
    these finite traces on this implementation, with the length and alphabet bounds stated.
    Sampled sequences, where used, are a third and weaker kind and are labelled as sampled.
    A replay never implies a proof, and a proof on the model never claims the Rust.
- `assurance/proof_records.toml` names which route each check used. A Lean proof about a
  specification, a Lean proof about the translated Rust and a Kani proof are separate kinds
  of check and are never reported as one.
- The Aeneas Lean library builds on Mathlib, and CI fetches the Mathlib build cache; the
  proofs can also be rebuilt from source. `assurance/proofs/toolchain.toml` pins every tool
  version, and changing one makes every assurance record stale until its checks run again.

## Operation records

An operation record is a computed view over the layers of a lowered program where one
exists, and a described kernel function otherwise. It stores nothing the program already
determines.

- One record per verified operation lives in `assurance/operation_records.toml`. A
  verified operation is one that an assurance record lists in its `operations`.
- A record is keyed by the operation's existing identity, its defining Rust path. `file`
  and `item` (a `scripts/rust_items.py` locator) attach it to the code, as
  `assurance/identity/identity_sites.toml` attaches identity sites. Every field points at
  an existing item, refusal token, assurance record, test, plan route or support unit; no
  new operation vocabulary is introduced.
- Fields are generated wherever a source already holds the fact, and hand-written only
  where none does.
  - `justification`: every check of every assurance record listing the operation, with its
    kind, tool and theorem or harness names, and whether the check's digest binds the
    operation's item. Verification tests are resolved at their operation. Kinds stay
    separate and are never merged into one "verified" label. Identity and standing
    annotations explain the reviewed property. They cannot supply a producer,
    verification link, support unit or verdict. Derive production reachability from
    executed code and direct formal bindings from the checks. Entry into a function
    does not establish that the test asserted its result. For published outputs,
    ADRs 0031 and 0032 govern the compiler and execution evidence.
  - `implementation`: the canonical public path and facade re-exports, the compiled-path
    disposition (`assurance/support/compiled_path.toml`), the plan route with its support
    unit and entry (`assurance/support/compiled_units.toml`) and the assurance records
    whose digests bind the item.
  - `inputs`, `output`, `transformation`: from the capability record of the operation's
    support unit when the operation is a plan route; written by hand for kernel functions.
    For a compiled operation, hand-written text for these fields is refused.
  - `premises`: hand-written, each naming the token (reason code, refusal variant or
    refusing call) the operation refuses or restricts with when the premise fails, which
    the checker finds in the item. A premise the operation cannot check says why
    (`unchecked`). A premise may name the adversarial or unit tests that remove it.
  - `obligations`: what the output carries to its users, each naming the identifier it is
    carried in, found in the item. These are the static `carried_in` entries for the runtime
    obligations of ADR 0022: the record declares which obligations the operation's output
    carries and the mapping it applies to their bindings, and the runtime obligations on a
    claim are the instances. An operation whose output carries obligations without a declared
    mapping is refused unless the record declares that it preserves coordinates.
- An empty list field needs a stated reason (`empty.<field>`).
- `scripts/operation_records.py` regenerates the generated fields (`--write`) and checks
  (`check`) that every verified operation has a record, every record describes a verified
  operation, every reference resolves, an assurance check that binds an operation's item
  lists the operation, and the generated fields are current. `--self-test` feeds it
  deliberately broken records.
- A record never raises a result's standing and makes no measurement claim. An obligation
  is discharged only by a checked rule or valid evidence, never by the existence of a record
  or proof.
- The record does not store the item's token digest. The assurance records bind it, and
  `check` fails for a verified operation whose item no check binds (`bound_by = []`), so
  editing a verified operation stales an assurance record. An operation a proof only models
  is bound through the check's `model_items`, and the record states the binding is to a
  model (`binds = "model"`).
- The bound artifact loader forms that `acceptance.retained_artifact` covers are described
  through `load_expecting` and `bind_retained_artifact`, not one record each.

## Operations justified by tests

A record that publishes no result is a unit only if the compiler lowers it (ADR 0032).
Many of the other operations are exercised by tests rather than proofs, and a record may be
justified by those tests as a kind distinct from a proof check.

- The record names the tests by selector in `tests`: `unit:<file>::<test fn>` for a Rust
  `#[test]` and `python:<file>::<test fn>` for a Python test function. The check fails for
  a selector that names no test, names an unknown kind or is listed twice.
- An operation is described when an assurance record lists it in `operations` or when its
  record names at least one test. A record with neither is refused.
- Each selector becomes a generated justification entry of kind `test`. It names the test
  and carries no tool and no digest binding the item. Proof checks keep their own kinds,
  tools and bindings, listed beside it. An operation justified by tests alone has
  `bound_by = []` and states that no proof covers it.
- A test that passes shows that the operation behaves as the test states in the cases it
  runs. It discharges no obligation and never raises a result's standing.
