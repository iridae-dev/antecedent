# Worklist for this branch

## Contents

1. [Purpose and how to use this file](#1-purpose-and-how-to-use-this-file)
2. [Orientation for a new developer](#2-orientation-for-a-new-developer)
   - [Crates](#21-the-crates-in-dependency-order) · [One capability through the compiler](#22-one-capability-through-the-compiler-aggregateobservation) · [The assurance model](#23-the-assurance-model-in-a-page) · [Build and test](#24-how-to-build-and-test-here) · [Conventions](#25-conventions-a-newcomer-will-trip-on)
3. [State of the branch](#3-state-of-the-branch)
4. [Decisions](#4-decisions)
   - [Made (D1 to D32)](#made) · [Open (none)](#open)
5. [The work](#5-the-work)
   - [5.0 Order of work and freeze milestones (M)](#50-order-of-work-and-freeze-milestones-m)
   - [5.1 Part one: scientific state and contracts (S)](#51-part-one-scientific-state-and-contracts-s)
   - [5.2 Part two: external models (X)](#52-part-two-external-models-x)
   - [5.3 Part three: predictive laws (P)](#53-part-three-predictive-laws-p)
   - [5.4 Part four: composition (C)](#54-part-four-composition-c)
   - [5.5 Formal work for composition (F)](#55-formal-work-for-composition-f)
   - [5.6 Assurance wiring (W)](#56-assurance-wiring-w)
   - [5.7 Python (Y)](#57-python-y)
   - [5.8 Documentation (DOC)](#58-documentation-doc)
   - [5.9 Size limits from the execution context (L)](#59-size-limits-from-the-execution-context-l)
   - [5.10 Defects and prior-release fixes (B, FX)](#510-defects-and-prior-release-fixes-b-fx)
   - [5.11 Branch operations (BR)](#511-branch-operations-br)
   - [5.12 Builds and checks in order (V)](#512-builds-and-checks-in-order-v)
   - [5.13 After the prior release locks (AL)](#513-after-the-prior-release-locks-al)
   - [5.14 Compiler correctness (CC)](#514-compiler-correctness-cc)
   - [5.15 Formal compiler correctness (FC)](#515-formal-compiler-correctness-fc)
   - [5.16 Formal coverage and corrections (FA)](#516-formal-coverage-and-corrections-fa)
   - [5.17 Build efficiency (BE)](#517-build-efficiency-be)
   - [5.18 Decision programs (DN)](#518-decision-programs-dn)
   - [5.19 Data lineage, forking paths and families (DL)](#519-data-lineage-forking-paths-and-families-dl)
6. [Appendices](#6-appendices)
   - A. Scope check against the roadmap (deliverables, between releases, retroactive reach)
   - B. Roadmap exit conditions and the items that cover them
   - C. Inventories (law-carrying types and distribution producers; operations and implementations; chain-shaped provenance records; refusal codes; measurement accessors; formal artefacts; identity-site registry)
   - D. Working notes: vocabulary mapping, code gaps, [C-1 law design](#d3-c-1-common-law-representation) and [C-2 plan design](#d4-c-2-plan-graph)
   - E. Glossary
   - F. Map from the earlier worklist's items to item ids

## 1. Purpose and how to use this file

This file is the working record of everything in flight on this branch: what is decided, what is
written, what is built, what is owed, what is known to be wrong, and for each piece of work what
it changes, what it reuses, what finishing it looks like and how to check it. It is written so
that a developer with the repository, this file and nobody to ask can choose an item and carry
it through.

- `ROADMAP.md` is the plan. It says what the release is for and carries no state. This file
  carries the state.
- Antecedent is a compiler and evidence-aware runtime for causal, predictive, and decision
  science. The test every item is held to: a user combines capabilities in ways nobody
  anticipated, and only the science may prevent it.
- The file is updated in the same commit as the work it describes. A mark changes when the
  work reaches it, not per package of work. It is deleted before the branch merges to `main`.
  Nothing in the repository reads it (no gate, script, test or record), and nothing in the
  repository may start to.
- Every item names the existing mechanism it extends, with its path, or says "new" and why. A
  new type, table or record kind that overlaps an existing one is a defect that has to be
  justified (D16). The known cases where this branch built a parallel structure that has to be
  folded back are items C-14 to C-17 and appendix C.1.
- Items are grouped by the four parts of the release in `ROADMAP.md` and by cross-cutting
  groups. Follow the dependency fields across groups and milestones. Each group opens with the roadmap
  sentences it serves, the exit conditions it has to satisfy and a dependency sketch.
- Each item has one id that never changes and is never reused. Decisions are `D<n>` and open
  decisions are `O<n>`; both keep their numbers.

### Status marks

| Mark | Meaning |
|------|---------|
| `[ ]` | Not started |
| `[~]` | In progress, with completed checks and remaining scope recorded under the item |
| `[w]` | Written, never compiled |
| `[b]` | Compiles and its engineering tests pass |
| `[r]` | Reached through the compiler as a registered unit, composing with other operations |
| `[p]` | Reachable from Python in Python idiom |
| `[a]` | Assurance wired: registries, identity sites, proofs or campaign cases where owed |
| `[x]` | Done: all of the above that apply |
| `[!]` | Known wrong; must change |
| `[?]` | Blocked on a decision listed under "Open decisions" |

A combined mark such as `[b][p]` counts under each mark. The count table is in section 3.

### Item layout

```
### <id> <title>
Status: <marks> · Depends on: <ids or none> · Required for completion: <ids> · Required before assurance: <ids> · Blocks: <ids or none>
- What:        the change, concretely
- Why:         the rule, decision (D-number) or roadmap sentence it serves
- Extends:     the existing mechanism with its path, or "new" with the reason
- Where:       files, types and functions to change or add; the analogue to copy
- Done when:   observable acceptance: tests (lane and assertion), gates, registrations, Python parity, mark reached
- Notes:       decisions taken, traps, known wrong turns, open questions, size in counts
```

Sizes are given in counts (producers, records, files), never in time.

## 2. Orientation for a new developer

Everything below was read from the repository at the commit this file is committed on.
`git grep` the names to find them.

### 2.1 The crates in dependency order

The workspace (`Cargo.toml`) has 23 library crates and the Python binding crate. Each crate
depends only on crates above it in this list.

| Crate | Owns |
|-------|------|
| `antecedent-core` | Identifiers, schemas, assumptions, provenance, `ExecutionContext` (budgets, memory limit, cancellation), canonical encoding and digests (`CanonicalWriter`, `SemanticDigest`), the support gate (`support_gate::require_supported`), the generated refusal registry (`reason_details.rs`, `reason_code!`), the recalculation stage model (`recalc.rs`). |
| `antecedent-test-support` | Shared test helpers; not published. |
| `antecedent-contract` | Claim envelopes and standing, the evidence ledger (`evidence_ledger/`), obligations (`obligation.rs`, `evidence_obligation.rs`), the propagation-chain rule (`propagation_chain.rs`), external and provider contracts (`external.rs`, `provider_law.rs`), mechanism composition, observation-query evidence semantics, the quantity vocabulary (`quantity.rs`). |
| `antecedent-graph` | Graph types (DAG, ADMG, CPDAG, PAG, temporal), separation and traversal. |
| `antecedent-kernels` | Borrowed views and scalar and optimized numerical kernels. |
| `antecedent-learn-burn` | Optional neural-network provider for `antecedent-learn`. |
| `antecedent-data` | Causal data views, Arrow adapters, the surrogate-index data kernel (`surrogate.rs`). |
| `antecedent-expr` | Arena-backed symbolic IR for estimands. |
| `antecedent-stats` | Statistical kernels, regression, linear algebra, and the law kernels: `result_law/` (declared laws), `conformal.rs`, `joint_law/`, `propagation_chain/`. |
| `antecedent-identify` | Identification: backdoor, front-door, IV, ID/IDC, temporal. |
| `antecedent-prob` | Distributions, columnar posteriors, priors, inference backends. |
| `antecedent-state` | Incremental causal state, invalidation, sufficient statistics. |
| `antecedent-discovery` | PC, GES, LiNGAM, NOTEARS, FCI, the PCMCI family, Bayesian graph posteriors. |
| `antecedent-learn` | Prediction contract and nuisance learners. |
| `antecedent-model` | Structural causal models, mechanisms, composition (`compose/`), state-space (`statespace/`, `lgssm.rs`), `aggregate.rs`, `reconcile.rs`, `observation_query.rs`, transport kernels, temporal rollout. |
| `antecedent-counterfactual` | Abduction, action, prediction. |
| `antecedent-attribution` | Anomaly, distribution-change, root-cause and Shapley attribution; `variance_budget.rs`. |
| `antecedent-io-core` | Estimator-free artifact container, wire types, digests, codecs, artifact consumers (`*_artifact.rs`), generated data tables (`data/`), the measurement readout (`unit_measurement.rs`). |
| `antecedent-design` | Design ranking and the decision layer: the demand seam (`decision_evaluation.rs`), `law_vocabulary.rs`, `law_carriage.rs`, `law_demand.rs`, the composition bundle (`composition_bundle/`). |
| `antecedent-estimate` | Frequentist and Bayesian estimators for identified effects. |
| `antecedent-validate` | Refuters, sensitivity, and `predictive_assessment/` and `conformal_interval.rs`. |
| `antecedent-io` | Versioned artifact containers and wire types built on `antecedent-io-core`. |
| `antecedent` | The facade and the compiler: planner, lowering, support model, analysis routes (`analysis/`), prepared studies. This is the analysis surface. |
| `python` (`antecedent-py`, module `antecedent._native`) and `python/antecedent` | The Python binding crate and the Python package. |

Two further directories matter. `assurance/` holds every record and proof (section 2.3).
`contract/` holds the refusal registry and the hand-maintained producer and consumer tables.
Kernel crates are kernel API and are free to change signatures; the facade and the Python
package are the supported surface (ADR 0032).

### 2.2 One capability through the compiler: `AggregateObservation`

`AggregateObservation` is the program cell for conditioning a composed linear-Gaussian model on
values of linear aggregates and on intervals; its unit is `structural.aggregate_observation`. It
is the template: a new operation follows the same layers, and each layer below names the file to
open and the analogue to copy.

1. **Contract tables and evidence semantics.** `crates/antecedent-contract/src/observation_query.rs`
   holds the evidence types (`AggregateEvidence`) and `check_continuous_evidence`, which rejects
   blank, repeated, unknown, non-finite and inconsistent evidence. Refusal details are rows of
   `contract/reason_details.toml` (family `observation_query`); `scripts/generate_reason_details.py`
   generates `crates/antecedent-core/src/reason_details.rs`, and code names the generated
   constants (`reason_details::observation_query::REQUEST_UNSUPPORTED`), never string literals.
   Reason codes are in `contract/reason_codes.toml`.
2. **Kernel.** `crates/antecedent-model/src/observation_query.rs`
   (`condition_law_on_aggregates`, `condition_joint_on_aggregates`) computes the conditional law.
   Kernels return typed errors and know nothing of units.
3. **Program family and cell.** `crates/antecedent/src/analysis/lowering/program_families.rs`
   holds one row per family (`AggregateObservation => Structural;`). The `program_families!`
   macro generates the `PlanRoute` variant (`lowering/registry.rs`) and the `ProgramCell`
   variant (`planner/lowered.rs`) with their stable names and families. A row is never renamed
   and rows keep their order, because the name is written into claim ids, seals and manifests.
   `lowering/program_families_tests.rs` has a row per cell that the generator test checks.
4. **Lowering.** `crates/antecedent/src/analysis/supplied_terminal.rs` is the shared lowering for
   programs over evidence a caller supplies: `TerminalSpec` states the six layers and `lower`
   seals them into a `LoweredProgram`. The cell-to-reading table in that file
   (`Reading::MonteCarlo` for this cell) is one place a new cell is listed. The route's calling
   code is `PreparedMechanismComposition::observe_aggregates` and `seal_compiled` in
   `crates/antecedent/src/analysis/observation_query.rs`, which build the wire query and select
   the cell, plan id (`observation.aggregate_query.v1`), functional and reading.
5. **Planner and admission.** A program-family cell does not go through the matrix planner. Its
   route name resolves to a unit through the lowering registry (`canonical_unit!` in
   `lowering/`), and `gate_program` in `crates/antecedent/src/analysis/program_handle.rs` is the
   support gate: a release build refuses a route whose unit is not supported or has none; a
   development build runs it and records what a release build would refuse. A support decision
   never enters a program identity. Matrix cells (the other kind of route) are admitted from
   generated data (`crates/antecedent/data/matrix_admission.rs`); a program family is admitted
   from `crates/antecedent-io-core/data/unit_admission.rs`.
6. **Statement.** `crate::support::statement! { operation: PlanRoute::AggregateObservation, states: "...", refuses: [...] }`
   beside the code (`crates/antecedent/src/support/statements.rs`, ADR 0034). The unit's claim is
   composed from statements; nothing else states a claim.
7. **Unit stamp and publication.** `ProgramPublication::finish` (`program_handle.rs`) closes the
   gate and, under the `evidence-trace` feature, records the unit, the interval method and
   whether a product was returned. `finish_without_interval` and `finish_without_product` say
   what the route did not publish. A result carries its unit; `measurement()` reads the unit's
   records (section 2.3).
8. **Artifact and consumer.** The wire is `ObservationQueryWire::GaussianAggregateOutcome` in
   `crates/antecedent-io-core/src/observation_query_artifact/wire.rs`; the artifact seal,
   replay and `consume` are in `observation_query_artifact.rs` beside it. The facade entries are
   `ObservationClaim::export`, `ObservationClaim::from_artifact` and
   `consume_observation_query_artifact` (`analysis/observation_query.rs`). A consumer retains
   the expected identity independently of the bytes and recomputes.
9. **Registration tables** (all but the first are generated or checked by a script):
   - `assurance/support/capability_records.toml`: the capability record (`[[record]]`,
     `id = "structural.aggregate_observation"`) with evidence family, owners, identity inputs,
     wire changes, refusals with remedies, routes, fixtures, `inference_outputs`.
   - `assurance/verification/provenance/structural.aggregate_observation.toml`: the method
     provenance record (papers, deviations, test sources).
   - `assurance/support/generated/capability_units.toml`, `unit_identity.toml`,
     `route_behaviour.toml`, `surfaces.toml`, `assurance/unit_index.json` and
     `crates/antecedent/src/support/units_generated.rs`: generated.
   - `assurance/identity/identity_sites.toml`: one row per place a collection is canonicalized
     (here: aggregates and the terms of each aggregate row), classified `set`, `multiset` or
     `ordered` with a check on the production function.
   - `engineering/test_registry.toml`: a row per test file, and the suite map line of the
     consolidated target (`crates/antecedent/tests/suite_map.txt`).
10. **Generators.** `python3 scripts/generate_compiled_units.py` (unit constants and the unit
    list), `scripts/generate_support_matrix_docs.py` (admission, standing and measurement
    standing data under `crates/antecedent-io-core/data/` and `crates/antecedent/data/`),
    `scripts/generate_method_provenance.py`, `scripts/generate_python_api_pages.py`,
    `scripts/unit_index.py`. `python3 scripts/check_generated.py` (also the `generated-files`
    gate) fails when any file is not current. Never edit a generated file by hand.
11. **Tests.** Engineering: `crates/antecedent/tests/observation_query_aggregates_engineering.rs`
    (registered, in the consolidated `suite_engineering_*` targets). Verification: none yet; the
    capability record lists the owed fixtures (closed-form Schur complement, refusals, replay).
    A verification test declares its unit with `antecedent::evidence_unit!("capability",
    "structural.aggregate_observation")` and is ignored in the default lane.
12. **Python.** `python/src/observation_query_api/aggregate.rs` (PyO3 function
    `observation_query_observe_aggregates`), the stub in `python/antecedent/_native.pyi`, the
    Python function in `python/antecedent/observation_query.py` (wire building, `resolve_execution`,
    `native_controls`), and `python/tests/test_observation_query_aggregates.py`. Python mirrors
    the capability in Python idiom (D-level rule, section 2.5), not the Rust names.

A new operation therefore touches, in order: contract evidence and refusal registry rows; the
kernel; one program-family row; a lowering call and a statement; the publication gate; a wire
form and consumer; the capability record, provenance record, identity-site rows and test
registry rows; the generators; engineering tests; Python.

### 2.3 The assurance model in a page

- **Unit.** Derive each operation and admitted input shape from the compiler (D18,
  ADR 0032). The method owns independent verification and provenance. Demonstrate handling
  of each admitted shape (D26). A plan carries the units it uses. Matrix cells and program
  families are entry points, never an enumeration of valid plans.
- **Engineering tests versus verification tests.** An engineering test shows the software does
  what it says; it never counts as verification. A verification test runs a unit's compiled route
  and compares what it publishes with a value that does not go through the route (hand value,
  closed form, pinned external reference); it declares its unit with `evidence_unit!` and is
  `#[ignore]`d with the reason that routes it to the verification lane (ADR 0042). A test handed
  a result credits only the unit whose output it independently checks.
- **Support is verification alone.** A unit is supported when it has a recipe and a current
  verification record. A development build runs unsupported routes and reports what a release
  build would refuse; a release build refuses with a typed reason.
- **Provenance record.** A machine-readable record per substantive algorithm
  (`assurance/verification/provenance/<unit>.toml`): papers, deviations, test sources. It is read
  by the licensing gates, so it is evidence, not documentation.
- **Measurement.** How a published output performs on synthetic data with known truth, at a stated
  design (coverage for intervals; scoring for points and decisions). A unit that publishes a
  product owes a current measurement record; a missing record refuses in a release build; what a
  record says never refuses, widens or relabels an answer (ADR 0031). `Measurement::of_unit` in
  `crates/antecedent-io-core/src/unit_measurement.rs` reads the generated standing and the coverage
  records for a unit; results return it from `measurement()` (81 accessors, appendix C.5).
- **Fuzz and adversarial.** Fuzz targets (`assurance/fuzz/fuzz_targets`, 70) cover parsers, graph
  and artifact surfaces. The adversarial campaign (`assurance/adversarial/adversarial_campaign.toml`:
  617 cases, 421 mutations) runs cases against production code and applies deliberately introduced
  faults; each mutation names the cases that must catch it (`caught_by`). Surface records are
  earned per surface with `scripts/surfaces.py`.
- **Formal.** `assurance/proofs/`: Lean specifications (`Antecedent/*.lean`), Rust kernels
  translated by Charon and Aeneas (`rust/`, extracted from `extract.sh`: Standing, Transform,
  Revalidation, Support, Framing) with equality proofs, Kani harnesses (`kani/`, 15 in 5 files)
  and the trace enumerators (`LedgerTraces.lean`, `AreaTraces.lean`). `assurance/proof_records.toml` (15
  records) states each proposition, its scope, its trusted base and its checks; a proof about a
  model, a proof about translated Rust, a Kani check and a trace replay are separate kinds of
  check and never one label. `assurance/identity/identity_sites.toml` (557 sites) and
  `standing_sites.toml` (393 sites) list every place identity is canonicalized or standing is set,
  with the check that covers it.
- **Owed, earn, carry.** A record binds the inputs of the code it ran. When a bound input
  changes the record is flagged and its unit is owed. It is cleared by the cheapest sufficient
  step: output equivalence, a written judgment, or a re-earn (a fresh run). A carry is one span
  from the earn commit to the commit the record is claimed current at; there is never a chain
  (ADR 0031). Records are earned on a development machine and committed with the change.
- **What gates read.** CI and the release gate check that records exist, state their scope,
  match their code and came from checks that ran. They never run verification or measurement,
  never read prose, and never read this file. `gates.py run --section static` reads source only;
  `--section records` checks record currency.
- **Evidence for this branch.** Verification, fuzz, adversarial and formal records are carried
  from the prior release where the code under them is unchanged. Measurement records are
  re-earned on this branch (D19).

### 2.4 How to build and test here

Heavy jobs run one at a time; the machine has a budget of about eight cores; builds are slow
and a full workspace build is long, so choose the narrowest command that covers the change.

- **Dedicated target directory.** Set `CARGO_TARGET_DIR` to a directory of your own outside the
  repository for each worktree or branch you build. A shared target directory leaves stale
  `rlib`s and baked-in absolute paths across worktrees. Prune it after a round; disk has filled
  more than once.
- **Type-check.** `cargo check --workspace --exclude antecedent-py --all-targets`. The binding
  crate needs a shared-libpython interpreter: `PYO3_PYTHON=<python/.venv interpreter> cargo
  check -p antecedent-py --tests`.
- **Rust engineering tests.** `bash scripts/test.sh dev -p <crate> --test <target>` (or `--lib`)
  runs one target with cheap compilation. `bash scripts/test.sh rust ...` runs nextest with the
  engineering filter (registered verification and measurement tests excluded;
  `.config/nextest.toml` is generated by `python3 scripts/evidence_audit.py rust-engineering-filter --write`).
  Run Rust tests through `scripts/test.sh`: it builds with an optimized test profile and bare
  nextest is several times slower. Most integration files are compiled into consolidated
  `suite_NN` targets (`scripts/consolidate_tests.py`, listed in `tests/suite_map.txt`).
- **Doctests.** `bash scripts/test.sh docs`.
- **Python lane.** `bash scripts/test.sh python` syncs the locked environment, rebuilds the
  extension (always the release profile; a debug extension fails `test_build_profile.py`) and
  runs pytest without verification, acceptance and simulation markers. `bash scripts/test.sh
  python-test tests/<file>.py -q` runs pytest against the extension already built. Lint: `bash
  scripts/gate_python_lint.sh` (ruff, ruff format, mypy).
- **Script lane.** `bash scripts/test.sh scripts` runs the script tests in their locked
  environment; skips and empty selections fail.
- **Everything engineering.** `bash scripts/test.sh engineering` (script tests, Rust tests,
  doctests, optional-feature tests, Python). It runs no verification assertion and measures
  nothing.
- **Generators and currency.** After a change that moves registries or generated data, run the
  generator (section 2.2, item 10) and then `python3 scripts/check_generated.py` (or
  `--only NAME`). `python3 scripts/gates.py list` shows every check; `python3 scripts/gates.py run
  --section static` reads source only. Individual gates: `python3 scripts/gate_compiled_path.py`
  (and `--audit-rust`), `python3 scripts/check_test_registry.py`, `python3 scripts/gate_refusal_sites.py`,
  `python3 scripts/check_retained_artifact_loaders.py`, `python3 scripts/gate_evidence_closure.py`.
- **Digest audits.** The `rust_execution_*` scripts pin digests of reviewed Rust texts that audit
  tests compare (`scripts/rust_execution_digests.py`, `engineering/rust_execution_digests.json`).
  A change to a pinned text fails the audit until the text is reviewed and the pin adopted.
  `scripts/bind_review_digests.py` binds review digests of Python-parsed texts; those depend on
  the Python patch version (`ast.unparse` differs; bind with the pinned version family, see
  `assurance/proofs/python-version`).
- **Public API snapshots.** `bash scripts/gate_public_api.sh --write` after a public item of a
  published crate changes; commit the diff. Prefer `pub(crate)` or `#[doc(hidden)]` plumbing.
- **Formatting.** Format only the files you changed with `rustfmt` and the repository's
  `rustfmt.toml` (edition 2024; never pass `--edition`, which rewrites imports); CI checks
  `cargo fmt --all -- --check`, so run a full format check before the branch is pushed.
- **Examples and notebooks.** Run with `MPLBACKEND=Agg`; scripts that run them set it (windows
  pop up otherwise).
- **Lean, Aeneas, Kani.** `cd assurance/proofs && lake build`; `cd assurance/proofs && lake exe
  ledger_traces` rewrites the trace file; `AENEAS_DIR=~/.cache/antecedent-verifiers/aeneas python3
  assurance/proofs.py run` earns formal receipts and `python3 assurance/proofs.py check` reads them
  (pinned tool versions in `assurance/proofs/toolchain.toml`). The adversarial replay is
  `cargo test --manifest-path assurance/adversarial/Cargo.toml --test ledger_machine_replay`.
- **What is slow.** Full workspace builds; the Python extension build; Lean with Mathlib; Kani
  harnesses; mutation runs (disposable worktrees); anything that earns.
- **What must never be run casually.** `bash scripts/test.sh` with no lane (engineering, then the
  owed verification, then the owed measurement); `bash scripts/test.sh verification|measurement`;
  `bash assurance/measurement.sh`; `python3 assurance/proofs.py run`; `python3 scripts/surfaces.py
  earn`; `scripts/adversarial.py run --mutations`; the trace and earn scripts
  (`scripts/evidence_earning.py`, `scripts/evidence_links.py run`); `scripts/gate_release.sh` and
  `scripts/gate_release_candidate.sh` (the promotion gates). They earn or write records, take
  long, and need a clean committed tree. Do not run them before the work they depend on has
  landed and a dependency freeze is declared; edits between a trace and an earn invalidate the
  earn.

### 2.5 Conventions a newcomer will trip on

Each has its reason.

- **No version or workstream labels** (no "3.2", "A1", step or batch names) in file names,
  identifiers, comments, commits or records. The repository is read by people who do not know the
  plan; history lives in git, and tags preserve it. Branch names and the roadmap's release names
  are the only exceptions, and this file is deleted before merge.
- **Commit messages** have a summary in the form `type(scope): what the commit does` with no
  version in the scope, a body that says why, and a DCO sign-off (`git commit -s`). Never a
  `Co-Authored-By` line. The sign-off is checked in CI for every non-merge commit.
- **Merge commits name the work** (`-m "Merge <what the branch delivers>"` with `--signoff`), never
  `Merge branch worktree-agent-...`.
- **ADRs are edited in place** and cited only from documentation (`adr/README.md`): one
  specification per area, no superseding records, no history in the file. Code, scripts, tests
  and records state the rule they need instead of a number. Before writing a new ADR, extend the
  record that owns the subject.
- **Gates read code, data, generators and records, never prose.** Documentation can say anything
  without moving a gate. Files that look like documentation can still be evidence: provenance,
  parity and claim pages are read by licensing gates, and a provenance record cites test files by
  path. `grep` the readers before moving or deleting one (for example
  `python/tests/test_producer_consumer_matrix.py` is cited by the `*_bundle_recomputation`
  provenance records).
- **Generated files come only from their generators.** A hand edit is overwritten and fails
  `check_generated.py`.
- **Engineering tests never count as verification.** Verification derives from the sources
  (hand values, closed forms, pinned external references run as black boxes; ADR 0008, 0042).
  A shared helper between a verification test and a measurement assay is avoided so the assay's
  record does not move when the test does.
- **No hard-coded size limits.** Bounds come from `ExecutionContext` budgets and the memory
  limit unless the science dictates one; an assay scores a claim at its design and never tiles
  the supported range to make a band pass.
- **Plumbing is `pub(crate)` or `#[doc(hidden)]`.** Only compiled capabilities are public; the
  public API snapshots show every change. A kernel the facade re-exports is a deprecated wrapper
  toward a compiled replacement.
- **Python semantic parity, not API mirroring.** Every capability is reachable in Python in
  Python idiom. A fix to Rust routing, parameters or deprecations keeps Python parity.
- **Semver inside 3.x.** New variants and functions are allowed; no new fields on public structs
  that are not `#[non_exhaustive]`; break semver only where keeping it makes things substantially
  worse. Deprecations name their compiled replacement and are removed in 4.0.
- **Never refuse where support can be earned.** Withholding an interval or marking a path
  unsupported removes a feature. Fix the method, however large; document only genuine
  impossibilities with the scientific reason. A refusal is `scientific` (a premise is missing),
  `engineering` (well typed, no code path: a defect) or a resource or standing condition (ADR 0049).
- **No hand-maintained verdicts.** Support status comes only from the support model; lists of
  supported pairings are the thing the closure rule forbids.
- **Never rewrite pushed history.** This branch is pushed; no amend, rebase or reset. Fix forward.
  Brief every helper the same way. Never discard uncommitted changes you did not author.
- **Worktrees are sibling directories** (`~/Desktop/antecedent-<name>`), never under
  `.worktrees/`: repository-wide scripts walk into nested checkouts. Remove a landed worktree
  and delete the merged branch.
- **One heavy job at a time.** Cargo, Kani, Lean and maturin run strictly in sequence; earn and
  calibration runs are never concurrent; check for orphan processes, load and swap.
- **A defect that also exists in the prior release** is fixed in an isolated, cherry-pickable
  commit prepared first (D14).
- **Measurement content never refuses or alters an answer; existence of a current record is
  required of a unit** (D15).
- **Keep the description exact:** "a compiler and evidence-aware runtime for causal, predictive,
  and decision science", never "causal-inference library".

## 3. State of the branch

Facts verified against the repository are stated plainly. Figures copied from the earlier
worklist and not re-run are marked "(recorded, not re-run)".

**Branches and history**

- This file is the handoff document of `3.2.0`. The branch is pushed and history is never
  rewritten (fix forward).
- Three feature branches are merged on the tip (`--no-ff`, each with its own merge commit):
  the observation routes (`c2c5e023e5`: replay of observation-query artifacts under their claim's
  family, the decode memory lease in the Python receipt consumer, the assessment-scope Python
  tests moved, the law algebra as doc-hidden kernel entries, the safer `--write --audit` pin
  mode), the conformal operation (`4857741bcc`: five compiled conformal units admitted by
  declaration, local law types folded into the stats declared law) and the provider routes
  (`578b661ffe`: the provider composition interval under its own unit, provider-law verification
  under a unit, plan identity built from the plan, scoped lint allows). Program cells added at
  the end of the table in the order observation (none), conformal (five), provider (two); no
  existing cell, unit id, program identity or artifact identity moved (the unit identity table
  gained seven rows). The conformal interval artifact and its wire were never in the prior
  release. Fixes on top are separate commits.
- The prior release line (`3.1.0`) is merged at its final tip, `82aa33e404`. The earlier merge
  of it is `c0651a0e74` (from `2c4e336f18`); the final merge is `5ff555e5c1`. It brought 17
  commits: evidence records and generated files, one four-line `evidence_unit!` declaration on
  `four_period_sequential_dr_interval_matches_the_forward_score_and_replays`
  (`crates/antecedent/tests/longitudinal_regime_route.rs`; present once after the merge) and a
  change to `crates/antecedent-io-core/src/support_graphless_data.rs`.
- Worktrees: this branch; `decision-outcome-guard` and `ledger-reuse-standing` hold the fix
  branches for the prior release, whose commits are on the prior release (B-1 to B-3, BR-11).
- The compiled routes for the nowcast (`temporal.nowcast`), law reconciliation
  (`propagation_chain.law_reconciliation`) and the decision over declared laws
  (`propagation_chain.declared_law_decision`) are committed (`48223cbab1`, `35aab71423`,
  `621d13ea6c`). `evaluate_declared_law_decision` is removed; `compile_declared_law_decision`
  and `CompiledDeclaredLawDecision::execute` replace it. Commit `48223cbab1` ends its message
  body with a stray line ("Signed-off-by lines follow."); history is not rewritten.

**Builds and tests**

- On the tip after the three merges (`cargo check --workspace --exclude antecedent-py --all-targets`
  and `cargo check -p antecedent-py --tests` clean): the Rust engineering lane ran 18,616 tests;
  three failed and are fixed (the matrix recipe table, a declared claim-demand name, a provider
  test fixture that could not verify). Doctests pass. The script lane ran 1,339 tests; it fails on
  the two docs-publication tests (the notebook execution record); the 81 `test_rust_execution_*`
  failures were the 24 stale pins of W-27, cleared by restoring the reviewed `enter_family` body
  (no pin adopted); three other failures it found are fixed (W-15). The Python lane ran 10,640 tests, three failures fixed, 155 skipped.
  `check_test_registry.py`, `gate_compiled_path.py`, `gate_lint_allows.py`,
  `check_python_surface.py` and `rust_execution_digests.py --check` pass.
- `check_generated.py` on the tip: 17 of 18 entries current (an earlier run on the merged tree also failed `claim-inventory`, `docs/capabilities.md` stale; regenerated). `release-claims` fails because
  `release/release_snapshots/v3.1.0.toml` does not exist (a release-time snapshot the prior
  line has not written; AL-2). `verification-coverage` lists no unit: the twelve units of W-21 are credited by
  their tests. The twelve units have bound provenance records (W-32); their verification record is owed (an earn, not
  run here; W-21) and so is their measurement (AL-5).
- Verification tests merged on the tip (not earned): the conformal tests (`531c3fe299`), the temporal tests (`afef41b14a`) and the provider tests (`52b50d9421`), with the reference scripts, stored values and bound provenance records of the twelve units of W-21 and W-32. `cargo check --workspace --exclude antecedent-py --all-targets` compiled them without a fix. Sanity run (development build, no record written): 26 of 29 tests pass; the three failures are one defect in the provider composition path (W-33). No production source changed in this merge: the diff since `a73a3169c5` touches no `crates/*/src` or `python/antecedent` file, only registered tests, reference scripts, records and generated data.
- The slowest engineering test took 194 s after `a73a3169c5` (was 635 s, W-30). `ruff check` is clean (W-31); `ruff format --check` passes (W-36).
- Checks run after the merge of the verification test branches (development build, this tip): `cargo check --workspace --exclude antecedent-py --all-targets` clean; the new verification tests run once each (W-21: 26 of 29 pass, three fail on W-33); `check_generated.py` 17 of 18 (only `release-claims`, AL-2); `check_conformance_references.py`, `check_test_registry.py`, `gate_compiled_path.py`, `rust_execution_digests.py --check` (table current, no stale pin, none adopted), `gate_lint_allows.py` and `verify_provenance_citations.py` (724 DOI citations, none unresolved) pass; `ruff check` clean, `ruff format --check` fails on 52 files (W-36), mypy not separately reported; Python tests of the files touched by the lint commit and the conformal and provider work (provider composition, recalc, twins interference, joint panel, robust receipts, named family measurement, predictive assessment, conformal interval): 116 passed; script tests for the registry, evidence audit, verification tests, producer closure and execution digests pass (run through the locked script environment). The full engineering lane was not rerun: the merge added tests, records and generated data and no production source.
- No Lean, Kani, Aeneas, clippy, verification-lane or measurement run has happened on this
  branch. Registered verification and measurement tests are not part of the engineering lane.
- The `rust_execution` audit tests do not interfere (W-23): one combined unittest run of all
  modules reports 187 tests, all passing, and `rust_execution_digests.py --check` is current.
- Builds use a dedicated target directory that is deleted after use; the next build is a full
  one and runs alone (V-5). The public interval method `declared_law_quantile` is new (the provider
  interval; X-4).

**Evidence**

- The version change owes every verification record. Records stay owed until the prior release is
  fully earned and locked; then the release branch is merged in and one carry is made from its
  final earn commits (AL-3). Owed records are not a blocker before then.
- Owed on the twelve units of W-21: the verification earn (the tests are written and ran once as a sanity run; all pass since W-33) and measurement (AL-5). No execution-audit pin is stale.
- Measurement records are re-earned on this branch (D19). Verification, fuzz, adversarial and
  formal records are carried where the code under them is unchanged.
- The final merge of the prior release inherited its verification, fuzz, adversarial and formal
  records as it earned or carried them (the supplied-input sensitivity tests, the policy value,
  tradeoff decision and analysis result surfaces, the formal receipts), its measurement files as
  they are, the final text of its release notes (`docs/release-notes/v3.1.0.md`, supported block
  frozen with the repository's own freeze step) and its gate review and handoff. The unit
  index, support tables, compiled-unit tables, claim inventory, supported bounds, verification
  test list, deprecation list, surface tables and the draft blocks of `v3.2.0.md` are
  regenerated for the merged sources. This branch's measurement is re-earned here. The prior
  release's own measurement is still owed there (3,045 items in 1,308 groups, to be earned
  by a colleague); a later merge can take those records for units whose code this branch does not
  change.
- Provenance records: 838 files in `assurance/verification/provenance/`; 157 are
  `propagation_chain.*` (17 of them `*_bundle_recomputation`), 9 are `composition.*` (appendix
  C.3).
- Registry sizes at the tip: `identity_sites.toml` 557 sites (996 collections); `standing_sites.toml`
  393 sites; `compiled_path.toml` 1,972 table entries; `reason_details.toml` 3,666 details under 184
  codes; `producer_consumer.toml` 35 producers, 8 consumers, 280 cells, 47 refusals; `limits.toml` 175
  entries; adversarial campaign 617 cases and 421 mutations; 70 fuzz targets; 19 proof records; 15
  Kani harnesses in 5 files; 5 Aeneas kernels; 771 `support::statement!` invocations.

**Items per mark.** The table is recomputed from the `Status:` lines of the items in section 5.
A combined mark counts under each mark it contains. Method:
`grep -c '^Status:.*\[<mark>\]' WORKLIST.md` per mark, over item lines only.

| Mark | `[ ]` | `[~]` | `[w]` | `[b]` | `[r]` | `[p]` | `[a]` | `[x]` | `[!]` | `[?]` |
|---|---|---|---|---|---|---|---|---|---|---|
| Items | 131 | 25 | 0 | 41 | 8 | 12 | 12 | 123 | 4 | 0 |

Items: 327 in total, including separately tracked milestones. By group: M 8, S 17, X 15, P 27, C 68, F 9, W 36, Y 18, DOC 4, L 7, B 4, FX 2, BR 12, V 11, AL 5, CC 9, FC 12, FA 18, BE 18, DN 11, DL 15.


## 4. Decisions

### Made

Every decision says where the rule is written. "Draft" in the earlier worklist meant the working
design for ADR 0049, which now holds the rule where noted. Where a row says "to fold", the
record named still has to be edited (DOC-4).

| # | Decision | Recorded in |
|---|----------|-------------|
| D1 | Internal sub-kernels have no independent unit key. D18 distinguishes the declared operation (for example reconciliation) from its implementation helpers. Verify the operation and demonstrate its admitted shapes. A shared implementation does not require verifying every consuming chain. | `adr/0032-units-derived-from-the-compiler.md` (unit rule) |
| D2 | Pinned references: `hierarchicalforecast` for minimum-trace reconciliation, MAPIE for conformal intervals, R `sensitivity` for Shapley effects unless a Python reference exists (availability not yet checked; P-15) | `adr/0049-predictive-laws.md`, "Pinned references" (line 330) |
| D3 | An obligation's bound coordinate is typed data in an optional wire section. Scope text is a plain label | code (`4be997aa25`); `antecedent-contract/src/obligation.rs` |
| D4 | Composition is closed: any result that carries a law is a valid input wherever a law is required. Admission reads declarations, never a list of supported pairings. Only science refuses | ADR 0049 "Composition" |
| D5 | Units: per operation, and per link. A link is an operation at each input shape its science admits. Chains are not enumerated. See "Reading of D5"; sharpened by D18 | to fold into ADR 0032 (DOC-4) |
| D6 | Standing propagates. A result's record shows, per contributing operation, whether it is measured, and names what made the whole unmeasured. See "Reading of D6" | to fold into ADR 0049 (DOC-4) |
| D7 | A class of graphs whose members disagree yields a set form: one law per member, with only member-quantifying operations | ADR 0049 (set form, lines 68 and 116 to 121) |
| D8 | Counts reconcile by conditioning by default; minimum-trace under a declared normal approximation is available when the analyst declares it | ADR 0049 (operations table, line 401) |
| D9 | A forecast with no initial state returns the family indexed by state; a decision over it requires a state law | ADR 0049 (operations table line 392; line 583) |
| D10 | One regime coordinate on a law declaration; its identity includes the intervention schedule | ADR 0049 "Coordinates" (line 49) |
| D11 | Stack weights carry to another population under an obligation; refit where target validation rows exist | ADR 0049 (operations table, Stack row, line 367; carriage under obligation unverified) |
| D12 | Rolling-origin error rows are a derived ledger source with per-origin lineage; overlap is checked per origin | ADR 0049 (line 279, per-origin overlap) |
| D13 | The project is described as "a compiler and evidence-aware runtime for causal, predictive, and decision science" everywhere | `31ae8d23f2` |
| D14 | Fixes for defects that also exist in the prior release are isolated, cherry-pickable commits and are prepared before other work | section 5.10 |
| D15 | Measurement of compositions (was O10). Measurement is a method's calibration record, not a measurement of the user's quantity: a unit is required to have a current record, and what a record says never refuses or alters an answer. A result, a prepared study and a plan return the trail of per-unit records, one type, with run-dependent entries marked at prepare time. Composed error by total variation and the conformal reset are additions where existing records support them; no unit owes a new record and no gate asks for one. No measurement on demand. Standard textbooks are acceptable sources for elementary results. Taking the continuous law's record for a per-draw pushforward is deferred and not planned | `adr/0031-unified-evidence-records.md`, "Measurement of composed statements" (`b9bb8e2bd7`, `44d66035fd`, `1063812b22`); provenance draft `assurance/verification/provenance-draft-composed-measurement.toml`; C-53 to C-63 |
| D16 | This release is architectural generalization and capability expansion; it does not reinvent. Every item names the mechanism it extends, or says "new" with the reason. A parallel structure built beside an existing one is folded back into it (C-14 to C-17, appendix C.1) | this file; `ROADMAP.md` 3.2 "Composition" |
| D17 | Composition is generalization, so the retroactive work on existing capabilities (the scope-check items) is first-class and sits in the group of its concept, not in a tail list. Two items carry design risk and get a design review before any parallel implementation: unifying probability representations without losing scientific meaning (C-1), and generalizing the planner to a graph (C-2). The earlier requirement that every existing chain identity and artifact stays fixed is withdrawn by D30 | this file |
| D18 | Units. A unit is one operation at one input shape. A chain is never a unit. A method the literature defines as one method is one unit however many steps it runs. A composed interval is a unit at its own coordinate. A direct record of a chain never makes the chain a unit. Work (a): the chain-shaped units are restated as operations at the input shape their tests exercised, decided per record for the 157 `propagation_chain.*` and 9 `composition.*` provenance records, and verification carries only for independently checked outputs at that shape (C-43 to C-50). Work (b): reconciliation is one operation and one unit whether declared inside a nowcast plan or applied afterwards, so the nowcast unit as written is split (C-51) | `adr/0032-units-derived-from-the-compiler.md`; `ROADMAP.md` 3.2 "Units" |
| D19 | Measurement is re-earned on this branch. Verification, fuzz, adversarial and formal records are carried where code is unchanged. Prior-release measurement is still owed on that line and may be earned there by a colleague. The measurement work: attach existing records to every contributing operation; report whether each ran inside its measured design; preserve records and limits through composition; never imply individually calibrated operations establish composed calibration; compute composed error by total variation and the conformal reset only where records support it (an addition, not an exit condition). No measurement on demand and no new record kind | D15; `adr/0031-unified-evidence-records.md`; C-53 to C-63 |
| D20 | Formal closure of composition rests on four things. (i) The rule is stated in Lean. (ii) The admission kernel, small pure Rust, is machine-checked through Aeneas and Charon (the primary route). (iii) Every operation is replayed against the Lean rule on production code, with seeded faults caught and minimized counterexamples kept. (iv) The structural properties are proved: aggregation is an exact linear map, reconciliation is a projection that fixes every coherent law, a conformal interval's guarantee depends only on ranks under its premise, and only conditioning and reweighting can amplify incoming error. Numerical correctness of each kernel is a later release; in this release it is established by independent verification of the methods at exercised shapes | `ROADMAP.md` 3.2 "The proof targets"; F-1 to F-9 |
| D21 | **Admission logic stays small, pure and separate from operation bodies.** If it grows into the bodies or takes effects, it stops being extractable by Aeneas and the admission kernel can no longer be checked against the Lean rule. Reviewers reject changes that put admission decisions inside kernels, I/O, planners or generated code, or that make the admission functions depend on more than declarations and requirements | `ROADMAP.md` 3.2 "The proof targets"; F-2 |
| D22 | Compile shared machinery once where semantics agree. Producers supply declarations. Existing compatible consumers require no new implementation, and composing existing operations requires no new executor. Share preparation, orchestration, evidence traversal and inspection. Specialize for scientific distinctions or measured performance. Use measured dependencies to narrow recompilation, including changes to derived standing. Preserve identities, artifact bytes, authority, formal correspondence, public behavior and representative runtime performance. | D16, D21 and section 5.17. Fold the durable rule into ADR 0011 with the benchmark work. |
| D23 | Pages that describe only the earlier shape, and the paragraphs under the project description, are rewritten at the end of the branch, once the composition and measurement-trail work has landed (was O3, option b) | this file; DOC-1 |
| D24 | Obsolete bound keys in `assurance/support/capability_records.toml` are removed in the same pass as the limits work that turns fixed maxima into budgets (was O8, option a) | this file; L-6 |
| D25 | The roadmap is amended only for the plan-level items: the declared-law and plan-graph machinery as a whole, and statement-level standing with the measurement trail as assurance of a new kind. Numerical verification of the predictive kernels, checkpoint and cancellation for long-running operations, budgets in place of fixed maxima, the prior-release fixes and the scope accessor stay release hygiene recorded here (was O11, option c) | `ROADMAP.md` (amendment owed); this file |
| D26 | Shapes (was O9, option a). An input shape is a compatible shape of the declared law: the class of admitted declared laws that agree on every attribute that changes what the operation computes (form, reading, basis, set or single, alignment). Coordinates, evidence identities and obligations never make a shape. Verification belongs to the method and is earned once at a verified shape; every other shape owes handling evidence, which is an exact, checkable relation shown by a cross-shape agreement test (finite draws under the `MonteCarlo` class, never "in the limit"), or else the shape is a different method and its own unit. Handling evidence is verification evidence only; a measurement record never transfers across shapes | `adr/0032-units-derived-from-the-compiler.md`, `adr/0042-hand-value-assertions-for-route-units.md` |
| D27 | Composed measurement (C-53) accepted by the owner with corrections from the review: the conditioning factor `2 Lmax / Zc` holds for any bounded nonnegative weight with positive computed evidence (derivation from the triangle inequality and the bounded-function bound gives `3/2 Lmax / Zc`), so conditioning on an event has factor `2 / P_hat(A)`; only exact values of continuous coordinates and unbounded weights have none; the regret bound uses each action's own composed error (`2 max_a osc(u_a) E_a`); the product sum needs product form, not independent evidence; a stack needs bounds only for components with positive weight; a record covers every law of its form only by a stated invariance, otherwise the law-class parameters are design observables. The rule concerns measurement records only; results compose by the mathematics of their operations | `adr/0031-unified-evidence-records.md`; `assurance/verification/provenance-draft-composed-measurement.toml` |
| D28 | Assessment scope (was O2). Semver is not at issue: `PredictiveAssessmentMeta` is in `antecedent-io`, kernel API the facade does not re-export. Every newly produced assessment seals its scope at production (it is derivable from the spec and identity); `None` survives only when decoding artifacts written without one, which attest nothing for a law-bound use. `PredictiveScope` folds into the declared-law coordinates instead of being a third scope type. Check ADR 0002's format-version rule when the scope becomes always present | this file; C-18 |
| D29 | B-4 is not a defect of the prior release (was O4): there the caller's regime label was the contract and nothing contradicted it; it surfaces only once laws need affirmative provenance for a reading. On conversion, a caller's explicit action-world declaration is the affirmative provenance: interventional reading, carried as an obligation; with no declaration the reading is unstated and an interventional outcome input refuses it with supply assume. No cherry-pick (D14 does not apply) | `adr/0049-predictive-laws.md` (meaning labels); B-4 |
| D30 | The earlier chain formats (retained records, deferred drafts, lowered programs) are retired: a chain is a plan with the plan's identity and one wire format. A reader refuses an earlier format with a typed reason naming the conversion; there is no translation at the format boundary and no projection back. Conversion is a one-way step outside the reader that keeps kernels, arithmetic and RNG order. A prior-release patch line carries the conversion once the new format is frozen (BR-12). Records bound to changed identities are owed and carried forward under the format-change rule, never a forced full re-earn | `adr/0049-predictive-laws.md` (The plan, Acceptance 3); `adr/0002-artifact-encoding.md` (Format version); `ROADMAP.md` 3.2 Composition |
| D31 | Earlier chain checks (the chain-shaped provenance records and their tests) are converted to compositions of declared laws. Each keeps verification credit only for an operation output it compares independently at that operation's shape; otherwise it stays as an executed diagnostic case of the shapes it exercises, compared with the predicted outcome, conferring no support and earning no record | `adr/0032-units-derived-from-the-compiler.md`; `adr/0049-predictive-laws.md` (Acceptance 3); C-43 to C-50 |
| D32 | The "acceptance matrix" is named the generated compositions (was O6, option a, as built): every ordered pair of operations and the triples the specifications make reachable, each with its predicted outcome; one set read by the formal replay (F-4) and by the engineering check that execution agrees with the specifications. It decides no support and earns no record. The file keeps its path, `contract/composition_acceptance.json`, because proof records bind it | `adr/0049-predictive-laws.md` (Acceptance 2) |
| D33 | An enclosure is a node kind of its own beside the set form. The assumption envelope and the robust decision compute per-draw lower and upper values: a continuum of laws that cannot be enumerated, so they are not a set-form family of members. The set form keeps class members; an enclosure carries bounds and its own operations (range of a mean, bound on a probability, dominance) | `adr/0049-predictive-laws.md` (The plan); `docs/architecture/plan-and-study-container.md` |
| D34 | A replicate node holds a sub-plan: the sub-plan's identity enters the parent's identity, it runs on the same executor (no second runner), replicate rows are seeds, not draws, and its size is bounded by the execution budgets. It carries reruns of a whole plan per bootstrap replicate | `adr/0049-predictive-laws.md` (The plan) |
| D35 | One saved-study format, made by combining the two existing ones: the compiled study (CAUSAL frame, retained invariant, catalog of inline or external role bodies, sealed claim) and the composition bundle (typed graph of embedded and reference nodes with upstream digests and per-kind verifiers), which already share `catalog_role.rs` and its kind inventory. A prepared study is exported as one `study` container holding the plan, seals, statements outside identity, optional node values, source content and, during migration, embedded per-family artifacts. It replaces `compiled_study_v1`, which a reader refuses with a reason naming the conversion; no released stable reader keeps opening it. It is the only file format: everything that leaves the process (a result's or plan's `export()`, a bundle, a compiled study) is a study container, and `ant.load` reads only it. The compiled-study and bundle kinds and every per-family file kind are superseded; a per-family encoding survives only as the payload of an embedded node until its operation becomes a native node (C-67), and the bundle's node vocabulary becomes node kinds after the producers move (C-68) | `adr/0002-artifact-encoding.md` (Format version); `adr/0049-predictive-laws.md` (The plan); `docs/architecture/plan-and-study-container.md`; C-66, C-67, C-68 |
| D36 | `python/antecedent/propagation_chain.py` and the chain natives are deleted with the earlier formats, not shimmed; the plan idiom covers them (Python semantic parity) | C-64 |
| D37 | The standalone nowcast and law-reconciliation routes run as single-node plans on the shared runner. Their program identities, work and memory quotes and nowcast refusal shape change to the plan's, and law reconciliation gains the admission check it lacked; records bound to the changed identities are owed and re-earned once with the rest | `adr/0049-predictive-laws.md` (The plan); BE-7 |

**Reading of D5** (confirmed by the owner). Because admission reads only what an input declares,
an operation behaves the same for every producer that declares the same thing. So the thing to
verify is an operation at each distinct input shape it admits: the form, and whichever of
reading, basis, set-or-single and alignment change what the operation computes. That set is
finite and comes from the operation's specification. It is not the set of chains, which is
unbounded. The declaration bookkeeping (how coordinates, reading and obligations change) is
deterministic and is checked for every pair of operations by the generated compositions (D32), which is an
engineering check and earns no record.

**Reading of D6** (with D15 and D18). Preserve each contributing unit's evidence and
design limits. Explain breaks in applicability from declared effects. A preserving map
retains source attribution only. No composition earns coverage, verification or a record.
An interval method may have its own record at its coordinate. Return composed error or a
reason separately. Derive compatibility from declarations without producer pairings.

O5 is resolved by C-2. Existing chain identities and artifact bytes were compatibility
requirements until D30 retired the earlier chain formats. O7 is resolved by C-1. Unordered categorical and finite joint laws use the
table form, and point-evaluated values stay on the scoped scoring path.

### Open

None. O1 was never used; O10 was decided as D15; O3, O8 and O11 as D23, D24 and D25; O2, O4,
O6 and O9 as D28, D29, D32 and D26. D33 to D37 settle the planner and container design.

## 5. The work

Use the item fields for scheduling. Group sketches show selected paths. A suffix such as
Y-16a identifies a separately checkable milestone. The two optional fields are omitted
when empty. All three kinds of prerequisite run from the named item to this one.

- **Depends on** requires the named implementation or check at the mark needed to start
  (usually `[b]`). A completed milestone is reusable while its parent remains open.
- **Required for completion** allows work now. Finish the named integration or check
  before closing the item. Existing marks record progress and do not waive later checks.
- **Required before assurance** applies only to final checks, trace, carry or earn for
  affected inputs. Earlier engineering and independent scopes can proceed. A recorded
  mark stays historical if a change requires revalidation.
- **Blocks** lists the reverse of all three item relationships. Read the consuming
  field for timing and scope. D and O references are decision conditions in section 4.
  Ranges are inclusive. Check reciprocity and topologically sort the union when editing.

Common acceptance for any item that adds or changes an operation, so item entries do not repeat
it: a statement beside the code (`support::statement!`); refusal details in `contract/reason_details.toml`
(never string literals); registered engineering tests (`engineering/test_registry.toml`); a
capability record and a provenance record when it is a unit; identity-site rows for any new
canonical encoding; generated files regenerated; the Python route in Python idiom; and no
mention of a version or workstream in any name. The marks `[r]`, `[p]` and `[a]` are reached only
when those are true.

### 5.0 Order of work and freeze milestones (M)

The dependency fields record what an item needs before it can start. They do not record what a
later item changes underneath one already finished. Three contracts sit under almost every item:
the law (representation, identity, wire), the operation (refusals, limits, result shape and
trail) and the execution path (shared executor, trail traversal, native bridge). An item built
before they are fixed is reworked each time one moves. The milestones below fix them first and
order the rest after them, matching the order of work in `ROADMAP.md` 3.2. A milestone is a
separately checkable item; the items it names depend on it or are required for it, as the
fields say.

```
M-1 law contract -> M-2 operation contract -> M-3 one execution path
M-3 -> M-4 capabilities on the path -> M-5 composition closure and units -> M-7
M-3 -> M-6 formal correspondence -> M-7 build consolidated -> M-8 evidence earned once
```

While M-3 is open, capability breadth in `law_plan/*` and the decision programs are paused,
except what BE-7 needs to demonstrate on (nowcast, reconciliation). Formal work that reads only
specifications (F-5, S-1 receipts) and items with no contract exposure fit anywhere.

### M-1 The law contract is fixed
Status: `[ ]` · Depends on: C-66, C-15, C-18, C-37, W-24 · Blocks: C-65, M-2, FA-10, FA-11, W-3, W-9, BR-12, C-64
- What: one representation of a declared law, one identity encoding for a law and a plan (including the source, enclosure, replicate and embedded node kinds), and one saved-study container schema (C-66). Every operation derives its output declaration through `LawDeclaration::derived`; one provider identity type; every new assessment seals its scope.
- Why: D16, D28, D30. Every later item reads these; a change to any of them after operations are built on it moves identities, fixtures, bindings and tests of every operation already built.
- Extends: `antecedent-stats/src/result_law/declared.rs` (`DeclaredLaw`, `LawDeclaration`), the plan graph of C-31 and its version-5 payload, `ProviderObjectIdentity`.
- Where: the items named in Depends on.
- Done when: those items are `[x]`; the identity encodings and the container schema are declared frozen in this file; the identity fixtures are regenerated once. The chain fixtures convert under C-64, which builds on this milestone and on the shared path.
- Notes: identity-depth work (FA-10, FA-11, W-3, W-9) waits for this milestone because it tests the encodings this milestone changes.

### M-2 The operation contract is fixed
Status: `[ ]` · Depends on: M-1, C-54, C-58, C-65, L-1, L-3, L-4, L-5, L-6, L-7 · Blocks: M-3
- What: what any operation can raise, carry and return is fixed: refusals classified (C-39), resource bounds from execution budgets (L group), the measurement-trail type and the no-composed-calibration wording on result shapes (C-54, C-58), and an executor that runs the generated compositions from fixtures generated from the specifications (C-65).
- Why: D4, D15, D22. An operation built before this has its refusals, limits and result shape rewritten afterwards; with it, an operation is its specification, kernel, statement and registrations.
- Extends: `contract/reason_details.toml` classes, `ExecutionContext` budgets, `unit_measurement.rs`, `contract/composition_acceptance.json`.
- Where: the items named in Depends on.
- Done when: those items are `[x]`; a new operation added in a test fixture needs no code beyond its specification, kernel, statement and registrations to be admitted, refused with classified reasons, bounded by budgets and exercised by the executor against every operation it can meet.
- Notes: driving engineering refusals to zero (C-40) needs the capabilities on the path and belongs to M-5.

### M-3 One execution path
Status: `[ ]` · Depends on: M-2, BE-2, BE-7, BE-10, BE-8, Y-16b, BE-9, C-55, C-56, C-61 · Blocks: M-4, M-6, P-5, P-6, P-7, P-8, P-12, P-15, P-16, P-17, P-18, P-19, P-22, P-23, P-24, X-5, X-6, X-8, X-9, X-11, X-12, X-14, DN-1, DN-3, DN-4, DN-6, DN-8, BE-12a, DL-5, DL-9, DL-10, DL-11
- What: shared input resolution, resource checks, retention, recalculation and result assembly (BE-7), one trail traversal with results, prepared studies and plans returning the trail (BE-10, C-55, C-56, C-61), and one native bridge with one Python preparation lifecycle (BE-8, Y-16b, BE-9).
- Why: D22. Every capability of M-4 otherwise carries its own executor, binding and trail code, each to be replaced.
- Extends: `crates/antecedent/src/analysis/{law_plan.rs,execute/,prepared/}`, `unit_measurement.rs`, `python/antecedent/law_plan.py`, `_preparation.py`.
- Where: the items named in Depends on; demonstrated on nowcast and reconciliation.
- Done when: those items are `[x]`; two existing operations run on the shared path with unchanged identities and results; a new combination of existing operations runs in Rust and Python with no new executor, PyO3 entry or trail code.
- Notes: until this milestone, capability breadth in `law_plan/*` and the decision programs (DN) are paused except what BE-7 needs to demonstrate on. Work already written stays and is moved onto the path afterwards.

### M-4 Capabilities on the path
Status: `[ ]` · Depends on: M-3, C-64, C-67, P-5, P-6, P-7, P-8, P-12, P-15, P-16, P-17, P-18, P-19, P-22, P-23, P-24, P-27, X-5, X-6, X-8, X-9, X-10, X-11, X-12, X-13, X-14, Y-10, Y-11, Y-12, Y-14, Y-16, C-41 · Blocks: M-5, C-43
- What: the predictive, external and Python capabilities land on the shared path, each accepting and emitting declared laws and entered in the table of operations; the generated compositions execute across them (C-41); one compiled study combines them (P-27, Y-14).
- Why: the roadmap's predictive-laws and external-models exits; D4.
- Extends: the shared path of M-3.
- Where: the items named in Depends on.
- Done when: those items are `[x]`, or carry the marks their group requires; the roadmap exits of the predictive-laws and external-models parts hold.
- Notes: the group sketches in 5.2, 5.3 and 5.7 give the order inside this milestone.

### M-5 Composition closure and units
Status: `[ ]` · Depends on: M-4, C-68, C-36, C-40, C-42, C-43, C-44, C-45, C-46, C-47, C-48, C-49, C-50, C-51, C-52, C-63, W-3, W-9, W-13 · Blocks: M-7
- What: every law-producing capability rechecked against the fixed contracts and closure of carriage (C-42), pairing tables retired (C-36), zero engineering refusals on composition paths (C-40), identity sites for every encoder (W-3, W-9), no scientific route outside a unit (W-13), and the units derived once from the final compiler, with the earlier chain checks converted (C-43 to C-52, C-63; D26, D31).
- Why: the composition exits; D18. Units restated before the operations reach their final shapes are restated again.
- Extends: `assurance/support/compiled_path.toml`, the compiled-unit generators, the provenance records.
- Where: the items named in Depends on.
- Done when: those items are `[x]`; nothing chain-shaped is a unit; no pairing table and no engineering refusal on a composition path remains.
- Notes: the producers C-19 to C-29 are `[x]` under the earlier identities and wire format; C-42 rechecks them.

### M-6 Formal correspondence on fixed boundaries
Status: `[ ]` · Depends on: M-3, BE-12a, FA-10, FA-11, FA-12, FA-13, FA-14, FA-15, FA-16, FA-17, FA-18, FC-4, FC-5, FC-6, FC-9, FC-10, FC-11, FC-12, F-6, F-7, F-8, F-9 · Blocks: M-7
- What: correspondence of declarations, admission, obligations, ledger dependence, artifact acceptance, measurement transfer and replay with the code that runs (FA-10 to FA-18), the compiler-correctness theorems (FC-4 to FC-12), generated adversarial cases and reviewed mutations (F-6 to F-9), on production boundaries kept pure (BE-12a).
- Why: the proof targets; D20, D21. Correspondence proved against boundaries that later move is re-proved.
- Extends: `assurance/proofs/`, `assurance/proof_records.toml`, `assurance/operation_records.toml`, the adversarial campaign.
- Where: the items named in Depends on.
- Done when: those items are `[x]`; a seeded fault in admission, standing or obligation propagation is caught and its minimized counterexample kept.
- Notes: starts at M-3 and runs beside M-4 and M-5. F-5 and the remaining S-1 receipts read only specifications and fit anywhere.

### M-7 Build consolidated and baselined
Status: `[ ]` · Depends on: M-5, M-6, BE-12b, BE-13, BE-14, BE-15, BE-16, BE-17 · Blocks: M-8, V-6, V-7, V-11, AL-3, C-62
- What: consolidation after the mixed study, the expensive compilation units restructured, duplicate test and evidence builds removed, final performance baselines and the readiness check (BE-12b to BE-17).
- Why: D22; ADR 0011. Evidence earned before the build is consolidated binds inputs that then move.
- Extends: the BE group.
- Where: the items named in Depends on.
- Done when: those items are `[x]`; the performance baselines are recorded and the readiness check passes.
- Notes: no evidence run before this milestone.

### M-8 Evidence earned once
Status: `[ ]` · Depends on: M-7, V-6, V-7, V-11, AL-1, AL-2, AL-3, AL-4, AL-5, C-62, X-15, BR-5 · Blocks: BR-10
- What: Lean, traces, Aeneas and Kani (V-6), the verification lane of affected targets (V-7), identity, fuzz and adversarial records (V-11), then, after the prior release locks, its final tip merged (BR-5), the one carry (AL-1 to AL-4), the provider records (X-15), measurement re-earned (C-62) and coverage of every new interval (AL-5).
- Why: D19; evidence binds the code it ran, so it is earned once after that code is fixed.
- Extends: the earn, carry and measurement mechanisms of ADR 0031.
- Where: the items named in Depends on.
- Done when: those items are `[x]` and the records gates are green.
- Notes: BR-10 (delete this file) follows.

### 5.1 Part one: scientific state and contracts (S)

Roadmap sentences served: "Transition rules for creating, withdrawing and superseding evidence
and for which evidence is current, with selected invariants verified against the Rust ledger."
"Rules for when a prepared analysis may be reused after branching, retargeting, rebinding data
or changing an assumption." "Rules for artifact identity, replay, and current versus historical
authority." "Machine-readable obligations on scientific contracts, and rules for keeping,
discharging or passing on unresolved premises when operations compose." "A state-machine
specification in Lean 4 ... A Lean program enumerates every operation sequence up to a stated
length over a stated small alphabet, and a Rust test replays each one against production code
and compares statuses and refusal codes. They cover evidence changes, preparation and
retargeting, artifact export and acceptance, identity changes, reuse after a dependency
changed, and composition of compatible and incompatible quantities." "Minimized counterexamples
kept as permanent regression tests."

Exit conditions (roadmap "Done when" 1 to 6): withdrawn evidence cannot regain authority
(S-6, S-13); reuse after a dependency change is rejected (S-5, S-11); a composition keeps its
unresolved premises and rejects incompatible meanings (S-14, S-12, F-1); selected invariants
proved and every sequence replayed (S-1, S-2, S-7 to S-12); a seeded fault is caught (S-13);
proved properties are kept apart from finite traces (S-3).

```
S-4 (decide scope) -> S-1 -> S-2 -> S-3
                     S-1 -> S-5 -> S-8, S-11
                     S-1 -> S-6 -> S-9, S-10
S-14 -> S-15 -> S-16
S-7 (enumerator over many machines) <- S-2, S-8..S-12 ;  S-12 <- F-1
S-13 <- S-7
```

### S-1 Evidence ledger specification in Lean
Status: `[b]` · Depends on: S-4 · Blocks: C-33, S-2, S-3, S-5, S-6, V-6
- What: the Lean model of the evidence ledger, with the corrected reuse rule and the refusal rule stated as proved, and its proof record. The loss of a source joins every parent it names, wherever the child sits.
- Why: roadmap "Transition rules ... verified against the Rust ledger"; done 1 and 4.
- Extends: `assurance/proofs/Antecedent/LedgerMachine.lean` (1,855 lines), `Framing.lean`, `Revalidation.lean` and the existing proof record `ledger.machine_invariants` in `assurance/proof_records.toml`. Not new.
- Where: `LedgerMachine.lean` (`LedgerOperation` at line 116: add, update, replace, withdraw, supersede, revalidateDownstream, combine; `Synthesis.evidenceReuse` at line 103; `step` at line 529; `Reaches` at line 1298). Rust side: `crates/antecedent-contract/src/evidence_ledger/{ids,ledger,operation,overlap,refusal,source}.rs` (`LedgerOperation` at `operation.rs:316`).
- Done when: `cd assurance/proofs && lake build` passes with no `sorry`; `python3 assurance/proofs.py run` earns the `ledger.machine_invariants` receipt and `python3 assurance/proofs.py check` passes; the formal-receipts gate (`python3 scripts/gates.py run --section records`) is green for it.
- Notes: the header records the disposition of each abstraction. `lost_parent_refuses_child` and `withdrawn_parent_refuses_child` cover a child that is not the newest source, and a loss that is a withdrawal or a supersession, replacement or update. A parent named twice is refused. The package builds and the receipt is earned again when this proof changes. `proofs.py check` is not green: other proof records still owe receipts, so this item stays open.

### S-2 Trace file regenerated
Status: `[x]` · Depends on: S-1 · Blocks: S-3, S-7
- What: regenerate `assurance/proofs/traces/ledger_machine_traces.json` from the Lean enumerator and make the Rust replay pass on it. The recorded state is that the file is stale and at least 22 sequences diverge (recorded, not re-run).
- Why: done 4: every sequence up to a stated length and alphabet is replayed with the same statuses and refusal codes.
- Extends: `assurance/proofs/LedgerTraces.lean` (271 lines) and the replay test `assurance/adversarial/tests/ledger_machine_replay.rs`; the file today has three scopes: `sources` (alphabet 10, length 4), `results` (alphabet 8, length 5) and `refusals` (alphabet 21, length 3).
- Where: `cd assurance/proofs && lake exe ledger_traces`; campaign cases `ledger.machine_trace_file_lists_every_sequence` and `ledger.machine_traces_replayed` in `assurance/adversarial/adversarial_campaign.toml`.
- Done when: the replay test passes against the regenerated file; the two campaign cases pass; each diverging sequence is explained as a Lean or Rust defect and fixed (fix forward).
- Notes: a divergence is a real finding. Keep each shortest diverging sequence as a regression test (S-13).
- Done: `lake exe ledger_traces` regenerated the file. The `parents` scope withdraws one parent of a prior-plus-likelihood and one parent of a source derived from three parents, with a newer source already registered, then uses the child. `repeated_parent` refuses a parent named twice. The production ledger follows every sequence, and both campaign cases pass. The previously recorded divergences were the stale file; the regenerated file has none.

### S-3 A record kind for trace replay
Status: `[x]` · Depends on: S-1, S-2 · Blocks: S-7, S-13, FA-5
- What: a proof-record kind for finite trace replay that names the trace file digest, alphabet, length and the Rust test, separate from properties proved on the model and from translated-Rust proofs.
- Why: done 6: assurance records keep properties proved on the model apart from the finite set of traces run against the implementation.
- Extends: `assurance/proof_records.toml` (16 records; a proof about a model, about translated Rust, a Kani check and a trace replay are separate kinds) and the `formal-receipts` gate (`scripts/test_formal_receipts.py` is its test).
- Where: `assurance/proof_records.toml`, `assurance/proofs.py`, `scripts/gate_formal_receipts` readers (unverified: the reader file name; find with `git grep formal_receipts scripts`).
- Done when: the ledger replay is recorded under the new kind; a record of the kind cannot be read as a proof of the model; the gate fails when the trace file or the replay test changes without a new receipt.
- Notes: never one label for two kinds of check (`assurance/proofs/README.md`).
- Done: `ledger.machine_traces` is a `trace_replay`. It names the trace file, the five scopes (alphabets 10, 8, 21, 4 and 1; lengths 4, 5, 3, 2 and 1) and `ledger_machine_replay`. A check of that kind is rejected when it carries model theorems or `model_items`. The receipt test fails when the trace file or the replay test changes and the receipt does not. The receipt is earned.

### S-4 What the specification abstracts away; length and alphabet
Status: `[x]` · Depends on: none · Blocks: S-1, S-7
- What: decide which abstractions (observations, overlap and mass accounting, canonical digests, lineage forms other than an exact copy) get their own check against the Rust ledger, and the sequence length and alphabet at which a seeded fault in identity checking, dependency tracking or authority transitions is always caught. Close or restate narrower the 3.2 open question.
- Why: roadmap order of work step 1 exit: the open questions for 3.2 are closed or restated.
- Extends: the abstraction list in the header of `LedgerMachine.lean`; the open-questions section of `ROADMAP.md`. Edit the record that owns the subject in place; write no new ADR.
- Where: the header of `LedgerMachine.lean`; `ROADMAP.md` "Open questions".
- Done when: each abstraction is listed with "checked by <test or proof>" or "not checked, because <reason>"; the length and alphabet of each of identity checking, dependency tracking and authority transitions are stated with the argument for that bound.
- Notes: the previous done-when required this list and also the confirmation that the three seeded faults are caught. S-13 depends on S-7, which depends on this item, so that confirmation cannot be this item's own exit. The corrected criterion is the list and the stated bounds. S-13's criterion is unchanged and is the confirmation. Sequence length drives enumeration size; the scopes on the seven ledger operations stay at 4, 5 and 3 steps. Dependency on this machine is a separate scope of length 2.
- Done: the header of `LedgerMachine.lean`, the scope of `ledger.machine_invariants`, and the 3.2 open question each list the disposition. The parent list is checked by `lost_parent_refuses_child` and `withdrawn_parent_refuses_child`, for a child that is not the newest source and for a withdrawal or a supersession, replacement or update. A repeated parent is refused by the machine. A derived source with no parents, and a prior-plus-likelihood whose prior is not a prior, are checked by `a_lineage_names_each_parent_once_and_a_prior_is_a_prior`. Overlap, mass and dependence are checked by the evidence-ledger tests. Digests are checked by the identity-site cases. Kinds stay three in the model; exact kind match is `update_replace_and_supersede_have_distinct_rules`. Text, examination order, shared storage and decoder limits stay out for the reasons in the header. Dependency and authority on this machine are length 2. Identity is the identity-site pair. An artifact that still replays is length 3 on the artifact alphabet. The declaration clause of the open question stays open.

### S-5 Reuse of a prepared analysis in Lean
Status: `[x]` · Depends on: S-1 · Blocks: S-8, S-11, FC-6
- What: branching, retargeting, rebinding data and changing an assumption each name what stays valid and what is refused after a changed dependency, stated with the production operations of the prepared study as the operation names, with invariants for sequences of every length.
- Why: roadmap "Rules for when a prepared analysis may be reused"; done 2.
- Extends: new module beside `LedgerMachine.lean` reusing its status and refusal types. The ledger model's `evidenceReuse` is reuse of a result, not of a prepared study, so it does not cover this.
- Where: Rust operations in `crates/antecedent/src/analysis/prepared/`: `lifecycle.rs` (`rebind_data` line 38, `rebind_series`, `rebind_panel`, `rebind_multi_env`), `retarget.rs` (`retarget` line 124), `adjusted_retarget.rs`, `base_reuse.rs`, `seal.rs`, `prepared/mod.rs` (`PreparedStudy` line 181). The branching entry and the assumption-change entry are unverified (find with `git grep -n 'branch' crates/antecedent/src/analysis/prepared`).
- Done when: Lean states each operation's effect on validity; a property "reuse after a relevant dependency change is refused" is proved for sequences of every length; proof record added.
- Notes: depends on S-4 for what dependency tracking is modelled.
- Done: `PreparedReuse.lean` states branch (`rebind_data`), rebind (`rebind_series`), retarget, assumption change, prepare and reuse. `reuse_after_relevant_dependency_change_any_length` is the refusal after a relevant change, for every finite sequence. The record is `prepared.reuse_after_dependency_change`. `branch_rebind_and_retarget_follow_the_reuse_rule` calls the production operations.

### S-6 Artifact identity, replay and authority in Lean
Status: `[x]` · Depends on: S-1 · Blocks: F-9, S-9, S-10, S-13, FC-8
- What: export, seal, load, acceptance with an independently held expected identity, replay after withdrawal (historical authority kept, current authority lost), and the plan node whose evidence is withdrawn goes stale by dependency; invariants proved for every length.
- Why: roadmap "Rules for artifact identity, replay, and current versus historical authority"; done 1 (no artifact path regains authority).
- Extends: `Acceptance.lean` (155 lines), `Identity.lean` (141), `ProposalBinding.lean` and the ledger model; Rust: `crates/antecedent/src/analysis/surface/io.rs` (`load_retained_artifact` line 68), `scripts/check_retained_artifact_loaders.py`, `assurance/proofs/retained_loader_compatibility.json`.
- Where: new or extended Lean module; Rust consumers `consume_*` in the artifact modules of `antecedent-io-core`.
- Done when: the three authority statements are theorems; withdrawal prevents current reuse even when the stored artifact still replays (a statement the prior release made and the model does not yet contain); proof record added.
- Notes: the plan-node clause depends on the plan graph (C-31); state it over an abstract dependency until then.
- Done: `ArtifactAuthority.lean` states export, seal, load with an expected identity, load without one, replay, current reuse and withdrawal. `withdrawal_blocks_current_reuse_and_replay_holds` is the prior-release sentence. `current_authority_never_returns` is that fact for every later sequence. The plan node is the abstract `planStale` flag. The record is `artifact.current_authority_does_not_return`. `a_withdrawn_source_remains_stored_and_is_not_current` is the production ledger.

### S-7 Trace replay over the full operation set
Status: `[x]` · Depends on: S-2, S-3, S-4 · Blocks: S-8, S-9, S-10, S-11, S-12, S-13, FA-5
- What: the enumerator covers every area the roadmap names, each replayed through its production entry point comparing statuses and refusal codes. S-8 to S-12 are the per-area alphabets.
- Why: roadmap step 8 "Trace replay over the full operation set, including composition"; done 4.
- Extends: `LedgerTraces.lean` (one `scope` per area), a replay test per machine under `assurance/adversarial/tests/` (today `ledger_machine_replay.rs`), the `adversarial` runner `scripts/adversarial.py`.
- Where: as above.
- Done when: the trace file lists a scope per area; every sequence is replayed; a campaign case per area exists.
- Notes: split into six area items because each has its own Lean model and its own production entry point.
- Done: `operation_traces.json` lists evidence, prepared, artifact, identity, reuse, and composition. Each area is replayed and has a campaign case. Composition's sequences are the generated pairs and reachable triples.

### S-8 Trace alphabet: preparation and retargeting
Status: `[x]` · Depends on: S-5, S-7 · Blocks: none
- What: Lean alphabet and Rust replay for prepare, retarget, rebind and assumption change.
- Why: roadmap area "preparation and retargeting".
- Extends: S-7 enumerator; `analysis/prepared/` operations.
- Where: `LedgerTraces.lean` scope `prepared`; replay test beside `ledger_machine_replay.rs`.
- Done when: the scope enumerates and every sequence replays with equal statuses and refusal codes.
- Notes: counts: four operations (branch, retarget, rebind, assumption change; entries per S-5).
- Done: Scope `prepared` is in `AreaTraces.lean`, not `LedgerTraces.lean`, because these are not ledger operations. Alphabet 8, length 2, 73 sequences. `prepared_sequences_replay_on_the_production_study` replays each one on `rebind_data`, `rebind_series`, `retarget`, and `CheckedLinearOperation::admits_assumptions`. Statuses match. A successful branch does not carry the prepare-time score table, so a later legal retarget is `retargetRefused`.

### S-9 Trace alphabet: artifact export and acceptance
Status: `[x]` · Depends on: S-6, S-7 · Blocks: none
- What: alphabet for export, seal, load, accept with and without an expected identity, and replay.
- Why: roadmap area "artifact export and acceptance".
- Extends: S-7; the loaders listed for `retained_loader_compatibility.json`.
- Where: as S-8.
- Done when: as S-8; an artifact loaded without an expected identity is distinguished from one loaded with it in the replayed statuses.
- Notes: W-11 supplies the expecting forms for the three new loaders.
- Done: Scope `artifact`, prefix export and seal, alphabet 8, length 2, 74 sequences. `loadExpecting` replays as `bound` through `load_expecting`. `loadOpen` of the same bytes replays as `openAdmission` and does not bind a retained identity. Withdrawal leaves replay `ok` and current reuse `currentRefused`.

### S-10 Trace alphabet: identity changes
Status: `[x]` · Depends on: S-6, S-7 · Blocks: none
- What: alphabet for reordering (irrelevant by definition) versus relevant changes of declarations, and which change an identity.
- Why: roadmap area "identity changes"; the proof target that a relevant change changes identity and an irrelevant reorder does not.
- Extends: `Identity.lean`, `assurance/identity/identity_sites.toml` (557 sites).
- Where: as S-8.
- Done when: as S-8.
- Notes: the six deferred identity tags (W-3) belong here.
- Done: Scope `identity`, alphabet swap, replace, and relabel, length 2, 20 sequences. Reordering `DerivedFromUsedData` parents keeps the `SourceId`. Replacing a parent or the label changes it. The six deferred tags stay on W-3; this item's criterion is the enumerated replay.

### S-11 Trace alphabet: reuse after a dependency changed
Status: `[x]` · Depends on: S-5, S-7 · Blocks: none
- What: alphabet for a dependency change followed by a reuse attempt; reuse is refused within the verified scope.
- Why: roadmap area "reuse after a dependency changed"; done 2.
- Extends: S-7; `Revalidation.lean`.
- Where: as S-8.
- Done when: as S-8.
- Notes: none.
- Done: Scope `reuse`, alphabet branch, legal retarget, assumption change, and reuse, length 2, 21 sequences. Every reuse that follows a stale step is `reuseRefused` on the production study.

### S-12 Trace alphabet: composition of compatible and incompatible quantities
Status: `[x]` · Depends on: F-1, F-4, S-7 · Blocks: none
- What: the composition area of the trace replay: generated compositions replayed on production code.
- Why: roadmap composition proof target 3 "fills the composition area of the trace replay".
- Extends: S-7 and F-4 (they are one mechanism: F-4 generates the pair and triple compositions; this item records them in the shared trace file and gate).
- Where: as S-8.
- Done when: the composition scope is in the trace file and replayed with the admissions, refusals and standing the Lean rule gives.
- Notes: evidence, preparation, artifacts, identity, and reuse are replayed.
- Done: the composition area points at `contract/composition_acceptance.json`. `generated_composition_sequences_replay_on_production_admission` replays every pair and reachable triple, and the standing names match the composition rule. Campaign case `composition.sequences_replayed`.

### S-13 Seeded faults and kept counterexamples
Status: `[x]` · Depends on: S-3, S-6, S-7 · Blocks: none
- What: a deliberately introduced fault in identity checking, in dependency tracking and in authority transitions, each a reviewed mutation of the campaign that lists the trace replay in `caught_by`; the replay fails on it and the shortest failing sequence is kept as a regression test with the file that records it.
- Why: done 5; roadmap "Minimized counterexamples kept as permanent regression tests".
- Extends: `assurance/adversarial/adversarial_campaign.toml` (421 mutations). `ledger.machine_traces_replayed` and `identity.sequences_replayed` are in `caught_by` for the seeded faults.
- Where: the mutation table; the minimizer is new (new: no minimizer exists, and a failing sequence is otherwise not kept).
- Done when: three mutations exist and are caught by the replay; each shortest failing sequence is a committed test.
- Notes: mutation runs use disposable worktrees; never casual (section 2.4).
- Done: Three mutations, applied in the disposable worktree `antecedent-s13`. `identity.derived_parents_keep_declaration_order` breaks identity record 0, one reorder. `ledger.withdraw_leaves_the_source_active` breaks sources record 16, length 2. `ledger.withdrawn_parent_is_still_usable` breaks sources record 172, length 3. Each is the first sequence the replay rejects, and that sequence is committed in `assurance/adversarial/counterexamples/` and replayed by `the_shortest_identity_fault_sequence_matches` and `the_shortest_seeded_fault_sequences_match_the_specification`. Unmutated, those tests pass.

### S-14 Obligations in code
Status: `[x]` · Depends on: none · Blocks: S-15, S-17, Y-9
- What: bound scope, composition rule, conflict refusal, typed coordinate and conflict by component; carried through checked claim composition; bridge producers bind what they raise; the coordinate is readable from Python.
- Why: roadmap "Machine-readable obligations"; D3.
- Extends: `crates/antecedent-contract/src/obligation.rs` (`obligation_scope_text` line 508), `evidence_obligation.rs`; Python `python/tests/test_obligation_scope.py`, `repair.py`.
- Where: as listed; `ObligationScope` is used at 115 sites in 22 files (grep count of the identifier; other counting methods give 176 lines in 37 files).
- Done when: done for the code. The Lean statement is S-15.
- Notes: the text writes `horizon:N` for a horizon scope (W-19, Y-7).
- Done: The code has the bound scope, the composition rule, conflict by component, the passed-on binding, and the coordinate on a checked claim and on a bridge. Python reads the coordinate. `obligation` tests in `antecedent-contract` pass, including `two_coordinates_report_exactly_the_components_in_which_they_differ` and `a_passed_on_scope_binds_the_previous_binding_the_origin_and_the_operation`. `test_obligation_scope.py` passes.

### S-15 Obligation rules in Lean
Status: `[x]` · Depends on: S-14 · Blocks: F-1, S-16
- What: the Lean model of the obligation decision rules (`Contract.lean`, never built by Lean) states what the code does now: `Obligation.scope` is the typed coordinate, not a number, so conflict by component, the passed-on binding (`obligation_passed_on`) and the union a `LawDeclaration` carries through an operation are theorems, with the Rust items bound in `assurance/proof_records.toml` and a standing-site row for each.
- Why: roadmap "rules for keeping, discharging or passing on unresolved premises when operations compose"; done 3.
- Extends: `assurance/proofs/Antecedent/Contract.lean` (581 lines); `crates/antecedent-stats/src/result_law/obligation.rs` for the union rule (`DeclaredLaw::derived` at `declared.rs:141`, `LawDeclaration::derived` at `declaration.rs:325`).
- Where: as listed.
- Done when: `lake build` passes; the theorems exist; `standing_sites.toml` rows point at them; proof record earned.
- Notes: scope check A4, that the model kept `scope` as a number, is closed by the typed coordinate.
- Done: `Obligation.scope` is a typed coordinate. `disagreement_nil` is conflict by component. `passed_on_eq` and `passed_on_not_from_quantity` are the passed-on binding. `derived_carries_iff` is the union a derived law carries. The standing sites are `contract.obligation.scope_disagreement`, `contract.obligation.passed_on` and `contract.law.derived_obligations`. The record is `obligation.bound_coordinate`, and it is earned. The hash of the passed-on stream is outside the proof.

### S-16 Extracted Rust model regenerated; standing sites re-pointed
Status: `[x]` · Depends on: S-15 · Blocks: W-7
- What: regenerate the Aeneas extraction (the `Transform` kernel among the five) and point two standing sites back at theorems.
- Why: the extraction is stale against the Lean contract model; two campaign mutations detect nothing until it is regenerated (W-7).
- Extends: `assurance/proofs/rust/extract.sh` (kernels Standing, Transform, Revalidation, Support, Framing); `assurance/identity/standing_sites.toml` (393 sites).
- Where: as listed; `AENEAS_DIR=~/.cache/antecedent-verifiers/aeneas`.
- Done when: `python3 assurance/proofs.py run` regenerates and checks the equality proofs; the two standing sites cite theorems.
- Notes: Charon 0.1.322 and Aeneas `nightly-2026.11.23-2e3d448` are pinned in `assurance/proofs/toolchain.toml`.
- Done: `extract.sh` regenerated the Transform kernel. `obligation_conflict`, `discharge_valid` and `obligation_decision` are the translated functions, and `addObligationRust_eq` reduces their bind. `proofs.py run contract.transformations_keep_obligations` earned the equality proof. `contract.transform.obligation_merge` cites `obligation_decision_spec`, `obligation_conflict_spec` and `discharge_valid_spec`. `contract.transform.obligation_kept_on_replace` cites `rust_compose_keeps_unresolved`.

### S-17 Host schema carries the coordinate
Status: `[x]` · Depends on: S-14 · Blocks: none
- What: optional `coordinate` on `evidence_obligation` and `unmet_obligation` in the host contract schema.
- Why: D3: the bound coordinate is typed data in an optional wire section.
- Extends: `crates/antecedent/schemas/host_contract.schema.json`, generated by `scripts/generate_host_schema.py`.
- Where: the generator and its schema test.
- Done when: the schema is regenerated by the generator; `check_generated.py` passes; an existing document without the field still validates.
- Notes: none.
- Done: `generate_host_schema.py` gives `evidence_obligation` and `unmet_obligation` an optional `coordinate`. `check_generated.py --only host-schema` passes. `test_an_obligation_without_a_coordinate_is_still_in_the_schema` accepts a record that omits it.

### 5.2 Part two: external models (X)

Roadmap sentences served: "A relational learner declares the tables, relationships and entity
identities it may read, and a per-entity time cutoff. Each fold receives only that view." "A
conditional law can be an executable mechanism inside a composed model ... A law the host fitted
elsewhere and an external forecaster enter the same way. This extends mechanism composition."
"A learned model may propose an initial graph or rank candidate changes." "Tutorials for a
relational model, a probabilistic mechanism and a learned discovery model."

Exit conditions: (1) a relational fit cannot read a held-out label or a column past its cutoff,
and that scope is in the receipt (X-1); (2) a mechanism provider runs under an intervention only
for operations it declared (X-2, X-3; covered through C-13); (3) a structural proposal can change
which graphs are searched and cannot raise the standing of the graph it proposes (X-8).

```
X-1 -> X-10      X-2 -> X-3 -> X-4, X-5, X-6, X-11
X-8 -> X-9       X-12 <- X-2       X-4 -> X-13, X-14, X-15
```

### X-1 Relational learner
Status: `[b][p]` · Depends on: none · Blocks: X-10
- What: a learner declares the tables, relationships, entity identities and a per-entity time cutoff; each fold reads only that view; the snapshot and information scope are in the fit receipt; a counterfactual request names the inputs it changes; a held-out label or a column past its cutoff is unreachable. Deterministic stand-ins in the tests; no foundation-model dependency.
- Why: roadmap external models done 1; step 6.
- Extends: `antecedent-learn` (prediction contract), `crates/antecedent/src/analysis/declared_learners.rs`, `portable_learner_fit.rs`, the fold and fit-receipt contracts, and the 3.1 tabular factory. New: a relational view type, because no table-relationship type exists.
- Where: those files; the fold view where each fold is constructed (find with `git grep -n 'fold' crates/antecedent-learn/src` (unverified file)).
- Done when: a test attempts to read a held-out label and a post-cutoff column through every fold path and each is refused with a typed reason; the receipt contains the scope; Python route in Python idiom.
- Progress: `antecedent-learn` `relational::open_fold` is the one view. `cross_fit_fold`, `assigned_fold`, `weighted_fold` and `selected_fold` all open it. `every_fold_path_refuses_a_held_out_label_and_a_post_cutoff_column` reads the held-out label and the post-cutoff column on each path and gets `relational_learner.held_out_label` and `relational_learner.post_cutoff_column`. The receipt carries the snapshot and the information scope. A counterfactual applies only the named input changes. The stand-in is the sum of the readable inputs. Python `relational_learner.read_fold` is the same view; `test_relational_learner.py` passes on all four paths. No program cell and no unit: a relational learner is a nuisance view, as a tabular learner is. Neighboring fold refusals are `LearnError` values, so these reasons are `LearnError::Unsupported` codes rather than new registry rows.
- Notes: independent of the rest of the release (step 6). Size: one new view type, one receipt field, per-fold enforcement.

### X-2 Provider laws: declaration and verification
Status: `[b][r][p]` · Depends on: none · Blocks: X-3, X-12
- What: a provider declares a conditional law and its operations; verification runs the provider; ordinal-to-seed derivation. `verify_provider_law`, `verify_provider_law_with_closed_form` and `VerifiedProviderLaw::reverify` publish under `structural.provider_law_verification` (one program per declaration, presented closed form and plan, so the executor is what the program probes).
- Why: roadmap external models; done 2 (an undeclared operation is a typed refusal).
- Extends: `antecedent-contract/src/external.rs` (`ProviderObjectIdentity` line 12, `ExternalCapability` line 37), `provider_law.rs`, `crates/antecedent/src/analysis/` provider modules, Python `provider_law.py`.
- Where: as listed.
- Done when: the unit builds, its engineering tests pass, and its verification records are earned (provenance for the unit is stated unavailable until then).
- Notes: three provider-identity spellings exist (C-15).

### X-3 Provider composition
Status: `[b][r][p]` · Depends on: X-2 · Blocks: X-4, X-5, X-6, X-10, X-11
- What: composition with sample, interventional mean, conditional and counterfactual operations; registered as `structural.provider_composition`.
- Why: "A law the host fitted elsewhere and an external forecaster enter the same way."
- Extends: mechanism composition (`antecedent-model/src/compose/`), `PreparedProviderComposition`, `StudyBuilder::provider_composition`.
- Where: `crates/antecedent/tests/provider_law_composition.rs`, `provider_callbacks.rs`; Python `provider_composition.py`.
- Done when: done for the registered unit; `StudyBuilder::provider_composition` is classified `prepared` in the compiled-path manifest (its body builds the plan and runs no program); the provenance record of the unit still says an interval is refused and is owed a refresh (W-32); the interval is its own unit.
- Notes: none.

### X-4 Provider interval
Status: `[b][r][p]` · Depends on: X-3 · Blocks: X-13, X-14, X-15
- What: `PreparedProviderComposition::interval_in` (signature kept) returns the model-based central interval of the composed law of a contrast at the level: the median as the point, bounds from the law's declared quantile where the contrast is one arm of weight one, the law declares its quantile and the arm sets every parent, otherwise the empirical quantiles of paired draws through `DrawsLaw::central_interval` (the result-law module; no new quantile routine). Premise: each provider law is the law of its quantity. It represents no estimation uncertainty of the laws' parameters, so `standard_error` (first-order parameter standard error) is zero, and the calibration slot is `not_measured`. Simulation error (order-statistic brackets of the median and both bounds, or exact for declared quantiles) is `interval_with_simulation_error_in`, returning the new `ProviderIntervalSimulation`: `FirstOrderInterval` is released and has no field for it. The draw count (`ExecutionContext::with_composition_interval_draws`, default 20 000; no existing context setting governs Monte Carlo size for a route whose signature has no row count: EVSI's is EVSI-specific) is a field of the interval's question, so two counts are two programs and no other unit's identity moves. Runs under `structural.provider_composition_interval`; refused for a law with neither draws nor a quantile (`provider_law_operation_undeclared`), an invalid level, an unknown variable, too few draws to bracket a tail quantile, a budget and cancellation.
- Why: never refuse where support can be earned; roadmap "Intervals where a route returns a point".
- Extends: P-16 (intervals for point routes) and P-11 (conformal intervals on sample laws).
- Where: `PreparedProviderComposition::interval_in`; Python `PreparedProviderComposition.interval`.
- Done when: builds, its engineering tests pass, and the unit's verification and measurement are earned.
- Notes: the premise travels on the unit and `provider_origins()`, not on the result (X-13). The route publishes under `IntervalMethod::DeclaredLawQuantile` (`declared_law_quantile`), the central interval of a declared law; no existing method meant that, and `PosteriorQuantile` names a posterior. Engineering tests and the Python tests pass. The estimation-uncertainty interval of the provider laws' parameters stays impossible while an executed law exposes none.

### X-5 Finite-table mechanisms beside a provider law
Status: `[ ]` · Depends on: X-3, M-3 · Blocks: X-9, M-4
- What: a composed model mixing finite-table mechanisms with a provider law. Today a stack of mixed families is refused.
- Why: ROADMAP 3.1 "What remains": "a stack of mixed families" is refused.
- Extends: `antecedent-model/src/compose/{tabular,gaussian,gaussian_linear,stacked}.rs`.
- Where: those files.
- Done when: a model with a finite-table mechanism and a provider mechanism runs end to end and replays; Python parity.
- Notes: shares work with P-8 (stacking mixed families).

### X-6 Closed-form composition in Python
Status: `[ ]` · Depends on: X-3, M-3 · Blocks: M-4
- What: expose the closed-form provider composition to Python.
- Why: Python parity.
- Extends: `python/antecedent/provider_composition.py`, `python/src/*_api.rs`.
- Where: those files and `python/antecedent/_native.pyi`.
- Done when: a Python test composes with a closed form and the stub conformance test passes.
- Notes: `PreparedProviderComposition.closed_form` and `into_closed_form_composition` are on the Python surface, and `test_a_composition_reads_the_closed_form_the_law_was_verified_against` reads a verified form and expects the origin-preserving refusal. Pytest and the stub conformance test have not been run, so this stays open.

### X-7 Provider plan identity set by overwriting
Status: `[b]` · Depends on: none · Blocks: none
- What: the plan identity was set by cloning the declaration and overwriting `artifact_id` and `evidence_id`. `ProviderLawInput::plan_declaration` now builds the declaration from the plan: the output, parents, conditioning and latent causes from the input, the origin as an external binding, and the artifact and evidence ids from the law's declaration and receipt digests.
- Why: an identity written over after construction is not derived from the plan.
- Extends: the plan identity code in the provider composition route.
- Where: `crates/antecedent/src/analysis/mechanism_composition/provider.rs`.
- Done when: builds, `the_plan_identity_follows_the_declaration_and_the_receipt_and_nothing_else` passes, and the identity-site row for `enter` still holds.
- Notes: the derived ids are byte-identical to the overwritten ones for every input, so no stored identity moves; the interval question is its own identity site.

### X-8 Discovery proposals
Status: `[ ]` · Depends on: M-3 · Blocks: X-9, X-10, M-4
- What: a learned model proposes an initial graph or ranked changes; proposals are checked against declared constraints and scored by the existing search; where a sampler needs it, the proposal probability is the correction; the receipt names the proposer; the proposed graph's standing is not raised.
- Why: roadmap external models done 3; step 5.
- Extends: `antecedent-discovery` search and Bayesian graph posteriors; `ProposalBinding.lean` already states a binding rule for proposals (see `assurance/proofs/Antecedent/ProposalBinding.lean`, 77 lines). New: a proposal type.
- Where: `antecedent-discovery`, the discovery routes in `crates/antecedent/src/analysis/`.
- Done when: a proposal changes which graphs are searched; a test shows the standing of a proposed graph is the standing of a discovered one, never higher; an initialization-only proposal lands before transition proposals.
- Notes: depends on the standing model of discovered structure.

### X-9 External laws and structural proposals as mechanism-revision inputs
Status: `[ ]` · Depends on: X-5, X-8, M-3 · Blocks: M-4
- What: external conditional laws and structural proposals as inputs to mechanism revision and stacking, with provider identity and trust kept; stacks of linear-Gaussian and finite families with a provider law.
- Why: ROADMAP 3.1 "What remains"; roadmap external models.
- Extends: `crates/antecedent/src/analysis/mechanism_revision.rs` and `mechanism_revision/`, `antecedent-model/src/compose/stacked.rs`.
- Where: those files.
- Done when: a provider law enters a revision and a stack with its identity and trust on the result; Python parity.
- Notes: none.

### X-10 Tutorials
Status: `[ ]` · Depends on: X-1, X-8, X-3 · Blocks: M-4
- What: tutorials for a relational model, a probabilistic mechanism (the provider-law tutorial the earlier list carried) and a learned discovery model, covering fold isolation, leakage, portability and standing.
- Why: roadmap external models "Tutorials ... land with these contracts".
- Extends: `docs/guides/external-learners-and-forecasts.md` and the 3.1 tabular and in-context tutorials.
- Where: `docs/guides/`, `examples/python/` (run headless, `MPLBACKEND=Agg`).
- Done when: each tutorial runs through `scripts/run_doc_examples.py` and `mkdocs build --strict` passes.
- Notes: examples run headless.

### X-11 Transport of a provider mechanism
Status: `[ ]` · Depends on: X-3, P-5, M-3 · Required for completion: BE-7 · Blocks: M-4
- Integration: Transport an eligible provider through BE-7 using its declaration. Preserve the refusal when a required premise is absent.
- What: the mechanism transport refuses a provider or declared mechanism with `mechanism_transport.origin_not_fitted`. A host-fitted mechanism must be transportable where its declaration supports it.
- Why: roadmap "A law the host fitted elsewhere ... enters the same way"; never withdraw, earn support.
- Extends: `antecedent-model/src/mechanism_transport.rs`, `crates/antecedent/src/analysis/transported_mechanism.rs`.
- Where: those files.
- Done when: a provider mechanism transports with its premises as obligations, or refuses with a scientific reason.
- Notes: part of the old "narrow" verdict on the conditional-law deliverable.

### X-12 Provider samples keep declared operations
Status: `[ ]` · Depends on: X-2, M-3 · Blocks: M-4
- What: provider samples enter assessment as one of eight per-case `ForecastLaw` shapes that keep the values and drop the declared operations; they keep their declared operations.
- Why: composition: admission reads declarations.
- Extends: `antecedent-validate/src/predictive_assessment/law.rs` (`ForecastLaw` line 355), `scope.rs`.
- Where: those files; C-16 folds the shape enum into the declared law.
- Done when: a provider sample law reaches assessment with its declared operations.
- Notes: order with C-16.


### X-13 The premise and the method of a provider interval on its result
Status: `[b]` · Depends on: X-4 · Blocks: M-4
- What: the interval of a provider contrast assumes each law is the law of its quantity and is model-based. `FirstOrderInterval` cannot carry that premise as an obligation, nor its simulation error, without a new public field on a released struct; today the premise travels on the unit statement and `provider_origins()`, and the simulation error on `ProviderIntervalSimulation`. The published method is `IntervalMethod::DeclaredLawQuantile`; the coverage tables carry it as `estimator_grid_not_measured` until a record measures it (AL-5).
- Why: where a premise can be assumed, name it as an obligation; a result states what its interval is.
- Extends: `FirstOrderInterval`, `IntervalMethod`, `PreparedProviderComposition::interval_in`, Python `FirstOrderInterval`.
- Where: those items.
- Done when: a result of a provider interval names the premise and its method on the result, by a route that keeps the released struct (a wrapper result or a variant, per the 3.x policy), with Python parity.
- Notes: the shape is a wrapper, `ProviderInterval`, around the released `FirstOrderInterval`. The method is `declared_law_quantile`. The premise kind is `provider_law_is_the_law_of_its_quantity`.
- Done: `interval_in` returns that wrapper. `suite_engineering_09` `provider_composition_interval` passed, including the replay and the method and premise assertions. The Python class forwards the interval fields and names the method and premise. Pytest has not been run, so this is not yet `[p]` or `[x]`.

### X-14 Model-based central interval of a provider law
Status: `[ ]` · Depends on: X-4, P-12, M-3 · Required for completion: BE-7 · Blocks: M-4
- Integration: Use the P-12 interval path through BE-7 for a compatible provider law. Preserve the declared quantile and empirical distinctions.
- What: the central interval of a provider law as a unit of its own for the general case (ADR 0049's model-based row): arms with weights other than one, laws whose parents the arm does not set, and a law-level interval outside a contrast. The contrast route (X-4) already takes declared quantiles in the single-law case and empirical quantiles otherwise.
- Why: a quantile-declaring law answers an interval the contrast route does not.
- Extends: `DrawsLaw::central_interval`, `PreparedProviderComposition`.
- Where: `crates/antecedent/src/analysis/mechanism_composition/provider.rs`.
- Done when: the route enters its own unit with provenance and a coverage measurement owed to AL-5.
- Notes: the unit is P-12's.

### X-15 Records owed for the provider interval and verification units
Status: `[ ]` · Depends on: X-4 · Blocks: M-8
- What: `structural.provider_composition_interval` and `structural.provider_law_verification` state method provenance as unavailable; their verification and measurement records are not written, and the provenance record of `structural.provider_composition` still says an interval is refused.
- Why: a unit earns its records; no record is written by hand.
- Extends: `assurance/support/compiled_units.toml`, `assurance/verification/provenance/`.
- Where: those files.
- Done when: the records are earned by the pipeline and the gates are green.
- Notes: the build also owes the audit-pin adoption for the edited bodies in `provider.rs` and `provider_law.rs`.

### 5.3 Part three: predictive laws (P)

Roadmap sentences served: "3.2 makes the predictive law an object the compiler works on: it can
be assessed, given intervals, reconciled, stacked, conditioned and replayed. Each of these is
reached through the compiled study path and is available from Python in the same release."
The deliverables are scoped assessment, conformal intervals, probabilistic hierarchical
reconciliation, the uncertainty budget, intervals where a route returns a point, general temporal
counterfactuals, nowcasting observation models, observation queries on continuous joint laws,
continuous and multi-surrogate indices, selection-aware stacking, wider measured scope for joint
Bayesian transport, and regime-aware predictive laws.

Exit conditions (roadmap "Done when" 1 to 6): a nowcast reconciled, stacked and given a conformal
interval runs as one compiled study and replays from one artifact (P-27); every interval added
has its own coverage measurement (P-16, P-11, P-12, AL-5); an assessment record is rejected for
another law, population or horizon (P-13); reconciled draws satisfy the structure exactly and
the budget's parts reproduce the total (P-3, P-15); a temporal counterfactual with no change
reproduces the observed path (P-17); a forecast through regimes reports the regime uncertainty
and a stacked interval is wider than one that ignores selection (P-19, P-18).

Every P item that is an operation of the table also carries its operation specification
(requirements, effects on form, coordinates, reading, obligations, alignment, standing, and the
supply of each premise) in its `Done when`, declared beside the code through the mechanism of
C-38. The status of each is against the composition rule, not against the standalone kernel.

```
C-38 -> every operation's specification
P-4, P-7 -> P-1 -> P-3 -> P-27 <- P-11, P-8
BE-7 -> P-8 -> P-27 Rust fixture -> Y-14 -> Y-16 step 3
P-2 -> P-23 -> P-1 (fitted)
P-17 <- P-6, P-10      P-18 <- P-8, C-33      P-19 <- P-6
P-16 <- P-5, P-6, P-12   P-15 <- every layer's variance
```

Audit of P-1 through P-27 against the Rust and Python sources, tests and records (2026-12-16).
Eight items meet their local completion criteria. Sixteen have partial implementations.
P-19, P-22 and P-24 still lack their requested uncertainty, measurement or storage change.
A checked-in reference test or provenance file establishes its presence only. Release receipts,
coverage campaigns and the Python suite were not rerun in this audit.
Four surrogate tests passed. A focused Rust harness against cached dependencies passed
21 checks including the stacking optimizer, mixed stack, state family, rollout and interval.
The full facade build and integration suites remain unverified in this audit.

### P-1 Nowcast route
Status: `[b][r][p]` · Depends on: P-4, P-7, C-38 · Blocks: P-3, P-27, Y-3, W-25
- What: Mixed-frequency Kalman nowcast with window aggregates and missing observations. `Study::prepare_nowcast` executes and replays under `temporal.nowcast`. Provenance, `nowcast_kalman_reference.rs` (statsmodels and hand values), generated refusal details, Python measurement and retained replay are present.
- Why: roadmap "Nowcasting observation models"; step 4.
- Extends: `analysis/nowcast.rs`, `antecedent-io-core/src/nowcast_artifact/`, `antecedent-model/src/statespace/` and `aggregate.rs`.
- Where: as listed; `python/src/nowcast_api.rs`, `python/antecedent/nowcast.py`, tests `crates/antecedent/tests/nowcast_engineering.rs`, `python/tests/test_nowcast.py`.
- Done when: Complete the fitted study and ledger path (P-23), separate embedded reconciliation (C-51), pin the wire bytes (W-25) and confirm current release evidence. Keep the fixed-parameter route of ADR 0049 explicit.
- Notes: the nowcast takes values inline and a model with declared parameters, with no study data and no ledger; a forecast scope takes its evidence digests from the caller (`PredictiveScope`, `antecedent-model/src/statespace/forecast.rs:49`). `supplied_terminal.rs::enter_family` keeps its reviewed body; the new `lower_family` helper serves the nowcast handle.

### P-2 Fitted scalar state-space and BVAR families into the multivariate kernel
Status: `[x]` · Depends on: none · Blocks: P-23
- What: the scalar Kalman filter and smoother run through the multivariate kernel. The Bayesian VAR is a Minnesota ridge on contemporaneous parents, not a second state equation.
- Why: a parallel structure folded back (D16); gap 8.
- Extends: `antecedent-model/src/statespace/` (`filter.rs`, `smoother.rs`) and `antecedent-model/src/lgssm.rs` (scalar), `registry/fit/state_space.rs`.
- Where: those files.
- Done when: `kalman_filter` calls `statespace::filter` and `rts_smooth` calls `statespace::smooth`; the joint-Gaussian and rational references still agree on the scalar case. The Bayesian VAR stays the Minnesota ridge until a fit has declared lags.
- Done: `kalman_filter` calls `statespace::filter` and `rts_smooth` calls `statespace::smooth`, both as one state (`T = a`, `R = 1`, `Q` the process variance, `Z = 1`, `H` the observation variance, period 0 the prior). `rts_smooth` takes the series. The public API snapshot records that signature. The joint-Gaussian, rational, and clean-room references still agree, and the public smoother matches the kernel call. `fit_bvar_minnesota` is unchanged.
- Notes: the sub-kernels are not units (D1). Parent position is not a lag. A companion-form Kalman fit of the VAR would invent a lag order and move the coefficients the registry review pins against the normal equations. Declared lags belong to P-23.

### P-3 Probabilistic hierarchical reconciliation
Status: `[b][r][p]` · Depends on: P-1, P-7, C-37 · Blocks: P-15, P-27
- What: Minimum-trace reconciliation runs standalone and in the plan. `reconcile_rolling_nowcast` admits rolling errors through the ledger. The model checks coherence and carries obligations. Python exposes `reconcile_law`. Provenance and `law_reconciliation_reference.rs` cover HierarchicalForecast and a hand example.
- Why: roadmap "Probabilistic hierarchical reconciliation"; done 4 (reconciled draws satisfy the structure exactly).
- Extends: `antecedent-model/src/reconcile.rs` (accepts only retained draws, `NotDraws`, though Gaussian, mixture and moments laws declare `linear map`) and `antecedent-model/src/aggregate.rs`.
- Where: `reconcile.rs`; `crates/antecedent/tests/reconciliation_engineering.rs`; D2 reference `hierarchicalforecast` for the verification pin.
- Done when: Complete count conditioning with integer support, effective sample size and explicit approximation opt-in. Enforce held-out evidence on every estimated covariance path, separate embedded execution (C-51), and verify identity and release evidence.
- Notes: structural property (D20 iv): reconciliation is a projection onto the coherent laws and fixes every coherent law (F-5).

### P-4 Condition (value, aggregate, interval)
Status: `[b][r][p]` · Depends on: none · Blocks: P-1, P-5
- What: Gaussian observation queries have provenance. The law plan conditions a retained fitted Gaussian by value in `law_plan/gaussian.rs`. `DeclaredLaw::new` attaches conditional and intervention capabilities for model-backed origins.
- Why: roadmap "Observation queries on continuous joint laws"; step 4.
- Extends: `antecedent-model/src/observation_query.rs`, `compose/gaussian_linear.rs` (`condition_gaussian_linear`), `crates/antecedent/src/analysis/observation_query.rs` (the walkthrough of section 2.2).
- Where: as in section 2.2.
- Done when: Dispatch value, aggregate and interval queries by declared capability across eligible forms, including finite joints and mixtures. Check the reference record for each supported unit.
- Notes: Keep the observation-query artifact route distinct from the law-plan value node. W-13 tracks replay.

### P-5 Transport as a composing operation
Status: `[~]` · Depends on: P-4, C-38, M-3 · Required for completion: BE-7 · Blocks: P-16, X-11, M-4
- Integration: Expose the BE-7 transport path to X-11 as soon as the declared input works. Check the population and transport obligation on the output.
- What: transport as an operation of the plan: the forward law is exposed; refusal of provider mechanisms (`origin_not_fitted`) lifted (X-11); a set form where a class of graphs disagrees (D7); a population coordinate; the transport premise as an obligation; no interval today.
- Why: roadmap "Transport"; gap 10: `compile_transported_law_chain_decision` takes an already produced transported law as declared evidence and binds its receipt as a model factor; it neither runs transport nor reads the selection diagram.
- Extends: `antecedent-model/src/mechanism_transport.rs`, `crates/antecedent/src/analysis/{transported_mechanism,discovered_transport*,compiled_*transport*,bridge_transport_*}.rs`.
- Where: those files; the class route returns an envelope or an effect from integer-coded tables, not a law.
- Done when: transport accepts and emits declared laws; the transported composed model's forward law is read as a declared law, not through `JointGaussian`; the specification is declared; Python parity.
- Progress: fitted linear-Gaussian mechanisms now produce a native graph law. A transport node reads its parent's retained model and the target selection diagram, carries eligible mechanisms, evaluates the target law, and records the population change, evidence, and transport obligation. Provider mechanisms, graph-class set output, and Python parity are still open.
- Notes: the later release's rule "unsupported transport must not become identification through composition" first applies here (appendix A, B).

### P-6 Roll forward
Status: `[~]` · Depends on: C-38, M-3 · Required for completion: BE-7 · Blocks: P-16, P-17, P-19, M-4
- Integration: Pass the initial state or history through BE-7. Compare schedule order and replay with the existing rollout.
- What: Roll a supplied initial state or temporal history forward under a declared schedule.
- Why: roadmap "Roll forward"; gap 7; D9 (no initial state returns the family indexed by state).
- Extends: `antecedent-model/src/statespace/forecast.rs`, `antecedent-model/src/temporal_rollout.rs`, `crates/antecedent/src/analysis/execute/structural_route.rs` (temporal rollout branch).
- Where: `analysis/law_plan/roll_forward.rs`, `analysis/structure_route.rs` and `antecedent-stats/src/result_law/state_family.rs`.
- Done when: rollout returns a declared law with its regime and intervention schedule coordinates (D10); a forecast runs in a population with no fitted series; specification declared.
- Progress: the law plan can use a retained Gaussian law as the initial state for an explicitly declared linear state equation, including a finite additive intervention schedule without fitted history. `RollForwardDeclaration::without_initial_state` returns the family indexed by state, and supplying that state law recovers the rollout. A fitted temporal graph accepts a supplied history in place of the series tail. `declared_temporal_law` turns that path's terminal step into a declared law whose regime carries the intervention schedule. The stored simulation answer is still the path.
- Notes: The state-indexed entry now checks names, order and matrix shape before allocation. Marginalization checks the population and uses shared affine moments, reducing equal-width covariance work from quartic to cubic. The rollout reuses its matrix buffer. The state family now binds origin clock, ordered coordinates, reading, subject and basis. Marginalization exposes Gaussian operations only. Rollout carries explicit model, parameter and initial-state premises and records temporal structure and domain obligations for scheduled interventions. A focused harness passed the wrong-clock, reordered-column and marginalization checks. The schedule still needs independent identification and domain evidence. The graph reuses the Nowcast program cell.

### P-7 Aggregate and event forecasts
Status: `[~]` · Depends on: C-38, M-3 · Required for completion: BE-7 · Blocks: P-1, P-3, M-4
- Integration: Use BE-7 for aggregation over declared paths. Preserve path weights and event dependencies.
- What: the aggregate operator as a composing operation; event forecasts (paths to counts through the aggregate operator, reporting delay as a ragged edge) emit a declared law. Event counts are computed ad hoc today.
- Why: roadmap "Aggregate"; nowcasting and reconciliation share the aggregate operators.
- Extends: `antecedent-model/src/aggregate.rs` (kernel `[b]`), `crates/antecedent/src/analysis/events/{mod,assessment,dynamics,release,study}.rs`.
- Where: as listed; event laws return `EventLaw` (arrival paths) with counts per call (`count`).
- Done when: events and nowcast use one aggregate operator; counts are declared laws; `EventLawMeaning` maps to the vocabulary (C-4).
- Notes: `MAX_EVENTS` (events/mod.rs:86) and `MAX_PATHS` are fixed maxima (L-6).
- Progress: `law_plan/aggregate.rs` compiles named weighted rows and the acceptance matrix checks a transported sum and its covariance. Event paths still use `EventLaw` and `count_interval`. Integrate declared counts and delayed observations.

### P-8 Stack
Status: `[~]` · Depends on: C-38, M-3 · Required for completion: BE-7 · Blocks: P-18, P-27, M-4
- Integration: Use BE-7 for graph integration. Add a second compatible producer without editing the stacking consumer.
- What: stacking as an operation: weights across populations carry under an obligation or refit where target validation rows exist (D11); stacks of different families.
- Why: roadmap "Stack, combine"; ADR 0049 Stack row.
- Extends: `antecedent-model/src/compose/stacked.rs`, `compose/{pooling,joint_pooling,uncertainty}.rs`.
- Where: `analysis/law_plan/stack.rs` and `antecedent-stats/src/stacking.rs`.
- Done when: a stack of linear-Gaussian, finite and provider laws on retained validation evidence runs and emits a declared law; specification declared.
- Progress: `StackDeclaration::execute` fits weights on ledger-bound validation rows for linear-Gaussian, finite, and provider-origin laws, emits an exact mixture for Gaussian components and an exact table for finite components.
- Notes: The log score now uses one measure for tables and nonsingular Gaussians. A continuous component has zero mass at an atom. Zero component likelihoods are allowed when the mixture covers the row. Sampling checks positive-weight providers and reserves output memory. Keep the original finite-only constructor for other callers.
- Progress: The graph retains weights separately from the law form. `Transfer` resolves direct transport parents. `MappedTransfer` binds refitted candidates by source and target node ID and rejects missing, duplicate or contradictory mappings. Transfers require a different population and an explicit assumption. `SampledStack` declares draws and seed in the graph, batches sampling by component and keeps the law identity independent of the draw settings. Mixed forms require this explicit plan.
- Checks: A focused cached-dependency harness passed the mapping, sampled and table transfer, draw identity, and reordered compiler cases. The new facade replay test in `nowcast_engineering.rs` awaits the integration lane. Verify it and the API snapshot before closure. Weight-selection uncertainty belongs to P-18.

### P-9 Intervene
Status: `[x]` · Depends on: C-38 · Blocks: P-10
- What: intervention expressed on a declared law (overlays, composed `law(interventions)`, event release); the intervention enters the regime coordinate and its schedule (D10).
- Why: roadmap "Intervene".
- Extends: `antecedent-model/src/overlay.rs`, `compose/gaussian.rs`, `crates/antecedent/src/analysis/events/release.rs`.
- Where: as listed.
- Done when: intervene accepts and emits declared laws; a missing declared operation is a typed refusal.
- Done: a law-plan intervention emits a declared interventional law whose regime schedule is the digest of the assigned values. Two different assignments have different schedules. A law that does not declare `intervention law` is refused with `reconciliation.operation_undeclared`, premise `intervention_law`, supply assume. Event-count laws remain `EventLaw` (P-7).
- Notes: none.

### P-10 Latent soft-intervention forecast in mixture form
Status: `[x]` · Depends on: P-9 · Blocks: P-17
- What: the latent soft-intervention forecast emits the mixture form of the declared law.
- Why: old producers list.
- Extends: `ResultLaw::Mixture` (`antecedent-stats/src/result_law/mixture.rs`); route test script `scripts/rust_execution_latent_soft_intervention.py` names the route.
- Where: `crates/antecedent/src/analysis/latent_soft_intervention.rs`.
- Done when: the forecast is a declared mixture law admitted by consumers.
- Done: `LatentSoftInterventionForecast::declared_action_law` returns a declared `ResultLaw::Mixture` of the version laws, weighted by the version probabilities at the context. Its mean is the weighted component means. The reading is interventional and the regime schedule is the forecast query. `action_marginal` remains the one-coordinate consumer of the same components.
- Notes: none.

### P-11 Conformal interval as a composing operation
Status: `[b][r][p]` · Depends on: C-14 · Blocks: AL-5, P-27, Y-3
- What: Five registered constructions cover split, rolling, weighted, adaptive and conformalized quantile intervals. `antecedent-validate/src/conformal_admission.rs` supports fixed empirical predictors and compatible declarations under explicit population or regime assumptions. Provenance and `conformal_interval_verification.rs` exist.
- Why: roadmap "Conformal intervals for any predictive law"; gap 12.
- Extends: `antecedent-stats/src/conformal.rs`, `antecedent-validate/src/conformal_interval.rs` and `analysis/conformal_interval.rs`.
- Where: as listed; Python `conformal_interval.py`, `python/tests/test_conformal_interval.py`.
- Done when: Verify each construction on its own coverage design (AL-5), enforce calibration disjointness throughout composition, and connect calibration and replay to the law graph (P-27). Separate reference agreement from empirical coverage.
- Notes: structural property: the guarantee depends only on ranks under its premise (F-5).
- Compiled and tested (engineering lane and Python lane pass): the five variants are program cells (`ConformalSplitInterval`, `ConformalRollingInterval`, `ConformalWeightedInterval`, `ConformalAdaptiveInterval`, `ConformalizedQuantileInterval`) with a lowering, a unit stamp, a publication, consumers with expecting forms, support records and statements; admission by declaration is `antecedent-validate/src/conformal_admission.rs` (a population or regime difference or a differing predictor is a named assumption declared on the test laws and listed on the interval; a difference of variable, role, horizon, functional, units or conditioning is refused with its premise and supply); sample-only laws are read through an empirical predictor; the artifact records the admission facts. Owed: the central build and test run; the provenance of each unit (stated unavailable in `compiled_units.toml`); verification against MAPIE (D2); the coverage measurement of each unit (AL-5); the estimated-weights covariate-shift variant (Tibshirani et al. 2019 with weights estimated from the two samples) is not implemented, weights are declared; a regenerated public API listing and execution sources if the gate asks.

### P-12 Model-based interval
Status: `[~]` · Depends on: C-38, M-3 · Required for completion: BE-7 · Blocks: AL-5, P-16, X-14, M-4
- Integration: Expose the interval operation through BE-7 with its assumptions intact, including for X-14.
- What: model-based intervals as an operation declaring its assumptions.
- Why: roadmap "Interval".
- Extends: `antecedent-model` forecast intervals; `events/assessment.rs` (point-estimate-free count interval for events).
- Where: `analysis/law_plan/interval.rs`, `TerminalOperation::ModelInterval` and `check_aggregate_and_interval_matrix_cases` in `nowcast_engineering.rs`.
- Done when: specification declared; coverage measurement owed (AL-5).
- Notes: the model-based central interval of a provider law is X-14.
- Progress: The terminal operation returns two certified equal-tailed quantile brackets bound to an input law. It rejects levels whose tails both round to the median. Certified brackets use overflow-safe midpoints. Mixture moments skip inactive components and scale deviations before multiplying, so a rare extreme component can have a finite contribution even when its unweighted squared deviation would overflow. Twelve focused mixture, quantile and state-family checks passed. Confirm premise and provider capability handling, Python exposure and coverage (AL-5).

### P-13 Assess
Status: `[b][p]` · Depends on: C-37 · Blocks: P-25
- What: `PreparedPredictiveAssessment` exposes scope and `consume_predictive_assessment_artifact_expecting` checks identity. The predictor bridge reads population and horizon but assumes the observed regime. Categorical, joint finite and point-evaluated laws have scoring paths without full declared-law conversion.
- Why: roadmap "Scoped assessment as evidence"; done 3; gap 9.
- Extends: `antecedent-validate/src/predictive_assessment/scope.rs` and `analysis/predictive_assessment.rs`.
- Where: as listed; Python `predictive_assessment.py`, `python/tests/test_predictive_assessment.py`.
- Done when: Carry source regime and intervention through the predictor bridge, preserve unordered and joint support, and expose assessment on the compiled law graph with its own record.
- Notes: the scope is persisted in the artifact; an artifact without one stays unbound (P-25).

### P-14 Decide over declared laws
Status: `[x]` · Depends on: C-17 · Blocks: none
- What: Compiled expected-utility decisions over declared laws, including terminal `Decide` nodes.
- Why: roadmap "Decide ... is the terminal operation, and its outcome guard is a predicate on the declaration."
- Extends: the demand seam (`antecedent-design/src/decision_evaluation.rs`: `DemandSource`, `MeanDemand`, `ArtifactDemand`, `answers_outcome_law`), `law_demand.rs` (`LawDemand`, `decide_over_laws`; compiles and tested), `analysis/propagation_chain_decision.rs`.
- Where: the test file `crates/antecedent/tests/declared_law_decision_engineering.rs` (its include, suite map stem and registry rows are in place).
- Done when: provenance record (expected-utility decision) and a verification record (W-21); a Python call (Y-15); the four demand sources share one outcome guard (C-17).
- Notes: The shared outcome requirement is in `antecedent-design/src/law_demand.rs` (C-17). The registered unit has provenance, `declared_law_decision_reference.rs` and Python `DecideNode` exercised in `python/tests/test_nowcast.py`. Release evidence freshness is separate.

### P-15 Attribute and the uncertainty budget
Status: `[~]` · Depends on: P-3, C-38, M-3 · Required for completion: BE-7 · Blocks: P-27, M-4
- Integration: Read the aligned inputs of the executed BE-7 graph. Check that attribution does not rerun a different composition.
- What: the layer budget route: layers measurement, mechanism, transport, structure choice and forecast as factors of the plan; the interaction remainder stated; shares sum to the total within the stated tolerance on a composed result. The Shapley reference (R `sensitivity`) is checked for availability or replaced by a Python reference.
- Why: roadmap "Uncertainty budget"; done 4; step 3 puts it last because it needs a variance from every layer.
- Extends: `antecedent-attribution/src/shapley.rs`, `variance_budget.rs`; change attribution exists.
- Where: those files; D2.
- Done when: the budget's parts reproduce the total on a composed result; a budget is never offered in place of a coverage measurement.
- Progress: a terminal law-plan node runs the Shapley variance budget over named columns of one aligned draw law. The same artifact replays the output law and its budget. Native producers still need to retain their layer factors, and the algorithm reference and release verification are open.
- Notes: Shapley reference availability is not checked (unverified).

### P-16 Intervals where a route returns a point
Status: `[~]` · Depends on: P-5, P-6, P-12, M-3 · Blocks: AL-5, M-4
- What: transported mechanisms and discovered-class transport, horizon composition, inverse queries, and policy and regime values that feed a forecast each return an interval, with the dependence between the composed parts carried into it.
- Why: roadmap "Intervals where a route returns a point today"; step 3 exit.
- Extends: `antecedent-model/src/mechanism_transport.rs`, `crates/antecedent/src/analysis/transported_mechanism.rs`, `discovered_transport*.rs`, `horizon_composition.rs`, `antecedent-design/src/inverse_query.rs`, `crates/antecedent/src/analysis/inverse_outcome.rs`.
- Where: as listed.
- Done when: each named route returns an interval and each has its own coverage measurement.
- Notes: `horizon_composition_interval_in` covers linear horizon composition. `typed_transported_mechanism_interval_measurement.rs` covers a specific transport design. Check nonlinear composition, class uncertainty, inverse and policy/regime outputs individually. An input interval used to flag feasibility does not give the inverse solution an interval.

### P-17 General temporal counterfactuals
Status: `[~]` · Depends on: P-6, P-10, M-3 · Required for completion: BE-7 · Blocks: P-27, M-4
- Integration: Exercise BE-7 with unchanged and changed interventions. Preserve the inferred disturbance coupling.
- What: multi-step and nonlinear counterfactuals, counterfactuals on state-space models, and replay of an event path under a changed intervention with the inferred disturbances held fixed; a counterfactual with no change reproduces the observed path.
- Why: roadmap "General temporal counterfactuals"; done 5.
- Extends: `antecedent-model/src/statespace/replay.rs`, `crates/antecedent/src/analysis/events/`, `antecedent-io-core/src/temporal_counterfactual_general_artifact.rs`, `temporal_counterfactual_artifact.rs`, `cross_world_execution_artifact.rs`.
- Where: as listed.
- Done when: a temporal counterfactual with an unchanged intervention reproduces the observed path in a test for each family; the state-space route exists; artifacts declare a law (C-28).
- Notes: the state-space temporal counterfactual route is not started.
- Progress: `temporal_cross_world/general.rs` implements multi-step abduction and replay. `GeneralTemporalCounterfactual` exposes the artifact and `PreparedEventForecast::replay` exists. Verify unchanged actions per family, nonlinear abduction assumptions and declared-law export. State-space disturbance posterior replay remains open.

### P-18 Selection-aware stacking
Status: `[~]` · Depends on: P-8, C-33, M-3 · Required for completion: BE-7 · Blocks: AL-5, P-27, M-4
- Integration: Extend the P-8 path through BE-7. Verify that decision inputs retain selection uncertainty.
- What: the stacked interval accounts for the weights having been chosen on evidence, and is wider than one that ignores selection where it matters; value of information over a stack uses the widened uncertainty.
- Why: roadmap "Stacking of predictive laws with selection-aware uncertainty"; done 6.
- Extends: `antecedent-model/src/compose/stacked.rs`, the 3.1 stacked intervals.
- Where: as listed.
- Done when: a case exists where the stacked interval is wider than the one that ignores selection; its coverage measurement.
- Notes: method, premises and pinned reference are written first (P-26).
- Progress: `antecedent-stats/src/stacking.rs` already implements Bayesian bootstrap refits. The graph calls only `stacking_weights`. Propagate the replicate weights through interval and decision consumers and measure coverage.

### P-19 Regime-aware predictive laws
Status: `[ ]` · Depends on: P-6, M-3 · Required for completion: BE-7 · Blocks: P-27, M-4
- Integration: Check that BE-7 carries membership uncertainty without granting standing to a discovery proposal.
- What: a forecast through discovered regimes or change points carries the uncertainty of membership and of change location, reports it, and the regimes stay a proposal with no standing.
- Why: roadmap "Regime-aware predictive laws"; done 6. The regime coordinate exists (D10); the uncertainty does not.
- Extends: the regime coordinate on `LawDeclaration` (`antecedent-stats/src/result_law/declaration.rs`); discovery of regimes in `antecedent-discovery`.
- Where: as listed.
- Done when: the forecast reports the regime uncertainty it carried; the standing of the regimes is not raised.
- Notes: The deterministic schedule in `law_plan/roll_forward.rs` supplies a regime identity. Membership and change-location posterior mixing, reporting and standing checks remain open.

### P-20 Continuous and multi-surrogate indices
Status: `[x]` · Depends on: none · Blocks: P-21
- What: a surrogate index over a continuous surrogate or several surrogates; standing from validation evidence that shares no observation with the fit.
- Why: roadmap "Continuous and multi-surrogate indices"; step 6.
- Extends: `antecedent-data/src/surrogate.rs`, `antecedent-contract/src/bridge/`.
- Where: `antecedent-contract/src/bridge/surrogate_index.rs` and its unit tests.
- Done when: an index takes its standing from validation evidence disjoint from the fit (the ledger's overlap check).
- Done: `fit_surrogate_index` fits ordinary least squares of the long-term outcome on one or more continuous surrogates. Standing is `DisjointValidation` only when `EvidenceLedger::overlap` of the fit and validation sources is `Independent`. A shared observation withholds standing and keeps the coefficients. A value outside the validation range is refused. Python for this route is Y-11.
- Notes: The fit now checks usable sources and known validation size, rescales translated predictors, reuses row scratch and refuses non-finite results. The ledger checks membership overlap, while row values remain caller-supplied. Streaming Givens QR updates the triangular factor and transformed response without forming normal equations. Five focused tests pass, including near-collinear predictors in either order and refusal of exact affine dependence. The contract crate depends only on core and thiserror, so this path keeps a bounded local QR update.

### P-21 Surrogate-index decision record home
Status: `[x]` · Depends on: P-20 · Blocks: none
- What: a home for the decision record of a surrogate-index result.
- Why: not started before; named by the earlier list.
- Extends: `SurrogateIndex` and `SurrogateIndexDecision`.
- Where: `antecedent-contract/src/bridge/surrogate_index.rs`.
- Done when: the decision record is stored and consumed.
- Done: `SurrogateIndex::decide` records the action, threshold, prediction and whether the index stood on disjoint validation. `SurrogateIndexDecision::store` and `consume` round-trip that record and refuse a changed byte. The home is the surrogate index, not the proposal `DecisionReceipt`.
- Notes: A private fitted identity prevents decisions under substituted sources or modified coefficients. Consumption also checks finite values and threshold consistency. Stored validation describes the fit at decision creation. Current ledger status requires revalidation.

### P-22 Wider measured scope for joint Bayesian transport
Status: `[ ]` · Depends on: M-3 · Blocks: M-4
- What: many sources and many covariates in the transport units' own measurement.
- Why: roadmap; step 8.
- Extends: the joint Bayesian transport units and their measurement assays (`assurance/measurement/`).
- Where: assays for the transport units.
- Done when: the measured scope covers many sources and many covariates; no tiling of the supported range (size limits convention).
- Notes: The facade measurement in `crates/antecedent/tests/joint_bayesian_transport_measurement.rs` names one- and two-source designs. Add unequal sample sizes and noise, many covariates and sources, and varied target designs under ADR 0024.

### P-23 State-space parameters fitted from data
Status: `[~]` · Depends on: P-2, M-3 · Blocks: M-4
- What: Connect estimated state-space parameters to study data and the ledger.
- Why: gap 8.
- Extends: `registry/fit/state_space.rs` and the fitted scalar families.
- Where: as listed.
- Done when: a fitted state-space model feeds the nowcast and the forecast with its evidence in the ledger.
- Notes: `registry/fit/state_space.rs` produces a conditional linear-Gaussian state-space slot. `NowcastDeclaration` still takes declared model parameters. Supply a fitted adapter and demonstrate common evidence in both forecast paths.

### P-24 Sparse observed-history representation
Status: `[ ]` · Depends on: M-3 · Blocks: M-4
- What: a sparse representation of observed history for the temporal recalculation joint.
- Why: not started; size.
- Extends: the temporal recalculation joint (`crates/antecedent/src/analysis/` recalculation modules, `antecedent-core/src/recalc.rs`).
- Where: Trace temporal recalculation storage separately from the missing-observation handling in the nowcast filter.
- Done when: the joint scales with observed entries, not the dense grid.
- Notes: No sparse temporal joint or scaling test identified. Compare equal observed counts on grids of increasing width.

### P-25 Scope record artifact for assessments consumed from older artifacts
Status: `[x]` · Depends on: P-13 · Blocks: none
- What: assessments consumed from older artifacts stay unbound; a scope record artifact binds them.
- Why: not started; done 3.
- Extends: `PredictiveAssessmentMeta` scope field.
- Where: `antecedent-io/src/predictive_assessment_artifact.rs`.
- Done when: an older artifact can be consumed with an explicit scope record and is never silently treated as scoped.
- Done: `export_scope_record` seals `predictive_assessment_scope_v1` for the replayed laws and does not bind the assessment. Consuming an artifact with no stored scope leaves it unbound (`scope_unbound` on a law-bound use). `bind_scope_record` binds only a record of those laws; another record is `predictive_assessment.wrong_contract` and the assessment stays unbound. Python: `PredictiveAssessment.export_scope_record` and `bind_scope_record`.
- Notes: none.

### P-26 Method records for the new capabilities
Status: `[x]` · Depends on: none · Blocks: none
- What: the method, premises and pinned external reference of each capability that has none in ADR 0049: the nowcast state-space route, temporal counterfactuals, regime-aware laws, selection-aware stacking, the surrogate index and the budget.
- Why: roadmap step 1 "For each capability under Predictive laws, the method, its premises, and the pinned external reference".
- Extends: `adr/0049-predictive-laws.md` (written into the record that owns the subject, in place); D2 holds three pins.
- Where: ADR 0049.
- Done when: each capability has a method, premises and a pinned reference or a hand-value statement.
- Done: ADR 0049 "Methods, premises and references" records each of the six. The nowcast is pinned to statsmodels 0.14.4 and the hand-derived local level. Temporal counterfactuals, regime-aware laws, selection-aware stacking and the surrogate index state a hand-value. The budget states the additivity hand-value; the R `sensitivity` comparison remains unexecuted.
- Notes: decided D2 pins only reconciliation, conformal and Shapley.

### P-27 One compiled study across operations
Status: `[~]` · Depends on: P-1, P-3, P-8, P-11, P-15, P-17, P-18, P-19 · Required for completion: BE-7 · Blocks: Y-14, BE-13, M-4
- Integration: Prove the Rust graph first. Give Y-14 the same study and replay fixture. Neither language needs a mixed-study executor.
- What: one compiled study runs a mixed-frequency nowcast, reconciles it over a declared structure, stacks it with a law of another family, gives it a conformal interval, and replays from one artifact; the engineering test names each step and the interval's coverage record.
- Why: roadmap done 1 for this part.
- Extends: the plan graph (C-31) and the chain record wire (`antecedent-io-core/src/propagation_chain_record/`).
- Where: Extend `crates/antecedent/tests/nowcast_engineering.rs` and `python/tests/test_nowcast.py`.
- Done when: the study replays from one artifact and the same study runs from Python.
- Notes: `LawPlan` already supports multiple producers and single-artifact replay. Python exposes NowcastNode, ReconcileNode and DecideNode. The Rust operation enum lacks a conformal node, and Python lacks stack and conformal plan nodes. Add the exact mixed-family study with a coverage record and replay it in both languages.

### 5.4 Part four: composition (C)

Roadmap sentences served: "What may feed what is decided by what each result declares and what
each operation requires, never by a list of pairings. ... This part makes that true of every
capability that produces or consumes a law, existing and new, and only the science prevents a
composition." The deliverables are: a declaration on every law-carrying result (the stored
distribution artifact carries its evidence); admission by declaration; premises and refusals in
four classes; one table of operations; the plan as a graph of operations; units restated as
operations at each input shape; standing and the measurement trail; Python.

Composition is generalization (D17). The items that bring existing capabilities under the rule
sit in this group beside the new machinery: C-19 to C-29 (every producer), C-35 and C-36 (per-pair
surfaces and tables), C-39 to C-42 (refusals and closure), C-43 to C-52 (units), C-53 to C-63
(measurement). Formal work for this part is group F. The design-risk items C-1 and C-2 need a
design review before any parallel implementation (D17).

Exit conditions (roadmap "Done when" 1 to 7): every existing law-producing capability composes
under the rule or is listed with its scientific reason (C-19 to C-29, C-42); no table of permitted
pairings remains (C-36, C-41); every operation has a specification and every implementation
accepts and emits declared laws (C-38, P group); the rule is proved, the kernel machine-checked and
generated compositions replay (F-1 to F-5); a seeded fault in admission, standing or obligation
propagation is caught and its counterexample kept (F-7); a composition reports each operation's
record and design membership and no calibration of its own (C-54 to C-58); chains run as plans in one format with every earlier chain check converted, and
Python offers the same compositions (C-31, C-64, C-43 to C-50, Y group).

```
C-1 -> C-3, C-4, C-8 -> C-19 -> C-20..C-29 -> C-42
C-13 -> C-38 -> C-41 -> F-4
C-2 -> C-31 -> C-30, C-32, C-35, C-36
C-43 -> C-44..C-50 ; C-51 ; C-52
C-54 -> BE-10 -> C-55, C-56 -> C-57 -> C-59 ; C-54 -> C-58
C-54, C-63, AL-3 -> C-62 after BE-17 for affected inputs
```

### C-1 Design review: one representation of a probability law
Status: `[x]` · Depends on: none · Blocks: C-3, C-16, C-19
- What: a written design, reviewed before any parallel implementation, of how the many representations of a probability law relate without losing scientific meaning. The representations to place: `ResultLaw` (7 forms: Moments, Gaussian, Mixture, Table, LocationScale, Product, Draws) with `LawDeclaration`; `DistributionArtifact` and `DistributionMeaningWire` (7 variants); `LawArtifact`, `SourceLawRecord`, `OfferedLaw`, `DrawPlan` (`law_carriage.rs`); `ForecastLaw` (8 per-case shapes); `JointGaussian`; `TemporalPath`; `EventLaw`; the chain's one-column draws; columnar posterior draws in `antecedent-prob`; `joint_law` in `antecedent-stats`.
- Why: design risk (D17). A unification that merges a posterior over a parameter with a predictive law, an observational with an interventional reading, or a set form with an average, removes a scientific distinction.
- Extends: `antecedent-stats/src/result_law/` and ADR 0049 ("A declared law"); the design is written into ADR 0049 in place (no new ADR).
- Where: the types above; the vocabulary mapping in appendix D.1 is the starting evidence.
- Done when: for every representation the design states keep, convert (with the conversion and its loss), or fold; which scientific distinctions must survive (subject, basis, reading, coordinates, regime, evidence, obligations, set versus single, exact versus draws); that wire bytes of stored artifacts do not change; and a conversion test list. The owner reviews it before C-3, C-4, C-8, C-16 and the producer items start in parallel.
- Notes: the larger the surface, the larger the risk; sized by the 7 + 8 + 7 forms and the 41 producer files of appendix C.1.
- Done: The reviewed design is in [D.3 common law representation](#d3-c-1-common-law-representation) and ADR 0049. It includes a test list for the conversion work.

### C-2 Design review: the planner as a graph
Status: `[x]` · Depends on: none · Blocks: C-31
- What: a written design, reviewed before implementation, of generalizing the planner to a graph of operations with a declared law per node. Identity preservation for existing chains was part of this design until D30 retired the earlier formats.
- Why: design risk (D17); roadmap "The plan as a graph of operations" (its identity-preservation sentence was replaced by D30).
- Extends: the propagation chain (`crates/antecedent-contract/src/propagation_chain.rs`: `check_propagation_chain`, `legacy_operator_fits`, `LawMeaning` line 334, `MAX_CHAIN_ANCESTRY_CELLS` line 782), its record wire (`crates/antecedent-io-core/src/propagation_chain_record/{bounds,identity,wire}.rs`), the facade decision (`analysis/propagation_chain_decision.rs`: `prepare_chain_decision`, `compile_transported_law_chain_decision`, `ChainLawDemand`) and the recalculation planner (`antecedent-core/src/recalc.rs`: `Stage`, `RecalcPlan::plan`, `StageStatus`, `StageIdentity`; lowered by `analysis/lowering/chain.rs` as `RecalculationSelective`). One planner serves both (the roadmap says no second compiler).
- Where: those files; the stored identity inputs.
- Done when: the design states how an existing chain embeds in the graph with the same identity bytes; how node typing uses declared laws (vector valued, one stage kind per operation, `class_fits` removed); how admission consults the specifications; how selective recalculation walks plan nodes; and the golden identities and artifacts from existing chains that the implementation must reproduce.
- Done: The reviewed design is in [D.4 plan graph](#d4-c-2-plan-graph) and ADR 0049. The baseline fixtures pin the pre-refactor artifact bytes and identities.

### C-3 Meaning mapping for `DistributionMeaning`
Status: `[x]` · Depends on: C-1 · Blocks: C-4, C-19
- What: `DistributionMeaning` (7 variants) maps to subject, basis and reading both ways. Compiles and tested.
- Why: one subject, basis and reading mapping.
- Extends: `crates/antecedent-design/src/law_vocabulary.rs` (`coordinate_of`, `declare_law`, `meaning_of`, `facets_of`, `meaning_declaration`, `NoArtifactMeaning`), `crates/antecedent-contract/src/quantity.rs:237`.
- Where: as listed; table in appendix D.1.
- Done when: done for this vocabulary.
- Notes: `DistributionMeaning` is named in 227 files of `crates` by the identifier count (235 in crates and python); stated with its method.
- Progress: Every distribution meaning round-tripped through the declared facets. Unnamed combinations were refused.

### C-4 Mapping the other meaning vocabularies and wire spellings
Status: `[x]` · Depends on: C-3 · Blocks: C-17, C-28
- What: `LawMeaning` (4 variants: Sampling, Posterior, Predictive, Innovation; 51 files), `EventLawMeaning` (7 variants: Fixture, VerifiedExternal, Fixed, PlugIn, RecursiveRefit, WeightedBelief, Intervened; 6 files) map to the one vocabulary; the wire spellings (`DistributionMeaningWire`, the chain record) keep their bytes.
- Why: three vocabularies mix basis and reading (gap 3): the chain collapses `PosteriorPredictive`, `InterventionalPredictive` and `EmpiricalOutcome` to `LawMeaning::Predictive`.
- Extends: `law_vocabulary.rs` (C-3); `antecedent-contract/src/propagation_chain.rs:334`; `crates/antecedent/src/analysis/events/mod.rs:513`; `antecedent-io-core/src/quantity_wire.rs:128`; `result_law` `Reading`, `ReadingKind`, `Subject`, `Basis` (a fifth spelling).
- Where: as listed.
- Done when: every value of `LawMeaning` and `EventLawMeaning` has a stated subject, basis and reading, with the reading carried separately where the value alone does not say; wire bytes unchanged (golden test).
- Notes: the chain's outcome guard reading `Predictive` plus the regime label passes an observational predictive law whose coordinate carries the action's regime label (B-4, C-17).
- Done: the legacy chain and event tags map to common law facets. A predictive chain tag
  omits the subject and causal reading. The sampling tag does not distinguish an estimator's
  sampling law from a bootstrap. A legacy event tag with no reading or basis keeps that
  facet unstated. Existing decision and artifact behavior has no breaking changes.
- Progress: Legacy chain and distribution wire spelling checks passed, including CBOR byte equality, along with the independent event reading and basis checks.

### C-5 `ResultLaw` forms and declared operations
Status: `[x]` · Depends on: none · Blocks: C-6, C-9, C-10, C-31
- What: the seven forms, declared operations, empirical statements and alignment, tested inline. Not a registered unit (D1).
- Why: the declared law (ADR 0049).
- Extends: `crates/antecedent-stats/src/result_law/` (`mod.rs`, `gaussian.rs`, `mixture.rs`, `table.rs`, `location_scale.rs`, `product.rs`, `draws.rs`, `empirical.rs`, `alignment.rs`, `compare.rs`; tests in `tests.rs`).
- Where: as listed.
- Done when: done.
- Notes: `result_law::Operation` has 15 variants (`error.rs:77`).
- Progress: The engineering suite checked every form against undeclared operations and verified operation reporting.

### C-6 `LawDeclaration` identity separate from content digest
Status: `[x]` · Depends on: C-5 · Blocks: C-7
- What: a law identity is the digest of declaration, coordinates, provider and evidence; no parameter and no draw enters it; replay also compares the content digest.
- Why: a state law's parameters are carried by the content digest alone.
- Extends: `result_law/identity.rs`, `declaration.rs` (`ResultLaw::law_identity`).
- Where: as listed.
- Done when: done; encoders still need identity-site rows (W-9).
- Notes: a test asserts two marginals of one state-indexed family under state laws of equal declaration have equal law identity and different content digests (W-20).
- Progress: The declaration and coordinate sensitivity, draw independence and distinct content digest tests passed. W-9 retains encoder coverage.

### C-7 Declaration attributes
Status: `[x]` · Depends on: C-6 · Blocks: C-8, C-11, C-14, C-31, Y-8
- What: the declaration has reading, subject, basis, per-column coordinates (variable, role, conditioning events, transform), obligation and evidence references, a declared operation set and one regime coordinate (`1d31bc48e1`).
- Why: ADR 0049 declares eight attributes.
- Extends: `declaration.rs`, `coordinates.rs`, `reading.rs`, `premise.rs` (`Supply`, `Premise`, `Unmet`), `declared.rs` (`DeclaredLaw::requires`, `same_coordinates`, `reading_admits`: the seeds of the admission kernel, F-2).
- Where: as listed.
- Done when: done for the declaration; the regime and intervention fields no longer duplicate each other.
- Notes: gap 2 is closed.
- Progress: Declaration tests passed, including typed refusal when the reading conflicts with the regime.

### C-8 Conversions between a declared law and `DistributionArtifact`
Status: `[x]` · Depends on: C-7 · Blocks: C-16, C-19
- What: both ways. The artifact has no evidence field, so a law read from one has undeclared evidence (C-19).
- Why: stored distributions enter the plan.
- Extends: `crates/antecedent-design/src/law_carriage.rs` (`artifact_of_law` line 267, `law_of_artifact` line 373) and `antecedent-io-core/src/distribution_artifact.rs` (line 303).
- Where: as listed.
- Done when: done for the conversion; evidence is C-19.
- Notes: `320e58b1da`.
- Progress: Artifact round trips preserved the declaration and evidence. Unsupported combinations were refused. C-19 retains its evidence scope.

### C-9 Set form and state-indexed family
Status: `[x]` · Depends on: C-5 · Blocks: C-12, Y-8
- What: the set form (D7) and the state-indexed family (D9); also exercised in `declared_law_decision_engineering.rs`.
- Why: a class whose members disagree is never averaged.
- Extends: `result_law/law_set.rs`, `state_family.rs`.
- Where: as listed.
- Done when: done.
- Notes: Python reads neither (Y-8).
- Progress: Set collapse, unsupported operations, state supply and origin column ordering passed.

### C-10 Location-scale declares a sample
Status: `[x]` · Depends on: C-5 · Blocks: none
- What: the location-scale form derives a sample by the quantile transform (`1d31bc48e1`).
- Why: sampling of Student-t laws into every consumer.
- Extends: `result_law/location_scale.rs`, `mod.rs` (`declares`).
- Where: as listed.
- Done when: done (gap 13 closed).
- Notes: none.
- Progress: The location-scale sample matched the quantile transform of a single uniform stream.

### C-11 Obligations on the declaration
Status: `[x]` · Depends on: C-7 · Blocks: C-37
- What: obligations attach to the law's declaration, and `LawDeclaration::derived` carries the union of the parents' obligations. Not every operation derives its declaration through it (11 call sites of `LawDeclaration::derived` by the old count; 18 lines including tests), and the nowcast and reconciliation state premises as text on the result (C-37).
- Why: roadmap "A declaration on every law-carrying result".
- Extends: `result_law/obligation.rs`, `declaration.rs:325`, `declared.rs:141`.
- Where: as listed.
- Done when: done for the type; C-37 for the callers.
- Notes: none.
- Progress: Derived declarations retained the union of parent obligations. C-37 retains the caller audit.

### C-12 Unit evidence trail
Status: `[x]` · Depends on: C-9 · Blocks: C-61
- What: retain each occurrence and its declared effect, including missing, pending and out-of-design evidence. C-54 integrates the full records and C-59 separately derives error.
- Why: D6.
- Extends: `result_law/standing.rs`; `Standing.lean` for claims; `assurance/identity/standing_sites.toml`.
- Where: as listed.
- Done when: the UnitTrail type retains the entire ordered projection under append. F-8 covers integration and proof.
- Notes: none.
- Progress: The unit trail append test retained every occurrence and used declared effects. F-8 retains integration and proof.

### C-13 One operation vocabulary
Status: `[x]` · Depends on: none · Blocks: C-38
- What: `ExternalCapability` (12 variants, `crates/antecedent-contract/src/external.rs:37`) and `result_law::Operation` (15 variants, `crates/antecedent-stats/src/result_law/error.rs:77`) have no map; one vocabulary shared with provider capabilities. (`antecedent_core::execution_attempt::Operation` is an unrelated type of the same name.)
- Why: roadmap external models done 2: a missing declared operation is a typed refusal.
- Extends: both enums.
- Where: as listed.
- Done when: every provider capability maps to at most one operation and back; a provider runs under an intervention only for operations it declared (tested).
- Notes: gap 14.
- Done: `operation_of` and `capability_of` map each provider capability onto at most one result-law operation and back. An intervention evaluates a provider law only for operations in that map that the declaration lists; a missing one is `provider_law_operation_undeclared`.

### C-14 Fold the facade-local `DeclaredLaw`, `ComposedLaw` and `CaseLaws`
Status: `[b]` · Depends on: C-7 · Blocks: P-11, BE-7, BE-11
- What: `crates/antecedent/src/analysis/conformal_interval.rs` defines a trait `ComposedLaw` (line 164), a struct `DeclaredLaw` (line 174, a facade-local result-law-plus-declaration pair) and `CaseLaws` (line 220). They duplicate `antecedent_stats::result_law::DeclaredLaw`. Fold them into the stats type.
- Why: a parallel structure (D16). The earlier worklist said "the conformal route has no `ComposedLaw` trait"; that was false.
- Extends: `antecedent-stats/src/result_law/declared.rs`.
- Where: `conformal_interval.rs` (`CaseLaws::from_composed` line 249, `from_predictor` line 275); `provider_identity_from_contract` line 201.
- Done when: the conformal route takes the stats `DeclaredLaw`; no facade-local pair remains; artifact bytes unchanged.
- Notes: part of the conformal rework (P-11). Compiled and tested: `ConformalIntervalSpec` holds `Vec<DeclaredLaw>` of the stats type, `declared_laws_of_predictor` replaces `CaseLaws::from_predictor`, and the local trait, struct and set type are removed. The artifact bytes changed (the artifact is new on this branch): it gains the calibration identity, predictor, reading, regime and obligations.

### C-15 One provider identity type
Status: `[ ]` · Depends on: none · Blocks: M-1
- What: provider identity has three spellings converted at the boundary: `ProviderObjectIdentity` (`crates/antecedent-contract/src/external.rs:12`), `ProviderIdentity` (`crates/antecedent-validate/src/predictive_assessment/law.rs:652`) and `ProviderIdentityWire` (`crates/antecedent-io-core/src/provider_verification_artifact.rs:39`). ADR 0049 requires one.
- Why: D16.
- Extends: `ProviderObjectIdentity`.
- Where: as listed; `provider_identity_from_contract` and `provider_digest_from_contract` in `conformal_interval.rs`.
- Done when: one type; the wire form keeps its bytes.
- Notes: none.

### C-16 Fold `law_carriage` types and `ForecastLaw`
Status: `[x]` · Depends on: C-1, C-8 · Blocks: none
- What: `LawArtifact`, `SourceLawRecord`, `OfferedLaw` and `DrawPlan` (`law_carriage.rs`) run beside `DistributionArtifact`; `ForecastLaw` (8 per-case shapes: Gaussian, Bernoulli, Categorical, FiniteReal, EmpiricalSample, PointEvaluated, JointFinite, JointSample; `predictive_assessment/law.rs:355`) runs beside `ResultLaw`. Fold each into its owner or state why it stays.
- Why: D16; C-1 decides which shapes get forms (unordered categorical and joint finite get forms; point-evaluated stays scorable only).
- Extends: `ResultLaw` and `DistributionArtifact`.
- Where: as listed; `scope.rs` `forecast_law_to_result_law`.
- Done when: no parallel shape enum remains, or each remaining one is listed with its scientific reason.
- Done: each remaining type is listed at the type and at `forecast_law_to_result_law`. `DrawPlan` is an execution request, not a law. `SourceLawRecord` and `LawArtifact` keep the source operation set as lineage so a stored sample is not granted the source CDF. `OfferedLaw` stays the sum of one law, a differing set, and a state-indexed family until an operation asks for one case. Gaussian, Bernoulli, finite real, empirical sample and joint sample already convert. Categorical and joint finite stay case statements because the ordered scalar table would invent an order or drop atom tuples. Point-evaluated stays scorable only: it is the density and distribution function at one observed outcome. The converter refuses those three with that reason.

### C-17 One outcome guard
Status: `[x]` · Depends on: C-4 · Blocks: F-6, P-14
- What: four `DemandSource` implementations carry their own outcome guard: `MeanDemand`, `ArtifactDemand` (`antecedent-design/src/decision_evaluation.rs`, `answers_outcome_law`), `LawDemand` (`law_demand.rs`) and `ChainLawDemand` (facade, `propagation_chain_decision.rs`). The chain's reads the reading label. One predicate on the declaration serves all four.
- Why: roadmap "its outcome guard is a predicate on the declaration"; gap 3 and 5.
- Extends: `LawDemand`'s guard and `outcome_input_requirement` / `ReadingRequirement::outcome_input`.
- Where: as listed.
- Done when: one predicate; an observational law offered as an action's outcome is refused naming the assumption, or carries it; converted chains follow D29 (B-4).
- Notes: adversarial property in F-6.
- Done: `answers_outcome_input` is the predicate. Declarations and facets go through `outcome_input_admission` and `ReadingRequirement::admits_facets`. A stored chain answers only as a predictive carrier (`stored_chain_answers_outcome`); the regime text on a coordinate is not read, so existing chain identities keep their answer. An observational law does not pass an interventional outcome input.

### C-18 Scope types and the accessor
Status: `[ ]` · Depends on: D28 · Blocks: M-1
- What: `PredictiveScope` (`antecedent-model/src/statespace/forecast.rs:49`) and the assessment scope (`PredictorScope`, `ScopedAssessment`) overlap; and the assessment scope is a public field on `PredictiveAssessmentMeta`, a released struct that is not `non_exhaustive`; a newly produced assessment carries no scope unless one is bound afterwards (D28).
- Why: D16 and the semver rule.
- Extends: the assessment scope.
- Where: as listed; whether the two scope types can be one is unverified.
- Done when: every newly produced assessment seals its scope at production; `None` only for decoded artifacts written without one; `PredictiveScope` folded into the declared-law coordinates; ADR 0002's format-version rule checked for the always-present scope; Python parity.
- Notes: none.

### C-19 Evidence carried on stored distributions
Status: `[x]` · Depends on: C-1, C-3, C-8 · Blocks: C-20, C-21, C-22, C-23, C-24, C-25, C-26, C-27, C-28, C-29
- What: the distribution artifact carries the evidence of its law, and the producers that build one declare it, so assessment, conformal calibration, reconciliation and stacking decide overlap from the ledger for them. No new wire field moves a stored identity.
- Why: a law with undeclared evidence cannot be assessed, calibrated, reconciled or stacked (every overlap check is undecidable); roadmap "The stored distribution artifact carries its evidence".
- Extends: `antecedent-io-core/src/distribution_artifact.rs`, `law_carriage.rs`; evidence references on the declaration.
- Where: the `DistributionArtifact::new` and `new_within` call sites (appendix C.1); how evidence is added without moving identity is for the design review (C-1).
- Done when: the artifact carries evidence; a stored artifact from before reads with an explicit "undeclared" marker; the producer items C-20 to C-27 declare theirs.
- Notes: 41 files and about 48 call sites outside tests (per-site test-or-production status unverified).
- Done: `DistributionArtifact` carries `LawEvidence` in the optional section `distribution.evidence`. The section is outside `DistributionIdentity`. An artifact that does not declare evidence keeps its previous bytes, and a stored artifact with no section reads as `LawEvidence::undeclared`, distinct from a declared empty set. `artifact_of_law` and `law_of_artifact` pass that evidence through. C-20 to C-27 declare theirs or list why the observations cannot be named.

### C-20 Producers: joint panel
Status: `[x]` · Depends on: C-19 · Blocks: C-42
- What: the joint panel family declares its laws: `antecedent-io/src/joint_panel_experiment_artifact.rs` (2 sites) and, in the facade, `analysis/joint_panel/{designs, experiment, experiment/joint, experiment/law (3), experiment/native (2), explanation/scientific, ports (2)}`.
- Why: composition done 1.
- Extends: C-19.
- Where: as listed.
- Done when: each site declares its law and its evidence or is listed with the scientific reason it cannot.
- Notes: about 14 sites.
- Done: every `DistributionArtifact` constructor in these files carries evidence. A compiled panel fit cannot name the ledger observations it was fitted on, so that law is `LawEvidence::undeclared`. A prior or an experiment that already names row digests declares that set, and conditioning unions it with the experiment rows. Projection adds no observations.

### C-21 Producers: bridge and transport decisions
Status: `[x]` · Depends on: C-19 · Blocks: C-42
- What: `antecedent-io-core/src/{bridge_distribution (2), bridge_joint_outcomes, bridge_posterior_interval, bridge_trial_interval}.rs` and `analysis/bridge_transport_decision.rs`.
- Why: as C-20.
- Extends: C-19.
- Where: as listed; `source_law_meaning`, `compile_bridge_transport_decision` (B-3).
- Done when: as C-20.
- Notes: about 6 sites.
- Done: an identity or declared affine map, and a measurement correction whose rates were declared, keep the source law's evidence. A trial-level line or an estimated correction names a validation, replicate, or provider sample that is not a ledger digest in hand, so that table is undeclared. Posterior and trial intervals and the transport decision follow the same rule.

### C-22 Producers: arrival, policy and decision claims
Status: `[x]` · Depends on: C-19 · Blocks: C-42
- What: `analysis/{adaptive_choice_arrival, checked_arrival_decision, dependent_policy, longitudinal_arrival_adapter, decision_claims, native_claims}.rs`.
- Why: as C-20.
- Extends: C-19.
- Where: as listed.
- Done when: as C-20.
- Notes: 6 files.
- Done: an arrival that holds observation digests declares that set. A claim or policy whose only identity is a program or dependence label, not a ledger digest, stays undeclared rather than claiming it rests on nothing.

### C-23 Producers: preference decisions
Status: `[x]` · Depends on: C-19 · Blocks: C-42
- What: `analysis/preference_decision.rs` (3 sites) and `analysis/execute/{compile_preference, design}.rs`.
- Why: as C-20.
- Extends: C-19.
- Where: as listed.
- Done when: as C-20.
- Notes: about 5 sites.
- Done: preference laws that already carry evidence keep it. A design posterior's refit rows are the estimator's resampling beside a program dependency digest, which is not the observation set, so that law stays undeclared. The constructor is `execute/compile_preference/design.rs`; there is no separate `execute/design.rs`.

### C-24 Producers: mechanism revision and stacked laws
Status: `[x]` · Depends on: C-19 · Blocks: C-42
- What: `analysis/mechanism_revision.rs`, `analysis/mechanism_revision/joint.rs` and stacked laws (`antecedent-model/src/compose/stacked.rs`).
- Why: as C-20.
- Extends: C-19.
- Where: as listed.
- Done when: as C-20.
- Notes: none.
- Done: a revised law keeps the source evidence it can name. A stack's evidence is the union of the candidates' fit identities and the validation rows; a declared mechanism rests on no observations, and any candidate that cannot name its fit leaves the union undeclared.

### C-25 Producers: observation, finite joint, graph imputation and joint response
Status: `[x]` · Depends on: C-19 · Blocks: C-42
- What: `antecedent-io-core/src/observation_query_artifact.rs`, `analysis/{finite_joint_observation, graph_imputation, joint_participant_inference}.rs`, `analysis/prepared/joint_response.rs`.
- Why: as C-20.
- Extends: C-19.
- Where: as listed.
- Done when: as C-20.
- Notes: none.
- Done: a conditioned law unions the parent evidence with the observation rows it can name. Imputation and a joint response that hold no ledger digests stay undeclared. A declared model with no observations uses the empty set.

### C-26 Producers: robust, inverse, design and composition terminals
Status: `[x]` · Depends on: C-19 · Blocks: C-42
- What: `antecedent-design/src/{composition_boundary, decision_eval, decision_robust_artifact/scenario_carrier, inverse_forward_source, inverse_query_artifact, program_search (2), sensitivity_decision}.rs` and facade `analysis/{composition_decision_terminal}.rs`, `analysis/execute/compile_robust.rs`.
- Why: as C-20.
- Extends: C-19.
- Where: as listed.
- Done when: as C-20.
- Notes: none.
- Done: a terminal that is a map of a source law keeps that law's evidence. A scenario or inverse query whose observations are not ledger identities in hand stays undeclared. A declared search with no observations uses the empty set.

### C-27 Producers: events and cyclic evidence
Status: `[x]` · Depends on: C-19 · Blocks: C-42
- What: `analysis/events/dynamics.rs` and `analysis/cyclic_evidence/composition.rs`.
- Why: as C-20; event laws return `EventLaw`.
- Extends: C-19; P-7.
- Where: as listed.
- Done when: as C-20.
- Notes: none.
- Done: a cyclic composition unions source evidence and is undeclared when any source is. An event path projected to a fixed-width draws law stays undeclared: `EventLaw` stores paths, weights, and `EventLawMeaning`, not ledger identities, and the program identity is not that set.

### C-28 Law-bearing types no producer item names
Status: `[x]` · Depends on: C-4, C-19 · Blocks: C-42
- What: bootstrap and rollout resampling (`antecedent-estimate/src/rollout_resampling.rs`, `temporal_response/bootstrap.rs`), `cross_world_execution_artifact.rs`, `temporal_counterfactual_artifact.rs`, `temporal_counterfactual_general_artifact.rs`, `propagation_chain_record/wire.rs` (all in `antecedent-io-core/src` except the first two) declare a law or convert to one; the wire spellings of `LawMeaning` and `DistributionMeaningWire` map to the one vocabulary with their bytes unchanged.
- Why: composition done 1.
- Extends: C-4, C-19.
- Where: as listed.
- Done when: each type declares a law, converts to one, or is listed with its scientific reason.
- Notes: none.
- Done: each type states why it is not a declared law. A chain source keeps the legacy meaning spelling, which leaves the reading unstated and a sampling source's basis unstated. Bootstrap and rollout resampling keep draw rows whose dependence label is not a ledger digest. Cross-world and temporal counterfactual artifacts keep path or world records that are not a fixed-width law; a projection would drop the path. Wire bytes of the legacy spellings are unchanged.

### C-29 Effect estimates with a sampling or posterior law
Status: `[x]` · Depends on: C-19 · Blocks: C-42
- What: about 50 modules of `antecedent-estimate` retain draws; each converts through the artifact where its producer builds one. No list says which do.
- Why: acceptance step 4 (closure of carriage).
- Extends: C-19; the compiled-path classification (C-42).
- Where: `crates/antecedent-estimate/src/` (the count of about 50 modules is the earlier count; unverified).
- Done when: a list exists naming each module's route to a declared law or the reason it has none.
- Notes: sized by the module list. The earlier count of about 50 was unverified; the census is 89 modules.
- Done: each module below names its route to a declared law or the scientific reason it has none. Modules that return only a point, a standard error, or an interval are excluded.

89 modules under `crates/antecedent-estimate/src` retain draws, a posterior sample, or a closed-form posterior. The earlier "about 50" was unverified. None of these modules builds a `DistributionArtifact` or calls `with_evidence`. Where a producer outside the crate builds one, that call is `DistributionArtifact::new` or `new_within` and it does not call `with_evidence`. `law_of_artifact` is the only reader that turns that artifact into a `DeclaredLaw` (`ResultLaw::Draws`).

Modules that sample and then return only a point, a standard error, or an interval are not listed. That includes `count_fitted_posterior.rs`, `iv_bounds.rs`, `trajectory_survival.rs`, `association.rs`, `posterior_mean.rs`, `util/bootstrap`, `measurement/posterior.rs`, `temporal_mediation/shared.rs`, and `temporal_sequential/bootstrap.rs`.

**CausalPosterior, then a legacy posterior artifact, then `convert_legacy_posterior` (`new_within`, no `with_evidence`), then `law_of_artifact`.** The encoder is `encode_causal_posterior_with_payload`. Evidence stays undeclared.

1. `bayesian/gcomp.rs` | `BayesianGComputationAte::fit` and `BayesianTemporalGcomp::fit` → `CausalPosterior` | converts through `DistributionArtifact`
2. `bayesian/mod.rs` | `nonidentified_with_prior` → `CausalPosterior` | same route; the draws are prior-predictive and identification stays not identified
3. `bayesian_mediation.rs` | `compose_temporal_mediation`, `compose_temporal_mediation_mechanisms`, `compose_temporal_mediation_set`, `couple_mediation_mechanisms` → `CausalPosterior` | same route
4. `envelope.rs` | `aggregate_effect_envelope`, `aggregate_effect_envelope_with_atom_status`, `aggregate_mixture_functional_envelope` → `CausalPosterior` | same route; `GraphEffectDraws` is the per-graph input that is mixed in
5. `joint_coefficients.rs` | `with_coefficient_columns` → `CausalPosterior` | same route; coefficient columns are attached to an existing posterior
6. `static_mediation.rs` | `estimate_static_mediation_bayesian` → `(TemporalMediationEstimate, CausalPosterior)` | same route for the posterior
7. `temporal_sequential.rs` | `estimate_sustained_window`, `estimate_sequence_overlays`, `estimate_sequence_mechanisms` → `(EffectEstimate, Option<CausalPosterior>)` | same route when the posterior is present; `SequentialBayesianMechanism` also keeps each node's `CausalPosterior`
8. `white_innovation_posterior.rs` | `fit_white_innovation_posterior` → `WhiteInnovationPosterior` | the `posterior` field uses the same route; the whiteness report is a residual test, not a law

**Joint panel draws. The producer is `numerical_law_source` / `numerical_project_law_source` in `analysis/joint_panel/ports.rs`. C-20 attaches evidence there: the compiled fit stays undeclared because it cannot name ledger observations.**

9. `joint_panel.rs` | `fit_panel` → `PanelFit` | converts through `DistributionArtifact`
10. `joint_panel/time_varying.rs` | `fit_temporal_panel` → `TemporalPanelFit` | same producer route
11. `joint_panel/streaming.rs` | `project_panel_law`, `project_temporal_law` → `PanelProjectedLaw` | no declared law: one linear functional of the parent slots, failed slots kept; the artifact is built from the parent fit, not from `PanelProjectedLaw`
12. `joint_panel/decomposition.rs` | `decompose_panel_law`, `decompose_invariant_law`, `decompose_temporal_law` → `PanelDecomposition` | no declared law: each slot is the four-part mechanism split of a parent draw, kept for the joint moments of those contributions

**Exposure imputations. `export_exposure_draws` writes a legacy posterior; `convert_legacy_posterior` builds the artifact without `with_evidence`.**

13. `measurement/measured_exposure.rs` | `impute_exposure` → `ExposureDraws` | converts through `DistributionArtifact`

**Dirichlet(1,…,1) posterior of a mean score. Draws stay on `ScorePosterior`. No producer builds a `DistributionArtifact`.**

14. `score_posterior.rs` | `bayesian_bootstrap_score_posteriors` → `Vec<ScorePosterior>` | no declared law: nonparametric posterior of one score mean
15. `complier_posterior.rs` | `bayesian_complier_effect` → `ComplierEffectPosterior` | no declared law: three score posteriors aligned on the same weights; the ratio is not a principal-strata likelihood
16. `policy_value_posterior.rs` | `bayesian_binary_policy_value` → `BinaryPolicyValuePosterior`; `bayesian_sequential_regime_value` → `SequentialRegimeValuePosterior` | no declared law: posterior of the mean augmented score under known randomization
17. `sequential_aipw_inference.rs` | `bayesian_sequential_contrast` → `SequentialContrastPosterior` | no declared law: same score posterior of a cross-fit sequential contrast
18. `interference_small_arm.rs` | `estimate_cluster_interference_small_arm_posterior` → `Option<(InterferenceEstimate, ScorePosterior)>` | no declared law: same score posterior
19. `joint_design/local_instrument.rs` | `local_instrument_effect` → posterior `Option<Vec<[f64; 3]>>` | no declared law: the complier, intention-to-treat, and first-stage draws copied in alignment; the finite-draw guard is not a posterior support certificate
20. `interference.rs` | `estimate_cluster_interference_bayesian_bootstrap` → `(InterferenceEstimate, ScorePosterior)` shares that score route; `estimate_interference_bayesian` → `BayesianInterferenceEstimate` | no declared law for the second: `contrast_draws` are a Gaussian additive potential-outcome model and do not inherit the design-based Horvitz–Thompson law

**Posterior-row artifact (`PosteriorRowResultWire`): mean, equal-tailed interval, and covariance of the draws. Not a `DistributionArtifact`. The draw vector stays on the estimate.**

21. `dose_grid_posterior.rs` | `estimate_dose_grid_posterior`, `CompiledDoseGridPosterior::execute` → `DoseGridPosterior` | no declared law: the sealed row is those moments
22. `dose_basis_regression.rs` | `fit_basis_regression` → `BasisPosterior` | no declared law: draw-major coefficient draws the dose grid evaluates; exact Gaussian covariance only when residual variance is known
23. `continuous_dose_posterior.rs` | `fixed_dose_policy_posterior` → `DosePolicyPosterior` | no declared law: policy and reference draws; the study row stores the posterior-row moments
24. `quantile_posterior.rs` | `randomized_quantile_posterior` → `QuantilePosterior` | no declared law: control and treated draws; the study row stores the moments
25. `survival_posterior.rs` | `randomized_piecewise_survival_posterior` → `PiecewiseSurvivalPosterior` | no declared law: survival-difference and RMST-difference draws; the study row stores the moments

**Other retained samples. No producer builds a `DistributionArtifact`.**

26. `bayesian_iv.rs` | `fit_bayesian_iv` and the fixed-variance and joint-loading variants → `BayesianIvEstimate` | no declared law: posterior draws of the IV functional under the stated Gaussian stages
27. `bayesian_local_ratio.rs` | `fit_bayesian_local_ratio` → `BayesianLocalRatioEstimate` | no declared law: aligned ratio, reduced-form, and first-stage draws
28. `bayesian_panel_did.rs` | `fit_bayesian_cross_section_did`, `fit_bayesian_panel_did`, `fit_bayesian_augmented_panel_did` → `BayesianDidEstimate` | no declared law: effect draws of the normal-inverse-gamma difference-in-differences model
29. `bayesian_rd.rs` | `fit_bayesian_sharp_rd` → `BayesianRdEstimate` | no declared law: draws of the jump
30. `bayesian_robust_ate.rs` | `estimate_bayesian_robust_ate` → `BayesianRobustAteResult` | no declared law: posterior draws of the cross-fit robust effect
31. `bayesian_staggered_event_study.rs` | `fit_bayesian_event_study` → `Vec<BayesianEventTimeEffect>` | no declared law: one draw column per event time
32. `bayesian_synthetic_control.rs` | `fit_bayesian_synthetic_control` → `BayesianSyntheticControlEstimate` | no declared law: effect draws and period-effect draws
33. `smoothed_dose_posterior.rs` | `smoothed_dose_posterior` → `SmoothedDosePosterior` | no declared law: the smoothed-dose artifact stores the model and the posterior-row moments and recomputes the draws on replay
34. `lagged_instrument.rs` | `fit_lagged_instrument_posterior` → `LaggedInstrumentPosterior` | no declared law: effect draws; the shared first-stage diagnostic is not a posterior mean of the compliance probability
35. `local_ratio_design.rs` | `posterior_temporal_local_ratio` → `TemporalRatioPosterior` | no declared law: block Bayesian-bootstrap draws of the ratio, then summarized
36. `measurement_transport_pooled.rs` | `transport_pooled_differential_prevalence` → `PooledDifferentialCorrection` | no declared law: simulation draws of a corrected prevalence; calibration is not measured
37. `penalized_propensity_posterior.rs` | `PropensityCoefficientPosterior::fit` → `PropensityCoefficientPosterior` | no declared law: coefficient draws of the propensity; the module refuses them as a posterior of the weighting effect
38. `temporal_penalized_score.rs` | `PosteriorPropensity::fit` → `PosteriorPropensity` | no declared law: propensity-coefficient draws; the inverse link of the mode is not a posterior probability
39. `temporal_link.rs` | `BayesianLink::fit` → `BayesianLinkPosterior` | no declared law: one contrast per coefficient draw
40. `temporal_slope_design.rs` | `TemporalSlopeDesign::posterior` → `SlopePosterior` | no declared law: Gaussian-likelihood coefficient draws with plugged-in residual variance and serial tempering
41. `heterogeneity_robust_did.rs` | `posterior_rollout_did` → `RolloutDidPosterior` | no declared law: joint Bayesian-bootstrap columns of every rollout cell under a vanishing Dirichlet process on the units
42. `randomized_posterior.rs` | `posterior_arm_contrasts`, `posterior_arm_contrasts_with_draws`, `posterior_two_arm`, `posterior_factorial_2x2` → `RandomizedPosterior` | no declared law: a likelihood posterior of arm contrasts; the randomization-design interval is a different object
43. `joint_bayesian_transport.rs` | `fit_joint_bayesian_transport` → `JointTransportFit` | no declared law: `JointDraws` are stored as `JointDrawsWire` on the joint-transport artifact, not converted
44. `learned_joint_transport.rs` | `fit_learned_joint_transport` → `LearnedJointFit` | no declared law: same `JointDrawsWire` carriage
45. `joint_design/instrumented.rs` | `instrumented_joint_posterior` → `JointDesignPosterior` | no declared law: realization-major joint world expectations sharing each mechanism draw
46. `joint_design/gaussian_longitudinal.rs` | `gaussian_longitudinal_posterior` → `JointDesignPosterior`; `gaussian_longitudinal_bootstrap` → `LongitudinalGaussianBootstrap` | no declared law: posterior draws, and bootstrap realizations with failed slots left in place
47. `joint_design/synthetic.rs` | `synthetic_joint_posterior` → `JointDesignPosterior` | no declared law: same joint design posterior
48. `joint_design/randomized.rs` | `randomized_joint_posterior`, `randomized_weighted_population_posterior` → `JointDesignPosterior` | no declared law: same joint design posterior
49. `joint_design/switchback.rs` | `switchback_joint_posterior` → `JointDesignPosterior` | no declared law: same joint design posterior
50. `joint_design/rollout.rs` | `rollout_joint_posterior` → `JointDesignPosterior` | no declared law: same joint design posterior
51. `joint_design/longitudinal.rs` | `longitudinal_joint_posterior` → `JointDesignPosterior` | no declared law: Dirichlet longitudinal joint posterior
52. `joint_design/unit_bootstrap.rs` | `joint_unit_bootstrap` → `JointUnitBootstrap` | no declared law: whole-unit refits, failed slots kept
53. `joint_design/static_regime.rs` | `joint_static_regime_bootstrap` → `JointStaticRegimeBootstrap` | no declared law: the point route asserts no joint sampling or posterior law; the bootstrap keeps the refit vectors, failures in place
54. `cyclic_dynamic_inference.rs` | `sample_dynamic_posterior` → `DynamicPosterior`; `bootstrap_dynamic_fit` → `DynamicSamplingLaw` | no declared law: parameter and quantity draws, with failed quantity evaluations left empty
55. `cyclic_likelihood.rs` | `sample_cyclic_posterior` → `CyclicPosterior`; `bootstrap_cyclic_fit` → `Vec<Option<Vec<f64>>>`; `abduce_cyclic_joint` → `CyclicJointAbduction` | no declared law: chain draws of parameters, bootstrap refits, and joint abduction
56. `multiple_imputation/mod.rs` | `ImputationFit::bayesian`, `run` → `MultipleImputationRun` | no declared law: optional complete-data posterior draws; `pool_fits` reduces them by Rubin's rules to a point and a variance
57. `multiple_imputation/pool.rs` | `stack_posterior` → `StackedPosterior` | no declared law: the imputations' draws concatenated
58. `response/joint_linear.rs` | `JointLinearPreparation::execute` → `JointLinearEvaluation` | no declared law: column-major world draws on shared slots, failed slots kept as NaN, in memory only
59. `response/bayes.rs` | `ContinuousResponseEstimator::estimate_bayesian` → `CausalResponse` | no declared law: `CredibleDraws` are in-process only; the response artifact drops them and decodes `None`
60. `response/frontdoor_derivative.rs` | the frontdoor derivative path sets `CredibleDraws::scalar` on the response uncertainty | no declared law: same in-process-only carriage
61. `temporal_response/bayes.rs` | `retained_response_draws`, `retained_joint_trajectory_draws` → `Option<CredibleDraws>` | no declared law: retained only when the columns are one posterior law (one horizon, or one horizon's doses); several horizons retain nothing; the artifact drops `CredibleDraws`
62. `temporal_response/surface.rs` | `publish_joint_replicates`, from `TemporalResponseEstimator::estimate` when joint replicates are requested | no declared law: the joint bootstrap table is a support diagnostic, not a distribution artifact
63. `temporal_response/bootstrap.rs` | `bootstrap_surface`, `bayesian_bootstrap_surface`, and the gapped variants → `Option<SurfaceBootstrap>` | no declared law: C-28 owns this module; joint circular-block coefficient replicates; it does not build a `DistributionArtifact`
64. `rollout_resampling.rs` | `resample_draws` → `Vec<Option<Vec<f64>>>` | no declared law: C-28 owns this module; whole-procedure replicate vectors, a failed refit left `None`. `resample_procedure` reduces them to a `ReplicateSummary` and drops the vectors. It does not build a `DistributionArtifact`
65. `temporal_block.rs` | `aligned_block_bootstrap`, `gapped_aligned_block_bootstrap`, `row_block_bootstrap_vec`, `gapped_row_block_bootstrap` → `RowBlockDraws` | no declared law: the refit values on shared calendar blocks
66. `temporal_design/mod.rs` | `bayesian_bootstrap`, `posterior_by_cluster_weights`, `summarize_draws` → `PosteriorSummary` | no declared law: coordinate-major Bayesian-bootstrap draws
67. `temporal_design/dose.rs` | `fit_dose` → `DoseFit` | no declared law: embeds that `PosteriorSummary`
68. `temporal_design/observational.rs` | `fit_observational_excursion` → `ObservationalFit` | no declared law: embeds that `PosteriorSummary`
69. `temporal_design/quantile.rs` | `fit_quantile` → `QuantileFit` | no declared law: embeds that `PosteriorSummary`
70. `temporal_design/regime.rs` | `fit_static_regimes` → `RegimeFit` | no declared law: embeds that `PosteriorSummary`
71. `temporal_design/survival.rs` | `fit_regime_survival` → `SurvivalFit` | no declared law: embeds that `PosteriorSummary`
72. `temporal_design/misclassification.rs` | `correct_posterior` → `PosteriorSummary` | no declared law: the same draws after a validation correction
73. `recovery.rs` | `consume_retained_recovery_plan` → `CertifiedInterventionEvaluation` | no declared law: weighted compiled intervention draws, inadmissible draws kept; the evaluation is that weighted set, and nothing turns it into a `DistributionArtifact`
74. `recovery_sampled.rs` | `estimate_sampled_recovery`, `replay_sampled_recovery` → `SampledRecoveryResult` | no declared law: `replicate_effects` of the whole-method bootstrap are kept beside the interval
75. `statistical_transport.rs` | `evaluate_statistical_transport` → `StatisticalTransportEstimate`; `z_transport_bootstrap_law_draws`, `mz_transport_bootstrap_law_draws` → replicate laws | no declared law: outer-bootstrap replicates of the transported table, retained for covariance
76. `transport.rs` | `trial_to_target_bayesian_bootstrap`, `trial_to_target_bayesian_bootstrap_blocks` → `Vec<f64>` | no declared law: Bayesian-bootstrap draws of the trial-to-target effect
77. `transport_weighted_target.rs` | `trial_to_weighted_target_bayesian_bootstrap` → `Vec<f64>` | no declared law: the same construction with target weights
78. `experimental_fit/posterior.rs` | `posterior_recovery` → `RecoveredEstimate` | no declared law: identified posterior blocks of the experimental recovery
79. `functional_distribution/effect.rs` | `estimate_shared_pieces` → `Option<SharedPieceFits>`; `shared_replicate_draws` → `Vec<Vec<f64>>` | no declared law: one shared bootstrap of several pieces, internal to compiled execution
80. `measurement/continuous.rs` | `correct_continuous_error` → `CorrectedContinuousEffect` | no declared law: `bootstrap_estimates` of the corrected coefficient; the delta-method path leaves the vector empty
81. `nonlinear_mediation.rs` | `estimate_nonlinear_mediation` → `NonlinearMediationEstimate` | no declared law: each successful replicate's direct, indirect, and total effects are kept
82. `smoothed_dose.rs` | `smoothed_dose_interval_internal` → `SmoothedDoseIntervalRun` | no declared law: successful replicate grids are kept; a failure withholds the interval and does not drop the successful replicates
83. `temporal_dependent_interval.rs` | `dependent_unit_interval`, `checked_paired_effect_interval` → `DependentInterval` | no declared law: every replicate record is kept with the interval
84. `learned_trial.rs` | `estimate_trial_aipw`, `estimate_trial_aipw_with_factories` → `TrialAipwEstimate` | no declared law: successful replicate estimates stay in order; failures are not dropped in order to publish an interval

**Closed-form posterior. No draws, so `law_of_artifact` does not apply, and no producer returns a `DeclaredLaw`.**

85. `gaussian_linear_posterior.rs` | `conjugate_posterior`, `conjugate_posterior_from_residuals` → `GaussianLinearPosterior` | no declared law: exact normal-inverse-gamma posterior; a linear functional's marginal is Student-t
86. `switchback_posterior.rs` | `posterior_switchback` → `SwitchbackPosterior` | no declared law: Student-t marginals on `SwitchbackMarginals`; the design-based switchback interval is not this posterior
87. `categorical_treatment_posterior.rs` | `posterior_categorical_treatment`, `posterior_categorical_from_summary` → `CategoricalTreatmentPosterior` | no declared law: Student-t contrast posteriors of the Gaussian linear model
88. `adaptive_inference.rs` | `bayesian_posterior` → `BayesianPosterior` | no declared law: conjugate Beta-Bernoulli of each arm's success probability under the likelihood principle
89. `choice_inference.rs` | `choice_posterior` → `ChoicePosterior` | no declared law: conjugate Dirichlet of option shares; stated choices do not identify a causal effect

Count: 89. Thirteen convert through a `DistributionArtifact` (1–10 and 13). Seventy-six have no declared law.

### C-30 Plan node to law
Status: `[b][r]` · Depends on: C-31 · Blocks: C-35, BE-7
- What: a plan node yields a declared law.
- Why: the plan is a graph of operations whose nodes are laws.
- Extends: C-31; the declared law.
- Where: the chain node type in `propagation_chain.rs`.
- Done when: each node's output is a declared law and each node's input requirement is met by a declaration.
- Progress: the native nowcast and reconciliation nodes return `DeclaredLaw` and reconciliation reads the operation requirement before accepting the input. Legacy chain records keep their versioned wire projection.
- Notes: none.

### C-31 Propagation chain extended to the plan graph
Status: `[x]` · Depends on: C-2, C-5, C-7 · Blocks: C-30, C-32, C-35, Y-14, Y-16a, Y-16, BE-7, BE-9, C-64, C-66
- What: a declared law per node, a stage kind per operation, `class_fits` removed. The earlier chain formats are retired by D30 (C-64).
- Why: roadmap "The plan as a graph of operations"; done 7.
- Extends: the propagation chain and its record wire; the recalculation planner (one planner).
- Where: as C-2.
- Done when: (as reached before D30) golden identities of existing chains reproduce; a graph with two operations of different producers compiles, runs as one study and replays from one artifact; the same plan runs from Python.
- Notes: use the fixed baseline fixtures from D.4 for any change to lowering, sealing or replay.
- Progress: the independent-product chain now runs a retained, slot-indexed graph through
  the normal compile, execute and replay routes. The same lowering serves the existing
  concrete chains. Deferred chains lower the existing bound record after moments are
  supplied. Version-specific encoding and identity writers stay at the format boundary.
  The native graph compiles a nowcast and minimum-trace reconciliation under one
  program identity, with one physical stage and declared law per node. Rust and Python
  replay the graph from one artifact and verify each law's identity and content digest.
- Compatibility: the native declared-law payload uses version 5. Existing chain entry
  points, encodings and identities are unchanged. No breaking changes were introduced.


### C-32 Selective recalculation through plan nodes
Status: `[x]` · Depends on: C-31 · Blocks: none
- What: a changed input recalculates the plan nodes that depend on it and no others, through the one planner.
- Why: roadmap "reuse after a dependency changed"; the plan node whose evidence is withdrawn goes stale by dependency.
- Extends: `antecedent-core/src/recalc.rs` (`RecalcPlan`, `StageIdentity`) and `analysis/law_plan.rs` (`CompiledLawPlan`).
- Where: as listed.
- Done when: a test changes one input of a two-node plan and only the dependent node reruns; the receipt records it.
- Done: the Rust declared-law graph uses the fixed-stage planner's change walk. A
  reconciliation edit reuses the nowcast, and an observation edit reruns the nowcast and
  reconciliation while preserving an independent node. The receipt gives the origin and
  direct edge for each recomputation. Result artifacts keep the same encoding and replay.
- Notes: sparse observed-history representation is P-24.

### C-33 Per-origin ledger source for rolling error sets
Status: `[x]` · Depends on: S-1 · Blocks: C-34, P-18
- What: rolling-origin error rows are a derived ledger source with per-origin lineage; overlap is decided per origin (D12).
- Why: roadmap conformal rolling variant; an error set shares rows with the fits it scores.
- Extends: the evidence ledger sources (`crates/antecedent-contract/src/evidence_ledger/source.rs`, `overlap.rs`) and its lineage.
- Where: as listed; reconciliation is the first consumer.
- Done when: an error set is a ledger source with per-origin lineage; an overlap with a training origin is detected.
- Done: the ledger binds the ordered shrinkage sample to a training and test source for each
  row. Reconciliation checks those pairs against the current ledger and binds the accepted
  source to the reconciled law. Existing raw shrinkage declarations continue to replay.
- Compatibility: the new `Lineage::RollingErrors` variant requires a new arm in exhaustive
  Rust matches, and direct `LineageWire` struct literals must initialize `rolling_errors`.
  Existing ledger artifacts keep their identities and bytes. Artifacts with rolling lineage
  use the `evidence_ledger_rolling_errors_v1` feature marker.

### C-34 Per-origin ledger sources serve every overlap consumer
Status: `[x]` · Depends on: C-33 · Blocks: none
- What: predictive assessment (`antecedent-validate/src/predictive_assessment`), mechanism stacking validation overlap, conformal calibration and mechanism revision lineage decide overlap per origin against that origin's training rows.
- Why: D12 names reconciliation only; each currently checks overlap per final fit.
- Extends: C-33.
- Where: as listed.
- Done when: each consumer uses the per-origin source; a test with overlap in an early origin fails for each.
- Done: Assessment and conformal calibration bind their ordered cases to a registered rolling source. Stacking and revision use it in the validation role. Each consumer accepts later reuse in a training set and rejects overlap at the first origin. Existing artifact formats and the 13 frozen chain fixtures are unchanged.

### C-35 Per-pair surfaces under the plan
Status: `[x]` · Depends on: C-30, C-31 · Blocks: C-36, Y-16a, Y-16
- What: `compile_action_world_chain_decision`, `compile_transported_law_chain_decision`, the composition-bundle node kinds (`antecedent-design/src/composition_bundle/vocabulary.rs`, `NodeKind` has 49 variants), `compiled_*transport*` and `bridge_transport_*` are each derived from the operation specifications or deprecated with the replacement named and removed in 4.0; stored identities do not move.
- Why: the pair space itself is the problem (gap 4): `class_fits` gates operator class by stage kind and these entry points accept one carrier each.
- Extends: the plan graph.
- Where: `analysis/propagation_chain_decision.rs`, `composition_bundle/vocabulary.rs`, `analysis/compiled_*transport*.rs`, `analysis/bridge_transport_*.rs`.
- Done when: each surface is a deprecated wrapper over the plan with its replacement named (semver policy) or is generated from the specification.
- Progress: action-world decisions run as the terminal node of the retained chain graph. `ChainDecisionPlan::compile_action_worlds` is the Rust entry point. The old Rust function delegates and is deprecated for removal in 4.0. Python uses the graph compiler through the same public call. Existing action-world artifact identities and bytes are preserved.
- Done: transported-law and bridge decisions use the retained terminal graph. The old transported-law, bridge and Study transport compiler entry points delegate to the documented plan constructors and are deprecated for removal in 4.0. The path-specific counterfactual binds its canonical input digests before running. The bundle format keeps all 49 node tags in one catalog, with terminal decision roles derived from the decision specification. The stored tags remain the artifact format vocabulary. Native transport over model-backed law nodes is P-5.
- Notes: the 17 `*_bundle_recomputation` provenance records bind per-producer bundles (C-44).

### C-36 Retire the hand-maintained producer and consumer tables
Status: `[x]` · Depends on: C-35, C-41 · Blocks: M-5
- What: `contract/producer_consumer.toml` (35 producers by 8 consumers, 280 cells, 47 refusals) and the Rust matrix (33 by 31, 86 `rust_cell` entries) are generated from the specifications and the acceptance matrix or retired with `docs/producer-consumer-matrix.md`, `scripts/generate_dictionary_tables.py` and `python/tests/test_producer_consumer_matrix.py`; no hand list of supported pairings remains.
- Why: roadmap done 2; a list of supported pairings is what the closure rule forbids.
- Extends: the generated compositions (C-41, D32).
- Where: as listed. Traps: `scripts/producer_closure.py` is about evidence producers, not this pairing; `python/tests/test_producer_consumer_matrix.py` is cited as a test source by the 17 `*_bundle_recomputation` provenance records, so retiring it moves evidence (C-44); whether a Rust test executes the 86 `rust_cell` entries is unverified (only `scripts/generate_dictionary_tables.py` was found reading them).
- Done when: no hand pairing list remains; a new producer whose declaration meets an operation's requirements composes with it without changes to the consumer (a test adds a synthetic producer).
- Done: the handwritten Python and Rust pairing tables and their documentation generator are retired. Concrete numerical, replay, and typed-refusal tests stay at their existing evidence source path. A synthetic provider feeds a compiled decision through a declared sample capability and aligned draws, independently of any producer registration. The specification matrix supplies the declaration cases.
- Notes: grep the readers before deleting (section 2.5).

### C-37 Obligations through `LawDeclaration::derived` in every operation
Status: `[b]` · Depends on: C-11 · Blocks: P-3, P-13, M-1
- What: every operation derives its declaration through `LawDeclaration::derived`; the nowcast and reconciliation premises become declared obligations rather than text on the result.
- Why: roadmap "rules for ... passing on unresolved premises when operations compose"; gap 15.
- Extends: `declaration.rs:325`.
- Where: `reconcile.rs`, `nowcast.rs`, and each operation of the table.
- Done when: a premise raised in one operation appears on the declared law of every downstream result.
- Notes: none.
- Done: `LawDeclaration::derived` still unions parent obligations, and a unit test checks a premise on an input is on the derived declaration. Nowcast, roll forward, and stack build the downstream declaration through `derived`. Not every operation does. `LawDeclaration::new` remains in `reconcile.rs`, `statespace/forecast.rs`, `law_plan/gaussian.rs`, `law_plan/stack.rs`, `compose/gaussian_linear.rs`, and `observation_query_artifact.rs`, so a premise is not yet on every downstream result. This stays `[b]`.

### C-38 Operation specifications declared beside each operation
Status: `[x]` · Depends on: C-13 · Blocks: C-39, C-41, C-61, F-1, F-2, F-3, P-1, P-5, P-6, P-7, P-8, P-9, P-12, P-15, BE-7, BE-9
- What: a specification mechanism: what the operation requires of its inputs and what it does to the reading, coordinates, obligations, alignment and standing of its output, each premise with its supply (derive, test, assume, evidence, none), declared once beside the code. The 13 operations: transport, condition, roll forward, nowcast, aggregate, reconcile, stack, intervene, counterfactual, interval (conformal and model-based), assess, decide, attribute. Each operation's own specification item is carried in its P item.
- Why: roadmap "One table of operations"; done 3; operation records (the eight fields of ADR 0029) for verified operations.
- Extends: `support::statement!` (ADR 0034; `crates/antecedent/src/support/statements.rs`, 771 invocations), which states what an operation does beside its code and holds no data at run time. New: runtime-readable data, because the admission kernel (F-2) and the generated acceptance matrix (C-41) must read the requirements; the design point is to extend the statement with a declaration the macro also emits as data, not a second table. `assurance/operation_records.toml` holds the eight fields.
- Where: `statements.rs`, `analysis/lowering/*` beside each operation; the acceptance seeds `DeclaredLaw::requires`, `same_coordinates`, `reading_admits` (`antecedent-stats/src/result_law/{declared,premise}.rs`).
- Done when: each of the 13 operations has a specification the admission function reads; a test fails when an operation is added without one; the closed list in ADR 0049 matches the data.
- Notes: keep the admission functions small, pure and separate (D21).
- Done: `TableOperation::specification` is the declaration `admit` reads. The thirteen names match ADR 0049, and an interval has its conformal and model-based groups. A missing specification does not compile, and the closed-list test fails if the names drift. Output specifications name each method’s law form and operation origin, coordinates that can change, and obligations the operation can add. Terminal reports have no law output. The declaration matrix uses each group’s reference method and carries its output form and operation origin into the next admission.

### C-39 Refusal classes in the reason registry
Status: `[x]` · Depends on: C-38 · Blocks: C-40
- What: each refusal is scientific, engineering, resource or standing; `route_not_supported` and `not_supported` are classed as engineering and counted.
- Why: roadmap "Refusals fall into scientific, engineering defect, resource and standing classes".
- Extends: `contract/reason_codes.toml` (184 codes) and `contract/reason_details.toml` (3,676 details; a detail may carry several codes; 126 distinct codes appear), generated by `scripts/generate_reason_details.py`.
- Where: as listed; the class goes on the code, with a per-detail override.
- Done when: every code has a class; the generator and its check enforce it.
- Done: all 184 codes have a default class. Detail overrides name a reason, including details without a code. The generator rejects missing or invalid classes and emits the Rust and Python lookups. Its `--class-counts` option reports the registry inventory. Both `route_not_supported` and `not_supported` default to engineering. Counts of live raise sites belong to C-40.

### C-40 Zero engineering refusals on composition paths
Status: `[ ]` · Depends on: C-39 · Blocks: C-42, BE-13, M-5
- What: each detail under `route_not_supported` in `contract/reason_details.toml` is routed, or reclassified with its reason; each scientific detail on a composition path names its operation, premise identifier and supply; the check counts raise sites in `crates/antecedent*/src`.
- Why: engineering refusals on composition paths must reach zero.
- Extends: `scripts/gate_refusal_sites.py` (refusal-sites gate); 1,405 mentions of the token in non-test crates by the old count.
- Where: as listed.
- Done when: the count of engineering refusals on composition paths is zero and a gate holds it there.
- Notes: sized by 533 details.

### C-41 Acceptance matrix generated from the specifications
Status: `[b]` · Depends on: C-38, D32 · Blocks: C-36, F-4, M-4, C-65
- What: the generated compositions (D32; formerly called the acceptance matrix) over pairs of operations (and triples generated only from reachable specifications) are generated from the specifications; an engineering check that earns no record.
- Why: roadmap done 2; D5 (the declaration bookkeeping is checked for every pair).
- Extends: the generator style of `scripts/render_matrix_admission.py`.
- Where: new generator; output not hand edited.
- Done when: every pair is admitted or refused with a scientific reason; an engineering refusal is a failure.
- Progress: `contract/composition_acceptance.json` supplies F-4 with the typed declaration cases for all 196 ordered pairs and 644 triples with reachable reference-method prefixes. It is generated from the 14 specification groups and seven law forms and checked against production declaration admission. Numerical execution and premises that need populations, evidence, assumptions, or other operation inputs still need the compiled routes and replay coverage.
- Progress: compiled tests compare nowcast → reconciliation, nowcast → reconciliation → reconciliation, transport → condition, transport → intervene, transport → roll forward, transport → reconcile, transport → intervene → condition, transport → intervene → roll forward, and transport → roll forward → reconcile with the matrix for the observed model-backed Gaussian predictive fixture. Tests check numerical results and one-artifact replay. Transport refuses a selection arrow whose mechanism was never refitted in the target, and rolling reconciliation refuses shared training and error observations.
- Progress: transport → stack, transport → stack → reconciliation, stack → reconciliation, and stack → reconciliation → attribution now run through the compiled graph and match declaration predictions for the Gaussian fixture. Request fixtures exercise same and different validation populations, disjoint, shared and unknown rolling validation evidence, weight transfer with and without its declared assumption, and an absent attribution layer.
- Progress: transport → aggregate → model-based interval and intervention → decision run through the compiled graph and replay from one artifact. The decision fixture refuses an observational input until the caller supplies ignorability and positivity, then checks the recorded obligations. Both interval groups are terminal reports, so neither generates a continuation through the interval output.
- Progress: the runner compares the output form and model backing for each exercised link. Transport → stack → intervene refuses the missing intervention law. Transport → sampled reconciliation → model-based interval refuses the missing quantile or CDF. Both match the reference-method prediction and the registered scientific class.
- Open: the strict check has executed 9 of 24,696 reference-method pair cases and 9 of 51,660 triple cases. Full compiled coverage still needs concrete requests across methods, forms, populations, evidence and assumptions, including counterfactual, conformal interval, and assessment routes in the common graph.
- Notes: the matrix is engineering, not verification (engineering tests never count as verification).

### C-42 Closure of carriage
Status: `[ ]` · Depends on: C-20, C-21, C-22, C-23, C-24, C-25, C-26, C-27, C-28, C-29, C-40 · Blocks: BE-13, M-5
- What: the compiled-path classification marks every public facade or kernel type that bears a law and lists it as a declared law, as converting to one, or `pending`; release closure allows no `pending` row.
- Why: acceptance step 4; roadmap composition done 1.
- Extends: `assurance/support/compiled_path.toml` (1,972 entries) and `scripts/gate_compiled_path.py`.
- Where: as listed.
- Done when: no `pending` row; the gate fails on a law-bearing type that neither declares nor converts.
- Notes: none.

### C-43 Units restated: the rule and the decision procedure
Status: `[ ]` · Depends on: D26, D31, M-4 · Blocks: C-44, C-45, C-46, C-47, C-48, C-49, C-50, C-51, C-63, M-5
- What: apply D18 to every existing chain-shaped unit: for each of the 157 `propagation_chain.*` and 9 `composition.*` provenance records, decide which operation and which input shape its tests exercised, and restate the unit as that operation at that shape. Carry verification only where an independent comparison establishes the operation at the exercised shape. A record of a chain directly never makes the chain a unit. A method the literature defines as one method is one unit however many steps it runs. A composed interval is a unit at its own coordinate.
- Why: roadmap "Units"; D18.
- Extends: `assurance/support/compiled_units.toml`, `scripts/generate_compiled_units.py`, `unit_identity.toml`, `assurance/support/generated/capability_units.toml`; ADR 0032; carry mechanics (ADR 0031: one span, judgment carry). Not new.
- Where: as listed; the per-family decisions are C-44 to C-50.
- Done when: a table lists each record with its operation, its input shape, its carry (output equivalence, judgment or re-earn) and any split or merge; the compiler derives the unit set independently of this historical crosswalk; nothing chain-shaped remains a unit; the carries are one span each.
- Notes: the `propagation_chain` prefix is a route-family name, not proof of chain shape, so each record needs a decision. Family counts are in appendix C.3.

### C-44 Restate: `*_bundle_recomputation` units
Status: `[ ]` · Depends on: C-43, C-64 · Blocks: C-52, C-63, M-5
- What: the 17 per-producer `*_bundle_recomputation` records restate as the operations their bundles recompute at the shape their tests exercised.
- Why: D18 work (a).
- Extends: C-43.
- Where: `assurance/verification/provenance/propagation_chain.*_bundle_recomputation.toml`; they cite `python/tests/test_producer_consumer_matrix.py` as a test source (C-36).
- Done when: each record is restated or kept with its reason.
- Notes: 17 records.

### C-45 Restate: adaptive, decision and tradeoff families
Status: `[ ]` · Depends on: C-43, C-64 · Blocks: C-52, C-63, M-5
- What: adaptive (14) and decision-named records (33, including the tradeoff, attached and contract decisions).
- Why: D18 work (a).
- Extends: C-43.
- Where: provenance directory.
- Done when: as C-44.
- Notes: 47 records (first-match family count, appendix C.3).

### C-46 Restate: joint-law and inverse or forward-source families
Status: `[ ]` · Depends on: C-43, C-64 · Blocks: C-52, C-63, M-5
- What: joint_law (12) and inverse (7) records.
- Why: D18 work (a).
- Extends: C-43.
- Where: provenance directory.
- Done when: as C-44.
- Notes: 19 records.

### C-47 Restate: recalculation, evidence-ledger and retained-range families
Status: `[ ]` · Depends on: C-43, C-64 · Blocks: C-52, C-63, M-5
- What: recalculation (12), evidence_ledger (6) and retained sensitivity range (6) records.
- Why: D18 work (a).
- Extends: C-43.
- Where: provenance directory.
- Done when: as C-44.
- Notes: 24 records.

### C-48 Restate: the remaining `propagation_chain.*` records
Status: `[ ]` · Depends on: C-43, C-64 · Blocks: C-52, C-63, M-5
- What: sampling_assumption_union (4), provider_callback (4), flagship (4) and the 38 records that form single-record families (appendix C.3 lists the 157 by family).
- Why: D18 work (a).
- Extends: C-43.
- Where: provenance directory.
- Done when: as C-44.
- Notes: 50 records.

### C-49 Restate: the nine `composition.*` records
Status: `[ ]` · Depends on: C-43, C-64 · Blocks: C-52, C-63, M-5
- What: native_authority, panel_experiment_update, program_binding, provenance, release_boundary_fixture, source_lineage, source_projection, structured_refusals, temporal_history_binding.
- Why: D18 work (a).
- Extends: C-43.
- Where: provenance directory.
- Done when: as C-44.
- Notes: several name a bundle rule rather than an operation; those are checks of the declaration bookkeeping and may leave the unit set.

### C-50 Restate: transport units
Status: `[ ]` · Depends on: C-43, C-64 · Blocks: C-52, C-63, M-5
- What: the transport units (`compiled_*transport*`, `bridge_transport_*`, discovered transport) restate by operation and input shape.
- Why: D18; "which existing units merge, split or stay" includes the transport units.
- Extends: C-43.
- Where: unit tables.
- Done when: as C-44.
- Notes: the count of transport units is not recorded here (unverified).

### C-51 Split reconciliation from the nowcast unit
Status: `[ ]` · Depends on: C-43, BR-6 · Blocks: C-52, C-63, M-5
- What: reconciliation is the same operation and the same unit whether declared inside a nowcast plan or applied afterwards: the nowcast is one unit and reconciliation another, reached both from a nowcast plan and standalone. The two units are registered separately (`temporal.nowcast`, `propagation_chain.law_reconciliation`) and `reconcile_nowcast` and `reconcile_law` enter the second; what remains is the reconciliation declared inside a nowcast plan stamping the same unit.
- Why: D18 work (b).
- Extends: the units `temporal.nowcast` and `propagation_chain.law_reconciliation` (BR-6); `reconcile_nowcast`.
- Where: `crates/antecedent/src/analysis/nowcast.rs`, `antecedent-model/src/reconcile.rs`.
- Done when: a nowcast with a reconciliation inside its plan and a reconciliation applied afterwards stamp the same unit; the nowcast unit stamps only the nowcast.
- Notes: confirm against the committed tree before starting what a nowcast plan with a declared reconciliation stamps. Found at the tip: the nowcast route still reconciles inside its own plan: `compile_reconciliation` in `crates/antecedent-io-core/src/nowcast_artifact/compile.rs` lowers the declared reconciliation as part of the nowcast program, and `reconcile_nowcast` (`crates/antecedent/src/analysis/nowcast.rs`) reconciles a nowcast result through the nowcast artifact path. Reconciliation must run as its own unit (`propagation_chain.law_reconciliation`) whichever way it is declared; the verification test of that unit (`law_reconciliation_reference.rs`, W-21) exercises `reconcile_law` only, so the in-plan path has no verification of its own until this item lands.

### C-52 Cross-shape agreement tests
Status: `[ ]` · Depends on: C-44, C-45, C-46, C-47, C-48, C-49, C-50, C-51, D26 · Blocks: C-63, M-5
- What: for each unit with more than one input shape, a verification-lane test shows the result at each shape tied to the unit's verified shape by an exact, checkable relation (the exact-form result equals the limit of the draws-form result; a mixture conditions component by component), bound to the unit.
- Why: D26.
- Extends: the verification lane (`evidence_unit!`, `#[ignore]` with its reason).
- Where: verification tests beside each unit's test file.
- Done when: each such unit has the test; where no exact relation exists the shape is a different method and its own unit.
- Notes: the test form is in ADR 0042; it is handling evidence beside a current verification test at the verified shape, never a verification of the method.

### C-53 Owner's read of the measurement rule before wiring
Status: `[x]` · Depends on: none · Blocks: C-54
- What: the owner reads the ADR text and its sources before any wiring.
- Why: five steps combine cited facts and no source states them as such (the recursion, the sum over independent inputs, the stack bound, the regret application, the rescaled conditioning factor).
- Extends: `adr/0031-unified-evidence-records.md`, "Measurement of composed statements"; the provenance draft.
- Where: as listed.
- Done when: the owner accepts or amends the section.
- Notes: the composed-error steps are an addition (C-59); the trail items do not need them.
- Done: accepted with the corrections recorded as D27; ADR 0031 and the provenance draft amended.

### C-54 One measurement-trail type
Status: `[ ]` · Depends on: C-53 · Blocks: C-55, C-56, C-58, C-62, BE-10, M-2
- Integration: Settle the type before BE-10. Leave traversal and projections to that shared implementation.
- What: one type for the trail: each operation's existing record, what it measured, whether it is current, design membership, and how the step treats incoming error.
- Why: D15, D19; roadmap "Standing and the measurement trail". No new science and no new record.
- Extends: `antecedent_io_core::unit_measurement` (`Measurement::of_unit(kind, id)`, `ProductMeasurement`, `MeasurementCurrency`, `NotMeasuredReason` with NotMeasuredYet, PublishesNoProduct, OwedAfterCodeChange, NoEvidenceUnit; `MeasurementKind` has four variants); the facade re-export `crate::support::Measurement`; Python `python/antecedent/measurement.py` (`Measurement`, `measurement_of`).
- Where: as listed.
- Done when: the trail is a sequence of `Measurement` entries with the operation, the design-membership flag and the incoming-error treatment; results, prepared studies and plans return the same type.
- Notes: wording rule in C-58.

### C-55 Results return the trail
Status: `[ ]` · Depends on: C-54, BE-10 · Blocks: C-57, Y-10, M-3
- What: every multi-operation result has a `measurement()` trail (appendix C.5 lists those without: facade predictive assessment, conformal report, nowcast, `ObservationClaim`, chain decision, mechanism composition and revision, events, temporal counterfactual, provider law, reconciliation).
- Why: roadmap done 6.
- Extends: the 81 existing `pub fn measurement(` accessors (for example `StudyResult` at `result.rs:1430`, `PreparedJointResponse` at `prepared/joint_response.rs:736`).
- Where: the result types of appendix C.5.
- Done when: each lists its contributing operations' records; an operation with no record says so with a reason.
- Notes: a measurement record is a method's calibration record, not a measurement of the user's quantity.

### C-56 Prepared studies and plans return the trail
Status: `[ ]` · Depends on: C-54, BE-10 · Blocks: C-57, Y-10, M-3
- What: a prepared study and a plan return the trail; run-dependent entries (realised observables, amplification factors) are marked as determined at run.
- Why: D15.
- Extends: `PreparedStudy` (`analysis/prepared/mod.rs:181`); only `joint_response` has an accessor now.
- Where: `analysis/prepared/`.
- Done when: a prepared study's trail has no entry that needs a run, or marks it so.
- Notes: needs no new science.

### C-57 Design membership and limits through composition
Status: `[ ]` · Depends on: C-55, C-56, BE-10 · Blocks: C-59
- What: report whether each operation ran inside its measured design; preserve records and limits through composition.
- Why: roadmap "whether the computation lies inside that record's design".
- Extends: the measurement design stored with each record (`assurance/measurement/`).
- Where: the trail type.
- Done when: a run outside the design is reported as such and never refused or altered (D15).
- Notes: content never refuses or alters an answer.

### C-58 No wording implies composed calibration
Status: `[ ]` · Depends on: C-54 · Blocks: M-2
- What: no wording in results, docs or Python implies a composition is calibrated because its operations are; coverage does not compose.
- Why: roadmap; D6 caveat.
- Extends: result text builders and the docs pages of DOC-1.
- Where: result renderers under `crates/antecedent/src/` and `python/antecedent/`.
- Done when: a text check over rendered output and docs finds none (an engineering test, not a gate on prose).
- Notes: gates never read prose; this is a test of rendered output.

### C-59 Composed error where records support it
Status: `[ ]` · Depends on: C-57 · Blocks: C-60, F-8
- What: composed error by total variation, and the conformal reset, only where existing records support them; an addition, not an exit condition.
- Why: D15, D19.
- Extends: total-variation records for exact forms and finite laws; reasons otherwise `no_record`, `outside_design`, `no_conditioning_factor`, `statement_not_covered`.
- Where: the trail.
- Done when: a chain of steps each with a total-variation record returns a composed error; no unit owes a new record.
- Notes: a chain through draws of a continuous law returns the trail and `no_record` unless it ends in a conformal interval. The owner deferred per-draw pushforward and does not plan it.

### C-60 Provenance draft moved into the provenance directory
Status: `[ ]` · Depends on: C-59 · Blocks: none
- What: move `assurance/verification/provenance-draft-composed-measurement.toml` into the provenance directory once the implementation exists and its review table is bound.
- Why: it is outside the provenance directory and read by no gate.
- Extends: the provenance record format.
- Where: as listed.
- Done when: the record is bound and read by the gates.
- Notes: none.

### C-61 Statement standing per operation in the trail
Status: `[ ]` · Depends on: C-12, C-38, BE-10 · Blocks: F-8, M-3
- What: each operation declares what it does to the standing of a statement (preserves, breaks, cannot be measured) in its specification and the trail names the operations responsible for an unmeasured statement.
- Why: D6.
- Extends: `result_law/standing.rs` and the specification (C-38).
- Where: as listed.
- Done when: the trail preserves each occurrence and its source without a chain label, even across a break or reset.
- Notes: none.

### C-62 Measurement re-earn on this branch
Status: `[ ]` · Depends on: C-54, AL-3, C-63, M-7 · Required before assurance: BE-17 · Blocks: M-8
- What: measurement records are re-earned on this branch for the units whose measured computation or design changed (D19); verification, fuzz, adversarial and formal records are carried where the code is unchanged.
- Why: D19. Prior-release measurement remains owed there and may be earned by a colleague.
- Extends: `bash scripts/test.sh measurement`, `assurance/measurement/`.
- Where: after the freeze (section 2.4).
- Done when: `python3 assurance/measurement/measurement_status.py --check` is current for the units that publish a product.
- Notes: never run casually; sequence it after the freeze; no earn is planned from this file.

### C-63 Reconcile all existing verification and measurement records
Status: `[ ]` · Depends on: C-43 to C-52, D26 · Blocks: C-62, M-5
- What: join every historical and current verification and measurement record, including carries, retired identifiers and unmatched records, to compiler-derived methods and exercised shapes. Cover all families beyond the original 166 provenance rows.
- Why: D15, D18 and D19. Executing a path does not independently verify every step or transfer a chain score to its parts.
- Extends: compiled units, assurance/verification, assurance/measurement, evidence trace and pass indexes.
- Where: generate a discrepancy report in both directions. Preserve earn identities and designs. Record reviewed splits, merges, retirements, comparison-only observations and owed checks separately for each lane.
- Done when: source counts reconcile without silent drops or duplicate credit. Every reachable unit reports verified shapes and applicable designs or explicit gaps. Reject orphan credit, stale carries, wrong coordinates and chain-derived support in mutation tests. Require fresh measurement for changed computation or design after freeze under C-62.
- Notes: audit compiled_units.toml, capability records, generated recipes and support keys for residual hand-authored route membership. The report cannot define admission or reachable units. Missing verification affects support. Measurement values never gate execution.

### C-64 Retire the earlier chain formats
Status: `[ ]` · Depends on: C-31, D30, M-1, BE-7, C-66 · Blocks: B-4, BR-12, C-44, C-45, C-46, C-47, C-48, C-49, C-50, C-68, M-4
- What: make the plan the only planner and its payload, inside the study container, the only chain format. Three stages, specified in `docs/architecture/plan-and-study-container.md`:
  - C-64a, the plan gains the chain's capabilities on the shared runner: source nodes (point, interval, draws, estimate, family table, with evidence, factors and ledger authority), enclosure nodes (D33), the per-draw map, pool and utility operations, projection of joint outputs, replicate sub-plans (D34), dominance decisions over an enclosure, node status (current, reweighted, invalidated) and change receipts, and the reading rule of D29.
  - C-64b, the producers move to plans, in the disjoint slices of the design: the chain core and lowering first; then cyclic, joint transport, bridge and graph imputation, trial weighting and preference, and assumption union in parallel; then the bundle, verifiers and `law_demand`; the Python and native slices behind their Rust slices.
  - C-64c, removal: the chain record wire (versions 1 to 4), deferred drafts, the lowered chain program, `StoredChain`, the bundle's chain kinds, the chain constants, `python/antecedent/propagation_chain.py` and the chain natives (D36). A reader refuses an earlier format with `propagation_chain.retired_format`, which names the conversion. The one-way converter stays a development tool (a pure function, not public API) handed to BR-12; it emits the caller's reading declaration as an obligation for action-world fixtures.
- Why: D30, D33, D34, D36; ADR 0049 "Earlier chain formats" and "The plan"; ADR 0002 format version; D16 (two planners of one chain are a parallel structure).
- Extends: `crates/antecedent/src/analysis/law_plan.rs` and its runner, the plan graph of C-31, `crates/antecedent-contract/src/propagation_chain.rs` (the checker), the facade chain entry points. Not new.
- Where: the files of each slice in the design; `contract/reason_details.toml`; the golden fixtures of appendix D.4 (become conversion fixtures). The ordered-response recovery (`kernel_programs/chain_recovery.rs`, `analysis/recovery_chain.rs`, `recovery_chain_artifact.rs`) shares only a name and is out of scope.
- Done when: every chain capability runs as a plan from Rust and Python; no encoder or decoder of an earlier chain format remains; an earlier record is refused with the registered reason; every recorded chain fixture converts and recomputes the same values (values compared, identities regenerated once); the converted fixtures run as diagnostic cases of the generated compositions (ADR 0049 Acceptance 3); public API snapshots, release notes (the wire break and its migration path) and Python parity updated; records bound to changed identities flagged and carried forward under the format-change rule, not re-earned.
- Notes: a semver and wire break inside 3.x, accepted by the owner (D30). Estimated at 12k to 16k lines of wire, identity, lowering and facade code plus 30 to 60 call sites. Conversion keeps kernels, arithmetic and RNG order, so a converted plan reproduces the old values but not the old identity bytes.

### C-65 Generated compositions executed from generated fixtures
Status: `[ ]` · Depends on: C-41, M-1 · Blocks: M-2
- What: an executor that builds a concrete request for each generated composition from fixtures generated from the specifications' domains (each form crossed with each reading, population relation and evidence relation the specifications mention), runs it through the compiled plan under a development build, and compares the outcome with the prediction, so each operation that lands is exercised against every operation it can meet without tests written per pair.
- Why: D32; ADR 0049 Acceptance 2. The hand-written cases of C-41 (9 pairs, 9 triples) do not scale and are superseded by this.
- Extends: `contract/composition_acceptance.json`, `crates/antecedent-stats/tests/composition_acceptance_matrix.rs`, the compiled graph of C-31.
- Where: a generator beside the specifications; the comparison in the engineering lane.
- Done when: every generated composition whose operations are on the shared path runs from a generated fixture and agrees with its prediction; a composition whose operation is not yet on the path is reported as unexecuted, never as passed.
- Notes: an engineering check; earns no record. C-41 completes when every composition executes (M-4).

### C-66 One saved-study container schema
Status: `[ ]` · Depends on: D35, C-31 · Blocks: M-1, C-64, C-67, C-68, DL-9
- What: fix the `study` container: the sections (`program.invariant`, `study.plan`, `study.seals`, `study.statements` outside identity, optional `study.node.<id>`, `study.source.<id>` with catalog placement, `study.embedded.<id>`, `program.claim`), the node record (shared with the composition bundle's), the embedded node kind holding a per-family artifact verbatim, the source, enclosure and replicate node kinds in the plan identity encoding, limits from the execution budgets, one `ant.load` result shape, and the refusal of `compiled_study_v1` naming the conversion. Wrap the plan's export (raw CBOR today, against ADR 0002) in it. Start from the kind inventory already shared by the two formats (`KIND_INVENTORY` in `crates/antecedent-io-core/src/catalog_role.rs`), extended with a category (study, input, carriage, bundle, infrastructure) and the bundle node kind; it stays the one source of truth.
- Why: D35; ADR 0002 (export returns container bytes); ADR 0022 (saved studies). Fixing the schema before operations migrate means it never reopens; only node vocabulary grows.
- Extends: the CAUSAL container (`crates/antecedent-io-core/src/container*.rs`), `compiled_study.rs` in `antecedent-io-core` and the facade, the bundle node record (`crates/antecedent-design/src/composition_bundle/`), `artifact_kinds.rs`. Not a new frame.
- Where: `docs/architecture/plan-and-study-container.md` section 3.
- Done when: a prepared plan exports as one study container and loads with the recorded outcome and with replay; an embedded per-family artifact round-trips and is verified by its own consumer; every public `export()` in Rust and Python returns a study container and `ant.load` reads only study containers (an earlier top-level kind is refused naming the conversion); a bundle is written as a study container; the inventory is generated and checked; the schema is declared frozen in M-1.
- Notes: statements are covered by the container digest and re-evaluated at load for live standing.

### C-67 Per-family artifacts become study nodes
Status: `[ ]` · Depends on: C-66, BE-7 · Blocks: M-4
- What: as each family's operation reaches the shared runner, its study artifact becomes a native node of the container (its declaration as the operation specification, its identity as the seal), an input family becomes a source section and a law carriage becomes a source or stored node values. Its embedded node and separate export are removed.
- Why: D35. One saved file per prepared study; no export kind per family.
- Extends: C-66 and the per-family artifact modules in `antecedent-io-core` and `antecedent-io` (about 55 studies, 20 inputs, 3 carriages by the first count; the inventory of C-66 is authoritative).
- Where: each family with its operation's move onto the shared path.
- Done when: every inventory row is native; no family remains embedded at release without an owner-approved reason; Python `ant.load` and `export()` read and write only the container.

### C-68 Fold the composition bundle into the study container
Status: `[ ]` · Depends on: C-66, C-64 · Blocks: M-5
- What: the bundle is already written as a study container (C-66); here its node vocabulary is folded: the chain-decision and chain kinds become a plan with nodes; reference nodes become external catalog placement; leaf kinds (external claim, attestation, evidence relationship, quantity coordinates, support, trust, calibration) become source sections; the per-kind verifiers stay as the registry third parties extend.
- Why: D35, D16. Two containers of one object are a parallel structure.
- Extends: `crates/antecedent-design/src/composition_bundle/`, the container of C-66.
- Where: after the producers move (C-64b), so no producer migrates twice.
- Done when: no bundle-only node kind remains for a capability the plan carries; every bundle fixture's content is reachable from a study container; ADR 0049's plan section reads accordingly.

### 5.5 Formal work for composition (F)

Roadmap sentences served (the proof targets): "The rule is stated in Lean: admission is a
predicate on declarations, an admitted operation yields a declared law, no operation raises
standing, and reading, regime and obligations propagate as specified." "The admission kernel,
the small pure Rust functions that decide admission, is machine-checked against that statement
through the primary Rust verification route chosen in 3.1." "Each operation's specification is
checked against the Lean rule by replaying generated compositions on production code ... every
pair of operations, and longer compositions generated only from specifications that are
reachable." "The structural properties the rule relies on are proved for the operations that
have them."

Exit conditions (composition done 4 and 5): the rule is proved in Lean, the admission kernel is
machine-checked against it, and generated compositions replay on production code with the same
admissions, refusals and standing; a deliberately introduced fault in admission, standing or
obligation propagation is caught, and its minimized counterexample is kept.

**Admission logic stays small, pure and separate from operation bodies (D21), or it stops being
extractable.** If an admission decision moves into an operation body, an effect or generated code,
Aeneas can no longer extract the kernel and F-2 fails.

```
S-15 -> F-1 -> F-2 -> F-4 -> S-12
C-38 -> F-2, F-3        F-1 -> F-5, F-8
F-4 -> F-6, F-7
```

### F-1 The composition rule in Lean
Status: `[x]` · Depends on: S-15, C-38 · Blocks: F-2, F-4, F-5, F-8, S-12, FC-8, FA-4
- What: one Lean module states the admission check (operations, reading and coordinates, evidence, premises), the effect of each operation on standing, and the supply of each premise, with the operation names of the operation specifications, proved for sequences of every length: admission is a predicate on declarations, an admitted operation yields a declared law, no operation raises standing, and reading, regime and obligations propagate as specified.
- Why: roadmap proof target 1. Today the composition rule is established by an engineering matrix that earns no record.
- Extends: `assurance/proofs/Antecedent/Contract.lean` (obligations), `Standing.lean` (claim standing), `Framing.lean`, `Support.lean` analogues; the Lean statement mirrors `DeclaredLaw::requires`, `same_coordinates`, `reading_admits` and `LawDeclaration::derived`.
- Where: new module under `assurance/proofs/Antecedent/`; proof record in `assurance/proof_records.toml`.
- Done when: `lake build` passes; the theorems exist; a proof record is earned.
- Notes: if the owner decides 3.2 states the rule only through the generated matrix, the roadmap says so (D25); the roadmap currently requires Lean.
- Done: `Antecedent/Composition.lean` states admission, the yielded law, and that every sequence keeps standing and obligations. `lake build` passes. `composition.admission_rule` is earned at `88355ccbe212`.

### F-2 The admission kernel, machine-checked
Status: `[x]` · Depends on: F-1, C-38, D21 · Blocks: F-4, FC-8, FA-4
- What: the admission kernel, small pure Rust functions deciding admission, extracted by Charon and Aeneas (the primary route) and proved equal to the Lean statement.
- Why: roadmap proof target 2.
- Extends: `assurance/proofs/rust/extract.sh` (5 kernels: Standing, Transform, Revalidation, Support, Framing) and the existing equality proofs; the kernel crate is the one holding `DeclaredLaw::requires` and relatives.
- Where: add a sixth kernel; place the admission functions in a module that depends only on declarations and requirements.
- Done when: the extraction builds under the pinned Charon 0.1.322 and Aeneas `nightly-2026.11.23-2e3d448`; an equality theorem to F-1 is proved; the production admission path calls the same functions.
- Notes: the specification needs runtime-readable data (C-38), so the kernel reads data produced by the same macro that the Lean statement mirrors.
- Done: `admission::check_fails` and `admission::admits` decide the declaration checks. `admit` calls both. Charon 0.1.322 and Aeneas `nightly-2026.11.23-2e3d448` translate them, and `check_fails_spec` and `admits_spec` prove them equal to the composition rule. `composition.admission_kernel` is earned at `88355ccbe212`.

### F-3 Specification data read by the kernel and the matrix
Status: `[x]` · Depends on: C-38 · Blocks: F-4, FC-8, FA-4
- What: the data form of the specifications is generated into one table that the admission kernel, the generated compositions and the replay all read.
- Why: one source of truth; the replay must use the same names as the Lean module.
- Extends: the generator pipeline (`scripts/generate_compiled_units.py` style); `check_generated.py`.
- Where: new generator.
- Done when: the table is generated; `check_generated.py` passes.
- Notes: none.
- Done: `contract/composition_acceptance.json` is generated from `TableOperation::specification`, including each group's premises, supply, and standing effect. `admit` reads that specification, and the acceptance matrix is this table. `check_generated.py --only composition-admission` passes, and the operation names are the Lean names.

### F-4 Generated pair and triple replay on production code
Status: `[x]` · Depends on: F-1, F-2, F-3, C-41 · Blocks: F-6, F-7, S-12, FC-8, FA-4
- What: every pair of operations, and longer compositions generated only from reachable specifications (D32), replay on production code with the admissions, refusals and standing the Lean rule gives.
- Why: roadmap proof target 3.
- Extends: the trace enumerator of S-7 and the generated compositions.
- Where: `LedgerTraces.lean` style scope; a replay test under `assurance/adversarial/tests/`.
- Done when: every generated sequence replays with equal results.
- Notes: composition is the sixth area of S-7.
- Done: `composition_replay` regenerates every ordered pair and every reachable triple and compares it with `contract/composition_acceptance.json`. Regeneration calls production `admit_group`. Each specification's standing matches the composition rule (`interval.model_based` is unmeasurable; interval as one operation breaks standing).

### F-5 Structural properties
Status: `[ ]` · Depends on: F-1 · Blocks: none
- What: proved for the operations that have them: aggregation is an exact linear map; reconciliation is a projection onto the coherent laws that fixes every coherent law; a conformal interval's guarantee depends only on ranks under its premise; conditioning and reweighting are the only operations that can amplify incoming error.
- Why: roadmap proof target 4; D20 (iv). Numerical correctness of kernels is a later release (D25 lists the kernels).
- Extends: Lean modules and `antecedent-model/src/{aggregate,reconcile}.rs`, `antecedent-stats/src/conformal.rs`.
- Where: new Lean modules; proof records.
- Done when: four theorems proved and recorded.
- Notes: no proof of numerical output here.

### F-6 Adversarial cases generated from the specifications
Status: `[ ]` · Depends on: F-4, C-17 · Blocks: F-7, M-6
- What: cases generated for the new operations: meaning-preserving (a permitted reordering, an equivalent regime spelling), meaning-changing (another population, regime, horizon, evidence set or dependence model carries the obligation or refuses) and invalid (an observational law at an interventional input, overlapping calibration rows, a withdrawn source restored through an artifact). Adversarial properties: an inadmissible composition is refused however good the parts' records are; an observational law offered as an action's outcome is refused or carries the named assumption; overlap between parts is detected; a composition never reports better standing than its parts; a law the declaration does not admit is refused through an existing route exactly as through a new one.
- Why: roadmap adversarial properties.
- Extends: `assurance/adversarial/adversarial_campaign.toml` (617 cases: 29 bound, 176 changing, 329 invalid, 83 preserving).
- Where: that file and the runner `scripts/adversarial.py`.
- Done when: the cases run in the campaign and pass against production code.
- Notes: none.

### F-7 Reviewed mutations
Status: `[ ]` · Depends on: F-4, F-6 · Blocks: M-6
- What: mutations for accepting mismatched evidence, restoring withdrawn authority, dropping a dependence obligation and dropping a declared operation; one in admission, one in standing, one in obligation propagation, each caught, with its minimized counterexample kept as a regression test.
- Why: composition done 5.
- Extends: the 421 mutations of the campaign; S-13 for the ledger.
- Where: as listed.
- Done when: each is caught and its counterexample is committed.
- Notes: mutation runs use disposable worktrees.

### F-8 Unit evidence and error under arbitrary composition
Status: `[ ]` · Depends on: F-1, C-61, C-59 · Blocks: M-6
- What: prove ordered retention including repeated and missing inputs, no invented calibration and conditional error propagation by induction on plans. Separate declaration rank from measurements.
- Why: D6, D15 and D18 apply at every length without a catalogue of paths.
- Extends: Composition.lean, the unit trail, C-54 to C-59 and the declaration replay.
- Where: assurance/proofs and the production result, preparation and plan adapters.
- Done when: prove the recurrence under explicit transfer hypotheses, independent fan-in, confidence accounting and terminal reset. Compare production to the model on generated declarations, missing and out-of-design records and unsupported transfers. Mutating a record, dropping a repeated input, or awarding chain calibration must fail.
- Notes: distinguish mathematical assumptions from verified Rust. A proof of arithmetic alone earns no measurement or method support.

### F-9 Loader forms and the six deferred identity tags
Status: `[ ]` · Depends on: S-6 · Blocks: M-6
- What: pointer item: loaders with an expecting form (W-11) and the six deferred tags (W-3) are the identity half of the proof targets for artifact acceptance; they are listed in group W and have no separate work here.
- Why: roadmap 3.1 proof targets carried into 3.2.
- Extends: W-3, W-11.
- Where: group W.
- Done when: W-3 and W-11 are done.
- Notes: kept so the formal group names every proof target.

### 5.6 Assurance wiring (W)

Roadmap sentences served: "Gates: records exist, state scope, match code"; "Keep calibration
separate"; the operation-record, adversarial and identity proof targets. Exit: every new or
changed encoder, loader, route and record is registered and checked, and the gates that read them
are green (the earn is separate and comes after the freeze).

```
W-9, W-3 -> S-10          W-11 -> S-9          W-13 -> units complete
W-8, W-5, BR-7 -> AL-3
```

### W-1 Test registry rows
Status: `[x]` · Depends on: none · Blocks: none
- What: a test registry row and suite assignment for every new test file.
- Why: engineering tests are registered so the lanes find them.
- Extends: `engineering/test_registry.toml`, `scripts/check_test_registry.py`, `crates/antecedent/tests/suite_map.txt`.
- Where: as listed.
- Done when: `python3 scripts/check_test_registry.py` passes (it does at the recorded state).
- Notes: repeat for each new test file.
- Progress: Registered five missing files and regenerated the engineering filter. The registry check passed with 4,904 manual entries plus discovered tests.

### W-2 Identity-site rows already written
Status: `[a]` · Depends on: none · Blocks: FC-5
- What: rows for provider declaration, closed-form digest, aggregate operator, claim premises, aggregate observation and provider composition; their unit checks pass in the engineering lane.
- Why: every canonicalized collection has a site.
- Extends: `assurance/identity/identity_sites.toml` (557 sites; 996 collections).
- Where: as listed.
- Done when: done.
- Notes: the earlier worklist's "1,553 sites" counted sites and collections together.

### W-3 Six identity tags deferred until kernels settle
Status: `[ ]` · Depends on: M-1 · Blocks: M-5
- What: tags `result_law.identity`, `result_law.part`, `compose.linear_functionals`, `compose.gaussian_linear_conditioned`, `reconcile.structure`, `reconcile.reconciled`; plus tags for the assessment scope, conformal and nowcast identities.
- Why: roadmap 3.1 proof target: "every order-insensitive identity encoding"; the deferral of a stated exit.
- Extends: `identity_sites.toml` and the identity checks.
- Where: as listed.
- Done when: each tag exists with its check on the production function.
- Notes: kernels have settled enough to write them (W-9 does the rest).

### W-4 Snapshots, indexes and facade rows regenerated
Status: `[b]` · Depends on: none · Required for completion: BE-14, BE-5 · Blocks: BE-17
- What: public-API snapshots, source index, surface tables and Python facade rows are regenerated. Of 21 facade and kernel signatures the compiled-path check left unclassified, six are classified by what their bodies do (the nowcast artifact decoder and the two `law` readers, the temporal recalculation expecting decoder as consumers; the predictor law declaration and identity as not scientific); the other fifteen are routed to a unit or classified (W-13, W-16).
- Why: gates read the generated tables.
- Extends: `scripts/gate_public_api.sh`, `scripts/gate_compiled_path.py`, `assurance/support/compiled_path.toml`.
- Where: as listed.
- Done when: done at the recorded state; rerun after each change.
- Notes: none.
- Progress: Regenerated surface descriptors and their standing from compiler discovery. The generation check, facade surface, API pages, test registry, engineering filter, formatting and compiled-path gate passed. No verification or measurement was earned.
- Progress: Regenerated compiler source locations. Digest generation now visits overlapping reader and transport checks on uniquely resolved compiler definitions. All nine generator tests passed, including absent and ambiguous definitions. Digest adoption is separate.

### W-5 Five provenance records re-pointed and owed a rebind
Status: `[ ]` · Depends on: none · Blocks: AL-3
- What: five provenance records were re-pointed and owe a rebind at the carry.
- Why: records bind code fingerprints.
- Extends: `scripts/bind_review_digests.py` (review digests depend on the Python patch version; CI static pins 3.12.16; bind with 3.12.13 or later).
- Where: the five records are not listed here (find with `git diff --stat 2c4e336f18..HEAD -- assurance/verification/provenance`, unverified).
- Done when: the rebind is part of the one carry.
- Notes: rebinding is bookkeeping, never a re-earn if the science is unchanged.

### W-6 Nowcast refusals use string literals
Status: `[x]` · Depends on: none · Blocks: none
- What: 16 string literals in the nowcast refusals become generated constants.
- Why: refusal details are spelled once, in the registry.
- Extends: `contract/reason_details.toml`, `scripts/generate_reason_details.py`, `scripts/reason_detail_literals_allowlist.txt`.
- Where: `antecedent-io-core/src/nowcast_artifact/refusal.rs`.
- Done when: no literal remains and the allowlist is unchanged.
- Done: `nowcast_artifact::details` re-exports the generated `nowcast` and `reconciliation` constants. The two names that collide stay `RECONCILIATION_UNKNOWN_SERIES` and `RECONCILIATION_COVARIANCE_NOT_PSD`. No new detail text. `scripts/reason_detail_literals_allowlist.txt` is byte-identical. The public API snapshot lists the sixteen constants as re-exports.
- Notes: none.

### W-7 Two campaign mutations detect nothing until the extraction is regenerated
Status: `[ ]` · Depends on: S-16 · Blocks: none
- What: the mutations `compose_discharges_without_evidence` and `compose_conflict_treated_as_append` (each with `caught_by = ["contract.translated_compose_rule_proved"]`) detect nothing until the extraction is regenerated. The earlier worklist called them campaign cases; they are mutations.
- Why: a mutation that catches nothing is not a check.
- Extends: `assurance/adversarial/adversarial_campaign.toml`.
- Where: as listed.
- Done when: both are caught after S-16.
- Notes: none.

### W-8 Method review for the new units
Status: `[ ]` · Depends on: BR-6 · Blocks: AL-3
- What: the three new units carry capability records and no provenance record; `assurance/support/compiled_units.toml` states method provenance as unavailable for them.
- Why: a unit needs a provenance record.
- Extends: `assurance/support/capability_records.toml` and the provenance directory (`propagation_chain.law_reconciliation`, `propagation_chain.declared_law_decision`, `temporal.nowcast`).
- Where: as listed.
- Done when: provenance records state the method, deviations and test sources (BR-7 lists them).
- Notes: none.

### W-9 Identity sites for every new encoder
Status: `[ ]` · Depends on: M-1 · Required for completion: BE-14 · Blocks: BE-17, M-5
- Integration: Register each encoder with its implementation. BE-14 triggers the final review of affected sites only.
- What: sites for `result_law/identity.rs` and `declaration.rs` (obligations, evidence and declared operations sorted and deduplicated; mixture and product multisets), `law_set.rs`, `state_family.rs`, the nowcast declaration and aggregate rows, the reconciliation structure, the assessment scope, the conformal declaration and the plan node; each classified `set`, `multiset` or `ordered` with a check on the production function. Written with the item, not deferred to the carry.
- Why: identity behaviour is stated per encoder.
- Extends: `identity_sites.toml`.
- Where: as listed.
- Done when: each encoder has a row and its check passes.
- Notes: none.

### W-10 The writer for pinned execution digests
Status: `[~]` · Depends on: none · Required for completion: BE-14 · Blocks: BE-17
- Integration: Implement the writer now. Recheck affected pins on the final source after BE-14, retaining W-12 review requirements.
- What: `scripts/rust_execution_digests.py --write` cannot refresh pins that only the audit tests compare, and in adopting mode a text compared against several pins overwrites the first; give the writer a path over the unedited texts.
- Why: pins are adopted from unedited texts only.
- Extends: that script and `engineering/rust_execution_digests.json`.
- Where: as listed.
- Done when: the writer refreshes every pin without overwriting.
- Progress: the writer records every comparison and adopts afterwards. A text compared with several pins refreshes each pin that already held that same digest, and does not replace the first when the pins differ. While rewriting, every classifier reads the unedited body, so a pin an earlier classifier used to hide is compared too. `write_table(..., unedited=)` refreshes a pin from its unedited text when the audit call does not compare it. Tested against a temporary table. No pin was adopted and `engineering/rust_execution_digests.json` is unchanged. BE-14 still requires a recheck of the affected pins on the final source (W-12).
- Notes: none.

### W-11 Every artifact loader offers an expecting form
Status: `[x]` · Depends on: none · Required before assurance: FA-6 · Blocks: none
- Integration: FA-6 applies to revalidation of changed loaders only.
- What: `consume_conformal_interval_artifact`, `consume_observation_query_artifact`, `consume_predictive_assessment_artifact` and the declared-law, plan and reconciliation artifacts (when they exist) offer a form that requires an expected identity and are listed for the retained-loader scan.
- Why: roadmap 3.1 proof target "Every loader that accepts an artifact offers a form that requires one"; the identity is established separately from the artifact.
- Extends: `scripts/check_retained_artifact_loaders.py`, `assurance/proofs/retained_loader_compatibility.json`, Kani `retained_artifact.rs` (2 of 15 harnesses).
- Where: as listed.
- Done when: the scan lists each loader with an expecting form.
- Done: the scan lists `NowcastArtifactWire::decode_in`, `ObservationQueryArtifactWire::decode_in`, `ConformalIntervalArtifact::from_bytes`, `ObservationClaim::from_artifact`, `consume_observation_query_artifact` and `consume_predictive_assessment_artifact`, each with an expecting form that binds the bytes to the retained identity before they are read. Plan-artifact loaders already listed expecting forms. `JointMeasuredObservationPlan::consume` stays on the compatibility list.
- Notes: none.

### W-12 Sixteen pinned digests adopted
Status: `[x]` · Depends on: none · Blocks: none
- What: the sixteen pinned digests of reviewed Rust texts that audit tests compare are adopted on the owner's approval, from unedited texts: two in `diagnostic_families`, three in `recalc_exact`, two in `recalculation`, nine in `shared_readers` (`2ece6b96ac`). The changes under them are budgets in place of fixed ceilings, measurement and unit stamps, the scope record, deprecation and measurement accessors, and a stage vocabulary key; none adds or removes a route. The four audits pass.
- Why: the audits protect reviewed texts.
- Extends: `scripts/rust_execution_*.py`.
- Where: as listed.
- Done when: done.
- Notes: none.

### W-13 Routes that do scientific work under no unit
Status: `[x]` · Depends on: none · Blocks: W-15, M-5
- What: known wrong: these run under no unit. Route or classify: conformal calibration (`PreparedConformalInterval::calibrate`, `consume_conformal_interval_artifact`, which ADR 0049 makes a unit per variant), `ObservationClaim::from_artifact`, `consume_observation_query_artifact`, and `ConditionalLaw::empirical_mean` (reads the retained draws of a published result). The provider part is done: `verify_provider_law`, `verify_provider_law_with_closed_form` and `VerifiedProviderLaw::reverify` publish under `structural.provider_law_verification`, and `StudyBuilder::provider_composition` is classified `prepared` (its body builds the plan and runs no program). The conformal `calibrate` and `consume_conformal_interval_artifact`, `ObservationClaim::from_artifact` and `consume_observation_query_artifact` are known to be outside any unit; `ConditionalLaw::empirical_mean` is to be classified.
- Why: a route that does scientific work under no unit has no support decision.
- Extends: `gate_program` and the lowering registry; `scripts/gate_compiled_path.py`.
- Where: as listed.
- Done when: each is routed to a unit or classified by what its body does; the compiled-path gate passes.
- Notes: read, not rerouted. Observation part compiled and tested: `ObservationClaim::from_artifact` and `consume_observation_query_artifact` enter the family of the replayed claim and replay under the program the producer lowers (one shared lowering; the two measured-indicator variants replay as an entry of their own family), with expecting forms `ObservationClaim::from_artifact_expecting` and `consume_observation_query_artifact_expecting` (reason `observation_query.retained_artifact_mismatch`). `ConditionalLaw::empirical_mean` reads retained draws, is not a claim candidate and needs no row. Engineering tests are in `observation_query_facade_engineering.rs`. The public API snapshot and the rust execution source index are regenerated and `scripts/gate_compiled_path.py` passes. The provider part is done: `verify_provider_law`, `verify_provider_law_with_closed_form` and `VerifiedProviderLaw::reverify` publish under `structural.provider_law_verification`, and `StudyBuilder::provider_composition` is classified `prepared`.

### W-14 Report goldens
Status: `[x]` · Depends on: none · Blocks: none
- What: `report::every_scenario_matches_its_golden_markdown_and_html` passes. The execution identity carries the library version and the claim id binds the execution digest, so both move with the version and nothing else: the 3.2.0 code with the version set to 3.1.0 reproduces the claim id of a build of the prior release. Goldens carry only the new Claim id and Execution lines (`59e19372a0`, `36a408932e`).
- Why: goldens pin rendered output.
- Extends: the report tests.
- Where: as listed.
- Done when: done at the recorded state.
- Notes: recorded, not re-run.
- Progress: The engineering run passed every_scenario_matches_its_golden_markdown_and_html.

### W-15 Script lane
Status: `[!]` · Depends on: W-13, W-27 · Blocks: none
- What: at the routes' commit the script tests ran 1,334 tests with the two docs-publication tests (the notebook execution record, written by `render_notebooks.py` in the docs and release workflows, never committed) and the stale execution-audit pin (W-22) failing. The compiled-path gate passes. `test_rust_execution_bridge_children` and `test_surfaces::test_every_audited_entry_point_reaches_a_unit` pass (the surface scan reads a source file only up to its first inline test module; `recalc_receipt.rs` now ends with it).
- Why: the lane is the check on scripts and gates.
- Extends: `scripts/test.sh scripts`.
- Where: as listed.
- Done when: the failures are gone.
- Notes: re-run on the tip after the three branch merges: 1,339 tests; failing are the two docs-publication tests; the `test_rust_execution_*` failures of the stale pins of W-27 are cleared (187 tests pass in one combined run). Three further failures it found are fixed: the surface table was stale after the compiled-path classification, an identity-site row listed a function that canonicalizes no collection, and the observation replay audit read the consumer before it decoded under the context.

### W-16 Public routes routed or classified
Status: `[x]` · Depends on: BR-6 · Blocks: none
- What: committed (`48223cbab1`, `35aab71423`): the nowcast route (`Study::prepare_nowcast` lowers to the `Nowcast` program; `PreparedNowcast::execute` publishes under it; `consume_in` and its three siblings replay the stored plan under the program it lowers to; the kernel entries are doc-hidden; `NowcastResult::draws` is a consumer row); reconciliation of a law and of a nowcast result (`reconcile_law`, `reconcile_nowcast`) under `propagation_chain.law_reconciliation`, a unit of its own because its input is any law that declares sampling; the decision over declared laws (`compile_declared_law_decision`); the law algebra (`ResultLaw::sample` a forwarder row and doc-hidden, `quantile` doc-hidden and a consumer row, `linear_map`, `marginalise` and `independent_sum` doc-hidden kernel entries with no production caller (W-24)).
- Why: routes that do scientific work are units.
- Extends: W-13's method.
- Where: as listed.
- Done when: committed and the compiled-path gate passes (done).
- Notes: the routes still outside any unit are W-13. A `dead_code` allow on `linear_map`, `marginalise` and `independent_sum` is unreviewed (W-24).

### W-17 Provider interval and forecast-law conversion hidden
Status: `[x]` · Depends on: BR-6 · Blocks: none
- What: `PreparedProviderComposition::interval_in` at the time refused always; it now returns the central interval of the contrast's law under `structural.provider_composition_interval` and is public (X-4; it was not in the prior release); `forecast_law_to_result_law` is a conversion of a caller's forecast law, doc-hidden and no longer re-exported by the facade (it was not in the prior release).
- Why: internal plumbing is hidden.
- Extends: the public API snapshots.
- Where: as listed.
- Done when: committed with the snapshots regenerated (done, `35aab71423`).
- Notes: the doc-hidden re-export of `forecast_law_to_result_law` left the `use` list of the file that `shared_readers` pins (W-22).

### W-18 Release notes carry their generated blocks
Status: `[b]` · Depends on: none · Blocks: AL-2
- What: `docs/release-notes/v3.2.0.md` carries its generated claim blocks (rendered from the live registry by `check_release_claims.py --write-draft`; render again as the registry changes). The release-claims inventory page is split from those notes at the docs build, so no `release-claims-v3.2.0.md` is committed. `test_docs_publication` keeps the notebook-record failure (W-15).
- Why: generated release claims.
- Extends: `scripts/check_release_claims.py`.
- Where: as listed.
- Done when: the blocks match the settled registry (AL-2).
- Notes: none.

### W-19 Horizon obligation text
Status: `[x]` · Depends on: none · Blocks: Y-7
- What: `obligation_scope_text` writes `horizon:N` for a horizon scope, and the text round-trips through `obligation_scope_from_text`. The prior release wrote `horizon:N` in the report and evidence-obligation texts and the bare `horizon` in the host and wire records; no producer on either branch constructs a horizon-scoped obligation (only tests and decoders do), so no stored identity or wire text changes.
- Why: D3.
- Extends: `antecedent-contract/src/obligation.rs` line 508.
- Where: as listed.
- Done when: done.
- Notes: none.
- Progress: The scope text round-trip and coordinate tests passed, including the horizon payload and invalid text refusal.

### W-20 State-indexed family identity test
Status: `[x]` · Depends on: none · Blocks: none
- What: the state-indexed family test asserts that two marginals of one family under state laws of equal declaration and different parameters have equal law identity and different content digests.
- Why: a law identity is the digest of declaration, coordinates, provider and evidence; no parameter and no draw enters it.
- Extends: `result_law/state_family.rs` and `ResultLaw::law_identity`.
- Where: as listed.
- Done when: done; the code and the predictive-law decision agree.
- Notes: the marginal's declaration derives from the state law's identity, so the state law's parameters are carried by the content digest alone.
- Progress: The state-family regression passed equal marginal identities, distinct parameter content digests and changed-declaration sensitivity.

### W-21 Verification tests for the units none credits
Status: `[b]` · Depends on: BR-6, W-33 · Blocks: AL-3
- What: twelve units had no verification test that returns or declares them: `temporal.nowcast`, `propagation_chain.law_reconciliation`, `propagation_chain.declared_law_decision`, `structural.aggregate_observation`, `structural.provider_composition`, the five conformal units and `structural.provider_composition_interval` and `structural.provider_law_verification`. All twelve now have a written test that compiles (`cargo check --workspace --exclude antecedent-py --all-targets` clean, no compile fix needed). Verification is NOT earned: the tests ran once as a sanity run (development build, `cargo nextest` with `--ignore-default-filter`, `--run-ignored only` for the `#[ignore]` ones) and no verification record is written. Per unit:
  - `temporal.nowcast`: `nowcast_kalman_reference.rs` (suite_13), pinned statsmodels 0.14.4 Kalman smoother plus a hand-derived local-level conditioning; 2 tests pass.
  - `propagation_chain.law_reconciliation`: `law_reconciliation_reference.rs` (suite_13), pinned hierarchicalforecast 1.5.3 and the closed-form two-level example; 2 tests pass.
  - `propagation_chain.declared_law_decision`: `declared_law_decision_reference.rs` (suite_13), exact fractions and scipy 1.14.1; 4 tests pass.
  - `structural.aggregate_observation`: `aggregate_observation_verification.rs`, numpy 2.1.3, scipy 1.14.1 and a hand-worked Schur complement; 2 tests pass.
  - the five conformal units: `conformal_interval_verification.rs`, MAPIE 1.6.0 (split, rolling, conformalized quantile), puncc 0.9.3 (weighted, rolling), a hand-derived adaptive loop and the coverage-gap formula by hand; 6 tests pass (they are not `#[ignore]`; the engineering nextest filter excludes them by name).
  - `structural.provider_law_verification`: `provider_law_probe_verification.rs`, scipy 1.14.1 and hand values; 4 tests pass.
  - `structural.provider_composition`: `provider_composition_verification.rs`; 2 tests pass (they failed on W-33 before the fix).
  - `structural.provider_composition_interval`: `provider_composition_interval_verification.rs`; 3 tests, 3 tests pass (the draw-based interval test failed on W-33 before the fix).
- Why: a unit's verification record comes from a test that returned or declared it.
- Extends: `scripts/producer_closure.py`, the `evidence_unit!` declaration and the test registry; the pattern of `longitudinal_regime_route.rs`.
- Where: the files above; oracles under `assurance/verification/conformance/` (`validate/conformal_intervals`, `state/nowcast_kalman`, `composition/{law_reconciliation,provider_composition,provider_composition_interval,provider_law_verification,aggregate_observation}`, `design/declared_law_decision`), each with a locked `reference.py` whose `--check` passes.
- Done when: the two failing units pass after W-33 is fixed, and the verification earn writes a record for each of the twelve units (a later step); `check_generated.py` reports `verification-coverage` current (it does now, and no unit is uncovered); engineering tests never count.
- Notes: registration form: the temporal tests are modules of `suite_13`; the provider and conformal tests are dedicated `[[test]]` targets in `crates/antecedent/Cargo.toml`. Both forms were kept as written. Running them: `scripts/test.sh dev` with several `--test` flags and `--ignore-default-filter` ran no test (0 run, all skipped); run one target at a time with `cargo nextest run --profile ci -p antecedent --features antecedent/development,antecedent/measurement-internal --test <target> --ignore-default-filter [--run-ignored only]` (suite_13 with `-E 'test(/name/)'`). No API gap stopped a test from being written through the public surface. The reference scripts passed `ruff check` only after explicit `strict=` on `zip` and similar fixes; their expected values did not change and their fixture reviews were rebound by `bind_review_digests.py`.

### W-22 Stale execution-audit pin
Status: `[x]` · Depends on: none · Blocks: none
- What: the pin `shared_readers.13`, which covers `consume_predictive_assessment_artifact`, is adopted on the owner's approval from the unedited text. The text changed because the doc-hidden re-export `forecast_law_to_result_law` left that file's `use` list (W-17); the function's behaviour is unchanged.
- Why: pins are adopted from unedited texts and only on the owner's approval (W-12).
- Extends: `scripts/rust_execution_digests.py`, `scripts/rust_execution_shared_readers.py`, `engineering/rust_execution_digests.json`.
- Where: as listed.
- Done when: the shared-readers audit passes and `rust_execution_digests.py --check` is current. Both hold.
- Notes: the script lane's remaining failures are the two docs-publication tests (W-15).

### W-23 The `rust_execution` audit tests interfere
Status: `[x]` · Depends on: W-27 · Blocks: none
- What: the `rust_execution` audit tests interfere with each other in one combined unittest run and pass file by file; a defect of the audit tests.
- Why: a combined run must give the same result as file-by-file runs.
- Extends: `scripts/test_rust_execution_*.py` and the audit modules `scripts/rust_execution_*.py`.
- Where: as listed.
- Done when: one combined run passes.
- Notes: find the shared state (module-level caches or files) before changing a test.
- Progress: the interference did not reproduce. On the unchanged base the 182 tests pass in a `discover` run, in reverse module order, with the digest and source-index modules first, and through `scripts/run_script_tests.py --pattern 'test_rust_execution_*.py'`; module-level state read (`_rust_digest` pin table and adoption globals, `_source_cache`, `_module_functions`, `reaching_publishers`) is keyed by path and content or validated by file stamps. The remaining digest-pin hazard is fixed: `rust_execution_digests.py --write --audit NAME` visits that audit's entries as they are and never adopts a digest equal to another pin of the same audit (`[x]`, tested against a temp table; `--check` is current). On the tip, after regenerating the source index and snapshots, one `python3 -m unittest test_rust_execution_*.py` run of all modules reports 187 tests with 81 failing, and the per-file runs of the script lane report the same 81 (35 shared_publishers, 17 composition_families, 7 transport_families, 6 flagship, 4 claim_products, 4 smoothed_dose, 3 recovery_arrival, one each in six others); every one is a stale pin of W-27. The combined run and the file-by-file runs agree, so the audit tests do not interfere. The item closes with W-27.

### W-24 Unreviewed `dead_code` allow on three `ResultLaw` methods
Status: `[!]` · Depends on: none · Blocks: M-1
- What: `linear_map`, `marginalise` and `independent_sum` are crate-private methods of `ResultLaw` with no production caller and carry a `dead_code` allow that has not been reviewed. Either an operation uses them or they go.
- Why: an allow is a reviewed exception; unused code is removed.
- Extends: `crates/antecedent-stats/src/result_law/mod.rs`.
- Where: as listed.
- Done when: the allow is gone and each method either has a production caller or is removed.
- Notes: reported with W-16. Compiled: no inline duplicate of the three exists and the declared-operation test requires each declared operation to have a method, so they are kept as `#[doc(hidden)] pub` kernel entries with no allow.
- Progress: the three methods compile as `#[doc(hidden)] pub` kernel entries with no allow, and the compiled-path gate classifies them `not_scientific` (a declared operation of a law that no unit runs). There is still no production caller of `ResultLaw::linear_map`, `marginalise` or `independent_sum` (searched all crates and the binding; only `result_law/tests.rs` calls them). They are the operations aggregation and reconciliation need (P-3, P-4, P-7); the item stays open until one of those routes calls them or they go.

### W-25 Byte golden for the nowcast artifact wire
Status: `[ ]` · Depends on: P-1 · Blocks: none
- What: no byte golden exists for the nowcast artifact wire; add one so the encoding cannot move without a visible change.
- Why: identity and replay depend on the bytes (W-9).
- Extends: `antecedent-io-core/src/nowcast_artifact/` and the golden pattern of the other artifact families.
- Where: as listed; test beside `nowcast_engineering.rs`.
- Done when: a test compares the encoded bytes of a fixed nowcast artifact with a committed golden.
- Notes: none.

### W-26 File-wide lint allow in `provider_law.rs`
Status: `[x]` · Depends on: none · Blocks: none
- What: the file-wide `#![allow(` at the head of `provider_law.rs` is removed. Each cast lint is allowed on the item that needs it, with a reason: `cast_precision_loss` on the numeric helpers and the test module, and `cast_possible_truncation` and `cast_sign_loss` only on `mode_seeds` and `countable_total`.
- Why: allows are scoped and reasoned.
- Extends: `scripts/gate_lint_allows.py`.
- Where: `crates/antecedent/src/analysis/provider_law.rs`.
- Done when: the allowance gate passes and Clippy over the crate is clean.
- Progress: The lint allowance gate and locked workspace Clippy with all targets and warnings denied passed. Compatibility regressions explicitly expect the deprecations they exercise.

### W-27 Stale execution-audit pins on `enter_family`
Status: `[x]` · Depends on: none · Blocks: W-15, W-23
- What: the reviewed text of `enter_family` in `crates/antecedent/src/analysis/supplied_terminal.rs` changed (it takes the program of a family cell and a lowered program; hunk at line 1036), so 24 digest pins no longer match: `composition_families.supplied_terminal.rs.enter_family`, `counterfactual_transport.terminal.enter_family`, `shared_publishers.supplied_terminal.rs.enter_family` and the 21 `transport_families.supplied_terminal.rs.enter_family` pins (plain, `#2` to `#19`, `#21`, `#22`). 81 `test_rust_execution_*` tests fail on them (flagship, claim products, smoothed dose and recovery arrival among them, through the shared reading).
- Why: pins are adopted from unedited texts and only on the owner's approval (W-12); no pin is adopted here.
- Extends: `scripts/rust_execution_digests.py`, `engineering/rust_execution_digests.json`.
- Where: as listed.
- Done when: `enter_family` keeps its reviewed text and the script lane has no `test_rust_execution_*` failure.
- Notes: the `Ok(lowered)` arm of `enter_family` is restored as at the reviewed commit; `enter_lowered` serves only `enter_lowered_program`. No pin is adopted and `engineering/rust_execution_digests.json` is unchanged. `--check` is current and one combined run of the `test_rust_execution_*` modules passes (187 tests).

### W-28 Provider composition module lost its Python entry
Status: `[x]` · Depends on: none · Blocks: none
- What: the provider branch's rewrite of `python/antecedent/provider_composition.py` ended the file after the new `interval` method and dropped `compose_with_provider_laws`, while `__all__` and the module text still named it; `generate_python_api_pages.py` reported the name as unresolved. The function is restored from the prior text (the only change is the module's own `interval` signature, which the function does not call).
- Why: an exported name must be defined.
- Extends: `python/antecedent/provider_composition.py`.
- Where: as listed.
- Done when: the Python provider composition tests and the API page generator pass (they do).
- Notes: the cause was a whole-file rewrite that truncated the tail; the Python lane's provider tests did not run before the merge.
- Progress: All 21 provider composition and native stub tests passed against the rebuilt extension. The API page check passed with the law, plan and attrition modules included.

### W-29 Observation replay audit read the consumer before its decode under the context
Status: `[x]` · Depends on: none · Blocks: none
- What: `scripts/rust_execution_handle_gates.py` expected `ObservationQueryArtifactWire::decode(bytes)` and the unmasked reason-detail path of the retained-artifact refusal; the consumer decodes under the context (`decode_in(bytes, ctx)`) and the masked source hides the detail path. The audit now reads both as they are.
- Why: an audit must read the code it audits.
- Extends: `scripts/rust_execution_handle_gates.py`, `scripts/test_rust_execution_handle_gates.py`.
- Where: as listed.
- Done when: the six handle-gate tests pass (they do).
- Notes: no pin was adopted.
- Progress: All six handle-gate tests passed against the regenerated compiler index, including observation receipt replay.

### W-30 An engineering test runs three minutes
Status: `[!]` · Depends on: none · Blocks: none
- What: `joint_panel_workflow::actual_bayesian_panel_fit_preserves_mixing_diagnostics_and_shared_draw_axes` (suite_01) took 635 s in the Rust engineering lane (against an engineering budget of twenty minutes for the whole lane). Giving the test its own sampler settings (`a73a3169c5`) cut it to 194 s (was 528 s at the intermediate measurement). The remaining cost is a 30-cell acceptance grid (3 functionals x 2 mapping kinds x 5 translations), about 2.3 to 2.9 s per cell at 8,000 draws in the export, consume, consume-current and fresh-process replay.
- Why: a test over budget points at a method defect (nested resampling, discarded work, a wrong model), not at the budget.
- Extends: `crates/antecedent/tests/joint_panel_workflow.rs` and the sampler it runs.
- Where: as listed; the production lead is the artifact path: export, consume and consume-current each take about 0.7 to 1 s per 1.5 MB artifact. Trace whether consume re-derives over every draw (it should read the stored draws and re-derive nothing it already holds).
- Done when: the cause is found and the grid runs in seconds, or the work it repeats is removed; alternatively the grid moves out of the engineering lane after checking what reads its acceptance rows (a grid whose rows a record reads cannot simply move).
- Notes: the first lead is the production consume path, not the test.

### W-31 Python lint errors at the tip
Status: `[x]` · Depends on: none · Blocks: W-36
- What: `ruff check` is clean over `antecedent`, `tests`, `examples/python`, `scripts`, `benchmarks` and `assurance/verification/conformance` (`fa89dd5046` cleared the 20 errors; 19 more in the reference scripts of the merged verification fixtures were cleared after the merge). `mypy` is part of the same gate. `ruff format --check` passes (W-36).
- Why: CI runs the Python lint.
- Extends: `scripts/gate_python_lint.sh`.
- Where: as listed.
- Done when: the whole gate passes (needs W-36).
- Notes: not attributed to a branch.
- Progress: The complete Python lint gate passed Ruff checks, formatting for 1,195 files and mypy for 329 files. All 18 focused script regressions passed.
- Progress: The engineering run also caught implicit text encodings in assurance fixtures. Repository TOML reads use the shared loader and fixture I/O declares UTF-8. All three encoding tests passed.

### W-32 Provenance records for the units of the three merged branches
Status: `[x]` · Depends on: BR-6 · Blocks: AL-3
- What: the five conformal units, `structural.provider_composition_interval` and `structural.provider_law_verification` had method provenance stated as unavailable; the nowcast, reconciliation, declared-law decision, aggregate observation and provider composition units owed refreshed records. Each of the twelve units now has a bound provenance record under `assurance/verification/provenance/` (`propagation_chain.conformal_{split,rolling,weighted,adaptive}_interval.toml`, `propagation_chain.conformalized_quantile_interval.toml`, `temporal.nowcast.toml`, `propagation_chain.law_reconciliation.toml`, `propagation_chain.declared_law_decision.toml`, `structural.aggregate_observation.toml`, `structural.provider_composition.toml`, `structural.provider_composition_interval.toml`, `structural.provider_law_verification.toml`), with the pinned references of D2 (MAPIE 1.6.0, puncc 0.9.3, statsmodels 0.14.4, hierarchicalforecast 1.5.3, scipy 1.14.1, numpy 2.1.3).
- Why: a unit's provenance is a record, not a sentence of unavailability.
- Extends: `assurance/verification/provenance/`, `scripts/generate_method_provenance.py`.
- Where: as listed.
- Done when: each unit has a provenance record and `generate_method_provenance.py --check` is current (it is); `verify_provenance_citations.py` reports 724 DOI citations and none unresolved.
- Notes: the records are written, not independently reviewed; the verification tests they cite are W-21 and their measurement is AL-5. The weighted and rolling limitations now state the published fixed-weight premise (W-34, W-35).

### W-33 Provider composition hands executors the bit pattern of a uniform as the seed word
Status: `[x]` · Depends on: none · Blocks: W-21
- What: a `LawExecutor::sample` receives one `u64` word per row. The probe path (`provider_law.rs`, around line 525) fills them with `rng.next_u64()`; the composition path (around line 735) passes `u.to_bits()` where `u` is a uniform in (0, 1), the bit pattern of a double. An executor that reads the word as a uniform (`((seed >> 11) + 0.5) / 2^53`, the only reading the contract allows for a word) sees nearly the constant 0.25 for every row, so composed draws are degenerate. Found by the sanity run of the verification tests: `a_chain_of_supplied_normal_laws_composes_to_the_closed_form_joint_normal` (mean of Y under do(X = 2): 4.161805711159696, expected 4.5, band 0.0212132; 4.5 - 0.5 * 0.6745 = 4.163); `a_confounded_binary_structure_composes_to_the_truncated_factorisation` (P(Y = 1 | do(X = 1)): 0, expected 0.45, tolerance 0.0211069); `the_interval_from_draws_is_within_the_standard_error_of_a_sample_quantile_and_bracketed` (p = 0.05: 2.160729531274458, expected 1.6775731865242636, band 0.04482747656774888).
- Why: the seed word of one trait method has one meaning; a replay and a verification test depend on it.
- Extends: `crates/antecedent-model/src/provider_law.rs` (`LawExecutor`, the draw path under `LawCoupling::None`).
- Where: that file; the verification tests are `provider_composition_verification.rs` and `provider_composition_interval_verification.rs` and stay as written.
- Done when: the composition path hands well-mixed `u64` words (a deterministic function of the noise and the row, so replay is unchanged in kind) and the three tests pass without a change to an expected value or tolerance; the doc comment of `LawExecutor::sample` states what the word is; the replay and golden tests that pin draws are re-derived.
- Done (fix on the tip): the contract is that a word is a full-entropy 64-bit word (the probe already supplied that), so the composition path was wrong, not the executors. `evaluate_column` under `LawCoupling::None` now hands `splitmix_mix(u.to_bits())` (the existing bijective SplitMix64 finaliser of `nonlinear_sde.rs`): the same noise still gives the same word (replay, twin worlds and arms that share rows pair as before) and distinct noise values give independent-looking words. The doc comment of `LawExecutor::sample` states the contract. Evidence: the three tests of the defect pass unchanged (mean of Y under do(X = 2) and the two other values within their bands; `provider_composition_verification` 2 of 2, `provider_composition_interval_verification` 3 of 3); `provider_law_probe_verification` 4 of 4; the 45 provider engineering tests of `suite_engineering_09` and the model's 15 `provider_law` tests pass, including the new `the_words_handed_to_an_uncoupled_law_are_uniform_and_follow_the_noise` (mean and variance of 20000 words read as uniforms, and equal noise gives equal words). No engineering test pinned a composed draw, so none was re-derived; plan identities encode the plan and not the draws; provider composition was never on `3.1.0`. No execution-audit pin is stale.
- Notes: changing the words changes every composed draw of a provider law; carry and identity effects are for the fix to check. The alternative reading (the word is opaque and the executor must hash it) would need the trait doc to say so and the tests to hash; the probe path already supplies uniform words, so the two paths should agree.

### W-34 The weighted conformal variant implements the fixed-weights rule, not the covariate-shift rule
Status: `[x]` · Depends on: none · Blocks: none
- What: `ConformalMethod::Weighted` (and its premise `DeclaredWeights`) implements the fixed-weights rule of Barber, Candes, Ramdas and Tibshirani (2023) with test weight one. It is not the covariate-shift rule of Tibshirani, Foygel Barber, Candes and Ramdas (2019), where the test point carries its own weight in the normalisation. The published premise states that the weights are fixed before the calibration outcomes are seen and that the test point has weight one.
- Why: the premise states what the guarantee needs; a user who supplies likelihood-ratio weights for a covariate shift would read a guarantee the rule does not give.
- Extends: `crates/antecedent-stats/src/conformal.rs` (`ConformalPremise`), the provenance record `propagation_chain.conformal_weighted_interval.toml`.
- Where: as listed; the oracle is puncc 0.9.3 `SplitCP(weight_func)` with test weight one (`conformal_interval_verification.rs`).
- Done when: the premise states that the weights are fixed before the calibration outcomes are seen and the test weight is one, and the covariate-shift rule is either its own variant and unit (own premise, own provenance, own verification) or recorded here as out of scope.
- Done: `ConformalPremise::statement` for both `DeclaredWeights` arms states the fixed-before-outcomes fact and test weight one. Covariate shift stays out of scope in the weighted record's deviations and limitations; no new variant or unit. The statement text is not part of artifact or program identity. The `conformal.rs` review digest is rebound on the five conformal provenance records that bind `impl ConformalPremise`. The reference-script digest on those records was already stale after the lint reformat of `reference.py` and is rebound to that file. Tests that read the sentence: `weighted_hand_values`, the facade rolling test, and the Python rolling test.
- Notes: the verification test of the existing rule is correct for what the code does. The `statement!` estimand in `analysis/conformal_interval.rs` is unchanged, so this edit does not move the conformal surface fingerprint.

### W-35 Declared total-variation distances are not defined in the obligation the conformal route publishes
Status: `[x]` · Depends on: none · Blocks: none
- What: the rolling and weighted variants take declared distances between the calibration and test laws and publish a coverage gap `sum(w_i d_i) / (sum(w) + 1)`. The sentence the route publishes names each distance as the total variation, in `[0, 1]`, of that calibration row's law from the test law, and names the gap that bound feeds. Without declared distances the sentence says the gap is not computed.
- Why: a number a user declares needs a definition in the statement that uses it.
- Extends: `ConformalPremise::statement` in `crates/antecedent-stats/src/conformal.rs`, which `report.assumption()` returns. The stored obligation remains the kind and digest of the premise label; that digest does not include the sentence.
- Where: the sentence, the rolling and weighted provenance limitations, and the tests that read `assumption()`.
- Done when: the published obligation names the distance (total variation of the calibration row's law from the test law), its range and the bound it feeds, and a test reads the wording.
- Done: both `DeclaredWeights` sentences say this. `weighted_hand_values` compares the kernel sentence, and the facade and Python rolling tests compare `report.assumption()` including the conditional-coverage limit. The route still does not estimate or check the declared number. The source's swap distance on the score vector stays the caller's responsibility, recorded on the rolling provenance.
- Notes: the gap formula itself is asserted by hand in `declared_distances_give_the_coverage_gap_and_lower_bound_by_hand`.

### W-36 `ruff format --check` fails on 52 files
Status: `[x]` · Depends on: W-31 · Blocks: none
- What: `ruff format --check antecedent tests ../examples/python` (the gate's second step) reports 52 files that would be reformatted. A sample of 10 of those files was checked against `3.1.0` (`git show 3.1.0:<path> | ruff format --check --stdin-filename <path> -`): 8 of 10 were already unformatted there; `python/antecedent/provider_composition.py` and `python/tests/test_nowcast.py` were formatted at `3.1.0` and are not now.
- Why: CI runs the gate; formatting drift on the release line is the same class of defect.
- Extends: `scripts/gate_python_lint.sh`.
- Where: the files `ruff format --check` lists (run it from `python/`).
- Done when: `ruff format --check` passes, by formatting the listed files in one commit (the formatter changes layout only; check that no review digest binds a changed Python text first, `scripts/bind_review_digests.py`).
- Done: `ruff format --check antecedent tests ../examples/python` passes. The 52 listed files were reformatted. Each file's AST is unchanged, and no provenance record binds those files, so no review digest was rebound.
- Notes: the same gate on the prior line would fail too.

### 5.7 Python (Y)

Roadmap sentences served: "Each of these is reached through the compiled study path and is
available from Python in the same release." "The same compositions are available from Python."
The rule: Python mirrors capabilities in Python idiom, never the Rust API. Exit: every Rust route
of this release is reachable from Python; stubs, tests and the facade check agree.

### Y-1 Aggregate observation, assessment scope, obligation coordinates, provider composition
Status: `[x]` · Depends on: none · Blocks: none
- What: `observation_query.py`, `predictive_assessment.py`, `repair.py`, `provider_composition.py`, each with Python tests that pass.
- Why: Python parity.
- Extends: the modules named.
- Where: `python/antecedent/`, `python/src/*_api.rs`, `python/tests/`.
- Done when: done.
- Notes: none.
- Progress: Rebuilt the native extension and ran the Python engineering suite with headless rendering in every worker. 10,349 passed and 109 skipped. Both previously blocked plotting examples completed.

### Y-2 Nowcast, conformal, provider composition and provider law agree with the compiler as it is
Status: `[x]` · Depends on: none · Blocks: none
- What: the Python tests, stubs and the facade surface check agree.
- Why: Python parity.
- Extends: as above.
- Where: as above.
- Done when: done at the recorded state.
- Notes: re-run on the tip: the Python lane ran 10,640 tests (three fixed since: a sample-only law read through its draws for conformalized quantiles, the interval calibration read as a mapping, and a script encoding rule) and the facade surface check passes with the new rows. The restored `compose_with_provider_laws` (W-28) was missing from the module until the API page generator found it.
- Progress: The rebuilt Python engineering suite, facade surface, Ruff, formatting and mypy passed. Verification and measurement campaigns were excluded.

### Y-3 Nowcast and conformal written against routes that will change
Status: `[!]` · Depends on: P-1, P-11 · Blocks: none
- What: right for the Rust as it stands; they change with the plan graph and the conformal rework.
- Why: Python follows Rust.
- Extends: `nowcast.py`, `conformal_interval.py`.
- Where: as listed.
- Done when: they track the reworked routes.
- Notes: the conformal part is compiled and its tests pass: `conformal_interval.py` takes `assumptions`, and the result gains `calibration_identity`, `predictor`, `reading`, `regime`, `obligations`, `unit` and `measurement`; `python/src/conformal_interval_api.rs` builds the declared laws and declares the named assumptions on the test laws; `python/tests/test_conformal_interval.py` follows. The nowcast part is open.

### Y-4 Assessment-scope tests live in the conformal test file
Status: `[x]` · Depends on: none · Blocks: none
- What: move the assessment-scope tests to `python/tests/test_predictive_assessment.py`.
- Why: tests live with the module they test.
- Extends: the test files.
- Where: as listed.
- Done when: moved.
- Notes: a pure move; helpers renamed to avoid clashing with the conformal helpers.

### Y-5 `nested_fisher_api` module path
Status: `[x]` · Depends on: none · Blocks: none
- What: the module path in `python/src/nested_fisher_api.rs` resolves; the binding crate type-checks with its tests.
- Why: build.
- Extends: that file.
- Where: as listed.
- Done when: done.
- Notes: none.

### Y-6 `CoverageRecord` re-export
Status: `[x]` · Depends on: none · Blocks: none
- What: `CoverageRecord` is not re-exported, so Python cannot supply one.
- Why: conformal calibration in Python.
- Extends: the facade re-exports and `_native.pyi`.
- Where: `python/src/lib.rs` and the facade.
- Done when: a Python test supplies one.
- Progress: `joint_law_propagation.CoverageRecord` is passed to `check_composed_interval`. With no record, the shipped registry still decides.

### Y-7 Obligation scope text in Python
Status: `[x]` · Depends on: W-19 · Blocks: none
- What: the obligation scope text writes `horizon:N` where the prior release wrote `horizon`; no producer builds a horizon-scoped obligation, so no identity moves today. Python tests assert the text.
- Why: text parity.
- Extends: `python/tests/test_obligation_scope.py`.
- Where: as listed.
- Done when: the Python reads and writes both spellings.
- Notes: see W-19.
- Progress: All eight obligation scope tests passed. Native input and dictionary output preserve horizon, horizon:0 and horizon:37 without introducing a bound coordinate.

### Y-8 Python reads and passes a declared law
Status: `[x]` · Depends on: C-7, C-9 · Blocks: Y-11, Y-12, Y-14, Y-16a, Y-16
- What: Python reads and passes a declared law in Python idiom: its declaration (reading, subject, basis, coordinates, operations, obligations, evidence), conversion to and from a stored distribution, a set form and a state-indexed family as results, and a law as the input of the declared-law decision, reconciliation, conformal interval and assessment. No module reads or passes it today (`provider_law.py`, `cyclic.py` and `transported_response.py` mention the declaration only).
- Why: roadmap "Python".
- Extends: `python/antecedent/forecasting.py`, `provider_law.py`, `joint_law_propagation.py`, `python/src/*_api.rs`, `_native.pyi`.
- Where: as listed.
- Done when: a Python test builds a declared law, passes it to each consumer and reads the results.
- Progress: `DeclaredLaw` reads the declaration, stores and reloads a distribution, and is passed to the decision, reconciliation, a split conformal interval and an assessment. A set and a state-indexed family are results of that law.
- Notes: Python semantic parity, not the Rust type names.

### Y-9 Python obligations coordinate typed
Status: `[p]` · Depends on: S-14 · Blocks: none
- What: the typed obligation coordinate and per-origin sources are readable from Python (the earlier retroactive Python list named declared law, trail, per-origin sources, typed coordinate and set forms).
- Why: roadmap Python.
- Extends: `repair.py`.
- Where: as listed.
- Done when: a test reads each.
- Progress: `test_a_bound_coordinate_and_the_per_origin_sources_are_readable` reads an `ObligationCoordinate` (including its horizon) from `repair.EvidenceObligation` and the training and test source of a rolling-error row from `evidence_ledger.SourceRecord.origins`. The coordinate was already on the repair surface. The per-origin pairs are the ledger lineage (C-33), so the read is on the source record rather than a second copy in `repair.py`. The obligation wire and identity are unchanged. 13 tests in `test_obligation_scope.py` passed.
- Notes: none.

### Y-10 Python returns the measurement trail
Status: `[ ]` · Depends on: C-55, C-56, BE-10 · Blocks: Y-11, M-4
- Integration: Expose the existing trail from BE-10. Compare all fields with Rust, including run-dependent entries.
- What: Python returns the trail from every result, prepared study and plan that has one in Rust, one type, with prepared entries marked as determined at run.
- Why: D15.
- Extends: `python/antecedent/measurement.py` (`Measurement`, `measurement_of`).
- Where: as listed.
- Done when: a Python test reads a trail for each result type.
- Notes: none.

### Y-11 Python parity for the retroactive items
Status: `[ ]` · Depends on: Y-8, Y-10 · Required for completion: BE-9 · Blocks: M-4
- What: Python parity for each retroactive item (declared evidence on stored distributions, per-origin ledger sources, relational learner, discovery proposals, surrogate indices, regime-aware laws, selection-aware stacking, new intervals, temporal counterfactuals, budget) lands with its Rust route.
- Why: fixes never open Python gaps.
- Extends: the per-item Python work.
- Where: with each item.
- Done when: a sweep of the merged diff finds no Rust route without a Python route or a stated reason.
- Notes: brief every helper and sweep the diff.

### Y-12 `forecasting.py` laws assembled in Python
Status: `[ ]` · Depends on: Y-8 · Required for completion: BE-9 · Blocks: M-4
- What: laws in `python/antecedent/forecasting.py` are assembled in Python today (using `pa.Law` and `pa.LawSource` from `predictive_assessment.py`, lines 84 to 341); they emit declared laws.
- Why: the producers list.
- Extends: that module.
- Where: as listed.
- Done when: they construct through the native declared law.
- Notes: none.

### Y-13 Python `measurement()` for the compiled nowcast, reconciliation and declared-law units
Status: `[x]` · Depends on: BR-6 · Blocks: none
- What: Python exposes `measurement()` for the nowcast, reconciliation and declared-law decision results.
- Why: parity.
- Extends: `measurement.py`.
- Where: `python/src/nowcast_api.rs` and siblings.
- Done when: a test reads it.
- Progress: a nowcast result and a reconciliation read the unit they ran under. A reconciliation declared in the nowcast plan carries the nowcast unit; one run afterwards carries `propagation_chain.law_reconciliation`. A law-plan decision reads `propagation_chain.declared_law_decision`.
- Notes: the facade row for `compile_declared_law_decision` is Y-15.

### Y-14 Python builds and runs a plan graph
Status: `[~]` · Depends on: C-31, Y-8 · Required for completion: BE-9, P-27 Rust fixture · Blocks: Y-16, BE-13, M-4
- Integration: Use the passing Rust fixture before P-27 closes. Exercise it through BE-9 without adding a study-specific native entry. Feed the parity result into Y-16 step 3.
- What: the same compositions run from Python: a plan of two or more operations built, compiled, run as one study and replayed from one artifact in Python idiom.
- Why: roadmap composition done 7 ("the same compositions are available from Python"); P-27's study from Python.
- Extends: `python/antecedent/propagation_chain.py`, `joint_law_propagation.py`, `python/src/*_api.rs`, `_native.pyi`.
- Where: as listed.
- Done when: a Python test runs the P-27 study end to end and replays it from its artifact.
- Progress: `antecedent.law_plan` builds, runs and replays the two-producer C-31 graph.
  Root preparation lowers Forecast, Reconcile and predictive Decide declarations into
  that graph, preserving artifact bytes for the same node names. Estimate feeding
  Decide uses the existing decision compiler and retains its evidence-overlap checks.
  The latter path still uses the study compiler. It does not establish parity across
  all law sources. The full P-27 study is still needed for Y-14.
- Notes: no Rust route without a Python route (Y-11).

### Y-15 Python facade rows for the nowcast replay, reconciliation and declared-law decision
Status: `[x]` · Depends on: BR-6 · Blocks: none
- What: `release/python_facade_surface.toml` marks four entries missing: `antecedent::analysis::nowcast::consume_expecting_in`, `antecedent::analysis::nowcast::consume_with_identity_expecting_in`, `antecedent::analysis::nowcast::reconcile_law` and `antecedent::analysis::claim_decision_programs::compile_declared_law_decision`. Each gets a Python entry in Python idiom, or a stated classification where the capability is already reachable.
- Why: Python mirrors capabilities (Y-11); a Rust route without a Python route is a gap.
- Extends: `python/antecedent/nowcast.py`, `python/src/nowcast_api.rs`, `_native.pyi`, `release/python_facade_surface.toml`.
- Where: as listed; the nowcast reconcile entry already reaches reconciliation from Python.
- Done when: each entry is reached from a Python test, or classified, and the facade check agrees.
- Progress: retained-artifact replay is `consume_nowcast_artifact`. `reconcile_law` reconciles the predictive law stored in a nowcast artifact. A law-plan `DecideNode` runs the declared-law decision.
- Notes: the declared-law decision has no Python call today (P-14).

### Y-16a Retained terminal inventory for Y-16 step 1
Status: `[x]` · Depends on: C-31, C-35, Y-8 · Blocks: Y-16b, BE-8
- What: use the completed step 1 inventory below as the input to BE-8.
- Why: distinguish retained execution from root exposure and composition.
- Extends: `docs/architecture/preparation-audit.md` and the paired benchmarks cited in Y-16.
- Done when: each terminal is accounted for. The conversion and mapping gaps remain with Y-16.

### Y-16b Root preparation interface for Y-16 step 2
Status: `[~]` · Depends on: Y-16a · Required for completion: BE-8 · Blocks: Y-16, BE-9, M-3
- What: finish the single-operation lifecycle in step 2 below using BE-8 for shared native work.
- Why: the graph bridge needs a stable preparation and execution contract.
- Extends: `python/antecedent/_preparation.py` and `prepared.py` beside it.
- Done when: typed root preparation, inspection and repeated runs agree with the retained
  family paths. Check the single-operation examples, signatures, refusals and compatibility.
  BE-9 consumes this interface. Graph coverage stays with Y-16 step 3.

### Y-16 One Python preparation and execution lifecycle over the composition graph
Status: `[~]` · Depends on: C-31, C-35, Y-8 · Required for completion: Y-16b, BE-9, Y-14 · Blocks: BE-13, M-4
- Integration: Y-16a and Y-16b track steps 1 and 2. Integrate BE-9 in step 3, then compare the shared graph with Y-14.

- What: let users write scientific operations inline, pass an operation's output to
  the next operation, prepare the requested output with `ant.prepare(output)` and
  execute the retained plan with `plan.run()`. A single operation uses the same
  lifecycle as a graph. The operation name says what is being prepared.
- Why: the user chooses the science and the dependency order. Antecedent chooses
  the compiler. Adding a producer should make it available to every compatible
  consumer through the existing operation specifications (C-38, ADR 0049).
- Extends: `python/antecedent/_preparation.py`, `prepared.py`, `law_plan.py`,
  the existing family compilers and Rust plan graph. Keep the inventory and
  migration evidence in `docs/architecture/preparation-audit.md`.
- Where: root exports, Python declarations, native bindings, type hints, examples,
  facade checks and the corresponding Rust and Python engineering tests.

**1. Make every operation preparable first.** Audit each Rust execution route and
its Python binding separately. Expose a retained checked program for every
executable operation. Reuse an existing compiler where available. Record what
binds at preparation, what must wait for execution and why. Preparation snapshots
inputs and performs reusable validation, diagnostics, identification and work
quotes. It never fits, samples, accepts a discovery result or publishes a result.
Each run rechecks live evidence, budgets, cancellation, review and any premise
that depends on realized values. Record a missing binding as an engineering gap.
Track retained execution, root API availability and graph participation separately.

Supplied choice ranking now binds the posterior, candidates and scientific seed independently of the session. Session look checks stay live. See the supplied decision benchmark for exact and sampled ranking comparisons.

Direct distribution functionals now retain the support-checked law and contract. Tests compare all five functionals and source artifact bytes with the existing input route.

Step 1 now covers retained transport decisions and sensitivity, nine supplied
estimation families, three advisory reviews of effect constancy and the binary
nested-Markov point pilot. [Measurements and checks](https://github.com/iridae-dev/antecedent/blob/25ba0f24023b0052d5c2fc01192357e95a75cdc3/benchmarks/performance/workflow_hotspots/transport_and_supplied_requests.md)
separate preparation, one-shot calls and repeated execution. These programs
still use their current family entry points. Effect constancy and assumption
ranges share validation between prepared and direct execution. The paired
benchmark records the remaining one-shot overhead separately.

Joint-law propagation and distribution summaries, mechanism discrepancy,
sample-split discovery, portable RPCMCI, supplied stability frequencies and
declared-grid randomized quantiles now have retained execution. The
[35-case benchmark](https://github.com/iridae-dev/antecedent/blob/25ba0f24023b0052d5c2fc01192357e95a75cdc3/benchmarks/performance/workflow_hotspots/joint_and_supplied.md)
separates preparation from execution and checks the corresponding results.

Evidence obligations, predictive assessment, calibration, paired score variance,
drift, case scoring and sampled decision diagnostics now support retained runs.
The [measurements](https://github.com/iridae-dev/antecedent/blob/25ba0f24023b0052d5c2fc01192357e95a75cdc3/benchmarks/performance/workflow_hotspots/evidence_and_predictive.md)
separate reading existing obligations from deriving them again. Rolling
assessments recheck evidence and seal a new artifact on every execution.

Rust supplied calculations now retain the lowered question and owned inputs for posterior means, sensitivity, decision diagnostics, quantiles, stability and the binary pilot. Four engineering tests compare original and retained outputs. See https://github.com/iridae-dev/antecedent/blob/25ba0f24023b0052d5c2fc01192357e95a75cdc3/benchmarks/performance/workflow_hotspots/supplied_calculations.md.

Python now exposes posterior point declarations, MSM grids and individual coordinates, reusable conditional policies and the existing panel retry diagnostics. The [supplied calculation benchmark](https://github.com/iridae-dev/antecedent/blob/25ba0f24023b0052d5c2fc01192357e95a75cdc3/benchmarks/performance/workflow_hotspots/supplied_calculations.md) separates setup from execution and records the live-source and cache checks.

The [execution audit](docs/architecture/preparation-audit.md) accounts for all 56 compiled terminal types once. Python retains 54 directly and reaches graph identification and declared-law decisions through enclosing plans. Replay matched repeated inspection reports bitwise for all 47 registered queries. The compiled path gate passed. One missing facade conversion and nine unverified mappings remain visible in the audit for composition. The [benchmark index](https://github.com/iridae-dev/antecedent/blob/25ba0f24023b0052d5c2fc01192357e95a75cdc3/benchmarks/performance/workflow_hotspots.md#retained-operation-coverage) includes setup costs and cases with little reuse benefit. This completes the retained terminal inventory. Root preparation and composition remain separate steps.

**2. Present one public lifecycle.** These examples show the intended Python idiom.

```python
search = ant.prepare(ant.Discover(data, method=method))
proposed = search.run()  # review remains explicit

response = ant.Estimate(data, graph=reviewed_graph, query=curve)
estimate = ant.prepare(response).run()
decision = ant.prepare(ant.Decide(response, contract=contract))
description = decision.inspect()
result = decision.run()
```

A declaration describes work. It does not execute its inputs. Expose a common
typed `PreparedPlan[ResultT]` interface while preserving the concrete result,
refusal and inspection contracts. Keep decision quantities, representation,
trade-offs, identities and cost information inspectable before execution.
Existing `PreparedAnalysis.estimate()`, `ant.estimate(...)`, `Contract.compile(...)`,
`CompiledDecision.execute()` and family-specific preparation paths remain
compatible during migration. Use their checked implementations behind the root
API. Follow the compatibility policy for any later deprecation. Callers need
neither a family-specific prepare method nor a module, callable or bound method
as a selector.

**3. Compose through declared laws.** Python references express dependencies,
including repeated operations, branching and joins. For example, the following
target syntax shares one model across two transports. Each target specification
includes its selection assumptions and required evidence.

```python
north = ant.Transport(model, target=north_spec)
south = ant.Transport(model, target=south_spec)
choice = ant.Decide([north, south], contract=regional_contract)
plan = ant.prepare(choice)
result = plan.run()
```

Lower the reachable graph once, preserve ordered inputs and evaluate a shared
producer once per run. Distinct declarations remain distinct. Generate stable
references internally and preserve existing named graph identities. No manual
node IDs, intermediary execution or separate workflow language should be needed.
Use the native admission rules for coordinates, reading, subject, basis,
capabilities, dependence, obligations and evidence. Preserve point, enclosure,
structure and terminal statement types. Never promote an observational forecast
to an action outcome, turn an interval into a law or assume independence.
A missing graph connection must not silently execute a sequence of separate
programs. Preserve native refusals and require explicit review where applicable.

**Done when** the preparation inventory has a verified disposition for every
route in both languages, public examples use one lifecycle and the following pass.

- Compare fresh and repeated runs for numerical bits, random streams, diagnostics,
  scientific refusals, evidence, identities and existing artifact bytes. Exercise
  changed inputs, cancellation, review, shared evidence and unsupported connections.
- Test single operations, a shared producer with multiple transports, and a join
  in declared input order. Run and replay the P-27 study from one artifact in
  Python and Rust (Y-14). Check measurement standing at the actual output.
- Verify signatures, stubs, namespace and facade coverage. Benchmark preparation,
  fresh execution and repeated execution separately with diagnostics enabled.

**Progress.** Root discovery, estimation, estimation-backed decisions and a subset
of predictive graphs are available. The retained-program audit is ongoing.
The sensitivity decision and confounder valuation now retain the compiled
surface. Their runs still evaluate every requested atom and recheck the prior.
The common interface, complete graph coverage and examples above are targets.
Completing step 1 alone does not close Y-16.

### 5.8 Documentation (DOC)

### DOC-1 Pages that describe only the earlier shape
Status: `[ ]` · Depends on: D23 · Blocks: none
- What: rewrite for prediction and decision beside causal questions, saying no composition is calibrated because its operations are: `docs/joint-law-propagation.md`, `docs/predictive-assessment.md`, `docs/composition-verification.md`, `docs/architecture/decision-layer.md`, `docs/api/composition.md`, `docs/decisions.md`, `docs/guides/external-learners-and-forecasts.md` and the paragraphs under the project description (D23: at the end of the branch); also `docs/producer-consumer-matrix.md` (C-36) and `docs/provider-laws.md` (DOC-2).
- Why: the pages describe the earlier shape.
- Extends: those pages.
- Where: as listed; generated blocks only by generators.
- Done when: `mkdocs build --strict` passes and no page implies composed calibration.
- Notes: gates never read prose.

### DOC-2 Provider-law page says Python has no composition route
Status: `[x]` · Depends on: none · Blocks: none
- What: now false; the page states Python has the composition route.
- Why: accuracy.
- Extends: `docs/provider-laws.md`.
- Where: as listed.
- Done when: corrected.
- Done: `docs/provider-laws.md` states that Python has the composition route (`provider_composition.compose_with_provider_laws`).
- Notes: none.

### DOC-3 The one-sentence description
Status: `[x]` · Depends on: none · Blocks: none
- What: "a compiler and evidence-aware runtime for causal, predictive, and decision science" is current in 11 files outside this file and the ADR (recorded count); never "causal-inference library" (D13).
- Why: D13.
- Extends: README and docs front matter.
- Where: `git grep -l 'evidence-aware runtime'`.
- Done when: done.
- Notes: the paragraphs under it are DOC-1.

### DOC-4 Fold D5 and D6 into the ADRs
Status: `[x]` · Depends on: none · Blocks: none
- What: fold the unit rule (D5, D18) into `adr/0032-units-derived-from-the-compiler.md` and the standing rule (D6) into `adr/0049-predictive-laws.md`, in place, no new ADR. Confirm D9, D11 and D12 are where the table of decisions says.
- Why: ADRs are canonical and edited in place; the worklist is deleted.
- Extends: those ADRs.
- Where: as listed.
- Done when: done. ADR 0032 states the unit rule that was only in the worklist. ADR 0049 already states the standing rule. D9, D11 and D12 are at the lines the decisions table names. Code, scripts and tests cite no ADR.
- Notes: D5 and D6 say "to fold" in the earlier list.

### 5.9 Size limits from the execution context (L)

Roadmap sentence served: bounds come only from `ExecutionContext` budgets and the memory limit
unless the science dictates one (rules for every release).

### L-1 Budgets in place of fixed ceilings
Status: `[b]` · Depends on: none · Blocks: M-2
- What: samplers, temporal counterfactual, recalculation (branch set, composite, external, receipts), joint transport, predictive assessment, cyclic family and discovery, Python. The external callback quantity count is taken from the execution context (`60e7137efb`).
- Why: no hard-coded maxima.
- Extends: `antecedent-core` `ExecutionContext`.
- Where: as listed.
- Done when: done for those.
- Notes: `d861cf687e`, `2ffd4ebb69` and `298ac4f6e1` (limit and refusal-code commits) do not apply to the prior release.

### L-2 Receipt consumer skips the decode memory lease
Status: `[x]` · Depends on: none · Blocks: none
- What: the receipt consumer skips the decode memory lease.
- Why: decode work must lease memory.
- Extends: the receipt consumer in the recalculation modules.
- Where: `python/src/recalc_api.rs`.
- Done when: the consumer leases.
- Notes: the defect existed: the Python receipt consumer decoded with `from_bytes_within`, bounded by a ceiling only, and took no lease. It now admits the artifact under the memory lease first and refuses with a resource limit when the lease cannot be taken (test in `python/tests/test_recalc.py`). The observation-query consumer's second decode in `python/src/observation_query_api.rs` is leased too. Compiled; `test_recalc.py` passes in the Python lane.
- Progress: The shared extension passed test_recalc.py, including refusal under an insufficient decode budget and recovery with a sufficient lease.

### L-3 Sampler work quote and nested-Markov options
Status: `[ ]` · Depends on: none · Blocks: M-2
- What: a sampler work quote for data-heavy targets; nested-Markov Bayesian sampler options through the compiled route.
- Why: budgets.
- Extends: sampler routes.
- Where: unverified.
- Done when: quoted and routed.
- Notes: none.

### L-4 Remaining consumers
Status: `[ ]` · Depends on: none · Blocks: M-2
- What: temporal refresh consumer; composition; adaptive inference; remaining artifact consumers.
- Why: budgets.
- Extends: `ExecutionContext`.
- Where: unverified.
- Done when: each takes its bound from the context.
- Notes: none.

### L-5 Other entries of `contract/limits.toml`
Status: `[ ]` · Depends on: none · Blocks: M-2
- What: the remaining entries of `contract/limits.toml` (175) are not assessed.
- Why: no hard limits.
- Extends: that registry.
- Where: as listed.
- Done when: each is a budget or has a scientific reason.
- Notes: none.

### L-6 Event paths and chain ancestry maxima
Status: `[ ]` · Depends on: none · Blocks: M-2
- What: `MAX_EVENTS` (`events/mod.rs:86`, 100,000) and `MAX_PATHS` (4096), `MAX_CHAIN_ANCESTRY_CELLS` (`propagation_chain.rs:782`) and `MAX_CHAIN_ANCESTRY_BYTES` are fixed maxima; also remove obsolete bound keys in `assurance/support/capability_records.toml` (D24).
- Why: no hard limits.
- Extends: `ExecutionContext`.
- Where: as listed.
- Done when: the maxima are budgets.
- Notes: gap 17.

### L-7 `Stage::dependencies` deprecation
Status: `[ ]` · Depends on: none · Blocks: M-2
- What: `Stage::dependencies` (`antecedent-core/src/recalc.rs`, not the contract crate) is deprecated with only a hidden replacement `dependencies_in`; give a public replacement or the deprecation is removed.
- Why: deprecations name their replacement.
- Extends: `recalc.rs`.
- Where: as listed.
- Done when: the replacement is public or the deprecation is gone.
- Notes: removal in 4.0.

### 5.10 Defects and prior-release fixes (B, FX)

Each fix is one commit on its own branch cut from the release branch and also cherry-picked here
(D14). The full list with what each touches was sent to the release branch's session.

### B-1 Evidence reuse of a result whose standing is not valid
Status: `[x]` · Depends on: none · Blocks: none
- What: reuse was accepted. Branch `ledger-reuse-standing` `dfa1f9ba44`; here `2358781631`; on the prior release as `32aabd557c`; in this branch through the merge; the engineering lane passes here.
- Why: D14.
- Extends: the ledger revalidation rule.
- Where: `evidence_ledger/`.
- Done when: done.
- Notes: none.

### B-2 Transported predictive or empirical outcome accepted as an action's outcome
Status: `[x]` · Depends on: none · Blocks: none
- What: a transported posterior-predictive or empirical outcome law was accepted as an action's outcome in a chain decision. `decision-outcome-guard` `55b62ad74b`; here `cd9d3b55d6`; prior release `076daf94f4`.
- Why: D14.
- Extends: the chain decision outcome guard.
- Where: `propagation_chain_decision.rs`.
- Done when: done; targeted tests passed on the prior release.
- Notes: back here through the merge.

### B-3 The same collapse through `source_law_meaning`
Status: `[x]` · Depends on: none · Blocks: none
- What: reached from `compile_bridge_transport_decision`: an observational source law was accepted as an action's outcome. `decision-outcome-guard` `c1c164ba2e`; here `4610cd7ae9`; prior release `ddd0fb365c`.
- Why: D14.
- Extends: as B-2.
- Where: as listed.
- Done when: done.
- Notes: none.

### B-4 A chain declared by the caller as an outcome with no record that it is interventional
Status: `[ ]` · Depends on: D29, C-64 · Blocks: none
- What: a chain declared directly by the caller, or built by `compile_chain_stage` on a bridged distribution, with a predictive source and the action's regime label is accepted as an outcome with no record that it is interventional. The chain vocabulary cannot express the distinction. Reported to the release session as by-declaration; still open.
- Why: the guard compares a reading label, not the declaration.
- Extends: the chain outcome guard.
- Where: `propagation_chain.rs`.
- Done when: converted action-world chains carry the interventional reading with the caller's declaration as an obligation; a converted chain with no declaration has reading unstated and an interventional outcome input refuses it with supply assume (D29); engineering tests for both.
- Notes: not a defect of the prior release (D29); no cherry-pick.

### FX-1 Bayesian regime label states the published interval
Status: `[x]` · Depends on: none · Blocks: none
- What: the Bayesian longitudinal regime result was labelled `..._no_interval` with reason `bayesian_posterior_reports_no_interval` while it publishes an equal-tailed 95% posterior interval; the label states the interval and the earlier spelling still verifies (`74d8e1f2fd`; route test `60190a22c4`). An artifact verifier recomputes the label (`analysis_result_artifact/graphless/policy.rs`), so the fix reads both spellings.
- Why: a wrong label.
- Extends: that verifier.
- Where: as listed.
- Done when: done.
- Notes: none.

### FX-2 Stale interval statements in doc comments
Status: `[x]` · Depends on: none · Blocks: none
- What: five doc comments, `longitudinal_regime.rs`, `decision_reliability.rs` and `observational_policy.rs` among them (`c9fb0b75cd`).
- Why: stale comments.
- Extends: those files.
- Where: as listed.
- Done when: done.
- Notes: none.

### 5.11 Branch operations (BR)

Exit: the branch holds the prior release's final tip, the compiled routes are committed with
their follow-ups, and this file is merged here and later deleted.

```
BR-6 -> BR-5 -> (carry: AL-3)      BR-6 -> BR-7 -> (carry: AL-3)
```

### BR-1 First merge of the prior release line
Status: `[x]` · Depends on: none · Blocks: BR-2, BR-3, BR-4
- What: the prior release branch at `2c4e336f18` is merged here as `c0651a0e74` (17 conflicts resolved; the result compiles and its engineering lanes pass).
- Why: this branch builds on the prior release.
- Extends: git history.
- Where: `c0651a0e74`.
- Done when: done.
- Notes: the prior release was mid-round then.

### BR-2 The outcome-guard and regime-label fixes each occur once
Status: `[x]` · Depends on: BR-1 · Blocks: none
- What: after the merge each fix occurs once.
- Why: no duplicate fix.
- Extends: B-1 to B-3, FX-1.
- Where: as listed.
- Done when: done.
- Notes: none.

### BR-3 Generated tables regenerated and test registry check passes
Status: `[x]` · Depends on: BR-1 · Blocks: none
- What: regenerated by their Python generators; `check_test_registry.py` passes.
- Why: generated files come only from generators.
- Extends: section 2.2 item 10.
- Where: as listed.
- Done when: done.
- Notes: none.

### BR-4 Combined lists type-check
Status: `[x]` · Depends on: BR-1 · Blocks: none
- What: the combined program-cell and plan-route lists, planner dispatch, `matrix_admission.rs`, `python/src/lib.rs`, `predictive_assessment_api.rs`, `_native.pyi` and the `measurement` accessors in `calibration.rs` type-check (workspace, all targets).
- Why: compile.
- Extends: as listed.
- Where: as listed.
- Done when: done.
- Notes: none.

### BR-5 Merge the prior release's final tip
Status: `[x]` · Depends on: BR-6 · Blocks: AL-1, AL-3, M-8
- What: `3.1.0` at `82aa33e404`, 17 commits past `2c4e336f18`, is merged as `5ff555e5c1`. The commits are evidence and generated files, plus the four-line `evidence_unit!` declaration on `four_period_sequential_dr_interval_matches_the_forward_score_and_replays` (`crates/antecedent/tests/longitudinal_regime_route.rs`, present once after the merge) and a change to `crates/antecedent-io-core/src/support_graphless_data.rs`. The nine conflicts (the unit index, three generated tables of `antecedent-io-core/data`, `docs/capabilities.md`, `docs/comparison.md`, `docs/graphless-support-matrix.md`, `docs/support-matrix.md`, `docs/release-notes/v3.1.0.md`) were cleared by taking the prior release's version and regenerating from the merged sources; the verification, fuzz, adversarial and formal records are inherited as the prior release left them and measurement is taken as it is (re-earned here, D19).
- Why: the evidence carry (AL-3) starts from its final earn commits.
- Extends: BR-1.
- Where: merge message names the work, never `Merge branch worktree-agent-...`.
- Done when: merged (done); generators and `check_generated.py` pass except `release-claims` (AL-2) and `verification-coverage` (W-21); the engineering lanes are rerun once after the merge (test once after merge; open, V-5).
- Notes: do not rewrite history; do not merge during an evidence build. The prior release's own measurement is still owed there (3,045 items in 1,308 groups, to be earned by a colleague); a later merge can take those records for units whose code this branch does not change.

### BR-6 Land the compiled nowcast, reconciliation and declared-law routes
Status: `[x]` · Depends on: none · Blocks: BR-5, BR-7, BR-9, C-51, W-8, W-16, W-17, Y-13, W-21, W-32, Y-15
- What: compiled routes for the nowcast (`temporal.nowcast`), law reconciliation (`propagation_chain.law_reconciliation`) and the decision over declared laws (`propagation_chain.declared_law_decision`) are committed (`48223cbab1`, `35aab71423`, `621d13ea6c`) with registered tests; the engineering lane, doctests and Python lane pass (section 3).
- Why: composed units.
- Extends: section 2.2's template.
- Where: as listed.
- Done when: committed with registered tests and the engineering lanes pass (done).
- Notes: split by C-51. The body of `48223cbab1` ends with a stray line; history is not rewritten.

### BR-7 Follow-ups of the compiled routes
Status: `[ ]` · Depends on: BR-6 · Blocks: AL-3
- What: provenance records owed for the three units (state-space and Kalman filtering with missing-value treatment; minimum-trace reconciliation; expected-utility decision; `assurance/support/compiled_units.toml` states method provenance as unavailable for them); verification tests (W-21); `identity_sites.toml` rows for the new canonical sites; Python facade rows marked missing for `consume_expecting_in`, `consume_with_identity_expecting_in`, `reconcile_law` and `compile_declared_law_decision` (Y-15); the routes still outside any unit (W-13); Python `measurement()` exposure (Y-13).
- Why: a unit needs a provenance record and sites.
- Extends: W-8, W-9, W-13, Y-13.
- Where: as listed.
- Done when: each is done.
- Notes: none.

### BR-8 Pin the two-external composite identities
Status: `[x]` · Depends on: none · Blocks: none
- What: `two_external_composite_identities_are_unchanged_by_the_any_number_change` (`crates/antecedent/tests/recalc_composite.rs`) is ignored with an empty `EXPECTED`; print the listing at `b39a0e21b0` and pin it.
- Why: identities must not move.
- Extends: that test.
- Where: as listed.
- Done when: the test runs with the pinned value.
- Notes: appears three times in the earlier list (size limits, assurance wiring, first build). Done: the 19 stage identities and the receipt identity were printed with the code of `b39a0e21b0` and pinned; the test is no longer ignored and passes on this branch, so no two-external identity moved.

### BR-9 Merge this document into `3.2.0`
Status: `[x]` · Depends on: BR-6 · Blocks: none
- What: this file was written on `worklist-handoff` and is merged into `3.2.0`.
- Why: the builder worked in the other checkout.
- Extends: git.
- Where: the merge message names the work.
- Done when: merged without touching other files (done; the merge also brings this file up to date with the routes' commits and the final merge of the prior release).
- Notes: only `WORKLIST.md` changes.

### BR-10 Delete this file before the branch merges to main
Status: `[ ]` · Depends on: M-8 · Blocks: none
- What: delete `WORKLIST.md`.
- Why: it is a working record; nothing reads it.
- Extends: none.
- Where: repository root.
- Done when: absent in the merge to main.
- Notes: none.

### BR-11 Clean up landed worktrees
Status: `[ ]` · Depends on: none · Blocks: none
- What: remove the worktrees of landed branches (`decision-outcome-guard`, `ledger-reuse-standing`) if clean and delete the merged branches; never delete `3.0.0-additional`.
- Why: convention.
- Extends: git worktrees.
- Where: sibling directories.
- Done when: removed.
- Notes: never discard uncommitted changes.

### BR-12 Conversion bridge on the prior release line
Status: `[ ]` · Depends on: C-64, M-1 · Blocks: none
- What: a patch release of the prior line that reads records in the earlier chain formats and writes them in the frozen plan format, using the one-way conversion of C-64.
- Why: D30. The prior line still has the earlier decoders, so the bridge lives there and this branch carries no earlier decoder.
- Extends: the conversion function of C-64, cherry-picked as an isolated commit (D14 style); the prior line's chain decoders.
- Where: a branch cut from the prior release line.
- Done when: the plan wire format on this branch is frozen; every recorded earlier chain fixture converts on the prior line and the output is accepted by this branch's reader with the same recomputed values.
- Notes: outside this branch's exit conditions; starts only once the new format is frozen.

### 5.12 Builds and checks in order (V)

### V-1 Prior-release fixes built and merged here
Status: `[x]` · Depends on: none · Blocks: none
- What: built and tested on the prior release and merged here (B-1 to B-3).
- Why: D14.
- Extends: B group.
- Where: as listed.
- Done when: done.
- Notes: none.

### V-2 Type-check in a dedicated target directory
Status: `[x]` · Depends on: none · Blocks: none
- What: the branch type-checks.
- Why: baseline.
- Extends: section 2.4.
- Where: as listed.
- Done when: done at the recorded state.
- Notes: none.

### V-3 Formatting applied
Status: `[x]` · Depends on: none · Blocks: none
- What: formatting is applied to every Rust file changed since the prior release (`36d9526a7f`).
- Why: CI checks format.
- Extends: section 2.4.
- Where: as listed.
- Done when: done.
- Notes: full format check before push.

### V-4 Regeneration
Status: `[x]` · Depends on: none · Blocks: none
- What: compiled units, unit identity, method provenance, unit index, support matrix and admission data, claim inventory, supported bounds, verification test table and Python API pages regenerated.
- Why: generated files are current.
- Extends: section 2.2.
- Where: as listed.
- Done when: done.
- Notes: none.

### V-5 Engineering lanes
Status: `[b]` · Depends on: none · Required for completion: BE-16 · Blocks: V-6, BE-17
- Integration: Keep running focused checks. Repeat the affected engineering lanes after BE-16 for the final checkpoint.
- What: at the routes' commit Rust engineering tests and doctests and the Python build and tests pass; the script tests run with the failures of W-15; the lanes rerun once after BR-5.
- Why: baseline.
- Extends: section 2.4.
- Where: as listed.
- Done when: green after the merge.
- Notes: BR-5 has landed. After the merge of the observation, conformal and provider branches the lanes ran once on the tip: Rust engineering 18,616 tests (3 failed, all fixed; the slow test of W-30 took 635 s), doctests all pass, script lane 1,339 tests (W-15, W-27), Python lane 10,640 tests (3 failed, all fixed).

### V-6 Lean build, trace regeneration, Aeneas extraction, then Kani
Status: `[ ]` · Depends on: S-1, V-5, M-7 · Required before assurance: BE-12b, BE-14 · Blocks: V-7, BE-17, M-8
- Integration: The first formal run can proceed. Repeat affected checks on the final production paths before BE-17.
- What: `lake build`, trace regeneration (S-2), Aeneas extraction (S-16), then Kani, one heavy job at a time.
- Why: first formal run on this branch.
- Extends: section 2.4.
- Where: as listed.
- Done when: all pass.
- Notes: Lean specifications (`f0603ac716`) have not been built.

### V-7 Verification-lane tests of the affected targets before any trace
Status: `[ ]` · Depends on: V-6, M-7 · Required before assurance: BE-17 · Blocks: AL-3, M-8
- What: run the `--ignored` verification tests of the affected targets before a trace.
- Why: the engineering lane skips verification tests.
- Extends: `scripts/test.sh verification --only PATTERN`.
- Where: as listed.
- Done when: the affected targets pass.
- Notes: no edits between trace and earn.

### V-8 Build target directory deleted
Status: `[x]` · Depends on: none · Blocks: none
- What: the build target directory is deleted.
- Why: disk.
- Extends: none.
- Where: none.
- Done when: done.
- Notes: none.

### V-9 Compile risk resolved
Status: `[x]` · Depends on: none · Blocks: none
- What: the workspace compiles on all targets. What was wrong: two facade re-exports and a visibility fix the Python layer needed (`0f08fcc912`) and one value moved in a test (`8d7d1fd9e9`).
- Why: record.
- Extends: none.
- Where: those commits.
- Done when: done.
- Notes: none.

### V-10 Stabilize the 3.2.0 engineering baseline

Status: `[x]` · Depends on: none · Blocks: V-11

- **Validated baseline.** Clean checkout of `54636c66f3` after updating 42 execution
  digests and consolidating four pins for the same contract source. Strict all-target
  Clippy, rustfmt, Python lint and typing, test registry, generated surfaces and
  compiled-path checks passed. Rust engineering passed 19,378 with 1,026 filtered out.
  Rust doctests passed 19 with two ignored. The native identity check and the standard
  Python environment passed (10,291 passed, 155 skipped).
- **Environment and follow-up.** The combined command selected Python 3.11 for the
  Python 3.12 script job. Running that job separately on the unchanged checkout gave
  1,382 selected tests, two expected skips and no errors or failures. Publication tests
  belong to the separate documentation job. Adding optional scientific and plotting
  dependencies exposed six metadata failures. The fixes in `c743044312` and `1b2259214b`
  passed all 40 affected checks without distribution metadata. This milestone covers
  that baseline and focused corrections. Later performance work and FA changes need
  their own checkpoint. No verification or measurement campaign ran.
- **Extends.** `scripts/test.sh engineering`, `scripts/gate_compiled_path.py`, and the test
  registry and generated support indexes they use.
- Progress: Regenerated the embedded admission and measurement tables for four missing declared-law capabilities from the compiled unit index. The added units are unsupported pending evidence. No verification or measurement was earned.
- Progress: Outcomes-only prediction now processes eligible worlds in bounded row blocks. Both streaming tests passed, including the original one-column peak reduction and bitwise comparisons for multiple outcomes, stochastic policies and a partial final block. Filtered, dynamic and stochastic worlds keep full evaluation order.
- Progress: Both mechanism discrepancy reference tests passed. Centered fits at response offsets through three million agree with the independent Wald and standard-error references at 1e-8, and exact fits still refuse degenerate covariance.
- Progress: Resolved Cargo graphs for Apple silicon and both Linux targets after adding direct rational arithmetic dependencies. Only the lockfile hash changed across the three compile-time registries. No new units required review. All 40 platform tests and 10 Nix policy tests passed.
- Progress: The clean engineering environment has no installed distribution metadata. Three plotting examples and their notebooks now report the loaded native version through antecedent.__version__. All six previously failing cases passed without package metadata.
- Progress: Regenerated seven additional notebooks with stale line wrapping or import order. The generator check and all 40 selected script and notebook checks passed without an installed distribution.

### V-11 Re-earn identity, fuzz and adversarial evidence

Status: `[ ]` · Depends on: V-10, M-7 · Required before assurance: BE-17 · Blocks: M-8

- **Current.** The identity and standing inventories resolve, and 327 facade identity tests
  passed in a focused run. A repeated transport declaration exposed a source identity defect.
  The rebuilt Python property passes, and a Rust regression exercises the same registration rule.
  The campaign includes direct cases for retained decisions and standalone native computations.
- **Remaining.** Re-run the checked identity cases and use `scripts/surfaces.py earn` for the
  owed fuzz and adversarial records on the stable commit. Use `scripts/producer_closure.py` to
  identify entries that still need direct producers. Regenerate surface standing from the
  earned records.
- **Producer code.** Four registered fuzz targets supply the previously missing inputs for
  twelve entry groups. Eleven new campaign cases cover joint measured observations, aggregate
  law-plan refresh, the shared component-posterior entry, three cyclic decision entries,
  provider-law reverification, provider-composition intervals, and composite, static and temporal
  recalculation. The observational-policy entry gains the missing fuzz producer. Compilation and
  campaign execution are pending. Producer registration does not earn an assurance record.
- **Scope.** Verification and measurement record runs belong to a later pass.

### 5.13 After the prior release locks (AL)

Evidence stays owed here until the prior release is fully earned and locked; then one carry is
made from its final earn commits. No earn is planned from this file.

### AL-1 Take the prior release's final release notes
Status: `[x]` · Depends on: BR-5 · Blocks: AL-2, M-8
- What: `docs/release-notes/v3.1.0.md` is the prior release's final text, taken whole at the final merge. Its supported block carries live markers there; this branch's generator refuses live markers in any notes but `v3.2.0.md`, so the block is frozen with `generate_support_matrix_docs.py --freeze 3.1.0`, which keeps the prior release's final block text.
- Why: release notes.
- Extends: that file.
- Where: as listed.
- Done when: it matches the prior release (done).
- Notes: none.

### AL-2 `release-claims` passes
Status: `[ ]` · Depends on: AL-1, W-18 · Blocks: M-8
- What: `docs/release-notes/v3.1.0.md` needs `release/release_snapshots/v3.1.0.toml`, which the final merge did not bring (the prior line writes it at its release); the generated cells block of `docs/release-notes/v3.2.0.md` is rendered again when the registry settles (done at the final merge); once the prior release has its snapshot a later merge brings it, or it is generated for that release; `release-claims` then passes.
- Why: release gate.
- Extends: `scripts/check_release_claims.py`.
- Where: as listed.
- Done when: the gate passes.
- Notes: after the final merge `release-claims` fails only for the missing `v3.1.0.toml`; every other generated-file check passes except `verification-coverage` (W-21).

### AL-3 One evidence carry from the prior release's final earn commits
Status: `[ ]` · Depends on: BR-5, W-5, W-8, BR-7, V-7, W-21, W-32, M-7 · Required before assurance: BE-17 · Blocks: AL-4, C-62, M-8
- What: verification records are carried as one span from the prior release's earn commits where code is unchanged; judgment carry is the default.
- Why: 3.2.0 evidence stays owed until 3.1.0 is fully earned and locked.
- Extends: `scripts/gate_carry.py` (unverified name) and the carry mechanics of ADR 0031.
- Where: as listed.
- Done when: `bash assurance/verification.sh status --check` is current.
- Notes: never a chain of carries.

### AL-4 Carry the fuzz, adversarial and formal records
Status: `[ ]` · Depends on: AL-3 · Required before assurance: BE-17 · Blocks: M-8
- What: carry where the code under them is unchanged; earn only for changed code.
- Why: D19.
- Extends: as AL-3.
- Where: as listed.
- Done when: records are current.
- Notes: none.

### AL-5 Coverage measurements for each new interval
Status: `[ ]` · Depends on: P-11, P-12, P-16, P-18 · Required before assurance: BE-17 · Blocks: M-8
- What: coverage measurements for each new interval; no scoped assessment, coherence check or budget stands in for one.
- Why: roadmap done 2 (predictive); step 8.
- Extends: `assurance/measurement/`.
- Where: as listed.
- Done when: each interval has a current record.
- Notes: earned on this branch after the freeze. The intervals owed a record include the five conformal variants, `structural.provider_composition_interval` (method `declared_law_quantile`, listed `estimator_grid_not_measured` in the coverage tables) and the conformalized quantile interval on a sample-only law.

### 5.14 Compiler correctness (CC)

The compiler correctness work starts at `31536753f9`. The items below record the remaining
acceptance work and the cases already exercised. Each test should use the existing compiled,
prepared, refresh, or replay entry point for the route it covers.

#### CC-1 Bind identification to the scientific target and its consumer

Status: [b] · Depends on: none · Blocks: CC-3, CC-5, CC-6, FC-2

- **Current.** Lowering checks the retained target and the sealed linear estimator's functional,
  factors, and premises. Tests cover population, intervention, outcome, and horizon mismatches.
- **Remaining.** Extend the checked handoff to the other consumers of retained products, including
  prepared rebind and replay. Use the existing target validator and typed refusals in
  `planner/lowered.rs` and `analysis/lowering/`.
- **Done when.** A valid product reaches each applicable estimator. A mismatch in population,
  regime or world, horizon, coordinates, factors, or obligations refuses before fitting. The
  result distinguishes bounded search, non-identification, a missing premise, and a quantity
  the requested estimator cannot evaluate.

#### CC-2 Admit evidence at each decision action-outcome port

Status: [b] · Depends on: none · Blocks: FC-8

- **Current.** Predictive labels supply no intervention authority, cross-world constraints
  require compatible coupling, and a withdrawn source's historical record still verifies.
- **Remaining.** Apply one admission predicate in `antecedent-design/src/law_demand.rs` to direct,
  composed, robust, and retained inputs. Compare the reading, intervention, population, outcome
  coordinates, and dependence. Exercise the explicit ignorability and positivity path with
  premises bound to those same coordinates and regimes.
- **Done when.** Fresh, composed, and retained cases agree, and the existing law-plan
  recalculation walk invalidates affected current decisions after withdrawal or supersession.
  Include the declared-law consumers added on the 3.2.0 feature branch.
- Progress: The Python preference regression now requires refusal for unbound action outcomes and retains the successful joint mean calculation. All 68 preference tests passed. Nine bridge audit tests passed, including mutations of the outcome literal, evidence and world.
- Progress: Split law-plan construction and propagation input checks while retaining checked score conversions. The bridge audit follows the extracted checks and rejects substitutions. All 26 compiled-path checks and 191 execution audit tests passed.

#### CC-3 Execute the resolved and sealed choices

Status: [b][p] · Depends on: CC-1 · Blocks: CC-6, CC-8, FC-4, BE-7

- **Current.** Fresh dispatch checks a sealed study binding. Validated fresh and prepared runs
  use the compiled plan, and continuation replay checks the retained choices before dispatch.
- **Remaining.** Audit every compiled route family in `analysis/execute/dispatch.rs` and
  `analysis/prepared/sealed/`. Bind the resolved identifier, estimator, inference, missing-data
  policy, validation, folds, and resampling rules. Record the runtime inputs and the deferrals
  the route permits.
- **Done when.** Each applicable route demonstrates default and explicit equivalence, fresh
  and prepared parity, and a mismatched plan refused before dispatch.
- Progress: Checked validator rebinding keeps unrelated execution fields sealed. Implicit and explicit defaults agree only for the resolved estimator. Added controls for mismatched strategies and stale resampling, and retained the artifact representation.

#### CC-4 Preserve executable expression semantics through lowering

Status: [b] · Depends on: none · Blocks: FC-3

- **Current.** `antecedent-expr/src/simplify.rs` preserves division checks and origin, product
  order, and nested binder scope. Generic and dense tests cover overflow, zero denominators,
  missing cells, zero weights, and scoped bindings.
- **Remaining.** Audit historical readers that reconstruct executable expressions. Where a
  recorded format requires the previous evaluator, confine its selection to historical
  verification and keep the original artifact bytes and canonical writers.
- **Done when.** Applicable evaluator paths agree on values and typed refusals, and historical
  verification continues to accept the original sealed artifacts.

#### CC-5 Account for every graph-posterior atom

Status: [b] · Depends on: CC-1 · Blocks: FC-7

- **Current.** Plan inspection combines duplicate sample weights by structure. The shared
  scalar mixer requires complete mass for a point result. The tabular route distinguishes
  bounded search from scientific refusal and execution failure.
- **Remaining.** Carry that accounting through the temporal, DBN, and remaining class and
  response executors in `analysis/execute/`. Retain each distinct structure's original weight
  and disposition, including deferred work, behind the existing plan and result interfaces.
- **Done when.** Regressions cover duplicates, partial identification, deferred binding, and
  bounded search. Only the declared policy renormalizes mass, and reports the mass used.
  Incomplete and envelope results withhold the aggregate point claim.
- Progress: Posterior accounting now admits every finite nonnegative binary64 weight. Reduced i128 ratios promote to exact big rationals on overflow. Eight focused mass tests passed including subnormal and exponent-boundary comparisons. Floating tolerances are unchanged. Formal replay remains separate.
- Progress: Checked dyadic addition and zero shortcuts against unbounded rational arithmetic in isolation, including operand reversal, cancellation and overflow. On 2,000 accounts of 128 equal weights the optimized path took 44–49 ms versus 64–81 ms for the earlier bounded carrier in three local trials. This is a microbenchmark only.

#### CC-6 Bind reuse to proof, fit, score, and physical inputs

Status: [b] · Depends on: CC-1, CC-3, and CC-7 · Blocks: CC-9, FC-6, BE-7

- **Current.** `analysis/prepared/lifecycle.rs` requotes refreshes, retains compatible proofs,
  and publishes the refreshed handle only after success. `analysis/prepared/base_reuse.rs`
  keeps existing cache entries when a fit or score computation is cancelled.
- **Remaining.** Audit fit and score dependencies for row and provider content, folds, weights,
  random streams, and source authority. Use the existing retention and recalculation stages.
- **Done when.** For each changed dependency, refresh matches a clean run and the test checks
  which operations executed. Cancellation and retry leave the previous result usable.

#### CC-7 Admit the executable physical alternative and report the quote

Status: [b] · Depends on: none · Blocks: CC-6, FC-9

- **Current.** `planner/plan.rs` admits after projection and encoded shape are known. Linear
  resident and streamed thresholds and the streamed cross-fit fold workspace have tests at
  their limits. The selected quote supplies the batch and pass bounds.
- **Remaining.** Exercise the other executable alternatives and nuisance configurations at
  both sides of their thresholds, including resident refusal with a viable streamed path.
  Verify independent compile and identification limits and compare quoted workspace, passes,
  and copies with execution facts in their existing record fields.
- **Done when.** Admission, the selected candidate, and the scan description agree for every
  implemented alternative. Tests verify quotes independently of observed execution facts.

#### CC-8 Enforce reproducibility at logical work boundaries

Status: [b] · Depends on: CC-3 · Blocks: FC-10

- **Current.** Results record the actual determinism policy. Bootstrap results agree bit for
  bit across worker counts and cancellation and retry, and linear streaming agrees across
  tested batch sizes.
- **Remaining.** Cover the fold, chain, draw, and replicate paths that use the RNG factory
  and indexed workers in `antecedent-core/src/execution/`. Check logical stream indices and
  fixed merge order against recorded replay and supported scheduling variations.
- **Done when.** All routes that promise determinism have bitwise regressions, and receipts
  identify the policy used.

#### CC-9 Derive retention, execution, and inspection reports from actual state

Status: [b][p] · Depends on: CC-6 · Blocks: FC-11

- **Current.** `analysis/contract/reasoning.rs` reads the retention layer for sharp RD. The
  guide and plan view describe materialized and deferred preparation. Tests exercise valid
  sharp-RD retention, invalid design, deferred preparation, and cheap inspection.
- **Remaining.** Complete the stage-by-stage refresh witness against the retained and
  recomputed states. Confirm the plan and the receipt agree on the stages invoked and their
  refusals, with no identification or fitting during cheap inspection.
- **Done when.** The accepted, refused, deferred, and refreshed cases report the work they
  actually retain or execute.

### 5.15 Formal compiler correctness (FC)

ADR 0022 makes the compiled scientific contract inspectable and repeatable. This work extends
the roadmap's formal checks on state and composition (S and F) to the transformations between
compiler layers. The goal is that every observable outcome of an admitted execution is allowed
by the resolved study. An incomplete answer or a typed refusal has meaning too. A successful
compile alone cannot justify a stronger claim. The scope of each theorem names the outcomes
it covers. Scientific verification still determines support (section 2.3).

FC-1 supplies the specification. FC-2, FC-4, FC-5, FC-9 and FC-6 connect the first static
linear route to it. FC-3, FC-7, FC-8, FC-10 and FC-11 extend coverage where applicable.
FC-12 starts with that route. Dependencies on CC below mean the named acceptance cases for
the route under proof. The other route families can proceed independently.

For each item register the proposition, trusted inputs, limitations and Rust counterparts in
`assurance/proof_records.toml` and `assurance/operation_records.toml`. Bind modeled items
separately from translated code. Follow S-3 and F-1–F-4 for separate specification,
implementation, bounded and finite replay evidence. Run `lake build` in `assurance/proofs`,
`python3 scripts/operation_records.py check` and the relevant production tests (W-1).
After commit earn each record with `python3 assurance/proofs.py run <id>` and check it with
`python3 assurance/proofs.py check` (AL-4). Keep minimized counterexamples (S-13, F-7).
No gate reads this worklist.

#### FC-1 Scientific semantics of the five compiler layers
Status: [b][a] · Depends on: none · Blocks: FC-2, FC-3, FC-4, FC-5, FC-7, FC-8, FC-9, FC-12, FA-1

- What: define the resolved static linear effect request, scientific problem, retained identification, statistical consumer, evidence decision and physical execution in Lean. Give each boundary a local relation and define permitted observations independently of the intermediate layers.
- Why: CC-1 and CC-3 need a common statement of which quantity and authority survive a successful lowering.
- Extends: ADR 0022, `LoweredProgram` in `crates/antecedent/src/planner/lowered.rs`, `analysis/lowering/static_effect.rs` and the identification order in `assurance/proofs/Antecedent/Standing.lean`.
- Where: new `assurance/proofs/Antecedent/Compiler/Semantics.lean` for the relations missing from the individual S and F specifications. Import it from `Antecedent.lean`.
- Done when: prove composition for arbitrary admitted chains in this fragment, exhibit an admitted example and reject changed targets, dropped factors, lost premises and stronger standing. Register `compiler.static_linear_semantics` as a specification proof. State what is assumed about identification, numerical execution and Rust.
- Production acceptance: follow the split in `identity.static_graph_and_law_identities`. Translate the finite claim decisions. Prove agreement on every enum variant. Exercise the arena, source digest, data table and retained product through `Study::compile` and the real consumer check. Run `bash scripts/test.sh dev -p antecedent --features development --lib -E 'test(planner::lowered::site_tests) | test(site_only_graph_identification_is_an_identified_linear_claim)'`. The unmodified handoff must pass and each nonempty combination of missing product, changed intervention and lost factors must refuse with `quantity_semantics_mismatch`.
- Scope: a supplied DAG, one table, a resolved method and a licensed nonparametric back-door functional. The observation ends at the physical call. The numerical fit, calculation of the identifying functional and completeness of the Rust admission checks remain outside this theorem. FC-2 covers consumer eligibility and the other entry points.
- Checked locally: both Lean packages build. The axiom audit passes for the 13 specification and fixture theorems and the three implementation theorems. `compiler.identified_claim` composes the translations of `compiled_linear::identification_claim` and `compiled_product::validate::states_identified_claim`. Re-extraction reproduces the four generated files. The development selection passes all 14 tests. The default release support gate refuses this cell pending scientific verification. Earn both formal receipts and the FA-5 handoff replay receipt from a clean commit before marking [x].

#### FC-2 Checked identification consumption
Status: [b][a] · Depends on: FC-1, CC-1, FA-1 · Required before assurance: FA-11 · Blocks: FC-4, FC-6, FC-12
- Final assurance also requires FA-11. Implementation may proceed independently.

- What: isolate the production decision that a sealed estimator consumes the retained product for the requested target. Check worlds, assembled obligations, functional, factors and premises, including estimator eligibility.
- Why: a matching target alone can admit a product missing a required factor (CC-1).
- Extends: `LoweredProgram::{validate_identification_target,require_consumed_identification}` and `antecedent-identify/src/compiled_product/product.rs`.
- Where: `analysis/lowering/mod.rs::install`, prepared rebind and replay. Follow F-2 for Charon/Aeneas extraction and F-4 for adapter replay.
- Done when: prove the pure Rust decision equivalent to the Lean rule in `compiler.identification_consumption`. Replay the positive case and each single-field mismatch before fit at all three boundaries. Distinguish search exhaustion, non-identification, missing premises and unsupported consumption. List unverified input construction.
- Progress: `consumption_decision` is proved equal to `identificationConsumption`, and the accepted case and each single-field mismatch replay before fit at install, prepared rebind, and replay. Search exhaustion, non-identification, missing premises, and unsupported consumption are separate verdicts. The records are `compiler.identification_consumption` and `compiler.identification_consumption_translation`. Fact construction is listed as unverified input construction. The receipts are unearned, so the mark stays short of [x].

#### FC-3 Executable expression simplification
Status: [b][a] · Depends on: FC-1, CC-4 · Blocks: FC-12 for expression routes

- What: give the identified-functional IR a failing evaluation semantics with scoped provider calls. Prove successful simplification preserves the result or typed error and origin.
- Why: reassociation, binder merging and ratio cancellation can change the first failure or hide a missing cell.
- Extends: `crates/antecedent-expr/src/simplify.rs` and its generic and dense evaluation tests.
- Where: model `apply_local_rules`, `rewrite_binder` and the child walk. Start with singleton products and empty binders. Record assumptions on arithmetic and providers.
- Done when: prove local and recursive preservation in `compiler.expression_simplification_preserves_evaluation`. Replay nested scopes, zero weights, overflow, zero denominators and missing cells. Reject a regrouping mutation. Keep historical evaluator selection confined to CC-4 replay.
- Regression coverage: empty sums and integrals evaluate their body directly in both evaluators. Lean proves preservation without an empty-support assumption on providers. The replay uses a provider that rejects empty support and quadrature queries and compares the wrapped and simplified expressions. All 114 expression library tests pass.
- Progress: `Antecedent.Compiler.Expression` builds. `local_preservation` and `recursive_preservation` hold in the model, and regrouping or merging binders changes the outcome. The expression crate replay passed, including nested scopes, a zero weight, overflow, a zero denominator, a missing cell, and the regrouping mutation. There is no historical evaluator selector in `antecedent-expr`; dense and generic evaluation are one semantics. The record `compiler.expression_simplification_preserves_evaluation` is registered. Its receipt is unearned, so the mark stays short of [x].

#### FC-4 Execution respects resolved choices
Status: [~] · Depends on: FC-1, FC-2, CC-3 · Blocks: FC-6, FC-10, FC-12, M-6

- What: classify each choice as frozen, supplied at execution or constrained by an explicit deferral. Prove dispatch consumes exactly the admitted choices.
- Why: a second default resolution can silently substitute another estimator or inference rule.
- Extends: `planner/binding.rs`, `StudyExecutionBinding`, `LoweringDepth` and the CC-3 route audit.
- Where: `analysis/execute/dispatch.rs::require_plan_for_study` and `analysis/prepared/sealed/`. Check per-atom choices when their deferred work becomes concrete.
- Done when: earn `compiler.execution_respects_sealed_choices`. Fresh, prepared and continuation cases agree for explicit and default choices. Mutate identifier, estimator, inference, missingness, validation, folds and resampling separately. Each forbidden substitution refuses before dispatch.
- Progress: The sealed-choice comparison runs on fresh dispatch and on every prepared click, including continuation. The source-row digest stays on the fresh binding, so a same-schema rebind still runs. The seven fresh substitutions passed once. The prepared, continuation, explicit-versus-default, and deferred-atom tests are written and have not been run: the facade compile was stopped. `compiler.execution_respects_sealed_choices` is registered and its receipt is earned. The tests have not passed, so the mark stays short of [b] and [x].
- Progress: The dispatch regression requires the specific linear method mismatch before execution begins. Isolated test-only consumption helpers from production discovery and retained their selectors. Focused refusal checks passed.

#### FC-5 Adequacy of identity for each consumer
Status: [ ] · Depends on: FC-1, W-2, FA-3 · Required before assurance: FA-10, FA-16, FA-7 · Blocks: FC-6, FC-12, M-6
- Final assurance also requires FA-10, FA-16. Implementation may proceed independently.

- What: record what equality of canonical representations permits each consumer to reuse. Prove the relevant semantic fields agree for target, identification, statistical program, fit, score, physical commitments and replay separately.
- Why: `identity.canonical_framing_injective` proves framing properties. CC-3 and CC-6 also need coverage of the fields selected by the writer.
- Extends: `assurance/identity/identity_sites.toml`, `Framing.lean`, S-10, W-9 and W-11.
- Where: pair writers in `planner/lowered.rs` with their consumers, including `with_physical_schedule` and the prepared caches. Work before hashing and state the digest assumption.
- Done when: register scoped `compiler.identity_*_adequate` proofs. Each omitted field is justified for that use. Test permitted schedule changes and mutations of every relevant dependency, including a writer dropping one field.

#### FC-6 Refresh refines a clean execution
Status: [ ] · Depends on: FC-2, FC-4, FC-5, FC-9, S-5, CC-6 · Required before assurance: FA-10, FA-15, FA-16 · Blocks: FC-11, FC-12, M-6
- Final assurance also requires FA-10, FA-15, FA-16. Implementation may proceed independently.

- What: validate proposed reuse for identification, design, fit, score, inference and authority against the dependencies of each stage.
- Why: individually valid cache entries can still describe different snapshots.
- Extends: `PreparedReuse.lean`, `Revalidation.lean`, S-11 and the existing recalculation walk.
- Where: `analysis/prepared/lifecycle.rs` and `base_reuse.rs`. Check the proposed schedule independently of the planner that selected it.
- Done when: `compiler.refresh_refines_clean_execution` proves equivalence under the route's numerical contract and atomic publication on success. Compare with clean runs after each CC-6 dependency change, check actual stage counts, cancel at each publication boundary and retry.

#### FC-7 Posterior mass and disposition
Status: [b][a] · Depends on: FC-1, CC-5 · Required before assurance: FA-11 · Blocks: FC-12 for posterior routes
- Final assurance also requires FA-11. Implementation may proceed independently.

- What: give every original atom a weight and disposition. Prove grouping duplicates preserves mass and only a declared policy permits renormalization.
- Why: a deferred, unidentified or exhausted atom silently omitted from the denominator can turn an envelope into a point claim.
- Extends: `analysis/lowering/graph_posterior.rs`, the shared scalar mixer and CC-5 execution cases.
- Where: model exact additive mass first. Replay tabular, temporal, DBN, class and response executors in `analysis/execute/` with the same cases.
- Done when: `compiler.posterior_mass_preserved` accounts for every atom, reports the mass used and excludes forbidden point claims. Dropping a duplicate or deferred atom fails replay. State floating-point limits separately.
- Progress: Exact rational mass accounts for every original atom. Grouping preserves that mass, and a smaller denominator exists only under the declared conditional policy. The five executor replays and the drop tests passed. Floating-point addition is stated separately and is not a hypothesis of the equality. A retained sample list is not always the original posterior in the same order, so flags are used only when the ensemble is that list. The record is registered. Its receipt is unearned, so the mark stays short of [x].

#### FC-8 Decision evidence at each port
Status: [b][a] · Depends on: FC-1, F-1–F-4, S-6, CC-2, FA-4 · Required before assurance: FA-11, FA-13, FA-14, FA-17 · Blocks: FC-12 for decision routes
- Final assurance also requires FA-11, FA-13, FA-14, FA-17. Implementation may proceed independently.

- What: prove admission for each action and outcome respects reading, regime, population, coordinates, coupling and bound ignorability and positivity premises.
- Why: predictive evidence cannot acquire intervention authority through composition or reload.
- Extends: `Composition.lean`, `ArtifactAuthority.lean`, S-15 and the translated composition kernel.
- Where: `crates/antecedent-design/src/law_demand.rs` and the direct, composed, robust and retained consumers in CC-2.
- Done when: earn `compiler.decision_inputs_admitted`. All input forms agree on matched and mismatched cases. Withdrawing evidence invalidates current use while historical verification still succeeds. F-7 mutations must be detected.
- Correction: a retained distribution artifact has no counterfactual meaning. Export of a counterfactual predictive law refuses, so the artifact is not a weaker port. A facet whose reading names the coupling is the same port as the declaration: it is admitted, and a different prior coupling is refused.
- Progress: One predicate admits an action outcome. The Lean module builds with kernel `decide`, not `native_decide`. Direct, composed, robust, and retained tests passed, including withdrawal of current use with historical replay. An observational law is refused as an interventional outcome, and standing stays at the input rank. The mutation campaign was not run. The record is registered and its receipt is unearned. The mark stays short of [x].

#### FC-9 Physical alternative and resource admission
Status: [ ] · Depends on: FC-1, CC-7 · Blocks: FC-6, FC-12, M-6

- What: verify a checker for the planner's candidate, including logical operator coverage, encoded width, checked workspace arithmetic, batches, copies and passes.
- Why: an admissible estimate for one design says nothing about a different executable schedule.
- Extends: `planner/plan.rs`, `analysis/lowering/mod.rs::install` and CC-7 quote tests.
- Where: begin with resident and streamed linear alternatives, including fold workspace. State the cost model separately from instrumentation.
- Done when: `compiler.physical_plan_admission` proves accepted schedules fit the model. Exercise overflow, both sides of each threshold and streamed fallback. Compare independent quotes and execution facts. Exclude planner optimality and unmodeled allocator costs.

#### FC-10 Deterministic work and continuation
Status: [ ] · Depends on: FC-4, CC-8 · Required before assurance: FA-15 · Blocks: FC-12 for deterministic guarantees, M-6
- Final assurance also requires FA-15. Implementation may proceed independently.

- What: prove logical stream assignment, exactly-once contribution, prescribed reduction order and checkpoint continuation independent of permitted worker schedules.
- Why: deterministic execution is part of the observable contract where promised.
- Extends: `OrderedCheckpoint.lean` and `execution.ordered_checkpoint_prefix`.
- Where: RNG factory and indexed workers under `crates/antecedent-core/src/execution/`, covering folds, chains, draws and replicates.
- Done when: `compiler.schedule_independence` proves the schedule property under explicit kernel assumptions. CC-8 bitwise checks pass across workers, supported batches and cancellation/retry. A worker-index seed or duplicate contribution fails.

#### FC-11 Faithful receipts and inspection
Status: [ ] · Depends on: FC-6, CC-9 · Required before assurance: FA-11, FA-14, FA-15, FA-16 · Blocks: FC-12 for reporting guarantees, M-6
- Final assurance also requires FA-11, FA-14, FA-15, FA-16. Implementation may proceed independently.

- What: define observable stage events and prove reports project the retained, recomputed, deferred and refused work. Cheap inspection must have no identify or fit event.
- Why: a report can be internally consistent yet describe work that never ran.
- Extends: S-3 trace discipline, `analysis/contract/reasoning.rs` and `planner/plan_view.rs`.
- Where: compare independent execution events with plan inspection, refresh witnesses and receipts. Include sharp RD and deferred preparation.
- Done when: earn `compiler.receipt_faithfulness`. Replay accepted, refused, deferred, cancelled and refreshed traces against production. A fabricated cache hit or wrong refusal stage fails.

#### FC-12 Route-level preservation and coverage inventory
Status: [ ] · Depends on: FC-1, FC-2, FC-4, FC-5, FC-6, FC-9, FA-2, FA-5, FA-6 and applicable FC-3, FC-7, FC-8, FC-10, FC-11 · Required before assurance: FA-7, FA-8, FA-9, FA-12, FA-13, FA-17, FA-18, BE-12b, BE-14 · Blocks: M-6
- Final assurance also requires FA-9, FA-12, FA-13, FA-17, FA-18. Implementation may proceed independently.

- What: compose the local results for a named executable route. Inventory pass inputs, outputs, permitted differences, deferrals, assumptions, production sites, records and mutation cases.
- Why: a collection of local results leaves gaps whenever the next pass consumes something different from the preceding pass's guarantee.
- Extends: `assurance/operation_records.toml`, the W-16 route inventory and identity-site coverage pattern. Derive coverage from existing records where possible (D16).
- Where: start with complete static linear effects in `assurance/proofs/Antecedent/Compiler/`. Check coverage against actual lowering and dispatch sites, separately from scientific support.
- Done when: `compiler.static_linear_preservation` composes admitted execution back to the study. List every assumed adapter and uncovered outcome. Removing a pass mapping or weakening a required check fails coverage or replay. Publish the exact route and evidence kinds, with numerical kernels, external providers and the Rust toolchain explicitly scoped.

### 5.16 Formal coverage and corrections (FA)

Roadmap 3.1 exit 6 requires an account of every applicable site. The 3.2 state and
composition exits require production replay with independent expectations. These follow-ups
qualify the earlier completion marks. FA-1 fixes the first compiler boundary before FC-2.
FA-2 and FA-3 cover the older inventories. FA-4, FA-5 and FA-6 can proceed independently.
Use the proof, operation, campaign and receipt mechanisms in sections 2.3 and 5.15.

#### FA-1 Connect the static linear proof to production admission
Status: [b][a] · Depends on: FC-1 local checks · Blocks: FC-2, BE-12a

- What: distinguish the source request, the licensed identification and the actual consumer. Specify which statuses can produce a complete linear call. Model both world obligations, the assembled contrast and missing target binding. Keep a refused call distinct from an unidentified result.
- Why: `Identifies` takes the licensed functional as given. `admits` constructs a model witness for restriction-based point outcomes too. The retained back-door route currently produces nonparametric identification. The translated claim classifier alone cannot establish reachability.
- Extends: `assurance/proofs/Antecedent/Compiler/Semantics.lean`, `analysis/compiled_linear.rs::retain_linear_gaussian` and CC-1. Causal validity of the supplied derivation stays in roadmap 3.3.
- Where: extend HandoffCases and `planner/lowered/site_tests.rs`. Compare the study and checked estimator requirements independently with the retained product. Include a nonempty adjustment set and a named premise.
- Done when: prove the admitted observation preserves product status and the supported claim under the route premises. Replay a valid adjusted fit and individual changes to assumption, factor, world, assembled support, target binding and method. Record the first refusing boundary or explicit deferral. A deliberately omitted requirement must fail even when both copies of the product agree. Earn the scoped records from a clean commit.
- Progress: Implemented in `f5ef53124a`. Both Lean packages built and the axiom audit passed for 13 model and three implementation theorems. All 17 handoff cases passed on the development facade. The extra nine use a common cause and the causal Markov premise. Missing world or assembled obligations fail target binding. Unbound, restricted, missing-premise, missing-factor and method cases fail admission even with agreeing copies. A successful adjusted fit runs through Study::execute. Clean receipts remain owed.
- Follow-up: Lean checks world coverage by permutation. The Rust guard compares the resolved inference selection with the statistical realization. The regenerated 21-case fixture accepts reordered obligations and refuses duplicate or foreign IDs and a changed inference realization. Both compiler Lean targets build and all 14 development tests pass. Production replay remains a separate check from the specification receipt.

#### FA-2 Account for site discovery and the strength of each check
Status: [b][a] · Depends on: none · Blocks: FC-12, FA-7, FA-8, FA-9

- What: reconcile scientific collection encodings with the identity inventory. Check claim construction, transformation and restoration separately against the standing inventory. Classify each site's evidence by property, scope and limitation. Check unit evidence retention through F-8.
- Why: the inventory checker resolves named items and tests. A valid test selector alone cannot show that the test exercises the stated property. At review 424 of 558 identity sites and 318 of 395 standing sites referenced only unit selectors. Some unit tests generate cases.
- Extends: `assurance/identity/site_inventory.py`, `identity_sites.toml`, `standing_sites.toml`, W-2, W-9 and the standing demand construction scan.
- Where: derive candidates from production items and compiler-derived declarations. Record reviewed exclusions. For unit-only rows inspect the generator, independent expectation and production entry point before choosing a disposition.
- Done when: adding an unregistered writer or restoration path, deleting a row or substituting an unrelated valid test fails the appropriate coverage check. Each site has a production proof, a stated bound, generated comparison or an explicit reason and follow-up. Report fixed examples separately. Preserve the distinction between reachability and proof.
- Progress: The discovery and binding tests pass. Standing construction is tracked separately. FA-7 covers the scientific equivalence review and FA-8 covers unresolved test reachability. Candidate matches and unchanged test bodies earn no proof credit.

#### FA-3 Close identity semantics before relying on identity equality
Status: [b][a] · Depends on: none · Blocks: FC-5, FA-9

- What: disposition the 125 nonempty collection concern notes at review, including resolved and deliberate choices. Specify order, duplicate handling and relevant fields for each use. Prioritize false equivalence over avoidable cache misses.
- Why: `Identity.lean` proves permutation equivalence including multiplicity. Set semantics require deduplication or duplicate rejection. The framing proof covers ordered, set and multiset encodings and leaves field selection to the writer. The static graph proof covers DAG and ADMG encodings within its stated bound.
- Extends: `assurance/identity/identity_sites.toml`, `identity.static_graph_and_law_identities`, W-3 and S-10.
- Where: cover static posterior atom, transport selection, CPDAG and PAG wires, plus the corresponding decoded forms. Reuse label permutation and native constructor tests. Review compatibility before changing released bytes.
- Done when: for each affected family compare equivalent orderings and single meaningful changes against an independent canonical value before hashing. Exercise duplicates and decode/re-encode. Demonstrate a dropped field and incorrect sorting are detected. Document migrations or justified representation dependence. FC-5 then proves adequacy for named consumers.
- Progress: Reviewed all 125 original notes. Decisions and input restrictions remain beside the collections. See `assurance/identity/README.md` for changes that require reconstruction. Regressions include a concrete numeric frame collision, misaligned kernel coordinates, isolated selection nodes, role delimiters and temporal chain order. A resolved note is not a proof of adequacy. FA-7 still requires independent canonical comparisons where the current evidence only compares digests.

#### FA-4 Connect composition declarations, admission and execution
Status: [b][a] · Depends on: F-1–F-4 · Blocks: FC-8, FA-13, BE-12a

- What: prove the relation between `admits` on declarations and `admitsBool` on projected facts. Cover both interval groups and model a checked sequence that stops at refusal or a terminal result.
- Why: `Composition.lean::run` applies every step. Its monotonicity theorem holds even for inadmissible sequences. The Rust generator predicts failures but takes the premise lists and output effects from production specifications.
- Extends: `assurance/proofs/Antecedent/Composition.lean`, `AntecedentRust/Admission.lean`, `crates/antecedent-stats/examples/composition_acceptance.rs` and F-6–F-8.
- Where: generate expected reachable prefixes, refusal premises and supplies, reading, regime, obligations and standing from the independent rule. Compare `admit_group`, the default entry and actual output declarations where a law continues.
- Done when: prove preservation for admitted sequences and impossibility of continuing through terminal results. Compare every group pair and exactly the independently reachable triples. Removing a premise or changing an effect fails even after regenerating the production table. Keep minimized cases under F-7.

- Progress: both Lean builds and axiom audits pass (17 model and four translated theorems). The replay passes over 126 declarations and 14 groups. Six post-generation faults exercise the independent comparison. The model tracks obligation history and the replay compares membership after normalization. Method-specific output facts remain an adapter assumption. Refresh receipts under FA-5.

#### FA-5 Bind replay evidence to what actually ran
Status: [b][a] · Depends on: S-3, S-7 · Blocks: FC-12, FA-15, FA-18

- What: reconcile the ledger replay receipt, area campaign cases, composition replay and compiler fixtures. Give each finite comparison an independently checkable source, fixture, runner, selection and bound.
- Why: `assurance/proofs.py::_replay_phase` runs the ledger target only. The FC-1 fixture theorem checks file contents. Neither establishes execution of the other Rust tests.
- Extends: `assurance/formal_receipts.py`, `AreaTraces.lean`, `analysis/prepared/tests/trace_replay.rs`, S-8–S-13 and the adversarial campaign. Reuse current campaign evidence where it already binds these inputs.
- Where: check regeneration and scope enumeration, record executed test names and counts, and bind adapter changes. Include the development feature required by the facade routes.
- Done when: stale traces, a removed prefix, wrong target, zero matching tests, a skipped runner and a changed adapter each fail or invalidate the relevant evidence. A valid model proof alone leaves replay owed. Exercise these cases in the script tests.
- Progress: Four generators reproduce their fixtures. Production replay passed for the ledger, prepared state, composition and compiler. Composition checked 196 pairs, 644 reachable triples and 30,528 carried declarations. The runner binds the executed selection and counts separately for each replay. Receipt tests and campaign declaration checks pass. Clean receipts remain owed.

#### FA-6 Reconcile retained loader checks with actual bindings
Status: [b][a] · Depends on: none · Blocks: W-11 revalidation, FC-12, FA-16

- What: reopen W-11 acceptance for the four scan findings. Trace the independently supplied expectation to its comparison before deciding whether an API change is needed.
- Why: `compiled_study::open_expecting` delegates to `open_expecting_with_source` which binds the invariant. `declared_law::load_distribution` takes a DistributionIdentity. Both predictive assessment scope adapters depend on a parent artifact. A name match cannot settle binding or authority.
- Extends: `scripts/check_retained_artifact_loaders.py`, its negative tests, S-6, S-9 and F-9.
- Where: check the invariant versus container digest, the distribution loader and the IO and facade `bind_scope_record` paths. Add expecting forms wherever the caller lacks an independent binding.
- Done when: correct expectations succeed and swapped artifacts, wrong facets and wrong parents refuse. A delegation that drops the retained argument fails the scan or a production mutation test. The loader gate passes with no blanket exceptions. Check historical replay separately from current use.
- Progress: The loader scan and its six tests pass. Compiled study opening checks the invariant before validation. Distribution and both scope entry points now offer retained-byte forms before their semantic checks. The facade tests reject a different artifact, a changed distribution snapshot and a correctly retained record belonging to another parent. A historical assessment remains unbound until a matching scope is supplied.

#### FA-7 Check the equivalence relation at each scientific identity encoding
Status: [x] · Depends on: FA-2 · Blocks: FC-5, FC-12, FA-9, FA-10

- What: identify the declarations whose order, multiplicity, role or graph labelling defines scientific equality. For each family state what may vary without changing meaning and which changes must distinguish two inputs.
- Why: `Identity.lean` proves permutation equivalence including multiplicity and separation of adjacent roles. `Framing.lean` also proves ordered, set and multiset laws. Neither chooses the relevant fields for a particular encoder. Counting callers of a writer or decoder cannot measure this gap.
- Extends: W-2, W-3, W-9, FA-3 and `identity.static_graph_and_law_identities`. Share a check for adapters that delegate unchanged. Include a decoded form if it reconstructs the canonical value.
- Where: use the transport, exact-law and labelled-graph checks in `assurance/adversarial/tests` as examples. Compare the production wire with an independent representation of the scientific object, including paired coordinates and distinct roles.
- Done when: each applicable family has both directions checked within its recorded scope. Exercise an irrelevant permutation, a relevant change, moving an element across roles and the applicable duplicate rule. For ordered inputs swap unequal elements. A dropped field or sorting a key apart from its value fails. Report assumptions about valid inputs and hash collisions separately.
- Closed at `6977435e82`. The 882 identity sites resolve with no open discovery candidates. The [bounded review](assurance/identity/fixed_assertion_review.md) records the permitted variations, distinguishing edits and admission limits for the fixed examples. The earlier profile debt below is resolved. The four finite enumerations distinguish all pairs within their specified keys. Other examples only justify their recorded bounds. Valid construction and collision resistance remain separate assumptions.
- Completed checks include Lean proofs of whole-pair membership, key reassignment, labelled edge reindexing, unordered endpoint equality and edge-role separation. The Rust prior test enumerates 820 keyed inputs and 40 positional inputs. The campaign caught independent sorting of masses. Decoded graph tests pass after correcting endpoint bounds, and the selection graph test checks six dense orders. Graph legality and collision freedom remain separate assumptions.
- The shared comparator passed 61 core and 393 contract tests. A self-comparison mutant failed. Constrained fixtures require separately admitted changes. The retention test now varies the selection diagram through the shared study configuration.
- The 85 selection cases now pass with both the field writer and retention key entered. Finite SCM role multisets passed their bounded comparison. Four bridge tests now call the public compiler wrappers. The transported-law test distinguishes all 12 ordered pairs of retained rows with weights one and three, plus the unweighted case.
- All 331 facade `site_` tests passed under development features. Six helper tests passed, including rejection of a fixture with no admitted unequal swap. Fixed-size inputs preserve arity. Larger ordered fixtures exercise all unequal swaps, while constrained sets use separately admitted distinguishing inputs.
- IO passed 36 site tests and 131 identity-filtered tests in development mode, including 720 reorderings of a six-edge graph, 12 slope association cases and coordinated factual and world changes. All seven earlier artifact refusals passed with the development gate. The inverse-outcome test passed for paired rows, action costs, interval bounds and constraint roles.
- Three ResultLaw checks passed for paired mixture weights, factor multiplicity and table and draw coordinates. Summing a sorted copy fixes the permutation-dependent normalizer. Historical rebuilds can change rounded weights, digests and tolerance-boundary admission. Sampling still follows component order.
- Both simulation tests passed, including 170 temporal targets keyed by variant and ordered intervention–pulse pairs. The design checks passed for five role and assignment fixtures and 121 sequences compared by variable membership. These are bounded encoder checks. Execution can reject conflicting schedules.
- Inverse reports retain verbatim forward assumptions as provenance. All 15 sequences through length three over two declarations distinguished order and repetition while preserving feasibility.
- Transport reports and trial replay now use one encoder. All eight edge-role combinations distinguish directed, bidirected and confounded lists. All 17 trial tests passed, including a directed-only v1 wire and rejection of moving an edge between latent roles. Rebuild historical latent reports from source for v2 because the old digest cannot distinguish those roles.
- The original panel fit key collided on 1.0 and the next finite value. Explicit spatial prior means now use v4 with unmodified bits. Rebuild those keys from the declared fit policy. Other policies retain v3. The 35-case comparison and 21 other panel family tests passed, with one ignored.
- Three panel experiment tests passed. Aligned updates preserve v1 bytes. The public helper now frames every value of misaligned columns in a separate domain so zip truncation cannot hide a changed tail. Artifact admission still requires aligned columns.
- All 300 candidates across 187 files are accounted for. The first eight led to four delegated bindings and three shared encoders. Exact file and item comparison against `b05bc66881` matches the remaining 31 canonical forms and 261 collections to 292 new checked sites. The inventory resolves 882 identity sites with 28 reviewed exclusions and no open candidates.
- The checks compare production encoders with separately varied keys, associations and membership. Examples include intervention and pulse pairs, callback and provider evidence, sample roles, counted bridge arms, keyed edge evidence, covariance axes, discovery masks, trial paths and law citations. The machine-readable records give each bound, constructor or direct writer, and any admission or replay limits. Digest collision resistance remains an assumption.
- `Assignment::from_pairs` now matches incremental last-value assignment on all 1,365 sequences through length five over two variables and two values. Recompute duplicate-bearing inputs from the original declarations. Unique assignments keep their order and content.
- Decision scenario v2 binds typed atom values, boundaries and complete probability vectors. Rebuild v1 scenario IDs from the original law. Typed transport and composition now share the full invariance order including assumption ID. Re-derive reverse-tied v2 receipts. The previously sorted v2 golden is unchanged.
- Table and catalog declarations, prior signal compilation and capacity spill options preserve OS path bytes. UTF-8 framing is unchanged. Rebuild non-UTF-8 identities from original paths. A pre-scan file key cannot establish content equality after a same-stamp replacement. The executed scan distinguishes that replacement.
- Released population v1 can alias different labels. Historical replay accepts the released digest while current consumption compares the supplied diagram. A real replay rejects changed caller labels. Adaptive v1 replay also rejects a resealed empty claim even where its digest agrees with absence.
- Merged 35 signed binary64 commits through `cd6e70fe4e`. Fixed shared mediation range iteration and constant-arm scatter. The single-outlier scale check accepts a finite pooled standard deviation even when an intermediate square overflows. Truly unrepresentable scale remains refused. Seven development suites passed 2,900 tests with 40 ignored before lint cleanup.
- All 124 focused facade tests passed after the path changes. The shared stack fixture also passed 37 engineering checks. The core and kernel cleanup passed 615 tests and strict Clippy. Final workspace lint, binding checks and receipt refresh are in progress.
- Preserved exact scale, quantile and Monte Carlo comparisons, removed temporary allocation from role framing and split long mixture checks. Refreshed the contract, design and statistics evidence bindings. Workspace rerun pending.
- Replaced the bootstrap reason-string check with a two-horizon coefficient and mean split. Reviewed calibration, covariance and prediction helpers and retained exact binary64 regression values. Refreshed affected bindings.
- Separated planner fixture setup from replay assertions. Kept the shared unit-scale stack fixture, added a check that a refused fingerprint collision retains its first owner and refreshed facade evidence bindings.
- Removed an identity mapping at the declared-law Python boundary and retained the exported `into_closed_form_composition` name explicitly on the borrowing method.
- Closure review after the 292-site pass. The static audit labels 21 new sites as fixed assertions only. This includes bounded enumerations such as cache counts and 32 operator variants. Compare the tested keys against both directions of each family rule, especially direct graph relabelling, tied declarations, covariance axes and rejected duplicates. Extend missing controls or narrow the stated bound with a reason. Keep admission separate from writer coverage.
- The earlier 590 identity IDs were filtered to the 142 whose Rust selectors were only fixed assertions. Those checks now compare the production writer with an independent key: irrelevant reorderings agree, meaningful changes and role swaps differ, and a dropped field or a key sorted apart from its value fails. Design fixed inspected-pair order, framed delimiter-bearing links, and refused an evidence id containing '+'. `prior_signal::combine` keeps the source order it receives; the public adapter sorts before calling it. Hash collision resistance stays an assumption. Selector profiles for this pass are still owed.

#### FA-8 Verify the property behind each site selector
Status: [x] · Depends on: FA-2 · Blocks: FC-12, FA-9, FA-11

- What: resolve unconfirmed paths between the production item and its test. Review each fixed example for missing distinctions, then add a generated comparison, scoped exhaustive check or proof where feasible.
- Why: a pinned selector detects changes. It cannot establish that the expected answer is independent or that the test reaches the registered code.
- Extends: FA-2 site bindings, FA-7 additions, W-3 and S-10. Prioritize consumers that authorize reuse, release a claim or restore evidence.
- Where: for each row in the two inventories identify the constructor, varied inputs, independent expected value and asserted observation. Bind shared helpers as well as direct tests.
- Done when: each applicable row has a demonstrated route, documented bound and property-specific negative control or an explicit reviewed limitation. Report remaining fixed examples separately. Replacing the comparator with a self-comparison must fail the negative control.
- Closed at `6977435e82`. Both inventories resolve, including 364 standing sites. All 84 additional links have matching execution profiles. The 24 identity and 126 standing sites flagged by the unit-test scanner are reviewed examples and bounded comparisons. The [per-site review](assurance/identity/fixed_assertion_review.md) distinguishes those scopes. Eighteen inventory, execution and registry tests passed. Both production checks detected the weighted-slot mutation. The self-comparison control still fails when the comparator compares its input with itself.
- The final receipt run renewed `identity.static_graph_and_law_identities`, `claim_standing.never_raised` and `acceptance.retained_expected_identity`. All 13 records selected for this review are current. Ten other records remain owed across artifact acceptance and authority, ledger, composition, compiler and state. No credit for those records is implied by FA-7 or FA-8.
- The exact-test diagnostic uses the existing Cargo target and coverage tools. Four diagnostic controls and 27 trace receipt tests pass. Profiles confirmed the prior, posterior, horizon and temporal support checks. Misdirected selectors surfaced in discovery, recovery and standing. Review the remaining misses and distinguish helper-only checks from producer checks before refreshing bindings.
- Completed checks include the 128-case claim acceptance table, a detected dropped binding predicate and the response label table. Normalization now checks graph sample shape and preserves marginals. Planner, projection and lowering changes address scale-dependent identification. Remaining work includes checking other mass consumers, replaying affected selectors, reviewing fixed examples and refreshing formal receipts.
- The branch DCO audit found 177 missing sign-offs through `b5c0dc3702`, including 39 commits in this effort. The author certified all 177 for retrospective sign-off using the repository’s remediation procedure. The local commit-message hook is enabled.
- The signed follow-up passed the branch DCO check. Exact profiles confirmed all four bridge compilers, the transported-law compiler, two same-named question tests in separate modules, posterior projection and lowering, skipped-mass reporting and graph imputation. The diagnostic now keeps a stable executable during each batch and verifies the selected test source even when module names disambiguate a selector.
- Direct profiles now confirm the provider sample declaration and execution, compiled transport, failed wire serialization, result-level calibration and identification, bound study context, planner, front-door response, curve refutation, derivative mixture and estimable case filter. The derivative comparison covers all 25 support pairs. A truncated graph flag array now yields fully incomplete mass with no full-scope claim. Its three-scale test passed for both capped and uncapped samples.
- The world-point test now calls the parent-premises encoder for all 15 sequences of up to three obligations drawn from two IDs. Execution confirmed both registered identity items and both standing items. Bayesian response support and the retained measurement bridge tests passed. The bridge compares independently computed values and rejects swapped expectations and coordinates.
- The original 14 standing candidates have been reviewed. Exact profiles confirmed the retained measurement bridge and Bayesian posterior mixer. That Bayesian fixture covers full identified mass only. The wider standing inventory still contains helper-only selectors and fixed examples to review.
- The compiler emitted deprecation warnings for five bridge and transported-law wrappers. The inventory now binds the current `compile` and `compile_transported_law` methods directly. All five tests passed again through those methods. Their earlier wrapper hits are superseded.
- The selector binding now includes the shared collection comparator used by the crate adapters. A regression changes the comparator to self-comparison and checks for drift. Fixed bit-pair and distinctness checks retain fixed-example scope. All ten inventory tests passed with refreshed bindings.
- Posterior standing now compares probability shares against tolerances. Five end-to-end checks passed at ordinary and tiny weight scales for ADMG and class effects and responses and cross-world mediation. Category and DBN gates also passed at large scales. Other consumers share these gates but lack individual scale tests. Atom weights and some diagnostics retain raw values.
- GraphPosterior admission now refuses overflow of the total even when all weights are finite. A constructor regression passed for overflow, a finite near-maximum sum and a tiny positive sum.
- The 25-test diagnostic rerun passed. Exact profiles exposed a deprecated bridge function and two deprecated claim wrappers. After rebinding, the bridge test entered the compiler and three decision tests entered the scenario or CPDAG preparation functions. The repair multiset comparison exercises shared candidate encoding. The study planning integration test separately enters the planner.
- The pinned tools earned 17 receipts at `d9361506b7`, including scientific associations, and all 28 records were current against that source. All ten inventory tests passed. These checks do not close the remaining property and selector reviews.
- The 292 new sites have 272 distinct Rust selectors. Exact profiles before lint cleanup observed all 292 production items across 314 test-to-site links. Of those links, 313 entered the item directly. The non-UTF-8 path control enters the shared writer, and three real-file tests enter the table encoder. Rerun changed bindings after cleanup. The earlier identity and standing inventory still needs separate property review.
- Review queue for the earlier 590 identity and 364 standing sites. The static audit found only fixed assertions among the Rust selectors for 142 and 156 rows respectively. It flagged at least one unconfirmed adapter path on 289 and 168 rows. These sets overlap and include previously profiled checks. Reconcile matching profiles before counting misses. For each remaining producer or consumer, trace the actual call, bind helpers, exercise a property-specific fault and record the bound or reviewed limitation. Report fixed-only rows separately. Recheck mass scaling through the remaining consumers before closing.
- The 142 identity and 156 standing fixed-assertion rows now have a reviewed check. Standing covers establish, retain, reduce, and refuse, including non-finite mass, coordinates, and intervals, and composition that must not raise calibration, trust, or support. One identity row and 62 standing rows were judged already sufficient. Production fixes include weaker duplicate support, refused non-finite identified mass, and a family certificate that stays unmarked. The per-point support label is a private step of `support_report`, not a second site. Evidence pins were refreshed after those reviews. Exact selector profiles for this pass are still owed, so this does not close the item.
- FA-8 review of envelope standing. Only positive finite case weights contribute to standing and truncated mass. Invalid weights and overflowing totals have distinct diagnostics. All 16 envelope checks passed, including signed zero, non-finite weights, a finite overflowing pair and a mixed truncated sample. The original cases remain available for inspection.
- FA-7 and FA-8 bundle review. Sealing rejects conflicting node and reference identities that the wire cannot preserve. Loading and replay now expose identical inspected pairs for reordered and repeated current declarations and preserve the older order-sensitive seal. All 447 design library tests passed with development enabled. Default admission still refuses the flagged composition_bundle_v1 adversarial surface. This check earns no release standing.
- FA-8 ledger review. Kept index lookup, loss classification and mutation private. Revalidation now has test coverage through logged operations, including the cause retained after supersession and the operation recorded after replacement. The first exact run missed ledger_effects. The replacement check now compares pending and recorded graph effects. Exact profiles of the three selectors entered all seven registered items.
- FA-8 bridge review. Restored private receipt creation. The regression now checks the receipts returned by actual derivations with and without a propagated variance. The positive case declares independent validation trials and supplies a standard error. The exact profile entered all four registered bridge items.
- FA-7 design review. Removed the public synthetic ranking fixture and restored private EVSI assembly, transport receipt finalization and synthesis internals. Bound the five direct unit checks alongside the public integration selectors. The EVSI check now pairs each candidate with a result and holds the prior action fixed across permutations. All 49 EVSI and 57 transport tests passed with development enabled.
- FA-7 and FA-8 facade review. Restored private support classification and study binding. The registered checks reuse existing in-crate fixtures, test the mapping of masked rows to original source indices, and compile cohort inputs through Study. The nine preference integration tests, two facade integration checks and two direct unit checks passed. Exact profiles confirmed the ledger, classifier and both cohort digests.
- FA-7 and FA-8 follow-up. Split direct signal and preference encoding checks from the artifact and certified-route scenarios. Kept the original scenarios registered. Marked returned identity and standing values for use and refreshed only reviewed contract and design bindings with observed execution. Strict Clippy passed for the selected suites.
- FA-7 and FA-8 review. Restored private provider operation entry and internal CPDAG preparation. Registered direct checks beside the compiled scenarios. Replaced an always-true action count comparison with the expected instrument action for the actual treatment and outcome. Both composition standing tests and strict Clippy for the selected suites passed. Each of the 41 bindings changed in this review has an exact test profile entering the item at the pinned digest. This establishes execution only.
- FA-8 selector retarget. Training identity, refusal, intent effects, retained claims, measured slots, bridge intervals, and graphless classification now name the crate-local tests that call those items. Exact profiles entered all seven. The retained-claim test also entered host projection. Evidence pins were refreshed for the 87 drifted sites. This does not close the item.
- FA-8 assignment profiles. Of 403 links from the fixed-assertion selectors, 397 entered the registered item. The obligation record now uses the test that calls `ObligationRecord::is_unresolved`, and external signal preparation uses the test that calls `ExternalSignal::prepare`. Both entered. `publish_interval`, `library_transported_standing`, and `front_door_response` now keep only selectors whose tests enter those functions. `with_support_premise` keeps the node test, which entered it. This does not close the item.
- FA-7 and FA-8 account for the 142 identity and 156 standing rows. Identity: 138 strengthened and 4 defects fixed, including training identity, whose selector now enters the writer. Standing: 117 strengthened, 27 already sufficient, and 12 defects fixed. The four rows that had been left on a facade test now enter `refused_on_handle`, `intent_effects`, `bind_retained_claim`, and `construct_bridged_claim_interval`. Hash collision resistance and the inputs each constructor admits stay assumptions.
- FA-8 validation exposed two parallel rollback tests sharing the same temporary directory. Gave the free-target spill case its own directory so the write test cannot remove its fixtures.
- FA-8 review. Reused the contract partition validator before deriving claim kind and identification standing. Added out-of-range mass and graphless support controls. Exact tests entered all five changed I/O sites and all 16 sites with stale evidence after lint cleanup. Static source checks remain separate from execution evidence.
- FA-7 review. Restored the original label before swapping two CPDAG variable positions so an order-insensitive variable encoder would fail independently of relabelling. The exact test entered both the variable writer and the complete skeleton identity.
- FA-7 and FA-8 review. Bound design and integration law adapters and direct calls to the shared comparator. The mutation test detects a self-comparison in either path. Transport receipt checks now vary diagram membership directly and swap diagrams with assumptions. All 74 links from 54 selectors entered their items and all 16 inventory and execution tests passed.
- FA-7 and FA-8 review. Checked the ranking provenance chain against source digest reordering, repetition and deletion. The exact test entered the writer. See [the review](assurance/identity/fixed_assertion_review.md) for the 298 earlier rows and 23 additional sites. Across the inventories 29 identity and 144 standing sites still have only fixed assertions among unit selectors, including finite enumerations. Execution and mathematical scope are separate.
- FA-8 review. Retargeted the weighted-slot mutant after the mass guard moved ahead of the status match. It still removes only the weighted disjunct and must be caught by the same two standing checks.
- FA-7 and FA-8 receipts. Six records earned at 427df9a91d, including the bounded graph checks and the scientific association proofs. Seven records still require extraction after correcting the design library dependency on test-only code.
- FA-7 and FA-8 build correction. The design library exposed a fixture adapter that imports a test-only core module, breaking default builds and LinearClaim extraction. Unit and integration tests now compile the same private source. The default library build and strict development Clippy passed. Exact profiles confirmed 64 links from 45 selectors before updating 43 bindings.
- FA-7 and FA-8 receipts. Eight records earned at 6e2ddd225c after normal compilation was repaired. All seven Aeneas checks and nine bounded harnesses passed. Both standing properties passed on production and detected the weighted-slot mutant. Further selector edits require refreshing the inventory-dependent records.
- FA-8 test discovery. Regenerated the facade and estimate suites and maps. All 4,835 existing registry IDs remain, with 19 target changes and 895 further map references refreshed. Added the conformal interval target, 61 Rust test sources and the execution diagnostic to reach 4,898 entries. The registry check, layout check and development build of the affected targets passed in an isolated snapshot.
- FA-7 and FA-8 controls. The chain test checks all unequal stage swaps and missing sources or factors under a fixed declaration, then recompiles reversed source and factor orders. Transport now checks every support status with the corresponding premise absent and present. Both exact tests passed and entered all four registered sites. Rustfmt also normalized a wrapped verification call.
- FA-7 and FA-8 reconciliation. Linked 84 additional checks across 21 identity and 59 standing sites. Exact profiles confirm entry for every added link at its updated digest. This supersedes the earlier scanner counts. Of the original 142 identity and 156 standing rows, 3 and 125 respectively still have only fixed assertions in the unit selector scan. The inventory totals are 24 and 126. The [scope report](assurance/identity/fixed_assertion_review.md) separates exhaustive comparisons from examples.

#### FA-9 Formal limitation inventory and enforcement
Status: [x] · Depends on: FA-2, FA-3, FA-7, FA-8 · Blocks: FA-10–18, FC-12

- What: reconcile proof scope, trust, limitations, operation evidence, site bindings, collection concerns, exclusions, replay bounds and the complete fixed assertion review. Track each property against its source and evidence.
- Why: a resolved selector or executed adapter cannot establish its property's full domain.
- Extends: FA-2 discovery, FA-5 receipts and FC-12 coverage. Keep the FA-7 and FA-8 closure baselines.
- Where: extend Assurance inventory and proof checks with structured dispositions and a machine-readable report. No check parses this worklist.
- Done when: each obligation is resolved with evidence, explicitly bounded, assigned to open work, externally assumed or justified inapplicable. Reject missing, stale, misclassified and orphaned rows, including assignments to closed work. Show future work separately and check unrelated receipt stability.
- Progress: Inventory reconciliation and enforcement passed. Assigned obligations stay open under their named workstreams.
- Reconciled 99 historical non-site notes to 155 production bodies, including split file descriptions, the renamed draw-column check and the order-preserving simplifier. All 186 exclusion and candidate references resolve. Body changes, moved or test-only targets and empty groups fail targeted controls. Unrelated functions do not alter the item binding.
- The native scan found that parse_claim discarded program identity. A failing Python comparison reproduced missed invalidation on removal. FA-11 tracks the decoder correction.
- Extended source discovery to native Python Rust adapters. Reviewed source claim restoration and excluded an unrelated measurement ParentSpec. Discovery, profiles and review checks now exclude standalone Rust test modules consistently. Twelve focused checks passed.
- Reject test-only review targets and bind query identity review to the production writer. The wrapper regression fixture passes.
- Earned and checked all 24 selected receipts at 0bf188a03a, including four production replays, Lean axiom audits, reproducible translations and eleven bounded harnesses. Subsequent compiler and kernel edits require a fresh input comparison. These passes do not certify new inputs.
- The relay theorem and bounded graph harnesses do not consume execution profiles. Removed the generated execution snapshot from their proof inputs while keeping scientific annotations, candidate reviews, source bindings and full inventory checks. Only the proof checkpoint changed. Re-earn both definitions before claiming currency.
- Replayed the preference decision target after its predictive-chain assertion became a refusal. Both clean and development traces removed the obsolete selector and agreed on the pass set. Regenerated the 1,744-test verification inventory and unit index, including four discovered propagation law units. All 3,946 units reconciled at capture. Freshness remains a separate check against later source changes.
- Added site_links.py --refresh to replay only changed targets, with full replay on attribution tool changes. All eight execution controls passed and a clean refresh reproduced the committed snapshot byte for byte. Additional test discovery is independent of refresh.
- The full inventory gate now reconciles 3,864 obligations across 11 source classes against grouped review digests. Source changes, stale references and closed assignments fail validation. The clean inventory passed. Assignment indicates further review and never proves correctness. The proof execution recipe is unchanged.
- Migrated 882 identity and 364 standing entries to scientific annotations only. Exact execution linked 866 identity and 341 standing locations, leaving 39 without runtime hits. Source visitors and direct model bindings are separate. Reproduced the links against the committed compiler and validated all 50 target fingerprints.
- Declared runtime reads from the conformance, migration and compiler engineering tests for dependency fingerprinting. All 53 fingerprint and exact execution regression tests passed.
- Exact LLVM profiles can now discover production entry directly from Rust tests without any site-to-test registry. The reverse lookup checks the named test and item signatures. Execution alone grants no assertion or verification credit.
- ADR 0029 now separates scientific review from operation evidence. Removed seven review-derived justifications and their producer links. Each operation retains separate tests or formal checks. Compiler units and output evidence continue to come from ADRs 0031 and 0032.
- Discovery now joins site evidence, fixed reviews (including shared suffixes), collection concerns, exclusions, proof and operation limitations, campaign cases and controls. Six inventory tests pass. Disposition reconciliation and gate integration remain open.
- Progress: Replayed all 1,221 diagnostic selectors across 50 targets. Exact execution preserved prior hits and added 83. The inventory resolves 882 identity and 365 standing sites. Reviewed the new Python claim restoration boundary, item-specific exclusions, sealed choice model and adversarial inputs. The checker reconciles 3,933 entries including 3,685 assigned obligations. No receipt or property credit follows from these hits.
- Progress: Reconciled the 169 declared operation limitations and the 32 empty lists against generated justifications. Empty lists require a reason and a code-bound translation or bounded check with a scope. Review inputs include the selected Rust and Python assertions and only linked proof evidence. All three focused binding tests passed. Recompute the review checkpoint with the next stable execution profiles.
- Progress: Reconciled the 298 original reviews plus 23 additional sites to 163 identity and 158 standing annotations. Reject missing scope, control or bounds, unknown sections, duplicate sites and empty table explanations. Table separators no longer attach to the preceding site. All 23 selected runner and limitation tests and Ruff passed. Profile refresh and digest reconciliation remain pending.
- Progress: Imported traces require the original attribution key, exact suite prefix and consistent per-selector metadata. Added source discovery for new and changed Rust tests with --preview --since REV and batched --refresh --since REV. The build-free preview from the previous snapshot found 81 candidates and four ignored tests at review time. Nine execution tests and Ruff passed. Old unkeyed shards require recapture.
- Progress: Reconciled 173 live operation declarations. Per-owner queries include every affected family and retain FA-18 for test-only, model-only and mixed-family correspondence. Reports expose named checks and bindings independently of execution. Twelve focused Python checks passed, including rejection of a closed secondary owner. Profile-dependent reconciliation is pending.
- Progress: Inventory discovery now resolves shared diagnostic sources and Cargo target and feature selections for kernel cases. Seven of the 34 kernel cases use separate comparison files. A temporary package regression rejects missing markers and excludes unrelated packages. This binds review inputs only, with no execution credit.
- Progress: Cross-crate result-law coverage now binds the shared comparator from the declared test dependency. The fixture checks that the same diagnostic in a separate package only enters the review after adding it as a dependency. All 40 kernel selections resolve, eight with shared diagnostic files.
- Progress: The limitation report joins kernel catchers to the observed selector and mutated production body. An unrelated hit, a neighbouring function, a proof reference or a declaration alone cannot establish this link. Direct candidates confer no mutation credit. Fourteen focused Python limitation tests and Ruff passed. Live profile reconciliation is pending.
- Progress: Preview and refresh now include selectors named by changed kernel cases and mutation catchers. Reused the campaign source resolver and Rust attribute inspection. Ambiguous and ignored campaign targets fail before profiling. All 11 site execution regressions passed. The build-free preview at review time found 124 candidates, no removals and four ignored tests. Attribution changes require recapture.
- Progress: Removed unchecked snapshot injection from public discovery and validation. Cross-file attribution and stale input regressions pass with the other 15 focused tests. Live profile reconciliation awaits the consolidated checkpoint.
- Progress: The standalone report and full gate now share candidate and evidence reconciliation. Reject unregistered production candidates, missing source digests and unexpected inventory sections before producing a review digest. Ruff and 19 focused tests passed. Current execution links still need refreshing.
- Progress: Restore discovery for optimized flag and u32 sequence encoders without overriding sort classification. Reviewed the posterior measurement ParentSpec as covariate metadata. Independent static reconciliation returned no discrepancies across 488 identity and 192 standing candidates. The integrated inventory test rejected changing trace inputs during edits and needs a stable rerun.
- Progress: Four facade modules use runtime names different from their source stems. Resolve these through the shared Cargo target index and report every unknown profile target before starting a build. All 13 site execution tests passed. The interrupted run produced no accepted snapshot.
- Progress: The workspace scan exposed four aliases below included suite members. Resolve nested paths under the test directory with the full module prefix and invalidate on parent edits. All 14 execution tests passed, including nested alias and cache invalidation controls.
- Progress: Followed typed CanonicalWriter receivers through chained calls, skipping nested arguments. Unrelated sorts no longer imply canonicalization of a bulk argument. Reconciled 660 identity and 192 standing mechanisms with no missing or stale candidates and passed three scanner regressions. Recorded 79 open collection questions and three framing helpers separately. These source classifications grant no verification credit.
- Progress: Compared 78 new identity annotations with prior release inputs at 82aa33e404 and corrected 17 flags. Corrected bootstrap chain order to original followed by replicates. Both inventories now reject string release flags. The specific negative test passed. Of 36 broader checks, 35 passed and the live limitation discovery test correctly refused the stale execution snapshot. Reprofiling remains outstanding.
- Progress: Checked the older annotations against 82aa33e404. Corrected 299 unchanged Rust writers, nine existing writers with changed bodies and ten absent writers. Retained moved predecessors after examining their earlier implementations. Compared all 1,016 parsed annotations before and after to verify that only release flags changed. These flags establish historical presence, never stream compatibility or test execution.
- Progress: FA-18 now retains correspondence for each model-only record even when a sibling record binds code. This affects DAG and ADMG identity and compiled-product consumption. The mixed-record regression failed before the fix and all 20 isolated limitation tests passed afterward. Full review digests await the live execution refresh.
- Progress: The shared test target resolver now accepts the native extension Rust harness. Profile attribution requires exact test and production entry under python/src. This does not claim FFI or pytest coverage. The facade library verification configuration includes the internal calibration tests. All 19 selector tests passed. Superseded partial profiles are diagnostic only. Regenerate execution links after the consolidated checkpoint.
- Progress: Ran 1,549 unique selectors at d9e4e7afc8 including the full joint-panel test and both native extension tests. Generated 15,874 production links for 1,488 selectors across 70 targets. Direct entry reached 1,015 of 1,016 identity and 352 of 365 standing annotations. The deprecated seal wrapper and 13 constants have no direct runtime claim. Both lost links reflect the per-interval rederivation fix. Full inventory passed after rejecting the old checkpoint. All 3,946 compiler units match the generated index. Of 4,543 obligations, 4,259 remain assigned, including 99 collection concerns across 97 sites. Helper invalidation and review wording remain under audit.
- Progress: Describe the retained GLS replay and distinguish declared covariance pairing from external truth. Correct the result_sources explanation because derived lineage sorts the returned IDs again before hashing. The inventory rejected the previous review for exactly the collection, exclusion, proof and operation groups. Only those checkpoints changed.
- Progress: Reuse the Rust and Python assertion dependency walkers for 431 operation selectors and the source fingerprinter for non-kernel Rust, facade, Kani and Python cases. Sort sibling Rust references for deterministic closure text. Two independent processes agreed on all operation tokens. Shared-helper and fixture edits invalidate the affected reviews while unrelated test edits preserve them. Only case, mutation and operation digests changed. All 63 gate tests and two helper-cache tests passed. The full report reconciles 4,543 obligations and 3,946 compiler units with zero index mismatches.
- Progress: A caller-only change previously left a helper exclusion current. Bind same-file production references conservatively, including passed functions, without claiming dispatch resolution or cross-module coverage. Changes to tests, string literals or unrelated functions do not trigger this binding. Both exclusion groups changed as expected. All 63 gate tests and 30 formal-record and receipt regressions passed.
- Progress: The gate reconciles 4,543 obligations across twelve source groups. Of these, 190 are inapplicable, 66 bounded, 28 external and 4,259 assigned to open FA or FC work. The group checks rejected stale and missing reviews during reconciliation. Negative tests reject orphaned, unsupported and closed assignments. The assignment count includes separately tracked sources, checks and controls and is not a defect count. FA-10 through FA-12 still require property-level evidence.
- Progress: Development profiling retained all 1,488 earlier selectors and added nine. The generated snapshot now contains 16,049 production entry links across 1,497 selectors and 71 targets for 1,016 identity and 365 standing reviews. Entry alone does not establish a property.
- Progress: Reproduced an ambiguous writer adoption on an exact match followed by a different live digest. Include exact matches when deciding uniqueness. The regression failed before the fix and all 13 digest tests passed afterward. No reviewed digest table was rewritten.

#### FA-10 Scientific identity verification depth
Status: [~] · Depends on: FA-9, FA-7, M-1 · Blocks: FA-12, FA-16, FC-5 and FC-6 assurance, M-6

- What: verify the scientific equivalence relation for every applicable writer, starting with example-only selectors and the full historical review. Follow inputs through compilation and restoration where construction matters.
- Why: canonical framing cannot detect a missing dependency or reassigned coordinate.
- Extends: FA-3, FA-7, FC-5 consumer adequacy and FC-6 refresh.
- Where: identity inventory, shared collection laws, production adapters, bounded harnesses and scientific association proofs. Prefer pre-hash representations and retain the digest assumption.
- Done when: independently check permutations, order, ties, multiplicity, empty collections, graph labels and isolated nodes, simultaneous changes, numerical policies, roles, coordinates and round trips where applicable. Detect omitted fields and wrong normalization. Repair defects, document reconstruction and demonstrate changed selectors reach the intended writers.
- Progress: Independent comparisons cover selected families. Review of remaining families is open.
- The production CompileIdentity test passed across treatment and outcome roles, ordered grids, repeated values and signed zero. Both lazy query and retention cache access orders agree with an independent bitwise key.
- Independently replayed the bridge image and general temporal seal tests. Bridge comparisons vary evidence, bounds and mapping together. Temporal restoration preserves factual associations under permutation and rejects duplicated units.
- Temporal DAG and ADMG identity now refuse duplicate variable and lag pairs before edge indexing and during canonical admission. Unique keys keep their encoding. Reconstruct ambiguous artifacts from unique source keys. Both new graph checks and the existing decoded-edge test passed independently.
- The compiler identity suite exposed a moved response query in the multi-coordinate posterior test. Retain the original for the independent estimator assertion and give the fixture a clone.
- The legacy expected-evidence canonical form preserves repeated measurements, variable/value associations and joint versus separate availability under reordering. The focused Rust test passed independently.
- Independently reran callback request and cyclic product tests. They check input framing, optional keys, signed zero, product order, program and solution changes, missing components and refused cycles.
- Posterior restoration passes reordered nested objects and refuses all seven combinations of declaration, opaque payload and embedded identity changes with the retained expectation supplied. Focused pytest and Ruff passed.
- Independently assembled the length, little-endian bit patterns and surrounding frames for every bulk real length through 2,050, with signed zero and NaN payload swaps across chunk boundaries. Four tests and core Clippy passed. Reversing each buffer or omitting its final word in a disposable copy failed the intended comparison at length 32. The digest comparison still assumes collision resistance.
- Used checked graph indices and unstable key sorting in the comparison tests. Three comparator controls and both instrumented identity suites passed. Clippy reports only two existing match-arm warnings in compiled_product.
- Exact tests passed for combinations of column coordinates, observation assignments including signed zero and NaN bits at the digest layer, and simultaneous block and cluster associations. These checks do not authorize nonfinite observations.
- Production graph comparisons cover all 13 ordered partitions on three labels, node subsets, skeleton edits, isolated nodes, storage reordering and duplicate rejection. Recovery rejects unfolded nodes before signature construction. All four checks passed under exact execution.
- Independently checked permutation generation through length five, including the empty input. Both controls detect disagreement with independent keys when a comparator erases multiplicity or keeps set order. All three targeted tests passed.
- Progress: Checked all 40 search sequences up to length three over three variables across seven data and name arrangements and four sampling modes. Compared 1,120 inputs against ordered bitwise associations and separately checked the symmetric set of changed columns. All four selective identity tests passed in the joint checkpoint.
- Progress: Added independent v1 framing checks for 125 program, snapshot and execution triples including empty strings, ambiguous splits and UTF-8. Compare all 15,625 pairs against ordered tuple equality under the digest collision assumption. This covers the writer only. Rust execution awaits the joint checkpoint.
- Progress: Reused the existing decision study fixture to compile a bound child and estimate its retained result. The admission test crosses plan presence, snapshot agreement and execution agreement, requiring the compiled program for the matching case and the specific mismatch refusal for the other seven. Pending consolidated execution.
- Progress: Added 2,403 generated profile cases using typed nested multiplicity counts independent of wire spelling and ordering. Exercise all three uncertainty kinds, all five support statuses, repeated and conflicting input rows, tied atom IDs, empty support and independent permutations. Repeated atom IDs test serialization only because decision admission rejects them. Rust execution pending.
- Progress: Check native construction and replay of the retained sample and all 15 nonempty combinations of outcome, treatment, modifier row swaps and a changed modifier ID. Require snapshot refusal even when all columns move together. Pending consolidated execution.
- Progress: Extended the production bootstrap fixture to compare outcome assignments to two named trajectories across both signed zeros and one. Rotation must preserve the identity and replicates. Pairwise comparison checks the nine raw-bit assignments under the existing digest collision assumption. Pending consolidated execution.
- Progress: Check eight valid time, column and probability floor combinations through the full survival query encoder. Require distinct horizon and known-censoring refusals for nonfinite and out-of-range values. Digest collision resistance remains assumed. Pending consolidated execution.
- Progress: Use eight positive definite covariance matrices and matching parameter and axis permutations through actual transport. Changing only the parameter order must change identity. This covers joint dependence on three parameters, with digest collision resistance assumed. Pending consolidated execution.
- Progress: Compare all 85 measurement sequences through length three over two populations and two sensitivities. Check singleton admission and precise empty and foreign-population refusals at the public boundary. Repeated entries test the question writer only. Pending consolidated execution.
- Progress: Compare 36 constructed causal solve operators against their independent input, output and feedback tuples. Exercise empty, repeated and reversed inputs and output multiplicity under the digest collision assumption. Pending consolidated execution.
- Progress: The shared comparator now supports explicit scientific keys and typed refusals. It requires a negative case and distinct admitted keys. Controls exercise false admission, lost distinctions, spurious refusal, wrong reasons, split equivalents and vacuous domains. Converted the survival test to 185 admission and identity cases and added 90 anomaly query cases covering order, repeats, absent rows and invalid targets or limits. Pending consolidated execution.
- Progress: Added 16 prior, 12 average-effect and 32 imputation comparisons against independent keys and refusal expectations. Prior validation exposes a boolean only. Modifier multiplicity is checked at query admission, with downstream estimator policy outside this test. Fixed masks and endpoints, digest collision assumption and pending execution remain explicit.
- Progress: All 16 source variants now compare restored coordinate lists, draw buffers and weights before comparing the source digest. Restoration must refuse reversed expected quantity identity. Execution remains pending.
- Progress: Added 64 result-law combinations of population, schedule presence, horizon, functional, units and column order. Compares every pair against independent mask keys with fixed labels. Execution and collision resistance remain separate requirements.
- Progress: Added a 16-case comparison using actual declared laws and set construction. Reversing storage preserves member assignment and duplicate keys require the typed refusal. Two member keys, one Gaussian form and two declaration regimes bound the comparison. Execution pending.
- Progress: Expanded retained block comparisons to 64 combinations including equal outcomes, swapped source assignments, renamed labels and reversed insertion. Verify retained sources and response bits before checking reconstruction and digest equivalence. Limited to two one-row blocks and isotropic priors. Execution pending.
- Progress: The OLS spill fixture checks restored row fields before exchanging two valid equal-sized frames. Both must fail at the registry digest comparison. This covers retained frame binding only. Execution pending.
- Progress: Added checks over empty DAGs with zero through four nodes, eight labelled ADMGs with mixed edge roles and isolated labels, and repeated atoms after execution keys are cleared. The latter is a wire projection check only. Execution pending.
- Progress: Edge-order and weight comparisons now pass through full exact DAG query validation and encoding, with the specific structure-prior error required for duplicates. Rust execution pending.
- Progress: Generated 32 balanced panel variants and length refusals through staggered adoption construction, validation and encoding. Adoption position affects per-unit output and Bayesian seed selection. Estimator execution is outside this comparator.
- Progress: Crossed four permutation and repetition choices with source, target, diagram and assumption changes in 256 declarations. Compare ledger, offer and generic handoff equality independently and check missing premises and overlapping populations. Provider-specific binding and execution remain separate.
- Progress: All 243 contract suite tests passed, including transport associations. The first workspace library run passed 10,509 of 10,510 with one historical posterior mismatch tracked under FA-11. Addressed lint findings in the execution context, comparison test, exact lookup, eager probability checks, model dispatch, forecast and benchmark inputs. Strict lint rerun pending.
- Progress: The broader Clippy survey caught a nested caller missed in the private lookup signature change. Updated the transport assignment path to pass the same variable by value. Lookup and arithmetic are unchanged.
- Progress: Attach the orphaned supplied-calculation module to prepared_analysis under development. Four parity and refusal tests and an ignored local benchmark were previously outside every Cargo test target. Source preflight now resolves 2,184 top-level test files to 750 targets. Compilation and execution still required.
- Progress: Hierarchical tau supports and GLM coefficient priors now use the shared admission comparator against independent ordered keys. Compare independent and joint swaps, equal inputs and repeated pairs, plus typed refusals for invalid dimensions and numerical inputs. Reviewed annotations only. Execution and profile refresh pending.
- Progress: Added nine scientific annotations and shared ordered comparisons. Three admitted eight-case matrices independently change longitudinal cells, multi-action axes and binary-policy rows. Categorical admission distinguishes signed zeros and raw weights at both numerical extremes while refusing invalid inputs. Shortened vectors only check framing. Execution pending.
- Progress: Check 216 provider and request combinations across plain and framed encodings. Exercise empty, repeated and concatenation-ambiguous step sequences and distinguish checker and verification changes on a repair outcome. These are identity comparisons only. Development execution pending.
- Progress: Compare ordered callback output against scalar word framing at the batch threshold and block boundaries. Exercise 32 valid prior configurations and one repeated case through prior admission and require the specific changed-prior refusal on mismatches. No numerical implementation changes. Development execution pending.
- Progress: The shared comparator requires an explicit refusal in its input matrix. Added a malformed row-major precision matrix and require the typed prior conversion error alongside the 32 accepted configurations. Execution pending.
- Progress: Check callback grid admission and typed refusals, version membership under reversals and repeats, a real merge followed by lineage reconstruction, and covariance axis changes including signed cross terms. Execution pending.
- Progress: Enumerate 144 admitted fold declarations plus duplicate and leakage refusals. Check treatment coding by column and row. Compare a balanced effect fit with its analytic coefficients and HC3 covariance as coordinates and residual spread change independently. Development execution pending.
- Progress: Added independent keys for candidate membership and adaptive search budgets, study feasibility notes and recruitment, raw Gaussian parameter framing, admitted likelihood tables and integrated schedule evidence. Check schedule preference positions through both compiled identities and refuse nonfinite costs. Execution pending.
- Progress: Corrected a collision between posterior means and frequentist point estimates. Share grid framing while preserving the decision artifact content digest. Search mean identities now use v2 and forward claims use means_v2. Recompute cached mean searches and reconstruct older bound mean origins from the typed source before replay. Added 128 search comparisons and inverse origin mismatch and restoration checks. Development execution pending.
- Progress: Added choice artifact replay and a refusal for an empty claim sharing the legacy absent-claim digest. Check compiled nowcast evidence sets, latent order and seed, scalar framing of both draw matrices and seeded artifact replay. No acceptance or numerical thresholds changed. Development execution pending.
- Progress: Added eleven review annotations and bounded comparisons for report truth, selection grids, choice ranking, compiled means, tuning, file columns, transport rows and diagram sets. Raw adjustment and compiled target must each distinguish independent row changes and refuse mismatched lengths. Checked release attribution against v3.0.0. Development execution and link discovery pending.
- Progress: Added bounded checks across eleven more identity writers. These include latent context and output seal refusals, weighted survival against an independent risk set, multi-arm unit roles, native coefficient reassignment, ordered repair obligations, mediation axes, selection and measurement sets, typed mechanisms and kernel target coordinates. The output seal alone cannot isolate retained fit fields. Execution and production attribution pending the development checkpoint.
- Progress: Added caller checks for exact arm success probabilities and simulation replay, role-swapped classical transport, candidate token multiplicity and prepared staleness identity. The compiled staleness path cannot exercise fallback when contract construction fails. Development checks pending.
- Progress: Crossed both row coordinates independently with masks, ids and applicable response, count and weight fields in three refresh implementations. Added public duplicate and foreign-source refusals, mask reversal and eviction comparisons, position-sensitive Gram keys and an asymmetric Gaussian conditioning oracle. Pending centralized execution. Candidate annotations remain open.
- Progress: Added weighted bridge round trips, callback sample ordering and independently resealed invalid law and feature refusals. Crossed nuisance design axes, loading axes, covariance entries, callback operations and level-set spelling. Development execution and profiling pending.
- Progress: Converted the six-row fixture to the production ProbabilityRows type, removed unnecessary clones and allocations, and compared reassigned coefficients by representation. These checkpoint corrections leave numerical implementations unchanged.
- Progress: Checked custom derivative row weights through query admission and the current Riesz estimator’s explicit unsupported-weighting refusal. Reordered transported contributions independently of a covariance matrix indexed by sorted sources and challenged diagonal consistency. Runtime confirmation pending.
- Progress: Added analytic Gaussian and Bernoulli intercept checks and fit refusals, requested and applied alpha associations, repeated-measures contrasts, choice operating and ranking comparisons, and categorical replay challenges. The intercept oracle does not establish parent-coordinate semantics. Development checkpoint in progress.
- Progress: Confirmed that range v1 omitted quantity role and conditioning. Range v2 retains the typed quantity and uses its existing canonical identity, excluding display labels. Invalid coordinates refuse before evaluation. Recompute any cached v1 range identities from the original specification. The separately sealed decision artifact format is unchanged. Generated refusal registry and derived behaviour updated, with one new refusal pair. Regression execution pending.
- Progress: Added independent projected levels for jointly permuted summing matrix axes and challenged missing series. Conjugate updates now test swapped response associations with identical row count, Gram matrix and response norm through duplicate detection, reprioring and prior carry. Corrected the norm control to check its exact representation. Development execution pending.
- Progress: Added analytic spatial and temporal policy values, mismatched initial-state replay refusals, sensitivity grid and bound comparisons and shifted cohort modifier repetition and disagreement controls. Execution pending in the checkpoint.
- Progress: Added coefficient reassignment, arithmetic and duplicate-term checks to real batch retargeting. Compared source, target, bootstrap and predictive calibration constructions, row counts, dependence labels and wrong-reading refusals. Single-target cases leave multi-target ordering open. Development runtime validation pending.
- Progress: Reviewed 22 newly discovered collection writers and recorded their individual equivalence rules and remaining concerns. The unreviewed collection queue drops from 79 to 57. Static reconciliation passes for 660 identity and 192 standing mechanisms. All 10,577 selected development library tests passed with 315 skipped. Integration execution and isolated profiling remain separate and pending. The sampling-law bridge and Gaussian conditioning fixtures do not cover the separate table digest and draw-evidence helpers.
- Progress: Added compiled bandwidth and Beta prior comparisons, paired and independent permutations, and sampling-chain restoration and forgery checks. Development checkpoint pending for these additions.
- Progress: Ordinary ledger admission now shares transported synthesis’s relative diagonal check. Added GLS permutation, contradictory-axis, atomic refusal and scale tests. Historical GLS replay cannot recover discarded marginal declarations (FA-15). Development and Python checks pending.
- Progress: Preserve the usual grid arithmetic and divide first only on intermediate overflow. Refuse collapsed grids, vanished positive shifts and nonfinite endpoints before identity construction. Added extreme-value and ordinary-bit controls and regenerated refusal guidance. Development rerun pending.
- Progress: Exercise the actual draw likelihood and linear update with independent normalized weights and conditional slopes. Reassign noise, evidence and sample partners separately and check malformed inputs. Development rerun pending.
- Progress: Posterior and predictive draw digest v2 binds distribution meaning, ordered coordinates, effective support, cells and explicit row weights. Reconstruct older bridges from the original declarations and sources. Sampling digest unchanged. Added replay, resealing, reassignment and chain admission controls. Nonuniform weights cannot enter an unweighted chain. Development checkpoint pending.
- Progress: Independently swap subject, outcome and level associations through categorical source decoding. Compare compiled G-formula prediction changes against a hand sum and check missing predictions. Other longitudinal estimators remain open. Development rerun pending.
- Progress: Reviewed categorical rows, sensitivity endpoints, bridge coordinates and weights, Gaussian evidence, OLS blocks and summing structures. Discovery reconciles 660 identity and 192 standing mechanisms with 51 collection questions still open. These annotations convey semantics only. Execution links remain separate.
- Progress: Added four compiled stabilizing probability combinations under an exact linear response and four sequential doubly robust Q-coordinate combinations with hand-calculated backward effects. These additions postdate selector discovery for the active run and need a subsequent targeted check.
- Progress: Compared three target laws with inverse-assignment weighted cell means, coordinated stratum relabelling and swapped arm roles. Added replay mismatch and malformed target refusals. Pending targeted development run.
- Progress: A two-feature retained model distinguishes declaration normalization from admission. Reordered and repeated names normalize to one modifier set and transport identity. Forged unsorted, repeated or incomplete vectors must refuse. Pending targeted development check.
- Progress: Six reviewed annotations cover trial strata, transported policy state masses, normalized modifier names and two empty-only feature vectors. Static reconciliation passed for 660 identity and 192 standing mechanisms. 45 collection questions remain. Execution coverage is assessed separately.
- Progress: Added 16 valid Gaussian axis and basis combinations, product permutation checks and four multidimensional state loading matrices with hand means and covariances. Checked preposterior noise reassignment against a two-point posterior and malformed inputs. Development rerun pending.
- Progress: Checked bitwise target-parameter order, length, signed zero and cache mismatch. Compared tuning grids against explicit penalty sets and exercised real fold selection under equivalent spellings. Development rerun pending.
- Progress: Fit a two-variable index under coordinate swaps and validation overlap, check hand predictions, decision replay and reassigned coefficients. Added catalog schema, weight and snapshot admission comparisons and numeric support versus categorical refusal through mechanism transport. Development run pending.
- Progress: Hand calculations distinguish paired perturbation permutations from noise reassignment and named forecast reordering from error variance reassignment. Includes malformed inputs and derived identity checks. Pending development run.
- Progress: Varied refutation labels, quadrant and source, and compiled reconciliation plans with paired and unpaired error coordinates. Added empirical patient replay with exact improver mass 3/4 and conditional endpoints 2/3 and 1, plus authority and duplicate refusals. Development rerun pending.
- Progress: Use the study candidate distinctness rule for repeated measurement or intervention handles and repeated likelihood rows. Model distinction also refuses missing draws and fewer than two requested models. Test row and objective reordering against the pairwise score and compare 36 declared question variants across contract and repair rankings. Development checkpoint pending.
- Progress: Added pooled validation count variants and empty margin refusal, an arm reassignment preserving probability mass, and eight panel mapping and weighted-period variants compared at lowering. Panel lowering does not establish admission of changed moments for numerical update. Pending targeted development run.
- Progress: Hand-inferred mass gains distinguish joint graph reordering from weight reassignment. Log-risk transformation checks three independent delta variances, missing covariance and an indefinite matrix. Pending development run.
- Progress: Shared the selection encoder across effect and predictive calibration. Current v2 construction needs fresh matching evidence. Historical v1 replay retains supplied order. Added compiled permutations and historical-key comparisons for the next development checkpoint. Static review reconciliation passes (659 identity, 192 standing).
- Progress: Development checkpoint at 5c8dfb065b ran 7,682 selected tests (7,681 passed, 4,215 skipped outside the run). Corrected the sole failing fixture to assert vector refusal and compare scalar marginals independently of correlation. Rerun pending.
- Progress: Reviewed label, survival row, latent context and fitted parameter ordering. Added joint refit permutations, malformed input refusals, a planted two-context forecast with artifact replay, and Gaussian parent-axis comparisons. Static reconciliation passes with 39 open collection reviews. Execution is pending.
- Progress: Compared graph masks across retained sample orderings, cohort predictions against independent row arithmetic and artifact consumption, and optional arm truth against observed report roles. Static reconciliation passes with 36 open collection reviews. Development execution pending.
- Progress: Added signed-zero and temporal grid comparisons, current versus historical provider framing, paired row and weight changes, independent Gaussian conditioning means and 36 keyed draw mixtures with malformed prior controls. Queued for consolidated development validation.
- Progress: Reconciled ten source-derived collection reviews against constructor and consumer checks. Distinguished sample order from empirical bounds, sorted tuning choices from ordered parameters, and scalar factor fields from product multiplicity. Static inventory passes with 26 open reviews. Annotations confer no execution credit.
- Progress: Recorded eight further reviewed collection semantics, including ordered execution chains and separation of historical fingerprint validation from present calibration standing. Static reconciliation passes with 18 open reviews. Generated execution links remain pending.
- Progress: Reconciled grid and bundle framing, named aggregate evidence, adaptive history, validation cells, paired means and graph sample associations. Ten collection reviews remain. These decisions document the identity relation separately from the execution checkpoint.
- Progress: Added eight Gaussian and eight mixture cases across two columns, probability levels and requested tolerances. Compare Gaussian quantiles and bracket the mixture probability by evaluating its component CDFs at both endpoints. Included artifact restoration and malformed requests. Nine collection reviews remain. Execution pending.
- Progress: Added all 49 nonempty support pairs over three labels, explicit shifted-cohort reporting versus modifier admission, and compiled discount sensitivity and malformed grid checks. Reviewed cohort weight associations. Five collection questions remain. Execution of these additions is pending.
- Progress: The development run at 3be6e369eb passed 8,197 of 8,198 selected tests (4,977 skipped). The sole failure was the exact draw mean request corrected in 36a604a15a. Added covariance declaration and period-weight checks. Static discovery reconciles 659 identity and 192 standing mechanisms with no open collection candidates. Fresh profiling, reruns and controls remain required.
- Progress: Workspace Clippy passed for all targets with warnings denied in the unoptimized development profile. Extracted only the identity-field admission loop, preserving the range arithmetic and validation order. Split label and refit comparisons, extracted the period oracle and used midpoint for two hand expectations. The full formatting check passed before the final test extractions and both changed files were formatted again.
- Progress: Construct all 25 directed acyclic edge sets from topological orders. Compare DAG and ADMG wires against variable-index edges for both label layouts, eight bidirected subsets and six storage permutations (2,400 combinations). Includes isolated nodes, bows and reversed edge roles. Formatting passed. Execution and endpoint controls are pending.
- Progress: Exercise duplicate canonicalization and a distinct selection node against the retained cohort identity. Restore ledger syntheses against a retained seal, checking hand-derived GLS means, variance and weights under joint and one-sided permutations. Unpaired inputs declare a different covariance association. Development execution pending.
- Progress: Compare cached and fresh summaries with hand-derived count-weighted Gram matrices, cross-products and squared responses through masking and count changes. Distinguish reordering with unchanged statistics from reassigned responses. Development execution pending.
- Progress: The development checkpoint exposed an oracle that treated every gap below the largest variable as a node. Compare explicit labeled membership and edges, retaining the minimized edgeless [0, 4] versus [4, 3] regression with equal wire extent and target. All 15 graph site tests and both exhaustive graph tests passed with switches off.
- Progress: Checked both theorem versions against the actual fresh population decomposition and transport proof, including point, draw slots, weights, covariance, failure slots and identified-causal scope. The historical digest rejection and released context rejection were detected. Retained the current-diagram relabelling refusal.
- Progress: Replayed observational, sequential and trial-IPW policy results under released bindings and checked public compilation diagnostics for failed encodings. Each of the four targeted controls was detected in the combined development run. Historical compatibility remains bounded to these fixtures.
- Progress: Across 36 generated inputs per family, compare restored OLS, weighted OLS and covariance state against independent row statistics, ledger expectations and retained identities. Both the original and spill comparisons caught each of the three mask omissions in development.
- Progress: Checked 72 syntheses against analytic three-coordinate pooling and variance expectations across input orders and shared versus distinct sources. The covariance identity assertion detected omitted entries in the development campaign.
- Progress: A balanced fitted cohort checks analytic contrasts, set invariance, distinct child memberships, reassigned columns and retained identity refusals. Replacing selection children with modifiers triggered the intended assertion. Combined development diagnostics passed 334 baselines and reported 492 switchable detections. Text edits, mixed runners and stronger assertion attribution remain separate FA-12 checks.
- Progress: Four compiled fits cover parent order crossed with reassignment of named data. Check standardized coefficients, scaling, the full covariance, prediction and distinct compiled and fitted digests. Both column reversal and omitted question parents hit their intended assertions in development.
- Progress: A same-path, equal-stamp IPC replacement preserves the pre-scan question but changes the fitted slope from two to three and the projected content identity. Both retained and reopened handles read the replacement. Omission of column contents was detected. Consumers must compare completed scan identities to establish content equality.
- Progress: Reuse the independent normal marginal calculation on three grids, checking selected alpha, position and sensitivity order. Reordered or repeated grid points must receive a typed invalid-prior refusal. The duplicate-admission mutant reached the intended assertion.
- Progress: Four declarations distinguish reordered origins, swapped training and test associations, and repeated pairs while retaining the same source population. Check native source identities and returned origin rows. The merged development extension passed 181 selected Python tests with one measurement test deselected.
- Progress: Compiled a fixed four-variable graph with three admissible selection sets. Changing empirical values and sample identities preserves construction while distinct selected coordinates separate it. Reversed columns and selections were refused. The baseline passed and omitting selection coordinates triggered the intended comparison in the isolated development run.

#### FA-11 Standing preservation verification depth
Status: [~] · Depends on: FA-9, FA-8, M-1 · Blocks: FA-12, FA-16, FC-2, FC-7, FC-8 and FC-11 assurance, M-6

- What: check every applicable action and facet across construction, transformation, composition, carry, restoration and refusal.
- Why: a default or a missing dependency can silently strengthen a result despite a correct local transition.
- Extends: FA-8, identification consumption (FC-2), posterior disposition (FC-7), decision evidence (FC-8) and inspection (FC-11).
- Where: standing sites and the production claim, support, calibration, trust, domain, obligation, statement and revalidation adapters. Derive compositions from compiled units and declared laws.
- Done when: independently enumerate tractable transitions and generate combinations of conflicting or missing evidence, propagation, weakening, persistence, invalidation and legitimate recomputation. Exercise compiled and restored outputs. Detect elevated standing, lost premises and stale authority. Record bounds and execution evidence for each applicable family.
- Progress: Transition and restoration checks cover selected facets. Cross-facet verification remains open.
- The Python bridge discarded source program identity and missed removal. Unified source, receiver and state decoding, checked 81 product/program combinations, malformed layers and explicit snapshot disagreement. Unknown identity keys now fail at construction. The rebuilt extension passed 64 default tests. Three opt-in measurement tests fail identically on the previous and rebuilt extensions without current attestations. Records deferred.
- Matching contract identities no longer erase explicit snapshot inapplicability. The Rust regression covers 128 layer masks by 12 freshness combinations, including withdrawal and supersession precedence. All four composition verification unit tests passed.
- Exercised AutoIdentifier finalization over all 36 ordered pairs of six statuses plus the empty refusal. The focused test passed, including retention of individual estimand claims.
- The six transported-cohort facade tests passed. Fitted results preserve the extrapolation premise and point-only status, refuse unsupported laws and intervals and reject a cohort extending outside support.
- All 16 mechanism composition facade checks passed. The ambient interval path agrees with independent 90% and 95% limits, carries no calibration record, rejects invalid levels and refuses unknown dependence.
- Verified all 15 transform intents on learned trial and grid handles alongside exact and statistical previews. Independent per-layer expectations check refused and admitted effects, input identities and preservation of open obligations. The focused Rust test passed.
- The unit trail test now checks each declared operation group against independent standing expectations across five arities and four measurement states. The focused Rust test passed.
- The bridge and strict and lossless converters exercised six obligation kinds by four assumption statuses. Checked bound source records, invalid identifier refusals and digest-keyed fallback provenance. Both strengthened comparisons passed under exact instrumentation.
- Profiled all 192 parent and derived status pairs across three domain axes. Exercised mean and sampling capabilities at two provider trust levels and checked calibration and native-data standing. Both production comparisons passed.
- Executed the real loader after replacing the contract section with resealed alternatives for each of the three domain fields. Replay, host projection, retained binding and lossy projection all refused to restore the altered standing.
- Progress: A removed identification derivation used to count as renewal after a change of horizon. Require a present replacement before allowing recomputation. Checked 48 combinations of horizon, previous and current derivation and support. Decisions depend on the effect alone and graph-only claims stay valid. All 59 mechanism revision tests passed.
- Progress: Added 96 calibration cases crossing four declarations, local coordinate agreement, six upstream conditions and blocking. Distinguish an upstream coordinate mismatch from a changed record, a sibling holding, explicit loss and absence. Check lineage, authority and withdrawal separately. Rust execution awaits the joint checkpoint.
- Progress: Added public graph revalidation checks across two inherited calibration edges and an independent sibling. Exercise mismatched coordinates, explicit upstream withdrawal, restored declarations requiring recomputation and an unchanged graph. The fixture checks loss of prior authority separately from restored lineage. Pending consolidated execution.
- Progress: Added 960 compatibility comparisons covering all five operations across three parent orders and six independent mismatch flags. Check all six identification strengths and three valid mass splits over two parents and a child in both parent orders, plus simultaneous mass and domain upgrades. Pending consolidated execution.
- Progress: Added 1,024 combinations covering world, time, premise order, four origin fields, support and both calibrated and unstated record requirements. Check the first specific refusal and the public constructor independently. This covers binding syntax only. Pending consolidated execution.
- Progress: Added 256 mixed source obligation cases with independent target, origin and scope expectations and receipt counts. Both point and distribution projections check 96 freshness states. A 48-case draw admission matrix checks refusal precedence, and four posterior or predictive mappings check retained obligations and lack of inherited calibration. Pending consolidated execution.
- Progress: Exercise 256 combinations of changed forwarding premises, missing feeds, two suppliers with distinct measurement records and duplicate feeds in either order. The resolver must retain the actual record only when all coordinates permit it. The connection gate must refuse multiple supplies. This is resolver coverage, pending execution.
- Progress: Added 48 standing cases through graph construction and revalidation. Inspect support, provider trust and calibration withdrawals separately even when another facet already withdraws the claim. Pending consolidated execution.
- Progress: Exercise reuse chains of depths one through four, independent siblings, replacement, repeated revalidation and source withdrawal. Check pending standing before the walk and the stored result afterwards. This does not close FA-15 dependence semantics. Pending consolidated execution.
- Progress: Check six support labels including unknown input across 16 existing assumption and order configurations. Inspect exact premise insertion, node retention, graph canonicalization and withdrawal independently. Pending consolidated execution.
- Progress: Added 160 publication comparisons using real calibration slots, both population targets and finite, negative, zero, nonfinite and overflow cases. Check the publication decision, bounds and record propagation separately. This does not certify the underlying measurement record. Pending consolidated execution.
- Progress: Added 750 combinations of five summary and point support statuses, absent or incomplete labels, full grid labels and the per-grid flag. Verify intended weakening and the fallback to summary standing using an explicit status table. Pending consolidated execution.
- Progress: Each decoder now has 32 combined support, trust and calibration cases plus missing and malformed coordinate and record controls for held and inherited authority. Transport inheritance includes an upstream dependency. Decoder checks await the shared build and do not establish full artifact acceptance.
- Progress: A prepared estimate supplies the result fixture for diagnostic mixtures and structural precedence. Separate wire checks vary all four mass fields, the weight basis, projected calibration mass and program presence. The synthetic mixtures test adapter consistency only. Historical calibration mode grants no attestation credit. Execution pending.
- Progress: Added 32 mixed assumption cases for strict refusal and conservative digest-backed retention, plus finite half-width overflow at publication across 16 slot configurations. The interval matrix now has 176 cases. Execution pending.
- Progress: The sealed provider matrix crosses attested and verified declarations with three decoding expectations and all eight spec, request and evidence mismatch masks. Checks restored bindings and the exact host verification refusal. Structural decoding alone awards no verified trust. Execution pending.
- Progress: Checked source decoder expectations over 16 target, observation, evaluated status and finite or NaN value cases. Includes exact refusal precedence and unavailable identification. Accepted values must retain their bits. Awaiting checkpoint execution.
- Progress: Malformed diagnostic weights could be treated as missing or normalized into an apparently valid slot. Projection now rejects malformed, repeated, negative, nonfinite or incomplete weights and zero or overflowing totals. Positive weights retain their ratio and an unidentified share alone remains supported. Added nine diagnostic and four structural refusals, preserved structural precedence and adjusted the ratio mutation anchor. This tightens admission for malformed result views. Execution pending.
- Progress: Projection now carries posterior unevaluable mass separately, including nominally identified results. Diagnostic fallback preserves decimal and bit-encoded categories and refuses conflicting result-level scientific weights. Local diagnostics cannot replace global mass. Added isolated and combined failure, invalid mass, scope and conflict checks. Structural payload precedence and existing weight normalization are preserved. Adjusted negative controls and registered isolated graph, multiplicity and spill mutations. Static planning resolved 44 new controls. Execution pending.
- Progress: Rust and Python writers now carry unevaluable mass. Readers retain historical absence as unknown. Nonzero mass uses a scoped 0.6 posterior and distinct metadata section so older direct decoders cannot silently erase it. Model bundles retain their format and use the distinct section for nonzero mass. Legacy distribution admission and stored receipts require explicit complete mass. Updated wire constructors, migration and compatibility documentation together. Downstream Rust literals need the new optional field. Artifact and Python execution pending.
- Progress: Applied the shared completeness guard to prior hydration and Python prior signals alongside the prior-bank and measured-exposure checks introduced with the wire. Unreported historical mass requires reconstruction for complete-posterior reuse. Exposure consumption now rejects summary-only or inconsistent draw tables before indexing. Bank catalog-only compatibility does not establish artifact admission. The Rust bank rejection enum gained IncompletePosterior. Targeted execution pending.
- Progress: Static and temporal result fields now agree with shared posterior sections, preserve unreported values, and display failed mass separately from unidentified and skipped mass. Added model serialization and wrapper checks. Ruff passed. Native execution pending.
- Progress: Sequential credible interval replay now checks convergence, complete mass, encoding and the requested slice before calculating a radius. A summary artifact could previously reach unchecked indexing. Historical unreported mass cannot establish complete interval evidence from a quantity label alone. Helper tests cover malformed shapes and incomplete evidence. End-to-end replay pending.
- Progress: Exercise the graphless validator with complete draws, each missing mass category, unreported mass, nonconvergence and summary-only encoding. Require specific refusals at the consolidated checkpoint.
- Progress: Draw and moment constructors now require explicit zero to report no unevaluable mass. Omission round-trips as unknown. Updated legacy conversion success fixtures to declare complete mass. Native lifecycle tests pending.
- Progress: An absent structural envelope remains valid, while an envelope missing unevaluable mass now fails conversion. Preserved historical subsampling defaults. All 45 response-view tests passed with the installed extension. Native rebuild remains pending.
- Progress: Test omitted and positive unevaluable mass through the Python conversion facade. Document why historical omission cannot establish zero. Ruff passed and native execution awaits the release extension.
- Progress: Addressed additional checkpoint diagnostics. Keep cohort fixture distinctions bit-exact and preserve the original power-of-two slot selection by masking before conversion. Moved uniform-role selection intact and retained the conformal wire tag. Validation pending.
- Progress: Separated projection construction, structural precedence and invalid-mass checks while retaining the same selected test. Made diagnostic equality bit-exact and checked conformal CBOR with equality assertions. Execution pending on the updated sources.
- Progress: Kept the original program and snapshot reads while borrowing the execution. Documented local lint exceptions for owned error callbacks, horizon assembly and the paired prepared result. No admission or numerical changes. Strict Clippy pending.
- Progress: The Python development extension built and all 117 selected posterior, response and ledger tests passed. Checked signed coordinate and row conversions preserve representable values. The earlier release run had 30 failures with outstanding support gates. No assurance receipts were earned.
- Progress: Updated internal PyO3 result shapes and conversions, field order and prepared plan storage. Kept public Python signatures, direct result conversion and existing refusal semantics. Development extension compiled. All-target lint validation pending.
- Progress: Retained the supplier matrix and exact bridge and claim bit masks. Made the benchmark column variant explicit, preserved its NaN payload and moved the test-only export above the test module. Strict workspace check pending.
- Progress: The historical host omits unevaluable mass. Recreated that exact input and required unknown mass after decoding, retaining the original bytes and identity. The corrected development run passed all 1,002 active IO core tests with three ignored. An earlier invocation without the development feature produced 104 failures including the missing build marker.
- Progress: Re-derive each interval from its own basis in reported order. A missing primary or secondary previously truncated later intervals. A three-interval regression removes each basis in turn and checks cardinality, surviving identities and missing-basis refusal. Development execution pending.
- Progress: Require the serialization cause and specific conversion refusal for malformed structural and diagnostic masses. Distinguish graph-dependent results lacking evidence from an explicit zero-residual posterior and verify structural evidence takes precedence. Development execution pending.
- Progress: Extracted the posterior fixture in response to development Clippy. Kept all mass, projection, refusal and status checks intact. The broader internal-feature lint run also reports generated measurement metadata and benchmark issues outside the changed fixtures.
- Progress: Added 16 inspection mismatches across target, identification, inference and snapshot with nonempty controls. Crossed eight domain statuses, evidence subsets, execution and calibration presence in 128 serialized point-bridge cases, including removal of unsupported program and calibration authority and a separate resealed unknown-domain refusal. Development execution pending.
- Progress: Added restored port and transport-set comparisons including provenance, standing, calibration, callback binding, unsupported features and noncanonical inputs. Awaiting development integration tests.
- Progress: Corrected the callback fixture scope after separating refusal cases from the transport-set test. No production change.
- Progress: Added 64 mixture cases and 32 state marginal cases checking parent premises, complete versus undeclared evidence, keyed priors, template binding and independently calculated moments. Live transformations only. Development checkpoint pending.
- Progress: Exercise all 49 nonempty producer and consumer subset combinations over three levels against independent inclusion. Resealed noncanonical levels, empty or blank supports and contradictory bounds require refusal. Pending targeted development check.
- Progress: Crossed all three admissible stored trust states through bytes and checked all six substitutions against an independently retained identity. Added unsupported label and required-feature order and duplicate controls. These tests do not authenticate a self-supplied label. Development run pending.
- Progress: The same caller-supplied class and prior could stand for different member keys. Both v2 obligations and derivation lineages now use the existing sorted LawSet identity. Recompute derived identities and obligations from the declared family. Member order and identical numerical content controls added, targeted run pending.
- Progress: Development checkpoint passed 10,587 library tests (315 skipped) and 29 of 30 selected integrations, including both prior gated loaders. The remaining fixture used an unknown stage. Switched its positive case to CompositionStage::Evidence and retained the offending value as an exact refusal control. Rerun pending.
- Progress: Checked ordinary versus interval readings across four representations and predictive refusal precedence. Added a mixed two-withdrawal replay and resealed each revalidation class substitution for independent refusal checks. These additions follow the current development build and await the next checkpoint.
- Progress: The development run exposed a test requesting the unsupported exact mean of draws. Assert that typed refusal, then check the empirical label and independently weighted mean through DrawsLaw::mean_statement. Rerun pending.
- Progress: Exercise actual claim decoding with distinct semantic digests, absent and null optional programs, independently supplied product and program layers, malformed program and missing required target. A well-formed alternate program is retained for consumer validation. Formatting passed. Native execution is pending the batch.
- Progress: Exercise all 16 ordered pairs of four calibration statuses with test records through native report construction. Compare replay and refuse resealed promotion of the aggregate. This is a comparator fixture, not full source replay. Inspect the exported joint support mask and require exact decision refusal on a withheld coordinate. Development execution pending.
- Progress: The unmodified baseline refused calibration on test records lacking the required validation marker. Added the marker to the three eligible records and kept an unmarked matching record as a negative control. The fixture now covers 25 ordered pairs. Both Bayesian mutations and the other 110 eligible faults were detected. Two calibration controls await a passing baseline.
- Progress: The development extension passed its identity check and 163 Python engineering tests across six suites including fresh-process posterior restoration. One measurement-dependent test was deselected. Native parser execution and joint support refusal passed in the exact profile run.
- Progress: Added an independent severity ordering for all 625 three-point and summary combinations through artifact decoding and response restoration, plus empty, short and long label vectors. The test checks exact labels and typed refusal details. Development execution and refreshed profiles remain pending.
- Progress: Compared canonical layer effect unions and conservation of distinct obligations across generated chains of one to four actual transformation reports. This generator uses one scope and description without discharge evidence. The development run detected both dropped obligations and overwritten effects. Ledger replay now compares the complete outcome directly and both withdrawal controls failed the full and minimized replays as intended.
- Progress: For absent snapshot data require an explicit refused score stage. Compare successful receipt sealing and its version before decoding. Both swapped-planner checks and the legacy-only version control detected their faults. The fresh-score mutation still needs its companion reuse comparison corrected.
- Progress: Compared effective before and after identities directly in the reuse law. The fresh-process changed-snapshot fault was detected by the explicit refusal check and the independent effective-identity comparison.
- Progress: All 36 combinations of arm counts, assignment unit and published interval passed against embedded evidence and the actual development program gate. Additional records use the existing release-record accessor, so their contents are not independently verified here. The curve support control also detected the invalid promotion. The combined development run passed 217 baselines and detected 367 of 373 faults. Together with the earlier 117 kernel detections this leaves six uncredited guard panics in the switchable set.
- Progress: Six directed pairs check the declared basis, source evidence, point, variance, uncalibrated standing, invariant parameter sets and artifact replay. All 30 cross-pair retained identities were refused. Separate source and target substitution controls hit their respective assertions in development.
- Progress: Compiled search over full and partial observations with zero, one and two unresolved assumptions checks retained slots, exact classification, best repair and refusal detail. The development control bypassing the blocking check failed at the intended classification assertion.
- Progress: Anchor generated workflows on an added data snapshot with portable scores and no supplied data. Assert changed effective identity and exact missing-data refusal. Both recalculation checks passed their baselines and caught the mutant incorrectly reusing scores over the new snapshot.
- Progress: The count-fitted interval, temporal prediction, identified-set decision and choice-model baseline tests now inspect real lowered claim kinds. The cases also check posterior or absent uncertainty and the identified-set carrier where applicable. Existing source inspections remain, with runtime markers required for each of the four textual controls. Their mutation runs are pending.
- Progress: Prevent a listed label from entering the readable map or counterfactual sum. Reject ambiguous column and entity bindings and references outside declared tables. Previously accepted ambiguous declarations must now supply unique bindings. Rust and Python checks cover all four fold paths, timed and untimed labels, and disjoint scopes. Both label and table controls were detected at the intended assertions.
- Progress: A secondary comparison missed prior-restricted promotion under generated inputs. Cross all eight status spellings with five partitions and check both identification and evaluation independently of random sampling. Runtime confirmation pending in the consolidated development checkpoint.
- Progress: Crossed five masks and four calibration labels through artifact serialization. The baseline passed and bypassing support hit the intended refusal assertion. The separate five-edit development rerun passed nine distinct baselines and both standing comparisons now detect prior-restricted promotion. All four demand edits triggered compiled and scanner checks.
- Progress: Three paired controls exposed unclassified Rust diagnostics despite translated proof failures. Compare each declared trust transition at constant identity, verify omission across each handoff field, and use the declared dependency variants including previously omitted calibration in generated chains. Rerunning the paired checks is pending.

#### FA-12 Executed property-specific negative controls
Status: [~] · Depends on: FA-9, FA-10, FA-11 · Blocks: FA-13, FA-18, FC-12, M-6

- What: link reviewed properties to executed faults in their production implementations and comparators.
- Why: a self-comparison or a vacuous adapter can pass every generated example.
- Extends: FA-5, FA-8, the adversarial campaign and FC-12 mutation cases.
- Where: existing mutation runner, isolated disposable checkouts, counterexamples and evidence bindings. Share controls only for common properties and implementations, checking adapters separately.
- Done when: pass each baseline and fail the intended assertion for omissions, order, duplicates, associations, graph nodes, weakened admission, elevation, lost obligations, restoration and self-comparison. Reject compile errors, timeouts, unrelated failures and skipped controls. Minimize survivors, repair gaps, rerun and bind the selection, configuration and source. No unexplained survivors.
- Progress: Direct controls and schema runs are underway. Missing runners and surviving controls remain open.
- Isolated diagnostics at d3e5a66c28 confirmed both preference controls with real source substitutions. Swapping [a,b] changes action identity and preserves relation identity. The transport baseline passed and ignoring assumptions failed Rust (absent vs one empty string) and Python (adding _ to [__] for population _), with release LTO disabled and 16 codegen units. All 167 original controls and one additional Kani control triggered diagnostics. Four source-only checks do not establish compiled behavior. Property completeness and receipts remain open.
- Isolated Python comparisons per selector and required consistent exit codes and assertion evidence for pytest and Kani. All 23 runner tests passed. Replaying captured graph outputs distinguished the successful wire-selection bypass from the detected endpoint and dense-order mutations.
- Separated the planted estimator and substituted inference controls after the earlier estimator refusal masked the second check. Both fresh plans now refuse with the intended cause. All 14 affected compiler and preview tests passed. Rust and Kani also independently detected dense graph order retention.
- Rust label and exhaustive graph comparisons detected DAG label erasure. Kani remapping passed that mutation because it precedes wire selection. Added a separate endpoint mutation with a three-node witness. The unmodified Kani harness passed and the mutant failed exactly the destination inverse assertion. Declaration checks passed.
- Replaced the noncompiling double move in the removal-priority mutation with a single first-change selection. The baseline passed, the corrected mutant failed the intended dependency-standing test, and all four const-function mutants were also detected directly. The registry check resolves 644 cases and 424 mutations.
- All 16 translation controls now have passing baselines and detected mutations. The presence proof applies the word specification explicitly. Inverting the encoded bit leaves unsolved goals, and restoring the translation passes. The strict runner was unchanged. Eight further compiled source-sensitive mutations failed their nine intended assertions, and the four syntax visitor mutations failed five checks. Source inspection earns no compiled coverage.
- Of 167 campaign controls selected through identity, standing, claims and revalidation catchers, isolated schemata runs detected 39 Rust and 90 facade mutations. Two further Rust preference switches failed their intended tests after passing baselines, with source-reading sensitivity still to reconcile. The other 36 require separate execution (19 other runners, 12 source-sensitive cases, four const functions and one schema compile error). These diagnostics confer no receipt or general adapter coverage.
- Rejected ambiguous Rust case names, concurrent unrelated failures, abnormal exits and timed-out binaries in combined runs. All 21 adversarial runner tests passed with isolated fixture repositories.
- Corrected the claim-domain oracle after the zero-total-mass counterexample. Default and 2,000-case baselines passed and removing incomplete-search refusal failed the intended assertion. Six additional executed controls detected identity spelling, ordering, repeated assumptions, double adjustment, lost bridge obligations and removal misread as recomputation. Graph-label control still needs its required Kani catcher.
- The direct and schemata mutation paths require all declared catchers to execute. Incomplete runs and Lean compilation failures cannot earn detection credit. All 21 adversarial runner tests passed. Production controls remain in progress.
- Progress: The kernel runner resolves Cargo packages from unique test sources and shares one compiled schema across both libraries. Reject setup panics, mismatched test diagnostics and wrong property markers. Both original comparisons passed. Five switches detected lost names, lost sampling intervals, digest self-comparison, removal counted as renewal and dropped claim dependencies. All 32 combined script tests passed. This is diagnostic evidence only.
- Progress: Bound the runner and selector fixture arguments at each loop iteration for the FA-9 and FA-12 regression tests. Both focused controls and the repository Ruff checks on the changed scripts passed.
- Progress: Reject duplicate mutation IDs, repeated catchers and no-op replacements. Retargeted the artifact kind control to the borrowed label guard while retaining the variant and layout checks. Both declaration tests passed. Execution of the revised mutant is pending.
- Progress: The campaign resolves 648 cases and 435 mutations. The schema planner accepted all five new switches for swapped child roles, missing execution, wrong upstream record or coordinate and blocked transfer. Both packages resolve from their test sources. Passing baselines and assertion-specific detections are still required.
- Progress: Three further controls substitute the supplied program, snapshot or execution for the compiled expectation. A diagnostic must start with the expected property message after the assertion prefix. Reject suffix and quoted-marker false positives. All 20 declaration, runner and schema checks passed including one isolated Git fixture rerun. All eight new switches resolve, with 649 cases and 438 mutations overall. No compiled detection credit yet.
- Progress: Extended the existing kernel runner to integration cases, resolving target and module prefix through the repository suite resolver. Reject unrelated binaries, duplicate executable matches and wrong-module failures. All 15 focused runner checks including mocked Cargo artifact routing and Ruff passed. Live execution awaits the checkpoint.
- Progress: Thirteen additional mutations resolve statically, including outcome omission and replay admission as separate defects. The earlier bootstrap assertion and replay refusal now carry property diagnostics. Campaign validation and schema planning accepted these anchors. Execution and survivor review remain pending.
- Progress: Kernel runners now resolve verification and required target features with the shared Cargo helper. Schema builds batch library packages with matching features. A nested suite regression checks both command paths. All 25 focused Python runner and site execution tests passed. Cargo execution awaits the checkpoint.
- Progress: Added 16 further mutation definitions. Scene trust elevation is injected after canonical validation so a decoder rejection cannot masquerade as detection. Static validation and schema planning accepted the current 675 cases and 467 mutations, with actual detection still outstanding.
- Progress: The comparator control requires the specific inconsistency diagnostic for equal keys and divergent identities. Added a self-comparison mutant, provider evidence bypass and nested units substitution. Static campaign validation and schema planning accepted all 32 newly targeted mutations. Baselines and detection still await execution.
- Progress: Added six controls for malformed assumptions, distribution weights, projected and structural masses, unknown bridge domains and law member assignment. All 38 recent mutations resolve. The build-free token equivalence regression passed for the campaign with 684 cases and 476 mutations. Runtime detection remains pending.
- Progress: The decoder must refuse an unknown trust declaration for exactly that reason. Added a default-to-held mutant alongside post-validation corruption and a retained block label omission. All 40 new mutations resolve statically. Detection is still pending.
- Progress: Cleared inherited switches for textual runs, refused colliding schema switches and moved result publication after checkout validation. The campaign rechecks its source at exit. Nineteen focused Python runner and schema tests passed, including token equivalence. The new disposable-checkout regression remains pending.
- Progress: Added controls for diagnostic conflicts, posterior mass projection and export, conversion admission and stored receipt revalidation. Static planning and case validation resolved 695 cases and 487 mutations. Twenty-seven build-free runner, schema and execution-tool tests passed. Actual mutation execution remains outstanding.
- Progress: The runner rejects mixed module errors, global errors, zero exits with proof diagnostics and Rust failure exits without failing tests. All 28 focused runner and execution tests passed.
- Progress: Added two mutations against production interval replay and bound both to the encoded artifact comparison. Execution and survivor review pending.
- Progress: Python control runs use a checkout-local uv environment and a fresh JUnit report. Require one matching module and test, a consistent exit, and an assertion failure. Reject spoofed stdout, malformed reports, skips and setup errors. Ruff and 18 runner tests passed. Release campaign validation pending.
- Progress: The transport test compares several properties. Only the exact assumption-change assertion now earns detection for omitted assumptions. Verified real pytest and Hypothesis JUnit formatting with a disposable failing fixture. Runner tests and Ruff passed. This probe does not establish a production mutation kill.
- Progress: Added a runner-level regression for fresh temporary reports, missing output on a subsequent invocation and inherited pytest options. Strip injected options and plugin names before execution. Ruff and 19 runner tests passed.
- Progress: The existing schemata runner can select all mutations caught exclusively by kernel tests and fail if any baseline, build exclusion, survivor, missing run or unrelated detector prevents coverage. Static planning resolved 64 mutations across 53 files. All 20 focused runner tests and Ruff passed. Production execution pending.
- Progress: All five Python campaign baselines passed using the installed development extension without setup, release builds or receipt changes. Strict workspace Clippy and formatting passed. The first kernel checkpoint at bacc0f6c36 passed all 52 unmodified cases and reported 64 of 64 detections. Those detections used assertion attribution without a runtime guard witness.
- Progress: Each selected kernel mutant must enter its generated guard and write the matching switch identifier to a fresh per-process path. Reject absent, mismatched and stale hits. A compiled Rust probe distinguished unrelated failures. Guard entry alone does not prove execution of every nested expression. All 26 focused runner and schema checks passed.
- Progress: Added three independent production mutations for retaining duplicate assumptions in ledger registration, omitting the transport from an offer and retaining multiplicities in a handoff. The 256-declaration integration comparator supplies the expected identity relation. All 67 kernel controls resolve statically. Runtime checkpoint pending.
- Progress: At b990897017 the development kernel run passed 53/53 baselines and detected 67/67 mutations with runtime guard witnesses, including three transport controls. Later mass test changes need a rerun. Pre-run resume and reporting now reject stale or orphaned verdicts, invalid detecting cases and overlapping shards. Recovery checks the committed original and exact mutation under an advisory lock in the disposable checkout. All 11 pre-run unit tests passed. No receipt credit.
- Progress: Registered a mutation that stops at the first missing secondary basis. The production restoration test requires the original interval count and order. Campaign validation passed. Runtime detection remains pending the development checkpoint.
- Progress: Added python-dev-mutation for a clean disposable checkout. Rebuild through the engineering wrapper in a private environment, verify native origin and development flavor, require all baseline cases to pass and require a named Python detection even with a Rust companion. All 25 adversarial check tests passed. The wrapper path was mocked in those tests, so runtime mutation execution is still required. No receipts.
- Progress: Added a control that removes estimate kind from the shared full-claim writer. The intended detection is the inverse artifact test comparing two equal grids with opposite estimate kinds. The campaign validates and resolves the engineering suite selector. Execution pending.
- Progress: Added six omission controls with unique test selectors and assertion markers for covariance, ordinary and weighted regression refresh. Campaign integrity passed for 705 cases and 500 mutations. Baseline and mutant execution still pending.
- Progress: Reproduced false attribution when an unrelated assertion starts with a registered marker followed by another identifier component. Kernel failures now require a nonblank marker and an exact diagnostic boundary. Preserved unmarked legacy runner behavior without awarding property-specific verification. All 52 selected runner, schema and resume tests passed.
- Progress: Shared mutation-body detection with the schema runner so context anchors spanning the signature still locate the edited implementation. Nested edits cannot credit a parent merely entered by the same test. Static comparison located 74 of 75 kernel edits directly. Bayesian support weakening is nested and stays indirect. Three focused joins and 52 runner and resume checks passed. Compiler discovery reports 3,946 units with zero index mismatches. Execution remains separately required.
- Progress: Added two distinct mutants for lost row weights and the historical sampling-only chain guard. Campaign validation passed (707 cases, 502 mutations) and all 77 kernel mutations schematize. Execution and assertion attribution pending.
- Progress: Six targeted guards added for variance scale, ledger admission, intermediate overflow, repeated grid positions, endpoint overflow and lost positive shifts. The collapsed-grid case uses a zero center to isolate its assertion. Static campaign checks passed (713 cases, 508 mutations, 83 kernel schemata). Runtime detection remains outstanding.
- Progress: Four omissions target prior and initial-state authority and the shared parent obligation and evidence derivation. Both mixture and state checks must detect shared defects. Static campaign checks passed (719 cases, 512 mutations, 87 kernel schemata). No runtime credit yet.
- Progress: A substring-selected helper could supply a guard hit while the intended assertion failed independently. Require exactly one kernel report for the requested test. Added passing and ignored helper regressions. All 53 runner, schemata and mutation-prerun tests passed.
- Progress: Separate mutants omit member bindings in the prior and collapse obligations while retaining full lineage. Static validation passed for 721 cases and 514 mutations including 89 kernel schemata. Runtime attribution remains pending.
- Progress: Static campaign checks accept 725 cases and 517 mutations. All 92 kernel mutations can be instrumented, including duplicate ranking inputs and both consumers of the shared selection encoder. Execution remains pending.
- Progress: Added mutants for mapping all likelihood rows to the first model, ignoring row weights, omitting sibling support and dropping posterior meaning. Static checks accept 729 cases and 521 mutations, including 96 instrumentable kernel mutations. Detection remains unearned pending execution.
- Progress: Added four omission controls. The period comparison isolates one-hot weight vectors across four horizons and retains the end-to-end experiment assertion separately. All 100 kernel mutations can now be instrumented in 71 files. The campaign has 733 cases and 525 mutations. Execution remains pending.
- Progress: The consolidated development checkpoint passed 8,207 selected tests (5,393 skipped). The first isolated run passed 89 baselines and credited 86 of 100 faults. Replaying all 14 uncredited faults confirmed 12 custom assert messages and two deliberate panics. Verify custom messages against the selected test, location, macro and literal. Converted both panic paths to explicit refusal assertions with typed cause checks retained. All 54 runner tests passed. A new isolated campaign is required.
- Progress: Added five executable faults for granting an exact draw mean, ignoring a patient result identity, admitting duplicate patients, and dropping target parameters or the fold count. Static checks instrument all 105 kernel mutations. Detection pending.
- Progress: Compare both IPW consumers across versions with an identical sorted selection input. An independent mutant reuses the historical construction domain. Older current-question candidates under the v1 calibration domain deliberately do not transfer to v2. Released numerical program replay is unchanged. All 106 kernel controls instrument statically.
- Progress: All 96 baselines passed and 105 of 106 mutations were detected. The outstanding duplicate-weight failure occurred in a helper outside the selected test body. Moved its malformed-input matrix into an independent test and added reversed duplicates and equal duplicates. Kept strict attribution and typed refusals. Rerun pending.
- Progress: At 1ef3b042da the isolated development campaign passed 96 of 96 unmodified cases and detected 106 of 106 kernel mutations across 75 files, including duplicate diagnostic weights and calibration-domain reuse. No compilation fallback or unexecuted mutation. Full workspace formatting and Clippy passed. This covers the kernel subset of 531 declared mutations and earns no release receipts. Other runners and property reconciliation remain open.
- Progress: Separate transport ledger, offer and handoff markers, calibration lineage and holding, snapshot digest and replay refusal. Narrow bootstrap, support and withdrawal diagnostics. Add dense-endpoint substitutions for both graph writers and three faults at the shared standing effect consumer. Full campaign declaration validation and source resolution passed. The 103 kernel cases and 111 mutations await execution.
- Progress: At d4443a7c74 workspace formatting and Clippy passed. All 103 unmodified cases passed and 110 of 111 kernel faults were detected. The shared weakening fault hit the grid check before the summary check and received no credit. Split the fault by output with separate diagnostics. All 112 controls instrument statically. Execution remains required.
- Progress: Fault the native aggregator by consulting only its first scalar and independently remove the consistency check on replay. The marked assertion now checks the exact refusal directly, so an unexpected success cannot be mistaken for an unrelated panic. All 114 kernel mutations instrument statically. Execution pending.
- Progress: At 7b51d0e99b the isolated development campaign passed all 106 unmodified cases and detected all 114 kernel mutations across 77 files, with no fallbacks. Includes separate grid and summary weakening, both mixed calibration faults and both graph storage controls. The 54 runner regression tests passed. Other runner families and live profile reconciliation remain open.
- Progress: The five Python adversarial baselines passed on the checkout's development extension. This diagnostic grants no mutation credit.
- Progress: The transport fault correctly received no credit when the companion Rust baseline refused its stale lockfile. Both standalone locks now include the existing num-rational and num-traits facade edges without version changes. Locked offline metadata passed for the main, adversarial, fuzz, replay and Kani workspaces.
- Progress: The shared mutation runner resolves Cargo binaries and suite aliases, runs one exact selector and requires its own switch hit for Rust, facade and kernel cases. All 57 runner and preflight tests passed. An isolated development diagnostic passed both transport baselines and detected transport_assumptions_ignored in Rust and Python without earning a receipt. Legacy assertion attribution still needs review.
- Progress: Added three kernel mutations targeting the production label checker, including loss of the distinct missing-evidence reason. Static planning accepts all three and finds 490 switchable Rust mutations in 259 files. Execution remains pending.
- Progress: The isolated development build selected 490 switchable Rust faults and 325 unmodified cases. 323 baselines passed. The transport graph and drift input baselines blocked three faults. All 117 kernel controls were detected, including both restored-support assertions across three faults. The runner reported 214 additional legacy detections and 156 unexecuted faults. Legacy diagnostics still require property review. No receipt was earned. The 22 textual Rust edits and mixed-runner campaign are outside this run.
- Progress: Corrected the stale fixed-ceiling expectation. Zero and one bin must return the registered invalid-argument detail and two must pass. Upper limits remain resource-budget dependent. All 18 surface input and both identification tests passed in the development rerun. Applied rustfmt to the identification checks.
- Progress: The contract set and multiset helpers now compare each law result with success and preserve full counterexamples, avoiding an unrelated unwrap panic classification. All 26 contract site tests passed unmodified. Mutated execution remains pending.
- Progress: Replaced broad error checks with typed expectations for prior selection, derivative checks, transport, study ranking and predictive validation. The isolated development rerun of six integration targets passed all 69 selected baselines. It detected the transport-label and empty-window faults and all four contract collection law violations. The PIT-range case still needs assertion attribution.
- Progress: Distinguish admission from a refusal with the wrong reason and check the exact requested grid size in InvalidGrid. Testing one point before zero detected the missing lower bound before the mutant reached zero-length arithmetic. The focused run reported 124 detections across 206 controls, retaining all 87 previous detections there. 82 remained unexecuted. These diagnostics do not establish property coverage by themselves.
- Progress: Two independent guards refuse repeated predictor names. Inverting the first still rejects repeats through the second, and incorrectly rejects distinct names. Compare the successful predictor count directly. The isolated rerun detected that false refusal. This control does not demonstrate admission of duplicates.
- Progress: All 69 selected baselines passed. The focused run retained all 124 previous detections and added 19, including the predictor correction and both drift faults. The remaining 63 of 206 lack accepted execution or assertion evidence. Across the original 490 switchable Rust controls, 387 now have diagnostic detections across runs and 103 remain unresolved. Numerical comparisons retain the existing score tolerance. Production panics remain ineligible.
- Progress: The development integration run passed the weight baselines and detected both retained sampling mask faults and the disabled effective-overlap check. The sampling oracle requires the registered code and detail and retains the display-prefix check.
- Progress: Compared actual support, planning, prior, staleness and data refusals and checked parent ordering. The Rust integration checkpoint detected the invalid ICC, prior multiplier and alpha controls. Removing the empty column guard causes an indexing panic before the expected refusal, which remains uncredited.
- Progress: Used a three-column split source for the trailing-CBOR test so the minimum variable count cannot explain its rejection. Checked typed failures for score, survival, matching and sensitivity inputs. The uplift-bin and matched-treatment guard deletions reached indexing panics and remain unresolved.
- Progress: Compared actual measurement and transport errors, causal header bounds, weight periods and consumer limits. The zero-start latent class mutant still panics inside production and earns no credit. Unsupported discrepancy spelling is checked via the diagnostic text.
- Progress: Checked bridge program mismatches, threshold and level refusals, reweight lengths, measurement transport, zero posterior draws and cross-fit inputs. Kept score and cohort tolerances unchanged. The isolated run detected all listed bridge and reweight faults. Guard deletions for source successes, discrepancy bounds, batch indexes and treatment lengths produced panics and remain unresolved.
- Progress: The development rerun detected retained identity bypass in both loader campaigns, wrong container kind, swapped frozen scores and out-of-table row ids. The sensitivity adapter must report both the registered refusal code and detail for well-formed artifacts of the wrong producer, coordinate or support.
- Progress: Added a nonfinite discrepancy bound and an extra valid treatment row before the existing negative-bound and short-row cases. The instrumented development run reached the intended typed error comparisons and detected both omitted checks without relying on range or indexing panics.
- Progress: Six previously inconclusive controls now trigger their intended checks in the isolated development run. Checked access and subtraction preserve error order and valid arithmetic. Dedicated tests exercise the actual latent-class, matched-set and batch validators alongside the public boundaries. No panic is credited as detection.
- Progress: The runner now verifies the actual assertion location, macro kind and literal property message, including shared helpers and positions shifted by instrumentation. Rechecked 130 prior and six new kernel failure diagnostics against compiled source. All 56 runner tests passed, including spoofed panic, interpolation, sibling and shifted-location controls. Legacy unmarked failures remain a separate attribution gap.
- Progress: Bound 380 captured Rust and facade failures to actual assertion macros, including shared test modules and proptest locations. Reject forged diagnostics, unresolved locations and failed embedded-source discovery. All 62 runner and standing tests passed. Macro location does not establish a property-specific kill.
- Progress: A failing legacy case cannot hide a surviving marked property. Enforce all required markers in live and resumed runs, recorded selections and surface standing, including carries. Before the merge the stricter check left all 341 in-scope surface states unchanged. All 78 post-merge runner, standing and digest tests passed.
- Progress: Only an ordinary proof failure can count as a Lean detection. The targeted diagnostic regression rejects exit codes 2, 124, 137 and termination by signal even with an apparent proof failure.
- Progress: Replaying 24 passing baselines and their edited diagnostics found matching failures for all 22 textual edits. Four controls previously rejected custom scanner labels. Require the source assertion literal and reject interpolation-only or unrelated messages. All 67 runner tests passed. Textual edits lack switch-hit proof.
- Progress: Replaced an implicit panic and custom property messages with direct checks of retained expectation presence and the forbidden Bound outcome. Rust and Kani baselines passed. Both checks rejected missing-expectation trust and skipped payload comparison in the private development rerun.
- Progress: The old Kani loader check survived skipped binding because success and callback entry could both be true. Preserve arbitrary short-input digest checks and compare symbolic 32-byte presentations against every retained digest at callback entry and on return. Check forwarded bytes. All seven affected Rust and Kani baselines passed and all four rerun mutations failed at the expected checks. Together with six unaffected detections this covers ten Kani-related controls. The proof record now describes the abstraction. No receipts earned.
- Progress: All 19 translated controls passed their baselines and triggered every assigned comparison across the initial run and three paired reruns. The handoff omission, ignored numerical cause and restored trust edits now fail in both Lean and Rust. The mixed transport-assumption edit passed both unchanged baselines and triggered the Rust identity comparison and the marked Python assertion in a private development build. These are diagnostic runs without runtime switch-hit proof or earned receipts. Live execution links, limitation bindings and consolidated validation remain pending before closure.

#### FA-13 Composition declaration and admission correspondence
Status: [ ] · Depends on: FA-4, FA-9, FA-12 · Required for completion: BE-12a · Required before assurance: BE-12b, BE-14 · Blocks: FA-14, FA-17, FA-18, FC-8 and FC-12 assurance, M-6, DL-12 assurance

- What: verify extraction of declared premise supplies, effects and admission facts from compiler-produced units.
- Why: the translated kernel trusts its input facts.
- Extends: composition.admission_kernel, FC-8 port evidence and FC-12 preservation.
- Where: declaration adapters, translated admission decisions and generated composition replay.
- Done when: independently compare extracted facts and accepted and refused transitions across discovered law families. Changing an input supply, effect or premise must fail after regeneration. Bind proof and production replay separately.
- Progress: planned.

#### FA-14 Obligation discharge and evidence conservation
Status: [ ] · Depends on: FA-13, FA-9 · Required for completion: BE-12a · Required before assurance: BE-12b, BE-14 · Blocks: FA-17, FA-18, FC-8 and FC-11 assurance, M-6

- What: relate symbolic obligation history to concrete normalization, evidence identity and discharge.
- Why: membership alone cannot establish that the required evidence licensed a discharge.
- Extends: FA-4, FC-8 and FC-11.
- Where: composition semantics, production premise discharge and retained evidence inspection.
- Done when: prove conservation across arbitrary admitted sequences, compare normalized concrete obligations, and refuse wrong evidence, premature discharge, lost dependencies and continuation after terminal results. Replay compiled examples and mutate each refusal.
- Progress: planned.

#### FA-15 Ledger dependence and double-counting correctness
Status: [ ] · Depends on: FA-5, FA-9 · Required for completion: BE-12a · Required before assurance: BE-12b, BE-14 · Blocks: FA-17, FA-18, FC-6, FC-10 and FC-11 assurance, M-6

- What: model observation identity, mass, overlap, dependence and parent relations.
- Why: the current state machine cannot express several production double-counting refusals.
- Extends: ledger.machine_invariants, ledger.machine_traces, FC-6 refresh, FC-10 continuation and FC-11 inspection.
- Where: ledger model, trace generator and production ledger runner.
- Done when: prove conservation and refusal invariants, replay valid joins and dependent or overlapping histories, and detect missing parents, duplicated mass and erased dependencies. Bind the generated alphabet, bounds and executed transitions.
- Progress: planned.

#### FA-16 Artifact acceptance and authority correspondence
Status: [ ] · Depends on: FA-6, FA-9, FA-10, FA-11 · Required for completion: BE-12a · Required before assurance: BE-12b, BE-14 · Blocks: FA-18, FC-5, FC-6 and FC-11 assurance, M-6

- What: verify loader bindings, semantic acceptance and restored authority across discovered artifact families.
- Why: structural loader checks alone cannot establish ordering or correctness of runtime comparisons.
- Extends: W-11, FA-6, FC-5 reuse, FC-6 refresh and FC-11 inspection.
- Where: retained loader discovery, translated checks where feasible and real artifact loaders.
- Done when: exercise independent expectations, wrong bytes, wrong parent, stale scope, historical forms and matching restoration. Mutate binding order and authority recovery. Demonstrate rejection before unauthorized use and retain scoped evidence per family.
- Progress: planned.

#### FA-17 Measurement transfer and composed error correctness
Status: [ ] · Depends on: FA-13, FA-14, FA-15, FA-9 · Required for completion: BE-12a · Required before assurance: BE-12b, BE-14 · Blocks: FA-18, FC-8 and FC-12 assurance, M-6

- What: discharge transfer and join inequalities for applicable law families, including numerical and confidence accounting.
- Why: a mathematical bound conditional on unverified transfer premises cannot justify a reported chain error.
- Extends: composition.unit_evidence, FC-8 decision evidence and FC-12 preservation.
- Where: compiled unit measurement records, law transfer proofs, planner selection and result reporting.
- Done when: preserve individual measurements, compose conservative errors only under checked assumptions and withhold unsupported bounds. Exercise dependence, terminal resets, overflow, tiny scales and missing premises. Detect a dropped contribution or understated error against an independent reference.
- Progress: planned.

#### FA-18 Replay completeness and production correspondence
Status: [ ] · Depends on: FA-5, FA-12–17, FA-9 · Required for completion: BE-12a · Required before assurance: BE-12b, BE-14 · Blocks: FC-12 assurance, M-6

- What: reconcile model transitions and refusals with production operations, generated inputs, exact selectors and current receipts.
- Why: finite replay can miss an operation or compare an unexecuted path.
- Extends: FA-5 replay bindings and FC-12 compiler coverage.
- Where: existing replay registry, generators, production runners and formal receipts. Derive scope from compiled units and operation records.
- Done when: report uncovered transitions, explicit bounds and residual assumptions. Removing a transition, changing a refusal, skipping an adapter or substituting a fixture fails the check. Regenerate and execute every applicable replay and renew affected receipts.
- Progress: planned.

### 5.17 Build efficiency (BE)

D16, D21 and D22 apply throughout. Start BE-1 now. Use BE-3 as soon as the focused
loop is faster. Keep one heavy job at a time and a bounded target directory outside
the checkout per worktree (section 2.4). Never read this worklist from tooling.
Use the inventory to choose changes. For an investigation that finds no worthwhile
change, record the comparison and retain the simpler implementation. That disposition
cannot waive a scientific check, a shared implementation requirement or the group exit.

```text
BE-1 -> BE-2 -> BE-4 -> BE-5                     standing refresh
BE-1 -> BE-3 -> BE-15                            edit and test
C-14, C-30, C-31, C-38 -> BE-7 -> P-8 -> P-27    execution
Y-16a -> BE-8 -> Y-16b -> BE-9 -> Y-14, Y-16     Python
BE-7, C-54 -> BE-10 -> C-55, C-56 -> Y-10       measurement
BE-12a -> BE-12b -> BE-14 -> BE-16 -> BE-17      before affected assurance
```

Arrows show selected dependencies. The item fields give the full set. Recheck each
landed change against BE-1 and report cumulative savings at the integration and freeze
checkpoints. Exit requires material, repeatable gains in both release and development
workflows, with the same capabilities and assurance. Keep the durable rules in ADR 0011
when adopted and the measurements in the benchmark suite after BR-10.

### BE-1 Reproducible build benchmarks
Status: `[~]` · Depends on: none · Blocks: BE-2, BE-3
- What: measure cold Rust release and the release Python wheel, then repeat with only third-party dependencies warm. Separate native compilation, final optimization and linking where tooling permits. Measure focused Rust tests, engineering compilation, the engineering extension and a representative evidence target without earning.
- Why: D22. Separate the cost of a full distribution from what a contributor waits for after an edit.
- Extends: `benchmarks/performance/README.md`, `scripts/test.sh`, Cargo timings and the pinned recipes in `assurance/nix/`.
- Where: add a driver under `benchmarks/performance/` for the missing repeatable edits. Use disposable sources and the existing lane commands.
- Done when: repeat a no-op, facade body, numerical kernel, native binding, codec and generator-driven standing edit. Record patches, commit, host, toolchain, features, profile, jobs, cache state, wall and CPU time, peak memory, artifact sizes, rebuilt units and critical path. Publish medians and spread over at least three equivalent runs. Set thresholds for meaningful gains above the measured noise before comparing changes. Aim to halve the focused edit cycle. Never add overlapping crate durations.
- Progress: driver `benchmarks/performance/build_bench.py` with scenarios in `build_scenarios.toml`; baseline (N=3, 8 jobs, M1 Max) in `benchmarks/performance/build/baseline.jsonl` and `summary.md`, after-change runs in `integrated.jsonl`. Records carry patch, commit, host, toolchain, features, profile, jobs, cache, wall, CPU, peak RSS, artifact sizes, every rebuilt unit's duration and a span-bounded critical path; threshold rule in the performance README. Baseline: cold release 273 s, third-party-warm 229 s; wheel 624/570 s; engineering compile cold 484 s, facade edit 167 s, codec 320 s; focused facade edit 67 s. Remaining: the evidence-target workload (disabled, unmeasured) and separating final optimization and linking from native compilation.


### BE-2 Compilation and invalidation inventory
Status: `[~]` · Depends on: BE-1 · Blocks: BE-4, BE-5, BE-6, BE-7, BE-8, BE-11, BE-12a, BE-15, M-3
- What: compare observed rebuilds with Cargo dependencies, compiled operations, item bindings and affected entry, boundary and format surfaces. Separate parsing, macro expansion, generic instances, code generation and linking on expensive units.
- Why: find where a small edit repeats unrelated work. Evidence reachability alone cannot establish that an object is reusable.
- Extends: BE-1 reports, `scripts/evidence_links.py`, `scripts/surfaces.py` and the compiler inventory in `assurance/nix/evidence-target.nix`.
- Where: derive the report beside the build benchmarks. Keep optional profiling separate from pinned timings.
- Done when: explain the critical path and largest rebuilds for each scenario, rank candidates by measured cost and edit frequency, and identify the tests, pins and records each candidate touches. Maintain no second dependency registry.
- Progress: `build_bench.py inventory` derives critical paths, largest rebuilds and edit cost weighted by commit frequency from results, `cargo metadata` and `git log` (no second registry). Ranking: facade edits (2621 commits since 2026-09-18) and io-core edits (912) dominate; standing refreshes are rare (57). Largest units: estimate's unit-test harness at opt-level 2 (191–244 s, full-lane critical path after io-core edits), the facade harness (127 s) and binding harness (92 s) on facade edits, `antecedent-design` at one codegen unit (174 s of release), the wheel's LTO link (310–340 s). Release-profile changes touch the root `Cargo.toml`, which is in every record's shared fingerprint. Remaining: the phase profile (parsing, expansion, instantiation, codegen, link) of those units, and writing the candidate table into the inventory report.


### BE-3 Fast focused engineering builds
Status: `[~]` · Depends on: BE-1 · Blocks: BE-15
- What: try incremental reuse within one worktree, stable feature selections and focused target builds. Compare a Rust-only edit, a native edit and alternating Rust and Python tests.
- Why: return savings while the scientific implementation is still changing.
- Extends: the dev lane and engineering extension in `scripts/test.sh`, `scripts/native_build_identity.py` and `docs/guides/test-performance.md`.
- Where: keep selection and receipts in the existing runner. Bound disk use and document pruning.
- Done when: land the faster repeatable loop with the same selected tests. A changed native input, feature or checkout cannot silently use a stale extension. Compare a fresh build and a warm run. Preserve full engineering coverage and pinned earning profiles.
- Progress: landed: one recipe in every lane (dependency opt-level pin, engineering config for `dev`/`rust`/docs/integration), facade selections add the binding package so every unit matches the full lane (focused run after the full lane: 0 recompiles, was 65), orchestration crates compile incrementally in local lanes (CI and Nix pin `CARGO_INCREMENTAL=0`), native stamp schema 2 with flavor, recipe, profile environment, examples and out-of-tree includes; changed source or environment refuses `python-test`. Focused facade edit 67 → 19 s (incremental), codec 187 → 141 s, kernel 203 → 173 s, warm no-op 8.5 → 3.8 s. Full lane passed 19,765 tests and Python 10,640 before incremental; focused suite passes with it. Remaining: full-lane and Python runs with incremental, its full-lane edit timings, and the base side of the lane-switching comparison.


### BE-4 Compact generated standing and lookup data
Status: `[ ]` · Depends on: BE-2 · Blocks: BE-5
- What: prototype compact sorted indexes and pooled strings for measurement standing first. Extend to surface and matrix data only where measured. Preserve typed reason constants, executable specifications and the pure admission rule.
- Why: reduce Rust parsing and code generation for derived data.
- Extends: `scripts/generate_support_matrix_docs.py`, `scripts/surfaces.py` and `scripts/check_generated.py`.
- Where: `crates/antecedent-io-core/src/release_standing.rs` and `crates/antecedent/src/support/matrix_data/compiled.rs`.
- Done when: regenerate twice identically, compare every lookup including missing keys and exact refusal details in both build modes, preserve allocation and lookup behavior, and report build and artifact deltas. Keep one generated source of truth.
- Progress: not started. Inventory weighting shows measurement standing changes in 57 commits against 2621 facade and 912 io-core edits; next is timing io-core with the tables stubbed to decide between a compact form and recording the comparison.


### BE-5 Keep standing refreshes out of scientific recompilation
Status: `[~]` · Depends on: BE-2, BE-4 · Blocks: W-4, BE-16
- What: move the concrete immutable standing data as late in assembly as the existing gate permits. Keep checks at each required publication and decode boundary. No replaceable database or new verdict source.
- Why: evidence refreshes recur throughout development and after the freeze.
- Extends: BE-4, `antecedent_core::support_gate`, `antecedent-io-core/src/{release_standing,unit_support,container}.rs` under `crates/` and facade support lookup.
- Where: run the BE-1 generator edit through both the Rust and Python products.
- Done when: exercise current, missing and flagged records. Release refuses and development reports the same reasons as before. Scientific identity stays fixed. Show which numerical units stayed fresh and justify every remaining rebuild. Demonstrate that stale standing cannot survive a refresh.
- Progress: entry-point surface tables (`ENTRY_GROUPS`, `UNIT_ENTRIES`) moved to `crates/antecedent/data/surface_entries.rs`, read by the facade gate; formats stay at the io-core decode boundary in `surface_formats.rs`; generator writes only on change; refusal order kept (measurement, then entry group). Surface refresh: engineering 307 → 162 s (209 → 110 units), release 203 → 99 s (1 unit), numerical crates fresh. Measurement standing, coverage records and unit status stay in io-core: results built in estimate, design, validate and io publish `measurement()` from them, and contract verification checks retained calibration slots against shipped records at decode. Remaining: Python-product run of the generator edit, the stale-standing-cannot-survive demonstration, and regenerating the surface tables, which were already stale against current records.


### BE-6 Reduce repeated compiler work
Status: `[ ]` · Depends on: BE-2 · Blocks: BE-14
- What: use BE-2 to move repeated generic orchestration into shared concrete bodies. Inspect serialization, conversion, errors and generated wrappers before numerical kernels.
- Why: remove repeated instantiations with no scientific benefit.
- Extends: the measured call sites in `crates/` and `python/src/` and the paired benchmarks under `benchmarks/performance/`.
- Where: choose one high-cost family first and record its actual symbols and source paths.
- Done when: compare instance counts and build times. Check numerical bits, refusals, allocations, wire bytes and default user-path latency. Retain specialization where it earns its cost.
- Progress: not started; needs the BE-2 phase profile and mono-item statistics of the facade, binding and estimate harnesses.


### BE-7 Share compiled operation execution
Status: `[ ]` · Depends on: BE-2, C-14, C-30, C-31, C-38 · Required for completion: CC-3, CC-6 · Blocks: C-64, C-67, X-11, X-14, P-5, P-6, P-7, P-8, P-12, P-15, P-17, P-18, P-19, P-27, BE-9, BE-10, BE-12b, BE-13, M-3
- What: factor repeated input resolution, resource checks, retention, recalculation and result assembly out of operation bodies where contracts agree. Use the existing graph and pure admission functions.
- Why: D4, D16, D21 and D22. A new combination should cost no new executor.
- Extends: `crates/antecedent/src/analysis/{law_plan.rs,execute/,prepared/}` and the C-38 specifications.
- Where: demonstrate on existing nowcast and reconciliation before integrating stacking. Use CC-3 and CC-6 cases for sealed choices and reuse.
- Done when: every plan step and the standalone nowcast and law-reconciliation routes run on the shared runner (D37: the standalone routes take the plan's identities, quotes and refusal shape, and law reconciliation gains admission); plan steps keep equal identities, bytes, diagnostics and work quotes; admission of every step is one pure call outside its body; units are stamped one way. Exercise cancellation, changed inputs and deterministic replay. Measure the edit cost before requiring it of new integrations. P-27 tests the completed graph later.
- Progress: the shared runner (`law_plan/runner.rs`) carries every plan step; stack and roll-forward admission, unit stamping, two stack lease mappings and the standalone routes remain.

### BE-8 Share retained native preparation
Status: `[~]` · Depends on: BE-2, Y-16a · Blocks: Y-16b, BE-9, M-3
- What: compare conversions, execution contexts, preparation, refusal translation and inspection across retained programs. Share repeated code while preserving concrete results, borrowed arrays and object lifetimes.
- Why: prevent each new root declaration from duplicating PyO3 machinery.
- Extends: Y-16a, `docs/architecture/preparation-audit.md`, `python/src/prepared_api/` and `python/antecedent/_preparation.py`.
- Where: start with two retained families with different input and result types.
- Done when: both use the same common preparation code. Fresh and repeated calls agree with the family APIs, live checks still run, and native edit and release timings are reported.
- Progress: shared retained preparation in `python/src/retained_program.rs` used by seven retained families (net −88 lines); clippy clean and the affected Python tests pass. Remaining: native edit and release timings against the baseline (native-binding edit baseline: 58 s extension, 70 s engineering).


### BE-9 One native bridge for compositions
Status: `[ ]` · Depends on: BE-7, BE-8, Y-16b, C-31, C-38 · Blocks: Y-11, Y-12, Y-14, Y-16, BE-13, M-3
- What: extend root preparation to lower reachable declarations once and call the existing graph compiler. Preserve typed refusals, ordering, review and graph identities.
- Why: D4 and D22. Python convenience APIs must not create pair-specific native implementations.
- Extends: `python/antecedent/law_plan.py`, `python/src/nowcast_api.rs` and the Y-16b interface.
- Where: exercise an existing shared producer and two consumers, then a different compatible producer.
- Done when: a new combination of existing operations runs without a new PyO3 entry, adapter or Rust executor. The producer executes once per run. Compare inspection, refusal and replay in both languages. Reserve the full mixed study for Y-14.

### BE-10 One measurement trail traversal
Status: `[ ]` · Depends on: BE-7, C-54 · Blocks: C-55, C-56, C-57, C-61, Y-10, BE-12b, BE-16, M-3
- What: build and project the C-54 trail once over contributing operations. Keep run-dependent entries explicit and evaluate live standing at the required point.
- Why: D15. The number of result types must not multiply trail implementations.
- Extends: `crates/antecedent-io-core/src/unit_measurement.rs`, the C-54 type and BE-7.
- Where: use a shared input and a run-dependent node in the existing plan tests.
- Done when: the shared traversal preserves contributing records, limits, applicability and breaks in standing. Test missing and flagged inputs. No chain earns a record and measurement content never changes a result.

### BE-11 Narrow numerical dependencies on artifacts
Status: `[ ]` · Depends on: BE-2, C-14 · Blocks: BE-12b, BE-14
- What: trace estimator and design imports of container, codec and standing code. Move conversion to existing adapters where possible, keeping wire ownership, retained authority and computational declarations distinct.
- Why: avoid recompiling numerical work for unrelated reader edits.
- Extends: `crates/antecedent-{estimate,design,io-core,io}/` and `scripts/check_retained_artifact_loaders.py`.
- Where: start with the narrowest measured estimator dependency. Preserve the expecting loaders and versioned wire types.
- Done when: compare the codec-edit rebuild set and boundary surfaces, replay old bytes, reject wrong identities and verify unchanged numerical results. Document unavoidable dependencies.

### BE-12a Identify pure production boundaries
Status: `[ ]` · Depends on: BE-2, FA-1, FA-4, M-3 · Blocks: FA-13, FA-14, FA-15, FA-16, FA-17, FA-18, BE-12b, M-6
- What: map actual admission, identity, obligation and standing functions to extraction roots, production callers and bound inputs before moving code.
- Why: D20 and D21. Keep the checked functions small and shared with execution.
- Extends: FA-1, FA-4, `assurance/proofs/` and `crates/antecedent-contract/src/`.
- Where: identify the affected FA and FC checks per proposed change. Retain the current boundary where no smaller one is sound.
- Done when: agree the production paths and negative controls with the relevant proof work. No parallel model replaces production correspondence.

### BE-12b Validate the production boundaries
Status: `[ ]` · Depends on: BE-12a, BE-7, BE-10, BE-11, BE-13 · Blocks: V-6, FC-12, FA-13, FA-14, FA-15, FA-16, FA-17, FA-18, BE-14, M-7
- What: check the resulting extraction and dependency closure on the integrated implementation before final assurance.
- Why: prevent a build optimization from moving a decision outside the checked code.
- Extends: BE-12a, `assurance/proofs.py`, the production paths specified in FA-13 through FA-18 (their final checks follow this milestone) and the FC route inventory.
- Where: use focused extraction, replay and seeded faults for changed paths. Leave earning to the scheduled lanes.
- Done when: show which production functions ran, which changed inputs trigger checks and which unrelated edits stay local. Recheck affected cases after any later move in BE-14.

### BE-13 Consolidate after mixed-study integration
Status: `[ ]` · Depends on: BE-7, BE-9, C-40, C-42, P-27, Y-14, Y-16 · Blocks: BE-12b, BE-14, M-7
- What: revisit the BE-2 duplication inventory after P-27 and Y-14. Remove residual pair-specific execution, binding and inspection code. Retain required compatibility wrappers over the same implementation.
- Why: D16 and D22. Generalize before deciding where to split compilation.
- Extends: C-35, C-36, C-40, C-42, `docs/architecture/preparation-audit.md` and `scripts/gate_compiled_path.py`.
- Where: trace the mixed study through the facade and native bindings, then substitute a compatible producer.
- Done when: both studies use the shared paths. Existing API signatures, review requirements, identities and replay bytes survive. Report native and Rust compilation deltas and justify remaining specializations.

### BE-14 Restructure remaining expensive compilation units
Status: `[ ]` · Depends on: BE-6, BE-11, BE-12b, BE-13 · Blocks: W-4, W-9, W-10, V-6, FC-12, FA-13, FA-14, FA-15, FA-16, FA-17, FA-18, BE-16, M-7
- What: use fresh measurements to evaluate independent compilation of remaining bottlenecks. Compare the benefit with metadata, linking, API, extraction and surface costs. No mandatory crate split.
- Why: reduce the critical path and the cost of representative edits after duplication is removed.
- Extends: BE-2, `Cargo.toml`, `scripts/surfaces.py`, the compiled-path audit and the existing public API snapshots.
- Where: prototype one measured boundary at a time. Update affected generators, manifests, tests and proof bindings with each landed move.
- Done when: keep only repeatable improvements with compatible release and development products. Recheck BE-12b cases, affected evidence bindings and runtime baselines. Explain the decision for each remaining bottleneck.

### BE-15 Reduce duplicate test and evidence builds
Status: `[~]` · Depends on: BE-2, BE-3 · Blocks: BE-16, M-7
- What: compare duplicate library harnesses, compatible target batches and compilation in mutation worktrees. Land engineering reuse independently. Keep fresh workspace inventory in pinned builds unless equivalent target-specific inventory and isolation are demonstrated.
- Why: reduce repeated compilation without transferring evidence credit.
- Extends: `scripts/test.sh`, `scripts/consolidate_tests.py`, `scripts/_measurement_build_cache.py` and `assurance/nix/evidence-target.nix`.
- Where: compare selected binaries, test ownership, inventory and receipts for a representative batch. Never move cited tests without tracing their readers.
- Done when: identical selection and provenance survive. Changed inputs, stale caches and wrong targets fail closed. Report engineering and sandbox costs separately. Keep the existing earning recipe if equivalence is unproven.
- Progress: engineering test binaries folded 232 → 132 through `consolidate_tests.py` with pin detection; 9,020 normalized test names identical; cited binaries kept. Result: rebuilt units −17 to −31%, CPU −4% on warm edits, test-binary disk 11.2 → 10.6 GB, no wall-time gain. Mutation schemata batching studied: 13 → 8 invocations resolves the same 57 units, so the existing build was kept. Remaining: Nix sandbox costs reported separately.


### BE-16 Establish final performance baselines
Status: `[ ]` · Depends on: BE-5, BE-10, BE-14, BE-15 · Blocks: V-5, BE-17, M-7
- What: repeat BE-1 on the integrated tree and compare with the starting commit under identical conditions. Separate the cost of new capabilities using paired revisions with the same science.
- Why: D22. Demonstrate that contributors and release builders both benefit.
- Extends: the BE-1 driver, `benchmarks/performance/`, `scripts/bench_regression.py` and default user-path comparisons.
- Where: publish the repeatable commands, raw results, noise thresholds and accepted baselines beside the existing benchmarks.
- Done when: meet the predeclared release and development thresholds. Include the wheel, warm edits, generated refresh, test selection, memory and disk costs. Explain any regressions and resolve material runtime, allocation or correctness regressions. Add a repeatable comparison for future changes.

### BE-17 Check readiness before affected evidence work
Status: `[ ]` · Depends on: BE-16 · Required for completion: W-4, W-9, W-10, V-5, V-6 · Blocks: C-62, V-7, V-11, AL-3, AL-4, AL-5, M-7
- What: review the final diff against the BE-2 inventory. List affected production paths, surfaces, tests, generated data, proof inputs and records requiring review, carry or re-earn.
- Why: D19. Avoid changing a bound input between trace and earn.
- Extends: section 2.4, `scripts/check_generated.py`, `scripts/gate_compiled_path.py`, `scripts/check_test_registry.py` and the existing dependency and receipt checks.
- Where: use the stable commit for each affected scope. Record the engineering checks and the separate freeze decision. Reopen the affected checks if their inputs change.
- Done when: builds, engineering checks, applicable formal checks, snapshots and reviewed pins agree with the intended inputs. No new evidence earn or carry is a prerequisite. This checkpoint grants no credit and does not authorize an earn.

### 5.18 Decision programs (DN)

Not a roadmap deliverable for this release, and not an exit condition in appendix B. The decision layer ranks a menu one agent has already listed, under an exposure fixed before the choice. These items add the programs that search a feasible set, carry the exposure the choice creates, value a later menu, and return a game or a match as a decision. Each result is a `DecisionResult` (`crates/antecedent-design/src/decision_standing.rs`, `python/antecedent/_decision_result.py`). Sensitivity, EVSI, reliability and replay then read it through the routes they already have. Partial pooling of preferences, and proposing which question to put to a stakeholder, stay excluded (`docs/architecture/decision-layer.md`).

```text
DN-3 -> DN-1 -> DN-2 ----+
DN-3 -> DN-9 -> DN-10 ---+-> DN-11
DN-8 -> DN-9             |
DN-1 -> DN-10 -----------+
DN-4 -> DN-5
DN-6 -> DN-7
DN-10 -> DN-7
```

Exit: an identified effect, a per-agent preference profile, a declared feasible set and a declared solution concept combine into one decision. A quantity identified under no interference is refused inside an allocation or a match. Several equilibria are reported as a set. Replay recomputes the choice from the quantities and the declaration.

### DN-1 Optimized choice under constraints
Status: `[ ]` · Depends on: DN-3, M-3 · Blocks: DN-2, DN-10
- What: compile a declared feasible set (budget, capacity, eligibility) whose objective is a decision-contract utility, and return the optimum. On means and an affine objective the optimum is exact. On aligned joint draws, return the set of optima when the argmax is set-valued. A candidate that was not generated from the declared constraints is not a result.
- Why: `docs/guides/shared-budget-allocation.md` compares nine handwritten allocations and excludes those over a cap. The guide states that this is a finite comparison, not an optimizer over unlisted allocations. The optimizer is the missing program.
- Extends: `DecisionContract` and `HardConstraint` in `crates/antecedent-design/src/decision_contract.rs`; evaluation in `crates/antecedent-design/src/decision_eval.rs`; the compiled decision program in `crates/antecedent/src/analysis/execute/compile_decision_program.rs`. The shared-budget example stays a caller of this program. New: the feasible-set declaration, because a list of `Action`s is not a constraint system.
- Where: design crate beside `decision_contract.rs`; lowering as another `DecisionProgram` in `crates/antecedent/src/planner/lowered/decision.rs`; Python on `antecedent.decision`; the example in `examples/python/shared_budget_allocation.py`.
- Done when: the nine-allocation budget fixture selects `a1-b1` and excludes `a2-b2` without the caller listing the nine actions; a set in which every generated action is infeasible returns `no_admissible_action`; a draw law whose argmax is not unique returns the set and chooses nothing; an action outside the generated set cannot be selected; replay recomputes the same set. Common acceptance for a new operation (section 5) applies.
- Notes: enumeration of a declared finite set is the method. Continuous or unlisted allocations stay out. Costs stay declared inputs.

### DN-2 Shadow prices
Status: `[ ]` · Depends on: DN-1 · Blocks: DN-11
- What: for each binding constraint of a compiled feasible set, report the change in decision value from relaxing that constraint by one declared unit. The shadow price is a derived quantity with the contract's utility units, the constraint id and the source standing.
- Why: the trade-off routes already report the threshold at which the chosen action switches (`docs/preference-decisions.md`). A budget or a capacity needs the same kind of switch, on the constraint rather than on a preference weight.
- Extends: the feasible-set result of DN-1 and the inverse-query switch (`crates/antecedent/src/analysis/inverse_query.rs`). A shadow price is a derived coordinate, not a new claim family (`antecedent-contract` `quantity.rs`).
- Where: beside the DN-1 kernel; Python on the same decision result; a reader in `docs/decisions.md`.
- Done when: on the shared-budget fixture the shadow price of the three-dollar cap is the value of `a2-b2` minus `a1-b1` when that difference is the binding trade, and zero when the cap does not bind; a one-unit relaxation that does not change the optimum reports zero; the price carries the utility units and the constraint id through export and replay; a nonlinear objective refuses a price it cannot derive, by name.
- Notes: the price is a claim about the declared set. It is not a market price and not a sampling interval.

### DN-3 Exposure owned by the decision
Status: `[ ]` · Depends on: M-3 · Blocks: DN-1, DN-9
- What: a decision that chooses an allocation, a match or any action whose consequences depend on who else is chosen declares an exposure map from the whole choice to the units it affects. A quantity identified under `no_between_unit_interference` is refused when the map says units interfere. A quantity identified under `bounded_spillover` may enter only inside its declared bias bound. `unspecified` stays a refusal.
- Why: interference today is a premise of the study, checked before the choice (`crates/antecedent/src/decision_evidence.rs`, `docs/decision-evidence.md`). An allocation creates the exposure. Reusing a no-interference effect inside it would answer a different question.
- Extends: the exposure declaration in `decision_evidence.rs` and the decision program's source check in `crates/antecedent/src/analysis/execute/compile_decision_program.rs`. Identification repair (`antecedent.repair`) already names a study that would identify a missing quantity; the refusal points at that study when one is proposed. New: the map from a choice to an exposure, because a study-level flag cannot name an exposure the choice creates.
- Where: `decision_evidence.rs`; the compile-time demand in `compile_preference` / `compile_decision_program.rs`; Python on `decision.Contract`; a section in `docs/decision-evidence.md`.
- Done when: a contract whose actions are doses for two outcomes refuses a pair of no-interference response curves until the caller declares the joint exposure or declares that the outcomes do not interfere; a bounded-spillover quantity outside its bias bound refuses; a within-unit action with a declared empty interference map evaluates as it does now; replay binds the map into the decision identity.
- Notes: DN-1 and DN-9 depend on this so they cannot select an action under the wrong exposure. A single-unit action with no between-unit path keeps today's check.

### DN-4 Multi-step decisions
Status: `[ ]` · Depends on: M-3 · Blocks: DN-5
- What: a declared tree of decision contracts. The actions at a node may be contracts of later nodes. The value of an early action is the value of the continuation it leaves open, under the same criterion as the leaf contracts. Information sets are signals the design ranker already accepts.
- Why: `docs/architecture/decision-layer.md` excludes "chains of decisions in which one choice changes the options of a later one." Stop, continue or run longer is a flat three-action contract (`docs/tutorials/decide-under-uncertainty.md`). The continuation value is the missing object.
- Extends: `DecisionContract` and `DecisionResult`. The tree is a parent program over child decision programs, the same shape as a compiled preference decision over several studies (`crates/antecedent/src/analysis/execute/compile_preference.rs`). New: the tree declaration. Edit the exclusion paragraph so this chain is in scope and the other two exclusions remain.
- Where: design crate beside `decision_contract.rs`; lowering beside `planner/lowered/decision.rs`; Python on `antecedent.decision`; `docs/architecture/decision-layer.md` and `docs/decisions.md`.
- Done when: a two-node tree whose second menu depends on the first action selects the first action by the continuation value, and a hand-computed rollback matches; a node with an empty continuation returns `no_admissible_action`; changing a leaf utility changes the root choice without refitting; the decision-layer page no longer lists this chain as excluded; partial pooling and stakeholder-question proposal stay excluded there.
- Notes: adaptive stopping (`crates/antecedent/src/analysis/adaptive_inference.rs`) stays a diagnostic until a node of this tree reads it. This item does not make it a decision by itself.

### DN-5 Value of a study when the later menu changes
Status: `[ ]` · Depends on: DN-4 · Blocks: none
- What: rank candidate studies by the change in the value of a DN-4 process, net of a declared cost map. Two studies may lead to different terminal action sets because both are nodes of one declared process. A comparison that names no process, and whose terminals differ, still refuses.
- Why: EVSI refuses a net-value comparison when the terminal action set changes (`crates/antecedent-design/src/evsi.rs`, assumption `terminal_action_set_identical_before_and_after_information`; `docs/decisions.md`). That refusal is right for two unrelated menus. It is the wrong refusal for one process whose information changes a later menu.
- Extends: `crates/antecedent-design/src/evsi.rs` and `crates/antecedent/src/analysis/design_ranking.rs` (`rank_designs`). The process identity from DN-4 is an input of the ranking, beside the existing decision contract.
- Where: `evsi.rs`, `design_ranking.rs`, `python/antecedent` design ranking, `docs/design-ranking.md`.
- Done when: the existing changed-terminal refusal still fires for two contracts that share no process; a process whose signal opens one later action ranks that study by the difference in process value; currency without a cost-to-utility map still refuses; export and `consume` recompute the native values and keep external values attested.
- Notes: this is not a proposal of which question to ask a stakeholder. The caller declares the studies.

### DN-6 Policy search as a decision result
Status: `[ ]` · Depends on: M-3 · Blocks: DN-7
- What: a completed search over a bounded history-dependent policy family returns a `DecisionResult`. The chosen rule is the choice. Trade-off ranges, structural policies, sensitivity switches, EVSI and replay read that result. The search remains bounded by the declared family.
- Why: `AdaptivePolicySearchResult` and `PolicyStanding` (`crates/antecedent-design/src/adaptive_policy_search.rs`) and sequential evaluation of a supplied policy (`crates/antecedent/src/analysis/sequential_evaluation.rs`) are separate results. The decision layer cannot read them.
- Extends: `PreparedAdaptivePolicySearch` (`crates/antecedent/src/design.rs`) and `DecisionResult` (`decision_standing.rs`). The search kernel stays. New: the adapter from a search result to a decision result, because `PolicyStanding` does not carry a contract identity, a trade-off route or a decision artifact.
- Where: `adaptive_policy_search.rs`; a compiled terminal beside `ProgramCell::AdaptivePolicySearch` in `crates/antecedent/src/analysis/supplied_terminal.rs`; Python `antecedent.adaptive_policy`; `docs/reach-decisions.md` sequential and adaptive sections.
- Done when: a search that selects one rule inside a declared family returns `standing = best` with that rule as `choice`; a search that leaves several rules tied returns `tied` and no choice; the result's contract identity covers the family, the objective and the constraints; `export` and replay re-solve under that identity; a rule outside the declared family cannot appear; a trade-off range on the same objective switches the reported rule at the same threshold as the hand-evaluated contract.
- Notes: sequential evaluation of a caller-supplied policy stays an estimate of that policy. It is not a search.

### DN-7 Reliability of a selected rule
Status: `[ ]` · Depends on: DN-6 · Required for completion: DN-10 · Blocks: none
- What: per-draw utilities of a searched policy, and of a match, enter `DecisionDraws` and the existing reliability report. Ranking probabilities and selection-corrected intervals publish only where a shipped coverage record measured that construction.
- Why: `crates/antecedent/src/analysis/sequential_policy_reliability.rs` builds `DecisionDraws` for a fixed finite set of sequential policies, from rollouts and from off-policy returns. A searched rule and a match have no such producer. `docs/reach-decisions.md` still records the sequential adapter as missing; correct that page to the fixed-set route, and record the searched-rule and match gaps until this item closes them.
- Extends: `antecedent_design::decision_reliability` (`DecisionDraws`, `assess`) and `sequential_policy_reliability.rs`. DN-6 and DN-10 supply the per-draw utilities. No second reliability carrier.
- Where: `crates/antecedent-design/src/decision_reliability/`; `sequential_policy_reliability.rs`; `python/antecedent/decision_reliability.py`; `docs/decision-reliability.md` and `docs/reach-decisions.md`.
- Done when: a fixed finite policy set still takes the current route; a DN-6 search with retained per-draw utilities produces a reliability report whose candidate ids are the searched rules; a DN-10 match does the same for the matched assignments that have positive posterior weight; fewer than four draws still refuses `decision_reliability.invalid_input`; an undeclared coupling still refuses; `publish` outside a measured coverage record still refuses `not_supported`.
- Notes: a cohort mean still has no draws. This item does not invent them.

### DN-8 A preference model per person
Status: `[ ]` · Depends on: M-3 · Blocks: DN-9
- What: a declared profile of accepted preference sets, one per decision-maker, learned and relearned as they are now. A decision over the profile reports, under a caller-declared measure, the share of decision-makers for whom each action is best. It does not pool parameters across decision-makers.
- Why: learning is already per decision-maker (`crates/antecedent-design/src/accepted_preferences.rs`, `python/antecedent/decision_learning.py`). The decision layer excludes partial pooling and allows sets to be compared. The missing object is the profile a game or a match can read as one side's preferences.
- Extends: `AcceptedPreferences` and `learn_compatible_set`. The share uses the same rule as a class prior: a share exists only under a declared measure (`docs/architecture/decision-layer.md`, class priors). New: the profile declaration, because one `AcceptedPreferences` value is one decision-maker.
- Where: `accepted_preferences.rs`; Python `antecedent.decision_learning`; a reader in `docs/preference-learning.md`.
- Done when: two decision-makers with different accepted sets produce two shares that add to the declared measure; a missing measure refuses and does not treat the count of people as a probability; editing one person's records changes only that person's set, and acceptance still refuses a set that does not relearn from its records; stated and recorded choices stay unfit together; no code path fits a pooled coefficient.
- Notes: the exclusion of partial pooling stays in `docs/architecture/decision-layer.md`.

### DN-9 Finite games
Status: `[ ]` · Depends on: DN-3, DN-8 · Blocks: DN-10, DN-11
- What: declare players, finite action sets, which quantity each player observes, and a payoff per player that is a value contract over scientific quantities. The solution concept is a declared policy: the Nash set, dominant strategy, maximin, or Stackelberg with a named leader. Return the set of solutions as a `DecisionResult`. A refinement is itself a declaration. Without one, several solutions give standing `depends` and no single choice.
- Why: no game, Nash set or best-response object exists. Cyclic equilibrium (`python/antecedent/cyclic_decisions.py`) solves a physical feedback model. A strategic equilibrium may read a solved world as a payoff and must keep that payoff's standing. A predictive score offered as a causal effect still refuses (`scientific_bridge.predictive_importance_as_causal_effect`).
- Extends: `DecisionResult`, `StructuralPolicy` (`decision_structural.rs`) and the exposure map of DN-3. Payoffs are `decision.Value` contracts. A profile from DN-8 may be one player's payoff. New: the game declaration and the solution-concept policy, because a structural policy ranges over graphs, not over opponents' actions.
- Where: design crate beside `decision_structural.rs`; a compiled terminal in `planner/lowered/decision.rs`; Python on `antecedent.decision`; `docs/decisions.md`.
- Done when: a 2×2 game with a unique pure Nash equilibrium returns that profile as `choice`; a game with two pure equilibria and no declared refinement returns `depends` and both profiles; Stackelberg without a named leader refuses; a payoff that reads a no-interference quantity under a DN-3 map that says otherwise refuses; a predictive payoff and a causal payoff for the same action stay two readings; replay recomputes the set from the quantities.
- Notes: the solution is over the declared finite game only. Equilibrium selection refinements that the caller did not name are not applied.

### DN-10 Two-sided matching
Status: `[ ]` · Depends on: DN-1, DN-9 · Blocks: DN-7, DN-11
- What: a bipartite feasible set with capacities and eligibility, preferences per agent from a DN-8 profile or from declared rankings, and pair payoffs that are scientific quantities (a cohort contrast, a transported effect, or a bridge from a predicted score to utility). Return the stable set under a declared stability notion (pairwise stability or the Nash set of the declared game). Transport the payoffs, then solve. A matching solved in the source population and reused on a target is extrapolative unless the payoffs were transported first.
- Why: assignment of one side to the other is the feasible set of DN-1 plus the equilibrium of DN-9. Solving on source payoffs and shipping the matching would drop the transport receipt the decision layer already keeps (`crates/antecedent-design/src/decision_transported_source.rs`).
- Extends: DN-1, DN-9, DN-8 and `decision_transported_source.rs`. New: the market declaration (two sides, capacities, stability notion). A general game does not record sides, capacities or pairwise stability.
- Where: beside the DN-9 terminal; Python on `antecedent.decision`; `docs/guides/transported-decisions-and-measurement.md` for the transport order; a new guide for the market declaration.
- Done when: a market with a unique stable matching returns it as `choice`; a market with two stable matchings and no refinement returns the set and `depends`; an over-capacity assignment is not in the set; a pair payoff identified under no interference refuses under a map that says matches interfere; a target-population match requires transported pair payoffs and carries those receipts; replay recomputes the stable set.
- Notes: the match is not transported as a point. Capacities are DN-1 constraints.

### DN-11 Why a match or equilibrium came out that way
Status: `[ ]` · Depends on: DN-2, DN-9, DN-10 · Blocks: none
- What: with the equilibrium or the match, report derived claims: each blocking pair; the smallest change in a named payoff coordinate that creates or removes that block; each binding capacity and its shadow price; whether the solution set survives a declared assumption grid and a declared set of causal structures. A causal payoff and a predictive payoff that disagree on the same pair stay two claims.
- Why: `DecisionResult.statement` and constraint exclusions explain a menu. They do not name a blocking pair, the coordinate that would flip it, or a capacity price. Those are the follow-on a match has to support.
- Extends: DN-2 shadow prices, DN-9 and DN-10 results, the tipping coordinate of `crates/antecedent/src/analysis/sensitivity_decision.rs`, and the grid search of `crates/antecedent/src/analysis/inverse_query.rs`. The derived claims are coordinates on the same result, not a second explanation type.
- Where: beside the DN-10 result; Python fields on that result; `docs/decisions.md`.
- Done when: a market with one blocking pair names the pair and the payoff coordinate whose threshold removes it, and that threshold matches a direct recomputation; a non-binding capacity has shadow price zero; an assumption grid that changes the stable set reports the tipping coordinate as an assumption switch, labelled as such and not as a probability; a structure set that disagrees returns `depends` and each structure's solution; merging a predictive score into a causal effect refuses with `scientific_bridge.predictive_importance_as_causal_effect`.
- Notes: the claims are about the declared market and the supplied quantities. They do not say which matching is the right one.

### 5.19 Data lineage, forking paths and families (DL)

Not a roadmap deliverable for this release, and not an exit condition in appendix B. A study table reaches Antecedent already prepared, and its snapshot identity starts there, so a recode or a row filter applied before ingestion is invisible. The motivating failure: two survey items were reverse-scored for two groups only, and a cohort was dropped, before export; the published analysis script showed neither. These items let a caller name the raw source a table came from. Antecedent then reports how the two relate, checks declared preparation steps against the table, rebuilds alternative tables from the source, and reports alternatives as one family with joint uncertainty through every later operation. Lineage is optional throughout. A table with no source analyses exactly as today; checks that need a source report `not_evaluated`, and no result is labelled worse for lacking one. Lineage establishes what Antecedent ran from the declared source, never that the source is the true original.

The Python idiom is the Y-16 lifecycle, with no new mode and no workflow language. Branches, products and multiverses are plain Python comprehensions over declarations:

```python
raw = ant.data.Source(ant.data.from_parquet("raw.parquet"), key="respondent_id")
published = ant.data.table(study_df, source=raw, steps=[...])      # check
variant = ant.data.from_source(raw, steps=[...])                   # rebuild
fam = ant.Family(ant.Estimate(t, graph=g, query=q, by="semester") for t in [published, variant])
plan = ant.prepare(ant.Decide(ant.Transport(fam, target=t), contract=c, across_family="robust"))
```

```text
DL-1 -> DL-2 -> DL-3 -> DL-5 -> DL-9 -> DL-14
                     -> DL-6 -------------------+
             -> DL-4 ---------------------------+
             -> DL-8 -> DL-11 -> DL-12 -> DL-13 +-> DL-15
DL-1 -> DL-7                                     |
DL-1 -> DL-10 -> DL-14                           |
DL-9 --------------------------------------------+
M-3 -> DL-5, DL-9, DL-10, DL-11
```

Exit: a table declared with its raw source reports the group-conditional reversal and the missing cohort as review findings; declared steps that do not reproduce the table say which columns and rows differ; a filter whose predicate reads the outcome is a declared selection premise carried to the final decision; forking variants rebuilt from one source are reported as one coupled family, through transport, forecast and decision; a correction to a step marks exactly the dependent results stale; a table with no source analyses as it does now.

### DL-1 Design record for source checking, declared preparation and families
Status: `[ ]` · Depends on: none · Blocks: DL-2, DL-7, DL-10, DL-11
- What: one ADR covering: the source and row-key declaration; the declarative step vocabulary and why steps are expressions, never callables; the two directions (check a supplied table, rebuild a table) over one executor; which findings are review findings and which steps become selection premises; the family index (`by=`) resolved from the snapshot at preparation; the family join, its coupling rule and its interval support; member-wise admission of a family; the three declared criteria for a decision across a family; and the neutral labels used when no source is declared.
- Why: scientific registration needs an ADR before wiring new scientific assertions. The family band and the decision criteria are new units (D26); the selection-premise rule changes identification.
- Extends: the identity contract (`docs/architecture/identity-contract.md`: `selection`, observation identities, coupling of results that share rows); the preparation lifecycle of Y-16; ADR 0049 for admission by declaration (D4). New: the record itself.
- Where: `adr/` (next free number); cited from docs only, never from code, scripts, tests or records.
- Done when: the ADR is merged, names the units DL-11 and DL-13 create and the evidence each owes, and states that lineage is optional and its absence is reported neutrally.
- Notes: settle the decision rules here before any parallel work on DL-2 onward. Open in the ADR: whether `derive`-style building lives only in `from_source` or also as a method on a table.

### DL-2 Raw source and row key on a table
Status: `[ ]` · Depends on: DL-1 · Blocks: DL-3, DL-4, DL-8
- What: `ant.data.Source(table, key=...)` names a raw table and the column or columns that identify a unit in it. `ant.data.table(study, source=...)` attaches it to a study table. The source's content identity and key enter the table's identity; a table without a source keeps its current identity bytes. Key uniqueness and key coverage of the study table are checked at preparation; a key missing from the study table is refused with a typed reason, and a duplicate key in the source is a review finding.
- Why: every later item needs row correspondence between the study table and its source.
- Extends: `crates/antecedent-data/src/content_identity.rs` and `file_source/identity.rs`; `ant.data.table` and the ingestion receipt (`docs/guides/data-ingestion.md`). New: the source declaration, because a snapshot has no notion of where its rows came from.
- Where: `antecedent-data`; Python `antecedent.data`; identity-site rows for the new encoding.
- Done when: a table with and without a source has distinct identities and a table without one keeps its existing bytes; a source whose key is not unique reports the duplicates; Parquet, Arrow and in-memory sources behave alike; memory admission applies to the source as to any table.
- Notes: the source may be larger than memory; use the projected file-backed scan (`docs/guides/large-tables.md`).

### DL-3 Declared preparation steps
Status: `[ ]` · Depends on: DL-2 · Blocks: DL-5, DL-6
- What: a native step vocabulary over column expressions: `copy`, `rename`, `recode` (declared map), `reverse_scale` (declared bounds), `affine`, `combine` (declared reduction over columns), `keep_rows`, `drop_columns`; each takes an optional `where=` expression and a required `reason`. Expressions are `col(...)`, literals, comparisons, `isin`, boolean operators and arithmetic. Each step has a canonical encoding and digest; the ordered list is one identity.
- Why: steps must be readable to report a group-conditional recode, to see what a filter reads (DL-6) and to bind each step into identity. A Python function is opaque to all three.
- Extends: `crates/antecedent-data/src/selection.rs` for row predicates where it already expresses them. New: the step vocabulary, because no existing type declares a column transform.
- Where: `antecedent-data` (Rust owns evaluation and encoding); Python `antecedent.data.step` and `antecedent.data.col` as declarations only.
- Done when: every step evaluates identically from Rust and Python; reordering two steps changes the identity; a step naming an absent column refuses with a typed reason; no step accepts a callable.
- Notes: adapters from other inspectable plans (a Polars lazy query, SQL) may translate into this vocabulary later; they are not part of this item.

### DL-4 Relations found between a table and its source
Status: `[ ]` · Depends on: DL-2 · Blocks: DL-15
- What: with a source and no steps, report for each study column the source column it reproduces and how: exact copy, affine map, reversed scale or finite recode, and whether that relation differs between the values of a categorical column (a group-conditional relation). With a key, report source rows absent from the study table and study rows absent from the source, broken down by declared roles and groups. Every finding is labelled as found, not declared.
- Why: a caller who has the study table and the raw file, and declares nothing, still gets the check that would have shown the reversal for two groups and the missing cohort.
- Extends: `crates/antecedent-validate/src/data_diagnostics.rs` and `crates/antecedent/src/analysis/data_diagnostics.rs`: new checks in the existing registry, with codes, severities, coverage, sampling and `not_evaluated` reasons. New: none beyond the checks.
- Where: as listed; codes such as `data.source_relation`, `data.conditional_transform`, `data.source_rows_absent`; Python `diagnose_data` and the prepared report.
- Done when: a fixture whose study column is `8 − x` for two groups and `x` elsewhere reports a conditional transform naming the groups; a fixture missing one batch reports the absent rows by batch; a table with no source reports these checks `not_evaluated`; findings never drop rows or refuse preparation; the search over column pairs respects the diagnostics budget and records when it sampled.
- Notes: relation search is bounded by declared roles first, then by the diagnostics budget; no fixed maximum.

### DL-5 Declared steps reproduce or build a table
Status: `[ ]` · Depends on: DL-3, M-3 · Blocks: DL-9
- What: one executor runs declared steps on a source in two directions. Check: `ant.data.table(study, source=raw, steps=[...])` runs the steps and compares the result with the supplied table by key; a mismatch is a review finding naming the columns and rows that differ, and a match is reported as "preparation reproduced from source". Build: `ant.data.from_source(raw, steps=[...])` returns the table the steps produce, with its lineage in its identity. Row accounting (rows in and out per step, by declared roles and groups) is returned in both directions.
- Why: the same steps serve a published table and the forking variants rebuilt from it, so variants share observation identities.
- Extends: DL-3's evaluation; the preparation phase of Y-16 step 1 (snapshot, validate, diagnose; never fit).
- Where: `antecedent-data` and the preparation path in `crates/antecedent/src/analysis/prepared/`; Python `antecedent.data`.
- Done when: steps that reproduce a fixture report a match; a fixture whose published table has an undeclared reversal reports the columns and rows; a built table and a checked table from the same steps have equal content identities; row accounting adds up across steps.
- Notes: a match is not "data validated". The label says only that the declared steps reproduce the table from the declared source.

### DL-6 Filters that read the outcome become selection premises
Status: `[ ]` · Depends on: DL-3 · Blocks: DL-15
- What: a `keep_rows` whose predicate reads the outcome, or a descendant of the treatment or outcome in the declared graph, is recorded as a declared selection premise of the study. Routes that cannot identify under that selection refuse with their existing typed reason and remedy. A predicate over pre-treatment columns passes through unchanged. The premise is an obligation carried through every later operation.
- Why: excluding rows because outcome records look irregular is selection on the outcome. The identity contract already says changing a selection premise requires a new identification decision.
- Extends: the `selection` identity of the identity contract; `crates/antecedent-identify/src/selection_separation.rs` and `crates/antecedent-graph/src/selection.rs`; obligations through `LawDeclaration::derived` (C-37).
- Where: as listed; the preparation path where steps meet the graph.
- Done when: a filter on the outcome records a selection premise and a route that does not admit it refuses; a filter on a pre-treatment column changes nothing in identification; the premise appears on a transported and decided result downstream; reordering steps does not hide a premise.
- Notes: a filter on a column the graph does not name is reported as unresolved, not as safe.

### DL-7 Data checks that need only declarations
Status: `[ ]` · Depends on: DL-1 · Blocks: none
- What: four checks that need declarations but no source: items declared as one scale whose correlation has the opposite sign in one group; a declared batch sequence with a missing or empty member; a category level confined to one batch; a declared per-unit multiplicity (one holder per role per section) exceeded.
- Why: some of the motivating irregularities (an unusual role in one batch, two holders of a single role) are visible in a single table once the structure is declared.
- Extends: the diagnostics registry (`crates/antecedent-validate/src/data_diagnostics.rs`); the declarations ride on `DataDiagnostics` and on the roles a study already declares.
- Where: as listed; Python `ant.DataDiagnostics`.
- Done when: each check fires on its fixture and is `not_evaluated` with a reason when its declaration is absent; none refuses preparation.
- Notes: a scale whose items were all reversed together is not caught by the coherence check; DL-4 covers that case.

### DL-8 Source keys as ledger observation identities
Status: `[ ]` · Depends on: DL-2 · Blocks: DL-11
- What: a table with a source contributes its source row identities to the evidence ledger as observation identities. Two studies built from the same source rows overlap in the ledger without the caller declaring it. Pooling, borrowing a prior and joining studies read that overlap through the existing rules.
- Why: one cohort published several times must count once. The ledger already refuses to treat re-entered evidence as new, but only for identities it is given.
- Extends: `crates/antecedent-contract/src/evidence_ledger/{source.rs,overlap.rs}` and the declared row-level observation identities (`docs/evidence-ledger.md`).
- Where: as listed; the ledger source a prepared study registers.
- Done when: two studies from the same source rows report full overlap; studies from disjoint keys report none; a study with no source behaves as now; the ledger campaign and identity-site cases cover the new source kind.
- Notes: overlap is by source content identity and key. Two copies of the same raw data under different files are one source only if their content identities agree.

### DL-9 Lineage in the plan
Status: `[ ]` · Depends on: DL-5, C-66, M-3 · Blocks: DL-14, DL-15
- What: the source and steps enter the plan graph's source node and the plan identity; `plan.inspect()` shows a preparation layer (steps, reasons, row accounting, findings, selection premises); the study container holds the lineage; selective recalculation reruns only nodes that depend on a changed step; `PreparedPlan` gains the rebind the prepared studies already have, so replacing a step is a rebind whose staleness recommendation names the affected results. A changed step that fed a reviewed graph marks that review stale and the plan refuses to run until it is reviewed again.
- Why: answering "does this correction affect the central findings" from the plan, not by argument.
- Extends: the source node kind and one identity encoding (C-66); selective recalculation through plan nodes (C-32); `crates/antecedent/src/analysis/prepared/lifecycle.rs` (`rebind_data`) and the reuse rules proved in S-5; `crates/antecedent/src/analysis/staleness.rs`; the plan view (`docs/guides/plan-view.md`); state publication (`docs/guides/retained-refresh.md`).
- Where: as listed; Python `PreparedPlan`.
- Done when: a plan with lineage and one without have distinct identities, and the one without keeps its bytes; replacing a step reruns only dependent nodes; staleness names the results a step change affects; a step feeding a reviewed graph forces a new review; export and load keep the lineage.
- Notes: the S-5 Lean model gains the step-replacement operation; record it there, not as a new model.

### DL-10 Families indexed by values in the data
Status: `[ ]` · Depends on: DL-1, M-3 · Blocks: DL-14
- What: `by="column"` on any operation that consumes a table declares a family with one member per value of that column, resolved from the snapshot at preparation; `by=("column", [values])` declares the values as part of the question, so an absent value is an empty member and a finding. The index set enters the plan identity bound to the snapshot. A rebind whose values differ is a relevant dependency change and refuses, asking for a new preparation.
- Why: a fan-out over values found in the data cannot be written as a Python comprehension, which runs before preparation.
- Extends: the per-population pattern of `crates/antecedent/src/analysis/compiled_per_population_discovery.rs` and `crates/antecedent-discovery/src/selective/populations.rs`; the reuse rules of S-5.
- Where: the planner's lowering of table-consuming operations; Python keyword on those declarations.
- Done when: `by=` over a fixture with four batches produces four members with row counts in `inspect()`; declared values with one absent report an empty member; a rebind that adds a value refuses; a rebind with the same values reuses the plan.
- Notes: a fan-out over values that exist only after fitting (clusters found by a model) is out of scope and stays two plans with explicit review between them.

### DL-11 Family join
Status: `[ ]` · Depends on: DL-1, DL-8, M-3 · Blocks: DL-12, DL-14
- What: `ant.Family([...])` or `ant.Family(by_family)` takes comparable declarations in declared order and returns their joint law: members, named contrasts, joint covariance or joint draws, a simultaneous band, and a neutral summary (spread, sign agreement). Comparability is admitted from declarations (subject, basis, coordinates, reading). Members that share observation identities are coupled; where the coupling cannot be derived the joint uncertainty refuses with a reason and the members are still returned. Independence is never assumed.
- Why: reading forked results one at a time is the forking-paths error; the family is the unit a reader should see.
- Extends: the joint covariance, contrasts and max-t band of batch retargeting (`crates/antecedent/src/analysis/batch.rs`, `crates/antecedent-estimate/src/retarget.rs`), moved into a plan node of the C-31 graph; coupling from shared observation identities (DL-8). New: the node, because batch retargeting lives outside the plan graph.
- Where: planner node and lowering; Python `ant.Family`.
- Done when: a family of two variants sharing rows reports a coupled contrast that matches a direct stacked computation; an uncoupled family refuses the joint band and returns members; a member whose reading differs is refused by admission; the band publishes only at shapes with a current coverage record.
- Notes: the band at new shapes is a new unit (D26); earn its support, do not withhold it.

### DL-12 Families admitted member by member
Status: `[ ]` · Depends on: DL-11 · Required before assurance: FA-13 · Blocks: DL-13
- What: wherever a member's declaration is admitted, a family is admitted, and the operation applies to each member while preserving the coupling. `Transport` of a family is a family of transported laws; `Forecast` under a regime likewise; a family crossed with a `by=` target is the product family. An operation that cannot preserve coupling in its derived law returns the members and refuses the joint band.
- Why: the forks must survive to the decision. D4: composition is closed and only science refuses.
- Extends: admission by declaration (ADR 0049); obligations through `LawDeclaration::derived` (C-37); the regime coordinate (D10).
- Where: the admission functions, kept pure and separate from operation bodies (D21); the formal model of composition admission (FA-13).
- Done when: transport and forecast of a two-member family return coupled members matching per-member runs; an observational forecast member is never admitted as an action outcome; the admission rule has a theorem in the FA-13 model and a correspondence case.
- Notes: FA-13 must include this rule before assurance.

### DL-13 Decisions across a family
Status: `[ ]` · Depends on: DL-12 · Blocks: DL-15
- What: `Decide` over a family requires a declared criterion: `robust` (best worst-case across members), `per_member` (one decision per member and a report of agreement), or `weighted=...` (a declared mixture whose weights are recorded as an assumption). With no criterion it refuses; members are never pooled silently. The result states how many members change the chosen action.
- Why: forking variants are alternative preparations, not a probability distribution over them.
- Extends: `crates/antecedent-design/src/decision_robustness.rs` and `decision_robust_artifact.rs` (robustness across structures and claims), and `DecisionResult` (`crates/antecedent-design/src/decision_standing.rs`).
- Where: as listed; Python on `antecedent.decision` and the `Decide` declaration.
- Done when: a family whose members agree returns one choice under each criterion; a family where one member flips the choice reports that under `per_member` and selects by worst case under `robust`; `weighted` without weights refuses; replay recomputes the choice and the agreement count.
- Notes: each criterion is a unit; check what `decision_robustness.rs` already covers before adding one.

### DL-14 Grouped inspection of wide plans
Status: `[ ]` · Depends on: DL-9, DL-10, DL-11 · Blocks: none
- What: `plan.inspect()` groups a wide plan by preparation step, by family axis (variant, `by=` value, target, action) and by obligation, with counts and the members that differ, rather than listing every node.
- Why: variants × groups × targets × actions is unreadable as a flat node list, and the forks that matter are the point.
- Extends: the plan view (`docs/guides/plan-view.md`); reading a view still fits nothing and scans no rows.
- Where: the plan-view renderer; Python `PreparedPlan.inspect`.
- Done when: a plan with two variants, four `by=` values and two actions shows three axes with their sizes and the steps that distinguish the variants; a narrow plan's view is unchanged.

### DL-15 Guide and worked example
Status: `[ ]` · Depends on: DL-4, DL-6, DL-9, DL-13 · Blocks: none
- What: a guide and a runnable example on a synthetic fixture with a group-conditional reversal and a dropped batch: the found relations without declared steps; declared steps that do and do not reproduce the table; a variant rebuilt from the source; a family across variants and batches; transport, forecast and a robust decision; and a step correction whose staleness names the affected results.
- Why: the capability is only usable if the whole path is shown once end to end.
- Extends: `docs/guides/data-diagnostics.md` and `docs/guides/data-ingestion.md` (link, not duplicate); `examples/python/`.
- Where: a new guide under `docs/guides/`; the example under `examples/python/`, run headless.
- Done when: the example runs in the docs build, `mkdocs build --strict` passes, and the guide says that lineage is optional and what a match does and does not establish.
- Notes: the fixture is synthetic and names no real study, author or institution.

## 6. Appendices

### Appendix A. Scope check against the roadmap

`ROADMAP.md` (3.2 in full, order of work, done-when lists, "Rules for every release", operation
records, adversarial testing, CI and release gates) was read against the earlier worklist and the
code. Verdicts are those of that check: covered (an item did the work as the roadmap states it),
narrow (an item existed and its words covered less than the roadmap's), missing (no item). Every
narrow and missing finding now has an item; the third column names them.

#### A.1 Roadmap deliverables for 3.2

47 deliverables: 16 covered, 14 narrow, 17 missing (the earlier verdicts).

| # | Roadmap deliverable | Earlier verdict | Items |
|---|---------------------|-----------------|-------|
| A1 | "Transition rules for creating, withdrawing and superseding evidence ... verified against the Rust ledger" | covered | S-1 |
| A2 | "Rules for when a prepared analysis may be reused after branching, retargeting, rebinding data or changing an assumption" | missing: the ledger model's `evidenceReuse` is reuse of a result, not of a prepared study | S-5, S-8, S-11 |
| A3 | "Rules for artifact identity, replay, and current versus historical authority" | missing | S-6, S-9 |
| A4 | "Machine-readable obligations ... keeping, discharging or passing on unresolved premises" | narrow: the Lean model keeps `scope` as a number, so the typed coordinate, conflict by component and `obligation_passed_on` are unstated; the union a `LawDeclaration` carries has no rule | S-14, S-15, S-16, S-17, C-11, C-37 |
| A5 | "A state-machine specification in Lean 4 ... evidence changes, preparation and retargeting, artifact export and acceptance, identity changes, reuse after a dependency changed, and composition" | narrow: the alphabet is the seven ledger operations; five of six areas unspecified | S-7 to S-12 |
| A6 | "A Lean program enumerates every operation sequence ... a Rust test replays each one" | covered | S-2, S-3 |
| A7 | "Minimized counterexamples kept as permanent regression tests" | missing | S-13, F-7 |
| A8 | Done 1: withdrawn evidence cannot regain authority through any supported transition, reuse or artifact path | narrow: no artifact, prepared-study or plan-node path | S-6, S-9, C-32 |
| A9 | Done 2: reuse after a relevant dependency change is rejected | missing | S-5, S-11 |
| A10 | Done 3: a composition of at least two operations keeps its unresolved premises and rejects incompatible meanings | narrow: scope was claim transformation reports; declared-law composition has no specification or replay | S-15, F-1, F-4, C-41, S-12 |
| A11 | Done 4: every sequence up to a stated length and alphabet replayed with the same statuses and refusal codes | narrow: ledger only | S-7 to S-12 |
| A12 | Done 5: a deliberately introduced fault in identity checking, dependency tracking or authority transitions is caught | missing: no mutation lists `ledger.machine_traces_replayed` in `caught_by` | S-13 |
| A13 | Done 6: assurance records keep proved properties apart from the finite set of traces | covered | S-3 |
| E1 | Relational learner (done 1) | missing | X-1 |
| E2 | Conditional law as an executable mechanism; a host-fitted law and an external forecaster enter the same way | narrow: finite-table mechanisms beside a provider law, a provider interval and transport of a provider mechanism open | X-2, X-3, X-4, X-5, X-11 |
| E3 | Done 2: a provider runs under an intervention only for declared operations; a missing operation is a typed refusal | covered | C-13 |
| E4 | Discovery proposal (done 3) | missing | X-8 |
| E5 | 3.1 "What remains": external conditional laws and structural proposals as revision inputs; mixed-family stacks | missing | X-9 |
| E6 | Tutorials for a relational model, a probabilistic mechanism, a learned discovery model | narrow: one of three | X-10 |
| P1 | Scoped assessment as an attesting record | covered | P-13 |
| P2 | Conformal intervals | covered | P-11 |
| P3 | Probabilistic hierarchical reconciliation | covered | P-3 |
| P4 | Uncertainty budget | covered (row only) | P-15 |
| P5 | Intervals where a route returns a point: transport, horizon composition, inverse queries, policy and regime values | narrow: one of four | P-16 |
| P6 | Multi-step and nonlinear counterfactuals, state-space counterfactuals, event-path replay | narrow | P-10, P-17 |
| P7 | Nowcasting observation models | covered | P-1 |
| P8 | Observation queries on continuous joint laws | covered (Gaussian only) | P-4 |
| P9 | A surrogate index over a continuous or several surrogates | missing | P-20, P-21 |
| P10 | Stacking with selection-aware uncertainty | narrow | P-8, P-18 |
| P11 | Wider measured scope for joint Bayesian transport | missing | P-22 |
| P12 | Regime-aware predictive laws | missing | P-19 |
| P13 | Done 1: nowcast reconciled, stacked and given a conformal interval, one study, one artifact | narrow | P-27 |
| P14 | Done 2: every interval has its own coverage measurement | covered | AL-5 |
| P15 | Done 3: assessment rejected for another law, population or horizon | covered | P-13 |
| P16 | Done 4: reconciled draws satisfy the structure exactly; the budget's parts reproduce the total | narrow | P-3, P-15 |
| P17 | Done 5: unchanged intervention reproduces the observed path | missing | P-17 |
| P18 | Done 6: regime uncertainty reported; stacked interval wider where selection matters | missing | P-19, P-18 |
| P19 | Step 1: method, premises and pinned reference per capability | narrow | P-26 |
| P20 | Step 1 exit: open questions closed or restated | missing | S-4 |
| X1 | Operation records: every verified operation has the eight fields | covered | C-38 |
| X2 | Adversarial cases from a specification | missing for new operations | F-6 |
| X3 | Reviewed mutations | missing for new code | F-7 |
| X4 | 3.1 proof target: identity of every order-insensitive encoding | narrow | W-3, W-9 |
| X5 | 3.1 proof target: every loader offers a form requiring an expected identity | missing | W-11 |
| X6 | Gates: records exist, state scope, match code | covered | W group |
| X7 | "Keep calibration separate" | covered | D6, D15, C-58 |
| X8 | "No second compiler"; one plan graph | covered | C-2, C-31 |

#### A.2 Between releases

Named by a later release:

- 3.3: "Unsupported transport must not become identification through composition, and a
  model-conditional prediction must not acquire identified standing." The plan graph (C-31) is
  where that composition first exists; no adversarial case checks it yet (F-6 adds the case).
- 3.5: "Code or contract changes invalidate or rerun the affected checks" covers the binding of
  these records; no new work.

Needed for the release to be sound and named by no release (D25):

- The composition rule had no formal statement; F-1 to F-5 state it. The roadmap's 3.2 formal list
  names the ledger, reuse, artifacts and obligations, and the composition part names the rule;
  3.3 starts at causal derivations and 3.4 at estimation building blocks.
- Kernels of the predictive operations (aggregate operator, minimum-trace projection, Gaussian
  conditioning, conformal quantile rank, mixture stack, Shapley additivity) have no named
  verification; 3.4 names "expectations and conditioning, weighting and covariance,
  marginalization" and "a few critical kernels", not these. D20 states the structural properties
  this release proves (F-5) and leaves numerical correctness to independent verification.
- 3.1 "Expand to other operations after the pilot" (checkpoint, progress, cancellation): no later
  release takes it, and the nowcast, reconcile, conformal calibration and Shapley budget are
  long-running.
- Statement-level standing and the measurement trail are assurance of a new kind (D6, D15); 3.5
  "Assurance evidence ... next to the existing support status" does not name them.

In the worklist and in no roadmap text (D25: the plan-level items are amended into the roadmap, the rest stays here):

- The declared law and closure, refusal classes, generated compositions, plan graph, units as operation
  by input shape, the standing trail and the measurement trail as a whole. The roadmap's
  predictive-law part says only "composes with the others" and "one compiled study" (the
  composition part of this release now names them).
- Budgets in place of fixed maxima (group L), the prior-release defect fixes (group B) and the
  predictive-assessment scope sealing (D28) are release hygiene with no roadmap sentence.

#### A.3 Retroactive reach: what the new concepts require of existing capabilities

Counts are from the committed tip.

**C1. Declared law and closure**

| Existing capability | Needs | Items |
|---------------------|-------|-------|
| `DistributionMeaning` (7 variants; named in 227 files), `LawMeaning` (4; 51 files), `EventLawMeaning` (7 variants; 6 files) | one subject, basis, reading mapping; wire spellings keep their bytes | C-3, C-4 |
| About 30 producers build a `DistributionArtifact` (41 files, about 48 call sites) | evidence declared; otherwise overlap is undecidable | C-19 to C-27 |
| Eight producers named in the earlier producers list | declaration at the producer | P-5, P-6, P-7, P-10, P-13, P-2, X-12, Y-12 |
| Law-bearing types outside those | declaration or conversion | C-28 |
| About 50 modules of `antecedent-estimate` retain draws | convert where the producer builds an artifact | C-29, C-42 |
| Python: no module reads or passes a declared law | Python idiom for the same | Y-8, Y-12 |

**C2. Plan graph and operations**

| Existing capability | Needs | Items |
|---------------------|-------|-------|
| `class_fits`, `LawMeaning`, one-column draws in the chain | declared law per node, vector valued, one stage kind per operation, one chain format (D30) | C-2, C-31, C-64 |
| Four `DemandSource` implementations with their own outcome guard | one predicate on the declaration | C-17, B-4 |
| Per-pair entry points, 49 composition-bundle node kinds, `compiled_*transport*` and `bridge_transport_*` modules | deprecated toward the plan with replacements, or derived | C-35 |
| `contract/producer_consumer.toml` (35 by 8; 280 cells, 47 refusals) and a Rust matrix (33 by 31; 86 cells) | generate or retire | C-36 |
| The operations of the table | accept and emit declared laws | P group |

**C3. Refusal classes and premise supply**: `reason_details.toml` (3,666 details, 184 codes, no class; 533 detail-code pairs under `route_not_supported`) needs a class, supply and premise id and a zero engineering count: C-39, C-40.

**C4. Obligation coordinates and ledger sources**: `ObligationScope` at 115 sites in 22 files; Lean `Obligation.scope : Nat`: S-15. Overlap checks per final fit need per-origin ledger sources: C-33, C-34.

**C5. Units**: 157 of 838 provenance records are `propagation_chain.*`, 17 per-producer `*_bundle_recomputation` records among them, and 9 `composition.*`: C-43 to C-51; cross-shape agreement (O9): C-52.

**C6. Measurement trail**: 81 `measurement()` accessors; multi-operation results and prepared studies lack the trail; Python lacks it; wording: C-54 to C-58, Y-10.

**C7. Formal work from earlier releases that is incomplete or becomes false**

| Existing artefact | State | Items |
|-------------------|-------|-------|
| `LedgerMachine.lean`, `LedgerTraces.lean`, `ledger_machine_replay.rs`: seven operations; observations, overlap and mass abstracted | no prepared-study reuse, artifact seal and load, identity change or plan-node authority; the prior release's "withdrawal prevents current reuse even when the stored artifact still replays" is not in the model | S-5, S-6, S-7 to S-12 |
| `Contract.lean` | typed coordinate, passed-on binding, declaration carriage | S-15 |
| `Standing.lean`, `standing_sites.toml` | claim standing only | F-8 |
| `identity_sites.toml` (557 sites) | no site for `result_law/identity.rs`, `declaration.rs`, the set form, nowcast declaration, reconciliation structure, assessment scope, conformal declaration, plan node | W-3, W-9 |
| `retained_loader_compatibility.json`, Kani `retained_artifact.rs` | three new loaders without an expecting form | W-11 |
| Aeneas extraction (5 kernels) | `Transform` regenerated | S-16 |
| Adversarial campaign | two mutations detect nothing; none for law admission | W-7, F-6, F-7 |

**C8. Budgets, kernels, compiled path**: fixed maxima: L-6; 175 entries of `limits.toml`: L-5; six routes under no unit: W-13; scalar state-space and BVAR beside the multivariate kernel: P-2.

**C9. Python**: declared law, trail, per-origin sources, typed coordinate and set forms: Y-8, Y-9, Y-10.

**C10. Documents**: pages that describe the earlier shape: DOC-1 (and C-36 for the pairing page); rewritten at the end (D23).

#### A.4 The 37 scope-check items and where they are now

Every item the earlier worklist marked "(scope check)" has a full item here.

| # | Earlier item | Item |
|---|--------------|------|
| 1 | Zero engineering refusals | C-40 |
| 2 | Closure of carriage | C-42 |
| 3 | Evidence on laws from existing results | C-19, C-20 to C-27 |
| 4 | Law-bearing types no producer item names | C-28 |
| 5 | Per-pair surfaces under the plan | C-35 |
| 6 | Retire `producer_consumer.toml` | C-36 |
| 7 | Per-origin ledger sources serve every consumer | C-34 |
| 8 | Units derived as operation by input shape | C-43 to C-52 |
| 9 | Specification and replay of the composition rule | F-1, F-4 |
| 10 | Obligation rules in Lean | S-15 |
| 11 | Decide what the specification abstracts away | S-4 |
| 12 | Reuse of a prepared analysis in Lean | S-5 |
| 13 | Artifact identity, replay and authority in Lean | S-6 |
| 14 | Trace replay over the full operation set | S-7 to S-12 |
| 15 | Seeded faults in identity, dependency, authority | S-13 |
| 16 | Intervals where a route returns a point | P-16 |
| 17 | General temporal counterfactuals | P-17 |
| 18 | Uncertainty budget route | P-15 |
| 19 | Selection-aware stacking | P-18 |
| 20 | Regime-aware predictive laws | P-19 |
| 21 | Continuous and multi-surrogate indices | P-20 |
| 22 | Wider measured scope for joint Bayesian transport | P-22 |
| 23 | Relational learner | X-1 |
| 24 | Discovery proposals | X-8 |
| 25 | External conditional laws and structural proposals as inputs | X-9 |
| 26 | Tutorials | X-10 |
| 27 | Methods, premises and pinned references | P-26 |
| 28 | One compiled study | P-27 |
| 29 | Pages that describe only the earlier shape | DOC-1 |
| 30 | Python reads and passes a declared law | Y-8 |
| 31 | Python returns the measurement trail | Y-10 |
| 32 | Python parity for retroactive items | Y-11 |
| 33 | Identity sites for every new encoder | W-9 |
| 34 | Standing sites and a theorem for statement standing | F-8 |
| 35 | Every artifact loader offers an expecting form | W-11 |
| 36 | Adversarial cases from the operation specifications | F-6 |
| 37 | Routes under no unit | W-13 |

### Appendix B. Roadmap exit conditions and the items that cover them

Every "done when" of the 3.2 roadmap, and the exit of each step of the order of work.

| Roadmap condition | Items |
|-------------------|-------|
| State 1: withdrawn evidence cannot regain authority | S-6, S-9, S-13 |
| State 2: reuse after a relevant dependency change is rejected | S-5, S-11 |
| State 3: a composition of at least two operations keeps unresolved premises, rejects incompatible meanings | S-15, S-12, F-1, F-4 |
| State 4: invariants proved; sequences replayed with equal statuses and refusal codes | S-1, S-2, S-7 to S-12 |
| State 5: a seeded fault is caught by trace replay | S-13 |
| State 6: records keep proved properties apart from traces | S-3 |
| External 1: relational fit cannot read a held-out label or post-cutoff column; scope in the receipt | X-1 |
| External 2: provider runs only for declared operations; missing operation is a typed refusal | X-2, X-3, C-13 |
| External 3: a proposal changes the search and cannot raise standing | X-8 |
| Predictive 1: nowcast reconciled, stacked, given a conformal interval, one study, one artifact | P-27 |
| Predictive 2: every interval has its own coverage measurement | P-11, P-12, P-16, P-18, AL-5 |
| Predictive 3: assessment rejected for another law, population or horizon | P-13 |
| Predictive 4: reconciled draws exact; the budget reproduces the total | P-3, P-15 |
| Predictive 5: unchanged counterfactual reproduces the observed path | P-17 |
| Predictive 6: regime uncertainty reported; stacked interval wider where selection matters | P-19, P-18 |
| Composition 1: every existing law-producing capability composes or is listed with its reason | C-19 to C-29, C-42 |
| Composition 2: no pairing table; a new producer composes without consumer changes | C-36, C-41 |
| Composition 3: every operation specified; every implementation accepts and emits declared laws | C-38, P group |
| Composition 4: rule proved, kernel checked, generated compositions replay | F-1 to F-4, S-12 |
| Composition 5: a seeded fault in admission, standing or obligation propagation is caught; counterexample kept | F-7, S-13 |
| Composition 6: a composition reports each operation's record and design membership and no calibration of its own | C-54 to C-58 |
| Composition 7: chains as plans in one format, earlier chain checks converted; same compositions from Python | C-31, C-64, C-43 to C-50, Y-14 |
| Step 1 exit: decisions written into the owning record; open questions closed or restated | S-4, P-26, DOC-4 |
| Step 2 exit: ledger invariant proved and traces replay; provider law runs in a composed model; every producer declares or is listed | S-1, S-2, X-3, C-19 to C-29 |
| Step 3 exit: every named route returns an interval; the budget reproduces the total | P-16, P-15 |
| Step 4 exit: mixed-frequency ragged-edge nowcast reconciled; unchanged counterfactual reproduces | P-1, P-3, P-17 |
| Step 5 exit: mixed-family stack with a selection-aware interval; a proposal without standing | P-18, P-8, X-8 |
| Step 6 exit: relational conditions; surrogate standing from disjoint validation | X-1, P-20 |
| Step 7 exit: producers compose or are listed; an admission fault is caught; Python compositions | C-42, F-7, Y-14 |
| Step 8 exit: all four parts' done lists hold; one measurement of every interval; wider joint Bayesian scope | S-5 to S-13, AL-5, P-22 |

Uncovered: none. Two statements are constraints rather than conditions and have no item: the
public Rust and Python surface of steps 3 to 5 and 7 lands after the 3.1 API settles and stays
behind internal boundaries until then (the convention of section 2.5 applies); and "keep
calibration separate" is decided (D6, D15). Y-14 was added for composition 7's Python clause, which
no earlier item covered.

### Appendix C. Inventories

#### C.1 Law-carrying types, distribution producers and parallel structures

Law-carrying types:

| Type | Location | Notes |
|------|----------|-------|
| `ResultLaw` (7 forms: Moments, Gaussian, Mixture, Table, LocationScale, Product, Draws), `LawDeclaration`, `DeclaredLaw`, `LawSet`, `StateIndexedLaw`, `UnitTrail` | `crates/antecedent-stats/src/result_law/` | the declared law |
| `DistributionArtifact` | `antecedent-io-core/src/distribution_artifact.rs:303` | no evidence field |
| `DistributionMeaningWire` (7 variants) | `antecedent-io-core/src/quantity_wire.rs:128` | wire spelling |
| `LawArtifact`, `SourceLawRecord`, `OfferedLaw`, `DrawPlan` | `antecedent-design/src/law_carriage.rs` | parallel (C-16) |
| `ForecastLaw` (8 shapes) | `antecedent-validate/src/predictive_assessment/law.rs:355` | parallel (C-16) |
| `JointGaussian`, `TemporalPath`, `EventLaw` | `antecedent-model/src/compose/gaussian.rs`, `temporal_rollout.rs`, `analysis/events/` | private forms (P-5, P-6, P-7) |
| chain one-column draws and `LawMeaning` | `antecedent-contract/src/propagation_chain.rs` | C-2 |

Producers of a `DistributionArtifact` (`new` or `new_within`; non-test, outside `distribution_artifact.rs`): 41 files, about 48 call sites (per-site test or production status unverified).

| Family | Files |
|--------|-------|
| Joint panel (C-20) | `antecedent-io/src/joint_panel_experiment_artifact.rs` (2); `analysis/joint_panel/{designs, experiment, experiment/joint, experiment/law (3), experiment/native (2), explanation/scientific, ports (2)}` |
| Bridge and transport (C-21) | `antecedent-io-core/src/{bridge_distribution (2), bridge_joint_outcomes, bridge_posterior_interval, bridge_trial_interval}.rs`; `analysis/bridge_transport_decision.rs` |
| Arrival, policy, claims (C-22) | `analysis/{adaptive_choice_arrival, checked_arrival_decision, dependent_policy, longitudinal_arrival_adapter, decision_claims, native_claims}.rs` |
| Preference (C-23) | `analysis/preference_decision.rs` (3); `analysis/execute/{compile_preference, design}.rs` |
| Mechanism revision (C-24) | `analysis/mechanism_revision.rs`, `analysis/mechanism_revision/joint.rs` |
| Observation, finite, imputation (C-25) | `antecedent-io-core/src/observation_query_artifact.rs`; `analysis/{finite_joint_observation, graph_imputation, joint_participant_inference}.rs`; `analysis/prepared/joint_response.rs` |
| Robust, inverse, design (C-26) | `antecedent-design/src/{composition_boundary, decision_eval, decision_robust_artifact/scenario_carrier, inverse_forward_source, inverse_query_artifact, program_search (2), sensitivity_decision}.rs`; `analysis/composition_decision_terminal.rs`; `analysis/execute/compile_robust.rs` |
| Events and cyclic (C-27) | `analysis/events/dynamics.rs`; `analysis/cyclic_evidence/composition.rs` |
| Conversion layer (C-16) | `antecedent-design/src/law_carriage.rs` (2) |

Parallel structures to fold back (D16):

| Structure | Beside | Item |
|-----------|--------|------|
| Facade-local `DeclaredLaw`, `ComposedLaw`, `CaseLaws` in `analysis/conformal_interval.rs` | stats `DeclaredLaw` | C-14 |
| `ProviderObjectIdentity`, `ProviderIdentity`, `ProviderIdentityWire` | one provider identity | C-15 |
| `LawArtifact`, `SourceLawRecord`, `OfferedLaw` | `DistributionArtifact` | C-16 |
| `ForecastLaw` (8 shapes) | `ResultLaw` | C-16 |
| Four `DemandSource` guards | one predicate | C-17 |
| `ExternalCapability` and `result_law::Operation` | one vocabulary | C-13 |
| `DistributionMeaning`, `LawMeaning`, `EventLawMeaning`, `DistributionMeaningWire`, `result_law::Basis` and `Reading` | one vocabulary | C-3, C-4 |
| Scalar `lgssm.rs` beside the multivariate `statespace/` kernel | one kernel | P-2 |
| `PredictiveScope` beside the assessment scope | one scope (unverified whether they can be one) | C-18 |
| Python producer and consumer table beside the Rust 33 by 31 matrix | generated or retired | C-36 |

#### C.2 Operations by existing implementations

| Operation | Exists | Where | Item |
|-----------|--------|-------|------|
| Transport | mechanism transport (fitted linear-Gaussian, static); discovered-class envelope and estimate (static and temporal, integer-coded tables); trial reweighting and graph imputation; two-step temporal sequence | `antecedent-model/src/mechanism_transport.rs`; `antecedent/src/analysis/{transported_mechanism,discovered_transport*,compiled_*transport*,bridge_transport_*}.rs` | P-5 |
| Condition | Gaussian on linear functionals; finite and conjugate Bayes; measured indicators | `antecedent-model/src/compose/gaussian_linear.rs`, `observation_query.rs`; `analysis/observation_query.rs` | P-4 |
| Roll forward | linear-Gaussian predictive law; compiled temporal rollout under a schedule; event path forecast; latent soft-intervention forecast | `antecedent-model/src/statespace/forecast.rs`, `temporal_rollout.rs`; `analysis/events/mod.rs` | P-6, P-10 |
| Nowcast | declared-parameter state-space model with aggregate windows and ragged edge | `analysis/nowcast.rs`; `antecedent-io-core/src/nowcast_artifact/` | P-1 |
| Aggregate | the one aggregate operator | `antecedent-model/src/aggregate.rs` | P-7 |
| Reconcile | sample-based minimum-trace on retained draws | `antecedent-model/src/reconcile.rs` | P-3 |
| Stack | linear-Gaussian and finite candidate stacks | `antecedent-model/src/compose/stacked.rs` | P-8 |
| Intervene | overlays, composed `law(interventions)`, event release | `antecedent-model/src/overlay.rs`, `compose/gaussian.rs`; `analysis/events/release.rs` | P-9 |
| Counterfactual | noise replay, state-space replay, event replay | `antecedent-model/src/statespace/replay.rs`; `analysis/events/` | P-10, P-17 |
| Interval | split, rolling, weighted, adaptive, conformalized quantiles; point-estimate-free count interval for events | `antecedent-stats/src/conformal.rs`; `analysis/conformal_interval.rs`; `events/assessment.rs` | P-11, P-12 |
| Assess | proper scores, PIT, ledger overlap | `antecedent-validate/src/predictive_assessment/`; `analysis/predictive_assessment.rs` | P-13 |
| Decide | demand seam; chain decision; action-world and transported-law entry points | `antecedent-design/src/decision_evaluation.rs`; `analysis/propagation_chain_decision.rs` | P-14 |
| Attribute, budget | change attribution exists; the layer budget does not | `antecedent-attribution/` | P-15 |

#### C.3 Chain-shaped provenance records by family

838 files in `assurance/verification/provenance/`; 157 begin `propagation_chain.`; 9 begin `composition.`. Counts below are first-match by the order shown, so the families are disjoint and sum to 157. The prefix is a route-family name, not proof of chain shape (C-43).

| Family | Records | Restated by |
|--------|---------|-------------|
| `*_bundle_recomputation` | 17 | C-44 |
| names containing `decision` (tradeoff, attached, contract, reliability, structural, finite-action and the rest) | 33 | C-45 |
| adaptive | 14 | C-45 |
| joint_law | 12 | C-46 |
| inverse (including inverse query and forward source) | 7 | C-46 |
| recalculation | 12 | C-47 |
| evidence_ledger | 6 | C-47 |
| retained sensitivity ranges | 6 | C-47 |
| sampling_assumption_union | 4 | C-48 |
| provider_callback | 4 | C-48 |
| flagship | 4 | C-48 |
| single-record families (for example `aligned_draw_moments`, `binary_misclassification`, `bridge_interval_threshold`, `composed_forward_source`, `horizon_composition_functional`, `joint_outcome_bridge`, `mapped_posterior_transfer`, `rollout_state_consumption`, `trial_bridge_percentile_interval`) | 38 | C-48 |
| `composition.*`: native_authority, panel_experiment_update, program_binding, provenance, release_boundary_fixture, source_lineage, source_projection, structured_refusals, temporal_history_binding | 9 | C-49 |

#### C.4 Refusal-code summary

`contract/reason_codes.toml` holds 184 codes. `contract/reason_details.toml` holds 3,666 details
under 126 distinct codes; 19 details carry more than one code. Largest by detail-code pairs:
`invalid_argument` 1,567; `route_not_supported` 533; `quantity_semantics_mismatch` 120;
`design_signal_invalid` 75; `decision_contract_unsatisfied` 72; `execution_resource_limit` 59;
`cancelled_no_claim` 54; `transport_missing_evidence` 50; `option_not_applicable` 48;
`mechanism_composition_incoherent` 48; `transport_not_certified` 47; `not_supported` 46;
`uncertainty_representation_insufficient` 39; `evidence_double_counted` 37;
`transport_budget_cancel` 36; `joint_law_required` 36. 537 lines of the details file mention
`route_not_supported`. The registry has no class yet (C-39). Classes of ADR 0049: scientific,
engineering, resource, standing. `route_not_supported` and `not_supported` are engineering by
their meaning.

#### C.5 `measurement()` accessors and the multi-operation results lacking a trail

81 `pub fn measurement(` definitions in 61 files under `crates/`, including `StudyResult`
(`result.rs:1430`) and `PreparedJointResponse` (`prepared/joint_response.rs:736`); the predictive
assessment sub-results `CalibrationDiagnostics`, `DistributionDrift`, `ScoreDifference` and
`ScoreInterval` (`antecedent-validate`) have accessors. No accessor was found for: the facade
predictive assessment, the conformal report, the nowcast result, `ObservationClaim`, the chain
decision, mechanism composition and mechanism revision, events, the temporal counterfactual
results, the provider law and reconciliation. Prepared studies other than `joint_response` have
none. Items C-55 and C-56.

#### C.6 Formal artefacts

| Artefact | Content |
|----------|---------|
| Lean 4 `v4.36.0`, Plausible, Aeneas `nightly-2026.11.23-2e3d448`, Charon 0.1.322, Kani 0.68.0 | pinned in `assurance/proofs/toolchain.toml` |
| `assurance/proofs/Antecedent/*.lean` | Acceptance 155 lines, Contract 581, Framing 395, Generated 88, Identity 141, LedgerMachine 1,855, OrderedCheckpoint 33, ProposalBinding 77, ProspectiveValues 60, Revalidation 365, Standing 630; `LedgerTraces.lean` 271 |
| `assurance/proofs/traces/ledger_machine_traces.json` | sources (alphabet 10, length 4), results (8, 5), refusals (21, 3), parents (4, 2), repeated_parent (1, 1) |
| `assurance/proofs/traces/operation_traces.json` | prepared (alphabet 8, length 2), artifact (8, 2), identity (4, 2), reuse (4, 2). Evidence points at the ledger file. Composition is not a scope |
| Aeneas kernels (`assurance/proofs/rust/extract.sh`) | Standing, Transform, Revalidation, Support, Framing |
| Kani (`assurance/proofs/kani/src/`) | 15 harnesses in 5 files: bound_identity 4, graph_identity 4, support_labels 3, retained_artifact 2, revalidation 2 |
| `assurance/proof_records.toml` | 15 records, including `ledger.machine_invariants` |
| Adversarial campaign | 617 cases (29 bound, 176 changing, 329 invalid, 83 preserving) and 421 mutations; replay `assurance/adversarial/tests/ledger_machine_replay.rs` and `crates/antecedent/src/analysis/prepared/tests/trace_replay.rs` |
| Fuzz | 70 targets in `assurance/fuzz/fuzz_targets` |
| Commands | `python3 assurance/proofs.py check` reads receipts; `python3 assurance/proofs.py run` earns them |

#### C.7 Identity-site registry

`assurance/identity/identity_sites.toml`: 557 `[[sites]]` and 996 `[[sites.collections]]` (the
earlier worklist's "1,553 sites" added the two). `standing_sites.toml`: 393 sites.

### Appendix D. Working notes from the composition design

#### D.1 Existing meaning vocabularies mapped to subject, basis and reading

| Existing value | Subject | Basis | Reading |
|----------------|---------|-------|---------|
| `DistributionMeaning::ParameterPosterior` | parameter | posterior | none |
| `DistributionMeaning::CausalFunctionalPosterior` | functional | posterior | interventional |
| `DistributionMeaning::PosteriorPredictive` | outcome | predictive | observational |
| `DistributionMeaning::InterventionalPredictive` | outcome | predictive | interventional |
| `DistributionMeaning::EstimatorSampling` | the estimand's subject | sampling | that of the estimand |
| `DistributionMeaning::Bootstrap` | the estimand's subject | bootstrap | that of the estimand |
| `DistributionMeaning::EmpiricalOutcome` | outcome | empirical | observational |
| `LawMeaning::Sampling` | unstated | sampling or bootstrap, indistinguishable from the tag | carried separately |
| `LawMeaning::Posterior` | unstated | posterior | carried separately |
| `LawMeaning::Predictive` | carried separately | predictive tag | carried separately (the value alone does not say) |
| `LawMeaning::Innovation` | outcome disturbance | innovation | carried separately |
| `EventLawMeaning::Fixture` | outcome | enumerated | declared |
| `EventLawMeaning::VerifiedExternal` | outcome | predictive | provider declaration |
| `EventLawMeaning::Fixed`, `PlugIn` | outcome | fixed-parameter conditional, plug-in | observational unless an intervention is declared |
| `EventLawMeaning::RecursiveRefit` | outcome | predictive over refit | as above |
| `EventLawMeaning::WeightedBelief` | outcome | weighted belief | as above |
| `EventLawMeaning::Intervened` | outcome | as its source | interventional (scenario, conditional on the accepted bridge) |

`result_law::Reading` has observational, interventional and counterfactual readings.
The counterfactual reading binds a disturbance coupling, while `ReadingKind` holds just
the class. `Subject` covers outcomes, functionals, parameters and disturbances. `Basis`
covers sampling, posterior, predictive, innovation, bootstrap, empirical, fixed-parameter,
plug-in, weighted belief and enumerated scenarios. Items C-3, C-4.

#### D.2 Code that violates the composition rule, ordered by what fixing it opens

Each violates the principle today. Status is as of this file; the earlier numbering is kept.

| # | Gap | Where | Opens | Items |
|---|-----|-------|-------|-------|
| 1 | Partly closed: the declared law and the distribution artifact convert both ways (`320e58b1da`, `law_carriage.rs`). Open: the chain carries no declared law and converts by its own entry points; the conformal route has a facade-local `ComposedLaw` trait, `DeclaredLaw` struct and `CaseLaws` beside the stats `DeclaredLaw` (the earlier text said it had no trait: false) | `antecedent-stats/src/result_law/`, `antecedent-io-core/src/distribution_artifact.rs`, `antecedent-contract/src/propagation_chain.rs`, `antecedent/src/analysis/conformal_interval.rs` | every composition | C-8, C-14, C-31 |
| 2 | Closed at `1d31bc48e1`: `LawDeclaration` lacked reading, subject, basis, per-column coordinates, obligations and a declared-operation set; `regime` and `intervention` duplicated | `result_law/declaration.rs` | readings, decisions, assessment scope | C-7 |
| 3 | Three meaning vocabularies mix basis and reading. The chain collapses `PosteriorPredictive`, `InterventionalPredictive` and `EmpiricalOutcome` to `LawMeaning::Predictive`; its guard checks the reading `Predictive` and the regime label, not that the law is interventional; the stored-artifact guard checks the meaning; an observational predictive law passes the chain's guard when its coordinate carries the action's regime label | `antecedent-contract/src/quantity.rs`, `propagation_chain.rs`, `events/mod.rs`, `propagation_chain_decision.rs`, `antecedent-design/src/decision_evaluation.rs` (`answers_outcome_law`) | correct decisions on every forecast | C-4, C-17, B-4 |
| 4 | Enumerated pairings: `class_fits` gates operator class by stage kind; two special entry points accept one carrier each; the composition bundle lists 49 node kinds; the `composition_*`, `compiled_*transport*` and `bridge_transport_*` modules are per-pair routes | `propagation_chain.rs`, `propagation_chain_decision.rs`, `composition_bundle/vocabulary.rs`, `antecedent/src/analysis/` | the pair space itself | C-31, C-35 |
| 5 | Closed at `320e58b1da` (`law_demand.rs`): the demand seam had no source over a declared law. The guard compared the functional identity to the string `outcome` | `decision_evaluation.rs` | decide over any law | P-14, C-17 |
| 6 | Producers give private forms: temporal rollout returns a `TemporalPath` of draws with no declaration; event forecasts return `EventLaw` with counts per call; the transported composed model exposes `JointGaussian`; provider samples enter assessment as one of eight per-case shapes that keep values and drop declared operations | `temporal_rollout.rs`, `events/{mod,assessment}.rs`, `compose/gaussian.rs`, `predictive_assessment/law.rs` | forecast, transport and events into every consumer | P-5, P-6, P-7, X-12 |
| 7 | Partly closed: a fitted temporal graph accepts a supplied history. Open: the legacy rollout still returns a `TemporalPath` of draws with no declaration, and an empty history still starts from the last rows of the fitted series | `antecedent/src/analysis/execute/structural_route.rs` | forecast in a population with no fitted series | P-6 |
| 8 | The nowcast takes values inline and declared parameters, with no study data and no ledger. The state-space kernel has no estimation; the scalar state-space and BVAR families are not routed into it. A forecast scope takes its evidence digests from the caller | `nowcast_artifact/declaration.rs`, `statespace/forecast.rs` (`PredictiveScope`), `lgssm.rs`, `registry/fit/state_space.rs` | fitted models; ledger-decided overlap | P-1, P-2, P-23 |
| 9 | The assessment bridge writes the regime as "none declared" and the intervention as "none" in every declaration it builds; unordered categorical and joint finite are refused | `predictive_assessment/scope.rs` | assessment of interventional and transported laws | P-13, C-16 |
| 10 | Transport has no operation in the chain. `compile_transported_law_chain_decision` takes a produced transported law as declared evidence; the mechanism route refuses a provider or declared mechanism (`origin_not_fitted`), has no interval, and its variance is the source fit's alone; the class route returns an envelope or an effect from integer-coded tables, not a law, and has no set form | `mechanism_transport.rs`, `transported_mechanism.rs`, `discovered_transport*.rs`, `propagation_chain_decision.rs` | transport-then-X | P-5, X-11, P-16 |
| 11 | Reconciliation accepts only retained draws (`NotDraws`) though Gaussian, mixture and moments laws declare `linear map`; there is no count route. Conditioning exists only for a Gaussian (`NotGaussian`) though mixtures and finite joints condition exactly; no form declares `conditional law` or `intervention law` | `reconcile.rs`, `compose/gaussian_linear.rs`, `result_law/mod.rs` | reconcile and condition on any form | P-3, P-4 |
| 12 | The conformal route refuses a law without a declared mean or quantile, and requires calibration and test laws of one identity | `conformal_interval.rs`, `antecedent-validate/src/conformal_interval.rs` | intervals on sample laws, transported intervals | P-11 |
| 13 | Closed at `1d31bc48e1`: the location-scale form declared no sample | `result_law/mod.rs` | Student-t sampling | C-10 |
| 14 | Two operation vocabularies with no map | `external.rs`, `result_law/error.rs` | provider laws in operations | C-13 |
| 15 | Partly closed at `1d31bc48e1`: a declaration carries obligations. Open: obligations attach to claims; reconciliation and the nowcast state premises as text on the result | `obligation.rs`, `reconcile.rs`, `nowcast.rs` | carrying assumptions through a plan | C-37 |
| 16 | The refusal registry has no class; `route_not_supported` and `not_supported` are engineering by meaning and are raised on composition paths | `contract/reason_codes.toml`, `reason_details.toml` | the acceptance check | C-39, C-40 |
| 17 | Fixed maxima: event paths, event count, the chain ancestry table | `events/mod.rs` (`MAX_EVENTS`, `MAX_PATHS`), `propagation_chain.rs` | large studies | L-6 |

#### D.3 C-1 Common law representation

ADR 0049 holds the architectural rules. Appendix D.1 supplies the legacy vocabulary
mapping. The table specifies where each representation belongs and where a conversion
must disclose loss.

**Computational representation.** Use `antecedent_stats::result_law::DeclaredLaw` for one law,
with `ResultLaw` as its numerical form and `LawDeclaration` as its scientific meaning. Fold
the sum currently spelled `OfferedLaw` into that module alongside `LawSet` and
`StateIndexedLaw`. Carry that sum until an operation requires a specific case. An agreeing set
collapses through the existing checked rule with the class-membership obligation. A disagreeing
set supports member-wise operations. Selection or mixing requires an explicit member choice or
prior. A state-indexed family requires an initial state or a state law for a marginal decision.
Keep points, enclosures and statement standing on the result surface, with a binding to the
relevant law and statement coordinate where one exists.

| Current representation | Disposition and conversion boundary |
|---|---|
| `ResultLaw` and `LawDeclaration` | Keep all seven forms. Moments supply only the operations they declare. Gaussian, mixture, product, table and location-scale keep their exact parameters and bases. Draws keep joint row layout, weights and alignment. Product asserts independence only under its existing premise. Use `DeclaredLaw::derived` and the declaration's mapping to carry obligations. |
| `DistributionArtifact`, `DistributionMeaning`, `DistributionMeaningWire` | Keep the old format and both legacy vocabularies at the storage boundary. Import via the checked conversion, preserving bytes of the input artifact. Use the existing artifact family with a versioned richer carriage for new exports requiring the full declaration, support mask, evidence, and source-law lineage (C-8, C-19). Keep legacy writing confined to re-export and existing routes whose byte contract requires it. |
| `LawArtifact`, `SourceLawRecord`, `DrawPlan`, `OfferedLaw` | Fold the first two into artifact carriage and source-lineage metadata. Keep `DrawPlan` as an execution request for materializing an exact law, including a stream and count. Replace internal uses directly. Where an existing public signature needs compatibility, use a small forwarding adapter or document its removal under the compatibility review in D.4. Move the reusable conversions out of the design crate where possible. Stats depends on core, and io-core already depends on both stats and contract. The conversion can live at that boundary without making stats depend on a wire format or design. |
| `ForecastLaw::Gaussian`, `Bernoulli`, `FiniteReal`, `EmpiricalSample`, `JointSample` | Use the conversions in `predictive_assessment/scope.rs` as the starting point. Convert to Gaussian, an ordered two-point table, an ordered real table, scalar draws and joint draws respectively. Preserve scoring semantics, case scope, provider evidence and the joint dependence named by the source. |
| `ForecastLaw::Categorical`, `JointFinite`, `PointEvaluated` | Extend the table form with unordered atoms and joint atoms. Keep the ordered scalar table's existing behavior and identity encoding. An unordered table declares mass and sampling with no ordered CDF or quantile. A joint table preserves atom tuples and their masses. Marginals are projections. Point-evaluated values stay on the scoped scoring path because they specify evaluations at one observed outcome. |
| `JointGaussian` | Keep as a model kernel result. Convert its mean and covariance to the Gaussian form with the producer's normality basis and the coordinates of the original model columns. Preserve transport lineage where present. Validate covariance support at the conversion seam. |
| `TemporalPath` | Keep as a rollout kernel result. Declare a projection into a joint draws law with columns for the selected variables and time steps. Preserve common unit/row ordering, horizon, regime schedule and disturbance coupling. Independently generated paths remain unaligned absent a declared joint construction. |
| `EventLaw`, `EventLawMeaning` | Keep variable-length paths and their lineage as the event execution representation. A declared projection to counts, times or other fixed-width queries yields a draws law with row weights and the mapped subject, basis and reading from D.1. Preserve window, history and intervention/bridge obligations. A complete raw path cannot be recovered from such a projection. Expose path operations through this projection or a declared path operation whose result has a supported form. |
| Legacy chain columns and `LawMeaning` | Convert one draw column to a scalar view of the existing row block. A joint output becomes a vector view of the same block, in declared output order. Keep the original weight, factor and alignment bindings. A point or enclosure stays a point or enclosure. Use the source quantity and typed provenance to recover facets that the legacy tag omits. |
| `antecedent_prob::PosteriorDraws` and helpers in `antecedent-stats::joint_law` | Keep upstream storage and numerical kernels. Convert the column-major values under the execution budget, preserving sample order and parameter coordinates. Carry weights when supplied by the owning posterior result. A predictive law requires a declared predictive operation on the posterior. Reuse paired projection and moment kernels behind the declared operation, preserving their dependence premises. |

**Meaning and identity.** Map subject, basis and reading independently. Carry per-column
coordinates, including population, regime schedule, horizon clock, units, conditions and
transform, and carry the counterfactual coupling or transport record when supplied.
`LawMeaning::Predictive` and a matching action regime label convey insufficient information
for an interventional decision. When a legacy format omits a facet, use typed source
provenance if available. Otherwise allow only requirements that can be justified by the
known facets. The existing `Reading` has no absent state and the current artifact importer
falls back to observational. Introduce an explicit unstated reading for the common
adapter, encoded only for new declarations. Reading-sensitive predicates require a
stated reading. Retain the old import behavior at its compatibility entry point. A parameter
posterior needs no causal reading. Carry missing evidence as undeclared, distinct from a
declared empty set, and retain known ledger dependencies for invalidation. An unknown
overlap remains undecidable. Keep provider capabilities from the verified declaration and
receipt as operation origin. A stored sample offers its own empirical operations. Its lineage
can name operations of the source law without granting that sample the source's exact CDF,
conditional kernel or intervention operation.

Keep the existing law identity, content digest and draw-set identity distinct. The current
`DeclaredLaw::identity` includes the form tag and binds a declared operation set that
differs from the form's default. The current `law_of_artifact` builds a declaration from
artifact provenance, so sampling an exact
form and importing the table cannot reproduce the source law identity by hashing the table.
Retain the source-law identity as an attested reference on the draw carriage, verify that
reference against the source binding where supplied, and give the executable draw view its
own declaration and content digest. Use source-law and draw-set bindings explicitly when
checking an assessment or interval. Preserve existing digest algorithms and providers'
serialized spellings for legacy carriers. New forms and metadata receive new encoding
variants or a new format where required.

**Artifact conversion.** The current `law_of_artifact` refuses a masked column, and
`artifact_of_law` emits `supported: None` with undeclared evidence on import. The common
adapter must carry the mask or expose an explicit supported-column projection that returns
the selected coordinates. A projection updates the declaration and lineage. A legacy
export of a declaration the format cannot express must either be an explicit, described
projection or return a typed refusal. An exact law can export reproducible draws when
sampling is declared or derived. Moments need the named distributional premise. The
artifact's coverage label binds the published statement at its recorded scope. It cannot
grant coverage to a different shape, scope or composition.

**Conversion checks for implementation.**

1. Import all seven legacy meanings with both known and omitted facets. Keep parameter and
   functional posteriors distinct. Refuse an empirical or observational action input even
   if the label matches. Carry counterfactual coupling and transport without changing the
   source reading.
2. Exercise weighted joint draws, independent marginals, reused row keys, mask-preserving
   import or explicit projection, and different regimes/horizons per column. Compare row
   bits, column order, weights, alignment and the appropriate legacy identities. Verify
   exact byte equality on legacy writer fixtures and old decode/replay.
3. Export an exact Gaussian and a location-scale law with fixed stream and count. Check
   source-law binding, draw-set identity and loss of exact operations on the imported draw
   view. Vary stream, count, declaration, obligations and content independently. Check
   moments refusal and premise, unknown versus empty evidence, and conflicting obligation
   bindings. Carry provider capabilities without promoting empirical draws.
4. Exercise all eight forecast shapes, checking unchanged scores for existing callers and
   explicitly restricted categorical, joint and point-evaluated operations. Check
   agreeing and disagreeing sets, a mixture under a declared prior, and a state-indexed
   family with and without a state law. Compare native Gaussian, temporal/event projection
   and posterior conversion fixtures against their existing kernels.

#### D.4 C-2 Plan graph

ADR 0049 holds the graph and compatibility rules. Identity preservation applies to every
existing chain format and lowered chain program.

**Current paths.** `antecedent-contract::propagation_chain::check_propagation_chain` already
checks a dependency-ordered graph of sources and stages. It checks structure, bounds, scalar
representations, legacy operator compatibility and factor ancestry before deriving a `ChainPlan`.
`PropagationChainRecordWire` converts the wire declaration, executes scalar kernels and
seals or replays their results. `analysis/lowering/chain.rs` lowers the checked plan into
the compiler's existing layers. `ChainProgram::write` also binds stage order, representation,
source IDs, dependence status words and shared factors into the lowered program.
`antecedent_core::recalc::RecalcPlan` already evaluates dependencies in order with own and
effective identities, change origins and fresh-process availability. Its dependencies
come from the fixed `Stage` vocabulary. Chain change replay currently recompiles and seals
the modified declaration. Neither path currently provides selective replay of arbitrary
law-valued nodes.

**One lowered graph.** Extend the existing chain planner and lowered payload to hold one
typed value per node. A source node binds a declared law, data estimate, provider or
imported artifact. An operation has one kind from the operation vocabulary, an ordered
vector of input references, canonical parameters and RNG derivation, and a declared
output signature. The inputs may refer to a particular projected coordinate through an
explicit map. A value is a declared law offer from D.3, a point or an enclosure.
Assessment, interval, decision and attribution statements carry their result bindings.
The same graph drives support lookup, execution, demand, replay and recalculation. Plan
nodes refer to whole vector laws. Column count enters memory and work quotes, while
dependency storage counts nodes and input edges.

Admission reads the specifications declared beside the operations (C-38) and the typed
input/output contracts. Compute ledger overlap and evidence authority separately and pass
those facts to the pure predicate alongside form, operation capabilities, coordinates,
reading, alignment and obligations. Bind each executable operation to its existing
compiled unit and give the enclosing study one publication decision. Operations whose
premises can only be checked at runtime produce the specified incomplete obligation or
refusal. Body dispatch follows the admitted operation and input shape. The legacy
operator class still describes a scalar map and is checked when decoding what a legacy
stage can express. The graph's admission rule replaces `class_fits` as a producer/consumer
gate. The decision node reads a law through the existing demand seam and the typed
action-outcome predicate.

**Embedding and compatibility.** Keep legacy handling at format intake and export.
Translate at intake, execute through the shared planner and kernels, and project back
only where an existing artifact contract requires it. New operations use the native
graph declaration and format. Keep version-specific checks only where they preserve an
old record's meaning or decoding rules.

1. Decode and validate the existing wire and deferred-draft contract first. Embed each
   source and stage in its original order, with stable node IDs derived from the existing
   source and stage slots. Keep legacy input-slot and joint-output order. Preserve the
   joint/independent table construction, row selection, factor disclosures, changes and
   deferred binding as typed execution parameters. Map measurement mapping to condition
   under its measurement model, pooling to combine, predictive mapping to roll-forward
   with innovation, and transport to transport. Preserve derived-quantity and utility maps.
   Keep preposterior update as the existing method with its future-study/reference inputs.
   Its derived output signature must account for those inputs.
2. Execute embedded nodes with the existing scalar, enclosure, pooling, preposterior and
   decision kernels and the same RNG and floating-point evaluation order. Keep a
   projection onto the original legacy declaration, checked stage descriptors and sealed
   result fields. Legacy record versions 1 to 4 keep their tags, required features, CBOR
   fields and ordering, float bit patterns, sealed-result encoding and attachment section.
   Preserve the separate deferred-draft identity and the bound record's sealed identity.
3. Feed that projection into the existing canonical writers. The record writer hashes
   concrete source values, canonically sorted factors and changes under the old domains.
   `lowering/chain.rs` also builds a query digest and evidence/source hashes, and
   `ChainProgram::write` contributes the checked stage projection. Keep those inputs
   and the legacy decision/robust-decision wrappers, version branches, receipts and
   program identities. A native node or graph identity must never replace a legacy
   digest at any of these sites. Fresh execution of a legacy declaration through the
   shared planner must reproduce the bytes independently of re-exporting an imported
   payload. A retained public entry point forwards to that shared path.
4. Use a new format discriminator in the existing retained-record family for graphs
   using new vocabulary or metadata. Hash their ordered input references, source law
   identities, operation specifications and parameters, and bound obligations. Treat
   numerical content, imported draw sets and RNG results as separate replay bindings.
   The record includes source bindings and only imported retained draws, plus operation
   declarations, seeds, result digests and lineage. A loader that is given an
   independently retained expected identity recomputes and compares it before accepting
   the replay. Replaying a provider operation requires the same resolved request and
   execution binding. A response that cannot be reproduced requires an explicitly
   imported retained source. Keep the same composition bundle boundary with one plan payload.

An unambiguous legacy record can expose its typed node outputs to new consumers. Where
the legacy vocabulary only says predictive or lacks a coordinate, keep the historical
record replayable under its original contract and use D.3's typed admission for a new
downstream use. D29 and D30 settle B-4 and retire the earlier formats; the identity and byte
preservation in this appendix is superseded by them.

**Changes to existing behavior.** Preserve accepted artifact bytes and identity encodings.
Keep old entry points where a thin adapter is sufficient. If keeping an entry point
would require a separate execution path, identify it for review with its replacement
and the supported scope of historical read, replay and re-export. If implementation
changes an existing Rust or Python call, accepted input, refusal, numerical result or
published claim, record the affected route, before and after behavior, reason and
migration path in the change and the 3.2 release notes. Bind a regression test to the old
and new expectations where applicable. Review any intended compatibility exception
before landing it. In particular, where D29 changes the outcome guard for a converted
chain, document which formerly accepted decisions now refuse and what evidence
or declaration can restore an eligible decision, if any. A mismatch in a required
byte or identity fixture is an implementation failure to resolve before merging.

**Selective recalculation and authority.** Extract the dependency walk from `RecalcPlan`
so both fixed `Stage` receipts and graph nodes use one invalidation algorithm. The fixed-stage
adapter keeps the existing order, receipt labels, identity writer and versioned
`FirstChange`/`RemovalFirst` policies. The graph adapter supplies ordered predecessors and
inputs keyed by source, ledger evidence and typed obligation binding. For each node,
derive an own identity from its declared inputs and parameters and an effective identity
from its own identity and ordered dependency identities. Bind source revisions and source
content separately for reuse so re-estimation under the same law identity still invalidates
consumers when values change. Check retained values against their content bindings and
current evidence authority before reuse. A change to a source,
schedule, assumption or obligation seeds the affected nodes. Visit downstream nodes in
topological order for recomputation or refusal. Keep unaffected stored values and bit
patterns. Report dispositions and change origins in the existing recalculation receipt
model, versioning its wire only where dynamic node keys require it.

Withdrawal, supersession and replacement invalidate current authority for the nodes that
used the source and their dependents. Stored values can still be used for historical replay.
Retained dependencies and per-origin ledger bindings give the planner the affected set even
when other evidence is undeclared. New graph execution quotes node, edge and byte work
through the execution context and keeps existing cancellation and resource refusals.

**Compatibility fixtures and implementation checks.**

1. Keep the [baseline fixtures](crates/antecedent/tests/fixtures/chain_compatibility/README.md)
   from `39c48c65ca76` fixed. They cover versions 1 to 4, a deferred draft and its bound
   result, dependent pooling in an attached record, withdrawal, reweighting, and decision
   and robust-decision exports. Tests pin retained and lowered identities separately.
   The independent v4 identity stream and the facade test
   `site_chain_program_writes_the_dependence_status_by_its_fixed_word` also check the
   canonical writer.
2. Decode and replay those fixed bytes through expected-identity loaders, compare output
   and receipt bits, and compile and re-execute the old inputs through the embedded graph
   to reproduce the same bytes. Compare a mismatched identity and an unsupported
   version/feature against the existing typed refusals. Pin the fixed-stage recalculation
   identities and receipt bytes using the existing planner and receipt tests.
3. Compile a native graph with a shared input, a vector output and two branches. Change
   one branch's source, then change an obligation, and check exact invocation counts,
   unaffected retained bits, receipt origins and downstream invalidation. Withdraw a
   source and check both current refusal and historical replay. Check rejection of cycles
   and evidence overlap, validation of a mismatched content digest, and parity of
   admission for the same declaration from two different producers.
4. Run a graph with operations from different producers as one compiled study, replay
   from one artifact, and exercise the same operations through Python. Use those checks
   for C-31/C-32, then the full nowcast example in P-27.

### Appendix E. Glossary

- **Admission.** An operation admits a law when the law's declaration meets what the operation requires; it then yields a declared law. Hand lists of pairings are not admission.
- **Basis.** What the law is a law of in terms of its source: sampling, posterior, predictive, innovation, bootstrap, empirical, fixed-parameter, plug-in, weighted belief, enumerated (`result_law::Basis`).
- **Carry.** Claiming a record current at a later commit when the code under it is unchanged in meaning; one span from the earn commit, by output equivalence, judgment or re-earn; never a chain.
- **Chain.** A propagation chain: a sequence of stages with a record wire and identity. A chain is never a unit.
- **Closure.** Any result carrying a law is a valid input wherever a law is required (D4); also closure of carriage: every public law-bearing type declares or converts (C-42).
- **Declared law.** A result law plus its declaration (form and operations, coordinates, reading, subject, basis, evidence, obligations, alignment and standing).
- **Design.** The conditions (sizes, truths, settings) over which a measurement record was earned; a run is inside or outside it.
- **Earn.** Produce a record by running its check on a development machine in a controlled build.
- **Input shape.** The form, and the reading, basis, set-or-single and alignment that change what an operation computes; the input side of a unit.
- **Obligation.** An unresolved premise carried on a law or claim with a typed coordinate.
- **Owed.** A record that is not current after a dependency changed.
- **Plan.** The graph of operations compiled from a composition.
- **Premise.** What an operation needs that a declaration does not state; supplied by derivation, a test, an assumption carried as an obligation, evidence, or not at all.
- **Program cell.** A compiled family variant (`ProgramCell`) lowered by the compiler.
- **Reading.** Observational, interventional or counterfactual.
- **Regime.** The declared intervention schedule and regime label of a law (one coordinate).
- **Standing.** What a statement may claim; per statement; never raised by an operation.
- **Subject.** What the law is about: outcome, functional, parameter or disturbance.
- **Supply.** How a missing premise is provided: derive, test, assume, evidence, none (`Supply`).
- **Trail.** The per-operation sequence of measurement records (and, for standing, of each operation's effect) returned with a result, prepared study or plan.
- **Unit.** One operation at one input shape, tracked for support and evidence; its id derives from the lowered program.

### Appendix F. Map from the earlier worklist's items to item ids

Every item of the earlier worklist, by its section and short name.

- Merge of the prior release line: outcome-guard and regime-label fixes once: BR-2; generated tables regenerated: BR-3; combined lists type-check: BR-4; v3.1.0 notes keep the frozen block: AL-1; `release-claims` fails: AL-2.
- Section 1 (state of the branch): section 3 here. Items-per-mark table: section 3.
- Section 2 decisions D1 to D15 and open decisions O2 to O10: section 4 (O10 is D15; O11 is new; all open decisions are now D23 to D32).
- Section 3: B1 to B4: B-1 to B-4; label fix: FX-1; stale comments: FX-2.
- Section 4 (composition rule): ADR rule recorded: D4 and DOC-4; operation specifications: C-38; refusal classes: C-39; generated compositions (formerly the acceptance matrix): C-41; zero engineering refusals: C-40; closure of carriage: C-42; evidence on stored distributions: C-19 to C-27; law-bearing types: C-28 (estimate modules C-29); per-pair surfaces: C-35; producer and consumer tables: C-36; per-origin sources: C-33, C-34; units as operation by shape: C-43 to C-52; specification and replay of the rule: F-1, F-4.
- Section 4.1: forms: C-5; identity: C-6; attributes: C-7; one vocabulary: C-3, C-4; conversions: C-8; plan node to law: C-30; set form and state-indexed: C-9; location-scale: C-10; operation vocabulary: C-13; obligations on declaration: C-11, C-37; standing trail: C-12.
- Section 4.2: plan graph: C-31; demand source over a declared law: C-17, P-14; decision over declared laws and its test file: P-14; per-origin source: C-33; selective recalculation: C-32.
- Section 4.5: owner's read: C-53; trail in results, studies and plans: C-54 to C-56; wording: C-58; composed error: C-59; provenance draft: C-60.
- Section 4.3 rows: transport P-5; condition P-4; roll forward P-6; nowcast P-1; aggregate P-7; reconcile P-3; stack P-8; intervene P-9; counterfactual P-10; interval conformal P-11; interval model-based P-12; assess P-13; decide P-14; attribute P-15.
- Section 4.4 producers: rollout P-6; event forecasts P-7; latent soft-intervention P-10; transported mechanisms P-5; provider samples X-12; assessment forecast laws P-13; scalar state-space and BVAR P-2; `forecasting.py` Y-12.
- Section 5 obligations: bound scope, composition and Python coordinate: S-14; Lean model and rules: S-15; extracted model: S-16; host schema: S-17. Provider laws: declaration X-2; composition X-3; interval X-4; finite-table X-5; closed form in Python X-6; plan identity X-7; tutorial X-10. Ledger specification: S-1 to S-7, S-13. Size limits: L-1 to L-7 and BR-8. Predictive laws and external models not in an item: P-16, P-17, P-15, P-18, P-19, P-20, P-22, X-1, X-8, X-9, X-10, P-26, P-27. Not started: P-23, P-24, P-21, P-25, DOC-1.
- Section 6 (Python): Y-1 to Y-7 (the provider-law page is DOC-2), Y-8, Y-10, Y-11.
- Section 7 (assurance wiring): W-1 to W-32; statement standing sites F-8; adversarial cases F-6; two-external pin BR-8.
- Section 8 (first build): pin BR-8; V-1 to V-8. Section 9: V-9.
- Section 10 (after the prior release locks): second merge BR-5; release notes AL-1; carry AL-3; claims blocks AL-2; coverage measurements AL-5.
- Section 11: vocabulary mapping D.1; operation locations C.2; gaps D.2.

New in this file: C-1, C-2 (design reviews), C-43 to C-52 split by family, C-61, C-62, S-8 to S-12, F-1 to F-9, X-11, X-12, Y-9, Y-13, Y-14, BR-5 to BR-11, AL-4, D16 to D21, O11.
