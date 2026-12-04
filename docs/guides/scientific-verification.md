# How Antecedent checks its scientific methods

You can follow a numerical claim in Antecedent from its source method to the calculation that checks it, the test that consumes that calculation, and the evidence status reported with a result. This guide follows that path through augmented inverse-probability weighting (AIPW), then uses arrow strength to show a second kind of mathematical check.

Antecedent's development applies high-assurance engineering principles. The practical question behind that approach is: **what evidence supports this particular answer?** A published method, a passing test and a measured interval answer different parts of that question. The records keep those distinctions available for review.

For the shorter introduction, read [Assurance](../concepts/assurance.md). For interpreting an analysis you have already run, start with [Results are claims](../concepts/results-are-claims.md). The first two sections define the evidence model and how its records are earned. The rest of the guide is the worked AIPW and arrow-strength example.

## The evidence model

Every reported answer rests on one small model. Five terms carry it. Other pages link here rather than restate it.

| Term | Meaning | Effect |
| --- | --- | --- |
| **Supported** | A unit has a provenance record and an executed independent verification check (known truth, an analytic value, or a reference implementation) with a current passing record in the verification-records ledger. A change to anything a check depends on makes its record owed and the unit `not_supported` until it is re-earned on a development machine (see [Earning and checking the records](#earning-and-checking-the-records)). A unit that reports an interval also has an independent construction check of that interval. A unit is a support-matrix cell, a graphless design-family row, or a capability outside the matrix. | The route runs. |
| **`not_supported`** | A unit lacks that evidence, including a current passing record of a check it cites (the missing evidence reads `flagged: <selector>`). A failing check is never recorded, so it leaves the unit here. | A release build refuses with reason `not_supported`, a detail, and the missing evidence. |
| **Scientific refusal** | The question is not identified, is a typed n/a, has an invalid declaration or input, names no such method, or is numerically impossible. A run that exceeds a resource limit or is cancelled is an operational failure, not a verification statement, but it is likewise never `not_supported`. | Refuses in every build, with its own reason code, never `not_supported`. |
| **Calibration status** | `calibrated`, `outside_measured_scope`, `measured_below_nominal` or `not_measured`, derived from coverage records. | Attached to every reported interval. It never refuses and never changes support; `measured_below_nominal` only annotates the result. |
| **Development build** | Cargo feature `development`. In Python, build with `scripts/dev_python.sh` and read `antecedent.build_flavor()`. | Runs `not_supported` routes. A unit with an admitted compile recipe is supported whatever the currency of its records. Results carry `would_refuse` (the code, the detail and the missing evidence) for everything a release build would refuse, owed or flagged records included. Release consumers refuse development-stamped artifacts. |

The machinery behind the model:

- `antecedent_core::support_gate::require_supported` is the only place a `not_supported` refusal is built. `scripts/gate_refusal_sites.py` enforces that.
- `scripts/gate_support.py` applies the one support rule to every unit and prints the one support count: supported units, with the not-supported units split into those owed only verification records and those missing other evidence. It reads the ledger through `assurance/verification/verification_records.py`. It does not fingerprint or record anything itself. Route counts are never a support count.
- Estimator declarations (`crates/antecedent/src/strategy_table/targets.rs`) list the estimators valid for a cell. An explicit `estimator=` may choose any estimator listed for the cell. The listed set equals the declared-valid set (the `estimators` of each recipe in `assurance/support/generated/matrix_recipes.toml`).
- Measurement records (`assurance/measurement/records.toml`) are measured by a separate measurement flow. A record is current while its dependency manifest matches. A changed input makes it owed. A probe (`assurance/measurement/measurement_probe.py`) decides whether the measured numbers still reproduce. A measurement record never changes support and never refuses a route. CI fails while one is owed (see [Earning and checking the records](#earning-and-checking-the-records)).
- Verification-test records (`assurance/verification/records.toml`, managed by `assurance/verification/verification_records.py`) record passes of the verification assertions with their dependency manifests. Only owed tests rerun. A recorded pass is evidence for support. It is never a measurement. A unit is supported only while every verification check it cites has a current record. The embedded support data (`crates/antecedent/data/support_matrix.json`, `crates/antecedent-io-core/data/unit_support_status.json`) carries each unit's `status` and `missing_evidence`, derived from the evidence registries and the ledger by `scripts/generate_support_matrix_docs.py`. The release build refuses an owed unit like any other `not_supported` route.

## Earning and checking the records

Supported means provenance plus an independent check with a current passing record. This section is the canonical description of how those records are earned and checked. Other pages link here.

### What a record depends on

Every verification pass, measurement and probe attestation references a content-addressed dependency manifest, stored in `assurance/evidence_objects/` (a pass by its `assurance/passes.json` entry), written when the evidence is earned (`scripts/evidence_earning.py`). A manifest binds the exact record (the assertion, or the measurement and its numbers) and lists everything it depended on:

- The sources and manifests of every workspace crate in the test crate's dependency closure, plus the test file, its module directory and shared helpers. Verification assertions are Rust tests. A Python test checks that the binding returns the Rust result and runs in the engineering lane.
- The membership of each source and input directory (every file git does not ignore), so an added, removed or renamed file is a change. Ignored build products and host files are never inputs.
- Embedded include files (`include_str!`, `include_bytes!`, `include!`) and the files and directories read at run time by literal path.
- Inputs a site builds at run time, which cannot be followed statically, declared in `assurance/fingerprint_inputs.toml`. A source with an undeclared dynamic input fails. It is never skipped. The same file declares fixtures and oracle files the citing claims name.
- Build scripts and the paths they declare with `cargo:rerun-if-changed`.
- `Cargo.lock`, the workspace manifest (version-only bumps change nothing), `rust-toolchain.toml`, `.cargo/config.toml`, the compiler pinned in `tools/evidence-analyzer/pin.toml`, the build configuration and every `ANTECEDENT_*` variable a source reads.

Evidence is earned in the canonical environment only: the default build configuration (lint levels aside) and no `ANTECEDENT_*` variable a source reads set. Earning also refuses untracked files among its inputs. Together these make a manifest written on a development machine current in a clean checkout.

Earning builds every owed test target in one audited Nix derivation from the committed source (`assurance/nix/`), with coverage instrumentation and a compiler inventory of every workspace item (`tools/evidence-analyzer/driver.rs`). A Rust assertion's sources are then reduced to the items it depends on (`scripts/evidence_items.py`): the whole text of every function coverage shows it executed, the signature of every function those name, the whole text of every type, constant, static, trait, alias and macro they use (and what those use in turn), the header of each impl it runs in, and the `mod` declarations and crate attributes that compile each file. How names and methods resolve is guarded: the items and imports of a used name in its module, glob imports, same-named inherent methods of a receiver type, the impls of in-scope traits that an earlier method-probe step could find, and every `macro_rules!` of a used macro's name. An edit to anything else, such as an unexecuted body, a new file, estimator, variant, impl or import elsewhere, or a comment or layout change, leaves the record current. An edit to anything it depends on owes it. Items are hashed by their tokens, so comments and whitespace never count. Doc comments count only under a macro that may read them. Positions are not inputs unless the executed code reads them (`file!`, `line!`, `column!`, `Location`, panic hooks or backtraces). Such an assertion keeps its files whole. So do files read as data, files the item parser cannot read, and compilations with unreviewed compile-time code. A data file is an input only when a selected item reads it. Each file's item table is stored once by content. A manifest entry names the table and selects items by index. A file whose bytes are unchanged is current without being parsed. Tables, inputs and every large part of a manifest are objects in `assurance/evidence_objects/`, one line per object in 256 shards (`assurance/evidence_objects/README.md`), so what many records share is stored once.

A measurement runs its replicates on the uninstrumented build and a slice of them under coverage, so a function its executed code names may run in a replicate the slice did not. It is bound to the whole text of every such function, transitively, except what the measurement cannot enter (`scripts/evidence_reach.py`): a `match` arm, an `if let` block or the statements after a `let … else` whose pattern names an enum variant no code that can run builds, and a function with a parameter of a struct no code that can run builds. An enum or struct that anything but a constructor written in source could build (a derive that builds values, a `#[repr]`, a default variant) is never treated this way. An executed position the analysis did not expect withdraws it for that record. A file compiled in place by `include!` is selected by item like any other.

The build's Nix recipes, the flake lock and the policy code are inputs by what they say (`scripts/evidence_recipes.py`): a Nix expression by its tokens, the lock by the locked entries the recipes read, Python by its syntax tree without docstrings. A comment or a layout change in one owes nothing. The contents of a string, a builder script included, count exactly.

`scripts/evidence_manifests.py` checks manifests. It hashes each input once per invocation and uses no compiler, Cargo metadata or network. The policy that writes manifests is named in the manifest (`compiler-items-v2`). Changing the policy renames it, which owes every record of a policy the checker no longer lists. `compiler-items-v1` bound a superset of what the current policy binds and stays listed. `scripts/narrow_evidence_binding.py` rebinds a current record of it to the narrower selection without measuring again. Run it directly to see each record's reasons and which inputs each record depends on.

Derived status is not evidence. The status and `missing_evidence` fields of the embedded support data, the attesting record ids, and each ledger's own fingerprint, manifest, commit and time columns are removed before hashing, so re-deriving support from the ledgers never invalidates them.

### Owed, current and measured_below_nominal

A record is **current** while its manifest still matches the tree, and **owed** when an input changed, the record has no manifest, or there is no record. The two kinds of record owe differently:

| Record | Owed means | Effect |
| --- | --- | --- |
| Verification (`assurance/verification/records.toml`) | The assertion changed or something it depends on changed, or it was never recorded. | The unit that cites it is `not_supported` (`flagged: <selector>`) until the assertion is rerun and its pass recorded. CI fails. |
| Measurement (`assurance/measurement/records.toml`) | An input of the measurement changed and no current probe covers it, or an interval route has no record. | No effect on support and no refusal. CI fails until it is measured. |

`measured_below_nominal` is a measurement *status*, not an owed state. A record can be current and show that the measured coverage fell below nominal. The result carries that annotation. It changes neither support nor routing.

A test is a verification test because it declares a unit with `evidence_unit!` (in its body or a function it reaches) or because the evidence trace records it returning a unit's result, and only where it sits allows that basis. Engineering tests are never verification tests: a test in an engineering file (`crates/*/tests/<stem>_engineering.rs`, or a file a `suite_engineering_NN` binary compiles) is engineering whatever it declares or returns; an inline `#[cfg(test)]` test under `src/` is a verification test only when it declares its unit; a test in an assurance file (an integration-test file with its own binary or in a `suite_NN` binary) is one when it declares or returns a unit. A test changes lane by moving between an assurance file and its `<stem>_engineering.rs` sibling. No list of them is written by hand: `scripts/verification_tests.py` derives them into `assurance/verification/generated/verification_tests.toml`, reading each test's statement from its doc comment and its fixtures from the paths its source names. They are excluded from the engineering lane and recorded exactly like cited ones.

### Earning locally, checking in CI

Verification tests and measurement are **earned on development machines**, rerunning only what is owed. Every run includes engineering.

| Command | What runs |
| --- | --- |
| `bash scripts/test.sh` | Engineering, then the owed verification assertions, then the owed measurements. Stops at the first failure and prints what it reran. |
| `bash scripts/test.sh engineering` | Engineering only. |
| `python3 scripts/earning_plan.py` | Read-only JSON for the checked unit index. Exact selectors are grouped by Cargo target and features. Obligations lacking a schedulable Rust definition are listed separately. |
| `bash scripts/test.sh verification` | Only the owed verification assertions. Passes are recorded as each Rust test target finishes, so an interrupted run keeps its progress. |
| `bash scripts/test.sh verification --only PATTERN` | The owed verification rows whose selector, test path or id contains `PATTERN` or matches it as a glob. Use it while iterating on one test. |
| `bash scripts/test.sh measurement` | Only the owed measurement records (`assurance/measurement.sh --owed`). It needs a clean committed tree. |
| `bash scripts/test.sh measurement --only PATTERN` | Owed work whose group label, record id or test, or route matches `PATTERN`. |
| `bash scripts/test.sh verification --all`, `measurement --all` | Rerun everything. Manual; no CI job or release runs them. |

After a run, commit `assurance/verification/records.toml` and the coverage records (and the files the collector regenerates). `bash assurance/verification.sh status` and `python3 assurance/measurement/measurement_status.py status` list what is owed without running anything. A run deletes the stored evidence (manifests, input groups, item tables) that no record reaches any more as it finishes. `bash assurance/verification.sh prune` does so on demand. Git history keeps every superseded file.

CI and releases **never execute either lane and never record anything**. They only check that every record is current:

```bash
bash assurance/verification.sh status --check   # exit 1 while any verification record is owed,
                                                      # or stored evidence no record reaches remains
python3 assurance/measurement/measurement_status.py --check          # exit 1 while any measurement record is owed
```

The `static` job runs both, and the `verification` job runs the same pair alone. The release candidate requires them to pass. It re-runs nothing.

A supported route can report an interval whose calibration status is `not_measured`, and the result says so. A model-conditional response can be useful without a design that identifies the real-world effect. Successful execution preserves that status.

## Follow the claim, then its evidence

An estimand is the quantity a scientific question asks for: an average effect in a population, for example. An estimator is the procedure used to estimate it. A check needs to name both precisely enough to distinguish the requested calculation from a nearby one.

| Evidence | The question it answers | Where to inspect it |
| --- | --- | --- |
| Method provenance | Which method is implemented, under which assumptions and deviations? | [Algorithm provenance](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/provenance/README.md), and `result.method_provenance` on each result |
| Independent numerical checks | Does a named calculation agree with a reference derived separately? | [Oracle closure](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/oracle_closure.toml) |
| Supported | Which combination of question, structure, inference and estimator has provenance and a currently passing independent verification check, so it runs? | [Support matrix](../support-matrix.md) |
| Calibration status (annotation) | How did the uncertainty procedure behave across repeated simulated datasets in a measured setting? | [Coverage records](../development.md#coverage-records) |

These checks have different scopes. Agreement on a coefficient does not establish an entire workflow's interval coverage. A supported average effect does not automatically support a derivative or a decision built from it. The evidence needs to follow the operation that produces the claim.

## AIPW: start with the method record

AIPW combines an outcome model with a model of treatment assignment. For a binary treatment, its average-effect score has the form:

```text
score = μ₁(X) − μ₀(X)
        + T·(Y − μ₁(X))/e(X)
        − (1 − T)·(Y − μ₀(X))/(1 − e(X))
```

Here, `e(X)` is the fitted treatment probability, and `μ₁(X)` and `μ₀(X)` are fitted outcome means under treatment and control. Identification still requires assumptions such as unconfoundedness given the adjustment variables and adequate treatment overlap. The score itself cannot establish those assumptions from observations.

Open [estimate.aipw.toml](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/provenance/estimate.aipw.toml). Its paper entries name the source literature. Its implementation deviations explain which parts of that literature apply to the actual routes.

The distinction matters here. The untrimmed, all-observed ATE route uses five-fold cross-fitting: nuisance models are fitted on other folds before scoring a held-out row. The treated-population, untreated-population, trimmed and predicate-target routes fit their nuisances on the full sample. The record explicitly withholds the cross-fitting guarantees for those full-sample routes. It also names the fixed logistic-propensity and linear-outcome families rather than implying support for arbitrary machine-learning nuisances.

That is what provenance contributes beyond a citation: it connects a method's premises to specific implementation choices. The [provenance rules](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/provenance/README.md) also require disclosure of implementation exposure, source attribution and material deviations. A record's presence alone does not show that someone has checked every theorem against every code path.

The AIPW record makes its own review boundary explicit. Its `method_review.status` is `reviewed_with_limits`. The review did not retrieve the cited publications. It compared the scoped implementation with standard definitions evaluated by separately written numerical references. This is a bounded implementation review, with that limitation recorded.

## Reconstruct the numerical answer independently

The AIPW review links a [reference generator](https://github.com/iridae-dev/antecedent/blob/v3.1.0/crates/antecedent-estimate/tests/oracle_data/aipw_reference.py), its [frozen numerical output](https://github.com/iridae-dev/antecedent/blob/v3.1.0/crates/antecedent-estimate/tests/oracle_data/aipw_reference.json), and the [Rust assertions that consume it](https://github.com/iridae-dev/antecedent/blob/v3.1.0/crates/antecedent-estimate/tests/aipw_reference.rs).

The reference uses 60-digit arithmetic through mpmath. It fits its own logistic propensity model and arm-specific least-squares outcome models without importing Antecedent. Higher precision helps distinguish rounding from a formula discrepancy. The separate calculation provides the comparison.

For the trimmed ATE, the reference checks uncertainty by a different route from the implementation's influence formula. It perturbs each observation's case mass, refits the estimator and calculates how the final estimate changes. A case mass is the weight an observation receives in that refit. The derivative measures how much that observation contributes to local variation in the fitted answer.

This exposes an important distinction between two sets of observations. Trimming removes rows from the outcome fits and the final average, but the propensity model is still fitted on every row. A trimmed-out observation can therefore affect the estimate through that model. The derivative must account for it.

The reference holds membership of the retained set fixed while taking this derivative. It checks that local calculation. It does not establish behavior at a discontinuous trimming boundary.

### The assertions compare effects and standard errors

The Rust test `trimmed_ate_matches_the_refit_and_its_case_mass_derivative` reads the frozen tables, executes Antecedent's estimator and compares both its effect and analytic standard error. It uses relative tolerances of `1e-8` for the effect and `1e-6` for the standard error.

Separate assertions check treated- and untreated-population estimates against their stated efficient influence functions. Another uses recorded folds to compare the cross-fitted ATE. Those tests answer distinct questions: the treated-population variance check is not presented as the case-mass derivative of the estimator under arbitrary misspecification.

The record reports a defect found through this review. The trimmed estimator's propensity correction originally used only retained rows, even though all rows shaped the propensity fit. The corrected influence accounts for every row. The recorded standard errors changed by about 0.3–0.9% on the reference tables. The [resolved finding and its scope](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/provenance/estimate.aipw.toml) remain beside the evidence.

The example shows why a close point estimate can coexist with an incorrect standard error, and why checking the refitted procedure can reveal more than comparing two implementations of the same influence formula.

### Read the exclusions with the successful comparisons

This AIPW review excludes bootstrap inference, penalized propensities, sampling weights, custom targets, cluster-DML, and cluster, multiway and HAC standard errors. Its multiprecision generator has retained output, but the record says the generator is not run in a locked isolated environment or wired into a gate. The Rust tests compare against its frozen output.

There is also a separate [AIPW conformance fixture](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/conformance/estimate/aipw/expected.json). It checks an estimate against the known effect of a simulated structural model. Its historical DoWhy block ran propensity-score weighting, not AIPW, and the executing assertion does not compare that block. The fixture therefore labels it as context rather than external AIPW evidence.

These are useful checks with different propositions. Combining their names into a general “externally validated AIPW” claim would lose the distinction the records preserve.

## Arrow strength: derive the same quantity two ways

The [arrow-strength reference](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/conformance/attribution/arrow_strength/reference.py) checks linear-Gaussian structural models. An edge's coefficient alone does not describe the variation it transmits: the parent's variance matters too.

In the [fixture](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/conformance/attribution/arrow_strength/expected.json), one parent has variance 100 and coefficient 0.75. Another has variance 0.001 and coefficient 2.5. Their variance contributions are respectively:

```text
0.75² × 100   = 56.25
2.5² × 0.001 = 0.00625
```

Ranking by absolute coefficient would reverse that ordering.

The reference also derives the edge's causal strength as a divergence between the original joint Gaussian law and the law after cutting that edge. The cut feeds the child an independent copy of the parent drawn from the parent's marginal distribution. It computes that divergence from covariance matrices, exact rational determinants and inverses, and a 60-digit logarithm. It separately evaluates the closed form:

```text
strength = ½ ln(1 + β² Var(parent) / σ²_child)
```

Here `σ²_child` is the child's disturbance variance. The two calculations agree to `1e-40` on the reference cases, including a model with correlated parents. The [executing attribution tests](https://github.com/iridae-dev/antecedent/blob/v3.1.0/crates/antecedent-attribution/src/anomaly.rs) compare the product with those expected values.

This reference uses only the Python standard library and retains a locked script environment. Its review still names a shared premise: both derivations use the same definition of the edge cut. Agreement cannot independently rule out a shared misunderstanding of that definition. The fixture also distinguishes asserted outputs from contextual fields and makes no uncertainty or calibration claim.

## Keep a review attached to what was reviewed

Evidence can become stale when an implementation, a reference or an assertion changes. Method-review records bind the provenance content and named artifacts with content digests. Fixture reference reviews similarly record their generators, comparison helpers, environment locks, assertions and numerical payloads.

For example, [the provenance checker](https://github.com/iridae-dev/antecedent/blob/v3.1.0/scripts/provenance_links.py) compares a method review's stored artifact digests with the files currently present. Source and test artifacts bind the named items the review read, so editing one of those items without updating its review produces a stale-artifact problem, and editing another function in the same file does not. Changing citation or deviation content can also invalidate the recorded review.

A digest establishes which bytes were reviewed. A reviewer must still determine whether the reference is independent, the assertion exercises the claimed behavior, and the verification correspondence is justified. Updating a hash alone does not perform that review.

## Measure uncertainty as a complete procedure

A numerical reference checks selected calculations. Measurement asks how an uncertainty procedure behaves over repeated datasets from specified generating processes: how often an interval covers its target, how often the procedure reports an answer, and how useful the reported intervals are.

The measured procedure needs to include the operations that affect its answer, such as fitting, sample splitting, selection and resampling. Evidence for individual components does not establish coverage for their composition. Monte Carlo error also matters: an observed coverage fraction is itself an estimate.

Antecedent retains measurement records with their settings and source revision. [Development's coverage documentation](../development.md#coverage-records) explains how code dependencies are assigned to facets and how attestation checks whether a measurement still applies. Relevant changes require affected measurements or the reviewed replay evidence permitted by that process. CI checks applicability. It does not rerun every simulation on every commit.

[Measurement runtime and evidence reuse](../../assurance/measurement/measurement-runtime.md) explains the operational side: frozen measurement sources, seed domains, retained tallies, producer executables and partial-run recovery. Historical measurements and successful component checks do not automatically confer current measurement. Read the matching status for the procedure and build in use.

## Read the evidence in the result

A result reports identification, support, uncertainty, assumptions and measurement separately. [Results are claims](../concepts/results-are-claims.md) explains those fields, and [reading a result](../start/reading-a-result.md) shows how to inspect them.

The result carries the pieces of the model above. It says whether its route is supported. In a development build, it also says `would_refuse`. It carries the identification, the calibration status of each interval, the published methods behind its route (`result.citations()`) and what the measurement records of its unit say about each of its products (`result.measurement`). See [citing a study](citing-a-study.md).

Loading an exported result checks that the artifact is intact and recomputes nothing. Opt-in replay recomputes the published numbers and reports any part that is not intact, not replayable or a mismatch. Neither checks the verification assumptions about the real system. Those remain the researcher's responsibility.

To assess a capability, follow the target through its method record, the independent calculation, the executing assertion and the applicable measurement. Each link should state what it establishes and leave its limits visible to the next person or program using the answer.
