# How Antecedent checks its scientific methods

When Antecedent reports an effect, interval, prediction or decision, what justifies relying on it? The answer is not a single test or a general claim that the library is validated. Antecedent's assurance program connects each executable scientific capability to the methods it implements, checks of what it computes, measurements of its outputs, and evidence that the ways into it handle difficult inputs. The records are tied to the code they examined, so a change can trigger review rather than silently inheriting an old pass.

This guide explains the program, what its evidence means for a result, and how it is earned and maintained. It then follows an AIPW estimate from a published method through an independent calculation and an executing test, and shows a second mathematical check of arrow strength. For a concise introduction, see [Assurance](../concepts/assurance.md); for a result in your hands, see [Reading a result](../start/reading-a-result.md).

## The evidence model

Assurance begins with a **unit**: a specific executable route or construction, including the operations it composes. For a matrix route, the question, structure, inference and other choices matter. A passing check of one combination does not automatically establish another. The unit inventory is derived from what the compiler can lower; the [unit index](../../assurance/unit_index.json) connects those units to their claims and evidence.

| Evidence | What it establishes | What it does not establish |
| --- | --- | --- |
| **Method provenance** | The sources, assumptions, implementation choices and material deviations behind a method; which published conclusions transfer. | That citing a paper proves its guarantees apply to every implementation or input. |
| **Verification** | A named assertion executed against a stated reference, such as a hand-derived value, constructed truth or independent implementation. Evidence is credited to the unit the test actually exercised or explicitly declared. | That every real-world use satisfies the method's assumptions, or that a component check proves an entire composed workflow. |
| **Measurement** | How a published product behaved on specified synthetic data with known truth. Depending on the product, this can include point accuracy, decision quality, interval coverage and Monte Carlo uncertainty. | Universal performance outside the measured settings, or correctness established solely by a favorable simulation. |
| **Identity and formal checks** | Selected properties of identities, encodings, state transitions and other operations, using recorded tests and, where applicable, bounded verification or machine-checked proofs. Each record states its premises and scope. | A proof of the whole library, every possible input, or the causal assumptions in an application. |
| **Adversarial and fuzz evidence** | How recorded entry points, artifact formats and operation boundaries handle malformed or challenging inputs. Adversarial campaigns also test whether chosen mutations are caught; fuzzing explores inputs within its harness and budget. | Scientific correctness or statistical coverage of the computations reached through those surfaces. |

These forms of evidence reinforce one another, but they answer different questions. Engineering tests, lint, formatting and other release gates also protect the implementation; passing them does not replace scientific verification or measurement.

For example, the formal program includes Lean specifications and proofs, checks of selected translated Rust kernels against specifications, and bounded Kani harnesses. Other correspondences are reviewed or exercised by tests rather than proved; each [formal record](../../assurance/proofs/README.md) names its own scope and assumptions. Fuzz and adversarial records are attached to the surface exercised, not inferred merely because a test reached another surface. This makes gaps visible and lets an assessor distinguish a proof from a test, and a bounded campaign from an exhaustive guarantee.

### What support and release standing mean

A **supported** unit has a compiler recipe and the required method provenance and current verification evidence. A passing test must support the particular claim it makes: for example, comparing a coefficient alone does not establish an interval or an end-to-end decision. The [support matrix](../support-matrix.md) and [support lookup](../support-lookup.md) help locate the relevant combination.

Release standing has additional requirements. A unit that publishes a scientific product owes current measurement of that product: an interval needs coverage evidence; a point estimate or decision needs an appropriate score against known truth. A release build refuses a producing unit whose required measurement is missing or flagged. Entry points and artifact formats also have fuzz and adversarial standing; a release build refuses a surface whose required records are missing or flagged. These requirements are separate from the rule that determines scientific support. The exact current release standing is generated into the build; the runtime does not search the ledgers on every call.

What a **current measurement says** is different from whether the required record is current. For an interval, `calibrated` means a matching current measurement applies to the reported setting; `outside_measured_scope`, `measured_below_nominal` and `not_measured` communicate other outcomes. A below-nominal result or a use outside the measured range is an annotation, not a refusal merely because of that finding. The absence of required current measurement, by contrast, affects release standing. A favorable record does not extend its evidence beyond the settings it measured.

When required evidence is missing, a release build reports a `not_supported` refusal with the missing evidence. A development build can run an admitted route to earn or investigate evidence and reports what the release build **would refuse**; running it does not create support. Scientific refusals, such as a question that is not identified or an invalid input, are distinct and apply in development as well. Cancellation and resource exhaustion are operational outcomes, not statements about scientific identification.

These distinctions matter for users: a supported and measured method can still be inappropriate for a particular study. Antecedent can report assumptions and what its checks established; it cannot determine from a successful call that the causal assumptions hold in the real world. The program is high-assurance engineering, not certification or a formal proof of the entire system.

## Earning and checking the records

Evidence is **earned** by executing the relevant check or measurement and retaining its result and scope. A verification pass, for example, identifies the assertion and its execution; a measurement retains the generating setting, score and enough evidence to bind it to the producing code. A test that fails is not turned into a passing record. Partial passing work can be retained while a complete measurement remains owed.

### What a record depends on

A record is attached to a content-addressed dependency manifest in [the evidence object store](../../assurance/evidence_objects/README.md). The binding includes the evidence and its relevant code, tests, fixtures, build inputs and policy. Executed-code coverage and compiler analysis help select relevant Rust items, their dependencies and resolution context. Measurement also accounts for code its simulations can reach beyond the instrumented slice. Inputs that cannot safely be narrowed can retain a broader binding. Generated standing tables are outputs of assurance, rather than evidence for themselves.

Verification uses the instrumented execution and compiler inventory to bind executed function bodies, relevant signatures and the types, constants, macros and name-resolution context they use. For measurement, simulations run on an uninstrumented binary while an instrumented slice helps bind the relevant execution; the binding also follows code the simulations may reach. Fixtures and declared dynamic inputs remain part of the evidence. The Nix build and pinned tooling record how the checked artifacts were produced. See [the evidence object store](../../assurance/evidence_objects/README.md) for the retained manifests.

The intent is to flag records whose evidence may no longer apply, not to make every record depend on every edit. Token-based item bindings can ignore irrelevant formatting and comments, while changes to a used item, reference, fixture or relevant build input require attention. Some inputs are conservatively bound at file or tree scope. A fingerprint identifies what was examined; it does not itself establish that an assertion is scientifically adequate.

### Owed, current and measured_below_nominal

A record is **current** when its evidence still applies to the checked source, including an accepted carry where applicable. A missing record is owed; a changed dependency flags an existing record for review. A current measurement can report below-nominal performance. That is a finding about the measured procedure, not a reason to rewrite its acceptance criteria or call the measurement a verification pass.

A flagged record does not automatically mean the scientific claim changed or the whole simulation must be repeated. Depending on the record and change, the program can use a matching output or measurement probe, a documented review that carries the evidence from the old fingerprint to the new one, or a fresh earn. A carry is a specific, reviewable judgment anchored to the earlier evidence and changed inputs; it is not a new experiment or a blanket waiver. A mismatch or a change that affects the claim requires appropriate new evidence. See [ADR 0031](../../adr/0031-unified-evidence-records.md) and [measurement runtime and evidence reuse](../../assurance/measurement/measurement-runtime.md).

### Earning locally, checking in CI

The assurance ledgers retain expensive scientific verification and measurement results so that CI can check their currency without rerunning every simulation on every change. The release gates also check other required evidence and generated inventories. The exact work a developer needs depends on what is owed:

| Command | Purpose |
| --- | --- |
| `python3 scripts/earning_plan.py` | Inspect the checked unit index and the verification and measurement work it identifies. |
| `bash assurance/verification.sh status` | Inspect verification standing and owed checks. |
| `python3 assurance/measurement/measurement_status.py status` | Inspect measurement standing and owed records. |
| `bash scripts/test.sh engineering` | Run the engineering test lane. |
| `bash scripts/test.sh verification` | Earn owed verification assertions. |
| `bash scripts/test.sh measurement` | Earn owed measurements from a clean committed source. |
| `python3 scripts/surfaces.py check` | Inspect fuzz and adversarial surface standing. |
| `python3 assurance/proofs.py check` | Check the formal group, operation and identity inventories, and associated receipts. |

Focused selectors and additional earning commands are described in [measurement runtime](../../assurance/measurement/measurement-runtime.md), [formal checks](../../assurance/proofs/README.md) and the scripts' help. Review and commit the resulting records and generated outputs. `assurance/unit_index.json` is a generated view of the units and their evidence, not a substitute for the underlying receipts.

## Follow the claim, then its evidence

An estimand is the quantity a scientific question asks for: an average effect in a population, for example. An estimator is the procedure used to estimate it. A check needs to name both precisely enough to distinguish the requested calculation from a nearby one.

| Evidence | The question it answers | Where to inspect it |
| --- | --- | --- |
| Method provenance | Which method is implemented, under which assumptions and deviations? | [Algorithm provenance](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/provenance/README.md), and `result.citations()` on results |
| Independent numerical checks | Does a named calculation agree with a reference derived separately? | [Oracle closure](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/oracle_closure.toml) |
| Supported | Which combination of question, structure, inference and estimator has provenance and a currently passing independent verification check? | [Support matrix](../support-matrix.md) |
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

The AIPW review links a [reference generator](https://github.com/iridae-dev/antecedent/blob/v3.1.0/crates/antecedent-estimate/tests/oracle_data/aipw_reference.py), its [frozen numerical output](https://github.com/iridae-dev/antecedent/blob/v3.1.0/crates/antecedent-estimate/tests/oracle_data/aipw_reference.json), and the [Rust assertions that consume it](https://github.com/iridae-dev/antecedent/blob/v3.1.0/crates/antecedent-estimate/tests/aipw_reference.rs). Together they let a reader inspect the reference calculation, the values retained from it and the comparisons actually executed.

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

A numerical reference checks selected calculations. Measurement asks how a published product behaves over repeated datasets from specified generating processes. For an interval, it can record how often the interval covers its target, how often the procedure reports an answer, and how useful the reported intervals are. Point estimates and decisions can instead be scored against their known targets.

The measured procedure needs to include the operations that affect its answer, such as fitting, sample splitting, selection and resampling. Evidence for individual components does not establish coverage for their composition. Monte Carlo error also matters: an observed coverage fraction is itself an estimate.

Antecedent retains measurement records with their settings and source revision. [Development's coverage documentation](../development.md#coverage-records) explains how code dependencies are assigned to facets and how attestation checks whether a measurement still applies. Relevant changes require affected measurements or the reviewed replay evidence permitted by that process. CI checks applicability. It does not rerun every simulation on every commit.

[Measurement runtime and evidence reuse](../../assurance/measurement/measurement-runtime.md) explains the operational side: frozen measurement sources, seed domains, retained tallies, producer executables and partial-run recovery. Historical measurements and successful component checks do not automatically confer current measurement. Read the matching status for the procedure and build in use.

## Read the evidence in the result

A result reports identification, support, uncertainty, assumptions and measurement separately. [Results are claims](../concepts/results-are-claims.md) explains those fields, and [reading a result](../start/reading-a-result.md) shows how to inspect them.

The result carries the pieces of the model above. It says whether its route is supported. In a development build, it also says `would_refuse`. It carries the identification, the calibration status of each interval, the published methods behind its route (`result.citations()`) and what the measurement records of its unit say about each of its products (`result.measurement`). See [citing a study](citing-a-study.md).

Loading an exported result checks that the artifact is intact and recomputes nothing. Opt-in replay recomputes the published numbers and reports any part that is not intact, not replayable or a mismatch. Neither checks the verification assumptions about the real system. Those remain the researcher's responsibility.

To assess a capability, follow the target through its method record, the independent calculation, the executing assertion and the applicable measurement. Each link should state what it establishes and leave its limits visible to the next person or program using the answer.
