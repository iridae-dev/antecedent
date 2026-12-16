# Preparation across operation families

Run `python3 scripts/preparation_inventory.py` from the checkout for the source inventory.
The scientific index and implementation registries answer different questions. One
scientific family may use many execution variants. A direct compiler call from a binding
can be followed immediately by execution. It does not establish that Python retains the plan.

## Lifecycle

1. Bind immutable inputs, validate the declaration and prepare its diagnostics. Do not fit,
   run a search, publish a result or accept a proposed structure in this step.
2. Execute against the checked binding. Recheck execution budgets, cancellation, mutable
   evidence and review gates where the operation consumes them.
3. Return a result with its native claims, evidence and artifact identities. Keep the
   prepared plan usable for another execution. Changed scientific inputs require a new
   binding or an explicitly supported rebind.

Use `ant.prepare` and `ant.estimate` for estimation. A distinct family can expose
`family.prepare(...)` and `prepared.run()` for an operation that does not estimate an effect.
Keep existing explicit compile and execute methods available.

## Audit scope

The initial index contains 3,946 scientific units in 60 kind/family groups.
The source scan also finds 70 sealed execution variants and 54 compiled terminal types.
These are inventory counts. They include unsupported scientific combinations and internal
operations. A new prepared handle must preserve existing refusals.

| Scope | Current source evidence | Checks still needed |
| --- | --- | --- |
| 24 matrix and 7 construction families | Rust Study and PreparedStudy, Python prepared.py and _prepare_route.py. Mechanism operations also use _prepared_model_operation.py. | Trace each public route through retained execution. Check whether mechanism fitting and scientific preparation are separated. |
| 15 graphless families | The study sealers include dedicated survival, policy, randomized, panel, longitudinal, bounds and temporal design operations. | The dispatch suite observed all registered query types. Check individual estimator variants and refusal precedence separately. |
| Discovery | Both layers retain the 11 reviewed searches, their bootstrap stability analyses, Bayesian graph and edge searches, pooled imputations and temporal validation programs. Raw results remain subject to review. | Retained selective searches, per-imputation graph selection and population searches are covered below. Check sample splitting separately. |
| Temporal | Study routes cover temporal effects and mediation. The nowcast compiler retains a checked state-space plan. Prepared forecasts retain a verified law and recheck reconciliation evidence. | Check separate time-series and recurrent paths. |
| Propagation chain | Rust has compiled law plans and specialized decision programs. Python exposes compiled chain decisions. | The multi-node law graph retains its compiled plan. Trace supplied decisions and remaining standalone programs. |
| Associational, static effect and static response | Association and response variants appear in the sealed registry. | Supplied sensitivity and matched-design programs have retained bindings. Check standalone supplied summaries and priors. |
| Categorical posterior candidate, cyclic, graph imputation and joint panel | Python exposes specialized prepared objects in each family. | Verify repeated execution, snapshot and rebind semantics for each. |
| Design based, planning, structural and raw native | These include builders, compiled terminal programs, artifact consumers and direct kernels. | Classify each operation by actual work and review gate. An artifact reader must still verify every new artifact. |

For a retained search, compare the scored links bitwise, graph marks, contracts, claims,
diagnostics and refusal behavior. Confirm with a counting CI callback that no search runs
during preparation and every run invokes the engine. For artifact-producing operations
compare exported bytes and independent replay as well as arrays, seeds and diagnostics.

### Policy and decision entry points

Pass the usual operation and arguments to the module's `prepare` function.
For example, `observational_policy.prepare(observational_policy.policy_value,
*args, **kwargs).run()` evaluates the retained policy study. The same module
accepts `compile_policy_subsampling`. Rust callers can use
`ObservationalPolicyValue::prepare` and execute the returned plan.

`decision_reliability.prepare` accepts assessment, ranking, uncertainty
derivation and sequential policy reliability. Each run returns a fresh
outcome. `composition_bundle.prepare` accepts the supported bundle compilers,
including sequential reliability replay. Preparation requires successful
admission. Repeated runs retain the checked inputs and repeat execution.

### Families with explicit compilers

When a module has multiple compilers, pass the desired compiler as the first
argument. For example, with `from antecedent import propagation_chain as pc`,
use `plan = pc.prepare(pc.compile_chain_decision, chain, contract)` and
`result = plan.run(execution=execution)`. Preparation raises the original
refusal on failure. Call the explicit compiler to inspect an admission
outcome directly. The plan retains the existing inspection methods, and
`run` and `execute` are the same method, including their outcome behavior.

The `python_family_compilers` inventory lists 21 supported compiler functions
in scientific bridges, graph imputation decisions, measurement models,
propagation chains, patient surrogates, intervention schedules, cohort
decisions, longitudinal sensitivity, cyclic decisions, PAG identification
and bridge transport decisions. Only the listed entry points are admitted.
Functions that also execute a plan are excluded.

### Runtime evidence for the common estimation entry

With the focused optimized extension and the test helpers on PYTHONPATH,
run the following from the repository root using the Python test environment.

```sh
python scripts/trace_preparation.py /tmp/studies.json -q -c python/pyproject.toml \
    -p no:cacheprovider --import-mode=importlib \
    $(rg -l 'ant\.prepare\(' python/tests/test_*.py | sort)
python scripts/trace_preparation.py /tmp/other-studies.json -q -c python/pyproject.toml \
    -p no:cacheprovider --import-mode=importlib \
    python/tests/test_{temporal_design_queries,temporal_conditional_sustained,prepared_provider_lifecycle,provider_runtime,provider_native_envelope,temporal_admg_window,association_compiled}.py
```

The first selection at 1dd69a1b89 exercised 88 files and passed 1,755 tests.
It returned 1,945 accepted preparations and 138 refused preparations. There
were 2,357 successful estimates across 49 query classes, 162 refusals and
27 exceptional exits. Preparation calls raising before returning a study
are outside these counts. One prepared object may serve many estimates.

The overlapping second selection passed 62 tests. It exercised successful
estimates for the four classes without one in the first selection
(`TwoArmExcursion`, `ProviderQuery`, `TemporalConditionalPulse` and
`TemporalConditionalSustained`), plus association and seven more design classes. Together
the selections exercised successful estimates across 61 distinct query
class names. This count is independent of the 60 scientific index groups.
Calls inside one-shot helpers are included. The trace alone cannot verify
retention, scientific equivalence or repeat execution of an individual plan.

### Transport study planning

With `from antecedent.transport import advanced as transport`, call
`transport.prepare(transport.plan_studies, graph=graph, query=query,
catalog=catalog, candidates=candidates)`. This binds the graph, base evidence,
candidate universe and search limits to Rust's `CompiledStudyAdditionPlan`.
Each `run()` searches under the declared budget. A proposal still requires
actual evidence through `receive`. Replaying an artifact still rechecks its
bindings and replans under the stored limits.

### Decision contracts over studies

Call `contract.prepare(study)` to check quantity bindings and obtain the same
plan as `require_success(contract.compile(study))`. The inputs can also be
several prepared studies or a joint design. Use `plan.run()` to execute under
the original outcome rules. Mean-grid decisions still refuse joint-draw export.
Supplying replacement results still requires `execute_supplied` and its identity
checks. Direct evaluation of already supplied claims is a separate path.

### Graph imputation with declared support

`missing.prepare(data, treatment=..., outcome=..., graph_support=..., domains=...)`
retains the existing bounded `PreparedGraphImputation`. The compiler seals the
source, candidate graph support and graph-specific operations. Each `run()`
checks the source and publication gate and repeats imputation, scoring and
estimation. Export requires execution. The separate
`multiple_imputation_with_graph_selection` entry has a different scientific
contract and is outside this binding.

### Finite-action inverse outcomes

`inverse.prepare(response, query=target, actions=actions)` binds the published
forward grid and freezes the action declarations in Rust's
`CompiledInverseOutcome`. Each `run()` enumerates the actions again. Unsupported
functionals still refuse and cancellation remains live. `report.verify()`
independently recompiles the stored inputs. Attached sensitivity and study
options remain separate from the classification and identity.

### Graph selection per imputation

Use `missing.prepare(missing.multiple_imputation_with_graph_selection, data,
treatment="t", outcome="y", ...)` to retain the checked imputer. Rust exposes
`GraphSelectionPerImputation::prepare` and a plan whose `run` accepts the
effect-study builder. Every run enters the original publication gate, fills
each table, rediscovers its graph posterior, fits the child study and pools
the results. The first table's draws cannot stand for this mixture. The
composite still withholds intervals and is subject to the existing release
refusal pending scientific evidence.

### Dispatch coverage check

Run `python scripts/trace_preparation.py /tmp/dispatch.json --dispatch-suite`
from the repository root with the tested package and `python/tests` on
PYTHONPATH. This mode fails if a declared query class lacks any of three
observations in the suite. Its registered method must return a binding, a
study with that exact query type must prepare successfully, and an estimate
for that type must succeed. It records counts separately for each observation.
A single successful call cannot establish coverage of all estimator choices.

At 2fb46166e2 the focused suite covered all 47 registered query classes in
24 dispatch methods. It passed 709 tests, skipped two development-mode
attribution refusal cases and deselected one test under the standard settings.
The registry omits specialized inline paths. The lifecycle counts above
cover additional queries that do not use this dispatch table.

### Selective discovery and population comparisons

Use `session.prepare(contract, data)` on a `SelectiveDiscovery` session.
Rust has `prepare_static` and `prepare_temporal`. Each execution borrows
the running session's current adapter. A compiled request can be used after
another request changes the retained statistics. Preparing or previewing a
different schema cannot change the labels of the previous result. Discovery
acceptance, completion and downstream review remain separate.

For population comparisons call `driver.prepare(contract, populations)` on
`PerPopulationDiscovery`. The plan holds Rust's
`CompiledPerPopulationDiscovery`. Its `run()` follows `compiled_run`,
performing fresh searches and replacing the driver only after every search
succeeds. The comparison remains descriptive and cannot establish selection
targets. Scoped and sample-split operations have distinct declarations.

### Event simulations

For a fixed challenge, run a prepared challenge with `retain_kernel=True`
in the request. Pass its result as the source for `excitation_bridge`
with the structure and provenance. A withheld reading still blocks the
bridge. Only an accepted excitation can supply a prepared `release_law`
or `marked_release_law`. Each run simulates again. Rebind the affected
stages if the history, challenge, structure or draw declaration changes.
Use the combined question when each run should refit. The separate
`marked_draw` program produces prototype paths without claiming a catalog law.
