[![CI](https://github.com/iridae-dev/antecedent/actions/workflows/ci.yml/badge.svg)](https://github.com/iridae-dev/antecedent/actions/workflows/ci.yml) [![Crates.io](https://img.shields.io/crates/v/antecedent)](https://crates.io/crates/antecedent) [![PyPI](https://img.shields.io/pypi/v/antecedent)](https://pypi.org/project/antecedent/) [![GitHub Release](https://img.shields.io/github/v/release/iridae-dev/antecedent)](https://github.com/iridae-dev/antecedent/releases/latest) [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21556247-blue)](https://doi.org/10.5281/zenodo.21556247)

![Antecedent](docs/logo.png)

**A high-assurance compiler and high-performance, evidence-aware runtime for causal, predictive and decision science.**

Scientific questions rarely end with a single answer. Understanding what happened leads to asking why, what we could change, what we should do, and what we should learn next. Antecedent brings these questions into one framework, where each answer becomes a foundation for further inquiry.

Declare your questions, evidence and assumptions. Antecedent compiles the scientific computation, executes it against independently verified methods, and returns results you can inspect, reproduce, compose and update as new evidence arrives.

Scientific assurance is built into the runtime. Every result carries what it establishes and the limits of what can be concluded. When the evidence cannot support an answer, Antecedent tells you why.

## Install and use Antecedent

Python **3.11+**:

```bash
python -m pip install --upgrade antecedent
```

Rust **1.97+**:

```bash
cargo add antecedent
```

[Installation](docs/start/installation.md) covers optional Rust learners, notebooks and source builds.

A retailer wants to know what would happen if it capped advertising spend. Fit a causal model, write the proposed policy as a Python function, and compare the two worlds:

```python
import numpy as np
import antecedent as ant
from antecedent.intervention_callbacks import GENERATED, CallbackProgram, intervention, sample_do

# Simulated regions: advertising spend affects orders.
rng = np.random.default_rng(7)
spend = rng.uniform(100, 300, 500)
orders = 1_000 + 2 * spend + rng.normal(0, 30, 500)
model = ant.model.fit_gcm(["spend", "orders"], [spend, orders], [("spend", "orders")])

# What if no region spent more than $200?
@intervention(inputs=["proposed_spend"], lower=0, upper=200)
def cap_budget(proposed_spend):
    return np.clip(proposed_spend, 0, 200)

policy = CallbackProgram("spend", cap_budget, reads=[GENERATED], mode="transform")
baseline = model.sample_do({}, 1_000, execution=ant.Execution(seed=19)).draws
capped = sample_do(model, [policy], 1_000, execution=ant.Execution(seed=19)).draws

# Compare profit using the same simulated draws under both policies.
def profit(draws):
    spend, orders = draws
    return (5 * orders - spend).mean()

print(f"Baseline profit per region: ${profit(baseline):,.0f}")
print(f"Profit with the cap:        ${profit(capped):,.0f}")
print(f"Change:                     ${profit(capped) - profit(baseline):+,.0f}")
```

```text
Baseline profit per region: $6,830
Profit with the cap:        $6,612
Change:                     $-218
```

The cap saves advertising spend, but in this simulated example it also reduces orders enough to lower profit. The comparison uses the same simulated draws in both worlds and depends on the declared causal graph and fitted model; it does not establish that the graph is correct or quantify uncertainty in the fitted model. The decorated callback runs in this process; saving it for replay requires a [recoverable callback](docs/guides/intervention-programs.md#batch-callbacks).

See [write and replay causal policies](docs/tutorials/programmable-policies.md) for conditional policies and counterfactuals, or [stop, continue or run longer](docs/tutorials/decide-under-uncertainty.md) to take an experiment through a decision and the value of more evidence. For the Rust form, see [your first analysis](docs/start/first-analysis.md).

## Tutorials and guides

Choose a question to follow from the first declaration to a result, its limits, and what you can do next. Each tutorial includes runnable code.

### Estimate an effect

| If you want to… | Start here |
| --- | --- |
| Work through a real observational study | [Estimate the effect of quitting smoking on weight](docs/tutorials/observational-study.md): build a graph, handle missing data, estimate the effect, and inspect its diagnostics. |
| Understand a refusal caused by poor comparisons | [When the comparison group does not overlap](docs/tutorials/when-overlap-fails.md): see how clipping and trimming change the answer and whom it describes. |
| Reassess an analysis as conditions change | [When causal assumptions stop holding](docs/tutorials/when-assumptions-change.md): investigate a changing relationship and identify what evidence could resolve it. |
| Use prediction models you already have | [Use your own outcome and treatment models](docs/tutorials/external-learners.md): supply model factories while the study manages the causal question and fits. |

### Decide and learn

| If you want to… | Start here |
| --- | --- |
| Act on an uncertain experiment | [Stop, continue or run longer](docs/tutorials/decide-under-uncertainty.md): compare profit, downside risk and the value of another study. |
| Decide without fixing an uncertain trade-off | [Choose a discount](docs/tutorials/decide-across-trade-offs.md): find which action wins as the cost of returns changes. |
| Balance engagement against unsubscribes | [Choose an email frequency](docs/tutorials/email-frequency.md): compare campaigns over a range of subscriber values. |
| Update a decision with new evidence | [From a new experiment to the next study](docs/tutorials/experiment-to-next-study.md): update a retained response, revisit the decision and rank follow-up studies. |
| Combine synthetic and human evidence | [The smallest defensible test](docs/tutorials/synthetic-users-launch.md): decide how many people should try a redesign before launch. |

### Explore interventions and systems

| If you want to… | Start here |
| --- | --- |
| Understand feedback and causal questions | [One feedback system, three questions](docs/tutorials/feedback-three-questions.md): compare observation, intervention and a shock. |
| Compare coordinated interventions | [Compare a coordinated intervention program](docs/tutorials/joint-interventions.md): evaluate channel combinations and their shared uncertainty. |
| Try policies on the same stores | [Write and replay causal policies](docs/tutorials/programmable-policies.md): compare pricing and inventory rules over time. |
| Connect a model to a business decision | [Beyond the marketing mix](docs/tutorials/beyond-marketing-mix.md): move from spending proposals through new evidence to the next study. |
| Reason about a stream of events | [When outside events interrupt a launch](docs/tutorials/event-driven-launch.md): forecast arrivals, compare actions and value more observation. |

### Build a research or software workflow

| If you want to… | Start here |
| --- | --- |
| Take a research question through publication | [From day zero to publication](docs/tutorials/research-from-day-zero.md): design an HCI study, choose follow-up evidence and audit its claims. |
| Put an analysis inside an application | [Use an analysis inside an application](docs/tutorials/application-component.md): handle plans, results and refusals as part of a service. |
| Reproduce an old decision and check its standing | [Replay and current decisions](docs/tutorials/replay-and-current-decisions.md): withdraw evidence without losing the historical calculation. |

Looking for a particular method or integration? The [guides](docs/index.md#guides) cover [data ingestion and scale](docs/guides/data-ingestion.md), designs, estimation, discovery, transport, decisions and software integration. See also [saving, replaying and composing scientific work](docs/guides/saved-studies.md). For an application or scientific agent, start with [embedding Antecedent](docs/guides/build/embedding.md) and the minimal reference host ([Rust](examples/rust/reference_host.rs), [Python](examples/python/reference_host.py)).

## What backs a supported capability?

A result is more useful when you can see **what was checked, what was measured, and where the evidence stops**. Antecedent's assurance program ties those answers to the specific scientific route that produced it. It is an engineering discipline built around inspectable evidence, not a single “validated” badge.

- **Methods and verification.** Method records name the sources, assumptions and material implementation choices. Independent assertions compare the route with known truth, a hand-derived value or another reference. A supported unit has a compiler recipe and current verification evidence for the capability it claims.
- **Measurement.** Scientific outputs are exercised on synthetic data with known truth. Point estimates and decisions can be scored for accuracy; intervals are measured for coverage. Records describe the settings and observed behavior, including Monte Carlo uncertainty. A result's measurement evidence is scoped to the product and conditions actually tested.
- **Robustness and identity.** Identity and selected formal checks examine properties of operations and artifacts. Adversarial cases, mutation checks and fuzzing exercise entry points, formats and boundaries. Each record says what it covers; these checks complement scientific verification rather than standing in for it.
- **Evidence that follows change.** Records bind to the code, tests and other inputs they depend on. A relevant change flags the evidence for review: it can be carried with a documented justification or an applicable comparison, or earned again. Unrelated work should not require repeating every check.

A release build refuses a route when required verification or measurement is missing or flagged, and refuses an entry point or artifact format when its required surface evidence is not current. A development build can run admitted work to investigate or earn evidence and reports what a release would refuse. A current measurement's finding—such as below-nominal coverage or use outside its measured scope—is reported as an annotation. For an interval to be `calibrated`, a matching record must apply; <!-- generated:claim:calibrated_slot_means_a_current_matching_record:begin -->the record still attests the current code.<!-- generated:claim:calibrated_slot_means_a_current_matching_record:end -->

This gives you a way to inspect the basis and limits of an answer, not proof that your causal assumptions hold or certification of the whole library. Results expose their assumptions, support and measurement evidence; `result.citations()` names the methods behind the route, and `result.measurement` reports its product evidence.

[How Antecedent checks its scientific methods](docs/guides/scientific-verification.md) explains the complete program and follows real verification examples. The [support matrix](docs/support-matrix.md) describes supported combinations, and [reading a result](docs/start/reading-a-result.md) shows where to find the evidence in an analysis.

## Comparative benchmarks

The 3.2.0 comparison covers 14 workloads at 1,000 and 10,000 rows. The table counts workloads where Antecedent was faster than the external baseline, using the median of 120 paired timing ratios per workload.

| Execution path | 1,000 rows | 10,000 rows |
| --- | ---: | ---: |
| Fresh Python | 11 of 14 | 11 of 14 |
| Fresh Rust | 12 of 14 | 12 of 14 |
| Prepared Python | 9 of 12 | 10 of 12 |
| Prepared Rust | 12 of 12 | 12 of 12 |

Prepared runs reuse the same inputs and can reuse intermediate results. Conformal prediction and posterior inference were timed only as standalone calls. The NumPy mediation and statsmodels adjustment references perform narrower regression calculations. These timings come from optimized development builds on macOS arm64.

The same report includes [HMC and NUTS effective samples per second](benchmarks/comparative/report.md#bayesian-sampling) and [33 specialist comparisons](benchmarks/comparative/report.md#specialist-comparisons) covering dynamics, regression, quasi-experiments, longitudinal regimes, identification, matching, attribution and decisions. See the [matched outputs and limitations](benchmarks/comparative/specialist.md).

The [discovery scaling and Kalman report](benchmarks/comparative/scaling.md) covers graphs with 10–100 variables, conditioning depth, latent confounding, temporal lags and missing observations. These exploratory runs are separate from the counts above.

[Results by workload](benchmarks/comparative/report.md) · [Methodology and reproduction](benchmarks/comparative/README.md) · [Raw timings](benchmarks/comparative/report.json)

## Release, migration and contribution

- [Release notes for 3.1.0](docs/release-notes/v3.1.0.md) describe what is new. [Release notes for 3.0.0](docs/release-notes/v3.0.0.md) describe what changed in the 3.0 claims.
- The [migration guide](docs/migration.md) gives the exact old and new forms from 2.4 to 3.0.
- [Migrate from 3.0 to 3.1](docs/migration-3.1.md) covers compiled declarations, study resume, and the refusals a 3.1 caller reads.
- The [documentation home](docs/index.md) covers tutorials, guides, concepts and reference. The [roadmap](ROADMAP.md) describes future work.
- See the [performance results](benchmarks/performance/README.md) for kernel, compiler, Bayesian, workflow and memory measurements.
- See [CONTRIBUTING.md](CONTRIBUTING.md) to contribute; commits require Developer Certificate of Origin sign-off.

## License

MIT OR Apache-2.0 — see [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
