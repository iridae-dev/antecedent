[![CI](https://github.com/iridae-dev/antecedent/actions/workflows/ci.yml/badge.svg)](https://github.com/iridae-dev/antecedent/actions/workflows/ci.yml) [![Crates.io](https://img.shields.io/crates/v/antecedent)](https://crates.io/crates/antecedent) [![PyPI](https://img.shields.io/pypi/v/antecedent)](https://pypi.org/project/antecedent/) [![GitHub Release](https://img.shields.io/github/v/release/iridae-dev/antecedent)](https://github.com/iridae-dev/antecedent/releases/latest) [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21556247-blue)](https://doi.org/10.5281/zenodo.21556247)

![Antecedent](docs/logo.png)

**Antecedent is a compiler and evidence-aware runtime for causal science**, for Rust and Python.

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

## Find your next question

Start with a story that sounds like your work. Each tutorial pairs an explanation with runnable code and makes the assumptions and limits of its answer visible.

**Estimate and understand an effect.** [What happens to weight when people quit smoking?](docs/tutorials/observational-study.md) follows an observational study from its data and causal graph to diagnostics and an estimate. See what happens when [comparison groups don't overlap](docs/tutorials/when-overlap-fails.md), when [the assumptions behind an estimate change](docs/tutorials/when-assumptions-change.md), or when you want to [bring your own prediction models](docs/tutorials/external-learners.md).

**Make a decision and decide what to learn next.** An advertising experiment looks promising, but its result is uncertain: [should you stop, continue or run longer?](docs/tutorials/decide-under-uncertainty.md) Explore a [discount decision when return costs are a range](docs/tutorials/decide-across-trade-offs.md), or a related question about [email frequency and unsubscribes](docs/tutorials/email-frequency.md). Follow [an experiment into the next study](docs/tutorials/experiment-to-next-study.md), or decide [how many real users should test a redesign](docs/tutorials/synthetic-users-launch.md).

**Explore systems and interventions.** See why observation, intervention and a shock answer [three different questions in a feedback system](docs/tutorials/feedback-three-questions.md). Compare [coordinated advertising interventions](docs/tutorials/joint-interventions.md), or write [pricing and inventory policies](docs/tutorials/programmable-policies.md) and replay them on the same stores. A [marketing-mix walkthrough](docs/tutorials/beyond-marketing-mix.md) connects a model to spending proposals and a follow-up study; an [event-driven launch](docs/tutorials/event-driven-launch.md) asks what an added event is worth.

**Build a research or software workflow.** Take an HCI study [from its first question to a defensible publication](docs/tutorials/research-from-day-zero.md). Learn to [embed an analysis in an application](docs/tutorials/application-component.md), or [replay a historical decision while checking whether it remains current](docs/tutorials/replay-and-current-decisions.md).

Looking for a particular method or integration? The [guides](docs/index.md#guides) cover data, designs, estimation, discovery, transport, decisions and software integration. For an application or scientific agent, start with [embedding Antecedent](docs/guides/build/embedding.md) and the minimal reference host ([Rust](examples/rust/reference_host.rs), [Python](examples/python/reference_host.py)).

## What backs a supported capability?

A result is more useful when you can see **what was checked, what was measured, and where the evidence stops**. Antecedent's assurance program ties those answers to the specific scientific route that produced it. It is an engineering discipline built around inspectable evidence, not a single “validated” badge.

- **Methods and verification.** Method records name the sources, assumptions and material implementation choices. Independent assertions compare the route with known truth, a hand-derived value or another reference. A supported unit has a compiler recipe and current verification evidence for the capability it claims.
- **Measurement.** Scientific outputs are exercised on synthetic data with known truth. Point estimates and decisions can be scored for accuracy; intervals are measured for coverage. Records describe the settings and observed behavior, including Monte Carlo uncertainty. A result's measurement evidence is scoped to the product and conditions actually tested.
- **Robustness and identity.** Identity and selected formal checks examine properties of operations and artifacts. Adversarial cases, mutation checks and fuzzing exercise entry points, formats and boundaries. Each record says what it covers; these checks complement scientific verification rather than standing in for it.
- **Evidence that follows change.** Records bind to the code, tests and other inputs they depend on. A relevant change flags the evidence for review: it can be carried with a documented justification or an applicable comparison, or earned again. Unrelated work should not require repeating every check.

A release build refuses a route when required verification or measurement is missing or flagged, and refuses an entry point or artifact format when its required surface evidence is not current. A development build can run admitted work to investigate or earn evidence and reports what a release would refuse. A current measurement's finding—such as below-nominal coverage or use outside its measured scope—is reported as an annotation. For an interval to be `calibrated`, a matching record must apply; <!-- generated:claim:calibrated_slot_means_a_current_matching_record:begin -->the record still attests the current code.<!-- generated:claim:calibrated_slot_means_a_current_matching_record:end -->

This gives you a way to inspect the basis and limits of an answer, not proof that your causal assumptions hold or certification of the whole library. Results expose their assumptions, support and measurement evidence; `result.citations()` names the methods behind the route, and `result.measurement` reports its product evidence.

[How Antecedent checks its scientific methods](docs/guides/scientific-verification.md) explains the complete program and follows real verification examples. The [support matrix](docs/support-matrix.md) describes supported combinations, and [reading a result](docs/start/reading-a-result.md) shows where to find the evidence in an analysis.

## Release, migration and contribution

- [Release notes for 3.1.0](docs/release-notes/v3.1.0.md) describe what is new. [Release notes for 3.0.0](docs/release-notes/v3.0.0.md) describe what changed in the 3.0 claims.
- The [migration guide](docs/migration.md) gives the exact old and new forms from 2.4 to 3.0.
- [Migrate from 3.0 to 3.1](docs/migration-3.1.md) covers compiled declarations, study resume, and the refusals a 3.1 caller reads.
- The [documentation home](docs/index.md) covers tutorials, guides, concepts and reference. The [roadmap](ROADMAP.md) describes future work.
- See [CONTRIBUTING.md](CONTRIBUTING.md) to contribute; commits require Developer Certificate of Origin sign-off.

## License

MIT OR Apache-2.0 — see [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
