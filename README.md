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

## Tutorials and guides

Each tutorial follows one scientific task from declaration to what the computation established, and pairs with a maintained [example](examples/README.md). Start with the [observational study](docs/tutorials/observational-study.md).

| Tutorial | What you do |
| --- | --- |
| [One feedback system, three questions](docs/tutorials/feedback-three-questions.md) | Observe a variable, fix it and shock its disturbance in a model with feedback. Each is evaluated as its own world, and an unsolvable intervention stays visible as failed mass. |
| [Compare a coordinated intervention program](docs/tutorials/joint-interventions.md) | Compare a program with its baseline using uncertainty from the shared fit, and separate a model that can compute a program from a design that identifies its effect. |
| [Beyond the marketing mix](docs/tutorials/beyond-marketing-mix.md) | Carry a geographic marketing model through spending proposals, experimental evidence, a business decision and the next study. |
| [The smallest defensible test](docs/tutorials/synthetic-users-launch.md) | Combine historical human behavior, a large agent dataset and a small human pilot to support a launch decision; when predictions fail, choose a targeted follow-up. |
| [Write and replay causal policies](docs/tutorials/programmable-policies.md) | Compare fixed, conditional and history-dependent pricing and inventory rules; replay the same stores, verify portable programs and recover custom callbacks. |
| [From day zero to publication](docs/tutorials/research-from-day-zero.md) | Plan an HCI study, choose a targeted follow-up, audit the paper's claims against its designs, outcomes and evidence, and cite the methods behind every number. |
| [From a new experiment to the next study](docs/tutorials/experiment-to-next-study.md) | Map experimental evidence into a retained response law, see the response and the decision change, and rank further studies by information value and cost, without treating the result as identified. |
| [Stop, continue or run longer](docs/tutorials/decide-under-uncertainty.md) | Decide when p = 0.07: a retailer's experiment, a decision contract and the value of more evidence. |
| [Choose a discount when the cost of a return is a range](docs/tutorials/decide-across-trade-offs.md) | Decide with a trade-off stated as a range, read where the choice switches, and optionally narrow the range from past decisions. |
| [Choose an email frequency when the cost of an unsubscribe is a range](docs/tutorials/email-frequency.md) | Decide a sending frequency from the arm means of a three-arm experiment when the cost of an unsubscribe is a range. |
| [Replay and current decisions](docs/tutorials/replay-and-current-decisions.md) | Change a utility without refitting, export a decision, then withdraw a source: historical replay remains possible while current decision use refuses. |
| [Estimate an effect from observational data](docs/tutorials/observational-study.md) | Analyze a real public dataset end to end. |
| [Use your own outcome and treatment models](docs/tutorials/external-learners.md) | Fit an average effect with a scikit-learn-compatible model or an in-context model. |
| [When the comparison group does not overlap](docs/tutorials/when-overlap-fails.md) | Follow a refusal when the comparison group does not overlap. |
| [When the causal assumptions stop holding](docs/tutorials/when-assumptions-change.md) | Decide what to do when new data stop fitting the graph behind an estimate. |
| [Use an analysis inside an application](docs/tutorials/application-component.md) | Run a scientific component inside an application. |
| [When outside events interrupt a launch](docs/tutorials/event-driven-launch.md) | Forecast clustered announcements with a fitted Hawkes model, compare launch actions under the same simulated arrivals, and value an extra hour of observation before deciding. |

The [guides](docs/index.md#guides) are organized by the question you have: data and inputs, estimating effects, experiments and study designs, discovery, structural models, transport, decisions and study planning.

**Building causally-aware software and better scientific agents?** Embed causal workflows with inspectable plans and machine-readable assumptions, uncertainty and limits. Antecedent supplies the causal computation and its contracts; your application supplies planning, tool use, permissions and the policy for acting on an answer. The minimal [reference host](examples/rust/reference_host.rs) ([Python](examples/python/reference_host.py)) contains no agent logic. Start with the [application component tutorial](docs/tutorials/application-component.md) and [embedding Antecedent](docs/guides/build/embedding.md).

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
