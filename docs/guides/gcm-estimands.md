# Fit and query a structural causal model

A structural causal model fits a mechanism for each node of a graph you declare. Once fitted, it can simulate an intervention, ask what a unit's outcome would have been, or recover the disturbances associated with draws. These are different questions, with different estimands.

Pass the data, the edge list and a query to `antecedent.analyze(data, graph=edges, query=...)`. Antecedent fits the mechanisms and answers the question you ask; the queries are in `antecedent.model_operations`, plus `antecedent.Counterfactual`. To keep and replay the noise of one fitted model, call `antecedent.model.fit_gcm(names, columns, edges)` to obtain a `FittedGcm`.

Use a fitted model to explore mechanisms, simulate interventions, and attribute change. Every number it returns is conditional on the declared graph and the fitted mechanisms. None is an identified nonparametric effect. No method on this page reports an interval with a coverage claim. When you need identification and inference, use the lifecycle (`antecedent.prepare` / `antecedent.estimate`) with an effect query instead.

You need one numeric column per node (NumPy float64 or Arrow). You need the edge list of the graph. To control which mechanism families are candidates, see [choose and inspect mechanisms](mechanism-selection.md).

## Declare the model

The example is a linear chain with a direct edge, `x -> m -> y` and `x -> y`, so every answer below has a closed form to compare against.

```python
import numpy as np
import antecedent
from antecedent import model_operations as mo
from antecedent.outcomes import require_success

rng = np.random.default_rng(11)
n = 2000
x = rng.normal(loc=3.0, scale=1.0, size=n)
m = 1.0 + 0.8 * x + rng.normal(scale=0.3, size=n)
y = 0.5 * m + 0.2 * x + rng.normal(scale=0.1, size=n)
data = {"x": x, "m": m, "y": y}
edges = [("x", "m"), ("m", "y"), ("x", "y")]


def ask(query, seed=None, **options):
    execution = antecedent.Execution(seed=seed) if seed is not None else None
    return require_success(
        antecedent.analyze(data, graph=edges, query=query, execution=execution, **options)
    )
```

The queries that sample take their seed from `execution=antecedent.Execution(seed=...)`. The same seed reproduces the same draws. Each answer names its compiled program on `program_identity`.

## Edge strengths

```python
for arrow in ask(mo.ArrowStrengths()).arrow_strengths:
    print(arrow.parent, arrow.child, round(arrow.coefficient, 2), round(arrow.strength, 2),
          round(arrow.variance_contribution, 2))
```

For a linear-Gaussian fit, `strength` is the causal strength of Janzing et al. (2013): the Kullback–Leibler divergence, in nats, between the model's joint law and the law with the edge cut. The cut feeds the child an independent copy of the parent drawn from its marginal distribution. The result is `0.5 * log(1 + coefficient**2 * Var(parent) / sigma**2)`, where `sigma**2` is the child's noise variance regardless of correlations among parents.

The strength is scale-free and grows without bound as the edge explains all of the child. If this is the child's only parent, the same quantity is `-0.5 * log(1 - coefficient**2 * Var(parent) / Var(child))`. Other parents remain connected when this edge is cut, so their contribution is excluded from that denominator. A child with no noise variance has infinite divergence and is refused.

`variance_contribution` is `coefficient**2 * Var(parent)`, the variance the edge adds to the
child in the child's squared units. It is the numerator of the first-order approximation of
`strength`. Both are non-negative. The sign of the edge is in `coefficient`.

## Population contrast under `do`

```python
unit = ask(mo.PopulationContrast("x", "y", 1.0), seed=3).contrast
print(unit.contrast, unit.stderr)       # about 0.6 = 0.5 * 0.8 + 0.2, standard error 0
```

The estimand is `E[child | do(parent = mean + delta/2)] - E[child | do(parent = mean - delta/2)]`
under the fitted model, with `mean` the parent's observed mean. Both arms use common random
numbers. `stderr` is the Monte Carlo error of that pairing. The pairing cancels additive noise,
hence zero here. `stderr` is not a sampling interval for the fitted coefficients. An effect
against the causal direction is exactly zero.

## Interventional means and samples

```python
print(ask(mo.InterventionalMean("y", {"x": 2.0}, 20000), seed=4).mean)       # about 1.7
kde = ask(mo.DoSampling("kde", "y", {"x": 2.0}, 4000), seed=6).do_sample
print(kde.method, kde.mean, kde.density(1.7))
```

`InterventionalMean(outcome, interventions, n)` is the mean of `n` forward draws of `outcome`
under the hard interventions. `DoSampling` returns the draws themselves. Pass the sampler by name.

- `"kde"` is a smoothed draw. `bandwidth` is reported.
- `"mcmc"` reports `accept_rate`.
- `"weighting"` reweights observed rows toward the intervention. `ess` is the effective sample size.

An unknown sampler name is refused. A node that is not in the graph is refused.

## Unit-level counterfactual contrasts

```python
shared = ask(antecedent.Counterfactual("x", "m", also_outcomes=("y",)), seed=5)
print({c.outcome: c.mean_effect for c in shared.counterfactual_contrasts}, shared.noise_inference)
joint = ask(
    antecedent.Counterfactual(
        "x", "y", active_interventions={"m": 2.0}, control_interventions={"m": 0.0}
    ),
    seed=5,
)
print(np.mean(joint.unit_effects))                   # pins the mediator: 0.5 * 2 + 0.2 = 1.2
print(ask(mo.SimultaneousCounterfactual("y", {"x": 1.0}, {"m": 2.0}), seed=2).mean)
```

`Counterfactual(treatment, outcome, also_outcomes=...)` abduces each observed unit's noise once.
Abduction recovers the noise that reproduces the unit's row under the fitted mechanisms. The call
compares the outcomes between two worlds of simultaneous hard interventions on that noise. Each
contrast carries one effect per unit and their mean, `mean_effect`. `result.noise_inference`
names how the noise was recovered. `"Invertible"` is an exact residual. `"PosteriorNoise"` is used
when a categorical node's noise is drawn from the observed category's bin under a
rank-preservation assumption. `"AssumedNoise"` is an assumed independent draw. The
default refutation suite refutes the vector of contrasts, one coordinate per outcome.
`active_interventions` and
`control_interventions` add a joint baseline and must intervene on the same variables.
Overlapping intervention sets in `SimultaneousCounterfactual` are refused.

## Keep and replay the noise

`FittedGcm.sample_noise(interventions, n)` returns the draws together with the exogenous noise that produced them. The noise is a `(n_variables, n)` array in the model's variable order. `FittedGcm.replay_noise(noise, interventions=None)` evaluates noise you hold, or noise you edited, again. You can pass interventions, shifts, or programs. The call does not refit the model. It does not clone the model. Replaying unedited noise reproduces the draws bit for bit. Replaying under `do(a = 2)` gives that intervention's counterfactual for the very same units, because each unit keeps its own noise.

```python
rng = np.random.default_rng(6)
a = 1.0 + rng.normal(size=3000)
b = 0.5 + 2.0 * a + 0.5 * rng.normal(size=3000)
c = -1.0 + 3.0 * b + 2.0 * rng.normal(size=3000)
chain = antecedent.model.fit_gcm(["a", "b", "c"], [a, b, c], [("a", "b"), ("b", "c")])

draws, noise = chain.sample_noise({}, 4000, execution=antecedent.Execution(seed=3))
np.testing.assert_array_equal(chain.replay_noise(noise).draws, draws.draws)

moved = chain.replay_noise(noise, {"a": 2.0}).draws       # do(a = 2), same units
held = noise.copy()
held[0] = 0.0                                              # hold a's noise at zero
conditioned = chain.replay_noise(held).draws
```

With `a`'s noise held at zero every unit shares one `a`, so `b` varies only through its own noise. [`examples/python/noise_replay.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/noise_replay.py) checks that against its closed form. [`examples/rust/noise_replay.rs`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/rust/noise_replay.rs) does the same with `NoiseReplayer` over declared, not fitted, mechanisms. Noise whose width does not match the model is refused. It is not reshaped. In Rust, call `antecedent::gcm::sample_with_noise`. Call `noise_table_from_columns`. Call `replay_noise`. Those calls use `antecedent_model::NoiseTable` and `antecedent_model::NoiseReplayer`. A noise table records where each column came from: sampled, fixed, abduced, assumed, or unused. `fix` sets chosen coordinates. `randomize` redraws chosen coordinates. A replay evaluates every node in topological order. It uses the same precedence forward sampling uses. The two cannot diverge. A categorical node's abduced noise is reported as a posterior. That posterior carries its rank-preservation assumption. Replay observes cancellation once per node. The memory check runs before allocating.

## Evaluate the graph

```python
evaluation = ask(mo.FittedModelEvaluation(), seed=1).evaluation
print(evaluation.falsified, evaluation.in_sample_loglik)
```

`FittedModelEvaluation` tests the graph's local Markov implications against the data at level `alpha`
(default 0.05). It compares the in-sample likelihood with a permutation baseline
(`permutation_loglik`). A graph that omits a strong edge is reported as `falsified`. A passing
evaluation does not establish the graph. See [check a graph against data](graph-falsification.md).

## Refusals

A request the fitted model cannot answer raises instead of returning a number. A node name that
is not in the graph raises. An unknown sampler raises. Overlapping intervention sets raise.
Noise of the wrong width raises. An edge strength into a child with no noise variance raises.
Catch `antecedent.errors.CausalError` and read the message. Scientific refusals carry the fields
described in
[refusal codes and remedies](../reference/refusal-codes.md#structured-refusals-and-their-remedies).
A candidate list or constraint the fit cannot honour is `mechanism_candidates_invalid` or
`mechanism_family_unavailable`
([registered codes](../reference/refusal-codes.md#other-registered-refusal-codes)).

## Examples

- [`examples/python/root_cause_attribution.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/root_cause_attribution.py) attributes a change in an outcome's distribution to the mechanisms of a declared graph, fitting them internally.
- [`examples/python/noise_replay.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/noise_replay.py) and [`examples/rust/noise_replay.rs`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/rust/noise_replay.rs) keep, edit and replay noise.
- [`examples/rust/gcm_do.rs`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/rust/gcm_do.rs) fits the mechanisms and samples under `do`. In Rust, call `CompiledExecution::run`.

## Related

- [Check a graph against data](graph-falsification.md)
- [Choose and inspect mechanisms](mechanism-selection.md)
- [Attribute a change to its causes](intrinsic-influence.md)
- [Program interventions](intervention-programs.md)
- [Interventions and worlds](../concepts/interventions-and-worlds.md)

## Repeat a model operation

```python
study = antecedent.prepare(
    data, graph=edges, query=mo.InterventionalMean("y", {"x": 2.0}, 300),
    execution=antecedent.Execution(seed=5),
)
first = require_success(study.estimate())
second = require_success(study.estimate())
```

Preparation binds the native study, ordered columns, graph and operation
declaration. Each estimate fits the mechanisms and runs the scientific
operation again. The same seed preserves the random stream. Use
`study.reconfigure(execution=antecedent.Execution(seed=17))` to change it,
or `study.rebind(data=new_data)` to prepare new observations. Both leave the
original study usable.
