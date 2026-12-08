# ADR 0023: Learners and Bayesian backends

## Learner substrate

`antecedent-learn` provides **prediction**, not causality. Antecedent owns identification,
orthogonal scores, sandwich covariance and `ExecutionContext` (thread budget, RNG, memory,
kernel policy); learners supply nuisance predictions inside them.

```text
antecedent-estimate  →  LearnerFactory / FittedPredictor
antecedent-learn     →  DesignView + providers
antecedent-stats     →  faer helpers (OLS, ridge, logistic, …)
```

`antecedent-estimate` never names Forust, SmartCore, Linfa or Burn.

### Stack

1. **faer** is the statistical linear-algebra backend (ADR 0004). It does not grow into a
   generic tensor API; thin internal helpers wrap the operations Antecedent uses
   (`least_squares`, `weighted_least_squares`, `ridge_solve`, `gram`, `crossprod`,
   `stable_rank`). A second linear-algebra or ndarray stack would fork that decision.
2. **Antecedent-owned learner interface.** `LearnerSpec` is public (`Linear`, `Ridge`,
   `Logistic`, `GradientBoostedTrees`, `RandomForest`, `Auto`, `NeuralNet`). Resolution to a
   provider is internal. Provenance records `implementation` and crate version.
   `NeuralNet` is optional (`ml-neural`, `antecedent-learn-burn`) and not part of `ml-full`.
3. **Forust** is the gradient-boosted provider: a borrowed column-major matrix plus a row
   index vector, squared loss and log loss, hidden behind `GradientBoostedTrees`
   (`ml-gbdt`).
4. **SmartCore** is the forest provider: forests and ExtraTrees only, not its linear
   algebra and not its XGBoost, whose objective is mean-squared error only (`ml-forest`).

Not foundational: Linfa (ndarray, a higher toolchain floor) and Burn, Candle, CUDA or WGPU
as a core dependency. A GPU provider is optional and still emits `Vec<f64>` out-of-fold
predictions into Antecedent scores.

### Interchange

- `DesignView` is the common matrix contract: borrowed dense (wrapping `F64MatrixView`)
  or sparse CSR, plus `RowSelection` (`&[u32]`). Adapters translate.
  `CompiledDesign` stays the causal design in `antecedent-stats`.
- `PredictionTask` is `Regression` or `BinaryProbability`. Capabilities are checked before
  fit.
- Learned preprocessing fits inside each cross-fit training fold.
- Public APIs never expose foreign matrix types.

### First-party models

Antecedent implements OLS, WLS, ridge, logistic, elastic net and basis regression itself:
these are the models whose inference Antecedent must control. Flexible tree learners are
adapters. The first-party models build without a feature flag, and the tree adapters sit
behind `ml-gbdt` and `ml-forest` (together `ml-full`).

### Parallelism

`ExecutionContext` is the only budget owner (ADR 0011). Fold × learner × linear-algebra
oversubscription is prevented through it.

### Consumers

`antecedent-estimate` depends on `antecedent-learn` only where a learner-based estimator
binds. Learned transport routes consume this substrate and do not invent a second provider
stack.

## Bayesian backends

The Bayesian GLM uses a native Laplace approximation (MAP, Hessian factorization,
multivariate-normal approximation) behind a backend-neutral inference interface. External
probabilistic-programming adapters are optional features behind that interface. Priors and
parametric restrictions are recorded as assumptions; they do not erase nonparametric
non-identifiability.
