These modules fit a graphical causal model on a graph and ask structural questions of it: how strong each edge is, which node explains an anomaly, what a counterfactual would have been, what happens under a program of interventions, and what a system with feedback settles to. The quickest route is to pass a model-operation query, such as `model_operations.ArrowStrengths`, to `analyze` with a graph.

The `model`, `counterfactual` and `attribution` modules work on a fitted model directly. `cyclic` covers equilibrium systems with feedback, `intervention_programs` and `intervention_callbacks` cover closed-form and batch intervention programs, and `events` and `forecasting` compile event and forecast questions.

For effects that should hold in another population, see [transport](transport.md).
