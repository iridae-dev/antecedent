A causal graph says which variables cause which. You either write it down, as a `Dag` or a plain list of `(cause, effect)` pairs, or learn it from data with a discovery algorithm and accept the result as an `AcceptedGraph`. The graph you pass as `graph=` to `prepare` or `analyze` is what identifies the effect, so every common cause of two modelled variables belongs in it.

Use an `Admg` when an unmeasured common cause is possible. `Cpdag` and `Pag` are the equivalence classes that discovery returns. The `discovery` module holds the algorithms and their background knowledge, and `graph_falsification` tests a graph against your data without changing it.

Next, [declare a query](declare-queries.md) that the graph can answer.
