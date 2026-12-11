When treatment was assigned by design, the design identifies the effect, so you declare it in place of a graph. `experiment.ExperimentDesign` states how assignment happened and which columns hold the assignment and unit ids. `RandomizedEffect` asks for the effect. You pass your data with that query to `analyze` and get an `Outcome` as usual.

Factorial and multi-arm experiments, quasi-experimental designs (difference in differences, staggered adoption, instrumental-variable bounds), survival outcomes, longitudinal regimes, interference and policy evaluation each have their own module and the same shape: declare the design, pass the data, read the outcome.

For observational data with a graph, see [declare a query](declare-queries.md).
