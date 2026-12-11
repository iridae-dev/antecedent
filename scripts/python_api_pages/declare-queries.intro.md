A query states the question: which effect, of what on what, and for whom. It carries no data and no estimator, so the same query runs on new data or with another estimator. You pass variable names, and for some queries a grid, a population or a regime. You get back a query object to hand to `analyze` or `prepare`.

`antecedent.identify` checks whether a graph can answer a query before any data are read. The root holds the common queries. The modules below hold typed treatment shapes (categorical, vector, multi-level, dose grids), mediation and latent-class effects, and questions conditioned on an observation.

Next, [choose inference, estimators and execution](configure.md), then [prepare and analyze](prepare-and-analyze.md).
