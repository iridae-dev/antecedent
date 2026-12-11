These objects say how an analysis runs, not what it asks. `Frequentist` and `Bayesian` select the inference. The `estimators` module picks a method such as `Aipw` or `DML`, and `learners` supplies the prediction models those methods share. `Execution` fixes the seed and thread count and sets resource limits and cancellation.

Every one is optional. Leave one out and the engine uses its documented default. You pass them as the keyword arguments `inference=`, `estimator=` and `execution=` to `prepare` or `analyze`. The study keeps them, so `rebind` and `reconfigure` carry them forward or change them explicitly.

Next, [prepare and analyze](prepare-and-analyze.md).
