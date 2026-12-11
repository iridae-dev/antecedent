import antecedent as ant
import numpy as np
from antecedent.estimators import Aipw

rng = np.random.default_rng(5)
n = 160
z = rng.normal(size=n)
t = (z + rng.normal(size=n) > 0).astype(float)
data = {"z": z, "t": t, "y": 2 * t + z + rng.normal(size=n)}
graph = [("z", "t"), ("z", "y"), ("t", "y")]

# Inference, estimator and execution are declared next to the question.
result = ant.analyze(
    data,
    graph=graph,
    query=ant.AverageEffect("t", "y"),
    inference=ant.Frequentist(bootstrap=25),
    estimator=Aipw(),
    execution=ant.Execution(seed=11, threads=1),
)
print(result.answer.value)
assert abs(result.answer.value - 2) < 1.0
