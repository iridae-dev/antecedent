import antecedent as ant
import numpy as np

rng = np.random.default_rng(7)
n = 160
z = rng.normal(size=n)
t = rng.binomial(1, 0.5, size=n).astype(float)
data = {"z": z, "t": t, "y": 2 * t + z + rng.normal(size=n)}
graph = [("z", "y"), ("t", "y")]
query = ant.AverageEffect("t", "y")
inference = ant.Frequentist(bootstrap=25)
execution = ant.Execution(seed=3)

# prepare checks the question against the graph and data. It fits nothing.
study = ant.prepare(
    ant.data.table(data),
    graph=graph,
    query=query,
    inference=inference,
    execution=execution,
)

# estimate runs the study.
result = ant.estimate(study)
print(result.answer.value)
assert abs(result.answer.value - 2) < 1.0

# rebind keeps the graph, question and settings and swaps in new observations.
fresh = {**data, "y": data["y"] + t}
updated = ant.estimate(ant.rebind(study, data=fresh))
assert updated.answer.value > result.answer.value

# analyze is prepare followed by estimate in one call.
one_shot = ant.analyze(
    data, graph=graph, query=query, inference=inference, execution=execution
)
assert one_shot.answer.value == result.answer.value
