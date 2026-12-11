import antecedent as ant
import numpy as np

rng = np.random.default_rng(9)
n = 160
z = rng.normal(size=n)
t = rng.binomial(1, 0.5, size=n).astype(float)
data = {"z": z, "t": t, "y": 2 * t + z + rng.normal(size=n)}
query = ant.AverageEffect("t", "y")

result = ant.analyze(
    data,
    graph=[("z", "y"), ("t", "y")],
    query=query,
    inference=ant.Frequentist(bootstrap=25),
    execution=ant.Execution(seed=3),
)
# An Outcome carries an answer or a refusal. Read the kind before the value.
assert result.accepted and result.answer.kind == "point"
print(result.answer.value, result.uncertainty.summary)
report = result.inspect().to_dict()
print(report["identification"]["summary"])

# A valid question the graph cannot answer is refused, not raised.
confounded = ant.Admg.from_edges(
    ["t", "y", "z"],
    [("t", "y"), ("z", "y")],
    bidirected=[("t", "y")],
)
refused = ant.analyze(data, graph=confounded, query=query)
assert not refused.accepted
print(refused.refusal.code)
