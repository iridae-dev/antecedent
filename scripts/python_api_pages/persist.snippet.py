import antecedent as ant
import numpy as np

rng = np.random.default_rng(17)
n = 160
z = rng.normal(size=n)
t = rng.binomial(1, 0.5, size=n).astype(float)
data = {"z": z, "t": t, "y": 2 * t + z + rng.normal(size=n)}

result = ant.analyze(
    data,
    graph=[("z", "y"), ("t", "y")],
    query=ant.AverageEffect("t", "y"),
    inference=ant.Frequentist(bootstrap=25),
    execution=ant.Execution(seed=3),
)

# Export the result. Keep the expectation on the producing side.
artifact = result.export()
payload = bytes(artifact)

# The consumer opens the bytes against the identity it expects.
loaded = ant.load(payload, expected=artifact.expectation)
print(loaded.acceptance.status)
assert loaded.answer == result.answer
