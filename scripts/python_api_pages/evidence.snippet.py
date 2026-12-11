import antecedent as ant
import numpy as np
from antecedent.citations import bibliography

rng = np.random.default_rng(13)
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

# The methods the run actually executed, with their sources and caveats.
citations = result.citations()
assert len(citations) > 0
for citation in citations:
    print(citation.reference)

# One de-duplicated bibliography for a whole study.
assert len(bibliography([result, result])) == len(citations)

# measurement annotates the result: which record covers each published product.
# It never changes the answer. Print it; do not gate on it.
print(result.measurement)
