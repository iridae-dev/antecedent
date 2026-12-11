import antecedent as ant
import numpy as np
from antecedent import model_operations as mo
from antecedent.outcomes import require_success

rng = np.random.default_rng(11)
n = 600
x = rng.normal(loc=3.0, scale=1.0, size=n)
m = 1.0 + 0.8 * x + rng.normal(scale=0.3, size=n)
y = 0.5 * m + 0.2 * x + rng.normal(scale=0.1, size=n)
data = {"x": x, "m": m, "y": y}
edges = [("x", "m"), ("m", "y"), ("x", "y")]

# Fit a structural model on the graph and ask how strong each edge is.
answer = require_success(
    ant.analyze(
        data, graph=edges, query=mo.ArrowStrengths(), execution=ant.Execution(seed=3)
    )
)
for arrow in answer.arrow_strengths:
    print(
        arrow.parent, arrow.child, round(arrow.coefficient, 2), round(arrow.strength, 2)
    )
strengths = {(a.parent, a.child): a.coefficient for a in answer.arrow_strengths}
assert abs(strengths[("x", "m")] - 0.8) < 0.1
