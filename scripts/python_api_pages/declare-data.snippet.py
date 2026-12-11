import antecedent as ant
import numpy as np

rng = np.random.default_rng(3)
n = 120
z = rng.normal(size=n)
t = rng.binomial(1, 0.5, size=n).astype(float)
y = 2 * t + z + rng.normal(size=n)
y[::17] = np.nan  # a few outcomes were never recorded
columns = {"z": z, "t": t, "y": y}

# Check the table before any estimation. No graph or fit is needed.
report = ant.diagnose_data(
    columns, roles={"t": "treatment", "y": "outcome"}, contrasts={"t": (0.0, 1.0)}
)
for finding in report.findings:
    print(finding.code, finding.observation)
assert "data.missingness" in {finding.code for finding in report.findings}

# Hand the engine an owned, immutable copy of the columns.
table = ant.data.table(columns)
