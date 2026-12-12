# Estimate direct and spillover effects when units affect each other

A treatment can affect more than the person who receives it: a household's energy program might change a neighbor's behavior, for example. When outcomes spill over a network, a simple treated-versus-untreated comparison can mix a unit's own treatment effect with its neighbors' effects. This guide shows how to define and estimate those contrasts under different assignment designs.

The guide covers independent Bernoulli assignment on a fixed network, two-stage randomization of treatment saturation within clusters, and observational networks. The first two use their declared randomization laws; an observational analysis also depends on the exposure model and no-confounding assumptions you supply.

Supply directed network edges between row indexes as `(from, to)`, `(from, to, weight)` or `NetworkEdge`, along with the realized binary assignment in row order. An exposure combines a unit's own treatment with its neighbors' treatments. `NeighborCount`, `NeighborFraction` and `WeightedNeighborExposure` define three such neighbor summaries. An `ExposureLevel(own, neighbors)` names one value; each contrast compares two levels.

Cluster calls also take a `PartialInterference(clusters)` partition, declaring that units influence others only within their cluster. Antecedent checks that every supplied network edge stays inside the declared partition.

The estimand of a contrast from level `e0` to level `e1` is `mu(e1) - mu(e0)`, where `mu(e)` is the average over units of the potential outcome `Y_i(e)` under exposure `e`. Horvitz-Thompson and Hajek estimators weight each unit observed at `e` by the inverse of its probability of being at `e` under the design.

Runnable example: [`examples/python/network_interference.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/network_interference.py) runs a ring of 400 units under Bernoulli assignment and sixteen clusters under a two-stage saturation design, checks each contrast against its known value and shows two refusals.

## Bernoulli assignment on a fixed network

```python
import antecedent as ant
from antecedent import interference
from antecedent.outcomes import require_success

query = ant.InterferenceQuery(
    interference.BernoulliAssignment(0.5),
    interference.NeighborCount(),
    interference.ExposureContrast(
        "y", interference.ExposureLevel(0.0, 1.0), interference.ExposureLevel(1.0, 1.0)
    ),
    network=edges,                    # [(from_row, to_row), ...]
    realized_assignment=assignment,   # one bool per row
)
result = require_success(ant.analyze({"y": y}, graph=[], query=query))
result.interference.contrast.hajek, result.interference.contrast.conservative_variance
```

This contrast is the direct effect at one treated neighbor. `ExposureLevel(0.0, 0.0)` against `ExposureLevel(0.0, 2.0)` is the spillover from zero to two treated neighbors among untreated units. Neighbor-count exposure under Bernoulli assignment is the construction `InterferenceQuery` supports. It reports Horvitz-Thompson and Hajek contrasts with a conservative Young variance bound. That bound is an upper bound on a variance. It is not a standard error or an interval.

## Two-stage saturation design

First, clusters are completely randomized to a low or high treatment saturation. Then units are assigned independently by Bernoulli draws within their cluster at that saturation. Supply the realized saturation probability for every row. The estimator checks the realized cluster allocation.

```python
import antecedent as ant
from antecedent import interference
from antecedent.outcomes import require_success

design = interference.SaturationDesign(
    clusters, low_probability=0.2, high_probability=0.8,
    high_clusters=8, realized_saturation=saturation,  # one probability per row
)
query = ant.InterferenceQuery(
    design,
    interference.NeighborFraction(),
    interference.SaturationContrasts(
        "y",
        reference_neighbor_exposure=0.5,
        low_neighbor_exposure=0.0,
        high_neighbor_exposure=1.0,
    ),
    network=edges,
    realized_assignment=assignment,
    partial_interference=interference.PartialInterference(clusters),
)
effects = require_success(ant.analyze({"y": y}, graph=[], query=query))
effects.direct.interference.contrast.hajek
effects.spillover.interference.contrast.hajek
effects.total.interference.contrast.hajek
```

`clusters` holds one cluster label per row. `high_clusters` is the number of clusters allocated the high saturation. The arguments are yours. The maintained executing test is `python/tests/test_saturation_interference.py`.

One study answers the three contrasts, and each gives Horvitz-Thompson and Hajek estimates:

| Contrast | Compares |
| --- | --- |
| Direct | Own treatment 1 versus 0, at a reference neighbor exposure |
| Spillover | High versus low neighbor exposure, among untreated units |
| Total | Treated with high neighbor exposure versus untreated with low neighbor exposure |

Marginal exposure probabilities are computed exactly over the declared cluster allocations and the within-cluster Bernoulli assignments. When a unit's neighbor-exposure distribution has more distinct values than the calculation's state budget, the analysis refuses. It does not approximate.

`SaturationContrasts` is the `functional` of the query. `ant.analyze` returns a `SaturationEffectsResult` that holds the compiled result of each effect (`direct`, `spillover`, `total`). `ant.prepare` returns one prepared study whose `members` are the three compiled studies, and `ant.rebind`, `ant.reconfigure` and `result.export()` act on each of them. `effects.effect("total")` gives a contrast as its point estimates, variance bound and exposed support. The effects share no fit and the study reports no covariance between them. Pass `effects=("total",)` to name a subset.

Each contrast reports observed unit and cluster support. It reports a covariance-free Young variance bound that covers dependence from both randomization stages. That bound is not a confidence interval. It carries no coverage claim. The `analyze` result for each contrast reports a pointwise 95% cluster interval when each saturation arm has at least 24 clusters. Each requested exposure level must be observed in at least eight clusters. That is the `two_stage_saturation` row of the [graphless support matrix](../../graphless-support-matrix.md).

## Observed assignment on a network

When treatment was not randomized, supply the probability of each unit's own exposure and the probability of the comparison exposure.

```python
import antecedent as ant
from antecedent import interference
from antecedent.outcomes import require_success

query = ant.InterferenceQuery(
    interference.ObservedExposureDesign(
        clusters=clusters,
        propensity_from=p_from,   # each unit's probability of being at from_level
        propensity_to=p_to,       # each unit's probability of being at to_level
        propensity_provenance="externally_estimated",
        assume_network_exchangeability=True,
    ),
    interference.NeighborCount(),
    interference.ExposureContrast(
        "y", interference.ExposureLevel(0.0, 0.0), interference.ExposureLevel(1.0, 0.0)
    ),
    network=edges,
    realized_assignment=assignment,
    partial_interference=interference.PartialInterference(clusters),
)
result = require_success(ant.analyze({"y": y}, graph=[], query=query))
result.estimate.ate, result.interference.contrast.hajek
```

The query takes a fixed network and an observed binary treatment. It takes two requested own-treatment and neighbor exposure levels. It takes exposure probabilities you provide. The probabilities may be declared `known` or `externally_estimated`. Antecedent does not fit the exposure model. `ObservedExposureDesign` carries them with the provenance and your `assume_network_exchangeability=True` declaration. Antecedent refuses the design without that declaration.

The analysis checks that edges stay in the declared partition. It checks that the probabilities are positive. It checks that both requested exposure levels are observed. It reports unit and cluster support. The result is a Horvitz-Thompson point contrast and a Hajek point contrast. It also has a cluster sandwich variance for the Horvitz-Thompson contrast.

Known fixed propensities give a pointwise 95% cluster t interval when there are at least 30 independent clusters. Each requested exposure needs eight observed clusters. The between-cluster score variation must be positive. Externally estimated propensities keep the point. Thinner support keeps the point. Both refuse the interval explicitly. The interval holds the supplied probabilities fixed. It leaves out uncertainty from estimating the exposure model.

## What you are claiming

A randomized design (Bernoulli or two-stage saturation) identifies an exposure contrast because each unit's probability of every exposure level is a known, positive function of the declared assignment law, the network, and the exposure mapping. The claim holds only if the network and the exposure mapping capture every path by which another unit's treatment reaches this unit's outcome.

An observed-network estimate identifies a causal exposure contrast only if you defend:

- no unmeasured network confounding given the covariates used to build the probabilities,
- independent clusters,
- a correct network and a correct mapping from the network to the exposure,
- consistency and positivity of the exposure levels,
- partial interference: no spillover between clusters.

A randomized saturation design replaces the confounding claim with the randomization. It keeps the other four conditions. In both cases Antecedent reports support. It cannot test any of the conditions. The `analyze` intervals described above are pointwise. They hold these conditions as declared.

## Refusals

An edge that leaves its declared cluster is refused rather than estimated. A cluster partition the assignment does not randomize is refused. A requested exposure level no unit was observed at is refused. A non-positive exposure probability is refused. An exposure distribution beyond the exact calculation's state budget is refused. An `ObservedExposureDesign` without `assume_network_exchangeability=True` is refused at construction. Look up the code a refusal reports in [refusal codes](../../reference/refusal-codes.md#other-registered-refusal-codes).

## Related

- [Analyze a randomized or factorial experiment](randomized-experiments.md) when you can randomize without spillover, or randomize whole clusters.
- [Plan power, sample size and minimum detectable effect](../power-and-sample-size.md) for planning cluster designs. Planning refuses interference without a declared exposure model.
- [Sequentially randomized designs](../temporal-designs.md) include an interference excursion for repeated decisions.
