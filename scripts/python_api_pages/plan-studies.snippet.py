from antecedent import design

# Which study would most raise the chance that the query becomes identified?
ranking = design.rank_designs(
    [
        design.Measurement([3], tag=1),
        design.Environment(7, additional_rows=50),
        design.Sampling(10),
        design.Experiment([0]),
    ],
    prior=design.StructurePrior(
        weights=(0.5, 0.3, 0.2), identified=(True, False, False), keys=(10, 20, 30)
    ),
    query_id=0,
    variable_unlocks={0: [3]},
    environment_unlocks={0: [7]},
    monte_carlo=design.MonteCarlo(
        min_batches=2, max_batches=4, batch_size=4, rank_uncertainty_threshold=1.0
    ),
    rng_seed=3,
)
print(ranking.explain())
assert ranking.basis == "identification"
assert ranking.best is not None
