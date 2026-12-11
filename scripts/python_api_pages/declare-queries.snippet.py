import antecedent as ant

dag = ant.Dag.from_edges(["z", "t", "y"], [("z", "t"), ("z", "y"), ("t", "y")])

# A query names the question. It carries no data and no estimator.
query = ant.AverageEffect("t", "y")

# Identification needs only the graph and the query: no data are read.
identification = ant.identify(graph=dag, query=query)
print(identification)
assert identification.adjustment_set == ("z",)
