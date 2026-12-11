import antecedent as ant

# Every common cause of two modelled variables belongs in the graph.
dag = ant.Dag.from_edges(["z", "t", "y"], [("z", "t"), ("z", "y"), ("t", "y")])
assert set(dag.parents("y")) == {"z", "t"}
print(dag.to_dot())

# Interchange formats round-trip the same structure.
assert set(ant.Dag.from_dot(dag.to_dot()).edges()) == set(dag.edges())

# An unmeasured common cause of t and y is a bidirected edge, so the graph is an Admg.
confounded = ant.Admg.from_edges(["t", "y"], [("t", "y")], bidirected=[("t", "y")])
assert confounded.bidirected_neighbors("t") == ["y"]
