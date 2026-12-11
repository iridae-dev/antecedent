import antecedent as ant

# One experiment on a source population supplies the laws of y under do(x=0) and do(x=1).
graph = ant.Admg.from_edges(["x", "y"], [("x", "y")])
evidence = ant.transport.Evidence(
    source=ant.transport.Source(
        "source", kind="experimental", interventions=["x"], sampling="independent"
    ),
    target_sampling="representative_sample",
)
query = ant.transport.Transport(
    ant.ResponseCurve("x", "y", grid=[0.0, 1.0]), target="target", evidence=evidence
)
laws = ant.transport.ExactTransportData(
    (
        ant.transport.ExactDiscreteLaw(
            "source",
            "source",
            (("y", (0.0, 1.0)),),
            (0.5, 0.5),
            "source-v1",
            interventions=(("x", 0.0),),
        ),
        ant.transport.ExactDiscreteLaw(
            "source",
            "source",
            (("y", (0.0, 1.0)),),
            (0.2, 0.8),
            "source-v1",
            interventions=(("x", 1.0),),
        ),
    )
)

# The transport assumptions are declared, not tested; the answer is the curve in the target.
result = ant.analyze(laws, graph=graph, query=query)
assert result.answer.kind == "response"
print([row[0] for row in result.value.response.values])
assert [row[0] for row in result.value.response.values] == [0.5, 0.8]
