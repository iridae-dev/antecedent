Transport carries a response estimated in one population to another. You declare the sources you have and how they were sampled (`transport.Source` and `transport.Evidence`), wrap the question in `transport.Transport`, and pass the source data to `analyze` with a graph. The transport assumptions are declared, not tested. The result is the response in the target population.

`transport.advanced` holds the specialised routes, `transport.sensitivity` and `transport.revalidation` ask how far a transported claim can be trusted and when it must be re-checked, and `transported_response` and the other modules turn a transported claim into a decision.

If the graph or the transport structure is itself uncertain, see the guide on [discovered structure](../guides/discovered-structure-transport.md).
