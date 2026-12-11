`prepare` checks your question against the graph and the data, fixes the identification and the plan, and returns a `PreparedAnalysis` without fitting anything. `estimate` runs it. `analyze` does both in one call. You pass data with `graph=` and `query=`, plus optional inference, estimator and execution settings, and you get back an `Outcome` (see [read results and refusals](results.md)).

`rebind` makes a new branch of a study on new observations, and `reconfigure` makes one with a changed declaration. The original study and its result are left as they were. `identify` answers the identification question with no data. The `aio` module runs the same calls from an asyncio application; the [async section](../python-api.md#async-analysis-and-streaming) of the API index shows how.

Next, [read the result](results.md).
