Every analysis returns an `Outcome`. It holds either an answer or a typed refusal. A valid question that the declared structure cannot answer is a refusal, which is scientific information and not an exception. Read `outcome.accepted` or `outcome.answer.kind` before you take a number from it, then call `result.inspect()` for identification, support, uncertainty and assumptions, as data or as text.

Invalid arguments, cancellation, resource limits and callback failures are different: they raise a `CausalError`. Handle the two separately. The `fallback` and `repair` modules describe what can still be said, and what evidence would resolve the question, when a refusal blocks it.

Next, read [citations, measurement and evidence](evidence.md).
