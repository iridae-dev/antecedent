A decision contract turns results into a choice. You declare the actions, the quantities each action reads from a result, a utility and a criterion. `contract.evaluate(result)` returns a decision that names the selected action and the evidence it rests on.

`decision_robust` and `sensitivity_decision` ask whether the choice survives uncertainty about the causal structure or about an assumption. `decision_learning` learns the ranges of a trade-off from observed choices. The remaining modules decide from a particular source: a cohort, a cyclic model, a transported law, a mixture of evidence, or an inverse query that asks which action reaches a target.

Before you act on a decision, probe the assumptions it rests on ([sensitivity and robustness](sensitivity.md)) and consider [which study to run next](plan-studies.md).
