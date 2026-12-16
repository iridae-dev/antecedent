# Supplied decision inputs

Run python_supplied_decisions.py with python/tests on PYTHONPATH. Local Python
3.11, optimized native extension with cached release dependencies. Median µs per
call over seven groups of five, including Python result creation. Each column
is measured independently. The reference ranks at a retained session look,
which includes checking the current source. A supplied posterior is fixed and
has a different publication unit. Compare every numerical field by float bits
and the ranking, method and uncertainty flags before timing.

| Input | Reference | Prepare | Prepare and run | Run |
| --- | ---: | ---: | ---: | ---: |
| Pooled, 5 observations | 359.39 | 14.11 | 112.95 | 82.31 |
| Pooled, 400 observations | 8272.11 | 13.27 | 7874.14 | 7993.01 |
| Hierarchical, seven respondents | 34468.50 | 26.53 | 33708.53 | 33577.30 |

The small pooled example benefits most. No material improvement over a fresh
binding is evident in the two expensive rankings. Each run repeats the full
calculation, with seed 13 for the pooled examples.
