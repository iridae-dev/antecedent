"""Run with python/tests on PYTHONPATH. Compare the same checked decision."""

from statistics import median
from time import perf_counter_ns

from antecedent import Execution
from antecedent import propagation_chain as pc
from antecedent.outcomes import require_success
from test_chain_decisions import SEED, _chain, _square_contract

chain, contract = _chain(), _square_contract()
execution = Execution(seed=SEED, threads=1)
program = pc.prepare(pc.compile_chain_decision, chain, contract)
reference = require_success(program.execute(execution=execution))
expected = bytes(reference.export())
samples = [[], [], []]
for i in range(60):
    for offset in range(3):
        case = (i + offset) % 3
        start = perf_counter_ns()
        if case == 0:
            fresh = require_success(pc.compile_chain_decision(chain, contract))
            answer = require_success(fresh.execute(execution=execution))
        elif case == 1:
            answer = require_success(program.execute(execution=execution))
        else:
            answer = require_success(program.run(execution=execution))
        samples[case].append((perf_counter_ns() - start) / 1000)
        assert bytes(answer.export()) == expected
        del answer
        if case == 0:
            del fresh
print("Median µs (fresh, execute, run)", *map(median, samples))
