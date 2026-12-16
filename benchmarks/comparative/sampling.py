"""Chain-preserving NumPyro comparison for the specialist Rust worker."""

import json
import subprocess
import sys
from time import perf_counter_ns

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
from numpyro.infer import HMC, NUTS
from scipy.integrate import quad

jax.config.update("jax_enable_x64", True)


def moments():
    # z = a +/- b have independent N(0,2) priors. Integrate their posteriors separately.
    means, variances = [], []
    for successes in (7, 4):

        def integral(k, successes=successes):
            return quad(
                lambda z: (
                    z**k * np.exp(-z * z / 4 + successes * z - 10 * np.logaddexp(0, z))
                ),
                -np.inf,
                np.inf,
                epsabs=1e-14,
            )[0]

        mass = integral(0)
        mean = integral(1) / mass
        means.append(mean)
        variances.append(integral(2) / mass - mean**2)
    return np.array([sum(means), means[0] - means[1]]) / 2, np.sqrt(sum(variances) / 4)


def summarize(draws, ns, divergences, depth):
    if draws.shape != (4, 1000, 2) or not np.isfinite(draws).all():
        raise ValueError("Invalid chain output")
    mean, sd = moments()
    summary = {"ns": ns, "divergences": divergences, "depth_hits": depth}
    for metric, fn in [
        ("rhat", az.rhat),
        ("bulk", lambda x: az.ess(x, method="bulk")),
        ("tail", lambda x: az.ess(x, method="tail")),
    ]:
        summary[metric] = [float(fn(x)) for x in draws.transpose(2, 0, 1)]
    for key in ("bulk", "tail"):
        summary[key + "_per_sec"] = min(summary[key]) * 1e9 / ns
    summary["mean"] = draws.mean(axis=(0, 1)).tolist()
    summary["sd"] = draws.std(axis=(0, 1)).tolist()
    summary["passed"] = bool(
        np.isfinite(summary["rhat"] + summary["bulk"] + summary["tail"]).all()
        and max(summary["rhat"]) < 1.01
        and min(summary["bulk"] + summary["tail"]) >= 400
        and not divergences
        and not depth
        and np.allclose(summary["mean"], mean, atol=0.04, rtol=0)
        and np.allclose(summary["sd"], sd, atol=0.04, rtol=0)
    )
    return summary


def potential(x):
    z = jnp.array([x[0] + x[1], x[0] - x[1]])
    return 0.5 * x @ x + jnp.sum(10 * jnp.logaddexp(0.0, z) - jnp.array([7.0, 4.0]) * z)


def compare(worker, method):
    config = {
        "potential_fn": potential,
        "step_size": 0.2,
        "adapt_mass_matrix": False,
        "target_accept_prob": 0.8,
    }
    kernel = (
        NUTS(max_tree_depth=8, **config)
        if method == "nuts"
        else HMC(num_steps=5, trajectory_length=None, **config)
    )

    def chain(args):
        key, init = args
        state = kernel.init(key, 500, init_params=init)

        def advance(state, _):
            nxt = kernel.sample(state, (), {})
            return nxt, (nxt.z, nxt.diverging, nxt.num_steps)

        state, _ = jax.lax.scan(advance, state, None, length=500)
        return jax.lax.scan(advance, state, None, length=1000)[1]

    # Reuse the compiled warmup + sampling loop across independent seeds.
    @jax.jit
    def compiled(keys, init):
        return jax.lax.map(chain, (keys, init))

    def external(seed):
        key, start = jax.random.split(jax.random.PRNGKey(seed))
        init = jax.random.normal(start, (4, 2)).block_until_ready()
        keys = jax.random.split(key, 4).block_until_ready()
        t = perf_counter_ns()
        draws, diverging, steps = jax.device_get(compiled(keys, init))
        info = {"diverging": diverging, "num_steps": steps}
        elapsed = perf_counter_ns() - t
        hits = int((info["num_steps"] >= 255).sum()) if method == "nuts" else None
        return summarize(draws, elapsed, int(info["diverging"].sum()), hits)

    def native(seed):
        raw = subprocess.check_output([worker, method, str(seed)])
        header, body = raw.split(b"\n", 1)
        ns, *diag = map(int, header.split())
        return summarize(
            np.frombuffer(body, dtype="<f8").reshape(4, 1000, 2),
            ns,
            *(diag or [None, None]),
        )

    funcs = {"antecedent": native, "numpyro": external}
    cold = {k: f(9766500)["ns"] for k, f in funcs.items()}
    runs = []
    for i in range(4):
        seed = 9766501 + i
        runs.append({k: funcs[k](seed) for k in list(funcs)[:: -1 if i % 2 else 1]})
    return {
        "method": method,
        "first_ns": cold,
        "runs": runs,
        "matched": all(x["passed"] for r in runs for x in r.values()),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [compare(sys.argv[1], method) for method in ("nuts", "hmc")],
            indent=2,
            allow_nan=False,
        )
    )
