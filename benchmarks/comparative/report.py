"""Render the headline results and validated external comparisons."""

import json
import sys
from pathlib import Path
from statistics import median


def relative(row, key):
    pairs = row["pairs_ns"]
    ratios = [p["external"] / p[key] for p in pairs]
    ratio = median(ratios)
    wins = sum(r > 1 for r in ratios)
    if ratio == 1:
        return f"tie ({wins}/{len(pairs)})"
    label = f"{ratio:.2f}× faster" if ratio > 1 else f"{1 / ratio:.2f}× slower"
    return f"{label} ({wins}/{len(pairs)})"


def scaling_tables(rows):
    lines = [
        "",
        "## Discovery scaling and Kalman results",
        "",
        "These exploratory Python runs use one seeded dataset per configuration. They are separate from the 14 headline workloads. Times are medians in milliseconds. Speed factors use paired timings. [Methods](scaling.md) · [Raw timings](scaling.json)",
    ]
    for title, description, group in [
        (
            "Fresh graph searches",
            "Four paired rounds on 1,000 observations. PC and FCI use causal-learn. PCMCI uses Tigramite. All three latent FCI fixtures were excluded because endpoints differed.",
            "fresh",
        ),
        (
            "Kalman filtering and smoothing",
            "Twelve paired rounds against statsmodels. Both models are bound before timing. Missing series omit every fifth observation.",
            "kalman",
        ),
    ]:
        lines.extend(["", "### " + title, "", description, ""])
        if group == "kalman":
            lines.extend(
                [
                    "| Operation | Periods | Missing | Antecedent (ms) | statsmodels (ms) | Antecedent speed |",
                    "|---|---:|---:|---:|---:|---|",
                ]
            )
        else:
            header = (
                "| Search | Variables | Conditioning cap | Edges | Antecedent (ms) |"
            )
            rule = "|---|---:|---:|---:|---:|"
            if group == "fresh":
                header += " External (ms) | Antecedent speed |"
                rule += "---:|---|"
            lines.extend([header, rule])
        for row in rows:
            if row["check"] != "matched" or "external" not in row["ns"]:
                continue
            kind, *params = row["case"].split()
            if ("kalman" if kind == "kalman" else row["path"]) != group:
                continue
            args = dict(x.split("=") for x in params)
            if kind == "kalman":
                cells = [
                    "Smoother" if args["smooth"] == "True" else "Filter",
                    f"{int(args['n']):,}",
                    "20%" if args["missing"] == "True" else "0%",
                ]
            else:
                if kind.startswith("latent"):
                    label = f"FCI · hidden causes = {kind[6:]}"
                elif kind == "temporal":
                    label = f"PCMCI · max lag {args['lag']}"
                else:
                    label = f"PC · {kind}"
                cells = [label, args["p"], args["depth"], str(row["edges"])]
            ours = row["ns"]["antecedent"]
            other = row["ns"]["external"]
            ratio = median(b / a for a, b in zip(ours, other, strict=True))
            speed = (
                "tie"
                if ratio == 1
                else (
                    f"{ratio:.2f}× faster" if ratio > 1 else f"{1 / ratio:.2f}× slower"
                )
            )
            cells.extend(
                [f"{median(ours) / 1e6:,.3f}", f"{median(other) / 1e6:,.3f}", speed]
            )
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def specialist_tables(specialists, sampling):
    lines = [
        "",
        "## Bayesian sampling",
        "",
        "Higher effective samples per second (ESS/s) is better. Each cell gives the median of four independent runs using the lower ESS of the two logistic regression coefficients. Timings include 500 warmup and 1,000 retained steps per chain across four sequential chains. NumPyro uses a precompiled JAX loop. Antecedent uses the Rust sampler directly.",
        "",
        "| Sampler | Antecedent bulk ESS/s | NumPyro bulk ESS/s | Antecedent tail ESS/s | NumPyro tail ESS/s | Maximum split R̂ across both |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sampling:
        if not row["matched"]:
            continue
        runs = row["runs"]
        if len(runs) != 4 or not all(
            run[k]["passed"] for run in runs for k in ("antecedent", "numpyro")
        ):
            raise ValueError("Sampling requires four validated pairs")
        cells = [row["method"].upper()]
        for metric in ("bulk", "tail"):
            for key in ("antecedent", "numpyro"):
                results = [run[key] for run in runs]
                rate = median(min(r[metric]) * 1e9 / r["ns"] for r in results)
                cells.append(f"{rate:,.0f}")
        worst = max(max(r["rhat"]) for run in runs for r in run.values())
        lines.append("| " + " | ".join(cells) + f" | {worst:.4f} |")
    lines.extend(
        [
            "",
            "The two samplers target the same binomial logistic posterior. NUTS reports divergences and tree depth. Antecedent’s fixed-step HMC API does not expose divergence counts. [Diagnostic gates](specialist.md) · [Raw chain diagnostics](sampling.json)",
            "",
            "## Specialist comparisons",
            "",
            "Medians in milliseconds over 12 calls after a warmup. Speed factors here are ratios of medians. These comparisons cover the stated outputs on individual fixtures. They do not enter the headline counts. Rust rows time numerical kernels. Python rows include library-specific result construction. Sharp RD matches the conventional jump and HC0 standard error. Antecedent also performs 199 bootstrap refits while rdrobust computes bias-corrected quantities. The sequential DR reference implements the same score with fewer checks. [Methods and limitations](specialist.md) · [Raw timings](specialist.json)",
            "",
            "| Workload | Path | Reference | Antecedent (ms) | Reference (ms) | Antecedent speed |",
            "|---|---|---|---:|---:|---|",
        ]
    )
    for row in specialists:
        if row["check"] != "matched" or "external" not in row["ns"]:
            continue
        ours, other = row["ns"]["antecedent"], row["ns"]["external"]
        if len(ours) != 12 or len(other) != 12:
            raise ValueError("Incomplete specialist comparison")
        ratio = median(other) / median(ours)
        speed = (
            "tie"
            if ratio == 1
            else (f"{ratio:.2f}× faster" if ratio > 1 else f"{1 / ratio:.2f}× slower")
        )
        path = (
            "Rust"
            if row["case"].startswith(("Weighted refit", "Exact Shapley"))
            else "Python"
        )
        label = row["case"]
        lines.append(
            f"| {label} | {path} | {row['external']} | {median(ours) / 1e6:,.4f} | {median(other) / 1e6:,.4f} | {speed} |"
        )
    return lines


def render(report, scaling=None, specialists=None, sampling=None):
    if any(
        "error" in row or "rust" not in row["median_ms"] for row in report["results"]
    ):
        raise ValueError("A complete five-column run is required")
    if report.get("protocol") != "five-v2":
        raise ValueError("Use the matching report revision for historical runs")
    lines = [
        "# External baseline vs fresh and prepared Antecedent execution",
        "",
        "The two headline tables show median milliseconds (speed relative to baseline). Lower times and higher multiples are faster. Each factor is the median of the paired baseline time divided by the implementation time. ✅ marks the lowest median time in each row. A dash means no separate prepared path was measured.",
    ]
    if scaling:
        lines[2:2] = [
            "[Fresh graph searches](#fresh-graph-searches) · [Kalman filtering and smoothing](#kalman-filtering-and-smoothing)",
            "",
        ]
    if specialists and sampling:
        lines[2:2] = [
            "[Bayesian ESS/s](#bayesian-sampling) · [Specialist comparisons](#specialist-comparisons)",
            "",
        ]
    versions = {k.lower(): v for k, v in report["versions"].items()}
    keys = ("external", "antecedent", "rust", "prepared_python", "prepared_rust")
    sizes = sorted({row["rows"] for row in report["results"]}, reverse=True)
    for n in sizes:
        lines.extend(
            [
                "",
                f"## {n:,} rows",
                "",
                "| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in report["results"]:
            if row["rows"] != n:
                continue
            times = row["median_ms"]
            best = min(times.values())
            cells = []
            for key in keys:
                if key not in times:
                    cells.append("—")
                    continue
                speed = median(pair["external"] / pair[key] for pair in row["pairs_ns"])
                value = f"{times[key]:.3f} ms ({speed:.2f}×)"
                cells.append(f"**{value}** ✅" if times[key] == best else value)
            lines.append(
                f"| {row['case']} ({row['external']}) | " + " | ".join(cells) + " |"
            )
    if specialists and sampling:
        lines.extend(specialist_tables(specialists, sampling))
    if scaling:
        lines.extend(scaling_tables(scaling))
    lines.extend(
        [
            "",
            "## Timing boundaries",
            "",
            "Python includes fresh declaration and execution for four studies. Prepared Python reruns their materialized studies. Discovery reruns searches on fresh or retained inputs. Both GCM queries use prefit models. Prepared Python binds the policy once.",
            "",
            "Direct Rust prepares and executes an existing declaration. Prepared Rust reuses the materialized study. For forecast, direct Rust loads the artifact each time and prepared Rust reuses the loaded nowcast. Python likewise loads the artifact or reuses its prepared forecast. Posterior and conformal are standalone operations.",
            "",
            "Adjustment and mediation use narrower regression references. See the [protocol](README.md) for details.",
            "",
            f"Optimized development builds on {report['platform']} with Python {report['python'].split()[0]} and {report['rustc']}.",
            f"Runner revision `{report['checkout'][:10]}`. Each case had {report['warmups']} warmups and {report['repeats']} timed rounds.",
            "",
            "## Relative to the external baseline",
            "",
            "Factors use the median within-round ratio. Parentheses count rounds won by Antecedent.",
            "",
            "| Workload | n | Baseline | Python | Direct Rust | Prepared Python | Prepared Rust |",
            "|---|---:|---|---|---|---|---|",
        ]
    )
    for row in report["results"]:
        external = row["external"]
        cells = [relative(row, k) if k in row["median_ms"] else "—" for k in keys[1:]]
        lines.append(
            f"| {row['case']} | {row['rows']} | {external} {versions[external.lower()]} | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    source = Path(sys.argv[1])
    root = Path(__file__).resolve().parent
    supplements = []
    if source.resolve() == root / "report.json":
        supplements = [
            json.loads((root / name).read_text())
            for name in ("scaling.json", "specialist.json", "sampling.json")
        ]
    print(render(json.loads(source.read_text()), *supplements), end="")
