"""Render five-column results from run.py using the recorded times only."""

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
            "Four paired rounds on 1,000 observations. PC and FCI use causal-learn. PCMCI uses Tigramite. Disagreement on endpoints or lagged links excludes a comparison.",
            "fresh",
        ),
        (
            "Prepared discovery",
            "Six searches on 1,000 observations, checked against fresh execution. The conditioning cap limits the maximum number of variables in a conditioning set. These are Antecedent-only measurements.",
            "prepared",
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
            if row["check"] != "matched":
                cells.extend(["—", "—", f"Excluded ({row['check']})"])
            else:
                times = row["ns"]
                ours = times["antecedent"]
                cells.append(f"{median(ours) / 1e6:,.3f}")
                if group != "prepared":
                    other = times["external"]
                    ratio = median(b / a for a, b in zip(ours, other, strict=True))
                    speed = (
                        "tie"
                        if ratio == 1
                        else (
                            f"{ratio:.2f}× faster"
                            if ratio > 1
                            else f"{1 / ratio:.2f}× slower"
                        )
                    )
                    cells.extend([f"{median(other) / 1e6:,.3f}", speed])
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def render(report, scaling=None):
    if any(
        "error" in row or "rust" not in row["median_ms"] for row in report["results"]
    ):
        raise ValueError("A complete five-column run is required")
    if report.get("protocol") != "five-v2":
        raise ValueError("Use the matching report revision for historical runs")
    lines = [
        "# External baseline vs fresh and prepared Antecedent execution",
        "",
        "Each cell shows median milliseconds (speed relative to baseline). Lower times and higher multiples are faster. Each factor is the median of the paired baseline time divided by the implementation time. ✅ marks the lowest median time in each row. A dash means no separate prepared path was measured.",
    ]
    if scaling:
        lines[2:2] = [
            "[Fresh graph searches](#fresh-graph-searches) · [Prepared discovery](#prepared-discovery) · [Kalman filtering and smoothing](#kalman-filtering-and-smoothing)",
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
    lines.extend(
        [
            "",
            "## Untimed setup observations",
            "",
            "These single measurements in milliseconds describe setup on this run. They are less stable than the repeated execution medians. Rust times Study::prepare after declaration or forecast artifact consumption. Python times binding and, for deferred studies, the first estimate separately. A dash means that stage was not measured.",
            "",
            "| Workload | n | Rust setup | Python prepare | Python first execution |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["results"]:
        if row["rust_path"] == "operation":
            continue
        py = row["python_setup_ms"]
        cells = (
            f"{py['declaration']:.4f} | "
            + (f"{py['first_execution']:.4f}" if "first_execution" in py else "—")
            if py
            else "— | —"
        )
        lines.append(
            f"| {row['case']} | {row['rows']} | {row['rust_setup_ms']:.4f} | {cells} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    source = Path(sys.argv[1])
    supplement = Path(__file__).with_name("scaling.json")
    scaling = (
        json.loads(supplement.read_text())
        if source.resolve() == supplement.with_name("report.json").resolve()
        else None
    )
    print(render(json.loads(source.read_text()), scaling), end="")
