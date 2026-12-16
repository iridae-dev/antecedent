"""Run focused release comparisons from the repository root."""

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(case, rev, root):
    assert rev

    def read(path):
        return (
            Path(path).read_text()
            if rev == "-"
            else subprocess.check_output(["git", "show", f"{rev}:{path}"], text=True)
        )

    def section(start, end):
        i = s.index(start)
        return s[i : s.index(end, i)]

    libs = {}
    if case == "anomaly":
        s = read("crates/antecedent-attribution/src/anomaly.rs")
        body = section("struct OutlierTail", "/// Per-unit anomaly")
        libs["antecedent_kernels"] = "target/release/libantecedent_kernels.rlib"
    if case == "paths":
        s = read("crates/antecedent-identify/src/path_specific.rs")
        body = section("enum PathQuestion", "fn path_question") + section(
            "fn classify_first_hops", "/// Ancestors of the outcome"
        )
        deps = Path("target/release/deps")
        graph = max(
            deps.glob("libantecedent_graph-*.rlib"), key=lambda p: p.stat().st_mtime
        )
        libs["antecedent_graph"] = graph
        libs["antecedent_core"] = min(
            deps.glob("libantecedent_core-*.rlib"),
            key=lambda p: abs(p.stat().st_mtime - graph.stat().st_mtime),
        )
    if case == "worlds":
        s = read("crates/antecedent-counterfactual/src/temporal_cross_world/general.rs")
        body = (
            section("pub const fn node_count", "/// One unit's factual")
            + section("fn node_value", "pub(super) fn digest_fit")
            + section("pub(super) fn replay", "/// Abduce each unit")
        )
        body = body.replace("pub(super) ", "").replace(
            "antecedent_core::reason_details::temporal_counterfactual::FIT_MISMATCH",
            "()",
        )
    if case == "temporal":
        s = read("crates/antecedent-estimate/src/temporal_block.rs")
        body = section(
            "pub(crate) fn block_effective_rows", "/// The short-series statistic"
        )
    if case == "preferences":
        s = read("crates/antecedent-stats/src/linear_program.rs")
        body = (
            section("use std::cmp::Ordering;", "fn binomial").rsplit("\n}", 1)[0]
            + "\n}"
        )
        libs["antecedent_core"] = "target/release/libantecedent_core.rlib"
        libs["thiserror"] = max(
            Path("target/release/deps").glob("libthiserror-*.rlib"),
            key=lambda p: p.stat().st_mtime,
        )
    if case == "transport":
        s = read("crates/antecedent-estimate/src/admg_conditional_transport.rs")
        body = section("fn same_level", "/// Validate the laws")
        libs["antecedent_core"] = "target/release/libantecedent_core.rlib"
    if case == "regimes":
        s = read("crates/antecedent-stats/src/longitudinal_regime.rs")
        body = (
            "#[derive(Debug)]\n"
            + section("pub struct RegimeValueSummary", "/// Pointwise 95%")
            + section(
                "pub fn evaluate_g_formula_value", "/// Conditional-on-fixed-known-Q"
            )
        )
    main = root / (case + ".rs")
    main.write_text(
        (HERE / main.name).read_text().replace('include!("body.rs");', body)
    )
    exe = root / case
    args = [
        "rustc",
        "--edition",
        "2024",
        "-O",
        "-Adead_code",
        "-Aunused_imports",
        "-L",
        "dependency=target/release/deps",
    ]
    if libs:
        args += ["-C", "lto=thin"]
    for name, p in libs.items():
        args += ["--extern", f"{name}={p}"]
    subprocess.run([*args, main, "-o", exe], check=True)
    return exe


if __name__ == "__main__":
    before, after, *cases = sys.argv[1:]
    with tempfile.TemporaryDirectory() as work:
        for case in cases or sorted(p.stem for p in HERE.glob("*.rs")):
            root = Path(work)
            old = build(case, before, root).rename(root / "old")
            new = build(case, after, root)
            for selector in ["one", "two", "moved"] if case == "transport" else [""]:
                subprocess.run(
                    [
                        sys.executable,
                        HERE.parent / "pair_resampling.py",
                        old,
                        new,
                        selector,
                        "7",
                    ],
                    check=True,
                )
