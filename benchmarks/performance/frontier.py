"""Build individual production kernels from a checkout or Git revision."""

import re
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
family, rev, output = sys.argv[1:4]
tests = sys.argv[4:] == ["--test"]
dest = Path(output).parent


def read(path):
    if rev == "-":
        return Path(path).read_text()
    return subprocess.check_output(["git", "show", f"{rev}:{path}"], text=True)


extra = ["--test"] if tests else []
core = "target/release/libantecedent_core.rlib"
if family == "graph":
    base = "crates/antecedent-discovery/src/"
    for name in ["orientation.rs", "ges_conversion.rs"]:
        (dest / name).write_text(read(base + name))
    if tests:
        (dest / "orientation_tests.rs").write_text(read(base + "orientation_tests.rs"))
        text = read(base + "pcmci_plus.rs")
        start = text.index("pub(crate) fn is_contemp_node")
        (dest / "pcmci_plus.rs").write_text(
            "use antecedent_graph::DenseNodeId;\n"
            + text[start : text.index("\n}", start) + 2]
        )
    ges = read(base + "ges.rs")
    start = ges.index("trait DagEdgeHelpers")
    (dest / "dag_helpers.rs").write_text(ges[start : ges.index("#[cfg(test)]", start)])

    for dep in ["antecedent_graph", "thiserror"]:
        lib = max(
            Path("target/release/deps").glob(f"lib{dep}-*.rlib"),
            key=lambda f: f.stat().st_mtime,
        )
        if dep == "antecedent_graph":
            candidates = Path("target/release/deps").glob("libantecedent_core-*.rlib")
            core = min(
                candidates, key=lambda c: abs(c.stat().st_mtime - lib.stat().st_mtime)
            )
        extra.extend(["--extern", f"{dep}={lib}"])
if family == "events":
    s = read("crates/antecedent/src/analysis/events/hawkes.rs")
    s = (
        s[: s.index("pub(super) const FORECAST")]
        + s[s.index("pub(super) fn horizon_factor") : s.index("/// Piecewise-constant")]
    )
    s = re.sub(
        r"^(use serde|#\[serde|//!|use antecedent_core::execution).*",
        "",
        s,
        flags=re.MULTILINE,
    )
    s = s.replace(", Serialize, Deserialize", "").replace(", Serialize", "")
    (dest / "events_body.rs").write_text(s)
if family == "predict":
    extra.extend(
        ["--extern", "antecedent_stats=target/release/libantecedent_stats.rlib"]
    )
    s = read("crates/antecedent-validate/src/predictive_assessment/score.rs")
    body = s[s.index("pub fn brier_categorical") : s.index("fn outcome_mismatch")]
    start = s.index(
        "ScoreKind::Crps => {",
        s.index("(ForecastLaw::EmpiricalSample { draws }, Outcome::Real(y))"),
    )
    body += "fn empirical(draws:&Vec<f64>, y:&f64, form: EnsembleCrpsForm)->Result<f64,()> {"
    body += s[s.index("{", start) + 1 : s.index("\n            }", start)] + "}"
    (dest / "predict_body.rs").write_text(body)
if family == "latent":
    extra.extend(
        ["--extern", "antecedent_stats=target/release/libantecedent_stats.rlib"]
    )
    s = read("crates/antecedent-stats/src/measurement_error/latent_class.rs")
    (dest / "latent_body.rs").write_text(s[s.index("use antecedent_core") :])
if family == "ode":
    s = read("crates/antecedent-model/src/continuous_cyclic.rs")
    body = (
        s[s.index("pub struct TimedClamp") : s.index("impl OdeSystem")]
        + s[s.index("fn validate_policy") : s.index("/// Admission bytes")]
    )
    (dest / "ode_body.rs").write_text(
        re.sub(r"^#\[serde.*", "", body, flags=re.MULTILINE).replace(
            ", Serialize, Deserialize", ""
        )
    )
if family == "history":
    s = read("crates/antecedent-estimate/src/history_match.rs")
    body = s[
        s.index("pub fn abadie_imbens_standard_error") : s.index(
            "/// Within-arm conditional"
        )
    ]
    body += s[s.index("struct Row {") : s.index("struct MatchedHistories")]
    body += s[s.index("struct Pair {") : s.index("#[cfg(test)]")]
    (dest / "history_body.rs").write_text(body)
if family == "sampler":
    extra.extend(
        ["--extern", "antecedent_kernels=target/release/libantecedent_kernels.rlib"]
    )
    base = "crates/antecedent-prob/src/"
    for name in [
        "gradient_hmc.rs",
        "gradient_hmc/diagnostics.rs",
        "sampler_admission.rs",
    ]:
        (dest / name).parent.mkdir(exist_ok=True)
        (dest / name).write_text(read(base + name))
    s = read(base + "metropolis.rs")
    s = (
        s[s.index("/// Retained samples and actual") : s.index("impl MetropolisError")]
        + s[
            s.index(
                "impl From<antecedent_core::execution::MapExecutionError"
            ) : s.index("/// Sample an explicit")
        ]
        + s[s.index("pub(crate) fn admit_draws") : s.index("fn sample_from_starts")]
    )
    s = re.sub(
        r"^    #\[error.*", "", s.replace("Debug, Error", "Debug"), flags=re.MULTILINE
    )
    (dest / "metropolis.rs").write_text("use antecedent_core::ExecutionContext;\n" + s)
main = dest / (family + ".rs")
main.write_bytes((here / ("frontier_" + family + ".rs")).read_bytes())
subprocess.run(
    [
        "rustc",
        "--edition",
        "2024",
        "-O",
        "-C",
        "lto=thin",
        "-Adead_code",
        "-Aunused_imports",
        main,
        "--extern",
        f"antecedent_core={core}",
        "-L",
        "dependency=target/release/deps",
        *extra,
        "-o",
        output,
    ],
    check=True,
)
