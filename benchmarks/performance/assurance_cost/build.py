"""Build bounded probes from one checkout or revision, using local release dependencies."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
case, rev, out = sys.argv[1:]


def source(p):
    return (
        p.read_text()
        if rev == "-"
        else subprocess.check_output(["git", "show", f"{rev}:{p}"], text=True)
    )


with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    deps = Path("target/release/deps")
    args = [
        "rustc",
        "--edition=2024",
        "-O",
        "-Clto=thin",
        "-L",
        f"dependency={deps}",
        "-o",
        out,
    ]
    for name in ("core", "kernels") if case == "exact" else ():
        args += [
            "--extern",
            f"antecedent_{name}=target/release/libantecedent_{name}.rlib",
        ]
    probe = (here / f"{case}.rs").read_text()
    if case == "exact":
        base = Path("crates/antecedent-expr/src")
        shutil.copytree(base, root, dirs_exist_ok=True)
        for f in [
            "exact.rs",
            "provider.rs",
            "exact/transport.rs",
            "exact_plan.rs",
            "exact_engine.rs",
        ]:
            (root / f).write_text(source(base / f))
        with (root / "exact.rs").open("a") as h:
            h.write("\n" + probe)
        with (root / "lib.rs").open("a") as h:
            h.write("\nfn main(){exact::probe();}\n")
        args += [
            "--extern",
            "rustc_hash="
            + str(
                max(deps.glob("librustc_hash-*.rlib"), key=lambda p: p.stat().st_mtime)
            ),
        ]
    elif case == "model":
        base = Path("crates/antecedent-model/src")
        (root / "batch.rs").write_text(source(base / "batch.rs"))
        plan = source(base / "compile.rs")
        m = source(base / "mechanism.rs")

        def section(a, b):
            start = m.index(a)
            return m[start : m.index(b, start)]

        body = (
            section("pub fn evaluate_column(", "        MechanismSlot::LinearBasis")
            + "MechanismSlot::Dynamic{..} => unreachable!(),}}\n"
        )
        body += section(
            "pub(crate) fn evaluate_linear_with_noise", "/// Gaussian log-density"
        )
        body += (
            section("pub fn infer_noise_column_rng(", "        MechanismSlot::Constant")
            + "_ => unreachable!(),}}\n"
        )
        body += section("pub fn evaluate_batch_topo", "#[cfg(test)]")
        plan = plan[
            plan.index("pub struct ParentGatherPlan") : plan.index(
                "/// Layout of sampled outputs"
            )
        ]
        (root / "lib.rs").write_text(
            probe.replace('include!("plan.rs");', plan).replace(
                'include!("body.rs");', body
            )
        )
        args += ["-Adead_code", "-Aunused_variables"]
    elif case == "refit":
        base = Path("crates/antecedent-model/src/registry/fit")
        f = source(base / "linear.rs")
        m = source(base / "mod.rs")
        assembly = f[
            f.index("    let n = y.len();") : f.index("    let (coefficients, rss)")
        ]
        body = f[f.index("pub(super) fn fit_linear_gaussian_weighted") :]
        body += m[m.index("pub(super) fn sigma_floor") : m.index("/// Whether raw")]
        (root / "lib.rs").write_text(
            probe.replace(
                'include!("body.rs");', body.replace("pub(super) ", "")
            ).replace('include!("assembly.rs");', assembly)
        )
        args += ["--extern", "antecedent_stats=target/release/libantecedent_stats.rlib"]
    subprocess.run([*args, root / "lib.rs"], check=True)
