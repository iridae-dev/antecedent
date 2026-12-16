"""Build the current stats backend with a bounded in-module benchmark."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
rev, out, *options = sys.argv[1:]
if options not in ([], ["--qr"]):
    raise SystemExit("usage: build.py REV OUT [--qr]")
base = Path("crates/antecedent-stats")
deps = Path("target/release/deps")
os.environ["CARGO_MANIFEST_DIR"] = str(base.resolve())
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    shutil.copytree(base / "src", root, dirs_exist_ok=True)
    file = root / "faer_backend.rs"
    if rev != "-":
        file.write_bytes(
            subprocess.check_output(
                ["git", "show", f"{rev}:{base}/src/faer_backend.rs"]
            )
        )
        resampling = Path("src/faer_backend/resampling.rs")
        (root / "faer_backend/resampling.rs").write_bytes(
            subprocess.check_output(["git", "show", f"{rev}:{base}/{resampling}"])
        )
    if options:
        with file.open("a") as h:
            h.write("\n" + (here.parent / "qr_factor/probe.rs").read_text())
    else:
        source = file.read_text()
        a = source.index(
            "                let rss =",
            source.index("pub fn least_squares_coefficients_and_rss("),
        )
        rss = source[a : source.index("                check_residual_rss", a)]
        with file.open("a") as h:
            h.write("\n" + (here / "probe.rs").read_text())
            h.write(
                "\nfn probe_rss(x_colmajor:&[f64],nrows:usize,ncols:usize,y:&[f64],coefficients:&[f64])->f64{"
                + rss
                + "rss}\n"
            )
    # Use the same refit harness on both sides, linked to the backend under test.
    fit = Path("crates/antecedent-model/src/registry/fit")
    linear = (fit / "linear.rs").read_text()
    helpers = (fit / "mod.rs").read_text()
    assembly = linear[
        linear.index("    let n = y.len();") : linear.index(
            "    let (coefficients, rss)"
        )
    ]
    body = linear[linear.index("pub(super) fn fit_linear_gaussian_weighted") :]
    body += helpers[
        helpers.index("pub(super) fn sigma_floor") : helpers.index("/// Whether raw")
    ]
    harness = (here.parent / "assurance_cost/refit.rs").read_text()
    (root / "bounded_refit.rs").write_text(
        harness.replace('include!("body.rs");', body.replace("pub(super) ", ""))
        .replace('include!("assembly.rs");', assembly)
        .replace("use antecedent_stats::", "use crate::")
        .replace("fn main()", "pub(crate) fn run()")
    )
    with (root / "lib.rs").open("a") as h:
        h.write("""
mod bounded_refit;
fn main() {
    if std::env::args().nth(1).as_deref() == Some("bootstrap-") {
        bounded_refit::run();
    } else {
        faer_backend::probe();
    }
}
""")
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
    for name in ["antecedent_core", "antecedent_kernels", "faer", "thiserror"]:
        lib = deps.parent / f"lib{name}.rlib"
        if not lib.exists():
            lib = max(deps.glob(f"lib{name}-*.rlib"), key=lambda p: p.stat().st_mtime)
        args += ["--extern", f"{name}={lib}"]
    subprocess.run([*args, root / "lib.rs"], check=True)
