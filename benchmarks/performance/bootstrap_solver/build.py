"""Build the current stats backend with a bounded in-module benchmark."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
rev, out = sys.argv[1:]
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
    with (root / "lib.rs").open("a") as h:
        h.write("\nfn main(){faer_backend::probe();}\n")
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
