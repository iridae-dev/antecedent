"""Compile targeted workflow probes with compatible optimized workspace dependencies."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
kind, rev, out, *options = sys.argv[1:]
deps = Path("target/release/deps")


def read(path):
    if rev == "-":
        return Path(path).read_text()
    return subprocess.check_output(["git", "show", f"{rev}:{path}"], text=True)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    names = ["antecedent_core", "antecedent_kernels"]
    if kind == "ar":
        for name in ("ar_kernel", "splitmix"):
            (root / f"{name}.rs").write_text(
                read(f"crates/antecedent-estimate/src/{name}.rs")
            )
    elif kind == "diagnostics":
        names += [
            "antecedent_data",
            "antecedent_validate",
            "serde",
            "serde_json",
            "thiserror",
        ]
        s = read("crates/antecedent-validate/src/data_diagnostics.rs").replace(
            "../../../assurance/", str(Path("assurance").resolve()) + "/"
        )
        (root / "data_diagnostics.rs").write_text(s)
    else:
        raise ValueError(kind)
    (root / "main.rs").write_text((here / f"{kind}.rs").read_text())
    args = [
        "rustc",
        "--edition=2024",
        "-O",
        "-Clto=thin",
        "-Awarnings",
        "-L",
        f"dependency={deps}",
        "-o",
        out,
    ]
    for name in names:
        lib = max(deps.glob(f"lib{name}-*.rlib"), key=lambda p: p.stat().st_mtime)
        args.extend(
            ["--extern", f"{name}=" + os.getenv(name.upper() + "_RLIB", str(lib))]
        )
    subprocess.run([*args, *options, root / "main.rs"], check=True)
