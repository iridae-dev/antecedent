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
    fixture = ""
    if kind in ("discovery", "declarations"):
        names += ["antecedent", "antecedent_data"]
    elif kind == "lifecycle":
        names += ["antecedent", "antecedent_data", "antecedent_graph", "serde_json"]
    elif kind == "prepared":
        names += ["antecedent", "antecedent_data", "antecedent_graph"]
        data = read("crates/antecedent/tests/common/fixtures.rs")
        start = data.index("pub fn confounded_scm(")
        fixture = data[start : data.index("\n}", start) + 2]
    elif kind in ("forecast", "gaussian"):
        names += [
            "antecedent_graph",
            "antecedent_stats",
            "antecedent_data",
            "thiserror",
        ]
        model = "crates/antecedent-model/src/"
        for name in (
            "error",
            "aggregate",
            "reconcile",
            "statespace/budget",
            "statespace/dense",
            "compose/gaussian_linear",
        ):
            src = read(model + name + ".rs")
            if name == "compose/gaussian_linear":
                src = src.split("#[cfg(test)]\nmod tests")[0]
            dst = root / (name.removeprefix("statespace/") + ".rs")
            dst.parent.mkdir(exist_ok=True)
            dst.write_text(src)
        src = read(model + "statespace/forecast.rs")
        fixture = src[
            src.index("const TAG_RUN") : src.index("\n", src.index("const TAG_LAYOUT"))
        ]
        fixture += (
            "\nimpl PredictiveLaw {"
            + src[
                src.index("    pub fn dim(") : src.index(
                    "    /// The names of the functionals"
                )
            ]
        )
        fixture += src[src.index("    pub fn draws(") : src.index("/// Terms `(period")]
        rec = read(model + "reconcile.rs")
        begin = rec.index("    fn declaration(seed:")
        fixture += rec[begin : rec.index("    fn base_law(", begin)]
    elif kind == "ar":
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
    (root / "main.rs").write_text((here / f"{kind}.rs").read_text() + fixture)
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
