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
    for name in ("core", "kernels"):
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
    subprocess.run([*args, root / "lib.rs"], check=True)
