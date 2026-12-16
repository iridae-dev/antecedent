"""Run from the repo root with compatible release dependencies already built."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
KERNELS = "crates/antecedent-kernels/src"
ADAPTIVE = "crates/antecedent-stats/src/adaptive_inference"


def source(rev, path):
    return subprocess.check_output(["git", "show", f"{rev}:{path}"], text=True)


def build(root, rev, probe, deps, test=False):
    root.mkdir(exist_ok=True)
    main = root / f"{probe}.rs"
    main.write_bytes((HERE / main.name).read_bytes())
    if probe == "smoothing":
        text = source(rev, "crates/antecedent-validate/src/sensitivity_smoother.rs")
        body = text[text.index("/// Nadaraya"):text.index("/// Row-major")]
        if test:
            body += text[text.index("#[cfg(test)]"):]
        (root / "body.rs").write_text(body)
    elif probe == "monitoring":
        (root / "special.rs").write_text(source(rev, f"{KERNELS}/special.rs"))
        (root / "group_sequential.rs").write_text(source(rev, f"{ADAPTIVE}/group_sequential.rs"))
        text = source(rev, f"{ADAPTIVE}/mod.rs")
        panels = ""
        for marker in ["pub(crate) const PANEL_NODES", "pub(crate) fn composite_rule"]:
            start = text.index(marker)
            panels += text[start:text.index("\n}", start) + 2] + "\n"
        (root / "panels.rs").write_text(panels.replace("crate::special::", "antecedent_stats::special::"))
    else:
        for name in ("gram", "numeric", "parcorr"):
            (root / f"{name}.rs").write_text(source(rev, f"{KERNELS}/{name}.rs"))
    exe = root / (probe + ("_test" if test else ""))
    args = ["rustc", "-Adead_code", "--edition", "2024", "-O", "-C", "lto=thin", main]
    for dep in deps:
        args.extend(["--extern", f"antecedent_{dep}=target/release/libantecedent_{dep}.rlib"])
    if test:
        args.append("--test")
    subprocess.run([*args, "-L", "dependency=target/release/deps", "-o", exe], check=True)
    return exe


if __name__ == "__main__":
    before, after = sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp:
        for probe, deps in [
            ("partial_queries", ["kernels", "core"]),
            ("monitoring", ["stats"]),
            ("smoothing", ["core", "stats"]),
        ]:
            old = build(Path(tmp) / "before", before, probe, deps)
            new = build(Path(tmp) / "after", after, probe, deps)
            subprocess.run([sys.executable, HERE / "pair_resampling.py", old, new, "", "7"], check=True)
            tests = build(Path(tmp) / "after", after, probe, deps, test=True)
            subprocess.run([tests], check=True)
