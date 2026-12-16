"""Run network, matching and response probes on the current checkout."""
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIB = ROOT / "target/release"
PROBES = {
    "network_law": ("interference.rs", "interference/exact.rs"),
    "neighbor_search": ("matching.rs", "matching_boxtree.rs"),
    "response_grid": ("response.rs", "weight_validation.rs"),
}


def compile_probe(directory, probe, files):
    for name in files:
        dest = directory / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / "crates/antecedent-stats/src" / name).read_bytes())
    source = directory / f"{probe}.rs"
    source.write_bytes((HERE / source.name).read_bytes())
    exe = directory / probe
    args = ["rustc", "--edition", "2024", "-O", "-C", "lto=thin", "-Adead_code",
            str(source), "-L", f"dependency={LIB / 'deps'}", "-o", str(exe)]
    for name in ("stats", "core", "kernels"):
        args.extend(["--extern", f"antecedent_{name}={LIB}/libantecedent_{name}.rlib"])
    subprocess.run(args, check=True, cwd=ROOT)
    return exe


def main():
    for probe in sys.argv[1:] or PROBES:
        with tempfile.TemporaryDirectory() as tmp:
            binary = compile_probe(Path(tmp), probe, PROBES[probe])
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
