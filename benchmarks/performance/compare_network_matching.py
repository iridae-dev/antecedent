"""Compare two revisions using the same release dependencies and probe sources."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIB = ROOT / "target/release"
PROBES = {
    "network_law": ("interference.rs", "interference/exact.rs"),
    "neighbor_search": ("matching.rs", "matching_boxtree.rs"),
    "response_grid": ("response.rs", "weight_validation.rs"),
}


def compile_probe(directory, revision, probe, files):
    for name in files:
        dest = directory / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(subprocess.check_output(
            ["git", "show", f"{revision}:crates/antecedent-stats/src/{name}"], cwd=ROOT
        ))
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
    before, after = sys.argv[1:3]
    for probe in sys.argv[3:] or PROBES:
        with tempfile.TemporaryDirectory() as tmp:
            binaries = [
                compile_probe(Path(tmp) / str(i), rev, probe, PROBES[probe])
                for i, rev in enumerate((before, after))
            ]
            pairs = 21 if probe == "response_grid" else 7
            subprocess.run([sys.executable, HERE / "pair_resampling.py",
                            *binaries, "", str(pairs)], check=True)


if __name__ == "__main__":
    main()
