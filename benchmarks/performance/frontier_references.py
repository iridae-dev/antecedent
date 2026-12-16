"""Measure reference workloads including setup and assertions against existing release libraries."""

import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

CASES = [
    ("identify", "path_specific_enumeration", 1),
    ("estimate", "admg_conditional_transport_scm", 1),
    ("estimate", "temporal_conditional_effect_reference", 100),
    ("stats", "longitudinal_regime_reference", 50),
    ("counterfactual", "temporal_fixed_population_reference", 10),
    ("design", "preference_set_learning", 1),
    ("attribution", "anomaly_arrow_reference", 20),
]


def measure(root, package, case, count):
    base = Path("crates", "antecedent-" + package, "tests").resolve()
    src = (base / (case + ".rs")).read_text()
    tests = re.findall(
        r"^#\[test\]\s+(?:#\[allow\([^]]+\)\]\s+)?fn (\w+)\(\) \{", src, re.MULTILINE
    )
    assert tests and len(tests) == src.count("#[test]")
    src = src.replace("#[test]", "")
    src = re.sub(
        r'(include_str!\(\s*"|#\[path = ")', lambda m: m[1] + str(base) + "/", src
    )
    calls = "\n".join(f"{test}();" for test in tests)
    src += """
fn main() {
    for _ in 0..3 {
        let start = std::time::Instant::now();
        for _ in 0..COUNT {
            CALLS
        }
        println!("BENCH {}", start.elapsed().as_nanos());
    }
}
""".replace("COUNT", str(count)).replace("CALLS", calls)
    path = root / (case + ".rs")
    path.write_text(src)
    deps = Path("target/release/deps")
    stamp = max(p.stat().st_mtime for p in deps.glob("libantecedent-*.rlib"))
    libs = {}
    for p in deps.glob("libantecedent_*-*.rlib"):
        name = p.name.split("-")[0][3:]
        if name not in libs or abs(p.stat().st_mtime - stamp) < abs(
            libs[name].stat().st_mtime - stamp
        ):
            libs[name] = p
    cmd = [
        "rustc",
        "--edition",
        "2024",
        "-O",
        "-C",
        "lto=thin",
        "-L",
        "dependency=" + str(deps),
        path,
    ]
    for name, lib in libs.items():
        cmd.extend(["--extern", f"{name}={lib}"])
    if "serde_json" in src:
        for lib in sorted(deps.glob("libserde_json-*.rlib")):
            check = [*cmd, "--extern", f"serde_json={lib}"]
            if (
                subprocess.run(
                    [*check, "--emit", "metadata", "-o", root / "metadata"],
                    capture_output=True,
                    check=False,
                ).returncode
                == 0
            ):
                cmd = check
                break
    exe = root / case
    subprocess.run([*cmd, "-o", exe], check=True)
    times = [
        int(line[6:])
        for line in subprocess.check_output([exe], text=True).splitlines()
        if line.startswith("BENCH ")
    ]
    assert len(times) == 3
    print(
        f"| {case} | {len(tests)} | {count} | {statistics.median(times) / count / 1000:.2f} |",
        flush=True,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        for args in CASES:
            if len(sys.argv) == 1 or args[0] in sys.argv[1:]:
                measure(Path(work), *args)
