"""Compile the conformal call stages against compatible release dependencies."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
rev, out, *options = sys.argv[1:]
deps = Path("target/release/deps")


def read(path):
    if rev == "-":
        return Path(path).read_text()
    return subprocess.check_output(["git", "show", f"{rev}:{path}"], text=True)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "conformal_admission.rs").write_text(
        read("crates/antecedent-validate/src/conformal_admission.rs")
    )
    wire = read("crates/antecedent-io/src/conformal_interval_artifact.rs").replace(
        "antecedent_validate::conformal_admission", "crate::conformal_admission"
    )
    (root / "conformal_interval.rs").write_text(
        read("crates/antecedent-validate/src/conformal_interval.rs")
    )
    wire = wire.replace(
        "antecedent_validate::conformal_interval", "crate::conformal_interval"
    )
    (root / "artifact.rs").write_text(wire)
    facade = read("crates/antecedent/src/analysis/conformal_interval.rs")
    code = facade[
        facade.index("fn declared_record(") : facade.index(
            "/// Replay a decoded artifact"
        )
    ]
    declared = read("crates/antecedent/src/analysis/declared_law.rs")
    code += declared[
        declared.index("#[derive(Deserialize)]\nstruct GaussianWire") : declared.index(
            "fn summary("
        )
    ]
    (root / "main.rs").write_text(
        (here / "probe.rs").read_text()
        + code.replace(
            "antecedent_validate::conformal_interval::", "conformal_interval::"
        ).replace("antecedent_io::conformal_interval_artifact::", "artifact::")
    )
    # Stats unit tests require a test-support core. Run them separately.
    stats = read("crates/antecedent-stats/src/conformal.rs")
    (root / "conformal.rs").write_text(stats.split("#[cfg(test)]\nmod tests {")[0])
    for name in ("conformal_admission", "conformal_interval", "artifact", "main"):
        file = root / f"{name}.rs"
        file.write_text(
            file.read_text().replace(
                "antecedent_stats::conformal::", "crate::conformal::"
            )
        )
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

    if "fn fixed_split_question(" in wire:
        args.extend(["--cfg", "implicit_keys"])
    if "fn fixed_split_record(" in code:
        args.extend(["--cfg", "fixed_split"])
    for name in [
        "antecedent_core",
        "antecedent_contract",
        "antecedent_stats",
        "antecedent_validate",
        "antecedent_io",
        "antecedent_io_core",
        "serde",
        "ciborium",
        "blake3",
        "serde_json",
        "antecedent_design",
        "thiserror",
    ]:
        lib = max(deps.glob(f"lib{name}-*.rlib"), key=lambda p: p.stat().st_mtime)
        if path := os.getenv(name.upper() + "_RLIB"):
            lib = Path(path)
        args.extend(["--extern", f"{name}={lib}"])
    subprocess.run([*args, *options, root / "main.rs"], check=True)
