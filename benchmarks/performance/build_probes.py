"""Link standalone probes against one release facade's exact Cargo dependency set."""

import json
import re
import subprocess
import sys
from pathlib import Path

src = Path("benchmarks/performance")
out = Path(sys.argv[1])
facade = Path(sys.argv[2])
deps = facade.parent
fp = deps.parent / ".fingerprint"
libraries = {"antecedent": facade}
metadata = fp / facade.stem[3:] / "lib-antecedent.json"
for _, name, _, fingerprint in json.loads(metadata.read_text())["deps"]:
    if not name.startswith("antecedent_") and name not in (
        "serde_json",
        "serde",
        "blake3",
    ):
        continue
    for f in (
        fp.glob(name.replace("_", "-") + "-*/lib-" + name)
        if name.startswith("antecedent_")
        else fp.glob(name + "-*/lib-" + name)
    ):
        if f.read_text().strip() == fingerprint.to_bytes(8, "little").hex():
            libraries[name] = deps / (
                "lib" + name + "-" + f.parent.name.rsplit("-", 1)[1] + ".rlib"
            )
            break
out.mkdir(exist_ok=True, parents=True)
for path in sys.argv[3:]:
    source = src / (path + ".rs")
    names = sorted(
        set(
            re.findall(
                r"\b(antecedent(?:_\w+)?|serde_json|blake3|serde)::", source.read_text()
            )
        )
    )
    cmd = [
        "rustc",
        "--edition=2024",
        "-O",
        "-Clto=thin",
        "-Ccodegen-units=1",
        "-L",
        "dependency=" + str(deps),
    ]
    for name in names:
        cmd += ["--extern", f"{name}={libraries[name]}"]
    cmd += [str(source), "-o", str(out / source.stem)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
