"""Instrument LLVM definitions discovered in each covered workspace archive."""
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile


DEFINITION = re.compile(r'^define [^\n@]*@(?:"((?:[^"\\]|\\[0-9A-Fa-f]{2})*)"|([-a-zA-Z$._0-9]+))\(', re.M)
FLOAT = re.compile(r'\b(?:double|float|half|bfloat|x86_fp80|fp128|ppc_fp128)\b')
SHADOW = re.compile(r'__nsan_|\bfpext\b[^\n]*\bfp128\b')


def llvm_tools(clang):
    """Use the LLVM tools supplied with the Clang that provides compiler-rt."""
    directory = Path(clang).parent
    version = subprocess.check_output([clang, "--version"], text=True)
    major = re.search(r"clang version (\d+)", version)
    tools = {}
    for name in ("llvm-as", "opt", "llc", "llvm-ar", "llvm-config", "clang++"):
        local = directory / name
        resolved = (str(local) if local.is_file() else
                    shutil.which(f"{name}-{major[1]}") if major else None)
        if resolved is None:
            raise ValueError(f"{name} matching {clang} is required for split NSan")
        tools[name] = resolved
    return tools



def build_preparation_pass(work, tools):
    """Build the small relocation-materialization pass against the installed LLVM."""
    plugin = work / "shadow-prepare.so"
    flags = subprocess.check_output(
        [tools["llvm-config"], "--cxxflags", "--ldflags", "--link-shared", "--libs",
         "core", "passes", "--system-libs"], text=True,
    )
    subprocess.run(
        [tools["clang++"], "-fPIC", "-shared", Path(__file__).with_name("shadow_prepare.cpp"),
         "-o", plugin, *shlex.split(flags)], check=True,
    )
    return plugin


def split_module(ir, obj, tools, plugin):
    with tempfile.TemporaryDirectory(prefix="nsan-module-", dir=obj.parent) as temp:
        work = Path(temp)
        bitcode = work / "input.bc"
        attrs = work / "attrs.csv"
        shadow_ir = work / "instrumented.ll"
        subprocess.run([tools["llvm-as"], ir, "-o", bitcode], check=True)
        source = ir.read_text()
        matches = list(DEFINITION.finditer(source))
        candidates = []
        context_only = []
        original_blocks = {}
        for match in matches:
            name = match[1] or match[2]
            end = source.index("\n}", match.end())
            block = source[match.end():end]
            original_blocks[name] = bool(SHADOW.search(block))
            if FLOAT.search(block):
                candidates.append(name)
            else:
                context_only.append(name)
        del source, matches
        if not candidates:
            return {"functions": len(context_only), "without_floating_ir": len(context_only),
                    "instrumentation_gaps": [], "with_shadow_ir": [], "without_shadow_ir": [],
                    "attempts": 0}
        failures = []
        attempts = 0

        def invoke(names, emit=False):
            nonlocal attempts
            attempts += 1
            attrs.write_text("".join(f"{name},sanitize_numerical_stability\n" for name in names))
            flags = ["-S", "-o", shadow_ir] if emit else ["-disable-output"]
            return subprocess.run(
                [tools["opt"], f"-load-pass-plugin={plugin}",
                 "-passes=forceattrs,antecedent-nsan-prepare,nsan,verify", f"-forceattrs-csv-path={attrs}",
                 bitcode, *flags], capture_output=True, text=True,
            )

        all_names = candidates + context_only
        selected = []
        first = invoke(all_names, emit=True)
        if not first.returncode:
            selected = all_names
        else:
            print(f"{ir.name}: splitting {len(all_names)} definitions "
                  f"after LLVM exited {first.returncode}", file=sys.stderr, flush=True)

            def recover(names):
                if not names:
                    return
                result = invoke(selected + names)
                if not result.returncode:
                    selected.extend(names)
                elif len(names) == 1:
                    failures.append({"function": names[0], "exit": result.returncode,
                                     "error": result.stderr[:1800]})
                    print(f"{ir.name}: LLVM rejected {names[0]} ({result.returncode})", file=sys.stderr, flush=True)
                else:
                    middle = len(names) // 2
                    recover(names[:middle])
                    recover(names[middle:])

            recover(context_only)
            recover(candidates)
            if selected:
                invoke(selected, emit=True).check_returncode()
        with_shadow = set()
        if selected:
            text = shadow_ir.read_text()
            for match in DEFINITION.finditer(text):
                name = match[1] or match[2]
                if name in original_blocks and not original_blocks[name]:
                    end = text.index("\n}", match.end())
                    if SHADOW.search(text, match.end(), end):
                        with_shadow.add(name)
            del text
            subprocess.run([tools["llc"], "-O2", "--relocation-model=pic", "-filetype=obj",
                            shadow_ir, "-o", obj], check=True)

        rejected = {entry["function"] for entry in failures}
        return {"functions": len(original_blocks), "without_floating_ir": len(context_only),
                "context_only_tagged": len(set(selected).intersection(context_only)),
                "instrumentation_gaps": failures, "attempts": attempts,
                "with_shadow_ir": sorted(set(candidates).intersection(with_shadow)),
                "without_shadow_ir": sorted(set(candidates) - with_shadow - rejected)}


def instrument_archives(root, directory, artifacts, tools, plugin):
    """Replace temporary Cargo objects and return a manifest of shadow gaps."""
    result = {}
    seen = set()
    modules_by_artifact = {}
    for entry in directory.rglob("*.ll"):
        base = entry.name.split(".", 1)[0]
        if entry.with_name(f"lib{base}.rlib").is_file():
            modules_by_artifact.setdefault(base, []).append(entry)

    for line in artifacts.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("reason") != "compiler-artifact":
            continue
        target = event["target"]
        if not Path(target["src_path"]).is_relative_to(root):
            continue
        if not set(target["kind"]).intersection({"lib", "rlib", "cdylib"}):
            continue
        name = target["name"]
        archives = [Path(path) for path in event["filenames"] if path.endswith(".rlib")]
        if not archives:
            result[name] = {"error": "Cargo target does not produce a Rust static library"}
            continue
        for archive in archives:
            base = archive.stem.removeprefix("lib")
            hashes = [key for key in modules_by_artifact
                      if key == base or (base == name and key.startswith(f"{name}-"))]
            if len(hashes) != 1:
                result[name] = {"error": f"could not select the Cargo hash for {archive.name}: {hashes}"}
                continue
            modules = sorted(modules_by_artifact[hashes[0]])
            hashed = modules[0].with_name(f"lib{hashes[0]}.rlib")
            if hashed in seen:
                continue
            seen.add(hashed)
            with tempfile.TemporaryDirectory(prefix="nsan-archive-", dir=hashed.parent) as temp:
                updated = Path(temp) / hashed.name
                result.update(instrument_archive(hashed, modules, updated, tools, plugin, name))
                if updated.is_file():
                    shutil.copyfile(updated, hashed)
                    if not os.path.samefile(archive, hashed):
                        shutil.copyfile(updated, archive)
    if not seen and not result:
        raise ValueError("Cargo emitted no workspace LLVM IR or archive diagnostics")
    return result


def instrument_archive(archive, modules, updated, tools, plugin, name):
    """Instrument a copy of an archive, with a manifest for every member."""
    result = {}
    members = subprocess.check_output([tools["llvm-ar"], "t", archive], text=True).splitlines()
    objects = [item for item in members if item.endswith(".rcgu.o")]
    with tempfile.TemporaryDirectory(prefix="objects-", dir=updated.parent) as temp:
        work = Path(temp)
        replacements = []
        mapped = set()
        for ir in modules:
            member = (objects[0] if len(objects) == 1 and len(modules) == 1
                      else ir.with_suffix(".o").name)
            if member not in objects or member in mapped:
                result[ir.stem] = {"crate": name, "error": f"unmatched object for {ir.name}"}
                continue
            mapped.add(member)
            obj = work / member
            try:
                result[ir.stem] = {"crate": name, **split_module(ir, obj, tools, plugin)}
                if obj.is_file():
                    replacements.append(obj)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                result[ir.stem] = {"crate": name, "error": str(error)}
        for member in sorted(set(objects) - mapped):
            result[member] = {"crate": name, "error": "archive member has no matched LLVM IR"}
        if replacements:
            shutil.copyfile(archive, updated)
            subprocess.run([tools["llvm-ar"], "r", updated, *replacements], check=True)
    return result
