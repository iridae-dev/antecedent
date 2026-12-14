"""Instrument workspace inputs just before Clang links a Cargo test executable."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from shadow_split import instrument_archive, llvm_tools, split_module


def linker_arguments(arguments):
    for arg in arguments:
        if arg.startswith("@"):
            yield from linker_arguments(shlex.split(Path(arg[1:]).read_text()))
        else:
            yield arg


def instrument_library(archive, cache, tools, plugin):
    import fcntl

    crate_id = archive.stem.removeprefix("lib")
    modules = sorted(path for path in archive.parent.glob(f"{crate_id}*.ll")
                     if path.stem == crate_id or path.name.startswith(f"{crate_id}."))
    if not modules:
        return archive
    target = cache / archive.name
    manifest = target.with_suffix(".json")
    with target.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not manifest.is_file():
            try:
                result = instrument_archive(archive, modules, target, tools, plugin, crate_id)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                target.unlink(missing_ok=True)
                result = {crate_id: {"error": str(error)}}
            manifest.write_text(json.dumps(result))
    return target if target.is_file() else archive


def instrument_test(arguments, cache, tools, plugin):
    output = Path(arguments[arguments.index("-o") + 1])
    ir = output.with_name(f"{output.name}.ll")
    # With one test codegen unit rustc still supplies auxiliary runtime objects.
    objects = [Path(arg) for arg in arguments if arg.endswith("-cgu.0.rcgu.o")
               and Path(arg).name.startswith(f"{output.name}.")]
    if ir.is_file() and len(objects) == 1:
        source = objects[0]
        updated = cache / source.name
        try:
            result = split_module(ir, updated, tools, plugin)
            if updated.is_file():
                arguments = [str(updated) if arg == str(source) else arg for arg in arguments]
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            result = {"error": str(error)}
    else:
        result = {"error": f"expected one LLVM IR codegen unit and one object for {output.name}"}
    manifest = cache / f"test-{output.name}.json"
    manifest.write_text(json.dumps({output.name: result}))
    return arguments


def main():
    clang = os.environ["ANTECEDENT_NUMERIC_SHADOW_CLANG"]
    plugin = Path(os.environ["ANTECEDENT_NUMERIC_SHADOW_PLUGIN"])
    cache = Path(os.environ["ANTECEDENT_NUMERIC_SHADOW_CACHE"])
    tools = llvm_tools(clang)
    arguments = list(linker_arguments(sys.argv[1:]))
    arguments = instrument_test(arguments, cache, tools, plugin)
    arguments = [str(instrument_library(Path(arg), cache, tools, plugin)) if arg.endswith(".rlib")
                 else arg for arg in arguments]
    # Keep the instrumented copies outside Cargo's target cache.
    response = cache / f"test-{Path(arguments[arguments.index('-o') + 1]).name}.rsp"
    response.write_text(shlex.join(arguments))
    return subprocess.call([clang, f"@{response}"])


if __name__ == "__main__":
    sys.exit(main())
