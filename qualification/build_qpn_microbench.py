#!/usr/bin/env python3
"""Build the isolated 27B FFN benchmark against a completed native SM70 release build."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("build", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--packed", action="store_true", help="permute weights with the patched Volta loader")
args = p.parse_args()
build = args.build.resolve()
exe = args.output.resolve()
exe.parent.mkdir(parents=True, exist_ok=True)
obj = exe.with_suffix(".o")
source = Path(__file__).resolve().with_name("qpn_microbench.cpp")
commands = json.loads((build / "compile_commands.json").read_text())
compile_args = shlex.split(next(entry["command"] for entry in commands
                                if entry["file"].endswith("/artifact/binder.cpp")))
compile_args[compile_args.index("-c") + 1] = str(source)
compile_args[compile_args.index("-o") + 1] = str(obj)
if args.packed:
    compile_args.append("-DNINFER_QUAL_QPN_PACKED")
subprocess.run(compile_args, cwd=build, check=True)
commands = subprocess.check_output(["ninja", "-C", build, "-t", "commands", "ninfer-serve"], text=True)
link_args = next(shlex.split(step) for step in commands.splitlines()[-1].split(" && ") if " -o " in step)
link_args = [arg for arg in link_args if not arg.startswith("-Wl,--dependency-file")]
main = next(i for i,arg in enumerate(link_args) if arg.endswith("main.cpp.o"))
link_args[main] = str(obj)
link_args[link_args.index("-o") + 1] = str(exe)
subprocess.run(link_args, cwd=build, check=True)
