#!/usr/bin/env python3
"""Relink a separate qualification server with fixed-prefix DFlash2 probes."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("build", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--incremental", action="store_true", help="capture teacher-forced ordinary decode logits")
p.add_argument("--objects", type=Path, nargs="*", default=[], help="built candidate objects overriding the matching release archives")
args = p.parse_args()
build = args.build.resolve()
output = args.output.resolve()
output.parent.mkdir(parents=True, exist_ok=True)
source = Path(__file__).with_name("incremental_sample.cpp" if args.incremental else "dflash_probe.cpp").resolve()
obj = output.with_suffix(".o")
commands = json.loads((build / "compile_commands.json").read_text())
entry = next(c for c in commands if c["file"].endswith("/qwen4_exp/dflash2.cpp"))
cc = shlex.split(entry["command"])
cc[cc.index("-o") + 1] = str(obj)
cc[cc.index("-c") + 1] = str(source)
subprocess.run(cc, cwd=build, check=True)
cmds = subprocess.check_output(["ninja", "-C", build, "-t", "commands", "ninfer-serve"], text=True)
link = next(shlex.split(step) for step in cmds.splitlines()[-1].split(" && ") if " -o " in step)
link = [arg for arg in link if not arg.startswith("-Wl,--dependency-file")]
link[link.index("-o") + 1] = str(output)
symbols = [line.split('"')[1] for line in source.read_text().splitlines() if line.startswith("#define ")]
link[1:1] = [str(obj), *(str(p.resolve()) for p in args.objects), *["-Wl,--wrap=" + s for s in symbols]]
subprocess.run(link, cwd=build, check=True)
