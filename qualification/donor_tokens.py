#!/usr/bin/env python3
"""Extract donor prompt fingerprints using the donor build and its packaged runtime libraries."""
import argparse
import gzip
import hashlib
import json
import shlex
import subprocess as sp
import tempfile
from pathlib import Path

from measure import FIX

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("build", type=Path)
parser.add_argument("bundle", type=Path)
parser.add_argument("artifact", type=Path)
parser.add_argument("--ids", type=Path,help="write canonical token IDs for the four chat requests")
args = parser.parse_args()
build, bundle = args.build.resolve(), args.bundle.resolve()
probe = Path(__file__).resolve().with_suffix(".cpp")
commands = json.loads((build/"compile_commands.json").read_text())
main = next(v for v in commands if v["file"].endswith("/apps/serve/main.cpp"))
compile_main = shlex.split(main["command"])
cache = (build/"CMakeCache.txt").read_text().splitlines()
nvcc = Path(next(line.split("=",1)[1] for line in cache if line.startswith("CMAKE_CUDA_COMPILER:")))
compile_main += ["-I"+str(nvcc.parents[1]/"include")]
link = sp.check_output(["ninja","-C",build,"-t","commands","ninfer-serve"],text=True).splitlines()[-1]
link = shlex.split(link.split(" && ")[1])
bodies = []
for fixture in FIX:
    request = {**fixture["prose"],"model":"bench","max_tokens":32}
    request.pop("ignore_eos", None)
    bodies.append(request)
with tempfile.TemporaryDirectory() as where:
    tmp = Path(where)
    obj, exe = tmp/"probe.o", tmp/"probe"
    compile_main[compile_main.index("-o")+1] = str(obj)
    compile_main[compile_main.index("-c")+1] = str(probe)
    sp.run(compile_main,cwd=main["directory"],check=True)
    link[link.index("-o")-1] = str(obj)
    link[link.index("-o")+1] = str(exe)
    sp.run(link,cwd=build,check=True)
    run = [bundle/"ld-linux-x86-64.so.2","--inhibit-cache","--library-path",
           f"{bundle}/lib:/usr/lib/x86_64-linux-gnu",exe,args.artifact.resolve()]
    result = json.loads(sp.check_output(run,input=json.dumps(bodies),text=True))
rows=[]
for fixture, ids in zip(FIX,result,strict=True):
    rows.append(dict(depth=fixture["depth"],block=fixture["block"],length=len(ids),
                     sha256=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()))
if args.ids:
    args.ids.write_bytes(gzip.compress(json.dumps(result,separators=(",",":")).encode(),mtime=0))
print(json.dumps(rows,indent=2))
