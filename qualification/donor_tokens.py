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
parser.add_argument("--ids", type=Path,help="write canonical token IDs for the chat requests")
parser.add_argument("--shorter-prose-35b", action="store_true",
                    help="verify the archived 35B frontend against the two shorter prose fixtures")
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
if args.shorter_prose_35b:
    compile_main += ["-DDONOR_35B"]
    fixtures = json.loads(probe.with_name("shorter-prose-35b.json").read_text())
    bodies = [fixture["body"] for fixture in fixtures]
else:
    fixtures = FIX
    for fixture in fixtures:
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
    sp.run([arg for arg in link if not arg.startswith("-Wl,--dependency-file")],cwd=build,check=True)
    run = [bundle/"ld-linux-x86-64.so.2","--inhibit-cache","--library-path",
           f"{bundle}/lib:/usr/lib/x86_64-linux-gnu",exe,args.artifact.resolve()]
    result = json.loads(sp.check_output(run,input=json.dumps(bodies),text=True))
rows=[]
for fixture, ids in zip(fixtures,result,strict=True):
    token_hash = hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
    if args.shorter_prose_35b:
        wire = json.dumps(fixture["body"],sort_keys=True,separators=(",",":")).encode()
        if (len(ids) != fixture["prompt_tokens"] or token_hash != fixture["donor_tokens_sha256"] or
                hashlib.sha256(wire).hexdigest() != fixture["request_sha256"]):
            raise ValueError(f"Donor token fingerprint mismatch for {fixture['workload']}")
        row = {"workload":fixture["workload"],"request_sha256":fixture["request_sha256"]}
    else:
        row = {"depth":fixture["depth"],"block":fixture["block"]}
    rows.append({**row,"length":len(ids),"sha256":token_hash})
if args.ids:
    args.ids.write_bytes(gzip.compress(json.dumps(result,separators=(",",":")).encode(),mtime=0))
print(json.dumps(rows,indent=2))
