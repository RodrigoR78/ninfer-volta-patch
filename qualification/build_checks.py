#!/usr/bin/env python3
"""Link the upstream qualification tests individually and add a read-only logit tap to perplexity."""
import argparse
from pathlib import Path
import shlex
import subprocess as sp
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("build", type=Path)
parser.add_argument("--tests", action="store_true")
args = parser.parse_args()
src, build = args.source.resolve(), args.build.resolve()
here = Path(__file__).resolve().parent
out = build / "qualification"
out.mkdir(exist_ok=True)
tests = ["ninfer_gated_delta_net_two_stage_test", "ninfer_sparse_attention_test",
         "ninfer_softmax_attention_test", "ninfer_linear_nvfp4_a16_test",
         "ninfer_gdn_input_proj_test", "ninfer_gdn_input_proj_conv_snapshot_test",
         "ninfer_hyper_connection_test"]
targets = tests if args.tests else []
sp.run(["ninja", "-C", build, "-j6", "ninfer-perplexity", *targets], check=True)
lines = sp.check_output(["ninja", "-C", build, "-t", "commands", "ninfer-perplexity"], text=True)
link = shlex.split(lines.splitlines()[-1].split(" && ")[1])
link = [s for s in link if not s.startswith("-Wl,--dependency-file")]
compiler = link[0]
libs = link[link.index("-o")+2:]
cache = (build / "CMakeCache.txt").read_text().splitlines()
nvcc = Path(next(v.split("=",1)[1] for v in cache if v.startswith("CMAKE_CUDA_COMPILER:")))
with tempfile.TemporaryDirectory(dir=build) as temp:
    tmp = Path(temp)
    obj = tmp / "capture.o"
    sp.run([compiler, "-O2","-std=c++20","-I"+str(src/"src"),"-I"+str(nvcc.parents[1]/"include"),
            "-c", here/"capture_logits.cpp","-o",obj],check=True)
    op = next((build/"src/ops").rglob("wrapper/target_logprobs.cpp.o"))
    symbols = sp.check_output(["nm","--defined-only",op],text=True).splitlines()
    sym, = [line.split()[-1] for line in symbols if " T " in line and "target_logprobs" in line]
    sp.run(["objcopy","--redefine-sym","scoring_op=__real_"+sym,
            "--redefine-sym","capture_op=__wrap_"+sym,obj],check=True)
    link[link.index("-o")+1] = str(out/"score")
    sp.run([*link[:1],str(obj),"-Wl,--wrap="+sym,*link[1:]],cwd=build,check=True)
    # Use upstream's compiled objects with their original options and private test helpers.
    # The bundle normally links all unrelated tests. Each entry here runs in a separate process.
    for target in targets:
        objects = sorted((build/"tests/CMakeFiles"/(target+".dir")).rglob("*.o"))
        fn = "ninfer_bundle_entry_"+target
        symbols = sp.check_output(["nm","-C","--defined-only",*objects],text=True)
        takes_args = f"{fn}(int, char**)" in symbols
        if not takes_args and f"{fn}()" not in symbols:
            raise RuntimeError(f"Missing {target} entry")
        params = 'int, char**' if takes_args else ''
        call = 'argc, argv' if takes_args else ''
        main = tmp/"main.cpp"
        main.write_text(f'int {fn}({params});\nint main(int argc,char**argv){{return {fn}({call});}}\n')
        all_commands = sp.check_output(["ninja","-C",build,"-t","commands","ninfer_tests"],text=True)
        bundle = shlex.split(all_commands.splitlines()[-1].split(" && ")[1])
        bundle_libs = bundle[bundle.index("-o")+2:]
        needed = [lib for lib in bundle_libs if lib.endswith(".a") and not Path(lib).is_absolute() and not (build/lib).exists()]
        if needed:
            sp.run(["ninja","-C",build,"-j6",*dict.fromkeys(needed)],check=True)
        sp.run([compiler,main,*objects,"-o",out/target,*bundle_libs],cwd=build,check=True)
