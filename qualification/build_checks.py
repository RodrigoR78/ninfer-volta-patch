#!/usr/bin/env python3
"""Build standalone operation tests and the 2,048-token scoring executable for one arm."""
import argparse
import json
from pathlib import Path
import shlex
import shutil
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
if (src / "tests/ops/linear/test_volta_nvfp4_qpn.cpp").is_file():
    tests += ["ninfer_linear_volta_nvfp4_qpn_test", "ninfer_linear_swiglu_nvfp4_test"]
if (src / "src/ops/linear/sm70/sm70_narrow_rows.cu").is_file():
    tests += ["ninfer_linear_q4_a16_test", "ninfer_linear_q8_a16_test", "ninfer_linear_bf16_a16_test",
              "ninfer_linear_topk_test", "ninfer_linear_dynamic_grouped_conv_add_test"]
if (src / "tests/ops/linear/test_volta_fp8_qpn.cpp").is_file():
    tests += ["ninfer_linear_volta_fp8_qpn_test", "ninfer_linear_fp8_a16_test"]
if (src / "src/ops/linear/sm70/sm70_q8_rows.cuh").is_file():
    tests.append("ninfer_context_kv_materialize_test")
if (src / "src/ops/linear/sm70/sm70_q8_swiglu.cu").is_file():
    tests += ["ninfer_attn_input_proj_test", "ninfer_linear_swiglu_q8_a16_test"]
if (src / "src/ops/softmax_attention/sliding_window/sm70_causal.cuh").is_file():
    tests.append("ninfer_sliding_window_attention_test")
targets = tests if args.tests else []
bundle_libs = []
archives = []
if targets:
    commands = sp.check_output(["ninja", "-C", build, "-t", "commands", "ninfer_tests"], text=True)
    bundle = shlex.split(commands.splitlines()[-1].split(" && ")[1])
    bundle_libs = bundle[bundle.index("-o")+2:]
    # Object-only test targets omit the upstream bundle's private helper libraries.
    # Let Ninja refresh those too when rebuilding an existing qualification directory.
    archives = list(dict.fromkeys(lib for lib in bundle_libs
                                  if lib.endswith(".a") and not Path(lib).is_absolute()))
sp.run(["ninja", "-C", build, "-j6", "ninfer-perplexity", *targets, *archives], check=True)
lines = sp.check_output(["ninja", "-C", build, "-t", "commands", "ninfer-perplexity"], text=True)
link = shlex.split(lines.splitlines()[-1].split(" && ")[1])
link = [s for s in link if not s.startswith("-Wl,--dependency-file")]
compiler = link[0]
libs = link[link.index("-o")+2:]
cache = (build / "CMakeCache.txt").read_text().splitlines()
nvcc = Path(next(v.split("=",1)[1] for v in cache if v.startswith("CMAKE_CUDA_COMPILER:")))
with tempfile.TemporaryDirectory(dir=build) as temp:
    tmp = Path(temp)
    # Recompile only the measurement entry points. The release libraries and server stay intact.
    overlay = here / "scoring.patch"
    names = [line[6:] for line in overlay.read_text().splitlines() if line.startswith("+++ b/")]
    for name in names:
        (tmp/name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src/name, tmp/name)
    sp.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", overlay], cwd=tmp, check=True)
    overrides = []
    for name in names:
        command, = [shlex.split(line) for line in lines.splitlines()
                    if line.endswith(" -c " + str(src/name))]
        original = command[command.index("-o")+1]
        replacement = tmp / (Path(name).stem + ".o")
        command[command.index("-o")+1] = str(replacement)
        command[command.index("-MF")+1] = str(replacement) + ".d"
        command[-1:] = [str(tmp/name), "-iquote", str((src/name).parent), "-iquote", str(here)]
        sp.run(command, cwd=build, check=True)
        if original in link:
            link[link.index(original)] = str(replacement)
        else:
            overrides.append(str(replacement))
    obj = tmp / "capture.o"
    sp.run([compiler, "-O2","-std=c++20","-I"+str(src/"src"),"-I"+str(nvcc.parents[1]/"include"),
            "-c", here/"capture_logits.cpp","-o",obj],check=True)
    op = next((build/"src/ops").rglob("wrapper/target_logprobs.cpp.o"))
    symbols = sp.check_output(["nm","--defined-only",op],text=True).splitlines()
    sym, = [line.split()[-1] for line in symbols if " T " in line and "target_logprobs" in line]
    sp.run(["objcopy","--redefine-sym","scoring_op=__real_"+sym,
            "--redefine-sym","capture_op=__wrap_"+sym,obj],check=True)
    link[link.index("-o")+1] = str(out/"score")
    sp.run([*link[:1],*overrides,str(obj),"-Wl,--wrap="+sym,*link[1:]],cwd=build,check=True)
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
        sp.run([compiler,main,*objects,"-o",out/target,*bundle_libs],cwd=build,check=True)
if args.tests:
    (out/"operation-tests.json").write_text(json.dumps(tests, indent=2) + "\n")
