# Volta prefill qualification

This repository carries a mail patch for the Tesla PG500-216. The target is
`iamwavecut/ninfer-all` release `2026-12-09.1`, commit
`b38f001951f94dfc252dd65b0d1f9b55705c2f54`. The donor is
`drcain1/ninfer-volta` at `ccad49ba1236aeff0fc82e5d806bde1aa9250775`.
The donor vendors the CUTLASS v4.4.2 headers at
`da5e086dab31d63815acafdac9a9c5893b1c69e2`. Original license notices are
included in the patch. The historical donor binary's local K8V4 modification
does not occur in the patch.

The [qualification report](results/README.md) records the measured performance,
numerical differences and cache behavior. The tested executable on this host is
`.work/patched-v4/apps/ninfer-serve`. Its source tree and checksums are in
[the build manifest](results/build.json) and [binary hashes](results/binaries.sha256).

## Apply and build

Run these commands from this repository in Bash. Use a new build directory for
each revision. Install CUDA Toolkit 12.9, GCC and G++ 13, CMake, Ninja, Meson,
Nasm, pkg-config, zlib and libzstd development packages. The upstream media
script verifies FFmpeg, dav1d and Mbed TLS archives by digest. Set
`CMAKE_PREFIX_PATH` when using a local development package prefix.

```bash
repo=$PWD
mkdir -p .work
git clone --branch 2026-12-09.1 https://github.com/iamwavecut/ninfer-all.git .work/baseline-src
git clone https://github.com/drcain1/ninfer-volta.git .work/donor
git -C .work/donor checkout --detach ccad49ba1236aeff0fc82e5d806bde1aa9250775
git clone --no-hardlinks .work/baseline-src .work/verified
git -C .work/verified checkout --detach b38f001951f94dfc252dd65b0d1f9b55705c2f54
git -C .work/verified am "$repo/patches/0001-volta-prefill.patch"
export MEDIA_DIR="$repo/.work/media"
export CUDA_ROOT=/usr/local/cuda-12.9
.work/baseline-src/scripts/fetch-media-sources.sh "$MEDIA_DIR"
qualification/build.sh .work/baseline-src .work/baseline
python3 qualification/build_checks.py .work/baseline-src .work/baseline
export CUTLASS_DIR="$repo/.work/donor/third_party/cutlass"
qualification/build.sh .work/verified .work/patched
python3 qualification/build_checks.py .work/verified .work/patched --tests
```

The release owns KV pages, cache eviction, FP16/FP32 state conversion, model
loading and server configuration. The patch adds dense INT8 prefill for
Q24/KV4, row-FP8 sparse prefill for Q16/KV2, two-stage GDN for 32/48 value
heads, and CUTLASS for eligible prepared FP16 projections with FP32 accumulation.
The 27B wide FP8 GDN input uses the existing row-scale epilogue for both output
planes. On 35B, the wide hyper-connection down and up projections scale BF16
each weight and activation row by a power of two before the prepared GEMM and
undoes the scaling on the FP32 output. Non-finite rows use the original BF16
operands for their dot products.
The route checks include compute capability 7.0. Inspect the width, layout,
stride and capability predicates before extending them.

## Reproduce on the PG500

The runner uses the local artifact paths in `qualification/measure.py`. Check
`results/artifacts.sha256` against the corresponding files, including the 35B
IQ4_NL external table. The dense donor pack is derived from the same dense
weights. The historical 35B donor used the neroued weight pack and an embedded
table. Its numbers in `results/donor-reference.json` are reference measurements.

The GPU window is specific to the llama-swap service in `/home/simon/llama`
on port 8082. Build both binaries and test programs first. The wrapper records
the active model and backend command, checks scheduler gauges and GPU activity,
stops the compose service, and restores the same profile with a generation
check when its child exits. Give each window a new evidence directory on the
models volume. Use Python 3, PyYAML, Docker Compose, Nsight Systems, and
`nvidia-smi` from a shell with access to that service and the device.

```bash
mkdir -p .work/runs
for mode in profile tests quality cache smoke speed; do
  python3 qualification/window.py ".work/runs/$mode" -- \
    python3 qualification/measure.py --mode "$mode" \
    --stock .work/baseline --patched .work/patched || break
done
python3 qualification/report.py speed .work/runs/speed/speed
python3 qualification/report.py quality .work/runs/quality/quality
```

Both speed arms use the bundled prompt fixture, private copies of the same
device profile, chunk 2048 (`NINFER_PREFILL_ALIGN=0`), one active sequence, CUDA Graphs, no speculation and cold
prefixes. The 35B table is RAM-resident and its speed and scoring runs keep all sparse KV positions on device. Each round switches the starting
arm. Request logs supply prefill and decode time, the SSE reader timestamps
first output, and a 100 ms sampler records peak GPU memory. The default three
rounds produce per-arm ranges and sample standard deviations. The speed gate
compares the slowest patched run with the fastest stock run at each depth.
The dense donor token digests in `qualification/donor-27b-tokens.json` come
from its own request parser and host frontend. Regenerate them using the donor
build used to package the serving binary and its loader bundle.

```bash
python3 qualification/donor_tokens.py \
  /models/ninfer-all/bench-runs/ninfer-volta-20261208/build \
  /models/engine/drcain1-ninfer-volta/runtime/ccad49b-no-k8v4 \
  /models/engine/drcain1-ninfer-volta/artifacts/qwen3_8_27b_nvfp4.volta.ninfer \
  --ids qualification/donor-27b-ids.json.gz
```

For a matched donor comparison report the candidate/donor mean ratio and
check it against 0.90. Record unmatched inputs explicitly.

The retained final GPU window is `.work/runs/dense-v2`. Its
`candidate-v4` subdirectory contains the timed requests, scoring reports and
sampled logits, cache telemetry, smoke responses and final Nsight traces.
The original stock traces are under `.work/runs/profile-2` (27B) and
`.work/runs/profile35-v1` (35B).

The profiling mode traces one 8192-token prefill with one generated token.
Inspect the CUDA kernel summary and request log alongside end-to-end time.
To trace only an updated candidate, add `--arms patched` to the profiling command.
To select one numerical suite, use `--mode tests --ops hyper_connection`.
Scoring compares public vocabulary logits before the upstream scoring reduction
at four positions, plus perplexity over matched disjoint windows of 8192 tokens.
The scoring tap links only into the measurement executable. The cache runs
request automatic host cache with a 4096 MiB reserve, record observed occupancy
and transfers, and replay a branch after disjoint prompts displace it.
Archived smoke profiles preserve their own KV, speculation and table settings.

## Refresh against a later release

Start from its exact upstream commit, read the current attention and GDN
contracts, then apply the patch with `git am -3`. Resolve layout or dispatch
changes in the checkout and rerun the operation tests, model scores, cache
cases, traces and paired cold measurements. Record the new source and donor
SHAs, artifact digests, table placement and hardware state. After committing
the refreshed source change, regenerate the mail patch and build it in another
clean clone before recording results.

```bash
git -C .work/verified format-patch -1 --stdout --full-index --base="$new_base" \
  > patches/0001-volta-prefill.patch
```
