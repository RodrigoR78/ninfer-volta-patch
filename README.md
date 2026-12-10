# ninfer-volta-patch

This repository carries a Git mail patch for running `ninfer-all` on the Tesla PG500-216 (Volta, SM70). It targets `iamwavecut/ninfer-all` release `2026-12-09.1` at `b38f001951f94dfc252dd65b0d1f9b55705c2f54`. The kernel donor is `drcain1/ninfer-volta` at `ccad49ba1236aeff0fc82e5d806bde1aa9250775`. The build uses the donor's vendored CUTLASS v4.4.2 headers at `da5e086dab31d63815acafdac9a9c5893b1c69e2`. Source attributions and license notices are included in the patch. [Mail patch](patches/0001-volta-prefill.patch)

The patch adds dense INT8 prefill for Qwen3.8-27B, sparse FP8 prefill for Qwen4-35B-A3B, two-stage gated delta net kernels, and CUTLASS FP16 projections with FP32 accumulation. It also adds packed projections for narrow decode and specialized kernels for MTP and DFlash2. Eligible weight tiles are packed as the engine loads or restores them on the device. Both models use the upstream `ninfer-all` artifact format. [Native build and decode qualification](results/sm70-decode/carbon-review/README.md)

## Long-context benchmark

Each cell reports **prefill / decode** in tokens per second on one 32 GiB Tesla PG500-216. Each engine ran one cold request per model and depth with identical input token IDs, a 2,048-token prefill chunk, CUDA Graphs, one active sequence, and exactly 1,000 output tokens. Prefill uses the engine's logged compute time. Decode measures the client interval after the first streamed text through stream completion.

The speculation settings come from the production profiles. 27B uses adaptive MTP with up to three drafts and the optimized head. 35B uses adaptive DFlash2 with up to seven drafts, the full head, and context lookup with an eight-token match and up to seven drafts. The benchmark uses fresh prefixes and a 133,120-token context limit on each engine.

| Model | Prompt tokens | `ninfer-volta` | `ninfer-all` | `ninfer-volta-patch` |
|---|---:|---:|---:|---:|
| 27B | 32,768 | 836.42 / 51.66 | 292.14 / 14.12 | 780.18 / 48.33 |
| 27B | 65,536 | 741.14 / 51.32 | 264.67 / 14.21 | 688.14 / 48.52 |
| 27B | 131,072 | 603.17 / 42.72 | 224.16 / 12.31 | 560.94 / 43.55 |
| 35B | 32,768 | 3,308.36 / 125.79 | 2,159.33 / 86.85 | 2,898.51 / 107.89 |
| 35B | 65,536 | 3,115.85 / 117.86 | 2,137.04 / 82.87 | 2,841.54 / 102.85 |
| 35B | 131,072 | 2,889.66 / 113.49 | 2,098.21 / 81.82 | 2,689.04 / 101.17 |

The 27B donor uses a repack of the same weights. The 35B donor uses its archived neroued weights and embedded table. Both `ninfer-all` builds use the same 35B WaveCut artifact with an attached DFlash2 drafter and the external IQ4_NL table in RAM. [Per-request timings, prompt fingerprints, and launch flags](results/sm70-decode/long-context.json)

### Warm prompt-cache replay

Each engine primes the same prompt with an eight-token generation, then immediately repeats the prompt for 1,000 output tokens. The runner verifies that the engine recomputes at most 512 prompt tokens. **Sustained decode** is the client rate from first streamed text to completion. **Peak decode** is the highest engine rate over a complete one-second reporting interval during that request.

Each cell reports **sustained / peak decode** in tokens per second.

| Model | Prompt tokens | `ninfer-volta` | `ninfer-all` | `ninfer-volta-patch` |
|---|---:|---:|---:|---:|
| 27B | 32,768 | 52.80 / 62.00 | 14.06 / 22.00 | 52.13 / 64.00 |
| 27B | 65,536 | 46.00 / 57.00 | 13.77 / 20.00 | 46.60 / 58.00 |
| 27B | 131,072 | 43.11 / 55.00 | 12.73 / 20.00 | 44.81 / 54.00 |
| 35B | 32,768 | 121.38 / 133.00 | 91.07 / 110.00 | 103.75 / 108.00 |
| 35B | 65,536 | 117.40 / 129.00 | 60.73 / 88.00 | 104.03 / 116.00 |
| 35B | 131,072 | 114.78 / 129.00 | 60.14 / 85.00 | 105.46 / 111.00 |

At 128K on `ninfer-volta-patch`, the time to first text fell from 233.70 s cold to 0.14 s warm on 27B and from 48.77 s to 0.69 s on 35B. The warm 35B release engines recomputed the final 512 prompt tokens from their retained checkpoints. [Cache hits, first-token times, and decode samples](results/sm70-decode/long-context-warm.json)

## Apply and build

Run these commands from the root of this repository in Bash. Install Git, CUDA Toolkit 12.9, GCC and G++ 13, CMake, Ninja, Meson, Nasm, pkg-config, and the zlib and libzstd development packages first. Set `CMAKE_PREFIX_PATH` if those packages live under a local prefix.

```bash
patch_repo=$PWD
mkdir -p .work

git clone --branch 2026-12-09.1 https://github.com/iamwavecut/ninfer-all.git .work/ninfer-all
git -C .work/ninfer-all switch -c volta-sm70 b38f001951f94dfc252dd65b0d1f9b55705c2f54
git -C .work/ninfer-all am "$patch_repo/patches/0001-volta-prefill.patch"

git clone https://github.com/drcain1/ninfer-volta.git .work/ninfer-volta
git -C .work/ninfer-volta checkout --detach ccad49ba1236aeff0fc82e5d806bde1aa9250775

export CUDA_ROOT=/usr/local/cuda-12.9
export MEDIA_DIR="$patch_repo/.work/media"
export CUTLASS_DIR="$patch_repo/.work/ninfer-volta/third_party/cutlass"
.work/ninfer-all/scripts/fetch-media-sources.sh "$MEDIA_DIR"

qualification/build.sh .work/ninfer-all .work/ninfer-all-sm70
```

The build targets native SM70 with PTX disabled. The server binary is `.work/ninfer-all-sm70/apps/ninfer-serve`. The upstream media fetch script verifies its dependency archives by digest. To build the scoring probe and operation test executables, install Python 3 and `patch` and run `python3 qualification/build_checks.py .work/ninfer-all .work/ninfer-all-sm70 --tests`. [Full build and reproduction instructions](AGENTS.md) · [Earlier qualification results](results/README.md)

## Reproduce the long-context benchmark

Build an unpatched `ninfer-all` server from the same upstream commit in `.work/baseline`. The PG500 runner uses the pinned local model artifacts, the archived `ninfer-volta` runtime, and the same prompt token IDs on all three engines. Use the 35B qualification artifact with its attached DFlash2 drafter. [Artifact preparation](qualification/dflash-replay.md) · [Prompt fixtures](qualification/long-context-prompts.json.gz)

```bash
python3 qualification/window.py .work/runs/long-context -- \
  python3 qualification/long_context.py --stock .work/baseline --patched .work/ninfer-all-sm70
```

The wrapper takes an idle GPU window, runs the benchmark, and restores the original serving profile with a generation check. It is configured for the PG500 qualification host and its llama-swap service.

For the warm-cache comparison, use a new evidence directory and add `--warm-cache --depths 32768 65536 131072` to the runner arguments.
