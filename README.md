# ninfer-volta-patch

This repository carries a Git mail patch for running `ninfer-all` on the Tesla PG500-216 (Volta, SM70). It targets `iamwavecut/ninfer-all` release `2026-12-09.1` at `b38f001951f94dfc252dd65b0d1f9b55705c2f54`. The kernel donor is `drcain1/ninfer-volta` at `ccad49ba1236aeff0fc82e5d806bde1aa9250775`. The build uses the donor's vendored CUTLASS v4.4.2 headers at `da5e086dab31d63815acafdac9a9c5893b1c69e2`. Source attributions and license notices are included in the patch. [Mail patch](patches/0001-volta-prefill.patch)

The patch adds dense INT8 prefill for Qwen3.8-27B, sparse FP8 prefill for Qwen4-35B-A3B, two-stage gated delta net kernels, and CUTLASS FP16 projections with FP32 accumulation. It also adds packed projections for narrow decode and specialized kernels for MTP and DFlash2. Eligible weight tiles are packed as the engine loads or restores them on the device. Both models use the upstream `ninfer-all` artifact format. [Native build and decode qualification](results/sm70-decode/carbon-review/README.md)

## Long-context benchmark

Each cell reports **prefill / decode / copy** in tokens per second on one 32 GiB Tesla PG500-216. Prefill and decode come from a 1,000-token prose generation. All cold requests use one active sequence, CUDA Graphs, and a 133,120-token context limit. Prefill uses the engine's logged compute time. Decode and copy rates measure the client interval from first streamed text to completion.

The patched runs used chunk 4096 on both models. The 27B runs used adaptive MTP K3 with the optimized head. The 35B runs used adaptive DFlash2 K7 with the indexed head, confidence floor 0.5, and eight-token context lookup with up to seven drafts. Each model uses its qualified Volta copy verification build. The stock and donor controls used chunk 2048 and the full 35B proposal head. [Configuration experiments](results/configuration-parity.md)

| Model | Prompt tokens | `ninfer-volta` control | `ninfer-all` control | `ninfer-volta-patch` current |
|---|---:|---:|---:|---:|
| 27B | 32,768 | 836.42 / 51.66 / 93.70 | 292.14 / 14.12 / 64.66 | 829.58 / 48.23 / 172.63 |
| 27B | 65,536 | 741.14 / 51.32 / 87.09 | 264.67 / 14.21 / 61.68 | 730.71 / 48.21 / 151.15 |
| 27B | 131,072 | 603.17 / 42.72 / 76.82 | 224.16 / 12.31 / 56.30 | 591.26 / 43.22 / 119.94 |
| 35B | 32,768 | 3,308.36 / 125.79 / 451.52 | 2,159.33 / 86.85 / 326.36 | 3,043.53 / 108.82 / 377.84 |
| 35B | 65,536 | 3,115.85 / 117.86 / 437.74 | 2,137.04 / 82.87 / 318.87 | 2,966.64 / 104.71 / 375.62 |
| 35B | 131,072 | 2,889.66 / 113.49 / 422.35 | 2,098.21 / 81.82 / 306.78 | 2,805.57 / 104.94 / 369.35 |

**Copy** uses a separate cold request that seeds the assistant with the opening of a Python file and asks it to continue the copy. At each depth the engines receive identical input token IDs and a 512-token output limit. On 27B, stock and patched use a 12-token minimum match and draft up to 15 tokens. The archived 27B donor uses adaptive MTP and a zero presence penalty, matching the release copy requests. Its earlier 32K run used a presence penalty of 1.5 and emitted `<|im_end|>` after 310 copied tokens. The matched rerun reached all 512 tokens with the normal stop handling. All three 35B runs use eight-token context lookup with up to seven drafts. The release builds report n-gram counts, and the donor reports aggregate speculation counts. [Copy measurements and output checks](results/sm70-decode/long-context-copy.json)

The 27B donor uses a repack of the same weights. The 35B donor uses its archived neroued weights and embedded table. Both `ninfer-all` builds use the same 35B WaveCut artifact with an attached DFlash2 drafter and the external IQ4_NL table in RAM. [Per-request timings, prompt fingerprints, and launch flags](results/sm70-decode/long-context.json)

The 27B Volta verifier projects the 16 columns in two eight-column tiles for eligible packed NVFP4 and FP8 weights. Both tiles participate in the same verification round. At 32K, the NVFP4 down and gate/up projections dropped from 1,479 ms to 29 ms per traced round. [Copy verification traces](results/sm70-decode/long-context-copy.json)

The unscoped 35B copy optimizations changed which drafts matched during prose generation. Cold 32K prose took 573 rounds at 17.17 ms per round, up from 528 rounds at 17.13 ms per round. Restricting the new hyper-connection and indexer arithmetic to lookup verification brought cold 32K prose to 108.82 tokens/s in 527 rounds. All six cold and warm prose continuations match the pre-fusion build. [Prose recovery](results/sm70-decode/35b-prose-recovery.json)

### 35B copy verification

At 32,768 and 131,072 prompt tokens, both builds copied all 512 tokens exactly and accepted all 447 proposals in 64 verification rounds. The table reports mean milliseconds per round for the patched release minus the archived donor. MoE uses elapsed time across the routed and shared streams, so overlapping work is counted once. [Trace measurements](results/sm70-decode/copy-35b-verification.json)

| Patched minus donor, ms per round | 32K before | 32K current | 128K before | 128K current |
|---|---:|---:|---:|---:|
| Hyper-connections | 1.54 | 0.72 | 1.53 | 0.71 |
| GDN mixer | 1.32 | 0.36 | 1.32 | 0.35 |
| Sparse attention mixer, including indexer | 0.64 | 0.52 | 1.19 | 0.05 |
| Routed and shared MoE, elapsed | 0.72 | 0.73 | 0.61 | 0.61 |
| Vocabulary head | 0.63 | 0.62 | 0.63 | 0.62 |
| Total verification round | 5.16 | 3.30 | 5.54 | 2.65 |

The eight-column context-lookup graph uses split-K hyper-connections, a fused Q8 GDN input projection, and tiled sparse-indexer scoring. The ordinary DFlash2 graph uses the previous hyper-connection and indexer arithmetic.

The 144-CTA MoE schedule and the separately staged Q6 head increased latency in the trial.

### Warm prompt-cache replay

Each engine primes the same prompt with an eight-token generation, then immediately repeats the prompt for 1,000 output tokens. The runner verifies that the engine recomputes at most 512 prompt tokens. **Sustained decode** is the client rate from first streamed text to completion. **Peak decode** is the highest engine rate over a complete one-second reporting interval during that request.

Each cell reports **sustained / peak decode** in tokens per second. Each engine uses the same chunk and proposal settings as in the cold table above.

| Model | Prompt tokens | `ninfer-volta` control | `ninfer-all` control | `ninfer-volta-patch` current |
|---|---:|---:|---:|---:|
| 27B | 32,768 | 52.80 / 62.00 | 14.06 / 22.00 | 51.64 / 61.00 |
| 27B | 65,536 | 46.00 / 57.00 | 13.77 / 20.00 | 46.24 / 59.00 |
| 27B | 131,072 | 43.11 / 55.00 | 12.73 / 20.00 | 44.53 / 54.00 |
| 35B | 32,768 | 121.38 / 133.00 | 91.07 / 110.00 | 107.85 / 110.00 |
| 35B | 65,536 | 117.40 / 129.00 | 60.73 / 88.00 | 110.15 / 138.00 |
| 35B | 131,072 | 114.78 / 129.00 | 60.14 / 85.00 | 102.17 / 122.00 |

At 128K on `ninfer-volta-patch`, warm replay reduced time to first text from 221.73 s to 0.15 s on 27B and from 46.75 s to 0.62 s on 35B. The patched 35B replay recomputed 512 prompt tokens. [Cache hits, first-token times, and decode samples](results/sm70-decode/long-context-warm.json)

## Apply and build

Run these commands from the root of this repository in Bash. Install Git, CUDA Toolkit 12.9, GCC and G++ 13, CMake, Ninja, Meson, Nasm, pkg-config, and the zlib and libzstd development packages first. Set `CMAKE_PREFIX_PATH` if those packages live under a local prefix.

```bash
patch_repo=$PWD
mkdir -p .work

git clone --branch 2026-12-09.1 https://github.com/iamwavecut/ninfer-all.git .work/ninfer-all
git -C .work/ninfer-all switch -c volta-sm70 b38f001951f94dfc252dd65b0d1f9b55705c2f54
git -C .work/ninfer-all am "$patch_repo/patches/0001-volta-prefill.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0002-sm70-swa-hmma.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0003-sm70-q4-topk-paired.patch"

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

The prose measurements use pinned prompt token IDs at 32,768, 65,536, and 131,072 tokens. Use the 35B qualification artifact with its attached DFlash2 drafter. [Artifact preparation](qualification/dflash-replay.md) · [Prompt fixtures](qualification/long-context-prompts.json.gz)

```bash
python3 qualification/window.py .work/runs/long-context-current -- \
  python3 qualification/long_context.py --patched .work/ninfer-all-sm70 \
    --cases 27b-patched 35b-patched --prefill-chunk 4096 --indexed-draft-head --draft-min-p 0.5
```

For each copy run, use a new evidence directory and add `--copy --depths 32768 65536 131072`. Use the patched settings above with `--cases 35b-patched 27b-patched`. For stock, use `--cases 35b-stock 27b-stock --stock .work/stock-v5` with the default chunk and proposal settings. For the donor, use `--cases 35b-volta 27b-volta` with those defaults and pass the prepared Messages fixtures via `--donor-copy-fixtures`. [Donor fixture preparation](AGENTS.md#refresh-the-readme-benchmarks)

For warm replay, give each run a new evidence directory and add `--warm-cache`. To reproduce the retained controls, use `--cases 27b-stock 35b-stock 27b-volta 35b-volta` with the default chunk and proposal settings and pass the stock build as `--stock .work/baseline`.

The wrapper takes an idle PG500 window and verifies the original llama-swap profile with a generation check after the run.
