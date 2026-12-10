# PG500 configuration benchmarks

Measured on 2026-12-10 with the native SM70 build at `ffa37c3`, based on
`ninfer-all` release `2026-12-09.1`. Both comparisons used the same Tesla
PG500-216, 32 GiB VRAM, 150 W power limit, device profile, one active sequence,
and CUDA Graphs. [Per-request measurements and launch flags](configuration-parity.json)

## Cold prefill at chunk 2048 and 4096

Each cell averages two disjoint prose prompts at the stated depth. Every
request computed its full input and generated one token. Both arms used
`NINFER_PREFILL_ALIGN=0`, disabled speculation and prefix reuse, and reserved
40,960 context tokens. 27B used INT8 KV. 35B used device-resident FP8 KV and
the external IQ4_NL table in RAM. The 27B runs started with chunk 2048 and the
35B runs started with chunk 4096. Rates use the engine's logged prefill time.

| Model | Prompt tokens | Chunk 2048 tok/s | Chunk 4096 tok/s | Change | Peak VRAM 2048 / 4096, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 27B | 8,192 | 890.88 | 935.92 | +5.06% | 21,516 / 21,826 |
| 27B | 32,768 | 807.97 | 849.20 | +5.10% | 21,516 / 21,826 |
| 35B | 8,192 | 2,951.35 | 3,115.60 | +5.57% | 24,816 / 28,092 |
| 35B | 32,768 | 2,927.22 | 3,026.74 | +3.40% | 24,816 / 28,092 |

Chunk 4096 fit both tested profiles. It is the faster setting for these
one-sequence prefill runs when the target deployment can spare another 310 MiB
on 27B or 3,276 MiB on 35B at the tested context capacity.

The sampler polled every 100 ms. Clock and power means include samples with
GPU activity between request start and first output and weight the two
requests equally. Memory clocks were 1,107 MHz in all cells. NVML reported
software power capping in both chunk configurations. Chunk 4096 ran at lower
mean SM clocks in all four comparisons while increasing prefill throughput.

| Model | Prompt tokens | Mean SM clock 2048 / 4096, MHz | Mean power 2048 / 4096, W |
| --- | ---: | ---: | ---: |
| 27B | 8,192 | 1,109.8 / 1,084.1 | 149.5 / 149.7 |
| 27B | 32,768 | 1,118.6 / 1,091.9 | 149.0 / 148.9 |
| 35B | 8,192 | 1,238.1 / 1,215.2 | 143.0 / 151.5 |
| 35B | 32,768 | 1,231.3 / 1,206.7 | 144.1 / 143.2 |

### Historical donor references at the same chunk size

| Model | Chunk | Patched 8K / 32K tok/s | Donor 8K / 32K tok/s | Patched / donor |
| --- | ---: | ---: | ---: | ---: |
| 27B | 2048 | 890.88 / 807.97 | 955.95 / 860.64 | 93.2% / 93.9% |
| 27B | 4096 | 935.92 / 849.20 | 917.96 / 832.76 | 102.0% / 102.0% |
| 35B | 4096 | 3,115.60 / 3,026.74 | 3,885.51 / 3,343.93 | 80.2% / 90.5% |

The 27B donor uses a repack of the same source weights. Its chunk-2048
control used no speculation. The archived chunk-4096 profile used MTP. The
35B donor used its neroued weights, an embedded PLE table, DFlash2, and
8,203- and 32,779-token inputs. The ratios compare historical measurements
at the same chunk size with those serving differences. [27B chunk-2048
control](speed.json) · [Archived chunk-4096 profiles](donor-reference.json)

## 35B adaptive DFlash2 proposal head

Both arms used the same attached-drafter artifact, external IQ4_NL table in
RAM, chunk 4096, and adaptive DFlash2 K7 with confidence floor 0.5. They
differed only in the proposal head flag, `--full-draft-head` or
`--lm-head-draft`. The two 8K prose blocks contain 8,203 prompt tokens each.
The 32K prose and short reasoning inputs contain 32,779 and 92 tokens,
respectively. Every request generated 300 output tokens with zero prefix
cache hits.

| Workload | Full head client tok/s | Indexed head client tok/s | Change | Full / indexed accepted drafts | Full / indexed rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K prose, two requests | 103.66 | 104.61 | +0.9% | 268 / 2,310 · 256 / 2,387 | 330 / 341 |
| 32K prose | 97.61 | 101.88 | +4.4% | 124 / 1,218 · 124 / 1,218 | 174 / 174 |
| Short reasoning | 214.01 | 220.79 | +3.2% | 237 / 434 · 236 / 441 | 62 / 63 |

All four pairs had identical input token hashes and byte-identical streamed
text. Indexed mode shortened mean engine time per verification round on 8K
prose from 17.49 to 16.77 ms. Its lower draft acceptance increased the round
count and limited the end-to-end gain on that workload. Peak VRAM was
30,742 MiB for the full head and 30,882 MiB for the indexed head across the
four requests.

The indexed head is the faster of the two tested DFlash2 settings, with the
largest gain at 32K and a modest 8K advantage. Allow the additional 140 MiB
of VRAM when using it with this context capacity. [Request hashes, acceptance,
and timings](configuration-parity.json)

## Evidence and reproduction

Raw HTTP logs and 100 ms GPU samples are retained in
`.work/runs/wave0-configuration`. The [benchmark data](configuration-parity.json)
records the exact launch flags, binary and artifact hashes, and effective
settings. For the prefill run, use `qualification/measure.py`'s `bench_args`
and `fixture` with the two stated chunk sizes, blocks 1 and 2 at each depth, and
a one-token output limit. For the head run, use `qualification/decode.py`
with `--adaptive --draft-tokens 7 --draft-min-p 0.5 --long --cases
35b-patched-dflash2` on the attached artifact. Add `--indexed-draft-head`
for the indexed arm. Run the servers under `qualification/window.py`.

The runner's final head check looked for the adaptive policy in the request
records. The post-run check verified `mtp_policy=adaptive` and the selected
head in both startup records, then verified that all matched requests
completed with the DFlash2 backend and the expected counters.

The qualification wrapper restored the original Qwen4 1M serving profile and
verified that it generated a new response.
