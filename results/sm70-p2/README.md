# P2 Q6_K routed MoE prefill on SM70

[Patch 0005](../../patches/0005-sm70-q6k-moe-prefill.patch) optimizes the
resident 2,048 × 512 Q6_K routed down projection in expert calls of
2,048 through 32,768 tokens. Two weight-decoding warps and one
activation-staging warp fill one shared buffer while four HMMA warps
consume the other. The kernel reads GGUF weights in place and uses the
existing scaled FP16 activations, FP32 accumulation, and pair output order.
The native SM70 cubin uses 115 registers per thread, 32 KiB of shared
memory per block, zero stack, and zero local memory.

## Baseline profile

The control for this task is the P1 build on the same
non-abliterated WaveCut `UD-Q4_K_M` artifact and external BF16 disk table.
Both 8,192-token traces used resident experts, FP8 KV, indexed adaptive
DFlash2 K7, Vision enabled, and one generated token. An untimed request
warmed the OS page cache before each trace. Each measured request
recomputed all 8,192 prompt tokens.

| Routed projection | Chunk 2,048, ms | Chunk 4,096, ms |
| --- | ---: | ---: |
| Q4_K gate/up | 226.67 | 232.15 |
| Q5_K gate/up | 87.73 | 89.05 |
| IQ4_XS gate/up | 68.37 | 69.99 |
| Q5_K down | 173.26 | 177.44 |
| Q6_K down | 111.31 | 113.69 |

The resident matrix kernels already read device expert pointers directly.
Across the whole requests, CUDA device-to-device copies accounted for
1.16 and 0.81 ms. BF16 activation preparation for the routed and shared
expert matrices accounted for 27.88 and 28.18 ms.

The serving executor groups several attention chunks into one expert call.
In both 8K traces, the routed experts processed 8,192 tokens per layer.
The 4,096-chunk production profile can group up to 32,768 tokens.

## Isolated tests

The standalone matrix benchmark used 256 device-resident experts, eight
distinct routes per input token, randomized GGUF records, and CUDA-event
medians including activation preparation. The final Q6_K down build took
3.77 ms versus 5.17 ms at width 2,048 and 6.41 ms versus 7.67 ms at width
4,096. The Q4_K, Q5_K, and IQ4_XS trials lost in at least one measured
shape.

The synthetic Q6_K gate/up trial reduced latency from 6.12 to 3.80 ms
at width 2,048 and from 8.61 to 6.42 ms at width 4,096. The WaveCut
artifact uses Q4_K, Q5_K, and IQ4_XS for routed gate/up and uses Q6_K
for routed down, so P2 qualifies the Q6_K down shape for production.

| Tokens per grouped expert call | P1 down, ms | P2 down, ms |
| ---: | ---: | ---: |
| 8,192 | 13.41 | 11.83 |
| 16,384 | 25.20 | 22.50 |
| 32,768 | 49.29 | 44.39 |

The largest sampled FP64 error for Q6_K down was 4.14 × 10⁻⁷ of the
sum of absolute products, using independently decoded weights rounded
to the existing kernel's FP16 operands. The MoE operation suite passed,
including a new case that compares a 2,049-token prefill with independent
1,024- and 1,025-token calls. The output was bitwise identical.

## Matched 8K serving results

| Prefill chunk | Q6_K down, P1 → P2 | Whole prefill, P1 → P2 | Peak VRAM |
| ---: | ---: | ---: | ---: |
| 2,048 | 111.31 → 100.16 ms | 3,108.20 → 3,109.50 tok/s | 29,642 MiB |
| 4,096 | 113.69 → 102.74 ms | 3,287.84 → 3,295.53 tok/s | 30,000 MiB |

Q6_K down accounted for eight launches in each trace. The kernel time
fell by about 11 ms, and total prefill throughput was within 0.3% of P1
at both chunk sizes. The first trial limited dispatch to 4,096 expert
columns, so the 8,192-column serving calls took the general kernel. The
final patch covers the widths used by grouped spans.

A cold 300-token DFlash2 request at chunk 4,096 reached the output
limit on both builds. The initial build used the general kernel for the
prompt and accepted 124 of 382 drafts in 174 rounds. The final build
accepted 142 of 396 drafts in 156 rounds. The continuation text differed.

## Long-context cold prose

Each case reached 1,000 generated tokens with matching input IDs, zero
cached prompt tokens, chunk 4,096, FP8 KV, indexed adaptive DFlash2 K7,
and the disk-resident BF16 table. The P1 controls are from its release
qualification. Peak VRAM was 31,066 MiB in both arms at every depth.

| Prompt tokens | P1 prefill, tok/s | P2 prefill, tok/s | P1 client decode, tok/s | P2 client decode, tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 3,219.18 | 3,222.09 | 123.22 | 117.18 |
| 65,536 | 3,142.07 | 3,129.09 | 107.09 | 116.49 |
| 131,072 | 3,000.69 | 3,007.99 | 117.66 | 115.35 |

The table reports the 32K repeat with the table pages warmed and the
checksum reader paused. The first 32K run reached 2,880.11 prefill and
92.68 client decode tok/s while the checksum reader was active. The P1
and P2 runs produced different continuations at all three depths.

## Model scoring

The 8,191-target perplexity was 37.9760 with the archived P1 scorer,
38.0095 after relinking the P1 scorer with the same scoring overlay as
P2, and 38.0031 with the P2 kernel. All three runs used identical target
IDs. The four sampled top-1 IDs agreed across the scoring runs. Comparing
P2 with the relinked P1 scorer, the first two logit rows matched exactly
and the maximum difference across the later rows was 0.5.

The evidence files are in `.work/runs/p2-q4-baseline`,
`.work/runs/p2-role-micro`, and `.work/runs/p2-q4-final`.
The P2 server relinks the P1 build with the updated Q6_K translation
unit. Its version string comes from the P1 build and the evidence
records the server digest and P2 source commit.

[Structured evidence](summary.json)
