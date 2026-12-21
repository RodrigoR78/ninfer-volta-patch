# Rebase onto 2026-12-19.11 and SM70 vision attention (0006–0011)

This qualification covers the series on `iamwavecut/ninfer-all` release `2026-12-19.11`
(`474a055cb43a3327ef132fbf3a3e3333b9585fa7`): `0001`–`0005` rebased from `2026-12-09.1`
(`b38f0019`), plus six new patches for the Qwen vision tower on SM70. All eleven patches apply
with `git am` on a clean checkout (tree `f0b984b8a`). Both arms were built with
`qualification/build.sh` (CUDA 12.9.86, GCC 13, native SM70, PTX off, CUTLASS v4.4.2 headers).
Hardware: Tesla PG500-216 32 GB, 150 W power limit, driver 580.178.04. One run per arm unless
stated; decode varies by about ±5% between runs on this host.

## Rebase decisions

`0002`–`0004` needed context changes only. The substantive ones:

- `0001`: upstream added `QuantLayout::RowBlocks = 7`, so `VoltaQpn` / `VoltaFp8Qpn` move to 8 / 9.
  Hyper-connection prompt products keep the prepared FP16 planes first and fall back to upstream's
  new `sm70::bf16_product`; `hyper_connection` read/write take both `HyperConnectionOrder` and
  `lookup_verification`. The QSA Volta lookup tile is re-applied on upstream's key-format / paged
  indexer (all four key formats); the earlier done-zeroing / layout-order fix is dropped because
  upstream's `select_workspace` and split state now cover it. The two-stage GDN kernel also
  publishes upstream's `GatedDeltaNetStop` states (templated `Stops`, as upstream's recurrence),
  so calls with and without stops match bit for bit (upstream test `gated_delta_net_stops`).
  DFlash2 full-ring graphs are greedy-only; `verify(exact, context_lookup)` follows upstream.
- `0005`: test order only (the Volta Q6_K case runs before upstream's `kTopK` loop).
- `qualification/scoring.patch`: upstream replaced the per-core scoring loop with
  `runtime/engine/score_window.h` and an executor `score()` that, for `qwen4_exp`, makes prompt
  calls of `min(prefill_chunk, 512)` tokens. The overlay now keeps full `prefill_chunk` (2,048)
  prompt calls in `qwen4_exp`'s `score()` and lets `run_head` hand head tiles of at most
  `max_logit_rows` (512) to upstream's `LogitRows` callback, so `measure.py`'s geometry checks
  hold unchanged. The `model_instance` (2,048-token chunk) and `qwen3_5` (`QUAL_FORWARD`) hunks are
  unchanged; the perplexity report drops `score_tile_tokens`.

## New patches

| Patch | What | Default | Switch |
|---|---|---|---|
| `0006-sm70-vision-packed-attn-hmma` | Packed vision attention (head dim 72) on WMMA 16×16×16 FP16 tensor cores with FP32 accumulation, instead of the generic kernel's emulated SM80 BF16 MMA / `ldmatrix` | on (SM70) | `NINFER_VOLTA_PACKED_ATTN=0` |
| `0007-sm70-vision-attn-single-pass` | One pass with a lazily moved softmax offset (moves only when a key block's max exceeds it by > 2^8); adds a `LargeLogits` test profile | on | same |
| `0008-sm70-vision-attn-kv-prefetch` | Next K/V block loaded into registers during the current block's compute; 247 registers, `STACK:0 LOCAL:0`, 2 blocks/SM | on | same |
| `0009-sm70-bf16-wide-route-odd-k` | BF16 weights with K % 8 == 0 and K % 64 != 0 (vision `fc2`, K = 4,304) take the wide FP16 CUTLASS route from 65 columns instead of cuBLAS SIMT `magma_sgemmEx` | on | `NINFER_VOLTA_Q45_GEMM=0` |
| `0010-tests-softmax-plain-packed-only` | `ninfer_softmax_attention_test --plain-packed-only` runs only the plain / packed suite | test only | — |
| `0011-sm70-vision-attn-fp32-score-scale` | Q staged unscaled (BF16→FP16 exact), scale applied to FP32 scores: removes ~2^-11 relative error on large logits; adds `LargeLogitsHigh` profile | on | revert patch |

## Operation tests

All 22 tests pass on the patched build ([logs](raw/logs/)): the 20 that `build_checks.py --tests`
selects for this tree, plus `ninfer_qsa_indexer_test` (touched by `0004`) and
`ninfer_moe_experts_gguf_test` (`0005`). Also passing: `ninfer_softmax_attention_test
--plain-packed-only` (`0006`–`0008`, `0010`, `0011`) and `ninfer_linear_bf16_a16_test` with
`NINFER_VOLTA_Q45_GEMM=0` (`0009` off).

## Teacher-forced quality (`measure.py` `quality()`)

Same procedure as `measure.py`: depth-32,768 prose fixture, one disjoint 8,192-token window,
`pg500.json` device profile, `NINFER_PREFILL_ALIGN=0`. Both models produced prompt-call widths
2,048, 2,048, 2,048, 2,047, head tiles summing to 8,191 with a 512-row maximum, and identical
target streams on both arms ([reports](raw/ppl/)).

| Model | KV | Stock perplexity | Patched perplexity | Top token agreed | Max abs logit difference (positions 127 / 2047 / 4095 / 8189) |
|---|---|---|---|---|---|
| 35B Qwen4-35B-A3B UD-Q4_K_M (+MTP, DFlash2 Q8 drafter), BF16 n-gram table on disk | fp8 | 38.0394 | 38.0438 | 4 of 4 | 1.562 / 0.848 / 0.875 / 0.633 |
| 27B Qwen3.8-27B mixed Q4/Q5/Q6 g64 | int8 | 43.5217 | 43.5356 | 4 of 4 | 0.115 / 0.079 / 0.101 / 0.068 |

## Serving (35B Q4_K_M, DFlash2, fp8 KV, `--max-concurrency 4`, chunk 4,096)

One server per arm. Greedy parity (3 prompts, temperature 0, seed 1, 300 tokens): patched,
patched with both vision switches off and stock are byte-identical.

| Workload | Stock | Patched | Patched, vision switches off |
|---|---|---|---|
| Prefill 4K / 16K / 64K target, tok/s | 1,231 / 1,473 / 1,980 | 2,856 / 3,004 / 2,910 | 2,861 / 2,987 / 2,908 |
| 32K prompt: TTFT s / decode tok/s | 11.21 / 97.1 | 9.17 / 106.1 | 9.24 / 99.5 |
| Decode code / prose / JSON, tok/s (2 runs) | 169, 171 / 91, 108 / 283, 252 | 173, 187 / 109, 112 / 299, 298 | 180, 181 / 110, 106 / 291, 290 |
| Concurrency 1 / 2 / 4 / 8, aggregate tok/s | 167 / 195 / 210 / 215 | 180 / 196 / 213 / 211 | 182 / 189 / 214 / 211 |

### Images (first request per size = cold vision tower)

Same server, three synthetic PNGs (1024, 1920, 2560 px wide; `sha256` prefixes `0696765c`,
`160ef1b6`, `da02ba77`). A 1024 px warm-up runs first, then 4 requests per size; repeats of the
same image reuse cached vision embeddings, so the cold (first) request is the vision-tower cost.

| Width | Stock cold / repeat s | Patched cold / repeat s | Vision switches off cold / repeat s |
|---|---|---|---|
| 1920 | 4.66 / 0.90 | 1.71 / 0.78 | 4.49 / 0.79 |
| 2560 | 11.65 / 1.52 | 3.28 / 1.25 | 11.33 / 1.25 |

The xbench image pass (one cold request each, different prompt) agrees: 1024 / 1920 / 2560 px take
0.84 / 4.64 / 11.67 s on stock, 0.55 / 1.70 / 3.30 s patched and 0.83 / 4.52 / 11.38 s with the
switches off. The 2560 px log-reading check (IP on line 12, status on line 27) is correct on all
arms.

## Not covered

- Long-context tables in the top-level README (64K–128K head/KV sweeps, copy, warm replay) were not
  re-measured on this base.
- Earlier per-patch stepwise vision measurements (35B, 2560 px steady 11.39 → 4.87 → 4.15 → 3.66 →
  3.23 s for base → `0006` → `0007` → `0008` → `0009`) were taken on the previous base and are not
  repeated here.
- No Nsight profiles, `memcheck` or `cache_checks.py` runs on this base.
- The tree measured here differs from the committed patches only in two source comments
  (provenance wording); the patches were regenerated with `--full-index` afterwards.
