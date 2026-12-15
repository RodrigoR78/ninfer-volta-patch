# ai01 patch series (RodrigoR78)

Our own patches for the Tesla V100 (SM70) on ai01, applied **after** s-bed's `patches/0001..0004`
on upstream iamwavecut/ninfer-all `b38f00195`:

    git checkout b38f00195 && git am patches/*.patch patches-ai01/*.patch

| patch | what | source | kill switch |
|---|---|---|---|
| 0101 | Volta WMMA packed vision attention (two-pass) | ninfer-all-v100 a9fe3c3c0 | `NINFER_VOLTA_PACKED_ATTN=0` |
| 0102 | single-pass vision attention, lazy softmax offset (+ LargeLogits test) | ninfer-volta-v100 f2ff2e3e | same |
| 0103 | next K/V block prefetched into registers | ninfer-volta-v100 dd67c4e5 | same |
| 0104 | FP16 wide route for BF16 weights with K % 64 != 0 (vision fc2, K=4304) | new (counterpart of ninfer-volta-v100 5ca52baf) | `NINFER_VOLTA_Q45_GEMM=0` |
| 0105 | `--plain-packed-only` selector for ninfer_softmax_attention_test | new | - |

Result (Qwen4 35B-A3B, fp8 KV, DFlash2, 2026-12-14): images 1024/1920/2560 px 0.78/4.43/11.39 s -> 0.51/1.59/3.23 s
(drcain1 0.41/1.46/2.99); text greedy byte-identical, xbench text within 1 %.
Details: `~/claude_projects/ninfer-v100-port/E4-VISION-PORT-2026-12-14.md`.

**Open:** 0102's LargeLogits test scales were lowered (x24/x6/x60 failed at ~70 log2-unit logits).
Not yet proven to be an FP16 limit rather than a lazy-offset bug; check pending.
