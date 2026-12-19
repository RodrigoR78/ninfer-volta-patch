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
| 0106 | large-logit fix: stage Q unscaled (BF16 -> FP16 exact), apply scale*log2(e) to the FP32 scores (+ `LargeLogitsHigh` test, `NUMCHECK_SCALES`) | ninfer-all-v100 `ai01/nvfp4` fba520980 (2026-12-19) | - (arithmetic, not a route; revert the patch) |

Result (Qwen4 35B-A3B, fp8 KV, DFlash2, 2026-12-14): images 1024/1920/2560 px 0.78/4.43/11.39 s -> 0.51/1.59/3.23 s
(drcain1 0.41/1.46/2.99); text greedy byte-identical, xbench text within 1 %.
Details: `~/claude_projects/ninfer-v100-port/E4-VISION-PORT-2026-12-14.md`.

**Large-logit check (2026-12-15):** not a 0102 bug. Two-pass 0101, 0102 and 0102+0103 give identical errors at
every scale; the cause is Q being pre-scaled by scale*log2(e) before the FP16 rounding (`volta_wmma.cuh` ~L167), shared
by every FP16 variant incl. drcain1's prod kernel. Error grows smoothly with the logit (max_abs .014 at 73 log2 units,
.026 at 146; reference route .006); the test only trips at ~146 log2 units, far above realistic ViT logits (inferred 5-40).
Fix = **0106** (2026-12-19; was the candidate below): stage Q unscaled (BF16 -> FP16 exact) and scale the FP32 scores
(`~/claude_projects/ninfer-v100-port/E4-numcheck-q-unscaled-fix.patch`, 2 lines): error back to BF16 level at all scales;
needs a 2560 px timing A/B vs 3.23 s before it becomes 0106.

**0106 checks (2026-12-19, ai01 V100, 27B E4 nvfp4 build; `proxmox-migration/ai01/bakeoff/gap1214/E4-T4-VISION-QFIX.md`):** softmax test `--plain-packed-only` PASS at default and `NUMCHECK_SCALES=1,24,6,60`; greedy text hash identical; image wall -2.7 % / +1.3 % / +0.3 % at 1024/1920/2560 px (noise), 2560 px answer equivalent. Full series `patches/0001-0004` + `patches-ai01/0101-0106` applies cleanly with `git am` on `b38f00195`. Not in a production binary yet.
