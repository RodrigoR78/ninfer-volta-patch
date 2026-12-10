# SM70 numerical and workspace fixes

The revised patch targets the 32 GiB PCIe PG500-216. The implementation and the clean application of the mail patch have the same Git tree. Both builds request native SM70 code with CUDA 12.9 and PTX disabled. [Build manifest](build.json)

## Regression baseline

The new operation fixtures reproduced all six findings on the V100 using the retained v4 libraries. Dense INT8 attention produced a non-finite result at the first fully visible tile. The sparse output at a two-byte offset raised a CUDA misalignment error. The sparse probability fixtures missed the expected BF16 output at logit gaps of 18 and 32, with the dominant key in either the first or a later tile.

Raw GDN produced non-finite output when the query and state had opposing exponents. The wide 27B fixture lost the unit contribution on both output planes, and an arena with insufficient space for the optional fast path raised `std::bad_alloc`. The 35B mixed output was 0.5 against an FP64 reference of 0.754897. The service returned to its original model and answered the restoration probe. [Regression evidence](v4-regressions.json)

## Projection correction cost

Recomputing a full dot product for any inexact row fixed the numerical cases, but the 35B hyper-connection epilogue took 4,217 ms in the 8K trace. The revised kernel records omitted indices during conversion and adds each affected product once in FP32. A non-finite row takes the full original-operand dot. This reduced the same stage to 82 ms. All six regression fixtures passed on the V100 with this implementation. These development traces used the revised kernels linked against retained libraries. [Trace comparisons](development-traces.json)

## Clean-build qualification

The application binaries contain SM70 native images. All seven operation suites passed, and Compute Sanitizer reported zero errors for aligned and two-byte-offset sparse output. [Build manifest](build.json) · [Binary hashes](binaries.sha256) · [Checks](checks.json)

| Model | Tokens | Stock tok/s | Candidate tok/s | Change from v4 | Candidate / matched donor | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 27B | 8,192 | 319.6 | 876.4 | -0.8% | 91.7% | 21,514 |
| 27B | 32,768 | 296.2 | 801.4 | -0.6% | 93.2% | 21,514 |
| 35B | 8,192 | 2,208.1 | 2,963.1 | -5.3% | Unmatched | 24,816 |
| 35B | 32,768 | 2,179.8 | 2,930.0 | -5.2% | Unmatched | 24,816 |

Three alternating cold rounds at each depth used matched token sequences. The slowest candidate exceeded the fastest stock in all four comparisons. The 27B candidate cleared the matched-donor 90% gate at both depths. The historical 35B donor used different weights and an embedded table, so its throughput is recorded separately in the [donor reference](../donor-reference.json). [Speed, time to first token, memory and v4 deltas](speed.json) · [Individual runs and settings](cold-runs.json) · [Nsight summaries](profiles.json)

The largest measured cost on 35B was in sparse attention. At 8,192 tokens, total CUDA kernel time increased from 2.604 s in v4 to 2.754 s in the revised candidate. Sparse attention accounted for 96 ms of that 150 ms increase, rising from 430 to 526 ms. The hyper-connection output correction rose from 67 to 82 ms. Peak sampled memory in the cold runs matched v4 for both models at both depths. [v4 35B profile](../profiles/35b-patched.json) · [Revised profiles](profiles.json) · [Speed and memory deltas](speed.json)

27B scored 8,191 identical targets with backbone widths 2048, 2048, 2048, 2047. Stock perplexity was 43.45350 and candidate perplexity was 43.45276. The top token agreed at 4 of 4 sampled positions. The largest absolute difference across those full-vocabulary rows was 0.11869. [Numerical results](quality.json)

35B scored 8,191 identical targets with backbone widths 2048, 2048, 2048, 2047. Stock perplexity was 38.92466 and candidate perplexity was 38.75094. The top token agreed at 4 of 4 sampled positions. The largest absolute difference across those full-vocabulary rows was 1.81250. [Numerical results](quality.json)

Both cache replays restored the expected generation after displacement. Both archived serving profiles generated text. The original service profile and backend command were restored and the generation probe returned 'READY'. [Cache results](cache.json) · [Service checks](checks.json) · [Evidence hashes](evidence.sha256)

## Single-stream decode over 300 generated tokens

All 42 timed requests in the completed sweeps generated exactly 300 tokens at temperature zero with CUDA Graphs, a cold prefix and one active sequence on the 150 W PG500-216. The two archived prose prompts contain 8,192 tokens on 27B and 8,203 on 35B. The separate 92-token math prompt enabled thinking on 35B. All 300 output tokens on that prompt were reasoning tokens. Rates below use 299 decode intervals and exclude prefill. The independent rate measured from first streamed text to stream close agreed within 1.1% on every request. [Per-request timings, launch arguments, text hashes and acceptance counts](decode-300.json)

| Model | Workload | Drafting | Stock tok/s | Patched tok/s | Change | ninfer-volta tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 27B | 8K prose | Off | 6.82 | 6.85 | +0.4% | 32.07 |
| 27B | 8K prose | MTP, 3 | 12.71 | 13.02 | +2.4% | 53.49 |
| 27B | 8K prose | DFlash2, fixed 7 | 12.04 | 11.40 | −5.3% | 59.38 |
| 35B | 8K prose | Off | 73.38 | 73.42 | +0.1% | 105.66 |
| 35B | 8K prose | DFlash2, adaptive up to 7 | 83.75 | 67.92 | −18.9% | 121.16 |
| 35B | 8K prose | DFlash2, fixed 7 | 72.53 | 67.40 | −7.1% | — |
| 35B | Short reasoning | Off | 75.04 | 75.11 | +0.1% | 116.22 |
| 35B | Short reasoning | DFlash2, adaptive up to 7 | 185.22 | 168.21 | −9.2% | 310.14 |
| 35B | Short reasoning | DFlash2, fixed 7 | 196.68 | 180.49 | −8.2% | — |

The no-speculation 27B requests on patched spent 43.60 and 43.71 seconds decoding after the first token. Stock spent 43.79 and 43.84 seconds. The patch cut time to first token from roughly 25.7 to 9.3 seconds. The matched 27B control reached 0.214 of donor decode throughput and failed the 0.90 target. Its two chat prompts have the previously verified donor token sequences. The speculative candidate/donor ratios were 0.243 for MTP and 0.192 for DFlash2 under the listed launch profiles. With MTP the candidate and donor both accepted 156–160 draft tokens per request. Elapsed decode time per speculative round averaged 165 ms on patched and 40 ms on the donor.

On 35B, stock and patched ran the same artifact and external RAM-resident IQ4_NL table. For speculative testing, the upstream attachment tool added a Q8_0 DFlash2 drafter to the qualification model. It verified all 1,218 original objects byte-for-byte and all 81 drafter objects. The donor used its own 35B weights and embedded table. On 27B the two artifact formats derive from the same base weights. The donor's archived 27B DFlash2 profile also uses BF16 recurrent state and the release uses FP32. Full arguments for every run and the composed artifact SHA-256 are in the [measurement data](decode-300.json).

With adaptive 35B DFlash2, patched accepted 36 and 71 draft tokens over the two prose prompts, versus 120 and 115 on stock. Its rounds were faster on those prompts, but it needed 227–262 rounds to finish versus 178–184. Stock and patched generated different continuations. With fixed widths, both builds averaged about 27 ms per prose round. The Qwen4Exp scheduler in this upstream release hardcodes the completed request's backend label to MTP for every drafter. The harness checks the configured engine backend and observed speculative rounds. Two preliminary fixed-width requests that exposed the label mismatch are retained separately from the subsequent complete sweeps. [Benchmark harness](../../qualification/decode.py) · [Request timing and settings](decode-300.json)

The decode-only Nsight traces start after the first streamed text. In the patched 27B control, the NVFP4 `small_swiglu_kernel` and `small_project_kernel` consumed 43.7% and 33.0% of summed GPU kernel time. They also consumed 40.5% and 30.4% with MTP. Their average control launches took 1.140 and 0.860 ms against 0.143 and 0.102 ms for the donor's corresponding packed NVFP4 gate/up and output projection kernels. Stock and patched have the same source for the two small-width kernels. Porting the donor's packed-weight narrow projections and checking decode and verification numerics is the first 27B optimization target. Investigate 35B draft acceptance by replaying identical continuations on stock and patched and comparing the drafter's input features and logits. [Decode-only profiles and per-request evidence](decode-300.json)

To repeat the timed sweeps with the listed builds and private 35B artifact, use fresh evidence directories.

```bash
source .work/env
python3 qualification/window.py .work/runs/decode-repeat -- python3 qualification/decode.py
python3 qualification/window.py .work/runs/decode-adaptive-repeat -- \
  python3 qualification/decode.py --adaptive --cases 35b-stock-dflash2 35b-patched-dflash2
```
