# SM70 300-token decode qualification

The current v14 mail patch and its 300-token measurements are documented in the [Carbon High review and v14 qualification](carbon-review/README.md). This report preserves the v13 measurements and build identities.

The native SM70 comparison windows completed on the 32 GiB Tesla PG500-216. Each service restoration returned `READY`.

The selected revision is **v13**. Individual rows identify the binary actually measured. The build manifest records its native SM70 cubin check, patch digest, verified source tree and server path. The qualification summary records numerical comparisons, cache checks, cold suspend/resume and CUDA memcheck results. [Build manifest](build.json) · [Binary checksums](binaries.sha256) · [Qualification results](qualification.json)

**27B, 8K prose.** MTP with `--draft-tokens 3 --lm-head-draft` went from 12.72 to **49.03 client tok/s**, 92.9% of the matched donor’s 52.78 tok/s. The arms used matching source weights and prompt IDs. Release MTP used fixed K3 and the donor used adaptive verification up to K3. The MTP result passed the 90% target. Ordinary decode went from 6.82 to 28.78 tok/s. DFlash2 reached 38.23 tok/s. The two latter modes reached 89.8% and 64.4% of their respective donor rates. [Stock controls, donor and server arguments](decode-300.json)

**35B, adaptive DFlash2 (`--adaptive-mtp`).** With the full proposal head, the patch went from 83.91 to **95.01 tok/s** on 8K prose and from 181.53 to **201.88 tok/s** on the short reasoning question. The full head accepted 233/702 draft tokens on prose and 231/324 on reasoning. With the indexed head it reached 98.26 and 196.98, respectively. Fixed width seven regressed from 72.48 to 69.64 tok/s on prose. The donor, using different weights, reached 113.83 on those same 8K prose requests and 304.26 on reasoning. The 8K prose runs fall below 130 tok/s. [Per-workload results and artifact identity](decode-300.json)

| Measured revision | Verified Git tree (prefix) | Serving binary SHA-256 (prefix) |
| --- | --- | --- |
| clean-v8 | `b0c5ba172345a660` | `add33a8ced785c57` |
| clean-v9 | `5c49b2fcfafa13c9` | `8c67ded6a2e2eb81` |
| clean-v11 | `733679db060b6f25` | `d2cf62fd861eaedc` |
| clean-v12 | `89e2d1a8ebb93564` | `4d005b3548aad666` |
| clean-v13 | `68faf0025d013a0d` | `d22a91c7b5fa1784` |

Full hashes, executable paths and guard membership are recorded for each request. [Revision identities](decode-300.json)

The revision manifests record each patch, native binary and verified source. The source deltas reproduce the intervening changes. [v8 build](revisions/v8-build.json) · [v9 build](revisions/v9-build.json) · [v10 build](revisions/v10-build.json) · [v11 build](revisions/v11-build.json) · [v12 build](revisions/v12-build.json) · [v13 build](revisions/v13-build.json) · [v8 to v9](revisions/v8-to-v9.patch) · [v9 to v10](revisions/v9-to-v10.patch) · [v10 to v11](revisions/v10-to-v11.patch) · [v11 to v12](revisions/v11-to-v12.patch) · [v12 to v13](revisions/v12-to-v13.patch)

Earlier numerical results, cache checks and observed failures remain attached to their measured binaries. [v8 qualification](revisions/v8-qualification.json) · [v11 qualification](revisions/v11-qualification.json)

## Final correction comparison

V12 corrects the packed NVFP4 width-nine underflow and restores the public scratch-capacity contract. V13 also normalizes the wide GEMM input. The stock column uses the fresh stock control from the same guard when it is available, falling back to the first clean campaign for the same setting and prompt blocks. [Per-request binary hashes, control windows and raw timings](decode-300.json)

| Revision | Model and workload | Mode | Stock client | Candidate client / engine tok/s | Change vs stock | 27B donor share |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| clean-v12 | 27B 8K prose | MTP | 12.72 | 50.15 / 50.24 | +294.3% | 95.0% |
| clean-v13 | 27B 8K prose | MTP | 12.72 | 49.03 / 49.10 | +285.5% | 92.9% |
| clean-v12 | 27B short reasoning | MTP | 19.93 | 78.81 / 79.03 | +295.3% | 94.3% |
| clean-v13 | 27B short reasoning | MTP | 19.93 | 78.16 / 78.38 | +292.1% | 93.5% |
| clean-v13 | 27B 8K prose | DFlash2 | 12.05 | 38.23 / 38.25 | +217.4% | 64.4% |
| clean-v13 | 27B 32K prose | no speculation | 6.75 | 27.41 / 27.42 | +305.8% | — |
| clean-v13 | 27B 8K prose | no speculation | 6.82 | 28.78 / 28.80 | +322.0% | 89.8% |
| clean-v13 | 35B 8K prose | DFlash2 adaptive | 83.91 | 95.01 / 95.01 | +13.2% | — |
| clean-v13 | 35B 8K prose | DFlash2 adaptive (indexed head) | 85.24 | 98.26 / 98.27 | +15.3% | — |
| clean-v13 | 35B short reasoning | DFlash2 adaptive | 181.53 | 201.88 / 201.91 | +11.2% | — |
| clean-v13 | 35B short reasoning | DFlash2 adaptive (indexed head) | 182.35 | 196.98 / 197.00 | +8.0% | — |
| clean-v13 | 35B 8K prose | DFlash2 fixed | 72.48 | 69.64 / 69.64 | -3.9% | — |
| clean-v13 | 35B short reasoning | DFlash2 fixed | 196.32 | 190.09 / 190.11 | -3.2% | — |
| clean-v13 | 35B 32K prose | no speculation | 72.37 | 93.47 / 93.48 | +29.2% | — |
| clean-v13 | 35B 8K prose | no speculation | 73.28 | 94.99 / 95.00 | +29.6% | — |
| clean-v13 | 35B short reasoning | no speculation | 74.94 | 97.19 / 97.20 | +29.7% | — |

The matched 27B MTP donor reference is 52.78 tok/s and the 90% qualification threshold is 47.50 tok/s on 8K prose.

The v12 and v13 selection runs processed the same cold 8K prompts. Their respective mean prefill rates were 301.3 and 919.7 prompt tok/s. The decode column above starts with the first generated token. [Selection measurements](decode-300.json) · [Workspace and precision checks](diagnostics.json)

The v13 full operation suite returned exit 1. The build helper had linked an older SwiGLU test-support archive. That fixture reported insufficient workspace in eager and graph runs. The other 13 operation suites passed and the sparse Compute Sanitizer run reported zero errors. The independently rebuilt stock reference fixture also passed. [Native failure and reference control](diagnostics.json) · [Stage exit codes](decode-300.json)

Relinking with the corrected test-support archive changed only the NVFP4 SwiGLU test executable. The separate GPU recheck passed that executable, giving 14 passing native operation suites across the two guards. It also confirmed that the corrected shifted-input NVFP4 control reached the earlier 16-byte alignment rejection and that the patched projection passed. The serving and measured scoring binary checksums were preserved. [Relink hashes and recheck logs](diagnostics.json)

## Supplementary revisions against stock

Clean v9 preserves tiny BF16 inputs on the packed NVFP4 minimum-workspace fallback. Clean v10 adds the full 27B text output head to the packed projections for MTP and ordinary decode. Clean v11 applies the corrected SwiGLU operation fixture to that full-head revision. Its serving source matches v10. Each rate comes from 300-token requests. The fresh stock controls come from the first guard unless the row has a stock retest in the supplementary guard. [Per-request binary hashes, windows and commands](decode-300.json)

The earlier supplementary window retained unexpected exits in nvfp4-tiny-after, head-nvfp4-ops, head-other-ops. [Observed and expected exit codes](decode-300.json)

| Model, workload and mode | Stock client tok/s | v8 client tok/s | v9 client / engine tok/s (vs stock) | v11 client / engine tok/s (vs stock) |
| --- | ---: | ---: | ---: | ---: |
| 27B 8K prose, DFlash2 | 12.05 | 36.45 | — | 36.53 / 36.59 (+203.3%) |
| 27B 8K prose, MTP | 12.73 | 46.77 | 47.15 / 47.23 (+270.4%) | 49.21 / 49.30 (+286.7%) |
| 27B short reasoning, MTP | 19.94 | 75.42 | 76.00 / 76.24 (+281.1%) | 79.48 / 79.74 (+298.6%) |
| 27B 32K prose, no speculation | 6.75 | 26.13 | — | 27.44 / 27.47 (+306.4%) |
| 27B 8K prose, no speculation | 6.82 | 27.38 | 27.41 / 27.44 (+301.9%) | 28.84 / 28.87 (+322.9%) |
| 35B 8K prose, DFlash2 adaptive | 84.66 | 94.88 | — | 94.88 / 94.90 (+12.1%) |
| 35B 8K prose, DFlash2 adaptive (indexed proposal head) | 85.24 | 97.97 | — | 97.67 / 97.62 (+14.6%) |
| 35B short reasoning, DFlash2 adaptive | 181.74 | 201.20 | — | 201.35 / 201.38 (+10.8%) |
| 35B short reasoning, DFlash2 adaptive (indexed proposal head) | 182.35 | 196.58 | — | 196.07 / 196.11 (+7.5%) |

The 27B donor benchmark uses the same source weights and the 90% target on the two 8K prose blocks. Its fresh MTP reference comes from the first guard. The 35B donor uses different weights. [Donor provenance and candidate shares](decode-300.json)

The fresh 27B MTP donor averaged 52.78 client tok/s. The 90% threshold is 47.50 tok/s. The two-block results place v8 at 88.6%, v9 at 89.3%, v11 at 93.2%, v12 at 95.0%, v13 at 92.9%.

## Fresh stock and clean v8 decode

The card ran at its existing 150 W power limit. The prose rate is the arithmetic mean of two distinct 8K prompt blocks. The same short reasoning question uses 80 prompt tokens on 27B and 92 on 35B. Each completed request generated 300 tokens. The client counts 299 decode intervals from the first visible content or reasoning delta to stream completion. The engine uses the same numerator and its logged decode time. Both exclude prefill. [Independent 27B donor token proof](diagnostics.json)

| Model, workload and mode | Stock client | Previous patch client | Measured build | Client / engine tok/s | Client change vs stock | Donor client / candidate share |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 27B 8K prose, MTP | 12.73 | 13.01 | Clean v8 | 46.77 / 46.84 | +267.5% | 52.78 / 88.6% |
| 27B reasoning, MTP | 19.94 | — | Clean v8 | 75.42 / 75.63 | +278.2% | 83.58 / 90.2% |
| 27B 8K prose, MTP adaptive | 12.68 | — | Clean v8 | 46.94 / 47.02 | +270.4% | 52.78 / 88.9% |
| 27B 8K prose, DFlash2 | 12.05 | 11.40 | Clean v8 | 36.45 / 36.47 | +202.6% | 59.33 / 61.4% |
| 27B 8K prose, DFlash2 adaptive | 11.64 | — | Clean v8 | 37.90 / 37.93 | +225.6% | — |
| 27B 8K prose, no speculation | 6.82 | 6.85 | Clean v8 | 27.38 / 27.40 | +301.4% | 32.04 / 85.4% |
| 35B 8K prose, DFlash2 adaptive | 84.66 | 67.92 | Clean v8 | 94.88 / 94.88 | +12.1% | 113.83 |
| 35B reasoning, DFlash2 adaptive | 181.74 | 168.19 | Clean v8 | 201.20 / 201.23 | +10.7% | 304.26 |
| 35B 8K prose, DFlash2 fixed | 72.48 | 67.40 | Clean v8 | 69.63 / 69.64 | -3.9% | — |
| 35B reasoning, DFlash2 fixed | 196.32 | 180.47 | Clean v8 | 190.32 / 190.34 | -3.1% | — |
| 35B 8K prose, no speculation | 73.28 | 73.42 | Clean v8 | 94.87 / 94.88 | +29.5% | 105.46 |
| 35B reasoning, no speculation | 74.94 | 75.11 | Clean v8 | 97.04 / 97.05 | +29.5% | 115.98 |
| 35B 8K prose, DFlash2 adaptive indexed head | 85.24 | — | Clean v8 | 97.97 / 97.98 | +14.9% | — |
| 35B reasoning, DFlash2 adaptive indexed head | 182.35 | — | Clean v8 | 196.58 / 196.61 | +7.8% | — |
| 27B 32K prose (one block), no speculation | 6.75 | — | Clean v8 | 26.13 / 26.15 | +286.9% | — |
| 35B 32K prose (one block), no speculation | 72.37 | — | Clean v8 | 93.25 / 93.26 | +28.9% | — |

The first clean GPU window ran fresh donor 27B MTP and 35B DFlash2 measurements on both 8K prose blocks and the short reasoning question. Other donor rows come from the previous guarded campaign. The 27B qualification target uses the two 8K prose blocks. [Request provenance and binary hashes](decode-300.json)

Prompt-token hashes matched on 8 of 8 distinct model and request-body pairs with both release arms. For the 27B donor's 8K prose blocks, 2 of 2 offline donor token sequences matched the release prompts. The independent donor parser also reproduced the release’s 80 short-question IDs. The 35B donor rows provide matched HTTP bodies and token counts. [Token digests by request body](decode-300.json) · [27B donor parser proof](diagnostics.json)

The first guard restored the service. These validation stages returned a nonzero status — suspend, ops. [Stage exit codes](decode-300.json)

Two v8 operation checks failed. The three-token minimum-workspace NVFP4 projection returned zero for a reference value near −0.000040. The original SwiGLU reference fixture allocated 256 bytes of scratch for a 256-token GEMM and raised `std::bad_alloc`. V9 changes the projection fallback used at minimum scratch and v11 corrects the test’s workspace sizing. [Original failure logs and subsequent controls](diagnostics.json)

On 35B, the full-head adaptive verifier accepted 231 of 683 proposed prose tokens (33.8%) and 230 of 315 proposed reasoning tokens (73.0%). These workloads generated 1.63 and 4.35 output tokens per speculative round, respectively. [Per-request counters](decode-300.json)

On the two prose blocks, 0 of two 27B MTP completions and 0 of two 35B adaptive DFlash2 completions matched stock byte for byte. The teacher-forced measurements below compare logits at identical decode tokens even after a free-running response diverges. [Completion hashes](decode-300.json)

With fixed width seven, 35B needed 305 stock rounds and 318 patched rounds for the two prose completions. Their logged decode times averaged 27.05 and 27.03 ms per round. The free-running trials accepted 292 and 280 draft tokens. [Fixed-width request counters](decode-300.json)

The 35B indexed proposal head changed adaptive client throughput by +3.3% on 8K prose and -2.3% on the short question relative to the full head. The two table rows use separate stock controls with their matching head setting. [Exact flags and timings](decode-300.json)

Stock and patched rows share the request bodies, release weights, device profile, single-sequence concurrency and KV settings. Dashes denote missing measurements for that build and mode. The 27B donor uses an independently repacked version of the same source weights and its archived serving configuration. The 27B donor DFlash2 profile uses BF16 recurrent state and the release uses FP32. The donor MTP profile reports adaptive verification with a maximum of three drafts. The primary release MTP run uses fixed K3. The separate adaptive MTP and DFlash2 comparisons allow the release to vary verification width. The 35B donor uses the neroued pack with an embedded table. The 35B release DFlash2 runs use WaveCut weights with an attached drafter and an external IQ4_NL table in RAM. The 27B donor share is the candidate mean divided by the donor mean for the same prompt blocks and speculation mode, with a qualification target of 90%. The different 35B weights preclude that ratio. Per-request hashes, prompt and output counts, client and engine timings, speculation counters, executable digests, and exact arguments are in the evidence. [300-token measurements](decode-300.json) · [Artifact provenance](../artifact-provenance.json)

The historical donor campaign reported 53.52 tok/s with 27B MTP and 59.40 with DFlash2 on its 8K prose workload. Its 35B DFlash2 result on that workload was 113.67 tok/s. The separate short reasoning workload has a different acceptance rate. [Archived benchmark and commands](../donor-reference.json)

## Development measurements

Each cell gives mean client tok/s for a 300-token request, with two cold blocks for the 8K cells. Separate binaries isolate the effects of activation normalization, FP8 dispatch and the 35B draft policy.

| 27B trial | MTP 8K | DFlash2 8K | No speculation 8K |
| --- | ---: | ---: | ---: |
| 27B packed NVFP4 | 12.46 | 9.55 | 8.20 |
| 27B packed NVFP4 and FP8 | 11.51 | 8.90 | 7.65 |
| 27B normalized NVFP4 and packed FP8 | 43.04 | 36.00 | 25.26 |
| 27B normalized NVFP4 | 33.25 | — | — |
| 27B normalized NVFP4 and FP8 | 32.90 | — | — |
| 27B packed FP8 attention and narrow Q4/Q8 proposal projections | 46.67 | 36.43 | 27.25 |
| 27B packed FP8 with narrow Q4/Q8 proposal projections | 45.15 | — | — |

The separate 27B MTP width sweep used the same two prose prompts with the combined attention and proposal projection trial.

| Fixed draft width | Client tok/s | Engine tok/s | Accepted / drafted |
| ---: | ---: | ---: | ---: |
| 2 | 47.13 | 47.39 | 300 / 591 |
| 3 | 46.67 | 47.03 | 313 / 846 |
| 4 | 47.29 | 47.55 | 329 / 1066 |

| 35B trial | Adaptive 8K | Adaptive reasoning | Fixed 8K | Fixed reasoning |
| --- | ---: | ---: | ---: | ---: |
| 35B fixed proposal geometry | 66.87 | 163.88 | 66.59 | 179.14 |
| 35B width and GPU follow-up | 81.63 | 169.44 | — | — |
| 35B width and GPU follow-up (indexed proposal head) | 86.13 | 181.43 | — | — |
| 35B verification width and narrow Q8/BF16 projections | 94.84 | 188.53 | — | — |
| 35B verification width and narrow Q8/BF16 projections (indexed proposal head) | 88.89 | 187.86 | — | — |
| 35B single-sequence verification width | 83.88 | 171.37 | — | — |
| 35B verification width and uniform narrow Q8/BF16 reductions | 92.93 | 198.33 | — | — |

## Why the 27B packed kernel slowed down

The loader packed 56 gate/up and 56 down matrices. CUDA instrumentation confirmed that the packed projections ran. During a 16-token request, 34 of 96 sampled down-projection activation rows at width four had over 32 values that could not be represented exactly in FP16. They triggered a scalar recomputation over all 17,408 inputs. Eleven of 44 timed down projections took over 1.5 ms. Mean device time was 2.59 ms and the median was 0.118 ms. Applying the proposed power-of-two scale to the same copied BF16 rows left at most one correction per row. The JSON separates the measured request from startup warmup. [Dispatch and operation diagnostics](diagnostics.json)

The isolated operation test reads the first matching real NVFP4 gate/up and down tensors, supplies ordinary deterministic BF16 inputs, and times 80 operations per width after warmup. At width four the stock gate/up and down operations took 1,148 and 842 µs. The normalized packed operations took 132 and 133 µs. At those times the 56 pairs cost 14.85 ms per target pass. At the raw preview’s observed 2.23 tokens per MTP round, 50 tok/s requires 44.63 ms per round. The remaining 29.78 ms must cover drafting, attention, other projections, the output head and host overhead. This is an operation-level budget. [Per-width measurements](diagnostics.json)

After normalization, the 27B MTP decode-only CUDA trace attributed 25.2% of kernel time to the FP8 GDN input projection, 24.0% to two FP8 projection kernels and 6.4% to FP8 SwiGLU. The two NVFP4 gate/up and down kernels averaged 149 and 107 µs. [Nsight kernel summary](diagnostics.json)

With the subsequent packed FP8 projection trial, the remaining generic FP8 projection accounted for 15.4% of CUDA kernel time. The generic Q8 and Q4 kernels contributed another 7.2% and 6.2%, respectively. The narrow Q4/Q8 proposal and packed attention trials in the table target these costs. [Second decode-only trace](diagnostics.json)

The packed FP8 GDN fixture reproduced a width-four mismatch between snapshot and record outputs when their scratch capacities differed. The corrected fixture exercises both capacities and passes the snapshot, record and history checks. [Before and after operation logs](diagnostics.json)

The supplementary operation checks record the expected failures of the pre-fix minimum-workspace route and its stock control, the corrected NVFP4 result, and direct timings of the FP8 vocabulary projection. [Operation timings, sampled logits and exit codes](diagnostics.json)

On the real 248,320-row FP8 vocabulary head, the width-four operation took 3.275 ms with the row-major weight and 1.576 ms with packed weights. At 128 columns, the same trial took 27.16 and 29.35 ms respectively. [Width, workspace and sampled-logit checks](diagnostics.json)

On the original implementation the shifted FP8 input reached the 16-byte-alignment rejection. The initial NVFP4 shifted-input fixture stopped at its own zero-capacity arena allocation before exercising the projection. The clean operation suites exercise both formats with a valid arena. [Negative controls and clean operation evidence](diagnostics.json)

## Why 35B adaptive verification lost accepted tokens

The controlled replay uses two fixed prompt and continuation ID sequences at offsets 0, 32 and 128. Each pair receives the same committed IDs and forced next-token anchor. On these six prefixes, the first three drafter logit columns matched exactly at proposal widths three and seven within each tested build. The stock and previous patch agreed on five of six three-token proposals. [Per-prefix features, target logits, drafter logits and digests](diagnostics.json)

On the graph-enabled first prose block, the previous adaptive policy verified zero draft tokens in 198 of 262 rounds. The trace identifies 119 distinct correct continuation positions where the planner had discarded a correct draft prefix. After removing that extra single-sequence width reduction, all 171 rounds verified at least one draft token. Across 170 shared prefix positions the two builds produced the same 376 comparable draft IDs. [Round histograms and matched prefix comparisons](diagnostics.json)

The narrow Q8/BF16 projection trial uses a different accumulation order. Its free-running output text matched the verification-width-only trial on 0 of three requests. The diagnostic file includes the corrected operation fixtures and the initial fixture failure. [Operation checks](diagnostics.json) · [Output text hashes](decode-300.json)

## Artifact-backed 27B suspend and resume

| Revision | Resident / suspended / resumed VRAM (MiB) | Cold output IDs | Held generation |
| --- | ---: | --- | --- |
| clean-v8 | 23,430 / 318 / 23,430 | 48 identical | Original metadata assertion failed (exit 1) |
| clean-v8 | 23,430 / 318 / 23,430 | 48 identical | HTTP 503 model_not_loaded, resume count 0 |
| clean-v11 | 23,430 / 318 / 23,430 | 48 identical | HTTP 503 model_not_loaded, resume count 0 |
| clean-v13 | 23,430 / 318 / 23,430 | 48 identical | HTTP 503 model_not_loaded, resume count 0 |

The first v8 harness incorrectly treated the engine’s auto-resume metadata as the registry hold bit and returned exit 1. Its VRAM transition, artifact reread and 48 output IDs all passed. The corrected harness sends a one-token generation while the registry holds the model asleep and requires HTTP 503 `model_not_loaded` with the resume counter unchanged before explicit resume. [Original and corrected observations](diagnostics.json)

## Teacher-forced decode logits

These probes feed the same 49 saved output IDs after one cold 8K prefill and capture the whole public vocabulary at 48 successive single-token decode steps. They report the top-ID agreement and relative L2 distance for identical model inputs. [Per-step comparisons and forced IDs](diagnostics.json) · [Reproduction steps](../../qualification/dflash-replay.md)

| Model | Comparison | Matching argmax / rows | Mean relative L2 | Worst relative L2 |
| --- | --- | ---: | ---: | ---: |
| 35B | stock / previous patch | 45 / 48 | 0.14252 | 0.4713 |
| 35B | stock / clean v8 | 46 / 48 | 0.12885 | 0.35152 |
| 35B | stock / clean v13 | 46 / 48 | 0.12885 | 0.35152 |
| 35B | previous patch / clean v8 | 44 / 48 | 0.10079 | 0.55536 |
| 35B | previous patch / clean v13 | 44 / 48 | 0.10079 | 0.55536 |
| 35B | clean v8 / clean v13 | 48 / 48 | 0 | 0 |
| 27B | stock / previous patch | 47 / 48 | 0.0089034 | 0.018672 |
| 27B | stock / clean v8 | 47 / 48 | 0.0088743 | 0.015586 |
| 27B | stock / clean v11 | 47 / 48 | 0.0088743 | 0.015586 |
| 27B | stock / clean v13 | 47 / 48 | 0.0089582 | 0.014489 |
| 27B | previous patch / clean v8 | 48 / 48 | 0.0082364 | 0.013614 |
| 27B | previous patch / clean v11 | 48 / 48 | 0.0082364 | 0.013614 |
| 27B | previous patch / clean v13 | 46 / 48 | 0.0087858 | 0.013975 |
| 27B | clean v8 / clean v11 | 48 / 48 | 1.6182e-07 | 3.0541e-07 |
| 27B | clean v8 / clean v13 | 46 / 48 | 0.0084979 | 0.011721 |
| 27B | clean v11 / clean v13 | 46 / 48 | 0.0084979 | 0.011721 |

## Reproduce

Build the stock release and apply the mail patch to a separate checkout using the native SM70 instructions. Use the 27B and 35B artifact checksums, the attached 35B drafter, and the repository prompt fixture. The service guard is specific to the qualification host. Each invocation needs a fresh evidence directory. [Build procedure](../../AGENTS.md) · [35B attachment and fixed-ID diagnostics](../../qualification/dflash-replay.md)

```bash
stock=.work/baseline
patched=.work/patched
artifact=.work/35b-qualification-dflash2.ninfer
python3 qualification/window.py .work/runs/repro-27b -- \
  python3 qualification/decode.py --stock "$stock" --patched "$patched" --cases \
    27b-stock-none 27b-patched-none 27b-stock-dflash2 27b-patched-dflash2 27b-volta-dflash2 27b-volta-none
python3 qualification/window.py .work/runs/repro-27b-mtp -- \
  python3 qualification/decode.py --stock "$stock" --patched "$patched" --short-reasoning --cases \
    27b-stock-mtp 27b-patched-mtp 27b-volta-mtp
python3 qualification/window.py .work/runs/repro-27b-adaptive -- \
  python3 qualification/decode.py --stock "$stock" --patched "$patched" --adaptive --cases \
    27b-stock-mtp 27b-patched-mtp 27b-stock-dflash2 27b-patched-dflash2
python3 qualification/window.py .work/runs/repro-35b-adaptive -- \
  python3 qualification/decode.py --stock "$stock" --patched "$patched" --dflash35 "$artifact" \
    --adaptive --cases 35b-stock-dflash2 35b-patched-dflash2
python3 qualification/window.py .work/runs/repro-35b-other -- \
  python3 qualification/decode.py --stock "$stock" --patched "$patched" --dflash35 "$artifact" \
    --cases 35b-stock-dflash2 35b-patched-dflash2 35b-volta-dflash2 \
      35b-stock-none 35b-patched-none 35b-volta-none
python3 qualification/window.py .work/runs/repro-35b-indexed -- \
  python3 qualification/decode.py --stock "$stock" --patched "$patched" --dflash35 "$artifact" \
    --adaptive --indexed-draft-head --cases 35b-stock-dflash2 35b-patched-dflash2
python3 qualification/window.py .work/runs/repro-long -- \
  python3 qualification/decode.py --stock "$stock" --patched "$patched" --long --cases \
    27b-stock-none 27b-patched-none 35b-stock-none 35b-patched-none
```

Measure the standalone 27B operations against the same built archives. Use the real 27B model as the first argument and a descriptive arm label as the second.

```bash
python3 qualification/build_qpn_microbench.py "$stock" .work/qpn-ops/stock
python3 qualification/build_qpn_microbench.py "$patched" .work/qpn-ops/patched --packed
model=/models/ninfer/qwen3_8_27b_nvfp4.v3.ninfer
python3 qualification/window.py .work/runs/repro-suspend -- python3 qualification/model_suspend.py --patched "$patched" --model "$model"
python3 qualification/window.py .work/runs/repro-qpn-stock -- .work/qpn-ops/stock "$model" stock
python3 qualification/window.py .work/runs/repro-qpn-patched -- .work/qpn-ops/patched "$model" patched
```
