# SM70 review and 300-token decode experiments

The selected patch is v14 for native SM70. The model, prompt and speculative settings materially change decode speed. [Native build](build.json) · [Qualification](qualification.json)

All request timings below use one 150 W Tesla PG500-216 PCIe 32 GB, one active sequence and cold prefixes. The two prose blocks contain 8,192 prompt tokens on 27B and 8,203 on 35B. The reasoning question contains 80 and 92 prompt tokens, respectively. Every timed request finished at the 300-token limit with zero prefix-cache hits. Client decode speed covers the 299 intervals after the first streamed output. The JSON records separately include engine decode rate, prefill rate and time to first token. [Per-request measurements and launch flags](measurements.json)

The 27B DFlash2 source changes took 8K prose from 38.29 on v13 to 45.86 tok/s on v14 (+19.8%). For 35B DFlash2 with floor 0.5 applied to both revisions, v13 delivered 101.53 and v14 delivered 103.89 tok/s on the same two blocks (+2.3%). [Earlier and final native measurements](measurements.json)

On the matched 27B weights, use MTP K3 for 8K prose. It delivered 49.06 client tok/s, 91.0% of the archived donor’s 53.92. The donor used adaptive K3 and the release fixed K3. For the short reasoning question, fixed-K7 DFlash2 delivered 100.42 tok/s. On prose that mode delivered 45.86, 77.5% of the corresponding donor rate. [Matched requests and output digests](measurements.json)

On 35B, indexed-head MTP K2 with confidence floor 0.5 was fastest on 8K prose (114.68 client tok/s). Full-head adaptive DFlash2 K7 at floor 0.5 was fastest on the reasoning question (215.20 tok/s) and ran at 103.89 on 8K prose. The floor and proposal policy are serving settings. The stock-to-patch comparison below holds each setting constant. [Startup modes, acceptance counts and timings](measurements.json)

The archived 35B donor delivered 115.51 client tok/s on these two 8K prompts and 292.09 on the reasoning question. Its input IDs match the release. Its neroued weights, public head and PLE table differ from the release, so these rates are references. Within the selected release, adding floor 0.5 to adaptive full-head DFlash2 moved prose from 100.87 to 103.89 tok/s. At that floor it accepted 268 of 2,310 proposed tokens in 330 rounds across the two 8K requests. [Prompt and speculation evidence](measurements.json)

The follow-up matched both adaptive DFlash2 heads on the current build. The indexed head averaged 104.61 client tok/s at 8K and reached 101.88 at 32K. [Full and indexed head comparison](../../configuration-parity.md#35b-adaptive-dflash2-proposal-head)

## Matched stock-to-patch change

Both releases used the same model artifact, launch settings, device profile, HTTP request bytes and prompt token IDs in the final GPU window. The prose rates average two independent 300-token requests, and the reasoning rate covers one. The percentage uses the ratio of the mean client rates. [Request-by-request controls](measurements.json)

| Mode | Workload | Unpatched stock tok/s | Patched tok/s | Change |
|---|---|---:|---:|---:|
| 27B DFlash2 | 8K prose | 12.05 | 45.86 | +280.7% |
| 27B DFlash2 | short reasoning | 25.23 | 100.42 | +298.0% |
| 27B MTP | 8K prose | 12.66 | 49.06 | +287.7% |
| 27B MTP | short reasoning | 19.83 | 78.28 | +294.7% |
| 27B ordinary decode | 8K prose | 6.83 | 29.09 | +326.1% |
| 27B ordinary decode | short reasoning | 6.84 | 29.47 | +330.8% |
| 35B DFlash2 adaptive K7, floor 0.5 | 8K prose | 85.12 | 103.89 | +22.1% |
| 35B DFlash2 adaptive K7, floor 0.5 | short reasoning | 180.90 | 215.20 | +19.0% |
| 35B MTP K2 full head | 8K prose | 94.17 | 112.82 | +19.8% |
| 35B MTP K2 full head | short reasoning | 125.46 | 149.69 | +19.3% |
| 35B MTP K2 indexed head | 8K prose | 98.25 | 114.68 | +16.7% |
| 35B MTP K2 indexed head | short reasoning | 134.52 | 160.58 | +19.4% |
| 35B ordinary decode | 8K prose | 73.28 | 96.28 | +31.4% |
| 35B ordinary decode | short reasoning | 74.94 | 98.59 | +31.6% |

The earlier unpatched 27B ordinary-decode control measured 6.82 tok/s on these same 8K prose prompts. Its saved model, launch flags, device profile, HTTP bytes and input IDs also match the final ordinary-decode runs. [Historical stock controls](measurements.json) · [Earlier stock measurements](../README.md)

## Cold 300-token generation

### Selected native build and paired controls

| Serving profile or source change | Mode | 8K prose client tok/s | Short reasoning client tok/s |
|---|---|---:|---:|
| Donor | 35B DFlash2 | 115.51 | 292.09 |
| Selected release | 27B ordinary decode | 29.09 | 29.47 |
| Stock | 27B ordinary decode | 6.83 | 6.84 |
| Selected release | 35B ordinary decode | 96.28 | 98.59 |
| Stock | 35B ordinary decode | 73.28 | 74.94 |
| Selected release | 27B DFlash2 | 45.86 | 100.42 |
| Selected release | 27B MTP | 49.06 | 78.28 |
| Stock | 27B DFlash2 | 12.05 | 25.23 |
| Stock | 27B MTP | 12.66 | 19.83 |
| Donor | 27B DFlash2 | 59.16 | 124.50 |
| Donor | 27B MTP | 53.92 | 83.74 |
| Adaptive K7, full head, default confidence floor | 35B DFlash2 | 100.87 | 205.54 |
| Adaptive K7, probability floor 0.5 | 35B DFlash2 | 103.89 | 215.20 |
| K2, indexed head and floor 0.5 | 35B MTP | 114.68 | 160.58 |
| K2, full head, probability floor 0.5 | 35B MTP | 112.82 | 149.69 |
| Stock Adaptive K7, probability floor 0.5 | 35B DFlash2 | 85.12 | 180.90 |
| Stock K2, indexed head and floor 0.5 | 35B MTP | 98.25 | 134.52 |
| Stock K2, full head, probability floor 0.5 | 35B MTP | 94.17 | 125.46 |

### Cold 35B prose at the published input depths

These new requests use greedy generation, thinking disabled, and exactly 300 output tokens. All three servers received the same HTTP bodies. The donor CPU frontend and both release HTTP tokenizers supplied the input fingerprints. The 58-token task asks for a short story, and the 1,894-token task asks for a narrative based on field notes. The upstream short-prose result used 58 input and 256 output tokens. Its roughly 1.9K result averaged three requests with 1,870–1,945 input tokens and an unspecified output count. Our table has one request per depth and launch profile. The follow-up GPU window repeats the same weights and HTTP bodies on stock and patched indexed MTP and ordinary decode. The upstream HTTP prompts are unavailable. [Local prompt fixtures](../../../qualification/shorter-prose-35b.json) · [Prompt digests and output counters](measurements.json)

| Model and profile | 58 prompt tokens, client tok/s | 1,894 prompt tokens, client tok/s |
|---|---:|---:|
| Stock, full-head adaptive DFlash2 K7, floor 0.5 | 81.98 | 66.19 |
| Patched, full-head adaptive DFlash2 K7, floor 0.5 | 107.06 | 118.04 |
| Stock, indexed-head MTP K2, floor 0.5 | 94.34 | 109.16 |
| Patched, indexed-head MTP K2, floor 0.5 | 115.80 | 124.38 |
| Stock, ordinary decode | 75.05 | 74.23 |
| Patched, ordinary decode | 98.75 | 97.59 |
| Archived donor, neroued weights, full-head adaptive DFlash2 K7 | 128.80 | 143.87 |

Among the measured patched settings, the short story ran fastest with indexed-head MTP K2, floor 0.5 at 115.80 tok/s. The fastest setting for the field-notes task was indexed-head MTP K2, floor 0.5 at 124.38 tok/s. [Full paired evidence](measurements.json)

On each prompt, all three decoding modes returned byte-identical 300-token text within the patched release. The same held within unpatched stock. Stock and patched text differed on both prompts. [Output hashes](measurements.json)

The patched DFlash2 release accepted 130 draft tokens in 169 verification rounds for the short story and 161 in 137 rounds for the field-notes task. [Per-request counters](measurements.json)

The archived donor accepted 129 draft tokens in 166 verification rounds for the short story and 165 in 134 rounds for the field-notes task. [Per-request counters](measurements.json)

### Source and runtime experiments

| Serving profile or source change | Mode | 8K prose client tok/s | Short reasoning client tok/s |
|---|---|---:|---:|
| Combined 27B prototype | 27B DFlash2 | 44.38 | 98.55 |
| Packed head, Q4 top-k and grouped convolution | 27B DFlash2 | 43.86 | 97.43 |
| Packed public target head | 27B DFlash2 | 39.68 | 88.19 |
| Packed target head and Q4 top-k | 27B DFlash2 | 40.86 | 90.85 |
| Activation preparation only | 27B DFlash2 | 38.29 | 84.95 |
| Activation preparation only | 27B MTP | 49.35 | 78.61 |
| Combined 35B prototype | 35B DFlash2 | 96.22 | 203.72 |
| MoE activation preparation | 35B DFlash2 | 94.59 | 201.54 |
| Q6 full-head panel layout | 35B DFlash2 | 96.28 | 203.93 |
| Donor K7, BF16 state | 27B DFlash2 | 59.36 | 125.07 |
| Donor K7, FP32 state | 27B DFlash2 | 58.52 | 124.21 |
| Adaptive K7, full head, default confidence floor | 35B DFlash2 | 95.37 | 202.13 |
| Adaptive K7, probability floor 0.5 | 35B DFlash2 | 101.53 | 210.93 |
| Fixed K3 | 35B DFlash2 | 95.31 | 186.13 |
| Adaptive K7, CUDA spin | 35B DFlash2 | 95.01 | 201.90 |
| K2, full head, probability floor 0.5 | 35B MTP | 110.22 | 146.02 |
| v13 control | 27B DFlash2 | 38.29 | 84.85 |
| v13 control | 27B MTP | 49.22 | 78.41 |

### Corrected source and runtime trials

| Serving profile or source change | Mode | 8K prose client tok/s | Short reasoning client tok/s |
|---|---|---:|---:|
| BF16 QSA projection only | 35B DFlash2 | 96.67 | 192.08 |
| Separate drafter projections, shared activation preparation | 27B DFlash2 | 44.67 | 100.20 |
| Separate drafter projection and activation kernels | 27B DFlash2 | 44.85 | 100.25 |
| Narrow Q8 feature and joined QKV projections | 27B DFlash2 | 43.98 | 96.62 |
| final-long-short | 35B DFlash2 | 101.28 | 205.56 |
| Fused context projection | 27B DFlash2 | 44.47 | 98.48 |
| Fused context and warp-cooperative Q4 | 27B DFlash2 | 45.11 | 99.99 |
| Warp-cooperative Q8 gate/up | 27B DFlash2 | 44.77 | 98.81 |
| Warp-cooperative gate/up, fused context and Q4 top-k | 27B DFlash2 | 45.56 | 100.30 |
| Warp-cooperative Q4 top-k | 27B DFlash2 | 45.01 | 100.10 |
| Compact active-row activation preparation | 27B MTP | 46.22 | 73.40 |
| Compact active-row activation preparation | 27B ordinary decode | 27.06 | 27.32 |
| Paired activation scans | 27B MTP | 49.59 | 79.21 |
| Fixed-width activation preparation | 27B MTP | 49.44 | 78.94 |
| Clean build with guarded projection selection | 27B DFlash2 | 44.51 | 98.95 |
| Clean build with guarded projection selection | 27B MTP | 49.26 | 78.52 |
| Adaptive K7, probability floor 0.5 (original BF16-QSA path) | 35B DFlash2 | 103.93 | 216.25 |
| K2, indexed head and floor 0.5 (original BF16-QSA path) | 35B MTP | 114.73 | 160.48 |
| Sliding-window attention, widths 1–6 | 35B DFlash2 | 99.18 | 191.60 |
| Fixed K3 | 35B DFlash2 | 97.03 | 190.40 |
| Drafter sliding-window attention | 35B DFlash2 | 99.43 | 191.63 |
| Fixed K7 | 27B DFlash2 | 44.34 | 98.57 |
| Fixed K3 | 27B DFlash2 | 45.03 | 69.90 |
| Release fixed K3 | 27B MTP | 49.10 | 78.23 |
| Adaptive K3, CUDA spin | 27B MTP | 49.11 | 78.36 |
| Adaptive K7, full head, default confidence floor | 35B DFlash2 | 96.02 | 203.54 |
| Adaptive K7, probability floor 0.5 | 35B DFlash2 | 103.27 | 214.22 |
| Adaptive K7, floor 0.5, 3-token context match | 35B DFlash2 | 103.19 | 188.59 |
| Adaptive K7, 3-token context match, up to 5 copies | 35B DFlash2 | 95.16 | 176.70 |
| K2, indexed head and floor 0.5 | 35B MTP | 114.41 | 160.17 |
| K2, full head, probability floor 0.5 | 35B MTP | 112.50 | 149.39 |
| K2, indexed head, floor 0.5, 8-token context match | 35B MTP | 114.46 | 160.20 |
| Integrated narrow projection candidate | 27B DFlash2 | 45.84 | 100.74 |
| Integrated narrow projection candidate | 27B MTP | 49.35 | 78.74 |
| Adaptive K7, probability floor 0.5 (BF16-QSA trial) | 35B DFlash2 | 102.93 | 216.38 |
| K2, full head, probability floor 0.5 (BF16-QSA trial) | 35B MTP | 112.54 | 151.25 |

[Native build manifest](build.json) · [Executable hashes](binaries.sha256) · [Qualification record](qualification.json)


## Source review

Two read-only Gemini 4 Carbon High reviews identified the public target head and indexed proposal head on 27B, Q6 and Q8 projections on 35B, packed activation preparation, and sliding-window attention as places to investigate. The release decision uses end-to-end measurements of each tested change. [External review findings](review.md) · [Tested binaries and exact profiles](measurements.json)

The 27B trials isolated the public target head, Q4 proposal ranking, drafter projections and activation preparation. Packing the public head alone moved DFlash2 from 38.29 to 39.68 tok/s on 8K prose. The intermediate integrated build reached 44.38. Active-only activation preparation shortened the isolated K=17,408, T=1 preparation kernel from 17.81 to 6.59 µs but reduced MTP from 49.26 to 46.22 tok/s. The source change was rejected. [Individual source trials and operation checks](measurements.json)

At width eight with high finite inputs, the prior Q8 QKV reduction failed the FP64 check on column zero (relative error 1). The selected feature and joined QKV reduction passed the same input, FP64 samples and sentinel checks. The qualification includes a model-scale comparison for the inference path. [QKV operation controls](measurements.json)

35B kept its original BF16 QSA projection. Optimizing that projection changed both 8K completions in MTP and DFlash2 for little MTP gain. The Q6 panel stays on the full-head path where no indexed token gather reads it. With real token mentions the initial unguarded build reproduced the incompatible layout; the conditional loader served the same mention fixture. [Source review](review.md) · [Native operation checks and text digests](measurements.json)

The new 35B attention kernel applies to eligible standalone adaptive DFlash2 proposals after the 2,048-token ring fills. The initial crossing assertion failed on fixed K3. That path fuses its next proposal into the verification graph and kept the original attention kernel on both sides of the boundary. The final adaptive replay check exercised the standalone path. [Controlled graph replay](qualification.json)

The 3-token context lookup that could copy up to 5 tokens accepted 2 of 15 copied tokens over the two 8K blocks. On the reasoning question it accepted 14 of 65 and reduced throughput from 203.54 to 176.70 tok/s on the same intermediate binary. The profile with native indexed MTP and an 8-token match supplied zero lookup drafts on all three requests. The measured gain for that profile came from native MTP and the selected head. [Lookup counters and matched runtime trials](measurements.json)

## Numerical and service checks

27B scored 43.442224 perplexity over 8,191 identical targets. At 48 forced single-token decode steps, its greedy prediction matched stock 47/48 and v13 48/48. 35B scored 38.750944 perplexity over 8,191 identical targets. At 48 forced single-token decode steps, its greedy prediction matched stock 46/48 and v13 48/48. The maximum absolute v13-to-v14 difference over the 48 public logit rows was zero on both families. [Perplexity and full vocabulary comparisons](qualification.json)

Replaying identical DFlash2 inputs on the v13 and v14 production executables, 27B matched 48 of 48 generated IDs across 6 fixed prefix anchors, and 35B matched 48 of 48 generated IDs across 6 fixed prefix anchors. [Per-anchor IDs and speculation counts](measurements.json)

Both models passed cold, prefix reuse, branch, host-transfer, eviction and restore cache checks. In-process suspend/resume on 27B and cold restart across separate 35B server processes reproduced all 48 output IDs. The 35B Qwen4Exp engine supports the process-level reload check. [Lifecycle and cache results](qualification.json)

Two cold 1,894-token 35B requests crossed 2,048 while generating 300 tokens. Adaptive proposal graphs reused both cached executables between the requests. The first request recorded 76 short-ring and 67 full-ring launches. [Native graph records](qualification.json)

20 native operation suites passed. Compute Sanitizer reported zero errors in the sparse-attention run and the targeted first matching Q4 top-k, Q8 gate/up, and SWA kernel launches. The final service restoration produced READY on its original model and command. [Full operation, sanitizer and restoration records](qualification.json)


## Decode profiles

Nsight Systems started after the first streamed output. Node-level tracing changes execution time. Percentages below measure kernel GPU time within each captured slice. [Kernel names, calls, durations and capture digests](measurements.json)

| Trace | Heaviest kernel | Share of captured kernel time |
|---|---|---:|
| 27b-patched-dflash2 (8c80bca039) | `qpn_projection_kernel` | 23.7% |
| 35b-patched-dflash2-adaptive-minp0.5 (8c80bca039) | `small_project_kernel` | 11.1% |
| 27b-patched-dflash2 (d22a91c7b5) | `qpn_projection_kernel` | 16.9% |
| 27b-volta-dflash2 (348c065074) | `volta_gm_qpn` | 20.9% |
| 27b-patched-mtp (d22a91c7b5) | `qpn_projection_kernel` | 19.8% |
| 35b-patched-dflash2-adaptive (d22a91c7b5) | `small_project_kernel` | 10.6% |

The following rows group template instantiations of each kernel symbol in the final native graphs. Percentages use summed CUDA kernel time in the captured interval. [Every kernel and specialization](measurements.json)

| Model and mode | Kernel family | Share of GPU kernel time | Calls in slice | Mean µs/call |
|---|---|---:|---:|---:|
| 27B DFlash2 | `qpn_projection_kernel` | 59.6% | 16,139 | 112.3 |
| 27B DFlash2 | `qpn_prepare_kernel` | 6.6% | 16,517 | 12.2 |
| 27B DFlash2 | `causal_attention_small_t_sm70_i8_kernel` | 6.0% | 1,004 | 180.8 |
| 27B DFlash2 | `q8_row_projection` | 5.9% | 945 | 190.7 |
| 35B DFlash2 | `q8_row_projection` | 15.7% | 20,580 | 21.8 |
| 35B DFlash2 | `moe_decode_up_kernel` | 14.4% | 11,760 | 35.1 |
| 35B DFlash2 | `small_project_kernel` | 13.3% | 2,058 | 185.0 |
| 35B DFlash2 | `moe_decode_down_rows_kernel` | 8.8% | 5,880 | 42.8 |

In the v13 traces, 27B MTP packed projection kernels accounted for 68.6% of recorded GPU kernel time and their activation preparation for 7.0%. On 27B DFlash2 the corresponding shares were 46.0% and 5.0%, with another 12.1% in split-K Q8 projection and 6.6% in narrow Q8 SwiGLU. The retained donor spent 70.1% on its packed projection kernels during the DFlash2 trace. The 35B Q6 full-head kernel accounted for 10.6% of its captured kernel time. Each trace covers a different slice of its request. [Kernel timing evidence](measurements.json)

## Remaining decode cost and next experiments

On 27B DFlash2, v14 needed 272 rounds for the two 8K prose requests versus 263 on the same-weight donor. Dividing engine decode time by measured rounds gives 48.01 versus 38.40 ms per round. Packed NVFP4 gate/up and down alone consumed 17.2% and 13.1% of the final trace. In an isolated trial with the active-row activation layout, reducing the compute block from 16 to 8 warps shortened the width-eight gate/up median from 195.39 to 178.88 µs. Other widths and the down projection lost speed. The next test is a width-eight gate-only dispatch on the final activation layout, with matched numerical checks and the same 300-token requests. [Kernel launch configurations, counters and operation timings](measurements.json)

On 35B, full-head DFlash2 at floor 0.5 took 330 rounds at 17.45 ms per round on 8K prose. The different-weight donor took 321 at 16.11 ms. The routed NVFP4 expert up and down kernels accounted for 11.0% and 8.8% of summed kernel time, with 5,880 launches each. Q8 projections accounted for another 15.7% and the full Q6 vocabulary head for 11.1%. Test the donor’s 128-thread, four-warp tiling on the routed expert pair at the observed two- and four-token widths. Replaying identical eight-expert selections, weights and activations would isolate kernel latency before measuring another complete request. [Final trace and request timings](measurements.json) · [Donor kernel design](https://github.com/drcain1/ninfer-volta/blob/ccad49ba1236aeff0fc82e5d806bde1aa9250775/README.md)

## Serving configurations

All primary runs used one active sequence and CUDA Graphs. The release used a 40,960-token capacity, INT8 KV for 27B and FP8 KV for 35B. It kept all 35B KV positions and experts on the GPU and the 10,986 MiB external lookup table in RAM. The archived donor reserved device context automatically, with configured limits of 196,608 on 27B and 262,144 on 35B, and used a 10.7 GiB host table on 35B. The 27B donor DFlash2 run used BF16 recurrent state. Changing just that donor setting to FP32 moved its 8K prose mean from 59.36 to 58.52 tok/s. On the release, adopting donor-style adaptive K3 and CPU spin moved 27B MTP from 49.10 to 49.11 tok/s. In the v13 35B capture, 1,114 explicit host-to-device copies moved 3.28 MiB in 1.91 ms across a slice with 3.10 seconds of GPU kernel time. The launch flags, startup placement and sampled peak VRAM are recorded per arm. [Runtime profiles and measurements](measurements.json)

## Donor comparison

With 27B MTP, the initial patched build (v13) needed 283 rounds over two 300-token prose completions and the donor needed 285. Mean time per round was 43.03 ms and 39.72 ms, respectively. For 27B DFlash2, v13 took 57.41 ms per round versus the donor’s 38.29 ms, with 273 and 263 rounds. On 35B full-head adaptive DFlash2, v13 needed 364 rounds at 17.29 ms and the donor needed 323 at 16.25 ms. Acceptance and round time both affect throughput on this workload. [Measured counters, startup configuration and VRAM](measurements.json)

The retained 35B donor frontend produced exactly the same input token IDs as the release for both 8K prose requests and the reasoning question. Both families parsed their own 35B artifacts. The release 35B dispatcher declined the donor artifact, and the donor DFlash2 loader rejected the release artifact. The donor uses the original neroued target with an embedded NF4 table. The release uses WaveCut abliterated weights and a separate IQ4_NL table. The local 27B donor and release packs both name the same Qwen3.8-27B source weights and recipe. The donor publication’s separate 104.8 tok/s at 1K used the Swift 1.5 OrcaRouter checkpoint, 256 output tokens, a 232K context limit and a 170 W board. [CPU probes and prompt hashes](measurements.json) · [Published donor configuration](https://github.com/drcain1/ninfer-volta/blob/ccad49ba1236aeff0fc82e5d806bde1aa9250775/README.md#benchmarks)

The donor’s published 35B V100 sweep used a four-lane server, greedy full-head adaptive DFlash2 up to K7, FP8 KV and FP32 recurrent state. At its reported 877.5 MHz memory clock, short prose measured 92.7 tok/s (58 input, 256 output), reasoning 177.3 (116/512), and code copy-edit 236.2 (180/180). Two longer-context results were 147.0 tok/s at 1.9K and 185.3 at 15K. The publication gives categories, lengths and generation settings. The message bodies, token IDs and scripts for those specific HTTP requests are absent from both cited source trees. Its 1053 MHz comparison also used another revision and host-resident PLE. The cold 300-token local runs use fully recorded inputs. [Donor benchmark](https://github.com/drcain1/ninfer-volta/blob/ccad49ba1236aeff0fc82e5d806bde1aa9250775/README.md) · [v13 benchmark and prior stock controls](../README.md)

## Reproduce the cold controls

From the repository root, use the guard and artifact paths described in the previous qualification. Use a distinct evidence directory for each invocation. The runner checks the 300-token output limit, speculative backend, computed input count and empty prefix cache. The JSON command records contain the exact flags and binary hashes for the exploratory variants. [Build and GPU prerequisites](../../../AGENTS.md) · [Per-request flags and evidence](measurements.json)

```bash
python3 qualification/window.py .work/runs/replay-27b -- \
  python3 qualification/decode.py --patched .work/decode-v14-final --stock .work/stock-v5 --short-reasoning \
    --cases 27b-stock-mtp 27b-patched-mtp 27b-volta-mtp 27b-stock-dflash2 27b-patched-dflash2 27b-volta-dflash2
python3 qualification/window.py .work/runs/replay-35b -- \
  python3 qualification/decode.py --patched .work/decode-v14-final --adaptive --cases 35b-patched-dflash2
python3 qualification/window.py .work/runs/replay-35b-donor -- \
  python3 qualification/decode.py --cases 35b-volta-dflash2
python3 qualification/window.py .work/runs/replay-35b-mtp-2 -- \
  python3 qualification/decode.py --patched .work/decode-v14-final --stock .work/stock-v5 \
    --model-35b .work/35b-qualification-dflash2.ninfer --draft-tokens 2 --draft-min-p 0.5 \
    --cases 35b-stock-mtp 35b-patched-mtp
python3 qualification/window.py .work/runs/replay-35b-indexed-mtp-2 -- \
  python3 qualification/decode.py --patched .work/decode-v14-final --stock .work/stock-v5 \
    --model-35b .work/35b-qualification-dflash2.ninfer --indexed-draft-head \
    --draft-tokens 2 --draft-min-p 0.5 --cases 35b-stock-mtp 35b-patched-mtp
python3 qualification/window.py .work/runs/replay-35b-swa-crossing -- \
  python3 qualification/swa_graph_crossing.py --build .work/decode-v14-final \
    --model .work/35b-qualification-dflash2.ninfer
python3 qualification/window.py .work/runs/replay-35b-dflash2-floor -- \
  python3 qualification/decode.py --patched .work/decode-v14-final --stock .work/stock-v5 \
    --model-35b .work/35b-qualification-dflash2.ninfer --adaptive --draft-tokens 7 --draft-min-p 0.5 \
    --cases 35b-stock-dflash2 35b-patched-dflash2
python3 qualification/window.py .work/runs/replay-35b-shorter -- \
  python3 qualification/decode.py --patched .work/decode-v14-final --stock .work/stock-v5 \
    --model-35b .work/35b-qualification-dflash2.ninfer --adaptive --draft-tokens 7 --draft-min-p 0.5 \
    --shorter-prose-only --cases 35b-stock-dflash2 35b-patched-dflash2
python3 qualification/window.py .work/runs/replay-35b-donor-shorter -- \
  python3 qualification/decode.py --shorter-prose-only --cases 35b-volta-dflash2
python3 qualification/window.py .work/runs/replay-35b-mtp-shorter -- \
  python3 qualification/decode.py --patched .work/decode-v14-final --stock .work/stock-v5 \
    --model-35b .work/35b-qualification-dflash2.ninfer --indexed-draft-head --draft-tokens 2 \
    --draft-min-p 0.5 --shorter-prose-only --cases 35b-stock-mtp 35b-patched-mtp
python3 qualification/window.py .work/runs/replay-35b-ordinary-shorter -- \
  python3 qualification/decode.py --patched .work/decode-v14-final --stock .work/stock-v5 \
    --model-35b .work/35b-qualification-dflash2.ninfer --shorter-prose-only --cases 35b-stock-none 35b-patched-none
```

Rebuild the archived 35B host tokenizer probe against the donor build and its packaged runtime to verify the two shorter prose prompt digests. The same fixture is used by the HTTP runner. [Donor token verification](../../../qualification/donor_tokens.py)

```bash
python3 qualification/donor_tokens.py /models/ninfer-all/bench-runs/ninfer-volta-20261208/build \
  /models/engine/drcain1-ninfer-volta/runtime/ccad49b-no-k8v4 \
  /models/engine/drcain1-ninfer-volta/artifacts/qwen4_35b_a3b.ninfer --shorter-prose-35b
```
