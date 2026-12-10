# PG500 Volta prefill qualification

The project README compares cold and warm runs at 32K, 65K, and 128K with 1,000 output tokens. It records the current patched serving profiles alongside the retained stock and donor controls. [Long-context benchmark](../README.md#long-context-benchmark)

The 300-token decode measurements compare stock, patched and donor binaries on the PG500. [SM70 decode qualification](sm70-decode/carbon-review/README.md)

The newer configuration benchmarks compare chunk 2048 with 4096 on both models and the full and indexed DFlash2 proposal heads on 35B. [Configuration benchmarks](configuration-parity.md)

The tables below describe the retained v4 build. The SM70 fixes and their qualification evidence are recorded separately. [SM70 fix qualification](sm70-fixes/README.md)

Release `2026-12-09.1` on a 32 GiB Tesla PG500-216 at its existing 150 W limit. The stock and candidate used the same NVFP4 artifacts, CUDA 12.9 Release build settings, prompt token sequences and device profile. Each arm produced three cold runs at each length. Every request computed its full prompt. [Build and hardware](build.json) · [Model checksums](artifacts.sha256) · [Raw cold runs and effective settings](cold-runs.json)

## Speed acceptance

| Model | Prompt | Stock tok/s | Candidate tok/s | Gain | Matched Volta tok/s | Candidate / Volta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 27B | 8,192 | 319.8 | 883.1 | +176.2% | 956.0 | 92.4% |
| 27B | 32,768 | 296.3 | 806.6 | +172.2% | 860.6 | 93.7% |
| 35B | 8,192 | 2,210.1 | 3,130.1 | +41.6% | Unverified | — |
| 35B | 32,768 | 2,181.0 | 3,091.0 | +41.7% | Unverified | — |

The slowest candidate run exceeded the fastest stock run in all four comparisons. On 27B, both lengths cleared the 90% matched Volta threshold. The donor used a repack of the same source weights, identical token IDs, INT8 KV, FP32 recurrent state, chunk 2048, CUDA graphs and disabled speculation. The donor accepted the same chat request in every round. [Artifact provenance](artifact-provenance.json) · [Token digests](../qualification/donor-27b-tokens.json)

35B used the external IQ4_NL table in RAM in every timed run. Historical Volta reached 3,886 tokens/s at 8K and 3,344 at 32K with different model weights, an embedded table and different serving settings. A matched 35B ratio remains unverified. [Historical Volta results and commands](donor-reference.json)

The ranges and sample standard deviations below cover three runs per cell. TTFT is the mean client time to the first text or reasoning delta. Decode is the mean of (output tokens − 1) / logged decode seconds. Peak GPU memory is the maximum observed at 100 ms resolution. The machine-readable summary also contains each metric’s mean, range and sample standard deviation. [Statistical summary](speed.json)

| Model | Prompt | Engine | Prefill range, tok/s | Prefill SD | Mean TTFT, s | Mean decode, tok/s | Peak VRAM, MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 27B | 8,192 | Stock | 318.6–321.4 | 1.43 | 25.62 | 6.83 | 21,524 |
| 27B | 8,192 | Candidate | 881.5–885.6 | 2.19 | 9.28 | 6.83 | 21,514 |
| 27B | 8,192 | Volta | 955.5–956.9 | 0.85 | 8.58 | 32.09 | 31,946 |
| 27B | 32,768 | Stock | 295.6–297.1 | 0.74 | 110.60 | 6.76 | 21,524 |
| 27B | 32,768 | Candidate | 805.8–807.9 | 1.16 | 40.64 | 6.77 | 21,514 |
| 27B | 32,768 | Volta | 859.4–861.9 | 1.28 | 38.10 | 30.27 | 31,946 |
| 35B | 8,192 | Stock | 2,205.2–2,212.6 | 4.22 | 3.71 | 72.05 | 24,824 |
| 35B | 8,192 | Candidate | 3,123.6–3,133.6 | 5.64 | 2.62 | 71.98 | 24,816 |
| 35B | 32,768 | Stock | 2,178.3–2,182.6 | 2.30 | 15.03 | 70.68 | 24,824 |
| 35B | 32,768 | Candidate | 3,088.8–3,092.3 | 1.90 | 10.61 | 70.68 | 24,816 |

## GPU profiles

The Nsight cold traces used 8,192 input tokens, zero cached tokens and one output token. On 27B, the stock FP8 GDN input projection alone took 16.63 seconds, 65.3% of device kernel time. Routing it through the prepared half-precision GEMM and applying the GDN and paged dense-attention ports raised traced throughput from 320 to 880 tokens/s. The final trace spent most of its time in prepared GEMM.

On 35B, the initial sparse-attention and GDN ports raised traced throughput from 2,212 to 2,629 tokens/s. Sparse attention fell from 683 to 430 ms and GDN-related kernels from 482 to 119 ms. The largest remaining kernel was a BF16 projection. A fixed-scale hyper-connection implementation fell to 842 tokens/s because it recomputed too many rows. Scaling individual rows by powers of two before the prepared GEMM raised the final trace to 3,117 tokens/s. Both engines in this stock/candidate comparison loaded the same external IQ4_NL table into RAM. [Per-stage profiles](profiles/)

## Numerical results

All seven PG500 operation suites passed, including sparse cold/resumed attention, the dense INT8 prompt-scale suite, two-stage GDN recurrence, NVFP4 linear, FP8 GDN projection and its snapshot form, and hyper-connection against an FP64 oracle. The upstream tests skipped architecture-specific A8 cases on sm_70. Six test executables had identical bytes before and after the final, hyper-connection-only revision. The final hyper-connection executable was run separately. [Test logs](tests/) · [Executable hashes](test-binaries.sha256)

Each model scored 8,191 targets in a disjoint 8,192-token window. The scoring probe compared every vocabulary logit at predictor positions 127, 2047, 4095 and 8189. [Logit and perplexity results](quality.json)

| Model | Stock perplexity | Candidate perplexity | Logit RMSE across the four rows | Largest absolute logit difference |
| --- | ---: | ---: | ---: | ---: |
| 27B | 43.461552 | 43.468936 | 0.0120–0.0252 | 0.1216 |
| 35B | 39.016518 | 38.866261 | 0.0917–0.2067 | 1.3125 |

On 27B all four top IDs agreed. On 35B the first three agreed. At position 8189 stock scored token 8997 at 19.50 and token 4011 at 19.375. The candidate scored both at 19.50. The first-index tie break selected 4011. These differences are measured on the bundled corpus.

## Prefix cache and archived models

Both candidate servers used automatic host-cache sizing with a 4,096 MiB reserve. The table shows the host budget, observed occupancy, prefix hits and host-to-device transfer on the final replay. The two disjoint pressure requests each began with zero cached tokens. The restored branch generated the same text as the original branch. [Requests, capacities and transfer counters](cache.json)

| Model and cache | Host budget | Peak observed occupancy | Cached tokens, exact / branch / restored | Host-to-device on restore |
| --- | ---: | ---: | ---: | ---: |
| 27B hybrid, one device snapshot | 54.89 GiB | 1,689.19 MiB | 8,183 / 8,183 / 8,183 | 410.82 MiB |
| 35B native, one live sequence | 43.77 GiB | 1,008 MiB | 8,196 / 8,196 / 8,222 | 152.99 MiB |

The 27B hybrid cache reported 325 device block evictions. On 35B, both disjoint requests displaced the earlier conversation from its single live slot. Its host-to-device counter increased by 160,422,912 bytes when the branch returned.

The archived 27B IQ3_S profile loaded with RK8V4 and a 262,144-token limit. The archived 35B Q4_K_M profile loaded with INT8 and a 1,048,576-token limit. Both returned `READY.` with their archived settings. [Smoke-test commands and responses](archived-profiles.json)

## Service restoration

After qualification, llama-swap restored the original Qwen4 1M model and backend command. Its ready endpoint and a fresh request returning `READY` were verified. The retained candidate executable is recorded in the build manifest. [Service evidence](service-restoration.json) · [Build manifest](build.json) · [Reproduction instructions](../AGENTS.md)
