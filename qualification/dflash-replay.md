# Reproduce the 35B DFlash2 comparisons

Use release builds for throughput and separately linked probes for diagnostics. The stock, previous and candidate arms must use the same target file with an attached drafter, external n-gram table, temperature, and device profile. The 35B donor uses different weights. The commands below run inside the existing PG500 qualification window.

Build the stock and candidate servers as described in `AGENTS.md`. The commands here use `.work/baseline` and `.work/patched` for those build directories and require Python 3.10 or later. The qualification host uses the following paths for the composed 35B model and its IQ4_NL table.

```bash
MODEL="$PWD/.work/35b-qualification-dflash2.ninfer"
TABLE=/models/ninfer/qwen4-35b-a3b-wavecut/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
```

The recorded artifact has SHA-256 `00a342b1cf4c6990e22dba9d593737b61c55c65728ed3d3ef14672cf2be9a30e`. To create it from the original WaveCut qualification model, use the target checkout's attachment tool and the archived RadixArk drafter. The attachment tool writes the output and a conversion manifest and verifies every copied base object and each added drafter object. Each new container receives a fresh artifact ID, so compare the per-object digests in its conversion manifest when recreating the weights. Run with the model conversion dependencies from the target release.

```bash
base=/models/ninfer/qwen4-35b-a3b-wavecut/Qwen4-35B-A3B-NVFP4-Abliterated-ninfer-v3.ninfer
draft=/models/ninfer/qwen4-35b-a3b-nvfp4-stock/source-763c554c71cddfb177471a2437292ce180ea009a/dflash2
PYTHONPATH="$PWD/.work/verified" python3 .work/verified/scripts/pods/attach_dflash2.py \
  --base "$base" --safetensors "$draft/model.safetensors" --config "$draft/config.json" \
  --matrix-format q8_0 --output "$MODEL"
```

## Identical continuation and logits

The first arm renders both archived 8K chat prompts, tokenizes them, and requests 300 greedy output IDs with the native `/completion` API. The runner saves the prompt IDs, continuation IDs and their digests in `references.json`. Each arm receives identical integer arrays made from the original prompt followed by 0, 32 or 128 saved continuation tokens. Each request recomputes the full prefix. The next eight generated IDs are free to diverge. A later run can pass the same `--references` file. The archived diagnostics contain the original integer arrays. Extract them to reproduce the same prefixes across builds. To compare ordinary release output and acceptance counters, use `--mode replay` with the normal server executables.

```bash
python3 -c 'import json, sys; print(json.dumps(json.load(sys.stdin)["35b_identical_prefixes"]["reference_token_arrays"]))' \
  < results/sm70-decode/diagnostics.json > .work/dflash-reference-ids.json
```

For `--mode features`, link a probe from each build. CUDA Graphs are disabled only in this mode. At each anchor, the probe captures the last four rows of five drafter input features and the target token's vocabulary logits. It proposes at K3 and K7 using the same reference next-token ID, recording raw logits for the first three draft columns, top IDs and confidence scores. The output folders use the supplied arm labels.

```bash
python3 qualification/build_dflash_probe.py .work/baseline .work/probes/stock/apps/ninfer-serve
python3 qualification/build_dflash_probe.py .work/patched .work/probes/patched/apps/ninfer-serve
python3 qualification/window.py .work/runs/35b-features -- \
  python3 qualification/dflash_replay.py --mode features --artifact "$MODEL" --table "$TABLE" \
    --references .work/dflash-reference-ids.json \
    --arm stock .work/probes/stock/apps/ninfer-serve --arm patched .work/probes/patched/apps/ninfer-serve
python3 qualification/compare_dflash_probe.py .work/runs/35b-features/features \
  --arms stock patched --output .work/runs/35b-features/comparison.json
```

The comparison script uses NumPy. Add another `--arm` when comparing an intermediate revision. The saved `proposals.json` contains the target's actual sampled ID and the forced diagnostic anchor separately.

## Adaptive verification widths

Use a fresh one-block chronology run for each width policy. This uses normal CUDA Graphs and the original chat fixture. Each request is capped at 300 output tokens. The probe records the width proposed and the width the engine verified for each round. Pass `--fixed` for fixed K7. Use the ordinary release binaries with `qualification/decode.py` for throughput.

```bash
python3 qualification/window.py .work/runs/35b-widths -- \
  python3 qualification/dflash_replay.py --mode rounds --blocks 1 --artifact "$MODEL" --table "$TABLE" \
    --arm stock .work/probes/stock/apps/ninfer-serve --arm patched .work/probes/patched/apps/ninfer-serve
rounds=.work/runs/35b-widths/rounds
python3 qualification/compare_dflash_rounds.py \
  "stock=$rounds/stock/block1-rounds.jsonl" "patched=$rounds/patched/block1-rounds.jsonl" \
  --output .work/runs/35b-widths/comparison.json
```

Each arm's `block1-rounds.jsonl`, `requests.jsonl` and `block1.json` identify the speculative round chronology and matching completed generation.

## Teacher-forced ordinary decode

The incremental probe records the public target logits for each model before a single fixed token is committed to the ordinary decode sequence. Run it with the qualification model and device-profile paths from `qualification/measure.py`. The first stock run saves one cold 8K prompt and the exact continuation IDs separately for 27B and 35B. Each measured request uses the same prompt and continuation for that model. Its first logit row comes from prefill and the next 48 come from single-token decode. The server uses one sequence, eager execution and temperature zero. The runner verifies the generated IDs, sampler purpose, advancing logical positions and vocabulary sizes.

```bash
python3 qualification/build_dflash_probe.py .work/baseline .work/incremental-stock/apps/ninfer-serve --incremental
python3 qualification/build_dflash_probe.py .work/patched .work/incremental-patched/apps/ninfer-serve --incremental
python3 qualification/window.py .work/runs/incremental -- \
  python3 qualification/incremental_decode.py \
    --arm stock=.work/incremental-stock/apps/ninfer-serve \
    --arm patched=.work/incremental-patched/apps/ninfer-serve
python3 qualification/incremental_decode.py --root .work/runs/incremental/incremental --compare stock patched
```

The comparison requires NumPy and runs on the CPU. Each model's `comparison.json` reports per-step relative logit L2, maximum absolute difference, cosine similarity, both greedy IDs and the log probabilities of the forced token. It reports the prefill row separately from the decode summary. Add a previous-build arm to distinguish changes introduced in the latest revision.
