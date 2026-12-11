#!/usr/bin/env python3
"""Cold and warm-cache generation on the production speculation profiles."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import decode
import measure


DEPTHS = (131072, 32768, 65536)
OUTPUT = 1000
COPY_OUTPUT = 512
COPY_PADDING_MARKER = "NINFER_COPY_BENCHMARK_PADDING"
COPY_PADDING_START = 64  # Skip the original prompt's opening chat markers.
MODE = {"27b": "mtp", "35b": "dflash2"}
WIDTH = {"27b": 3, "35b": 7}
ENGINES = {"stock": "ninfer-all", "volta": "ninfer-volta", "patched": "ninfer-volta-patch"}
CASES = ("27b-patched", "35b-stock", "35b-volta", "35b-patched", "27b-volta", "27b-stock")
DEFAULT_CASES = tuple(case for case in CASES if case != "35b-volta")
COPY_CASES = ("35b-patched", "27b-patched")
WORK = measure.HERE.parent / ".work"
Q4_DFLASH35 = measure.Q4 / "Qwen4-35B-A3B-UD-Q4_K_M-DFlash2-Q8_0-ninfer-v3.ninfer"


def configure(folder, model, arm, args):
    mode = MODE[model]
    width = WIDTH[model]
    if arm == "volta":
        binary, flags = decode.configure(folder, model, arm, "none", None)
        flags[flags.index("--spec") + 1] = mode
        flags += ["--draft-tokens", str(width), "--spec-length-policy", "adaptive",
                  "--proposal-head", "optimized" if model == "27b" else "full"]
        if args.copy and model == "27b":
            # The archived Messages preset otherwise penalizes repeated tokens.
            flags += ["--presence-penalty", "0"]
    else:
        options = SimpleNamespace(
            stock=args.stock, patched=args.patched, dflash35=args.dflash35, adaptive=True,
            draft_tokens=width,
            indexed_draft_head=model == "35b" and args.indexed_draft_head,
            draft_min_p=args.draft_min_p if model == "35b" else None,
        )
        binary, flags = decode.configure(folder, model, arm, mode, options)
    flags[flags.index("--prefill-chunk") + 1] = str(args.prefill_chunk)
    if kv_dtype := getattr(args, "kv_dtype", None):
        flags[flags.index("--kv-dtype") + 1] = kv_dtype
    if model == "35b":
        flags += ["--lookup-ngram", "8", "--lookup-draft-tokens", "7"]
    if args.copy and arm != "volta":
        flags.append("--assistant-prefill")
    if args.warm_cache:
        flags[flags.index("--no-prefix-reuse")] = "--prefix-reuse"
        flags += ["--stats-interval", "1s"] if arm == "volta" else ["--log-stats-interval-ms", "1000"]
    return binary, flags


def decode_intervals(events, done):
    """Take complete engine reporting intervals inside the measured decode."""
    end_ms = done["timestamp_unix_ms"]
    start_ms = end_ms - 1000 * done["timings_seconds"]["decode"]
    return [event for event in events if event["event"] == "throughput"
            and 0.95 <= event["interval_seconds"] <= 1.05
            and event["timestamp_unix_ms"] - 1000 * event["interval_seconds"] >= start_ms
            and event["timestamp_unix_ms"] <= end_ms]


def token_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def copy_messages():
    records = [
        f"def transform_{number}(value):\n    offset = {number + 17}\n"
        f"    return value * {number + 2} + offset\n\n"
        for number in range(96)
    ]
    source = "".join(records)
    seed = "".join(records[:2]) + "def transform_2(value):\n    offset = 19"
    user = (
        "Context for the file follows.\n\n" + COPY_PADDING_MARKER +
        "\n\nRepeat the following Python file exactly. Output only the file, with no "
        "explanation or Markdown fences. Preserve every space and newline.\n\n" + source
    )
    return source, [{"role": "user", "content": user}, {"role": "assistant", "content": seed}]


def copy_workload():
    """Render a source-copy request with a partially written assistant reply."""
    source, messages = copy_messages()
    seed = messages[-1]["content"]
    rendered = measure.call("/apply-template", {
        "model": "bench", "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": messages,
    })["prompt"]
    if not rendered.endswith(seed):
        raise ValueError("Copy prompt template did not preserve the assistant continuation")
    before, after = rendered.split(COPY_PADDING_MARKER)

    def tokenize(content, parse_special=True):
        return measure.call("/tokenize", {"model": "bench", "content": content,
                                          "parse_special": parse_special})["tokens"]

    source_ids = tokenize(source, False)
    seed_ids = tokenize(seed, False)
    if source_ids[:len(seed_ids)] != seed_ids:
        raise ValueError("Copy seed does not end on a source token boundary")
    expected_ids = source_ids[len(seed_ids):len(seed_ids) + COPY_OUTPUT]
    if len(expected_ids) != COPY_OUTPUT:
        raise ValueError("Copy source is shorter than the output window")
    expected = measure.call("/detokenize", {"model": "bench", "tokens": expected_ids})["content"]
    return tokenize(before), tokenize(after), expected


def run(root, case, args, fixtures, rows):
    model, arm = case.split("-")
    folder = root / case
    folder.mkdir()
    binary, flags = configure(folder, model, arm, args)
    kv_dtype = flags[flags.index("--kv-dtype") + 1]
    failures = {}
    donor_copy = args.copy and arm == "volta"
    output_limit = COPY_OUTPUT if args.copy else getattr(args, "output_tokens", OUTPUT)
    print(f"Loading {ENGINES[arm]} {model}", flush=True)
    with measure.server(binary, flags, folder):
        copy = copy_workload() if args.copy and arm != "volta" else None
        for depth in args.depths:
            try:
                fixture = (args.donor_copy if donor_copy else fixtures)[model, depth]
                ids = fixture["ids"]
                if len(ids) != depth or token_digest(ids) != fixture["token_sha256"]:
                    raise ValueError(f"Bad fixture for {model} {depth}")
                if copy is not None:
                    before, after, expected_copy = copy
                    padding_tokens = depth - len(before) - len(after)
                    if padding_tokens < 0 or padding_tokens + COPY_PADDING_START > depth:
                        raise ValueError(f"Copy source does not fit the {depth}-token fixture")
                    ids = before + ids[COPY_PADDING_START:COPY_PADDING_START + padding_tokens] + after
                digest = token_digest(ids)
                if donor_copy:
                    endpoint = "/v1/messages"
                    body = fixture["body"]
                    expected_copy = fixture["expected_copy"]
                elif arm == "volta":
                    endpoint = "/v1/chat/completions"
                    body = fixture["body"]
                else:
                    endpoint = "/v1/completions"
                    body = {"model": "bench", "prompt": ids, "max_tokens": output_limit,
                            "seed": fixture["body"]["seed"], "temperature": 0, "stream": True}
                if body["max_tokens"] != output_limit:
                    raise ValueError("Wrong output limit")
                print(f"Measuring {ENGINES[arm]} {model} at {depth:,} tokens", flush=True)
                if args.warm_cache:
                    prime = measure.request(folder, endpoint, {**body, "max_tokens": 8}, ids=ids,
                                            label=f"{depth}-prime", timeout=1800)
                    measure.save(folder / f"{depth}-prime.json", prime)
                row = measure.request(folder, endpoint, body, ids=ids, label=str(depth), timeout=1800)
                events = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
                done = [e for e in events if e["event"] == "request_done"][-1]
                startup = next(e for e in events if e["event"] == "server_start")["engine"]
                backend = startup["speculative_backend"]
                speculation = done["speculative"]
                reported = speculation["backend"]
                expected = MODE[model]
                policy = startup.get("speculative_length_policy", startup.get("mtp_policy"))
                indexed = model == "27b" or (arm != "volta" and args.indexed_draft_head)
                head = "optimized" if indexed else "full"
                # The stock Qwen4Exp request counter labels DFlash2 as MTP.
                alias = (model, arm, reported) == ("35b", "stock", "mtp")
                row.update(model=model, engine=ENGINES[arm], arm=arm, depth=depth, backend=backend,
                           prefill_s=done["timings_seconds"]["prefill"],
                           decode_s=done["timings_seconds"]["decode"],
                           finish=done["result"]["finish_reason"],
                           client_decode_tps=(row["output"] - 1) / (row["wall_s"] - row["ttft_s"]),
                           speculative=speculation, endpoint=endpoint)
                if args.copy:
                    row["sampling"] = done["request"]["sampling"]
                    generated_ids = done["result"].get("generated_token_ids")
                    if generated_ids and row["finish"] == "stop_token":
                        row["stop_token_id"] = generated_ids[-1]
                        # The archived donor includes its terminal token in the completion count.
                        row["client_decode_tps"] = max(0, row["output"] - 2) / (row["wall_s"] - row["ttft_s"])
                    row["copy"] = {
                        "expected_text_sha256": hashlib.sha256(expected_copy.encode()).hexdigest(),
                        "exact_match": row["text"] == expected_copy,
                        "matched_prefix_chars": len(os.path.commonprefix((row["text"], expected_copy))),
                        "expected_chars": len(expected_copy),
                        "rounds": speculation.get("ngram_rounds"),
                        "drafted_tokens": speculation.get("ngram_drafted_tokens"),
                        "accepted_tokens": speculation.get("ngram_accepted_tokens"),
                    }
                if args.warm_cache:
                    intervals = decode_intervals(events, done)
                    row["decode_intervals"] = [
                        {"seconds": e["interval_seconds"], "committed_tokens": e["tokens"]["committed_decode"]}
                        for e in intervals]
                    row["peak_decode_tps"] = max(
                        (e["committed_tokens"] / e["seconds"] for e in row["decode_intervals"]), default=None)
                measure.save(folder / f"{depth}.json", row)
                print(f"{case} {depth}: {row['prefill_tps']:.2f} prefill, {row['client_decode_tps']:.2f} "
                      f"client decode tok/s, {row['output']} output, {speculation['rounds']} rounds",
                      flush=True)
                if (row["prompt_tokens"], row["backend"], row["tokens_sha256"]) != (depth, expected, digest):
                    raise ValueError(f"Prompt or backend proof mismatch at {folder / str(depth)}")
                if (row["output"], row["finish"]) != (output_limit, "output_limit"):
                    raise ValueError(f"Generation or token proof mismatch at {folder / str(depth)}")
                cache_ok = row["cached"] >= depth - 512 if args.warm_cache else row["cached"] == 0
                if not cache_ok or row["cached"] + row["computed"] != depth:
                    raise ValueError(f"Cache mismatch at {folder / str(depth)}: {row['cached']} cached")
                if args.warm_cache and row["peak_decode_tps"] is None:
                    raise ValueError(f"No complete decode intervals at {folder / str(depth)}")
                if startup.get("prefill_chunk") != args.prefill_chunk:
                    raise ValueError(f"Unexpected prefill chunk at {folder / str(depth)}")
                if arm != "volta" and not startup["kv_cache"].startswith(kv_dtype):
                    raise ValueError(f"Unexpected KV type at {folder / str(depth)}: {startup['kv_cache']}")
                if ((reported != expected and not alias) or not speculation["rounds"] or
                    (policy, startup["speculative_draft_window"], startup["proposal_head"]) !=
                        ("adaptive", WIDTH[model], head)):
                    raise ValueError(f"Speculation was not verified at {folder / str(depth)}")
                if args.copy:
                    stats = row["copy"]
                    if not stats["exact_match"]:
                        raise ValueError(f"Copy output differs from the source at {folder / str(depth)}")
                    if model == "27b" and row["sampling"]["presence_penalty"] != 0:
                        raise ValueError(f"Unexpected presence penalty at {folder / str(depth)}")
                    if arm != "volta":
                        if not (stats["rounds"] and 0 < stats["accepted_tokens"] <= stats["drafted_tokens"]):
                            raise ValueError(f"No accepted n-gram drafts at {folder / str(depth)}")
                        print(f"{case} {depth}: {stats['accepted_tokens']}/{stats['drafted_tokens']} "
                              f"n-gram drafts accepted in {stats['rounds']} rounds", flush=True)
                rows.append(row)
            except Exception as exc:
                failures[str(depth)] = str(exc)
                print(f"{case} {depth} failed: {exc}", flush=True)
                if args.copy:
                    break
    if failures:
        raise RuntimeError(json.dumps(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES,
                        help="select engines and models; 35b-volta is an explicit historical run")
    parser.add_argument("--depths", nargs="+", choices=DEPTHS, type=int, default=DEPTHS)
    parser.add_argument("--stock", type=Path, default=WORK / "stock-v5")
    parser.add_argument("--patched", type=Path, default=WORK / "decode-v14-final")
    parser.add_argument("--dflash35", type=Path, default=Q4_DFLASH35,
                        help="35B release artifact shared by stock and patched")
    parser.add_argument("--fixtures", type=Path, default=measure.HERE / "long-context-prompts.json.gz")
    parser.add_argument("--prefill-chunk", type=int, default=2048,
                        help="prefill chunk size in tokens for all selected arms (default 2048)")
    head = parser.add_mutually_exclusive_group()
    head.add_argument("--indexed-draft-head", action="store_true",
                      help="use the indexed proposal head for the 35B release arms (default)")
    head.add_argument("--full-draft-head", action="store_false", dest="indexed_draft_head",
                      help="use the full proposal head for the 35B release arms")
    parser.set_defaults(indexed_draft_head=True)
    parser.add_argument("--draft-min-p", type=float, help="set the confidence floor for the 35B release arms")
    parser.add_argument("--kv-dtype", choices=("fp8", "int8"),
                        help="override release KV storage (default FP8 for 35B, INT8 for 27B)")
    parser.add_argument("--output-tokens", type=int, default=OUTPUT, help="prose output limit (default 1000)")
    parser.add_argument("--warm-cache", action="store_true", help="prime each prompt and measure its repeat")
    parser.add_argument("--copy", action="store_true",
                        help="measure a 512-token source copy")
    parser.add_argument("--donor-copy-fixtures", type=Path, nargs="+", default=(),
                        help="donor Messages requests from donor_tokens.py --long-context-copy")
    args = parser.parse_args()
    if args.cases is None:
        args.cases = COPY_CASES if args.copy else DEFAULT_CASES
    if args.output_tokens < 1:
        parser.error("--output-tokens must be positive")
    if args.output_tokens != OUTPUT and (args.copy or any(case.endswith("-volta") for case in args.cases)):
        parser.error("--output-tokens applies to release prose runs")
    if args.kv_dtype and any(case.endswith("-volta") for case in args.cases):
        parser.error("--kv-dtype applies to release arms")
    args.donor_copy = {}
    for path in args.donor_copy_fixtures:
        with gzip.open(path, "rt") as stream:
            args.donor_copy.update({(row["model"], row["target_prompt_tokens"]): row for row in json.load(stream)})
    if args.copy and any((case.split("-")[0], depth) not in args.donor_copy
                         for case in args.cases if case.endswith("-volta") for depth in args.depths):
        parser.error("donor copy cases require --donor-copy-fixtures for every selected model and depth")
    if args.prefill_chunk < 1:
        parser.error("--prefill-chunk must be positive")
    if args.draft_min_p is not None and not 0 <= args.draft_min_p <= 1:
        parser.error("--draft-min-p must be in [0, 1]")
    measure.LIMIT = 133120
    if args.warm_cache:
        os.environ["NINFER_PREFILL_ALIGN"] = "0"
    with gzip.open(args.fixtures, "rt") as stream:
        fixtures = {(row["model"], row["target_prompt_tokens"]): row for row in json.load(stream)}
    root = Path(os.environ["EVIDENCE"])
    shutil.copyfile(__file__, root / "runner.py")
    rows, failures = [], {}
    for case in args.cases:
        try:
            run(root, case, args, fixtures, rows)
        except Exception as exc:
            failures[case] = str(exc)
            print(f"{case} failed: {exc}", flush=True)
            measure.save(root / "failures.json", failures)
        measure.save(root / "measurements.json", rows)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
