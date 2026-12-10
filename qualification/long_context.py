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
MODE = {"27b": "mtp", "35b": "dflash2"}
WIDTH = {"27b": 3, "35b": 7}
ENGINES = {"stock": "ninfer-all", "volta": "ninfer-volta", "patched": "ninfer-volta-patch"}
CASES = ("27b-patched", "35b-stock", "35b-volta", "35b-patched", "27b-volta", "27b-stock")
WORK = measure.HERE.parent / ".work"


def configure(folder, model, arm, args):
    mode = MODE[model]
    width = WIDTH[model]
    if arm == "volta":
        binary, flags = decode.configure(folder, model, arm, "none", None)
        flags[flags.index("--spec") + 1] = mode
        flags += ["--draft-tokens", str(width), "--spec-length-policy", "adaptive",
                  "--proposal-head", "optimized" if model == "27b" else "full"]
    else:
        options = SimpleNamespace(stock=args.stock, patched=args.patched, dflash35=args.dflash35,
                                  adaptive=True, draft_tokens=width)
        binary, flags = decode.configure(folder, model, arm, mode, options)
    flags[flags.index("--prefill-chunk") + 1] = "2048"
    if model == "35b":
        flags += ["--lookup-ngram", "8", "--lookup-draft-tokens", "7"]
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


def run(root, case, args, fixtures, rows):
    model, arm = case.split("-")
    folder = root / case
    folder.mkdir()
    binary, flags = configure(folder, model, arm, args)
    failures = {}
    print(f"Loading {ENGINES[arm]} {model}", flush=True)
    with measure.server(binary, flags, folder):
        for depth in args.depths:
            try:
                fixture = fixtures[model, depth]
                ids = fixture["ids"]
                digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
                if len(ids) != depth or digest != fixture["token_sha256"]:
                    raise ValueError(f"Bad fixture for {model} {depth}")
                if arm == "volta":
                    endpoint = "/v1/chat/completions"
                    body = fixture["body"]
                else:
                    endpoint = "/v1/completions"
                    body = {"model": "bench", "prompt": ids, "max_tokens": OUTPUT,
                            "seed": fixture["body"]["seed"], "temperature": 0, "stream": True}
                if body["max_tokens"] != OUTPUT:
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
                head = "optimized" if model == "27b" else "full"
                # The stock Qwen4Exp request counter labels DFlash2 as MTP.
                alias = (model, arm, reported) == ("35b", "stock", "mtp")
                row.update(model=model, engine=ENGINES[arm], arm=arm, depth=depth, backend=backend,
                           prefill_s=done["timings_seconds"]["prefill"],
                           decode_s=done["timings_seconds"]["decode"],
                           finish=done["result"]["finish_reason"],
                           client_decode_tps=(row["output"] - 1) / (row["wall_s"] - row["ttft_s"]),
                           speculative=speculation, endpoint=endpoint)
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
                if (row["prompt_tokens"], row["output"], row["backend"], row["finish"], row["tokens_sha256"]) != (
                        depth, OUTPUT, expected, "output_limit", digest):
                    raise ValueError(f"Generation or token proof mismatch at {folder / str(depth)}")
                cache_ok = row["cached"] >= depth - 512 if args.warm_cache else row["cached"] == 0
                if not cache_ok or row["cached"] + row["computed"] != depth:
                    raise ValueError(f"Cache mismatch at {folder / str(depth)}: {row['cached']} cached")
                if args.warm_cache and row["peak_decode_tps"] is None:
                    raise ValueError(f"No complete decode intervals at {folder / str(depth)}")
                if ((reported != expected and not alias) or not speculation["rounds"] or
                    (policy, startup["speculative_draft_window"], startup["proposal_head"]) !=
                        ("adaptive", WIDTH[model], head)):
                    raise ValueError(f"Speculation was not verified at {folder / str(depth)}")
                rows.append(row)
            except Exception as exc:
                failures[str(depth)] = str(exc)
                print(f"{case} {depth} failed: {exc}", flush=True)
    if failures:
        raise RuntimeError(json.dumps(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--depths", nargs="+", choices=DEPTHS, type=int, default=DEPTHS)
    parser.add_argument("--stock", type=Path, default=WORK / "stock-v5")
    parser.add_argument("--patched", type=Path, default=WORK / "decode-v14-final")
    parser.add_argument("--dflash35", type=Path, default=WORK / "35b-qualification-dflash2.ninfer")
    parser.add_argument("--fixtures", type=Path, default=measure.HERE / "long-context-prompts.json.gz")
    parser.add_argument("--warm-cache", action="store_true", help="prime each prompt and measure its repeat")
    args = parser.parse_args()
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
