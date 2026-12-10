#!/usr/bin/env python3
"""Measure 300-token cold streamed generations inside qualification/window.py."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen

import measure


ROOT = measure.HERE.parent
WORK = ROOT / ".work"
DONOR = measure.VOLTA / "runtime/ccad49b-no-k8v4/ninfer-serve-run"
DONOR_WEIGHTS = {"27b": "qwen3_8_27b_nvfp4.volta.ninfer", "35b": "qwen4_35b_a3b.ninfer"}
ARCHIVED = json.loads((ROOT / "results/donor-reference.json").read_text())["profiles"]
DEFAULT_CASES = (
    "27b-patched-none", "35b-volta-dflash2", "35b-patched-dflash2", "27b-volta-mtp",
    "27b-patched-mtp", "35b-stock-dflash2", "27b-stock-mtp", "27b-stock-none",
    "35b-stock-none", "35b-patched-none", "27b-volta-dflash2",
    "27b-patched-dflash2", "27b-stock-dflash2", "27b-volta-none", "35b-volta-none",
)


def configure(folder, model, arm, mode, options):
    if arm == "volta" and mode != "none":
        key = "volta-qwen4" if model == "35b" else "volta-27-" + mode
        flags = ARCHIVED[key]["argv"][1:].copy()
        flags[0] = str(measure.VOLTA / "artifacts" / DONOR_WEIGHTS[model])
        for flag, value in (("--model-id", "bench"), ("--port", str(measure.PORT)),
                            ("--request-log-jsonl", str(folder / "requests.jsonl"))):
            flags[flags.index(flag) + 1] = value
        return DONOR, flags
    flags = measure.bench_args(model, arm, folder, False)
    if arm == "volta":
        flags[0] = str(measure.VOLTA / "artifacts" / DONOR_WEIGHTS[model])
        if model == "35b":
            flags += ["--ple-placement", "host"]
        return DONOR, flags
    if arm not in ("stock", "patched"):
        raise ValueError(f"Unknown arm {arm}")
    if mode != "none":
        if mode not in ("mtp", "dflash2"):
            raise ValueError(f"Unknown speculative mode {mode}")
        flags[flags.index("--spec") + 1] = mode
        key = "volta-qwen4" if model == "35b" else "volta-27-" + mode
        reference = ARCHIVED[key]["argv"]
        flags[flags.index("--prefill-chunk") + 1] = reference[reference.index("--prefill-chunk") + 1]
        count = getattr(options, "draft_tokens", None) or reference[reference.index("--draft-tokens") + 1]
        flags += ["--draft-tokens", str(count),
                  "--full-draft-head" if model == "35b" and not getattr(options, "indexed_draft_head", False)
                  else "--lm-head-draft", "--vision"]
        if options.adaptive:
            flags.append("--adaptive-mtp")
        if getattr(options, "draft_min_p", None) is not None:
            flags += ["--draft-min-p", str(options.draft_min_p)]
    if model == "35b":
        artifact = getattr(options, "model_35b", None)
        if artifact is not None or mode == "dflash2":
            flags[0] = str((artifact or options.dflash35).resolve(strict=True))
    return getattr(options, arm).resolve() / "apps/ninfer-serve", flags


def trace_decode(binary, flags, folder):
    # Collect after the first SSE text, so preparation and prefill kernels are excluded.
    # Node-level tracing changes timings. Use the uninstrumented runs for throughput.
    sample = next(s for s in measure.FIX if s["depth"] == 8192 and s["block"] == 1)
    body = {**sample["prose"], "model": "bench", "max_tokens": 300}
    body.pop("ignore_eos", None)
    req = Request(measure.BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with measure.server(binary, flags, folder, profile=True, trace_graph_nodes=True) as session:
        with urlopen(req, timeout=600) as stream:
            for line in stream:
                if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                    choices = json.loads(line[5:]).get("choices", [])
                    if any(c.get("delta", {}).get("content") for c in choices):
                        break
            else:
                raise ValueError("No streamed content before tracing")
            subprocess.run(["nsys", "start", "--session=" + session, "--sample=none", "--cpuctxsw=none",
                            "--output=" + str(folder / "decode")], check=True, timeout=60)
            deadline = time.monotonic() + 3
            try:
                for line in stream:
                    if time.monotonic() >= deadline or line.strip() == b"data: [DONE]":
                        break
            finally:
                subprocess.run(["nsys", "stop", "--session=" + session], check=True, timeout=180)
            stream.read()
    events = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    done = next(e for e in events if e["event"] == "request_done")
    if done["result"]["completion_tokens"] != 300:
        raise ValueError(f"Incomplete decode trace at {folder}")
    with (folder / "kernel-summary.csv").open("w") as out:
        subprocess.run(["nsys", "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv",
                        str(folder / "decode.nsys-rep")], stdout=out, check=True, timeout=180)


def run_case(root, case, options):
    model, arm, mode = case.split("-")
    if options.adaptive:
        if arm == "volta" or mode not in ("mtp", "dflash2"):
            raise ValueError("--adaptive requires a release MTP or DFlash2 case")
        case += "-adaptive"
    if getattr(options, "indexed_draft_head", False):
        if model != "35b" or arm == "volta" or mode not in ("mtp", "dflash2"):
            raise ValueError("--indexed-draft-head requires release 35B MTP or DFlash2")
        case += "-indexed"
    if getattr(options, "draft_tokens", None) is not None:
        if arm == "volta" or mode not in ("mtp", "dflash2") or options.draft_tokens < 1:
            raise ValueError("--draft-tokens requires a positive width on release MTP or DFlash2")
        case += f"-k{options.draft_tokens}"
    if getattr(options, "draft_min_p", None) is not None:
        if model != "35b" or arm == "volta" or mode == "none" or not 0 <= options.draft_min_p <= 1:
            raise ValueError("--draft-min-p requires a probability on release 35B MTP or DFlash2")
        case += f"-minp{options.draft_min_p:g}"
    if getattr(options, "model_35b", None) is not None and (model != "35b" or arm == "volta"):
        raise ValueError("--model-35b applies to a release 35B case")
    shorter = {}
    if getattr(options, "shorter_prose_only", False):
        if model != "35b" or options.trace or options.long or options.short_reasoning:
            raise ValueError("--shorter-prose-only requires 35B and excludes other workload flags")
        fixtures = json.loads((measure.HERE / "shorter-prose-35b.json").read_text())
        shorter = {f["workload"]: f for f in fixtures}
        case += "-shorter-prose"
    folder = root / case
    folder.mkdir()
    binary, flags = configure(folder, model, arm, mode, options)
    if options.trace:
        trace_decode(binary, flags, folder)
        return
    workloads = [(8192, 1), (8192, 2)]
    if options.long:
        workloads.append((32768, 1))
    if model == "35b" or getattr(options, "short_reasoning", False):
        workloads.append(("reasoning", 1))
    if shorter:
        workloads = [(name, 1) for name in shorter]
    with measure.server(binary, flags, folder):
        for depth, block in workloads:
            fixture = shorter.get(depth)
            if fixture:
                body = fixture["body"]
            else:
                sample = next(s for s in measure.FIX if s["depth"] == (8192 if depth == "reasoning" else depth)
                              and s["block"] == block)
                body = {**sample["prose"], "model": "bench", "max_tokens": 300}
                body.pop("ignore_eos", None)
            if depth == "reasoning":
                body.update(messages=[{"role": "user", "content":
                    "A gambler starts with 17 dollars and repeatedly bets one dollar on a fair coin. "
                    "They stop when they reach zero or 50 dollars. Derive the probability of reaching "
                    "50, the expected number of bets, and the variance of that number. Show the "
                    "recurrences, solve them algebraically, and check each boundary condition."}],
                    reasoning_effort="medium", chat_template_kwargs={"enable_thinking": True})
            label = f"{depth}-{block}"
            ids = None
            if arm != "volta":
                rendered = measure.call("/apply-template", body)["prompt"]
                ids = measure.call("/tokenize", {"model": "bench", "content": rendered, "parse_special": True})["tokens"]
            elif model == "27b" and depth != "reasoning":
                # The retained donor exposes chat only. Its own frontend produced these IDs.
                donor_ids = json.loads(gzip.decompress((measure.HERE / "donor-27b-ids.json.gz").read_bytes()))
                ids = donor_ids[measure.FIX.index(sample)]
            row = measure.request(folder, "/v1/chat/completions", body, ids=ids, label=label)
            if fixture:
                # The archived donor exposes chat only. Its CPU frontend hashed these wire bodies.
                if (row["request_sha256"] != fixture["request_sha256"] or
                        row["prompt_tokens"] != fixture["prompt_tokens"] or
                        (arm != "volta" and row["tokens_sha256"] != fixture["donor_tokens_sha256"])):
                    raise ValueError(f"Prompt fingerprint mismatch at {folder / label}")
                if arm == "volta":
                    row["tokens_sha256"] = fixture["donor_tokens_sha256"]
                    row["prompt_token_source"] = "archived donor CPU frontend"
            entries = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
            done = [event for event in entries if event["event"] == "request_done"][-1]
            startup = next(event for event in entries if event["event"] == "server_start")
            backend = startup["engine"]["speculative_backend"]
            row.update(case=case, workload=label, client_decode_tps=(row["output"] - 1) /
                       (row["wall_s"] - row["ttft_s"]), decode_s=done["timings_seconds"]["decode"],
                       engine_backend=backend, speculative=done["speculative"], finish=done["result"]["finish_reason"],
                       thinking_tokens=done["result"].get("model_thinking_tokens"))
            measure.save(folder / f"{label}.json", row)
            # Stock Qwen4Exp hardcodes the request metric to Mtp for all drafters.
            reported = row["speculative"]["backend"]
            alias = model == "35b" and arm == "stock" and mode == "dflash2" and reported == "mtp"
            if (row["output"] != 300 or row["finish"] != "output_limit" or not row["text"].strip() or
                    (ids is not None and len(ids) != row["prompt_tokens"]) or row["cached"] != 0 or
                    row["computed"] != row["prompt_tokens"] or backend != mode or
                    (reported != mode and not alias) or
                    (mode != "none" and not row["speculative"]["rounds"])):
                raise ValueError(f"Qualification mismatch at {folder / label}")
            print(f'{case} {label}: {row["output"]} tokens, {row["decode_tps"]:.2f} engine, '
                  f'{row["client_decode_tps"]:.2f} client tok/s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stock", type=Path, default=WORK / "stock-v5")
    p.add_argument("--patched", type=Path, default=WORK / "decode-v14-final")
    p.add_argument("--dflash35", type=Path, default=WORK / "35b-qualification-dflash2.ninfer")
    p.add_argument("--model-35b", type=Path, help="use the same release artifact across 35B modes")
    p.add_argument("--cases", nargs="+")
    p.add_argument("--long", action="store_true", help="also run the 32K prose fixture")
    p.add_argument("--trace", action="store_true", help="collect decode-only CUDA kernel profiles")
    p.add_argument("--adaptive", action="store_true", help="use adaptive verify widths on release MTP or DFlash2")
    p.add_argument("--indexed-draft-head", action="store_true",
                   help="use the attached indexed proposal head for release 35B MTP or DFlash2")
    p.add_argument("--draft-tokens", type=int, help="override the archived release draft width")
    p.add_argument("--draft-min-p", type=float, help="set the release 35B drafter confidence floor")
    p.add_argument("--short-reasoning", action="store_true",
                   help="also measure the same short reasoning prompt on 27B")
    p.add_argument("--shorter-prose-only", action="store_true",
                   help="measure only original 58- and 1894-token prose prompts on 35B")
    options = p.parse_args()
    if options.cases is None:
        options.cases = (("35b-stock-dflash2", "35b-patched-dflash2", "35b-volta-dflash2")
                         if options.shorter_prose_only else DEFAULT_CASES)
    root = Path(os.environ["EVIDENCE"])
    failures = {}
    for case in options.cases:
        print(f"Starting {case}", flush=True)
        try:
            run_case(root, case, options)
        except Exception as exc:
            failures[case] = str(exc)
            print(f"{case} failed: {exc}", flush=True)
            measure.save(root / "failures.json", failures)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
