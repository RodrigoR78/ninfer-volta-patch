#!/usr/bin/env python3
"""Compare DFlash2 on identical prompt and continuation token IDs.

Invoke through qualification/window.py. Supply each executable using --arm LABEL SERVER.
In features mode, build each probe with build_dflash_probe.py. In replay mode, supply
ordinary release servers. The first arm generates the reference unless --references
names the exact token arrays from a previous run. A rounds run uses an instrumented
server with CUDA Graphs to record the actual verification width on 300-token requests.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import decode
import measure


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def chat(block):
    sample = next(s for s in measure.FIX if s["depth"] == 8192 and s["block"] == block)
    body = {**sample["prose"], "model": "bench", "max_tokens": 300}
    body.pop("ignore_eos", None)
    return body


def complete(folder, prompt, count):
    log = folder / "requests.jsonl"
    start = log.stat().st_size
    body = {"prompt": prompt, "n_predict": count, "stream": False,
            "temperature": 0, "return_tokens": True, "seed": 12345}
    generated = measure.call("/completion", body, timeout=600)["tokens"]
    if len(generated) != count:
        raise ValueError(f"Expected {count} output token IDs, received {len(generated)}")
    for _ in range(100):
        with log.open("rb") as stream:
            stream.seek(start)
            done = next((event for line in stream if line.endswith(b"\n")
                         and (event := json.loads(line))["event"] == "request_done"), None)
        if done:
            break
        time.sleep(.05)
    if not done:
        raise RuntimeError(f"Missing request_done in {log}")
    result = done["result"]
    if (result["prefix_cache_hit_tokens"] or result["computed_prefill_tokens"] != len(prompt)
            or result["prompt_tokens"] != len(prompt) or result["completion_tokens"] != count):
        raise ValueError(f"Wrong prompt, output or cache count in {log}")
    return generated, done


def make_reference(folder, block):
    text = measure.call("/apply-template", chat(block))["prompt"]
    prompt = measure.call("/tokenize", {"model": "bench", "content": text, "parse_special": True})["tokens"]
    continuation, _ = complete(folder, prompt, 300)
    return {"block": block, "prompt": prompt, "continuation": continuation,
            "prompt_sha256": digest(prompt), "continuation_sha256": digest(continuation)}


def read_references(path, blocks):
    refs = json.loads(path.read_text())
    by_block = {r["block"]: r for r in refs}
    if len(by_block) != len(refs):
        raise ValueError("Duplicate reference blocks")
    selected = [by_block[b] for b in blocks]
    for r in selected:
        if (len(r["continuation"]) != 300 or len(r["prompt"]) < 8192 or
                digest(r["prompt"]) != r["prompt_sha256"] or
                digest(r["continuation"]) != r["continuation_sha256"]):
            raise ValueError(f"Invalid reference tokens for block {r['block']}")
    return selected


def anchor(folder, ref, offset, marker):
    continuation = ref["continuation"]
    prefix = ref["prompt"] + continuation[:offset]
    if marker:
        capture = folder / f"block{ref['block']}-offset{offset}"
        capture.mkdir()
        temp = marker.with_suffix(".new")
        temp.write_text(f"{capture} {len(prefix)} {continuation[offset]}\n")
        temp.replace(marker)
    try:
        ids, done = complete(folder, prefix, 8)
    finally:
        if marker:
            marker.unlink(missing_ok=True)
    if marker:
        header = json.loads((capture / "proposals.json").read_text())
        vocab = header["vocab"]
        sizes = {"features.bf16": 4*5*2048*2, "target.bf16": vocab*2,
                 "logits-3.bf16": 3*vocab*2, "logits-7.bf16": 3*vocab*2}
        if (header["frontier"] != len(prefix) or header["forced_anchor"] != continuation[offset]
                or any((capture / n).stat().st_size != size for n, size in sizes.items())):
            raise ValueError(f"Invalid instrumented capture in {capture}")
    s = done["speculative"]
    if not s["rounds"]:
        raise ValueError(f"Drafter did not run at {folder}, offset {offset}")
    expected = continuation[offset:offset+len(ids)]
    same = next((i for i,(a,b) in enumerate(zip(ids, expected)) if a != b), len(ids))
    return {"block": ref["block"], "offset": offset, "input_tokens": len(prefix),
            "input_sha256": digest(prefix), "expected": expected, "generated": ids,
            "agreed_prefix": same, "rounds": s["rounds"], "accepted": s["accepted_tokens"],
            "drafted": s["drafted_tokens"], "per_position": s["accepted_per_position"],
            "request_id": done["request"]["request_id"]}


def run_rounds(folder, block):
    trace = folder / f"block{block}-rounds.jsonl"
    # The server inherits QUAL_DFLASH_ROUNDS on startup; each recorded case uses one block.
    r = measure.request(folder, "/v1/chat/completions", chat(block), label=f"block{block}")
    if (r["output"] != 300 or r["computed"] != r["prompt_tokens"] or r["cached"] != 0
            or not r["text"].strip() or not trace.stat().st_size):
        raise ValueError(f"Incomplete graph-enabled DFlash2 chronology at {folder}")
    measure.save(folder / f"block{block}.json", r)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", nargs=2, action="append", required=True, metavar=("LABEL", "SERVER"))
    p.add_argument("--mode", choices=("replay","features","rounds"), default="replay")
    p.add_argument("--family", choices=("27b", "35b"), default="35b")
    p.add_argument("--artifact", required=True, type=Path, help="release artifact with its DFlash2 drafter")
    p.add_argument("--table", type=Path, default=measure.TABLE)
    p.add_argument("--references", type=Path, help="exact reference arrays written by a previous run")
    p.add_argument("--blocks", type=int, choices=(1,2), nargs="+", default=[1,2])
    p.add_argument("--offsets", type=int, nargs="+", default=[0,32,128])
    p.add_argument("--fixed", action="store_true", help="use fixed K7; default is adaptive up to seven")
    opts = p.parse_args()
    if opts.family == "27b" and opts.mode != "replay":
        p.error("the features and rounds probes instrument the 35B executor")
    labels = [name for name,_ in opts.arm]
    if (len(set(labels)) != len(labels) or any(not n or n in (".","..") or Path(n).name != n for n in labels)):
        p.error("arm labels must be distinct directory names")
    if len(set(opts.blocks)) != len(opts.blocks) or len(set(opts.offsets)) != len(opts.offsets):
        p.error("blocks and offsets must be distinct")
    if any(o < 0 or o+8 > 300 for o in opts.offsets):
        p.error("each replay anchor needs eight reference tokens")
    if opts.mode == "rounds" and (len(opts.blocks) != 1 or opts.references):
        p.error("chronology runs one free generation; provide one --blocks value and omit --references")
    binaries = [(label, Path(path).resolve(strict=True)) for label,path in opts.arm]
    artifact = opts.artifact.resolve(strict=True)
    evidence = Path(os.environ["EVIDENCE"]).resolve()
    out = evidence / opts.mode
    out.mkdir()
    refs = read_references(opts.references, opts.blocks) if opts.references else []
    for label,binary in binaries:
        folder = out / label
        folder.mkdir()
        settings = SimpleNamespace(patched=binary.parents[1], adaptive=not opts.fixed, dflash35=artifact)
        _, flags = decode.configure(folder, opts.family, "patched", "dflash2", settings)
        flags[0] = str(artifact)
        if opts.family == "35b":
            flags[flags.index("--ngram-table")+1] = str(opts.table.resolve(strict=True))
        os.environ.pop("QUAL_DFLASH_MARKER", None)
        os.environ.pop("QUAL_DFLASH_ROUNDS", None)
        marker = None
        if opts.mode == "features":
            marker = folder / "capture-marker"
            os.environ["QUAL_DFLASH_MARKER"] = str(marker)
            flags[flags.index("--cuda-graph")] = "--no-cuda-graph"
        elif opts.mode == "rounds":
            os.environ["QUAL_DFLASH_ROUNDS"] = str(folder / f"block{opts.blocks[0]}-rounds.jsonl")
        with measure.server(binary, flags, folder):
            if opts.mode == "rounds":
                run_rounds(folder, opts.blocks[0])
                continue
            if not refs:
                refs = [make_reference(folder, b) for b in opts.blocks]
            measure.save(out / "references.json", refs)
            rows = []
            for ref in refs:
                for offset in opts.offsets:
                    rows.append(anchor(folder, ref, offset, marker))
                    measure.save(folder / "anchors.json", rows)
                    print(f"{label} block {ref['block']} +{offset}: {rows[-1]['agreed_prefix']}/8 reference IDs", flush=True)


if __name__ == "__main__":
    main()
