#!/usr/bin/env python3
"""Check packed-weight reload via 27B suspend/resume or a 35B cold process restart."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import decode
import dflash_replay
import measure


def used_memory():
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.used",
                                    "--format=csv,noheader,nounits"], text=True, timeout=10)
    rows = [line.split(",") for line in text.splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError("Expected one GPU in the PG500 qualification window")
    uuid, value = rows[0]
    return {"uuid": uuid.strip(), "vram_used_mib": int(value)}


def transition(action, body):
    endpoint = "/v1/models/bench/" + action
    # The final HTTP response may precede scheduler bookkeeping for the completed request.
    deadline = time.monotonic() + 10
    while True:
        try:
            return measure.call(endpoint, body, timeout=600)
        except RuntimeError as error:
            if action != "suspend" or "409" not in str(error) or "model_busy" not in str(error):
                raise
            if time.monotonic() >= deadline:
                raise
            time.sleep(.1)


def snapshot(folder, name):
    info = {"residency": measure.call("/v1/models/bench/residency"), "gpu": used_memory()}
    measure.save(folder / (name + ".json"), info)
    return info


def probe_suspended_generation(folder):
    # The registry holds sleeping models. The engine's auto_resume field is separate.
    body = {"model": "bench", "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1, "temperature": 0, "stream": False}
    request = Request(measure.BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=180) as response:
            result = {"http_status": response.status, "response": json.load(response)}
    except HTTPError as error:
        result = {"http_status": error.code, "response": json.load(error)}
    result["residency"] = measure.call("/v1/models/bench/residency")
    measure.save(folder / "held-generation.json", result)
    return result


def prompt_ids():
    body = {"model": "bench", "messages": [{"role": "user", "content":
        "Write a numbered guide with at least twenty detailed steps for planting a vegetable garden. "
        "For each step, explain how to perform it and how to tell when it is complete."}],
        "chat_template_kwargs": {"enable_thinking": False}}
    rendered = measure.call("/apply-template", body)["prompt"]
    return measure.call("/tokenize", {"model": "bench", "content": rendered, "parse_special": True})["tokens"]


def cold_restart(folder, binary, flags):
    rows = []
    for name in ("before", "after"):
        run = folder / name
        run.mkdir()
        argv = flags.copy()
        argv[argv.index("--request-log-jsonl") + 1] = str(run / "requests.jsonl")
        with measure.server(binary, argv, run):
            ids = prompt_ids()
            tokens, done = dflash_replay.complete(run, ids, 48)
            row = {"prompt_ids": ids, "completion_ids": tokens, "gpu": used_memory(),
                   "speculative": done["speculative"]}
            measure.save(run / "generation.json", row)
            rows.append(row)
    first, second = rows
    checks = {"same_prompt_ids": first["prompt_ids"] == second["prompt_ids"],
              "same_output_ids": first["completion_ids"] == second["completion_ids"],
              "drafter_ran_twice": all(row["speculative"]["rounds"] > 0 for row in rows)}
    result = {"mode": "cold process restart", "checks": checks,
              "output_tokens": len(first["completion_ids"]),
              "output_sha256": dflash_replay.digest(first["completion_ids"])}
    measure.save(folder / "result.json", result)
    if not all(checks.values()):
        raise RuntimeError(f"Cold restart mismatch at {folder}")
    print(f"{result['output_tokens']} identical output IDs after loading the artifact twice")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patched", type=Path, required=True, help="native SM70 CMake build directory")
    parser.add_argument("--family", choices=("27b", "35b"), default="27b")
    parser.add_argument("--spec", choices=("mtp", "dflash2"), default="mtp")
    parser.add_argument("--model", type=Path, help="override the model artifact for this family and drafter")
    args = parser.parse_args()
    action = "restart" if args.family == "35b" else "suspend"
    folder = Path(os.environ["EVIDENCE"]).resolve() / f"{args.family}-model-{action}"
    folder.mkdir()
    attached = args.model or decode.WORK / "35b-qualification-dflash2.ninfer"
    opts = SimpleNamespace(patched=args.patched, adaptive=False, indexed_draft_head=False, dflash35=attached)
    binary, flags = decode.configure(folder, args.family, "patched", args.spec, opts)
    if args.model is not None:
        flags[0] = str(args.model.resolve(strict=True))
    # The dedicated 35B engine owns a whole-state cache. Upstream rejects --model-suspend
    # for this family, so exercise the same artifact upload through two fresh processes.
    if action == "restart":
        cold_restart(folder, binary, flags)
        return
    flags += ["--model-suspend", "--suspend-weights", "artifact", "--suspend-snapshot", "pageable",
              "--no-auto-resume"]
    with measure.server(binary, flags, folder):
        ids = prompt_ids()
        first, before_done = dflash_replay.complete(folder, ids, 48)
        measure.save(folder / "before-tokens.json", {"prompt": ids, "completion": first})
        before = snapshot(folder, "resident-before")
        measure.save(folder / "suspend-response.json", transition("suspend", {"auto_resume": False}))
        asleep = snapshot(folder, "suspended")
        held = probe_suspended_generation(folder)
        measure.save(folder / "resume-response.json", transition("resume", {}))
        awake = snapshot(folder, "resident-after")
        second, after_done = dflash_replay.complete(folder, ids, 48)
        measure.save(folder / "after-tokens.json", {"prompt": ids, "completion": second})
        a, b, c = (row["residency"] for row in (before, asleep, awake))
        after_probe = held["residency"]
        error = held["response"].get("error", {})
        used_before, used_asleep, used_after = (row["gpu"]["vram_used_mib"] for row in (before, asleep, awake))
        summary = {
            "uuid": before["gpu"]["uuid"], "family": args.family, "spec": args.spec,
            "states": [v["state"] for v in (a, b, c)],
            "vram_used_mib": [used_before, used_asleep, used_after],
            "suspend_drop_mib": used_before - used_asleep, "resume_gain_mib": used_after - used_asleep,
            "last_resume": c["last_resume"], "last_suspend": b["last_suspend"],
            "prompt_tokens": len(ids), "prompt_sha256": dflash_replay.digest(ids),
            "output_tokens": len(first), "before_output_sha256": dflash_replay.digest(first),
            "after_output_sha256": dflash_replay.digest(second), "same_output_ids": first == second,
            "before_request": before_done["result"], "after_request": after_done["result"],
            "held_generation_probe": held,
        }
        checks = {
            "suspension_enabled": all(v["enabled"] for v in (a, b, c)),
            "residency_transitions": summary["states"] == ["resident", "suspended", "resident"],
            "registry_rejected_held_generation": (held["http_status"] == 503 and
                error.get("code") == "model_not_loaded" and "suspended" in error.get("message", "")),
            "model_stayed_asleep": (b["status"] == after_probe["status"] == "sleeping" and
                after_probe["state"] == "suspended" and
                b["resume_count"] == after_probe["resume_count"] == a["resume_count"]),
            "transition_counts": (b["suspend_count"] == a["suspend_count"] + 1 and
                c["resume_count"] == a["resume_count"] + 1),
            "memory_released_and_reloaded": (summary["suspend_drop_mib"] > 0 and
                summary["resume_gain_mib"] > 0),
            "artifact_reread_and_uploaded": bool(c["last_resume"] and c["last_resume"]["artifact_read_bytes"] > 0 and
                c["last_resume"]["weight_bytes"] > 0),
            "identical_output_ids": first == second,
        }
        summary["checks"] = checks
        measure.save(folder / "result.json", summary)
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise RuntimeError(f"{', '.join(failed)} at {folder / 'result.json'}")
        print(f"{len(first)} identical output IDs, GPU memory {used_before} -> {used_asleep} -> {used_after} MiB")


if __name__ == "__main__":
    main()
