#!/usr/bin/env python3
"""Run a qualification command on the idle lab GPU and restore the captured llama-swap service."""
import argparse
import json
import os
import re
from pathlib import Path
import signal
import subprocess as sp
import time
from urllib.request import Request, urlopen


QWEN4_PROFILES = {"qwen4-35b-a3b-q4-1m", "qwen4-35b-a3b-q4-1m-nvp"}
REQUEST_GAUGES = (
    ("ninfer_requests_running", "ninfer_requests_waiting", "ninfer_requests_paused"),
    ("llamacpp:requests_processing", "llamacpp:requests_deferred", "ninfer:requests_admitted"),
)


def http(path, body=None, timeout=10):
    data = json.dumps(body).encode() if body else None
    with urlopen(Request("http://127.0.0.1:8082" + path, data=data,
                         headers={"Content-Type": "application/json"}), timeout=timeout) as reply:
        return json.load(reply)


def capture(*cmd):
    return sp.check_output(cmd, text=True, timeout=30).strip()


def stop_child(child):
    if child and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=25)
        except sp.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    evidence = args.evidence.resolve()
    evidence.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        (evidence / name).write_text(json.dumps(value, indent=2) + "\n")

    gpu_cmd = ["nvidia-smi", "--query-gpu=name,uuid,memory.total,enforced.power.limit",
               "--format=csv,noheader,nounits"]
    identity = capture(*gpu_cmd)
    if "PG500" not in identity or identity.split(", ")[-2:] != ["32768", "150.00"]:
        raise RuntimeError(f"Unexpected qualification GPU: {identity}")
    before = http("/running")["running"]
    if len(before) != 1 or before[0]["state"] != "ready" or before[0]["model"] not in QWEN4_PROFILES:
        raise RuntimeError("Expected the active Qwen4 1M profile")
    save("service-before.json", before)
    save("gpu.json", identity)
    container = "llama-llama-swap-1"
    compose = ["docker", "compose", "--project-directory", "/home/simon/llama"]
    # Read gauges from the actual backend. A loaded model may be ready during generation.
    while True:
        active = http("/running")["running"]
        if len(active) != 1 or any(active[0][key] != before[0][key] for key in ("model", "state", "cmd", "proxy")):
            raise RuntimeError("The active backend changed while waiting for the GPU to become idle")
        metrics = capture("docker", "exec", container, "curl", "-fsS", "--max-time", "4",
                          before[0]["proxy"] + "/metrics")
        gauges = dict(line.split() for line in metrics.splitlines() if not line.startswith("#")
                      and len(line.split()) == 2)
        names = next((names for names in REQUEST_GAUGES if all(name in gauges for name in names)), None)
        if names is None:
            raise RuntimeError("Backend metrics do not expose request gauges")
        if all(float(gauges[name]) == 0 for name in names):
            if capture("nvidia-smi", "--query-gpu=utilization.gpu",
                       "--format=csv,noheader,nounits") == "0":
                break
        time.sleep(5)
    (evidence / "idle.prom").write_text(metrics)
    def interrupt(sig, frame):
        raise SystemExit(128 + sig)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    child = None
    try:
        sp.run([*compose, "stop", "llama-swap"], check=True, timeout=90)
        if capture("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"):
            raise RuntimeError("GPU still occupied after unloading service")
        child = sp.Popen(args.command, start_new_session=True,
                         env={**os.environ, "EVIDENCE": str(evidence)})
        if status := child.wait():
            raise SystemExit(status)
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        try:
            stop_child(child)
            # Nsight controls the server from its own session. End an interrupted trace
            # even when its launcher has exited and the worker's finally block did not run.
            for marker in evidence.rglob("nsys-session.json"):
                session = json.loads(marker.read_text())
                if re.fullmatch(r"VoltaPrefill[0-9]+(?:x[0-9]+)?",session):
                    sp.run(["nsys","shutdown","--session="+session,"--kill=sigterm"],timeout=60)
        finally:
            # Nsight's injection process can outlive a successful shutdown command.
            drain = time.monotonic() + 90
            while (capture("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader")
                   and time.monotonic() < drain):
                time.sleep(1)
            sp.run([*compose, "start", "llama-swap"], check=True, timeout=90)
            deadline = time.monotonic() + 360
            probe = {"model": before[0]["model"], "temperature": 0, "max_tokens": 16,
                     "reasoning_effort": "none", "messages": [
                         {"role": "user", "content": "Reply with the word READY."}]}
            while time.monotonic() < deadline:
                try:
                    ready = http("/running")["running"]
                    if any(m["model"] == before[0]["model"] and m["state"] == "ready"
                           and re.sub(r"(--port )\d+",r"\1PORT",m["cmd"])
                           == re.sub(r"(--port )\d+",r"\1PORT",before[0]["cmd"]) for m in ready):
                        break
                    if not any(m["model"] == before[0]["model"] for m in ready):
                        # Startup can preload another model. Reactivate the captured profile.
                        http("/v1/chat/completions", probe, 180)
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise RuntimeError("Original profile failed readiness check")
            save("service-restored.json", ready)
            answer = http("/v1/chat/completions", probe, 90)
            if not answer["choices"][0]["message"]["content"].strip():
                raise RuntimeError("Restored model generated no text")
            save("restored-generation.json", answer)


if __name__ == "__main__":
    main()
