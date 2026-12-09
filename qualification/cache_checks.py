"""Exercise cache misses, live reuse and restored host state in a single sequence slot."""
import json
import time

from measure import bench_args, call, fixture, request, save, server


def check(model, binary, root):
    folder = root / model
    folder.mkdir()
    args = bench_args(model, "patched", folder, True)
    with server(binary, args, folder):
        _, _, prompt = fixture(model, 8192, 1)
        # Preserve the endpoint on the original branch, then provide a distinct suffix.
        branch = prompt + prompt[-65:-1]
        pressure = [prompt[18] if prompt[18] != prompt[0] else 77] + prompt[50:8192]
        stats = {}
        rows = {}

        def run(label, ids):
            body = {"model": "bench", "prompt": ids, "temperature": 0, "max_tokens": 4,
                    "stream": True, "seed": 892}
            rows[label] = request(folder, "/v1/completions", body, ids, label)
            stats[label] = call("/stats")
            save(folder / "requests.json", rows)
            save(folder / "stats.json", stats)

        run("cold", prompt)
        run("exact", prompt)
        run("branch", branch)
        run("pressure", pressure)
        # One more disjoint prompt forces block pressure even with page rounding.
        run("pressure2", [87 if pressure[0] != 87 else 121] + pressure[1:][::-1])
        # Flush the previous half-second telemetry interval so H2D evidence belongs
        # to the final replay, even if an earlier branch also restored a snapshot.
        time.sleep(1.2)
        log = folder/"requests.jsonl"
        restore_offset = log.stat().st_size
        run("restore", branch)
        time.sleep(1.2)
        with log.open("rb") as f:
            f.seek(restore_offset)
            restore_events = [json.loads(line) for line in f if line.endswith(b"\n")]
        events = [json.loads(line) for line in (folder/"requests.jsonl").read_text().splitlines()]
        cache = [e["context_cache"] for e in events if "context_cache" in e]
        hybrid = [c["hybrid"] for c in cache if "hybrid" in c]
        startup = next(e for e in events if e.get("event")=="server_start")
        if model == "27b":
            capacity = max((v["host_capacity_bytes"] for v in hybrid), default=0)
            occupied = max((v["host_used_bytes"] for v in hybrid), default=0)
            evictions = sum(v["evicted_blocks"] for v in hybrid)
            h2d = sum(e.get("context_cache",{}).get("hybrid",{}).get("host_restore_bytes",0)
                      for e in restore_events)
        else:
            capacity = startup["memory"]["host_kv_capacity_bytes"]
            occupied = max(st["context_cache"]["occupancy"]["host_kv_bytes"] for st in stats.values())
            # One native device slot. The two disjoint requests retire its old sequence.
            evictions = int(rows["pressure"]["cached"] == 0 and rows["pressure2"]["cached"] == 0)
            restored = stats["restore"]["context_cache"]["state_transfers"]["h2d"]["bytes"]
            h2d = restored - stats["pressure2"]["context_cache"]["state_transfers"]["h2d"]["bytes"]
        checks = dict(cold=rows["cold"]["cached"] == 0,
                      exact=rows["exact"]["cached"] > 0 and rows["exact"]["text"] == rows["cold"]["text"],
                      branch=rows["branch"]["cached"] > 0 and rows["branch"]["computed"] > 0,
                      restored=rows["restore"]["cached"] > 0 and rows["restore"]["text"] == rows["branch"]["text"],
                      host=capacity > 0 and occupied > 0, evicted=evictions > 0, transferred=h2d > 0)
        save(folder/"checks.json",dict(checks=checks,capacity_bytes=capacity,occupied_bytes=occupied,
                                      host_restore_bytes=h2d,evictions=evictions))
        if not all(checks.values()):
            raise ValueError(f"{model} cache qualification: {checks}")
