#!/usr/bin/env python3
"""Compare controlled DFlash2 proposals, full head logits, and attention-read features."""
import argparse
import json
from pathlib import Path

import numpy as np


def bf16(path):
    return (np.fromfile(path, dtype="<u2").astype("<u4") << 16).view("<f4")


def metrics(x, y):
    if x.size != y.size or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("probe geometry or finiteness mismatch")
    xf, yf = x.astype(np.float64), y.astype(np.float64)
    d = xf - yf
    return {"equal_fraction": float(np.mean(x == y)), "rmse": float(np.sqrt(np.mean(d * d))),
            "relative_l2": float(np.linalg.norm(d) / max(np.linalg.norm(xf), 1e-30)),
            "max_abs": float(np.abs(d).max())}


def logits(x, y):
    domain = x.shape[-1]
    rows_x, rows_y = x.reshape((-1, domain)), y.reshape((-1, domain))
    return [{**metrics(a, b), "top1_a": int(a.argmax()), "top1_b": int(b.argmax())}
            for a, b in zip(rows_x, rows_y, strict=True)]


def snapshot(row):
    record = json.loads((row / "proposals.json").read_text())
    size = record["vocab"]
    taps = bf16(row / "features.bf16").reshape((4, 5, 2048))
    if not np.all(np.any(taps != 0, axis=2)):
        raise ValueError(f"empty feature tap in {row}")
    return dict(record=record, features=taps, target=bf16(row / "target.bf16").reshape((1,size)),
                drafts={w: bf16(row / f"logits-{w}.bf16").reshape((3,size)) for w in (3,7)})


def compare(left, right):
    for key in ("frontier", "forced_anchor", "vocab"):
        if left["record"][key] != right["record"][key]:
            raise ValueError(f"mismatched {key}")
    return {"target": logits(left["target"], right["target"])[0],
            "last_four_features": [metrics(left["features"][:,i,:], right["features"][:,i,:])
                                   for i in range(5)],
            "draft_logits": {w: logits(left["drafts"][w], right["drafts"][w]) for w in (3,7)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--arms", nargs="+", default=["stock", "previous", "patched"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = [set(p.parent.name for p in (args.root / arm).glob("*/proposals.json")) for arm in args.arms]
    if not names[0] or any(group != names[0] for group in names[1:]):
        raise ValueError("incomplete or unmatched controlled replay runs")
    rows = {}
    for name in sorted(names[0]):
        data = {arm: snapshot(args.root/arm/name) for arm in args.arms}
        rows[name] = {
            "proposals": {arm: s["record"] for arm, s in data.items()},
            "within_arm_3_vs_7": {arm: logits(s["drafts"][3], s["drafts"][7])
                                  for arm, s in data.items()},
            "between_arms": {a + "_vs_" + b: compare(data[a], data[b])
                             for i,a in enumerate(args.arms) for b in args.arms[i+1:]}}
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
