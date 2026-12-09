#!/usr/bin/env python3
"""Summarize paired cold runs and teacher-forced scores, keeping the measured spread."""
import argparse
import json
import statistics
from pathlib import Path

from compare_logits import read, compare


def load(path):
    return json.loads(path.read_text())


def summarize(values):
    return dict(n=len(values), mean=statistics.mean(values), minimum=min(values), maximum=max(values),
                sample_sd=statistics.stdev(values) if len(values)>1 else None)


def speed(root, models=("27b","35b")):
    result = {}
    for model in models:
        for depth in (8192, 32768):
            rows = [load(p) for p in sorted(root.glob(f"{model}-*-*/{depth}.json"))]
            arms = {arm: sorted((r for r in rows if r["arm"]==arm), key=lambda r:r["round"])
                    for arm in (("stock","patched","volta") if model=="27b" else ("stock","patched"))}
            for arm, group in arms.items():
                if len(group)<3 or len(set(r["round"] for r in group)) != len(group):
                    raise ValueError(f"Missing repetitions for {model}/{arm} at {depth}")
                if any(r["cached"] or r["computed"]!=depth or r["prompt_tokens"]!=depth for r in group):
                    raise ValueError(f"Cold depth mismatch at {model}/{arm}/{depth}")
            stock, patched = arms["stock"], arms["patched"]
            for a,b in zip(stock,patched,strict=True):
                for key in ("round","request_sha256","tokens_sha256","table","table_residency"):
                    if a[key]!=b[key]: raise ValueError(f"Paired {key} mismatch")
            metrics = {arm: {key: summarize([r[key] for r in group]) for key in
                             ("prefill_tps","ttft_s","decode_tps","peak_vram_mib")}
                       for arm,group in arms.items()}
            # Require the slowest candidate repetition to exceed the fastest stock repetition.
            summary = dict(metrics=metrics, gains_pct=[100*(b["prefill_tps"]/a["prefill_tps"]-1)
                           for a,b in zip(stock,patched,strict=True)],
                           beats_stock_range=min(r["prefill_tps"] for r in patched) >
                                             max(r["prefill_tps"] for r in stock))
            if "volta" in arms:
                identical = all(a["round"]==b["round"] and a["tokens_sha256"]==b["tokens_sha256"] for a,b in zip(stock,arms["volta"],strict=True))
                summary["same_donor_tokens"]=identical
                summary["same_donor_wire_request"]=all(a["request_sha256"]==b["request_sha256"]
                         for a,b in zip(stock,arms["volta"],strict=True))
                summary["ratio_to_volta_mean"] = metrics["patched"]["prefill_tps"]["mean"]/metrics["volta"]["prefill_tps"]["mean"]
                summary["reaches_90pct_volta"] = identical and summary["ratio_to_volta_mean"] >= .90
            result[f"{model}-{depth}"] = summary
    return result


def scores(root, models=("27b","35b")):
    result = {}
    for model in models:
        paths=[root/f"{model}-quality-{arm}" for arm in ("stock","patched")]
        reports = [load(next(path.rglob("report.json"))) for path in paths]
        if reports[0]["overall"]["scored_tokens"]!=reports[1]["overall"]["scored_tokens"]:
            raise ValueError(f"{model} score domain mismatch")
        result[model] = dict(stock=reports[0]["overall"],patched=reports[1]["overall"],
                             logit_rows=compare(*(read(path/"logits.bin") for path in paths)))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("speed","quality"))
    parser.add_argument("directory",type=Path,help="directory containing the arm subdirectories")
    parser.add_argument("--models",nargs="+",choices=("27b","35b"),default=("27b","35b"))
    args=parser.parse_args()
    print(json.dumps((speed if args.mode=="speed" else scores)(args.directory,args.models),indent=2,allow_nan=False))
