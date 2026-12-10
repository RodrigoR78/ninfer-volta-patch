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


def speed(root, models=("27b","35b"), reference=None):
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
            if reference is not None:
                previous = reference[f"{model}-{depth}"]["metrics"]["patched"]
                current = metrics["patched"]
                summary["change_from_reference"] = {
                    "prefill_pct": 100 * (current["prefill_tps"]["mean"] / previous["prefill_tps"]["mean"] - 1),
                    "ttft_seconds": current["ttft_s"]["mean"] - previous["ttft_s"]["mean"],
                    "peak_vram_mib": current["peak_vram_mib"]["maximum"] - previous["peak_vram_mib"]["maximum"]}
            result[f"{model}-{depth}"] = summary
    return result


def scores(root, models=("27b","35b")):
    result = {}
    for model in models:
        paths=[root/f"{model}-quality-{arm}" for arm in ("stock","patched")]
        reports = [load(next(path.rglob("report.json"))) for path in paths]
        if reports[0]["overall"]["scored_tokens"]!=reports[1]["overall"]["scored_tokens"]:
            raise ValueError(f"{model} score domain mismatch")
        geometry = [r["execution"] for r in reports]
        evidence = {}
        if any("forward_widths" in arm for arm in geometry):
            for key in ("forward_widths","score_tile_widths","targets_sha256","profile_sha256"):
                if geometry[0][key] != geometry[1][key]:
                    raise ValueError(f"{model} unmatched scoring {key}")
                evidence[key] = geometry[0][key]
        result[model] = dict(**evidence, stock=reports[0]["overall"],patched=reports[1]["overall"],
                             logit_rows=compare(*(read(path/"logits.bin") for path in paths)))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("speed","quality"))
    parser.add_argument("directory",type=Path,help="directory containing the arm subdirectories")
    parser.add_argument("--models",nargs="+",choices=("27b","35b"),default=("27b","35b"))
    parser.add_argument("--reference-speed", type=Path, help="prior speed summary for per-depth deltas")
    parser.add_argument("--require-gates", action="store_true",
                        help="exit unsuccessfully when a stock or matched-donor speed gate fails")
    args=parser.parse_args()
    if (args.reference_speed or args.require_gates) and args.mode != "speed":
        parser.error("--reference-speed and --require-gates apply to speed summaries")
    result = (speed(args.directory,args.models,load(args.reference_speed) if args.reference_speed else None)
              if args.mode == "speed" else scores(args.directory,args.models))
    print(json.dumps(result,indent=2,allow_nan=False))
    if args.require_gates and any(not group["beats_stock_range"] or
                                  not group.get("reaches_90pct_volta", True) for group in result.values()):
        raise SystemExit(1)
