#!/usr/bin/env python3
"""Show CUDA time by operation family and the largest individual kernels in each prefill."""
import argparse
import csv
import json
from pathlib import Path


def family(name):
    n = name.lower()
    if any(s in n for s in ("hc_prepare_volta", "hc_finish_volta", "hc_down_", "hc_mix_", "hc_norm_", "hc_low_")):
        return "hyper-connection preparation and epilogues"
    if any(s in n for s in ("moe_", "moe::", "expert_", "mmq_x", "grouped_gate", "grouped_down")):
        return "routed experts"
    if any(s in n for s in ("gated_delta_net", "gdn_", "delta_net")):
        return "Gated Delta Net and its projections"
    if any(s in n for s in ("sparse_attention", "sparse_volta_q16", "stream_select", "sparse_softmax")):
        return "sparse attention"
    if any(s in n for s in ("volta_prefill::prefill", "prompt_kernel", "causal_attention")):
        return "dense attention"
    if any(s in n for s in ("cutlass", "gemm", "gemv", "linear::", "linear_", "dequant", "volta_h",
                            "detail::sm70::", "nvfp4_kernel", "fp8_row_kernel")):
        return "projections and weight preparation"
    if "ngram" in n: return "n-gram table"
    return "other"


def report(path):
    lines = path.read_text().splitlines()
    start = next(i for i,s in enumerate(lines) if "Total Time (ns)" in s and "Instances" in s)
    records = [(row["Name"],int(row["Total Time (ns)"]),int(row["Instances"]))
               for row in csv.DictReader(lines[start:]) if row.get("Total Time (ns)","").isdigit()]
    if not records: raise ValueError(f"No kernel records in {path}")
    total = sum(v for _,v,_ in records)
    grouped = {}
    for n,ns,_ in records:
        key = family(n)
        grouped[key] = grouped.get(key,0)+ns
    return dict(cuda_kernel_seconds=total/1e9,
                families=[dict(family=g,seconds=v/1e9,pct=100*v/total)
                          for g,v in sorted(grouped.items(),key=lambda v:-v[1])],
                top=[dict(kernel=n,seconds=v/1e9,pct=100*v/total,launches=k)
                     for n,v,k in sorted(records,key=lambda x:-x[1])[:12]])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",nargs="+",type=Path)
    print(json.dumps({p.parent.name:report(p) for p in parser.parse_args().files},indent=2))
