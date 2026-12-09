#!/usr/bin/env python3
"""Compare all vocabulary entries at identical teacher-forced positions from build_checks.py."""
import argparse
import array
import json
import math
import struct
from pathlib import Path


def read(path):
    result = {}
    with path.open("rb") as f:
        while header := f.read(12):
            pos, vocab, width = struct.unpack("<iii", header)
            if width not in (2,4) or vocab <= 0 or pos in result:
                raise ValueError(f"Invalid logit record {header!r}")
            data = f.read(vocab * width)
            if len(data) != vocab * width:
                raise ValueError("Truncated logit record")
            if width == 2:
                data = array.array("I",(v << 16 for v, in struct.iter_unpack("<H",data))).tobytes()
            result[pos] = array.array("f",data)
    if set(result) != {127,2047,4095,8189}:
        raise ValueError(f"Incomplete logit positions: {list(result)}")
    return result


def compare(a,b):
    rows = []
    for pos, x in a.items():
        y = b[pos]
        if len(x) != len(y): raise ValueError("Vocabulary mismatch")
        diffs = [v-w for v,w in zip(x,y,strict=True) if math.isfinite(v) or math.isfinite(w)]
        if not diffs or not all(math.isfinite(d) for d in diffs) or any(
                (not math.isfinite(v) or not math.isfinite(w)) and v != w
                for v,w in zip(x,y,strict=True)):
            raise ValueError("Non-finite mismatch")
        argmax = lambda row: max(range(len(row)),key=row.__getitem__)
        i, j = argmax(x), argmax(y)
        rows.append(dict(position=pos,domain=len(x),mae=sum(map(abs,diffs))/len(diffs),
                         rmse=math.sqrt(sum(d*d for d in diffs)/len(diffs)),
                         max_abs=max(map(abs,diffs)),stock_top1=i,patched_top1=j,
                         stock_max=x[i],patched_max=y[j],stock_at_patched_top1=x[j],
                         patched_at_stock_top1=y[i],stock_ties=sum(v==x[i] for v in x),
                         patched_ties=sum(v==y[j] for v in y)))
    return rows


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths",type=Path,nargs=2)
    print(json.dumps(compare(*map(read,parser.parse_args().paths)),indent=2))
