#!/usr/bin/env python3
"""Run or compare true single-token, teacher-forced decode on one common continuation."""
import argparse
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import time

import dflash_replay
import measure


def run_arm(root, model, arm, binary, count, reference_dir):
    dest = root / model / arm
    if dest.exists() and not (dest / 'execution.json').exists():
        # Keep evidence from an interrupted arm when retrying it in the same window.
        dest.rename(dest.with_name(f'{arm}.incomplete-{time.time_ns()}'))
    dest.mkdir(parents=True)
    args = measure.bench_args(model, 'stock' if arm == 'stock' else 'patched', dest, False)
    args[args.index('--cuda-graph')] = '--no-cuda-graph'
    token_file = dest / 'forced.txt'
    ref = reference_dir / (model + '.json')
    os.environ['QUAL_INCREMENTAL_TOKENS'] = str(token_file.resolve())
    try:
        with measure.server(binary, args, dest):
            if ref.is_file():
                seed = json.loads(ref.read_text())
            elif arm == 'stock':
                prompt = measure.call('/apply-template', dflash_replay.chat(1))['prompt']
                prefix = measure.call('/tokenize', {'model':'bench', 'content':prompt, 'parse_special':True})['tokens']
                forced, _ = dflash_replay.complete(dest, prefix, count + 1)
                seed = {'prompt':prefix, 'continuation':forced, 'prompt_sha256':dflash_replay.digest(prefix),
                        'continuation_sha256':dflash_replay.digest(forced)}
                reference_dir.mkdir(exist_ok=True, parents=True)
                measure.save(ref, seed)
            else:
                raise ValueError(f'missing stock reference {ref}')
            prefix, forced = seed['prompt'], seed['continuation']
            if len(forced) < count + 1 or len(prefix) < 8192 or dflash_replay.digest(prefix) != seed['prompt_sha256'] or dflash_replay.digest(forced) != seed['continuation_sha256']:
                raise ValueError(f'invalid reference {ref}')
            forced = forced[:count + 1]
            token_file.write_text(''.join(f'{i}\n' for i in forced))
            ids, done = dflash_replay.complete(dest, prefix, len(forced))
            token_file.rename(dest/'used-forced.txt')
    finally:
        os.environ.pop('QUAL_INCREMENTAL_TOKENS', None)
    rows = [json.loads(line) for line in (dest/'rows.jsonl').read_text().splitlines()]
    if ids != forced or len(rows) != len(ids) or [r['forced'] for r in rows] != ids:
        raise ValueError('sampler did not emit the requested forced continuation')
    if rows[0]['purpose'] != 0 or any(r['purpose'] != 1 for r in rows[1:]):
        raise ValueError('expected one prefill result and only ordinary decode after it')
    if any(b['position'] != a['position']+1 for a,b in zip(rows, rows[1:])):
        raise ValueError('decode did not advance one logical position per target')
    if (dest/'logits.bin').stat().st_size != sum(r['vocabulary']*r['bytes'] for r in rows):
        raise ValueError('incomplete public logit tensor')
    with binary.open('rb') as exe:
        h = hashlib.sha256()
        for chunk in iter(lambda: exe.read(8 << 20), b''):
            h.update(chunk)
    measure.save(dest/'execution.json', dict(binary_sha256=h.hexdigest(),
                 profile_sha256=hashlib.sha256((dest/'profile.json').read_bytes()).hexdigest(),
                 prompt_tokens=len(prefix), prompt_sha256=dflash_replay.digest(prefix),
                 forced_ids=ids, forced_sha256=dflash_replay.digest(ids), prefill_rows=1,
                 incremental_rows=count, first_position=rows[0]['position'], last_position=rows[-1]['position'],
                 request_id=done['request']['request_id']))
    print(model, arm, count, 'ordinary decode logits captured', flush=True)


def compare(root, model, arms):
    import numpy as np
    def load(arm):
        folder = root/model/arm
        run = json.loads((folder/'execution.json').read_text())
        rows = [json.loads(l) for l in (folder/'rows.jsonl').read_text().splitlines()]
        width, size = rows[0]['vocabulary'], rows[0]['bytes']
        if any(r['vocabulary'] != width or r['bytes'] != size for r in rows):
            raise ValueError('shape changed between rows')
        dtype = '<u2' if size == 2 else '<f4'
        values = np.memmap(folder/'logits.bin', dtype=dtype, mode='r', shape=(len(rows), width))
        return run, rows, values
    data = {arm:load(arm) for arm in arms}
    results = {}
    for a,b in combinations(arms,2):
        ra,ma,x = data[a]; rb,mb,y = data[b]
        if any(ra[k] != rb[k] for k in ('profile_sha256','prompt_sha256','forced_ids','incremental_rows','first_position','last_position')):
            raise ValueError(f'unmatched prefixes {a} / {b}')
        def floats(r):
            return ((r.astype('<u4') << 16).view('<f4') if r.dtype == np.dtype('<u2') else r).astype(np.float64)
        rows = []
        for i, gold in enumerate(ra['forced_ids']):
            xa, xb = floats(x[i]), floats(y[i])
            if not np.isfinite(xa).all() or not np.isfinite(xb).all():
                raise ValueError(f'nonfinite logits at {model}:{i}')
            gap = xb - xa
            aa, bb = xa.argmax(), xb.argmax()
            def logp(z):
                high = z.max()
                return float(z[gold] - high - np.log(np.exp(z-high).sum()))
            ax,bx=np.linalg.norm(xa),np.linalg.norm(xb)
            rows.append(dict(step=i, token=gold, sampled_a=ma[i]['sampled'], sampled_b=mb[i]['sampled'],
                             argmax_a=int(aa), argmax_b=int(bb), target_logprob_a=logp(xa),
                             target_logprob_b=logp(xb), relative_l2=float(np.linalg.norm(gap)/max(ax,1e-30)),
                             max_abs=float(np.abs(gap).max()), cosine=float(xa@xb/max(ax*bx,1e-30))))
        single=rows[1:]
        lp = [abs(r['target_logprob_a']-r['target_logprob_b']) for r in single]
        results[a+'/'+b]=dict(prefill=rows[0], rows=single, summary=dict(
            decode_rows=len(single), mean_relative_l2=float(np.mean([r['relative_l2'] for r in single])),
            worst_relative_l2=max(r['relative_l2'] for r in single), max_abs=max(r['max_abs'] for r in single),
            minimum_cosine=min(r['cosine'] for r in single), mean_cosine=float(np.mean([r['cosine'] for r in single])),
            argmax_matches=sum(r['argmax_a']==r['argmax_b'] for r in single),
            sampled_matches=sum(r['sampled_a']==r['sampled_b'] for r in single),
            forced_argmax_hits_a=sum(r['argmax_a']==r['token'] for r in single),
            forced_argmax_hits_b=sum(r['argmax_b']==r['token'] for r in single),
            target_logprob_mean_a=float(np.mean([r['target_logprob_a'] for r in single])),
            target_logprob_mean_b=float(np.mean([r['target_logprob_b'] for r in single])),
            target_logprob_mean_abs_delta=float(np.mean(lp)), target_logprob_max_abs_delta=max(lp)))
    measure.save(root/model/'comparison.json', results)
    print(model, json.dumps({k:v['summary'] for k,v in results.items()}), flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=None,help='raw evidence root; defaults to $EVIDENCE/incremental')
    p.add_argument('--models',nargs='+',choices=['27b','35b'],default=['27b','35b'])
    p.add_argument('--arm',action='append',default=[],metavar='NAME=PROBE_EXECUTABLE')
    p.add_argument('--references',type=Path,help='shared seed directory; generated by stock on first run')
    p.add_argument('--steps',type=int,default=48)
    p.add_argument('--compare',nargs='+',metavar='ARM',help='compare already captured data with NumPy')
    a=p.parse_args()
    if not 1 <= a.steps <= 256: p.error('choose 1..256 incremental steps')
    e=Path(os.environ.get('EVIDENCE','.')).resolve()
    root=(a.root or e/'incremental').resolve()
    if a.arm and not (e/'idle.prom').is_file(): p.error('use qualification/window.py for GPU runs')
    if not a.arm and not a.compare: p.error('use --arm and/or --compare')
    for model in a.models:
        for item in a.arm:
            arm, binary=item.split('=',1)
            run_arm(root,model,arm,Path(binary).resolve(strict=True),a.steps,(a.references or root/'references').resolve())
        if a.compare: compare(root,model,a.compare)

if __name__=='__main__': main()
