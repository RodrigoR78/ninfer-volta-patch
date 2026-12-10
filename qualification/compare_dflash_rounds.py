#!/usr/bin/env python3
"""Compare single-request QUAL_DFLASH_ROUNDS traces of greedy generation on the same prompt."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import struct


def read_rounds(path, prompt_tokens=None):
    # The guarded server runs a short startup generation before the measured request.
    groups = []
    rows = []
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event['event'] == 'draft':
            if rows:
                prior = rows[-1]
                if 'verified' not in prior:
                    raise ValueError(f'unpaired draft at {prior}')
                advance = event['frontier'] - prior['frontier']
                if not 1 <= advance <= prior['verified'] + 1:
                    groups.append(rows)
                    rows = []
            rows.append(event)
        elif event['event'] == 'verify':
            if not rows or rows[-1]['frontier'] != event['frontier'] or 'verified' in rows[-1]:
                raise ValueError(f'unpaired verification at {event}')
            rows[-1]['verified'] = event['columns'] - 1
        else:
            raise ValueError(event)
    if not rows or 'verified' not in rows[-1]:
        raise ValueError(f'incomplete trace {path}')
    groups.append(rows)
    request = path.with_name('block1.json')
    if prompt_tokens is None and request.exists():
        prompt_tokens = json.loads(request.read_text())['prompt_tokens']
    if prompt_tokens is not None:
        groups = [g for g in groups if g[0]['frontier'] == prompt_tokens]
    if len(groups) != 1:
        raise ValueError(f'{path}: expected one measured request; use --prompt-tokens to select it')
    return groups[0]


def summarize(rows):
    # The next anchor's position tells how much of the previous proposal the target kept.
    # The final round has no successor. Its anchor is known and its final output is unobserved.
    start = rows[0]['frontier']
    tokens = []
    for i, row in enumerate(rows):
        if row['frontier'] != start + len(tokens):
            raise ValueError(f'non-contiguous sequence at {row}')
        tokens.append(row['anchor'])
        if not 0 <= row['verified'] <= len(row['ids']):
            raise ValueError(f'verification width exceeds generated drafts at {row}')
        if i + 1 < len(rows):
            accepted = rows[i + 1]['frontier'] - row['frontier'] - 1
            if not 0 <= accepted <= row['verified']:
                raise ValueError(f'invalid accepted prefix at {row}')
            tokens.extend(row['ids'][:accepted])
    hist = Counter(row['verified'] for row in rows)
    unsubmitted = 0
    bypassed_matches = 0
    lost_positions = set()
    match_limit = 0
    first_lost = None
    for row in rows:
        actual = row['frontier'] - start + 1
        available = min(row['extent'], len(tokens) - actual)
        if available <= row['verified']:
            continue
        match_limit += 1
        unsubmitted += available - row['verified']
        matched = 0
        for draft, target in zip(row['ids'][:available], tokens[actual:]):
            if draft != target:
                break
            matched += 1
        if matched > row['verified']:
            bypassed_matches += matched - row['verified']
            lost_positions.update(range(actual + row['verified'], actual + matched))
            if first_lost is None:
                first_lost = dict(offset=actual - 1, offered=row['extent'], verified=row['verified'],
                                  matching_prefix=matched)
    return dict(prompt_tokens=start, rounds=len(rows), generated=sum(len(r['ids']) for r in rows),
                confidence_limited=sum(r['extent'] for r in rows), verified=sum(r['verified'] for r in rows),
                verify_draft_histogram=dict(sorted(hist.items())), accepted_before_final=len(tokens)-len(rows),
                known_output_tokens=len(tokens), known_output_sha256=hashlib.sha256(
                    struct.pack(f'<{len(tokens)}i', *tokens)).hexdigest(),
                assessable_truncated_rounds=match_limit, assessable_unsubmitted_tokens=unsubmitted,
                correct_unsubmitted_prefix_tokens=bypassed_matches,
                unique_correct_unsubmitted_positions=len(lost_positions), first_lost_prefix=first_lost), tokens


def paired(rows_a, rows_b, tokens_a, tokens_b):
    if rows_a[0]['frontier'] != rows_b[0]['frontier']:
        raise ValueError('different prompt lengths')
    start = rows_a[0]['frontier']
    prefix = next((i for i, (a, b) in enumerate(zip(tokens_a, tokens_b)) if a != b),
                  min(len(tokens_a), len(tokens_b)))
    a_at = {r['frontier']: r for r in rows_a}
    b_at = {r['frontier']: r for r in rows_b}
    frontiers = sorted(f for f in a_at.keys() & b_at.keys() if f - start < prefix)
    mismatches = []
    proposal_tokens = 0
    for f in frontiers:
        a, b = a_at[f], b_at[f]
        for j, (x, y) in enumerate(zip(a['ids'], b['ids'])):
            proposal_tokens += 1
            if x != y:
                mismatches.append(dict(offset=f-start, column=j+1, first=x, second=y))
    return dict(shared_output_prefix=prefix, matched_prefix_frontiers=len(frontiers),
                paired_proposal_tokens=proposal_tokens, different_proposal_tokens=len(mismatches),
                first_proposal_difference=mismatches[0] if mismatches else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('traces', nargs='+', metavar='ARM=PATH')
    p.add_argument('--output', type=Path)
    p.add_argument('--prompt-tokens', type=int, help='select the measured request by its initial frontier')
    args = p.parse_args()
    reports, traces, tokens = {}, {}, {}
    for item in args.traces:
        arm, path = item.split('=', 1)
        traces[arm] = read_rounds(Path(path), args.prompt_tokens)
        reports[arm], tokens[arm] = summarize(traces[arm])
    comparisons = {f'{a}/{b}': paired(traces[a], traces[b], tokens[a], tokens[b])
                   for a, b in combinations(reports, 2)}
    output = json.dumps(dict(arms=reports, comparisons=comparisons), indent=2)+'\n'
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
