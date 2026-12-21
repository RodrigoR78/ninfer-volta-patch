# HANDOFF - ninfer-volta-patch

House rules: [../HERMES-HANDOFFS.md](../HERMES-HANDOFFS.md).

## What it is
Mail patches (`patches/`) that give `iamwavecut/ninfer-all` (release 2026-12-09.1, `b38f0019`) Volta SM70 speed on the
Tesla PG500-216: INT8/FP8 prefill, gated-delta-net kernels, CUTLASS FP16 projections. Donor for comparison = `drcain1/ninfer-volta`.
Upstream repo is s-bed's; our private copy = RodrigoR78/ninfer-volta-patch (`origin`).

## Status (2026-12-21)
- `main` = R1219 series (fast-forwarded 2026-12-21 from `rr/rebase-20261219-vision` @9b7ca55): s-bed 0001-0005 rebased onto
  upstream 2026-12-19.11 (`474a055c`) + our SM70 vision attention 0006-0011 (= old `patches-ai01/0101-0106`).
- 2026-12-21: PR #6 head = `0addd89` (s-bed delta review of 8b5ffc8: no bugs, 2 P3 nits fixed in 0addd89, comment + README only) = main + `0012-sm70-vision-attn-tail-and-range` (fixes the two Codex P2s, folded
  into #6 so s-bed reviews one PR; threads answered). Exact tail via a tensor-core correction pass + safe-mode replay for
  BF16 > 65,504. Costs cold vision tower +3-9% vs 0011 (1,920 / 2,560 px: 1.73 -> 1.79 / 3.28 -> 3.58 s), all of it
  the tail pass; base path within 3%. Evidence: `results/sm70-rebase-20261219/` "Review follow-up 2" + `raw/p2fix/`
  (incl. `kernel-bench.cu`, a standalone kernel timer that runs next to a loaded model).
  DEPLOYED 2026-12-21 10:16 EST (owner OK): E4 `/srv/llm/bin/ninfer-nvfp4-981e50da6` (engine fork PR #2, tag
  `prod-981e50da6`) on ninfer-all-qwen3.8-27b + ninfer-all-qwen4-35b-nvfp4; our main has 0012 since PR #3.
  Rollback: config.yaml.bak-20261221-pre-981e50da6. Main engine also ported (owner 12-21):
  `ninfer-volta-qwen4-35b` on `/srv/llm/bin/ninfer-volta-f4e8f150` since 11:25 AM EST (RodrigoR78/ninfer-volta-v100
  `ai01-vision` f4e8f150 = 0011 + 0012; cold images +3/+8/+12 % at 1024/1920/2560 px, left as is by owner;
  rollback config.yaml.bak-20261221-pre-volta-f4e8f150). That engine is not deterministic run to run even at
  temp 0 / top-k 1, so greedy parity there is checked against an old-vs-old repeat, not byte-identical.
  Work trees on ai01: `/srv/llm/src/ai01patches/p2fix` (clean 474a055c + 0001-0012, commit `22bda68c1`, bench/ variants),
  `/srv/llm/src/ai01patches/sbpr` (PR build tree, src at 9ce057871 + final kernel in the worktree).
- Live on ai01 since 2026-12-20 07:04 EST: 27B + 35B nvfp4 llama-swap entries on `/srv/llm/bin/ninfer-nvfp4-3305c03c3`, built from
  ninfer-all tree `/srv/llm/src/ai01patches/rebase-20261219/src` branch `ai01/rebase-20261219` (also on GitHub
  `RodrigoR78/ninfer-all-v100`, same branch, tag `prod-3305c03c3`).
- Branches (cleaned 2026-12-21): only `main` + `rr/rebase-20261219-vision` (head of open s-bed PR #6: delete it once
  PR #6 merges). Old work is in tags: `archive/ai01-patches` (pre-rebase series, was `ai01/patches`), `archive/d1-fix-ours`
  (ecfa821, superseded by f041feb71). `rr/volta-improvements` deleted (PR #1 merged, its HANDOFF.md is on main).
- `.pr-body-d1.md` is untracked on purpose, leave it.

## PR process (since 2026-12-21, owner)
- `main` = the patch series running on ai01. Protected on GitHub: PR only, no force-push, admins included
  (jumper01 clone also has a `pre-push` hook). Merge commits only; branches auto-delete on merge.
- Our own work: branch `feat|fix|perf|exp|docs/<topic>` from `main`, PR into our `main`.
  PR body: Why / Change / Verification (ai01 qualification + evidence path) / Deploy-rollback.
  Merge = promote, after owner OK; then tag `prod-<sha9>` if it changes what ai01 runs.
- Contributions to s-bed: branch `rr/<topic>` from `upstream/main` (NOT our main - it carries HANDOFF.md),
  PR to s-bed/ninfer-volta-patch, then a follow-up PR into our `main`.
- Rebased series (new upstream base) don't descend from `main`: run `git merge -s ours main` on the branch
  before the PR.
- Engine fork process + full rules: RodrigoR78/ninfer-all-v100 `v100-port/PR-PROCESS.md`.

### PR log
| PR | Date | Repo | Branch | Result |
|---|---|---|---|---|
| s-bed #1 | 2026-12-11 | s-bed | rr/volta-improvements | merged (D1 + D8a) |
| s-bed #6 | 2026-12-20 | s-bed | rr/rebase-20261219-vision | open (R1219 + vision 0006-0012); our main fast-forwarded to 9b7ca55 2026-12-21; 0012 (8b5ffc8; P3 nits 0addd89) pushed 12-21, P2 threads answered |
| #1 | 2026-12-21 | ours | docs/pr-process | this process |
| #2 | 2026-12-21 | ours | docs/handoff-p2fix | HANDOFF for 0012 (merged) |
| #3 | 2026-12-21 | ours | feat/0012-prod (copy of rr/rebase-20261219-vision) | 0012 onto main, deployed (merged) |
| #4 | 2026-12-21 | ours | docs/handoff-prod-0012 | HANDOFF: 0012 deployed (merged) |
| #5 | 2026-12-21 | ours | docs/handoff-main-engine | HANDOFF: main engine ported too |

## Where things are
- `README.md` benchmark tables; `CHANGELOG.md`; `AGENTS.md` build/qualification rules.
- `TODO.md` = speed-parity roadmap (D1, D2, P1, ... items; read section 0 session rules first).
- `qualification/` scripts (`window.py`, microbenches), `results/` evidence (large JSONs: never read raw).
- Related: `../ninfer-v100-port/VOLTA-PATCH-COMPARISON-2026-12-10.md`.

## Next steps
- s-bed PR #6: wait for s-bed's review of 0012 (no nudging). After merge: follow-up PR into our main, delete the branch.
- Only if resumed: one TODO.md item per session (gap vs donor: 35B prefill 2,989 vs 3,308 tok/s at 32K).
- Next PR candidates: NVFP4 group 0201-0212 (ask s-bed about scope), context store to upstream ninfer-all.
