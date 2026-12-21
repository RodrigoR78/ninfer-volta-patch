# HANDOFF - ninfer-volta-patch

House rules: [../HERMES-HANDOFFS.md](../HERMES-HANDOFFS.md).

## What it is
Mail patches (`patches/`) that give `iamwavecut/ninfer-all` (release 2026-12-09.1, `b38f0019`) Volta SM70 speed on the
Tesla PG500-216: INT8/FP8 prefill, gated-delta-net kernels, CUTLASS FP16 projections. Donor for comparison = `drcain1/ninfer-volta`.
Upstream repo is s-bed's; our private copy = RodrigoR78/ninfer-volta-patch (`origin`).

## Status (2026-12-21)
- `main` = R1219 series (fast-forwarded 2026-12-21 from `rr/rebase-20261219-vision` @9b7ca55): s-bed 0001-0005 rebased onto
  upstream 2026-12-19.11 (`474a055c`) + our SM70 vision attention 0006-0011 (= old `patches-ai01/0101-0106`). Same content as s-bed PR #6.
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
| s-bed #6 | 2026-12-20 | s-bed | rr/rebase-20261219-vision | open (R1219 + vision 0006-0011); our main fast-forwarded to it 2026-12-21 |
| #1 | 2026-12-21 | ours | docs/pr-process | this process |

## Where things are
- `README.md` benchmark tables; `CHANGELOG.md`; `AGENTS.md` build/qualification rules.
- `TODO.md` = speed-parity roadmap (D1, D2, P1, ... items; read section 0 session rules first).
- `qualification/` scripts (`window.py`, microbenches), `results/` evidence (large JSONs: never read raw).
- Related: `../ninfer-v100-port/VOLTA-PATCH-COMPARISON-2026-12-10.md`.

## Next steps
- Only if resumed: one TODO.md item per session (gap vs donor: 35B prefill 2,989 vs 3,308 tok/s at 32K).
- Next PR candidates: NVFP4 group 0201-0212 (ask s-bed about scope), context store to upstream ninfer-all.
