# HANDOFF - ninfer-volta-patch

House rules: [../HERMES-HANDOFFS.md](../HERMES-HANDOFFS.md).

## What it is
Mail patches (`patches/`) that give `iamwavecut/ninfer-all` (release 2026-12-09.1, `b38f0019`) Volta SM70 speed on the
Tesla PG500-216: INT8/FP8 prefill, gated-delta-net kernels, CUTLASS FP16 projections. Donor for comparison = `drcain1/ninfer-volta`.
Upstream repo is s-bed's; our private copy = RodrigoR78/ninfer-volta-patch (`origin`).

## Status (2026-12-13)
- Experiment finished for now. PR #1 (D1 + D8a) merged 2026-12-11; the prefill port ran as ai01 main on 12-11.
- ai01 main is now `ninfer-volta-qwen4-35b` (drcain1 engine, our fork: `../ninfer-volta-v100/`); this repo is kept for further work only.
- Local branch `rr/volta-improvements` (HEAD a630359); `.pr-body-d1.md` is untracked on purpose, leave it.

## Where things are
- `README.md` benchmark tables; `CHANGELOG.md`; `AGENTS.md` build/qualification rules.
- `TODO.md` = speed-parity roadmap (D1, D2, P1, ... items; read section 0 session rules first).
- `qualification/` scripts (`window.py`, microbenches), `results/` evidence (large JSONs: never read raw).
- Related: `../ninfer-v100-port/VOLTA-PATCH-COMPARISON-2026-12-10.md`.

## Next steps
- Only if resumed: one TODO.md item per session (gap vs donor: 35B prefill 2,989 vs 3,308 tok/s at 32K).
- Nothing pending on ai01; no llama-swap entry uses this build.
