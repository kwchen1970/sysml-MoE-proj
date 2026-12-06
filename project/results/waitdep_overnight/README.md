# Overnight wait_dep drive (wirecomp + retdedup)

**Goal:** for each of wire compression and return pre-reduce, keep iterating until either:
1. **Win:** g8/g16 vs FUSE5 with `err_max ≤ 0.25` and measured latency speedup, or
2. **No-gain:** same err bar with working numerics and no speedup.

Crashes/hangs are bugs, not negative results. Log every job in `ledger.csv`.

## Retdedup status (2026-12-05 ET) — mandate (b)

`retdedup7` @ `2cac27b` (`testFlashMoE.retdedup7`): err≤0.037 on g8+g16 with working return path, but **slower than FUSE5** (g8 ~2.8–3.2×, g16 ~1.5×). Proven no-gain for slab-granularity return pre-reduce. See `retdedup7_verdict.txt`.

Do not treat `retdedupfix@0d1b216` g8 “wins” as return-path wins (returnAgg gated off).

**Blockers to watch**
- NERSC/SSH cert expires **2026-12-06 17:18 America/New_York**
- Allocation GPU hours on `m4999_g`
