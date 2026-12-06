# Overnight wait_dep drive (wirecomp + retdedup)

**Goal:** for each of wire compression and return pre-reduce, keep iterating until either:
1. **Win:** g8/g16 vs FUSE5 with `err_max ≤ 0.25` and measured latency speedup, or
2. **No-gain:** same err bar with working numerics and no speedup.

Crashes/hangs are bugs, not negative results. Log every job in `ledger.csv`.

**Blockers to watch**
- NERSC/SSH cert expires **2026-12-06 17:18 America/New_York**
- Allocation GPU hours on `m4999_g`

**Success report rule:** only escalate a user-facing win/no-gain when ledger rows show protocol-correct err on g8 and g16.
