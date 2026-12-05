# Locality λ sweep vs FUSE5 (g8 / g16)

Perlmutter jobs 2026-12-05: 62715816 (g4 smoke), 62715817 (g8 S4096), 62715818 (g8 S16384), 62715819 (g16 S4096).

- CAND: `testFlashMoE.loc1` @ dd4f5f5 (`BT_LOCALITY_LAMBDA`)
- KEEP: FUSE5 `testFlashMoE.fuse5.keep`
- All reported cases: `error_pct = 0`

See `headline_vs_fuse5.csv` and `lambda_sweep_vs_fuse5.png`.
