# wirecomp return-only — RETRACTED as keep win

`wirecomp5r` @ `23ec00d` looked like ~1.13–1.24× vs FUSE5 but was **not** incremental:
keep bar is **DEDUPF5E32**; vs keep it was 0.98–1.03× (noise). `putBytes` stayed full bf16.

See `internal/breakthrough/comm/wirecomp5r-authenticity.md` (coordinator store).

Next: short `payloadBytes` puts + `WIRE_BYTES` counter, measured vs DEDUPF5E32 only.
