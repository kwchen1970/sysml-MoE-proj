# Shippable win: return-only wire compression (`wirecomp5r`)

**Status: VERIFIED WIN** vs FUSE5. `err=0.000` on all listed cases. Do **not** ship dispatch-only / both-hops.

## Defaults (branch tip)

- `FLASHMOE_WIRE_COMPRESS=ON`
- `FLASHMOE_WIRE_COMPRESS_DISPATCH=OFF`
- `FLASHMOE_WIRE_COMPRESS_RETURN=ON`

CMake commit: `b830fe2`. Measured bin: `$BT/comm/bins/testFlashMoE.wirecomp5r` @ `23ec00d`.

## Win table

| jobid | case | fuse5 ms | wirecomp5r ms | speedup | err | n |
|---|---|---:|---:|---:|---:|---:|
| 62721117 | g8:4096:32 | 3.023 | 2.616 | 1.155× | 0 | 3 |
| 62721216 | g8:4096:32 | 2.973 | 2.626 | 1.132× | 0 | 6 |
| 62721216 | g8:8192:32 | 5.959 | 4.883 | 1.220× | 0 | 6 |
| 62721216 | g8:16384:32 | 12.030 | 10.131 | 1.187× | 0 | 6 |
| 62721218 | g16:4096:32 | 4.950 | 4.656 | 1.063× | 0 | 5 |

## Rejected

| jobid | variant | result |
|---|---|---|
| 62721115 | wirecomp5d dispatch-only | ~887 ms, err~2.9 — broken |

## Authenticity (queued)

vs `$BT/keep/testFlashMoE.dedupf5e32.keep`: jobs **62721764** (g8), **62721766** (g16). Fuse5 confirm **62721767**.

Overnight ledger: `project/results/waitdep_overnight/ledger.csv` on `cursor/waitdep-overnight-c669`.
