# wirecomp return-only — fix tip

**Branch:** `cursor/wirecomp-fix-c669` @ `e245d81`

## Config
- `FLASHMOE_WIRE_COMPRESS=ON`
- `FLASHMOE_WIRE_COMPRESS_DISPATCH=OFF`
- `FLASHMOE_WIRE_COMPRESS_RETURN=ON`
- Full bf16-sized return puts (short puts unsafe on Slingshot/CXI)

## Fixes vs broken `wirecomp1`
1. **Heap index:** dequant/combine at `<1,1>(expertPeer, lex)` (not home rank).
2. **CTA dequant:** expand in combine tile0 via `dequantCta` (subscriber-serial was ~190ms + residual err).

## Measured (partial)
| job | note |
|---|---|
| 62726411 | gate g1/g4 err=0 |
| 62725539 | before heap fix: ~33% err / ~180ms |
| 62727253 | after heap fix, serial dequant: ~3.6% err / ~192ms |
| e245d81 CTA tip | g8/g16 remeasure pending (queue cancel storm) |

Do **not** cite older “wirecomp5r WIN” jobs 62721216/218/767 — not reproducible as a true compress round-trip.
