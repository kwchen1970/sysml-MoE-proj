# Wirecomp return-path fix (`cursor/wirecomp-fix-c669`)

## Tip `9c673a4` (LOSSY=OFF, full bf16 return puts)

Plumbing fixes for the original g8/g16 ~60% `error_pct` failure are in tree:
heap-index alignment, CTA dequant sync on a dedicated `tileSync` upper half,
full-sized CXI puts. Lossy INT8 codec defaults **OFF** under full puts (see RCA).

### Gate
- g1/g4 job **62734595**: err=0

### g8 vs FUSE5 (job **62734599**, REPS=4, err=0 all ranks)

| S | fuse5 med | wirecomp med | fuse5/wire |
|---:|---:|---:|---:|
| 4096 | 3.119 | 3.098 | 1.007× |
| 8192 | 6.268 | 6.303 | 0.995× |
| 16384 | 12.546 | 12.790 | 0.981× |

### g16 vs FUSE5 (job **62734600**, REPS=3, err=0)

| S | fuse5 med | wirecomp med | fuse5/wire |
|---:|---:|---:|---:|
| 4096 | 4.985 | 4.857 | 1.026× |
| 8192 | 10.064 | 9.900 | 1.017× |

### Lossy INT8 (prior tip, LOSSY=ON)
g8 S4096 jobs **62733187** / **62733723**: err≈3.6%, lat≈5.3–5.9 ms vs FUSE5 ≈3.0 ms.
Short `payloadBytes()` puts remain unsafe on Slingshot (~61% err).

Do **not** cite older “wirecomp5r WIN” jobs 62721216/218/767 — not reproducible as a true compress round-trip.
