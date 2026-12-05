# Expert-major scan (FUSE3) — evidence pack

Absolute folder: `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/`

---

## 1. Why investigate (motivation)

NCU at **4 GPU, E=128** showed **~4.11 GB DRAM read/rank** vs **~0.805 GB** if each expert’s weights were read once (~**5.1×**). Peer-major enqueue walks all experts of peer0 then peer1…, so the same ~24 MB weight set is cold by the time that expert’s next peer arrives.

![DRAM motivation](diagrams/07_fuse3_motivation_dram.png)

Path: `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/07_fuse3_motivation_dram.png`  
Source writeup: `/Users/ryanfujii/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-ncu-epi47f.md`

---

## 2. What changed (visual)

**Peer-major → expert-major** visit order of the (peer × expert) flag grid so all peers of one expert run back-to-back and weights stay in L2.

![scan order](diagrams/04_fuse3_scan.png)

Path: `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/04_fuse3_scan.png`

Glossary (slab / peer):

![slab peer](diagrams/06_slab_peer_explained.png)

Path: `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/06_slab_peer_explained.png`

---

## 3. Before / after vs paper

FUSE3 stack (= expert-major **on FUSE1**) vs paper, **4 GPU experts sweep**, T2C confirm (jobs `62581869`, `62581870`, `62594993`):

![vs paper experts](diagrams/08_fuse3_vs_paper_experts.png)

Path: `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/08_fuse3_vs_paper_experts.png`

Hero case **E=128**:

![hero e128](diagrams/09_fuse3_hero_e128.png)

Path: `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/09_fuse3_hero_e128.png`

| E (4 GPU, S=4096, I=2048) | Paper ms | FUSE3 ms | Speedup |
|---|---:|---:|---:|
| 8 | 1.87 | 1.53 | 1.22× |
| 16 | 1.89 | 1.52 | 1.24× |
| 32 | 1.92 | 1.61 | 1.20× |
| **128** | **4.11** | **3.05** | **1.35×** |

Full-suite gate plots (all cases):

- `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/10_fuse3_t2c_full_suite_latency.png`
- `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/11_fuse3_t2c_full_suite_speedup.png`

Suite geo vs paper (T2C): **~1.15×**.

---

## Honest note on “expert-major alone”

The **dramatic E=128 vs paper** win is the **FUSE1+FUSE3 stack** (adaptive `bM=64` removes padding; expert-major helps weight reuse).  
Expert-major’s **incremental** gain on top of FUSE1 was smaller in paired runs (~**−4%** at g4 E=128 in T0; suite vs FUSE1 ~**+3%**). FUSE-4 NCU still saw ~3× ideal DRAM after FUSE3 — full multi-peer batching was never built.

For a poster: use **DRAM 5×** as why you looked, **scan-order diagram** as what you did, **E=128 vs paper** as the headline result, and optionally one line that FUSE1+FUSE3 both attack that shape.
