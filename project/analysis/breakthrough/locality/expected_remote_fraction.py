#!/usr/bin/env python3
"""Offline expected remote-fraction under blocked placement + locality-biased top-k.

Simulates the bench gate: softmax over random logits, then top-k with
score' = p + lambda * 1_same_node. Reports same-GPU / same-node / remote-node
fractions for g8 and g16 (Perlmutter 4 GPU/node, blocked experts).
"""
from __future__ import annotations

import argparse
import math
import random
from collections import Counter


def softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    ex = [math.exp(x - m) for x in xs]
    z = sum(ex)
    return [e / z for e in ex]


def topk_biased(probs: list[float], k: int, same_node: list[bool], lam: float) -> list[int]:
    chosen = []
    used = set()
    for _ in range(k):
        best_i, best = -1, -1e300
        for i, p in enumerate(probs):
            if i in used:
                continue
            score = p + (lam if same_node[i] else 0.0)
            if score > best:
                best, best_i = score, i
        used.add(best_i)
        chosen.append(best_i)
    return chosen


def simulate(world: int, node_size: int, E: int, k: int, S: int, lam: float, seed: int = 0) -> dict:
    rng = random.Random(seed)
    n_lx = E // world
    counts = Counter()
    for rank in range(world):
        my_node = rank // node_size
        same_node = [(e // n_lx) // node_size == my_node for e in range(E)]
        same_gpu = [(e // n_lx) == rank for e in range(E)]
        for _ in range(S):
            logits = [rng.gauss(0.0, 1.0) for _ in range(E)]
            probs = softmax(logits)
            picks = topk_biased(probs, k, same_node, lam)
            for e in picks:
                if same_gpu[e]:
                    counts["same_gpu"] += 1
                elif same_node[e]:
                    counts["same_node_offgpu"] += 1
                else:
                    counts["remote_node"] += 1
    total = sum(counts.values()) or 1
    return {
        "world": world,
        "lambda": lam,
        "total": total,
        "frac_same_gpu": counts["same_gpu"] / total,
        "frac_same_node": (counts["same_gpu"] + counts["same_node_offgpu"]) / total,
        "frac_remote": counts["remote_node"] / total,
        # Placement-only (uniform, no score bias): closed form
        "uniform_frac_remote": 1.0 - (node_size / world),
        "uniform_frac_same_gpu": 1.0 / world,
        "uniform_frac_same_node": node_size / world,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=4096)
    ap.add_argument("--E", type=int, default=32)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--lambdas", default="0,0.01,0.05,0.1,0.5,1,10")
    args = ap.parse_args()
    lams = [float(x) for x in args.lambdas.split(",") if x.strip()]
    print("world,lambda,frac_same_gpu,frac_same_node,frac_remote,uniform_frac_remote")
    for world in (8, 16):
        for lam in lams:
            r = simulate(world, 4, args.E, args.k, args.S, lam, seed=world * 1000 + int(lam * 1000))
            print(
                f"{r['world']},{r['lambda']:.6g},{r['frac_same_gpu']:.6f},"
                f"{r['frac_same_node']:.6f},{r['frac_remote']:.6f},{r['uniform_frac_remote']:.6f}"
            )


if __name__ == "__main__":
    main()
