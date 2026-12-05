#!/usr/bin/env python3
"""Offline error_pct for INT8 per-row wire compression (bf16 MoE reference)."""
import argparse
import numpy as np


def bf16(x):
    b = np.asarray(x, dtype=np.float32).view(np.uint32)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.view(np.float32)


def quant_rows_int8(x):
    x = np.asarray(x, dtype=np.float32)
    scale = np.max(np.abs(x), axis=1, keepdims=True) / 127.0
    scale = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return (q.astype(np.float32) * scale).astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def expert(x, wg, wu, wd, bg, bu, bd, alpha, beta):
    g = bf16(x @ wg + bg)
    u = x @ wu + bu
    h = bf16(u * bf16(alpha * silu(g * beta)))
    return bf16(h @ wd + bd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--H", type=int, default=2048)
    p.add_argument("--I", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    S, H, I = args.tokens, args.H, args.I
    u = lambda *s: bf16(rng.uniform(-1, 1, size=s).astype(np.float32))
    x = u(S, H)
    experts = [(u(H, I), u(H, I), u(I, H), u(I), u(I), u(H)) for _ in range(2)]
    alpha, beta = float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1))
    probs = rng.dirichlet([1.0, 1.0], size=S).astype(np.float32)

    def run(disp, comb):
        out = np.zeros((S, H), dtype=np.float32)
        xin = quant_rows_int8(x) if disp else x
        for j, w in enumerate(experts):
            y = expert(xin, *w, alpha, beta)
            if comb:
                y = quant_rows_int8(y)
            out = bf16(out + bf16(y * probs[:, j : j + 1]))
        return out

    ref = run(False, False)
    for name, d, c in (("disp", True, False), ("comb", False, True), ("both", True, True)):
        out = run(d, c)
        ok = np.isclose(out, ref, rtol=0.08, atol=8e-3)
        print(f"{name}: error_pct={100.0 * (1 - ok.mean()):.4f}")


if __name__ == "__main__":
    main()
