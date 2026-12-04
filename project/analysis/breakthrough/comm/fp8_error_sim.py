#!/usr/bin/env python3
"""Offline estimate of benchmark error_pct if dispatch and/or combine payloads were FP8 e4m3.

Mirrors testFlashMoE: tokens, weights and biases ~ U(-1, 1), gated SiLU MLP, k=2 weighted sum,
bf16 storage between stages, check = isclose(out, ref, rtol=0.08, atol=8e-3) over all outputs.
The reference keeps bf16 payloads; the candidate quantizes the selected payload to e4m3 with a
per-token (per-row) absmax scale.
"""
import argparse

import numpy as np


def bf16(x):
    b = np.asarray(x, dtype=np.float32).view(np.uint32)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.view(np.float32)


def e4m3(x):
    x = np.asarray(x, dtype=np.float32)
    a = np.abs(x)
    e = np.floor(np.log2(np.maximum(a, 2.0 ** -20)))
    e = np.maximum(e, -6.0)
    q = 2.0 ** (e - 3)
    return np.clip(np.round(x / q) * q, -448.0, 448.0).astype(np.float32)


def quant_rows(x, mode):
    if mode == "none":
        return x
    scale = np.max(np.abs(x), axis=1, keepdims=True) / 448.0
    scale = np.where(scale == 0, 1.0, scale)
    return (e4m3(x / scale) * scale).astype(np.float32)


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
        xin = quant_rows(x, disp)
        for j, w in enumerate(experts):
            y = quant_rows(expert(xin, *w, alpha, beta), comb)
            out = bf16(out + bf16(y * probs[:, j:j + 1]))
        return out

    ref = run("none", "none")
    for disp, comb in (("e4m3", "none"), ("none", "e4m3"), ("e4m3", "e4m3")):
        out = run(disp, comb)
        ok = np.isclose(out, ref, rtol=0.08, atol=8e-3)
        print(f"dispatch={disp:5s} combine={comb:5s} error_pct={100.0 * (1 - ok.mean()):.3f}")


if __name__ == "__main__":
    main()
