#!/usr/bin/env python3
"""Compact tables from NVSHMEM perftest outputs under <job>/comm/*.txt: comm_table.py COMM_DIR"""
import glob
import os
import re
import sys

SIZES = [4096, 16384, 65536, 262144, 524288, 1048576, 4194304, 16777216, 67108864]


def tables(path):
    """Return {header: {scope-or-None: {size: value}}} for each '#name' table in a perftest log."""
    out, cur, hdr = {}, None, None
    for line in open(path, errors="replace"):
        if line.startswith("#"):
            hdr = line.strip()[1:]
            cur = out.setdefault(hdr, {})
            continue
        m = re.match(r"^(\d+)\s+(\S+)\s+([\d.]+)(?:\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+))?\s*$", line)
        if m and cur is not None:
            size, scope = int(m.group(1)), m.group(2)
            cur.setdefault(scope, {})[size] = [float(x) for x in m.groups()[2:] if x is not None]
    return out


def fmt(v):
    return "-" if v is None else f"{v:.2f}"


def main():
    d = sys.argv[1]
    print("### put_bw GB/s (unidirectional unless noted)")
    print("| run | " + " | ".join(f"{s // 1024}K" if s < 1 << 20 else f"{s >> 20}M" for s in SIZES) + " | peak |")
    print("|---|" + "---|" * (len(SIZES) + 1))
    for f in sorted(glob.glob(os.path.join(d, "*put_bw*.txt"))):
        t = tables(f)
        name = os.path.basename(f)[:-4]
        for hdr, scopes in t.items():
            rows = scopes.get("None", {})
            if not rows:
                continue
            pk = max(v[0] for v in rows.values())
            print(f"| {name} ({hdr}) | " + " | ".join(fmt(rows.get(s, [None])[0]) for s in SIZES) + f" | {pk:.2f} |")
    print("\n### latency us (one-sided put thread scope, put+signal ping-pong round trip)")
    for f in sorted(glob.glob(os.path.join(d, "*lat*.txt")) + glob.glob(os.path.join(d, "*pingpong*.txt"))):
        t = tables(f)
        name = os.path.basename(f)[:-4]
        for hdr, scopes in t.items():
            for sc, rows in scopes.items():
                ks = [8, 1024, 65536, 262144, 1048576, 4194304]
                print(f"| {name} {hdr} {sc} | " + " | ".join(f"{k}B={fmt(rows.get(k, [None])[0])}" for k in ks) + " |")
    print("\n### alltoall (size per PE-pair B: latency us / algbw GB/s / busbw GB/s)")
    for f in sorted(glob.glob(os.path.join(d, "*alltoall*.txt"))):
        t = tables(f)
        name = os.path.basename(f)[:-4]
        for hdr, scopes in t.items():
            for sc, rows in scopes.items():
                print(f"| {name} | " + " | ".join(
                    f"{k}B={v[0]:.0f}us/{v[3]:.1f}/{v[4]:.1f}" for k, v in sorted(rows.items()) if len(v) >= 5) + " |")


if __name__ == "__main__":
    main()
