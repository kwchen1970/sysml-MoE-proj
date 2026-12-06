"""Capture user quota on a login node; compute nodes lack GPFS quota tools."""
import json
import socket
import subprocess
import time
from pathlib import Path


def read_report(path, now=None):
    report = json.loads(Path(path).read_text())
    age = (time.time() if now is None else now) - report['collected_unix']
    if not 0 <= age <= 86400:
        raise ValueError('Quota preflight must be refreshed on a login node within 24 hours')
    return report['showquota']


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    quota = subprocess.check_output(['showquota'], universal_newlines=True)
    # Exclusive creation preserves previous storage evidence.
    with args.output.open('x') as handle:
        json.dump(dict(collected_unix=time.time(), host=socket.gethostname(), showquota=quota), handle, indent=2)
    print(quota)
    print(args.output)
