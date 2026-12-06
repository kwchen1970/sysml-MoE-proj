"""Build and run scheduler.cuh on a functional host warp; no CUDA installation needed."""
import itertools
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        # host_warp.hpp supplies these APIs only to this temporary test build.
        for name in ("cub/cub.cuh", "cuda/atomic", "cuda/cmath","cuda/type_traits","cuda/std/array", "cute/tensor.hpp",
                     "cute/numeric/integral_constant.hpp", "cutlass/array.h"):
            path = root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        replay = root/"replay"
        subprocess.run([os.getenv("CXX","c++"), "-std=c++20", str(HERE/"host_routing.cpp"),
                        "-o", str(replay)], check=True)
        subprocess.run([str(replay), str(root)], check=True)
        for (tail, trial), profile in itertools.product(
                ((0,0),(0,1),(0,2),(1,0),(0,3),(1,3),(0,4),(0,5),(1,6)), (0,1)):
            bits = (tail, trial, profile)
            definitions = [f"-DFLASHMOE_SCHED_SKIP_TAIL={tail}",
                           f"-DFLASHMOE_AFFINITY_TRIAL={trial}",
                           f"-DFLASHMOE_SCHED_PROFILE={profile}"]
            binary = root/"check"
            subprocess.run([os.getenv("CXX","c++"), "-std=c++20", "-O2", "-pthread",
                            "-fno-strict-aliasing", "-I"+str(root), *definitions,
                            str(HERE/"host_scheduler.cpp"), "-o", str(binary)], check=True)
            print("tail/trial/profile", bits, flush=True)
            subprocess.run([str(binary)], check=True, timeout=90)
