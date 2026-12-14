"""Run once per fresh process on a Mac with the Quickstart model already cached."""

from __future__ import annotations

import argparse
import json
import subprocess
import time

import mlx.core as mx

from mlxrl.cli import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequential", action="store_true")
    args = parser.parse_args()
    backend = "sequential" if args.sequential else "batched"
    start = time.perf_counter()
    main(
        ["train", "--output", f"runs/{backend}.npz"] + (["--sequential"] if args.sequential else [])
    )
    mx.synchronize()  # Benchmark boundary after the final checkpoint and diagnostic write.
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            {
                "chip": subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
                ).strip(),
                "memory_gib": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30,
                "rollout": backend,
                "seconds": round(elapsed, 3),
                "peak_mlx_gb": round(mx.get_peak_memory() / 1e9, 3),
            }
        )
    )
