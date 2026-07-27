#!/usr/bin/env python3
# CPU baseline benchmark, protocol-matched to embedAI/week1 benchmark_fp32.py
# (random (1,3,640,640) input, 10 warmup + 100 timed runs) so the numbers are
# directly comparable with the RK3588 NPU figures.
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort


def read_first(path, cast=str, default=None):
    try:
        with open(path) as f:
            return cast(f.read().strip())
    except Exception:
        return default


def soc_state():
    """Pi throttles hard under load; a benchmark without thermal context is noise."""
    temp = read_first("/sys/class/thermal/thermal_zone0/temp", int)
    freq = read_first("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", int)
    return {
        "temp_c": round(temp / 1000, 1) if temp else None,
        "cpu_mhz": round(freq / 1000) if freq else None,
    }


def bench(model_path, threads, warmup=10, runs=100):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])

    name = sess.get_inputs()[0].name
    dummy = np.random.randn(1, 3, 640, 640).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {name: dummy})

    before = soc_state()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {name: dummy})
        times.append((time.perf_counter() - t0) * 1000)
    after = soc_state()

    t = np.array(times)
    return {
        "model": os.path.basename(model_path),
        "size_mb": round(os.path.getsize(model_path) / 1024 / 1024, 2),
        "threads": threads,
        "mean_ms": round(float(t.mean()), 1),
        "p50_ms": round(float(np.median(t)), 1),
        "p99_ms": round(float(np.percentile(t, 99)), 1),
        "min_ms": round(float(t.min()), 1),
        "max_ms": round(float(t.max()), 1),
        "fps": round(1000 / float(t.mean()), 2),
        "soc_before": before,
        "soc_after": after,
    }


if __name__ == "__main__":
    results = []
    for model in sys.argv[1:]:
        for threads in (4, 1):
            r = bench(model, threads)
            results.append(r)
            print(
                f"{r['model']:<22} {r['threads']}T  "
                f"mean {r['mean_ms']:>7.1f} ms  p99 {r['p99_ms']:>7.1f}  "
                f"{r['fps']:>6.2f} FPS  "
                f"{r['soc_after']['temp_c']}C/{r['soc_after']['cpu_mhz']}MHz",
                flush=True,
            )
    with open("bench_results.json", "w") as f:
        json.dump(results, f, indent=2)
