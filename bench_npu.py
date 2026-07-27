#!/usr/bin/env python3
# RK3588 NPU benchmark, sweeping input layout/dtype as an explicit variable.
#
# The first run fed float32 NCHW and got ~20 FPS with no core scaling, which is
# the signature of the runtime doing a CPU-side transpose + quantize before the
# NPU ever sees the tensor. uint8 NHWC is what a camera actually produces and
# what the model was built for, so it is the honest "inference only" number.
# Sweeping all three makes the cost of getting this wrong measurable instead of
# invisible.
import json
import os
import sys
import time

import numpy as np
from rknnlite.api import RKNNLite

CORE_MODES = [
    ("3core", RKNNLite.NPU_CORE_0_1_2),
    ("2core", RKNNLite.NPU_CORE_0_1),
    ("1core", RKNNLite.NPU_CORE_0),
]

INPUTS = [
    ("uint8-nhwc", lambda: np.random.randint(0, 256, (1, 640, 640, 3), dtype=np.uint8), "nhwc"),
    ("fp32-nhwc", lambda: np.random.randn(1, 640, 640, 3).astype(np.float32), "nhwc"),
    ("fp32-nchw", lambda: np.random.randn(1, 3, 640, 640).astype(np.float32), "nchw"),
]


def soc_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return round(int(f.read().strip()) / 1000, 1)
    except Exception:
        return None


def bench(model_path, core_name, core_mask, in_name, make_in, fmt, warmup=10, runs=100):
    rknn = RKNNLite(verbose=False)
    if rknn.load_rknn(model_path) != 0:
        raise RuntimeError("load_rknn failed")
    if rknn.init_runtime(core_mask=core_mask) != 0:
        raise RuntimeError("init_runtime failed")

    dummy = make_in()
    if rknn.inference(inputs=[dummy], data_format=fmt) is None:
        rknn.release()
        raise RuntimeError("inference returned None")

    for _ in range(warmup):
        rknn.inference(inputs=[dummy], data_format=fmt)

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        rknn.inference(inputs=[dummy], data_format=fmt)
        times.append((time.perf_counter() - t0) * 1000)
    temp = soc_temp()
    rknn.release()

    t = np.array(times)
    return {
        "model": os.path.basename(model_path),
        "cores": core_name,
        "input": in_name,
        "mean_ms": round(float(t.mean()), 2),
        "p50_ms": round(float(np.median(t)), 2),
        "p99_ms": round(float(np.percentile(t, 99)), 2),
        "min_ms": round(float(t.min()), 2),
        "max_ms": round(float(t.max()), 2),
        "fps": round(1000 / float(t.mean()), 2),
        "temp_c": temp,
    }


if __name__ == "__main__":
    results = []
    for model in sys.argv[1:]:
        for in_name, make_in, fmt in INPUTS:
            for core_name, core_mask in CORE_MODES:
                try:
                    r = bench(model, core_name, core_mask, in_name, make_in, fmt)
                except Exception as exc:
                    print(f"{os.path.basename(model):<22} {in_name:<11} {core_name}  FAILED: {exc}", flush=True)
                    continue
                results.append(r)
                print(
                    f"{r['model']:<22} {r['input']:<11} {r['cores']:<6} "
                    f"mean {r['mean_ms']:>7.2f} ms  p99 {r['p99_ms']:>7.2f}  "
                    f"{r['fps']:>6.2f} FPS  {r['temp_c']}C",
                    flush=True,
                )
    with open("bench_npu_results.json", "w") as f:
        json.dump(results, f, indent=2)
