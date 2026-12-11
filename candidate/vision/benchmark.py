#!/usr/bin/env python3
"""Sustained sampling-rate benchmark on synthetic clips. Exits 1 below 15 FPS."""
import json
import os
import platform
import sys
import time

import cv2
import numpy as np

import synthetic
from grounder import AsyncGrounder, ColorMockGrounder
from runner import annotate
from segmenter_tracker import VisionPipeline


def bench(w, h, n=600):
    clip = [f for f, _ in synthetic.sequence(n=180, w=w, h=h)]
    pipe = VisionPipeline(AsyncGrounder(ColorMockGrounder(delay=1.0)))
    core, total = [], []
    for i in range(n):
        frame = clip[i % len(clip)]
        start = time.perf_counter()
        out = pipe.process_frame(frame, i / 30, "the red object")
        core.append(out["latency_ms"])
        annotate(frame, pipe.last_mask, out, 30.0)
        total.append((time.perf_counter() - start) * 1000)
        # keep camera pacing so the 1 s mock latency is realistic
        time.sleep(max(0.0, 1 / 60 - (time.perf_counter() - start)))
    row = {"resolution": f"{w}x{h}", "frames": n}
    for name, values in (("process_frame", core), ("with_overlay", total)):
        row[name] = {"avg_ms": round(float(np.mean(values)), 2), "p95_ms": round(float(np.percentile(values, 95)), 2),
                     "max_ms": round(float(max(values)), 1), "fps": round(1000 / float(np.mean(values)), 1)}
    return row


if __name__ == "__main__":
    report = {"machine": platform.platform(), "cpus": os.cpu_count(), "opencv": cv2.__version__,
              "results": [bench(640, 480), bench(1280, 720)]}
    print(json.dumps(report, indent=2))
    ok = all(r["with_overlay"]["fps"] >= 15 and r["with_overlay"]["p95_ms"] <= 1000 / 15 for r in report["results"])
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
