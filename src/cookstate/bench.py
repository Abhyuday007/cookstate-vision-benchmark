from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .utils import system_info, write_json


def benchmark_onnx(
    model_path: str | Path,
    sample: np.ndarray,
    warmup_runs: int = 20,
    timed_runs: int = 200,
    repeats: int = 3,
    threads: int = 1,
) -> dict:
    """Benchmark batch-one ONNX inference and report repeat-level median and p95."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    feed = {input_name: sample}
    for _ in range(warmup_runs):
        session.run(None, feed)
    measurements = []
    for _ in range(repeats):
        durations = []
        for _ in range(timed_runs):
            start = time.perf_counter_ns()
            session.run(None, feed)
            durations.append((time.perf_counter_ns() - start) / 1_000_000)
        measurements.append(
            {
                "median_ms": float(np.median(durations)),
                "p95_ms": float(np.percentile(durations, 95)),
                "throughput_images_per_second": float(1000.0 / np.median(durations)),
            }
        )
    return {
        "model": str(model_path),
        "batch_size": int(sample.shape[0]),
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "repeats": repeats,
        "intra_op_threads": threads if threads else "all",
        "measurements": measurements,
        "median_ms_range": [
            min(item["median_ms"] for item in measurements),
            max(item["median_ms"] for item in measurements),
        ],
        "system": system_info(),
    }


def save_benchmark(path: str | Path, result: dict) -> None:
    """Write a latency measurement to traceable JSON."""
    write_json(path, result)

