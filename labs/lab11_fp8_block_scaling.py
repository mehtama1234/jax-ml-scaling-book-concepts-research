#!/usr/bin/env python3
"""Lab 11: FP8 Dynamic Range — Per-Tensor Scaling vs. Block-Wise Tile Scaling Under Outliers."""
from __future__ import annotations

import math
import random


def _quantize_uniform_fp8_sim(vals: list[float], max_abs: float, levels: int = 127) -> list[float]:
    # Simulate coarse 8-bit quantization grid scaled by max_abs
    if max_abs < 1e-12:
        return [0.0 for _ in vals]
    step = max_abs / levels
    return [round(v / step) * step for v in vals]


def simulate() -> dict:
    rng = random.Random(7)
    n = 1024
    # 99% normal activations N(0, 1) + 1% outlier channels (magnitude ~100)
    x = [rng.gauss(0.0, 1.0) for _ in range(n)]
    outlier_idx = set(range(0, n, 100))
    for i in outlier_idx:
        x[i] = 100.0 if (i % 200 == 0) else -100.0

    # 1. Per-tensor scaling (single global amax = 100.0)
    q_global = _quantize_uniform_fp8_sim(x, max(abs(v) for v in x))

    # 2. Block-wise scaling (block size = 32)
    q_block = []
    block = 32
    for start in range(0, n, block):
        chunk = x[start:start + block]
        q_block.extend(_quantize_uniform_fp8_sim(chunk, max(abs(v) for v in chunk)))

    # Measure MSE on the 99% normal activations (excluding outliers)
    normal_idx = [i for i in range(n) if i not in outlier_idx]
    mse_global = sum((x[i] - q_global[i]) ** 2 for i in normal_idx) / len(normal_idx)
    mse_block = sum((x[i] - q_block[i]) ** 2 for i in normal_idx) / len(normal_idx)
    zeros_global = sum(1 for i in normal_idx if q_global[i] == 0.0) / len(normal_idx)
    zeros_block = sum(1 for i in normal_idx if q_block[i] == 0.0) / len(normal_idx)

    mse_reduction = mse_global / max(mse_block, 1e-12)
    assert mse_reduction > 2.5, "Block-wise scaling must sharply cut normal-entry quantization MSE"

    return {
        "lab_id": "lab11_fp8_block_scaling",
        "topic": "FP8 Mixed-Precision Training, Dynamic Block Scaling & Memory-Bandwidth Relief",
        "fundamental_limit": "boundary_constraint",
        "metrics": {
            "outlier_magnitude": 100.0,
            "per_tensor_normal_mse": round(mse_global, 5),
            "block32_normal_mse": round(mse_block, 5),
            "mse_reduction_x": round(mse_reduction, 2),
            "per_tensor_underflow_zero_pct": round(100.0 * zeros_global, 1),
            "block32_underflow_zero_pct": round(100.0 * zeros_block, 1),
        },
        "takeaway": (
            f"Under 1% 100x outliers, per-tensor 8-bit scaling zeros out {100*zeros_global:.1f}% "
            f"of normal activations (MSE {mse_global:.4f}); 32-element block scaling confines "
            f"outliers to local blocks, cutting normal MSE {mse_reduction:.2f}x to {mse_block:.4f}."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
