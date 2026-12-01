#!/usr/bin/env python3
"""Lab 01: Roofline Ridge Point — Memory-Bandwidth Bound vs. Compute Bound Matmul."""
from __future__ import annotations


def _matmul_time_us(B: int, D: int, F: int, peak_tflops: float, hbm_tb_s: float, elem_bytes: int = 2) -> tuple[float, float, float]:
    flops = 2.0 * B * D * F
    # Bytes read/written: input (B*D) + weight (D*F) + output (B*F)
    bytes_moved = elem_bytes * (B * D + D * F + B * F)
    t_math_us = (flops / (peak_tflops * 1e12)) * 1e6
    t_mem_us = (bytes_moved / (hbm_tb_s * 1e12)) * 1e6
    return t_math_us, t_mem_us, max(t_math_us, t_mem_us)


def simulate() -> dict:
    # TPU v5p-class BF16 specs: 459 TFLOPs/s, 2.76 TB/s HBM -> ridge point ~166 FLOPs/byte
    peak_tflops = 459.0
    hbm_tb_s = 2.76
    ridge = (peak_tflops * 1e12) / (hbm_tb_s * 1e12)
    D, F = 4096, 4096

    t1_math, t1_mem, t1 = _matmul_time_us(1, D, F, peak_tflops, hbm_tb_s)
    t64_math, t64_mem, t64 = _matmul_time_us(64, D, F, peak_tflops, hbm_tb_s)
    t512_math, t512_mem, t512 = _matmul_time_us(512, D, F, peak_tflops, hbm_tb_s)

    # Doubling compute (2x TFLOPs) at batch=1 vs batch=512
    _, _, t1_2x_compute = _matmul_time_us(1, D, F, peak_tflops * 2.0, hbm_tb_s)
    _, _, t512_2x_compute = _matmul_time_us(512, D, F, peak_tflops * 2.0, hbm_tb_s)

    assert abs(t1_2x_compute - t1) < 1e-6, "2x faster compute must yield 0% speedup at batch=1 (memory-bound)"
    assert t512_2x_compute < 0.55 * t512, "2x faster compute must nearly halve latency at batch=512 (compute-bound)"

    return {
        "lab_id": "lab01_roofline_knee",
        "topic": "Rooflines, Arithmetic Intensity & Compute-vs-Memory Bounds",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "ridge_point_flops_per_byte": round(ridge, 1),
            "batch1_time_us": round(t1, 2),
            "batch1_2x_compute_speedup": round(t1 / t1_2x_compute, 3),
            "batch64_time_us": round(t64, 2),
            "batch512_time_us": round(t512, 2),
            "batch512_2x_compute_speedup": round(t512 / t512_2x_compute, 3),
        },
        "takeaway": (
            f"Below the hardware ridge point ({ridge:.1f} FLOPs/byte), doubling peak TFLOPs gives "
            f"exactly 1.000x speedup at batch=1 ({t1:.2f} us), whereas at batch=512 (compute-bound) "
            f"it speeds up the matmul by {t512/t512_2x_compute:.2f}x."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
