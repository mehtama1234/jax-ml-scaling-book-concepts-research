#!/usr/bin/env python3
"""Lab 12: GPU Operator Fusion & NCCL Gradient Bucketing — Serialized Eager vs. Fused Async Overlap."""
from __future__ import annotations


def simulate() -> dict:
    # 24-layer Transformer backward pass:
    # Per layer: 2.0 ms matmul, 4 elementwise ops (0.35 ms HBM roundtrip each), 0.9 ms gradient collective + 0.15 ms launch
    layers = 24
    matmul_ms = 2.0
    n_elem = 4
    elem_hbm_ms = 0.35
    grad_comm_ms = 0.90
    nccl_launch_ms = 0.15

    # 1. Unfused eager + serialized unbucketed NCCL launches after backward
    t_unfused_compute = layers * (matmul_ms + n_elem * elem_hbm_ms)
    t_unbucketed_comm = layers * (grad_comm_ms + nccl_launch_ms)
    t_naive = t_unfused_compute + t_unbucketed_comm

    # 2. Fused elementwise (1 HBM pass per layer instead of 4) + bucketed NCCL (4 buckets -> 4 launches)
    #    overlapped asynchronously with backward matmuls (only final bucket's comm exposed at the tail)
    t_fused_compute = layers * (matmul_ms + elem_hbm_ms)
    n_buckets = 4
    exposed_tail_comm = (layers / n_buckets) * grad_comm_ms / 4.0 + n_buckets * nccl_launch_ms
    t_optimized = t_fused_compute + exposed_tail_comm

    speedup = t_naive / t_optimized
    assert speedup > 1.7, "Fusion + bucketed async NCCL overlap must deliver >1.7x speedup"

    return {
        "lab_id": "lab12_gpu_fusion_nccl_overlap",
        "topic": "Inside the GPU: Warps, SRAM Tiling, Operator Fusion & NCCL Bucketed Overlap",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "layers": layers,
            "naive_unfused_serial_ms": round(t_naive, 2),
            "fused_bucketed_overlap_ms": round(t_optimized, 2),
            "elem_hbm_saved_ms": round(layers * (n_elem - 1) * elem_hbm_ms, 2),
            "exposed_comm_saved_ms": round(t_unbucketed_comm - exposed_tail_comm, 2),
            "end_to_end_speedup_x": round(speedup, 2),
        },
        "takeaway": (
            f"Fusing 4 elementwise ops/layer into one SRAM pass saves {layers*(n_elem-1)*elem_hbm_ms:.1f} ms "
            f"and bucketed async NCCL hides {t_unbucketed_comm - exposed_tail_comm:.1f} ms of collectives, "
            f"speeding up the 24-layer backward pass {speedup:.2f}x ({t_naive:.1f} -> {t_optimized:.1f} ms)."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
