#!/usr/bin/env python3
"""Lab 07: Host-Device Dispatch & XLA Fusion — Eager + Per-Step Host Sync vs. Async JIT + Overlap."""
from __future__ import annotations


def simulate() -> dict:
    # 100 training steps of a compiled matmul + 6 elementwise ops + 1 collective
    steps = 100
    matmul_ms = 12.0
    elem_hbm_ms = 1.2     # each unfused elementwise op round-trips HBM
    n_elem_ops = 6
    comm_ms = 4.5
    host_sync_ms = 3.5    # Python host barrier / scalar print drain

    # 1. Eager un-fused + per-step host sync + un-overlapped collective
    t_eager_step = matmul_ms + (n_elem_ops * elem_hbm_ms) + comm_ms + host_sync_ms
    t_eager_total = steps * t_eager_step

    # 2. XLA JIT fused (6 elementwise ops fused into 1 SRAM pass = 1.2 ms) + async host dispatch
    #    (logging every 50 steps -> 2 host syncs total) + 80% async collective overlap
    fused_elem_ms = elem_hbm_ms
    exposed_comm_ms = 0.20 * comm_ms
    t_jit_total = steps * (matmul_ms + fused_elem_ms + exposed_comm_ms) + (2 * host_sync_ms)

    speedup = t_eager_total / t_jit_total
    assert speedup > 1.8, "JIT fusion + async dispatch + overlap must deliver >1.8x end-to-end speedup"

    return {
        "lab_id": "lab07_jax_async_fusion",
        "topic": "JAX jit, Explicit Sharding (shard_map), XLA Fusion & Compute-Communication Overlap",
        "fundamental_limit": "feedback_or_delay",
        "metrics": {
            "steps": steps,
            "eager_sync_total_ms": round(t_eager_total, 1),
            "jit_async_overlap_total_ms": round(t_jit_total, 1),
            "eager_compute_util_pct": round(100.0 * (steps * matmul_ms) / t_eager_total, 1),
            "jit_compute_util_pct": round(100.0 * (steps * matmul_ms) / t_jit_total, 1),
            "end_to_end_speedup_x": round(speedup, 2),
        },
        "takeaway": (
            f"Eliminating per-step Python host syncs, fusing 6 elementwise HBM round-trips into one "
            f"XLA pass, and overlapping 80% of collectives lifts compute utilization from "
            f"{100*(steps*matmul_ms)/t_eager_total:.1f}% to {100*(steps*matmul_ms)/t_jit_total:.1f}% "
            f"({speedup:.2f}x speedup)."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
