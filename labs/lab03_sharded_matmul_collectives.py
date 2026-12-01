#!/usr/bin/env python3
"""Lab 03: Sharded Matmul Collectives — Outer-Axis Zero-Chatter vs. ReduceScatter vs. AllReduce."""
from __future__ import annotations


def simulate() -> dict:
    # Distributed matmul A[I, J] @ B[J, K] -> C[I, K] across N=8 chips, BF16 (2 bytes)
    N = 8
    I, J, K = 4096, 8192, 8192
    out_bytes = I * K * 2  # full output C size = 67.1 MB
    ring_bw_gb_s = 200.0   # per-chip bidirectional ring bandwidth

    # Case 1: Outer non-contracting sharding A[I_X, J] @ B[J, K] -> C[I_X, K]
    bytes_outer = 0.0
    # Case 2: Contracting sharding A[I, J_X] @ B[J_X, K] -> ReduceScatter -> C[I_X, K]
    bytes_rs = ((N - 1.0) / N) * out_bytes
    # Case 3: Contracting sharding A[I, J_X] @ B[J_X, K] -> AllReduce (RS + AG) -> C[I, K]
    bytes_ar = 2.0 * ((N - 1.0) / N) * out_bytes

    t_rs_us = (bytes_rs / (ring_bw_gb_s * 1e9)) * 1e6
    t_ar_us = (bytes_ar / (ring_bw_gb_s * 1e9)) * 1e6

    assert bytes_outer == 0.0
    assert abs(bytes_ar / bytes_rs - 2.0) < 1e-9

    return {
        "lab_id": "lab03_sharded_matmul_collectives",
        "topic": "Sharded Matrix Multiplications & Collective Communication Primitives",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "chips_N": N,
            "output_tensor_mb": round(out_bytes / 1e6, 2),
            "outer_sharding_comm_mb": 0.0,
            "contracting_reducescatter_mb": round(bytes_rs / 1e6, 2),
            "contracting_allreduce_mb": round(bytes_ar / 1e6, 2),
            "allreduce_to_reducescatter_ratio": round(bytes_ar / bytes_rs, 2),
            "reducescatter_time_us": round(t_rs_us, 1),
            "allreduce_time_us": round(t_ar_us, 1),
        },
        "takeaway": (
            "Sharding the non-contracting outer axis transfers 0 MB across the network; sharding "
            "the shared contracting axis forces a merge where AllReduce moves exactly 2.0x the "
            "bytes of ReduceScatter (117.4 MB vs 58.7 MB per chip)."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
