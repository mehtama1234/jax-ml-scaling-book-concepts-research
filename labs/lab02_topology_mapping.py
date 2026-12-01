#!/usr/bin/env python3
"""Lab 02: Topology Mapping — Intra-Node NVLink/ICI vs. Inter-Node Scale-Out Tensor Parallelism."""
from __future__ import annotations


def _tp_layer_mfu(tp_ways: int, link_gb_s: float, peak_tflops: float = 989.0) -> tuple[float, float, float]:
    # 70B-class Transformer MLP block (d_model=8192, d_ff=28672), batch_tokens=4096, BF16
    B, D, F = 4096, 8192, 28672
    total_flops = 4.0 * B * D * F  # 2 matmuls (up + down)
    per_chip_flops = total_flops / tp_ways
    t_math_ms = (per_chip_flops / (peak_tflops * 1e12)) * 1e3

    # One AllReduce of activation tensor [B, D] in BF16 (2 bytes) across tp_ways ring:
    # Ring AllReduce transfers 2 * (N-1)/N * S bytes over bidirectional links
    act_bytes = B * D * 2.0
    comm_bytes = 2.0 * ((tp_ways - 1.0) / tp_ways) * act_bytes
    t_comm_ms = (comm_bytes / (link_gb_s * 1e9)) * 1e3

    t_step_ms = t_math_ms + t_comm_ms  # un-overlapped worst case
    mfu = t_math_ms / t_step_ms
    return t_math_ms, t_comm_ms, mfu


def simulate() -> dict:
    # Compare 8-way TP over intra-node NVLink (450 GB/s) vs inter-node InfiniBand/DCN (50 GB/s)
    math_fast, comm_fast, mfu_fast = _tp_layer_mfu(tp_ways=8, link_gb_s=450.0)
    math_slow, comm_slow, mfu_slow = _tp_layer_mfu(tp_ways=8, link_gb_s=50.0)

    assert comm_slow > 8.5 * comm_fast, "Inter-node bridge must inflate TP AllReduce time ~9x"
    assert mfu_fast > 0.60 and mfu_slow < 0.25 and (mfu_fast / mfu_slow) > 3.0

    return {
        "lab_id": "lab02_topology_mapping",
        "topic": "TPU & GPU Microarchitecture, Torus/OCS Interconnects & NVLink Fabrics",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "tp_ways": 8,
            "compute_time_ms": round(math_fast, 3),
            "nvlink_450gbs_comm_ms": round(comm_fast, 3),
            "nvlink_450gbs_mfu_pct": round(100.0 * mfu_fast, 1),
            "scaleout_50gbs_comm_ms": round(comm_slow, 3),
            "scaleout_50gbs_mfu_pct": round(100.0 * mfu_slow, 1),
            "comm_slowdown_x": round(comm_slow / comm_fast, 2),
        },
        "takeaway": (
            f"Mapping 8-way Tensor Parallelism onto 450 GB/s intra-node NVLink/ICI keeps MFU at "
            f"{100*mfu_fast:.1f}%, whereas placing the exact same sharding across 50 GB/s inter-node "
            f"links inflates collective time 9.0x and collapses MFU to {100*mfu_slow:.1f}%."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
