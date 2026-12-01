#!/usr/bin/env python3
"""Lab 05: 64-Chip Parallelism Tradeoff — Pure 64-Way TP vs. Small-Microbatch PP vs. Hybrid 8xTP x 8xFSDP."""
from __future__ import annotations


def simulate() -> dict:
    # 70B-class layer on 64 chips (8 nodes x 8 chips):
    # Intra-node NVLink/ICI = 450 GB/s; inter-node RDMA/DCN = 50 GB/s; peak = 989 TFLOPs/s
    # Global batch = 524,288 tokens (8,192 tokens/chip)
    chips = 64
    B_global = 524288
    D, F = 8192, 28672
    peak_tflops = 989.0
    bw_intra = 450.0
    bw_inter = 50.0

    # Total layer forward+backward FLOPs ~ 3 * (4 * B_global * D * F)
    layer_flops = 12.0 * B_global * D * F
    per_chip_flops = layer_flops / chips
    t_math_ms = (per_chip_flops / (peak_tflops * 1e12)) * 1e3

    # 1. Pure 64-way TP: activation AllReduce [B_global, D] BF16 across inter-node 50 GB/s ring
    act_bytes = B_global * D * 2.0
    comm_tp64_ms = (2.0 * (63.0 / 64.0) * act_bytes / (bw_inter * 1e9)) * 1e3
    mfu_tp64 = t_math_ms / (t_math_ms + comm_tp64_ms)

    # 2. 8-way PP (with M=8 microbatches) x 8-way TP (intra-node): bubble = (P-1)/(M+P-1) = 7/15 = 46.7%
    P, M = 8, 8
    bubble_frac = (P - 1.0) / (M + P - 1.0)
    # Intra-node TP=8 comm on 450 GB/s (only 1/8 of B_global per pipeline replica? No, full B_global split across M)
    comm_tp8_intra_ms = (2.0 * (7.0 / 8.0) * (act_bytes / 8.0) / (bw_intra * 1e9)) * 1e3
    t_pp_active = t_math_ms + comm_tp8_intra_ms
    t_pp_total = t_pp_active / (1.0 - bubble_frac)
    mfu_pp8 = t_math_ms / t_pp_total

    # 3. Hybrid 8-way TP (intra-node 450 GB/s) x 8-way FSDP (inter-node 50 GB/s):
    # FSDP gathers weights (2*D*F * 2 bytes = 940 MB) + ReduceScatters grads across 8 FSDP replicas -> ~1.88 GB / 50 GB/s
    # Overlapped with compute (t_math_ms): only exposed if comm > math
    weight_bytes = 2.0 * D * F * 2.0 / 8.0  # each TP rank holds 1/8 of layer weights!
    fsdp_comm_ms = (2.0 * (7.0 / 8.0) * weight_bytes / (bw_inter * 1e9)) * 1e3
    tp8_comm_ms = (2.0 * (7.0 / 8.0) * (act_bytes / 8.0) / (bw_intra * 1e9)) * 1e3
    # FSDP weight prefetch overlaps with compute; TP activation comm partially exposed (50%)
    t_hybrid_ms = max(t_math_ms, fsdp_comm_ms) + 0.5 * tp8_comm_ms
    mfu_hybrid = t_math_ms / t_hybrid_ms

    assert mfu_hybrid > mfu_pp8 > mfu_tp64
    assert mfu_hybrid > 0.75 and mfu_tp64 < 0.25

    return {
        "lab_id": "lab05_parallelism_4d",
        "topic": "4D Parallel Training: Data Parallelism, FSDP, Tensor Parallelism & Pipeline Schedules",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "pure_64way_tp_mfu_pct": round(100.0 * mfu_tp64, 1),
            "pp8_m8_bubble_pct": round(100.0 * bubble_frac, 1),
            "pp8_m8_mfu_pct": round(100.0 * mfu_pp8, 1),
            "hybrid_tp8_fsdp8_mfu_pct": round(100.0 * mfu_hybrid, 1),
            "hybrid_vs_pure_tp_speedup_x": round(mfu_hybrid / mfu_tp64, 2),
        },
        "takeaway": (
            f"On 64 chips, pure 64-way TP saturates inter-node links ({100*mfu_tp64:.1f}% MFU) "
            f"and 8-stage PP with M=8 microbatches loses 46.7% to bubbles ({100*mfu_pp8:.1f}% MFU), "
            f"whereas hybrid 8-way intra-node TP x 8-way FSDP reaches {100*mfu_hybrid:.1f}% MFU."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
