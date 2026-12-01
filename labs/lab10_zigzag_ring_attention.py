#!/usr/bin/env python3
"""Lab 10: Causal Context Parallelism — Contiguous Straight Sharding vs. Zig-Zag Ring Attention."""
from __future__ import annotations


def _causal_pairs(indices: list[int]) -> int:
    # Token at position p attends to (p + 1) tokens (0..p)
    return sum(p + 1 for p in indices)


def simulate() -> dict:
    L = 4096
    n_gpus = 4

    # 1. Contiguous straight sharding: GPU g gets [g*(L/4) .. (g+1)*(L/4)-1]
    chunk = L // n_gpus
    straight_work = [_causal_pairs(list(range(g * chunk, (g + 1) * chunk))) for g in range(n_gpus)]

    # 2. Zig-Zag Ring Attention: split into 2*n_gpus chunks, pair (g, 2*n_gpus - 1 - g)
    half_chunk = L // (2 * n_gpus)
    zigzag_work = []
    for g in range(n_gpus):
        c1 = list(range(g * half_chunk, (g + 1) * half_chunk))
        c2_idx = 2 * n_gpus - 1 - g
        c2 = list(range(c2_idx * half_chunk, (c2_idx + 1) * half_chunk))
        zigzag_work.append(_causal_pairs(c1 + c2))

    straight_imbalance = max(straight_work) / min(straight_work)
    zigzag_imbalance = max(zigzag_work) / min(zigzag_work)
    speedup = max(straight_work) / max(zigzag_work)

    assert straight_imbalance > 6.5, "Contiguous 4-GPU causal sharding must have ~7x work skew"
    assert abs(zigzag_imbalance - 1.0) < 1e-9, "Zig-Zag pairing must achieve exact 1.00x balance"

    return {
        "lab_id": "lab10_zigzag_ring_attention",
        "topic": "GPU Context Parallelism, Zig-Zag Ring Attention & Causal Load Balancing",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "seq_len": L,
            "straight_gpu0_pairs": straight_work[0],
            "straight_gpu3_pairs": straight_work[3],
            "straight_max_to_min_skew_x": round(straight_imbalance, 2),
            "zigzag_max_to_min_skew_x": round(zigzag_imbalance, 4),
            "worst_gpu_speedup_x": round(speedup, 2),
        },
        "takeaway": (
            f"On a 4,096-token causal sequence across 4 GPUs, contiguous sharding makes GPU 3 do "
            f"{straight_imbalance:.2f}x more attention work than GPU 0; Zig-Zag pairing equalizes "
            f"all 4 GPUs to exact 1.00x balance and speeds up the bottleneck GPU by {speedup:.2f}x."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
