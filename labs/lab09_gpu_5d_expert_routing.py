#!/usr/bin/env python3
"""Lab 09: MoE Expert Parallelism — Balanced Routing vs. Hot-Expert Straggler Barrier."""
from __future__ import annotations


def simulate() -> dict:
    # 8-GPU Expert Parallel MoE layer routing 8,192 tokens (avg = 1,024 tokens/GPU)
    n_gpus = 8
    total_tokens = 8192
    us_per_token = 0.45  # expert GEMM compute time per routed token
    alltoall_base_us = 180.0

    # Balanced routing: 1,024 tokens per GPU
    balanced_loads = [total_tokens // n_gpus] * n_gpus
    t_balanced = alltoall_base_us + max(balanced_loads) * us_per_token

    # Skewed routing: one hot expert gets 3.5x average load (3,584 tokens), others share remainder
    hot_tokens = int(3.5 * (total_tokens // n_gpus))
    other_tokens = (total_tokens - hot_tokens) // (n_gpus - 1)
    skewed_loads = [hot_tokens] + [other_tokens] * (n_gpus - 1)
    t_skewed = alltoall_base_us + max(skewed_loads) * us_per_token

    slowdown = t_skewed / t_balanced
    avg_util_skewed = (sum(skewed_loads) / (n_gpus * max(skewed_loads))) * 100.0
    assert slowdown > 2.5, "3.5x hot expert skew must slow synchronous step >2.5x"

    return {
        "lab_id": "lab09_gpu_5d_expert_routing",
        "topic": "5D Parallelism on GPU Clusters: Combining DP, TP, PP, CP & MoE Expert Parallelism",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "balanced_tokens_per_gpu": balanced_loads[0],
            "skewed_hot_gpu_tokens": hot_tokens,
            "balanced_step_us": round(t_balanced, 1),
            "skewed_step_us": round(t_skewed, 1),
            "straggler_slowdown_x": round(slowdown, 2),
            "skewed_avg_gpu_util_pct": round(avg_util_skewed, 1),
        },
        "takeaway": (
            f"Routing 3.5x average load to one hot expert drops cluster compute utilization to "
            f"{avg_util_skewed:.1f}% and slows the entire synchronous MoE step {slowdown:.2f}x "
            f"({t_balanced:.0f} us -> {t_skewed:.0f} us)."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
