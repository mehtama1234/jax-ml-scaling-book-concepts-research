#!/usr/bin/env python3
"""Lab 08: Bottleneck-First Profiling — HFU Proxy Trap vs. End-to-End MFU Under Amdahl's Law."""
from __future__ import annotations


def simulate() -> dict:
    # Baseline profiled step = 100 ms total:
    # 50 ms useful matmul (6ND), 35 ms exposed collective, 10 ms dataloader stall, 5 ms norm kernel
    useful_math_ms = 50.0
    exposed_comm_ms = 35.0
    dataloader_ms = 10.0
    norm_ms = 5.0
    t_base = useful_math_ms + exposed_comm_ms + dataloader_ms + norm_ms
    mfu_base = useful_math_ms / t_base  # 50%

    # Plan A (Proxy trap): speed up 5 ms norm kernel by 5x (saves 4 ms),
    # AND turn on unnecessary full remat (+16.7 ms rework FLOPs) -> HFU rises, MFU drops!
    rework_ms = 16.7
    t_plan_a = useful_math_ms + rework_ms + exposed_comm_ms + dataloader_ms + (norm_ms / 5.0)
    hfu_plan_a = (useful_math_ms + rework_ms) / t_plan_a
    mfu_plan_a = useful_math_ms / t_plan_a

    # Plan B (Bottleneck-first): overlap 80% of exposed collective + prefetch dataloader completely
    t_plan_b = useful_math_ms + (0.20 * exposed_comm_ms) + 0.0 + norm_ms
    mfu_plan_b = useful_math_ms / t_plan_b

    assert hfu_plan_a > mfu_base, "Plan A HFU must look busier than baseline due to rework"
    assert mfu_plan_a < mfu_base, "Plan A true MFU must actually drop below baseline"
    assert mfu_plan_b > 0.75 and mfu_plan_b > mfu_plan_a

    return {
        "lab_id": "lab08_profiling_mfu_vs_hfu",
        "topic": "Profiling, Model FLOPs Utilization (MFU) & Bottleneck-First Performance Debugging",
        "fundamental_limit": "incentive_or_proxy_gap",
        "metrics": {
            "baseline_step_ms": round(t_base, 1),
            "baseline_mfu_pct": round(100.0 * mfu_base, 1),
            "plan_a_hfu_pct": round(100.0 * hfu_plan_a, 1),
            "plan_a_mfu_pct": round(100.0 * mfu_plan_a, 1),
            "plan_b_step_ms": round(t_plan_b, 1),
            "plan_b_mfu_pct": round(100.0 * mfu_plan_b, 1),
            "plan_b_vs_base_speedup_x": round(t_base / t_plan_b, 2),
        },
        "takeaway": (
            f"Plan A (5x faster 5 ms norm kernel + unnecessary remat) inflates HFU to {100*hfu_plan_a:.1f}% "
            f"while dropping true MFU from 50.0% to {100*mfu_plan_a:.1f}%; attacking the 35 ms exposed "
            f"collective and 10 ms input stall (Plan B) cuts step time to {t_plan_b:.1f} ms ({100*mfu_plan_b:.1f}% MFU)."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
