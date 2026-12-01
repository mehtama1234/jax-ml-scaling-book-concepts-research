#!/usr/bin/env python3
"""Lab 06: Speculative Decoding Roofline Headroom — 1-Token Autoregressive vs. 5-Token Parallel Verification."""
from __future__ import annotations


def simulate() -> dict:
    # 70B BF16 model (140 GB weights) across 4 GPUs (aggregate HBM BW = 13.4 TB/s, compute = 3956 TFLOPs/s)
    weights_gb = 140.0
    agg_hbm_tb_s = 13.4
    agg_peak_tflops = 3956.0
    N = 70e9

    def verify_step_ms(k_tokens: int) -> float:
        t_mem_ms = (weights_gb / (agg_hbm_tb_s * 1e3)) * 1e3  # GB / (GB/s) * 1000
        t_math_ms = (2.0 * N * k_tokens / (agg_peak_tflops * 1e12)) * 1e3
        return max(t_mem_ms, t_math_ms)

    # Standard autoregressive decode: 1 token per step
    t_ar_ms = verify_step_ms(1)

    # Speculative decoding (EAGLE-3 style): tiny draft head (0.8 ms total for K=5 drafts) + 1 parallel verify pass
    draft_overhead_ms = 0.8
    k_draft = 5
    avg_accepted = 3.5  # average tokens accepted per verification step (including bonus token)
    t_spec_step_ms = draft_overhead_ms + verify_step_ms(k_draft)
    t_spec_per_tok_ms = t_spec_step_ms / avg_accepted

    speedup = t_ar_ms / t_spec_per_tok_ms
    assert abs(verify_step_ms(5) - verify_step_ms(1)) < 1e-6, "Verifying 5 tokens at batch=1 must remain memory-bound"
    assert speedup > 3.0, "Speculative verification must deliver >3x latency speedup at batch=1"

    return {
        "lab_id": "lab06_speculative_decode_roofline",
        "topic": "LLM Inference Physics: Prefill vs. Decode, Batch-Size Knee & Speculative/Disaggregated Serving",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "ar_1tok_step_ms": round(t_ar_ms, 2),
            "verify_5tok_step_ms": round(verify_step_ms(k_draft), 2),
            "speculative_step_with_draft_ms": round(t_spec_step_ms, 2),
            "avg_accepted_tokens": avg_accepted,
            "speculative_ms_per_token": round(t_spec_per_tok_ms, 2),
            "latency_speedup_x": round(speedup, 2),
        },
        "takeaway": (
            f"At batch=1, verifying 5 drafted tokens takes the exact same {verify_step_ms(5):.2f} ms "
            f"HBM read time as 1 token; accepting 3.5 tokens/step cuts per-token latency from "
            f"{t_ar_ms:.2f} ms to {t_spec_per_tok_ms:.2f} ms ({speedup:.2f}x speedup)."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
