#!/usr/bin/env python3
"""Lab 04: 70B Transformer Training HBM Capacity Wall — Static State + Activations vs. Remat + FSDP."""
from __future__ import annotations


def simulate() -> dict:
    # 70B-parameter dense Transformer (80 layers, d_model=8192), BF16 + FP32 AdamW
    N = 70e9
    layers = 80
    d_model = 8192
    batch_tokens = 32768  # microbatch tokens across 8 GPUs (e.g., 8 seqs x 4096)
    chip_hbm_gb = 80.0

    bf16_weights_gb = (2.0 * N) / 1e9
    # Mixed-precision AdamW: BF16 weights (2) + FP32 master (4) + BF16 grads (2) + FP32 m,v (8) = 16 B/param
    static_state_gb = (16.0 * N) / 1e9
    # Rough per-layer saved activations without remat (~34 * B * L * D bytes in BF16/FP32 mix)
    acts_no_remat_gb = (layers * 34.0 * batch_tokens * d_model) / 1e9
    # With layer-boundary activation checkpointing: save only layer input (2 * B * L * D bytes)
    acts_remat_gb = (layers * 2.0 * batch_tokens * d_model) / 1e9

    total_single_gb = static_state_gb + acts_no_remat_gb
    # Sharded across 64 chips with FSDP + activation checkpointing
    per_chip_64_fsdp_remat_gb = (static_state_gb + acts_remat_gb) / 64.0

    assert static_state_gb / bf16_weights_gb == 8.0
    assert total_single_gb > 15.0 * chip_hbm_gb, "70B training must vastly overflow a single 80 GB chip"
    assert per_chip_64_fsdp_remat_gb < 0.5 * chip_hbm_gb, "64-way FSDP + remat must fit comfortably in 80 GB HBM"

    return {
        "lab_id": "lab04_transformer_hbm_budget",
        "topic": "Transformer FLOPs, Activation Checkpointing & KV-Cache Accounting",
        "fundamental_limit": "boundary_constraint",
        "metrics": {
            "bf16_weights_only_gb": round(bf16_weights_gb, 1),
            "static_adamw_state_gb": round(static_state_gb, 1),
            "static_to_weights_multiplier": round(static_state_gb / bf16_weights_gb, 1),
            "activations_no_remat_gb": round(acts_no_remat_gb, 1),
            "activations_with_remat_gb": round(acts_remat_gb, 1),
            "remat_activation_savings_x": round(acts_no_remat_gb / acts_remat_gb, 1),
            "per_chip_64way_fsdp_remat_gb": round(per_chip_64_fsdp_remat_gb, 2),
        },
        "takeaway": (
            "A 70B model's BF16 weights take 140 GB, yet mixed-precision AdamW multiplies static "
            "state 8.0x to 1,120 GB plus 730 GB of un-checkpointed activations; activation "
            "checkpointing cuts activations 17x, and 64-way FSDP brings per-chip HBM down to 18.2 GB."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
