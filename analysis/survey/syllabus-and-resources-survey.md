# How to Scale Your Model (`jax-ml.github.io/scaling-book/`) — Unified Themes, Subthemes & 3-Lens Survey

- **Primary Course Source:** [How to Scale Your Model: A Systems View of LLMs on TPUs](https://jax-ml.github.io/scaling-book/) — Google DeepMind / JAX ML Team (Parts 0–12, all 13 pages pinned in `raw-material/extracted/index.json`).
- **Pinned Frontier Sources:** `raw-material/frontier-sources/manifest.json` (8 primary arXiv papers spanning 2023–2026: TPU v4 `2304.01433`, TPU v2→Ironwood `2606.15870`, FlashAttention-4 `2603.05451`, Flexible Context Parallelism `2602.21788`, EAGLE-3 `2503.01840`, DistServe `2401.09670`, DeepSeek-V3 `2412.19437`, AsyncHZP `2510.20111`).

---

## Executive Plain-Language Map

*How to Scale Your Model* teaches distributed ML systems from one unifying equation: **every step is bounded by the slowest of three physical limits — compute speed (FLOPs/s), data movement (HBM / ICI / NVLink / network bytes/s), and memory capacity (HBM bytes)**.

Across all 12 parts and the 2023–2026 frontier systems literature, the entire scaling playbook organizes into **8 non-overlapping pillars**:

| Wave | Theme Slug | Book Parts | Dominant Limit | Academia Signal | Industrial Lab Signal | Industry Reality | Gap Diagnosis |
|---|---|---|---|---|---|---|---|
| 1 | `rooflines-and-arithmetic-intensity` | Part 0–1 | `waiting_or_movement` | Runtime = `max(T_math, T_comms)`; ops below the ridge point cannot benefit from faster FLOPs. | TPU v5p/Trillium & H100/B200 ridge points sit at ~200–300 FLOPs/byte in BF16. | Teams upgrade chips and see zero speedup on bandwidth-bound ops. | FLOP counting ignores byte movement across HBM and links. |
| 1 | `tpu-and-gpu-accelerator-topologies` | Part 2, 12 | `waiting_or_movement` | Torus bisection vs. switched fat-tree dictates collective bandwidth & pod scaling. | TPU v4 (`2304.01433`, 4096 chips + OCS <5% cost), TPU v2→Ironwood (`2606.15870`), FA-4 B200 (`2603.05451`, 1613 TFLOPs/s). | Wrong axis-to-link mapping slashes MFU 3–5x across NVLink/ICI vs. RDMA/DCN. | Portable array code hides physical topology and asymmetric scaling. |
| 1 | `sharded-matmuls-and-collectives` | Part 3 | `waiting_or_movement` | Non-contracting sharding needs AllGather; contracting sharding needs ReduceScatter/AllReduce. | Decomposing AllReduce = ReduceScatter + AllGather unlocks FSDP and overlap. | Silent resharding and MoE AllToAll stalls kill scaling at 64–4096+ chips. | One sharding annotation can flip traffic from 0 to gigabytes. |
| 1 | `transformer-flops-memory-and-kv-math` | Part 4 | `boundary_constraint` | Training takes ~6ND FLOPs & 16–18 B/param + activations; remat trades FLOPs for HBM. | DeepSeek-V3 (`2412.19437`): 671B/37B MoE + MLA, 14.8T tokens in 2.788M H800 hrs. | OOM crashes and KV-cache exhaustion are the #1 hard operational boundary. | Sizing by 2 B/param ignores FP32 optimizer states, activations & KV cache. |
| 2 | `parallel-training-dp-fsdp-tp-pp` | Part 5–6 | `waiting_or_movement` | FSDP, TP, PP, and CP each have sharp critical batch-size and link-bandwidth cliffs. | AsyncHZP (`2510.20111`) overlaps hierarchical ZeRO; FCP (`2602.21788`) yields 1.47x–2.24x on skewed contexts. | 70B–600B+ runs require 4D parallelism matched to intra- vs. inter-node links. | No single axis scales to 10K chips alone without hitting HBM, link, or bubble walls. |
| 2 | `llm-inference-prefill-decode-and-latency` | Part 7–8 | `waiting_or_movement` | Decode reads all weights + KV cache per token, pinning arithmetic intensity near batch size. | DistServe (`2401.09670`, 7.4x requests / 12.6x SLO); EAGLE-3 (`2503.01840`, up to 6.5x latency speedup, 1.38x at B=64). | Serving economics live on the TTFT/TPOT Pareto frontier under strict p99 SLOs. | Interactive low-batch serving flips the problem from compute to bandwidth & scheduling. |
| 2 | `jax-sharding-jit-and-compiler-overlap` | Part 10 | `feedback_or_delay` | Whole-graph compilation fuses elementwise chains and schedules async collectives. | Explicit `shard_map`, Pallas, and CuTe-DSL (`2603.05451`, 20–30x faster compile) recover deterministic peak speed. | Host-device Python syncs or silent resharding stall 1000-chip runs by 20–50%. | Eager execution & host barriers expose dispatch delay and break async overlap. |
| 2 | `profiling-mfu-and-systems-diagnostics` | Part 9, 11 | `incentive_or_proxy_gap` | Analytical `T_roof` vs. measured step time isolates real software waste from hardware physics. | Frontier teams optimize end-to-end MFU (40–60%+) rather than inflated HFU. | Teams optimize 2% kernels while ignoring 35% input stalls or un-overlapped collectives. | HFU and microbenchmarks are flawed proxies that hide recomputation and idle bubbles. |

---

## Bounded-Wave Execution Plan
- **Wave 1 (4 themes):** `rooflines-and-arithmetic-intensity`, `tpu-and-gpu-accelerator-topologies`, `sharded-matmuls-and-collectives`, `transformer-flops-memory-and-kv-math`.
- **Wave 2 (4 themes):** `parallel-training-dp-fsdp-tp-pp`, `llm-inference-prefill-decode-and-latency`, `jax-sharding-jit-and-compiler-overlap`, `profiling-mfu-and-systems-diagnostics`.
