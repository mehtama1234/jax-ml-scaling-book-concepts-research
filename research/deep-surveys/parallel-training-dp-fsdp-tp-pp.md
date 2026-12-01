# 4D Parallel Training: Data Parallelism, FSDP, Tensor Parallelism & Pipeline Schedules

- **Pinned Course Sources:**
  - `raw-material/extracted/06-training.txt` (*Part 5: How to Parallelize a Transformer for Training*, SHA-256 `be618e9cde85...`).
  - `raw-material/extracted/07-applied-training.txt` (*Part 6: Training LLaMA*, SHA-256 `1e88415cc15a...`).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2510-20111-asynchzp.txt` (*AsyncHZP: Hierarchical ZeRO Parallelism with Asynchronous Scheduling*, 2025; SHA-256 `42a0af4c9260...`).
  - `raw-material/frontier-sources/arxiv-2602-21788-flexible-cp.txt` (*Efficient Scaling of LLM Training with Flexible Context Parallelism*, 2026; SHA-256 `a3114b5f0c9d...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (critical batch-size communication thresholds, TP link saturation, and pipeline idle bubbles).

---

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

No single parallelism strategy scales a 70B–600B+ model to thousands of chips (`06-training.txt`, `07-applied-training.txt`):

1. **Data Parallelism (DP) & Fully-Sharded Data Parallelism (FSDP / ZeRO):**
   - Pure DP replicates the entire 16-byte/param state on every chip (OOM above ~4–5B params on 80 GB).
   - **FSDP (ZeRO-3)** shards weights, gradients, and optimizer states across $N_{\text{FSDP}}$ chips, running an `AllGather` of weights before each layer and a `ReduceScatter` of gradients in backward. Communication stays hidden behind matmul compute **as long as local tokens per chip exceed the hardware's ICI/link arithmetic-intensity threshold** (`B / N_FSDP > C / W_ici`).
2. **Megatron Tensor Parallelism (TP):**
   Splits the MLP hidden dimension ($d_{\text{ff}}$) and attention heads across $N_{\text{TP}}$ chips, requiring an activation `AllReduce` (or `ReduceScatter + AllGather` with Sequence Parallelism) on every Transformer block. Because activation traffic grows with $N_{\text{TP}}$ relative to shrinking per-chip compute, TP stays compute-bound only up to **~8–16 chips** on fast local ICI/NVLink lanes.
3. **Pipeline Parallelism (PP):**
   Assigns contiguous layers to different stages with tiny point-to-point activation transfers (ideal across slow inter-node DCN/InfiniBand links), but incurs pipeline startup/flush idle **bubbles** of fraction $(P-1) / (M + P - 1)$ unless microbatch count $M \gg P$ or zero-bubble B/W-split schedules are used.
4. **Frontier Evolution — AsyncHZP & Flexible Context Parallelism:**
   - **AsyncHZP (`arXiv:2510.20111`)** adaptively reshards parameters, gradients, and optimizer states across hierarchical replica groups with multi-stream asynchronous scheduling, overlapping AllGather/ReduceScatter with compute without complex manual ND tuning.
   - **Flexible Context Parallelism (`arXiv:2602.21788`)** dynamically reconfigures Ring-style Context Parallelism per micro-batch for skewed sequence lengths, delivering up to **1.47x average throughput speedup** (and **2.24x** on extremely unbalanced batches) over static Megatron-LM / DeepSpeed plans.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Each parallelism axis has an analytical communication-vs-compute cliff: FSDP is bounded by tokens/chip, TP by `d_ff / N_TP`, PP by microbatch-to-stage ratio $M/P$, and CP by sequence-length skew.
- **Industrial Lab Signal:** Frontier 70B–600B runs combine FSDP + TP + PP + CP aligned to physical interconnect tiers, with asynchronous hierarchical ZeRO (`arXiv:2510.20111`) and dynamic Ring-CP (`arXiv:2602.21788`) removing static-schedule waste.
- **Industry Production Reality:** Choosing wrong parallelism degrees wastes 30–60% of cluster dollars in exposed collectives, OOM retries, or pipeline bubbles—especially when real training batches mix short and ultra-long sequences.
- **Gap Diagnosis:** Treating parallelism as a single toggle ignores the orthogonal cliffs of each axis; real cluster MFU emerges only from balancing FSDP, TP, PP, and CP against exact link bandwidths and batch-size ceilings.

---

## 3. Observable Disproof Test

Evaluate per-step compute vs. exposed communication/bubble time across a 64-chip cluster for (a) pure 64-way TP, (b) 8-way PP with tiny microbatches ($M=8$), and (c) hybrid 8-way TP (intra-node) × 8-way FSDP (inter-node). If hybrid TP × FSDP did *not* avoid both TP link saturation and large PP bubble waste, the multi-axis roofline explanation would be falsified.
