# Hybrid Parallelism Avoids Link Saturation and Pipeline Bubbles by Matching Each Axis to Physical Hardware

- **Pinned Course Sources:**
  - `raw-material/extracted/06-training.txt` (*Part 5: How to Parallelize a Sequence Model for Training*, SHA-256 `be618e9cde85...`).
  - `raw-material/extracted/07-applied-training.txt` (*Part 6: Training LLaMA*, SHA-256 `1e88415cc15a...`).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2510-20111-asynchzp.txt` (*AsyncHZP: Hierarchical ZeRO Parallelism with Asynchronous Scheduling*, 2025; SHA-256 `42a0af4c9260...`).
  - `raw-material/frontier-sources/arxiv-2602-21788-flexible-cp.txt` (*Efficient Scaling of LLM Training with Flexible Context Parallelism*, 2026; SHA-256 `a3114b5f0c9d...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (per-chip batch thresholds, width-split link saturation, and pipeline idle bubbles).
- **Review Gate:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

---

**Why does pushing one parallelism knob all the way across 64 chips collapse cluster utilization, while combining two smaller splits keeps nearly every chip busy?**

Because every way of splitting a training job hits a different physical wall: splitting data shrinks per-chip batch size until weight transfers cannot hide behind math, splitting layer width saturates network links with activation merges, and splitting layer depth leaves stages sitting idle at batch boundaries. No single strategy scales a 70B–600B+ model to thousands of chips (`06-training.txt`, `07-applied-training.txt`).

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

1. **Data Parallelism (DP) & Fully-Sharded Data Parallelism (FSDP / ZeRO):**
   - Pure DP duplicates the entire 16-byte-per-parameter state on every chip, running out of memory above ~4–5B parameters on 80 GB chips.
   - **FSDP (ZeRO-3)** splits weights, gradients, and optimizer states across $N_{\text{FSDP}}$ chips, running an `AllGather` of weights before each layer and a `ReduceScatter` of gradients during backward. Communication stays hidden behind matrix math **only while local items per chip exceed the link's arithmetic-intensity threshold** (`B / N_FSDP > C / W_ici`).
2. **Width-Split Parallelism (TP):**
   Splits the MLP hidden width ($d_{\text{ff}}$) and attention heads across $N_{\text{TP}}$ chips, forcing an activation `AllReduce` (or `ReduceScatter + AllGather` with Sequence Parallelism) on every block. Because activation traffic grows relative to shrinking per-chip math, TP stays compute-bound only up to **~8–16 chips** on fast local NVLink or TPU inter-chip wires.
3. **Pipeline Parallelism (PP):**
   Assigns groups of layers to separate stages with tiny point-to-point activation transfers (well suited to slower inter-node links), but suffers startup and flush idle **bubbles** of fraction $(P-1)/(M+P-1)$ unless microbatch count $M \gg P$.
4. **Frontier Evolution — AsyncHZP & Flexible Context Parallelism:**
   - **AsyncHZP (`arXiv:2510.20111`)** adaptively re-splits parameters, gradients, and optimizer states across hierarchical replica groups with multi-stream asynchronous scheduling, overlapping `AllGather` and `ReduceScatter` with math without manual tuning.
   - **Flexible Context Parallelism (`arXiv:2602.21788`)** reconfigures ring-style sequence splitting per microbatch for skewed sequence lengths, delivering up to **1.47x average throughput speedup** (**2.24x** on heavily unbalanced batches) over static plans.

## 2. Three-Lens Triangulation

- **Academia Signal:** Each parallelism axis has an exact communication-vs-math cliff: FSDP is bounded by items per chip, TP by `d_ff / N_TP`, PP by microbatch-to-stage ratio $M/P$, and CP by sequence-length skew.
- **Industrial Lab Signal:** Frontier 70B–600B runs combine FSDP + TP + PP + CP aligned to physical link tiers, with asynchronous hierarchical ZeRO (`arXiv:2510.20111`) and dynamic ring CP (`arXiv:2602.21788`) removing static-schedule waste.
- **Industry Production Reality:** Picking the wrong split counts wastes 30–60% of cluster budget in exposed collectives, out-of-memory retries, or pipeline bubbles—especially when real training batches mix short and ultra-long sequences.
- **Gap Diagnosis:** Treating parallelism as a single toggle ignores the orthogonal cliffs of each axis; high cluster useful math share emerges only from matching FSDP, TP, PP, and CP to exact link speeds and batch ceilings.

## 3. Observable Disproof Test

Compare per-step math versus exposed communication and bubble time on 64 chips (verified in `labs/lab05_parallelism_4d.py`): pure 64-way TP saturates inter-node links (`6.5%` useful math share), 8-stage PP with $M=8$ microbatches loses `46.7%` to bubbles (`45.2%` useful math share), while hybrid 8-way intra-node TP × 8-way FSDP reaches `91.8%` useful math share (`14.22x` faster than pure TP). If hybrid TP × FSDP failed to avoid both TP link saturation and PP bubble waste, this multi-axis explanation would be falsified.
