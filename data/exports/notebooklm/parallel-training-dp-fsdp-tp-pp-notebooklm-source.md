# jax-ml-scaling-book-concepts-research — Why does scaling to thousands of chips force mixing four splitting styles instead of relying on one?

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

---

# Why does scaling to thousands of chips force mixing four splitting styles instead of relying on one?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** copies, chatter, bubbles, batch, layers

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does every single way of splitting a huge model hit a hard wall well before a thousand chips unless you combine them across link speeds?

Keeping full model copies on every chip runs out of memory, while splitting one layer across too many chips floods the network with chatter. Passing layers down a line cuts network traffic yet creates idle bubbles whenever the batch is small. Mixing all four styles matches each split to the network that can carry it, unless the model fits on one node.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** 4D parallelism combines FSDP (weight/state sharding), Tensor Parallelism (intra-node layer splitting), Pipeline Parallelism (inter-node stage splitting), and Flexible Context Parallelism (long-sequence ring splitting).
2. **Why it helps:** FSDP stays compute-bound above a critical tokens-per-chip threshold, TP stays compute-bound up to ~8-16 fast local links, PP keeps cross-node traffic tiny when microbatch count exceeds stages, and dynamic Ring-CP balances skewed sequence lengths (1.47x-2.24x in arXiv:2602.21788).
3. **Why that matters:** It navigates orthogonal HBM capacity, link bandwidth, and pipeline-bubble cliffs so 70B-600B+ training runs sustain high utilization across thousands of chips.
4. **Simple picture:** Building a skyscraper with four coordinated crews: local teams share one floor's crane (TP), separate towers duplicate crews (DP/FSDP), and elevator schedules feed floors without leaving upper crews waiting in idle bubbles (PP).
5. **What would disprove it:** Compare per-step compute versus exposed communication and bubble time on a 64-chip cluster for pure 64-way TP, 8-way PP with 8 microbatches, and hybrid 8-way TP x 8-way FSDP; if hybrid TP x FSDP did not beat both pure TP link saturation and small-microbatch PP bubbles, this explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A large catering kitchen that assigns two chefs per prep station (TP), runs four identical prep lines in parallel (FSDP), and passes trays down a baking line (PP) so no single hallway jams.
- **Where the analogy breaks:** Kitchen lines run independent orders, whereas distributed SGD requires synchronous gradient reduction across all replicas at the end of every optimization step.
- **Boundary / counterexample:** Once global batch size hits the statistical critical batch size (where larger batches hurt sample efficiency), adding more Data/FSDP replicas stops helping and model/context parallelism must take over.
- **Transfer puzzle:** A logistics company tries to speed up parcel sorting by putting 64 workers around a single narrow table (everyone bumping elbows) instead of splitting into 8 tables of 8 workers connected by conveyor belts. *Which parallelism failure does the 64-worker single table mirror, and how does the 8x8 layout restore throughput?*
  - *Strong answer:* Maps the 64-worker table to over-scaled Tensor Parallelism (communication/chatter saturation) and explains how 8 local tables x 8 parallel lines mirrors hybrid TP x FSDP.
  - *Common misconception:* Claims doubling workers on one shared resource always doubles output.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **FSDP / ZeRO-3 (Fully-Sharded Data Parallelism)** (sharding weights and optimizer copies across chips and gathering each layer just in time), **Megatron Tensor Parallelism (TP)** (splitting each layer's width across fast local chips at the cost of per-layer chatter), **Pipeline Parallelism (PP) & Bubble Fraction** (passing layers down a line of nodes with idle startup/flush bubbles of (P-1)/(M+P-1)), **Flexible Context Parallelism (Ring-CP)** (splitting long sequences around a ring and adapting group sizes to skewed document lengths)
- **Source:** `research/deep-surveys/parallel-training-dp-fsdp-tp-pp.md` (SHA-256: `35f7c11ba7c0e7ea…`)
- **What proof does not establish:** FCP's 1.47x-2.24x speedup (arXiv:2602.21788) applies to skewed long-context batches and collapses toward 1.0x when all sequences have uniform short length.
