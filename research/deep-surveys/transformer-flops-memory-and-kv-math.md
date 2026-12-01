# Transformer FLOPs, Activation Checkpointing & KV-Cache Accounting

- **Pinned Course Sources:**
  - `raw-material/extracted/05-transformers.txt` (*Part 4: All the Transformer Math You Need to Know*, SHA-256 `1299d487a8e7...`).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2412-19437-deepseek-v3.txt` (*DeepSeek-V3 Technical Report*, 671B/37B MoE + MLA, 14.8T tokens in 2.788M H800 hrs; SHA-256 `a070a360aaa6...`).
- **Dominant Fundamental Limit:** `boundary_constraint` (hard HBM capacity ceiling across weights, FP32 optimizer states, saved activations, and growing KV caches).

---

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

Every scaling calculation in *How to Scale Your Model* (`05-transformers.txt`) starts from exact Transformer accounting:

1. **FLOP Accounting ($6ND$ Training / $2N$ Decode):**
   A forward pass through a dense $N$-parameter Transformer costs $\approx 2N$ FLOPs per token (ignoring quadratic attention $4 L d_{\text{model}}$ per layer until sequence length $L$ is huge). Backpropagation costs $\approx 4N$ FLOPs per token ($2N$ for input gradients + $2N$ for weight gradients), giving the canonical **$\approx 6N$ FLOPs per training token** (or $8N$ with full activation rematerialization).
2. **Training HBM Capacity Wall (16–18 Bytes/Param + Activations):**
   Storing BF16 weights takes only $2N$ bytes, yet mixed-precision AdamW training requires FP32 master weights ($4N$), BF16 weights ($2N$), gradients ($2N$–$4N$), and two FP32 Adam moments ($8N$) — totaling **16–18 bytes per parameter** *before* storing any forward activations! For a 70B model, static state alone demands **~1.12–1.26 TB of HBM**, far exceeding a single 80 GB chip.
3. **Activation Checkpointing (Rematerialization):**
   Forward activations scale linearly with batch size, sequence length, and depth. Saving only layer boundaries and recomputing intermediate activations during backward cuts activation HBM by 5x–10x at the cost of one extra forward pass (~33% extra FLOPs).
4. **KV-Cache & Sparse MoE Compression (`arXiv:2412.19437`):**
   During serving, KV-cache size scales as $2 \cdot n_{\text{layers}} \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot L \cdot B \cdot \text{bytes}$. Grouped-Query Attention (GQA) and DeepSeek-V3's **Multi-head Latent Attention (MLA)** compress KV state by 8x–28x, while DeepSeek-V3's **671B-total / 37B-active MoE** decouples parameter capacity from per-token FLOPs.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Exact parameter, activation, and FLOP accounting reveals the sharp memory-capacity boundary that separates single-node training from mandatory sharding and rematerialization.
- **Industrial Lab Signal:** `arXiv:2412.19437` (DeepSeek-V3) proves that combining sparse MoE (37B active of 671B total) with low-rank MLA KV compression and FP8 training keeps massive capability inside practical HBM and compute budgets (2.788M H800 hours on 14.8T tokens).
- **Industry Production Reality:** Out-of-memory (OOM) failures during long-context training and KV-cache eviction thrashing under bursty serving concurrency are the #1 hard failure mode in production clusters.
- **Gap Diagnosis:** Naive capacity planning multiplies parameter count by 2 bytes/param; real training state (16–18 bytes/param + activations) and long-context KV caches multiply true HBM demand by an order of magnitude.

---

## 3. Observable Disproof Test

Compute total HBM demand for training a 70B dense Transformer in mixed-precision AdamW (static state + activations at batch 1M tokens) with and without activation checkpointing, and compare against single-chip (80 GB) and 8-chip (640 GB) HBM ceilings. If static state + activations fit inside a single 80 GB chip without sharding or rematerialization, the capacity-boundary explanation would be falsified.
