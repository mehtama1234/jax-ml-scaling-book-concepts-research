# Optimizer State and Saved Activations Multiply Training Memory Eightfold Beyond Raw Weights

- **Pinned Course Sources:**
  - `raw-material/extracted/05-transformers.txt` (*Part 4: All the Sequence-Model Math You Need to Know*, SHA-256 `1299d487a8e7...`).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2412-19437-deepseek-v3.txt` (*DeepSeek-V3 Technical Report*, 671B total / 37B active routed expert model + Multi-head Latent Attention, 14.8T input units in 2.788M H800 hrs; SHA-256 `a070a360aaa6...`).
- **Dominant Fundamental Limit:** `boundary_constraint` (hard chip memory capacity ceiling across weights, 32-bit optimizer states, saved activations, and growing key-value caches).
- **Review Gate:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

---

**Why does a 70-billion-parameter model whose weights take only 140 GB overflow even an eight-chip server with 640 GB of memory during training?**

Because training must store far more than the weights alone: mixed-precision updates keep full-precision master copies, gradients, and two running moment estimates per parameter, while backward differentiation needs intermediate layer outputs. Every capacity plan in *How to Scale Your Model* (*Part 4*) starts from exact operation and byte accounting.

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

1. **Math Accounting ($6ND$ Training / $2N$ Decoding):**
   A forward pass through a dense $N$-parameter sequence model costs $\approx 2N$ math operations per input item (until sequence length $L$ grows huge and quadratic attention $4 L d_{\text{model}}$ per layer dominates). Backpropagation costs $\approx 4N$ operations per item ($2N$ for input gradients plus $2N$ for weight gradients), giving **$\approx 6N$ operations per training item** (or $8N$ when activations are recomputed).
2. **Training Memory Capacity Wall (16–18 Bytes per Parameter + Activations):**
   Storing 16-bit (BF16) weights takes $2N$ bytes, yet mixed-precision AdamW training holds 32-bit master weights ($4N$), 16-bit weights ($2N$), gradients ($2N\text{–}4N$), and two 32-bit optimizer moments ($8N$) — totaling **16–18 bytes per parameter** before saving any forward activations. For a 70B model, static state alone requires **1,120 GB** (an 8.0x jump over the 140 GB weights), far beyond an 80 GB chip.
3. **Activation Checkpointing (Recomputation):**
   Forward activations grow linearly with batch size, sequence length, and depth. Saving only layer boundaries and recomputing inner layer values during backward cuts activation memory by 5x–17x at the cost of one extra forward pass (~33% extra math).
4. **Key-Value Cache & Sparse Expert Compression (`arXiv:2412.19437`):**
   During serving, key-value cache size scales as $2 \cdot n_{\text{layers}} \cdot n_{\text{key-value}} \cdot d_{\text{head}} \cdot L \cdot B \cdot \text{bytes}$. Grouped-Query Attention and DeepSeek-V3's **Multi-head Latent Attention** shrink key-value memory by 8x–28x, while DeepSeek-V3's **671B-total / 37B-active routed expert design** separates total parameter capacity from per-item math cost.

## 2. Three-Lens Triangulation

- **Academia Signal:** Exact parameter, activation, and math accounting exposes the sharp memory-capacity wall separating single-node runs from mandatory cross-chip splitting and recomputation.
- **Industrial Lab Signal:** `arXiv:2412.19437` (DeepSeek-V3) shows that pairing sparse routed experts (37B active of 671B total) with low-rank latent attention and 8-bit training keeps massive capacity inside practical memory and compute budgets (2.788M H800 hours on 14.8T input units).
- **Industry Production Reality:** Out-of-memory crashes during long-context training and key-value cache eviction thrashing under bursty serving traffic are the top hard failures in production clusters.
- **Gap Diagnosis:** Naive capacity planning multiplies parameter count by 2 bytes; real training state (16–18 bytes/parameter plus activations) and long-context key-value caches multiply true memory demand by an order of magnitude.

## 3. Observable Disproof Test

Account for total high-bandwidth memory needed to train a 70B dense model in mixed-precision AdamW (verified in `labs/lab04_transformer_hbm_budget.py`): 16-bit weights take `140.0 GB`, static optimizer state takes `1,120.0 GB` (`8.0x`), un-checkpointed activations add `730.1 GB`, activation checkpointing cuts activations `17.0x` to `42.9 GB`, and 64-way fully-sharded data parallelism brings per-chip memory down to `18.17 GB`. If static state plus activations fit inside a single 80 GB chip without splitting or recomputation, this capacity-boundary explanation would be falsified.
