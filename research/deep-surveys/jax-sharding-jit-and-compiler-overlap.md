# JAX `jit`, Explicit Sharding (`shard_map`), XLA Fusion & Compute-Communication Overlap

- **Pinned Course Sources:**
  - `raw-material/extracted/11-jax-stuff.txt` (*Part 10: All About JAX*, SHA-256 `835e8800f4cc...`).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2603-05451-flashattention4.txt` (*FlashAttention-4*, CuTe-DSL embedded in Python giving 20–30x faster compile times vs. C++ templates; SHA-256 `5aa47b4061a7...`).
- **Dominant Fundamental Limit:** `feedback_or_delay` (host-device synchronization stalls, eager dispatch latency, and un-overlapped collective barriers).

---

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

Writing fast distributed ML in Python faces a structural tension: Python executes line by line on a slow CPU host, whereas TPU/GPU pods execute asynchronous whole-graph programs across thousands of chips (`11-jax-stuff.txt`):

1. **Whole-Graph Compilation (`jax.jit` → StableHLO → XLA):**
   Tracing pure functional Python into a static XLA graph eliminates per-op Python dispatch delay and lets XLA **fuse** consecutive memory-bound elementwise operations (layernorm, GeLU, residual add) into a single on-chip VMEM/SRAM pass instead of round-tripping to HBM after every line.
2. **Automatic GSPMD vs. Explicit `shard_map`:**
   - **GSPMD (`jax.lax.with_sharding_constraint`)** propagates sharding annotations automatically through the whole graph, keeping code concise—but can occasionally pick suboptimal collective placements or insert silent resharding copies.
   - **Explicit `shard_map`** drops down to per-device SPMD code where the engineer explicitly invokes `ppermute`, `all_gather`, and `psum_scatter`, guaranteeing exact collective placement and enabling manual double-buffered overlap.
3. **Host-Device Async Dispatch & Custom Kernel DSLs:**
   JAX dispatches compiled kernels asynchronously so the CPU host stays ahead of the accelerator queue. Calling `float(loss)` or logging scalars inside the hot loop inserts a **blocking host barrier** that drains the queue and stalls the entire pod! For custom attention/fused kernels, **Pallas** (in JAX) and **CuTe-DSL** (used in FlashAttention-4, `arXiv:2603.05451`, cutting compile times **20–30x** vs. C++ templates while preserving 71% B200 utilization) give low-level SRAM/async pipeline control directly from Python.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Whole-program static compilation + SPMD lowering converts high-level array math into fused on-chip kernels and pipelined collectives without per-op runtime dispatch overhead.
- **Industrial Lab Signal:** Combining `jax.jit` + `shard_map` + Pallas/CuTe-DSL (`arXiv:2603.05451`) lets frontier teams retain Python iteration speed (20–30x faster kernel compilation) while achieving hand-tuned asynchronous overlap on Hopper/Blackwell GPUs and TPU pods.
- **Industry Production Reality:** A single accidental host sync (`item()`, `print`, CPU metric logging) every training step or an un-noticed GSPMD resharding copy routinely steals 20–50% of wall-clock throughput on large clusters.
- **Gap Diagnosis:** Eager Python hides dispatch delay and unfused HBM traffic on small toy scripts; at pod scale, only asynchronous whole-graph compilation with explicit sharding and zero hot-loop host barriers keeps hardware queues full.

---

## 3. Observable Disproof Test

Simulate a 100-step training loop comparing (a) eager un-fused ops with synchronous host-barrier logging every step, (b) JIT-fused async dispatch with host logging amortized every 50 steps, and (c) explicit async collective overlap hiding 80% of communication behind compute. If removing per-step host sync barriers and fusing elementwise ops did *not* cut exposed idle delay and lift utilization sharply, the dispatch-delay explanation would be falsified.
