# jax-ml-scaling-book-concepts-research — Collection: research-deep-surveys

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 12

## Source: `research/deep-surveys/gpu-5d-parallelism-and-expert-routing.md`

# 5D Parallelism on GPU Clusters: Combining DP, TP, PP, CP & MoE Expert Parallelism

- **Pinned Primary Source:**
  - `raw-material/extracted/14-hf-ultrascale-playbook.md` (*The Ultra-Scale Playbook: Training LLMs on GPU Clusters*, Hugging Face Nanotron team; SHA-256 `2587f13e48fb...`; sections: *Expert parallelism*, *5D parallelism in a nutshell*, *Finding the Best Training Configuration*).
- **Pinned Frontier Anchor:**
  - `raw-material/frontier-sources/arxiv-2412-19437-deepseek-v3.txt` (DeepSeek-V3 671B/37B MoE with auxiliary-loss-free load balancing).
- **Dominant Fundamental Limit:** `waiting_or_movement` (AllToAll token-dispatch traffic and straggler load imbalance across MoE experts on GPU clusters).

---

## 1. First-Principles Mechanism (Ultra-Scale Playbook Synthesis)

When scaling sparse Mixture-of-Experts (MoE) LLMs across hundreds or thousands of GPUs, the Ultra-Scale Playbook (`14-hf-ultrascale-playbook.md`) adds a fifth parallelism axis—**Expert Parallelism (EP)**—on top of DP/ZeRO, TP, PP, and CP:

1. **Why MoE Needs Expert Parallelism (`AllToAll` Routing):**
   An MoE layer replaces one dense MLP with $E$ smaller expert MLPs, activating only top-$k$ experts per token. Sharding whole experts across $N_{\text{EP}}$ GPUs avoids slicing small expert matrices too thinly (which would kill Tensor Core efficiency under TP), but requires two `AllToAll` collectives per MoE layer: one to dispatch tokens to their chosen expert's GPU, and one to combine outputs back.
2. **The Straggler / Capacity-Factor Hazard:**
   If a router sends 40% of tokens to one popular "hot" expert while other experts get 5%, every GPU in the synchronous step stalls waiting on the overloaded expert! Auxiliary load-balancing losses (or DeepSeek-V3's auxiliary-loss-free bias adjustment, `arXiv:2412.19437`) keep token load uniform across EP ranks.
3. **5D Mapping to GPU Interconnect Tiers:**
   - **TP & EP (small groups):** Inside fast intra-node NVLink/NVSwitch domains (8 GPUs, or NVL72 racks) where AllReduce and AllToAll stay fast.
   - **CP:** Across intra-node or fast RDMA rings for ultra-long contexts.
   - **PP & ZeRO-DP:** Across slower inter-node InfiniBand/RoCE fabric where point-to-point activations and overlapped gradient reductions tolerate lower bandwidth.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** 5D parallelism formalizes each axis by its memory savings (weights vs. activations) and collective primitive (`AllReduce`, `AllGather`, `ReduceScatter`, `P2P`, `AllToAll`).
- **Industrial Lab Signal:** Frontier MoE runs (e.g., DeepSeek-V3 `arXiv:2412.19437`) combine EP + PP + ZeRO-DP with dual-stream communication-compute overlap and auxiliary-loss-free balancing to avoid both dropped tokens and straggler stalls.
- **Industry Production Reality:** Skewed expert routing on real batches causes sudden `AllToAll` tail latency spikes and OOMs on hot expert GPUs unless load balancing and capacity bounds are enforced.
- **Gap Diagnosis:** Sparse MoE looks cheap in average FLOPs per token, yet real wall-clock step time is governed by the *most overloaded* expert GPU plus `AllToAll` transfer bandwidth.

---

## 3. Observable Disproof Test

Simulate an 8-GPU Expert Parallel MoE layer routing 8,192 tokens under (a) balanced routing (1,024 tokens/GPU) versus (b) skewed routing where one hot expert receives 3.5x average load (3,584 tokens). If synchronous step time scaled with average tokens/GPU instead of the hottest GPU's load + AllToAll dispatch time, the straggler-bottleneck explanation would be falsified.

## Source: `research/deep-surveys/gpu-context-parallelism-and-ring-attention.md`

# GPU Context Parallelism, Zig-Zag Ring Attention & Causal Load Balancing

- **Pinned Primary Source:**
  - `raw-material/extracted/14-hf-ultrascale-playbook.md` (*The Ultra-Scale Playbook*, section: *Context Parallelism*; SHA-256 `2587f13e48fb...`).
- **Pinned Frontier Anchor:**
  - `raw-material/frontier-sources/arxiv-2602-21788-flexible-cp.txt` (*Flexible Context Parallelism*, up to 1.47x average and 2.24x on unbalanced batches).
- **Dominant Fundamental Limit:** `waiting_or_movement` (causal attention compute skew across sequence-sharded GPUs and ring KV-transfer overlap).

---

## 1. First-Principles Mechanism (Ultra-Scale Playbook Synthesis)

When sequence length grows to 64K–1M+ tokens, even with TP and ZeRO-3, single-sequence activations overflow GPU HBM. **Context Parallelism (CP)** shards the sequence dimension across $N_{\text{CP}}$ GPUs (`14-hf-ultrascale-playbook.md`, *Context Parallelism*):

1. **Ring Attention Overlaps KV Transfers with Local Attention:**
   Each GPU holds a local slice of Queries ($Q_i$) and rotates Key/Value ($K_j, V_j$) chunks around a ring of $N_{\text{CP}}$ GPUs, computing blockwise FlashAttention while asynchronously fetching the next KV block from its neighbor.
2. **The Naive Causal Skew Trap:**
   In causal decoder attention, token $t$ only attends to tokens $\le t$. If GPU 0 holds the first quarter of the sequence and GPU 3 holds the last quarter, GPU 0 does almost **7x less causal attention FLOPs** than GPU 3 and sits idle waiting at the synchronization barrier!
3. **Zig-Zag Ring Attention Fixes Load Imbalance:**
   By pairing early chunks with late chunks on every GPU (e.g., for 4 GPUs and 8 chunks: GPU 0 gets `[0, 7]`, GPU 1 gets `[1, 6]`, GPU 2 gets `[2, 5]`, GPU 3 gets `[3, 4]`), **every single GPU executes the exact same total causal attention FLOPs**, eliminating causal straggler idle time completely while keeping ring KV transfers fully overlapped!

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Causal attention forms a lower-triangular compute matrix; contiguous partitioning creates $O(N_{\text{CP}})$ work imbalance, whereas symmetric zig-zag (striped) pairing makes per-GPU FLOPs strictly identical.
- **Industrial Lab Signal:** Ultra-Scale Playbook's Zig-Zag Ring Attention and `arXiv:2602.21788` (Flexible CP, 1.47x–2.24x throughput on variable-length batches) turn million-token training from memory-impossible into high-MFU overlapped ring execution.
- **Industry Production Reality:** Real pretraining and post-training datasets mix short 512-token documents with 128K-token repositories; static contiguous CP leaves most GPUs idle unless zig-zag balancing and dynamic micro-batch CP grouping are used.
- **Gap Diagnosis:** Splitting a sequence evenly by token count looks balanced on paper, yet causal masking concentrates quadratic attention math at the end of the sequence unless chunks are symmetrically paired.

---

## 3. Observable Disproof Test

Count exact lower-triangular causal attention pairs computed per GPU across 4 GPUs for a 4,096-token sequence under (a) contiguous sharding (`[0..1023]`, ..., `[3072..4095]`) versus (b) Zig-Zag symmetric pairing (`[0,7]`, `[1,6]`, `[2,5]`, `[3,4]`). If Zig-Zag pairing did *not* equalize per-GPU causal FLOPs and slash worst-GPU step time sharply relative to contiguous sharding, this mechanism would be falsified.

## Source: `research/deep-surveys/gpu-fp8-mixed-precision-and-dynamic-range.md`

# FP8 Mixed-Precision Training, Dynamic Block Scaling & Memory-Bandwidth Relief

- **Pinned Primary Source:**
  - `raw-material/extracted/14-hf-ultrascale-playbook.md` (*The Ultra-Scale Playbook*, section: *Diving in the GPUs – fusing, threading, mixing*; SHA-256 `2587f13e48fb...`).
- **Pinned Frontier Anchors:**
  - `raw-material/frontier-sources/arxiv-2412-19437-deepseek-v3.txt` (DeepSeek-V3 fine-grained FP8 training stability over 14.8T tokens with zero rollbacks).
- **Dominant Fundamental Limit:** `boundary_constraint` (narrow 8-bit floating-point dynamic range causing underflow/overflow on activation outliers unless per-block scaling tracks tensor extremes).

---

## 1. First-Principles Mechanism (Ultra-Scale Playbook Synthesis)

Moving from FP32 → BF16 → **FP8** doubles peak Tensor Core throughput on Hopper/Blackwell GPUs and halves memory-bandwidth bytes for weights and activations (`14-hf-ultrascale-playbook.md`, *Diving in the GPUs*). Yet 8-bit floats have only 256 representable values:

1. **E4M3 vs. E5M2 Asymmetric Formats:**
   - **E4M3** (4 exponent bits, 3 mantissa bits, max ±448) provides higher precision for forward weights and activations.
   - **E5M2** (5 exponent bits, 2 mantissa bits, max ±57,344) trades precision for wider dynamic range needed by backward gradients.
2. **The Outlier Dynamic-Range Cliff:**
   Transformer activations routinely contain isolated outlier channels 100x larger than typical entries. Scaling an entire tensor by a single scalar factor (`amax`) forces normal values to underflow to zero in FP8!
3. **Fine-Grained Tile/Block Scaling & FP32 Accumulation:**
   Assigning separate scale factors to small tiles/blocks (e.g., $1 \times 128$ activation tiles and $128 \times 128$ weight blocks, as in DeepSeek-V3 `arXiv:2412.19437`) isolates outliers inside their local block while keeping FP32 accumulation inside Tensor Cores—unlocking FP8 speed and 2x memory relief with minimal quantization error.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Quantization error scales with the ratio of block maximum to typical value (crest factor); shrinking the scaling granularity from whole-tensor to fine-grained tiles cuts RMS error by an order of magnitude under heavy-tailed outliers.
- **Industrial Lab Signal:** DeepSeek-V3 (`arXiv:2412.19437`) proved fine-grained FP8 training scales cleanly across 14.8T tokens (2.788M H800 hours) with zero irrecoverable loss spikes or rollbacks.
- **Industry Production Reality:** Naive per-tensor FP8 training silently diverges mid-run when sudden activation spikes saturate E4M3 range; production recipes keep sensitive ops (norms, softmax, master weights, optimizer states) in BF16/FP32 while running large GEMMs in block-scaled FP8.
- **Gap Diagnosis:** Halving bit width looks like a free 2x speedup on spec sheets; in practice, narrow 8-bit numeric boundaries corrupt gradients unless fine-grained block scaling isolates activation outliers.

---

## 3. Observable Disproof Test

Quantize a synthetic Transformer activation vector containing 99% unit-normal values and 1% outlier channels (magnitude 100x) into simulated E4M3 FP8 using (a) per-tensor scaling versus (b) block-wise scaling (block size 32). If block-wise scaling did *not* dramatically lower relative quantization MSE on normal entries compared to per-tensor scaling, the dynamic-range boundary explanation would be falsified.

## Source: `research/deep-surveys/gpu-kernels-warps-fusion-and-nccl-overlap.md`

# Inside the GPU: Warps, SRAM Tiling, Operator Fusion & NCCL Bucketed Overlap

- **Pinned Primary Source:**
  - `raw-material/extracted/14-hf-ultrascale-playbook.md` (*The Ultra-Scale Playbook*, sections: *First Steps: Training on one GPU*, *Data Parallelism*, *Diving in the GPUs – fusing, threading, mixing*; SHA-256 `2587f13e48fb...`).
- **Pinned Frontier Anchors:**
  - `raw-material/frontier-sources/arxiv-2603-05451-flashattention4.txt` (FlashAttention-4 async MMA + CuTe-DSL).
  - `raw-material/frontier-sources/arxiv-2510-20111-asynchzp.txt` (AsyncHZP multi-stream overlapping of AllGather & ReduceScatter).
- **Dominant Fundamental Limit:** `waiting_or_movement` (HBM round-trips from unfused PyTorch ops and exposed NCCL launch/sync stalls from unbucketed collectives).

---

## 1. First-Principles Mechanism (Ultra-Scale Playbook Synthesis)

Even with an optimal 5D sharding plan, GPU clusters lose 30–50% of speed inside two low-level mechanics detailed in the Ultra-Scale Playbook (`14-hf-ultrascale-playbook.md`):

1. **SRAM Tiling & Operator Fusion (`torch.compile` / Triton):**
   Every unfused PyTorch operation (`x = layernorm(x); x = x * gate; x = x + res`) launches a separate CUDA kernel that reads the entire tensor from slow HBM and writes it back. Fusing those elementwise ops into one SRAM-resident kernel (via `torch.compile`, Triton, or CuTe-DSL) performs all arithmetic in registers/SRAM with a single HBM read and write.
2. **NCCL Gradient Bucketing & Backward-Pass Overlap:**
   Launching a separate `AllReduce` / `ReduceScatter` for every small parameter tensor incurs huge per-call NCCL latency and leaves communication exposed after backward finishes. Grouping gradients into contiguous **buckets** (e.g., 25–100 MB) and firing asynchronous NCCL collectives on a dedicated CUDA stream as soon as each layer's backward finishes hides almost all DP/FSDP communication behind earlier layers' backward matmuls (extended in `arXiv:2510.20111`).
3. **Warp Occupancy & Asynchronous Pipelining:**
   GPUs hide HBM latency by swapping instantaneously between thousands of resident threads grouped in 32-thread **warps**; modern Hopper/Blackwell kernels (`arXiv:2603.05451`) further specialize producer/consumer warps to overlap TMA memory loads with Tensor Core MMA instructions.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Latency hiding via warp-level multithreading, SRAM tiling, and multi-stream communication-compute overlap reduces wall-clock runtime from `sum(T_ops + T_comms)` down toward `max(T_math, T_comms)`.
- **Industrial Lab Signal:** `torch.compile`, Triton, CuTe-DSL (`arXiv:2603.05451`), and multi-stream AsyncHZP (`arXiv:2510.20111`) automate kernel fusion and collective overlap across dense and MoE GPU clusters.
- **Industry Production Reality:** Small unbucketed NCCL calls, Python autograd overhead, and unfused LayerNorm/RoPE/SwiGLU ops are the most common silent MFU killers in custom PyTorch training code.
- **Gap Diagnosis:** Writing clean modular PyTorch layers creates dozens of hidden HBM round-trips and serialized NCCL launches unless compilation/fusion and bucketed async backward hooks are enabled.

---

## 3. Observable Disproof Test

Simulate a 24-layer backward pass with 4 unfused elementwise ops/layer and per-layer gradient collectives comparing (a) unfused eager execution + serialized per-tensor NCCL launches versus (b) fused single-pass elementwise kernels + bucketed async NCCL overlapped with backward matmuls. If fusion + bucketed async overlap did *not* cut exposed memory/collective latency and lift step throughput sharply, the waiting/movement explanation would be falsified.

## Source: `research/deep-surveys/jax-sharding-jit-and-compiler-overlap.md`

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

## Source: `research/deep-surveys/llm-inference-prefill-decode-and-latency.md`

# LLM Inference Physics: Prefill vs. Decode, Batch-Size Knee & Speculative/Disaggregated Serving

- **Pinned Course Sources:**
  - `raw-material/extracted/08-inference.txt` (*Part 7: All About Transformer Inference*, SHA-256 `11648cc1cbd1...`).
  - `raw-material/extracted/09-applied-inference.txt` (*Part 8: Serving LLaMA*, SHA-256 `860719eff04b...`).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2401-09670-distserve.txt` (*DistServe*, OSDI 2024; SHA-256 `64fdfb301fb4...`).
  - `raw-material/frontier-sources/arxiv-2503-01840-eagle3.txt` (*EAGLE-3: Scaling up Inference Acceleration of LLMs*, 2025; SHA-256 `4fec725c8a95...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (memory-bandwidth-bound autoregressive decode and prefill-decode interference).

---

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

Unlike training, which maximizes aggregate tokens/second at huge batch sizes, LLM inference (`08-inference.txt`, `09-applied-inference.txt`) lives on a **throughput-vs-latency Pareto frontier** split across two opposite phases:

1. **Prefill (TTFT) vs. Decode (TPOT) Physics:**
   - **Prefill** processes all $L$ prompt tokens in parallel, sitting well right of the hardware ridge point (compute-bound, determines Time-to-First-Token / TTFT).
   - **Decode** generates 1 token per request per step, reading **every model weight** plus the **entire KV cache** from HBM for just $B$ tokens (memory-bandwidth bound until batch size $B$ crosses the ridge point ~$I^* \approx 240$ in BF16, determines Time-per-Output-Token / TPOT).
2. **Three Levers to Break the Decode Bandwidth Wall:**
   - **Weight & KV Quantization + Sharding (`08-inference.txt`, `09-applied-inference.txt`):** Quantizing weights from BF16 to INT8/FP8 halves bytes read per step (2x faster low-batch decode), while sharding weights across $N_{\text{TP}}$ chips multiplies aggregate HBM bandwidth by $N_{\text{TP}}$ until inter-chip AllReduce latency dominates.
   - **Prefill-Decode Disaggregation (`arXiv:2401.09670`, DistServe):** Moving prefill and decode to separate GPU pools eliminates cross-phase interference and lets each pool choose its own parallelism, serving up to **7.4x more requests** or **12.6x tighter SLOs** while meeting >90% of TTFT/TPOT targets.
   - **Speculative Decoding (`arXiv:2503.01840`, EAGLE-3):** Because low-batch decode has massive unused compute headroom left of the ridge point, verifying $K$ drafted tokens in one target forward pass costs nearly the same HBM read time as 1 token! **EAGLE-3** uses direct token prediction with multi-layer feature fusion ("training-time test") to achieve up to **6.5x latency speedup** (~1.4x over EAGLE-2) and **1.38x throughput improvement at batch size 64** in SGLang.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Decode roofline analysis proves that verifying multiple candidate tokens in parallel is "free" in HBM weight-read time whenever batch size sits below the ridge point, mathematically grounding speculative decoding.
- **Industrial Lab Signal:** `arXiv:2401.09670` (DistServe) and `arXiv:2503.01840` (EAGLE-3) attack the two halves of the serving wall—phase interference and serial single-token memory reads—pushing both latency and throughput Pareto curves outward.
- **Industry Production Reality:** Serving fleets are priced in **tokens/second/dollar inside strict p99 TTFT and TPOT SLOs**; continuous batching, PagedAttention/KV compression, quantization, disaggregation, and speculative drafting are required together to hit profitable unit economics.
- **Gap Diagnosis:** Optimizing single-request latency ignores batch throughput, while maximizing offline throughput blows past interactive TTFT/TPOT limits; real serving engineering balances memory-bandwidth reuse against per-user latency ceilings.

---

## 3. Observable Disproof Test

Compute decode latency per accepted token at batch size $B=1$ on a 70B BF16 model (140 GB weights on 3.35 TB/s HBM) comparing standard 1-token autoregressive decode against speculative drafting verifying $K=5$ tokens in one pass with average acceptance $\gamma = 3.5$ tokens/step. If verifying 5 tokens in parallel did *not* stay memory-bandwidth-bound (nearly identical step time to 1 token) and cut ms/token by >3x, the roofline speculative-headroom explanation would be falsified.

## Source: `research/deep-surveys/parallel-training-dp-fsdp-tp-pp.md`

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

## Source: `research/deep-surveys/profiling-mfu-and-systems-diagnostics.md`

# Profiling, Model FLOPs Utilization (MFU) & Bottleneck-First Performance Debugging

- **Pinned Course Sources:**
  - `raw-material/extracted/10-profiling.txt` (*Part 9: Profiling*, SHA-256 `0fa79f40a884...`).
  - `raw-material/extracted/12-conclusion.txt` (*Part 11: Conclusions*, SHA-256 `02d30e1dd19c...`).
- **Dominant Fundamental Limit:** `incentive_or_proxy_gap` (optimizing inflated HFU or tiny local microbenchmarks instead of end-to-end MFU against the analytical roofline bound).

---

## 1. First-Principles Mechanism (Course Synthesis)

The Scaling Book's closing discipline (`10-profiling.txt`, `12-conclusion.txt`) is **bottleneck-first debugging**: never guess where time goes—measure against the first-principles roofline bound:

1. **Model FLOPs Utilization (MFU) vs. Hardware FLOPs Utilization (HFU):**
   - **MFU** = `(useful model FLOPs per step, e.g., 6ND) / (measured_step_time * peak_cluster_FLOPs_per_sec)`.
   - **HFU** counts *all* FLOPs executed by the silicon, **including activation recomputation (remat)** and padded dummy tokens.
   - Because full activation checkpointing adds ~33% extra recompute FLOPs (`8ND` vs `6ND`), **HFU can climb while true MFU (useful tokens/sec per chip) drops!** Optimizing HFU is a classic proxy trap.
2. **Reading XProf / Trace Timelines (`10-profiling.txt`):**
   A real cluster trace immediately exposes four concrete waste patterns:
   - **Input-pipeline starvation** (accelerator sits completely idle waiting for CPU data loading),
   - **Un-overlapped collectives** (huge `AllGather` / `AllReduce` blocks serializing compute),
   - **Unfused elementwise chains / memory fragmentation** (hundreds of tiny HBM-bound kernels), and
   - **Padding / load-imbalance stragglers** (all chips waiting on the slowest shard or MoE expert).
3. **Amdahl's Law & Bottleneck-First Discipline (`12-conclusion.txt`):**
   Always compute the analytical lower bound $T_{\text{roof}}$ first, capture a real trace, and attack the single largest gap between $T_{\text{measured}}$ and $T_{\text{roof}}$. Speeding up a kernel that takes 3% of step time by 10x saves only 2.7% total time, whereas hiding a 35% exposed collective saves 35%.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Analytical roofline bounds paired with Amdahl's Law separate irreducible hardware limits from fixable software waste before any code is rewritten.
- **Industrial Lab Signal:** Frontier pretraining teams enforce strict MFU dashboards (targeting 40–60%+ on dense models) and automated XProf/Nsight trace regression checks on every compiler or model change.
- **Industry Production Reality:** Without trace-level profiling, engineering teams routinely burn weeks hand-tuning a 3% attention or norm kernel while a 30% dataloader stall, Python host sync, or un-overlapped collective sits untouched in the trace.
- **Gap Diagnosis:** HFU and isolated kernel microbenchmarks reward local busyness rather than useful end-to-end tokens/second; only end-to-end MFU anchored to a trace and roofline bound aligns engineering effort with real cluster output.

---

## 3. Observable Disproof Test

Compare two optimization plans on a profiled step (50% matmul, 35% exposed collective, 10% dataloader stall, 5% norm kernel): Plan A speeds up the norm kernel 5x (and adds remat that raises HFU while keeping useful tokens flat); Plan B hides 80% of the exposed collective and prefetches the dataloader. If Plan A delivered higher end-to-end MFU or throughput than Plan B, the bottleneck-first MFU explanation would be falsified.

## Source: `research/deep-surveys/rooflines-and-arithmetic-intensity.md`

# Rooflines, Arithmetic Intensity & Compute-vs-Memory Bounds

- **Pinned Course Sources:**
  - `raw-material/extracted/01-roofline.txt` (*Part 1: All About Rooflines*, SHA-256 `5c8a2d165902...`).
  - `raw-material/extracted/02-index.txt` (*Part 0: Introduction*, SHA-256 `0ade03806fe3...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (data movement across HBM and interconnects stalls compute whenever arithmetic intensity falls below the hardware ridge point).

---

## 1. First-Principles Mechanism (Course Synthesis)

As *How to Scale Your Model* (`01-roofline.txt`) establishes, every operation on an accelerator is governed by three physical bounds:
1. **Compute throughput** $C$ (FLOPs/second),
2. **Communication / memory bandwidth** $W$ (bytes/second across HBM or interconnects), and
3. **Memory capacity** (total HBM bytes).

For any kernel doing $F$ FLOPs while moving $B$ bytes, its runtime is bounded below by $T_{\text{roof}} = \max(F / C, \; B / W)$ (or $T_{\text{math}} + T_{\text{comms}}$ without overlap). Dividing numerator and denominator by $B$ defines **arithmetic intensity**:
$$I = \frac{F}{B} \quad [\text{FLOPs/byte}]$$
The chip's **ridge point** (critical intensity) is $I^* = C / W$.
- When $I < I^*$, the kernel is **memory-bandwidth bound** ($T_{\text{comms}} > T_{\text{math}}$): compute units sit idle waiting for bytes.
- When $I \ge I^*$, the kernel is **compute bound** ($T_{\text{math}} \ge T_{\text{comms}}$): the matrix-multiply units run near peak speed.

For a BF16 matrix multiplication $(B, D) \times (D, F)$ with large $D, F$, total FLOPs are $2BDF$ and weight bytes read from HBM are $2DF$, so arithmetic intensity simplifies cleanly to **$I \approx B$ (the batch size in tokens)**! On modern accelerators (TPU v5e/v5p, H100) where $I^* \approx 240$ FLOPs/byte in BF16, a batch size below ~240 tokens leaves matrix-multiply silicon underutilized.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** The Williams-Waterman-Patterson roofline model reduces complex microarchitecture into a two-regime bound separated by the ridge point $I^* = C / W$.
- **Industrial Lab Signal:** Frontier accelerator generations push $C$ (FP8/FP4 Tensor Cores / MXUs) up faster than $W$ (HBM bandwidth), steadily raising $I^*$ and demanding larger batches, weight quantization (halving $B$), or operator fusion to stay compute-bound.
- **Industry Production Reality:** Upgrading to a chip with 2x higher peak TFLOPs yields **0% speedup** on an attention decode or elementwise kernel sitting left of the ridge point; only shrinking bytes moved (quantization, fusion, KV compression) or raising batch size speeds up bandwidth-bound work.
- **Gap Diagnosis:** Counting FLOPs treats math as the sole cost; on real hardware, byte movement is the binding constraint for almost every low-batch, elementwise, or un-fused operation.

---

## 3. Observable Disproof Test

Sweep batch size $B \in [1, 1024]$ for a BF16 linear layer $(B, 4096) \times (4096, 4096)$ on a chip with $C = 459$ TFLOPs/s and $W = 1.6$ TB/s ($I^* \approx 287$ FLOPs/byte). If step latency scaled linearly with $B$ for $B \ll 287$ instead of staying nearly flat until $B$ crosses the ridge point, the roofline memory-bandwidth explanation would be falsified.
