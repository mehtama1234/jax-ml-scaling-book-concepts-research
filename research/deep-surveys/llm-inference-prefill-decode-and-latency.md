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
