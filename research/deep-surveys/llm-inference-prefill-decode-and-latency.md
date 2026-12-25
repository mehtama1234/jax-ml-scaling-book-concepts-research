# Prompt Prefill Saturates Math Units While Single-Step Decoding Stalls on Weight Reads

- **Pinned Course Sources:**
  - `raw-material/extracted/08-inference.txt` (*Part 7: All About Inference*, SHA-256 `11648cc1cbd1...`).
  - `raw-material/extracted/09-applied-inference.txt` (*Part 8: Serving LLaMA*, SHA-256 `860719eff04b...`).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2401-09670-distserve.txt` (*DistServe*, OSDI 2024; SHA-256 `64fdfb301fb4...`).
  - `raw-material/frontier-sources/arxiv-2503-01840-eagle3.txt` (*EAGLE-3: Scaling up Inference Acceleration of LLMs*, 2025; SHA-256 `4fec725c8a95...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (memory-bandwidth-bound step-by-step decoding and prefill-decode pool interference).
- **Review Gate:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

---

**Why does reading a 1,000-word prompt finish in a fraction of a second, while generating 100 words of reply takes several seconds?**

Because prompt reading processes all input items together in one compute-bound sweep, whereas reply generation produces one output item per step and must stream every model weight plus the entire key-value cache from memory just to emit a single step. Unlike training, serving (`08-inference.txt`, `09-applied-inference.txt`) balances a throughput-versus-latency tradeoff across two opposite phases.

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

1. **Prefill (Time-to-First-Output) vs. Decode (Time-per-Output-Step) Physics:**
   - **Prefill** processes all $L$ prompt items in parallel, sitting well right of the hardware ridge point (compute-bound, setting Time-to-First-Output).
   - **Decode** generates 1 output step per request, reading **every model weight** plus the **entire key-value cache** from high-bandwidth memory for just $B$ active requests (memory-bandwidth bound until batch size $B$ crosses the ridge point $\approx 166\text{–}240$ in 16-bit math).
2. **Three Levers to Break the Decode Bandwidth Wall:**
   - **8-Bit Weight & Cache Rounding + Width Splitting (`08-inference.txt`, `09-applied-inference.txt`):** Rounding weights from 16-bit to 8-bit halves bytes read per step (doubling low-batch decode speed), while splitting weights across $N_{\text{TP}}$ chips multiplies aggregate memory bandwidth by $N_{\text{TP}}$ until inter-chip `AllReduce` latency dominates.
   - **Prefill-Decode Disaggregation (`arXiv:2401.09670`, DistServe):** Moving prefill and decode to separate GPU pools removes cross-phase interference and lets each pool pick its own split counts, serving up to **7.4x more requests** or **12.6x tighter latency targets** while meeting >90% of response goals.
   - **Parallel Draft Verification (`arXiv:2503.01840`, EAGLE-3):** Because low-batch decode leaves huge unused math headroom left of the ridge point, verifying $K$ drafted future steps in one target forward pass costs nearly the same memory-read time as 1 step. **EAGLE-3** uses direct next-step prediction with multi-layer feature fusion to reach up to **6.5x latency speedup** (~1.4x over EAGLE-2) and **1.38x throughput gain at batch size 64**.

## 2. Three-Lens Triangulation

- **Academia Signal:** Decode roofline math proves that verifying multiple candidate steps in parallel is nearly free in weight-read time whenever batch size sits below the ridge point, grounding multi-draft verification.
- **Industrial Lab Signal:** `arXiv:2401.09670` (DistServe) and `arXiv:2503.01840` (EAGLE-3) attack both halves of the serving wall—phase interference and serial single-step memory reads—pushing both latency and throughput curves outward.
- **Industry Production Reality:** Serving fleets are priced in **output items per second per dollar inside strict p99 latency targets**; continuous batching, paged key-value memory, 8-bit rounding, disaggregation, and draft verification must work together for healthy unit economics.
- **Gap Diagnosis:** Optimizing single-request latency ignores batch throughput, while maximizing offline throughput blows past interactive response limits; real serving balances memory-bandwidth reuse against per-user latency ceilings.

## 3. Observable Disproof Test

Compare batch-1 decode latency on a 70B 16-bit model (verified in `labs/lab06_speculative_decode_roofline.py`): standard 1-step decoding takes `10.45 ms`, verifying 5 drafted steps in one pass takes the exact same `10.45 ms` target read time (`11.25 ms` including drafting), and accepting `3.5` steps per pass cuts average latency to `3.21 ms` per output (`3.25x` speedup). If verifying 5 steps in parallel did not stay memory-bandwidth bound, this explanation would be falsified.
