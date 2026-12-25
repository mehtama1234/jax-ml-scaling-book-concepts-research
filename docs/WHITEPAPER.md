# Data Movement, Memory Boundaries, and Synchronization Overhead Govern Large-Scale Model Speed Far More Than Raw Peak Math

- **Grounding Sources:** `research/deep-surveys/` (source-pinned surveys) & `data/exports/lab-verification-results.json` (deterministic local Python experiments).
- **Review Gate:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

---

**Why do clusters with enormous peak math ratings routinely deliver a fraction of their advertised speed during training and serving?**

Because raw arithmetic is rarely the binding limit. Across primary-source surveys and reproducible local experiments, every major scaling surprise reduces to four physical constraints: moving bytes across memory and network links (`waiting_or_movement`), hitting hard memory capacity and precision ceilings (`boundary_constraint`), draining execution queues on host barriers (`feedback_or_delay`), and chasing misleading utilization proxies (`incentive_or_proxy_gap`).

## 1. The Byte-Movement Wall Inside Every Chip

Every compute step is bounded below by the slower of its math time and its memory-transfer time: $T_{\text{roof}} = \max(F / C, \; B_{\text{bytes}} / W)$. The ratio $I^* = C / W$ defines the hardware ridge point.

- **Batch-Size Knee (Lab 01):** On a chip with ridge point `166.3` operations per byte, a batch-1 linear step takes `12.16 us` and gains **`1.0x` speedup** from doubling peak math speed. Only at batch `512` (`37.43 us`) does the step cross the ridge point and achieve a **`2.0x` speedup** from doubled math capacity.
- **Prefill vs. Decode Asymmetry (Lab 06):** Reading a prompt processes all input items at once (compute-bound), whereas single-step decoding reads every weight and the full key-value cache for one output step at a time. At batch 1 on a 70B 16-bit model, verifying 5 drafted steps in parallel takes the exact same `10.45 ms` target memory read as 1 step (`11.25 ms` total with drafting); accepting `3.5` steps per pass cuts average latency to **`3.21 ms` per output (`3.25x` speedup)**.
- **On-Chip Scratchpad Fusion & Bucketed Overlap (Lab 12):** Unfused elementwise lines repeatedly read and write slow high-bandwidth memory, while unbucketed gradient transfers pay per-call launch stalls. Across a 24-layer backward pass, fusing 4 elementwise ops per layer into one on-chip scratchpad pass saves `25.2 ms` and bucketed async collectives save `23.25 ms`, cutting total step time from `106.8 ms` to **`58.35 ms` (`1.83x` speedup)**.

## 2. Network Topology, Collective Math, and Multi-Axis Parallelism

Once a model outgrows a single chip, physical link speed and split geometry dictate cluster speed:

- **Link Hierarchy Cliff (Lab 02):** Placing an 8-way width-split `AllReduce` on `450 GB/s` local links keeps communication at `0.261 ms` and useful math utilization (useful math share) at **`65.1%`**. Moving the identical split across `50 GB/s` inter-node links inflates collective time **`9.0x`** to `2.349 ms` and collapses useful math share to **`17.2%`**.
- **Inner vs. Outer Axis Splits (Lab 03):** Splitting an outer non-contracting matrix axis across 8 chips transfers **`0.0 MB`**. Splitting the shared inner contracting axis forces a cross-chip sum where `ReduceScatter` moves `58.72 MB` (`293.6 us`) and `AllReduce` moves exactly **`2.0x`** as much: `117.44 MB` (`587.2 us`).
- **Hybrid 4D Parallelism (Lab 05):** On 64 chips, pure 64-way width splitting saturates slow inter-node links (`6.5%` useful math share) and 8-stage pipeline splitting with 8 microbatches loses `46.7%` to idle bubbles (`45.2%` useful math share). Hybrid 8-way local width splitting paired with 8-way sharded data parallelism reaches **`91.8%` useful math share (`14.22x` faster than pure 64-way width splitting)**.
- **Sparse Expert Stragglers & Causal Sequence Skew (Labs 09 & 10):** In 8-GPU sparse expert routing over 8,192 items, sending `3,584` items (`3.5x` average) to one hot expert stretches synchronous step time **`2.80x`** (`640.8 us` to `1,792.8 us`) and drops average GPU utilization to **`28.6%`**. Similarly, contiguous 4-GPU splitting of a 4,096-position causal sequence forces GPU 3 to compute **`6.99x`** more attention pairs than GPU 0 (`3,670,528` vs. `524,800`), whereas symmetric Zig-Zag chunk pairing achieves **`1.0x` exact balance** and speeds up the bottleneck GPU **`1.75x`**.

## 3. Hard Memory Capacity and 8-Bit Numeric Boundaries

- **Training State Multiplier (Lab 04):** A 70B model's 16-bit weights take `140.0 GB`, yet mixed-precision AdamW multiplies static state **`8.0x`** to **`1,120.0 GB`**, plus `730.1 GB` of un-checkpointed activations. Activation checkpointing cuts activations **`17.0x`** to `42.9 GB`, and 64-way sharded data parallelism brings per-chip memory down to **`18.17 GB`**.
- **8-Bit Dynamic-Range Cliff (Lab 11):** Under 1% outlier channels of magnitude `100.0`, whole-array 8-bit scaling zeroes out **`31.9%`** of normal entries (`MSE = 0.04937`). Fine-grained 32-element block scaling isolates outliers locally, cutting normal underflow to **`11.5%`** and reducing normal MSE **`3.0x`** to **`0.01646`**.

## 4. Synchronization Delays and Proxy Metrics

- **Whole-Graph Async Dispatch (Lab 07):** Over 100 steps, eager execution with per-step Python host sync barriers takes `2,720.0 ms` (`44.1%` compute utilization). Whole-graph compilation with fused elementwise passes and 80% overlapped collectives cuts runtime to **`1,417.0 ms` (`84.7%` compute utilization, `1.92x` speedup)**.
- **Useful Math Share vs. Raw Chip Busyness Proxy Trap (Lab 08):** On a `100.0 ms` baseline step (`50.0%` useful math share), speeding up a 5 ms normalization routine 5x while adding unnecessary recomputation inflates Hardware FLOPs Utilization to `59.2%` while **dropping true useful math share to `44.4%`**. Attacking the `35 ms` exposed collective and `10 ms` input stall instead cuts step time to **`62.0 ms` (`80.6%` useful math share, `1.61x` speedup)**.

## 5. Practical Systems Checklist

1. Measure analytical roofline bounds and trace timelines before editing code; optimize full-step useful math share, never raw HFU.
2. Map high-frequency `AllReduce` and `AllToAll` collectives onto fast intra-node links; keep pipeline and sharded data-parallel transfers on inter-node links.
3. Eliminate per-step host syncs, fuse elementwise memory passes, bucket async collectives, balance causal sequence chunks via Zig-Zag pairing, and isolate 8-bit outliers with fine-grained block scaling.
