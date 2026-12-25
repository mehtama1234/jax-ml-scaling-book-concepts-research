# First-Principles Scaling Laws Govern Every Modern Training and Serving Cluster

- **Grounding Sources:** `research/deep-surveys/` & `data/exports/lab-verification-results.json`.
- **Review Gate:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

---

**Why do most cluster slowdowns come from waiting on bytes, links, or host barriers rather than running out of math speed?**

Because modern accelerators multiply numbers far faster than memory and network wires can feed them. This briefing distills the verified scaling mechanics from `docs/WHITEPAPER.md` and `data/exports/lab-verification-results.json`.

---

## Why Upgrading Peak Math Fails Until Batch Size Crosses the Byte-Movement Knee
- **Core Mechanism:** Speed is bounded by $\max(F / C, \; B_{\text{bytes}} / W)$; arithmetic intensity must exceed $I^* = C / W$ before math speed matters.
- **Verified Numbers:** Ridge point = `166.3` ops/byte; at batch `1` (`12.16 us`), 2x peak math yields **`1.0x`** speedup; at batch `512` (`37.43 us`), 2x peak math yields **`2.0x`** speedup.
- **Takeaway:** Never upgrade peak compute for a bandwidth-bound workload; shrink bytes moved or raise batch size.

---

## Why Crossing Between Servers Slows Team Updates Ninefold
- **Core Mechanism:** Intra-node links (`450 GB/s`) are nearly an order of magnitude faster than inter-node scale-out links (`50 GB/s`).
- **Verified Numbers:** 8-way width-split `AllReduce` takes `0.261 ms` (`65.1%` useful math share) on local links vs. `2.349 ms` (`17.2%` useful math share) on scale-out links—a **`9.0x` communication slowdown**.
- **Takeaway:** Pin high-frequency collectives to intra-node NVLink or TPU torus links.

---

## Why Splitting the Inner Matrix Axis Forces Cross-Chip Sums
- **Core Mechanism:** Splitting an outer axis needs zero cross-chip communication; splitting a shared inner contracting axis forces partial sums to merge.
- **Verified Numbers:** Outer split = `0.0 MB` moved; inner `ReduceScatter` = `58.72 MB` (`293.6 us`); `AllReduce` = `117.44 MB` (`587.2 us`, **`2.0x`** `ReduceScatter`).
- **Takeaway:** Prefer `ReduceScatter + AllGather` over full `AllReduce` whenever activations can stay split.

---

## Why Training Memory Costs Eight Times More Than Model Weights
- **Core Mechanism:** Mixed-precision AdamW stores master weights, gradients, and two moments alongside activations.
- **Verified Numbers:** 70B 16-bit weights = `140.0 GB`; static AdamW state = `1,120.0 GB` (**`8.0x`**); un-checkpointed activations = `730.1 GB` vs. `42.9 GB` with checkpointing (**`17.0x` savings**); 64-way FSDP = **`18.17 GB`/chip**.
- **Takeaway:** Plan capacity around 16–18 bytes per parameter plus activations, not 2 bytes per parameter.

---

## Why Combining Local Width Splits with Sharded Data Beats Pure Width or Pipelines
- **Core Mechanism:** Pure width splitting saturates slow links, while small-microbatch pipelines suffer idle bubbles.
- **Verified Numbers:** On 64 chips, pure 64-way TP = `6.5%` useful math share; 8-stage PP ($M=8$) = `46.7%` bubble (`45.2%` useful math share); hybrid 8-way TP × 8-way FSDP = **`91.8%` useful math share (`14.22x` speedup over pure TP)**.
- **Takeaway:** Combine local TP with inter-node FSDP and large-microbatch PP rather than maxing out one axis.

---

## Why Reading a Prompt Uses Full Math Speed While Word-by-Word Replies Wait on Memory
- **Core Mechanism:** Prompt prefill saturates math units, whereas step-by-step decoding is stalled on weight reads and has free math headroom.
- **Verified Numbers:** At batch 1 on 70B 16-bit, 1-step decode = `10.45 ms`; verifying 5 drafted steps takes the same `10.45 ms` target read (`11.25 ms` total); accepting `3.5` steps cuts latency to **`3.21 ms`/step (`3.25x` speedup)**.
- **Takeaway:** Use parallel draft verification, 8-bit weight rounding, and separate prefill/decode pools to break the decode wall.

---

## Why Compiling the Whole Graph Eliminates Host Wait Stalls
- **Core Mechanism:** Per-step Python host syncs drain device queues, while unfused ops round-trip through slow memory.
- **Verified Numbers:** Across 100 steps, eager sync = `2,720.0 ms` (`44.1%` util) vs. JIT-fused async overlap = `1,417.0 ms` (**`84.7%` util, `1.92x` speedup**).
- **Takeaway:** Keep host logging out of hot loops and compile whole-graph fused schedules.

---

## Why Raw Hardware Utilization Can Rise While True Training Progress Falls
- **Core Mechanism:** HFU counts wasted recomputation and padding, while useful math share counts only useful model math.
- **Verified Numbers:** Plan A (5x faster 5 ms norm + extra recompute) lifts HFU to `59.2%` but drops useful math share from `50.0%` to **`44.4%`**; Plan B (hiding `35 ms` collective + `10 ms` input stall) hits **`80.6%` useful math share (`62.0 ms`, `1.61x` speedup)**.
- **Takeaway:** Debug from traces and Amdahl's Law; always optimize full-step useful math share.

---

## Why One Overloaded Expert Stalls Every GPU at the Barrier
- **Core Mechanism:** Synchronous `AllToAll` barriers wait for the single most overloaded expert GPU.
- **Verified Numbers:** Sending `3,584` items (`3.5x` avg) to one hot GPU out of 8,192 total stretches step time from `640.8 us` to `1,792.8 us` (**`2.80x` slowdown**, **`28.6%`** avg utilization).
- **Takeaway:** Enforce balanced expert routing so no single rank stalls the entire cluster.

---

## Why Pairing Early and Late Sequence Chunks Balances Causal Attention
- **Core Mechanism:** Contiguous sequence splitting starves early GPUs because causal attention work grows quadratically toward the end.
- **Verified Numbers:** On 4,096 positions across 4 GPUs, contiguous splitting creates **`6.99x` skew** (`524,800` vs. `3,670,528` pairs); Zig-Zag pairing hits **`1.00x` exact balance** and **`1.75x` bottleneck speedup**.
- **Takeaway:** Pair early and late sequence chunks symmetrically on every rank.

---

## Why Small 32-Number Blocks Stop Rare Outliers From Zeroing Out 8-Bit Weights
- **Core Mechanism:** Rare 100x outlier channels stretch whole-array 8-bit scales until normal values underflow to zero.
- **Verified Numbers:** With 1% `100.0` outliers, whole-array scaling zeros **`31.9%`** of normal values (`MSE = 0.04937`); 32-element block scaling cuts underflow to **`11.5%`** and cuts MSE **`3.0x`** to **`0.01646`**.
- **Takeaway:** Isolate outliers in small blocks to keep 8-bit training accurate.

---

## Why On-Chip Scratchpad Fusion and Bucketed Transfers Nearly Double Backward Speed
- **Core Mechanism:** Register/on-chip scratchpad fusion removes repeated memory round-trips, and bucketed async collectives hide behind backward math.
- **Verified Numbers:** Across 24 layers, fusion saves `25.2 ms` and bucketed overlap saves `23.25 ms`, cutting step time from `106.8 ms` to **`58.35 ms` (`1.83x` speedup)**.
- **Takeaway:** Compile elementwise chains and bucket gradient collectives on dedicated streams.
