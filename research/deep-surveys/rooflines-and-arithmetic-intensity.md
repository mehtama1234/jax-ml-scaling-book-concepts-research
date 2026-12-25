# Memory Bandwidth Stalls Matrix Units Until Batch Size Crosses the Ridge Point

- **Pinned Course Sources:**
  - `raw-material/extracted/01-roofline.txt` (*Part 1: All About Rooflines*, SHA-256 `5c8a2d165902...`).
  - `raw-material/extracted/02-index.txt` (*Part 0: Introduction*, SHA-256 `0ade03806fe3...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (data movement across high-bandwidth memory and chip links stalls math units whenever math work per byte stays below the hardware ridge point).
- **Review Gate:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

---

**Why does buying a chip with twice the peak math speed often leave a single-request run at the exact same speed?**

Because a chip cannot multiply numbers that have not arrived from memory yet. Every step on an accelerator is governed by three physical bounds established in *How to Scale Your Model* (`01-roofline.txt`):
1. **Math throughput** $C$ (floating-point operations per second),
2. **Memory and link bandwidth** $W$ (bytes moved per second across high-bandwidth memory or chip links), and
3. **Memory capacity** (total bytes available on the chip).

## 1. First-Principles Mechanism (Course Synthesis)

For any compute routine doing $F$ math operations while moving $B_{\text{bytes}}$ bytes, its runtime cannot beat $T_{\text{roof}} = \max(F / C, \; B_{\text{bytes}} / W)$ (or $T_{\text{math}} + T_{\text{comms}}$ when transfers do not overlap with math). Dividing math work by bytes moved defines **arithmetic intensity**:
$$I = \frac{F}{B_{\text{bytes}}} \quad [\text{FLOPs/byte}]$$
The chip's **ridge point** is $I^* = C / W$:
- When $I < I^*$, the routine is **memory-bandwidth bound** ($T_{\text{comms}} > T_{\text{math}}$): matrix units sit idle waiting for weights and activations to arrive from memory.
- When $I \ge I^*$, the routine is **compute bound** ($T_{\text{math}} \ge T_{\text{comms}}$): the matrix-multiply units stay busy near peak speed.

For a 16-bit (BF16) matrix multiplication $(B, D) \times (D, F)$ with large $D$ and $F$, total math is $2BDF$ operations and weight bytes read from memory are $2DF$, so arithmetic intensity simplifies to **$I \approx B$ (the batch size in input items)**. On modern accelerators where $I^* \approx 166\text{–}287$ operations per byte in 16-bit math, any batch smaller than that ridge point leaves most of the matrix silicon idle.

## 2. Three-Lens Triangulation

- **Academia Signal:** The roofline model compresses complex chip layout into two clear regimes separated by the ridge point $I^* = C / W$.
- **Industrial Lab Signal:** Newer accelerator generations raise peak math speed $C$ (via 8-bit and 4-bit matrix units) much faster than memory bandwidth $W$, pushing $I^*$ higher and forcing larger batches, shorter-bit weight formats (halving $B_{\text{bytes}}$), or step fusion to keep math units fed.
- **Industry Production Reality:** Moving to a chip with 2x higher peak math speed gives **0% speedup** on a batch-1 decoding step or an unfused elementwise pass sitting left of the ridge point; only shrinking bytes moved or raising batch size speeds up bandwidth-bound work.
- **Gap Diagnosis:** Counting math operations treats arithmetic as the sole cost, whereas on real hardware byte movement is the binding wall for almost every small-batch or unfused operation.

## 3. Observable Disproof Test

Sweep batch size $B \in \{1, 64, 512\}$ for a 16-bit linear layer on a chip with ridge point $I^* = 166.3$ operations per byte (verified in `labs/lab01_roofline_knee.py`). At batch 1 ($12.16\text{ }\mu\text{s}$), doubling peak math speed must yield a `1.0x` speedup, while at batch 512 ($37.43\text{ }\mu\text{s}$) it must yield a `2.0x` speedup. If batch-1 latency scaled down with peak math speed instead of staying flat, the memory-bandwidth explanation would be falsified.
