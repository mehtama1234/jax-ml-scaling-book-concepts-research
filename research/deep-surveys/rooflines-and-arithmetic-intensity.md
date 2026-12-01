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
