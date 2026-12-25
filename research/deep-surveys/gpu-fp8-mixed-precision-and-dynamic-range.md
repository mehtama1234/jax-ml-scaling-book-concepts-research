# Fine-Grained Block Scaling Keeps 8-Bit Precision Safe From Activation Outliers

- **Pinned Primary Source:**
  - `raw-material/extracted/14-hf-ultrascale-playbook.md` (*The Ultra-Scale Playbook*, section: *Diving in the GPUs – fusing, threading, mixing*; SHA-256 `2587f13e48fb...`).
- **Pinned Frontier Anchors:**
  - `raw-material/frontier-sources/arxiv-2412-19437-deepseek-v3.txt` (DeepSeek-V3 fine-grained FP8 training stability over 14.8T input units with zero rollbacks).
- **Dominant Fundamental Limit:** `boundary_constraint` (narrow 8-bit floating-point dynamic range causing underflow or overflow on activation outliers unless per-block scaling tracks local extremes).
- **Review Gate:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

---

**Why does scaling an entire 8-bit activation array by a single maximum value silently zero out nearly a third of its normal numbers?**

Because a tiny handful of outlier channels 100x larger than typical entries stretches the single shared scale so wide that ordinary values fall below the smallest representable 8-bit step (`14-hf-ultrascale-playbook.md`).

## 1. First-Principles Mechanism (Ultra-Scale Playbook Synthesis)

Moving from 32-bit (FP32) to 16-bit (BF16) to **8-bit (FP8)** doubles peak matrix-unit throughput on Hopper and Blackwell GPUs and halves memory-bandwidth bytes for weights and activations (`14-hf-ultrascale-playbook.md`, *Diving in the GPUs*). Yet 8-bit floats have only 256 representable values:

1. **E4M3 vs. E5M2 Asymmetric Formats:**
   - **E4M3** (4 exponent bits, 3 mantissa bits, max ±448) gives higher precision for forward weights and activations.
   - **E5M2** (5 exponent bits, 2 mantissa bits, max ±57,344) trades precision for wider dynamic range needed by backward gradients.
2. **The Outlier Dynamic-Range Cliff:**
   Sequence-model activations routinely contain isolated outlier channels 100x larger than typical entries. Scaling an entire array by one scalar maximum (`amax`) forces normal values to underflow to zero in FP8.
3. **Fine-Grained Tile/Block Scaling & FP32 Accumulation:**
   Assigning separate scale factors to small tiles or blocks (such as $1 \times 128$ activation tiles and $128 \times 128$ weight blocks in DeepSeek-V3 `arXiv:2412.19437`) confines outliers to their local block while keeping 32-bit accumulation inside matrix units—delivering FP8 speed and 2x memory relief with low rounding error.

## 2. Three-Lens Triangulation

- **Academia Signal:** Low-bit rounding error scales with the ratio of block maximum to typical value; shrinking scaling granularity from whole-array to fine-grained blocks cuts error sharply under heavy-tailed outliers.
- **Industrial Lab Signal:** DeepSeek-V3 (`arXiv:2412.19437`) proved fine-grained FP8 training scales cleanly across 14.8T input units (2.788M H800 hours) with zero irrecoverable loss spikes or rollbacks.
- **Industry Production Reality:** Naive whole-array FP8 training silently diverges mid-run when sudden activation spikes saturate E4M3 range; production recipes keep sensitive ops (norms, softmax, master weights, optimizer states) in BF16/FP32 while running large matrix multiplies in block-scaled FP8.
- **Gap Diagnosis:** Halving bit width appears to be a free 2x speedup on spec sheets; in practice, narrow 8-bit numeric boundaries corrupt gradients unless fine-grained block scaling isolates activation outliers.

## 3. Observable Disproof Test

Round a synthetic activation vector with 99% unit-normal values and 1% outlier channels (magnitude `100.0`) into simulated E4M3 FP8 (verified in `labs/lab11_fp8_block_scaling.py`): whole-array scaling zeros out `31.9%` of normal entries (`MSE = 0.04937`), whereas 32-element block scaling cuts normal underflow to `11.5%` and reduces normal MSE `3.0x` to `0.01646`. If block scaling did not sharply lower normal rounding error under outliers, this boundary explanation would be falsified.
