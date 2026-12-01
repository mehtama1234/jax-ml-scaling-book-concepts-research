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
