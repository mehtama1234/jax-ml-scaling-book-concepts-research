# jax-ml-scaling-book-concepts-research — Why does one huge outlier wipe out normal numbers in eight-bit training unless you scale small tiles separately?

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

---

# Why does one huge outlier wipe out normal numbers in eight-bit training unless you scale small tiles separately?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** ruler, spike, zero, tile, budget

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does a single giant activation spike turn ordinary neural weights into zeros under 8-bit math unless each small tile gets its own scale?

An eight-bit number format only has a tiny budget of 256 tick marks on its ruler. When one giant spike stretches the ruler for an entire tensor, ordinary small numbers shrink below the smallest tick mark and vanish to zero. Giving each small tile its own separate ruler isolates the spike, unless numbers are already tightly clustered.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Fine-grained FP8 mixed-precision training pairs E4M3 (forward) and E5M2 (gradients) with per-tile/block dynamic scaling (e.g., 1x128 activation tiles and 128x128 weight blocks) and FP32 accumulation.
2. **Why it helps:** Localizing each scaling factor to a small block prevents a single 100x outlier channel from stretching the dynamic range of the entire tensor, keeping normal activations inside representable FP8 mantissa ticks while still delivering 2x Tensor Core throughput and 2x bandwidth savings.
3. **Why that matters:** It overcomes the narrow 8-bit numeric boundary that causes naive per-tensor FP8 runs to underflow and diverge mid-training (validated over 14.8T tokens in DeepSeek-V3, arXiv:2412.19437).
4. **Simple picture:** Weighing a feather and a truck on the same bathroom scale: the truck forces the dial into tons so the feather reads zero, fixed by giving each small neighborhood of items its own right-sized scale.
5. **What would disprove it:** Quantize a Transformer activation vector with 99% unit-normal values and 1% 100x outlier channels into simulated E4M3 FP8 using per-tensor scaling versus block-size-32 scaling; if block-wise scaling did not cut normal-entry MSE by >10x relative to per-tensor scaling, this explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Taking a group photo where one person holds a blinding floodlight; automatic exposure dims the whole frame so everyone else turns pitch black, whereas local HDR tone-mapping exposes each region separately.
- **Where the analogy breaks:** Camera HDR only renders pixels for viewing, whereas FP8 block scaling must store exact per-block floating-point scale multipliers and fuse them back during FP32 matrix-multiply accumulation.
- **Boundary / counterexample:** If tile size is shrunk all the way down to 1-4 elements, storing per-tile FP32 scales eats back the memory and bandwidth savings of FP8.
- **Transfer puzzle:** An audio recorder stores a quiet whispering interview plus one loud door slam using a single 8-bit volume gain for the whole hour, making the whispers vanish into silence. *Why did the whispers disappear, and what per-segment recording change preserves both without switching to 32-bit audio?*
  - *Strong answer:* Identifies the door slam stretching the global 8-bit dynamic range so whispers underflow to zero, and prescribes short-window local gain scaling (block-wise scaling).
  - *Common misconception:* Claims 8-bit formats cannot record quiet sounds under any scaling scheme.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **FP8 E4M3 vs. E5M2** (two 8-bit budgets trading finer tick marks (forward) against wider range (gradients)), **Per-Tile / Block-Wise Dynamic Scaling** (giving each small tile its own scaling ruler so one spike cannot zero out the whole tensor), **FP32 Tensor Core Accumulation** (adding up low-precision products inside a high-precision running sum to prevent drift), **Activation Outlier Crest Factor** (how many times taller the biggest spike is than typical values in the same block)
- **Source:** `research/deep-surveys/gpu-fp8-mixed-precision-and-dynamic-range.md` (SHA-256: `7dc22a6053fdc6e7…`)
- **What proof does not establish:** FP8 block scaling stabilizes forward/backward GEMMs, but does not eliminate the need for FP32 master weights and optimizer moments in standard AdamW.
