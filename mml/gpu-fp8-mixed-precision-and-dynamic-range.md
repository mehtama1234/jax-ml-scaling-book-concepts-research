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
