# Why does buying a twice-as-fast chip give zero speedup when your batch is too small?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** truck, factory, crate, reuse, threshold

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does upgrading to a faster math chip leave runtime unchanged until enough items reuse the same loaded weights?

A chip can only multiply numbers as fast as a delivery truck hauls weight crates from memory into the factory. With a tiny batch, the factory finishes early and sits idle waiting on the next crate, so a faster factory gives zero speedup. Once batch reuse passes the hardware threshold, math time beats hauling time and faster chips pay off.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Roofline modeling compares arithmetic intensity (FLOPs per byte moved) against the hardware ridge point (peak FLOPs/s divided by memory bandwidth bytes/s).
2. **Why it helps:** Computing FLOPs/byte directly reveals whether an operation is waiting on HBM byte transfers (intensity below the ridge point, ~240 tokens for BF16 matmuls) or saturating matrix-multiply units, guiding whether to raise batch size, quantize weights, or fuse kernels.
3. **Why that matters:** It prevents wasted hardware upgrades and targets the true waiting/movement bottleneck before writing optimization code.
4. **Simple picture:** A superfast bakery oven that bakes a tray of cookies in two seconds while a single slow elevator takes twenty seconds to bring up each tray of dough: buying a twice-as-fast oven changes nothing until you load bigger trays.
5. **What would disprove it:** Sweep batch size from 1 to 1024 on a BF16 (B, 4096) x (4096, 4096) matmul under fixed peak TFLOPs and HBM bandwidth (ridge point ~287); if step latency grew linearly with B for B << 287 instead of staying flat at the HBM-read floor until crossing the ridge point, the roofline explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A cashier who scans items in half a second while customers take ten seconds to unload each basket; hiring a faster cashier barely helps until baskets arrive pre-loaded on a wider belt.
- **Where the analogy breaks:** On a real chip, memory fetches and matrix math can be partially overlapped asynchronously via double buffering, reducing total time from sum(T_math + T_comms) toward max(T_math, T_comms).
- **Boundary / counterexample:** Roofline assumes steady-state streaming and ignores tiny-kernel launch latency, cache-line misalignment, or un-overlapped host synchronization barriers.
- **Transfer puzzle:** A data center's video transcoder processes 500 frames per second in silicon, but its disk array only streams 50 frames per second. *What happens if the team doubles silicon speed to 1000 frames per second, and what change actually speeds up jobs?*
  - *Strong answer:* Predicts zero speedup because disk bandwidth (movement) is below the ridge point, and prescribes compressing input streams or upgrading disk bandwidth.
  - *Common misconception:* Claims doubling processor speed always cuts job time in half.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Arithmetic Intensity (FLOPs/byte)** (how much factory math reuses each byte hauled off the memory truck), **Hardware Ridge Point (Critical Batch Size)** (the reuse threshold where memory hauling time equals factory math time), **Memory-Bandwidth Bound vs. Compute Bound** (waiting on the delivery truck versus running the factory at full speed), **Kernel Fusion** (doing multiple steps inside the factory before shipping crates back to memory)
- **Source:** `research/deep-surveys/rooflines-and-arithmetic-intensity.md` (SHA-256: `1628beefa0236060…`)
- **What proof does not establish:** Analytical roofline bounds give an idealized lower bound on runtime and do not capture compiler spilling, memory-bank conflicts, or host dispatch overhead.
