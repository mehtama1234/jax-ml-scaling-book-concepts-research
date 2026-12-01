# Why does buying a twice-as-fast chip give zero speedup when your batch is too small? — Clean Companion Writeup

> **Domain:** `jax-ml-scaling-book-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why does upgrading to a faster math chip leave runtime unchanged until enough items reuse the same loaded weights?

A chip can only multiply numbers as fast as a delivery truck hauls weight crates from memory into the factory. With a tiny batch, the factory finishes early and sits idle waiting on the next crate, so a faster factory gives zero speedup. Once batch reuse passes the hardware threshold, math time beats hauling time and faster chips pay off.

## 2. 5-Rung Why-Ladder
1. **What changed:** Roofline modeling compares arithmetic intensity (FLOPs per byte moved) against the hardware ridge point (peak FLOPs/s divided by memory bandwidth bytes/s).
2. **Why it helps:** Computing FLOPs/byte directly reveals whether an operation is waiting on HBM byte transfers (intensity below the ridge point, ~240 tokens for BF16 matmuls) or saturating matrix-multiply units, guiding whether to raise batch size, quantize weights, or fuse kernels.
3. **Why that matters:** It prevents wasted hardware upgrades and targets the true waiting/movement bottleneck before writing optimization code.
4. **Simple picture:** A superfast bakery oven that bakes a tray of cookies in two seconds while a single slow elevator takes twenty seconds to bring up each tray of dough: buying a twice-as-fast oven changes nothing until you load bigger trays.
5. **What would disprove it:** Sweep batch size from 1 to 1024 on a BF16 (B, 4096) x (4096, 4096) matmul under fixed peak TFLOPs and HBM bandwidth (ridge point ~287); if step latency grew linearly with B for B << 287 instead of staying flat at the HBM-read floor until crossing the ridge point, the roofline explanation would be falsified.

## 3. Analogy & Where It Breaks
- **Familiar example:** A cashier who scans items in half a second while customers take ten seconds to unload each basket; hiring a faster cashier barely helps until baskets arrive pre-loaded on a wider belt.
- **Where it breaks:** On a real chip, memory fetches and matrix math can be partially overlapped asynchronously via double buffering, reducing total time from sum(T_math + T_comms) toward max(T_math, T_comms).

## 4. Active-Recall Transfer Check
- **Scenario:** A data center's video transcoder processes 500 frames per second in silicon, but its disk array only streams 50 frames per second.
- **Question:** *What happens if the team doubles silicon speed to 1000 frames per second, and what change actually speeds up jobs?*
- **Strong answer:** Predicts zero speedup because disk bandwidth (movement) is below the ridge point, and prescribes compressing input streams or upgrading disk bandwidth.
- **Common misconception:** Claims doubling processor speed always cuts job time in half.
