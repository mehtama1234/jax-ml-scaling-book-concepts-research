# Why does cutting a multiplication along the shared edge force chips to talk while cutting the outer edge stays silent?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** slice, shared, outer, merge, chatter

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does splitting a distributed matrix multiplication along one dimension require zero network chatter while splitting the shared summing dimension forces every chip to merge partial answers?

When you cut a table multiplication along an outer edge, each chip finishes its own slice completely with zero network chatter. When you cut along the shared summing edge, every chip only holds a partial sum and must merge answers across the network. Splitting AllReduce into ReduceScatter plus AllGather cuts wasted copies, unless tensors are too tiny and link latency dominates.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Named tensor sharding classifies every distributed matmul by contracting (shared) vs. non-contracting (outer) axes and decomposes AllReduce into ReduceScatter + AllGather.
2. **Why it helps:** Tracking which axis is sharded tells engineers and compilers whether a matmul needs zero communication, one AllGather (~S/W), or a contracting-axis ReduceScatter/AllReduce (~S/W or ~2S/W), eliminating accidental resharding traffic.
3. **Why that matters:** It minimizes collective bytes moved across interconnects so multi-chip matrix multiplies stay compute-bound at scale.
4. **Simple picture:** Four accountants tallying store sales: if each gets separate stores (outer slice), nobody talks; if each gets only three months of the same store (shared edge), they must pass around subtotals to merge the yearly total.
5. **What would disprove it:** Compute collective bytes transferred across 8 chips for A[I,J] @ B[J,K] under outer-axis sharding (A[I_X,J] @ B[J,K]), contracting-axis ReduceScatter, and contracting-axis AllReduce; if AllReduce did not transfer ~2x the bytes of ReduceScatter and outer sharding did not transfer 0 bytes, the sharded-matmul rules would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Counting votes by district: giving each clerk whole districts produces final district totals independently, whereas splitting one district's ballot boxes across four clerks forces a final merge step.
- **Where the analogy breaks:** Ballot clerks mail one scalar total, whereas ring collectives pipeline gigabytes of tensor slices simultaneously across bidirectional torus links so bandwidth time stays nearly constant as chip count N grows.
- **Boundary / counterexample:** Ring bandwidth formulas (~S/W independent of N) hold only when message size S is large enough that per-hop latency (N * alpha) is negligible.
- **Transfer puzzle:** A map-reduce analytics team computes total yearly revenue per product across 12 monthly log files split onto 12 servers. *Which partitioning (by product ID vs. by month) avoids cross-server merging, and why?*
  - *Strong answer:* Identifies product ID as the outer non-contracting axis (zero merge chatter) and month as the shared summing axis (requires cross-server partial-sum merge).
  - *Common misconception:* Claims splitting by month and by product require identical network traffic.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Contracting vs. Non-Contracting Axis** (the shared summing edge that forces a merge versus the independent outer edge), **AllGather (AG) & ReduceScatter (RS)** (collecting all slices onto every chip versus merging partial sums into distinct slices), **AllReduce (AR = RS + AG)** (merging partial sums and sharing the full total with every chip at 2x the byte cost), **AllToAll (A2A)** (trading slices across chips to switch which axis is sharded (used in MoE routing))
- **Source:** `research/deep-surveys/sharded-matmuls-and-collectives.md` (SHA-256: `b55a68e6b9c96b43…`)
- **What proof does not establish:** Ring bandwidth formulas assume balanced shard sizes and contention-free links; skewed MoE expert routing can cause severe AllToAll stragglers beyond ideal ring bounds.
