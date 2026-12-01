# Why does cutting a multiplication along the shared edge force chips to talk while cutting the outer edge stays silent? — Clean Companion Writeup

> **Domain:** `jax-ml-scaling-book-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why does splitting a distributed matrix multiplication along one dimension require zero network chatter while splitting the shared summing dimension forces every chip to merge partial answers?

When you cut a table multiplication along an outer edge, each chip finishes its own slice completely with zero network chatter. When you cut along the shared summing edge, every chip only holds a partial sum and must merge answers across the network. Splitting AllReduce into ReduceScatter plus AllGather cuts wasted copies, unless tensors are too tiny and link latency dominates.

## 2. 5-Rung Why-Ladder
1. **What changed:** Named tensor sharding classifies every distributed matmul by contracting (shared) vs. non-contracting (outer) axes and decomposes AllReduce into ReduceScatter + AllGather.
2. **Why it helps:** Tracking which axis is sharded tells engineers and compilers whether a matmul needs zero communication, one AllGather (~S/W), or a contracting-axis ReduceScatter/AllReduce (~S/W or ~2S/W), eliminating accidental resharding traffic.
3. **Why that matters:** It minimizes collective bytes moved across interconnects so multi-chip matrix multiplies stay compute-bound at scale.
4. **Simple picture:** Four accountants tallying store sales: if each gets separate stores (outer slice), nobody talks; if each gets only three months of the same store (shared edge), they must pass around subtotals to merge the yearly total.
5. **What would disprove it:** Compute collective bytes transferred across 8 chips for A[I,J] @ B[J,K] under outer-axis sharding (A[I_X,J] @ B[J,K]), contracting-axis ReduceScatter, and contracting-axis AllReduce; if AllReduce did not transfer ~2x the bytes of ReduceScatter and outer sharding did not transfer 0 bytes, the sharded-matmul rules would be falsified.

## 3. Analogy & Where It Breaks
- **Familiar example:** Counting votes by district: giving each clerk whole districts produces final district totals independently, whereas splitting one district's ballot boxes across four clerks forces a final merge step.
- **Where it breaks:** Ballot clerks mail one scalar total, whereas ring collectives pipeline gigabytes of tensor slices simultaneously across bidirectional torus links so bandwidth time stays nearly constant as chip count N grows.

## 4. Active-Recall Transfer Check
- **Scenario:** A map-reduce analytics team computes total yearly revenue per product across 12 monthly log files split onto 12 servers.
- **Question:** *Which partitioning (by product ID vs. by month) avoids cross-server merging, and why?*
- **Strong answer:** Identifies product ID as the outer non-contracting axis (zero merge chatter) and month as the shared summing axis (requires cross-server partial-sum merge).
- **Common misconception:** Claims splitting by month and by product require identical network traffic.
