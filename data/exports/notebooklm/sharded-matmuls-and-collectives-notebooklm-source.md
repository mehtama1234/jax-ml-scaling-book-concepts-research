# jax-ml-scaling-book-concepts-research — Why does cutting a multiplication along the shared edge force chips to talk while cutting the outer edge stays silent?

# Sharded Matrix Multiplications & Collective Communication Primitives

- **Pinned Course Sources:**
  - `raw-material/extracted/04-sharding.txt` (*Part 3: Sharded Matrices and How to Multiply Them*, SHA-256 `062dfe4822f3...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (cross-chip collective bytes moved during distributed matrix multiplications).

---

## 1. First-Principles Mechanism (Course Synthesis)

Large models exceed single-chip HBM and must shard tensors across a mesh of accelerators (`04-sharding.txt`). Using named sharding notation (e.g., $A[I_X, J_Y]$ means axis $I$ is sharded across mesh axis $X$ and axis $J$ across $Y$), **every distributed matrix multiplication $A[I, J] \cdot B[J, K] \to C[I, K]$ reduces to four canonical collective primitives**:

1. **AllGather (`AG`):** Every chip gathers shards of an operand so each chip holds the full tensor along that axis. Ring bandwidth time for $S$ bytes across $N$ chips on a unidirectional ring of bandwidth $W$ is $\frac{N-1}{N} \frac{S}{W} \approx S / W$ (independent of $N$ for large $N$ in bandwidth-bound rings, and halved on bidirectional rings!).
2. **ReduceScatter (`RS`):** Each chip holds a full-sized partial result; chips sum matching slices and scatter distinct slices so each chip ends with $1/N$ of the summed output. Cost $\approx S / W$.
3. **AllReduce (`AR`):** Equivalent to `ReduceScatter` followed by `AllGather` (cost $\approx 2 S / W$). Every chip receives the complete summed tensor.
4. **AllToAll (`A2A`):** Re-shards a tensor from one axis to another (critical for Mixture-of-Experts token routing and Ulysses sequence parallelism); each chip sends $(N-1)/N$ of its local shard, costing $\approx S / (4W)$ on a bidirectional ring for balanced routing.

**The Two Golden Rules of Sharded Matmuls (`04-sharding.txt`):**
- **Sharded Non-Contracting Axis** ($A[I_X, J] \cdot B[J, K_Y]$): Zero communication if only one operand's non-contracting axis is sharded on $X$, or one `AllGather` if both operands need the same axis unsharded.
- **Sharded Contracting Axis** ($A[I, J_X] \cdot B[J_X, K]$): Each chip computes a local partial product $C_{\text{partial}}[I, K]$ and must run an `AllReduce` (or `ReduceScatter` into $C[I_X, K]$) to sum across $X$.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Bandwidth-optimal ring collectives prove that `AllGather` and `ReduceScatter` transfer $\approx S$ bytes per link regardless of chip count $N$ (until latency hops $N \cdot \alpha$ dominate), making `AllReduce = RS + AG` exactly 2x the bytes of `RS` or `AG` alone.
- **Industrial Lab Signal:** Replacing monolithic `AllReduce` with `ReduceScatter + AllGather` (e.g., Megatron Sequence Parallelism and FSDP/ZeRO) eliminates redundant activation copies and lets compilers overlap slice transfers with local matmuls.
- **Industry Production Reality:** A single misplaced sharding annotation can cause XLA/compilers to emit an unscheduled `AllGather` of an entire activation tensor inside every Transformer layer, silently cutting cluster throughput in half.
- **Gap Diagnosis:** High-level tensor code writes `A @ B` identically whether sharded or replicated; only tracking which axis is contracting vs. non-contracting reveals whether the network stays silent or moves gigabytes per layer.

---

## 3. Observable Disproof Test

Compute total collective bytes and ring communication time for multiplying $A[I, J] \cdot B[J, K]$ across $N = 8$ chips under (a) contracting-axis sharding ($A[I, J_X] \cdot B[J_X, K]$ requiring `AllReduce`), (b) output-sharded `ReduceScatter`, and (c) non-contracting sharding ($A[I_X, J] \cdot B[J, K]$ requiring zero communication). If `AllReduce` did *not* move ~2x the bytes of `ReduceScatter` and non-contracting sharding did *not* eliminate collective traffic, the sharded-matmul rules would be falsified.

---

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
