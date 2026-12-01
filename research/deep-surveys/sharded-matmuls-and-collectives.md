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
