# Splitting Contracting Axes Forces Network Merges While Outer Splits Stay Silent

- **Pinned Course Sources:**
  - `raw-material/extracted/04-sharding.txt` (*Part 3: Sharded Matrices and How to Multiply Them*, SHA-256 `062dfe4822f3...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (cross-chip collective bytes moved during distributed matrix multiplications).
- **Review Gate:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

---

**Why does splitting a matrix along one axis require zero network traffic, while splitting the exact same matrix along its other axis forces every chip to broadcast gigabytes?**

Because multiplying two matrices sums products along their shared inner dimension: if that summed dimension is split across chips, each chip only holds a partial sum and must exchange numbers with every other chip to finish the addition. When models outgrow one chip's memory (`04-sharding.txt`), every distributed matrix multiplication $A[I, J] \cdot B[J, K] \to C[I, K]$ reduces to four collective operations.

## 1. First-Principles Mechanism (Course Synthesis)

Using named axis splits (for example, $A[I_X, J_Y]$ means axis $I$ is split across chip mesh axis $X$ and axis $J$ across $Y$):

1. **`AllGather` (`AG`):** Every chip collects slices of an input so each chip holds the full array along that axis. Ring bandwidth time for $S$ bytes across $N$ chips on a one-way ring of speed $W$ is $\frac{N-1}{N}\frac{S}{W} \approx S / W$ (independent of $N$ for large rings, and halved on two-way rings).
2. **`ReduceScatter` (`RS`):** Each chip holds a full-sized partial result; chips sum matching slices and distribute distinct slices so each chip ends with $1/N$ of the summed output. Cost $\approx S / W$.
3. **`AllReduce` (`AR`):** Equivalent to `ReduceScatter` followed by `AllGather` (cost $\approx 2 S / W$). Every chip receives the complete summed array.
4. **`AllToAll` (`A2A`):** Re-splits an array from one axis to another (used in routed expert layers and sequence-split attention); each chip sends $(N-1)/N$ of its local slice, costing $\approx S / (4W)$ on a two-way ring when load is balanced.

**The Two Rules of Split Matrix Multiplies (`04-sharding.txt`):**
- **Split Outer (Non-Contracting) Axis** ($A[I_X, J] \cdot B[J, K_Y]$): Zero communication when only one side's outer axis is split on $X$, or one `AllGather` if both sides need the same axis unsplit.
- **Split Inner (Contracting) Axis** ($A[I, J_X] \cdot B[J_X, K]$): Each chip computes a local partial product $C_{\text{partial}}[I, K]$ and must run an `AllReduce` (or `ReduceScatter` into $C[I_X, K]$) to sum across $X$.

## 2. Three-Lens Triangulation

- **Academia Signal:** Bandwidth-optimal ring collectives prove that `AllGather` and `ReduceScatter` move $\approx S$ bytes per link regardless of chip count $N$ (until hop latency $N \cdot \alpha$ dominates), making `AllReduce` (`RS + AG`) move exactly 2x the bytes of `ReduceScatter` alone.
- **Industrial Lab Signal:** Replacing monolithic `AllReduce` with `ReduceScatter + AllGather` (as in sequence parallelism and sharded data parallelism) removes duplicate activation copies and lets compilers overlap slice transfers with local matrix multiplies.
- **Industry Production Reality:** A single misplaced split annotation can cause the compiler to emit an unscheduled `AllGather` of an entire activation array inside every layer, silently cutting cluster speed in half.
- **Gap Diagnosis:** High-level code writes `A @ B` identically whether arrays are split or replicated; only tracking whether the split axis is inner (summed) or outer reveals whether the network stays silent or moves gigabytes per layer.

## 3. Observable Disproof Test

Measure collective bytes and ring time for $A[I, J] \cdot B[J, K]$ across $N = 8$ chips (verified in `labs/lab03_sharded_matmul_collectives.py`): outer-axis splitting transfers `0.0 MB`, inner-axis `ReduceScatter` moves `58.72 MB` (`293.6 us`), and `AllReduce` moves `117.44 MB` (`587.2 us`, exactly `2.0x` `ReduceScatter`). If `AllReduce` did not move 2x the bytes of `ReduceScatter` or outer splitting failed to eliminate traffic, these rules would be falsified.
