# Matching Collective Frequency to Physical Link Bandwidth Prevents Cluster Stalls

- **Pinned Course Sources:**
  - `raw-material/extracted/03-tpus.txt` (*Part 2: All About TPUs*, SHA-256 `8698685b66ea...`).
  - `raw-material/extracted/13-gpus.txt` (*Part 12: How to Think About GPUs*, SHA-256 `4e5934fa0678...`).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2304-01433-tpu-v4.txt` (*TPU v4: An Optically Reconfigurable Supercomputer for ML*, Jouppi et al., 2023; SHA-256 `9f4d5ad63c0a...`).
  - `raw-material/frontier-sources/arxiv-2606-15870-tpu-v2-to-ironwood.txt` (*Google's Training Supercomputers from TPU v2 to Ironwood*, IEEE Micro 2026; SHA-256 `50f690670dbd...`).
  - `raw-material/frontier-sources/arxiv-2603-05451-flashattention4.txt` (*Asymmetric Hardware Scaling for Tiled Attention*, 2026; SHA-256 `5aa47b4061a7...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (network link layout, cross-section bandwidth, and uneven scaling between matrix math and memory or special math units).
- **Review Gate:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

---

**Why does the exact same distributed model run smoothly on eight local chips yet stall when spread across separate server boxes?**

Because physical wires do not have uniform speed: moving data inside a single tightly wired domain can be nearly ten times faster than crossing a cluster-wide network switch. Both TPUs (`03-tpus.txt`) and GPUs (`13-gpus.txt`) pair massive matrix-multiply engines with a steep memory-and-network hierarchy, and ignoring that physical boundary turns math time into waiting time.

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

1. **Inside the Chip — Systolic Arrays vs. Streaming Multiprocessors:**
   - **TPUs** center on large systolic-array matrix-multiply units (e.g., $128 \times 128$), a vector unit, fast on-chip scratchpad memory (VMEM), and high-bandwidth memory (main chip memory).
   - **GPUs** split compute across many streaming multiprocessors with matrix units, per-block shared scratchpad memory, an L2 cache, and main chip memory.
   - **Uneven Hardware Scaling (`arXiv:2603.05451`):** On Blackwell B200 GPUs, matrix throughput doubled while shared-memory bandwidth and exponential math units grew more slowly—forcing redesigned asynchronous pipelines and software-emulated exponentials to reach **1613 TFLOPs/s (71% 16-bit utilization)**.
2. **Across Chips — 3D Torus + Optical Switches vs. NVLink + Fat-Tree:**
   - **TPU Pods (`03-tpus.txt`, `arXiv:2304.01433`, `arXiv:2606.15870`):** Chips wire directly to nearest neighbors in a 2D or 3D torus over high-speed inter-chip links. In **TPU v4**, optical circuit switches dynamically rewire 4,096-chip 3D torus slices at **under 5% of system cost and under 3% of power**, delivering 2.1x higher speed and 2.7x higher speed per watt than TPU v3, while SparseCores speed up embedding workloads 5x–7x using 5% of chip area and power.
   - **GPU Clusters (`13-gpus.txt`):** Inside a node (8 GPUs, or 72 GPUs in rack-scale NVL72), NVLink and NVSwitch provide fast all-to-all bandwidth; across nodes, InfiniBand or RoCE switches offer far less bandwidth per chip, creating a sharp cliff at node boundaries.

## 2. Three-Lens Triangulation

- **Academia Signal:** Network shape sets hard communication bounds: a $k$-dimensional torus provides nearest-neighbor cross-section bandwidth scaling as $N^{(k-1)/k}$, whereas hierarchical GPU clusters show a sharp 10x+ bandwidth drop between intra-node and inter-node wires.
- **Industrial Lab Signal:** `arXiv:2304.01433` and `arXiv:2606.15870` trace five generations of TPU supercomputers (v2 to Ironwood) where optical rewiring, fault isolation, and power density co-evolve with parallelism, while `arXiv:2603.05451` shows GPU routines adapting to uneven silicon scaling.
- **Industry Production Reality:** Running high-frequency width-split collectives across slow inter-node links instead of local NVLink or TPU inter-chip wires collapses cluster utilization; production teams must place high-frequency collectives on local links and low-frequency collectives on scale-out links.
- **Gap Diagnosis:** High-level array code looks identical on any cluster, yet ignoring the physical wire hierarchy turns a clean parallelism plan into a network-stalled run.

## 3. Observable Disproof Test

Compare an 8-way width-split `AllReduce` mapped onto (a) 450 GB/s intra-node NVLink or local TPU links versus (b) 50 GB/s inter-node scale-out links at fixed model sizes (verified in `labs/lab02_topology_mapping.py`, where communication jumps 9.0x from `0.261 ms` to `2.349 ms` and useful math share drops from `65.1%` to `17.2%`). If moving the collective across the slower tier did not inflate communication time proportionally, the link-hierarchy explanation would be falsified.
