# TPU & GPU Microarchitecture, Torus/OCS Interconnects & NVLink Fabrics

- **Pinned Course Sources:**
  - `raw-material/extracted/03-tpus.txt` (*Part 2: All About TPUs*, SHA-256 `8698685b66ea...`).
  - `raw-material/extracted/13-gpus.txt` (*Part 12: How to Think About GPUs*, SHA-256 `4e5934fa0678...`).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2304-01433-tpu-v4.txt` (*TPU v4: An Optically Reconfigurable Supercomputer for ML*, Jouppi et al., 2023; SHA-256 `9f4d5ad63c0a...`).
  - `raw-material/frontier-sources/arxiv-2606-15870-tpu-v2-to-ironwood.txt` (*Google's Training Supercomputers from TPU v2 to Ironwood*, IEEE Micro 2026; SHA-256 `50f690670dbd...`).
  - `raw-material/frontier-sources/arxiv-2603-05451-flashattention4.txt` (*FlashAttention-4: Asymmetric Hardware Scaling*, 2026; SHA-256 `5aa47b4061a7...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (interconnect topology, bisection bandwidth, and asymmetric scaling between matrix math and memory/non-matmul units).

---

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

Both TPUs (`03-tpus.txt`) and GPUs (`13-gpus.txt`) pair massive matrix-multiply engines with a steep memory-and-network hierarchy, yet their multi-chip fabrics impose distinct scaling physics:

1. **Inside the Chip — Systolic MXUs vs. SMs & Tensor Cores:**
   - **TPUs** center on large systolic-array Matrix Multiply Units (MXUs, e.g., $128 \times 128$), a Vector Processing Unit (VPU), fast on-chip VMEM, and HBM.
   - **GPUs** organize compute into many Streaming Multiprocessors (SMs) with Tensor Cores, per-SM shared memory (SRAM), an L2 cache, and HBM.
   - **Asymmetric Scaling (`arXiv:2603.05451`):** On Blackwell B200 GPUs, Tensor Core throughput doubled while shared-memory bandwidth and exponential units scaled more slowly—requiring FlashAttention-4's redesigned async pipelines and software-emulated exponentials to hit **1613 TFLOPs/s (71% BF16 utilization)**.
2. **Across Chips — 3D Torus + OCS vs. NVLink + Fat-Tree:**
   - **TPU Pods (`03-tpus.txt`, `arXiv:2304.01433`, `arXiv:2606.15870`):** Chips connect directly to nearest neighbors in a 2D or 3D torus over high-speed Inter-Chip Interconnect (ICI). In **TPU v4**, **Optical Circuit Switches (OCSes)** dynamically reconfigure 4,096-chip 3D torus slices at **<5% of system cost and <3% of power**, delivering 2.1x higher performance and 2.7x higher performance/Watt than TPU v3, while SparseCores speed up embedding workloads 5x–7x using 5% of die area/power.
   - **GPU Clusters (`13-gpus.txt`):** Inside a node (8 GPUs, or 72 GPUs in NVL72 racks), NVLink/NVSwitch provides all-to-all high bandwidth; across nodes, InfiniBand/RoCE fat-trees have much lower bandwidth per chip, creating a sharp intra-node vs. inter-node cliff.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Network topology governs collective bounds: a $k$-dimensional torus offers scalable nearest-neighbor bisection bandwidth proportional to $N^{(k-1)/k}$, whereas a hierarchical NVLink + RDMA cluster exhibits a sharp 10x+ bandwidth cliff at node boundaries.
- **Industrial Lab Signal:** `arXiv:2304.01433` and `arXiv:2606.15870` trace five generations of TPU supercomputers (v2 → Ironwood) where optical reconfigurability, resilience, and power efficiency co-evolve with model parallelism, while `arXiv:2603.05451` shows GPU kernel design adapting to asymmetric silicon scaling.
- **Industry Production Reality:** Running Tensor Parallelism across slow inter-node Ethernet/InfiniBand links instead of fast ICI/NVLink collapses MFU; production fleets must map high-frequency collectives (TP) onto the fastest local links and lower-frequency collectives (DP/PP) onto scale-out links.
- **Gap Diagnosis:** Framework code looks hardware-agnostic, yet ignoring the physical link hierarchy (torus ICI vs. NVLink vs. DCN/InfiniBand) turns a theoretically fast parallelism plan into a communication-stalled cluster.

---

## 3. Observable Disproof Test

Compare an 8-way Tensor Parallel AllReduce mapped onto (a) intra-node NVLink / local TPU ICI (~450–900 GB/s) versus (b) inter-node scale-out links (~50 GB/s) at fixed model dimensions. If moving the high-frequency TP collective across the slower link tier did *not* inflate communication time proportionally and drop MFU sharply, the topology-hierarchy explanation would be falsified.
