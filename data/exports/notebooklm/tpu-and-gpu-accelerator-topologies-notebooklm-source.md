# jax-ml-scaling-book-concepts-research — Why does splitting a model across the wrong network cable slow a supercomputer down fivefold?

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

---

# Why does splitting a model across the wrong network cable slow a supercomputer down fivefold?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** lanes, bridge, neighborhood, switch, traffic

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does mapping high-frequency model splits across slow inter-node cables instead of fast local links waste most of a cluster's math power?

Inside a local neighborhood of chips, wide private lanes move huge traffic almost instantly, while crossing to another rack squeezes through a narrow bridge. Splitting a layer's tightest work across that narrow bridge stalls every chip waiting on replies. Keeping frequent chatter inside the fast neighborhood and saving bridges for rare updates keeps the cluster busy, unless optical switches widen the paths.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** TPU pods wire chips in 2D/3D toruses with Optical Circuit Switches (OCSes), while GPU clusters pair fast intra-node NVLink domains with slower inter-node InfiniBand/RoCE fat-trees.
2. **Why it helps:** Aligning high-frequency collectives (tensor parallelism) to fast local ICI/NVLink lanes and lower-frequency collectives (data/pipeline parallelism) to scale-out bridges matches each communication volume to the physical link tier that can sustain it without stalling compute.
3. **Why that matters:** It removes cross-rack link saturation and respects asymmetric hardware scaling (e.g. Blackwell B200 tensor cores outpacing memory/non-matmul units in arXiv:2603.05451, and TPU v4 OCS pods scaling to 4,096 chips at <5% cost in arXiv:2304.01433).
4. **Simple picture:** Two chefs sharing a cutting board on the same counter versus texting a chef across town every time they chop one onion: frequent back-and-forth only works across short, wide paths.
5. **What would disprove it:** Compare an 8-way Tensor Parallel AllReduce mapped onto 450 GB/s intra-node NVLink/ICI versus 50 GB/s inter-node scale-out links at fixed model width; if moving TP onto the slower bridge did not inflate collective time ~9x and collapse MFU, the topology-hierarchy explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A factory floor where closely collaborating assembly stations sit on one high-speed conveyor belt, while finished pallets move between buildings on slower trucks.
- **Where the analogy breaks:** Unlike fixed factory walls, TPU v4 Optical Circuit Switches dynamically rewire 3D torus slices around failed cubes and match pod aspect ratios to specific job shapes.
- **Boundary / counterexample:** If a workload is small enough to fit inside a single fast neighborhood (e.g., 8 GPUs or one 64-chip TPU cube), inter-node bridge bandwidth never triggers.
- **Transfer puzzle:** A distributed database replicates write-heavy transaction logs across two continents over a 1 Gbps link while keeping read-only nightly backups on a 100 Gbps local fiber. *Why does write latency spike dramatically, and how should the two traffic types be swapped across the links?*
  - *Strong answer:* Identifies mismatch between high-frequency synchronous traffic and the slow link; prescribes placing synchronous logs on the fast local fiber and infrequent bulk backups on the slower wide-area link.
  - *Common misconception:* Claims total bytes per day are all that matter regardless of synchronous per-step waiting.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **TPU 3D Torus ICI & Optical Circuit Switches (OCS)** (direct neighborhood lanes between TPU chips plus reconfigurable optical switches connecting 64-chip cubes), **GPU NVLink / NVSwitch vs. InfiniBand Fat-Tree** (wide local lanes inside a GPU node versus narrower cross-node network bridges), **Asymmetric Hardware Scaling** (matrix math units doubling faster than memory bandwidth or special-function units across chip generations), **Bisection Bandwidth** (total traffic capacity across the narrowest cut dividing a cluster in half)
- **Source:** `research/deep-surveys/tpu-and-gpu-accelerator-topologies.md` (SHA-256: `09563fe2581c639a…`)
- **What proof does not establish:** TPU v4's 2.1x speedup over v3 and OCS <5% cost (arXiv:2304.01433) or Blackwell FA-4's 1613 TFLOPs/s (arXiv:2603.05451) measure well-mapped workloads and do not protect poorly sharded user code.
