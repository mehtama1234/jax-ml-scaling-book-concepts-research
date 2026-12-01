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
