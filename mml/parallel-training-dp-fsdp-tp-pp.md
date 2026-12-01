# Why does scaling to thousands of chips force mixing four splitting styles instead of relying on one?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** copies, chatter, bubbles, batch, layers

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does every single way of splitting a huge model hit a hard wall well before a thousand chips unless you combine them across link speeds?

Keeping full model copies on every chip runs out of memory, while splitting one layer across too many chips floods the network with chatter. Passing layers down a line cuts network traffic yet creates idle bubbles whenever the batch is small. Mixing all four styles matches each split to the network that can carry it, unless the model fits on one node.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** 4D parallelism combines FSDP (weight/state sharding), Tensor Parallelism (intra-node layer splitting), Pipeline Parallelism (inter-node stage splitting), and Flexible Context Parallelism (long-sequence ring splitting).
2. **Why it helps:** FSDP stays compute-bound above a critical tokens-per-chip threshold, TP stays compute-bound up to ~8-16 fast local links, PP keeps cross-node traffic tiny when microbatch count exceeds stages, and dynamic Ring-CP balances skewed sequence lengths (1.47x-2.24x in arXiv:2602.21788).
3. **Why that matters:** It navigates orthogonal HBM capacity, link bandwidth, and pipeline-bubble cliffs so 70B-600B+ training runs sustain high utilization across thousands of chips.
4. **Simple picture:** Building a skyscraper with four coordinated crews: local teams share one floor's crane (TP), separate towers duplicate crews (DP/FSDP), and elevator schedules feed floors without leaving upper crews waiting in idle bubbles (PP).
5. **What would disprove it:** Compare per-step compute versus exposed communication and bubble time on a 64-chip cluster for pure 64-way TP, 8-way PP with 8 microbatches, and hybrid 8-way TP x 8-way FSDP; if hybrid TP x FSDP did not beat both pure TP link saturation and small-microbatch PP bubbles, this explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A large catering kitchen that assigns two chefs per prep station (TP), runs four identical prep lines in parallel (FSDP), and passes trays down a baking line (PP) so no single hallway jams.
- **Where the analogy breaks:** Kitchen lines run independent orders, whereas distributed SGD requires synchronous gradient reduction across all replicas at the end of every optimization step.
- **Boundary / counterexample:** Once global batch size hits the statistical critical batch size (where larger batches hurt sample efficiency), adding more Data/FSDP replicas stops helping and model/context parallelism must take over.
- **Transfer puzzle:** A logistics company tries to speed up parcel sorting by putting 64 workers around a single narrow table (everyone bumping elbows) instead of splitting into 8 tables of 8 workers connected by conveyor belts. *Which parallelism failure does the 64-worker single table mirror, and how does the 8x8 layout restore throughput?*
  - *Strong answer:* Maps the 64-worker table to over-scaled Tensor Parallelism (communication/chatter saturation) and explains how 8 local tables x 8 parallel lines mirrors hybrid TP x FSDP.
  - *Common misconception:* Claims doubling workers on one shared resource always doubles output.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **FSDP / ZeRO-3 (Fully-Sharded Data Parallelism)** (sharding weights and optimizer copies across chips and gathering each layer just in time), **Megatron Tensor Parallelism (TP)** (splitting each layer's width across fast local chips at the cost of per-layer chatter), **Pipeline Parallelism (PP) & Bubble Fraction** (passing layers down a line of nodes with idle startup/flush bubbles of (P-1)/(M+P-1)), **Flexible Context Parallelism (Ring-CP)** (splitting long sequences around a ring and adapting group sizes to skewed document lengths)
- **Source:** `research/deep-surveys/parallel-training-dp-fsdp-tp-pp.md` (SHA-256: `35f7c11ba7c0e7ea…`)
- **What proof does not establish:** FCP's 1.47x-2.24x speedup (arXiv:2602.21788) applies to skewed long-context batches and collapses toward 1.0x when all sequences have uniform short length.
