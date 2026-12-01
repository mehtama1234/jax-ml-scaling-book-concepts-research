# Why does training a model need eight times more memory than storing its weights alone?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** blueprint, ledger, scratchpad, recompute, ceiling

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does a 70-billion-parameter model that weighs 140 gigabytes on disk crash with out-of-memory errors even across multiple 80-gigabyte chips during training?

Storing a model's weights is just holding the final blueprint, while training also keeps high-precision master copies, gradient notes, and a two-part optimizer ledger plus a huge scratchpad of intermediate layer results. Those extra records push memory past the chip ceiling by eight to fifteen times. Dropping parts of the scratchpad to recompute later trades extra math for fitting inside memory, unless you shard across more chips.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Mixed-precision AdamW accounting tracks 16-18 bytes/parameter plus O(batch * seq * layers * d_model) activations, mitigated by activation checkpointing (remat), FSDP sharding, and MLA/MoE compression.
2. **Why it helps:** Accounting for FP32 master weights (4B), BF16 weights (2B), gradients (2-4B), two FP32 Adam moments (8B), and saved activations reveals exact HBM ceilings before launch, while activation checkpointing cuts scratchpad memory 5-10x for ~33% extra FLOPs.
3. **Why that matters:** It prevents out-of-memory crashes and reveals why large-scale training and long-context serving require sharding, rematerialization, or compressed KV states (like DeepSeek-V3's MLA + 671B/37B MoE in arXiv:2412.19437).
4. **Simple picture:** Renovating a house where the finished furniture fits in one room, yet the blueprints, backup lumber, receipts, and workbenches fill eight rooms unless you rent more space or clear workbenches between steps.
5. **What would disprove it:** Sum static mixed-precision AdamW state (16 bytes/param) plus forward activations for a 70B dense Transformer against an 80 GB chip HBM ceiling; if training state fit inside 80 GB without sharding or rematerialization, the capacity-boundary explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Editing a 10 GB feature film requires over 100 GB of scratch disk for raw takes, undo history, color-grade metadata, and render caches unless you purge and re-render intermediate clips.
- **Where the analogy breaks:** Video scratch disks can spill slowly to SSDs, whereas GPU/TPU HBM is a hard capacity cliff where exceeding available bytes crashes the training step immediately.
- **Boundary / counterexample:** When training with memory-light optimizers (e.g., SGD without momentum, 8-bit Adam, or sharded FP8 states) or small inference batches, the 8-9x static multiplier shrinks substantially.
- **Transfer puzzle:** A mobile app bundles a 1 GB photo library, yet applying batch filters crashes phones with 4 GB RAM because the app caches every intermediate undo layer in memory simultaneously. *Why does a 1 GB library overflow 4 GB RAM, and what compute-for-memory trade fixes the crash?*
  - *Strong answer:* Identifies intermediate scratchpad/undo layers as the hidden memory multiplier hitting the hard RAM ceiling, and prescribes checkpointing only key stages while recomputing intermediate filters on demand.
  - *Common misconception:* Assumes a 1 GB input can never require more than 1 GB of working memory.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **6ND Training FLOP Rule** (about 2N forward plus 4N backward math operations per parameter per training token), **Mixed-Precision AdamW State (16-18 B/param)** (the BF16 blueprint plus FP32 master weights, gradients, and two Adam ledger tables), **Activation Checkpointing (Rematerialization)** (dropping intermediate scratchpad tensors and recomputing them in backward to stay under the HBM ceiling), **Multi-head Latent Attention (MLA) & MoE** (compressing the serving KV scratchpad and activating only a small slice of weights per token)
- **Source:** `research/deep-surveys/transformer-flops-memory-and-kv-math.md` (SHA-256: `767e654ea0882abf…`)
- **What proof does not establish:** The 6ND rule omits quadratic attention FLOPs (4 L d_model per layer), which grow significant once sequence length L >> 6 d_model.
