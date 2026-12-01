# Why can a model verify five guessed words in almost the same time it takes to write one?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** guess, check, shelf, spare, burst

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does checking five drafted words in parallel cost nearly the same step time as generating one word during low-batch serving?

Writing one word at a time drags the entire model off the memory shelf while leaving almost all math cores spare. Because hauling the model dominates step time, you can run a small burst of five guessed words through one check pass for almost free. Speculative guessing speeds up replies dramatically, unless huge user batches have already filled the spare math cores.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Speculative decoding (e.g., EAGLE-3, arXiv:2503.01840) pairs a tiny draft head with parallel target verification, while disaggregated serving (DistServe, arXiv:2401.09670) separates compute-bound prefill from bandwidth-bound decode.
2. **Why it helps:** During low-batch decode, arithmetic intensity sits far below the ~240-token ridge point, so verifying K drafted tokens in one pass reuses the exact same HBM weight read with spare tensor-core cycles—cutting ms per accepted token up to 6.5x in EAGLE-3—while disaggregation stops prefill bursts from stalling decode steps.
3. **Why that matters:** It breaks the serial memory-bandwidth wall of autoregressive decoding without changing the target model's exact output distribution.
4. **Simple picture:** A librarian who takes ten minutes to wheel a giant encyclopedia cart out of storage whether you look up one word or five words at once: guessing five likely words ahead of time and checking them all on one trip cuts five trips down to one.
5. **What would disprove it:** Compute step time and ms per accepted token for a 70B BF16 model at batch=1 comparing 1-token autoregressive decode versus 5-token parallel verification (average 3.5 accepted tokens) on 3.35 TB/s HBM; if verifying 5 tokens did not stay memory-bandwidth-bound and cut ms/token by >3x, this explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Driving to a hardware store twenty minutes away to buy one screw at a time versus bringing a five-item guess list and returning the one wrong screw—the drive time is identical either way.
- **Where the analogy breaks:** Hardware-store returns take human time, whereas speculative verification rejects mismatched tokens mathematically in the exact same forward pass and guarantees bit-for-bit identical sampling probabilities to the target model.
- **Boundary / counterexample:** When serving batch size is already near or above the hardware ridge point (or when draft acceptance rate is near zero on high-entropy tasks), verifying K tokens competes for compute and slows throughput.
- **Transfer puzzle:** A customs inspector must spend 10 minutes opening a sealed shipping container whether inspecting 1 crate or 6 crates inside; a clerk pre-fills paperwork for 6 likely crates before the door opens. *Why does pre-filling 6 forms cut average inspection time per crate, and when would pre-filling 60 forms backfire?*
  - *Strong answer:* Connects the fixed 10-minute opening cost to HBM weight-read latency, explains how 6 parallel checks amortize it, and notes that 60 crates pushes inspection time past opening time (crossing the compute ridge point).
  - *Common misconception:* Claims inspecting 6 crates always takes 6 times longer than inspecting 1 crate.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Speculative Decoding (EAGLE-3)** (proposing cheap token guesses and running one parallel target check using spare math), **Exact Rejection Sampling Verification** (accepting matching guessed tokens so final answers keep the target model's exact distribution), **Throughput-Latency Pareto Frontier (TTFT / TPOT)** (the best trade-off between fast per-user replies and high total users per chip), **Weight-Sharded Decode & Quantization** (splitting or shrinking model weights so shelf reads finish faster per token)
- **Source:** `research/deep-surveys/llm-inference-prefill-decode-and-latency.md` (SHA-256: `5c75357d8686b195…`)
- **What proof does not establish:** EAGLE-3's up to 6.5x latency speedup (arXiv:2503.01840) shrinks at large batch sizes (1.38x at batch 64 in SGLang) as the workload approaches the compute-bound roofline.
