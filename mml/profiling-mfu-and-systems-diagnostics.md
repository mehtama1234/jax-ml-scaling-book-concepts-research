# Why can a chip look busier on hardware counters while producing fewer useful words per second?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** counter, rework, timeline, gap, bottleneck

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does optimizing raw hardware busyness or speeding up tiny kernels often leave real training speed flat unless you measure useful work against the hardware speed limit?

A raw hardware counter counts wasted rework like recomputing discarded activations and padding, so a chip can look busier while shipping fewer useful words. Reading a real execution timeline against the theoretical speed limit exposes the biggest gap—often an idle data stall or exposed network wait. Fixing the single largest bottleneck beats polishing tiny kernels, unless every big gap is already gone.

## 5-Rung Why-Ladder (Fundamental Limit: `incentive_or_proxy_gap`)
1. **What changed:** Bottleneck-first profiling measures Model FLOPs Utilization (MFU = useful 6ND FLOPs / peak step FLOPs) against analytical roofline bounds and XProf/Nsight traces instead of raw Hardware FLOPs Utilization (HFU).
2. **Why it helps:** Separating useful model FLOPs (MFU) from total silicon FLOPs (HFU) exposes hidden activation-recomputation and padding overhead, while trace timelines pinpoint the largest wall-clock stall (input starvation, exposed collectives, or host syncs) under Amdahl's Law.
3. **Why that matters:** It closes the incentive/proxy gap where engineers optimize local microbenchmarks or HFU while leaving 30-50% end-to-end cluster waste untouched.
4. **Simple picture:** A delivery driver who drives twice as many miles going in circles looks busier on the odometer (HFU) while delivering fewer packages per hour (MFU); checking the GPS timeline immediately shows the real traffic bottleneck.
5. **What would disprove it:** Compare two plans on a profiled step (50% matmul, 35% exposed collective, 10% dataloader stall, 5% norm kernel): Plan A speeds up the norm kernel 5x and adds remat raising HFU; Plan B overlaps 80% of the collective and prefetches data; if Plan A yielded higher end-to-end MFU than Plan B, this explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A hospital ER measuring 'doctor steps walked per shift' (HFU) instead of 'patients treated per hour' (MFU), missing that doctors walk extra miles because lab printers are broken down the hall.
- **Where the analogy breaks:** In ML systems, activation recomputation (remat) is sometimes intentionally worth paying—raising HFU while enabling a larger batch size that ultimately increases end-to-end MFU.
- **Boundary / counterexample:** When MFU is already near the roofline limit (~55-65% on dense LLMs after accounting for real-world clock throttling and software overhead), further kernel tuning yields diminishing returns compared to architectural or precision changes.
- **Transfer puzzle:** A web API takes 500 ms per request: 350 ms waiting on an unindexed database query, 100 ms on network serialization, and 50 ms on JSON parsing; a team spends a month making JSON parsing 10x faster. *How much total latency did the month of work save, and what profiling rule was violated?*
  - *Strong answer:* Calculates only 45 ms saved (9% of 500 ms) via Amdahl's Law and explains that bottleneck-first profiling requires attacking the 350 ms database wait first.
  - *Common misconception:* Claims a 10x speedup on any component makes the whole service much faster.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Model FLOPs Utilization (MFU)** (ratio of useful forward-backward model FLOPs (6ND) to peak cluster capacity), **Hardware FLOPs Utilization (HFU)** (raw silicon counter that includes activation rework and padded tokens), **XProf / Nsight Trace Timeline** (millisecond-level visual timeline exposing idle gaps, input stalls, and exposed collectives), **Amdahl's Law Bottleneck Budgeting** (measuring how much total step time each bar owns before choosing what to optimize)
- **Source:** `research/deep-surveys/profiling-mfu-and-systems-diagnostics.md` (SHA-256: `3aaaa420d0dc8a05…`)
- **What proof does not establish:** High MFU guarantees hardware efficiency on a chosen architecture, but does not prove the model architecture or training data mixture achieves the best downstream loss per dollar.
