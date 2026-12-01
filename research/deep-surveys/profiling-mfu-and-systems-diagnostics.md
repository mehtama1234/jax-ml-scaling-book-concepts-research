# Profiling, Model FLOPs Utilization (MFU) & Bottleneck-First Performance Debugging

- **Pinned Course Sources:**
  - `raw-material/extracted/10-profiling.txt` (*Part 9: Profiling*, SHA-256 `0fa79f40a884...`).
  - `raw-material/extracted/12-conclusion.txt` (*Part 11: Conclusions*, SHA-256 `02d30e1dd19c...`).
- **Dominant Fundamental Limit:** `incentive_or_proxy_gap` (optimizing inflated HFU or tiny local microbenchmarks instead of end-to-end MFU against the analytical roofline bound).

---

## 1. First-Principles Mechanism (Course Synthesis)

The Scaling Book's closing discipline (`10-profiling.txt`, `12-conclusion.txt`) is **bottleneck-first debugging**: never guess where time goes—measure against the first-principles roofline bound:

1. **Model FLOPs Utilization (MFU) vs. Hardware FLOPs Utilization (HFU):**
   - **MFU** = `(useful model FLOPs per step, e.g., 6ND) / (measured_step_time * peak_cluster_FLOPs_per_sec)`.
   - **HFU** counts *all* FLOPs executed by the silicon, **including activation recomputation (remat)** and padded dummy tokens.
   - Because full activation checkpointing adds ~33% extra recompute FLOPs (`8ND` vs `6ND`), **HFU can climb while true MFU (useful tokens/sec per chip) drops!** Optimizing HFU is a classic proxy trap.
2. **Reading XProf / Trace Timelines (`10-profiling.txt`):**
   A real cluster trace immediately exposes four concrete waste patterns:
   - **Input-pipeline starvation** (accelerator sits completely idle waiting for CPU data loading),
   - **Un-overlapped collectives** (huge `AllGather` / `AllReduce` blocks serializing compute),
   - **Unfused elementwise chains / memory fragmentation** (hundreds of tiny HBM-bound kernels), and
   - **Padding / load-imbalance stragglers** (all chips waiting on the slowest shard or MoE expert).
3. **Amdahl's Law & Bottleneck-First Discipline (`12-conclusion.txt`):**
   Always compute the analytical lower bound $T_{\text{roof}}$ first, capture a real trace, and attack the single largest gap between $T_{\text{measured}}$ and $T_{\text{roof}}$. Speeding up a kernel that takes 3% of step time by 10x saves only 2.7% total time, whereas hiding a 35% exposed collective saves 35%.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Analytical roofline bounds paired with Amdahl's Law separate irreducible hardware limits from fixable software waste before any code is rewritten.
- **Industrial Lab Signal:** Frontier pretraining teams enforce strict MFU dashboards (targeting 40–60%+ on dense models) and automated XProf/Nsight trace regression checks on every compiler or model change.
- **Industry Production Reality:** Without trace-level profiling, engineering teams routinely burn weeks hand-tuning a 3% attention or norm kernel while a 30% dataloader stall, Python host sync, or un-overlapped collective sits untouched in the trace.
- **Gap Diagnosis:** HFU and isolated kernel microbenchmarks reward local busyness rather than useful end-to-end tokens/second; only end-to-end MFU anchored to a trace and roofline bound aligns engineering effort with real cluster output.

---

## 3. Observable Disproof Test

Compare two optimization plans on a profiled step (50% matmul, 35% exposed collective, 10% dataloader stall, 5% norm kernel): Plan A speeds up the norm kernel 5x (and adds remat that raises HFU while keeping useful tokens flat); Plan B hides 80% of the exposed collective and prefetches the dataloader. If Plan A delivered higher end-to-end MFU or throughput than Plan B, the bottleneck-first MFU explanation would be falsified.
