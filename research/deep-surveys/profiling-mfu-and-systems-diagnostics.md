# Full-Step Useful Math Share Exposes Proxy Traps That Raw Hardware Utilization Hides

- **Pinned Course Sources:**
  - `raw-material/extracted/10-profiling.txt` (*Part 9: Profiling*, SHA-256 `0fa79f40a884...`).
  - `raw-material/extracted/12-conclusion.txt` (*Part 11: Conclusions*, SHA-256 `02d30e1dd19c...`).
- **Dominant Fundamental Limit:** `incentive_or_proxy_gap` (optimizing inflated hardware utilization or tiny local microbenchmarks instead of full-step useful math utilization against the roofline bound).
- **Review Gate:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

---

**Why can a training change make chip hardware utilization go up while actual training throughput in items per second goes down?**

Because raw Hardware FLOPs Utilization (HFU) rewards every operation the silicon executes—including redundant activation recomputation and padded dummy work—whereas Useful Model-Math Share counts only the forward-and-backward math that advances the model (`10-profiling.txt`, `12-conclusion.txt`).

## 1. First-Principles Mechanism (Course Synthesis)

1. **Useful Model-Math Share vs. Hardware FLOPs Utilization (HFU):**
   - **useful math share** = `(useful model math per step, e.g., 6ND) / (measured_step_time * peak_cluster_FLOPs_per_sec)`.
   - **HFU** counts *all* math executed by the silicon, **including activation recomputation** and padded dummy entries.
   - Because full activation checkpointing adds ~33% extra recompute math (`8ND` vs `6ND`), **HFU can climb while true useful math share (useful items/sec per chip) drops**. Optimizing HFU is a classic proxy trap.
2. **Reading Trace Timelines (`10-profiling.txt`):**
   A real cluster trace immediately exposes four concrete waste patterns:
   - **Input-pipeline starvation** (accelerator sits idle waiting for CPU data loading),
   - **Un-overlapped collectives** (huge `AllGather` / `AllReduce` blocks serializing math),
   - **Unfused elementwise chains / memory fragmentation** (hundreds of tiny memory-bound routines), and
   - **Padding / load-imbalance stragglers** (all chips waiting on the slowest slice or expert).
3. **Amdahl's Law & Bottleneck-First Discipline (`12-conclusion.txt`):**
   Always compute the analytical lower bound $T_{\text{roof}}$ first, capture a real trace, and attack the single largest gap between $T_{\text{measured}}$ and $T_{\text{roof}}$. Speeding up a routine taking 3% of step time by 10x saves only 2.7% total time, whereas hiding a 35% exposed collective saves 35%.

## 2. Three-Lens Triangulation

- **Academia Signal:** Analytical roofline bounds paired with Amdahl's Law separate irreducible hardware limits from fixable software waste before any code is rewritten.
- **Industrial Lab Signal:** Frontier pretraining teams enforce strict useful math share dashboards (targeting 40–60%+ on dense models) and automated trace regression checks on every compiler or model change.
- **Industry Production Reality:** Without trace-level profiling, engineering teams routinely burn weeks hand-tuning a 3% normalization routine while a 30% dataloader stall, Python host sync, or un-overlapped collective sits untouched in the trace.
- **Gap Diagnosis:** HFU and isolated microbenchmarks reward local busyness rather than useful full-step items per second; only full-step useful math share anchored to a trace and roofline bound aligns engineering effort with real cluster output.

## 3. Observable Disproof Test

Compare two optimization plans on a profiled 100 ms step (verified in `labs/lab08_profiling_useful math share_vs_hfu.py`: 50% matrix math, 35% exposed collective, 10% dataloader stall, 5% norm routine): Plan A speeds up the 5 ms norm routine 5x and adds unnecessary recomputation, inflating HFU to `59.2%` while dropping true useful math share from `50.0%` to `44.4%`. Plan B hides 80% of the exposed collective and prefetches the dataloader, cutting step time to `62.0 ms` and lifting true useful math share to `80.6%` (`1.61x` speedup). If Plan A beat Plan B in full-step useful math share, this bottleneck-first explanation would be falsified.
