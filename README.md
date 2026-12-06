# How to Scale Your Model (`jax-ml.github.io/scaling-book/`) — Signal-Desk First-Principles Research Repository

First-principles Signal-Desk research repository for Google DeepMind's **How to Scale Your Model: A Systems View of LLMs on TPUs (and GPUs)** (`https://jax-ml.github.io/scaling-book/`), uniting all 13 SHA-256 pinned book chapters with 8 pinned 2023–2026 frontier systems papers.

## Contents

- **Pinned Course Sources (`raw-material/`):**
  - All 13 book chapters extracted & SHA-256 pinned (`raw-material/extracted/index.json`): Parts 0–12 (Introduction, Rooflines, TPUs, Sharded Matmuls, Transformers, Training, Training LLaMA, Inference, Serving LLaMA, Profiling, JAX, Conclusions, GPUs).
  - 8 pinned external frontier primary sources (`raw-material/frontier-sources/manifest.json`): TPU v4 (`2304.01433`), TPU v2→Ironwood (`2606.15870`), FlashAttention-4 (`2603.05451`), Flexible Context Parallelism (`2602.21788`), EAGLE-3 (`2503.01840`), DistServe (`2401.09670`), DeepSeek-V3 (`2412.19437`), and AsyncHZP (`2510.20111`).
- **Unified 3-Lens Survey (`analysis/survey/`):**
  - `taxonomy.json` & `syllabus-and-resources-survey.md` (`Academia · Industrial Lab · Industry · Gap Diagnosis`).
- **8 Deep Surveys (`research/deep-surveys/`), 8 Validated 5-Rung Why-Ladder + MML Briefs (`mml/`), & 8 Zero-GPU Labs (`labs/`):**
  1. `rooflines-and-arithmetic-intensity` (`waiting_or_movement`) — `lab01_roofline_knee.py`
  2. `tpu-and-gpu-accelerator-topologies` (`waiting_or_movement`) — `lab02_topology_mapping.py`
  3. `sharded-matmuls-and-collectives` (`waiting_or_movement`) — `lab03_sharded_matmul_collectives.py`
  4. `transformer-flops-memory-and-kv-math` (`boundary_constraint`) — `lab04_transformer_hbm_budget.py`
  5. `parallel-training-dp-fsdp-tp-pp` (`waiting_or_movement`) — `lab05_parallelism_4d.py`
  6. `llm-inference-prefill-decode-and-latency` (`waiting_or_movement`) — `lab06_speculative_decode_roofline.py`
  7. `jax-sharding-jit-and-compiler-overlap` (`feedback_or_delay`) — `lab07_jax_async_fusion.py`
  8. `profiling-mfu-and-systems-diagnostics` (`incentive_or_proxy_gap`) — `lab08_profiling_mfu_vs_hfu.py`
- **NotebookLM Podcast Kits & Active Learning Workbench:**
  - `data/exports/notebooklm/` (24 kit files + `INDEX.md`, synced as native Google Docs to `Signal-Desk-NotebookLM/jax-ml-scaling-book-concepts-research/`).
  - `site/learn.html` (standalone interactive Active Learning Workbench).

## Verification

```bash
python3 labs/run_all_labs.py
```

## Website

`site/index.html` is the course's start page, built from the signal-desk-ui kit: one page for each unit, a sources page
with every number, its source and where in it, and the kit's own CSS, one script and fonts in `site/sd-kit/`. It makes
no network request.

To rebuild it, with a signal-desk-ui checkout beside this one (run `npm ci` there once):

```bash
scripts/build_site_from_kit.sh ../signal-desk-ui
```

Open `site/index.html` in a browser; the folder also works from any static host. `site/site.json` records the kit
commit and the export date.
