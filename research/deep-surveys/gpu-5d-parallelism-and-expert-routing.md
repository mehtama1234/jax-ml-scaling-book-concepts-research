# 5D Parallelism on GPU Clusters: Combining DP, TP, PP, CP & MoE Expert Parallelism

- **Pinned Primary Source:**
  - `raw-material/extracted/14-hf-ultrascale-playbook.md` (*The Ultra-Scale Playbook: Training LLMs on GPU Clusters*, Hugging Face Nanotron team; SHA-256 `2587f13e48fb...`; sections: *Expert parallelism*, *5D parallelism in a nutshell*, *Finding the Best Training Configuration*).
- **Pinned Frontier Anchor:**
  - `raw-material/frontier-sources/arxiv-2412-19437-deepseek-v3.txt` (DeepSeek-V3 671B/37B MoE with auxiliary-loss-free load balancing).
- **Dominant Fundamental Limit:** `waiting_or_movement` (AllToAll token-dispatch traffic and straggler load imbalance across MoE experts on GPU clusters).

---

## 1. First-Principles Mechanism (Ultra-Scale Playbook Synthesis)

When scaling sparse Mixture-of-Experts (MoE) LLMs across hundreds or thousands of GPUs, the Ultra-Scale Playbook (`14-hf-ultrascale-playbook.md`) adds a fifth parallelism axis—**Expert Parallelism (EP)**—on top of DP/ZeRO, TP, PP, and CP:

1. **Why MoE Needs Expert Parallelism (`AllToAll` Routing):**
   An MoE layer replaces one dense MLP with $E$ smaller expert MLPs, activating only top-$k$ experts per token. Sharding whole experts across $N_{\text{EP}}$ GPUs avoids slicing small expert matrices too thinly (which would kill Tensor Core efficiency under TP), but requires two `AllToAll` collectives per MoE layer: one to dispatch tokens to their chosen expert's GPU, and one to combine outputs back.
2. **The Straggler / Capacity-Factor Hazard:**
   If a router sends 40% of tokens to one popular "hot" expert while other experts get 5%, every GPU in the synchronous step stalls waiting on the overloaded expert! Auxiliary load-balancing losses (or DeepSeek-V3's auxiliary-loss-free bias adjustment, `arXiv:2412.19437`) keep token load uniform across EP ranks.
3. **5D Mapping to GPU Interconnect Tiers:**
   - **TP & EP (small groups):** Inside fast intra-node NVLink/NVSwitch domains (8 GPUs, or NVL72 racks) where AllReduce and AllToAll stay fast.
   - **CP:** Across intra-node or fast RDMA rings for ultra-long contexts.
   - **PP & ZeRO-DP:** Across slower inter-node InfiniBand/RoCE fabric where point-to-point activations and overlapped gradient reductions tolerate lower bandwidth.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** 5D parallelism formalizes each axis by its memory savings (weights vs. activations) and collective primitive (`AllReduce`, `AllGather`, `ReduceScatter`, `P2P`, `AllToAll`).
- **Industrial Lab Signal:** Frontier MoE runs (e.g., DeepSeek-V3 `arXiv:2412.19437`) combine EP + PP + ZeRO-DP with dual-stream communication-compute overlap and auxiliary-loss-free balancing to avoid both dropped tokens and straggler stalls.
- **Industry Production Reality:** Skewed expert routing on real batches causes sudden `AllToAll` tail latency spikes and OOMs on hot expert GPUs unless load balancing and capacity bounds are enforced.
- **Gap Diagnosis:** Sparse MoE looks cheap in average FLOPs per token, yet real wall-clock step time is governed by the *most overloaded* expert GPU plus `AllToAll` transfer bandwidth.

---

## 3. Observable Disproof Test

Simulate an 8-GPU Expert Parallel MoE layer routing 8,192 tokens under (a) balanced routing (1,024 tokens/GPU) versus (b) skewed routing where one hot expert receives 3.5x average load (3,584 tokens). If synchronous step time scaled with average tokens/GPU instead of the hottest GPU's load + AllToAll dispatch time, the straggler-bottleneck explanation would be falsified.
