---
course: jax-ml-scaling-book-concepts-research
fundamental_limit: waiting_or_movement
review_status: draft_awaiting_meaning_review
claims_allowed: false
---

# Distributed Array Scaling & Sharding From First Principles

> Scaling large array programs across chip meshes works cleanly when you declare how arrays are split across hardware axes and let the compiler hide cross-chip transfers behind local math.

## Clean Sharding Rules Keep Multi-Chip Meshes Running Near Full Speed
<!-- section:core -->
*Splitting giant weight tables across rows, columns, and data batches cleanly avoids hidden communication bottlenecks across hundreds of chips.*

**The Question:** How can one simple array program run cleanly on a single laptop chip or across a thousand-chip mesh without rewriting every loop by hand?

When a model outgrows one chip, every large table of numbers must be sliced across a grid of chips. If two tables entering the same matrix multiply are sliced along mismatched axes, the hardware must pause and shuffle huge blocks across cables before doing any math. Declaring explicit sharding layouts along hardware mesh axes lets the compiler pick the fewest possible collective transfers and overlap them directly with local computation.

## Five Whys: From Tangled Multi-Chip Code Down to Mesh Sharding Physics
<!-- section:whys -->
*Five steps from hand-wired parallel code down to declarative sharding rules.*

1. **Why does naive parallel code spend more time shuffling arrays than doing useful math?**
   Mismatched slices force chips to gather full copies of huge tables over slow inter-chip cables before every multiplication.
2. **Why does splitting weights along matching row and column axes cut communication sharply?**
   Matching slices let each chip multiply its own local block independently and only exchange a compact partial sum at the end.
3. **Why does pure compiler fusion help so much on large array pipelines?**
   Combining chains of small element-wise steps into one compiled pass keeps intermediate arrays in fast on-chip memory instead of writing them back to main memory.
4. **Why must batch size scale alongside chip count as clusters grow?**
   If per-chip local blocks shrink too small, communication overhead outweighs local math and utilization drops sharply.
5. **What hard limit sits at the bottom?**
   Cross-chip wire bandwidth is far slower than local chip math; high cluster utilization requires matching array slices directly to the physical chip mesh.

## Where Declarative Sharding Works — and Where It Stops
<!-- section:boundary -->
*The exact boundary between automatic compiler sharding and manual hardware tuning.*

- **What Works Today:** Explicit mesh-axis sharding, whole-program compiler fusion, overlapped all-gather and reduce-scatter passes, and roofline step-time checks.
- **Physical Reality:** If a matrix multiply's input slices align with the chip grid, only one compact reduction crosses the links; if misaligned, the entire matrix crosses the links first.
- **Where This Rule Stops:** Highly irregular, dynamic control flow or unevenly sized sparse workloads break static whole-program compilation and require custom dynamic scheduling.
- **What Would Prove This Wrong:** If randomly sharding arrays across a chip mesh ran just as fast as mesh-aligned sharding, communication topology would not matter.

*Draft under human review.*
