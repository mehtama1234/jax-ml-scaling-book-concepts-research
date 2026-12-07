# jax-ml-scaling-book-concepts-research — Collection: raw-material

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 25

## Source: `raw-material/auto-ingested/https-huggingface-co-spaces-nanotron-ultrascale-playbook.txt`

SOURCE_URL: https://huggingface.co/spaces/nanotron/ultrascale-playbook

The Ultra-Scale Playbook - a Hugging Face Space by nanotron nanotron / ultrascale-playbook Like 4.17k Refreshing

## Source: `raw-material/auto-ingested/https-jax-ml-github-io-scaling-book.txt`

SOURCE_URL: https://jax-ml.github.io/scaling-book/

How To Scale Your Model How To Scale Your Model Toggle navigation Previous Part Next Part Sections Part 0. Introduction Part 1. Intro to Rooflines Part 2. All About TPUs Part 3. Sharded Matmuls Part 4. Transformers Part 5. Training Part 6. Training LLaMA Part 7. Inference Part 8. Serving LLaMA Part 9. Profiling Part 10. All About JAX Part 11. Conclusions Part 12. GPUs How to Scale Your Model A Systems View of LLMs on TPUs (Part 0: Intro | Part 1: Rooflines ) Training LLMs often feels like alchemy, but understanding and optimizing the performance of your models doesn't have to. This book aims to demystify the science of scaling language models: how TPUs (and GPUs) work and how they communicate with each other, how LLMs run on real hardware, and how to parallelize your models during training and inference so they run efficiently at massive scale. If you've ever wondered "how expensive should this LLM be to train" or "how much memory do I need to serve this model myself" or "what's an AllGather", we hope this will be useful to you. Authors Affiliation Jacob Austin Google DeepMind Sholto Douglas Roy Frostig Anselm Levskaya Charlie Chen Sharad Vikram Federico Lebron Peter Choy Vinay Ramasesh Albert Webson Reiner Pope * Published Feb. 4, 2025 Contents High-Level Outline Links to Sections Much of deep learning still boils down to a kind of black magic, but optimizing the performance of your models doesn’t have to — even at huge scale! Relatively simple principles apply everywhere — from dealing with a single accelerator to tens of thousands — and understanding them lets you do many useful things: Ballpark how close parts of your model are to their theoretical optimum. Make informed choices about different parallelism schemes at different scales (how you split the computation across multiple devices). Estimate the cost and time required to train and run large Transformer models. Design algorithms that take advantage of specific hardware affordances . Design hardware driven by an explicit understanding of what limits current algorithm performance. Expected background: We’re going to assume you have a basic understanding of LLMs and the Transformer architecture but not necessarily how they operate at scale. You should know the basics of LLM training and ideally have some basic familiarity with JAX. Some useful background reading might include this blog post on the Transformer architecture and the original Transformer paper . Also check out this list for more useful concurrent and future reading. Goals &amp; Feedback: By the end, you should feel comfortable estimating the best parallelism scheme for a Transformer model on a given hardware platform, and roughly how long training and inference should take. If you don’t, email us or leave a comment! We’d love to know how we could make this clearer. You might also enjoy reading the new Section 12 on NVIDIA GPUs! Why should you care? Three or four years ago, I don’t think most ML researchers would have needed to understand any of the content in this book. But today even “small” models run so close to hardware limits that doing novel research requires you to think about efficiency at scale. Historically, ML research has followed something of a tick-tock cycle between systems innovations and software improvements. Alex Krizhevsky had to write unholy CUDA code to make CNNs fast but within a couple of years, libraries like Theano and TensorFlow meant you didn't have to. Maybe that will happen here too and everything in this book will be abstracted away in a few years. But scaling laws have pushed our models perpetually to the very frontier of our hardware, and it seems likely that, for the foreseeable future, doing cutting-edge research will be inextricably tied to an understanding of how to efficiently scale models to large hardware topologies. A 20% win on benchmarks is irrelevant if it comes at a 20% cost to roofline efficiency. Promising model architectures routinely fail either because they can’t run efficiently at scale or because no one puts in the work to make them do so. The goal of “model scaling” is to be able to increase the number of chips used for training or inference while achieving a proportional, linear increase in throughput. This is known as “ strong scaling ”. Although adding additional chips (“parallelism”) usually decreases the computation time, it also comes at the cost of added communication between chips. When

## Source: `raw-material/extracted/01-roofline.txt`

# roofline
# Source URL: https://jax-ml.github.io/scaling-book/roofline
# Raw-HTML-SHA256: 88bc004f09007c5a0fcfbaf02ff8f6cfbc3b986927750eb647f0e4d8e2185515

All About Rooflines | How To Scale Your Model                                              How To Scale Your Model   Toggle navigation
Previous Part
Next Part
Sections   Part 0. Introduction Part 1. Intro to Rooflines Part 2. All About TPUs Part 3. Sharded Matmuls Part 4. Transformers Part 5. Training Part 6. Training LLaMA Part 7. Inference Part 8. Serving LLaMA Part 9. Profiling Part 10. All About JAX Part 11. Conclusions Part 12. GPUs
All About Rooflines
Part 1 of How To Scale Your Model (Part 0: Introduction | Part 2: TPUs)
When we run algorithms on hardware, we're bounded by three things: how fast our computer can do math (OPs/second), the bandwidth available for moving data around (bytes/second), and the total memory available to store data (bytes). These "roofline" constraints let us upper and lower bound the time of a given computation.
Authors
Affiliation
Jacob Austin
Google DeepMind
Sholto Douglas
Roy Frostig
Anselm Levskaya
Charlie Chen
Sharad Vikram
Federico Lebron
Peter Choy
Vinay Ramasesh
Albert Webson
Reiner Pope*
Published
Feb. 4, 2025
Contents
Where Does the Time Go?
Visualizing rooflines
Matrix multiplication
Network communication rooflines
A Few Problems to Work
Where Does the Time Go?
Let’s start with an extremely simple question: why does an algorithm take 50ms instead of 50s or 5ms? What is actually happening within the model that takes substantial time and how long should we expect it to take?
Computation: A deep learning model is effectively a bunch of matrix multiplications, each composed of floating-point multiplication and addition ‘operations’ (FLOPs). Our accelerator speed determines how long these take to compute:
\[\begin{equation} T_\text{math} = \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}} \end{equation}\] For instance, an NVIDIA H100 can perform about 9.89e14 bfloat16bf16 is short for bfloat16, a 16-bit floating point format often used in ML. FLOPs/s while a TPU v6e can perform 9.1e14 FLOPs/s.H100s and B200s can usually only achieve around 80-85% of the claimed peak FLOPs, while TPUs can get closer to 95% in normal use. That means doing 1e12 FLOPs on an H100 will take (roughly) 1e12 / 9.89e14 = 1.01ms and 1e12 / 9.1e14 = 1.1ms on a TPU v6e.Note that these chips are priced differently, and this comparison does not normalize to cost.
Communication within a chip: Within an accelerator, tensors need to be transferred between accelerator memory (HBM) and the compute cores. You’ll see the bandwidth of this link referred to as “HBM bandwidth”.NVIDIA also calls this "memory bandwidth." On an H100, this is about 3.35TB/s and on TPU v6e this is about 1.6TB/s.
Communication between chips: When we distribute a model across multiple accelerators, tensors frequently need to be transferred between them. There are often a few options for this on our hardware (ICI, DCN, and PCIe), each with different bandwidths.
Whether the communication is within a chip or between chips, we measure this in bytes/s and estimate the total communication time with:
\[\begin{equation} T_\text{comms} = \frac{\text{Communication Bytes}}{\text{Network/Memory Bandwidth Bytes/s}} \end{equation}\] Typically (but not always), computation within a single chip can be overlapped with communication within a chip and between chips. This means we can lower-bound training and inference time by using the maximum of computation and communication time. We can also upper-bound with their sum. In practice, we optimize against the maximum as the algebra is simpler and we can usually come close to this bound by overlapping our communication and computation. If we optimize with the maximum in mind then the lower and upper bounds differ by at most a factor of 2 since $T_\text{math} + T_\text{comms} \leq 2 * \max(T_\text{math}, T_\text{comms})$. We then increase accuracy beyond this by modeling ‘overlap regions’ and overheads, which can be informed by profiling your specific model and target system.
\[\begin{equation} T_\text{lower}=\max(T_\text{math}, T_\text{comms}) \end{equation}\] \[\begin{equation} T_\text{upper} = T_\text{math} + T_\text{comms} \end{equation}\] If we assume we can perfectly overlap communication and computation, when $T_\text{math} > T_\text{comms}$, we see full utilization from our hardware. We call this being “compute-bound”. When $T_\text{comms} > T_

## Source: `raw-material/extracted/02-index.txt`

# Part 0. Introduction
# Source URL: https://jax-ml.github.io/scaling-book/index
# Raw-HTML-SHA256: e6f1a0fc46677a397d7860ab439197098e95977aa1d06f9e83e6ab09146b5021

How To Scale Your Model                                              How To Scale Your Model   Toggle navigation
Previous Part
Next Part
Sections   Part 0. Introduction Part 1. Intro to Rooflines Part 2. All About TPUs Part 3. Sharded Matmuls Part 4. Transformers Part 5. Training Part 6. Training LLaMA Part 7. Inference Part 8. Serving LLaMA Part 9. Profiling Part 10. All About JAX Part 11. Conclusions Part 12. GPUs
How to Scale Your Model
A Systems View of LLMs on TPUs (Part 0: Intro | Part 1: Rooflines)
Training LLMs often feels like alchemy, but understanding and optimizing the performance of your models doesn't have to. This book aims to demystify the science of scaling language models: how TPUs (and GPUs) work and how they communicate with each other, how LLMs run on real hardware, and how to parallelize your models during training and inference so they run efficiently at massive scale. If you've ever wondered "how expensive should this LLM be to train" or "how much memory do I need to serve this model myself" or "what's an AllGather", we hope this will be useful to you.
Authors
Affiliation
Jacob Austin
Google DeepMind
Sholto Douglas
Roy Frostig
Anselm Levskaya
Charlie Chen
Sharad Vikram
Federico Lebron
Peter Choy
Vinay Ramasesh
Albert Webson
Reiner Pope*
Published
Feb. 4, 2025
Contents
High-Level Outline
Links to Sections
Much of deep learning still boils down to a kind of black magic, but optimizing the performance of your models doesn’t have to — even at huge scale! Relatively simple principles apply everywhere — from dealing with a single accelerator to tens of thousands — and understanding them lets you do many useful things:
Ballpark how close parts of your model are to their theoretical optimum.
Make informed choices about different parallelism schemes at different scales (how you split the computation across multiple devices).
Estimate the cost and time required to train and run large Transformer models.
Design algorithms that take advantage of specific hardware affordances.
Design hardware driven by an explicit understanding of what limits current algorithm performance.
Expected background: We’re going to assume you have a basic understanding of LLMs and the Transformer architecture but not necessarily how they operate at scale. You should know the basics of LLM training and ideally have some basic familiarity with JAX. Some useful background reading might include this blog post on the Transformer architecture and the original Transformer paper. Also check out this list for more useful concurrent and future reading.
Goals & Feedback: By the end, you should feel comfortable estimating the best parallelism scheme for a Transformer model on a given hardware platform, and roughly how long training and inference should take. If you don’t, email us or leave a comment! We’d love to know how we could make this clearer.
You might also enjoy reading the new Section 12 on NVIDIA GPUs!
Why should you care?
Three or four years ago, I don’t think most ML researchers would have needed to understand any of the content in this book. But today even “small” models run so close to hardware limits that doing novel research requires you to think about efficiency at scale.Historically, ML research has followed something of a tick-tock cycle between systems innovations and software improvements. Alex Krizhevsky had to write unholy CUDA code to make CNNs fast but within a couple of years, libraries like Theano and TensorFlow meant you didn't have to. Maybe that will happen here too and everything in this book will be abstracted away in a few years. But scaling laws have pushed our models perpetually to the very frontier of our hardware, and it seems likely that, for the foreseeable future, doing cutting-edge research will be inextricably tied to an understanding of how to efficiently scale models to large hardware topologies. A 20% win on benchmarks is irrelevant if it comes at a 20% cost to roofline efficiency. Promising model architectures routinely fail either because they can’t run efficiently at scale or because no one puts in the work to make them do so.
The goal of “model scaling” is to be able to increase the number of chips used for training or inference while achieving a proportional, linear increase in throughput. This is known as “strong scaling”. Altho

## Source: `raw-material/extracted/03-tpus.txt`

# Part 2. All About TPUs
# Source URL: https://jax-ml.github.io/scaling-book/tpus
# Raw-HTML-SHA256: 5dfc1387850d5cda49933785c7ac1c33986ae39443673da62a16fd9e0bec64a1

How to Think About TPUs | How To Scale Your Model                                              How To Scale Your Model   Toggle navigation
Previous Part
Next Part
Sections   Part 0. Introduction Part 1. Intro to Rooflines Part 2. All About TPUs Part 3. Sharded Matmuls Part 4. Transformers Part 5. Training Part 6. Training LLaMA Part 7. Inference Part 8. Serving LLaMA Part 9. Profiling Part 10. All About JAX Part 11. Conclusions Part 12. GPUs
How to Think About TPUs
Part 2 of How To Scale Your Model (Part 1: Rooflines | Part 3: Sharding)
This section is all about how TPUs work, how they're networked together to enable multi-chip training and inference, and how this affects the performance of our favorite algorithms. There's even some good stuff for GPU users too!
Authors
Affiliation
Jacob Austin
Google DeepMind
Sholto Douglas
Roy Frostig
Anselm Levskaya
Charlie Chen
Sharad Vikram
Federico Lebron
Peter Choy
Vinay Ramasesh
Albert Webson
Reiner Pope*
Published
Feb. 4, 2025
Contents
What Is a TPU?
TPU Networking
Key Takeaways
TPU specs
Worked Problems
Appendix
Appendix A: More on TPU internals
Appendix B: How does a systolic array work?
You might also enjoy reading the new Section 12 on NVIDIA GPUs!
What Is a TPU?
A TPU is basically a compute core that specializes in matrix multiplication (called a TensorCore) attached to a stack of fast memory (called high-bandwidth memory or HBM). Here’s a diagram:
Figure: the basic components of a TPU chip. The TensorCore is the gray left-hand box, containing the matrix-multiply unit (MXU), vector unit (VPU), and vector memory (VMEM).  You can think of the TensorCore as basically just being a really good matrix multiplication machine, but it has a few other functions worth noting. The TensorCore has three key units:
The MXU (Matrix Multiply Unit) is the core of the TensorCore. On TPU7x, it performs one bf16[8,256] @ bf16[256,256] -> f32[8,256] matrix multiply every 4 cycles using a systolic array (see Appendix B for details).  This is about 5.8e14 bf16 FLOPs/s per MXU at 2.2GHz on TPU7x. Each TPU7x chip has 2 TensorCores, and each TensorCore has 2 MXUs, so the total bf16 FLOPs/s for TPU7x is around 2.3e15.
TPUs also support lower precision matmuls with higher throughput (e.g. each TPU7x chip can do 4.6e15 fp8 OPs/s).
The VPU (Vector Processing Unit) performs general mathematical operations like ReLU activations or pointwise addition or multiplication between vectors. Reductions (sums) are also performed here. Appendix A provides more details.
VMEM (Vector Memory) is an on-chip scratchpad located in the TensorCore, close to the compute units. It is much smaller than HBM (for example, 128 MiB per chip on TPU7x vs 192 GiB of HBM) but has a much higher bandwidth to the MXU. VMEM operates somewhat like an L1/L2 cache on CPUs but is much larger and programmer-controlled. Data in HBM needs to be copied into VMEM before the TensorCore can do any computation with it.
TPUs are very, very fast at matrix multiplication. It’s mainly what they do and they do it well. TPU7x, one of the most powerful TPUs to date, can do 1.15e15 bf16 FLOPs / second / core or 2.3e15 bf16 FLOPs / sec / chip. A single pod of 9216 chips can do 21 bf16 exaFLOPs/s. That’s a lot. That’s one of the most powerful supercomputers in the world. And Google has a lot of them.TPUs, and their systolic arrays in particular, are such powerful hardware accelerators because matrix multiplication is one of the few algorithms that uses $O(n^3)$ compute for $O(n^2)$ bytes. That makes it very easy for an ordinary ALU to be bottlenecked by compute and not by memory bandwidth.
The diagram above also includes a few other components like SMEM and the scalar unit, which are used for control flow handling and are discussed briefly in Appendix A, but aren’t crucial to understand. On the other hand, HBM is important and fairly simple:
HBM (High Bandwidth Memory) is a big chunk of fast memory that stores tensors for use by the TensorCore. HBM usually has capacity on the order of tens to hundreds of gigabytes (for example, the HBM capacity of TPU7x is 192GiB).
When needed for a computation, tensors are streamed out of HBM through VMEM (see below) into the MXU and the result is written from VMEM back to HBM.
The bandwidth between HBM and the TensorCore (through VMEM) is known as “HBM band

## Source: `raw-material/extracted/04-sharding.txt`

# Part 3. Sharded Matmuls
# Source URL: https://jax-ml.github.io/scaling-book/sharding
# Raw-HTML-SHA256: 199ae270ef9c475ba3d28f67406ad2ae327f0207cf8f1d1bbafd67a80fa3149d

Sharded Matrices and How to Multiply Them | How To Scale Your Model                                              How To Scale Your Model   Toggle navigation
Previous Part
Next Part
Sections   Part 0. Introduction Part 1. Intro to Rooflines Part 2. All About TPUs Part 3. Sharded Matmuls Part 4. Transformers Part 5. Training Part 6. Training LLaMA Part 7. Inference Part 8. Serving LLaMA Part 9. Profiling Part 10. All About JAX Part 11. Conclusions Part 12. GPUs
Sharded Matrices and How to Multiply Them
Part 3 of How To Scale Your Model (Part 2: TPUs | Part 4: Transformer Math)
When we train large ML models, we have to split (or "shard") their parameters or inputs across many accelerators. Since LLMs are mostly made up of matrix multiplications, understanding this boils down to understanding how to multiply matrices when they're split across devices. We develop a simple theory of sharded matrix multiplication based on the cost of TPU communication primitives.
Authors
Affiliation
Jacob Austin
Google DeepMind
Sholto Douglas
Roy Frostig
Anselm Levskaya
Charlie Chen
Sharad Vikram
Federico Lebron
Peter Choy
Vinay Ramasesh
Albert Webson
Reiner Pope*
Published
Feb. 4, 2025
Contents
Partitioning Notation and Collective Operations
A unified notation for sharding
How do we describe this in code?
Computation With Sharded Arrays
Case 1: neither multiplicand has a sharded contracting dimension
Case 2: one multiplicand has a sharded contracting dimension
Case 3: both multiplicands have sharded contracting dimensions
Case 4: both multiplicands have a non-contracting dimension sharded along the same axis
A Deeper Dive into TPU Communication Primitives
Our final communication primitive: the AllToAll
More about the ReduceScatter
How to overlap matmul communication with compute
What Have We Learned?
Some Problems to Work
Partitioning Notation and Collective Operations
When we train an LLM on ten thousand TPUs or GPUs, we’re still doing abstractly the same computation as when we’re training on one. The difference is that our arrays don’t fit in the HBM of a single TPU/GPU, so we have to split them.It's worth noting that we may also choose to parallelize for speed. Even if we could fit on a smaller number of chips, scaling to more simply gives us more FLOPs/s. During inference, for instance, we can sometimes fit on smaller topologies but choose to scale to larger ones in order to reduce latency. Likewise, during training we often scale to more chips to reduce the step time. We call this “sharding” or “partitioning” our arrays. The art of scaling is figuring out how to shard our models so computation remains efficient.
Here’s an example 2D array A sharded across 4 TPUs:
Figure: an example array of shape A[I, J] gets sharded across 4 devices. Both dimensions are evenly sharded across 2 devices with a sharding A[IX, JY]. Each TPU holds 1/4 of the total memory.  Note how the sharded array still has the same global or logical shape as the unsharded array, say (4, 128), but it also has a device local shape, like (2, 64), which gives us the actual size in bytes that each TPU is holding (in the figure above, each TPU holds ¼ of the total array). Now we’ll generalize this to arbitrary arrays.
A unified notation for sharding
We use a variant of named-axis notation to describe how the tensor is sharded in blocks across the devices: we assume the existence of a 2D or 3D grid of devices called the device mesh where each axis has been given mesh axis names e.g. X, Y, and Z. We can then specify how the matrix data is laid out across the device mesh by describing how each named dimension of the array is partitioned across the physical mesh axes. We call this assignment a sharding.
Example (the diagram above): For the above diagram, we have:
Mesh: the device mesh above Mesh(devices=((0, 1), (2, 3)), axis_names=('X', 'Y')), which tells us we have 4 TPUs in a 2x2 grid, with axis names $X$ and $Y$.
Sharding: $A[I_X, J_Y]$, which tells us to shard the first axis, $I$, along the mesh axis $X$, and the second axis, $J$, along the mesh axis $Y$. This sharding tells us that each shard holds $1 / (\lvert X\rvert \cdot \lvert Y\rvert)$ of the array.
Taken together, we know that the local shape of the array (the size of the shard that an individual device holds) is $(\lvert I\rvert / 2, \lvert J\rve

## Source: `raw-material/extracted/05-transformers.txt`

# Part 4. Transformers
# Source URL: https://jax-ml.github.io/scaling-book/transformers
# Raw-HTML-SHA256: 7c6ebb5b38c280fe328af33034acb17b2e66475723dd875eac5f0f4116bc2602

All the Transformer Math You Need to Know | How To Scale Your Model                                              How To Scale Your Model   Toggle navigation
Previous Part
Next Part
Sections   Part 0. Introduction Part 1. Intro to Rooflines Part 2. All About TPUs Part 3. Sharded Matmuls Part 4. Transformers Part 5. Training Part 6. Training LLaMA Part 7. Inference Part 8. Serving LLaMA Part 9. Profiling Part 10. All About JAX Part 11. Conclusions Part 12. GPUs
All the Transformer Math You Need to Know
Part 4 of How To Scale Your Model (Part 3: Sharding | Part 5: Training)
Here we'll do a quick review of the Transformer architecture, specifically how to calculate FLOPs, bytes, and other quantities of interest.
Authors
Affiliation
Jacob Austin
Google DeepMind
Sholto Douglas
Roy Frostig
Anselm Levskaya
Charlie Chen
Sharad Vikram
Federico Lebron
Peter Choy
Vinay Ramasesh
Albert Webson
Reiner Pope*
Published
Feb. 4, 2025
Contents
Counting Dots
Forward and reverse FLOPs
Transformer Accounting
Global FLOPs and Params Calculation
Miscellaneous Math
Sparsity and Mixture-of-Experts
Gradient checkpointing
Key-Value (KV) caching
What Should You Take Away from this Section?
A Few Problems to Work
Appendix
Appendix A: How does Flash Attention work?
Counting Dots
Let’s start with vectors \(x\), \(y\) and matrices \(A\), \(B\) of the following shapes:
\[\def \red#1{\textcolor{red}{#1}} \def \green#1{\textcolor{green}{#1}} \def \blue#1{\textcolor{blue}{#1}} \def \purple#1{\textcolor{purple}{#1}} \def \orange#1{\textcolor{orange}{#1}} \def \gray#1{\textcolor{gray}{#1}} \begin{array}{cc} \textrm{array} & \textrm{shape} \\ \hline x & \textrm{[P]} \\ y & \textrm{[P]} \\ A & \textrm{[N P]} \\ B & \textrm{[P M]} \\ \hline \end{array}\]  A dot product of \(x \cdot y\) requires \(P\) adds and multiplies, or \(2P\) floating-point operations total.
A matrix-vector product \(Ax\) does \(N\) dot-products along the rows of \(A\), for \(2NP\) FLOPs.
A matrix-matrix product \(AB\) does a matrix-vector product for each of the \(M\) columns of \(B\), for \(2NPM\) FLOPs total.
In general, if we have two higher-dimensional arrays \(C\) and \(D\), where some dimensions are CONTRACTING and some are BATCHING (e.g. \(C[\blue{GH}IJ\red{KL}], D[\blue{GH}MN\red{KL}]\)), then the FLOPs cost of this contraction is two times the product of all of the \(C\) and \(D\) dimensions where the batch and contraction dimensions are only counted once (e.g. \(2\blue{GH}IJMN\red{KL}\)). Note that a dimension is only batching if it occurs in both multiplicands. (Note also that the factor of 2 won’t apply if there are no contracting dimensions and this is just an elementwise product.)Contracting dimensions are axes that are summed over during the operation (they appear in both inputs but not in the output), like the inner dimension in a matrix multiply. Batching dimensions are shared axes that appear in both inputs and are carried unchanged to the output; they index independent subproblems and aren't multiplied together in FLOP counts. In einsum terms: labels present on both inputs and the output are batching; labels present on both inputs but absent from the output are contracting.
\[\begin{array}{ccc} \textrm{Operation} & \textrm{FLOPs} & \textrm{Data} \\ \hline x \cdot y & 2P & 2P \\ A x & 2NP & NP + P \\ AB & 2NPM & NP + PM \\ [c_0,...,c_N] \cdot [d_0,...,d_N] & 2 \prod c_i \times \prod_{\substack{d_j \notin \blue{BATCH} \\ d_j \notin \red{CONTRACT}}} d_j & \prod c_i + \prod d_j \\ \hline \end{array}\] Make note of the fact that for a matrix-matrix multiply, the compute scales cubically \(O(N^3)\) while the data transfer only scales quadratically \(O(N^2)\) — this means that as we scale up our matmul size, it becomes easier to hit the compute-saturated limit. This is extremely unusual, and explains in large part why we use architectures dominated by matrix multiplication — they’re amenable to being scaled!
Forward and reverse FLOPs
During training, we don’t particularly care about the result of a given matrix multiply; we really care about its derivative. It turns out that calculating that derivative costs about 3x more than just doing the matmul itself.
If we imagine B is just one matrix in a larger network and A are our input activations with C = A B, the derivative of the loss L with respect to B is 

## Source: `raw-material/extracted/06-training.txt`

# Part 5. Training
# Source URL: https://jax-ml.github.io/scaling-book/training
# Raw-HTML-SHA256: 4173ac399cf7b539c20bd8e9102c7516a3eb9fcde63b7803fe4784bf09ff6992

How to Parallelize a Transformer for Training | How To Scale Your Model                                              How To Scale Your Model   Toggle navigation
Previous Part
Next Part
Sections   Part 0. Introduction Part 1. Intro to Rooflines Part 2. All About TPUs Part 3. Sharded Matmuls Part 4. Transformers Part 5. Training Part 6. Training LLaMA Part 7. Inference Part 8. Serving LLaMA Part 9. Profiling Part 10. All About JAX Part 11. Conclusions Part 12. GPUs
How to Parallelize a Transformer for Training
Part 5 of How To Scale Your Model (Part 4: Transformers | Part 6: Training LLaMA)
Here we discuss four main parallelism schemes used during LLM training: data parallelism, fully-sharded data parallelism (FSDP), tensor parallelism, and pipeline parallelism. For each, we calculate at what point we become bottlenecked by communication.
Authors
Affiliation
Jacob Austin
Google DeepMind
Sholto Douglas
Roy Frostig
Anselm Levskaya
Charlie Chen
Sharad Vikram
Federico Lebron
Peter Choy
Vinay Ramasesh
Albert Webson
Reiner Pope*
Published
Feb. 4, 2025
Contents
What Do We Mean By Scaling?
Data Parallelism
Fully-Sharded Data Parallelism (FSDP)
Tensor Parallelism
Combining FSDP and Tensor Parallelism
Pipelining
Scaling Across Pods
Takeaways from LLM Training on TPUs
Some Problems to Work
Appendix
Appendix A: Deriving the backward pass comms
What Do We Mean By Scaling?
The goal of “model scaling” is to be able to increase the number of chips used for training or inference while achieving a proportional, linear increase in throughput (we call this strong scaling). While performance on a single chip depends on the trade-off between memory bandwidth and FLOPs, performance at the cluster level depends on hiding inter-chip communication by overlapping it with useful FLOPs. This is non-trivial, because increasing the number of chips increases the communication load while reducing the amount of per-device computation we can use to hide it. As we saw in Section 3, sharded matrix multiplications often require expensive AllGathers or ReduceScatters that can block the TPUs from doing useful work. The goal of this section is to find out when these become too expensive.
In this section, we’ll discuss four common parallelism schemes: (pure) data parallelism, fully-sharded data parallelism (FSDP / ZeRO sharding), tensor parallelism (also known as model parallelism), and (briefly) pipeline parallelism. For each, we’ll show what communication cost we incur and at what point that cost starts to bottleneck our compute cost.We'll focus on communication bounds — since while memory capacity constraints are important, they typically do not bound us when using rematerialization (activation checkpointing) and a very large number of chips during pre-training. We also do not discuss expert parallelism here for MoEs — which expands the design space substantially, only the base case of a dense Transformer. For this section, you can focus solely on inter-chip communication costs, since as long as we have a large enough single-chip batch size, the transfer of data from HBM to MXU is already overlapped with computation.
We’ll use the following notation to simplify calculations throughout this section.
Notation Meaning (model parameters)
D  dmodel (the hidden dimension/residual stream dim)
F  dff (the feed-forward dimension)
B Batch dimension (number of tokens in the batch; total, not per-device)
T Sequence length
L Number of layers in the model
Notation Meaning (hardware characteristic)
C FLOPS/s per chip
W Network bandwidth (bidirectional, often subscripted as e.g. $W_{\text{ici}}$ or $W_{\text{dcn}}$)
X Number of chips along mesh axis X
Y Number of chips along an alternate mesh axis, labeled Y
Z Number of chips along a third mesh axis, labeled Z
For simplicity’s sake, we’ll approximate a Transformer as a stack of MLP blocks — attention is a comparatively small fraction of the FLOPs for larger models as we saw in Section 4. We will also ignore the gating matmul, leaving us with the following simple structure for each layer:
Figure: a simplified Transformer layer. We treat each FFW block as a stack of two matrices Win: bf16[D, F] (up-projection) and Wout: bf16[F, D] (down-projection) with an input In: bf16[B, D].  Here’s the full algorithm for our little Transformer with no parallelism.  Forward pa
