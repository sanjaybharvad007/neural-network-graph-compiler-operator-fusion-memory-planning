# Neural Network Graph Compiler: Operator Fusion, Memory Planning and C Code Generation

**A deep-learning compiler built from scratch. It takes a network graph as a training framework would export it, optimizes the graph, plans memory so buffers are reused, generates specialized C, tunes each convolution by measurement, and is checked against a reference interpreter on 300 random graphs. On small residual networks the generated code runs level with single-thread PyTorch.**

This is the kind of software at the core of inference engines such as NVIDIA TensorRT and Apache TVM: not a faster kernel, but the layer that decides which kernels run, in what form, and where their data lives.

There is no GPU here. The compiler targets CPU and emits C; every number below was measured on a two-core cloud machine.

![Latency of the generated code](results/figures/fig1_latency.png)

| Question | Measured answer |
|---|---|
| How fast is the generated code? | 0.41 ms per image for an 8-layer residual network on one thread; PyTorch takes 0.51 ms. |
| Where does the speed come from? | Almost all from the loop schedule: 11–15× between the first schedule and the tuned one. |
| What do the graph passes buy? | 56–66% fewer nodes, and between 8% faster and 8% slower once the convolutions are fast. |
| How much memory does planning save? | 3–8× on optimized graphs, 7–17× from the exported graph. The plan equals the theoretical minimum on all four networks. |
| Is it correct? | 1,200 pass checks, 240 compiled programs and 1,800 memory plans on random graphs: no failures. |

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [How it works](#2-how-it-works)
3. [Setup](#3-setup)
4. [Results](#4-results)
5. [What did not work](#5-what-did-not-work)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [Testing](#9-testing)
10. [References](#10-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **The schedule matters far more than the graph.** Rewriting the convolution loop so the compiler can vectorize it, then unrolling it, makes the same optimized graph 11–15× faster. The graph passes change latency by single-digit percentages. | §4.2 |
| 2 | **One line of loop structure is worth 10×.** A 16-channel convolution runs at 2.6 billion multiply-adds per second with one input channel per pass, 3.6 with two, and 34 with three. | §4.3 |
| 3 | **The generated code matches single-thread PyTorch on small networks**: 1.22×, 1.11× and 1.06× faster on three residual networks, 0.89× (slower) on a wider plain network. | §4.2 |
| 4 | **Graph passes remove 56–66% of run-time nodes** and all of them are exact to float32 rounding. | §4.1 |
| 5 | **With fast convolutions, fewer nodes did not mean less time.** On the residual networks the fully optimized graph is 5–8% slower than the merely lowered one under the tuned schedule, and 11–19% faster under the untuned one. I did not find the cause. | §4.2, §5 |
| 6 | **Largest-first memory planning reaches the lower bound** on all four networks and on 99.7% of 300 random graphs. Activation memory falls from 1,480 kB to 192 kB on the 20-layer network. | §4.4 |
| 7 | **Sharing buffers is also faster**, by 2–6%, with the same code. | §4.2 |
| 8 | **Folding a shift into a padded convolution is wrong at the border.** It is the one rewrite the folding pass has to refuse, and a test pins it. | §2, §5 |

---
