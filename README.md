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

## 2. How it works

```
exported graph -> lower -> optimize -> plan memory -> tune -> generate C -> gcc -> run
  conv, batchnorm,   batch norm      dead code,       lifetimes,    time each     one function,
  relu, identity,    to scale and    duplicates,      shared        conv shape    literal bounds,
  unused heads,      shift;          BN folding,      arena         per           one arena
  const arithmetic   fold constants  fusion                         candidate
```

**The graph** (`nnc/ir.py`). Nodes in execution order, one output each. Weights are constant nodes, so passes treat them like any other value. A float64 interpreter defines what every graph means; everything else is tested against it.

**Passes** (`nnc/passes.py`).

| Pass | What it does |
|---|---|
| lower batch norm | Rewrites batch norm as a per-channel scale and shift, expressed as arithmetic on constants. |
| fold constants | Evaluates every node whose inputs are all constants. |
| eliminate dead code | Drops whatever no output depends on, such as an auxiliary training head. |
| remove identity | Dropout at inference is a no-op. |
| common subexpressions | Two nodes with the same op, inputs and attributes become one. |
| fold affine | Multiplies a scale-and-shift into the convolution next to it. |
| fuse activations | `conv -> relu` becomes one node, when nothing else reads the conv. |

Folding a scale-and-shift that comes *before* a convolution has a trap. With zero padding, border pixels of the unfolded network see `shift` in the padded positions' neighbours but zeros in the padding itself; after folding, the bias assumes every position saw `shift`. The pass folds only when the shift is zero or the convolution has no padding.

**Memory planning** (`nnc/memplan.py`). A tensor is needed from the node that produces it to the last node that reads it. Tensors whose lifetimes do not overlap may share bytes. Elementwise nodes may write over their input when nothing else reads it. Three strategies: one buffer per tensor; first fit in execution order; largest tensor first (the heuristic TensorFlow Lite uses). The lower bound is the most bytes alive at any one step.

**Code generation** (`nnc/codegen.py`). One C function for the whole network. Every loop bound, stride and offset is a literal, so the C compiler specializes each layer. Two convolution schedules:

- **dot**: for each output channel, one running sum over the input patch. C does not allow reordering a floating-point sum, so this stays scalar.
- **axpy**: for each input value, add `value × weights` to all output channels at once. Each output channel keeps its own sum in the original order, so nothing is reordered and the inner loop vectorizes.

**Tuning** (`nnc/tune.py`). The axpy loop can take 1, 2, 3, 4 or 8 input channels per pass. Each distinct convolution shape is compiled alone, once per candidate, and timed; the fastest is used.

---

## 3. Setup

- **Networks**: three CIFAR-style residual networks (8, 14 and 20 weighted layers; widths 16/32/64) and a 6-conv plain network (widths 32/64/128), on a 32×32×3 input. They are built the way an exporter leaves them: batch norm after every conv, dropout as identity, an unused auxiliary head, a repeated ReLU, and input normalization as separate constant arithmetic.
- **Weights are random.** The experiments measure correctness against the reference and speed. No network is trained and no accuracy is reported.
- **Baseline**: PyTorch 2.15, one thread, batch of one, traced with `torch.jit.trace`, on both the exported and the optimized graph.
- **Machine**: 2 cores of an Intel Xeon at 2.3 GHz with AVX-512, gcc 13.3 with `-O3 -march=native`, one thread. Latency is the median of five timing passes, each the best of repeated calls.

---

## 4. Results

Full tables: [`results/tables.md`](results/tables.md).

### 4.1 Graph passes

![Graph size by level](results/figures/fig2_passes.png)

| Model | As exported | Lowered | + dead code, identity, duplicates | + batch-norm folding | + activation fusion |
|---|---:|---:|---:|---:|---:|
| resnet8 | 42 | 39 | 34 | 25 | 18 |
| resnet14 | 69 | 66 | 58 | 43 | 30 |
| resnet20 | 96 | 93 | 82 | 61 | 42 |
| vgg6 | 32 | 29 | 23 | 17 | 11 |

The optimized resnet14 is 15 convolutions (7 with a fused ReLU), 6 additions with a fused ReLU, 6 standalone ReLUs, one input scale-and-shift, an average and a linear layer. The largest difference from the exported graph's output, relative to the largest output value, is 6×10⁻⁸: float32 rounding of the folded weights.

Two things survive that a reader might expect to vanish. The input normalization stays a separate node because its shift cannot be folded into the padded first convolution (§2). And six ReLUs stay unfused: each follows a residual addition whose ReLU was already fused, the leftover of the exporter's repeated ReLU. A pass that knows `relu(relu(x)) = relu(x)` would remove them; this compiler does not have it.
