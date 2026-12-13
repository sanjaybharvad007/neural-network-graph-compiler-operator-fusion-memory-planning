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

### 4.2 Latency

Milliseconds per image, one thread, median of five passes. "L0" is the lowered graph, "L3" the fully optimized one.

| Variant | resnet8 | resnet14 | resnet20 | vgg6 |
|---|---:|---:|---:|---:|
| L0, dot schedule | 5.75 | 11.87 | 18.16 | 14.94 |
| L3, dot schedule | 6.01 | 12.00 | 18.54 | 14.99 |
| L0, axpy schedule | 3.20 | 6.23 | 9.33 | 1.90 |
| L3, axpy schedule | 2.89 | 5.26 | 7.89 | 1.83 |
| L0, tuned | 0.395 | 0.818 | 1.255 | 1.494 |
| L3, tuned | 0.414 | 0.882 | 1.338 | 1.371 |
| L3, tuned, one buffer per tensor | 0.424 | 0.911 | 1.403 | 1.454 |
| PyTorch, exported graph | 0.572 | 1.075 | 1.530 | 1.288 |
| PyTorch, optimized graph | 0.505 | 0.979 | 1.413 | 1.223 |

- **Schedule.** From dot to tuned on the same optimized graph: 14.5×, 13.6×, 13.9× and 10.9×.
- **Graph passes.** Under the plain axpy schedule the optimized graph is 4–19% faster than the lowered one. Under the tuned schedule it is 8% faster on vgg6 and 5–8% *slower* on the residual networks. The passes remove more than half the nodes, but the nodes they remove (a scale-and-shift, a ReLU, a copy) are cheap vectorized sweeps next to the convolutions. Why the result goes slightly negative I do not know; see §5.
- **Against PyTorch.** Using PyTorch's better number (the optimized graph): 1.22× faster on resnet8, 1.11× on resnet14, 1.06× on resnet20, and 0.89× on vgg6. The advantage shrinks as the network grows and reverses on the wider network, where PyTorch's convolution library does better than a straightforward loop nest.
- **Memory planning** makes the same code 2–6% faster, presumably through a smaller cache footprint.

The PyTorch comparison is narrow on purpose: one thread, one small image at a time. That is where a specialized program with no per-operator dispatch has its best case. It says nothing about batches, large images or GPUs.

### 4.3 Tuning

![Tuning](results/figures/fig4_tuning.png)

Billions of multiply-adds per second for each convolution shape in resnet14, by input channels per pass:

| Convolution | 1 | 2 | 3 | 4 | 8 | Chosen |
|---|---:|---:|---:|---:|---:|---:|
| 32×32, 3→16, 3×3 | 2.0 | 6.9 | 20.2 | | | 3 |
| 32×32, 16→16, 3×3 | 2.6 | 3.6 | 34.3 | 35.9 | 37.1 | 8 |
| 32×32, 16→32, 3×3, stride 2 | 19.3 | 34.8 | 36.6 | 42.5 | 43.6 | 8 |

(The other five shapes are in the tables file; all choose 8.)

The two 16-output-channel convolutions are an order of magnitude slower than the rest until three or more input channels are processed per pass. With 16 outputs the running sums are a single 512-bit vector that is stored and reloaded on every pass, so each pass has to wait for the previous one; adding several products before the store removes most of those round trips. That explanation fits the numbers, but I did not read the generated assembly to confirm it, and it does not explain why the jump is at exactly three.

This is why residual networks went from 5× slower than PyTorch to level with it: their first stage is all 16-channel convolutions.

### 4.4 Memory planning

![Memory](results/figures/fig3_memory.png)

Kilobytes of activation memory for the optimized graphs:

| Model | One buffer per tensor | + in-place ops | First fit | Largest first | Lower bound |
|---|---:|---:|---:|---:|---:|
| resnet8 | 584 | 360 | 216 | 192 | 192 |
| resnet14 | 1,032 | 584 | 216 | 192 | 192 |
| resnet20 | 1,480 | 808 | 216 | 192 | 192 |
| vgg6 | 521 | 521 | 280 | 256 | 256 |

- **Planned memory does not grow with depth.** A residual network needs the block input, the branch output and one working tensor alive at once, however many blocks there are: 192 kB for 8, 14 and 20 layers.
- **Largest-first hits the lower bound on all four.** First fit is 9–13% above it.
- **From the exported graph** with one buffer per tensor (1,320 to 3,336 kB), the total reduction is 7–17×.

On 300 random graphs largest-first is exactly at the bound for 99.7% and at worst 37.5% above it; first fit is at the bound for 93% and at worst 36% above.

### 4.5 Fuzzing

Random valid graphs (convolutions with random kernel, stride and width; batch norm; ReLU; identity; scale-and-shift; residual additions; pooling; deliberate duplicates), each checked against the interpreter:

| Check | Count | Failures |
|---|---:|---:|
| Output after each optimization level equals the original | 1,200 | 0 |
| Generated C equals the interpreter (four pass/planner/schedule combinations) | 240 | 0 |
| No two live tensors overlap in the memory plan | 1,800 | 0 |

Across the random graphs the passes cut 5,242 nodes to 1,340.

---

## 5. What did not work

- **The first code generator was 5× slower than PyTorch on residual networks** (2.9 ms against 0.5 ms on resnet8) while being only 1.6× slower on vgg6. The difference between the networks was the clue: the residual networks spend most of their arithmetic in 16-channel layers, which the plain axpy loop handles badly (§4.3). Unrolling by input channel fixed it.
- **Tuning candidates 1, 2, 4, 8 left the first layer slow.** It has three input channels, so every candidate above 2 fell back to the one-channel remainder loop. Adding 3 as a candidate took that layer from 6.9 to 20.2 billion multiply-adds per second.
- **I expected the graph passes to be the main speedup.** They are worth at most 19%, and with tuned convolutions the sign is not even consistent (§4.2).
- **The optimized graph being slower than the lowered one** on residual networks under the tuned schedule is unexplained. I ruled out one cause: staggering buffer offsets so they are not page-aligned relative to each other changed nothing (0.457 → 0.442–0.437 ms at level 3, 0.387 → 0.390–0.359 at level 0). With one unroll factor for every layer the optimized graph *is* faster (0.63 against 0.69 ms at factor 4), and adding passes one at a time moved the time up and down by about 10% with no pattern. My reading is that at this point incidental differences in how the C compiler lays out each variant are as large as the effect being measured.
- **Folding the input normalization into the first convolution**, the obvious thing to do, is incorrect with zero padding. The first version of the pass did it, and the equivalence test failed at the image border.

---

## 6. Limitations

- **CPU only.** No CUDA is generated and nothing was run on a GPU or compared against TensorRT or TVM.
- **Small networks, one input size.** 32×32 images, at most 64 or 128 channels, 8 to 20 layers. The comparison with PyTorch would likely go the other way on large images and wide layers, where cache blocking matters and this code generator does none.
- **Random weights.** Nothing is trained; correctness means agreement with the reference interpreter, to float32 rounding.
- **Batch of one, one thread.** No batching and no threading.
- **Narrow operator set.** Convolution (any odd kernel, stride, symmetric padding), linear, batch norm, per-channel scale and shift, add, ReLU, 2×2 max-pool, global average. No depthwise or grouped convolution, no concatenation, no other activation.
- **No model importer.** Graphs are built in Python; there is no ONNX reader.
- **One tuning knob.** The tuner picks an unroll factor per convolution shape, measured in isolation. There is no search over loop order, tiling or layout.
- **Explanations of the two performance effects are unverified**: I did not inspect assembly or hardware counters (§4.3, §5).
- **Shared virtual machine.** Timings vary by a few percent between passes; ranges are in the tables file.
- **x86 with gcc only.** Not built on ARM or with clang.

---

## 7. Reproducing

Requirements: gcc, Python 3.10+, `pip install -r requirements.txt`.

```bash
make test                                         # 28 tests, about 7 seconds
python3 scripts/compile_demo.py --model resnet14 --emit build/   # prints each stage, keeps the C file
python3 scripts/run_experiments.py                # all five experiments, about 2.5 minutes
python3 scripts/report.py                         # figures and tables
```

Node counts, memory plans and fuzzing results are deterministic. Latency depends on the machine and compiler.

---

## 8. Repository layout

```
nnc/
  ir.py          graph, shape inference, float64 reference interpreter
  passes.py      seven rewrites and the four optimization levels
  memplan.py     lifetimes, in-place reuse, three planners, lower bound, overlap check
  codegen.py     C generation (dot and axpy schedules), compile, call
  tune.py        per-shape choice of unroll factor by measurement
  models.py      residual and plain networks, random graph generator
  torch_ref.py   the same graph run by PyTorch
scripts/
  run_experiments.py   five experiments -> results/results.json
  report.py            figures and tables
  compile_demo.py      compile one network and print each stage
tests/           28 tests
results/         measurements, tables, figures
docs/
  DESIGN.md          decisions and their reasons
  EXPERIMENT_LOG.md  what was tried, in order
```

---

## 9. Testing

- **Reference**: the interpreter's convolution is checked against a direct loop; shape inference against hand-computed shapes.
- **Passes**: every level keeps the output; levels shrink the graph and remove exactly what they should; duplicates merge; fusion is refused when the conv has a second reader; a scale-and-shift folds into a convolution when exact and is refused when padding makes it inexact.
- **Planner**: no plan overlaps live tensors, on random graphs, for all strategies with and without in-place reuse; the checker itself rejects a deliberately broken plan.
- **Code generator**: matches the interpreter under both schedules, four unroll factors and two planners, at levels 0 and 3, and on random graphs.
- **Tuner** returns a valid choice for every convolution, and the tuned program is still correct.
- **PyTorch** agrees with the interpreter on the exported graph, as an outside check on the reference.

---

## 10. References

- Chen, Moreau, Jiang, et al. *TVM: An Automated End-to-End Optimizing Compiler for Deep Learning.* OSDI 2018. [arXiv:1802.04799](https://arxiv.org/abs/1802.04799)
- Ragan-Kelley, Barnes, Adams, Paris, Durand, Amarasinghe. *Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation in Image Processing Pipelines.* PLDI 2013.
- Pisarchyk, Lee. *Efficient Memory Management for Deep Neural Net Inference.* 2020. [arXiv:2001.03288](https://arxiv.org/abs/2001.03288)
- Lattner, Amini, Bondhugula, et al. *MLIR: Scaling Compiler Infrastructure for Domain Specific Computation.* CGO 2021.
- NVIDIA. *TensorRT Developer Guide*: layer fusion and graph optimization.
- He, Zhang, Ren, Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.

## Licence

MIT. See [LICENSE](LICENSE).
