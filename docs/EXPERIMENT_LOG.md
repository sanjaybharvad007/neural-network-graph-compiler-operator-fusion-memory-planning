# Experiment log

## 1. First end-to-end run

IR, passes, planner and code generator written; four networks compile and match the interpreter to about 1e-6.

Milliseconds per image, resnet8: dot schedule 5.8, axpy 3.25 lowered and 2.91 fully optimized. vgg6: dot 15.3, axpy 2.0.

The pass fuzz test reported 374 failures. The tolerance was 1e-9; folded constants are stored as float32 and differ from the float64 reference by about 1e-7. With a tolerance of 1e-4 relative: 0 failures in 1,200 checks. No generated-code failures at either tolerance.

## 2. PyTorch baseline

| | ours | PyTorch |
|---|---:|---:|
| resnet8 | 2.94 | 0.52 |
| resnet14 | 5.30 | 1.00 |
| resnet20 | 7.83 | 1.42 |
| vgg6 | 1.97 | 1.21 |

Five times slower on the residual networks, 1.6 times on vgg6. Counting multiply-adds: resnet8 does about 12 million in 2.9 ms (4 billion per second), vgg6 about 39 million in 2.0 ms (19 billion per second). The residual networks have 16-channel layers; vgg6 starts at 32.

## 3. Unrolling

Process several input channels per pass of the axpy loop.

| Unroll | resnet8 | resnet14 | resnet20 | vgg6 |
|---:|---:|---:|---:|---:|
| 1 | 2.92 | 5.16 | 7.82 | 1.82 |
| 2 | 2.14 | 4.22 | 6.28 | 1.67 |
| 4 | 0.66 | 1.17 | 1.67 | 1.60 |
| 8 | 0.61 | 1.06 | 1.51 | 1.40 |
| tuned per layer | 0.44 | 0.92 | 1.40 | 1.44 |

## 4. Optimized graph slower than lowered graph

Full experiment: resnet8 lowered-and-tuned 0.388 ms, optimized-and-tuned 0.448 ms.

- Buffer offsets staggered by 1,088 or 2,112 bytes: no change. Not address aliasing.
- Uniform unroll 4: lowered 0.691, optimized 0.632. Uniform 8: 0.652 and 0.602. So with a uniform factor the optimized graph is faster.
- Passes added one at a time (uniform 4): 0.691, 0.730, 0.686, 0.679, 0.758, 0.724, 0.632. No pattern.
- Uniform 8 is much slower than tuned (0.60 against 0.44) because the 3-channel first layer runs entirely in the remainder loop.

## 5. Unroll by 3

First layer (3 input channels): 2.0, 6.9, 20.2 billion multiply-adds per second at unroll 1, 2, 3. Added 3 to the candidates. resnet8 optimized-and-tuned: 0.448 → 0.414 ms. The lowered graph is still slightly faster (0.395). Left unexplained.

## Not done

- A pass for `relu(relu(x))`.
- Reading the assembly to confirm why 16-channel layers need unrolling.
- Cache blocking, layout search, or any schedule beyond the unroll factor.
- Batching, threads, larger inputs.
- An ONNX importer; depthwise convolution; concatenation.
- A GPU backend.
