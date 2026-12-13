# Design

## One reference, everything checked against it

`ir.interpret` runs a graph in float64 with numpy. It is slow and obviously right. Every pass, every memory plan and every generated program is tested by comparing outputs with it, on fixed networks and on random graphs. PyTorch runs the same graphs as a second, independent check on the interpreter itself.

## Constants are nodes

A convolution's weights are the output of a `const` node. That makes three passes simple:

- lowering batch norm emits ordinary `mul` and `add` nodes on constants and leaves the arithmetic to constant folding;
- folding a scale into a convolution replaces two constant inputs;
- duplicate elimination compares constants by value.

## Levels

Level 0 is not "no optimization": it lowers batch norm and folds constants, which the code generator needs. Levels 1 to 3 each add passes, so their effect can be measured separately.

## Why fusion needs a single reader

`conv -> relu` can become one node only if nothing else reads the conv's output; otherwise that reader would see the value after the ReLU. The same condition guards folding a scale-and-shift into the conv before it.

## Why a shift before a padded conv is not folded

Original: `y = conv(x*s + t)`. Zero padding pads the *scaled and shifted* tensor with zeros. Folded: `y = conv'(x) + b'` with `b' = b + sum(w * t)` assumes every tap saw `t`, including taps that fall in the padding, where the original saw 0. Interior pixels agree; border pixels do not. The scale alone folds exactly (zero times anything is zero).

## Memory planning

Lifetimes are intervals over execution steps. A node's output and its inputs are both alive at that node's step, so they never share bytes, except where the node is elementwise and takes over its input's buffer (in-place). In-place is refused when the input is read later, is the graph input, or is a graph output.

Placement: for each buffer in some order, take the lowest offset that does not collide with an already placed buffer whose lifetime overlaps. First fit uses execution order. Largest-first places big tensors while there is still room to put them low; small ones fit in the gaps.

All offsets are multiples of 64 bytes.

## Generated code

One function, `run(weights, input, arena, output)`. Weights are a flat array; each node reads `W + literal`. Activations are `A + literal`. Shapes, strides and trip counts are literals, so the C compiler knows every bound.

The axpy schedule keeps weights as `[ky][kx][ic][oc]` so the innermost loop walks output channels contiguously. The dot schedule keeps them as `[oc][ky][kx][ic]`.

Padding is handled by skipping out-of-range rows and columns of the kernel, not by copying into a padded buffer.

## Tuning

Convolutions with the same input shape, weight shape, stride and padding share a tuning result. Each candidate is compiled as a one-node graph with random data. This measures the layer in isolation; in the full network the layer's surroundings differ, which is one possible source of the small unexplained differences in the README.
