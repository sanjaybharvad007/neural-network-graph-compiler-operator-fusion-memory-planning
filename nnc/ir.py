"""The graph: nodes in execution order, each producing one named tensor.

Activation tensors are [H, W, C] or [C] float32 (one image, no batch
dimension). Parameters are `const` nodes, so passes can reason about them
like any other value.

Ops
  const      attrs: value
  input      attrs: shape
  conv       inputs: x, w [k,k,ic,oc], b [oc]   attrs: stride, pad, act
  dense      inputs: x [n], w [n,m], b [m]      attrs: act
  batchnorm  inputs: x, gamma, beta, mean, var  attrs: eps
  affine     inputs: x, scale [c], shift [c]    attrs: act     (y = x*scale + shift)
  add, mul   inputs: a, b (numpy broadcasting)  attrs: act
  relu, identity, maxpool (2x2, stride 2), gap (global average)   inputs: x
`act` is None or "relu": an activation fused into the op.
"""
import numpy as np


class Node:
    __slots__ = ("name", "op", "inputs", "attrs")

    def __init__(self, name, op, inputs=(), **attrs):
        self.name, self.op, self.inputs, self.attrs = name, op, list(inputs), attrs

    def __repr__(self):
        return f"{self.name} = {self.op}({', '.join(self.inputs)})"


class Graph:
    def __init__(self):
        self.nodes, self.outputs, self._n = [], [], 0

    # ---- building ----
    def add(self, op, inputs=(), name=None, **attrs):
        self._n += 1
        node = Node(name or f"{op}{self._n}", op, inputs, **attrs)
        self.nodes.append(node)
        return node.name

    def const(self, value, name=None):
        return self.add("const", name=name, value=np.asarray(value, np.float32))

    def input(self, shape, name="input"):
        return self.add("input", name=name, shape=tuple(shape))

    # ---- queries ----
    def by_name(self):
        return {n.name: n for n in self.nodes}

    def consumers(self):
        """tensor name -> list of nodes that read it (graph outputs excluded)."""
        use = {n.name: [] for n in self.nodes}
        for n in self.nodes:
            for i in n.inputs:
                use[i].append(n)
        return use

    def copy(self):
        g = Graph()
        g.nodes = [Node(n.name, n.op, n.inputs, **dict(n.attrs)) for n in self.nodes]
        g.outputs, g._n = list(self.outputs), self._n
        return g

    def count(self, runtime_only=True):
        skip = ("const", "input") if runtime_only else ()
        return sum(1 for n in self.nodes if n.op not in skip)

    def op_counts(self):
        out = {}
        for n in self.nodes:
            if n.op not in ("const", "input"):
                key = n.op + ("+relu" if n.attrs.get("act") else "")
                out[key] = out.get(key, 0) + 1
        return out

    def shapes(self):
        """Infer the shape of every tensor."""
        s = {}
        for n in self.nodes:
            a = [s[i] for i in n.inputs]
            if n.op == "const":
                s[n.name] = tuple(n.attrs["value"].shape)
            elif n.op == "input":
                s[n.name] = tuple(n.attrs["shape"])
            elif n.op == "conv":
                (h, w, _), (k, _, _, oc) = a[0], a[1]
                st, p = n.attrs["stride"], n.attrs["pad"]
                s[n.name] = ((h + 2 * p - k) // st + 1, (w + 2 * p - k) // st + 1, oc)
            elif n.op == "dense":
                s[n.name] = (a[1][1],)
            elif n.op == "maxpool":
                s[n.name] = (a[0][0] // 2, a[0][1] // 2, a[0][2])
            elif n.op == "gap":
                s[n.name] = (a[0][2],)
            elif n.op in ("add", "mul"):
                s[n.name] = tuple(np.broadcast_shapes(a[0], a[1]))
            else:
                s[n.name] = a[0]
        return s


def act(x, kind):
    return np.maximum(x, 0) if kind == "relu" else x


def conv_ref(x, w, b, stride, pad):
    k = w.shape[0]
    xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(0, 1))[::stride, ::stride]
    return np.einsum("hwcij,ijco->hwo", win, w, optimize=True) + b


def evaluate(node, a):
    """Compute one node from its input arrays (float64 reference)."""
    op, at = node.op, node.attrs
    if op == "conv":
        y = conv_ref(a[0], a[1], a[2], at["stride"], at["pad"])
    elif op == "dense":
        y = a[0] @ a[1] + a[2]
    elif op == "batchnorm":
        y = (a[0] - a[3]) / np.sqrt(a[4] + at["eps"]) * a[1] + a[2]
    elif op == "affine":
        y = a[0] * a[1] + a[2]
    elif op == "add":
        y = a[0] + a[1]
    elif op == "mul":
        y = a[0] * a[1]
    elif op == "relu":
        y = np.maximum(a[0], 0)
    elif op == "identity":
        y = a[0]
    elif op == "maxpool":
        h, w, c = a[0].shape
        y = a[0][:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))
    elif op == "gap":
        y = a[0].mean(axis=(0, 1))
    else:
        raise ValueError(op)
    return act(y, at.get("act"))


def interpret(graph, x):
    """Reference execution in float64. Returns the graph outputs."""
    v = {}
    for n in graph.nodes:
        if n.op == "const":
            v[n.name] = n.attrs["value"].astype(np.float64)
        elif n.op == "input":
            v[n.name] = np.asarray(x, np.float64)
        else:
            v[n.name] = evaluate(n, [v[i] for i in n.inputs])
    return [v[o] for o in graph.outputs]
