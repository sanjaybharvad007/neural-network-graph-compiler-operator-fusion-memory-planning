"""Networks to compile, built the way a training framework exports them:
with batch norm, dropout left in as identity, an unused auxiliary head, a
duplicated activation, and input normalization as separate arithmetic.
Weights are random (He initialization); the experiments measure
correctness against the reference interpreter and speed, not accuracy.
"""
import numpy as np

from .ir import Graph


def _conv(g, rng, x, ic, oc, k=3, stride=1):
    w = rng.standard_normal((k, k, ic, oc)) * np.sqrt(2.0 / (k * k * ic))
    return g.add("conv", [x, g.const(w), g.const(np.zeros(oc))], stride=stride, pad=k // 2, act=None)


def _bn(g, rng, x, c):
    return g.add("batchnorm", [x, g.const(rng.uniform(0.7, 1.3, c)), g.const(rng.uniform(-0.2, 0.2, c)),
                               g.const(rng.uniform(-0.3, 0.3, c)), g.const(rng.uniform(0.6, 1.5, c))], eps=1e-5)


def _normalize(g, x):
    """(x - mean) / std written as exported arithmetic on constants."""
    mean, std = g.const([0.49, 0.48, 0.45]), g.const([0.25, 0.24, 0.26])
    inv = g.add("mul", [g.const([1.0, 1.0, 1.0]), g.const(1.0 / np.array([0.25, 0.24, 0.26]))])
    shift = g.add("mul", [g.add("mul", [mean, g.const([-1.0, -1.0, -1.0])]), inv])
    del std
    return g.add("affine", [x, inv, shift], act=None)


def _head(g, rng, x, c, classes=10):
    w = rng.standard_normal((c, classes)) * np.sqrt(1.0 / c)
    return g.add("dense", [g.add("gap", [x]), g.const(w), g.const(np.zeros(classes))], act=None)


def resnet(blocks=2, widths=(16, 32, 64), size=32, seed=0):
    """A CIFAR-style residual network: 6*blocks + 2 weighted layers."""
    rng, g = np.random.default_rng(seed), Graph()
    x = _normalize(g, g.input((size, size, 3)))
    x = g.add("relu", [_bn(g, rng, _conv(g, rng, x, 3, widths[0]), widths[0])])
    c, aux = widths[0], None
    for s, wd in enumerate(widths):
        for b in range(blocks):
            stride = 2 if (s > 0 and b == 0) else 1
            y = g.add("relu", [_bn(g, rng, _conv(g, rng, x, c, wd, 3, stride), wd)])
            y = g.add("identity", [y])  # dropout at inference
            y = _bn(g, rng, _conv(g, rng, y, wd, wd), wd)
            if stride != 1 or c != wd:
                sc = _bn(g, rng, _conv(g, rng, x, c, wd, 1, stride), wd)
            else:
                sc = x
            x = g.add("relu", [g.add("add", [y, sc])])
            again = g.add("relu", [x])  # a second relu some exporters leave behind
            x, c = again, wd
        if s == 1:
            aux = _head(g, rng, x, c)  # auxiliary training head, unused at inference
    g.outputs = [_head(g, rng, x, c)]
    del aux
    return g


def vgg(widths=(32, 64, 128), size=32, seed=0):
    """Plain stacked convolutions with pooling: no branches."""
    rng, g = np.random.default_rng(seed), Graph()
    x = _normalize(g, g.input((size, size, 3)))
    c = 3
    for i, wd in enumerate(widths):
        for _ in range(2):
            x = g.add("relu", [_bn(g, rng, _conv(g, rng, x, c, wd), wd)])
            x = g.add("identity", [x])
            c = wd
        if i < len(widths) - 1:
            x = g.add("maxpool", [x])
    g.outputs = [_head(g, rng, x, c)]
    return g


def random_graph(seed, steps=14):
    """A random valid graph for fuzzing the passes and the code generator."""
    rng, g = np.random.default_rng(seed), Graph()
    shapes = {}

    def put(name, shape):
        shapes[name] = shape
        return name

    live = [put(g.input((8, 8, 4)), (8, 8, 4))]
    for _ in range(steps):
        x = live[int(rng.integers(len(live)))]
        h, w, c = shapes[x]
        op = rng.choice(["conv", "conv", "bn", "relu", "relu", "identity", "affine", "add", "pool", "dup"])
        if op == "conv":
            k, st = int(rng.choice([1, 3])), int(rng.choice([1, 1, 2]))
            oc = int(rng.choice([3, 4, 8]))
            if (h + 2 * (k // 2) - k) // st + 1 < 1:
                continue
            n = _conv(g, rng, x, c, oc, k, st)
            live.append(put(n, ((h + 2 * (k // 2) - k) // st + 1, (w + 2 * (k // 2) - k) // st + 1, oc)))
        elif op == "bn":
            live.append(put(_bn(g, rng, x, c), (h, w, c)))
        elif op in ("relu", "identity"):
            live.append(put(g.add(op, [x]), (h, w, c)))
        elif op == "dup":  # the same op on the same input, twice
            live.append(put(g.add("relu", [x]), (h, w, c)))
            live.append(put(g.add("relu", [x]), (h, w, c)))
        elif op == "affine":
            sh = rng.uniform(-0.5, 0.5, c) if rng.random() < 0.7 else np.zeros(c)
            live.append(put(g.add("affine", [x, g.const(rng.uniform(0.5, 1.5, c)), g.const(sh)], act=None), (h, w, c)))
        elif op == "add":
            same = [t for t in live if shapes[t] == (h, w, c)]
            live.append(put(g.add("add", [x, same[int(rng.integers(len(same)))]], act=None), (h, w, c)))
        elif op == "pool" and h >= 2 and w >= 2:
            live.append(put(g.add("maxpool", [x]), (h // 2, w // 2, c)))
    g.outputs = [_head(g, rng, live[-1], shapes[live[-1]][2], classes=5)]
    return g


ZOO = {
    "resnet8": lambda: resnet(1),
    "resnet14": lambda: resnet(2),
    "resnet20": lambda: resnet(3),
    "vgg6": lambda: vgg(),
}
