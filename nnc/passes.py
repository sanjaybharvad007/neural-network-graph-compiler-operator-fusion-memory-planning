"""Graph rewrites. Each takes a graph and returns a new, equivalent one."""
import numpy as np

from .ir import Graph, Node, evaluate


def _rename(graph, mapping):
    """Redirect every use of a tensor in `mapping` to its replacement."""
    def final(name):
        while name in mapping:
            name = mapping[name]
        return name
    for n in graph.nodes:
        n.inputs = [final(i) for i in n.inputs]
    graph.outputs = [final(o) for o in graph.outputs]


def lower_batchnorm(graph):
    """batchnorm(x, gamma, beta, mean, var) -> affine(x, scale, shift).

    scale = gamma / sqrt(var + eps), shift = beta - mean * scale. The new
    parameters are written as arithmetic on constants; constant folding
    turns them into plain constants.
    """
    g, by = graph.copy(), graph.by_name()
    out = []
    for n in g.nodes:
        if n.op != "batchnorm" or any(by[i].op != "const" for i in n.inputs[1:]):
            out.append(n)
            continue
        gamma, beta, mean, var = (by[i].attrs["value"].astype(np.float64) for i in n.inputs[1:])
        inv = Node(n.name + "_inv", "const", value=(1.0 / np.sqrt(var + n.attrs["eps"])).astype(np.float32))
        scale = Node(n.name + "_scale", "mul", [n.inputs[1], inv.name])
        neg = Node(n.name + "_negmean", "const", value=(-mean).astype(np.float32))
        ms = Node(n.name + "_ms", "mul", [neg.name, scale.name])
        shift = Node(n.name + "_shift", "add", [n.inputs[2], ms.name])
        out += [inv, scale, neg, ms, shift, Node(n.name, "affine", [n.inputs[0], scale.name, shift.name])]
    g.nodes = out
    return g


def fold_constants(graph):
    """Evaluate every node whose inputs are all constants."""
    g = graph.copy()
    value = {}
    for n in g.nodes:
        if n.op == "const":
            value[n.name] = n.attrs["value"]
        elif n.op != "input" and n.inputs and all(i in value for i in n.inputs):
            v = evaluate(n, [value[i].astype(np.float64) for i in n.inputs]).astype(np.float32)
            n.op, n.inputs, n.attrs = "const", [], {"value": v}
            value[n.name] = v
    return g


def eliminate_dead(graph):
    """Drop every node that no graph output depends on."""
    g, by = graph.copy(), graph.by_name()
    live, stack = set(), list(g.outputs)
    while stack:
        name = stack.pop()
        if name not in live:
            live.add(name)
            stack += by[name].inputs
    g.nodes = [n for n in g.nodes if n.name in live or n.op == "input"]
    return g


def remove_identity(graph):
    g = graph.copy()
    mapping = {n.name: n.inputs[0] for n in g.nodes if n.op == "identity"}
    g.nodes = [n for n in g.nodes if n.op != "identity"]
    _rename(g, mapping)
    return g


def _key(n):
    if n.op == "const":
        v = n.attrs["value"]
        return ("const", v.shape, v.tobytes())
    return (n.op, tuple(n.inputs), tuple(sorted((k, repr(v)) for k, v in n.attrs.items())))


def eliminate_common_subexpressions(graph):
    """Two nodes with the same op, inputs and attributes compute the same
    value; keep the first. Inputs are renamed as we go, so chains collapse."""
    g = graph.copy()
    seen, mapping, out = {}, {}, []
    for n in g.nodes:
        n.inputs = [mapping.get(i, i) for i in n.inputs]
        if n.op == "input":
            out.append(n)
            continue
        k = _key(n)
        if k in seen:
            mapping[n.name] = seen[k]
        else:
            seen[k] = n.name
            out.append(n)
    g.nodes = out
    g.outputs = [mapping.get(o, o) for o in g.outputs]
    return g
