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


def fold_affine(graph):
    """Merge an affine into the conv or dense next to it.

    After:  conv -> affine becomes one conv with w*scale and b*scale+shift.
            Needs the conv output to feed only the affine, and no activation
            between them.
    Before: affine -> conv becomes one conv with w scaled per input channel
            and a bias absorbing the shift. The shift can only be absorbed
            when pad == 0: with zero padding, border pixels see zeros where
            the unfolded network would see `shift`, so the result differs.
    """
    g = graph.copy()
    changed = True
    while changed:
        changed = False
        by, use = g.by_name(), g.consumers()
        for n in g.nodes:
            if n.op != "affine" or by[n.inputs[1]].op != "const" or by[n.inputs[2]].op != "const":
                continue
            scale = by[n.inputs[1]].attrs["value"].astype(np.float64)
            shift = by[n.inputs[2]].attrs["value"].astype(np.float64)
            src = by[n.inputs[0]]
            # --- after a conv or dense ---
            if (src.op in ("conv", "dense") and not src.attrs.get("act") and len(use[src.name]) == 1
                    and src.name not in g.outputs
                    and by[src.inputs[1]].op == "const" and by[src.inputs[2]].op == "const"):
                w = by[src.inputs[1]].attrs["value"].astype(np.float64) * scale
                b = by[src.inputs[2]].attrs["value"].astype(np.float64) * scale + shift
                wn = Node(n.name + "_w", "const", value=w.astype(np.float32))
                bn = Node(n.name + "_b", "const", value=b.astype(np.float32))
                merged = Node(n.name, src.op, [src.inputs[0], wn.name, bn.name], **dict(src.attrs, act=n.attrs.get("act")))
                i = g.nodes.index(n)
                g.nodes[i:i + 1] = [wn, bn, merged]
                g.nodes.remove(src)
                changed = True
                break
            # --- before a conv ---
            users = use[n.name]
            if (not n.attrs.get("act") and len(users) == 1 and users[0].op == "conv" and n.name not in g.outputs
                    and users[0].inputs[0] == n.name
                    and by[users[0].inputs[1]].op == "const" and by[users[0].inputs[2]].op == "const"
                    and (users[0].attrs["pad"] == 0 or not np.any(shift))):
                c = users[0]
                w0 = by[c.inputs[1]].attrs["value"].astype(np.float64)
                ic = w0.shape[2]
                sc, sh = np.broadcast_to(scale, (ic,)), np.broadcast_to(shift, (ic,))
                w = w0 * sc[None, None, :, None]
                b = by[c.inputs[2]].attrs["value"].astype(np.float64) + np.einsum("ijco,c->o", w0, sh)
                wn = Node(c.name + "_w", "const", value=w.astype(np.float32))
                bn = Node(c.name + "_b", "const", value=b.astype(np.float32))
                i = g.nodes.index(c)
                g.nodes[i:i + 1] = [wn, bn, Node(c.name, "conv", [n.inputs[0], wn.name, bn.name], **dict(c.attrs))]
                g.nodes.remove(n)
                changed = True
                break
    return g


FUSABLE = ("conv", "dense", "add", "affine")


def fuse_activations(graph):
    """op -> relu becomes one op with a built-in relu, when nothing else
    reads the op's output."""
    g = graph.copy()
    by, use = g.by_name(), g.consumers()
    mapping, drop = {}, set()
    for n in g.nodes:
        if n.op != "relu":
            continue
        src = by[n.inputs[0]]
        if src.op in FUSABLE and not src.attrs.get("act") and len(use[src.name]) == 1 and src.name not in g.outputs:
            src.attrs["act"] = "relu"
            mapping[n.name] = src.name
            drop.add(n.name)
    g.nodes = [n for n in g.nodes if n.name not in drop]
    _rename(g, mapping)
    return g


LEVELS = {
    0: [lower_batchnorm, fold_constants],
    1: [lower_batchnorm, fold_constants, eliminate_dead, remove_identity, eliminate_common_subexpressions, eliminate_dead],
    2: [lower_batchnorm, fold_constants, eliminate_dead, remove_identity, eliminate_common_subexpressions,
        fold_affine, eliminate_dead],
    3: [lower_batchnorm, fold_constants, eliminate_dead, remove_identity, eliminate_common_subexpressions,
        fold_affine, fuse_activations, eliminate_common_subexpressions, eliminate_dead],
}
LEVEL_NAMES = {0: "lowered only", 1: "+ dead code, identity, duplicates", 2: "+ batch-norm folding", 3: "+ activation fusion"}


def optimize(graph, level=3):
    """Level 0 only makes the graph compilable (batch norm lowered, constant
    arithmetic folded). Each further level adds passes."""
    for p in LEVELS[level]:
        graph = p(graph)
    return graph
