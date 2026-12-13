"""Decide where each activation tensor lives in one shared block of memory.

A tensor is needed from the step that produces it to the last step that
reads it. Two tensors whose lifetimes do not overlap can share bytes.
"""
import numpy as np

ALIGN = 64
INPLACE = ("relu", "affine", "add")  # may write over their first input


def _round(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def lifetimes(graph, inplace=False):
    """Return (buffers, owner).

    buffers: list of dicts {size, first, last, tensors}
    owner:   tensor name -> index into buffers
    With `inplace`, an elementwise op reuses its input's buffer when that
    input is not read again and is not a graph input or output.
    """
    shapes = graph.shapes()
    steps = [n for n in graph.nodes if n.op != "const"]
    index = {n.name: i for i, n in enumerate(steps)}
    last = dict(index)
    for n in steps:
        for i in n.inputs:
            if i in last:
                last[i] = max(last[i], index[n.name])
    for o in graph.outputs:
        last[o] = len(steps)
    by = graph.by_name()
    buffers, owner = [], {}
    for n in steps:
        size = _round(4 * int(np.prod(shapes[n.name])))
        src = n.inputs[0] if n.inputs else None
        if (inplace and n.op in INPLACE and src in owner and by[src].op != "input"
                and last[src] == index[n.name] and src not in graph.outputs
                and shapes[src] == shapes[n.name] and n.inputs.count(src) == 1):
            b = owner[src]
            buffers[b]["last"] = max(buffers[b]["last"], last[n.name])
            buffers[b]["tensors"].append(n.name)
            owner[n.name] = b
            last[src] = max(last[src], last[n.name])
            continue
        owner[n.name] = len(buffers)
        buffers.append({"size": size, "first": index[n.name], "last": last[n.name], "tensors": [n.name]})
    return buffers, owner


def lower_bound(buffers):
    """No plan can use less than the most bytes alive at one step."""
    if not buffers:
        return 0
    end = max(b["last"] for b in buffers) + 1
    live = np.zeros(end + 1, np.int64)
    for b in buffers:
        live[b["first"]:b["last"] + 1] += b["size"]
    return int(live.max())


def _place(order, buffers):
    """Give each buffer, in `order`, the lowest offset that does not collide
    with an already placed buffer alive at the same time."""
    offset = {}
    for i in order:
        b = buffers[i]
        busy = sorted((offset[j], offset[j] + buffers[j]["size"]) for j in offset
                      if not (buffers[j]["last"] < b["first"] or b["last"] < buffers[j]["first"]))
        at = 0
        for lo, hi in busy:
            if at + b["size"] <= lo:
                break
            at = max(at, hi)
        offset[i] = at
    return offset


def plan(graph, strategy="greedy_size", inplace=True):
    """Return {offsets: tensor -> byte offset, total: arena bytes, bound, buffers}.

    naive        every tensor gets its own bytes
    first_fit    place tensors in the order they are produced
    greedy_size  place the largest tensors first (the heuristic TFLite uses)
    """
    buffers, owner = lifetimes(graph, inplace)
    n = len(buffers)
    if strategy == "naive":
        offset, at = {}, 0
        for i in range(n):
            offset[i] = at
            at += buffers[i]["size"]
    elif strategy == "first_fit":
        offset = _place(range(n), buffers)
    elif strategy == "greedy_size":
        offset = _place(sorted(range(n), key=lambda i: (-buffers[i]["size"], buffers[i]["first"])), buffers)
    else:
        raise ValueError(strategy)
    total = max((offset[i] + buffers[i]["size"] for i in range(n)), default=0)
    return {"offsets": {t: offset[b] for t, b in owner.items()}, "total": int(total),
            "bound": lower_bound(buffers), "buffers": n}


def check(graph, result, inplace):
    """True if no two tensors alive at the same step overlap in memory."""
    buffers, owner = lifetimes(graph, inplace)
    off = {b: result["offsets"][buffers[b]["tensors"][0]] for b in range(len(buffers))}
    for i in range(len(buffers)):
        for j in range(i):
            a, b = buffers[i], buffers[j]
            if a["last"] < b["first"] or b["last"] < a["first"]:
                continue
            if off[i] < off[j] + b["size"] and off[j] < off[i] + a["size"]:
                return False
    return True
