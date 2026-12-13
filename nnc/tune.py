"""Pick the unroll factor of each convolution by measuring it.

Each distinct convolution shape in the graph is compiled on its own, once
per candidate, and timed. The fastest candidate is used for every conv of
that shape.
"""
import time

import numpy as np

from . import codegen
from .ir import Graph

CANDIDATES = (1, 2, 3, 4, 8)


def best_time(fn, calls, repeats=5):
    best = np.inf
    for _ in range(repeats):
        t = time.perf_counter()
        for _ in range(calls):
            fn()
        best = min(best, (time.perf_counter() - t) / calls)
    return best


def signature(graph, node, shapes):
    return (shapes[node.inputs[0]], shapes[node.inputs[1]], node.attrs["stride"], node.attrs["pad"])


def tune(graph, candidates=CANDIDATES, budget=0.02):
    """Return ({conv name: unroll}, {signature: {candidate: seconds}})."""
    shapes, rng = graph.shapes(), np.random.default_rng(0)
    table, choice = {}, {}
    for n in graph.nodes:
        if n.op != "conv":
            continue
        sig = signature(graph, n, shapes)
        if sig not in table:
            in_shape, w_shape, stride, pad = sig
            g = Graph()
            g.outputs = [g.add("conv", [g.input(in_shape), g.const(rng.standard_normal(w_shape)),
                                        g.const(np.zeros(w_shape[3]))], stride=stride, pad=pad, act="relu")]
            times = {}
            for u in candidates:
                if u > 1 and u > in_shape[2]:
                    continue
                c = codegen.Compiled(g, unroll=u)
                c.inp[:] = rng.random(c.inp.size, dtype=np.float32)
                one = best_time(c.run_raw, 3, 1)
                times[u] = best_time(c.run_raw, max(3, int(budget / max(one, 1e-7))))
            table[sig] = times
        choice[n.name] = min(table[sig], key=table[sig].get)
    return choice, table
