"""Run a graph with PyTorch, as an outside check and a speed baseline."""
import warnings

import numpy as np
import torch
import torch.nn.functional as F


def build(graph):
    """Return a traced single-thread PyTorch function for the graph."""
    consts = {n.name: torch.from_numpy(n.attrs["value"]) for n in graph.nodes if n.op == "const"}
    conv_w = {}
    for n in graph.nodes:
        if n.op == "conv":
            conv_w[n.name] = consts[n.inputs[1]].permute(3, 2, 0, 1).contiguous()  # [oc, ic, k, k]

    def ch(t):  # per-channel constant broadcast over [1, C, H, W]
        return t.reshape(1, -1, 1, 1) if t.dim() == 1 else t

    def fn(x):  # x: [1, C, H, W]
        v = dict(consts)
        for n in graph.nodes:
            a = [v[i] for i in n.inputs]
            if n.op == "input":
                y = x
            elif n.op == "const":
                continue
            elif n.op == "conv":
                y = F.conv2d(a[0], conv_w[n.name], a[2], stride=n.attrs["stride"], padding=n.attrs["pad"])
            elif n.op == "dense":
                y = a[0] @ a[1] + a[2]
            elif n.op == "batchnorm":
                y = F.batch_norm(a[0], a[3], a[4], a[1], a[2], False, 0.0, n.attrs["eps"])
            elif n.op == "affine":
                y = a[0] * ch(a[1]) + ch(a[2])
            elif n.op == "add":
                y = a[0] + a[1] if a[1].dim() != 1 or a[0].dim() == 1 else a[0] + ch(a[1])
            elif n.op == "mul":
                y = a[0] * a[1]
            elif n.op == "relu":
                y = torch.relu(a[0])
            elif n.op == "identity":
                y = a[0]
            elif n.op == "maxpool":
                y = F.max_pool2d(a[0], 2)
            elif n.op == "gap":
                y = a[0].mean(dim=(2, 3)).reshape(-1)
            else:
                raise ValueError(n.op)
            v[n.name] = torch.relu(y) if n.attrs.get("act") == "relu" else y
        return v[graph.outputs[0]]

    shape = next(n.attrs["shape"] for n in graph.nodes if n.op == "input")
    example = torch.zeros(1, shape[2], shape[0], shape[1])
    torch.set_num_threads(1)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.jit.trace(fn, example, check_trace=False)


def to_tensor(x):
    return torch.from_numpy(np.ascontiguousarray(np.asarray(x, np.float32).transpose(2, 0, 1)[None]))
