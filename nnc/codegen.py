"""Generate one C function for a graph, compile it, and call it.

Every loop bound, stride and offset is a literal in the generated code, so
the C compiler specializes each layer. Weights are passed in as one flat
array; activations live in one arena laid out by the memory planner.

Two convolution schedules:
  dot   for each output channel, one running sum over the input patch.
        The compiler may not reorder a floating-point sum, so this stays
        scalar.
  axpy  for each input value, add value * weights to all output channels at
        once. Every output channel has its own sum, nothing is reordered,
        and the inner loop vectorizes.
"""
import ctypes
import hashlib
import pathlib
import subprocess
import tempfile

import numpy as np

from . import memplan

CFLAGS = ["-O3", "-march=native", "-fPIC", "-shared"]


def _act(expr, kind):
    return f"({expr}) > 0.0f ? ({expr}) : 0.0f" if kind == "relu" else expr


def _axpy_inner(ic, oc, u):
    """The loop over input channels, `u` of them per pass.

    With u = 1 each pass does acc[o] += x * w[o]: one multiply-add per output
    channel, and the next pass has to wait for acc to be written and read
    back. With u = 4 each pass adds four products to acc before storing it,
    so four times the work goes through each round trip.
    """
    main = (ic // u) * u
    lines = []
    if main:
        xs = " ".join(f"float x{j} = xp[c + {j}];" for j in range(u))
        ws = " ".join(f"const float *w{j} = wp + (c + {j}) * {oc};" for j in range(u))
        terms = " + ".join(f"x{j} * w{j}[o]" for j in range(u))
        lines.append(f"          for (int c = 0; c < {main}; c += {u}) {{ {xs} {ws} for (int o = 0; o < {oc}; o++) acc[o] += {terms}; }}")
    if main < ic:
        lines.append(f"          for (int c = {main}; c < {ic}; c++) {{ float xv = xp[c]; for (int o = 0; o < {oc}; o++) acc[o] += xv * wp[c * {oc} + o]; }}")
    return lines


def generate(graph, plan, schedule="axpy", unroll=1):
    """Return (C source, flat weights array).

    `unroll` is the number of input channels per pass in the axpy schedule:
    one number for every conv, or a dict from conv name to number.
    """
    shapes, by = graph.shapes(), graph.by_name()
    weights, woff = [], {}

    def param(name, transform=None):
        key = (name, transform)
        if key not in woff:
            v = by[name].attrs["value"]
            if transform == "ockkic":
                v = np.ascontiguousarray(v.transpose(3, 0, 1, 2))
            elif transform == "mn":
                v = np.ascontiguousarray(v.T)
            woff[key] = sum(w.size for w in weights)
            weights.append(v.astype(np.float32).ravel())
        return f"(W + {woff[key]})"

    def buf(name):
        return "in" if by[name].op == "input" else f"(A + {plan['offsets'][name] // 4})"

    L = ["#include <string.h>", "",
         "void run(const float *restrict W, const float *restrict in, float *restrict A, float *restrict out) {"]
    for n in graph.nodes:
        if n.op in ("const", "input"):
            continue
        a = n.attrs.get("act")
        y, shp = buf(n.name), shapes[n.name]
        size = int(np.prod(shp))
        L.append(f"  /* {n.name}: {n.op}{'+relu' if a else ''} -> {shp} */")
        L.append("  {")
        if n.op == "conv":
            h, w, ic = shapes[n.inputs[0]]
            oh, ow, oc = shp
            k, st, p = shapes[n.inputs[1]][0], n.attrs["stride"], n.attrs["pad"]
            L.append(f"    const float *x = {buf(n.inputs[0])}; float *y = {y}; const float *b = {param(n.inputs[2])};")
            if schedule == "axpy":
                L += [f"    const float *w = {param(n.inputs[1])};",
                      f"    for (int oy = 0; oy < {oh}; oy++) for (int ox = 0; ox < {ow}; ox++) {{",
                      f"      float acc[{oc}];",
                      f"      for (int o = 0; o < {oc}; o++) acc[o] = b[o];",
                      f"      for (int ky = 0; ky < {k}; ky++) {{ int iy = oy * {st} + ky - {p}; if (iy < 0 || iy >= {h}) continue;",
                      f"        for (int kx = 0; kx < {k}; kx++) {{ int ix = ox * {st} + kx - {p}; if (ix < 0 || ix >= {w}) continue;",
                      f"          const float *xp = x + (iy * {w} + ix) * {ic}; const float *wp = w + (ky * {k} + kx) * {ic * oc};",
                      *_axpy_inner(ic, oc, unroll.get(n.name, 1) if isinstance(unroll, dict) else unroll),
                      "        } }",
                      f"      float *yp = y + (oy * {ow} + ox) * {oc};",
                      f"      for (int o = 0; o < {oc}; o++) yp[o] = {_act('acc[o]', a)};",
                      "    }"]
            else:
                L += [f"    const float *w = {param(n.inputs[1], 'ockkic')};",
                      f"    for (int oy = 0; oy < {oh}; oy++) for (int ox = 0; ox < {ow}; ox++) for (int o = 0; o < {oc}; o++) {{",
                      "      float s = b[o];",
                      f"      for (int ky = 0; ky < {k}; ky++) {{ int iy = oy * {st} + ky - {p}; if (iy < 0 || iy >= {h}) continue;",
                      f"        for (int kx = 0; kx < {k}; kx++) {{ int ix = ox * {st} + kx - {p}; if (ix < 0 || ix >= {w}) continue;",
                      f"          const float *xp = x + (iy * {w} + ix) * {ic}; const float *wp = w + ((o * {k} + ky) * {k} + kx) * {ic};",
                      f"          for (int c = 0; c < {ic}; c++) s += xp[c] * wp[c];",
                      "        } }",
                      f"      y[(oy * {ow} + ox) * {oc} + o] = {_act('s', a)};",
                      "    }"]
        elif n.op == "dense":
            m_in, m_out = shapes[n.inputs[1]]
            L += [f"    const float *x = {buf(n.inputs[0])}; float *y = {y}; const float *w = {param(n.inputs[1])}; const float *b = {param(n.inputs[2])};",
                  f"    float acc[{m_out}];",
                  f"    for (int o = 0; o < {m_out}; o++) acc[o] = b[o];",
                  f"    for (int i = 0; i < {m_in}; i++) {{ float xv = x[i]; for (int o = 0; o < {m_out}; o++) acc[o] += xv * w[i * {m_out} + o]; }}",
                  f"    for (int o = 0; o < {m_out}; o++) y[o] = {_act('acc[o]', a)};"]
        elif n.op == "affine":
            c = shp[-1]
            L += [f"    const float *x = {buf(n.inputs[0])}; float *y = {y}; const float *s = {param(n.inputs[1])}; const float *t = {param(n.inputs[2])};",
                  f"    for (int i = 0; i < {size // c}; i++) for (int c = 0; c < {c}; c++) {{ float v = x[i * {c} + c] * s[c] + t[c]; y[i * {c} + c] = {_act('v', a)}; }}"]
        elif n.op == "add":
            if shapes[n.inputs[0]] != shp or shapes[n.inputs[1]] != shp:
                raise NotImplementedError("add with broadcasting at run time")
            L += [f"    const float *x = {buf(n.inputs[0])}; const float *z = {buf(n.inputs[1])}; float *y = {y};",
                  f"    for (int i = 0; i < {size}; i++) {{ float v = x[i] + z[i]; y[i] = {_act('v', a)}; }}"]
        elif n.op == "relu":
            L += [f"    const float *x = {buf(n.inputs[0])}; float *y = {y};",
                  f"    for (int i = 0; i < {size}; i++) y[i] = x[i] > 0.0f ? x[i] : 0.0f;"]
        elif n.op == "identity":
            L += [f"    memmove({y}, {buf(n.inputs[0])}, {size} * sizeof(float));"]
        elif n.op == "maxpool":
            h, w, c = shapes[n.inputs[0]]
            oh, ow, _ = shp
            L += [f"    const float *x = {buf(n.inputs[0])}; float *y = {y};",
                  f"    for (int oy = 0; oy < {oh}; oy++) for (int ox = 0; ox < {ow}; ox++) for (int c = 0; c < {c}; c++) {{",
                  f"      const float *p = x + ((oy * 2) * {w} + ox * 2) * {c} + c;",
                  f"      float m = p[0]; if (p[{c}] > m) m = p[{c}]; if (p[{w * c}] > m) m = p[{w * c}]; if (p[{w * c + c}] > m) m = p[{w * c + c}];",
                  f"      y[(oy * {ow} + ox) * {c} + c] = m;",
                  "    }"]
        elif n.op == "gap":
            h, w, c = shapes[n.inputs[0]]
            L += [f"    const float *x = {buf(n.inputs[0])}; float *y = {y};",
                  f"    float acc[{c}];",
                  f"    for (int c = 0; c < {c}; c++) acc[c] = 0.0f;",
                  f"    for (int i = 0; i < {h * w}; i++) for (int c = 0; c < {c}; c++) acc[c] += x[i * {c} + c];",
                  f"    for (int c = 0; c < {c}; c++) y[c] = acc[c] * {1.0 / (h * w)!r}f;"]
        else:
            raise NotImplementedError(n.op)
        L.append("  }")
    o = graph.outputs[0]
    L.append(f"  memcpy(out, {buf(o)}, {int(np.prod(shapes[o]))} * sizeof(float));")
    L.append("}")
    flat = np.concatenate(weights) if weights else np.zeros(1, np.float32)
    return "\n".join(L) + "\n", flat


def aligned(nbytes, boundary=64):
    raw = np.zeros(nbytes + boundary, np.uint8)
    off = (-raw.ctypes.data) % boundary
    return raw[off:off + nbytes].view(np.float32)


class Compiled:
    """A compiled graph. Call it with one input array."""

    def __init__(self, graph, strategy="greedy_size", inplace=True, schedule="axpy", unroll=1, cc="gcc", keep=None):
        self.graph = graph
        self.plan = memplan.plan(graph, strategy, inplace)
        self.source, w = generate(graph, self.plan, schedule, unroll)
        self.weights = aligned(4 * w.size)
        self.weights[:] = w
        self.arena = aligned(max(self.plan["total"], 64))
        shapes = graph.shapes()
        self.in_shape = next(shapes[n.name] for n in graph.nodes if n.op == "input")
        self.out_shape = shapes[graph.outputs[0]]
        self.out = aligned(4 * int(np.prod(self.out_shape)))
        self.inp = aligned(4 * int(np.prod(self.in_shape)))
        d = pathlib.Path(keep) if keep else pathlib.Path(tempfile.mkdtemp(prefix="nnc_"))
        d.mkdir(parents=True, exist_ok=True)
        tag = hashlib.sha1(self.source.encode()).hexdigest()[:12]
        src, lib = d / f"net_{tag}.c", d / f"net_{tag}.so"
        src.write_text(self.source)
        subprocess.run([cc, *CFLAGS, "-o", str(lib), str(src)], check=True)
        self._lib = ctypes.CDLL(str(lib))
        p = ctypes.c_void_p
        self._lib.run.argtypes = [p, p, p, p]
        self._args = [a.ctypes.data_as(p) for a in (self.weights, self.inp, self.arena, self.out)]

    def __call__(self, x):
        self.inp[:] = np.asarray(x, np.float32).ravel()
        self._lib.run(*self._args)
        return self.out.reshape(self.out_shape).copy()

    def run_raw(self):
        """Run on whatever is in the input buffer, without copying."""
        self._lib.run(*self._args)
