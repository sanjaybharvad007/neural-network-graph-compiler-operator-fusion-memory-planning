"""Compile one network and show each stage.

    python3 scripts/compile_demo.py --model resnet14 [--emit build/]
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from nnc import codegen, ir, memplan, models, passes, tune  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="resnet14", choices=list(models.ZOO))
ap.add_argument("--emit", default=None, help="folder to keep the generated C file in")
args = ap.parse_args()

g = models.ZOO[args.model]()
x = np.random.default_rng(0).random(g.shapes()["input"])
ref = ir.interpret(g, x)[0]
print(f"{args.model}: {g.count()} nodes as exported")
for level in range(4):
    o = passes.optimize(g, level)
    print(f"  level {level} ({passes.LEVEL_NAMES[level]}): {o.count()} nodes")
print("  ops:", o.op_counts())
naive, best = memplan.plan(o, "naive", False), memplan.plan(o, "greedy_size", True)
print(f"memory: {naive['total'] // 1024} kB without sharing -> {best['total'] // 1024} kB planned (lower bound {best['bound'] // 1024} kB)")
choice, _ = tune.tune(o)
c = codegen.Compiled(o, unroll=choice, keep=args.emit)
err = np.abs(c(x) - ref).max() / max(1.0, np.abs(ref).max())
print(f"generated {c.source.count(chr(10))} lines of C; unroll factors used: {sorted(set(choice.values()))}")
print(f"largest relative difference from the reference interpreter: {err:.1e}")
print(f"latency: {1e3 * tune.best_time(c.run_raw, 50):.3f} ms per image, one thread")
