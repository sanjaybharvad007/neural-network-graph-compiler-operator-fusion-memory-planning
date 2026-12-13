"""Run every experiment and write results/results.json.

    python3 scripts/run_experiments.py [--only passes,latency,memory,fuzz,tuning]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nnc import codegen, ir, memplan, models, passes, tune  # noqa: E402

RNG = np.random.default_rng(0)
_tuned = {}


def spread(v):
    v = [float(x) for x in v]
    return {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}


def rel_diff(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / max(1.0, np.abs(b).max()))


def tuned_choice(graph):
    """Tune once per convolution shape across the whole run."""
    shapes = graph.shapes()
    choice = {}
    for n in graph.nodes:
        if n.op == "conv":
            sig = tune.signature(graph, n, shapes)
            if sig not in _tuned:
                _tuned.update(tune.tune(graph)[1])
            choice[n.name] = min(_tuned[sig], key=_tuned[sig].get)
    return choice


def exp_passes():
    """What each optimization level does to the graph, and whether the
    result still computes the same thing."""
    out = {}
    for name, make in models.ZOO.items():
        g = make()
        x = RNG.random(g.shapes()["input"])
        ref = ir.interpret(g, x)[0]
        rows = [{"level": "as exported", "nodes": g.count(), "ops": g.op_counts(), "max_rel_diff": 0.0}]
        for lv in range(4):
            o = passes.optimize(g, lv)
            rows.append({"level": passes.LEVEL_NAMES[lv], "nodes": o.count(), "ops": o.op_counts(),
                         "max_rel_diff": rel_diff(ir.interpret(o, x)[0], ref)})
        out[name] = rows
    return out


def exp_latency(rounds=5):
    """Milliseconds per image, one thread, for each level and schedule,
    against PyTorch and the numpy interpreter."""
    import torch
    from nnc import torch_ref
    out = {}
    for name, make in models.ZOO.items():
        g = make()
        x = RNG.random(g.shapes()["input"])
        ref = ir.interpret(g, x)[0]
        variants = {}
        for lv in range(4):
            o = passes.optimize(g, lv)
            for sched, kw in (("dot", {"schedule": "dot"}), ("axpy", {"unroll": 1}), ("tuned", {"unroll": tuned_choice(o)})):
                t = time.perf_counter()
                c = codegen.Compiled(o, **kw)
                secs = time.perf_counter() - t
                variants[f"L{lv} {sched}"] = {"fn": c.run_raw, "diff": rel_diff(c(x), ref), "compile_s": secs,
                                             "c_lines": c.source.count("\n"), "arena": c.plan["total"]}
        o3 = passes.optimize(g, 3)
        c = codegen.Compiled(o3, strategy="naive", inplace=False, unroll=tuned_choice(o3))
        variants["L3 tuned, no buffer sharing"] = {"fn": c.run_raw, "diff": rel_diff(c(x), ref), "arena": c.plan["total"]}
        xt = torch_ref.to_tensor(x)
        f0, f3 = torch_ref.build(g), torch_ref.build(o3)
        with torch.no_grad():
            variants["PyTorch, exported graph"] = {"fn": lambda: f0(xt), "diff": rel_diff(f0(xt).numpy(), ref)}
            variants["PyTorch, optimized graph"] = {"fn": lambda: f3(xt), "diff": rel_diff(f3(xt).numpy(), ref)}
            times = {k: [] for k in variants}
            for _ in range(rounds):
                for k, v in variants.items():
                    one = tune.best_time(v["fn"], 2, 1)
                    times[k].append(1e3 * tune.best_time(v["fn"], max(3, int(0.05 / one))))
        t = time.perf_counter()
        ir.interpret(g, x)
        interp = 1e3 * (time.perf_counter() - t)
        out[name] = {"interpreter_ms": interp,
                     "rows": [dict({kk: vv for kk, vv in v.items() if kk != "fn"}, variant=k, ms=spread(times[k]))
                              for k, v in variants.items()]}
    return out


def exp_memory():
    """Arena size under each planning strategy, against the lower bound."""
    out = {}
    for name, make in models.ZOO.items():
        rows = []
        for lv in (0, 3):
            o = passes.optimize(make(), lv)
            for strategy in ("naive", "first_fit", "greedy_size"):
                for inplace in (False, True):
                    p = memplan.plan(o, strategy, inplace)
                    rows.append({"level": lv, "strategy": strategy, "inplace": inplace, "bytes": p["total"],
                                 "bound": p["bound"], "buffers": p["buffers"], "valid": memplan.check(o, p, inplace)})
        out[name] = rows
    return out


def exp_fuzz(graphs=300, compiled=60):
    """Random graphs: do the passes, the planner and the generated code
    all agree with the reference interpreter?"""
    tol = 1e-4
    r = {"graphs": graphs, "pass_checks": 0, "pass_failures": 0, "compiled_checks": 0, "compiled_failures": 0,
         "plan_checks": 0, "plan_failures": 0, "worst_pass_diff": 0.0, "worst_compiled_diff": 0.0,
         "nodes_before": 0, "nodes_after": 0, "over_bound": {"first_fit": [], "greedy_size": []}}
    for seed in range(graphs):
        g = models.random_graph(seed)
        x = RNG.random((8, 8, 4))
        ref = ir.interpret(g, x)[0]
        for lv in range(4):
            o = passes.optimize(g, lv)
            d = rel_diff(ir.interpret(o, x)[0], ref)
            r["pass_checks"] += 1
            r["pass_failures"] += d > tol
            r["worst_pass_diff"] = max(r["worst_pass_diff"], d)
        r["nodes_before"] += g.count()
        r["nodes_after"] += o.count()
        for strategy in ("naive", "first_fit", "greedy_size"):
            for inplace in (False, True):
                p = memplan.plan(o, strategy, inplace)
                r["plan_checks"] += 1
                r["plan_failures"] += not memplan.check(o, p, inplace)
                if strategy != "naive" and inplace and p["bound"]:
                    r["over_bound"][strategy].append(p["total"] / p["bound"])
        if seed < compiled:
            for k, (lv, strategy, inplace, kw) in enumerate([(3, "greedy_size", True, {"unroll": 4}), (3, "first_fit", False, {"unroll": 1}),
                                                             (0, "greedy_size", True, {"schedule": "dot"}), (1, "naive", True, {"unroll": 8})]):
                c = codegen.Compiled(passes.optimize(g, lv), strategy=strategy, inplace=inplace, **kw)
                d = rel_diff(c(x), ref)
                r["compiled_checks"] += 1
                r["compiled_failures"] += d > tol
                r["worst_compiled_diff"] = max(r["worst_compiled_diff"], d)
    for k, v in r["over_bound"].items():
        v = np.array(v)
        r["over_bound"][k] = {"mean": float(v.mean()), "max": float(v.max()), "at_bound_percent": 100 * float(np.mean(v <= 1.0 + 1e-9))}
    return {k: (int(v) if isinstance(v, (np.integer, np.bool_)) else v) for k, v in r.items()}


def exp_tuning():
    """Time of each convolution shape under each unroll factor."""
    rows = []
    seen = set()
    for name in ("resnet14", "vgg6"):
        o = passes.optimize(models.ZOO[name](), 3)
        tuned_choice(o)
        shapes = o.shapes()
        for n in o.nodes:
            if n.op == "conv":
                sig = tune.signature(o, n, shapes)
                if sig in seen:
                    continue
                seen.add(sig)
                (h, w, ic), (k, _, _, oc), stride, _ = sig
                macs = (h // stride) * (w // stride) * k * k * ic * oc
                rows.append({"model": name, "input": [h, w, ic], "kernel": k, "out_channels": oc, "stride": stride, "macs": macs,
                             "gmacs": {str(u): macs / t / 1e9 for u, t in _tuned[sig].items()},
                             "best": min(_tuned[sig], key=_tuned[sig].get)})
    return {"rows": rows}


EXPERIMENTS = {"passes": exp_passes, "tuning": exp_tuning, "latency": exp_latency, "memory": exp_memory, "fuzz": exp_fuzz}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "results.json"))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    results = json.loads(out.read_text()) if out.exists() and args.only else {}
    for name, fn in EXPERIMENTS.items():
        if args.only and name not in args.only.split(","):
            continue
        t = time.time()
        results[name] = fn()
        print(f"{name}: {time.time() - t:.1f}s", flush=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
