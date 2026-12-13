"""Draw the figures and tables from results/results.json."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
})
MODELS = list(R["latency"])


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ms(model, variant):
    return next(r for r in R["latency"][model]["rows"] if r["variant"] == variant)["ms"]


def grouped(ax, series, ylabel, fmt, log=False):
    n, width = len(series), 0.8 / len(series)
    for i, (label, color, values) in enumerate(series):
        xs = np.arange(len(MODELS)) + (i - (n - 1) / 2) * width
        ax.bar(xs, values, width * 0.9, color=color, label=label)
        for x, v in zip(xs, values):
            ax.text(x, v * (1.06 if log else 1) + (0 if log else max(values) * 0.01), fmt(v), ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if log:
        ax.set_yscale("log")


def fig_latency():
    fig, ax = plt.subplots(figsize=(9, 4.2))
    grouped(ax, [("passes only (dot schedule)", REF, [ms(m, "L3 dot")["median"] for m in MODELS]),
                 ("+ vectorizable schedule", YELLOW, [ms(m, "L3 axpy")["median"] for m in MODELS]),
                 ("+ tuned unrolling", BLUE, [ms(m, "L3 tuned")["median"] for m in MODELS]),
                 ("PyTorch, one thread", ORANGE, [ms(m, "PyTorch, optimized graph")["median"] for m in MODELS])],
            "milliseconds per image (log scale)", lambda v: f"{v:.2f}", log=True)
    ax.set_title("Latency of the generated code, one thread")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    save(fig, "fig1_latency.png")


def fig_passes():
    fig, ax = plt.subplots(figsize=(9, 3.8))
    levels = [r["level"] for r in R["passes"][MODELS[0]]]
    colors = [REF, "#b9d4f5", "#7fb0ec", BLUE, "#0f4fa0"]
    grouped(ax, [(lv, c, [R["passes"][m][i]["nodes"] for m in MODELS]) for i, (lv, c) in enumerate(zip(levels, colors))],
            "nodes executed at run time", lambda v: f"{v:.0f}")
    ax.set_title("Graph size after each optimization level")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    save(fig, "fig2_passes.png")


def mem(model, strategy, inplace, level=3):
    return next(r for r in R["memory"][model] if r["strategy"] == strategy and r["inplace"] == inplace and r["level"] == level)


def fig_memory():
    fig, ax = plt.subplots(figsize=(9, 3.8))
    grouped(ax, [("one buffer per tensor", REF, [mem(m, "naive", False)["bytes"] / 1024 for m in MODELS]),
                 ("+ in-place ops", YELLOW, [mem(m, "naive", True)["bytes"] / 1024 for m in MODELS]),
                 ("first fit", AQUA, [mem(m, "first_fit", True)["bytes"] / 1024 for m in MODELS]),
                 ("largest first", BLUE, [mem(m, "greedy_size", True)["bytes"] / 1024 for m in MODELS]),
                 ("lower bound", INK, [mem(m, "greedy_size", True)["bound"] / 1024 for m in MODELS])],
            "kilobytes of activation memory", lambda v: f"{v:.0f}")
    ax.set_title("Activation memory by planning strategy (optimized graphs)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=5)
    save(fig, "fig3_memory.png")


def fig_tuning():
    rows = [r for r in R["tuning"]["rows"] if r["model"] == "resnet14"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [ORANGE, BLUE, AQUA, YELLOW, INK, "#8e5bd0", REF, "#d0458b"]
    for r, c in zip(rows, colors):
        us = sorted(int(u) for u in r["gmacs"])
        h, w, ic = r["input"]
        ax.plot([str(u) for u in us], [r["gmacs"][str(u)] for u in us], color=c, lw=2, marker="o", ms=5, mec="white", mew=1,
                label=f"{h}x{w}, {ic}->{r['out_channels']}, {r['kernel']}x{r['kernel']}" + (", stride 2" if r["stride"] == 2 else ""))
    ax.set_xlabel("input channels per pass (unroll factor)")
    ax.set_ylabel("billion multiply-adds per second")
    ax.set_title("Each convolution shape in resnet14, by unroll factor")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    save(fig, "fig4_tuning.png")


def f(s):
    return f"{s['median']:.3f} ({s['min']:.3f}–{s['max']:.3f})"


def tables():
    out = ["# Result tables", "", "Generated by `scripts/report.py` from `results/results.json`. "
           "Latency cells are the median (lowest–highest) of five timing passes, in milliseconds per image on one thread.", ""]
    out += ["## Graph size (nodes executed at run time)", "", "| Model | " + " | ".join(r["level"] for r in R["passes"][MODELS[0]]) + " | Largest relative difference |", "|---|" + "---:|" * 6]
    for m in MODELS:
        rows = R["passes"][m]
        out.append(f"| {m} | " + " | ".join(str(r["nodes"]) for r in rows) + f" | {max(r['max_rel_diff'] for r in rows):.0e} |")
    out += ["", "## Latency", ""]
    variants = [r["variant"] for r in R["latency"][MODELS[0]]["rows"]]
    out += ["| Variant | " + " | ".join(MODELS) + " |", "|---|" + "---:|" * len(MODELS)]
    for v in variants:
        out.append(f"| {v} | " + " | ".join(f(ms(m, v)) for m in MODELS) + " |")
    out.append("| numpy reference interpreter (one run) | " + " | ".join(f"{R['latency'][m]['interpreter_ms']:.1f}" for m in MODELS) + " |")
    out += ["", "## Activation memory (bytes)", "", "| Model | Graph | Strategy | In-place | Bytes | Lower bound | Buffers |", "|---|---|---|---|---:|---:|---:|"]
    for m in MODELS:
        for r in R["memory"][m]:
            out.append(f"| {m} | {'optimized' if r['level'] == 3 else 'lowered only'} | {r['strategy']} | {'yes' if r['inplace'] else 'no'} | {r['bytes']:,} | {r['bound']:,} | {r['buffers']} |")
    out += ["", "## Convolution tuning (billion multiply-adds per second)", "", "| Model | Input | Kernel | Out channels | Stride | 1 | 2 | 3 | 4 | 8 | Chosen |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in R["tuning"]["rows"]:
        g = r["gmacs"]
        out.append(f"| {r['model']} | {'x'.join(map(str, r['input']))} | {r['kernel']} | {r['out_channels']} | {r['stride']} | "
                   + " | ".join(f"{g[u]:.1f}" if u in g else "" for u in "12348") + f" | {r['best']} |")
    z = R["fuzz"]
    out += ["", "## Fuzzing", "", "| Check | Count | Failures |", "|---|---:|---:|",
            f"| pass output equals reference (random graphs x 4 levels) | {z['pass_checks']} | {z['pass_failures']} |",
            f"| generated code equals reference | {z['compiled_checks']} | {z['compiled_failures']} |",
            f"| memory plan has no overlap | {z['plan_checks']} | {z['plan_failures']} |", "",
            f"Largest relative difference: passes {z['worst_pass_diff']:.1e}, generated code {z['worst_compiled_diff']:.1e}. "
            f"Nodes across all random graphs: {z['nodes_before']} before, {z['nodes_after']} after.", "",
            "| Strategy | Mean bytes / lower bound | Worst | Graphs exactly at the bound |", "|---|---:|---:|---:|"]
    for k, v in z["over_bound"].items():
        out.append(f"| {k} | {v['mean']:.3f} | {v['max']:.3f} | {v['at_bound_percent']:.1f}% |")
    (ROOT / "results" / "tables.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    fig_latency(); fig_passes(); fig_memory(); fig_tuning(); tables()
    print("wrote 4 figures and tables.md")
