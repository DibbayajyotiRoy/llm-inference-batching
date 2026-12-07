#!/usr/bin/env python3
"""Plot benchmark results. Usage: plot.py [results_dir=results] [plots_dir=plots]"""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "plots")
files = sorted(res.glob("*/benchmark.csv"))
if not files:
    sys.exit(f"error: no results found at {res}/*/benchmark.csv (run the benchmark first)")
out.mkdir(parents=True, exist_ok=True)

def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))

# (metric column in benchmark.csv, column in iterations.csv, ylabel, title, file)
PLOTS = [
    ("decode_step_ms", "decode_step_ms", "Decode step latency (ms/step, median)", "Per-step decode latency vs batch size", "step_latency.png"),
    ("tokens_per_sec", "tokens_per_sec", "Aggregate throughput (tokens/sec, median)", "Generation throughput vs batch size", "throughput.png"),
]
data = {}  # gpu -> (benchmark rows, iterations rows)
for p in files:
    b = rows(p)
    it = p.with_name("iterations.csv")
    data[p.parent.name] = (b, rows(it) if it.exists() else [])

for col, _, ylabel, title, fname in PLOTS:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sizes = set()
    for gpu, (b, it) in data.items():
        b = sorted(b, key=lambda r: int(r["batch_size"]))
        x = [int(r["batch_size"]) for r in b]
        y = [float(r[col]) for r in b]
        lo, hi = [], []
        for xi, yi in zip(x, y):
            v = [float(r[col]) for r in it if int(r["batch_size"]) == xi and r["gpu"] == b[0]["gpu"]] or [yi]
            lo.append(yi - min(v)); hi.append(max(v) - yi)
        ax.errorbar(x, y, yerr=[lo, hi], marker="o", capsize=4, label=b[0]["gpu"])
        for xi, yi in zip(x, y):
            ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        sizes.update(x)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(sizes), [str(s) for s in sorted(sizes)])
    ax.minorticks_off()
    ax.set(xlabel="Batch size (sequences)", ylabel=ylabel, title=title)
    ax.margins(y=0.15)
    ax.grid(True, alpha=0.3)
    ax.legend(title="GPU")
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    print("wrote", out / fname)
