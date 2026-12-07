"""Plot the CMA-ES training curve from results/cma_es_log.jsonl.

Usage (from the repository root):
    python scripts/plot_training.py
Writes docs/training_curve.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "results", "cma_es_log.jsonl")
OUT = os.path.join(ROOT, "docs", "training_curve.png")

rows = [json.loads(line) for line in open(LOG) if line.strip()]
gen = [r["gen"] for r in rows]
best = [r["best_wr"] for r in rows]
mean = [r["mean_wr"] for r in rows]
best_so_far = [max(best[: i + 1]) for i in range(len(best))]

fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
ax.axhline(0.5, color="#999999", lw=1, ls="--", label="parity with F (0.50)")
ax.plot(gen, mean, marker="o", color="#4C78A8", label="population mean")
ax.plot(gen, best, marker="o", color="#F58518", alpha=0.6, label="generation best")
ax.plot(gen, best_so_far, color="#E45756", lw=2, label="best so far")
ax.set_xlabel("CMA-ES generation (15 candidates x 40 games each)")
ax.set_ylabel("win rate vs F (training seeds)")
ax.set_title("CMA-ES tuning of the phase-dependent zero-sum evaluation")
ax.set_ylim(0.3, 0.75)
ax.grid(alpha=0.3)
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT)
print("wrote", OUT)
