#!/usr/bin/env python3
"""
visualise_results.py — Plot prediction results and feature importances.

Usage:
    python3 scripts/visualise_results.py <results_dir>

Outputs (saved to <results_dir>/):
    - confusion_matrix.png
    - feature_importance.png
    - confidence_distribution.png
"""

import sys, os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results"

# ── Load ──────────────────────────────────────────────────────────────────
preds_path = os.path.join(RESULTS, "predictions.csv")
imp_path   = os.path.join(RESULTS, "feature_importance.csv")

preds = pd.read_csv(preds_path)
imp   = pd.read_csv(imp_path).sort_values("importance", ascending=False)

CLASSES = ["Low", "Medium", "High"]
COLORS  = ["#2ECC71", "#F39C12", "#E74C3C"]

# ── 1. Confusion Matrix ───────────────────────────────────────────────────
conf = np.zeros((3, 3), dtype=int)
for _, row in preds.iterrows():
    a = CLASSES.index(row["actual"])
    p = CLASSES.index(row["predicted"])
    conf[a][p] += 1

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(conf, cmap="Blues")
ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES, fontsize=11)
ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES, fontsize=11)
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("Actual",    fontsize=12)
ax.set_title("Confusion Matrix — Traffic Congestion", fontsize=13, fontweight="bold")
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(conf[i][j]),
                ha="center", va="center",
                color="white" if conf[i][j] > conf.max()*0.6 else "black",
                fontsize=13, fontweight="bold")
plt.colorbar(im, ax=ax)
plt.tight_layout()
out1 = os.path.join(RESULTS, "confusion_matrix.png")
plt.savefig(out1, dpi=150)
print(f"Saved: {out1}")
plt.close()

# ── 2. Feature Importance (top 15) ───────────────────────────────────────
top = imp.head(15)
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(top["feature"][::-1], top["importance"][::-1],
               color="#3498DB", edgecolor="white")
ax.set_xlabel("Relative Importance", fontsize=11)
ax.set_title("Top-15 Feature Importances (MPI Ensemble)", fontsize=13, fontweight="bold")
ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
for bar, val in zip(bars, top["importance"][::-1]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.4f}", va="center", fontsize=8)
plt.tight_layout()
out2 = os.path.join(RESULTS, "feature_importance.png")
plt.savefig(out2, dpi=150)
print(f"Saved: {out2}")
plt.close()

# ── 3. Confidence Distribution per true class ─────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
conf_cols = ["conf_low", "conf_medium", "conf_high"]
for i, cls in enumerate(CLASSES):
    sub = preds[preds["actual"] == cls]
    axes[i].hist(sub["conf_" + cls.lower()], bins=20, color=COLORS[i],
                 edgecolor="white", alpha=0.85)
    axes[i].set_title(f"Actual={cls}\n(n={len(sub)})", fontsize=10)
    axes[i].set_xlabel(f"P({cls})", fontsize=9)
    if i == 0: axes[i].set_ylabel("Count", fontsize=9)
fig.suptitle("Confidence Distribution by True Class", fontsize=13, fontweight="bold")
plt.tight_layout()
out3 = os.path.join(RESULTS, "confidence_distribution.png")
plt.savefig(out3, dpi=150)
print(f"Saved: {out3}")
plt.close()

# ── 4. Summary ────────────────────────────────────────────────────────────
acc = preds["correct"].mean() * 100
print(f"\nOverall Accuracy: {acc:.2f}%")
print(f"Records evaluated: {len(preds)}")
print("\nPer-class accuracy:")
for cls in CLASSES:
    sub = preds[preds["actual"] == cls]
    a   = sub["correct"].mean() * 100
    print(f"  {cls:8s}: {a:.2f}%  ({len(sub)} samples)")
