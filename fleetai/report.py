"""Figure for the README.  python -m fleetai.report"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.loads(Path("results/results.json").read_text())
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "figure.facecolor": SURF, "axes.facecolor": SURF})
pol = R["breakdown"]["policy"]
caps = sorted(pol, key=float)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for k, c, lab in [("xgboost", "#eb6834", "XGBoost risk model"), ("warning_codes_first (dashboard rule)", "#2a78d6", "Warning codes first (dashboard rule)"),
                  ("most_fault_codes_first", "#1baf7a", "Most fault codes first"), ("overdue_service_first", "#9a9993", "Most overdue service first")]:
    ax.plot([100 * float(x) for x in caps], [100 * pol[x][k]["prevented_share"] for x in caps], marker="o", lw=2, color=c, label=lab)
ax.set_xscale("log")
ax.minorticks_off()
ax.set_xticks([100 * float(x) for x in caps], [f"{100 * float(x):g}%" for x in caps])
ax.set_xlabel("Vehicles the shop can inspect each week (% of fleet)")
ax.set_ylabel("Breakdowns prevented (%)")
ax.set_title("Where shop capacity is tight, ranking decides how many breakdowns are prevented", loc="left", fontsize=10.5, color=INK)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.tight_layout()
fig.savefig("results/capacity.png", dpi=160)
print("wrote results/capacity.png")
