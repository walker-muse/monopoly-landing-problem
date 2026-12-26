#!/usr/bin/env python3
"""Figures generated from results files only."""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})

sq = list(csv.DictReader(open(os.path.join(ROOT, "results", "squares.csv"))))
short = np.array([float(r["short_pct_per_throw"]) for r in sq])
long = np.array([float(r["long_pct_per_throw"]) for r in sq])
names = [r["name"] for r in sq]

# 1: board profile
fig, ax = plt.subplots(figsize=(7.0, 2.6))
x = np.arange(41)
ax.bar(x - 0.2, short, 0.4, label="Pay out of jail at once")
ax.bar(x + 0.2, long, 0.4, label="Wait for doubles")
ax.axhline(2.5, color="k", lw=0.8, ls="--", label="Uniform 1/40")
ax.set_xticks(x); ax.set_xticklabels([n.replace(" Avenue", "").replace(" Railroad", " RR")
    for n in names], rotation=90, fontsize=5.5)
ax.set_ylabel("Resting share per throw (%)"); ax.set_xlabel("Square, in board order, then In Jail")
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
ax.annotate("Illinois", (24, short[24]), textcoords="offset points", xytext=(-8, 6), fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_board.pdf")); plt.close(fig)

# 2: jail policy sweep
sw = list(csv.DictReader(open(os.path.join(ROOT, "results", "policy_sweep.csv"))))
p = np.array([float(r["p_pay"]) for r in sw])
fig, ax = plt.subplots(figsize=(3.4, 2.5))
ax.plot(p, [float(r["illinois_pct"]) for r in sw], marker="o", ms=3, label="Illinois Avenue")
ax.plot(p, [float(r["new_york_pct"]) for r in sw], marker="s", ms=3, label="New York Avenue")
ax.set_xlabel("Probability of paying to leave jail at each attempt")
ax.set_ylabel("Resting share per throw (%)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_policy.pdf")); plt.close(fig)

# 3: ablations
ab = list(csv.DictReader(open(os.path.join(ROOT, "results", "ablations.csv"))))
labels = {"full_short": "Full rules", "dice_only": "Dice only, no cards or jail",
          "no_cards": "No cards", "no_jail_sink": "No jail sink",
          "no_illinois_card": "Illinois card removed",
          "no_three_doubles": "No three-doubles rule",
          "jail_exit_extra": "Long stay, extra roll on exit"}
fig, ax = plt.subplots(figsize=(3.4, 2.5))
y = np.arange(len(ab))
ax.barh(y, [float(r["illinois_pct"]) for r in ab], height=0.6)
ax.axvline(2.5, color="k", lw=0.8, ls="--")
ax.set_yticks(y); ax.set_yticklabels([labels[r["variant"]] for r in ab], fontsize=7)
ax.invert_yaxis(); ax.set_xlabel("Illinois Avenue, resting share per throw (%)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ablations.pdf")); plt.close(fig)

# 4: convergence
cv = list(csv.DictReader(open(os.path.join(ROOT, "results", "convergence.csv"))))
fig, ax = plt.subplots(figsize=(3.4, 2.5))
ax.semilogy([int(r["throws"]) for r in cv], [float(r["tv_distance"]) for r in cv])
for t in (0.05, 0.01, 0.001):
    ax.axhline(t, color="0.6", lw=0.6, ls=":")
ax.set_xlim(0, 80); ax.set_xlabel("Throws since leaving Go")
ax.set_ylabel("Total variation distance to stationary")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_convergence.pdf")); plt.close(fig)
print("figures written")
