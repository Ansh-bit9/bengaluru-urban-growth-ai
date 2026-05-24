"""
Simple Bengaluru Urban Growth Prediction Graph
College Project Presentation
Observed: 2016, 2020, 2023  |  Predicted: 2030, 2035, 2040
"""

import os, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import linregress

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Data ──────────────────────────────────────────────────────
obs_years  = np.array([2016, 2020, 2023], dtype=float)
obs_values = np.array([31.4, 38.7, 44.2], dtype=float)

# Linear regression on observed points
slope, intercept, _, _, _ = linregress(obs_years, obs_values)

pred_years  = [2030, 2035, 2040]
pred_values = [round(slope * yr + intercept, 1) for yr in pred_years]

print("Observed:")
for yr, val in zip(obs_years, obs_values):
    print(f"  {int(yr)} -> {val}%")
print("Predicted:")
for yr, val in zip(pred_years, pred_values):
    print(f"  {yr} -> {val}%")

all_years  = list(obs_years)  + pred_years
all_values = list(obs_values) + pred_values

# ── Colours ───────────────────────────────────────────────────
BLUE   = "#2563EB"
ORANGE = "#EA580C"
GREY   = "#C0C8D8"

# ── Figure ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6.5))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# dashed grey connector across all points
ax.plot(all_years, all_values,
        color=GREY, linewidth=1.4, linestyle="--",
        zorder=1, alpha=0.8)

# observed: solid blue line + circles
ax.plot(obs_years, obs_values,
        color=BLUE, linewidth=3.0,
        marker="o", markersize=11,
        markerfacecolor="white", markeredgewidth=2.8,
        zorder=3, solid_capstyle="round",
        label="Observed (Sentinel-2)")

# predicted: solid orange line + circles
ax.plot(pred_years, pred_values,
        color=ORANGE, linewidth=3.0,
        marker="o", markersize=11,
        markerfacecolor="white", markeredgewidth=2.8,
        zorder=3, solid_capstyle="round",
        label="Predicted (Linear Regression)")

# value labels above every point
for yr, val in zip(obs_years, obs_values):
    ax.text(yr, val + 1.8, f"{val}%",
            ha="center", va="bottom",
            fontsize=13, fontweight="bold", color=BLUE)

for yr, val in zip(pred_years, pred_values):
    ax.text(yr, val + 1.8, f"{val}%",
            ha="center", va="bottom",
            fontsize=13, fontweight="bold", color=ORANGE)

# ── Divider line between observed and predicted ───────────────
ax.axvline(x=2026.5, color="#CCCCCC", linewidth=1.2,
           linestyle=":", zorder=2)
ax.text(2023.6, 28.5, "Observed", color=BLUE,
        fontsize=10, ha="center", alpha=0.75)
ax.text(2034.8, 28.5, "Predicted", color=ORANGE,
        fontsize=10, ha="center", alpha=0.75)

# ── Axes ──────────────────────────────────────────────────────
ax.set_xlim(2014, 2042)
ax.set_ylim(25, 82)
ax.set_xticks(all_years)
ax.set_xticklabels([str(int(y)) for y in all_years], fontsize=12)
ax.set_yticks([20, 30, 40, 50, 60, 70, 80])
ax.tick_params(axis="both", labelsize=12, colors="#444444")

ax.set_xlabel("Year", fontsize=13, labelpad=10, color="#555555")
ax.set_ylabel("Urban Area (%)", fontsize=13, labelpad=10, color="#555555")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#DDDDDD")
ax.spines["bottom"].set_color("#DDDDDD")

ax.grid(axis="y", color="#F0F0F0", linewidth=1.0, zorder=0)

# ── Title ─────────────────────────────────────────────────────
ax.set_title("Bengaluru Urban Growth Prediction using AI",
             fontsize=17, fontweight="bold",
             color="#1E293B", pad=18)

# ── Legend ────────────────────────────────────────────────────
obs_patch  = mpatches.Patch(color=BLUE,   label="Observed Data  (2016 - 2023)")
pred_patch = mpatches.Patch(color=ORANGE, label="AI Predicted   (2030 - 2040)")
ax.legend(handles=[obs_patch, pred_patch],
          fontsize=11, loc="upper left",
          frameon=True, framealpha=0.95,
          edgecolor="#DDDDDD")

# ── Footer ────────────────────────────────────────────────────
fig.text(0.5, -0.03,
         "Prediction generated using Linear Regression on "
         "Sentinel-2 satellite urban area data.",
         ha="center", fontsize=10,
         color="#888888", style="italic")

# ── Save ──────────────────────────────────────────────────────
plt.tight_layout(pad=1.5)
out = os.path.join(OUTPUT_DIR, "urban_growth_prediction.png")
fig.savefig(out, dpi=200, bbox_inches="tight",
            facecolor="white", edgecolor="none")
plt.close(fig)
print(f"\n[OK] Saved -> {out}")