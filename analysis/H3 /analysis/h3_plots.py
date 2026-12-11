import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


pct = pd.read_csv("h3_percentages.csv", index_col="product_category")
res = pd.read_csv("h3_regression.csv")
THEMES = ["flavour", "lifestyle", "health"]

# Plots
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666"})
TEXT, NOTE = "#191919", "#666666"

# Figure 1: % of listings with each claim, per product type (e-liquid not shown)
cats = ["cigarette", "heated tobacco", "pouch", "vape"]
colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
fig, ax = plt.subplots(figsize=(8, 4.5))
x, width = np.arange(len(THEMES)), 0.2
for i, (cat, col) in enumerate(zip(cats, colors)):
    vals = pct.loc[cat, THEMES].values
    bars = ax.bar(x + (i - 1.5) * width, vals, width * 0.92, color=col,
                  label=f"{cat.capitalize()} (n={int(pct.loc[cat, 'n'])})")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, color=TEXT)
ax.set_xticks(x, [t.capitalize() for t in THEMES])
ax.set_ylabel("% of product listings")
ax.set_ylim(0, 105)
ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9)
ax.set_title("Marketing claims per product type", loc="left", fontsize=12, color=TEXT, pad=30)
fig.text(0.01, 0.01, f"Source: {int(pct['n'].sum())} webshop product listings, labelled by LLM (Qwen3.5). "
         "E-liquid (n=10) not shown.", fontsize=8, color=NOTE)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("h3_claims_per_category.png", dpi=200)

# Figure 2: odds ratios with 95% CI (log scale)
fig, ax = plt.subplots(figsize=(7, 3))
y = np.arange(len(res))[::-1]
ax.errorbar(res["odds_ratio"], y, xerr=[res["odds_ratio"] - res["ci_low"], res["ci_high"] - res["odds_ratio"]],
            fmt="o", color="#257de0", elinewidth=2, capsize=0, markersize=8)
ax.axvline(1, color="#999999", linestyle="--", linewidth=1)
for yi, r in zip(y, res.itertuples()):
    stars = "***" if r.p < .001 else "**" if r.p < .01 else "*" if r.p < .05 else "n.s."
    ax.text(r.ci_high * 1.15, yi, f"OR {r.odds_ratio:.2f}  {stars}", va="center", fontsize=9, color=TEXT)
ax.set_xscale("log")
ax.set_xticks([0.25, 0.5, 1, 2, 5, 10, 25, 50], ["0.25", "0.5", "1", "2", "5", "10", "25", "50"])
ax.set_xlim(0.2, 300)
ax.set_yticks(y, [t.capitalize() for t in res["claim"]])
ax.set_xlabel("Odds ratio, pouches & vapes vs cigarettes (log scale)")
ax.set_title("Are newer products more likely to use the claim?", loc="left", fontsize=12, color=TEXT)
fig.text(0.01, 0.01, "Right of the dashed line = more likely in newer products. Lines = 95% CI, clustered by shop.",
         fontsize=8, color=NOTE)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig("h3_odds_ratios.png", dpi=200)

print("\nPlots saved: h3_claims_per_category.png, h3_odds_ratios.png")