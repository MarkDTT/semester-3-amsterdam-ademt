import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

FILE = "llm_all.csv"
THEMES = ["flavour", "lifestyle", "health"]
NEWER = ["pouch", "vape", "e-liquid"]     
TRADITIONAL = ["cigarette"]               


d = pd.read_csv(FILE)
d.columns = d.columns.str.strip()
for t in THEMES:
    d[t] = d["llm_" + t].astype(int)
d["shop_id"] = pd.factorize(d["shop"])[0]

h = d[d["product_category"].isin(NEWER + TRADITIONAL)].copy()   # the two groups H3 compares
h["newer"] = h["product_category"].isin(NEWER).astype(int)

# % of listings with each claim
pct = (d.groupby("product_category")[THEMES].mean() * 100).round(1)
pct["n"] = d["product_category"].value_counts()
print("% of listings with the claim, per product type")
print(pct, "\n")

grp = (h.groupby("newer")[THEMES].mean() * 100).round(1)
grp["n"] = h["newer"].value_counts()
grp.index = ["traditional (cigarettes)", "newer (pouches & vapes)"]
print("% of listings with the claim, newer vs traditional")
print(grp, "\n")

# Logistic regression per claim 
rows = []
for t in THEMES:
    m = smf.logit(f"{t} ~ newer", data=h).fit(disp=0, cov_type="cluster", cov_kwds={"groups": h["shop_id"]})
    low, high = np.exp(m.conf_int().loc["newer"])
    rows.append({"claim": t, "odds_ratio": np.exp(m.params["newer"]), "ci_low": low, "ci_high": high,
                 "p": m.pvalues["newer"]})
res = pd.DataFrame(rows)
print(f"Logistic regression: claim ~ newer (n = {len(h)}, standard errors clustered by shop)")
print(res.round(3).to_string(index=False))


pct.to_csv("h3_percentages.csv")
res.to_csv("h3_regression.csv", index=False)
print("\nSaved: h3_percentages.csv, h3_regression.csv (used by h3_plots.py)")