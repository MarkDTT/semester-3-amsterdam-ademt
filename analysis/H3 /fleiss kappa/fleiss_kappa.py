import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters

files = ["oliwia.csv", "mark.csv", "douwe.csv", "yusef.csv"]
dfs = []
for f in files:
    df = pd.read_csv(f, sep=None, engine="python")
    df["text"] = df["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    dfs.append(df.set_index("text"))

for theme in ["flavour", "lifestyle", "health"]:
    table = pd.concat([df[theme] for df in dfs], axis=1).dropna().astype(int)
    print(theme, len(table), round(fleiss_kappa(aggregate_raters(table)[0]), 2))