import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_score, recall_score, f1_score

d = pd.read_csv("llm_400.csv")
d.columns = d.columns.str.strip()

for name, part in [("all 400", d), ("360 only (fair test)", d.iloc[:360])]:
    print(f"\n{name}")
    for t in ["flavour", "lifestyle", "health"]:
        ok = part["llm_" + t].notna()
        y, p = part.loc[ok, t].astype(int), part.loc[ok, "llm_" + t].astype(int)
        print(f"{t:<10} kappa {cohen_kappa_score(y, p):.2f} | precision {precision_score(y, p):.2f} "
              f"| recall {recall_score(y, p):.2f} | F1 {f1_score(y, p):.2f} | n {ok.sum()}")