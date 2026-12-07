import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv("windows.csv", dtype={"vid": str, "group": str})

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
df["fold"] = -1
for k, (_, test_idx) in enumerate(sgkf.split(df, df["label"], df["group"])):
    df.loc[test_idx, "fold"] = k

leak = df.groupby("group")["fold"].nunique()
print("groups in >1 fold:", int((leak > 1).sum()))

print(df.groupby("fold").agg(
    windows=("label", "size"),
    pos=("label", "sum"),
    groups=("group", "nunique"),
    clips=("vid", "nunique"),
))
print(df.groupby(["fold", "timing"]).size().unstack(fill_value=0))

df.to_csv("windows_folds.csv", index=False)
print("saved windows_folds.csv")