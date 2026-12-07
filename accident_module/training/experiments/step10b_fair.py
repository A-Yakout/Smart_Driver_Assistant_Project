import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

df = pd.read_csv("oof_context.csv", dtype={"vid": str, "group": str})
df = df[df.start >= 16]                                   # only windows that really have context
crash = (df.source == "crash").values
normal = (df.source == "normal").values
y = df.label.values
gap = np.where(crash & (y == 0), (df.onset.values - df.end.values) / 10.0, np.nan)
post = crash & (y == 1)
pre = crash & (y == 0)

print("windows kept:", len(df), "| post:", int(post.sum()), "| pre:", int(pre.sum()),
      "| normal:", int(normal.sum()))
rows = []
for name in ("baseline", "baseline+context"):
    p = df[name].values
    thr = np.quantile(p[post], 0.10)                      # flags 90% of post-onset windows
    row = dict(model=name,
               crash_only_AUC=roc_auc_score(y[crash], p[crash]),
               crash_only_PR=average_precision_score(y[crash], p[crash]),
               pre_all_FP=(p[pre] >= thr).mean(),
               normal_FP=(p[normal] >= thr).mean())
    for lo, hi, lab in ((0, 0.5, "0-0.5s"), (0.5, 1, "0.5-1s"), (1, 2, "1-2s"), (2, 99, ">2s")):
        m = pre & (gap > lo) & (gap <= hi)
        row[f"FP {lab} (n={int(m.sum())})"] = (p[m] >= thr).mean() if m.sum() else np.nan
    rows.append(row)
print(pd.DataFrame(rows).round(3).T.to_string(header=False))