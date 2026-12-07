import json
from pathlib import Path
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from ccd_common import window_vector

BETA = 2.0
df = pd.read_csv("windows_folds.csv", dtype={"vid": str, "group": str})

X, y, keep = [], [], []
cache = {}
for i, r in enumerate(df.itertuples()):
    k = (r.source, r.vid)
    if k not in cache:
        p = Path("feats") / f"{r.source}_{r.vid}.npz"
        cache[k] = (lambda d: (d["emb"], d["motion"]))(np.load(p)) if p.exists() else None
    if cache[k] is None:
        continue
    X.append(window_vector(*cache[k], r.start, r.end)); y.append(r.label); keep.append(i)
X, y = np.array(X), np.array(y)
print("training windows:", len(y), "| positives:", int(y.sum()))

model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.5, tree_method="hist", n_jobs=2, eval_metric="logloss",
                      scale_pos_weight=(y == 0).sum() / max(1, (y == 1).sum())).fit(X, y)
model.save_model("accident_xgb.json")

# Threshold from the out-of-fold predictions of the CROSS-VALIDATION (crash videos only,
# so the easy Normal windows do not make the threshold too low)
oof = pd.read_csv("oof_predictions.csv", dtype={"vid": str, "group": str})
oof = oof[oof.source == "crash"].dropna(subset=["motion+clip+emb|xgb"])
yy, pp = oof.label.values, oof["motion+clip+emb|xgb"].values
best, thr = -1, 0.5
for t in np.quantile(pp, np.linspace(0.05, 0.98, 80)):
    pr = pp >= t
    tp = (pr & (yy == 1)).sum(); fp = (pr & (yy == 0)).sum(); fn = (~pr & (yy == 1)).sum()
    pre, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    f = (1 + BETA**2) * pre * rec / max(1e-9, BETA**2 * pre + rec)
    if f > best: best, thr = f, float(t)
json.dump({"threshold": thr, "persistence_windows": 2, "beta": BETA}, open("accident_cfg.json", "w"))
print("saved accident_xgb.json and accident_cfg.json | threshold = %.3f" % thr)