import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from ccd_common import window_vector

df = pd.read_csv("windows_folds.csv", dtype={"vid": str, "group": str})
cache = {}
def load(src, vid):
    k = (src, vid)
    if k not in cache:
        p = Path("feats") / f"{src}_{vid}.npz"
        cache[k] = (lambda d: (d["emb"], d["motion"]))(np.load(p)) if p.exists() else None
    return cache[k]

keep, XB, XC = [], [], []
for i, r in enumerate(df.itertuples()):
    d = load(r.source, r.vid)
    if d is None:
        continue
    emb, mot = d
    base = window_vector(emb, mot, r.start, r.end)
    ps = r.start - 16                                   # the window right before this one
    if ps >= 0:
        e_cur, e_prev = emb[r.start:r.end].astype(np.float32).mean(0), emb[ps:r.start].astype(np.float32).mean(0)
        m_cur, m_prev = mot[r.start:r.end].mean(0), mot[ps:r.start].mean(0)
        ctx = np.r_[e_cur - e_prev, m_cur - m_prev, [1.0]]      # last value: context is available
    else:
        ctx = np.r_[np.zeros(512 + 3), [0.0]]
    keep.append(i); XB.append(base); XC.append(np.r_[base, ctx])
df = df.iloc[keep].reset_index(drop=True)
XB, XC = np.array(XB), np.array(XC)
y, fold = df.label.values, df.fold.values
print("windows:", len(df))

def cv(X):
    oof = np.full(len(y), np.nan)
    for k in sorted(set(fold)):
        tr, te = fold != k, fold == k
        m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.5, tree_method="hist", n_jobs=2, eval_metric="logloss",
                          scale_pos_weight=(y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof

crash = (df.source == "crash").values
normal = (df.source == "normal").values
gap = np.where(crash & (y == 0), (df.onset.values - df.end.values) / 10.0, np.nan)
far_pre = crash & (y == 0) & (gap > 1.0)
post = crash & (y == 1)

rows = []
for name, X in (("baseline", XB), ("baseline+context", XC)):
    p = cv(X)
    thr = np.quantile(p[post], 0.10)                    # flags 90% of post-onset windows
    rows.append(dict(model=name,
                     crash_only_AUC=roc_auc_score(y[crash], p[crash]),
                     crash_only_PR=average_precision_score(y[crash], p[crash]),
                     far_pre_FP_rate=(p[far_pre] >= thr).mean(),
                     pre_all_FP_rate=(p[crash & (y == 0)] >= thr).mean(),
                     normal_FP_rate=(p[normal] >= thr).mean(),
                     thr=thr))
    print(rows[-1], flush=True)
    df[name] = p
print(pd.DataFrame(rows).round(3).to_string(index=False))
df.to_csv("oof_context.csv", index=False)