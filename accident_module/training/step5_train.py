import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from xgboost import XGBClassifier

df = pd.read_csv("windows_folds.csv", dtype={"vid": str, "group": str})
t = np.load("clip_text.npz"); text, scale = t["text"], float(t["scale"])

cache = {}
def load(src, vid):
    k = (src, vid)
    if k not in cache:
        p = Path("feats") / f"{src}_{vid}.npz"
        if p.exists():
            d = np.load(p); cache[k] = (d["emb"].astype(np.float32), d["motion"])
        else:
            cache[k] = None
    return cache[k]

def window_feats(emb, mot, s, e):
    E, M, h = emb[s:e], mot[s:e], (e - s) // 2
    lg = scale * E @ text.T
    p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    clip = np.r_[p.mean(0), p[:, 0].max(), p[h:, 0].mean() - p[:h, 0].mean()]
    motion = np.r_[M.mean(0), M.max(0), M.std(0), M[h:].mean(0) - M[:h].mean(0)]
    embf = np.r_[E.mean(0), E[h:].mean(0) - E[:h].mean(0)]
    return motion, clip, embf

keep, XM, XC, XE = [], [], [], []
for i, r in enumerate(df.itertuples()):
    d = load(r.source, r.vid)
    if d is None: continue
    m, c, e = window_feats(d[0], d[1], r.start, r.end)
    keep.append(i); XM.append(m); XC.append(c); XE.append(e)
df = df.iloc[keep].reset_index(drop=True)
XM, XC, XE = map(np.array, (XM, XC, XE))
y, fold = df["label"].values, df["fold"].values
print("windows:", len(df), "| pos:", int(y.sum()), "| videos:", df["vid"].nunique(),
      "| groups:", df["group"].nunique())

sets = {"motion": XM,
        "motion+clip": np.c_[XM, XC],
        "motion+clip+emb": np.c_[XM, XC, XE]}

def make(name):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.5, tree_method="hist", n_jobs=2, eval_metric="logloss",
                         scale_pos_weight=(y == 0).sum() / max(1, (y == 1).sum()))

def best_f1(yt, p):
    pr, rc, _ = precision_recall_curve(yt, p)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    return f.max()

rows, oof_store = [], {}
for fs, X in sets.items():
    for mn in ("logreg", "xgb"):
        oof = np.full(len(y), np.nan)
        for k in sorted(set(fold)):
            tr, te = fold != k, fold == k
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2: continue
            mdl = make(mn).fit(X[tr], y[tr])
            oof[te] = mdl.predict_proba(X[te])[:, 1]
        ok = ~np.isnan(oof)
        rows.append(dict(features=fs, model=mn, AUC=roc_auc_score(y[ok], oof[ok]),
                         PR_AUC=average_precision_score(y[ok], oof[ok]), bestF1=best_f1(y[ok], oof[ok])))
        oof_store[f"{fs}|{mn}"] = oof
        print(rows[-1], flush=True)

res = pd.DataFrame(rows).round(3)
print("\n", res.to_string(index=False))
res.to_csv("ablation_window_level.csv", index=False)
out = df[["source", "vid", "group", "start", "end", "label", "onset", "fold"]].copy()
for k, v in oof_store.items(): out[k] = v
out.to_csv("oof_predictions.csv", index=False)
print("saved ablation_window_level.csv and oof_predictions.csv")