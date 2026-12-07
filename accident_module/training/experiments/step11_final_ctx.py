import json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from ccd_common import window_vector, full_vector, WIN

BETA, K, FPS = 2.0, 2, 10.0
df = pd.read_csv("windows_folds.csv", dtype={"vid": str, "group": str})
df = df[df.start >= WIN]                       # only windows that have a previous window

cache = {}
def load(src, vid):
    k = (src, vid)
    if k not in cache:
        p = Path("feats") / f"{src}_{vid}.npz"
        cache[k] = (lambda d: (d["emb"], d["motion"]))(np.load(p)) if p.exists() else None
    return cache[k]

keep, XB, XC = [], [], []
for i, r in df.iterrows():
    d = load(r.source, r.vid)
    if d is None: continue
    keep.append(i); XB.append(window_vector(*d, r.start, r.end)); XC.append(full_vector(*d, r.start, r.end))
df = df.loc[keep].reset_index(drop=True)
XB, XC = np.array(XB), np.array(XC)
y, fold = df.label.values, df.fold.values
print("windows:", len(df), "| pos:", int(y.sum()))

def make(yt):
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.5, tree_method="hist", n_jobs=2, eval_metric="logloss",
                         scale_pos_weight=(yt == 0).sum() / max(1, (yt == 1).sum()))

def oof_of(X):
    o = np.full(len(y), np.nan)
    for k in sorted(set(fold)):
        tr, te = fold != k, fold == k
        o[te] = make(y[tr]).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return o

def fbeta_thr(yy, p):
    best, bt = -1, 0.5
    for t in np.quantile(p, np.linspace(0.05, 0.98, 80)):
        pr = p >= t
        tp = (pr & (yy == 1)).sum(); fp = (pr & (yy == 0)).sum(); fn = (~pr & (yy == 1)).sum()
        pre, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        f = (1 + BETA**2) * pre * rec / max(1e-9, BETA**2 * pre + rec)
        if f > best: best, bt = f, t
    return bt

crash = (df.source == "crash").values
def video_level(p):
    rows = []
    for k in sorted(set(fold)):
        tm = crash & (fold != k)
        thr = fbeta_thr(y[tm], p[tm])                      # threshold from the other folds, crash windows only
        for (src, vid), g in df[fold == k].groupby(["source", "vid"]):
            g = g.sort_values("start"); idx = g.index.values
            fl = pd.Series((p[idx] >= thr).astype(int)).rolling(K).min().fillna(0).values.astype(bool)
            if src == "crash":
                pos = (g.label == 1).values; hit = fl & pos
                rows.append(dict(src=src, det=bool(hit.any()), early=bool((fl & ~pos).any()),
                                 ttd=(g.end.values[hit][0] - g.onset.iloc[0]) / FPS if hit.any() else np.nan))
            else:
                rows.append(dict(src=src, det=False, early=bool(fl.any()), ttd=np.nan))
    r = pd.DataFrame(rows); c, n = r[r.src == "crash"], r[r.src == "normal"]
    return dict(recall=c.det.mean(), pre_onset_FA=c.early.mean(), ttd_median=c.ttd.median(),
                normal_FA=n.early.mean())

res, oofs = {}, {}
for name, X in (("baseline", XB), ("baseline+context", XC)):
    oofs[name] = oof_of(X); res[name] = video_level(oofs[name]); print(name, res[name], flush=True)
print(pd.DataFrame(res).round(3).T.to_string())

# Final model (all data) + threshold from the out-of-fold crash windows
Xf = XC
final = make(y).fit(Xf, y); final.save_model("accident_xgb_ctx.json")
thr = fbeta_thr(y[crash], oofs["baseline+context"][crash])
json.dump({"threshold": float(thr), "persistence_windows": K, "warmup_frames": 2 * WIN, "uses_context": True},
          open("accident_cfg_ctx.json", "w"))
print("saved accident_xgb_ctx.json and accident_cfg_ctx.json | threshold = %.3f" % thr)