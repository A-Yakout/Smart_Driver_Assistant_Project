import numpy as np, pandas as pd

COL, K, BETA, FPS = "motion+clip+emb|xgb", 2, 2.0, 10.0
df = pd.read_csv("oof_predictions.csv", dtype={"vid": str, "group": str}).dropna(subset=[COL])

def fbeta_thr(y, p):
    best, bt = -1, 0.5
    for t in np.quantile(p, np.linspace(0.05, 0.98, 60)):
        pr = p >= t
        tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum(); fn = (~pr & (y == 1)).sum()
        pre, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        f = (1 + BETA**2) * pre * rec / max(1e-9, BETA**2 * pre + rec)
        if f > best: best, bt = f, t
    return bt

rows = []
for k in sorted(df.fold.unique()):
    tr, te = df[df.fold != k], df[df.fold == k]
    thr = fbeta_thr(tr.label.values, tr[COL].values)
    for (src, vid), g in te.groupby(["source", "vid"]):
        g = g.sort_values("start")
        fl = (g[COL] >= thr).astype(int).rolling(K).min().fillna(0).values.astype(bool)
        if src == "crash":
            onset = int(g.onset.iloc[0]); pos = (g.label == 1).values
            hit = fl & pos
            rows.append(dict(src=src, vid=vid, group=g.group.iloc[0], fold=k,
                             detected=bool(hit.any()),
                             early_fa=bool((fl & ~pos).any()),
                             ttd_s=(g.end.values[hit][0] - onset) / FPS if hit.any() else np.nan,
                             pre_windows=int((~pos).sum())))
        else:
            rows.append(dict(src=src, vid=vid, group=g.group.iloc[0], fold=k, detected=False,
                             early_fa=bool(fl.any()), ttd_s=np.nan, pre_windows=len(g)))

r = pd.DataFrame(rows)
c = r[r.src == "crash"]
print("crash videos:", len(c), "| groups:", c.group.nunique())
print(f"video-level recall      : {c.detected.mean():.3f}")
print(f"pre-onset false alarms  : {c.early_fa.mean():.3f}  (fraction of crash videos)")
print(f"time-to-detection (s)   : median {c.ttd_s.median():.2f} | p90 {c.ttd_s.quantile(.9):.2f}")
n = r[r.src == "normal"]
if len(n): print(f"normal videos with false alarm: {n.early_fa.mean():.3f} ({len(n)} videos)")
print("\nrecall by fold:\n", c.groupby("fold").detected.mean().round(3).to_string())
r.to_csv("video_level_results.csv", index=False)