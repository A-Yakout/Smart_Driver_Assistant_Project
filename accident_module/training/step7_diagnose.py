import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

COL, BETA = "motion+clip+emb|xgb", 2.0
df = pd.read_csv("oof_predictions.csv", dtype={"vid": str, "group": str}).dropna(subset=[COL])

def fbeta_thr(y, p):
    """Pick the threshold that maximizes F-beta (beta=2 favors recall)."""
    best, bt = -1, 0.5
    for t in np.quantile(p, np.linspace(0.05, 0.98, 60)):
        pr = p >= t
        tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum(); fn = (~pr & (y == 1)).sum()
        pre, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        f = (1 + BETA**2) * pre * rec / max(1e-9, BETA**2 * pre + rec)
        if f > best: best, bt = f, t
    return bt

# Threshold for each fold is chosen on the OTHER folds only (no leakage)
df["flag"] = False
for k in sorted(df.fold.unique()):
    thr = fbeta_thr(df[df.fold != k].label.values, df[df.fold != k][COL].values)
    df.loc[df.fold == k, "flag"] = df.loc[df.fold == k, COL] >= thr

c = df[df.source == "crash"]
meta = pd.read_csv("meta_crash.csv", dtype={"vid": str})[["vid", "timing"]]
c = c.merge(meta, on="vid", how="left")   
n = df[df.source == "normal"]
pre = c[c.label == 0]      # windows before the accident (crash videos)
post = c[c.label == 1]     # windows after the onset

print("== 1) AUC ==")
print("all windows            : %.3f" % roc_auc_score(df.label, df[COL]))
print("crash videos only      : %.3f  (before vs after the accident, same source)"
      % roc_auc_score(c.label, c[COL]))
pn = pd.concat([pre, n])
print("normal vs pre-onset    : %.3f  (if much higher, the model may be seeing the video source)"
      % roc_auc_score((pn.source == "crash").astype(int), pn[COL]))
print("crash-only PR-AUC      : %.3f  (base rate %.2f)"
      % (average_precision_score(c.label, c[COL]), c.label.mean()))

print("\n== 2) False alarms before the accident, by distance from the onset ==")
pre = pre.assign(gap_s=(pre.onset - pre.end) / 10.0)   # CCD videos are 10 FPS
pre["bucket"] = pd.cut(pre.gap_s, [-0.01, 0.0, 0.5, 1, 2, 10],
                       labels=["ends at onset", "0-0.5s before", "0.5-1s", "1-2s", ">2s"])
print(pre.groupby("bucket", observed=True)
         .agg(windows=("flag", "size"), flagged=("flag", "mean")).round(3))
far = pre[pre.gap_s > 1].groupby("vid").flag.any()
print(f"videos with a flag MORE than 1s before onset: {far.mean():.3f}")

print("\n== 3) Reference flag rates ==")
print("flag rate: post-onset windows %.3f | normal windows %.3f | pre-onset windows %.3f"
      % (post.flag.mean(), n.flag.mean(), pre.flag.mean()))
for t_, g in c.groupby("timing"):
    print(f"by {t_}: post-onset flag rate {g[g.label==1].flag.mean():.3f} | "
          f"pre-onset flag rate {g[g.label==0].flag.mean():.3f}")
    
far_pre = pre[pre.gap_s > 1]
sub = pd.concat([far_pre, post])
print("\nAUC post-onset vs pre-onset (>1s before): %.3f" % roc_auc_score(sub.label, sub[COL]))