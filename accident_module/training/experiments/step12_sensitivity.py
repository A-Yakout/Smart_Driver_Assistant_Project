import json
from pathlib import Path
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from ccd_common import window_vector, full_vector, WIN, STRIDE

K = 2
THRS = [0.19, 0.29, 0.4, 0.5, 0.6, 0.7, 0.8]
onsets = pd.read_csv("acc_labels.csv", dtype={"video": str}).set_index("video")["onset_s"]
KIND = {"normal": "normal", "hardneg": "hardneg", "acc": "accident"}

models = {}
for name, f, vec in (("baseline", "accident_xgb.json", window_vector),
                     ("context", "accident_xgb_ctx.json", full_vector)):
    m = XGBClassifier(); m.load_model(f); models[name] = (m, vec)

# probability per window for every external video (same windows for both models)
data = []
for f in sorted(Path("ext_feats").glob("*.npz")):
    stem = f.stem.rsplit("_", 1)[0]                       # drop the file-size suffix
    kind = KIND.get(stem.split("_")[0])
    d = np.load(f); emb, mot, fps, step = d["emb"], d["motion"], float(d["fps"]), int(d["step"])
    starts = list(range(WIN, len(emb) - WIN + 1, STRIDE))
    if kind is None or not starts:
        continue
    t_end = np.array([(s + WIN - 1) * step / fps for s in starts])
    probs = {n: m.predict_proba(np.array([vec(emb, mot, s, s + WIN) for s in starts]))[:, 1]
             for n, (m, vec) in models.items()}
    data.append((kind, stem, t_end, probs))
print("videos used:", len(data))

rows = []
for name in models:
    for thr in THRS:
        det = nd = hn = nn = 0; tot_acc = tot_n = 0; frac_hn = []; frac_n = []
        for kind, stem, t_end, probs in data:
            fl = pd.Series((probs[name] >= thr).astype(int)).rolling(K).min().fillna(0).values.astype(bool)
            if kind == "accident":
                o = float(onsets.get(stem, np.nan)); tot_acc += 1
                det += int((fl & (t_end >= o - 1.0) & (t_end <= o + 3.0)).any())
            elif kind == "hardneg":
                hn += int(fl.any()); tot_n += 1; frac_hn.append(fl.mean())
            else:
                nn += int(fl.any()); frac_n.append(fl.mean())
        rows.append(dict(model=name, thr=thr, accidents=f"{det}/{tot_acc}", hardneg=f"{hn}/{tot_n}",
                         normal=f"{nn}/{len(frac_n)}", pct_time_flagged_normal=round(100 * np.mean(frac_n), 1)))
print(pd.DataFrame(rows).to_string(index=False))