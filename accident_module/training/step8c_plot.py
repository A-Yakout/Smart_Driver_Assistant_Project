import json, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from ccd_common import window_vector, WIN, STRIDE

thr = json.load(open("accident_cfg.json"))["threshold"]
model = XGBClassifier(); model.load_model("accident_xgb.json")
onsets = pd.read_csv("acc_labels.csv", dtype={"video": str}).set_index("video")["onset_s"]
out = Path("plots"); out.mkdir(exist_ok=True)

for f in sorted(Path("ext_feats").glob("*.npz")):
    name = re.sub(r"_\d{5,}$", "", f.stem)          # drop the file-size suffix if present
    d = np.load(f)
    emb, mot, fps, step = d["emb"], d["motion"], float(d["fps"]), int(d["step"])
    starts = list(range(0, len(emb) - WIN + 1, STRIDE))
    if not starts:
        continue
    X = np.array([window_vector(emb, mot, s, s + WIN) for s in starts])
    prob = model.predict_proba(X)[:, 1]
    t_end = np.array([(s + WIN - 1) * step / fps for s in starts])

    plt.figure(figsize=(9, 3))
    plt.plot(t_end, prob, lw=1.5)
    plt.axhline(thr, color="orange", ls="--", label=f"threshold {thr:.2f}")
    if name in onsets.index and onsets[name] == onsets[name]:
        plt.axvline(onsets[name], color="red", label="labeled onset")
    plt.ylim(0, 1); plt.xlabel("time (s)"); plt.ylabel("accident prob")
    plt.title(name); plt.legend(loc="upper left"); plt.tight_layout()
    plt.savefig(out / f"{name}.png", dpi=110); plt.close()
    print("saved", name)