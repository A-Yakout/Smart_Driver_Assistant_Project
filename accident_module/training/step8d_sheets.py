import re
import os
from pathlib import Path
import numpy as np, pandas as pd, cv2
from xgboost import XGBClassifier
from ccd_common import window_vector, WIN, STRIDE

EXTERNAL_ROOT = Path(os.environ.get("EXTERNAL_ROOT", "external_videos"))
FOLDERS = [EXTERNAL_ROOT / "acc_videos", EXTERNAL_ROOT / "hard_negatives", EXTERNAL_ROOT / "normal_videos"]
NAMES = ["acc_02", "acc_03", "acc_07", "hardneg_02", "hardneg_03", "hardneg_05", "hardneg_06"]

model = XGBClassifier(); model.load_model("accident_xgb.json")
onsets = pd.read_csv("acc_labels.csv", dtype={"video": str}).set_index("video")["onset_s"]
out = Path("plots"); out.mkdir(exist_ok=True)

def find_video(name):
    for f in FOLDERS:
        for ext in (".mp4", ".avi", ".mov", ".mkv"):
            if (f / (name + ext)).exists():
                return f / (name + ext)

def grab(cap, t, label):
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, fr = cap.read()
    if not ok:
        fr = np.zeros((360, 640, 3), np.uint8)
    fr = cv2.resize(fr, (320, int(fr.shape[0] * 320 / fr.shape[1])))
    cv2.putText(fr, f"{label} {t:.1f}s", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return fr

for name in NAMES:
    feats = sorted(Path("ext_feats").glob(f"{name}*.npz"))
    vid = find_video(name)
    if not feats or vid is None:
        print("skip", name); continue
    d = np.load(feats[0]); emb, mot, fps, step = d["emb"], d["motion"], float(d["fps"]), int(d["step"])
    starts = list(range(0, len(emb) - WIN + 1, STRIDE))
    X = np.array([window_vector(emb, mot, s, s + WIN) for s in starts])
    prob = model.predict_proba(X)[:, 1]
    t_end = np.array([(s + WIN - 1) * step / fps for s in starts])
    tp = float(t_end[prob.argmax()])
    cap = cv2.VideoCapture(str(vid))
    rows = [np.hstack([grab(cap, tp - 1.5 + i * 0.5, "peak") for i in range(4)])]
    if name in onsets.index and onsets[name] == onsets[name]:
        o = float(onsets[name])
        rows.append(np.hstack([grab(cap, o + dt, "onset") for dt in (-1.0, 0.0, 1.0, 2.0)]))
    cap.release()
    cv2.imwrite(str(out / f"sheet_{name}.jpg"), np.vstack(rows))
    print(f"{name}: peak prob {prob.max():.2f} at {tp:.1f}s")