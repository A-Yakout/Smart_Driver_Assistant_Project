import json
import os
from pathlib import Path
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from ccd_common import read_subsampled, clip_emb, motion_feats, full_vector, WIN, STRIDE

EXTERNAL_ROOT = Path(os.environ.get("EXTERNAL_ROOT", "external_videos"))
FOLDERS = {"normal": EXTERNAL_ROOT / "normal_videos", "hardneg": EXTERNAL_ROOT / "hard_negatives", "accident": EXTERNAL_ROOT / "acc_videos"}
LABELS = Path("acc_labels.csv")          # columns: video,onset_s (only for accident videos)
CACHE = Path("ext_feats"); CACHE.mkdir(exist_ok=True)
EXTS = ("*.mp4", "*.avi", "*.mov", "*.mkv")

videos = []
for kind, folder in FOLDERS.items():
    for pat in EXTS:
        videos += [(kind, p) for p in sorted(folder.glob(pat))]
print("videos found:", {k: sum(1 for kk, _ in videos if kk == k) for k in FOLDERS})

if not LABELS.exists():
    pd.DataFrame({"video": [p.stem for k, p in videos if k == "accident"], "onset_s": ""}) \
      .to_csv(LABELS, index=False)
    raise SystemExit(f"Created {LABELS}. Fill onset_s (seconds where the crash starts) and run again.")
onsets = pd.read_csv(LABELS, dtype={"video": str}).set_index("video")["onset_s"]

cfg = json.load(open("accident_cfg_ctx.json"))
thr, K = cfg["threshold"], cfg["persistence_windows"]
model = XGBClassifier(); model.load_model("accident_xgb_ctx.json")

rows, total_hours = [], {"normal": 0.0, "hardneg": 0.0}
for kind, path in videos:
    cf = CACHE / f"{path.stem}_{path.stat().st_size}.npz"
    if not cf.exists():
        frames, fps, step = read_subsampled(path)
        if len(frames) < WIN:
            print("too short:", path.name); continue
        np.savez_compressed(cf, emb=clip_emb(frames), motion=motion_feats(frames), fps=fps, step=step)
    d = np.load(cf); emb, mot, fps, step = d["emb"], d["motion"], float(d["fps"]), int(d["step"])
    if len(emb) < 2 * WIN:
        print("too short for the context model (needs >= 3.2 s):", path.name); continue
    
    starts = list(range(WIN, len(emb) - WIN + 1, STRIDE))    # skip the warm-up (first 1.6 s of context)
    X = np.array([full_vector(emb, mot, s, s + WIN) for s in starts])
    prob = model.predict_proba(X)[:, 1]
    flag = (prob >= thr).astype(int)
    flag = pd.Series(flag).rolling(K).min().fillna(0).values.astype(bool)
    t_end = np.array([(s + WIN - 1) * step / fps for s in starts])   # seconds at window end
    duration = len(emb) * step / fps
    episodes = int(np.sum(flag & ~np.r_[False, flag[:-1]]))           # rising edges = alarm events
    row = dict(kind=kind, video=path.stem, duration_s=round(duration, 1),
               max_prob=round(float(prob.max()), 3), alarm_events=episodes,
               first_alarm_s=round(float(t_end[flag][0]), 2) if flag.any() else np.nan)
    if kind == "accident":
        onset = float(onsets.get(path.stem, np.nan))
        row["onset_s"] = onset
        if onset == onset:
            ok = flag & (t_end >= onset - 1.0)
            row["detected"] = bool(ok.any())
            row["delay_s"] = round(float(t_end[ok][0] - onset), 2) if ok.any() else np.nan
            row["early_alarm_s"] = int(np.sum(flag & (t_end < onset - 1.0)))   # windows flagged >1s before onset
    else:
        total_hours[kind] += duration / 3600
    rows.append(row)
    print(row, flush=True)

r = pd.DataFrame(rows); r.to_csv("external_results.csv", index=False)
a = r[r.kind == "accident"]
print("\n=== EXTERNAL RESULTS (threshold %.3f, persistence %d) ===" % (thr, K))
if "detected" in a: print(f"accident videos detected: {int(a.detected.sum())}/{len(a)} | median delay {a.delay_s.median():.2f}s")
for k in ("normal", "hardneg"):
    s = r[r.kind == k]
    if len(s):
        print(f"{k}: videos with an alarm {int((s.alarm_events > 0).sum())}/{len(s)} | alarm events {int(s.alarm_events.sum())}"
              f" in {total_hours[k]*60:.1f} min -> {s.alarm_events.sum()/max(total_hours[k],1e-9):.1f} per hour")