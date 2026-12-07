import csv, collections
import os
from pathlib import Path
import cv2

CCD_ROOT = Path(os.environ.get("CCD_ROOT", "CarCrash/videos"))
WIN, STRIDE_CRASH, STRIDE_NORMAL, MIN_POS = 16, 2, 4, 4

rows = []
meta = list(csv.DictReader(open("meta_crash.csv", encoding="utf-8")))


non_contig = [m["vid"] for m in meta if int(m["n_pos"]) != int(m["n_labels"]) - int(m["onset"])]
print("clips with non-contiguous labels:", len(non_contig))

for m in meta:
    onset, n = int(m["onset"]), int(m["n_labels"])
    for s in range(0, n - WIN + 1, STRIDE_CRASH):
        e = s + WIN                     
        n_acc = max(0, e - onset)       
        if n_acc == 0:
            label = 0
        elif n_acc >= MIN_POS:
            label = 1
        else:
            continue                     # window غامضة
        rows.append(dict(source="crash", vid=m["vid"], group=m["yt"], start=s, end=e,
                         label=label, onset=onset, timing=m["timing"],
                         weather=m["weather"], ego=m["ego"]))

normal = sorted((CCD_ROOT / "Normal").glob("*.mp4"))[:1000]
for f in normal:
    cap = cv2.VideoCapture(str(f)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    for s in range(0, n - WIN + 1, STRIDE_NORMAL):
        rows.append(dict(source="normal", vid=f.stem, group="normal_" + f.stem, start=s,
                         end=s + WIN, label=0, onset=-1, timing="", weather="", ego=""))

with open("windows.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader(); w.writerows(rows)

print("total windows:", len(rows))
print("by source/label:", collections.Counter((r["source"], r["label"]) for r in rows))
print("normal videos used:", len(normal))