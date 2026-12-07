import re, csv, collections
import os
from pathlib import Path
import cv2

CCD_ROOT = Path(os.environ.get("CCD_ROOT", "CarCrash/videos"))
OUT = Path("meta_crash.csv")

rows = []
for line in open(CCD_ROOT / "Crash-1500.txt", encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    m = re.search(r"\[([^\]]*)\]", line)           
    labels = [int(x) for x in re.findall(r"[01]", m.group(1))]
    rest = (line[:m.start()] + "," + line[m.end():]).split(",")
    rest = [r.strip().strip('"') for r in rest if r.strip()]
    vid, startframe, yt, timing, weather, ego = rest[:6]
    onset = labels.index(1) if 1 in labels else -1
    rows.append(dict(vid=vid, yt=yt, timing=timing, weather=weather, ego=ego,
                     n_labels=len(labels), onset=onset, n_pos=sum(labels)))

print("videos in txt:", len(rows))
print("labels length:", collections.Counter(r["n_labels"] for r in rows))
print("no accident frame:", sum(r["onset"] == -1 for r in rows))
print("unique youtube IDs:", len({r["yt"] for r in rows}))
print("timing:", collections.Counter(r["timing"] for r in rows))
print("weather:", collections.Counter(r["weather"] for r in rows))
print("ego:", collections.Counter(r["ego"] for r in rows))
print("onset frame (min/median/max):",
      min(r["onset"] for r in rows),
      sorted(r["onset"] for r in rows)[len(rows)//2],
      max(r["onset"] for r in rows))

bad = []
for folder in ("Crash-1500", "Normal"):
    files = sorted((CCD_ROOT / folder).glob("*.mp4"))
    print(folder, "files:", len(files))
    for f in files[:30]:                              
        cap = cv2.VideoCapture(str(f))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(3)), int(cap.get(4))
        cap.release()
        if n != 50:
            bad.append((folder, f.name, n))
        if files:
         print("   sample size:", (w, h))
        
print("videos not 50 frames (in sample):", bad[:5])

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader(); w.writerows(rows)
print("saved", OUT)