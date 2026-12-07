import csv, re, subprocess, sys
import os
from pathlib import Path

EXTERNAL_ROOT = Path(os.environ.get("EXTERNAL_ROOT", "external_videos"))
TADS1_ROOT = Path(os.environ.get("TADS1_ROOT", "tads1"))
TADS = TADS1_ROOT
FOLDERS = {"accident": EXTERNAL_ROOT / "acc_videos", "hardneg": EXTERNAL_ROOT / "hard_negatives",
           "normal": EXTERNAL_ROOT / "normal_videos"}
EXTS = {".mp4", ".avi", ".mov", ".mkv"}
PAT = re.compile(r"ACCIDENT DETECTED \| type=(\S+) \| severity=(\S+) \| time=([\d.]+)s "
                 r"\| confidence=([\d.]+)")

events, rows = [], []
for kind, folder in FOLDERS.items():
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in EXTS:
            continue
        r = subprocess.run(
            [sys.executable, r"accident_module\run_demo.py", "--input", str(p),
             "--clip", "off", "--no-sound", "--no-display"],
            cwd=TADS, capture_output=True, text=True, encoding="utf-8", errors="replace")
        found = PAT.findall(r.stdout + r.stderr)
        for typ, sev, t, conf in found:
            events.append(dict(kind=kind, video=p.stem, type=typ, severity=sev,
                               time_s=float(t), confidence=float(conf)))
        times = ";".join(f"{float(t):.1f}" for _, _, t, _ in found)
        rows.append(dict(kind=kind, video=p.stem, n_events=len(found), times=times))
        print(f"{kind:9s} {p.stem:12s} events={len(found)} at [{times}]"
              + ("" if found or "SUMMARY" in (r.stdout + r.stderr) else "  <-- run failed?"),
              flush=True)

for name, data in (("tads1_summary.csv", rows), ("tads1_events.csv", events)):
    if data:
        with open(name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=data[0].keys()); w.writeheader(); w.writerows(data)

print("\n== rules-only (tads1) ==")
for kind in FOLDERS:
    s = [r for r in rows if r["kind"] == kind]
    print(f"{kind}: videos with an event {sum(r['n_events'] > 0 for r in s)}/{len(s)}")