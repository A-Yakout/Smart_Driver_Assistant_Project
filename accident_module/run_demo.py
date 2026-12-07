"""
Run the accident detector on a video file.

    python -m accident_module.run_demo --input path/to/video.mp4
    python -m accident_module.run_demo --input video.mp4 --out-dir out --plot

Prints every suspected crash (Event Schema JSON written to <out-dir>/events.jsonl) and a summary.
Nothing is sent to any service; this is a local prototype.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from .accident_monitor import AccidentEventEmitter, AccidentMonitor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="video file")
    ap.add_argument("--out-dir", default="accident_out")
    ap.add_argument("--threshold", type=float, default=None, help="override the threshold in models/accident_cfg.json")
    ap.add_argument("--persistence", type=int, default=None, help="consecutive windows above the threshold")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
    ap.add_argument("--plot", action="store_true", help="save a probability-vs-time PNG (needs matplotlib)")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(a.input).stem
    emitter = AccidentEventEmitter(jsonl_path=str(out_dir / "events.jsonl"))
    mon = AccidentMonitor(threshold=a.threshold, persistence=a.persistence, emitter=emitter, device=a.device)

    t0 = time.perf_counter()
    res = mon.analyze_video(a.input, max_seconds=a.max_seconds)
    wall = time.perf_counter() - t0

    for ev in res["events"]:
        print(f"CRASH SUSPECTED | t={ev['data']['video_time_s']:.2f}s | score={ev['confidence']:.2f} "
              f"| level={ev['severity']} | id={ev['event_id'][:8]}")
    with open(out_dir / f"{stem}_timeline.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["time_s", "prob"]); w.writerows(res["timeline"])

    probs = [p for _, p in res["timeline"]]
    print("\nSUMMARY")
    print(f"video={stem} duration={res['duration_s']}s events={len(res['events'])} "
          f"max_prob={max(probs) if probs else float('nan'):.3f} "
          f"threshold={mon.threshold} persistence={mon.persistence}")
    print(f"processing time={wall:.1f}s ({res['duration_s'] / max(wall, 1e-9):.2f}x real time) device={mon.embedder._device or 'auto'}")
    if res["duration_s"] and res["timeline"] and res["timeline"][0][0] > 0:
        print(f"warm-up: no decision before t={res['timeline'][0][0]:.1f}s")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 3))
        plt.plot([t for t, _ in res["timeline"]], probs, lw=1.5)
        plt.axhline(mon.threshold, color="orange", ls="--", label=f"threshold {mon.threshold:.2f}")
        for ev in res["events"]:
            plt.axvline(ev["data"]["video_time_s"], color="red")
        plt.ylim(0, 1); plt.xlabel("time (s)"); plt.ylabel("crash score"); plt.title(stem)
        plt.legend(loc="upper left"); plt.tight_layout()
        plt.savefig(out_dir / f"{stem}_timeline.png", dpi=110); plt.close()


if __name__ == "__main__":
    main()
