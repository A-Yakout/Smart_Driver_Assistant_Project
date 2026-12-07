"""
Run the accident detector on a video file.

    python -m accident_module.run_demo --input path/to/video.mp4 --show
    python -m accident_module.run_demo --input video.mp4 --out-dir demo_out --plot --show

Prints every suspected crash (Event Schema JSON written to <out-dir>/events.jsonl) and a summary.
Nothing is sent to any service; this is a local prototype.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .accident_monitor import AccidentEventEmitter, AccidentMonitor

MODULE_DIR = Path(__file__).resolve().parent


def resolve_out_dir(raw_out_dir: str) -> Path:
    """Keep relative output folders inside accident_module; honor explicit/absolute paths."""
    p = Path(raw_out_dir)
    if p.is_absolute():
        return p.resolve()
    # If user passed a path starting with 'accident_module', resolve relative to project root
    if p.parts and p.parts[0].lower() == MODULE_DIR.name.lower():
        resolved = (MODULE_DIR.parent / p).resolve()
    else:
        resolved = (MODULE_DIR / p).resolve()
    try:
        resolved.relative_to(MODULE_DIR.resolve())
    except ValueError as exc:
        raise ValueError("relative --out-dir must resolve inside accident_module; use an absolute path for external output") from exc
    return resolved


def _output_file(out_dir: Path, filename: str) -> Path:
    directory = out_dir.resolve()
    output = (directory / filename).resolve()
    if output.parent != directory:
        raise ValueError(f"output filename must remain inside {directory}: {filename}")
    return output


def _validate_max_seconds(max_seconds: Optional[float]) -> None:
    if max_seconds is not None and (
        isinstance(max_seconds, bool) or not math.isfinite(float(max_seconds)) or max_seconds <= 0
    ):
        raise ValueError("--max-seconds must be finite and greater than 0")


def draw_hud(
    frame_bgr: np.ndarray,
    t: float,
    prob: Optional[float],
    threshold: float,
    alarm: bool,
    banner_until_t: float,
    last_event: Optional[dict],
) -> np.ndarray:
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    max_w = 960
    if w > max_w:
        scale = max_w / w
        vis = cv2.resize(vis, (int(w * scale), int(h * scale)))
        h, w = vis.shape[:2]

    # Top status bar
    cv2.rectangle(vis, (0, 0), (w, 42), (20, 20, 20), -1)
    status_txt = (
        f"t={t:.2f}s | "
        + ("WARM-UP" if prob is None else f"score={prob:.2f} (thr={threshold:.2f})")
    )
    cv2.putText(vis, status_txt, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)

    # Bottom score bar
    bar_h = 26
    pad = 12
    bar_x1, bar_x2 = pad, w - pad
    bar_y1, bar_y2 = h - bar_h - pad, h - pad
    cv2.rectangle(vis, (bar_x1, bar_y1), (bar_x2, bar_y2), (45, 45, 45), -1)

    if prob is not None:
        p_clamped = float(np.clip(prob, 0.0, 1.0))
        fill_x = bar_x1 + int(p_clamped * (bar_x2 - bar_x1))
        bar_color = (0, 0, 220) if (alarm or prob >= threshold) else (0, 180, 90)
        cv2.rectangle(vis, (bar_x1, bar_y1), (fill_x, bar_y2), bar_color, -1)

    # Threshold marker
    thr_x = bar_x1 + int(np.clip(threshold, 0.0, 1.0) * (bar_x2 - bar_x1))
    cv2.line(vis, (thr_x, bar_y1 - 4), (thr_x, bar_y2 + 4), (0, 215, 255), 2)

    # Alert banner when a suspected crash event triggers
    if t <= banner_until_t and last_event is not None:
        ev_score = last_event.get("confidence", prob or 0.0)
        ev_lvl = last_event.get("severity", "-")
        cv2.rectangle(vis, (pad, 52), (w - pad, 104), (0, 0, 210), -1)
        alert_msg = f"CRASH SUSPECTED | score={ev_score:.2f} | level={ev_lvl}"
        cv2.putText(vis, alert_msg, (pad + 12, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    return vis


def run_with_window(
    mon: AccidentMonitor,
    video_path: str,
    max_seconds: Optional[float] = None,
    window_name: str = "Accident Detection Demo",
) -> dict:
    _validate_max_seconds(max_seconds)
    mon.reset()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"cannot open {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    except (TypeError, ValueError):
        fps = 30.0
    if not math.isfinite(fps) or fps < 1:
        fps = 30.0

    events: List[dict] = []
    timeline: List[tuple] = []
    last_prob: Optional[float] = None
    last_alarm = False
    banner_until_t = -1e9
    last_event: Optional[dict] = None
    i = 0

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        while True:
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
            ok, frame = cap.read()
            if not ok:
                break
            t = i / fps
            i += 1
            if max_seconds is not None and t > max_seconds:
                break

            out = mon.process_frame(frame, t)
            if out.prob is not None:
                last_prob = out.prob
            last_alarm = out.alarm
            if out.new_window and out.prob is not None:
                timeline.append((round(t, 3), float(out.prob)))
            if out.event:
                events.append(out.event)
                last_event = out.event
                banner_until_t = t + 2.0

            vis = draw_hud(
                frame_bgr=frame,
                t=t,
                prob=last_prob,
                threshold=mon.threshold,
                alarm=last_alarm,
                banner_until_t=banner_until_t,
                last_event=last_event,
            )
            cv2.imshow(window_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            try:
                visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                break
            if visible < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return {
        "events": events,
        "timeline": timeline,
        "duration_s": round(i / fps, 2),
        "fps": fps,
        "frames_read": i,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="video file")
    ap.add_argument("--out-dir", default="accident_out")
    ap.add_argument("--threshold", type=float, default=None, help="override the threshold in models/accident_cfg.json")
    ap.add_argument("--persistence", type=int, default=None, help="consecutive windows above the threshold")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
    ap.add_argument("--plot", action="store_true", help="save a probability-vs-time PNG (needs matplotlib)")
    ap.add_argument("--show", action="store_true", help="display a live video window with score bar and crash alert")
    a = ap.parse_args()

    _validate_max_seconds(a.max_seconds)
    out_dir = resolve_out_dir(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(a.input).stem
    if not stem or stem in {".", ".."}:
        stem = "video"
    emitter = AccidentEventEmitter(jsonl_path=str(_output_file(out_dir, "events.jsonl")))
    mon = AccidentMonitor(threshold=a.threshold, persistence=a.persistence, emitter=emitter, device=a.device)

    t0 = time.perf_counter()
    if a.show:
        res = run_with_window(mon, a.input, max_seconds=a.max_seconds)
    else:
        res = mon.analyze_video(a.input, max_seconds=a.max_seconds)
    wall = time.perf_counter() - t0

    for ev in res["events"]:
        print(
            f"CRASH SUSPECTED | t={ev['data']['video_time_s']:.2f}s | score={ev['confidence']:.2f} "
            f"| level={ev['severity']} | id={ev['event_id'][:8]}"
        )
    timeline_csv = _output_file(out_dir, f"{stem}_timeline.csv")
    with open(timeline_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "prob"])
        w.writerows(res["timeline"])

    probs = [p for _, p in res["timeline"]]
    print("\nSUMMARY")
    print(
        f"video={stem} duration={res['duration_s']}s events={len(res['events'])} "
        f"max_prob={max(probs) if probs else float('nan'):.3f} "
        f"threshold={mon.threshold} persistence={mon.persistence}"
    )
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
        plt.ylim(0, 1)
        plt.xlabel("time (s)")
        plt.ylabel("crash score")
        plt.title(stem)
        plt.legend(loc="upper left")
        plt.tight_layout()
        try:
            plt.savefig(_output_file(out_dir, f"{stem}_timeline.png"), dpi=110)
        finally:
            plt.close()


if __name__ == "__main__":
    main()