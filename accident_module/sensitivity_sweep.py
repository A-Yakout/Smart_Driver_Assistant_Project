"""Evaluate fixed threshold/persistence operating points without changing model weights."""
from __future__ import annotations

import argparse
import csv
import math
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2

from .accident_monitor import AccidentEventEmitter, AccidentMonitor

MODULE_DIR = Path(__file__).resolve().parent
OOF_SCORE_COLUMN = "motion+clip+emb|xgb"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
FIELDS = [
    "dataset",
    "threshold",
    "persistence",
    "clips_total",
    "crash_clips",
    "crash_clips_with_onset",
    "crash_detected_clips",
    "crash_recall",
    "normal_clips",
    "normal_false_alarm_clips",
    "normal_false_alarm_rate",
    "hard_negative_clips",
    "hard_negative_false_alarm_clips",
    "hard_negative_false_alarm_rate",
    "alarm_events",
    "processing_time_s",
    "video_duration_s",
    "real_time_factor_x",
    "effective_fps",
    "metric_notes",
]


def parse_thresholds(value: str) -> List[float]:
    try:
        thresholds = [float(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("thresholds must be comma-separated numbers") from exc
    if not thresholds or any(not math.isfinite(t) or not 0.0 < t < 1.0 for t in thresholds):
        raise argparse.ArgumentTypeError("each threshold must be finite and between 0 and 1")
    if len(set(thresholds)) != len(thresholds):
        raise argparse.ArgumentTypeError("thresholds must not contain duplicates")
    return thresholds


def parse_persistences(value: str) -> List[int]:
    try:
        persistences = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("persistence values must be comma-separated integers") from exc
    if not persistences or any(p < 1 for p in persistences):
        raise argparse.ArgumentTypeError("each persistence value must be at least 1")
    if len(set(persistences)) != len(persistences):
        raise argparse.ArgumentTypeError("persistence values must not contain duplicates")
    return persistences


def alarm_flags(
    scores: Sequence[Tuple[float, float]],
    threshold: float,
    persistence: int,
    cooldown_s: float,
) -> Tuple[List[bool], int]:
    recent: deque = deque(maxlen=persistence)
    flags: List[bool] = []
    events = 0
    was_alarm = False
    last_event_t = -math.inf
    for t, score in scores:
        if not math.isfinite(t) or not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("evaluation scores and timestamps must be finite; scores must be between 0 and 1")
        recent.append(score >= threshold)
        alarm = len(recent) == persistence and all(recent)
        if alarm and not was_alarm and t - last_event_t >= cooldown_s:
            events += 1
            last_event_t = t
        was_alarm = alarm
        flags.append(alarm)
    return flags, events


def load_oof(path: Path) -> Dict[Tuple[str, str], List[dict]]:
    if not path.is_file():
        raise FileNotFoundError(f"OOF prediction file not found: {path}")
    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    required = {"source", "vid", "start", "end", "label", OOF_SCORE_COLUMN}
    try:
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(f"OOF predictions are missing columns: {', '.join(sorted(missing))}")
            for line_number, row in enumerate(reader, start=2):
                raw_score = row.get(OOF_SCORE_COLUMN, "")
                if not raw_score or raw_score.lower() == "nan":
                    continue
                score = float(raw_score)
                start, end, label = int(row["start"]), int(row["end"]), int(row["label"])
                if not math.isfinite(score) or not 0.0 <= score <= 1.0 or label not in (0, 1):
                    raise ValueError(f"invalid OOF score or label at {path}:{line_number}")
                grouped[(row["source"], row["vid"])].append(
                    {"start": start, "end": end, "label": label, "score": score}
                )
    except OSError as exc:
        raise OSError(f"cannot read OOF prediction file: {path}") from exc
    for rows in grouped.values():
        rows.sort(key=lambda row: row["start"])
    return grouped


def oof_metrics(
    grouped: Dict[Tuple[str, str], List[dict]],
    thresholds: Sequence[float],
    persistences: Sequence[int],
    cooldown_s: float,
) -> List[dict]:
    gap_transitions = 0
    for (source, _), rows in grouped.items():
        step = 2 if source == "crash" else 4
        gap_transitions += sum(
            current["start"] - previous["start"] != step
            for previous, current in zip(rows, rows[1:])
        )

    output = []
    for threshold in thresholds:
        for persistence in persistences:
            crash_total = crash_labeled = crash_detected = 0
            normal_total = normal_false = 0
            alarm_events = 0
            for (source, _), rows in grouped.items():
                scores = [(row["end"] / 10.0, row["score"]) for row in rows]
                flags, event_count = alarm_flags(scores, threshold, persistence, cooldown_s)
                alarm_events += event_count
                if source == "crash":
                    crash_total += 1
                    if any(row["label"] == 1 for row in rows):
                        crash_labeled += 1
                        crash_detected += int(any(flag and row["label"] == 1 for flag, row in zip(flags, rows)))
                elif source == "normal":
                    normal_total += 1
                    normal_false += int(any(flags))

            output.append({
                "dataset": "CCD_OOF",
                "threshold": threshold,
                "persistence": persistence,
                "clips_total": len(grouped),
                "crash_clips": crash_total,
                "crash_clips_with_onset": crash_labeled,
                "crash_detected_clips": crash_detected,
                "crash_recall": _rate(crash_detected, crash_labeled),
                "normal_clips": normal_total,
                "normal_false_alarm_clips": normal_false,
                "normal_false_alarm_rate": _rate(normal_false, normal_total),
                "hard_negative_clips": "",
                "hard_negative_false_alarm_clips": "",
                "hard_negative_false_alarm_rate": "",
                "alarm_events": alarm_events,
                "processing_time_s": "",
                "video_duration_s": "",
                "real_time_factor_x": "",
                "effective_fps": "",
                "metric_notes": (
                    "OOF score column motion+clip+emb|xgb; matches step6_eval.py labels and rolling "
                    f"available rows (not time-gap reset); gap transitions={gap_transitions}; "
                    "runtime metrics unavailable for precomputed scores"
                ),
            })
    return output


def load_onsets(path: Path) -> Dict[str, Optional[float]]:
    if not path.is_file():
        raise FileNotFoundError(f"crash onset labels not found: {path}")
    onsets: Dict[str, Optional[float]] = {}
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not {"video", "onset_s"}.issubset(reader.fieldnames or []):
            raise ValueError(f"crash onset labels require video and onset_s columns: {path}")
        for row in reader:
            name = Path(row["video"]).stem
            raw_onset = (row.get("onset_s") or "").strip()
            onset = float(raw_onset) if raw_onset else None
            if onset is not None and (not math.isfinite(onset) or onset < 0):
                raise ValueError(f"invalid crash onset for {name}: {raw_onset}")
            onsets[name] = onset
    return onsets


def discover_videos(directory: Path, category: str) -> List[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"{category} video directory not found: {directory}")
    videos = sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda path: path.name.lower(),
    )
    if not videos:
        raise FileNotFoundError(f"no supported videos found in {category} directory: {directory}")
    return videos


def local_metrics(
    crash_dir: Path,
    normal_dir: Path,
    hard_negative_dir: Path,
    labels_path: Path,
    thresholds: Sequence[float],
    persistences: Sequence[int],
) -> List[dict]:
    videos = (
        [("crash", path) for path in discover_videos(crash_dir, "crash")]
        + [("normal", path) for path in discover_videos(normal_dir, "normal")]
        + [("hard_negative", path) for path in discover_videos(hard_negative_dir, "hard-negative")]
    )
    onsets = load_onsets(labels_path)
    monitor = AccidentMonitor(emitter=AccidentEventEmitter())
    clip_data = []
    total_processing_s = total_video_s = 0.0
    total_frames = 0

    for category, path in videos:
        started = time.perf_counter()
        result = monitor.analyze_video(str(path))
        processing_s = time.perf_counter() - started
        scores = [(float(t), float(score)) for t, score in result["timeline"]]
        onset = onsets.get(path.stem) if category == "crash" else None
        clip_data.append((category, path.stem, scores, onset))
        total_processing_s += processing_s
        total_video_s += result["frames_read"] / result["fps"]
        total_frames += result["frames_read"]
        print(
            f"VIDEO {category} {path.name}: frames={result['frames_read']} "
            f"duration_s={result['frames_read'] / result['fps']:.3f} "
            f"processing_s={processing_s:.3f}"
        )

    output = []
    for threshold in thresholds:
        for persistence in persistences:
            crash_total = crash_labeled = crash_detected = 0
            normal_total = normal_false = 0
            hard_total = hard_false = 0
            alarm_events = 0
            for category, _, scores, onset in clip_data:
                flags, event_count = alarm_flags(
                    scores, threshold, persistence, monitor.cooldown_s
                )
                alarm_events += event_count
                if category == "crash":
                    crash_total += 1
                    if onset is not None:
                        crash_labeled += 1
                        crash_detected += int(any(
                            flag and t >= onset - 1.0
                            for flag, (t, _) in zip(flags, scores)
                        ))
                elif category == "normal":
                    normal_total += 1
                    normal_false += int(any(flags))
                else:
                    hard_total += 1
                    hard_false += int(any(flags))

            output.append({
                "dataset": "LOCAL_EXTERNAL",
                "threshold": threshold,
                "persistence": persistence,
                "clips_total": len(clip_data),
                "crash_clips": crash_total,
                "crash_clips_with_onset": crash_labeled,
                "crash_detected_clips": crash_detected,
                "crash_recall": _rate(crash_detected, crash_labeled),
                "normal_clips": normal_total,
                "normal_false_alarm_clips": normal_false,
                "normal_false_alarm_rate": _rate(normal_false, normal_total),
                "hard_negative_clips": hard_total,
                "hard_negative_false_alarm_clips": hard_false,
                "hard_negative_false_alarm_rate": _rate(hard_false, hard_total),
                "alarm_events": alarm_events,
                "processing_time_s": round(total_processing_s, 3),
                "video_duration_s": round(total_video_s, 3),
                "real_time_factor_x": _ratio(total_video_s, total_processing_s),
                "effective_fps": _ratio(total_frames, total_processing_s),
                "metric_notes": (
                    "Local video scores computed once and reused for all operating points; "
                    "crash detection matches step8b_external.py (alarm time >= onset_s - 1.0); "
                    "alarm events apply monitor cooldown"
                ),
            })
    return output


def _rate(numerator: int, denominator: int):
    return round(numerator / denominator, 4) if denominator else ""


def _ratio(numerator: float, denominator: float):
    return round(numerator / denominator, 4) if denominator > 0 else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crash-dir", required=True, type=Path)
    parser.add_argument("--normal-dir", required=True, type=Path)
    parser.add_argument("--hard-negative-dir", required=True, type=Path)
    parser.add_argument("--oof-csv", type=Path, default=MODULE_DIR / "results" / "oof_predictions.csv")
    parser.add_argument("--labels-csv", type=Path, default=MODULE_DIR / "results" / "acc_labels.csv")
    parser.add_argument(
        "--thresholds",
        type=parse_thresholds,
        default=parse_thresholds("0.28843173355995855,0.50,0.60,0.70"),
    )
    parser.add_argument("--persistences", type=parse_persistences, default=parse_persistences("2,3"))
    parser.add_argument("--output", type=Path, default=MODULE_DIR / "results" / "sensitivity_sweep.csv")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing the output CSV")
    args = parser.parse_args()

    output_path = args.output if args.output.is_absolute() else MODULE_DIR / args.output
    output_path = output_path.resolve()
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite existing sweep output: {output_path} (use --overwrite)")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    oof = load_oof(args.oof_csv)
    rows = oof_metrics(oof, args.thresholds, args.persistences, cooldown_s=5.0)
    rows.extend(local_metrics(
        args.crash_dir,
        args.normal_dir,
        args.hard_negative_dir,
        args.labels_csv,
        args.thresholds,
        args.persistences,
    ))

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"OOF clips scored: {len(oof)}")
    print(f"Operating points: {len(args.thresholds) * len(args.persistences)}")
    print(f"Results CSV: {output_path}")
    for row in rows:
        print(
            f"{row['dataset']} threshold={row['threshold']:.6g} persistence={row['persistence']} "
            f"crash={row['crash_detected_clips']}/{row['crash_clips_with_onset']} "
            f"recall={row['crash_recall']} normal_FA="
            f"{row['normal_false_alarm_clips']}/{row['normal_clips']} "
            f"hardneg_FA={row['hard_negative_false_alarm_clips']}/{row['hard_negative_clips']} "
            f"processing_s={row['processing_time_s']} RTF={row['real_time_factor_x']} "
            f"effective_FPS={row['effective_fps']}"
        )


if __name__ == "__main__":
    main()
