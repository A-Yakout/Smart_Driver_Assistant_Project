from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
TADS1_ROOT = Path(r"D:\el-kolaya\Graduation Project\tads1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
if TADS1_ROOT.is_dir():
    sys.path.insert(0, str(TADS1_ROOT))

from accident_module.accident_detector import AccidentDetector
from accident_module.detections import get_detections
from accident_module.events import append_events
from accident_module.frame_source import FrameSource
from core.accident_event import AccidentEvent
from core.config import get_settings
from accident_module.signal_classifier import SignalClassifier


STYLE = {
    "reference_height": 720,
    "banner_seconds": 2.5,
    "banner_height_ratio": 0.097,
    "status_height_ratio": 0.075,
    "status_width_ratio": 0.34,
    "status_alpha": 0.72,
    "font_scale": 0.58,
    "font_thickness": 1,
    "box_thickness": 1,
    "min_confidence_label": 0.50,
    "box_colors": {
        "car": (65, 170, 245),
        "truck": (55, 210, 180),
        "bus": (150, 115, 245),
        "motorcycle": (245, 175, 55),
        "person": (240, 120, 180),
        "other": (210, 210, 210),
    },
    "confirmed": (0, 0, 255),
    "candidate": (0, 165, 255),
    "status": (20, 20, 20),
    "status_text": (245, 245, 245),
    "banner_text": (255, 255, 255),
}


def scale_overlay(frame_height: int) -> dict[str, float | int]:
    scale = max(0.67, min(1.5, frame_height / float(STYLE["reference_height"])))
    return {
        "scale": scale,
        "font_scale": float(STYLE["font_scale"]) * scale,
        "thickness": max(1, round(float(STYLE["font_thickness"]) * scale)),
        "box_thickness": max(1, round(float(STYLE["box_thickness"]) * scale)),
        "banner_height": max(32, round(frame_height * float(STYLE["banner_height_ratio"]))),
        "status_height": max(38, round(frame_height * float(STYLE["status_height_ratio"]))),
        "status_width": max(260, round(frame_height * 1.777778 * float(STYLE["status_width_ratio"]))),
        "padding": max(8, round(10 * scale)),
    }


def box_color(class_name: str) -> tuple[int, int, int]:
    return STYLE["box_colors"].get(class_name.lower(), STYLE["box_colors"]["other"])


def filter_sane_detections(detections, frame_width: int, frame_height: int):
    frame_area = float(frame_width * frame_height)
    sane = []
    for detection in detections:
        x1, y1, x2, y2 = map(float, detection.box)
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if box_area > 0.55 * frame_area:
            continue
        sane.append(detection)

    kept = []
    for candidate in sorted(sane, key=lambda item: item.confidence, reverse=True):
        cx1, cy1, cx2, cy2 = map(float, candidate.box)
        duplicate = False
        for existing in kept:
            ex1, ey1, ex2, ey2 = map(float, existing.box)
            ix1, iy1 = max(cx1, ex1), max(cy1, ey1)
            ix2, iy2 = min(cx2, ex2), min(cy2, ey2)
            intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            candidate_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
            existing_area = max(0.0, ex2 - ex1) * max(0.0, ey2 - ey1)
            union = candidate_area + existing_area - intersection
            iou = intersection / union if union > 0 else 0.0
            if iou > 0.85:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle"}


def select_confirmed_track_ids(results, detections):
    selected = set()
    detections_by_id = {detection.track_id: detection for detection in detections}
    for result in results:
        highlighted = getattr(result, "highlight_track_ids", ()) or ()
        for track_id in highlighted:
            if track_id in detections_by_id:
                selected.add(track_id)

        record_track_ids = getattr(result.incident, "track_ids", ()) or ()
        vehicle_ids = [
            track_id
            for track_id in record_track_ids
            if track_id in detections_by_id
            and detections_by_id[track_id].class_name.lower() in VEHICLE_LABELS
        ]
        if vehicle_ids:
            selected.update(vehicle_ids[:2])
            continue
        for track_id in record_track_ids:
            if track_id in detections_by_id:
                selected.add(track_id)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Live-like standalone accident demo")
    parser.add_argument("--input")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--no-sound", action="store_true")
    parser.add_argument("--webcam", type=int)
    parser.add_argument("--clip", choices=("on", "off"), default="on")
    parser.add_argument("--config", default=None)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--use-signal-classifier",
        action="store_true",
        help="Gate confirmed rule events with the local logistic signal classifier",
    )
    args = parser.parse_args()

    if args.input and args.webcam is not None:
        parser.error("use either --input or --webcam")
    if not args.input and args.webcam is None:
        parser.error("--input or --webcam is required")

    analysis_dir = ROOT / "_analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = analysis_dir / "overlay_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem if args.input else "webcam"
    config_name = "original" if not args.config else Path(args.config).stem
    run_index = 1
    while (analysis_dir / f"demo_output_{stem}_{config_name}_{run_index}.mp4").exists():
        run_index += 1
    output_path = analysis_dir / f"demo_output_{stem}_{config_name}_{run_index}.mp4"
    events_path = analysis_dir / f"events_{stem}_{config_name}_{run_index}.jsonl"

    config_path = str(Path(args.config).resolve()) if args.config else None
    if config_path and not Path(config_path).is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    source = (
        FrameSource.webcam(args.webcam)
        if args.webcam is not None
        else FrameSource.video(args.input, realtime=args.realtime)
    )
    detector = AccidentDetector(
        warmup_frames=0,
        clip_enabled=args.clip == "on",
    )
    signal_classifier = None
    if args.use_signal_classifier:
        artifact = ROOT / "signal_classifier_logistic.json"
        if artifact.is_file():
            signal_classifier = SignalClassifier(artifact)
        else:
            print(
                "[classifier] artifact missing; safely falling back to rule-based scorer"
            )
    events = []
    frame_count = 0
    started = time.perf_counter()
    banner_until_sec = -1.0
    preview_saved_without_banner = False
    preview_saved_with_banner = False
    writer: cv2.VideoWriter | None = None
    winsound = None
    if not args.no_sound:
        try:
            import winsound
        except ImportError:
            pass

    with source:
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            source.fps,
            (source.width or 1280, source.height or 720),
        )
        for packet in source:
            if args.max_seconds is not None and packet.timestamp_sec > args.max_seconds:
                break
            detections = get_detections(packet.frame)
            detections = filter_sane_detections(
                detections,
                packet.frame.shape[1],
                packet.frame.shape[0],
            )
            confirmed = detector.process(
                packet.frame,
                detections,
                packet.timestamp_sec,
                video_path=str(args.input) if args.input else f"webcam:{args.webcam}",
            )
            if signal_classifier is not None:
                filtered_confirmed = []
                for result in confirmed:
                    evidence = dict(getattr(result.incident, "evidence", {}) or {})
                    candidate_frame = getattr(
                        result.incident,
                        "candidate_frame_index",
                        result.incident.frame_index,
                    )
                    probability = signal_classifier.predict_probability(
                        evidence,
                        int(candidate_frame),
                        int(result.incident.frame_index),
                    )
                    if probability is None or probability >= signal_classifier.threshold:
                        filtered_confirmed.append(result)
                confirmed = filtered_confirmed

            annotated = packet.frame.copy()
            overlay = scale_overlay(source.height or annotated.shape[0])
            confirmed_track_ids = select_confirmed_track_ids(
                confirmed,
                detections,
            )
            for detection in detections:
                x1, y1, x2, y2 = map(int, detection.box)
                color = (
                    STYLE["confirmed"]
                    if detection.track_id in confirmed_track_ids
                    else box_color(detection.class_name)
                )
                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    color,
                    int(overlay["box_thickness"]),
                )
                label = f"{detection.class_name} #{detection.track_id}"
                if detection.confidence >= float(STYLE["min_confidence_label"]):
                    label += f" {detection.confidence:.2f}"
                text_size = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    float(overlay["font_scale"]),
                    int(overlay["thickness"]),
                )[0]
                label_y = max(y1 - int(overlay["padding"]), text_size[1] + int(overlay["padding"]))
                cv2.rectangle(
                    annotated,
                    (x1, label_y - text_size[1] - int(overlay["padding"])),
                    (x1 + text_size[0] + int(overlay["padding"]) * 2, label_y + int(overlay["padding"]) // 2),
                    color,
                    -1,
                )
                cv2.putText(
                    annotated,
                    label,
                    (x1 + int(overlay["padding"]), label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    float(overlay["font_scale"]),
                    (255, 255, 255),
                    int(overlay["thickness"]),
                    cv2.LINE_AA,
                )

            settings = get_settings(config_path)
            mode_name = "SIG" if signal_classifier is not None else "RULE"
            mode_text = "ACCIDENT DETECTED" if confirmed else f"MONITORING/{mode_name}"
            status_text = (
                f"{mode_text} | CLIP={'ON' if args.clip == 'on' else 'OFF'} "
                f"| config={config_name} | t={packet.timestamp_sec:.2f}s "
                f"| fps={frame_count / max(time.perf_counter() - started, 1e-6):.1f}"
            )
            status_overlay = annotated.copy()
            cv2.rectangle(
                status_overlay,
                (int(overlay["padding"]), int(overlay["padding"])),
                (
                    int(overlay["status_width"]) + int(overlay["padding"]),
                    int(overlay["status_height"]) + int(overlay["padding"]),
                ),
                STYLE["status"],
                -1,
            )
            cv2.addWeighted(
                status_overlay,
                float(STYLE["status_alpha"]),
                annotated,
                1.0 - float(STYLE["status_alpha"]),
                0,
                annotated,
            )
            cv2.putText(
                annotated,
                status_text,
                (int(overlay["padding"]) * 2, int(overlay["padding"]) * 2 + int(overlay["font_scale"] * 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                float(overlay["font_scale"]) * 0.82,
                STYLE["status_text"],
                int(overlay["thickness"]),
                cv2.LINE_AA,
            )

            banner_event = None
            for result in confirmed:
                event_score = result.event.score
                event = append_events(
                    events_path,
                    AccidentEvent.from_incident_record(result.incident),
                )
                events.append(event)
                print(
                    f"ACCIDENT DETECTED | type={event['event_type']} | "
                    f"severity={event['severity']} | time={float(event['timestamp']):.2f}s | "
                    f"confidence={event_score:.2f} (heuristic) | frame={int(event['frame_index'])}"
                )
                if winsound is not None:
                    winsound.Beep(1000, 500)
                banner_until_sec = packet.timestamp_sec + float(STYLE["banner_seconds"])
                banner_event = (event, event_score)

            if packet.timestamp_sec <= banner_until_sec:
                if banner_event is not None:
                    banner_event_payload, banner_score = banner_event
                    banner_severity = banner_event_payload["severity"]
                    banner_time = float(banner_event_payload["timestamp"])
                else:
                    latest = events[-1] if events else None
                    banner_severity = latest["severity"] if latest else "unknown"
                    banner_score = float(latest["confidence_score"]) if latest else 0.0
                    banner_time = float(latest["timestamp"]) if latest else packet.timestamp_sec
                banner_text = (
                    f"ACCIDENT DETECTED | {banner_time:.2f}s "
                    f"| {banner_severity} | score={banner_score:.2f}"
                )
                banner_height = int(overlay["banner_height"])
                cv2.rectangle(
                    annotated,
                    (0, 0),
                    (source.width or annotated.shape[1], banner_height),
                    (0, 0, 255),
                    -1,
                )
                cv2.putText(
                    annotated,
                    banner_text,
                    (int(overlay["padding"]), banner_height - int(overlay["padding"])),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    float(overlay["font_scale"]),
                    STYLE["banner_text"],
                    int(overlay["thickness"]),
                    cv2.LINE_AA,
                )

            if not preview_saved_without_banner and packet.frame_index == 0:
                preview_index = 1
                while (preview_dir / f"without_banner_{preview_index}.jpg").exists():
                    preview_index += 1
                cv2.imwrite(
                    str(preview_dir / f"without_banner_{preview_index}.jpg"),
                    annotated,
                )
                preview_saved_without_banner = True
            if (
                not preview_saved_with_banner
                and confirmed
                and packet.timestamp_sec <= banner_until_sec
            ):
                preview_index = 1
                while (preview_dir / f"with_banner_{preview_index}.jpg").exists():
                    preview_index += 1
                cv2.imwrite(
                    str(preview_dir / f"with_banner_{preview_index}.jpg"),
                    annotated,
                )
                preview_saved_with_banner = True

            writer.write(annotated)
            if not args.no_display:
                try:
                    cv2.imshow("Accident Detection", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    pass
            frame_count += 1

        writer.release()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    average_fps = frame_count / elapsed if elapsed > 0 else 0.0
    settings = get_settings(config_path)
    device = "GPU" if settings.detection.device.lower().startswith("cuda") else "CPU"

    incidents_dir = analysis_dir / "incidents"
    incidents_dir.mkdir(parents=True, exist_ok=True)
    merged = []
    for event in sorted(events, key=lambda item: float(item["timestamp"])):
        timestamp = float(event["timestamp"])
        if not merged or timestamp - float(merged[-1][-1]["timestamp"]) > 5.0:
            merged.append([event])
        else:
            merged[-1].append(event)

    incident_records = []
    capture = cv2.VideoCapture(str(args.input)) if args.input else None
    fps = capture.get(cv2.CAP_PROP_FPS) if capture is not None else (source.fps or 30.0)
    fps = fps if fps and fps > 0 else 30.0
    frame_count_in_video = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if capture is not None else 0
    for incident_index, group in enumerate(merged, start=1):
        representative = max(
            group,
            key=lambda item: (
                float(item["timestamp"]),
                int(item["frame_index"]),
            ),
        )
        timestamp = float(representative["timestamp"])
        frame_index = int(representative["frame_index"])
        evidence_frames = []
        if capture is not None:
            for offset, label in ((-1.0, "minus_1s"), (0.0, "at"), (1.0, "plus_1s")):
                target = max(0, min(max(frame_count_in_video - 1, 0),
                                    frame_index + round(offset * fps)))
                capture.set(cv2.CAP_PROP_POS_FRAMES, target)
                ok, frame = capture.read()
                if ok:
                    evidence_dir = incidents_dir / f"{stem}_{config_name}_{run_index}_{incident_index:03d}"
                    evidence_dir.mkdir(parents=True, exist_ok=True)
                    evidence_path = evidence_dir / f"{label}_frame_{target}_second_{target / fps:.2f}.jpg"
                    cv2.putText(
                        frame,
                        f"frame={target} | second={target / fps:.2f}",
                        (18, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imwrite(str(evidence_path), frame)
                    evidence_frames.append(str(evidence_path))

        incident = {
            "event_id": str(uuid.uuid4()),
            "event_type": representative["event_type"],
            "timestamp": timestamp,
            "video_path": str(args.input) if args.input else None,
            "frame_index": frame_index,
            "confidence_score": float(representative["confidence_score"]),
            "confidence_kind": "uncalibrated_heuristic_score",
            "severity": representative["severity"],
            "tracked_objects": representative["tracked_objects"],
            "evidence": representative["evidence"],
            "evidence_frames": evidence_frames,
            "confirmation_status": "confirmed",
        }
        incident_path = incidents_dir / (
            f"{stem}_{config_name}_{run_index}_{incident_index:03d}.json"
        )
        incident_path.write_text(json.dumps(incident, ensure_ascii=False, indent=2), encoding="utf-8")
        incident_records.append(incident)
    if capture is not None:
        capture.release()

    timestamps = ", ".join(
        f"{item['timestamp']:.2f}s" for item in incident_records
    ) or "none"
    print("SUMMARY")
    print(f"number_of_incidents={len(incident_records)}")
    print(f"timestamps={timestamps}")
    print(f"average_fps={average_fps:.2f}")
    print(f"device={device}")


if __name__ == "__main__":
    main()
