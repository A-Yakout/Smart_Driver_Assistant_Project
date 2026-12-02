from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.config import get_settings
from core.tracker import VehicleTracker


@dataclass
class Detection:
    track_id: int
    class_name: str
    box: tuple[float, float, float, float]
    confidence: float
    class_id: int = -1


_tracker: VehicleTracker | None = None
_previous_positions: dict[int, tuple[float, float]] = {}
_stationary_counts: dict[int, int] = {}
_stationary_classes: dict[int, str] = {}


def filter_stationary_detections(
    detections: list[Detection],
    frame_width: int,
    frame_height: int,
) -> list[Detection]:
    global _previous_positions, _stationary_counts, _stationary_classes
    diagonal = (float(frame_width) ** 2 + float(frame_height) ** 2) ** 0.5
    stationary_threshold = max(2.0, diagonal * 0.012)
    active_ids: set[int] = set()
    filtered: list[Detection] = []

    for detection in detections:
        x1, y1, x2, y2 = detection.box
        center = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
        active_ids.add(detection.track_id)
        previous = _previous_positions.get(detection.track_id)
        if previous is not None:
            displacement = (
                (center[0] - previous[0]) ** 2
                + (center[1] - previous[1]) ** 2
            ) ** 0.5
        else:
            displacement = stationary_threshold + 1.0

        if detection.class_name.lower() == "person":
            if displacement <= stationary_threshold:
                _stationary_counts[detection.track_id] = (
                    _stationary_counts.get(detection.track_id, 0) + 1
                )
            else:
                _stationary_counts[detection.track_id] = 0
            _stationary_classes[detection.track_id] = detection.class_name
            if _stationary_counts[detection.track_id] >= 5:
                _previous_positions[detection.track_id] = center
                continue
        else:
            _stationary_counts[detection.track_id] = 0
            _stationary_classes[detection.track_id] = detection.class_name

        _previous_positions[detection.track_id] = center
        filtered.append(detection)

    missing = set(_previous_positions).difference(active_ids)
    for track_id in missing:
        _previous_positions.pop(track_id, None)
        _stationary_counts.pop(track_id, None)
        _stationary_classes.pop(track_id, None)
    return filtered


def get_detections(frame: np.ndarray) -> list[Detection]:
    global _tracker
    if _tracker is None:
        settings = get_settings()
        _tracker = VehicleTracker(
            settings.detection,
            settings.tracking,
            half=settings.performance.half_precision,
        )
    tracked, _ = _tracker.track(frame)
    detections = [
        Detection(
            track_id=obj.track_id,
            class_name=obj.class_name,
            box=obj.bbox,
            confidence=obj.confidence,
            class_id=obj.class_id,
        )
        for obj in tracked
    ]
    return filter_stationary_detections(
        detections,
        frame.shape[1],
        frame.shape[0],
    )
