from __future__ import annotations

import time
from dataclasses import dataclass

from core.collision import CollisionScorer, ScoredEvent
from core.config import get_settings
from core.clip_filter import ClipFalsePositiveFilter
from core.cooldown_tracker import CooldownTracker
from core.incident_manager import IncidentManager
from core.motion import MotionAnalyzer
from core.tracker import TrackedObject
from core.incident_manager import IncidentRecord

from .detections import Detection


@dataclass
class AccidentResult:
    event: ScoredEvent
    timestamp_sec: float
    incident: IncidentRecord
    highlight_track_ids: tuple[int, ...] = ()


class AccidentDetector:
    def __init__(
        self,
        warmup_frames: int = 10,
        cooldown_seconds: float = 5.0,
        decel_threshold: float = 0.40,
        min_signals: int = 2,
        confirm_frames: int = 3,
        iou_threshold: float = 0.25,
        proximity_px: float = 80.0,
        clip_enabled: bool = False,
    ) -> None:
        settings = get_settings()
        settings.collision.decel_threshold = decel_threshold
        settings.collision.min_signals = min_signals
        settings.collision.confirm_frames = confirm_frames
        settings.collision.iou_threshold = iou_threshold
        settings.near_miss.proximity_px = proximity_px

        self.warmup_frames = warmup_frames
        self.cooldown_seconds = cooldown_seconds
        self.confirm_frames = confirm_frames
        self.motion = MotionAnalyzer(
            meters_per_pixel=None,
            optical_flow_interval=settings.performance.optical_flow_interval,
        )
        self.scorer = CollisionScorer(settings.collision, settings.near_miss, self.motion)
        settings.clip_filter.enabled = clip_enabled
        self.clip_filter = ClipFalsePositiveFilter(settings.clip_filter)
        self.incident_manager = IncidentManager(
            settings.collision,
            self.clip_filter,
            cooldown_tracker=CooldownTracker(
                settings.collision.cooldown_seconds,
                settings.collision.cooldown_distance_px,
            ),
            human_confirm_enabled=False,
        )
        self.frame_count = 0
        self._flow_baseline = 0.0
        self._flow_samples = 0
        self._last_flow = 0.0

    def process(
        self,
        frame,
        detections: list[Detection],
        timestamp_sec: float | None = None,
        video_path: str | None = None,
    ) -> list[AccidentResult]:
        self.frame_count += 1
        tracked = [
            TrackedObject(
                track_id=d.track_id,
                bbox=d.box,
                confidence=d.confidence,
                class_id=d.class_id,
                class_name=d.class_name,
            )
            for d in detections
        ]

        flow = self.motion.update_optical_flow(frame)
        if flow is not None:
            self._last_flow = flow
            self._flow_samples += 1
            self._flow_baseline += (flow - self._flow_baseline) / self._flow_samples

        event_timestamp_sec = timestamp_sec if timestamp_sec is not None else 0.0
        snapshots = self.motion.update(tracked, self.frame_count - 1)
        events = self.scorer.evaluate(
            snapshots,
            self.frame_count - 1,
            event_timestamp_sec,
            self._last_flow,
            self._flow_baseline,
        )

        snapshots_by_id = {snapshot.track_id: snapshot for snapshot in snapshots}
        safe_events = []
        for event in events:
            if event.event_type != "collision" or not event.track_ids:
                safe_events.append(event)
                continue

            pair_speeds = [
                snapshots_by_id[track_id].speed
                for track_id in event.track_ids
                if track_id in snapshots_by_id
            ]
            has_stationary = any(speed < 1.5 for speed in pair_speeds)
            has_moving = any(speed > 3.0 for speed in pair_speeds)
            abrupt_signals = {
                "decel",
                "trajectory_anomaly",
                "track_loss",
            }.intersection(event.signals)
            iou = float(event.evidence.get("iou", 0.0))
            passing_near_parked = (
                has_stationary
                and has_moving
                and not abrupt_signals
                and iou < 0.45
            )
            if not passing_near_parked:
                safe_events.append(event)
        events = safe_events
        if self.frame_count <= self.warmup_frames:
            return []

        for event in events:
            event.timestamp_sec = event_timestamp_sec

        records = self.incident_manager.process_events(
            events,
            frame,
            decision_time_sec=timestamp_sec,
            frame_index=self.frame_count - 1,
            video_path=video_path,
        )
        results: list[AccidentResult] = []
        for record in records:
            from core.collision import ScoredEvent
            record_track_ids = tuple(sorted(record.track_ids or ()))
            highlight_ids = set(record_track_ids)
            anchor_snapshots = [
                snapshots_by_id[track_id]
                for track_id in record_track_ids
                if track_id in snapshots_by_id
            ]
            if anchor_snapshots:
                for snapshot in snapshots:
                    if snapshot.class_name.lower() not in {
                        "car",
                        "truck",
                        "bus",
                        "motorcycle",
                    }:
                        continue
                    if snapshot.track_id in record_track_ids:
                        continue
                    for anchor in anchor_snapshots:
                        overlap = (
                            min(snapshot.bbox[2], anchor.bbox[2])
                            - max(snapshot.bbox[0], anchor.bbox[0])
                        ) > 0 and (
                            min(snapshot.bbox[3], anchor.bbox[3])
                            - max(snapshot.bbox[1], anchor.bbox[1])
                        ) > 0
                        overlap_area = 0.0
                        if overlap:
                            overlap_area = (
                                (
                                    min(snapshot.bbox[2], anchor.bbox[2])
                                    - max(snapshot.bbox[0], anchor.bbox[0])
                                )
                                * (
                                    min(snapshot.bbox[3], anchor.bbox[3])
                                    - max(snapshot.bbox[1], anchor.bbox[1])
                                )
                            )
                            snapshot_area = (
                                max(0.0, snapshot.bbox[2] - snapshot.bbox[0])
                                * max(0.0, snapshot.bbox[3] - snapshot.bbox[1])
                            )
                            anchor_area = (
                                max(0.0, anchor.bbox[2] - anchor.bbox[0])
                                * max(0.0, anchor.bbox[3] - anchor.bbox[1])
                            )
                            overlap_iou = overlap_area / max(
                                1.0,
                                snapshot_area + anchor_area - overlap_area,
                            )
                        else:
                            overlap_iou = 0.0
                        motion_change = (
                            snapshot.speed > 2.0
                            or snapshot.acceleration != 0.0
                            or snapshot.heading_change > 20.0
                        )
                        strong_pair_evidence = bool(
                            {"decel", "trajectory_anomaly", "track_loss"}
                            .intersection(record.signals)
                        )
                        if overlap_iou >= 0.25 and strong_pair_evidence and motion_change:
                            highlight_ids.add(snapshot.track_id)
            event = ScoredEvent(
                event_type=record.event_type,
                severity=record.severity,
                score=record.score,
                signals=record.signals,
                track_ids=record.track_ids,
                location=record.location,
                frame_index=record.frame_index,
                timestamp_sec=record.timestamp_sec,
                evidence=dict(record.evidence),
            )
            results.append(
                AccidentResult(
                    event=event,
                    timestamp_sec=event_timestamp_sec,
                    incident=record,
                    highlight_track_ids=tuple(sorted(highlight_ids)),
                )
            )
        return results
