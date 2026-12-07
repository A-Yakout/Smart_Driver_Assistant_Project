"""
AccidentMonitor - detects a suspected crash from a dashcam stream and emits an Event-Schema event.

Usage (live / frame by frame):
    mon = AccidentMonitor()
    for frame, t in source:                  # t = timestamp in seconds
        out = mon.process_frame(frame, t)
        if out.event:                        # a dict in the shared Event Schema (type="crash_suspected")
            send_to_alert_engine(out.event)

Usage (a video file):
    result = AccidentMonitor().analyze_video("clip.mp4")

Design notes
- Frames are sub-sampled to ~10 FPS (the training rate). One decision every 0.2 s on the last 1.6 s.
- The first 1.6 s after start()/reset() is a warm-up: no decision is produced.
- The probability is NOT calibrated and the "severity" in the event is derived from it (not injury severity).
- Nothing is sent anywhere from this module; no emergency service is contacted.
"""
from __future__ import annotations

import json
import math
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Deque, List, Optional

import cv2
import numpy as np

from .features import (STRIDE, TARGET_FPS, WIN, ClipEmbedder, MotionTracker, resize_max,
                       validate_frame, window_vector)

_MODELS_DIR = Path(__file__).resolve().parent / "models"


def _readable_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    try:
        with path.open("rb") as file:
            file.read(1)
    except OSError as exc:
        raise OSError(f"{label} file is not readable: {path}") from exc
    return path


def _finite_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _validate_max_seconds(max_seconds: Optional[float]) -> None:
    if max_seconds is not None and _finite_float(max_seconds, "max_seconds") <= 0:
        raise ValueError("max_seconds must be finite and greater than 0 when provided")


@dataclass
class AccidentOutput:
    t: float
    sampled: bool                    # False if this frame was skipped by the 10 FPS sampler
    ready: bool                      # False during warm-up (fewer than 16 sampled frames)
    prob: Optional[float]            # latest window probability (None until the first window)
    alarm: bool                      # persistence-confirmed alarm state
    event: Optional[dict] = None     # set only on the frame where a new alarm starts
    new_window: bool = False         # True when a new decision (window probability) was just computed


class AccidentEventEmitter:
    """Builds events in the project Event Schema (and optionally appends them to a JSONL file)."""
    SCHEMA_VERSION = "0.1"
    MODULE = "accident_detection"
    TYPE = "crash_suspected"

    def __init__(self, trip_id: str = "trip_demo", driver_id: str = "driver_demo",
                 jsonl_path: Optional[str] = None):
        self.trip_id, self.driver_id = trip_id, driver_id
        self.jsonl_path = jsonl_path
        self.location = {"lat": None, "lon": None, "simulated": True}

    def set_location(self, lat: float, lon: float) -> None:
        """The Edge App passes the simulated GPS position here."""
        self.location = {
            "lat": _finite_float(lat, "latitude"),
            "lon": _finite_float(lon, "longitude"),
            "simulated": True,
        }

    @staticmethod
    def severity_from_prob(p: float) -> int:
        """1-4 from the model probability. A heuristic level, not an injury/crash severity."""
        p = _finite_float(p, "crash score")
        if not 0.0 <= p <= 1.0:
            raise ValueError("crash score must be finite and between 0 and 1")
        return 1 if p < 0.4 else 2 if p < 0.6 else 3 if p < 0.8 else 4

    def build(self, prob: float, t: float, threshold: float, persistence: int) -> dict:
        prob = _finite_float(prob, "crash score")
        t = _finite_float(t, "event time")
        threshold = _finite_float(threshold, "threshold")
        if t < 0:
            raise ValueError("event time must be finite and non-negative")
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be finite and between 0 and 1")
        if isinstance(persistence, bool) or int(persistence) != persistence or persistence < 1:
            raise ValueError("persistence must be an integer greater than or equal to 1")
        return {
            "schema_version": self.SCHEMA_VERSION,
            "event_id": str(uuid.uuid4()),
            "trip_id": self.trip_id,
            "driver_id": self.driver_id,
            "type": self.TYPE,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": self.severity_from_prob(prob),
            "confidence": round(float(prob), 3),          # model score, not a calibrated probability
            "module": self.MODULE,
            "location": dict(self.location),
            "data": {"video_time_s": round(float(t), 2), "threshold": threshold,
                     "persistence_windows": persistence, "model": "ccd_xgb_v1"},
            "status": "new",
        }

    def write(self, event: dict) -> None:
        if self.jsonl_path:
            Path(self.jsonl_path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")


class AccidentMonitor:
    def __init__(self, model_path: Optional[str] = None, cfg_path: Optional[str] = None,
                 threshold: Optional[float] = None, persistence: Optional[int] = None,
                 cooldown_s: float = 5.0, emitter: Optional[AccidentEventEmitter] = None,
                 embedder: Optional[Callable] = None, model=None, device: Optional[str] = None):
        config_file = _readable_file(Path(cfg_path or _MODELS_DIR / "accident_cfg.json"), "model config")
        try:
            with config_file.open("r", encoding="utf-8") as file:
                cfg = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"model config is unreadable or invalid JSON: {config_file}") from exc
        if not isinstance(cfg, dict) or "threshold" not in cfg or "persistence_windows" not in cfg:
            raise ValueError(f"model config is missing threshold or persistence_windows: {config_file}")
        try:
            self.threshold = float(threshold if threshold is not None else cfg["threshold"])
        except (TypeError, ValueError) as exc:
            raise ValueError("threshold must be a finite number between 0 and 1") from exc
        if not math.isfinite(self.threshold) or not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be finite and between 0 and 1")
        raw_persistence = persistence if persistence is not None else cfg["persistence_windows"]
        if isinstance(raw_persistence, bool):
            raise ValueError("persistence must be an integer greater than or equal to 1")
        persistence_value = _finite_float(raw_persistence, "persistence")
        if persistence_value < 1 or not persistence_value.is_integer():
            raise ValueError("persistence must be an integer greater than or equal to 1")
        self.persistence = int(persistence_value)
        cooldown_s = _finite_float(cooldown_s, "cooldown_s")
        if cooldown_s < 0:
            raise ValueError("cooldown_s must be finite and greater than or equal to 0")
        self.cooldown_s = cooldown_s
        if model is None:
            from xgboost import XGBClassifier
            model = XGBClassifier()
            weights_file = _readable_file(Path(model_path or _MODELS_DIR / "accident_xgb.json"), "model weights")
            model.load_model(str(weights_file))
        self.model = model
        self.embedder = embedder or ClipEmbedder(device=device)   # CLIP loads on first use
        self.emitter = emitter or AccidentEventEmitter()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Call at the start of every trip / video."""
        self._emb: Deque[np.ndarray] = deque(maxlen=WIN)
        self._mot: Deque[np.ndarray] = deque(maxlen=WIN)
        self._motion = MotionTracker()
        self._raw: Deque[bool] = deque(maxlen=self.persistence)
        self._kept = 0
        self._last_kept_t: Optional[float] = None
        self._prev_t: Optional[float] = None
        self._last_event_t = -1e9
        self._prev_alarm = False
        self._prob: Optional[float] = None

    def _should_keep(self, t: float) -> bool:
        """Sub-sample to ~TARGET_FPS using the nearest source frame to each 0.1 s tick."""
        period = 1.0 / TARGET_FPS
        keep = True
        if self._last_kept_t is not None:
            frame_dt = (t - self._prev_t) if self._prev_t is not None else 0.0
            keep = (t - self._last_kept_t) + 0.5 * frame_dt >= period - 1e-6
        self._prev_t = t
        return keep

    # ------------------------------------------------------------------ main API
    def process_frame(self, frame_bgr: np.ndarray, t: float) -> AccidentOutput:
        t = _finite_float(t, "frame timestamp")
        if t < 0:
            raise ValueError("frame timestamp must be finite and non-negative")
        validate_frame(frame_bgr)
        if not self._should_keep(t):
            return AccidentOutput(t, False, len(self._emb) == WIN, self._prob, self._prev_alarm)
        self._last_kept_t = t
        frame = resize_max(frame_bgr)
        embedding = np.asarray(self.embedder([frame]))
        if embedding.shape != (1, 512) or not np.isfinite(embedding).all():
            raise ValueError("frame embedder must return one finite 512-value embedding")
        motion = self._motion.update(frame)
        if motion.shape != (3,) or not np.isfinite(motion).all():
            raise ValueError("motion features must contain three finite values")
        self._emb.append(embedding[0])
        self._mot.append(motion)
        self._kept += 1
        if self._kept == 2:                       # training convention: motion[0] = motion[1]
            self._mot[0] = self._mot[1].copy()

        ready = len(self._emb) == WIN
        if not ready or (self._kept - WIN) % STRIDE != 0:
            return AccidentOutput(t, True, ready, self._prob, self._prev_alarm)

        vec = window_vector(np.stack(self._emb), np.stack(self._mot), 0, WIN)
        if not np.isfinite(vec).all():
            raise ValueError("model input features contain non-finite values")
        scores = np.asarray(self.model.predict_proba(vec[None]))
        if scores.shape != (1, 2) or not np.isfinite(scores).all():
            raise ValueError("model must return two finite class scores for each frame window")
        self._prob = float(scores[0, 1])
        if not 0.0 <= self._prob <= 1.0:
            raise ValueError("model crash score must be between 0 and 1")
        self._raw.append(self._prob >= self.threshold)
        alarm = len(self._raw) == self.persistence and all(self._raw)

        event = None
        if alarm and not self._prev_alarm and t - self._last_event_t >= self.cooldown_s:
            event = self.emitter.build(self._prob, t, self.threshold, self.persistence)
            self.emitter.write(event)
            self._last_event_t = t
        self._prev_alarm = alarm
        return AccidentOutput(t, True, True, self._prob, alarm, event, True)

    def analyze_video(self, path: str, max_seconds: Optional[float] = None) -> dict:
        """Run on a video file. Returns {'events': [...], 'timeline': [(t, prob), ...], 'duration_s': ...}."""
        _validate_max_seconds(max_seconds)
        self.reset()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise FileNotFoundError(f"cannot open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(float(fps)) or fps < 1:
            fps = 30.0
        events: List[dict] = []
        timeline: List[tuple] = []
        i = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = i / fps
                i += 1
                if max_seconds is not None and t > max_seconds:
                    break
                out = self.process_frame(frame, t)
                if out.new_window:
                    timeline.append((round(t, 3), float(out.prob)))
                if out.event:
                    events.append(out.event)
        finally:
            cap.release()
        return {
            "events": events,
            "timeline": timeline,
            "duration_s": round(i / fps, 2),
            "fps": fps,
            "frames_read": i,
        }
