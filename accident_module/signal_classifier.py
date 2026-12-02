from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


FEATURE_NAMES = [
    "max_iou",
    "deceleration",
    "proximity_px",
    "approach_rate",
    "flow",
    "flow_baseline",
    "flow_spike",
    "detections_count",
    "clip_accident",
    "clip_normal",
    "clip_stopped",
    "signal_overlap",
    "signal_decel",
    "signal_convergence",
    "signal_trajectory_anomaly",
    "signal_track_loss",
    "signal_flow_spike",
    "candidate_window_duration",
]


class SignalClassifier:
    def __init__(self, artifact_path: str | Path) -> None:
        path = Path(artifact_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        artifact = json.loads(path.read_text(encoding="utf-8"))
        self.feature_names = list(artifact["feature_names"])
        if self.feature_names != FEATURE_NAMES:
            raise RuntimeError("Signal classifier feature schema mismatch")
        self.mean = np.asarray(artifact["mean"], dtype=np.float64)
        self.scale = np.asarray(artifact["scale"], dtype=np.float64)
        self.weights = np.asarray(artifact["weights"], dtype=np.float64)
        self.bias = float(artifact["bias"])
        self.threshold = float(artifact.get("threshold", 0.5))

    def predict_probability(self, evidence: dict, candidate_frame: int, confirmation_frame: int) -> float | None:
        clip = evidence.get("clip")
        if not isinstance(clip, dict) or not clip.get("scores"):
            return None
        scores = clip["scores"]
        required = ("accident", "normal", "stopped")
        if not all(key in scores for key in required):
            return None

        def finite(value, default=0.0):
            try:
                number = float(value)
                return number if math.isfinite(number) else default
            except (TypeError, ValueError):
                return default

        flow = finite(evidence.get("flow_magnitude"))
        baseline = finite(evidence.get("flow_baseline"))
        signals = set(str(item) for item in evidence.get("signals", []))
        candidate_duration = max(1, int(confirmation_frame) - int(candidate_frame) + 1)

        features = [
            finite(evidence.get("iou")),
            finite(evidence.get("deceleration_ratio")),
            finite(evidence.get("center_distance_px")),
            finite(evidence.get("approach_rate_px_per_frame")),
            flow,
            baseline,
            float(baseline > 0 and flow > baseline * 1.8),
            0.0,
            finite(scores["accident"]),
            finite(scores["normal"]),
            finite(scores["stopped"]),
            float("overlap" in signals),
            float("decel" in signals),
            float("convergence" in signals),
            float("trajectory_anomaly" in signals),
            float("track_loss" in signals),
            float("flow_spike" in signals),
            float(candidate_duration),
        ]
        z = (np.asarray(features, dtype=np.float64) - self.mean) / self.scale
        logits = float(np.clip(z @ self.weights + self.bias, -40.0, 40.0))
        return 1.0 / (1.0 + math.exp(-logits))
