from dataclasses import dataclass
import os
import time
from typing import Optional
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [78, 13, 14, 308]  # ركن شمال، شفة فوق، شفة تحت، ركن يمين

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading Face Landmarker model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded successfully.")


@dataclass
class FrameResult:
    timestamp: float
    face_status: str                 # "ok" | "no_face" | "too_dark"
    landmarks: Optional[list] = None
    frame_size: Optional[tuple] = None   # (w, h)
    raw_ear: Optional[float] = None
    raw_mar: Optional[float] = None
    baseline_ear: Optional[float] = None
    ear_ratio: Optional[float] = None
    calib_state: str = "calibrating"     # "calibrating" | "done" | "default_used"


def _pts(lm, idx, w, h):
    return np.array([[lm[i].x * w, lm[i].y * h] for i in idx], dtype=np.float32)


def eye_aspect_ratio(lm, idx, w, h) -> Optional[float]:
    p = _pts(lm, idx, w, h)
    horiz = np.linalg.norm(p[0] - p[3])
    if horiz < 1e-6:
        return None
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * horiz))


def mouth_aspect_ratio(lm, w, h) -> Optional[float]:
    p = _pts(lm, MOUTH, w, h)
    horiz = np.linalg.norm(p[0] - p[3])
    if horiz < 1e-6:
        return None
    return float(np.linalg.norm(p[1] - p[2]) / horiz)


class EarCalibrator:
    def __init__(self, need_seconds=15.0, max_wait=60.0, default_ear=0.28, min_samples=50):
        # للتجربة 15 ثانية. في النسخة النهائية: need_seconds=60 أو 120
        self.need_seconds = need_seconds
        self.max_wait = max_wait
        self.default_ear = default_ear
        self.min_samples = min_samples
        self.samples = []
        self.valid_time = 0.0
        self.started = time.perf_counter()
        self.baseline = None
        self.state = "calibrating"

    def update(self, ear, dt):
        if self.state != "calibrating":
            return
        if ear is not None:
            self.samples.append(ear)
            self.valid_time += dt  # الوقت بيزيد بس لما الوش موجود
        if self.valid_time >= self.need_seconds or (time.perf_counter() - self.started) > self.max_wait:
            self._finish()

    def _finish(self):
        if len(self.samples) < self.min_samples:
            self.baseline = self.default_ear
            self.state = "default_used"
            print("WARNING: calibration failed, using default baseline")
            return
        arr = np.array(self.samples)
        arr = arr[arr >= np.percentile(arr, 20)]  # استبعاد الرمشات
        self.baseline = float(np.median(arr))
        self.state = "done"
        print(f"Calibration done. baseline_ear = {self.baseline:.3f}")


class FaceTracker:
    def __init__(self, dark_threshold=40):
        ensure_model()
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)
        self.calib = EarCalibrator()
        self.dark_threshold = dark_threshold
        self.t0 = time.perf_counter()
        self.last_t = self.t0
        self.last_ts_ms = -1

    def process_frame(self, frame) -> FrameResult:
        now = time.perf_counter()
        dt = now - self.last_t
        self.last_t = now
        h, w = frame.shape[:2]

        ts_ms = max(int((now - self.t0) * 1000), self.last_ts_ms + 1)
        self.last_ts_ms = ts_ms

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms
        )

        if not res.face_landmarks:
            self.calib.update(None, dt)
            dark = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean() < self.dark_threshold
            return FrameResult(
                timestamp=now,
                face_status="too_dark" if dark else "no_face",
                baseline_ear=self.calib.baseline,
                calib_state=self.calib.state,
            )

        lm = res.face_landmarks[0]
        l = eye_aspect_ratio(lm, LEFT_EYE, w, h)
        r = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
        raw_ear = None if (l is None or r is None) else (l + r) / 2.0
        raw_mar = mouth_aspect_ratio(lm, w, h)

        self.calib.update(raw_ear, dt)

        ear_ratio = None
        if raw_ear is not None and self.calib.baseline is not None:
            ear_ratio = raw_ear / max(self.calib.baseline, 1e-6)

        return FrameResult(
            timestamp=now,
            face_status="ok",
            landmarks=lm,
            frame_size=(w, h),
            raw_ear=raw_ear,
            raw_mar=raw_mar,
            baseline_ear=self.calib.baseline,
            ear_ratio=ear_ratio,
            calib_state=self.calib.state,
        )

    def close(self):
        self.landmarker.close()


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Unable to open camera")
        return

    tracker = FaceTracker()
    prev_time = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            result = tracker.process_frame(frame)

            if result.face_status != "ok":
                status_text = f"STATUS: {result.face_status.upper()}"
            elif result.calib_state == "calibrating":
                rem = max(0, int(tracker.calib.need_seconds - tracker.calib.valid_time))
                status_text = f"CALIBRATING ({rem}s valid left)"
            else:
                ear_str = f"{result.raw_ear:.2f}" if result.raw_ear is not None else "--"
                mar_str = f"{result.raw_mar:.2f}" if result.raw_mar is not None else "--"
                ratio_str = f"{result.ear_ratio:.2f}" if result.ear_ratio is not None else "--"
                status_text = f"EAR: {ear_str} (R:{ratio_str}) | MAR: {mar_str}"

            cv2.putText(frame, f"FPS: {fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, status_text, (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)

            cv2.imshow("Driver Monitoring - Role 1", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()


if __name__ == "__main__":
    main()