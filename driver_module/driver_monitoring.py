"""
driver_monitoring.py
====================
ملف الدمج الموحّد لفيتشر مراقبة السواق (Driver Monitoring).
بيجمّع الأربع رولز في لوب واحد وبـ FaceLandmarker واحد بس.

    Role 1 - Shahd  : shahd_test.FaceTracker        -> landmarks + EAR/MAR + calibration
    Role 2 - Malak  : indicators.IndicatorEngine    -> PERCLOS + blink rate + closure
    Role 3 - Yakout : head_pose.HeadPoseEstimator   -> pitch / yaw / roll + alerts
                      gaze.GazeEstimator            -> اتجاه النظرة + alert
    Role 4 - Shada  : Shada_test.PhoneDetectorModule-> اكتشاف الموبايل + event

الجديد هنا:
    * الـ landmarks بتتحسب مرة واحدة في Role 1 وبتتوزّع على Role 3
      (بدل ما كل رول يفتح FaceLandmarker لوحده)
    * FusionEngine بيحوّل كل الإشارات لـ risk score واحد ومستوى إنذار واحد
    * Event stream موحّد بنفس الـ schema اللي Role 4 ماشي عليه

التشغيل (من أي مكان):
    python driver_monitoring.py
    python driver_module/driver_monitoring.py
"""

from __future__ import annotations

import sys
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# إصلاح الـ imports: الملف ده يشتغل سواء من root المشروع أو من جوه driver_module
# --------------------------------------------------------------------------- #
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from shahd_test import FaceTracker, MODEL_PATH, MODEL_URL   # Role 1
from indicators import IndicatorEngine        # Role 2
from head_pose import HeadPoseEstimator       # Role 3
from gaze import GazeEstimator                # Role 3
from Shada_test import PhoneDetectorModule    # Role 4

MODULE_NAME = "driver_monitoring"


MIN_FACE_MODEL_BYTES = 3_000_000   # الملف الحقيقي ~3.7 ميجا
MIN_IRIS_LANDMARKS = 474           # gaze.py محتاج النقط 468 و 473


def _find_file(filename: str) -> str:
    """بندوّر على ملف الموديل جنب السكربت وفي المجلدات الأب."""
    for folder in (_HERE, *_HERE.parents):
        candidate = folder / filename
        if candidate.is_file():
            return str(candidate)
    return filename  # سيبها للمكتبة تتصرف


def ensure_face_model_intact():
    """
    فحص قبل التشغيل لملف face_landmarker.task

    المشكلة اللي بيحلها: ensure_model() في shahd_test بتتحقق إن الملف
    موجود بـ os.path.exists بس. لو النت قطع وسط التحميل، بيفضل على
    الديسك ملف ناقص، وكل تشغيل بعد كده بيعدّي الشرط وبيقع جوه mediapipe
    برسالة غامضة.

    الحل: نتحقق من الحجم، ولو ناقص ننزّله على ملف .part الأول
    وبعد ما يكمل نغيّر اسمه — فمفيش ملف نص نص بيوصل لمكانه أبداً.
    """
    model = Path(MODEL_PATH)
    size = model.stat().st_size if model.is_file() else 0

    if size >= MIN_FACE_MODEL_BYTES:
        return True

    if size:
        print(f"WARNING: face_landmarker.task ناقص ({size:,} بايت) - هيتعاد تحميله")
        model.unlink(missing_ok=True)

    part = model.with_suffix(model.suffix + ".part")
    try:
        print("Downloading Face Landmarker model...")
        import urllib.request
        urllib.request.urlretrieve(MODEL_URL, part)
        if part.stat().st_size < MIN_FACE_MODEL_BYTES:
            raise IOError(f"التحميل خرج ناقص ({part.stat().st_size:,} بايت)")
        part.replace(model)        # نقلة واحدة، مفيش حالة وسط
        print("Model downloaded successfully.")
        return True
    except Exception as exc:
        part.unlink(missing_ok=True)
        print(f"ERROR: فشل تحميل الموديل - {exc}")
        print("       نزّله يدوي من: " + MODEL_URL)
        print("       وحطه جنب الملف ده باسم face_landmarker.task")
        return False


# =========================================================================== #
#                               FUSION ENGINE                                 #
# =========================================================================== #

@dataclass
class DriverState:
    timestamp: float = 0.0
    face_status: str = "no_face"
    calib_state: str = "calibrating"

    drowsiness_score: float = 0.0     # 0-100
    distraction_score: float = 0.0    # 0-100
    risk_score: float = 0.0           # 0-100
    level: str = "NORMAL"             # NORMAL | WARNING | DANGER

    reasons: List[str] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)


class FusionEngine:
    """
    بياخد مخرجات الأربع رولز ويطلّع قرار واحد.

    الفكرة: كل إشارة بتتحوّل لنسبة 0-100، وبناخد الأقوى في كل محور
    (نعاس / تشتت)، وبعدين لو الاتنين شغالين مع بعض بنزوّد الخطر
    لأن سواق نعسان ومشتت أخطر من واحد نعسان بس.
    """

    def __init__(
        self,
        perclos_warn: float = 0.15,
        perclos_danger: float = 0.30,
        yawn_mar: float = 0.60,
        warning_threshold: float = 40.0,
        danger_threshold: float = 70.0,
        danger_hold_sec: float = 1.5,
        event_cooldown_sec: float = 8.0,
        smooth_window: int = 5,
    ):
        self.perclos_warn = perclos_warn
        self.perclos_danger = perclos_danger
        self.yawn_mar = yawn_mar
        self.warning_threshold = warning_threshold
        self.danger_threshold = danger_threshold
        self.danger_hold_sec = danger_hold_sec
        self.event_cooldown_sec = event_cooldown_sec

        self._risk_hist = deque(maxlen=smooth_window)
        self._danger_since: Optional[float] = None
        self._last_event_at: Dict[str, float] = {}

    # ---------------------------------------------------------------- #

    @staticmethod
    def _ramp(value: Optional[float], low: float, high: float, out_max: float = 100.0) -> float:
        """تحويل خطي من المدى [low, high] لنسبة من 0 لـ out_max."""
        if value is None or high <= low:
            return 0.0
        pct = (float(value) - low) / (high - low)
        return float(max(0.0, min(1.0, pct)) * out_max)

    def reset(self):
        self._risk_hist.clear()
        self._danger_since = None

    # ---------------------------------------------------------------- #

    def _score_drowsiness(self, indicators, pose, reasons: List[str]) -> float:
        scores = [0.0]

        # Role 2: إغلاق عين مستمر = أقوى إشارة نعاس
        if getattr(indicators, "prolonged_closure", False):
            scores.append(100.0)
            dur = indicators.closure_duration or 0.0
            reasons.append(f"Eyes closed {dur:.1f}s")
        elif indicators.closure_duration:
            scores.append(self._ramp(indicators.closure_duration, 0.3, 1.0, 70.0))

        # Role 2: PERCLOS (نسبة وقت قفل العين خلال آخر دقيقة)
        if indicators.perclos is not None:
            p = self._ramp(indicators.perclos, self.perclos_warn, self.perclos_danger, 90.0)
            scores.append(p)
            if indicators.perclos >= self.perclos_danger:
                reasons.append(f"PERCLOS {indicators.perclos:.0%}")

        # Role 3: الراس واقعة لتحت أو مايلة على الكتف > ثانيتين
        if pose is not None and getattr(pose, "drowsy_pose_alert", False):
            scores.append(85.0)
            reasons.append("Head drop / tilt")

        base = max(scores)

        # التثاؤب بيزوّد مش بيقرر لوحده
        if indicators.mar is not None and indicators.mar >= self.yawn_mar:
            base = min(100.0, base + 25.0)
            reasons.append("Yawning")

        return base

    def _score_distraction(self, pose, gaze, phone_active: bool, reasons: List[str]) -> float:
        scores = [0.0]

        # Role 4: موبايل مؤكّد
        if phone_active:
            scores.append(90.0)
            reasons.append("Phone in hand")

        # Role 3: التفات الراس يمين/شمال
        if pose is not None:
            if getattr(pose, "yaw_alert", False):
                scores.append(80.0)
                reasons.append("Head turned away")
            elif getattr(pose, "yaw_duration", 0.0):
                scores.append(self._ramp(pose.yaw_duration, 1.0, 5.0, 55.0))

        # Role 3: النظرة بعيدة عن الطريق
        if gaze is not None:
            if getattr(gaze, "gaze_alert", False):
                scores.append(75.0)
                reasons.append(f"Eyes {gaze.direction}")
            elif getattr(gaze, "is_looking_away", False):
                scores.append(self._ramp(gaze.away_duration, 1.0, 5.0, 50.0))

        return max(scores)

    # ---------------------------------------------------------------- #

    def _emit(self, key: str, now: float, etype: str, severity: int,
              reason: str, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """إصدار event مع cooldown عشان متبعتش نفس الحدث كل frame."""
        last = self._last_event_at.get(key)
        if last is not None and (now - last) < self.event_cooldown_sec:
            return None
        self._last_event_at[key] = now
        return {
            "event_id": str(uuid.uuid4()),
            "type": etype,
            "timestamp": now,
            "severity": severity,
            "confidence": round(min(1.0, data.get("risk_score", 0.0) / 100.0), 3),
            "module": MODULE_NAME,
            "status": "new",
            "data": {"reason": reason, **data},
        }

    def update(self, face_result, indicators, pose, gaze,
               phone_output: Optional[dict], now: Optional[float] = None) -> DriverState:
        if now is None:
            now = time.perf_counter()

        state = DriverState(
            timestamp=now,
            face_status=getattr(face_result, "face_status", "no_face"),
            calib_state=getattr(face_result, "calib_state", "calibrating"),
        )

        # من غير وش مفيش قياس — بننبّه بس إن السواق مش ظاهر
        if state.face_status != "ok":
            self.reset()
            state.reasons.append(
                "Camera too dark" if state.face_status == "too_dark" else "Driver not visible"
            )
            state.level = "WARNING"
            state.risk_score = 35.0
            ev = self._emit("no_face", now, "face_lost", 1,
                            state.face_status, {"risk_score": 35.0})
            if ev:
                state.events.append(ev)
            return state

        phone_active = bool(
            phone_output and "DISTRACTION" in phone_output.get("status_text", "")
        )

        drowsy = self._score_drowsiness(indicators, pose, state.reasons)
        distract = self._score_distraction(pose, gaze, phone_active, state.reasons)

        # لو الاتنين شغالين مع بعض الخطر بيزيد
        combined = max(drowsy, distract) + 0.25 * min(drowsy, distract)
        risk = float(min(100.0, combined))

        self._risk_hist.append(risk)
        risk = float(np.mean(self._risk_hist))

        state.drowsiness_score = round(drowsy, 1)
        state.distraction_score = round(distract, 1)
        state.risk_score = round(risk, 1)

        if risk >= self.danger_threshold:
            if self._danger_since is None:
                self._danger_since = now
            held = now - self._danger_since
            state.level = "DANGER" if held >= self.danger_hold_sec else "WARNING"
        else:
            self._danger_since = None
            state.level = "WARNING" if risk >= self.warning_threshold else "NORMAL"

        if state.level == "DANGER":
            etype = "drowsiness" if drowsy >= distract else "distraction"
            ev = self._emit(
                etype, now, etype, 3,
                "; ".join(state.reasons) or etype,
                {
                    "risk_score": state.risk_score,
                    "drowsiness_score": state.drowsiness_score,
                    "distraction_score": state.distraction_score,
                },
            )
            if ev:
                state.events.append(ev)

        # الـ event الخام بتاع Role 4 بيعدّي زي ما هو كمان
        if phone_output and phone_output.get("event"):
            state.events.append(phone_output["event"])

        return state


# =========================================================================== #
#                            DRIVER MONITOR (PIPELINE)                        #
# =========================================================================== #

class DriverMonitor:
    """اللوب الكامل: frame داخل -> DriverState خارج. من غير أي رسم."""

    def __init__(self, yolo_weights: str = "yolo11n.pt", phone_conf: float = 0.40,
                 phone_every_n: int = 1):
        """
        phone_every_n: شغّل YOLO كل كام فريم. 1 = كل فريم (الافتراضي).
                       خليها 2 أو 3 لو الـ FPS واقع على جهاز ضعيف.
        """
        from ultralytics import YOLO

        self.face_tracker = FaceTracker()                 # Role 1
        self.indicator_engine = IndicatorEngine()         # Role 2
        self.pose_estimator = HeadPoseEstimator()         # Role 3
        self.gaze_estimator = GazeEstimator()             # Role 3
        self.phone_detector = PhoneDetectorModule(        # Role 4
            model=YOLO(_find_file(yolo_weights)),
            conf_threshold=phone_conf,
            confirm_seconds=0.8,
        )
        self.fusion = FusionEngine()

        self.last_pose = None
        self.last_gaze = None
        self.last_phone_output = None
        self.last_indicators = None
        self.last_face_result = None
        self.last_low_light = (False, 0.0)

        self.phone_every_n = max(1, int(phone_every_n))
        self._frame_no = 0

        # بيتملوا أول ما يظهر وش: هل الموديل بيطلّع نقط النني ولا لأ
        self.iris_ok: Optional[bool] = None
        self.landmark_count: Optional[int] = None

    # ---------------------------------------------------------------- #

    @staticmethod
    def enhance_low_light(frame, brightness_threshold: float = 75.0):
        """تحسين الإضاءة لـ YOLO بس — الوش بيتحلل على الفريم الأصلي."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(gray.mean())
        if mean_brightness >= brightness_threshold:
            return frame, False, mean_brightness

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR), True, mean_brightness

    def calibrate(self):
        """تصفير زوايا الكاميرا لـ head pose و gaze (زرار 'c')."""
        pose, gaze = self.last_pose, self.last_gaze
        if pose is not None and pose.pitch is not None:
            self.pose_estimator.set_baseline(
                pitch=pose.pitch + self.pose_estimator.baseline[0],
                yaw=pose.yaw + self.pose_estimator.baseline[1],
                roll=pose.roll + self.pose_estimator.baseline[2],
            )
        if gaze is not None and gaze.gaze_x is not None:
            self.gaze_estimator.set_baseline(
                gaze_x=gaze.gaze_x - 0.50 + self.gaze_estimator.baseline[0],
                iris_y=gaze.gaze_y + self.gaze_estimator.baseline[1],
                top_y=gaze.lid_drop + self.gaze_estimator.baseline[2],
            )
        return pose is not None or gaze is not None

    # ---------------------------------------------------------------- #

    def process(self, frame, fps: float = 0.0) -> DriverState:
        # ---- Role 1: وش + landmarks + معايرة ----
        face_result = self.face_tracker.process_frame(frame)
        now = face_result.timestamp

        # ---- Role 2: مؤشرات العين والبق ----
        indicators = self.indicator_engine.update(face_result)

        # ---- فحص مرة واحدة: الموديل بيطلّع نقط النني (iris) ولا لأ؟ ----
        if self.iris_ok is None and face_result.landmarks is not None:
            self.landmark_count = len(face_result.landmarks)
            self.iris_ok = self.landmark_count >= MIN_IRIS_LANDMARKS
            if not self.iris_ok:
                print(f"WARNING: الموديل رجّع {self.landmark_count} نقطة بس "
                      f"(المطلوب {MIN_IRIS_LANDMARKS}+). الـ gaze مش هيشتغل - "
                      f"الراس هتفضل شغالة.")

        # ---- Role 3: نفس الـ landmarks، من غير FaceLandmarker تاني ----
        if face_result.face_status == "ok" and face_result.landmarks is not None:
            frame_size = face_result.frame_size or frame.shape[1::-1]
            pose = self.pose_estimator.estimate(
                face_result.landmarks, frame_size=frame_size, timestamp=now
            )
            gaze = self.gaze_estimator.estimate(
                face_result.landmarks, frame_size=frame_size, timestamp=now
            )
        else:
            self.pose_estimator.reset()
            self.gaze_estimator.reset()
            pose = gaze = None

        # ---- Role 4: الموبايل (على فريم محسّن الإضاءة) ----
        self._frame_no += 1
        enhanced, low_light_on, brightness = self.enhance_low_light(frame)
        if self._frame_no % self.phone_every_n == 0 or self.last_phone_output is None:
            phone_output = self.phone_detector.process_frame(enhanced, fps=fps, now=now)
        else:
            phone_output = self.last_phone_output   # إعادة استخدام آخر نتيجة

        # ---- الدمج ----
        state = self.fusion.update(face_result, indicators, pose, gaze, phone_output, now=now)

        self.last_pose = pose
        self.last_gaze = gaze
        self.last_phone_output = phone_output
        self.last_indicators = indicators
        self.last_face_result = face_result
        self.last_low_light = (low_light_on, brightness)

        return state

    def close(self):
        self.face_tracker.close()


# =========================================================================== #
#                                   HUD                                       #
# =========================================================================== #

LEVEL_COLORS = {
    "NORMAL": (0, 200, 0),
    "WARNING": (0, 165, 255),
    "DANGER": (0, 0, 255),
}


def _fmt(value, spec="{:.2f}"):
    return "--" if value is None else spec.format(value)


def draw_hud(frame, monitor: DriverMonitor, state: DriverState, fps: float):
    h, w = frame.shape[:2]
    color = LEVEL_COLORS.get(state.level, (200, 200, 200))

    # مستطيلات الموبايل
    if monitor.last_phone_output:
        for x1, y1, x2, y2, conf in monitor.last_phone_output["boxes"]:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"PHONE {conf:.2f}", (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    ind = monitor.last_indicators
    pose = monitor.last_pose
    gaze = monitor.last_gaze
    low_light_on, brightness = getattr(monitor, "last_low_light", (False, 0.0))

    lines = [
        (f"FPS {fps:.0f} | Face: {state.face_status} | Calib: {state.calib_state}", (200, 200, 200)),
        (f"[R1+R2] EAR {_fmt(ind.ear if ind else None)} | MAR {_fmt(ind.mar if ind else None)} | "
         f"PERCLOS {_fmt(ind.perclos if ind else None, '{:.0%}')} | "
         f"Closure {_fmt(ind.closure_duration if ind else None, '{:.1f}s')}", (255, 255, 0)),
        (f"[R3] Pose: {pose.status if pose else '--'}", (255, 255, 0)),
        (f"[R3] Gaze: {gaze.status if gaze else '--'}", (255, 255, 0)),
        (f"[R4] {monitor.last_phone_output['status_text'] if monitor.last_phone_output else '--'}"
         f"  | LowLight {'ON' if low_light_on else 'OFF'} ({brightness:.0f})", (255, 255, 0)),
        (f"Drowsiness {state.drowsiness_score:.0f} | Distraction {state.distraction_score:.0f}", (220, 220, 220)),
    ]

    for i, (text, c) in enumerate(lines):
        cv2.putText(frame, text, (15, 28 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv2.LINE_AA)

    # شريط الخطر
    bar_y = 28 + len(lines) * 26 + 10
    cv2.rectangle(frame, (15, bar_y), (315, bar_y + 22), (60, 60, 60), -1)
    cv2.rectangle(frame, (15, bar_y), (15 + int(3 * state.risk_score), bar_y + 22), color, -1)
    cv2.putText(frame, f"RISK {state.risk_score:.0f}  {state.level}", (20, bar_y + 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    if state.reasons:
        cv2.putText(frame, " | ".join(state.reasons[:3]), (15, bar_y + 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    # تحذير دائم لو الموديل مش بيطلّع نقط النني -> إشارة الـ gaze ميتة
    if monitor.iris_ok is False:
        cv2.putText(frame, f"NO IRIS LANDMARKS ({monitor.landmark_count}) - gaze disabled",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2, cv2.LINE_AA)

    # برواز أحمر حوالين الشاشة في حالة الخطر
    if state.level == "DANGER":
        cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 0, 255), 4)

    return frame


# =========================================================================== #
#                                   MAIN                                      #
# =========================================================================== #

# DSHOW أسرع في الفتح على ويندوز، بس بيفشل مع درايفرات ويبكام معينة،
# فبنجرب MSMF وبعدين الافتراضي قبل ما نستسلم.
CAMERA_BACKENDS = [
    (cv2.CAP_DSHOW, "DSHOW"),
    (getattr(cv2, "CAP_MSMF", cv2.CAP_ANY), "MSMF"),
    (cv2.CAP_ANY, "default"),
]


def open_camera():
    for backend, backend_name in CAMERA_BACKENDS:
        for idx in (0, 1, 2):
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"Camera opened on index {idx} via {backend_name}")
                    return cap, idx
            cap.release()
    return None, -1


def main():
    if not ensure_face_model_intact():
        return

    cap, cam_idx = open_camera()
    if cap is None:
        print("Error: Could not open any working camera "
              "(جرّبنا DSHOW و MSMF والافتراضي على الفهارس 0-2).")
        print("       لو فيه كاميرا وهمية زي OBS شغالة، اقفلها وجرّب تاني.")
        return

    monitor = None
    try:
        print("Loading models...")
        monitor = DriverMonitor()
        print("Driver Monitoring (Roles 1-4) started. 'c' = calibrate pose/gaze | 'q' = quit")

        prev_time = time.perf_counter()
        fps = 0.0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Camera read error.")
                break

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst = 1.0 / dt
                fps = inst if fps == 0 else 0.85 * fps + 0.15 * inst

            state = monitor.process(frame, fps=fps)

            for event in state.events:
                print(f"[EVENT] {event['type']} sev={event['severity']} "
                      f"reason={event['data'].get('reason')}")

            draw_hud(frame, monitor, state, fps)
            cv2.imshow("Smart Driver Assistant - Driver Monitoring (Roles 1-4)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                print("Baseline calibrated." if monitor.calibrate() else "No face to calibrate on.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        if monitor is not None:
            monitor.close()
        print("Driver Monitoring stopped.")


if __name__ == "__main__":
    main()
