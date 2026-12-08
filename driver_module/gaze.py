from collections import deque
from dataclasses import dataclass
import time
from typing import Optional

import cv2
import numpy as np


@dataclass
class GazeResult:
    gaze_x: Optional[float] = None      # 0.50 = في النص | < 0.38 = شمال | > 0.62 = يمين
    gaze_y: Optional[float] = None      # 0.00 = في النص | > 0.020 = النني نازل لتحت
    lid_drop: Optional[float] = None    # 0.00 = في النص | > 0.040 = الجفن العلوي نازل لتحت
    direction: str = "Center"           # "Center" | "Left" | "Right" | "Down" | "Down-Left" | "Down-Right"
    is_looking_away: bool = False       # Detection فوري من أول لحظة انحراف للعين
    away_duration: float = 0.0          # عداد الثواني من بداية الانحراف
    gaze_alert: bool = False            # Alarm بعد مرور 5 ثواني متواصلة
    status: str = "Gaze: Center"


class GazeEstimator:
    def __init__(
        self,
        horiz_threshold=0.12,       # حدود البص يمين وشمال (واسعة للبصات الجانبية الطبيعية)
        down_iris_threshold=0.020,  # حساسية نزول النني لتحت مقارنة بالوضع الطبيعي
        down_lid_threshold=0.040,   # حساسية نزول الجفن العلوي المصاحب للبص لتحت
        gaze_away_time_sec=5.0,     # تايمر الإنذار 5 ثواني
        smooth_window=5
    ):
        self.horiz_threshold = horiz_threshold
        self.down_iris_threshold = down_iris_threshold
        self.down_lid_threshold = down_lid_threshold
        self.gaze_away_time_sec = gaze_away_time_sec

        # نقط زوايا العين الثابتة + الجفن العلوي والسفلي + مركز النني
        self.left_img_eye = {"left": 33, "right": 133, "top": 159, "bottom": 145, "iris": 468}
        self.right_img_eye = {"left": 362, "right": 263, "top": 386, "bottom": 374, "iris": 473}

        self.gx_history = deque(maxlen=smooth_window)
        self.gy_history = deque(maxlen=smooth_window)
        self.lid_history = deque(maxlen=smooth_window)

        # الوضع الطبيعي الافتراضي [raw_x, raw_iris_y, raw_top_lid_y]
        self.baseline = np.array([0.50, -0.025, -0.140], dtype=np.float64)
        self.away_start_time = None

    def set_baseline(self, gaze_x=0.50, iris_y=-0.025, top_y=-0.140):
        """تعديل خط الأساس لتعويض زاوية تركيب الكاميرا إذا لزم الأمر"""
        self.baseline = np.array([gaze_x, iris_y, top_y], dtype=np.float64)

    def reset(self):
        """تصفير سجل النظرات والتايمر عند فقدان الوجه"""
        self.gx_history.clear()
        self.gy_history.clear()
        self.lid_history.clear()
        self.away_start_time = None

    def _pt(self, landmarks, idx, w, h):
        return np.array([landmarks[idx].x * w, landmarks[idx].y * h], dtype=np.float64)

    def _eye_metrics(self, landmarks, eye_idx, w, h):
        p_left = self._pt(landmarks, eye_idx["left"], w, h)
        p_right = self._pt(landmarks, eye_idx["right"], w, h)
        p_top = self._pt(landmarks, eye_idx["top"], w, h)
        p_iris = self._pt(landmarks, eye_idx["iris"], w, h)

        # خط الأساس الثابت بين زاويتي العين (لا يتأثر بحركة الجفن)
        vec_lr = p_right - p_left
        eye_width = np.linalg.norm(vec_lr)
        if eye_width < 1e-6:
            return None, None, None

        unit_lr = vec_lr / eye_width
        unit_down = np.array([-unit_lr[1], unit_lr[0]], dtype=np.float64)
        if unit_down[1] < 0:
            unit_down = -unit_down

        # موقع النني أفقياً ورأسياً بالنسبة لزاويتي العين
        rel_iris = p_iris - p_left
        rx = float(np.dot(rel_iris, unit_lr) / eye_width)
        ry = float(np.dot(rel_iris, unit_down) / eye_width)

        # موقع الجفن العلوي رأسياً بالنسبة لزاويتي العين (يزداد بالموجب عند نزول الجفن لتحت)
        rel_top = p_top - p_left
        top_y = float(np.dot(rel_top, unit_down) / eye_width)

        return rx, ry, top_y

    def estimate(self, landmarks, frame_size, timestamp=None) -> GazeResult:
        """
        حساب اتجاه نظرة العين (Gaze) والمدة الزمنية للانحراف.
        - landmarks: قائمة الـ 478 نقطة من MediaPipe
        - frame_size: أبعاد الصورة (width, height)
        - timestamp: التوقيت بالثواني
        """
        if timestamp is None:
            timestamp = time.perf_counter()

        if landmarks is None or len(landmarks) < 474:
            self.reset()
            return GazeResult(status="No Face / No Iris")

        w, h = frame_size
        l_rx, l_ry, l_top = self._eye_metrics(landmarks, self.left_img_eye, w, h)
        r_rx, r_ry, r_top = self._eye_metrics(landmarks, self.right_img_eye, w, h)

        if l_rx is None or r_rx is None:
            return GazeResult(status="Gaze Unknown")

        raw_x = (l_rx + r_rx) / 2.0
        raw_y = (l_ry + r_ry) / 2.0
        raw_top = (l_top + r_top) / 2.0

        cal_x = 0.50 + (raw_x - self.baseline[0])
        cal_y = raw_y - self.baseline[1]
        cal_lid = raw_top - self.baseline[2]

        self.gx_history.append(cal_x)
        self.gy_history.append(cal_y)
        self.lid_history.append(cal_lid)

        gx = float(np.mean(self.gx_history))
        gy = float(np.mean(self.gy_history))
        lid_drop = float(np.mean(self.lid_history))

        # 1. الاتجاه الأفقي (يمين / شمال)
        horiz_dir = ""
        if gx < (0.50 - self.horiz_threshold):
            horiz_dir = "Left"
        elif gx > (0.50 + self.horiz_threshold):
            horiz_dir = "Right"

        # 2. الاتجاه الرأسي (تحت): يلقط نزول النني أو نزول النني مع الجفن العلوي
        is_down = (gy > self.down_iris_threshold) or (
            gy > (self.down_iris_threshold * 0.65) and lid_drop > self.down_lid_threshold
        )
        vert_dir = "Down" if is_down else ""

        if vert_dir and horiz_dir:
            direction = f"{vert_dir}-{horiz_dir}"
        elif vert_dir:
            direction = vert_dir
        elif horiz_dir:
            direction = horiz_dir
        else:
            direction = "Center"

        # Detection فوري + عداد 5 ثواني للإنذار
        is_away = direction != "Center"
        if is_away:
            if self.away_start_time is None:
                self.away_start_time = timestamp
            duration = round(timestamp - self.away_start_time, 2)
            alert = duration >= self.gaze_away_time_sec
        else:
            self.away_start_time = None
            duration = 0.0
            alert = False

        if alert:
            status = f"ALERT: Eyes {direction} >{self.gaze_away_time_sec}s"
        elif is_away:
            status = f"Gaze {direction} ({duration}s / {self.gaze_away_time_sec}s)"
        else:
            status = "Gaze: Center"

        return GazeResult(
            gaze_x=round(gx, 3),
            gaze_y=round(gy, 3),
            lid_drop=round(lid_drop, 3),
            direction=direction,
            is_looking_away=is_away,
            away_duration=duration,
            gaze_alert=alert,
            status=status
        )


if __name__ == "__main__":
    import mediapipe as mp

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
    gaze_estimator = GazeEstimator()

    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        landmarks = results.multi_face_landmarks[0].landmark if results.multi_face_landmarks else None
        gaze = gaze_estimator.estimate(landmarks, frame_size=(w, h))

        if gaze.gaze_alert:
            color = (0, 0, 255)
        elif gaze.is_looking_away:
            color = (0, 165, 255)
        else:
            color = (0, 255, 0)

        cv2.putText(frame, gaze.status, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(
            frame,
            f"X:{gaze.gaze_x} | Y:{gaze.gaze_y} | LidDrop:{gaze.lid_drop} ('c' to zero)",
            (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2
        )

        cv2.imshow("Role 3 - Gaze Test", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') and gaze.gaze_x is not None:
            raw_x = gaze.gaze_x - 0.50 + gaze_estimator.baseline[0]
            raw_y = gaze.gaze_y + gaze_estimator.baseline[1]
            raw_top = gaze.lid_drop + gaze_estimator.baseline[2]
            gaze_estimator.set_baseline(gaze_x=raw_x, iris_y=raw_y, top_y=raw_top)

    cap.release()
    cv2.destroyAllWindows()