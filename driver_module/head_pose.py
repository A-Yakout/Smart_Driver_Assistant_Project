from collections import deque
from dataclasses import dataclass
import time
from typing import Optional

import cv2
import numpy as np


@dataclass
class HeadPoseResult:
    pitch: Optional[float] = None
    yaw: Optional[float] = None
    roll: Optional[float] = None
    pitch_duration: float = 0.0
    roll_duration: float = 0.0
    yaw_duration: float = 0.0
    pitch_alert: bool = False        # أولوية 1: سقوط الرأس لتحت > 2 ثانية
    roll_alert: bool = False         # أولوية 1: ميلان الرأس على الكتف > 2 ثانية
    yaw_alert: bool = False          # أولوية 2: الالتفات يمين/شمال > 5 ثواني
    drowsy_pose_alert: bool = False  # pitch_alert or roll_alert
    is_distracted: bool = False      # أي إنذار من التلاتة
    status: str = "Forward (Normal)"


class HeadPoseEstimator:
    def __init__(
        self,
        pitch_down_threshold=15.0,   # زاوية سقوط الرأس لتحت
        roll_threshold=25.0,         # زاوية ميلان الرأس على الكتف
        yaw_threshold=25.0,          # زاوية الالتفات يمين وشمال
        pitch_roll_time_sec=2.0,     # تايمر الأولوية الأولى (Pitch & Roll = ثانيتين)
        yaw_time_sec=5.0,            # تايمر الأولوية الثانية (Yaw = 5 ثواني)
        smooth_window=5
    ):
        self.pitch_down_threshold = pitch_down_threshold
        self.roll_threshold = roll_threshold
        self.yaw_threshold = yaw_threshold
        self.pitch_roll_time_sec = pitch_roll_time_sec
        self.yaw_time_sec = yaw_time_sec

        # 6 نقط قياسية في الوجه لـ MediaPipe
        self.landmark_indices = [1, 152, 33, 263, 61, 291]

        # إحداثيات 3D متوافقة مع كاميرا OpenCV (+X يمين، +Y لتحت، +Z لجوه)
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, 330.0, 65.0),          # Chin
            (-225.0, -170.0, 135.0),     # Left eye left corner
            (225.0, -170.0, 135.0),      # Right eye right corner
            (-150.0, 150.0, 125.0),      # Left mouth corner
            (150.0, 150.0, 125.0)        # Right mouth corner
        ], dtype=np.float64)

        self.pitch_history = deque(maxlen=smooth_window)
        self.yaw_history = deque(maxlen=smooth_window)
        self.roll_history = deque(maxlen=smooth_window)

        # الوضع الافتراضي [pitch, yaw, roll]
        self.baseline = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        # تايمرات مستقلة لكل حركة
        self.pitch_start_time = None
        self.roll_start_time = None
        self.yaw_start_time = None

    def set_baseline(self, pitch=0.0, yaw=0.0, roll=0.0):
        """تعديل خط الأساس لتعويض زاوية تركيب الكاميرا إذا لزم الأمر"""
        self.baseline = np.array([pitch, yaw, roll], dtype=np.float64)

    def reset(self):
        """تصفير سجل الزوايا والتايمرات عند فقدان الوجه"""
        self.pitch_history.clear()
        self.yaw_history.clear()
        self.roll_history.clear()
        self.pitch_start_time = None
        self.roll_start_time = None
        self.yaw_start_time = None

    def _update_timer(self, condition, start_time, threshold_sec, now):
        if condition:
            if start_time is None:
                start_time = now
            duration = now - start_time
            return start_time, round(duration, 2), (duration >= threshold_sec)
        return None, 0.0, False

    def estimate(self, landmarks, frame_size, timestamp=None) -> HeadPoseResult:
        """
        حساب زوايا الرأس وحالات التشتت والنعاس.
        - landmarks: قائمة نقاط الوجه من MediaPipe
        - frame_size: أبعاد الصورة (width, height)
        - timestamp: التوقيت بالثواني
        """
        if timestamp is None:
            timestamp = time.perf_counter()

        if landmarks is None:
            self.reset()
            return HeadPoseResult(status="No Face")

        img_w, img_h = frame_size
        image_points = np.array([
            (landmarks[idx].x * img_w, landmarks[idx].y * img_h)
            for idx in self.landmark_indices
        ], dtype=np.float64)

        focal_length = img_w
        center = (img_w / 2.0, img_h / 2.0)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        dist_coeffs = np.zeros((4, 1))
        success, rvec, tvec = cv2.solvePnP(
            self.model_points, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return HeadPoseResult(status="PnP Failed")

        rmat, _ = cv2.Rodrigues(rvec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        cal_pitch = angles[0] - self.baseline[0]
        cal_yaw = angles[1] - self.baseline[1]
        cal_roll = angles[2] - self.baseline[2]

        self.pitch_history.append(cal_pitch)
        self.yaw_history.append(cal_yaw)
        self.roll_history.append(cal_roll)

        pitch = float(np.mean(self.pitch_history))
        yaw = float(np.mean(self.yaw_history))
        roll = float(np.mean(self.roll_history))

        # 1. الالتفات يمين/شمال (Yaw)
        is_yaw_away = abs(yaw) > self.yaw_threshold

        # 2. سقوط الرأس لتحت (Pitch) وميلانها على الكتف (Roll مع منع تداخل المرايا)
        is_pitch_down = pitch > self.pitch_down_threshold
        is_roll_tilted = (abs(roll) > self.roll_threshold) and (not is_yaw_away)

        self.pitch_start_time, pitch_dur, pitch_alert = self._update_timer(
            is_pitch_down, self.pitch_start_time, self.pitch_roll_time_sec, timestamp
        )
        self.roll_start_time, roll_dur, roll_alert = self._update_timer(
            is_roll_tilted, self.roll_start_time, self.pitch_roll_time_sec, timestamp
        )
        self.yaw_start_time, yaw_dur, yaw_alert = self._update_timer(
            is_yaw_away, self.yaw_start_time, self.yaw_time_sec, timestamp
        )

        drowsy_pose_alert = pitch_alert or roll_alert
        is_distracted = drowsy_pose_alert or yaw_alert

        if pitch_alert:
            status = "ALERT: Head Down (Pitch)"
        elif roll_alert:
            status = "ALERT: Head Tilted (Roll)"
        elif yaw_alert:
            status = "ALERT: Looking Away >5s (Yaw)"
        elif is_pitch_down:
            status = f"Head Down ({pitch_dur}s / {self.pitch_roll_time_sec}s)"
        elif is_roll_tilted:
            status = f"Head Tilted ({roll_dur}s / {self.pitch_roll_time_sec}s)"
        elif is_yaw_away:
            status = f"Looking Side ({yaw_dur}s / {self.yaw_time_sec}s)"
        else:
            status = "Forward (Normal)"

        return HeadPoseResult(
            pitch=round(pitch, 2),
            yaw=round(yaw, 2),
            roll=round(roll, 2),
            pitch_duration=pitch_dur,
            roll_duration=roll_dur,
            yaw_duration=yaw_dur,
            pitch_alert=pitch_alert,
            roll_alert=roll_alert,
            yaw_alert=yaw_alert,
            drowsy_pose_alert=drowsy_pose_alert,
            is_distracted=is_distracted,
            status=status
        )


if __name__ == "__main__":
    import mediapipe as mp

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
    estimator = HeadPoseEstimator()

    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        landmarks = results.multi_face_landmarks[0].landmark if results.multi_face_landmarks else None
        pose = estimator.estimate(landmarks, frame_size=(w, h))

        color = (0, 0, 255) if pose.is_distracted else (0, 255, 0)
        cv2.putText(frame, pose.status, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"Pitch: {pose.pitch} | Roll: {pose.roll} | Yaw: {pose.yaw}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

        if pose.pitch is not None and abs(pose.pitch) > 10.0 and np.all(estimator.baseline == 0):
            cv2.putText(frame, "Note: Laptop cam tilt detected (Press 'c' to zero offset)", (20, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

        cv2.imshow("Role 3 - Head Pose Test", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') and pose.pitch is not None:
            estimator.set_baseline(
                pitch=pose.pitch + estimator.baseline[0],
                yaw=pose.yaw + estimator.baseline[1],
                roll=pose.roll + estimator.baseline[2]
            )

    cap.release()
    cv2.destroyAllWindows()