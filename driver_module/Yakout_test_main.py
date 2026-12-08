import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

from driver_module.gaze import GazeEstimator
from driver_module.head_pose import HeadPoseEstimator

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


class LandmarksExtractor:
    def __init__(self):
        self.use_tasks_api = hasattr(mp, "tasks")
        self.last_ts_ms = -1
        self.t0 = time.perf_counter()

        if self.use_tasks_api:
            ensure_model()
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.detector = vision.FaceLandmarker.create_from_options(options)
        else:
            self.detector = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    def extract(self, frame, timestamp: float):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.use_tasks_api:
            ts_ms = max(int((timestamp - self.t0) * 1000), self.last_ts_ms + 1)
            self.last_ts_ms = ts_ms
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.detector.detect_for_video(mp_image, ts_ms)
            if result.face_landmarks:
                return result.face_landmarks[0]
            return None

        results = self.detector.process(rgb)
        if results.multi_face_landmarks:
            return results.multi_face_landmarks[0].landmark
        return None

    def close(self):
        self.detector.close()


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Unable to open camera.")
        return

    extractor = LandmarksExtractor()
    pose_estimator = HeadPoseEstimator()
    gaze_estimator = GazeEstimator()

    print("Controls: 'c' = zero camera baseline for pose & gaze | 'q' = quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to grab frame.")
                break

            now = time.perf_counter()
            h, w = frame.shape[:2]
            frame_size = (w, h)

            landmarks = extractor.extract(frame, now)

            if landmarks is None:
                pose_estimator.reset()
                gaze_estimator.reset()
                cv2.putText(
                    frame, "No Face Detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2
                )
            else:
                pose = pose_estimator.estimate(landmarks, frame_size=frame_size, timestamp=now)
                gaze = gaze_estimator.estimate(landmarks, frame_size=frame_size, timestamp=now)

                pose_color = (0, 0, 255) if pose.is_distracted else (0, 255, 0)
                if gaze.gaze_alert:
                    gaze_color = (0, 0, 255)
                elif gaze.is_looking_away:
                    gaze_color = (0, 165, 255)
                else:
                    gaze_color = (0, 255, 0)

                cv2.putText(
                    frame, f"Pose: {pose.status}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, pose_color, 2
                )
                cv2.putText(
                    frame,
                    f"Pitch:{pose.pitch} Roll:{pose.roll} Yaw:{pose.yaw}",
                    (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2
                )
                cv2.putText(
                    frame, f"Gaze: {gaze.status}", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, gaze_color, 2
                )
                cv2.putText(
                    frame,
                    f"GX:{gaze.gaze_x} GY:{gaze.gaze_y} Lid:{gaze.lid_drop}",
                    (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2
                )

                if pose.pitch is not None and abs(pose.pitch) > 10.0 and np.all(pose_estimator.baseline == 0):
                    cv2.putText(
                        frame, "Cam tilt detected - press 'c' to calibrate", (20, 165),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2
                    )

            cv2.imshow("Role 3 - Head Pose & Gaze Test", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c") and landmarks is not None:
                pose = pose_estimator.estimate(landmarks, frame_size=frame_size, timestamp=now)
                gaze = gaze_estimator.estimate(landmarks, frame_size=frame_size, timestamp=now)

                if pose.pitch is not None:
                    pose_estimator.set_baseline(
                        pitch=pose.pitch + pose_estimator.baseline[0],
                        yaw=pose.yaw + pose_estimator.baseline[1],
                        roll=pose.roll + pose_estimator.baseline[2],
                    )
                if gaze.gaze_x is not None:
                    raw_x = gaze.gaze_x - 0.50 + gaze_estimator.baseline[0]
                    raw_y = gaze.gaze_y + gaze_estimator.baseline[1]
                    raw_top = gaze.lid_drop + gaze_estimator.baseline[2]
                    gaze_estimator.set_baseline(gaze_x=raw_x, iris_y=raw_y, top_y=raw_top)
                print("Baseline calibrated for Head Pose & Gaze.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        extractor.close()


if __name__ == "__main__":
    main()