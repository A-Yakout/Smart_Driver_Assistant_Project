from collections import deque
import os
import time
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")


def ensure_model_downloaded():
    if not os.path.exists(MODEL_PATH):
        print("Downloading Face Landmarker model for the first time...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded successfully.")


def eye_aspect_ratio(landmarks, eye_indices, frame_w, frame_h):
    pts = np.array(
        [[landmarks[i].x * frame_w, landmarks[i].y * frame_h] for i in eye_indices],
        dtype=np.float32,
    )
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h = np.linalg.norm(pts[0] - pts[3])
    if h == 0:
        return 0.0
    return float((v1 + v2) / (2.0 * h))


def main():
    ensure_model_downloaded()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Unable to open camera")
        return

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    calibration_duration = 15.0  # للتجربة السريعة الآن؛ في التطبيق الفعلي تكون 60 إلى 120 ثانية
    ear_window = deque(maxlen=5)  # تنعيم آخر 5 قراءات

    start_time = time.time()
    baseline_samples = []
    baseline_ear = None
    prev_time = time.time()

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("No new frame received - NO_FACE status / Camera issue")
                break

            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            timestamp_ms = int((now - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            elapsed = now - start_time
            status_text = "NO_FACE (Face not detected)"

            if result.face_landmarks:
                face_landmarks = result.face_landmarks[0]
                left_ear = eye_aspect_ratio(face_landmarks, LEFT_EYE, w, h)
                right_ear = eye_aspect_ratio(face_landmarks, RIGHT_EYE, w, h)
                raw_ear = (left_ear + right_ear) / 2.0

                ear_window.append(raw_ear)
                smoothed_ear = float(np.mean(ear_window))

                if elapsed <= calibration_duration:
                    baseline_samples.append(smoothed_ear)
                    status_text = f"CALIBRATING ({int(calibration_duration - elapsed)}s left)"
                else:
                    if baseline_ear is None and len(baseline_samples) > 0:
                        baseline_ear = float(np.mean(baseline_samples))
                        print(f"Calibration completed! Baseline EAR = {baseline_ear:.3f}")

                    if baseline_ear is not None:
                        ratio_to_baseline = smoothed_ear / max(baseline_ear, 1e-6)
                        status_text = f"Smooth EAR: {smoothed_ear:.2f} | Ratio: {ratio_to_baseline:.2f}"
                    else:
                        status_text = f"Smooth EAR: {smoothed_ear:.2f}"
            else:
                ear_window.clear()

            cv2.putText(frame, f"FPS: {fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, status_text, (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)

            cv2.imshow("Driver Monitoring - Step 1", frame)

            # اضغطي حرف q للخروج
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()