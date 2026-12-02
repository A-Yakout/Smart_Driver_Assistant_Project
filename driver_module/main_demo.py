import time
import cv2

from ultralytics import YOLO

# Role 1 - Shahd
from shahd_test import FaceTracker

# Role 2 - Malak
from indicators import IndicatorEngine

# Role 4 - Shada
from Shada_test import PhoneDetectorModule


SOURCE = 0  # كاميرا اللابتوب


def open_camera():
    # نجرب الكاميرات المتاحة
    for idx in [0, 1, 2]:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)

        if cap.isOpened():
            ret, frame = cap.read()

            if ret and frame is not None:
                return cap, idx

        cap.release()

    return None, -1


def enhance_low_light(frame, brightness_threshold=75.0):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(gray.mean())

    if mean_brightness >= brightness_threshold:
        return frame, False, mean_brightness

    # تحسين الإضاءة للـ YOLO فقط
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    )

    l_enhanced = clahe.apply(l_channel)
    enhanced_lab = cv2.merge(
        (l_enhanced, a_channel, b_channel)
    )

    enhanced_frame = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )

    return enhanced_frame, True, mean_brightness


def format_value(value):
    if value is None:
        return "--"
    return f"{value:.2f}"


def main():
    cap, cam_idx = open_camera()

    if cap is None:
        print("Error: Could not open any working camera.")
        return

    print(f"Camera opened on index {cam_idx}")

    tracker = None

    try:
        # تحميل موديل اكتشاف الموبايل
        print("Loading YOLO model...")
        model = YOLO("yolo11n.pt")

        # إنشاء موديولات الأدوار
        tracker = FaceTracker()
        engine = IndicatorEngine()

        phone_detector = PhoneDetectorModule(
            model=model,
            conf_threshold=0.40,
            confirm_seconds=0.8
        )

        prev_time = time.perf_counter()
        fps = 0.0

        print("Driver Monitoring System Started. Press Q to quit.")

        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                print("Camera read error.")
                break

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now

            if dt > 0:
                current_fps = 1.0 / dt
                fps = (
                    current_fps
                    if fps == 0
                    else 0.85 * fps + 0.15 * current_fps
                )

            # ---------------------------------
            # Role 1: Face Detection & Calibration
            # ---------------------------------
            face_result = tracker.process_frame(frame)

            # ---------------------------------
            # Role 2: Eye & Mouth Indicators
            # ---------------------------------
            indicators = engine.update(face_result)

            # ---------------------------------
            # Role 4: Phone Detection
            # ---------------------------------
            enhanced_frame, low_light_on, brightness = enhance_low_light(frame)

            phone_output = phone_detector.process_frame(
                enhanced_frame,
                fps=fps,
                now=now
            )

            # رسم مستطيلات الموبايل
            for x1, y1, x2, y2, conf in phone_output["boxes"]:
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"PHONE {conf:.2f}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

            # طباعة الحدث عند اكتشاف استخدام الموبايل
            if phone_output["event"] is not None:
                print("[PHONE DISTRACTION EVENT]:", phone_output["event"])

            # ---------------------------------
            # عرض بيانات Role 1 و Role 2
            # ---------------------------------
            lines = [
                f"FPS: {fps:.1f}",

                f"Face: {face_result.face_status} | "
                f"Calibration: {face_result.calib_state}",

                f"EAR: {format_value(indicators.ear)} | "
                f"MAR: {format_value(indicators.mar)}",

                f"PERCLOS: {format_value(indicators.perclos)}",

                f"Blink Rate: {format_value(indicators.blink_rate)} / min",

                f"Closure: {format_value(indicators.closure_duration)} sec",

                phone_output["status_text"],

                f"Low Light Boost: "
                f"{'ON' if low_light_on else 'OFF'} "
                f"({brightness:.0f})"
            ]

            if indicators.prolonged_closure:
                lines.append("WARNING: PROLONGED EYE CLOSURE!")

            for i, line in enumerate(lines):
                color = (0, 255, 0)

                if "DISTRACTION" in line or "WARNING" in line:
                    color = (0, 0, 255)

                if line == phone_output["status_text"]:
                    color = phone_output["status_color"]

                cv2.putText(
                    frame,
                    line,
                    (15, 30 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    color,
                    2
                )

            cv2.imshow("Smart Driver Assistant - Driver Monitoring", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

        if tracker is not None:
            tracker.close()

        print("Driver Monitoring System Stopped.")


if __name__ == "__main__":
    main()